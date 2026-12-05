"""The copy+rotate kernel of SCR, kept free of vLLM imports so it can be tested on CPU.

vLLM's paged KV cache is a tensor per layer:
    (num_blocks, num_kv_heads, block_size, head_size_k + head_size_v)   vLLM 0.34 (`[B, H, N, C]`)
    (2, num_blocks, block_size, num_kv_heads, head_size)               FlashAttention, <= 0.33
    (num_blocks, 2, block_size, num_kv_heads, head_size)               FlashInfer, <= 0.33
A token's slot id is `block_id * block_size + offset_in_block`, so a relocation is just
"gather these rows, rotate the keys by delta, scatter into those rows".

The keys in the cache are stored *after* RoPE, hence the rotation. Values are copied as-is.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .mrope import rotate_with_, rotation_cos_sin

__all__ = ["KVCopyOp", "slot_to_block_offset", "apply_relocations"]


@dataclass(frozen=True)
class KVCopyOp:
    """One span move. `src`/`dst` are *token* slot ids in the same group's cache."""
    src: torch.Tensor          # (n,) int64
    dst: torch.Tensor          # (n,) int64
    delta: torch.Tensor        # (n,) int64, rotation in positions


def slot_to_block_offset(slots: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.div(slots, block_size, rounding_mode="floor"), slots % block_size


def _split_kv(t: torch.Tensor, head_size: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (k, v) views of a vLLM KV cache tensor, each indexed as [block, offset, head, dim].

    `head_size` selects the 0.34 layout `[B, H, N, Dk + Dv]` (K and V packed in the last axis).
    """
    if head_size is not None and t.dim() == 4:
        if t.shape[-1] < 2 * head_size:
            raise ValueError(f"kv cache last dim {t.shape[-1]} < 2 * head_size {head_size}")
        bnhc = t.transpose(1, 2)                      # [B, N, H, C], a view
        return bnhc[..., :head_size], bnhc[..., head_size:]
    if t.dim() == 5 and t.shape[0] == 2:
        return t[0], t[1]
    if t.dim() == 5 and t.shape[1] == 2:
        return t[:, 0], t[:, 1]
    raise ValueError(f"unsupported kv cache shape {tuple(t.shape)}")


@torch.inference_mode()
def apply_relocations(
    kv_tensors: list[torch.Tensor],
    ops: list[KVCopyOp],
    inv_freq: torch.Tensor,
    rotary_dim: int,
    neox: bool = True,
    block_size: int = 16,
    rotate: bool = True,
    head_size: int | None = None,
) -> int:
    """Execute the relocations in place. Returns the number of tokens moved.

    `kv_tensors` are the per-layer caches of one KV-cache group (all layers that share
    the same block table). Gather is a real copy (`index_select`), so overlapping
    source/destination ranges are safe regardless of order.
    """
    moved = 0
    for op in ops:
        if op.src.numel() == 0:
            continue
        dev = kv_tensors[0].device
        src = op.src.to(dev, non_blocking=True)
        dst = op.dst.to(dev, non_blocking=True)
        delta = op.delta.to(dev, non_blocking=True)
        sb, so = slot_to_block_offset(src, block_size)
        db, do = slot_to_block_offset(dst, block_size)
        if rotate:
            acc = torch.float64 if kv_tensors[0].dtype == torch.float64 else torch.float32
            cos, sin = rotation_cos_sin(delta, inv_freq.to(dev), acc)   # same for every layer
        for t in kv_tensors:
            k, v = _split_kv(t, head_size)
            # gather first: (n, heads, head_size)
            kk = k[sb, so]
            vv = v[sb, so]
            if rotate:
                rotate_with_(kk, cos, sin, neox=neox, rotary_dim=rotary_dim)
            k[db, do] = kk
            v[db, do] = vv
        moved += int(src.numel())
    return moved
