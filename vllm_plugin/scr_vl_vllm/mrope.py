"""M-RoPE re-rotation of cached keys, for SCR-VL on vLLM.

Why this file exists
--------------------
vLLM stores K *after* RoPE. To reuse a cached span at a new position we must apply the
extra rotation, not recompute it:

    R(p + Δ) k = R(Δ) R(p) k        (rotations compose)

Qwen2.5-VL / Qwen3-VL use M-RoPE: a 3-component position (t, h, w) selects a different
frequency chunk for different head dims via `mrope_section`. That looks like it needs a
3-way rotation. It does not, as long as the three components share one offset:

    Δt = Δh = Δw = Δ   ⇒   freqs[i] = Δ·θ_i for every component
                       ⇒   every section rotates by the same angle
                       ⇒   M-RoPE rotation collapses to a plain 1-D rotation by Δ

That precondition is exactly what `uniform_delta` already enforces in `vctx/positions.py`
(a segment moved as a whole shifts t/h/w equally, because each segment is its own block).
So on the video path we can use the fast 1-D kernel; `mrope_rerotate_` is kept general and
is only used by tests or by a future non-uniform relocation.

Layout note: vLLM's KV tensor is [num_blocks, block_size, num_kv_heads, head_size]; every
function here operates on the last axis and is agnostic to the leading dims.
"""
from __future__ import annotations

import math

import torch

__all__ = [
    "rotate_half",
    "inv_freq_1d",
    "rerotate_keys_",
    "rotation_cos_sin",
    "rotate_with_",
    "mrope_rerotate_keys_",
    "build_mrope_cos_sin",
]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Half-split rotation used by Qwen2.5-VL / Qwen3-VL (`apply_multimodal_rotary_pos_emb`)."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def inv_freq_1d(dim: int, base: float = 10000.0, device=None, dtype=torch.float32) -> torch.Tensor:
    """θ_i = base^(-2i/dim), i = 0..dim/2-1. `dim` is the rotary dimension (pairs*2)."""
    if dim % 2:
        raise ValueError(f"rotary dim must be even, got {dim}")
    exp = torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim
    return (1.0 / (base ** exp)).to(dtype)


def rerotate_keys_(
    k: torch.Tensor,
    delta: torch.Tensor,
    inv_freq: torch.Tensor,
    neox: bool = True,
    rotary_dim: int | None = None,
) -> torch.Tensor:
    """Rotate post-RoPE keys by `delta` more positions, in place.

    k       : (..., head_size) or (n, heads, head_size); modified in place
    delta   : scalar or (n,) integer offsets, broadcast against k's leading dims
    neox    : True  -> half-split layout (Qwen family)
              False -> interleaved pairs (GPT-J style)
    Computed in fp32/fp64 then cast back to the cache dtype.
    """
    if rotary_dim is None:
        rotary_dim = k.shape[-1]
    if rotary_dim > k.shape[-1]:
        raise ValueError(f"rotary_dim {rotary_dim} > head_size {k.shape[-1]}")

    # accumulate in fp64 when the input is fp64 (tests / exactness checks),
    # otherwise in fp32 (production: the cache is bf16/fp16, fp32 is plenty)
    acc = torch.float64 if k.dtype == torch.float64 else torch.float32

    cos, sin = rotation_cos_sin(delta, inv_freq, acc)
    return rotate_with_(k, cos, sin, neox=neox, rotary_dim=rotary_dim)


def rotation_cos_sin(delta, inv_freq: torch.Tensor, acc=torch.float32):
    """cos/sin of Δ·θ: shape (dim/2,) for a scalar Δ, (n, 1, dim/2) for per-token Δ.

    Depends only on Δ, so callers moving the same rows in every layer compute it once."""
    if isinstance(delta, torch.Tensor):
        d = delta.to(torch.float64)
        if d.dim() == 0:
            ang = d * inv_freq.double()
            return ang.cos().to(acc), ang.sin().to(acc)
        d = d.reshape(-1)
        ang = d[:, None].double() * inv_freq.double()[None, :]
        return (ang.cos().to(acc).view(-1, 1, inv_freq.numel()),
                ang.sin().to(acc).view(-1, 1, inv_freq.numel()))
    ang = float(delta) * inv_freq.double()
    return ang.cos().to(acc), ang.sin().to(acc)


def rotate_with_(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, neox: bool = True,
                 rotary_dim: int | None = None) -> torch.Tensor:
    """Apply a precomputed rotation (see `rotation_cos_sin`) to post-RoPE keys, in place."""
    if rotary_dim is None:
        rotary_dim = k.shape[-1]
    acc = cos.dtype
    x = k[..., :rotary_dim]
    xf = x.to(acc)
    if neox:
        half = rotary_dim // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
    else:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        c = cos.reshape(-1, 1) if cos.dim() == 1 else cos
        s = sin.reshape(-1, 1) if sin.dim() == 1 else sin
        out = torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)
    k[..., :rotary_dim] = out.to(k.dtype)
    return k


def build_mrope_cos_sin(
    inv_freq: torch.Tensor,
    delta3,
    mrope_section=(16, 24, 24),
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin of shape (head_dim,) for a (Δt, Δh, Δw) shift, laid out the way
    Qwen's `apply_multimodal_rotary_pos_emb` lays it out, i.e. per-section
    component `i % 3` after `cat(freqs, freqs)`.

    Mirrors `vctx/kvops.py:mrope_cos_sin`; kept for reference and for the
    non-uniform-Δ tests. On the uniform path you do not need it.
    """
    if sum(mrope_section) * 2 != inv_freq.numel() * 2:
        raise ValueError(
            f"mrope_section {tuple(mrope_section)} sums to {sum(mrope_section)}, "
            f"expected head_dim/2 = {inv_freq.numel()} (head_dim {inv_freq.numel() * 2})")
    d = torch.tensor(delta3, dtype=torch.float64, device=inv_freq.device).view(3, 1)
    freqs = d * inv_freq.double().view(1, -1)          # (3, dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)            # (3, dim)
    cos, sin = emb.cos(), emb.sin()
    sec = list(mrope_section) * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(sec, dim=-1))], dim=-1)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(sec, dim=-1))], dim=-1)
    return cos, sin  # fp64; callers cast to their accumulation dtype


def mrope_rerotate_keys_(
    k: torch.Tensor,
    delta3,
    inv_freq: torch.Tensor,
    mrope_section=(16, 24, 24),
) -> torch.Tensor:
    """General M-RoPE re-rotation with possibly non-uniform (Δt, Δh, Δw), in place.

    Assumes the half-split layout used by Qwen2.5-VL/Qwen3-VL.
    """
    acc = torch.float64 if k.dtype == torch.float64 else torch.float32
    cos, sin = build_mrope_cos_sin(inv_freq, delta3, mrope_section)
    cos, sin = cos.to(acc), sin.to(acc)
    x = k.to(acc)
    out = x * cos + rotate_half(x) * sin
    k.copy_(out.to(k.dtype))
    return k
