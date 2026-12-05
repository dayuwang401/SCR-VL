"""SCRConnector: worker side of SCR-VL for vLLM 0.34 (Model Runner V2).

The connector is vLLM's supported channel from the scheduler to the workers. Per step the scheduler
attaches (group, src slots, dst slots, Δ) for every relocation due, and the new num_computed_tokens
of every request that jumped over a mid-prompt span (`sync`).

Both must take effect *before* the step's inputs are built: Model Runner V2 derives positions and
input ids from its own GPU copy of num_computed_tokens, which the scheduler cannot reach, and it may
call `start_load_kv` only after the forward. So `install_worker_hook` wraps
`GPUModelRunner.update_requests` (the last step before inputs are prepared, on the same stream) and
does both there. `start_load_kv` is then a no-op.

    --kv-transfer-config '{"kv_connector":"SCRConnector",
                           "kv_connector_module_path":"scr_vl_vllm.connector",
                           "kv_role":"kv_both"}'
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import config as C
from .kvcopy import KVCopyOp, apply_relocations, _split_kv

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, SupportsHMA)


def _log(msg: str) -> None:
    print(f"[scr] {msg}", file=sys.stderr, flush=True)


@dataclass
class SCRMeta(KVConnectorMetadata):
    # (kv cache group id, src slots, dst slots, delta)
    ops: list = field(default_factory=list)
    # request id -> num_computed_tokens the worker must adopt before building inputs
    sync: dict = field(default_factory=dict)
    # (sid, {gid: block_ids_array}, n_tokens) — worker gathers and saves npz
    dump: list = field(default_factory=list)

    def add(self, gid: int, src, dst, delta) -> None:
        self.ops.append((int(gid), np.asarray(src, np.int64), np.asarray(dst, np.int64), int(delta)))


def find_rotary(head_size: int | None = None):
    """Locate the model's rotary embedding through vLLM's get_rope() instance cache."""
    from vllm.model_executor.layers import rotary_embedding as re_mod
    cands = []
    for r in list(getattr(re_mod, "_ROPE_DICT", {}).values()):
        if head_size is not None and getattr(r, "head_size", None) != head_size:
            continue
        if all(r is not c for c in cands):
            cands.append(r)
    if not cands:
        return None
    sig = {(type(c).__name__, c.rotary_dim, float(c.base), bool(c.is_neox_style)) for c in cands}
    if len(sig) != 1:
        raise RuntimeError(f"scr_vl_vllm: several distinct rotary embeddings {sig}")
    return cands[0]


def rotary_inv_freq(rot) -> tuple[torch.Tensor, float]:
    """Inverse frequencies the model actually uses, validated against its cos/sin cache.

    Under uniform Δ every M-RoPE section rotates pair i by Δ·θ_i, so the 1-D θ is all we need,
    whatever the section layout (Qwen2.5-VL chunked or Qwen3-VL interleaved).
    """
    inv = rot._compute_inv_freq(rot.base).double().cpu()
    cache = rot.cos_sin_cache.detach().float().cpu()
    rd2 = rot.rotary_dim // 2
    pos = torch.tensor([0, 1, 7, 100, 1000, min(30000, cache.shape[0] - 1)], dtype=torch.float64)
    cos = torch.cos(pos[:, None] * inv[None, :]).float()
    err = (cache[pos.long(), :rd2] - cos).abs().max().item()
    if err > 2e-2:      # bf16 cache: ~4e-3
        raise RuntimeError(f"scr_vl_vllm: inv_freq does not reproduce cos_sin_cache (err {err:.3g})")
    return inv, err


_ACTIVE: "SCRConnector | None" = None


def install_worker_hook() -> None:
    """Run SCR's per-step work between `update_requests` and `prepare_inputs` (idempotent)."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    if getattr(GPUModelRunner.update_requests, "_scr_hooked", False):
        return
    orig = GPUModelRunner.update_requests

    def update_requests(self, scheduler_output):
        orig(self, scheduler_output)
        conn = _ACTIVE
        meta = getattr(scheduler_output, "kv_connector_metadata", None)
        if conn is not None and isinstance(meta, SCRMeta) and (meta.ops or meta.sync or meta.dump):
            conn.apply(self, meta)

    update_requests._scr_hooked = True
    GPUModelRunner.update_requests = update_requests


class SCRConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        self.scheduler = None          # set by SCRScheduler on the scheduler side
        self._layers: dict[int, list] = {}
        self._head: dict[int, int] = {}
        self._block_size: dict[int, int] = {}
        self._rot = None
        self._inv = None
        self.n_ops = 0
        self.n_tokens = 0

    # ------------------------------------------------------------------ worker
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        global _ACTIVE
        from vllm.v1.kv_cache_interface import AttentionSpec

        cfg = self._kv_cache_config
        self._layers = {}
        for gid, grp in enumerate(cfg.kv_cache_groups):
            spec = grp.kv_cache_spec
            if not isinstance(spec, AttentionSpec):
                raise RuntimeError(
                    f"scr_vl_vllm: kv group {gid} is not attention-based; "
                    "hybrid linear-attention models are not supported")
            if getattr(spec, "head_size_v", None) not in (None, spec.head_size):
                raise RuntimeError(
                    f"scr_vl_vllm: kv group {gid} has head_size_v != head_size (MLA); "
                    "the [B,H,N,Dk+Dv] layout assumption breaks")
            self._layers[gid] = [kv_caches[name] for name in grp.layer_names]
            self._head[gid] = spec.head_size
            self._block_size[gid] = spec.block_size
        if not self._layers:
            _log("worker: no attention groups found; SCR disabled")
            return
        g0 = next(iter(self._layers))
        view = self._layers[g0][0]
        k, v = _split_kv(view, self._head[g0])
        if k.shape[1] != self._block_size[g0] or k.shape[-1] != self._head[g0]:
            raise RuntimeError(f"scr_vl_vllm: unexpected kv view {tuple(view.shape)} "
                               f"(block {self._block_size[g0]}, head {self._head[g0]})")
        self._rot = find_rotary(self._head[g0])
        if self._rot is None:
            raise RuntimeError("scr_vl_vllm: rotary embedding not found")
        self._inv, err = rotary_inv_freq(self._rot)
        self._inv = self._inv.to(view.device)
        _ACTIVE = self
        install_worker_hook()
        _log(f"worker: groups={ {g: len(v) for g, v in self._layers.items()} } "
             f"kv={tuple(view.shape)} {view.dtype} block={self._block_size[g0]} "
             f"rotary={type(self._rot).__name__} rotary_dim={self._rot.rotary_dim} "
             f"head={self._head[g0]} neox={self._rot.is_neox_style} base={self._rot.base} "
             f"inv_freq_err={err:.2e}")

    @torch.inference_mode()
    def apply(self, runner, meta: SCRMeta) -> None:
        """Adopt jumped num_computed_tokens, then copy + re-rotate. Called from the runner hook."""
        if meta.sync:
            rs = runner.req_states
            for rid, n in meta.sync.items():
                idx = rs.req_id_to_index[rid]
                rs.num_computed_tokens_np[idx] = n
                rs.num_computed_prefill_tokens[idx] = min(n, int(rs.prefill_len.np[idx]))
                rs.num_computed_tokens.gpu[idx] = n
        if meta.dump:
            self._dump_sessions(meta.dump)
        if not meta.ops:
            return
        t0 = time.perf_counter() if C.TRACE else 0.0
        verify = []
        if C.VERIFY:
            for gid, src, dst, delta in meta.ops:
                if delta:
                    verify.append((gid, src, dst, delta, self._gather_k(gid, src).clone()))
        # one gather/rotate/scatter per layer for all of this step's copies (sources are the
        # session's pinned blocks, destinations this request's fresh blocks: never overlapping)
        by_group: dict[int, list] = {}
        for gid, src, dst, delta in meta.ops:
            by_group.setdefault(gid, []).append((src, dst, np.full(len(src), delta, np.int64)))
        for gid, parts in by_group.items():
            src, dst, delta = (torch.from_numpy(np.concatenate(x)) for x in zip(*parts))
            moved = apply_relocations(
                self._layers[gid], [KVCopyOp(src, dst, delta)],
                self._inv, rotary_dim=self._rot.rotary_dim, neox=self._rot.is_neox_style,
                block_size=self._block_size[gid], rotate=C.ROTATE, head_size=self._head[gid])
            self.n_ops += len(parts)
            self.n_tokens += moved
        for args in verify:
            self._verify(*args)
        if C.TRACE:
            torch.cuda.synchronize()
            _log(f"apply ops={len(meta.ops)} sync={len(meta.sync)} "
                 f"ms={1000 * (time.perf_counter() - t0):.2f}")

    def _dump_sessions(self, dump_list) -> None:
        """Gather KV rows from pinned block tables to /tmp npz for fidelity comparison.

        Each entry in dump_list is (sid, {gid: [block_ids]}, n_tokens, out_path).
        We gather min(n_tokens, DUMP_TOKENS) token slots from every group and layer,
        pack them as {f"g{gid}_l{li}_k": ..., "g{gid}_l{li}_v": ...} arrays of shape
        (n, n_kv_heads, head_size), and write one npz per session.
        """
        import os
        from . import config as C  # re-import to pick up module-level DUMP_TOKENS
        for sid, block_ids_by_gid, n_tokens, out_path in dump_list:
            try:
                n = min(n_tokens, C.DUMP_TOKENS)
                arrs = {}
                for gid, bid_list in block_ids_by_gid.items():
                    bs = self._block_size[gid]
                    slots = torch.arange(n, device=self._layers[gid][0].device)
                    # map token index -> (block, offset)
                    blk_ids = torch.tensor(bid_list, device=slots.device, dtype=torch.long)
                    b_idx = torch.div(slots, bs, rounding_mode="floor")
                    o_idx = slots % bs
                    # clamp in case session was shorter than n (shouldn't happen but be safe)
                    b_idx = b_idx.clamp(max=len(blk_ids) - 1)
                    real_b = blk_ids[b_idx]
                    for li, t in enumerate(self._layers[gid]):
                        k, v = _split_kv(t, self._head[gid])
                        # k: [num_blocks, block_size, n_kv_heads, head_size]
                        kk = k[real_b, o_idx].cpu().float().numpy()   # (n, H, D)
                        vv = v[real_b, o_idx].cpu().float().numpy()
                        arrs[f"g{gid}_l{li}_k"] = kk
                        arrs[f"g{gid}_l{li}_v"] = vv
                os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
                np.savez_compressed(out_path, n_tokens=np.array(n), **arrs)
                _log(f"dump sid={sid} n={n} layers={len(self._layers.get(0,[]))} -> {out_path}")
            except Exception as exc:
                _log(f"dump failed sid={sid}: {type(exc).__name__}: {exc}")

    def _gather_k(self, gid, slots):
        k, _ = _split_kv(self._layers[gid][0], self._head[gid])
        s = torch.from_numpy(slots).to(k.device)
        bs = self._block_size[gid]
        return k[torch.div(s, bs, rounding_mode="floor"), s % bs]

    def _verify(self, gid, src, dst, delta, k_src):
        """Layer 0: destination keys must equal R(Δ)·source keys (one bf16 rounding)."""
        from .mrope import rerotate_keys_
        got = self._gather_k(gid, dst).float()
        exp = k_src.float()
        rerotate_keys_(exp, torch.tensor(float(delta), device=exp.device), self._inv,
                       neox=self._rot.is_neox_style, rotary_dim=self._rot.rotary_dim)
        err = (got - exp).abs().max().item()
        rel = ((got - exp).norm() / exp.norm().clamp_min(1e-12)).item()
        _log(f"verify gid={gid} tokens={len(src)} delta={delta} max_err={err:.3e} rel={rel:.2e} "
             f"{'FAIL' if rel > 1e-2 else 'ok'}")

    def start_load_kv(self, forward_context, **kwargs):
        return          # done in the runner hook, before inputs are built

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None:
        return

    def wait_for_save(self):
        return

    # ---------------------------------------------------------------- scheduler side
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self.scheduler is None:
            return 0, False
        return self.scheduler.scr_external_tokens(request, num_computed_tokens), False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return

    def build_connector_meta(self, scheduler_output):
        return SCRMeta()

    def request_finished(self, request, block_ids):
        return False, None

    def request_finished_all_groups(self, request, block_ids):
        return False, None
