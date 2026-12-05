"""SCRScheduler: scheduler side of SCR-VL for vLLM 0.34 (Model Runner V2).

Load with `--scheduler-cls scr_vl_vllm.scheduler.SCRScheduler`. With SCRVL_ENABLED=0 it schedules
exactly like stock vLLM.

A *session* is named by the client, `SamplingParams.extra_args={"scr_session": "<id>"}` (or
`cache_salt`). When a request of a session finishes, its attention blocks are pinned and kept as the
source for the session's next request. Per request (SCR on):

  add_request   compute the prompt's M-RoPE positions with the model's own
                `get_mrope_input_positions`, and plan against the session's last turn
                (mmplan.plan_turn): every video is a segment keyed by vLLM's content hash.
  admission     the common prefix plus relocated segments directly after it are reported as
                connector "external" tokens: vLLM allocates their slots, treats them as computed,
                and the worker fills them before the first forward.
  schedule      relocated segments further in: prefill chunks stop at their start (the seam),
                then the request jumps, num_computed_tokens += n. vLLM never schedules the
                vision encoder for a skipped video, so this also reuses the ViT output.
  meta          (src slots, dst slots, Δ) for every copy due this step, and the new
                num_computed_tokens of each jumped request (the worker must see the jump).
  _free_request pin this request's blocks for the next turn, release the previous turn's.

Every step is wrapped: a planning failure degrades to ordinary prefill, never to a crash.
"""
from __future__ import annotations

import collections
import sys

import numpy as np

from . import config as C
from . import compat, mmplan, schedmath

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec


def _log(msg: str) -> None:
    print(f"[scr] {msg}", file=sys.stderr, flush=True)


def session_of(request):
    sp = getattr(request, "sampling_params", None)
    extra = getattr(sp, "extra_args", None) or {}
    return extra.get("scr_session") or getattr(request, "cache_salt", None)


class _MRoPE:
    """The model's own position function, without building the model."""

    def __init__(self, vllm_config):
        import torch
        from vllm.model_executor.models.registry import ModelRegistry
        mc = vllm_config.model_config
        cls, _ = ModelRegistry.resolve_model_cls(mc.architectures, model_config=mc)
        if not hasattr(cls, "get_mrope_input_positions"):
            raise RuntimeError(f"scr_vl_vllm: {cls.__name__} has no M-RoPE positions")
        obj = cls.__new__(cls)
        torch.nn.Module.__init__(obj)
        obj.config = mc.hf_config
        self.obj, self.name = obj, cls.__name__

    def __call__(self, ids, mm_features) -> np.ndarray:
        pos, _ = self.obj.get_mrope_input_positions(list(ids), list(mm_features))
        return np.asarray(pos, dtype=np.int64)


def video_items(request):
    out = []
    for f in request.mm_features or []:
        if f.modality not in ("video", "image"):
            continue
        out.append(mmplan.Item(f.identifier, int(f.mm_position.offset), int(f.mm_position.length)))
    return sorted(out, key=lambda it: it.offset)


class SCRMixin:
    """Shared implementation; see the module docstring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._scr_report = compat.check(allow_untested=C.ALLOW_UNTESTED)
        self._scr_on = C.ENABLED
        if self._scr_on:
            from .connector import SCRConnector
            if not isinstance(self.connector, SCRConnector):
                raise RuntimeError("SCRVL_ENABLED=1 needs --kv-transfer-config with SCRConnector")
            if self.cache_config.enable_prefix_caching:
                raise RuntimeError("SCR owns KV reuse; start vLLM with --no-enable-prefix-caching")
            if self.scheduler_config.async_scheduling:
                # the scheduler runs ahead of the worker; the jump/copy still happens on the worker
                # in step order, but that ordering has not been validated, so refuse by default
                msg = ("SCR with async scheduling is experimental; pass --no-async-scheduling "
                       "(LLM(..., async_scheduling=False)) or set SCRVL_ALLOW_ASYNC=1 to try it")
                if not C.ALLOW_ASYNC:
                    raise RuntimeError(msg)
                _log("WARNING " + msg)
            self.connector.scheduler = self
        # Ask vLLM to call our seam for every model (not only hybrid ones).
        self.need_mamba_block_aligned_split = True
        self._scr_sessions: "collections.OrderedDict[str, dict]" = collections.OrderedDict()
        self._scr_stats = collections.Counter()
        self._scr_dump_queue: list = []
        non_attn = [g for g, grp in enumerate(self.kv_cache_config.kv_cache_groups)
                    if not isinstance(grp.kv_cache_spec, AttentionSpec)]
        if self._scr_on and non_attn:
            # We would jump the request over the linear-attention layers too but can
            # only relocate the attention groups -> silently wrong output. Refuse.
            raise RuntimeError(
                "scr_vl_vllm: non-attention KV cache groups present "
                f"(group ids {non_attn}); hybrid linear-attention models are not supported")
        self._scr_groups = {
            g: grp.kv_cache_spec.block_size
            for g, grp in enumerate(self.kv_cache_config.kv_cache_groups)
            if isinstance(grp.kv_cache_spec, AttentionSpec)
        }
        self._scr_pos = _MRoPE(self.vllm_config) if self._scr_on else None
        _log(f"scheduler: vLLM {self._scr_report['version']} seam ok={self._scr_report['ok']} "
             f"enabled={self._scr_on} groups={self._scr_groups} "
             f"positions={self._scr_pos.name if self._scr_pos else None}")

    # ------------------------------------------------------------------ planning
    def _scr_plan(self, request):
        """Attach a plan to `request`, or leave it as a normal prefill."""
        request._scr = None
        request._scr_turn = None
        sid = session_of(request)
        if sid is None:
            return
        try:
            ids = list(request.prompt_token_ids)
            items = video_items(request)
            pos = self._scr_pos(ids, request.mm_features or [])
            request._scr_turn = mmplan.Turn(ids, items, pos)
            sess = self._scr_sessions.get(sid)
            if sess is None:
                self._scr_stats["cold"] += 1
                return
            plan = mmplan.plan_turn(sess["turn"], ids, items, pos, K=C.K, order=C.ORDER,
                                    protect=C.PROTECT, min_tokens=C.MIN_TOKENS)
            if not plan.ops:
                self._scr_stats["no_reloc"] += 1
                return
            request._scr = {"plan": plan, "sid": sid, "src": sess["block_ids"],
                            "spans": list(plan.jumps), "bi": 0, "due": [], "ext_sent": False,
                            "total": len(ids)}
            self._scr_stats["planned"] += 1
            _log(f"plan rid={request.request_id} sid={sid} L={len(ids)} {plan.describe()}")
        except Exception as exc:                    # never break serving
            request._scr = None
            self._scr_stats["plan_error"] += 1
            _log(f"plan failed rid={request.request_id}: {type(exc).__name__}: {exc}")

    def add_request(self, request):
        if self._scr_on:
            self._scr_plan(request)
        super().add_request(request)

    def scr_external_tokens(self, request, num_computed_tokens: int) -> int:
        """Called by the connector at admission: tokens [0, ext) are filled by copying.

        Jump spans that start where the external range ends are folded into it: the waiting
        branch cannot jump, and a chunk capped to 0 there would never be admitted."""
        st = getattr(request, "_scr", None)
        if not st or num_computed_tokens != 0 or request.num_computed_tokens != 0:
            return 0
        ext = st["plan"].ext
        while st["bi"] < len(st["spans"]) and st["spans"][st["bi"]][0] == ext:
            lo, hi = st["spans"][st["bi"]]
            if hi >= st["total"]:
                break
            ext = hi
            st["bi"] += 1
        st["ext"] = ext
        return ext

    # ------------------------------------------------------------------ the seam
    def _mamba_block_aligned_split(self, request, num_new_tokens,
                                   num_new_local_computed_tokens=0,
                                   num_external_computed_tokens=0):
        """Cap the chunk at the next relocated span, then fall through to upstream."""
        st = getattr(request, "_scr", None) if self._scr_on else None
        if st is not None and st["spans"]:
            nc = (request.num_computed_tokens + num_new_local_computed_tokens
                  + num_external_computed_tokens)
            capped = schedmath.cap(nc, num_new_tokens, st["spans"][st["bi"]:], st["total"])
            if capped == 0 and nc != request.num_computed_tokens:
                # admission (waiting branch): it cannot jump, and 0 would never be admitted;
                # scr_external_tokens folds such spans into ext, so this is a planning bug
                self._scr_stats["cap_zero_at_admission"] += 1
                _log(f"WARNING cap 0 at admission rid={request.request_id} nc={nc} "
                     f"next={st['spans'][st['bi']]}; dropping the remaining jumps")
                st["spans"] = st["spans"][:st["bi"]]
                capped = num_new_tokens
            if capped != num_new_tokens:
                self._scr_stats["capped"] += 1
                if C.TRACE and self._scr_stats["capped"] <= 20:
                    _log(f"cap rid={request.request_id} nc={nc} want={num_new_tokens} -> {capped} "
                         f"bi={st['bi']} spans={st['spans']} status={request.status.name}")
            num_new_tokens = capped
        if not self.has_mamba_layers:
            return num_new_tokens
        return super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)

    # ------------------------------------------------------------------ the jump
    def schedule(self, *args, **kwargs):
        if self._scr_on:
            try:
                self._scr_relieve()
                self._scr_jump()
            except Exception as exc:
                self._scr_stats["jump_error"] += 1
                _log(f"jump failed: {type(exc).__name__}: {exc}")
        return super().schedule(*args, **kwargs)

    def _scr_pin_budget(self) -> int:
        """Tokens of KV that pinned sessions may hold (never the whole pool)."""
        bs = min(self._scr_groups.values())
        return max(0, int(C.BUDGET_FRAC * self.kv_cache_manager.block_pool.num_gpu_blocks * bs))

    def _scr_pinned(self) -> int:
        return sum(s["tokens"] for s in self._scr_sessions.values())

    def _scr_in_use(self) -> set:
        """Sessions whose blocks are the copy source of a live request (must not be released)."""
        return {st["sid"] for r in self.requests.values()
                if (st := getattr(r, "_scr", None)) and not r.is_finished()}

    def _scr_relieve(self):
        """Pinned sessions are a cache, never a reason to stall: if the head waiting request's
        prompt does not fit in the free blocks, release least-recently-used sessions (except the
        ones live requests copy from) until it does, or none are left."""
        if not self._scr_sessions or not self.waiting:
            return
        req = next(iter(self.waiting), None)
        if req is None:
            return
        pool = self.kv_cache_manager.block_pool
        bs = min(self._scr_groups.values())
        need = -(-req.num_tokens // bs) * len(self._scr_groups) + self.kv_cache_manager.watermark_blocks
        busy = self._scr_in_use()
        for sid in list(self._scr_sessions):
            if pool.get_num_free_blocks() >= need:
                break
            if sid in busy:
                continue
            self._scr_release(self._scr_sessions.pop(sid))
            self._scr_stats["released_for_memory"] += 1

    def _scr_jump(self):
        """Advance num_computed_tokens past every relocated span that starts exactly here."""
        for request in self.running:
            st = getattr(request, "_scr", None)
            if not st:
                continue
            while True:
                step = schedmath.jump(request.num_computed_tokens, st["spans"], st["bi"], st["total"])
                if step is None:
                    break
                n, lo, hi = step
                request.num_computed_tokens += n
                st["bi"] += 1
                st["due"].append((lo, hi))
                self._scr_stats["jumped"] += 1
                self._scr_stats["jumped_tokens"] += n

    def _preempt_request(self, request, *args, **kwargs):
        # recompute from scratch: the plan's copies refer to blocks that are about to be freed
        if getattr(request, "_scr", None):
            request._scr = None
            self._scr_stats["preempted_plan"] += 1
        return super()._preempt_request(request, *args, **kwargs)

    # ------------------------------------------------------------------ meta
    def _scr_slots(self, block_ids, bs, start, n):
        t = np.arange(start, start + n, dtype=np.int64)
        b = np.asarray(block_ids, dtype=np.int64)[t // bs]
        return b * bs + t % bs

    def _scr_emit(self, meta, request, ranges):
        """Copies for the parts of the plan that fall in `ranges` (new-prompt token ranges)."""
        st = request._scr
        dst_ids = self.kv_cache_manager.get_block_ids(request.request_id)
        first = next(iter(self._scr_groups))
        for g, bs in self._scr_groups.items():
            for dst, src, n, d in st["plan"].ops:
                for lo, hi in ranges:
                    a, b = max(dst, lo), min(dst + n, hi)
                    if a >= b:
                        continue
                    s = src + (a - dst)
                    meta.add(g, self._scr_slots(st["src"][g], bs, s, b - a),
                             self._scr_slots(dst_ids[g], bs, a, b - a), d)
                    if g == first:
                        self._scr_stats["copied_tokens"] += b - a

    def _build_kv_connector_meta(self, connector, scheduler_output):
        meta = super()._build_kv_connector_meta(connector, scheduler_output)
        if not self._scr_on or not hasattr(meta, "add"):
            return meta
        if self._scr_dump_queue:
            meta.dump.extend(self._scr_dump_queue[: C.DUMP_BATCH])
            self._scr_dump_queue = self._scr_dump_queue[C.DUMP_BATCH:]
        for rid in scheduler_output.num_scheduled_tokens:
            request = self.requests.get(rid)
            st = getattr(request, "_scr", None)
            if not st:
                continue
            try:
                ranges = []
                if not st["ext_sent"]:
                    st["ext_sent"] = True
                    if st["plan"].ext and request.num_computed_tokens == st["plan"].ext:
                        ranges.append((0, st["plan"].ext))
                if st["due"]:
                    ranges += st["due"]
                    # num_computed_tokens has not been advanced by this step yet
                    meta.sync[rid] = request.num_computed_tokens
                    st["due"] = []
                if ranges:
                    self._scr_emit(meta, request, ranges)
                st["steps"] = st.get("steps", 0) + 1
            except Exception as exc:
                # the scheduler already counts these tokens as computed: fail loudly
                _log(f"meta failed rid={rid}: {type(exc).__name__}: {exc}")
                raise
        return meta

    # ------------------------------------------------------------------ sessions
    def _free_request(self, *args, **kwargs):
        request = args[0] if args else kwargs.get("request")
        if self._scr_on:
            try:
                self._scr_remember(request)
            except Exception as exc:
                _log(f"remember failed: {type(exc).__name__}: {exc}")
        return super()._free_request(*args, **kwargs)

    def _scr_release(self, sess):
        blocks = [b for g in sess["blocks"].values() for b in g]
        if blocks:
            self.kv_cache_manager.block_pool.free_blocks(blocks)

    def _scr_remember(self, request):
        """Keep this request's blocks alive as the next turn's source buffer."""
        turn = getattr(request, "_scr_turn", None)
        sid = session_of(request)
        if request is None or turn is None or sid is None:
            return
        st = getattr(request, "_scr", None)
        L = len(turn.token_ids)
        copied = (st.get("ext", 0) + sum(h - l for l, h in st["spans"][:st["bi"]]
                                          if l >= st.get("ext", 0))) if st else 0
        _log(f"done rid={request.request_id} sid={sid} prompt={L} copied={copied} "
             f"steps={(st or {}).get('steps', 0)} "
             f"prefilled={L - copied} sessions={len(self._scr_sessions)} "
             f"free_blocks={self.kv_cache_manager.block_pool.get_num_free_blocks()} "
             f"stats={dict(self._scr_stats)}")
        if request.num_computed_tokens < L:     # aborted before the prompt was in the cache
            return
        if L > C.SIDE_TOKENS:
            # pinning a whole 32K+ turn crowds out the live batch for the sake of one session
            self._scr_stats["not_pinned_too_long"] += 1
            _log(f"not pinning sid={sid}: prompt {L} > SCRVL_SIDE_TOKENS {C.SIDE_TOKENS}")
            return
        coord = self.kv_cache_manager.coordinator
        held, ids = {}, {}
        for g in self._scr_groups:
            blocks = list(coord.single_type_managers[g].req_to_blocks.get(request.request_id, []))
            for b in blocks:
                if not b.is_null:
                    b.ref_cnt += 1
            held[g] = [b for b in blocks if not b.is_null]
            ids[g] = [b.block_id for b in blocks]
        old = self._scr_sessions.pop(sid, None)
        if old is not None:
            self._scr_release(old)
        self._scr_sessions[sid] = {"turn": turn, "blocks": held, "block_ids": ids, "tokens": L}
        if C.DUMP:
            import os
            out = os.path.join(C.DUMP_DIR, f"{sid}.npz")
            self._scr_dump_queue.append((sid, {g: list(ids[g]) for g in ids}, L, out))
        busy = self._scr_in_use()
        budget = self._scr_pin_budget()
        while self._scr_sessions and (len(self._scr_sessions) > C.MAX_SESSIONS
                                      or self._scr_pinned() > budget):
            victim = next((k for k in self._scr_sessions if k not in busy), None)
            if victim is None:
                break                      # everything is being copied from: memory, not a leak
            self._scr_release(self._scr_sessions.pop(victim))
            self._scr_stats["evicted_session"] += 1
        _log(f"pin sid={sid} budget={budget} pinned={self._scr_pinned()} "
             f"sessions={len(self._scr_sessions)}")


class SCRScheduler(SCRMixin, Scheduler):
    pass
