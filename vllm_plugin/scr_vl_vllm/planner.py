"""Turn a mid-context edit into a relocation plan (pure Python, no vLLM, no GPU).

The unit of reuse is a *block*: a contiguous run of tokens that either survives an edit
unchanged or does not. For SCR-VL that is a video segment (`vctx/engine.py:Block`), for a
text CLM it is a prompt span. The planner answers three questions the scheduler needs:

    which new-sequence token ranges  can be filled by copying (and how much to rotate)
    which                            must be prefilled
    how much of the head             is a plain prefix hit

It is a straight port of `Engine.run_scr`'s planning half (`vctx/engine.py`), with the token
arithmetic made explicit (start offsets instead of per-block slice tuples) so it can be
translated to vLLM slot ids.

Position handling
-----------------
Rotation is only legal when a moved block's M-RoPE components all shift by the *same* Δ.
Rather than recompute positions here (model-specific), the caller passes the position arrays
for the old and new sequence, exactly like `vctx/positions.py:uniform_delta`. When positions
are not supplied the planner assumes token-index positions, which is exact for text-only
layouts and for any layout where the positional pattern is index-based.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import torch

__all__ = [
    "Block",
    "Relocation",
    "Plan",
    "make_plan",
    "layout_slices",
    "blocks_from_spans",
]


@dataclass(frozen=True)
class Block:
    """A reusable unit. `key` is a content hash: identical key ⇒ identical tokens AND
    identical internal positional pattern, so only a uniform offset can differ."""
    key: str
    n_tokens: int
    kind: str = "seg"          # "seg" (video) | "text"


@dataclass(frozen=True)
class Relocation:
    """Copy `n` tokens from `src_start` (old sequence) to `dst_start` (new sequence),
    rotating keys by `delta` positions."""
    src_start: int
    dst_start: int
    n: int
    delta: int
    key: str = ""

    @property
    def dst_end(self) -> int:
        return self.dst_start + self.n


@dataclass
class Plan:
    prefix_tokens: int                     # tokens reusable as a plain prefix hit
    relocations: list[Relocation] = field(default_factory=list)
    n_candidates: int = 0
    delta_fail: int = 0
    deltas: list[int] = field(default_factory=list)

    # ---- derived views -------------------------------------------------------
    def relocated_ranges(self) -> list[tuple[int, int]]:
        return [(r.dst_start, r.dst_end) for r in sorted(self.relocations, key=lambda r: r.dst_start)]

    def prefill_spans(self, total_tokens: int) -> list[tuple[int, int]]:
        """Contiguous new-sequence ranges that still need a forward pass."""
        spans, cur = [], self.prefix_tokens
        for lo, hi in self.relocated_ranges():
            if lo < cur:                       # overlap: keep the earlier, drop the later
                lo = cur
            if lo > cur:
                spans.append((cur, lo))
            cur = max(cur, hi)
        if cur < total_tokens:
            spans.append((cur, total_tokens))
        return spans

    def relocated_tokens(self) -> int:
        return sum(r.n for r in self.relocations)

    def describe(self) -> str:
        return (f"prefix={self.prefix_tokens} reloc={len(self.relocations)}"
                f"({self.relocated_tokens()} tok) cand={self.n_candidates}"
                f" delta_fail={self.delta_fail} deltas={sorted(set(self.deltas))}")


def layout_slices(blocks: Sequence[Block]) -> list[tuple[int, int]]:
    """[start, end) token offsets of each block in the concatenated sequence."""
    out, a = [], 0
    for b in blocks:
        out.append((a, a + b.n_tokens))
        a += b.n_tokens
    return out


def _common_prefix(old: Sequence[Block], new: Sequence[Block]) -> int:
    j = 0
    while j < min(len(old), len(new)) and old[j].key == new[j].key:
        j += 1
    return j


def _uniform_delta(old_pos, old_sl, new_pos, new_sl) -> Optional[int]:
    """The single integer Δ with new = old + Δ on every component and every token."""
    o = old_pos[:, old_sl[0]:old_sl[1]]
    n = new_pos[:, new_sl[0]:new_sl[1]]
    if o.shape != n.shape:
        return None
    d = n - o
    d0 = int(d[0, 0])
    if bool((d == d0).all()):
        return d0
    return None


_ORDERS = {
    # largest first: maximizes copied tokens per merge op (same default as vctx)
    "size": lambda i, b: (-b.n_tokens, i),
    "small": lambda i, b: (b.n_tokens, i),
    "early": lambda i, b: (i,),
    "late": lambda i, b: (-i,),
}


def make_plan(
    old_blocks: Sequence[Block],
    new_blocks: Sequence[Block],
    old_pos: Optional[torch.Tensor] = None,
    new_pos: Optional[torch.Tensor] = None,
    K: int = 6,
    order: str = "size",
    protect: int = 0,
    min_tokens: int = 1,
) -> Plan:
    """Plan a rebuild of `new_blocks` from a cached `old_blocks` layout.

    K        at most this many blocks are relocated (the rest get prefilled)
    order    which candidates win when there are more than K  ("size"|"small"|"early"|"late")
    protect  never relocate the last `protect` candidates (they sit closest to the
             question, which attends to them most strongly — same knob as vctx)
    min_tokens  skip relocations shorter than this (a copy that small is not worth it)
    """
    if order not in _ORDERS:
        raise ValueError(f"order must be one of {sorted(_ORDERS)}, got {order!r}")

    j = _common_prefix(old_blocks, new_blocks)
    old_sl, new_sl = layout_slices(old_blocks), layout_slices(new_blocks)
    old_map = {b.key: i for i, b in enumerate(old_blocks)}

    cands = [i for i in range(j, len(new_blocks))
             if new_blocks[i].kind == "seg" and new_blocks[i].key in old_map]
    plan = Plan(prefix_tokens=new_sl[j][0] if j < len(new_sl) else sum(b.n_tokens for b in new_blocks),
                n_candidates=len(cands))

    if protect:
        cands = cands[:-protect] if protect < len(cands) else []

    ranked = sorted(cands, key=lambda i: _ORDERS[order](i, new_blocks[i]))[:K]
    for i in ranked:
        b = new_blocks[i]
        if b.n_tokens < min_tokens:
            continue
        oi = old_map[b.key]
        if oi >= j:                 # keep the source inside the *old* suffix we still hold
            pass                    # allowed: old_map may point anywhere in the old layout
        if old_pos is not None and new_pos is not None:
            d = _uniform_delta(old_pos, old_sl[oi], new_pos, new_sl[i])
            if d is None:
                plan.delta_fail += 1
                continue
        else:
            d = new_sl[i][0] - old_sl[oi][0]
        plan.relocations.append(
            Relocation(src_start=old_sl[oi][0], dst_start=new_sl[i][0],
                       n=b.n_tokens, delta=d, key=b.key))
        plan.deltas.append(d)

    # keep destinations disjoint and ordered; drop overlaps deterministically
    plan.relocations.sort(key=lambda r: r.dst_start)
    kept, last_end = [], -1
    for r in plan.relocations:
        if r.dst_start < last_end:
            continue
        kept.append(r)
        last_end = r.dst_end
    plan.relocations = kept
    return plan


def blocks_from_spans(ids: Sequence[int], spans) -> Optional[list[Block]]:
    """Split a prompt into Blocks from recorded segment boundaries.

    `spans` is a sorted list of (start, end, content_key) in token offsets; anything
    outside them is text, keyed by a content hash so an unchanged question still matches.
    Returns None when there are no spans (nothing to relocate).
    """
    if not spans:
        return None
    ids = list(ids)
    out, cur = [], 0
    for start, end, key in sorted(spans, key=lambda x: x[0]):
        start = max(0, min(start, len(ids)))
        end = max(start, min(end, len(ids)))
        if start > cur:
            out.append(Block("t" + _hash_run(ids[cur:start]), start - cur, "text"))
        n = end - start
        if n > 0:
            out.append(Block(key, n, "seg"))
        cur = max(cur, end)
    if cur < len(ids):
        out.append(Block("t" + _hash_run(ids[cur:]), len(ids) - cur, "text"))
    return out


def _hash_run(tokens) -> str:
    import hashlib
    return hashlib.sha256(str(tuple(tokens)).encode()).hexdigest()[:16]
