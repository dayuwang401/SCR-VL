"""Plan SCR relocations straight from vLLM's multimodal bookkeeping (pure numpy, no vLLM, no GPU).

vLLM knows where every video sits (`mm_features[i].mm_position`), a content hash for it
(`mm_hash`), and the model can produce the exact M-RoPE positions of the whole prompt
(`get_mrope_input_positions`). Together they give everything `vctx/engine.py:run_scr` needs:

    a *unit* is a video item, or the text between two videos (a segment's label, a newline)
    key      video -> mm_hash, text -> hash of its token run
    Δ        new_pos[:, unit] - old_pos[:, same unit], required uniform

Units tile the prompt, so a *stretch* of consecutive units that all survive with one Δ can be
copied by a single operation. Reusing text as well as video is what makes stretches long: without
it every surviving segment is separated by prefilled label tokens, and each gap costs a scheduler
step.

  ext    [0, ext): the exact prefix plus every stretch that continues it, copied before the first
         prefill chunk and reported to vLLM as connector "external" tokens.
  jumps  the remaining stretches: prefill stops at each and num_computed_tokens skips it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

__all__ = ["Item", "Turn", "MMPlan", "plan_turn", "units"]


@dataclass(frozen=True)
class Item:
    key: str          # content hash of the video (vLLM mm_hash / multi_modal_uuids)
    offset: int       # first placeholder token
    length: int       # placeholder tokens


@dataclass(frozen=True)
class Unit:
    kind: str         # "video" | "text"
    key: str
    offset: int
    length: int


@dataclass
class Turn:
    """What a finished request leaves behind for the next turn of its session."""
    token_ids: Sequence[int]
    items: Sequence[Item]
    positions: np.ndarray       # (3, L) M-RoPE positions of the prompt
    units: list = field(init=False, default_factory=list)

    def __post_init__(self):
        self.units = units(self.token_ids, self.items)


def _hash(tokens) -> str:
    return "t" + hashlib.sha256(str(tuple(tokens)).encode()).hexdigest()[:16]


def units(ids: Sequence[int], items: Sequence[Item]) -> list[Unit]:
    """Alternating text / video units that tile [0, len(ids)) exactly."""
    ids = list(ids)
    out, cur = [], 0
    for it in sorted(items, key=lambda x: x.offset):
        if it.offset > cur:
            out.append(Unit("text", _hash(ids[cur:it.offset]), cur, it.offset - cur))
        out.append(Unit("video", it.key, it.offset, it.length))
        cur = it.offset + it.length
    if cur < len(ids):
        out.append(Unit("text", _hash(ids[cur:]), cur, len(ids) - cur))
    return out


@dataclass
class MMPlan:
    ext: int = 0
    jumps: list = field(default_factory=list)       # [(lo, hi)]
    ops: list = field(default_factory=list)         # [(dst, src, n, delta)]
    prefix: int = 0
    n_candidates: int = 0
    n_stretches: int = 0
    delta_fail: int = 0
    dropped_small: int = 0

    def relocated_tokens(self) -> int:
        return sum(n for _, _, n, _ in self.ops) - self.prefix

    def describe(self) -> str:
        return (f"prefix={self.prefix} ext={self.ext} jumps={len(self.jumps)} "
                f"runs={len(self.ops)} reloc={self.relocated_tokens()} tok "
                f"stretches={self.n_stretches} delta_fail={self.delta_fail} "
                f"small={self.dropped_small}")


_ORDERS = {
    "size": lambda s: (-s[2], s[0]),      # largest stretches first
    "small": lambda s: (s[2], s[0]),
    "early": lambda s: (s[0],),
    "late": lambda s: (-s[0],),
}


def _uniform_delta(old_pos: np.ndarray, o: Unit, new_pos: np.ndarray, n: Unit) -> Optional[int]:
    a = old_pos[:, o.offset:o.offset + o.length]
    b = new_pos[:, n.offset:n.offset + n.length]
    if a.shape != b.shape or a.size == 0:
        return None
    d = b - a
    d0 = int(d[0, 0])
    return d0 if bool((d == d0).all()) else None


def plan_turn(old: Turn, new_ids: Sequence[int], new_items: Sequence[Item], new_pos: np.ndarray,
              K: int = 6, order: str = "size", protect: int = 0, min_tokens: int = 64) -> MMPlan:
    """Plan the rebuild of `new_ids` from the cache of `old` (see module docstring).

    K           at most this many copied stretches beyond the external prefix
    order       which stretches win when there are more than K: size | small | early | late
    protect     never relocate the last `protect` candidate stretches (nearest the question)
    min_tokens  drop a standalone stretch shorter than this (a tiny copy is not worth a step)
    """
    if order not in _ORDERS:
        raise ValueError(f"order must be one of {sorted(_ORDERS)}, got {order!r}")
    L = len(new_ids)
    plan = MMPlan()
    old_index = {(u.kind, u.key, u.length): u for u in old.units}

    # maximal stretches: consecutive units, contiguous in both sequences, one Δ
    stretches = []          # [dst, src, n, delta]
    for u in units(new_ids, new_items):
        o = old_index.get((u.kind, u.key, u.length))
        if o is None:
            plan.n_candidates += u.kind == "video"
            continue
        d = _uniform_delta(old.positions, o, new_pos, u)
        if d is None:
            plan.delta_fail += 1
            continue
        s = stretches[-1] if stretches else None
        if s and s[0] + s[2] == u.offset and s[1] + s[2] == o.offset and s[3] == d:
            s[2] += u.length
        else:
            stretches.append([u.offset, o.offset, u.length, d])
    plan.n_stretches = len(stretches)

    # vLLM needs at least one prompt token to prefill, so nothing may be copied past L-1
    if stretches and stretches[-1][0] + stretches[-1][2] > L - 1:
        stretches[-1][2] = L - 1 - stretches[-1][0]
        if stretches[-1][2] <= 0:
            stretches.pop()
        plan.n_stretches = len(stretches)

    # the exact prefix is the Δ=0 stretch that starts the prompt
    prefix = 0
    if stretches and stretches[0][0] == 0 and stretches[0][3] == 0:
        prefix = stretches[0][2]
        del stretches[0]
    plan.prefix = prefix

    # external range: the prefix plus every stretch that continues it, in order
    ext, folded, rest = prefix, [], []
    for s in stretches:
        if s[0] == ext:
            ext += s[2]
            folded.append(s)
        else:
            rest.append(s)
    plan.ext = min(ext, L - 1)

    # everything else: at most K stretches, tiny ones dropped
    if protect:
        rest = rest[:-protect] if protect < len(rest) else []
    keep = []
    for s in sorted(rest, key=_ORDERS[order]):
        if len(keep) >= K:
            break
        if s[2] < min_tokens:
            plan.dropped_small += 1
            continue
        keep.append(s)

    if prefix:
        plan.ops.append((0, 0, prefix, 0))
    plan.ops += [(s[0], s[1], s[2], s[3]) for s in folded]
    plan.ops += [(s[0], s[1], s[2], s[3]) for s in sorted(keep)]
    plan.ops.sort()
    plan.jumps = sorted((s[0], s[0] + s[2]) for s in keep)
    return plan
