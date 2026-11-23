"""Edit traces: a frozen list of (context before, context after) pairs that every rebuilder is replayed on.

Why traces: the edit policy involves model generation, so rerunning it per rebuilder would both cost time and let
policy randomness leak into infra numbers. A trace is recorded **once** with the frozen policy (or synthesized
deterministically) and then replayed, so every rebuilder sees byte-identical edits.

Patterns:
  v0                 the frozen edit policy (needs the model; records what it actually selected)
  tail:n=            delete the last n segments            -> nothing moves (Delta = 0); sanity case
  delete_even:n=     delete n even-numbered segments       -> survivors move, no new tokens
  delete_front:n=    delete segments 2..n+1                -> every survivor moves by the same large Delta
  densify:k=,f=      densify k middle segments to f frames -> survivors move forward (Delta > 0) + new tokens
  mixed:k=,n=        densify k and delete n                -> the v0-like case, but deterministic
  shuffle:seed=      reorder segments                      -> moves in both directions, non-monotonic
"""
import json
import os
import random
from dataclasses import asdict, replace

from ..segments import Needle, Segment

PATTERNS = ("v0", "tail", "delete_even", "delete_front", "densify", "mixed", "shuffle")


def seg_to_json(s: Segment):
    d = asdict(s)
    d["needle"] = asdict(s.needle) if s.needle else None
    return d


def seg_from_json(d):
    d = dict(d)
    n = d.pop("needle")
    if n:
        n = dict(n)
        n["bg"], n["fg"] = tuple(n["bg"]), tuple(n["fg"])   # JSON gives lists; render_needle keys a dict on them
    return Segment(needle=Needle(**n) if n else None, **d)


def parse_pattern(spec):
    name, _, args = spec.partition(":")
    kw = {}
    for kv in filter(None, args.split(",")):
        k, _, v = kv.partition("=")
        kw[k] = int(v)
    if name not in PATTERNS:
        raise KeyError(f"unknown pattern {name!r}; known: {PATTERNS}")
    return name, kw


def synth(name, segs, **kw):
    """Deterministic edited segment list. Returns (new_segments, selection) or None if not applicable."""
    n = len(segs)
    if name == "tail":
        k = kw.get("n", 1)
        return segs[:n - k], []
    if name == "delete_even":
        k = kw.get("n", 8)
        drop = [s.seg_id for s in segs if s.seg_id % 2 == 0][:k]
        return [s for s in segs if s.seg_id not in drop], []
    if name == "delete_front":
        k = kw.get("n", 8)
        return [segs[0]] + segs[1 + k:], []
    if name == "densify":
        k, f = kw.get("k", 2), kw.get("f", 32)
        mid = n // 2
        pick = list(range(mid, mid + k))
        return [replace(s, n_frames=f) if i in pick else s for i, s in enumerate(segs)], [segs[i].seg_id for i in pick]
    if name == "mixed":
        k, dn, f = kw.get("k", 2), kw.get("n", 8), kw.get("f", 32)
        mid = n // 2
        pick = {segs[i].seg_id for i in range(mid, mid + k)}
        drop = [s.seg_id for s in segs if s.seg_id % 2 == 0 and s.seg_id not in pick][:dn]
        return [replace(s, n_frames=f) if s.seg_id in pick else s for s in segs if s.seg_id not in drop], sorted(pick)
    if name == "shuffle":
        out = segs[1:]
        random.Random(kw.get("seed", 0)).shuffle(out)
        return [segs[0]] + out, []
    raise KeyError(name)


def trace_path(root, task, mode, spec, model=None):
    tag = spec.replace(":", "_").replace(",", "_").replace("=", "")
    name = f"{task}_{mode}_{tag}" + (f"_{model}" if model else "") + ".jsonl"
    return os.path.join(root, "results", "traces", name)


def write(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return path


def load(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    for r in recs:
        r["old"] = [seg_from_json(x) for x in r["old"]]
        r["new"] = [seg_from_json(x) for x in r["new"]]
    return recs


def make_record(task, mode, item, old_segs, new_segs, pattern, selection, extra=None):
    return {"id": item["id"], "task": task, "mode": mode, "pattern": pattern, "selection": list(selection),
            "old": [seg_to_json(s) for s in old_segs], "new": [seg_to_json(s) for s in new_segs],
            **(extra or {})}
