"""Record / synthesize infra edit traces. Called by `python -m vctx.cli trace`; see docs/infra/EVAL.md."""
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.bench.datasets import initial_segments, load_task   # noqa: E402
from vctx.infra import traces as T                            # noqa: E402
from vctx.runtime import ROOT                                 # noqa: E402


def build(task, mode, spec, init_frames=8, limit=0, log=print):
    """Returns (records, needs_model). The v0 pattern needs the model; synthetic patterns do not."""
    name, kw = T.parse_pattern(spec)
    items, banks, sizes, durs = load_task(task, mode)
    if limit:
        items = items[:limit]
    recs, pending = [], []
    for it in items:
        old = initial_segments(task, it, durs, init_frames)
        if name == "v0":
            pending.append((it, old))
        else:
            new, sel = T.synth(name, old, **kw)
            recs.append(T.make_record(task, mode, it, old, new, spec, sel))
    return recs, pending, (banks, sizes, durs), items


def record_v0(pending, task, mode, spec, banks, sizes, log=print):
    """Run the frozen v0 policy once per item and store what it actually selected."""
    from vctx.edit import INFRA_TRACK_POLICY, EditContext, make_policy
    from vctx.runtime import N_SEGMENTS, build_blocks, load_model, make_engine
    model, proc = load_model("cuda:0")
    eng = make_engine(model, proc, banks, sizes)
    pol = make_policy(INFRA_TRACK_POLICY)
    out = []
    for it, old in pending:
        eng.vitcache.clear()
        st0, _, _ = eng.run_full(build_blocks(eng, old, it), store_vit=True)
        ctx = EditContext(task, it["question"], it["options"], old, N_SEGMENTS,
                          generate=lambda p, max_new=24: eng.generate(st0, p, max_new),
                          think=lambda p, max_think=1024, then="", max_after=24:
                          eng.generate(st0, p + then, max_after))
        dec = pol.edit(ctx)
        out.append(T.make_record(task, mode, it, old, dec.segments, spec, dec.selection,
                                 {"parse_ok": dec.parse_ok, "trace": dec.trace,
                                  "model": os.path.basename(os.environ.get("VCTX_MODEL", "").rstrip("/"))}))
        log(f"  {it['id']} -> {dec.selection}")
        del st0
    return out


def main(task, mode, spec, init_frames=8, limit=0, log=print):
    recs, pending, (banks, sizes, durs), items = build(task, mode, spec, init_frames, limit, log)
    model_tag = None
    if pending:
        model_tag = os.path.basename(os.environ.get("VCTX_MODEL", "model").rstrip("/"))
        recs += record_v0(pending, task, mode, spec, banks, sizes, log)
    recs.sort(key=lambda r: r["id"])
    p = T.write(T.trace_path(ROOT, task, mode, spec, model_tag), recs)
    log(f"wrote {len(recs)} traces -> {p}")
    return p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--init-frames", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    main(a.task, a.mode, a.pattern, a.init_frames, a.limit)
