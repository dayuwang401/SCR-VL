"""The original vctx HF engine (transformers) on exactly the cases of bench_speedup.py.

Same films, segments (make_segments with the same offsets), same apply_edit selections, same
question text. Per case: run_full(turn 1, stores ViT outputs) -> turn-2 rebuilds timed by the
engine itself (st["latency"]: ViT incl. CPU preprocessing + LLM prefill, cuda-synchronized).
Run with the vctx venv:  source env.sh (repo root)
"""
import argparse
import json
import os
import statistics as stat
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--Ks", default="6,12,32")
    ap.add_argument("--out", default="runs/bench_hf.jsonl")
    a = ap.parse_args()

    from vctx.runtime import load_model, load_banks, make_engine, SYS, INTRO, N_SEGMENTS, ATTN
    from vctx.segments import make_segments
    from vctx.policy import apply_edit

    model, proc = load_model("cuda:0")
    banks, sizes, durs = load_banks(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data/bank"))
    eng = make_engine(model, proc, banks, sizes)
    films = sorted(banks)
    question = ("Question: What is the main subject of this film excerpt?\nOptions:\nA. people\n"
                "B. animals\nC. landscape\nD. text\n")

    def blocks(segs):
        return ([eng.text_block(SYS + INTRO.format(n=N_SEGMENTS))] + [eng.seg_block(s) for s in segs]
                + [eng.text_block(question)])

    Ks = [int(k) for k in a.Ks.split(",")]
    rows = []
    for i in range(-a.warmup, a.cases):
        j = i + a.warmup
        film = films[j % len(films)]
        dur = min(1800.0, durs[film] - 60)
        segs = make_segments(film, 30.0 + 7 * j, dur, 32, 8)
        sel = [(3 + 7 * j) % 30 + 1, (17 + 5 * j) % 30 + 1, (26 + 3 * j) % 30 + 1][: 1 + j % 3]
        edited = apply_edit(segs, sel, dense_frames=16)
        eng.vitcache.clear()
        b1, b2 = blocks(segs), blocks(edited)
        st1, _, s1 = eng.run_full(b1, store_vit=True)
        row = {"arm": "hf_" + ATTN, "case": i, "film": film, "sel": sel,
               "turn1": s1["latency"], "L2": sum(len(b.ids) for b in b2)}
        _, lg, s = eng.run_full(b2)                      # no ViT cache: the true recompute
        row["full"], ref = s["latency"], int(lg.argmax())
        _, lg, s = eng.run_prefix(st1, b2)
        row["prefix"] = s["latency"]
        for K in Ks:
            _, lg, s = eng.run_scr(st1, b2, K=K, r=0)
            row[f"scr{K}"] = s["latency"]
            row[f"scr{K}_agree"] = int(lg.argmax()) == ref
        del st1
        import torch; torch.cuda.empty_cache()
        if i >= 0:
            rows.append(row)
        print("ROW" if i >= 0 else "WARMUP", json.dumps(row), flush=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    keys = ["full", "prefix"] + [f"scr{K}" for K in Ks]
    print("SUMMARY", rows[0]["arm"], " ".join(f"{k}={stat.median(r[k] for r in rows):.3f}" for k in keys),
          flush=True)


if __name__ == "__main__":
    main()
