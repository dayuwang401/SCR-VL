"""edit-append control: keep the initial context untouched and append the densified segments right before the question
(no mid-context edit, so exact prefix reuse covers every original segment). Same questions/selection rule as run_vniah.

source env.sh; CUDA_VISIBLE_DEVICES=i $PY scripts/run_append.py --shard i --num-shards 5
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_vniah import answer, compare, slim  # noqa: E402
from vctx.policy import DENSE_FRAMES, INIT_FRAMES, oracle_selection, parse_selection  # noqa: E402
from vctx.runtime import (make_engine, ANSWER_PROMPT, INTRO, LOC_PROMPT, N_SEGMENTS, ROOT, SYS, done_ids, load_banks,  # noqa: E402
                          load_model, option_ids, question_text, write_jsonl)
from vctx.segments import make_segments  # noqa: E402
from vctx.tasks.vniah import make_samples  # noqa: E402


def append_blocks(eng, segs, sel, s):
    sel = set(sel)
    dense = [replace(x, n_frames=DENSE_FRAMES) for x in segs if x.seg_id in sel]
    return ([eng.text_block(SYS + INTRO.format(n=N_SEGMENTS))] + [eng.seg_block(x) for x in segs]
            + [eng.text_block("Re-sampled at a higher frame rate:\n")] + [eng.seg_block(x) for x in dense]
            + [eng.text_block(question_text(s)), eng.text_block(ANSWER_PROMPT)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)  # split one shard over several GPUs (same output file)
    ap.add_argument("--num-sub", type=int, default=1)
    ap.add_argument("--n-per-cell", type=int, default=80)
    ap.add_argument("--tag", default="append")
    args = ap.parse_args()
    torch.manual_seed(0)
    out = os.path.join(ROOT, f"results/{args.tag}_shard{args.shard}.jsonl")
    import glob
    done = set()  # across all shard files, so a different shard count never repeats a question
    for f in glob.glob(os.path.join(ROOT, f"results/{args.tag}_shard*.jsonl")):
        done |= done_ids(f)
    banks, sizes, durs = load_banks()
    samples = make_samples(durs, args.n_per_cell, seed=0)
    mine = [(i, s) for i, s in enumerate(samples) if i % args.num_shards == args.shard and s["id"] not in done]
    mine = mine[args.sub::args.num_sub]
    print(f"shard {args.shard}: {len(mine)} todo", flush=True)
    if not mine:
        return
    model, proc = load_model("cuda:0")
    tok = proc.tokenizer
    eng = make_engine(model, proc, banks, sizes)
    oid = option_ids(tok)
    warm = True
    from vctx.runtime import build_blocks
    for idx, s in mine:
        t_start = time.time()
        eng.vitcache.clear()
        segs = make_segments(s["film"], s["win_start"], s["duration"], N_SEGMENTS, INIT_FRAMES, s["needle"])
        blocks0 = build_blocks(eng, segs, s)
        if warm:
            eng.run_full(blocks0)
            warm = False
        st0, _, s_init = eng.run_full(blocks0, store_vit=True)
        rec = {"id": s["id"], "idx": idx, "duration_min": int(s["duration"] // 60), "answer": s["answer"],
               "needle_hit_init": [x.seg_id for x in segs if x.has_needle()], "oracle_sel": oracle_selection(segs)}
        rec["uniform"] = answer(eng.answer_logits(st0, ANSWER_PROMPT), oid, tok, s["answer"])
        rec["loc_forced"] = "[" + eng.generate(st0, LOC_PROMPT + "[")
        sel = parse_selection(rec["loc_forced"], N_SEGMENTS) or []
        rec["model_sel"] = sel
        for name, S in [("append", sel), ("oracle-append", rec["oracle_sel"])]:
            new = append_blocks(eng, segs, S, s)
            _, lp, sp = eng.run_prefix(st0, new)
            _, lf, sf = eng.run_full(new)
            rec[name + "-prefix"] = {**answer(lp, oid, tok, s["answer"]), "stats": slim(sp), **compare(lp, lf)}
            rec[name + "-full"] = {**answer(lf, oid, tok, s["answer"]), "stats": slim(sf)}
            rec[name + "_tokens"] = sum(len(b.ids) for b in new)
        rec["wall"] = round(time.time() - t_start, 2)
        write_jsonl(out, rec)
        print(f"[{args.shard}] {s['id']} uni={rec['uniform']['correct']} sel={sel} "
              f"app={rec['append-prefix']['correct']} oapp={rec['oracle-append-prefix']['correct']} wall={rec['wall']}",
              flush=True)
        del st0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
