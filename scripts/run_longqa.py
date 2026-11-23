"""Real long-video QA (Video-MME long subset): uniform / edit-{full,prefix,scr}. No ground-truth interval -> no oracle.

source env.sh; CUDA_VISIBLE_DEVICES=i $PY scripts/run_longqa.py --shard i --num-shards 8
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_vniah import answer, compare, slim  # noqa: E402
from vctx.policy import INIT_FRAMES, apply_edit, parse_selection  # noqa: E402
from vctx.runtime import (make_engine, ANSWER_PROMPT, LOC_PROMPT, N_SEGMENTS, ROOT, build_blocks, done_ids, load_banks,  # noqa: E402
                          load_model, option_ids, write_jsonl)
from vctx.segments import make_segments  # noqa: E402
from vctx.tasks.longqa import load_questions  # noqa: E402

H, W = 252, 448


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)  # split one shard over several GPUs (same output file)
    ap.add_argument("--num-sub", type=int, default=1)
    ap.add_argument("--tag", default="videomme")
    ap.add_argument("--dataset", choices=["videomme", "lvb"], default="videomme")
    args = ap.parse_args()
    torch.manual_seed(0)
    out = os.path.join(ROOT, f"results/{args.tag}_shard{args.shard}.jsonl")
    import glob
    done = set()  # across all shard files, so a different shard count never repeats a question
    for f in glob.glob(os.path.join(ROOT, f"results/{args.tag}_shard*.jsonl")):
        done |= done_ids(f)
    banks, sizes, durs = load_banks(f"data/{args.dataset}/bank")
    if args.dataset == "lvb":
        from vctx.tasks.lvb import load_questions as lq
        qs = lq(ROOT, set(banks))
    else:
        qs = load_questions(ROOT, set(banks))
    mine = [(i, q) for i, q in enumerate(qs) if i % args.num_shards == args.shard and q["id"] not in done]
    mine = mine[args.sub::args.num_sub]
    print(f"shard {args.shard}: {len(mine)} todo of {len(qs)}", flush=True)
    if not mine:
        return
    model, proc = load_model("cuda:0")
    tok = proc.tokenizer
    eng = make_engine(model, proc, banks, sizes)
    warm = True
    for idx, q in mine:
        t_start = time.time()
        eng.vitcache.clear()
        segs = make_segments(q["film"], 0.0, durs[q["film"]] - 0.5, N_SEGMENTS, INIT_FRAMES, None, H, W)
        blocks0 = build_blocks(eng, segs, q)
        if warm:
            eng.run_full(blocks0)
            warm = False
        st0, _, s_init = eng.run_full(blocks0, store_vit=True)
        rec = {"id": q["id"], "idx": idx, "film": q["film"], "task_type": q["task_type"], "answer": q["answer"],
               "duration_s": durs[q["film"]], "init_tokens": st0.slices[-1][1], "init": slim(s_init)}
        oid = option_ids(tok, len(q["options"]))
        rec["uniform"] = answer(eng.answer_logits(st0, ANSWER_PROMPT), oid, tok, q["answer"])
        rec["loc_plain"] = eng.generate(st0, LOC_PROMPT)
        rec["loc_forced"] = "[" + eng.generate(st0, LOC_PROMPT + "[")
        sel = parse_selection(rec["loc_forced"], N_SEGMENTS)
        rec["plain_parse_ok"] = parse_selection(rec["loc_plain"], N_SEGMENTS) is not None
        rec["parse_ok"] = sel is not None
        rec["model_sel"] = sel or []
        edited = apply_edit(segs, sel) if sel else segs
        new = build_blocks(eng, edited, q) + [eng.text_block(ANSWER_PROMPT)]
        rec["edit_tokens"] = sum(len(b.ids) for b in new)
        _, lf, sf = eng.run_full(new)
        rec["edit-full"] = {**answer(lf, oid, tok, q["answer"]), "stats": slim(sf)}
        _, lp, sp = eng.run_prefix(st0, new)
        rec["edit-prefix"] = {**answer(lp, oid, tok, q["answer"]), "stats": slim(sp), **compare(lp, lf)}
        _, ls, ss = eng.run_scr(st0, new, K=6, r=0)
        rec["edit-scr"] = {**answer(ls, oid, tok, q["answer"]), "stats": slim(ss), **compare(ls, lf)}
        rec["wall"] = round(time.time() - t_start, 2)
        write_jsonl(out, rec)
        print(f"[{args.shard}] {q['id']} uni={rec['uniform']['correct']} sel={rec['model_sel']} "
              f"full={rec['edit-full']['correct']} scr={rec['edit-scr']['correct']} kl={rec['edit-scr']['kl']:.4f} "
              f"wall={rec['wall']}", flush=True)
        del st0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
