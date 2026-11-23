"""Main V-NIAH experiment: uniform / edit-{full,prefix,scr} / oracle-{full,scr} + K, r ablations.

source env.sh; CUDA_VISIBLE_DEVICES=i $PY scripts/run_vniah.py --shard i --num-shards 8
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vctx.policy import DENSE_FRAMES, INIT_FRAMES, apply_edit, oracle_selection, parse_selection  # noqa: E402
from vctx.runtime import (make_engine, ANSWER_PROMPT, LOC_PROMPT, N_SEGMENTS, ROOT, build_blocks, done_ids, load_banks,  # noqa: E402
                          load_model, option_ids, write_jsonl)
from vctx.segments import make_segments  # noqa: E402
from vctx.tasks.vniah import make_samples  # noqa: E402

KS, RS = [1, 3, 6, 12], [16, 64]


def compare(a, b):
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    return {"kl": float((lb.exp() * (lb - la)).sum()), "top1_same": int(a.argmax()) == int(b.argmax())}


def answer(lg, oid, tok, gold):
    p = torch.softmax(lg[oid], -1)
    pred = "ABCDE"[int(p.argmax())]
    return {"pred": pred, "correct": pred == gold, "opt_probs": [round(float(x), 4) for x in p],
            "first_token": tok.decode([int(lg.argmax())])}


def slim(st):
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)  # split one shard over several GPUs (same output file)
    ap.add_argument("--num-sub", type=int, default=1)
    ap.add_argument("--n-per-cell", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ablate-every", type=int, default=3)
    ap.add_argument("--init-frames", type=int, default=INIT_FRAMES)
    ap.add_argument("--dense-frames", type=int, default=DENSE_FRAMES)
    ap.add_argument("--tag", default="vniah")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    out = os.path.join(ROOT, f"results/{args.tag}_shard{args.shard}.jsonl")
    import glob
    done = set()  # across all shard files, so a different shard count never repeats a question
    for f in glob.glob(os.path.join(ROOT, f"results/{args.tag}_shard*.jsonl")):
        done |= done_ids(f)
    banks, sizes, durs = load_banks()
    samples = make_samples(durs, args.n_per_cell, seed=args.seed)
    if args.limit:
        samples = samples[:args.limit]
    mine = [(i, s) for i, s in enumerate(samples) if i % args.num_shards == args.shard and s["id"] not in done]
    mine = mine[args.sub::args.num_sub]
    print(f"shard {args.shard}: {len(mine)} todo, {len(done)} done", flush=True)
    if not mine:
        return
    model, proc = load_model("cuda:0")
    tok = proc.tokenizer
    eng = make_engine(model, proc, banks, sizes)
    oid = option_ids(tok)
    warm = True

    for idx, s in mine:
        t_start = time.time()
        eng.vitcache.clear()
        segs = make_segments(s["film"], s["win_start"], s["duration"], N_SEGMENTS, args.init_frames, s["needle"])
        blocks0 = build_blocks(eng, segs, s)
        if warm:  # untimed warm-up (cuDNN/kernels) so the first sample's latencies are comparable
            eng.run_full(blocks0)
            warm = False
        st0, _, s_init = eng.run_full(blocks0, store_vit=True)
        rec = {"id": s["id"], "idx": idx, "film": s["film"], "duration_min": int(s["duration"] // 60),
               "needle_frac": s["needle_frac"], "needle_t0": s["needle"].t0, "needle_dur": s["needle"].dur,
               "answer": s["answer"], "needle_hit_init": [x.seg_id for x in segs if x.has_needle()],
               "oracle_sel": oracle_selection(segs), "init_tokens": st0.slices[-1][1], "init": slim(s_init)}
        rec["uniform"] = answer(eng.answer_logits(st0, ANSWER_PROMPT), oid, tok, s["answer"])

        rec["loc_plain"] = eng.generate(st0, LOC_PROMPT)
        rec["loc_forced"] = "[" + eng.generate(st0, LOC_PROMPT + "[")
        sel = parse_selection(rec["loc_forced"], N_SEGMENTS)
        rec["plain_parse_ok"] = parse_selection(rec["loc_plain"], N_SEGMENTS) is not None
        rec["parse_ok"] = sel is not None
        rec["model_sel"] = sel or []
        edited = apply_edit(segs, sel, args.dense_frames) if sel else segs  # parse failure -> fall back to the uniform context
        new = build_blocks(eng, edited, s) + [eng.text_block(ANSWER_PROMPT)]
        rec["edit_tokens"] = sum(len(b.ids) for b in new)

        _, lf, sf = eng.run_full(new)
        rec["edit-full"] = {**answer(lf, oid, tok, s["answer"]), "stats": slim(sf)}
        _, lp, sp = eng.run_prefix(st0, new)
        rec["edit-prefix"] = {**answer(lp, oid, tok, s["answer"]), "stats": slim(sp), **compare(lp, lf)}
        _, ls, ss = eng.run_scr(st0, new, K=6, r=0)
        rec["edit-scr"] = {**answer(ls, oid, tok, s["answer"]), "stats": slim(ss), **compare(ls, lf)}

        if idx % args.ablate_every == 0:
            abl = {}
            for K in KS:
                _, l_, s_ = eng.run_scr(st0, new, K=K, r=0)
                abl[f"K{K}_r0"] = {**answer(l_, oid, tok, s["answer"]), "stats": slim(s_), **compare(l_, lf)}
            for r in RS:
                _, l_, s_ = eng.run_scr(st0, new, K=6, r=r)
                abl[f"K6_r{r}"] = {**answer(l_, oid, tok, s["answer"]), "stats": slim(s_), **compare(l_, lf)}
            rec["ablation"] = abl

        onew = build_blocks(eng, apply_edit(segs, rec["oracle_sel"], args.dense_frames), s) + [eng.text_block(ANSWER_PROMPT)]
        _, lo, so = eng.run_full(onew)
        rec["oracle-full"] = {**answer(lo, oid, tok, s["answer"]), "stats": slim(so)}
        _, los, sos = eng.run_scr(st0, onew, K=6, r=0)
        rec["oracle-scr"] = {**answer(los, oid, tok, s["answer"]), "stats": slim(sos), **compare(los, lo)}

        rec["wall"] = round(time.time() - t_start, 2)
        write_jsonl(out, rec)
        print(f"[{args.shard}] {s['id']} uni={rec['uniform']['correct']} sel={rec['model_sel']} "
              f"orc={rec['oracle_sel']} full={rec['edit-full']['correct']} scr={rec['edit-scr']['correct']} "
              f"kl={rec['edit-scr']['kl']:.4f} wall={rec['wall']}", flush=True)
        del st0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
