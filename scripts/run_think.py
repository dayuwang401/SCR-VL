"""Qwen3-VL-8B-Thinking with real reasoning: the model thinks before choosing which segments to edit and before
answering. Rebuild paths (full / prefix / SCR-VL) are unchanged; every answer is produced by greedy thinking on that
path's own cache followed by the option-letter logits after </think>.

source env3t.sh; unset VCTX_ASSIST_PREFIX; CUDA_VISIBLE_DEVICES=i $PY scripts/run_think.py --task vniah --shard i ...
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_vniah import slim  # noqa: E402
from vctx.engine import new_stats  # noqa: E402
from vctx.policy import INIT_FRAMES, apply_edit, oracle_selection, parse_selection  # noqa: E402
from vctx.runtime import (N_SEGMENTS, ROOT, build_blocks, done_ids, load_banks, load_model, make_engine,  # noqa: E402
                          option_ids, write_jsonl)
from vctx.segments import make_segments  # noqa: E402

LOC_THINK = ("Think about which parts of the video you need to inspect more closely to answer the question: those "
             "segments will be re-sampled at a higher frame rate and some other segments will be removed. Then reply "
             "only with a JSON list of at most 3 segment numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n")
ANS_THINK = ("Think, then answer with the option's letter from the given choices.<|im_end|>\n"
             "<|im_start|>assistant\n<think>\n")
END_THINK = 151668  # </think>


class Gen:
    """Thinking is sampled with Qwen's recommended settings for thinking models (T=0.6, top-p 0.95, top-k 20); the
    generator is re-seeded per question, so every rebuild path of a question sees the same random stream."""

    def __init__(self, eng):
        self.eng, self.tok = eng, eng.tok
        self.g = torch.Generator(device=eng.dev)

    def seed(self, k):
        self.g.manual_seed(k)

    def sample(self, h, T=0.6, top_p=0.95, top_k=20):
        lg = self.eng.logits(h) / T
        v, i = lg.topk(top_k)
        pr = torch.softmax(v, -1)
        keep = (pr.cumsum(-1) - pr) < top_p
        pr = pr * keep
        return int(i[torch.multinomial(pr / pr.sum(), 1, generator=self.g)])

    def feed(self, state, ids, p):
        e = self.eng
        emb = e.lm.embed_tokens(torch.tensor(ids, device=e.dev))
        pos = torch.arange(p, p + len(ids)).view(1, -1).expand(3, -1)
        return e.forward(state.cache, emb, pos, new_stats()), p + len(ids)

    def think(self, state, prompt, max_think):
        """Greedy thinking until </think> or the budget; returns (thought tokens, h after '</think>\\n\\n', p, first)."""
        p = int(state.pos.max()) + 1
        h, p = self.feed(state, self.tok(prompt, add_special_tokens=False).input_ids, p)
        first = self.eng.logits(h)
        out = []
        for _ in range(max_think):
            t = self.sample(h)
            if t == END_THINK or t in self.eng.eos:
                break
            out.append(t)
            h, p = self.feed(state, [t], p)
        closing = ([] if out and self.tok.decode(out[-1:]).endswith("\n") else self.tok("\n").input_ids)
        h, p = self.feed(state, closing + [END_THINK] + self.tok("\n\n", add_special_tokens=False).input_ids, p)
        return out, h, p, first

    @torch.no_grad()
    def answer(self, state, oid, gold, max_think, seed):
        self.seed(seed)
        L0 = state.cache.get_seq_length()
        out, h, _, first = self.think(state, ANS_THINK, max_think)
        lg = self.eng.logits(h)
        state.cache.crop(L0)
        pr = torch.softmax(lg[oid], -1)
        pred = "ABCDE"[int(pr.argmax())]
        return {"pred": pred, "correct": pred == gold, "opt_probs": [round(float(x), 4) for x in pr],
                "think_tokens": len(out), "think_truncated": len(out) >= max_think,
                "thought": self.tok.decode(out)[-600:]}, first

    @torch.no_grad()
    def localize(self, state, max_think, seed):
        self.seed(seed)
        L0 = state.cache.get_seq_length()
        out, h, p, _ = self.think(state, LOC_THINK, max_think)
        h, p = self.feed(state, self.tok("[", add_special_tokens=False).input_ids, p)
        ans = []
        for _ in range(24):
            t = int(self.eng.logits(h).argmax())
            if t in self.eng.eos:
                break
            ans.append(t)
            h, p = self.feed(state, [t], p)
        state.cache.crop(L0)
        return "[" + self.tok.decode(ans), self.tok.decode(out), len(out)


def kl(ref, x):
    lr, lx = F.log_softmax(ref, -1), F.log_softmax(x, -1)
    return float((lr.exp() * (lr - lx)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["vniah", "videomme", "lvb"], default="vniah")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0)
    ap.add_argument("--num-sub", type=int, default=1)
    ap.add_argument("--n-per-cell", type=int, default=40)
    ap.add_argument("--think-loc", type=int, default=1024)
    ap.add_argument("--think-ans", type=int, default=256)
    ap.add_argument("--tag", default="q3vlt_think")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = os.path.join(ROOT, f"results/{args.tag}_{args.task}_shard{args.shard}.jsonl")
    import glob
    import zlib
    done = set()  # across all shard files, so re-sharding (e.g. a larger --n-per-cell) never repeats a question
    for f in glob.glob(os.path.join(ROOT, f"results/{args.tag}_{args.task}_shard*.jsonl")):
        done |= done_ids(f)
    if args.task == "vniah":
        from vctx.tasks.vniah import make_samples
        banks, sizes, durs = load_banks()
        samples = make_samples(durs, args.n_per_cell, seed=0)
    elif args.task == "videomme":
        from vctx.tasks.longqa import load_questions
        banks, sizes, durs = load_banks("data/videomme/bank")
        samples = load_questions(ROOT, set(banks))
    else:
        from vctx.tasks.lvb import load_questions
        banks, sizes, durs = load_banks("data/lvb/bank")
        samples = load_questions(ROOT, set(banks))
    if args.limit:
        samples = samples[:args.limit]
    mine = [(i, s) for i, s in enumerate(samples) if i % args.num_shards == args.shard and s["id"] not in done]
    mine = mine[args.sub::args.num_sub]
    print(f"shard {args.shard}.{args.sub}: {len(mine)} todo", flush=True)
    if not mine:
        return
    model, proc = load_model("cuda:0")
    eng = make_engine(model, proc, banks, sizes)
    g = Gen(eng)
    warm = True
    for idx, s in mine:
        t0 = time.time()
        seed = zlib.crc32(s["id"].encode())  # per-question seed, independent of ordering
        eng.vitcache.clear()
        if args.task == "vniah":
            segs = make_segments(s["film"], s["win_start"], s["duration"], N_SEGMENTS, INIT_FRAMES, s["needle"])
        else:
            segs = make_segments(s["film"], 0.0, durs[s["film"]] - 0.5, N_SEGMENTS, INIT_FRAMES, None, 252, 448)
        blocks0 = build_blocks(eng, segs, s)
        if warm:
            eng.run_full(blocks0)
            warm = False
        st0, _, s_init = eng.run_full(blocks0, store_vit=True)
        oid = option_ids(eng.tok, len(s["options"]))
        rec = {"id": s["id"], "idx": idx, "answer": s["answer"], "init": slim(s_init), "seed": seed}
        if args.task == "vniah":
            rec.update({"duration_min": int(s["duration"] // 60), "needle_frac": s["needle_frac"],
                        "needle_hit_init": [x.seg_id for x in segs if x.has_needle()],
                        "oracle_sel": oracle_selection(segs)})
        rec["uniform"], _ = g.answer(st0, oid, s["answer"], args.think_ans, seed)
        rec["loc"], rec["loc_thought"], rec["loc_think_tokens"] = g.localize(st0, args.think_loc, seed + 1)
        sel = parse_selection(rec["loc"], N_SEGMENTS)
        rec["parse_ok"], rec["model_sel"] = sel is not None, sel or []
        plans = [("edit", sel or [])] + ([("oracle", rec["oracle_sel"])] if args.task == "vniah" else [])
        for name, S in plans:
            new = build_blocks(eng, apply_edit(segs, S), s) if S else None
            res = {}
            for path in ["full", "prefix", "scr"]:
                if name == "oracle" and path == "prefix":
                    continue
                if new is None:  # parse failure: no edit, answer on the initial context
                    st, sp = st0, new_stats()
                elif path == "full":
                    st, _, sp = eng.run_full(new)
                elif path == "prefix":
                    st, _, sp = eng.run_prefix(st0, new)
                else:
                    st, _, sp = eng.run_scr(st0, new, K=6, r=0)
                a, first = g.answer(st, oid, s["answer"], args.think_ans, seed)
                res[path] = (a, first, sp)
                if st is not st0:
                    del st
            ref = res["full"][1]
            for path, (a, first, sp) in res.items():
                rec[f"{name}-{path}"] = {**a, "stats": slim(sp), "kl_first_vs_full": kl(ref, first),
                                         "agree_full": a["pred"] == res["full"][0]["pred"]}
        rec["wall"] = round(time.time() - t0, 2)
        write_jsonl(out, rec)
        print(f"[{args.shard}.{args.sub}] {s['id']} uni={rec['uniform']['correct']} sel={rec['model_sel']} "
              f"full={rec['edit-full']['correct']} scr={rec['edit-scr']['correct']} "
              f"loc_think={rec['loc_think_tokens']} wall={rec['wall']}", flush=True)
        del st0
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
