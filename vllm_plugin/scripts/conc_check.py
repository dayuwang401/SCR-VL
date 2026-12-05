"""Concurrency correctness: N sessions edited at once, SCR vs concurrent full prefill.

Per repeat: one batch of N turn-1 requests (cold, session s_i), then one batch of N turn-2 requests
(edited prompts, session s_i -> concurrent SCR rebuilds), then one batch of N reference requests
(edited prompts, fresh session -> concurrent full prefill). Requests inside a batch are submitted
together and batched up to --max-seqs, so plans, copies and jumps of several requests share steps.

Checks, per request: top-1 answer agreement, KL over the top-20 logprobs, and whether the SCR batch
actually overlapped (sum of per-request engine time / batch wall).

    CUDA_VISIBLE_DEVICES=1 $PY scripts/conc_check.py --n 4 --repeats 2
    CUDA_VISIBLE_DEVICES=1 SCRVL_ALLOW_ASYNC=1 $PY scripts/conc_check.py --n 4 --async
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--n", type=int, default=4, help="concurrent sessions per batch")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--async", dest="asyn", action="store_true", help="async scheduling (experimental)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/conc_check.jsonl")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vctx.runtime import load_banks, ANSWER_PROMPT
    from vctx.segments import make_segments
    from vctx.policy import apply_edit
    from e2e_vctx import segment_prompt, video_item

    root = os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    banks, sizes, durs = load_banks(os.path.join(root, "data/bank"))
    films = sorted(banks)

    kw = dict(model=a.model, max_model_len=32768, block_size=16, gpu_memory_utilization=a.gpu_util,
              limit_mm_per_prompt={"video": 40}, max_num_batched_tokens=a.max_batched,
              max_num_seqs=max(a.n, 2), enable_prefix_caching=False,
              async_scheduling=bool(a.asyn),
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector",
                                  "kv_role": "kv_both"})
    llm = LLM(**kw)
    question = ("Question: What is the main subject of this film excerpt?\nOptions:\nA. people\n"
                "B. animals\nC. landscape\nD. text\n" + ANSWER_PROMPT)

    def req(segs, sid):
        return {"prompt": segment_prompt(segs, question),
                "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
                "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v")
                                                for s in segs]},
                "_sid": sid}

    def batch(reqs, n_lp=20):
        sp = [SamplingParams(max_tokens=1, temperature=0, logprobs=n_lp,
                             extra_args={"scr_session": r["_sid"]}) for r in reqs]
        payload = [{k: v for k, v in r.items() if k != "_sid"} for r in reqs]
        t = time.perf_counter()
        outs = llm.generate(payload, sp, use_tqdm=False)
        wall = time.perf_counter() - t
        res = []
        for o in outs:
            lp = {k: v.logprob for k, v in o.outputs[0].logprobs[0].items()}
            m = o.metrics
            eng = (m.first_token_ts - m.scheduled_ts) if m and m.first_token_ts else float("nan")
            res.append({"lp": lp, "ans": o.outputs[0].text, "L": len(o.prompt_token_ids), "engine": eng})
        return res, wall

    rows = []
    for r in range(a.repeats):
        cases = []
        for i in range(a.n):
            j = r * a.n + i
            film = films[j % len(films)]
            dur = min(1800.0, durs[film] - 60)
            segs = make_segments(film, 30.0 + 11 * j, dur, 32, 8)
            sel = [(3 + 7 * j) % 30 + 1, (17 + 5 * j) % 30 + 1, (26 + 3 * j) % 30 + 1][: 1 + j % 3]
            cases.append((f"c{i}", segs, apply_edit(segs, sel, dense_frames=16), sel))

        t1, w1 = batch([req(s, f"{a.tag}r{r}-{sid}") for sid, s, _, _ in cases])
        t2, w2 = batch([req(e, f"{a.tag}r{r}-{sid}") for sid, _, e, _ in cases])
        t3, w3 = batch([req(e, f"ref{a.tag}r{r}-{sid}") for sid, _, e, _ in cases])

        for k, (sid, segs, ed, sel) in enumerate(cases):
            lp2, lp3 = t2[k]["lp"], t3[k]["lp"]
            common = set(lp2) & set(lp3)
            p3 = {x: math.exp(lp3[x]) for x in common}
            row = {"repeat": r, "case": sid, "n": a.n, "async": a.asyn, "sel": sel,
                   "L1": t1[k]["L"], "L2": t2[k]["L"],
                   "agree": t2[k]["ans"] == t3[k]["ans"],
                   "kl": sum(p3[x] * (lp3[x] - lp2[x]) for x in common),
                   "dmax": max(abs(lp2[x] - lp3[x]) for x in common) if common else float("nan"),
                   "ans_scr": t2[k]["ans"], "ans_ref": t3[k]["ans"],
                   "eng2": t2[k]["engine"], "eng3": t3[k]["engine"]}
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)
        overlap = sum(t2[k]["engine"] for k in range(a.n)) / w2 if w2 else float("nan")
        print(f"BATCH repeat={r} n={a.n} turn1_wall={w1:.2f} scr_wall={w2:.2f} ref_wall={w3:.2f} "
              f"overlap={overlap:.2f}x", flush=True)

    agree = sum(x["agree"] for x in rows)
    print(f"SUMMARY async={a.asyn} n={a.n} cases={len(rows)} agree={agree}/{len(rows)} "
          f"max_kl={max(x['kl'] for x in rows):.2e} "
          f"max_dmax={max(x['dmax'] for x in rows):.3f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
