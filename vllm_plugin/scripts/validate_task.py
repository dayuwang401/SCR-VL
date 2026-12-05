"""Validation on a real vctx task (vniah | videomme | lvb): does vLLM + SCR reproduce the HF pipeline?

Per question (vctx sample split, frozen edit policy v0):
  1. cold  : P1 (32 x 8-frame segments) + LOC_PROMPT, session s          -> localisation, pick <=3 segments
  2. scr   : P2 (selected densified to 32 frames, even ids deleted) + ANSWER_PROMPT, session s
  3. ref   : P2 + ANSWER_PROMPT, **no session** (fresh, full prefill)
Accuracy is the answer letter on P2 against the gold letter. Questions are submitted in batches of
--conc, so both the localisation and the rebuild run concurrently.

    CUDA_VISIBLE_DEVICES=1 $PY scripts/validate_vniah.py --n 90 --conc 4 --K 6 --async
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time

VCTX = os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, VCTX)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--task", default="vniah", choices=("vniah", "videomme", "lvb"))
    ap.add_argument("--mode", default="sample", choices=("sample", "full"))
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--offset", type=int, default=0, help="skip first N items (for sharding)")
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--dense", type=int, default=32, help="frames for the densified segments (policy v0 uses 32)")
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--async", dest="asyn", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/validate_vniah.jsonl")
    ap.add_argument("--log", default="")
    ap.add_argument("--selections", default="",
                    help="HF records_shard*.jsonl: replay its per-question selection instead of "
                         "generating one (same edited prompt in both stacks, as vctx trace/infra-eval)")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vctx.bench.datasets import load_task, initial_segments
    from vctx.runtime import SYS, INTRO, N_SEGMENTS, LOC_PROMPT, ANSWER_PROMPT, question_text
    from vctx.policy import parse_selection, apply_edit
    from e2e_vctx import video_item

    frozen = {}
    if a.selections:
        for line in open(a.selections):
            r = json.loads(line)
            frozen[r["id"]] = r.get("selection") or []
        print(f"frozen selections: {len(frozen)}", flush=True)

    items, banks, sizes, durs = load_task(a.task, a.mode)
    items = items[a.offset: a.offset + a.n]
    print(f"mode={a.mode} offset={a.offset} questions={len(items)} films={len({i['film'] for i in items})}", flush=True)

    llm = LLM(model=a.model, max_model_len=32768, block_size=16, gpu_memory_utilization=a.gpu_util,
              limit_mm_per_prompt={"video": 40}, max_num_batched_tokens=a.max_batched,
              max_num_seqs=max(a.conc, 2), enable_prefix_caching=False,
              async_scheduling=bool(a.asyn),
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector",
                                  "kv_role": "kv_both"})

    def req(segs, text, sid=None, max_tokens=1):
        r = {"prompt": SYS + INTRO.format(n=N_SEGMENTS) + "".join(
                s.label() + ": <|vision_start|><|video_pad|><|vision_end|>\n" for s in segs) + text,
             "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
             "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v")
                                             for s in segs]}}
        kw = dict(max_tokens=max_tokens, temperature=0, logprobs=20)
        if sid:
            kw["extra_args"] = {"scr_session": sid}
        return r, SamplingParams(**kw)

    def run(batch):
        reqs = [x[0] for x in batch]
        sps = [x[1] for x in batch]
        t = time.perf_counter()
        outs = llm.generate(reqs, sps, use_tqdm=False)
        return outs, time.perf_counter() - t

    # Questions arrive in waves of --conc, which is what a server sees: turn 1 and the edit of the same
    # wave are adjacent, so a session is always still pinned when its rebuild runs. (Submitting all 90
    # at once makes the turn-2 pins evict the turn-1 sessions of questions still queued.)
    waves = [list(range(k, min(k + a.conc, len(items)))) for k in range(0, len(items), a.conc)]
    rows, wsum = [], {"cold": 0.0, "scr": 0.0, "ref": 0.0}
    for wi, wave in enumerate(waves):
        b1 = []
        for i in wave:
            it = items[i]
            segs = initial_segments(a.task, it, durs, 8)
            suffix = "Describe the video in one word." if frozen else question_text(it) + LOC_PROMPT + "["
            b1.append(req(segs, suffix, sid=f"{a.tag}q{i}", max_tokens=1 if frozen else 24))
        outs1, w1 = run(b1)
        edited = []
        for i, o in zip(wave, outs1):
            it = items[i]
            segs = initial_segments(a.task, it, durs, 8)
            if frozen:
                sel = [x for x in frozen[it["id"]] if 1 <= x <= len(segs)]
            elif getattr(a, "noop_edit", False):
                sel = []
            elif getattr(a, "oracle_select", False) and "needle" in it:
                needles = set()
                for si, s in enumerate(segs):
                    ov = min(s.t1, it["needle"][0] + it["needle"][1]) - max(s.t0, it["needle"][0])
                    if ov > 0:
                        needles.add(si + 1)
                sel = sorted(needles)
            else:
                sel = parse_selection("[" + o.outputs[0].text, len(segs)) or []
            edited.append((i, it, apply_edit(segs, sel, a.dense) if sel else segs, sel))
        b2 = [req(e, question_text(it) + ANSWER_PROMPT, sid=f"{a.tag}q{i}") for i, it, e, _ in edited]
        b3 = [req(e, question_text(it) + ANSWER_PROMPT) for i, it, e, _ in edited]
        outs2, w2 = run(b2)
        outs3, w3 = run(b3)
        wsum["cold"] += w1; wsum["scr"] += w2; wsum["ref"] += w3
        for (i, it, e, sel), o2, o3 in zip(edited, outs2, outs3):
            a2, a3 = o2.outputs[0].text.strip()[:1], o3.outputs[0].text.strip()[:1]
            lp2 = {k: v.logprob for k, v in o2.outputs[0].logprobs[0].items()}
            lp3 = {k: v.logprob for k, v in o3.outputs[0].logprobs[0].items()}
            common = set(lp2) & set(lp3)
            p3 = {x: math.exp(lp3[x]) for x in common}
            rows.append({"id": it["id"], "film": it["film"], "dur": durs.get(it["film"]), "sel": sel,
                         "gold": it["answer"], "scr": a2, "ref": a3,
                         "ok_scr": a2 == it["answer"], "ok_ref": a3 == it["answer"], "agree": a2 == a3,
                         "kl": sum(p3[x] * (lp3[x] - lp2[x]) for x in common),
                         "L1": len(o2.prompt_token_ids), "sel_n": len(sel),
                         "rid_scr": o2.request_id, "wave": wi})
        done = len(rows)
        if done and (done % (a.conc * 5) == 0 or done == len(items)):
            acc_s = sum(r["ok_scr"] for r in rows) / done
            acc_r = sum(r["ok_ref"] for r in rows) / done
            used = sum(1 for r in rows if r["kl"] > 1e-12)
            print(f"PROGRESS {done}/{len(items)} acc_scr={acc_s:.4f} acc_ref={acc_r:.4f} "
                  f"scr_engaged={used}/{done}", flush=True)

    n = len(rows)
    acc_s = sum(r["ok_scr"] for r in rows) / n
    acc_r = sum(r["ok_ref"] for r in rows) / n
    agree = sum(r["agree"] for r in rows) / n
    used = sum(1 for r in rows if r["kl"] > 1e-12)
    print(f"ACC scr={acc_s:.4f} ref={acc_r:.4f} agree={agree:.4f} n={n}", flush=True)
    print(f"SCR_ENGAGED {used}/{n} (kl > 0; a fallback would be exactly 0)", flush=True)
    kls = sorted(r["kl"] for r in rows)
    print(f"KL median={kls[n//2]:.2e} p95={kls[int(n * 0.95)]:.2e} max={kls[-1]:.2e}", flush=True)
    print(f"TIME cold={wsum['cold']:.1f}s scr={wsum['scr']:.1f}s ref={wsum['ref']:.1f}s "
          f"ratio={wsum['ref'] / wsum['scr']:.2f}x", flush=True)
    print(f"no-edit questions={sum(1 for r in rows if r['sel_n'] == 0)}", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps({**r, "task": a.task, "K": a.K, "dense": a.dense, "conc": a.conc,
                                "async": a.asyn, "tag": a.tag}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
