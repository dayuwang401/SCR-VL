"""End-to-end SCR-VL on vLLM with real vctx segments (32 segments, then the paper's edit).

Per case:  turn 1 = initial 32 x 8-frame segments (cold, session S)
           turn 2 = vctx `apply_edit` (selected segments densified, even ids deleted), session S
                    -> SCR rebuild from turn 1's cache
           ref    = turn 2 prompt in a fresh session (full prefill, the exact reference)
and compare the next-token distributions of turn 2 vs ref (top-1 agreement, KL, max |Δlogprob|).

Run (vLLM 0.34 env):
    source env.sh
    CUDA_VISIBLE_DEVICES=1 SCRVL_VERIFY=1 $PY scripts/e2e_vctx.py --cases 3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

VCTX = os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, VCTX)


def segment_prompt(segs, question):
    """Same text layout as vctx.runtime.build_blocks; each segment's frames are one video item."""
    from vctx.runtime import SYS, INTRO, N_SEGMENTS
    parts = [SYS + INTRO.format(n=N_SEGMENTS)]
    for s in segs:
        parts.append(s.label() + ": <|vision_start|><|video_pad|><|vision_end|>\n")
    parts.append(question)
    return "".join(parts)


def video_item(seg, banks):
    frames = seg.frames(banks[seg.film])
    meta = {"fps": seg.fps, "duration": seg.t1 - seg.t0, "total_num_frames": seg.n_frames,
            "frames_indices": list(range(seg.n_frames)), "video_backend": "opencv",
            "do_sample_frames": False}
    return (frames, meta)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--gpu-util", type=float, default=float(os.environ.get("GPU_UTIL", "0.55")))
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--out", default="runs/e2e_vctx.jsonl")
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--warmup", type=int, default=1, help="untimed cases run first (compile, autotune)")
    ap.add_argument("--gen", type=int, default=0,
                    help="also greedy-generate this many tokens with SCR and full and compare")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vctx.runtime import load_banks, ANSWER_PROMPT
    from vctx.segments import make_segments
    from vctx.policy import apply_edit

    banks, sizes, durs = load_banks(os.path.join(VCTX, "data/bank"))
    films = sorted(banks)
    print("films", films[:4], "...", flush=True)

    llm = LLM(model=a.model, max_model_len=a.max_model_len, block_size=16,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False,
              async_scheduling=False,
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector",
                                  "kv_role": "kv_both"},
              limit_mm_per_prompt={"video": 40}, mm_processor_cache_gb=0,
              max_num_batched_tokens=a.max_batched, max_num_seqs=4)

    question = ("Question: What is the main subject of this film excerpt?\nOptions:\nA. people\n"
                "B. animals\nC. landscape\nD. text\n" + ANSWER_PROMPT)

    def run(segs, session, n_lp=20, max_tokens=1, q=None):
        prompt = segment_prompt(segs, q or question)
        sp = SamplingParams(max_tokens=max_tokens, temperature=0, logprobs=n_lp,
                            extra_args={"scr_session": session})
        req = {"prompt": prompt, "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
               # vctx's own content key (film, span, frames, needle): stable across turns
               "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "vllm")
                                               for s in segs]}}
        t = time.perf_counter()
        out = llm.generate([req], sp, use_tqdm=False)[0]
        dt = time.perf_counter() - t
        lp = {k: v.logprob for k, v in out.outputs[0].logprobs[0].items()}
        return out, lp, dt

    rows = []
    for i in range(-a.warmup, a.cases):
        film = films[i % len(films)]
        if i < 0:
            film = films[-1]
        dur = min(1800.0, durs[film] - 60)
        segs = make_segments(film, 30.0, dur, 32, 8)
        sel = [3 + 7 * (i % 4) % 29, 17, 26][: 1 + i % 3]
        edited = apply_edit(segs, sel, dense_frames=16)
        sid = f"case{i}"
        o1, lp1, t1 = run(segs, sid)
        o2, lp2, t2 = run(edited, sid)              # SCR from turn 1
        o3, lp3, t3 = run(edited, f"ref{i}")       # fresh: exact full prefill
        top2, top3 = max(lp2, key=lp2.get), max(lp3, key=lp3.get)
        common = set(lp2) & set(lp3)
        p3 = {k: math.exp(lp3[k]) for k in common}
        kl = sum(p3[k] * (lp3[k] - lp2[k]) for k in common)
        dmax = max(abs(lp2[k] - lp3[k]) for k in common)
        row = {"case": i, "film": film, "sel": sel, "L1": len(o1.prompt_token_ids),
               "L2": len(o2.prompt_token_ids), "segs2": len(edited),
               "t_turn1": round(t1, 3), "t_scr": round(t2, 3), "t_full": round(t3, 3),
               "agree_top1": top2 == top3, "kl_topk": kl, "max_dlogprob": dmax,
               "ans_scr": o2.outputs[0].text, "ans_full": o3.outputs[0].text}
        if a.gen:
            # same edited context, open-ended question, greedy: SCR (from turn 1) vs full
            qg = ("Describe what happens in this film excerpt.<|im_end|>\n<|im_start|>assistant\n")
            run(segs, sid + "g", q=qg)
            g2, _, _ = run(edited, sid + "g", max_tokens=a.gen, q=qg)
            g3, _, _ = run(edited, f"ref{i}g", max_tokens=a.gen, q=qg)
            t2, t3 = g2.outputs[0].token_ids, g3.outputs[0].token_ids
            same = next((k for k, (x, y) in enumerate(zip(t2, t3)) if x != y), min(len(t2), len(t3)))
            row.update({"gen_len": len(t3), "gen_same_prefix": same,
                        "gen_identical": list(t2) == list(t3),
                        "gen_scr": g2.outputs[0].text[:160], "gen_full": g3.outputs[0].text[:160]})
        if i >= 0:
            rows.append(row)
        print("ROW" if i >= 0 else "WARMUP", json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    agree = sum(r["agree_top1"] for r in rows) / len(rows)
    import statistics as stat
    if a.gen:
        print(f"GEN identical={sum(r['gen_identical'] for r in rows)}/{len(rows)} "
              f"same_prefix={[r['gen_same_prefix'] for r in rows]} len={[r['gen_len'] for r in rows]}",
              flush=True)
    print(f"SUMMARY cases={len(rows)} agree_top1={agree:.3f} "
          f"t_scr_med={stat.median(r['t_scr'] for r in rows):.3f} "
          f"t_full_med={stat.median(r['t_full'] for r in rows):.3f} "
          f"max_kl={max(r['kl_topk'] for r in rows):.2e} "
          f"max_dlogprob={max(r['max_dlogprob'] for r in rows):.3f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
