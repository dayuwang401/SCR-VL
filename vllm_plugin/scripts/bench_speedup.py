"""Turn-2 latency of SCR vs baselines on a dedicated GPU (vctx segments, vctx `apply_edit`).

One engine per invocation (`--arm`), so every arm sees the same GPU and config:
  scr     SCR engine. Per case: turn 1 (session S), turn 2 (session S, SCR rebuild), and the same
          turn-2 prompt in a fresh session = full prefill on the *same* engine ("full").
  apc     stock vLLM with automatic prefix caching (vLLM's default reuse): turn 1, then turn 2;
          reuses KV up to the first edited token, recomputes everything after it.
  stock   stock vLLM, no reuse: turn 2 only.

Timing per turn-2 request (max_tokens=1, i.e. time to first token):
  wall      llm.generate() wall clock, includes CPU input processing (frame -> pixel tensors)
  engine    engine-side first_token_ts - scheduled_ts: ViT + LLM prefill on the GPU, all steps
Writes one JSON line per case to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as stat
import sys
import time

sys.path.insert(0, os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARMS = ("scr", "apc", "stock")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--cases", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/bench.jsonl")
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
              max_num_seqs=4, disable_log_stats=False)
    if a.arm == "scr":
        kw.update(enable_prefix_caching=False, async_scheduling=False,
                  scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
                  kv_transfer_config={"kv_connector": "SCRConnector",
                                      "kv_connector_module_path": "scr_vl_vllm.connector",
                                      "kv_role": "kv_both"})
    elif a.arm == "apc":
        kw.update(enable_prefix_caching=True)
    else:
        kw.update(enable_prefix_caching=False)
    llm = LLM(**kw)

    question = ("Question: What is the main subject of this film excerpt?\nOptions:\nA. people\n"
                "B. animals\nC. landscape\nD. text\n" + ANSWER_PROMPT)

    def run(segs, session):
        req = {"prompt": segment_prompt(segs, question),
               "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
               "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v")
                                               for s in segs]}}
        sp = SamplingParams(max_tokens=1, temperature=0, extra_args={"scr_session": session})
        t = time.perf_counter()
        out = llm.generate([req], sp, use_tqdm=False)[0]
        wall = time.perf_counter() - t
        m = out.metrics
        eng = (m.first_token_ts - m.scheduled_ts) if m is not None and m.first_token_ts else float("nan")
        return {"wall": wall, "engine": eng, "L": len(out.prompt_token_ids),
                "ans": out.outputs[0].text}

    rows = []
    for i in range(-a.warmup, a.cases):
        j = i + a.warmup
        film = films[j % len(films)]
        dur = min(1800.0, durs[film] - 60)
        segs = make_segments(film, 30.0 + 7 * j, dur, 32, 8)      # distinct content per case
        sel = [(3 + 7 * j) % 30 + 1, (17 + 5 * j) % 30 + 1, (26 + 3 * j) % 30 + 1][: 1 + j % 3]
        edited = apply_edit(segs, sel, dense_frames=16)
        sid = f"{a.arm}{a.tag}-c{j}"
        row = {"arm": a.arm, "tag": a.tag, "case": i, "film": film, "sel": sel,
               "K": os.environ.get("SCRVL_K", "6")}
        if a.arm in ("scr", "apc"):
            row["turn1"] = run(segs, sid)
            row["turn2"] = run(edited, sid)
        if a.arm == "scr":
            row["full"] = run(edited, sid + "-ref")
        if a.arm == "stock":
            row["turn2"] = run(edited, sid)
        if i >= 0:
            rows.append(row)
        print("ROW" if i >= 0 else "WARMUP", json.dumps(row), flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    med = lambda k, f: stat.median(r[k][f] for r in rows)
    msg = f"SUMMARY arm={a.arm}{a.tag} n={len(rows)} L2_med={med('turn2', 'L'):.0f} " \
          f"turn2 wall={med('turn2', 'wall'):.3f} engine={med('turn2', 'engine'):.3f}"
    if a.arm == "scr":
        msg += f" | full wall={med('full', 'wall'):.3f} engine={med('full', 'engine'):.3f}"
    print(msg, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
