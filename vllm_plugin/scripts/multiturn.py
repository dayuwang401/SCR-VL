"""Multi-turn on one video context: pay the 32-segment prefill once, ask many questions.

A session is one video context. Turn 1 prefills it cold; every later question is the same context
plus an appended history, so it should be a pure prefix copy; one edited turn exercises SCR.

For every turn the same prompt is also sent in a fresh session (cold full prefill) as the baseline.

    CUDA_VISIBLE_DEVICES=1 $PY scripts/multiturn.py --sessions 4 --per-session 4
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

QS = ["Question: What is the main subject of this film excerpt?\nOptions:\nA. people\nB. animals\n"
      "C. landscape\nD. text\n",
      "Question: In which year does the story appear to take place?\nOptions:\nA. 1870s\nB. 1920s\n"
      "C. 1950s\nD. unclear\n",
      "Question: How many people are visible in the opening shot?\nOptions:\nA. none\nB. one\n"
      "C. two\nD. many\n",
      "Question: Is the scene indoors or outdoors?\nOptions:\nA. indoors\nB. outdoors\n"
      "C. both\nD. unclear\n",
      "Question: What is the last thing shown?\nOptions:\nA. a street\nB. a room\nC. a title card\n"
      "D. a face\n"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_QWEN25VL"))
    ap.add_argument("--sessions", type=int, default=4)
    ap.add_argument("--per-session", type=int, default=4)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-batched", type=int, default=16384)
    ap.add_argument("--out", default="runs/multiturn.jsonl")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vctx.runtime import load_banks, ANSWER_PROMPT, SYS, INTRO, N_SEGMENTS
    from vctx.segments import make_segments
    from vctx.policy import apply_edit
    from e2e_vctx import video_item

    root = os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    banks, sizes, durs = load_banks(os.path.join(root, "data/bank"))
    films = sorted(banks)

    llm = LLM(model=a.model, max_model_len=32768, block_size=16, gpu_memory_utilization=a.gpu_util,
              limit_mm_per_prompt={"video": 40}, max_num_batched_tokens=a.max_batched,
              max_num_seqs=max(a.sessions, 2), enable_prefix_caching=False, async_scheduling=True,
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector",
                                  "kv_role": "kv_both"})

    def req(segs, text, sid=None):
        r = {"prompt": SYS + INTRO.format(n=N_SEGMENTS) + "".join(
                s.label() + ": <|vision_start|><|video_pad|><|vision_end|>\n" for s in segs) + text,
             "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
             "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v")
                                             for s in segs]}}
        kw = dict(max_tokens=1, temperature=0, logprobs=5)
        if sid:
            kw["extra_args"] = {"scr_session": sid}
        return r, SamplingParams(**kw)

    def run(batch):
        t = time.perf_counter()
        outs = llm.generate([b[0] for b in batch], [b[1] for b in batch], use_tqdm=False)
        return outs, time.perf_counter() - t

    # build the turn scripts: t0 cold, t1.. append-only, then one edited turn, then append again
    plans = []
    for si in range(a.sessions):
        j = si
        film = films[j % len(films)]
        dur = min(1800.0, durs[film] - 60)
        segs = make_segments(film, 30.0 + 13 * j, dur, 32, 8)
        edited = apply_edit(segs, [3 + j % 5, 17, 26][: 1 + j % 3], dense_frames=16)
        hist, turns = "", []
        for k in range(a.per_session):
            q = QS[k % len(QS)]
            # the edit lands on the second-to-last turn; the conversation continues on the edited
            # context, so later turns must be built from it, not from the original segments
            cur = edited if k >= a.per_session - 2 else segs
            turns.append((cur, hist + q + ANSWER_PROMPT))
            hist += q + "A\n"                                     # a fixed stand-in for the previous answer
        plans.append({"film": film, "segs": segs, "edited": edited, "turns": turns})

    rows = []
    for k in range(a.per_session):
        with_sess = [req(p["turns"][k][0], p["turns"][k][1], sid=f"mt{si}") for si, p in enumerate(plans)]
        outs, w_sess = run(with_sess)
        cold = [req(p["turns"][k][0], p["turns"][k][1]) for p in plans]
        outs_c, w_cold = run(cold)
        for si, (p, o, oc) in enumerate(zip(plans, outs, outs_c)):
            row = {"turn": k, "session": si, "film": p["film"],
                   "L": len(o.prompt_token_ids),
                   "edit_turn": k == a.per_session - 2,
                   "t_sess": round(w_sess / a.sessions, 3), "t_cold": round(w_cold / a.sessions, 3),
                   "agree": o.outputs[0].text.strip()[:1] == oc.outputs[0].text.strip()[:1],
                   "batch_sess": round(w_sess, 3), "batch_cold": round(w_cold, 3)}
            rows.append(row)
            print("ROW", json.dumps(row), flush=True)

    print("\n turn  edit   L     session   cold    ratio")
    for k in range(a.per_session):
        v = [r for r in rows if r["turn"] == k]
        ts, tc = stat.median(r["t_sess"] for r in v), stat.median(r["t_cold"] for r in v)
        print(f"  {k}    {str(v[0]['edit_turn']):5} {v[0]['L']:6}  {ts:7.3f} {tc:7.3f}  {tc / ts:5.2f}x")
    tot_s = sum(stat.median(r["t_sess"] for r in rows if r["turn"] == k) for k in range(a.per_session))
    tot_c = sum(stat.median(r["t_cold"] for r in rows if r["turn"] == k) for k in range(a.per_session))
    print(f"TOTAL {a.per_session} turns: session {tot_s:.2f}s vs cold {tot_c:.2f}s = {tot_c / tot_s:.2f}x")
    print(f"agree with cold answers: {sum(r['agree'] for r in rows)}/{len(rows)}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
