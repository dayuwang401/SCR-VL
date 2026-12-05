"""GPU smoke test: one cold prefill, one edited prefill, compare SCR vs full recompute.

Needs a free GPU and a downloaded Qwen2.5-VL-7B. Run:
    source .venv/bin/activate
    CUDA_VISIBLE_DEVICES=0 SCRVL_VERIFY=1 python scripts/smoke_gpu.py --model <path>
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--segments", type=int, default=8)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--delete", default="0")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    print("loading", a.model)
    llm = LLM(model=a.model, max_model_len=32768, block_size=16,
              gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")),
              trust_remote_code=True, enforce_eager=False)

    # Build a prompt of N timestamped video segments. Real runs feed pixel values;
    # this smoke test only checks the cache path, so token ids stand in for frames.
    tok = llm.get_tokenizer()
    seg_ids = []
    for i in range(a.segments):
        head = tok(f"Segment {i+1} <t=00:00:{i*30:02d}-00:00:{(i+1)*30:02d}>: ",
                   add_special_tokens=False).input_ids
        seg_ids.append(head + [tok.vocab_size - 1] * (a.frames * 4))
    question = tok("\nQuestion: what is shown?\nAnswer:", add_special_tokens=False).input_ids

    def build(skip=()):
        ids = [tok.bos_token_id]
        spans = []
        for i, s in enumerate(seg_ids):
            if i in skip:
                continue
            spans.append((len(ids), len(ids) + len(s), f"seg{i}"))
            ids += s
        ids += question
        return ids, spans

    base_ids, base_spans = build()
    print(f"base prompt {len(base_ids)} tokens, {len(base_spans)} segments")

    sp = SamplingParams(max_tokens=8, temperature=0)

    def run(ids, spans, salt):
        os.environ["SCRVL_SPANS"] = str(spans)
        t0 = time.perf_counter()
        out = llm.generate([TokensPrompt(prompt_token_ids=ids)],
                           sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        return out[0].outputs[0].text, dt

    s1, t1 = run(base_ids, base_spans, "smoke")
    edited_ids, edited_spans = build(skip={int(x) for x in a.delete.split(",") if x})
    s2, t2 = run(edited_ids, edited_spans, "smoke")
    print(f"cold prefill : {t1*1000:.0f} ms  -> {s1!r}")
    print(f"edited turn  : {t2*1000:.0f} ms  -> {s2!r}")
    print("\nIf SCRVL_VERIFY=1 the connector logged a max_err per moved span; "
          "it must be ~0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
