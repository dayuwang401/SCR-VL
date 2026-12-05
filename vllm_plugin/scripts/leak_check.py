"""Pinned-block accounting under session eviction (SCRVL_MAX_SESSIONS=2).

Every session pins one turn; with 2 slots, the scheduler's `done ... free_blocks=` log must settle
at the same value after each turn-2 once eviction is steady (no leaked ref counts):
    SCRVL_MAX_SESSIONS=2 CUDA_VISIBLE_DEVICES=1 $PY scripts/leak_check.py 2>&1 | grep 'scr] done'
"""
import os
import sys

sys.path.insert(0, os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from vllm import LLM, SamplingParams
    from vctx.runtime import load_banks
    from vctx.segments import make_segments
    from e2e_vctx import segment_prompt, video_item
    banks, sizes, durs = load_banks(os.path.join(os.environ.get("VCTX_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data/bank"))
    film = sorted(banks)[0]
    llm = LLM(model=os.environ["MODEL_QWEN25VL"], max_model_len=16384, block_size=16,
              gpu_memory_utilization=0.35, enable_prefix_caching=False, async_scheduling=False,
              scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler", enforce_eager=True,
              kv_transfer_config={"kv_connector": "SCRConnector",
                                  "kv_connector_module_path": "scr_vl_vllm.connector", "kv_role": "kv_both"},
              limit_mm_per_prompt={"video": 16}, max_num_seqs=2)
    q = "What is shown?<|im_end|>\n<|im_start|>assistant\n"

    def ask(segs, sid):
        req = {"prompt": segment_prompt(segs, q),
               "multi_modal_data": {"video": [video_item(s, banks) for s in segs]},
               "multi_modal_uuids": {"video": [s.label() + "|" + s.content_key(sizes[s.film], "v") for s in segs]}}
        return llm.generate([req], SamplingParams(max_tokens=4, temperature=0, extra_args={"scr_session": sid}),
                            use_tqdm=False)[0].outputs[0].text

    segs = make_segments(film, 30.0, 480.0, 8, 8)
    for i in range(6):                       # 6 sessions x 2 turns, MAX_SESSIONS=2 forces evictions
        sid = f"leak{i}"
        ask(segs, sid)
        ask([s for s in segs if s.seg_id % 2 == 1], sid)
    print("LEAKCHECK done", flush=True)


if __name__ == "__main__":
    main()
