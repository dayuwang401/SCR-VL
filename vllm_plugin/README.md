# SCR-VL for vLLM

Serving port of SCR-VL: after an edit in the middle of a video context, the surviving segments keep their KV, their keys
are re-rotated to the new M-RoPE positions inside vLLM's paged cache, and only the edited part is prefilled. It plugs
into stock vLLM 0.34.0 (0.33.0 also works) through two public-ish extension points and modifies no vLLM source:

```
--scheduler-cls      scr_vl_vllm.scheduler.SCRScheduler
--kv-transfer-config '{"kv_connector":"SCRConnector","kv_connector_module_path":"scr_vl_vllm.connector","kv_role":"kv_both"}'
```

`compat.py` checks the scheduler seam against the installed vLLM at import time and refuses to start if it moved.

## Install

Python 3.12, vLLM 0.34.0 (torch 2.14, CUDA 13 wheels). On drivers older than 580, add NVIDIA's forward-compat
`libcuda` (`cuda-compat-13-0`, datacenter GPUs only) to `LD_LIBRARY_PATH`. Triton compiles a small C stub at engine
start, so the Python headers must be installed (`python3.12-dev` on Ubuntu).

```bash
python3.12 -m venv .venvs/vllm
.venvs/vllm/bin/pip install vllm==0.34.0 matplotlib pandas
.venvs/vllm/bin/pip install -e vllm_plugin
export PYTHONPATH=$PWD                       # the scripts import vctx/ from the repo root
.venvs/vllm/bin/python vllm_plugin/scripts/verify_install.py    # VERIFY OK
.venvs/vllm/bin/python vllm_plugin/scripts/check_contract.py    # CONTRACT OK
.venvs/vllm/bin/python -m pytest -q vllm_plugin/tests           # CPU: M-RoPE, KV copy, planner, scheduling math
```

## Configuration

**Offline (`vllm.LLM`)**, as used by every script here:

```python
llm = LLM(model=path, max_model_len=32768, block_size=16, enable_prefix_caching=False,
          limit_mm_per_prompt={"video": 40},
          scheduler_cls="scr_vl_vllm.scheduler.SCRScheduler",
          kv_transfer_config={"kv_connector": "SCRConnector",
                              "kv_connector_module_path": "scr_vl_vllm.connector", "kv_role": "kv_both"})
sp = SamplingParams(max_tokens=1, extra_args={"scr_session": "conversation-42"})
```

**OpenAI-compatible server:**

```bash
python -m scr_vl_vllm --model Qwen/Qwen2.5-VL-7B-Instruct --port 10000     # --disable-scr for the stock baseline
```

Requests name their session with `"vllm_xargs": {"scr_session": "<id>"}` (or `cache_salt`); see
`scripts/smoke_server.py`. When a request of a session finishes, its KV blocks stay pinned as the source of that
session's next turn. Give every independent trajectory its own session id: a finishing request replaces the session's
source buffer.

- `block_size=16`: spans start at arbitrary token offsets; 64 (the 0.34 default) wastes up to 63 tokens per span.
- `enable_prefix_caching=False`: SCR owns reuse.
- Pass `multi_modal_uuids` derived from segment content so vLLM's encoder cache skips the ViT for unchanged segments.
- Async scheduling is off by default; `SCRVL_ALLOW_ASYNC=1` with `async_scheduling=True` was used for the
  throughput runs.
- One GPU per engine (tensor parallel 1). That is the only setting that has been validated; 7–8B models fit in one
  80 GB GPU with room for pinned sessions. Scale out with one engine per GPU.

Environment variables (`config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `SCRVL_ENABLED` | 1 | 0 = plain vLLM behaviour with the same flags |
| `SCRVL_K` | 6 | segments relocated per edit (largest first by `SCRVL_ORDER=size`) |
| `SCRVL_PROTECT` | 0 | never relocate the N spans nearest the question |
| `SCRVL_MAX_SESSIONS` | 32 | pinned sessions kept (LRU) |
| `SCRVL_BUDGET_FRAC` | 0.35 | share of the KV pool pinned sessions may hold |
| `SCRVL_SIDE_TOKENS` | 32768 | prompts longer than this are not pinned |
| `SCRVL_VERIFY` | 0 | recompute and diff every moved row (debug; slow) |
| `SCRVL_ALLOW_ASYNC` | 0 | allow async scheduling |

## Scripts

| Script | What it does |
|---|---|
| `bench_speedup.py --arm scr\|apc\|stock` | turn-2 time to first token: SCR vs. full prefill, vLLM prefix caching, no reuse |
| `validate_task.py --task vniah\|videomme\|lvb` | accuracy of vLLM + SCR vs. a session-less full prefill on the real vctx pipeline |
| `fidelity_eval.py` | answer-free KV / next-token fidelity, same metrics as `vctx.cli infra-eval` |
| `e2e_vctx.py`, `multiturn.py`, `conc_check.py`, `leak_check.py` | end-to-end, multi-turn, concurrency and pinned-block leak checks |
| `smoke_gpu.py`, `smoke_server.py` | first run on a new machine (offline engine / server) |

Results and the measurement setup are in the top-level [README](../README.md#serving-with-vllm).
