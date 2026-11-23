# Infra track guide: KV-cache rebuild after a context edit

Track: infra. Frozen: edit policy `v0` (`vctx/edit/policies/v0.py`). Measured: accuracy and latency.

## What happens per question (`vctx/bench/runner.py: run`)
1. `Engine.run_full(blocks0, store_vit=True)` prefills the initial context, about 23.5K tokens. Each segment's ViT output is stored in `ViTCache`, keyed by a content hash.
2. Policy `v0` produces the edited segment list. `build_blocks` turns it into blocks. Unchanged segments keep their content hash.
3. Every rebuilder in `--rebuilder ...`, plus the exact `full` reference, rebuilds a cache for the edited blocks starting from the same initial state `st0`. Each rebuilder is then scored by answering from its cache. Recorded per rebuilder:
   - `pred`, `correct`;
   - `agree_ref` / `kl_ref`, i.e. full-vocabulary KL between the reference's and this rebuilder's first-token distributions;
   - `stats`: `latency`, `llm_latency`, `vit_time`, `computed_tokens`, `relocated_tokens`, `reused_prefix_tokens`, `n_reloc`, `delta_fail`, `attn_ctx`, `peak_mem_gb`.
4. With `--with-oracle` (V-NIAH only), the same is done for the needle-oracle edit.

## Built-in rebuilders (`vctx/infra/__init__.py`, implemented in `vctx/engine.py`)
| name | what it does | exact? |
|---|---|---|
| `full` | prefill the whole new sequence and re-run the ViT for every segment | yes (reference) |
| `prefix` | copy KV up to the first block whose content hash differs; prefill the rest, ViT included | yes, up to fp order |
| `scr:K=,r=` | SCR-VL (`Engine.run_scr`): exact prefix, then up to K surviving segments (largest first) are relocated by re-rotating their cached keys by Δ; everything else is prefilled on the rebuilt cache, using cached ViT outputs; `r` > 0 recomputes the first r tokens of each relocated segment | no beyond layer 0 |

SCR-VL details:
- **M-RoPE shift**: `vctx/kvops.py: shift_keys`. Keys are rotated in fp32. Values are left unchanged.
- **Uniform-Δ check**: `vctx/positions.py: uniform_delta`. A segment whose `t/h/w` deltas are not all equal is recomputed instead of relocated and counted in `delta_fail`.
- **Qwen3-VL**: `vctx/engine3.py`. It handles per-temporal-patch timestamp tokens, interleaved M-RoPE (the rotation is still Δ·θ_i when all components share Δ), and DeepStack features, which are passed only for prefilled visual tokens.

## Adding an algorithm
```python
# vctx/infra/contrib.py
from . import register
@register("scr_neighbors")
def scr_neighbors(engine, old, blocks, K=6, repair_neighbors=1):
    ...                                   # use engine.layout / engine.embed / engine.forward / kvops helpers
    return state, logits, stats           # stats: start from vctx.engine.new_stats(), fill latency etc.
```
Run it with `python -m vctx.cli infra --task vniah --mode full --rebuilder scr_neighbors:K=6 --rebuilder scr:K=6,r=0`.

## Answer-free evaluation (use this to rank rebuilders)
Accuracy cannot resolve differences between rebuilders (±4 points of CI on 720 questions). Use the dedicated harness
instead, documented in `docs/infra/EVAL.md`:
```bash
python -m vctx.cli trace      --task vniah --mode full --pattern v0
python -m vctx.cli infra-eval --task vniah --mode full --pattern v0 \
    --rebuilder <yours> --rebuilder scr:K=6,r=0 --rebuilder prefix --repeats 3
python -m vctx.cli summarize
```
It replays frozen edits and reports per-layer KV error, a continuation-probe NLL/KL, prefilled tokens, FLOPs, latency
and memory, all relative to the exact `full` recompute and to the bf16 noise floor given by `prefix`.

## Acceptance checklist for a new rebuilder
- `tests/test_correctness.py` passes on Qwen2.5-VL (`env.sh`) and Qwen3-VL (`env3.sh`). Add a test of the new algorithm's exactness claims to `tests/infra/`.
- On the full sets, the new rebuilder must be compared with `scr:K=6,r=0` and with `full`. Report:
  - `delta_acc_vs_ref`;
  - `agree_ref`;
  - `kl_ref`;
  - `speedup_vs_ref`, both total and LLM-only;
  - `token_saving_vs_ref`;
  - `peak_mem_gb`.

  These come from `infra_full_leaderboard.csv`.
- Latency methodology:
  - Run one model per GPU, with nothing else on that GPU.
  - Each worker does an untimed warm-up.
  - Use `torch.cuda.synchronize()` around each rebuild.
  - Use `VCTX_ATTN=flash_attention_2` for LLM-side latency claims; SDPA with an explicit mask hides the gain (see paper §4.3).
