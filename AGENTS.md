# AGENTS.md — rules for coding agents working in this repository

The project has two **decoupled tracks**. They share one code base and one CLI. Each track may change only its own part of the code, and each one freezes the other track's part.

| | **infra track** | **edit track** |
|---|---|---|
| Goal | faster KV-cache reuse after a context edit, without losing accuracy | better context-edit rules (which segments to inspect, re-sample or delete) |
| What is frozen | the edit policy: `v0` (`vctx/edit/policies/v0.py`) | the infra: exact `prefix` rebuild (`vctx/infra/__init__.py: EDIT_TRACK_REBUILDER`) |
| What you change | `vctx/infra/**`, `vctx/engine.py`, `vctx/engine3.py`, `vctx/kvops.py`, `vctx/positions.py`, `vctx/vitcache.py`, `tests/infra/**`, `tests/test_correctness.py`, `docs/infra/**` | `vctx/edit/**` (one module per policy in `vctx/edit/policies/`), `tests/edit/**`, `docs/edit/**` |
| CLI | `python -m vctx.cli infra ...` | `python -m vctx.cli edit ...` |
| What is measured | **answer-free** cache fidelity vs. the exact `full` recompute (per-layer KV error, continuation-probe NLL/KL) and cost (prefill tokens, FLOPs, latency, memory) — see `docs/infra/EVAL.md`; accuracy only as a cross-check | **final accuracy only** (plus localization diagnostics); no timing is recorded |
| Typical hardware / data | 8×A800-80GB, **full** datasets | 1×A800-80GB, **sample** datasets |

Everything else is **shared**: `vctx/bench/**`, `vctx/cli.py`, `vctx/runtime.py`, `vctx/segments.py`, `vctx/policy.py`, `vctx/tasks/**`, `vctx/splits/**`, `scripts/**`, and the prompts. This includes the evaluation itself: datasets, splits, scoring and result format. Make changes to shared files in a separate PR labelled `shared`.

## Before you finish any change
1. `source env.sh && $PY -m pytest -q tests/test_tracks.py` must pass. It runs on CPU in seconds.
2. `python -m vctx.cli check-boundary --track <infra|edit>` must print `OK`. It lists every changed file outside your track.
3. Infra changes: also run `$PY -m pytest -q tests/test_correctness.py` on a GPU. It checks KV exactness at layer 0, prefix exactness, and that no-edit gives the same result as full. Run it once with `source env3.sh` for Qwen3-VL as well.
4. Edit changes: run your policy end-to-end on at least `--mode sample --limit 5`, and include its `summary.json` numbers in the PR description.

## Datasets and modes
- `--mode sample` uses the fixed subset in `vctx/splits/sample_v1.json`: V-NIAH 90 (10 per film × length cell), Video-MME 30, LongVideoBench 30. **Never edit this file.** A test pins its SHA-256. If a new sample is needed, add `sample_v2.json`; that is a shared change.
- `--mode full` uses V-NIAH 720, Video-MME long 180, and LongVideoBench (videos ≥ 20 min) 276.
- `--limit N` is for debugging only. Never report numbers from limited runs.

## Running
```bash
source env.sh                          # Qwen2.5-VL-7B (env3.sh: Qwen3-VL-8B; env3t.sh / env3moe.sh: Thinking models)
python -m vctx.cli list                # tasks, sample sizes, registered policies and rebuilders
python -m vctx.cli edit  --task vniah --mode sample --policy v0 --save-traj
python -m vctx.cli infra --task vniah --mode full   --rebuilder scr:K=6,r=0 --rebuilder scr:K=12,r=0 --with-oracle
python -m vctx.cli summarize           # summary.json per run + leaderboards
```
- Multi-GPU: add `--shard i --num-shards N`. Shards append to separate files of the same run.
- Runs resume automatically: finished question ids are skipped.
- Reasoning before answering: `--think-answer <tokens>`. Thinking during the edit belongs to the policy (see `v0_think`).

## Results
```
results/runs/<track>/<sample|full>/<task>/<run_name>/{config.json, records_shard*.jsonl, traj/<id>.json, summary.json}
results/runs/{infra,edit}_{sample,full}_leaderboard.csv
```
- `config.json` freezes the run. Resuming a run with a different policy, rebuilder, model or mode is an error, so pick a new `--run-name` instead.
- `--save-traj` writes one JSON file per question containing:
  - the initial segments;
  - the policy's prompts, raw outputs and thoughts;
  - the selection and the edited segments;
  - for every answer: option probabilities, top-5 next tokens and any reasoning text;
  - for infra runs: per-rebuilder stats.
- Sample and full results always go to different directories and different leaderboards. Do not mix them in tables.

## Adding an edit policy (edit track)
A complete example lives in `vctx/edit/policies/example_neighbors.py`, with its test in `tests/edit/test_example_policy.py`. The infra side is explained in `docs/infra/GUIDE.md`. Create `vctx/edit/policies/<name>.py`:
```python
from .. import EditDecision, register
from ... import policy as rule          # shared helpers: parse_selection, apply_edit, DENSE_FRAMES

@register
class MyPolicy:
    name = "my_policy"
    def __init__(self, k=3):            # --policy-arg k=5
        self.k = int(k)
    def edit(self, ctx):                # ctx: task, question, options, segments, n_segments, generate(), think()
        raw = "[" + ctx.generate(PROMPT + "[", max_new=24)
        sel = rule.parse_selection(raw, ctx.n_segments) or []
        return EditDecision(rule.apply_edit(ctx.segments, sel) if sel else ctx.segments, sel, bool(sel), {"raw": raw})
```
- The policy sees the initial context only through `ctx.generate` and `ctx.think`. It never sees the answer or the needle position.
- It may return any list of `Segment`s. Segments can be reordered, removed, or re-sampled with other `n_frames`, which must be even. Each segment's time span must stay inside the video.

## Adding a rebuild algorithm (infra track)
Rank it with the answer-free harness (`python -m vctx.cli trace` then `infra-eval`, see `docs/infra/EVAL.md`), not with
task accuracy. Register it in `vctx/infra/contrib.py` (or in a new module imported there) with `@register("name")`. The signature is `f(engine, old_state, new_blocks, **params) -> (state, logits, stats)`. Evaluate it with `vctx.cli infra --rebuilder name:k=v`. The exact `full` reference is always run alongside it.

## Do not
- Commit data, model weights, tokens, core dumps or third-party PDFs.
- Change seeds, prompts, splits or scoring inside one track.
- Report latency from the edit track. Its numbers are accuracy only.
