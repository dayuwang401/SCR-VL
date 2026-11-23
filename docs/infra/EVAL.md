# Infra-only evaluation: how good is the KV reuse itself

The question this answers: **given the same edit, how close is a rebuilt cache to the exact one, and what did it cost?**
No task accuracy is involved. Accuracy on 720 V-NIAH questions has a 95% CI of about ±4 points, which is far wider than
the effect of any rebuild algorithm, so it cannot rank rebuilders. The metrics here are per-question and direct.

```bash
source env.sh
python -m vctx.cli trace      --task vniah --mode full --pattern v0                      # freeze the edits once
python -m vctx.cli infra-eval --task vniah --mode full --pattern v0 \
    --rebuilder scr:K=6,r=0 --rebuilder scr:K=12,r=0 --rebuilder prefix --repeats 3
python -m vctx.cli summarize                                                              # leaderboard
```

## 1. Edit traces: the edit is frozen, not re-run

`vctx.cli trace` writes `results/traces/<task>_<mode>_<pattern>[_<model>].jsonl`. Each line is one case: the task, the
question id, the **old** segment list and the **new** one. `infra-eval` replays those lists, so every rebuilder sees
byte-identical edits and no model sampling leaks into infra numbers. Trace files are small and can be committed.

Patterns (`--pattern`):

| pattern | what it does | what it stresses |
|---|---|---|
| `v0` | runs the frozen edit policy once and records what it selected | the real distribution of edits |
| `tail:n=` | delete the last n segments | **sanity**: nothing moves, Δ=0, SCR must equal `prefix` bit for bit |
| `delete_even:n=` | delete n even-numbered segments | survivors move, no new tokens |
| `delete_front:n=` | delete segments 2..n+1 | every survivor moves by the same large Δ |
| `densify:k=,f=` | densify k middle segments to f frames | survivors move forward, plus new tokens |
| `mixed:k=,n=` | densify k and delete n | v0-like, but deterministic |
| `shuffle:seed=` | reorder segments | moves in both directions, non-monotonic |

Synthetic patterns need no GPU and no model, so you can sweep edit magnitude systematically:
```bash
for n in 2 4 8 16; do
  python -m vctx.cli trace --task vniah --mode sample --pattern delete_even:n=$n
  python -m vctx.cli infra-eval --task vniah --mode sample --pattern delete_even:n=$n --rebuilder scr:K=6,r=0 --rebuilder prefix
done
```

## 2. What is measured

Each case runs the exact `full` recompute first (always added automatically) and compares every other rebuilder
against it on three levels, plus cost.

**Cache level** (`vctx/infra/metrics.py: kv_error`) — per-layer relative L2 error of K and V, reported separately for
the whole changed suffix and for the **relocated** token ranges only:
- `k0_rel_l2_reloc`: layer-0 keys of relocated tokens. Layer 0 depends only on the token itself, so the M-RoPE shift
  is exact there; this number is the *certificate* that the rotation is right. Measured about 3e-3 in bf16 (one ulp),
  versus 0.06–0.22 if the rotation is omitted.
- `k_rel_l2_mean`, `v_rel_l2_mean`: mean over layers. These grow with depth and quantify the real approximation,
  namely that relocated KV was computed against the old left context.

**Behaviour level** (`probe_error`) — the exact cache's **own greedy continuation** (default 32 tokens, after a neutral
prompt that opens an assistant turn) is used as a teacher-forced target for every candidate:
- `probe_nll_delta`: how many nats less likely that continuation becomes. 0 means indistinguishable.
- `probe_kl`: mean per-position KL. `probe_argmax_agree`: fraction of positions with the same argmax.

Using the model's own continuation matters: an arbitrary probe text has near-zero probability, so its NLL is dominated
by a couple of outlier positions and is far too noisy to compare algorithms.

**Distribution level** (`dist_error`) — KL, total variation, top-1 and top-5 agreement of the next-token distribution
at the last position. In our contexts this one **saturates** (the distribution right after the options is extremely
peaked, so KL reads 0.0000 for every rebuilder). Keep it as a check, but read the probe instead.

**Cost** (`cost_of`, `flops`) — hardware-independent: prefilled tokens, relocated tokens, reused prefix tokens, ViT
frames, and theoretical FLOPs
\[ 2P_{\text{LLM}}T + 4Ld\!\cdot\!A + 2P_{\text{ViT}}V \]
where `A` is the number of attended key positions summed over prefilled tokens. Measured: total / LLM-only / ViT
latency (`--repeats n` keeps the fastest run) and peak memory.

**Derived**: `token_saving`, `flops_saving`, `speedup`, `llm_speedup`, and `tflops_per_nat` = TFLOPs saved per nat of
probe NLL lost, i.e. the exchange rate between compute and fidelity.

## 3. The noise floor

Always include `--rebuilder prefix`. It is exact in exact arithmetic, so whatever error it shows is pure bf16 chunking
noise: `full` prefills the sequence in one forward, `prefix` in two, and bf16 accumulation order differs. The report
therefore also gives, for every candidate:
- `probe_kl_over_floor` and `k_err_over_floor`: the candidate's error divided by prefix's.

A candidate at or below 1 is indistinguishable from exact. Measured example (Qwen2.5-VL-7B, V-NIAH sample, v0 edits):

| rebuilder | prefill tok | reloc tok | token saving | FLOPs saving | speedup | k0 (reloc) | probe ΔNLL | KL / floor |
|---|---|---|---|---|---|---|---|---|
| full (ref) | 16,783 | 0 | 0 | 0 | 1.00 | – | – | – |
| scr K=6, r=0 | 11,609 | 4,398 | 31% | 37% | 1.64 | 3.0e-3 | 0.006 | 3.2 |
| scr K=6, r=16 | 11,705 | 4,302 | 30% | 36% | 1.65 | 3.0e-3 | 0.027 | 6.8 |
| prefix (floor) | 16,007 | 0 | 5% | 4% | 0.89 | 0 | −0.0006 | 1.0 |

and with larger edits (`delete_even:n=8`), K=12 trades fidelity for compute as expected: token saving 54%, speedup 5.4,
but probe ΔNLL 0.112 and KL 269× the floor, against 0.019 and 31× at K=6.

## 4. Output layout
```
results/traces/<task>_<mode>_<pattern>[_<model>].jsonl         frozen edits
results/runs/infra_eval/<sample|full>/<task>_<pattern>/<run>/  config.json, records_shard*.jsonl, summary.json
results/runs/infra_eval_<sample|full>_leaderboard.csv
```
`summary.json` also keeps `per_layer_k`, the mean key error at every layer, for depth plots. Records resume: finished
trace ids are skipped. Read the CSV with pandas; rebuilder labels contain commas (`scr:K=6,r=0`) and are quoted.

## 5. Method notes
- **Latency needs an idle GPU.** One model per card, nothing else on it, and `--repeats 3` or more. For LLM-side claims
  use `VCTX_ATTN=flash_attention_2`: with SDPA, prefilling on top of a cache needs an explicit mask and hides the gain
  (`prefix` is *slower* than `full` in the table above for exactly this reason).
- Fidelity numbers do not need an idle GPU; they are deterministic given the trace.
- `--with-answer` additionally records the option prediction, as a cross-check only. Do not use it to rank rebuilders.
- `--no-probe` skips the continuation probe when you only want cost numbers.
- `--layers 0,17,35` restricts the per-layer KV error to a few layers and makes long runs cheaper.
