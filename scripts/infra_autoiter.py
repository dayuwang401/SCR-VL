"""Automatic infra-track iteration: sweep rebuild algorithms on frozen edit traces, decide, refine, report.

Answer-free (see docs/infra/EVAL.md). Every round runs the exact `full` recompute as reference and `prefix` as the
bf16 noise floor, then picks the next round's candidates by a fixed rule, so the whole loop is reproducible:

GPUs: pass the cards to use with --gpus (default 0-3).

  A ordering   which survivors to relocate when more than K are available
  B budget K   the largest K whose fidelity still sits within FLOOR_MULT x the noise floor
  C repair     whether recomputing a few tokens of each relocated block (head / tail / visual) helps
  D generalize re-check the winner on edit patterns it was not tuned on

Usage: $PY scripts/infra_autoiter.py [--task vniah] [--mode sample] [--gpus 0,1,...] [--limit N] [--rounds A,B,C,D]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REPORT = os.path.join(ROOT, "results", "infra_autoiter_report.md")
STATE = os.path.join(ROOT, "results", "infra_autoiter_state.json")
BOARD = os.path.join(ROOT, "results", "runs", "infra_eval_{mode}_leaderboard.csv")
FLOOR_MULT = 20.0      # a candidate is "faithful enough" if its probe KL is within this multiple of the noise floor
SAVING_SLACK = 0.02    # when comparing orderings, treat token savings within 2 points as equal
PY = os.environ.get("PY", sys.executable)
COLS = ["rebuilder", "n", "prefill_tok", "reloc_tok", "tflops", "token_saving", "flops_saving", "latency_s",
        "llm_latency_s", "speedup", "k0_rel_l2_reloc", "k_rel_l2_mean", "probe_nll_delta", "probe_kl",
        "probe_kl_over_floor", "k_err_over_floor", "tflops_per_nat"]


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, cwd=ROOT, text=True, capture_output=True, **kw)


def ensure_trace(task, mode, pattern, limit, log):
    from vctx.infra import traces as T
    from vctx.runtime import MODEL_PATH
    tag = os.path.basename(MODEL_PATH.rstrip("/")) if pattern.startswith("v0") else None
    p = T.trace_path(ROOT, task, mode, pattern, tag)
    if not os.path.exists(p):
        log(f"  recording trace {pattern} ...")
        r = sh(f"{PY} -m vctx.cli trace --task {task} --mode {mode} --pattern '{pattern}'"
               + (f" --limit {limit}" if limit else ""))
        if r.returncode:
            raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    return p


def run_round(name, task, mode, pattern, specs, gpus, limit, repeats, log):
    """Run one infra-eval over the GPUs and return its leaderboard rows."""
    rb = " ".join(f"--rebuilder '{s}'" for s in specs + ["prefix"])
    base = (f"{PY} -m vctx.cli infra-eval --task {task} --mode {mode} --pattern '{pattern}' {rb} "
            f"--repeats {repeats} --run-name {name}" + (f" --limit {limit}" if limit else ""))
    procs = []
    for k, g in enumerate(gpus):
        cmd = f"CUDA_VISIBLE_DEVICES={g} {base} --shard {k} --num-shards {len(gpus)}"
        procs.append(subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=open(
            os.path.join(ROOT, "results", "logs", f"autoiter_{name}_g{g}.log"), "w"), stderr=subprocess.STDOUT))
        if k == 0:
            time.sleep(25)                      # let shard 0 create config.json before the others open the run
    rc = [p.wait() for p in procs]
    log(f"  shards finished rc={rc}")
    sh(f"{PY} -m vctx.cli summarize")
    df = pd.read_csv(BOARD.format(mode=mode))
    df = df[(df.run == name) & (df.pattern == pattern)]
    if df.empty:
        raise RuntimeError(f"round {name} produced no rows (see results/logs/autoiter_{name}_g*.log)")
    return df


def table(df):
    d = df[[c for c in COLS if c in df.columns]].copy()
    return d.to_markdown(index=False)


def pick_order(df, log):
    """Among orderings with (almost) the best token saving, take the most faithful one."""
    c = df[df.rebuilder.str.startswith(("scr:", "scr_early", "scr_late", "scr_small"))].dropna(subset=["probe_kl"])
    best = c.token_saving.max()
    c = c[c.token_saving >= best - SAVING_SLACK]
    w = c.sort_values("probe_kl").iloc[0]
    log(f"  best saving {best:.3f}; within slack: {list(c.rebuilder)}; most faithful: {w.rebuilder} "
        f"(probe_kl {w.probe_kl:.5f})")
    return w.rebuilder.split(":")[0]


def pick_k(df, log):
    """The largest budget whose probe KL stays within FLOOR_MULT of the noise floor."""
    c = df.dropna(subset=["probe_kl_over_floor"]).copy()
    c["K"] = c.rebuilder.str.extract(r"K=(\d+)").astype(float).fillna(1e9)
    ok = c[c.probe_kl_over_floor <= FLOOR_MULT]
    w = (ok.sort_values("K").iloc[-1] if len(ok) else c.sort_values("K").iloc[0])
    log(f"  within {FLOOR_MULT}x floor: {list(ok.rebuilder)}; chose {w.rebuilder} "
        f"(saving {w.token_saving:.3f}, kl/floor {w.probe_kl_over_floor:.1f})")
    return w.rebuilder


def pick_repair(df, baseline, log):
    """Adopt a repair variant only if it cuts probe KL by >10% without costing >2% more tokens."""
    c = df.dropna(subset=["probe_kl"])
    b = c[c.rebuilder == baseline].iloc[0]
    better = [r for _, r in c.iterrows() if r.rebuilder != baseline
              and r.probe_kl < 0.9 * b.probe_kl and r.prefill_tok <= 1.02 * b.prefill_tok]
    if not better:
        log(f"  no repair beats r=0 (kl {b.probe_kl:.5f}); keeping {baseline}")
        return baseline
    w = sorted(better, key=lambda r: r.probe_kl)[0]
    log(f"  repair helps: {w.rebuilder} kl {w.probe_kl:.5f} vs {b.probe_kl:.5f}")
    return w.rebuilder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="vniah")
    ap.add_argument("--mode", default="sample")
    ap.add_argument("--pattern", default="v0")
    ap.add_argument("--gpus", default="0,1,2,3", help="comma-separated GPU ids")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--rounds", default="A,B,C,D")
    a = ap.parse_args()
    gpus = [int(x) for x in a.gpus.split(",") if x != ""]
    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    out = open(REPORT, "a")

    def log(m):
        print(m, flush=True)
        out.write(m + "\n")
        out.flush()

    def section(t):
        log(f"\n## {t}\n")

    log(f"\n# infra auto-iteration — {time.strftime('%Y-%m-%d %H:%M')}\n")
    log(f"task={a.task} mode={a.mode} pattern={a.pattern} gpus={gpus} repeats={a.repeats} "
        f"limit={a.limit or 'all'} floor_mult={FLOOR_MULT}")
    ensure_trace(a.task, a.mode, a.pattern, a.limit, log)

    if "A" in a.rounds:
        section("Round A — which survivors to relocate (K=6 fixed)")
        df = run_round("roundA_order", a.task, a.mode, a.pattern,
                       ["scr:K=6,r=0", "scr_early:K=6,r=0", "scr_late:K=6,r=0", "scr_small:K=6,r=0"],
                       gpus, a.limit, a.repeats, log)
        log(table(df))
        state["order"] = pick_order(df, log)
        json.dump(state, open(STATE, "w"), indent=1)

    order = state.get("order", "scr")
    if "B" in a.rounds:
        section(f"Round B — budget sweep for `{order}`")
        specs = [f"{order}:K={k},r=0" for k in (3, 6, 12, 24)] + ["scr_all:r=0"]
        df = run_round("roundB_budget", a.task, a.mode, a.pattern, specs, gpus, a.limit, a.repeats, log)
        log(table(df))
        state["best"] = pick_k(df, log)
        json.dump(state, open(STATE, "w"), indent=1)

    best = state.get("best", f"{order}:K=6,r=0")
    if "C" in a.rounds:
        section(f"Round C — boundary repair on top of `{best}`")
        k = best.split("K=")[1].split(",")[0] if "K=" in best else "1000000000"
        specs = [best, f"scr:K={k},r=16", f"scr_tailrepair:K={k},r=16", f"scr_visrepair:K={k},r=16",
                 f"scr_visrepair:K={k},r=64"]
        df = run_round("roundC_repair", a.task, a.mode, a.pattern, list(dict.fromkeys(specs)), gpus, a.limit,
                       a.repeats, log)
        log(table(df))
        state["best"] = pick_repair(df, best, log)
        json.dump(state, open(STATE, "w"), indent=1)

    best = state.get("best", best)
    if "D" in a.rounds:
        section(f"Round D — does `{best}` generalize to other edit patterns?")
        for pat in ("delete_even:n=8", "densify:k=4,f=32", "delete_front:n=8"):
            ensure_trace(a.task, a.mode, pat, a.limit, log)
            df = run_round("roundD_" + pat.split(":")[0], a.task, a.mode, pat, [best, "scr:K=6,r=0"], gpus,
                           a.limit, a.repeats, log)
            log(f"\n### {pat}\n")
            log(table(df))
    section("Outcome")
    log(f"best configuration: **{state.get('best')}** (ordering round A: `{state.get('order')}`)")
    log(f"leaderboard: `results/runs/infra_eval_{a.mode}_leaderboard.csv`")
    out.close()


if __name__ == "__main__":
    main()
