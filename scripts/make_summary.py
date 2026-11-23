"""Aggregate results/*.jsonl -> results/summary.csv, paper/tables/*.tex and paper/numbers.tex (macros used in text).

Every number in the paper text/tables comes from here."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper/tables")
os.makedirs(TAB, exist_ok=True)

ENV = json.load(open(os.path.join(RES, "env.json")))
P_LLM = ENV["params"]["llm_body"] + ENV["params"]["lm_head"]
P_VIT = ENV["params"]["vision"]
N_LAYERS, D_MODEL = 28, 3584
COND = ["uniform", "edit-full", "edit-prefix", "edit-scr", "oracle-full", "oracle-scr"]
REBUILD = ["edit-full", "edit-prefix", "edit-scr", "oracle-full", "oracle-scr"]
rows = []


def load(tag):
    recs = []
    for f in sorted(glob.glob(os.path.join(RES, f"{tag}_shard*.jsonl"))):
        recs += [json.loads(l) for l in open(f) if l.strip()]
    seen, out = set(), []
    for r in recs:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def add(metric, cond, subset, vals, ci=True):
    m, lo, hi = boot(vals) if ci else (float(np.mean(vals)), np.nan, np.nan)
    rows.append({"metric": metric, "condition": cond, "subset": subset, "n": len(vals), "value": m, "ci_lo": lo,
                 "ci_hi": hi})
    return m


def tflops(st, hw_patches_per_frame):
    llm = 2 * P_LLM * st["computed_tokens"] + 4 * N_LAYERS * D_MODEL * st["attn_ctx"]
    vit = 2 * P_VIT * st["vit_frames"] * hw_patches_per_frame
    return (llm + vit) / 1e12


def get(r, c, key):
    if c == "uniform":
        return r["uniform"][key]
    return r[c][key]


def cost_rows(recs, subset, conds, ppf):
    for c in conds:
        S = [r[c]["stats"] for r in recs]
        add("prefill_tokens", c, subset, [s["computed_tokens"] for s in S], ci=False)
        add("relocated_tokens", c, subset, [s["relocated_tokens"] for s in S], ci=False)
        add("reused_prefix_tokens", c, subset, [s["reused_prefix_tokens"] for s in S], ci=False)
        add("vit_frames", c, subset, [s["vit_frames"] for s in S], ci=False)
        add("latency_s", c, subset, [s["latency"] for s in S])
        add("llm_latency_s", c, subset, [s["latency"] - s["vit_time"] for s in S])
        add("vit_latency_s", c, subset, [s["vit_time"] for s in S], ci=False)
        add("peak_mem_gb", c, subset, [s["peak_mem_gb"] for s in S], ci=False)
        add("tflops", c, subset, [tflops(s, ppf) for s in S], ci=False)
        if c in ("edit-scr", "oracle-scr", "edit-prefix"):
            add("kl_vs_full", c, subset, [r[c]["kl"] for r in recs])
            add("top1_vs_full", c, subset, [float(r[c]["top1_same"]) for r in recs])
            ref = "edit-full" if c.startswith("edit") else "oracle-full"
            add("pred_agree_vs_full", c, subset, [float(r[c]["pred"] == r[ref]["pred"]) for r in recs])
        if c in ("edit-scr", "oracle-scr"):
            add("n_reloc", c, subset, [s["n_reloc"] for s in S], ci=False)
            add("delta_fail", c, subset, [s["delta_fail"] for s in S], ci=False)
    init = [r["init"] for r in recs]
    add("prefill_tokens", "initial", subset, [s["computed_tokens"] for s in init], ci=False)
    add("vit_frames", "initial", subset, [s["vit_frames"] for s in init], ci=False)
    add("latency_s", "initial", subset, [s["latency"] for s in init])
    add("llm_latency_s", "initial", subset, [s["latency"] - s["vit_time"] for s in init])
    add("peak_mem_gb", "initial", subset, [s["peak_mem_gb"] for s in init], ci=False)
    add("tflops", "initial", subset, [tflops(s, ppf) for s in init], ci=False)
    add("edit_tokens", "edit", subset, [r["edit_tokens"] for r in recs], ci=False)
    add("init_tokens", "initial", subset, [r["init_tokens"] for r in recs], ci=False)


def main():
    V = load("vniah")
    ppf_v = (308 // 14) * (448 // 14) / 2  # ViT patches per frame (2 frames per temporal patch)
    if V:
        for c in COND:
            add("acc", c, "vniah-all", [get(r, c, "correct") for r in V])
            for d in (20, 40, 60):
                add("acc", c, f"vniah-{d}m", [get(r, c, "correct") for r in V if r["duration_min"] == d])
            for lo in np.arange(0.1, 0.9, 0.2):
                sub = [r for r in V if lo <= r["needle_frac"] < lo + 0.2]
                add("acc_by_pos", c, f"{lo:.1f}-{lo + 0.2:.1f}", [get(r, c, "correct") for r in sub])
        for d in ("all", 20, 40, 60):
            sub = V if d == "all" else [r for r in V if r["duration_min"] == d]
            tag = "vniah-all" if d == "all" else f"vniah-{d}m"
            add("needle_seen_init", "uniform", tag, [len(r["needle_hit_init"]) > 0 for r in sub])
            add("loc_recall", "model-edit", tag, [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in sub])
        add("loc_recall_unseen", "model-edit", "vniah-all",
            [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in V if not r["needle_hit_init"]])
        add("loc_recall_seen", "model-edit", "vniah-all",
            [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in V if r["needle_hit_init"]])
        add("acc_edit_full_locok", "edit-full", "vniah-all",
            [r["edit-full"]["correct"] for r in V if set(r["model_sel"]) & set(r["oracle_sel"])])
        add("gpu_hours", "-", "vniah-all", [sum(r["wall"] for r in V) / 3600], ci=False)
        add("parse_ok_forced", "model-edit", "vniah-all", [r["parse_ok"] for r in V])
        add("parse_ok_plain", "model-edit", "vniah-all", [r["plain_parse_ok"] for r in V])
        add("acc_uniform_seen", "uniform", "vniah-all", [r["uniform"]["correct"] for r in V if r["needle_hit_init"]])
        add("acc_uniform_unseen", "uniform", "vniah-all",
            [r["uniform"]["correct"] for r in V if not r["needle_hit_init"]])
        cost_rows(V, "vniah-all", REBUILD, ppf_v)
        A = [r for r in V if "ablation" in r]
        for k, _ in (A[0]["ablation"].items() if A else []):
            add("abl_kl", k, "vniah-abl", [r["ablation"][k]["kl"] for r in A])
            add("abl_top1", k, "vniah-abl", [float(r["ablation"][k]["top1_same"]) for r in A])
            add("abl_acc", k, "vniah-abl", [r["ablation"][k]["correct"] for r in A])
            add("abl_pred_agree", k, "vniah-abl", [float(r["ablation"][k]["pred"] == r["edit-full"]["pred"]) for r in A])
            add("abl_prefill_tokens", k, "vniah-abl", [r["ablation"][k]["stats"]["computed_tokens"] for r in A], ci=False)
            add("abl_latency_s", k, "vniah-abl", [r["ablation"][k]["stats"]["latency"] for r in A], ci=False)
        add("abl_acc", "edit-full", "vniah-abl", [r["edit-full"]["correct"] for r in A])
        add("abl_prefill_tokens", "edit-full", "vniah-abl", [r["edit-full"]["stats"]["computed_tokens"] for r in A],
            ci=False)
        add("abl_prefill_tokens", "edit-prefix", "vniah-abl",
            [r["edit-prefix"]["stats"]["computed_tokens"] for r in A], ci=False)
    B = load("vniah64k")
    if B:
        ids = {r["id"] for r in B}
        V32 = [r for r in V if r["id"] in ids]
        for c in COND:
            add("acc", c, "vniah64k", [get(r, c, "correct") for r in B])
            add("acc", c, "vniah32k-matched", [get(r, c, "correct") for r in V32])
        add("needle_seen_init", "uniform", "vniah64k", [len(r["needle_hit_init"]) > 0 for r in B])
        add("loc_recall", "model-edit", "vniah64k", [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in B])
        add("needle_seen_init", "uniform", "vniah32k-matched", [len(r["needle_hit_init"]) > 0 for r in V32])
        add("loc_recall", "model-edit", "vniah32k-matched",
            [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in V32])
        from collections import Counter
        mode = Counter(tuple(r["model_sel"]) for r in B).most_common(1)[0][0]
        add("sel_mode_frac", "model-edit", "vniah64k", [tuple(r["model_sel"]) == mode for r in B], ci=False)
        add("sel_mode_segment", "model-edit", "vniah64k", [mode[0] if len(mode) == 1 else -1], ci=False)
        add("gpu_hours", "-", "vniah64k", [sum(r["wall"] for r in B) / 3600], ci=False)
        cost_rows(B, "vniah64k", REBUILD, ppf_v)
        cost_rows(V32, "vniah32k-matched", REBUILD, ppf_v)
    F = load("vniah_fa2")
    if F:
        ids = {r["id"] for r in F}
        Vm = [r for r in V if r["id"] in ids]
        for c in COND:
            add("acc", c, "vniah-fa2", [get(r, c, "correct") for r in F])
        cost_rows(F, "vniah-fa2", REBUILD, ppf_v)
        cost_rows(Vm, "vniah-sdpa-matched", REBUILD, ppf_v)
        add("gpu_hours", "-", "vniah-fa2", [sum(r["wall"] for r in F) / 3600], ci=False)
    P = load("append")
    if P:
        ids = {r["id"] for r in P}
        Vm = {r["id"]: r for r in V if r["id"] in ids}
        for c in ["uniform", "append-prefix", "append-full", "oracle-append-prefix", "oracle-append-full"]:
            add("acc", c, "vniah-append", [r[c]["correct"] for r in P])
        for c in ["edit-full", "edit-scr", "oracle-full"]:
            add("acc", c, "vniah-append", [Vm[r["id"]][c]["correct"] for r in P])
        for c in ["append-prefix", "append-full", "oracle-append-prefix"]:
            S_ = [r[c]["stats"] for r in P]
            add("prefill_tokens", c, "vniah-append", [x["computed_tokens"] for x in S_], ci=False)
            add("latency_s", c, "vniah-append", [x["latency"] for x in S_])
            add("vit_frames", c, "vniah-append", [x["vit_frames"] for x in S_], ci=False)
            add("tflops", c, "vniah-append", [tflops(x, ppf_v) for x in S_], ci=False)
        for c in ["edit-scr", "edit-full"]:
            add("prefill_tokens", c, "vniah-append", [Vm[r["id"]][c]["stats"]["computed_tokens"] for r in P], ci=False)
            add("latency_s", c, "vniah-append", [Vm[r["id"]][c]["stats"]["latency"] for r in P])
            add("ctx_tokens", c, "vniah-append", [Vm[r["id"]]["edit_tokens"] for r in P], ci=False)
        add("ctx_tokens", "append", "vniah-append", [r["append_tokens"] for r in P], ci=False)
        add("same_sel_as_main", "append", "vniah-append", [r["model_sel"] == Vm[r["id"]]["model_sel"] for r in P], ci=False)
        add("gpu_hours", "-", "vniah-append", [sum(r["wall"] for r in P) / 3600], ci=False)
    for qtag, qs in [("q3vl", "q3vl"), ("q3vlt", "q3vlt")]:
        Q = load(f"{qtag}_vniah")
        if Q:
            for c in COND:
                add("acc", c, f"{qs}-vniah-all", [get(r, c, "correct") for r in Q])
                for d in (20, 40, 60):
                    add("acc", c, f"{qs}-vniah-{d}m", [get(r, c, "correct") for r in Q if r["duration_min"] == d])
            add("needle_seen_init", "uniform", f"{qs}-vniah-all", [len(r["needle_hit_init"]) > 0 for r in Q])
            add("loc_recall", "model-edit", f"{qs}-vniah-all", [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in Q])
            add("loc_recall_unseen", "model-edit", f"{qs}-vniah-all",
                [bool(set(r["model_sel"]) & set(r["oracle_sel"])) for r in Q if not r["needle_hit_init"]])
            add("parse_ok_plain", "model-edit", f"{qs}-vniah-all", [r["plain_parse_ok"] for r in Q])
            add("parse_ok_forced", "model-edit", f"{qs}-vniah-all", [r["parse_ok"] for r in Q])
            cost_rows(Q, f"{qs}-vniah-all", REBUILD, (320 // 16) * (448 // 16) / 2)
            add("gpu_hours", "-", f"{qs}-vniah-all", [sum(r["wall"] for r in Q) / 3600], ci=False)
        QM = load(f"{qtag}_videomme")
        if QM:
            for c in COND[:4]:
                add("acc", c, f"{qs}-videomme-long", [get(r, c, "correct") for r in QM])
            cost_rows(QM, f"{qs}-videomme-long", REBUILD[:3], (256 // 16) * (448 // 16) / 2)
            add("gpu_hours", "-", f"{qs}-videomme-long", [sum(r["wall"] for r in QM) / 3600], ci=False)
        QL = load(f"{qtag}_lvb")
        if QL:
            for c in COND[:4]:
                add("acc", c, f"{qs}-lvb-long", [get(r, c, "correct") for r in QL])
            cost_rows(QL, f"{qs}-lvb-long", REBUILD[:3], (256 // 16) * (448 // 16) / 2)
            add("gpu_hours", "-", f"{qs}-lvb-long", [sum(r["wall"] for r in QL) / 3600], ci=False)
    M = load("videomme")
    if M:
        for c in COND[:4]:
            add("acc", c, "videomme-long", [get(r, c, "correct") for r in M])
        add("parse_ok_forced", "model-edit", "videomme-long", [r["parse_ok"] for r in M])
        add("parse_ok_plain", "model-edit", "videomme-long", [r["plain_parse_ok"] for r in M])
        add("gpu_hours", "-", "videomme-long", [sum(r["wall"] for r in M) / 3600], ci=False)
        add("n_videos", "-", "videomme-long", [len({r["film"] for r in M})], ci=False)
        add("duration_min", "-", "videomme-long", [r["duration_s"] / 60 for r in M], ci=False)
        cost_rows(M, "videomme-long", REBUILD[:3], (252 // 14) * (448 // 14) / 2)
    L = load("lvb")
    if L:
        for c in COND[:4]:
            add("acc", c, "lvb-long", [get(r, c, "correct") for r in L])
        add("parse_ok_forced", "model-edit", "lvb-long", [r["parse_ok"] for r in L])
        add("gpu_hours", "-", "lvb-long", [sum(r["wall"] for r in L) / 3600], ci=False)
        add("n_videos", "-", "lvb-long", [len({r["film"] for r in L})], ci=False)
        add("duration_min", "-", "lvb-long", [r["duration_s"] / 60 for r in L], ci=False)
        add("five_option", "-", "lvb-long", [len(r["uniform"]["opt_probs"]) == 5 for r in L], ci=False)
        cost_rows(L, "lvb-long", REBUILD[:3], (252 // 14) * (448 // 14) / 2)
    tn = json.load(open(os.path.join(RES, "test_numbers.json")))
    for k, v in tn.items():
        for kk, vv in v.items():
            if isinstance(vv, (int, float, bool)):
                rows.append({"metric": f"test:{k}:{kk}", "condition": "-", "subset": "tests", "n": 1,
                             "value": float(vv), "ci_lo": np.nan, "ci_hi": np.nan})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "summary.csv"), index=False)
    print(df.to_string(max_rows=400))


if __name__ == "__main__":
    sys.exit(main())
