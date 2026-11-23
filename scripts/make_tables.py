"""results/summary.csv -> paper/tables/*.tex and paper/numbers.tex. No number in the paper is typed by hand."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = pd.read_csv(os.path.join(ROOT, "results/summary.csv"))
TAB = os.path.join(ROOT, "paper/tables")
os.makedirs(TAB, exist_ok=True)
NAME = {"uniform": "uniform (no edit)", "edit-full": "edit + full recompute", "edit-prefix": "edit + prefix reuse",
        "edit-scr": "edit + SCR-VL (ours)", "oracle-full": "oracle edit + full", "oracle-scr": "oracle edit + SCR-VL"}


def v(metric, cond, subset, col="value"):
    r = S[(S.metric == metric) & (S.condition == cond) & (S.subset == subset)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def n(metric, cond, subset):
    r = S[(S.metric == metric) & (S.condition == cond) & (S.subset == subset)]
    return int(r["n"].iloc[0]) if len(r) else 0


def th(x):
    return f"{x:,.0f}".replace(",", "{,}")


def pct(x, d=1):
    return "--" if np.isnan(x) else f"{100 * x:.{d}f}"


def acc_cell(c, sub):
    m = v("acc", c, sub)
    if np.isnan(m):
        return "--"
    return f"{100 * m:.1f}\\,{{\\scriptsize[{100 * v('acc', c, sub, 'ci_lo'):.0f},{100 * v('acc', c, sub, 'ci_hi'):.0f}]}}"


def table_acc():
    subs = ["vniah-20m", "vniah-40m", "vniah-60m", "vniah-all", "videomme-long", "lvb-long"]
    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{4}{c}{V-NIAH (haystack length)} & Video-MME & LongVideoBench \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\\cmidrule(lr){7-7}",
         "Condition & 20 min & 40 min & 60 min & all & long & $\\geq$20 min \\\\",
         " & " + " & ".join(f"($n$={n('acc', 'uniform', s)})" for s in subs) + " \\\\", "\\midrule"]
    for c in NAME:
        if c == "oracle-full":
            L.append("\\midrule")
        L.append(NAME[c] + " & " + " & ".join(acc_cell(c, s) for s in subs) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_acc.tex"), "w").write("\n".join(L) + "\n")


def table_cost(sub="vniah-all", conds=("edit-full", "edit-prefix", "edit-scr", "oracle-full", "oracle-scr"),
               fname="tab_cost.tex"):
    L = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
         "Rebuild path & prefill & moved & ViT & TFLOPs & latency & LLM-only & mem \\\\",
         " & tokens & tokens & frames & & (s) & (s) & (GB) \\\\", "\\midrule"]
    rows = [("initial", "initial context")] + [(c, NAME[c].replace("edit + ", "").replace(" (ours)", "")) for c in conds]
    for c, lab in rows:
        if c == "oracle-full":
            L.append("\\midrule")
        moved = v("relocated_tokens", c, sub)
        L.append(f"{lab} & {v('prefill_tokens', c, sub):,.0f} & {'--' if np.isnan(moved) else f'{moved:,.0f}'} & "
                 f"{v('vit_frames', c, sub):.0f} & {v('tflops', c, sub):.0f} & {v('latency_s', c, sub):.2f} & "
                 f"{v('llm_latency_s', c, sub):.2f} & {v('peak_mem_gb', c, sub):.1f} \\\\")
        if c == "initial":
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, fname), "w").write("\n".join(L).replace(",", "{,}") + "\n")


def table_agree():
    L = ["\\begin{tabular}{lccc}", "\\toprule", "Path vs.\\ its full recompute & KL (nats) & top-1 token & answer \\\\",
         "\\midrule"]
    for c, sub in [("edit-prefix", "vniah-all"), ("edit-scr", "vniah-all"), ("oracle-scr", "vniah-all"),
                   ("edit-prefix", "videomme-long"), ("edit-scr", "videomme-long")]:
        if np.isnan(v("kl_vs_full", c, sub)):
            continue
        lab = {"edit-prefix": "prefix", "edit-scr": "SCR-VL, model edit", "oracle-scr": "SCR-VL, oracle edit"}[c]
        lab += " (V-NIAH)" if sub.startswith("vniah") else " (Video-MME)"
        L.append(f"{lab} & {v('kl_vs_full', c, sub):.4f} & {pct(v('top1_vs_full', c, sub))}\\% & "
                 f"{pct(v('pred_agree_vs_full', c, sub))}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_agree.tex"), "w").write("\n".join(L) + "\n")


def table_ablation():
    keys = ["K1_r0", "K3_r0", "K6_r0", "K12_r0", "K6_r16", "K6_r64"]
    L = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         "Setting & prefill tok. & latency (s) & KL & answer agree & acc. \\\\", "\\midrule"]
    L.append(f"full recompute & {v('abl_prefill_tokens', 'edit-full', 'vniah-abl'):,.0f} & -- & 0 & 100.0\\% & "
             f"{pct(v('abl_acc', 'edit-full', 'vniah-abl'))} \\\\")
    for k in keys:
        K, r = k[1:].split("_r")
        L.append(f"$K{{=}}{K}, r{{=}}{r}$ & {v('abl_prefill_tokens', k, 'vniah-abl'):,.0f} & "
                 f"{v('abl_latency_s', k, 'vniah-abl'):.2f} & {v('abl_kl', k, 'vniah-abl'):.4f} & "
                 f"{pct(v('abl_pred_agree', k, 'vniah-abl'))}\\% & {pct(v('abl_acc', k, 'vniah-abl'))} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_ablation.tex"), "w").write("\n".join(L).replace(",", "{,}") + "\n")


def table_budget():
    L = ["\\begin{tabular}{lrrrr}", "\\toprule",
         "Initial frames / segment & \\multicolumn{2}{c}{8 (32K budget)} & \\multicolumn{2}{c}{16 (64K budget)} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & acc. (\\%) & rebuild tok. & acc. (\\%) & rebuild tok. \\\\", "\\midrule"]
    A, B = "vniah32k-matched", "vniah64k"
    L.append(f"initial context & -- & {th(v('init_tokens', 'initial', A))} & -- & {th(v('init_tokens', 'initial', B))} \\\\")
    for c in NAME:
        tA = v("prefill_tokens", c, A) if c != "uniform" else np.nan
        tB = v("prefill_tokens", c, B) if c != "uniform" else np.nan
        f = lambda t: "--" if np.isnan(t) else th(t)
        L.append(f"{NAME[c]} & {acc_cell(c, A)} & {f(tA)} & {acc_cell(c, B)} & {f(tB)} \\\\")
    L.append(f"needle sampled initially & {pct(v('needle_seen_init', 'uniform', A))} & & "
             f"{pct(v('needle_seen_init', 'uniform', B))} & \\\\")
    L.append(f"selection hits needle & {pct(v('loc_recall', 'model-edit', A))} & & "
             f"{pct(v('loc_recall', 'model-edit', B))} & \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_budget.tex"), "w").write("\n".join(L) + "\n")


def table_models():
    models = [("", "Qwen2.5-VL-7B"), ("q3vl-", "Qwen3-VL-8B"), ("q3vlt-", "Qwen3-VL-8B-Thinking")]
    benches = [("vniah-all", "V-NIAH"), ("videomme-long", "Video-MME"), ("lvb-long", "LVB")]
    subs = lambda p: [p + b for b, _ in benches]
    k = len(benches)
    L = ["\\begin{tabular}{l" + "c" * k * len(models) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{m}}}" for _, m in models) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + k * i}-{1 + k * (i + 1)}}}" for i in range(len(models))),
         "Condition" + "".join(" & " + b for _, b in benches) * len(models) + " \\\\", "\\midrule"]
    for c in NAME:
        if c == "oracle-full":
            L.append("\\midrule")
        L.append(NAME[c] + "".join(f" & {pct(v('acc', c, x))}" for p, _ in models for x in subs(p)) + " \\\\")
    L.append("\\midrule")
    L.append("SCR-VL answer agreement" + "".join(
        f" & {pct(v('pred_agree_vs_full', 'edit-scr', x))}" for p, _ in models for x in subs(p)) + " \\\\")
    L.append("SCR-VL prefill saving" + "".join(
        f" & {pct(1 - v('prefill_tokens', 'edit-scr', x) / v('prefill_tokens', 'edit-full', x), 0)}"
        for p, _ in models for x in subs(p)) + " \\\\")
    L.append("SCR-VL rebuild speedup ($\\times$)" + "".join(
        f" & {v('latency_s', 'edit-full', x) / v('latency_s', 'edit-scr', x):.1f}" for p, _ in models for x in subs(p))
             + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_models.tex"), "w").write("\n".join(L) + "\n")


LB = os.path.join(ROOT, "results/runs/infra_eval_sample_leaderboard.csv")
INFRA_RUNS = {"sdpa": ("vniah_v0", "roundB_budget"), "fa2": ("vniah_v0", "loop_S9_fa2_ab75e1"),
              "mme": ("videomme_v0", "loop_S6_videomme_ab75e1"), "lvb": ("lvb_v0", "loop_S6_lvb_ab75e1")}


def lb(run, rebuilder, col):
    """One cell of the answer-free infra leaderboard (sample mode)."""
    if not os.path.exists(LB):
        return np.nan
    d = pd.read_csv(LB)
    task, name = INFRA_RUNS[run]
    r = d[(d.task == task) & (d.run == name) & (d.rebuilder == rebuilder)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def table_infra():
    rows = [("full", "full recompute"), ("prefix", "prefix reuse"), ("scr:K=3,r=0", "SCR-VL, $K{=}3$"),
            ("scr:K=6,r=0", "SCR-VL, $K{=}6$ (default)"), ("scr:K=12,r=0", "SCR-VL, $K{=}12$"),
            ("scr_all:r=0", "SCR-VL, all survivors")]
    f = lambda x, fmt: "--" if np.isnan(x) else format(x, fmt)
    L = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & prefill & TFLOPs & \\multicolumn{2}{c}{SDPA} & \\multicolumn{2}{c}{FlashAttention-2} & probe & probe \\\\",
         "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Rebuild path & saving & saving & latency (s) & speedup & latency (s) & speedup & KL & argmax agree \\\\",
         "\\midrule"]
    for rb, lab in rows:
        kl = "0" if rb == "full" else f(lb("sdpa", rb, "probe_kl"), ".4f")
        agree = "100.0" if rb == "full" else pct(lb("sdpa", rb, "probe_argmax_agree"))
        L.append(f"{lab} & {pct(lb('sdpa', rb, 'token_saving'), 0)}\\% & {pct(lb('sdpa', rb, 'flops_saving'), 0)}\\% & "
                 f"{f(lb('sdpa', rb, 'latency_s'), '.2f')} & {f(lb('sdpa', rb, 'speedup'), '.2f')} & "
                 f"{f(lb('fa2', rb, 'latency_s'), '.2f')} & {f(lb('fa2', rb, 'speedup'), '.2f')} & "
                 f"{kl} & {agree}\\% \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "tab_infra.tex"), "w").write("\n".join(L) + "\n")


def infra_macros(M):
    M["nInfra"] = f"{lb('sdpa', 'full', 'n'):.0f}"
    for rb, k in [("scr:K=6,r=0", "Six"), ("scr_all:r=0", "All"), ("prefix", "Prefix")]:
        M["infraTok" + k] = pct(lb("sdpa", rb, "token_saving"), 0)
        M["infraFlop" + k] = pct(lb("sdpa", rb, "flops_saving"), 0)
        M["infraSpeed" + k] = f"{lb('sdpa', rb, 'speedup'):.2f}"
        M["infraSpeedFA" + k] = f"{lb('fa2', rb, 'speedup'):.2f}"
        M["infraKL" + k] = f"{lb('sdpa', rb, 'probe_kl'):.4f}"
        M["infraAgree" + k] = pct(lb("sdpa", rb, "probe_argmax_agree"))
        M["infraKZero" + k] = f"{lb('sdpa', rb, 'k0_rel_l2_reloc'):.4f}" if rb != "prefix" else "--"
    M["infraLatFull"] = f"{lb('sdpa', 'full', 'latency_s'):.2f}"
    M["infraLatAll"] = f"{lb('sdpa', 'scr_all:r=0', 'latency_s'):.2f}"
    M["infraLatFAFull"] = f"{lb('fa2', 'full', 'latency_s'):.2f}"
    M["infraLatFAAll"] = f"{lb('fa2', 'scr_all:r=0', 'latency_s'):.2f}"
    for run, k in [("mme", "MME"), ("lvb", "LVB")]:
        M["nInfra" + k] = f"{lb(run, 'full', 'n'):.0f}"
        M["infraTokAll" + k] = pct(lb(run, "scr_all:r=0", "token_saving"), 0)
        M["infraSpeedAll" + k] = f"{lb(run, 'scr_all:r=0', 'speedup'):.2f}"
        M["infraKLAll" + k] = f"{lb(run, 'scr_all:r=0', 'probe_kl'):.4f}"
        M["infraKLSix" + k] = f"{lb(run, 'scr:K=6,r=0', 'probe_kl'):.4f}"


def macros():
    A = "vniah-all"
    M = {}
    M["nVniah"] = f"{n('acc', 'uniform', A)}"
    M["nAbl"] = f"{n('abl_kl', 'K6_r0', 'vniah-abl')}"
    for c, k in [("uniform", "Uni"), ("edit-full", "EditFull"), ("edit-prefix", "EditPrefix"), ("edit-scr", "EditScr"),
                 ("oracle-full", "OracleFull"), ("oracle-scr", "OracleScr")]:
        M["acc" + k] = pct(v("acc", c, A))
        for d in (20, 60):
            M[f"acc{k}{'Twenty' if d == 20 else 'Sixty'}"] = pct(v("acc", c, f"vniah-{d}m"))
        M["accMME" + k] = pct(v("acc", c, "videomme-long"))
    M["seenInit"] = pct(v("needle_seen_init", "uniform", A))
    M["seenInitTwenty"] = pct(v("needle_seen_init", "uniform", "vniah-20m"))
    M["seenInitSixty"] = pct(v("needle_seen_init", "uniform", "vniah-60m"))
    M["locRecall"] = pct(v("loc_recall", "model-edit", A))
    M["locRecallTwenty"] = pct(v("loc_recall", "model-edit", "vniah-20m"))
    M["locRecallSixty"] = pct(v("loc_recall", "model-edit", "vniah-60m"))
    M["locRecallUnseen"] = pct(v("loc_recall_unseen", "model-edit", A))
    M["locRecallSeen"] = pct(v("loc_recall_seen", "model-edit", A))
    M["accEditFullLocOK"] = pct(v("acc_edit_full_locok", "edit-full", A))
    M["nLocOK"] = f"{n('acc_edit_full_locok', 'edit-full', A)}"
    M["gpuHoursVniah"] = f"{v('gpu_hours', '-', A):.1f}"
    M["gpuHoursBudget"] = f"{v('gpu_hours', '-', 'vniah64k'):.1f}"
    M["selModeSeg"] = f"{v('sel_mode_segment', 'model-edit', 'vniah64k'):.0f}"
    M["selModeBudget"] = pct(v("sel_mode_frac", "model-edit", "vniah64k"))
    M["seenInitBudget"] = pct(v("needle_seen_init", "uniform", "vniah64k"))
    M["locRecallBudget"] = pct(v("loc_recall", "model-edit", "vniah64k"))
    M["nBudget"] = f"{n('acc', 'uniform', 'vniah64k')}"
    M["accUniBudget"] = pct(v("acc", "uniform", "vniah64k"))
    M["accEditFullBudget"] = pct(v("acc", "edit-full", "vniah64k"))
    M["accOracleFullBudget"] = pct(v("acc", "oracle-full", "vniah64k"))
    M["accUniMatched"] = pct(v("acc", "uniform", "vniah32k-matched"))
    M["accEditFullMatched"] = pct(v("acc", "edit-full", "vniah32k-matched"))
    M["accOracleFullMatched"] = pct(v("acc", "oracle-full", "vniah32k-matched"))
    M["agreeScrBudget"] = pct(v("pred_agree_vs_full", "edit-scr", "vniah64k"))
    M["tokSaveFullBudget"] = pct(1 - v("prefill_tokens", "edit-scr", "vniah64k") / v("prefill_tokens", "edit-full", "vniah64k"), 0)
    M["tokInitBudget"] = f"{v('init_tokens', 'initial', 'vniah64k'):,.0f}".replace(",", "{,}")
    M["gpuHoursMME"] = f"{v('gpu_hours', '-', 'videomme-long'):.1f}"
    M["accUniSeen"] = pct(v("acc_uniform_seen", "uniform", A))
    M["accUniUnseen"] = pct(v("acc_uniform_unseen", "uniform", A))
    M["parsePlain"] = pct(v("parse_ok_plain", "model-edit", A))
    M["parseForced"] = pct(v("parse_ok_forced", "model-edit", A))
    M["parsePlainMME"] = pct(v("parse_ok_plain", "model-edit", "videomme-long"))
    for c, k in [("edit-full", "Full"), ("edit-prefix", "Prefix"), ("edit-scr", "Scr"), ("oracle-scr", "OracleScr"),
                 ("oracle-full", "OracleFull")]:
        M["tok" + k] = f"{v('prefill_tokens', c, A):,.0f}".replace(",", "{,}")
        M["lat" + k] = f"{v('latency_s', c, A):.2f}"
        M["llmLat" + k] = f"{v('llm_latency_s', c, A):.2f}"
        M["vitLat" + k] = f"{v('vit_latency_s', c, A):.2f}"
        M["flop" + k] = f"{v('tflops', c, A):.0f}"
        M["vit" + k] = f"{v('vit_frames', c, A):.0f}"
    M["tokInit"] = f"{v('init_tokens', 'initial', A):,.0f}".replace(",", "{,}")
    M["tokEdit"] = f"{v('edit_tokens', 'edit', A):,.0f}".replace(",", "{,}")
    M["latInit"] = f"{v('latency_s', 'initial', A):.2f}"
    M["relocTok"] = f"{v('relocated_tokens', 'edit-scr', A):,.0f}".replace(",", "{,}")
    M["nReloc"] = f"{v('n_reloc', 'edit-scr', A):.1f}"
    M["deltaFail"] = f"{v('delta_fail', 'edit-scr', A):.0f}"
    r = lambda a, b: 1 - v(a[0], a[1], A) / v(b[0], b[1], A)
    M["tokSaveFull"] = pct(r(("prefill_tokens", "edit-scr"), ("prefill_tokens", "edit-full")), 0)
    M["tokSavePrefix"] = pct(r(("prefill_tokens", "edit-scr"), ("prefill_tokens", "edit-prefix")), 0)
    M["flopSaveFull"] = pct(r(("tflops", "edit-scr"), ("tflops", "edit-full")), 0)
    M["latSaveFull"] = pct(r(("latency_s", "edit-scr"), ("latency_s", "edit-full")), 0)
    M["llmLatSaveFull"] = pct(r(("llm_latency_s", "edit-scr"), ("llm_latency_s", "edit-full")), 0)
    M["speedFull"] = f"{v('latency_s', 'edit-full', A) / v('latency_s', 'edit-scr', A):.1f}"
    M["speedPrefix"] = f"{v('latency_s', 'edit-prefix', A) / v('latency_s', 'edit-scr', A):.1f}"
    M["vitSave"] = pct(1 - v("vit_frames", "edit-scr", A) / v("vit_frames", "edit-full", A), 0)
    for c, k in [("edit-scr", "Scr"), ("oracle-scr", "OracleScr"), ("edit-prefix", "Prefix")]:
        M["kl" + k] = f"{v('kl_vs_full', c, A):.4f}"
        M["top" + k] = pct(v("top1_vs_full", c, A))
        M["agree" + k] = pct(v("pred_agree_vs_full", c, A))
    M["klScrMME"] = f"{v('kl_vs_full', 'edit-scr', 'videomme-long'):.4f}"
    M["agreeScrMME"] = pct(v("pred_agree_vs_full", "edit-scr", "videomme-long"))
    M["tokSaveFullMME"] = pct(1 - v("prefill_tokens", "edit-scr", "videomme-long") / v("prefill_tokens", "edit-full",
                                                                                        "videomme-long"), 0)
    M["speedFullMME"] = f"{v('latency_s', 'edit-full', 'videomme-long') / v('latency_s', 'edit-scr', 'videomme-long'):.1f}"
    M["nMME"] = f"{n('acc', 'uniform', 'videomme-long')}"
    M["nMMEvid"] = f"{v('n_videos', '-', 'videomme-long'):.0f}" if n("n_videos", "-", "videomme-long") else "0"
    M["durMME"] = f"{v('duration_min', '-', 'videomme-long'):.0f}"
    # LongVideoBench (videos >= 20 min), three models
    for p, k in [("", ""), ("q3vl-", "Q"), ("q3vlt-", "T")]:
        X = p + "lvb-long"
        for c, kk in [("uniform", "Uni"), ("edit-full", "EditFull"), ("edit-prefix", "EditPrefix"),
                      ("edit-scr", "EditScr")]:
            M["accLVB" + k + kk] = pct(v("acc", c, X))
        M["agreeScrLVB" + k] = pct(v("pred_agree_vs_full", "edit-scr", X))
        M["tokSaveLVB" + k] = pct(1 - v("prefill_tokens", "edit-scr", X) / v("prefill_tokens", "edit-full", X), 0)
        M["latFullLVB" + k] = f"{v('latency_s', 'edit-full', X):.2f}"
        M["latScrLVB" + k] = f"{v('latency_s', 'edit-scr', X):.2f}"
        M["speedLVB" + k] = f"{v('latency_s', 'edit-full', X) / v('latency_s', 'edit-scr', X):.1f}"
        M["gpuHoursLVB" + k] = f"{v('gpu_hours', '-', X):.1f}"
    M["klScrLVB"] = f"{v('kl_vs_full', 'edit-scr', 'lvb-long'):.4f}"
    M["nLVB"] = f"{n('acc', 'uniform', 'lvb-long')}"
    M["nLVBvid"] = f"{v('n_videos', '-', 'lvb-long'):.0f}"
    M["durLVB"] = f"{v('duration_min', '-', 'lvb-long'):.0f}"
    M["fiveOptLVB"] = pct(v("five_option", "-", "lvb-long"), 0)
    infra_macros(M)
    for k in ["K1_r0", "K3_r0", "K6_r0", "K12_r0", "K6_r16", "K6_r64"]:
        nm = k.replace("_", "").replace("K", "K").replace("12", "Twelve").replace("16", "Sixteen").replace(
            "64", "SixtyFour").replace("1", "One").replace("3", "Three").replace("6", "Six").replace("0", "Zero")
        M["abl" + nm + "KL"] = f"{v('abl_kl', k, 'vniah-abl'):.4f}"
        M["abl" + nm + "Agree"] = pct(v("abl_pred_agree", k, "vniah-abl"))
    t = lambda key: v(key, "-", "tests")
    M["testRelErr"] = f"{t('test:layer0_key:max_rel_err'):.4f}"
    M["testAbsErr"] = f"{t('test:layer0_key:max_abs_err'):.2f}"
    M["testMaxKey"] = f"{t('test:layer0_key:max_abs_key'):.0f}"
    M["testNoShift"] = f"{t('test:layer0_key:rel_err_without_shift_min'):.3f}"
    M["testNoEditKL"] = f"{t('test:no_edit_scr_vs_full:kl'):.1e}"
    M["testPrefixKL"] = f"{t('test:prefix_vs_full:kl'):.4f}"
    M["testSegs"] = f"{t('test:position_consistency:segments_checked'):.0f}"
    # flash-attention-2 latency re-measurement (same questions under sdpa: vniah-sdpa-matched)
    F, Fs = "vniah-fa2", "vniah-sdpa-matched"
    M["nFA"] = f"{n('latency_s', 'edit-full', F)}"
    for c, k in [("edit-full", "Full"), ("edit-prefix", "Prefix"), ("edit-scr", "Scr")]:
        M["latFA" + k] = f"{v('latency_s', c, F):.2f}"
        M["llmLatFA" + k] = f"{v('llm_latency_s', c, F):.2f}"
        M["latSD" + k] = f"{v('latency_s', c, Fs):.2f}"
        M["llmLatSD" + k] = f"{v('llm_latency_s', c, Fs):.2f}"
    M["speedFA"] = f"{v('latency_s', 'edit-full', F) / v('latency_s', 'edit-scr', F):.1f}"
    M["llmSaveFA"] = pct(1 - v("llm_latency_s", "edit-scr", F) / v("llm_latency_s", "edit-full", F), 0)
    M["agreeScrFA"] = pct(v("pred_agree_vs_full", "edit-scr", F))
    # edit-append control
    P = "vniah-append"
    M["nAppend"] = f"{n('acc', 'append-prefix', P)}"
    M["accAppend"] = pct(v("acc", "append-prefix", P))
    M["accAppendFull"] = pct(v("acc", "append-full", P))
    M["accOracleAppend"] = pct(v("acc", "oracle-append-prefix", P))
    M["accEditScrAppendSet"] = pct(v("acc", "edit-scr", P))
    M["accOracleFullAppendSet"] = pct(v("acc", "oracle-full", P))
    M["accUniAppendSet"] = pct(v("acc", "uniform", P))
    M["tokAppend"] = th(v("prefill_tokens", "append-prefix", P)) if n("prefill_tokens", "append-prefix", P) else "--"
    M["latAppend"] = f"{v('latency_s', 'append-prefix', P):.2f}"
    M["ctxAppend"] = th(v("ctx_tokens", "append", P)) if n("ctx_tokens", "append", P) else "--"
    M["tokScrAppendSet"] = th(v("prefill_tokens", "edit-scr", P)) if n("prefill_tokens", "edit-scr", P) else "--"
    M["latScrAppendSet"] = f"{v('latency_s', 'edit-scr', P):.2f}"
    M["ctxEditAppendSet"] = th(v("ctx_tokens", "edit-scr", P)) if n("ctx_tokens", "edit-scr", P) else "--"
    M["sameSelAppend"] = pct(v("same_sel_as_main", "append", P))
    # second model
    Q = "q3vl-vniah-all"
    M["nQ"] = f"{n('acc', 'uniform', Q)}"
    for c, k in [("uniform", "Uni"), ("edit-full", "EditFull"), ("edit-scr", "EditScr"), ("oracle-full", "OracleFull"),
                 ("oracle-scr", "OracleScr")]:
        M["accQ" + k] = pct(v("acc", c, Q))
        M["accQMME" + k] = pct(v("acc", c, "q3vl-videomme-long"))
    M["agreeQScr"] = pct(v("pred_agree_vs_full", "edit-scr", Q))
    M["klQScr"] = f"{v('kl_vs_full', 'edit-scr', Q):.4f}"
    M["agreeQOracleScr"] = pct(v("pred_agree_vs_full", "oracle-scr", Q))
    M["tokSaveQ"] = pct(1 - v("prefill_tokens", "edit-scr", Q) / v("prefill_tokens", "edit-full", Q), 0)
    M["speedQ"] = f"{v('latency_s', 'edit-full', Q) / v('latency_s', 'edit-scr', Q):.1f}"
    M["locRecallQ"] = pct(v("loc_recall", "model-edit", Q))
    M["locRecallUnseenQ"] = pct(v("loc_recall_unseen", "model-edit", Q))
    M["seenInitQ"] = pct(v("needle_seen_init", "uniform", Q))
    M["agreeQScrMME"] = pct(v("pred_agree_vs_full", "edit-scr", "q3vl-videomme-long"))
    M["nQMME"] = f"{n('acc', 'uniform', 'q3vl-videomme-long')}"
    # third model: Qwen3-VL-8B-Thinking
    Q = "q3vlt-vniah-all"
    M["nT"] = f"{n('acc', 'uniform', Q)}"
    for c, k in [("uniform", "Uni"), ("edit-full", "EditFull"), ("edit-scr", "EditScr"), ("oracle-full", "OracleFull"),
                 ("oracle-scr", "OracleScr")]:
        M["accT" + k] = pct(v("acc", c, Q))
        M["accTMME" + k] = pct(v("acc", c, "q3vlt-videomme-long"))
    M["agreeTScr"] = pct(v("pred_agree_vs_full", "edit-scr", Q))
    M["klTScr"] = f"{v('kl_vs_full', 'edit-scr', Q):.4f}"
    M["agreeTOracleScr"] = pct(v("pred_agree_vs_full", "oracle-scr", Q))
    M["tokSaveT"] = pct(1 - v("prefill_tokens", "edit-scr", Q) / v("prefill_tokens", "edit-full", Q), 0)
    M["speedT"] = f"{v('latency_s', 'edit-full', Q) / v('latency_s', 'edit-scr', Q):.1f}"
    M["locRecallT"] = pct(v("loc_recall", "model-edit", Q))
    M["locRecallUnseenT"] = pct(v("loc_recall_unseen", "model-edit", Q))
    M["seenInitT"] = pct(v("needle_seen_init", "uniform", Q))
    M["agreeTScrMME"] = pct(v("pred_agree_vs_full", "edit-scr", "q3vlt-videomme-long"))
    M["nTMME"] = f"{n('acc', 'uniform', 'q3vl-videomme-long')}"
    import json as _json
    for fn, k in [("test_numbers_qwen3vl.json", "Q"), ("test_numbers_qwen3vl_thinking.json", "T")]:
        tq = os.path.join(ROOT, "results", fn)
        if os.path.exists(tq):
            dq = _json.load(open(tq))
            M["testRelErr" + k] = f"{dq['layer0_key']['max_rel_err']:.4f}"
            M["testNoShift" + k] = f"{dq['layer0_key']['rel_err_without_shift_min']:.3f}"
        else:
            M["testRelErr" + k] = M["testNoShift" + k] = "--"
    for key in ["gpu_hours"]:
        for sub, nm in [("vniah-fa2", "FA"), ("vniah-append", "Append"), ("q3vl-vniah-all", "Q"),
                        ("q3vl-videomme-long", "QMME"), ("q3vlt-vniah-all", "T"), ("q3vlt-videomme-long", "TMME")]:
            M["gpuHours" + nm] = f"{v(key, '-', sub):.1f}"
    out = ["% generated by scripts/make_tables.py from results/summary.csv -- do not edit"]
    out += [f"\\newcommand{{\\{k}}}{{{val}}}" for k, val in M.items()]
    open(os.path.join(ROOT, "paper/numbers.tex"), "w").write("\n".join(out) + "\n")
    bad = [k for k, val in M.items() if "nan" in val]
    if bad:
        print("WARNING nan macros:", bad)


if __name__ == "__main__":
    table_acc()
    table_cost()
    if n("prefill_tokens", "edit-scr", "videomme-long"):
        table_cost("videomme-long", ("edit-full", "edit-prefix", "edit-scr"), "tab_cost_mme.tex")
    if n("prefill_tokens", "edit-scr", "lvb-long"):
        table_cost("lvb-long", ("edit-full", "edit-prefix", "edit-scr"), "tab_cost_lvb.tex")
    table_agree()
    table_ablation()
    if n("acc", "uniform", "vniah64k"):
        table_budget()
    table_models()
    table_infra()
    macros()
    print(open(os.path.join(ROOT, "paper/numbers.tex")).read())
