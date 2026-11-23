"""Figures for the paper (results/*.pdf, copied into paper/figures). Reads results/summary.csv and the JSONL logs."""
import glob
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper/figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
})
C = {"uniform": "#9AA5B1", "edit-full": "#3B6FB6", "edit-prefix": "#7FA7D9", "edit-scr": "#E07B39",
     "oracle-full": "#5E4FA2", "oracle-scr": "#C9A0DC"}
LABEL = {"uniform": "uniform", "edit-full": "edit-full", "edit-prefix": "edit-prefix", "edit-scr": "edit-SCR (ours)",
         "oracle-full": "oracle-full", "oracle-scr": "oracle-SCR"}
S = pd.read_csv(os.path.join(RES, "summary.csv"))


def val(metric, cond, subset, col="value"):
    r = S[(S.metric == metric) & (S.condition == cond) & (S.subset == subset)]
    return float(r[col].iloc[0]) if len(r) else np.nan


def save(fig, name):
    p = os.path.join(RES, name)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    shutil.copy(p, os.path.join(FIG, name))
    plt.close(fig)


def fig_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True)
    for ax, metric, xl in [(axes[0], "tflops", "rebuild compute (TFLOPs)"), (axes[1], "latency_s", "rebuild latency (s)")]:
        for c in C:
            y, lo, hi = (val("acc", c, "vniah-all", k) for k in ("value", "ci_lo", "ci_hi"))
            x = 0.0 if c == "uniform" else val(metric, c, "vniah-all")
            ax.errorbar(x, 100 * y, yerr=[[100 * (y - lo)], [100 * (hi - y)]], fmt="o", ms=4.5, color=C[c],
                        mec="white", mew=0.5, elinewidth=0.7, capsize=1.5, label=LABEL[c], zorder=3)
        ax.set_xlabel(xl)
        ax.grid(alpha=0.25, lw=0.4)
        ax.set_xlim(left=-0.05 * ax.get_xlim()[1])
    axes[0].set_ylabel("V-NIAH accuracy (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 1.13), handletextpad=0.2, columnspacing=0.8)
    save(fig, "fig_pareto.pdf")


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.55))
    Ks = [1, 3, 6, 12]
    full_tok = val("abl_prefill_tokens", "edit-full", "vniah-abl")
    for ax, keys, xs, xl in [(axes[0], [f"K{k}_r0" for k in Ks], Ks, "relocated segments $K$ ($r{=}0$)"),
                             (axes[1], ["K6_r0", "K6_r16", "K6_r64"], [0, 16, 64], "repaired tokens $r$ ($K{=}6$)")]:
        kl = [val("abl_kl", k, "vniah-abl") for k in keys]
        ag = [100 * val("abl_pred_agree", k, "vniah-abl") for k in keys]
        tok = [100 * val("abl_prefill_tokens", k, "vniah-abl") / full_tok for k in keys]
        ax.plot(xs, kl, "o-", color="#E07B39", ms=3.5, lw=1, label="KL(full $\\|$ SCR)")
        ax.set_xticks(xs)
        ax.set_xlabel(xl)
        if xs == Ks:
            ax.set_yscale("log")
        else:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, -2))
            ax.yaxis.get_offset_text().set_fontsize(6)
        ax.grid(alpha=0.25, lw=0.4)
        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        ax2.plot(xs, ag, "s--", color="#3B6FB6", ms=3, lw=0.9, label="answer agrees w/ full (%)")
        ax2.plot(xs, tok, "^:", color="#9AA5B1", ms=3, lw=0.9, label="prefill tokens (% of full)")
        ax2.set_ylim(0, 105)
    axes[0].set_ylabel("KL (nats)")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), handletextpad=0.3,
               columnspacing=0.8)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_ablation.pdf")


def fig_position():
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.6), sharey=True)
    bins = ["0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9"]
    xs = np.arange(len(bins))
    for c in ["uniform", "edit-full", "edit-scr", "oracle-full"]:
        y = [100 * val("acc_by_pos", c, b) for b in bins]
        axes[0].plot(xs, y, "o-", color=C[c], ms=3, lw=1, label=LABEL[c])
        d = [100 * val("acc", c, f"vniah-{m}m") for m in (20, 40, 60)]
        axes[1].plot([20, 40, 60], d, "o-", color=C[c], ms=3, lw=1)
    seen = [100 * val("needle_seen_init", "uniform", f"vniah-{m}m") for m in (20, 40, 60)]
    axes[1].plot([20, 40, 60], seen, "k:", lw=0.8, label="needle sampled (init.)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(["10–30", "30–50", "50–70", "70–90"])
    axes[0].set_xlabel("needle position (% of video)")
    axes[1].set_xticks([20, 40, 60])
    axes[1].set_xlabel("haystack length (min)")
    axes[0].set_ylabel("accuracy (%)")
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.4)
        ax.axhline(25, color="#bbbbbb", lw=0.6, ls="--")
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = axes[1].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 1.14), handletextpad=0.3,
               columnspacing=0.8)
    save(fig, "fig_position.pdf")


def edited_rows(r):
    """Reconstruct initial vs edited layout of a record (same rules as vctx.policy / engine.run_scr)."""
    n = 32
    sel = set(r["model_sel"])
    status = {}
    for i in range(1, n + 1):
        status[i] = "dense" if i in sel else ("keep" if i % 2 == 1 else "del")
    order = [i for i in range(1, n + 1) if status[i] != "del"]
    first_change = next((k for k, i in enumerate(order) if i != k + 1 or status[i] == "dense"), len(order))
    surv_after = [(k, i) for k, i in enumerate(order) if k >= first_change and status[i] == "keep"]
    # largest first: kept segments differ in length only by the digits of their id label
    reloc = {i for _, i in sorted(surv_after, key=lambda t: (-len(str(t[1])), t[0]))[:6]}
    return status, reloc


def fig_timeline():
    V = []
    for f in sorted(glob.glob(os.path.join(RES, "vniah_shard*.jsonl"))):
        V += [json.loads(l) for l in open(f)]
    hit = [r for r in V if set(r["model_sel"]) & set(r["oracle_sel"]) and r["edit-scr"]["correct"]
           and not r["uniform"]["correct"]]
    miss = [r for r in V if not set(r["model_sel"]) & set(r["oracle_sel"]) and r["oracle-full"]["correct"]
            and not r["uniform"]["correct"] and not r["edit-full"]["correct"] and not r["edit-scr"]["correct"]]
    picks = [x for x in [(hit[0] if hit else None), (miss[0] if miss else None)] if x]
    fig, axes = plt.subplots(len(picks), 1, figsize=(6.9, 0.75 * len(picks) + 0.2))
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, picks):
        status, reloc = edited_rows(r)
        for i in range(1, 33):
            st = status[i]
            fc = {"keep": "#D9DEE5", "del": "white", "dense": "#3B6FB6"}[st]
            ax.add_patch(FancyBboxPatch((i - 0.45, 0.1), 0.9, 0.8, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=fc, ec="#E07B39" if i in reloc else "#8C96A3",
                                        lw=1.4 if i in reloc else 0.5, ls="--" if st == "del" else "-"))
        nf = r["needle_frac"] * 32 + 0.5
        ax.plot([nf], [1.12], marker="v", color="#C0392B", ms=5, clip_on=False)
        ax.set_xlim(0.4, 32.6)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([])
        ax.set_xticks([1, 8, 16, 24, 32])
        for sp in ("left", "bottom"):
            ax.spines[sp].set_visible(False)
        ok = lambda c: "right" if r[c]["correct"] else "wrong"
        ax.set_title(f"{r['id']}: model selected {r['model_sel']}, needle in segment {r['oracle_sel']}. "
                     f"uniform {ok('uniform')}  edit-full {ok('edit-full')}  edit-SCR {ok('edit-scr')}  "
                     f"oracle-full {ok('oracle-full')}", fontsize=7, loc="left")
    axes[-1].set_xlabel("segment id (time →)")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    hs = [Patch(fc="#D9DEE5", ec="#8C96A3", lw=0.5, label="kept (8 frames)"),
          Patch(fc="white", ec="#8C96A3", lw=0.5, ls="--", label="deleted"),
          Patch(fc="#3B6FB6", ec="#8C96A3", lw=0.5, label="densified (32 frames)"),
          Patch(fc="#D9DEE5", ec="#E07B39", lw=1.4, label="KV relocated by SCR-VL"),
          Line2D([], [], marker="v", color="#C0392B", lw=0, label="needle")]
    fig.legend(handles=hs, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.08 if len(picks) > 1 else 1.25))
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig_timeline.pdf")
    json.dump([p["id"] for p in picks], open(os.path.join(RES, "timeline_examples.json"), "w"))


if __name__ == "__main__":
    fig_pareto()
    fig_ablation()
    fig_position()
    fig_timeline()
    print("ok")
