"""README teaser figure (docs/fig_teaser.png). Reads only results/summary.csv and the infra-eval leaderboard."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = pd.read_csv(os.path.join(ROOT, "results/summary.csv"))
LB = pd.read_csv(os.path.join(ROOT, "results/runs/infra_eval_sample_leaderboard.csv"))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})
FULL, OURS = "#3B6FB6", "#E07B39"


def val(metric, cond, subset):
    r = S[(S.metric == metric) & (S.condition == cond) & (S.subset == subset)]
    return float(r["value"].iloc[0])


def lb(run, rebuilder, col):
    r = LB[(LB.task == "vniah_v0") & (LB.run == run) & (LB.rebuilder == rebuilder)]
    return float(r[col].iloc[0])


fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1.35, 1]})

# (a) rebuild latency after the edit, full recomputation vs. SCR-VL (K=6), Qwen2.5-VL-7B
benches = [("vniah-all", "V-NIAH\n(SDPA)"), ("vniah-fa2", "V-NIAH\n(FlashAttn-2)"),
           ("videomme-long", "Video-MME\nlong"), ("lvb-long", "LongVideoBench\n≥20 min")]
x = np.arange(len(benches))
w = 0.36
full = [val("latency_s", "edit-full", s) for s, _ in benches]
ours = [val("latency_s", "edit-scr", s) for s, _ in benches]
agree = [val("pred_agree_vs_full", "edit-scr", s) for s, _ in benches]
a.bar(x - w / 2, full, w, color=FULL, label="full recompute")
a.bar(x + w / 2, ours, w, color=OURS, label="SCR-VL (ours)")
for i in range(len(x)):
    a.text(x[i] + w / 2, ours[i] + 0.12, f"{full[i] / ours[i]:.1f}×", ha="center", va="bottom", fontsize=9,
           color=OURS, fontweight="bold")
a.set_xticks(x, [f"{lab}\n" + r"$\it{agree\ " + f"{100 * ag:.1f}" + r"\%}$" for (_, lab), ag in zip(benches, agree)])
a.set_ylabel("rebuild latency after the edit (s)")
a.set_ylim(0, max(full) * 1.18)
a.legend(loc="upper right", ncol=2)
a.set_title("(a) Same answers, faster rebuild (Qwen2.5-VL-7B, $K{=}6$)")

# (b) how many survivors to relocate: compute saved vs. divergence from full recomputation
pts = [("scr:K=3,r=0", "K=3"), ("scr:K=6,r=0", "K=6 (default)"), ("scr:K=12,r=0", "K=12"),
       ("scr_all:r=0", "all survivors")]
sav = [100 * lb("roundB_budget", r, "token_saving") for r, _ in pts]
kl = [lb("roundB_budget", r, "probe_kl") for r, _ in pts]
spd = [lb("roundB_budget", r, "speedup") for r, _ in pts]
b.plot(sav, kl, "-o", color=OURS, ms=5, lw=1.4)
pf = (100 * lb("roundB_budget", "prefix", "token_saving"), lb("roundB_budget", "prefix", "probe_kl"))
b.plot(*pf, "s", color=FULL, ms=5)
b.annotate("prefix reuse (exact)", pf, xytext=(8, -3), textcoords="offset points", fontsize=7.5, color=FULL)
offs = [(-8, 7, "right"), (-8, 7, "right"), (8, -16, "left"), (-8, 7, "right")]
for (_, lab), s_, k_, sp, (dx, dy, ha) in zip(pts, sav, kl, spd, offs):
    b.annotate(f"{lab}\n{sp:.2f}× faster", (s_, k_), xytext=(dx, dy), textcoords="offset points", ha=ha,
               fontsize=7.5)
b.set_xlabel("prefill tokens saved vs. full recompute (%)")
b.set_ylabel("divergence from full (probe KL, nats)")
b.set_xlim(-3, 72)
b.set_ylim(0, max(kl) * 1.35)
b.set_title(f"(b) Relocate more survivors: a compute knob ({int(lb('roundB_budget', 'full', 'n'))} V-NIAH q.)")

fig.tight_layout(w_pad=2.0)
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "docs/fig_teaser.png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
