"""Method overview schematic (paper Figure 1)."""
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "pdf.fonttype": 42})
GREY, GREY_E = "#DCE2EA", "#8C96A3"
BLUE, BLUE_L = "#3B6FB6", "#BFD3EE"
ORANGE, PURPLE = "#E07B39", "#6C5BB0"


def box(ax, x, y, w, h, fc, ec=GREY_E, text=None, tc="black", lw=0.6, ls="-", fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=lw,
                                ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="bold" if bold else None)


def arrow(ax, a, b, color=GREY_E, ls="-", lw=0.8, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=7, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def panel_a(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    # initial sparse context
    ax.text(0.05, 2.75, "initial context: 32 segments $\\times$ 8 low-fps frames", fontsize=7, color="#333333")
    xs = [0.05 + i * 0.6 for i in range(8)]
    for i, x in enumerate(xs):
        box(ax, x, 2.05, 0.5, 0.5, GREY, text=f"$s_{{{i + 1}}}$")
    box(ax, 4.9, 2.05, 0.75, 0.5, "#F3E9F9", ec=PURPLE, text="$q$")
    # localisation
    box(ax, 6.2, 2.05, 1.7, 0.5, "white", ec=PURPLE, ls="--", text="VLM: [4, 5]", tc=PURPLE)
    arrow(ax, (5.68, 2.3), (6.18, 2.3), color=PURPLE)
    ax.text(5.93, 2.6, "1 localize", ha="center", fontsize=6.5, color=PURPLE)
    # edited context
    ax.text(0.05, 1.33, "edited context (mid-context edit)", fontsize=7, color="#333333")
    x = 0.05
    for i in range(8):
        sid = i + 1
        if sid in (4, 5):
            box(ax, x, 0.55, 0.95, 0.5, BLUE, ec=BLUE, text=f"$s_{{{sid}}}^{{+}}$", tc="white")
            x += 1.05
        elif sid % 2 == 0:
            box(ax, x, 0.55, 0.3, 0.5, "white", ls="--", text="")
            x += 0.4
        else:
            box(ax, x, 0.55, 0.5, 0.5, GREY, ec=ORANGE if sid > 2 else GREY_E, lw=1.2 if sid > 2 else 0.6,
                text=f"$s_{{{sid}}}$")
            x += 0.6
    box(ax, x, 0.55, 0.75, 0.5, "#F3E9F9", ec=PURPLE, text="$q$")
    box(ax, x + 0.85, 0.55, 1.3, 0.5, "#FFF4EC", ec=ORANGE, text="3 answer", tc=ORANGE)
    arrow(ax, (6.85, 2.03), (5.6, 1.12), color=PURPLE, rad=-0.2)
    ax.text(6.75, 1.45, "2 edit: densify selected,\n    delete others", fontsize=6.5, color=PURPLE)
    ax.text(0.05, 0.12, "dashed: deleted   blue: re-decoded at 4$\\times$ fps   orange outline: survivor whose "
                        "position moved", fontsize=6, color="#555555")
    ax.set_title("(a) Editable video context", fontsize=7.5, y=-0.12)


def panel_b(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    old = [("sys", 0.7), ("$s_1$", 0.5), ("$s_2$", 0.5), ("$s_3$", 0.5), ("$s_4$", 0.5), ("$s_5$", 0.5),
           ("$s_6$", 0.5), ("$s_7$", 0.5), ("$q$", 0.6)]
    x, opos = 0.05, {}
    for t, w in old:
        box(ax, x, 2.05, w, 0.5, GREY if t != "$q$" else "#F3E9F9", text=t)
        opos[t] = (x + w / 2, 2.05)
        x += w + 0.08
    new = [("sys", 0.7, "prefix"), ("$s_1$", 0.5, "prefix"), ("$s_3$", 0.5, "reloc"), ("$s_4^{+}$", 0.95, "new"),
           ("$s_5^{+}$", 0.95, "new"), ("$s_7$", 0.5, "reloc"), ("$q$", 0.6, "new"), ("ans", 0.6, "new")]
    x = 0.05
    for t, w, kind in new:
        fc = {"prefix": GREY, "reloc": GREY, "new": BLUE_L}[kind]
        ec = {"prefix": GREY_E, "reloc": ORANGE, "new": BLUE}[kind]
        box(ax, x, 0.55, w, 0.5, fc, ec=ec, lw=1.2 if kind != "prefix" else 0.6, text=t)
        if kind == "prefix":
            arrow(ax, opos[t], (x + w / 2, 1.07), color=GREY_E)
        elif kind == "reloc":
            arrow(ax, opos[t], (x + w / 2, 1.07), color=ORANGE, lw=1.0)
        x += w + 0.08
    ax.text(5.65, 2.3, "old", fontsize=7, va="center", color="#333333")
    ax.text(6.1, 0.8, "new", fontsize=7, va="center", color="#333333")
    ax.text(7.05, 2.25, "prefix: copy", fontsize=6.5, color="#555555")
    ax.text(7.05, 1.9, "moved survivor: $k \\leftarrow R(\\Delta)\\,k$,", fontsize=6.5, color=ORANGE)
    ax.text(7.05, 1.62, "  $v$ unchanged, no ViT", fontsize=6.5, color=ORANGE)
    ax.text(7.05, 1.3, "new / densified: prefill", fontsize=6.5, color=BLUE)
    ax.text(0.05, 0.12, "$\\Delta$ is shared by the $t,h,w$ components of M-RoPE (asserted per segment)",
            fontsize=6, color="#555555")
    ax.set_title("(b) SCR-VL rebuild after the edit", fontsize=7.5, y=-0.12)


fig, axes = plt.subplots(1, 2, figsize=(6.9, 1.75))
panel_a(axes[0])
panel_b(axes[1])
fig.subplots_adjust(wspace=0.04, left=0.01, right=0.99, top=0.98, bottom=0.12)
p = os.path.join(ROOT, "results/fig_overview.pdf")
fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
shutil.copy(p, os.path.join(ROOT, "paper/figures/fig_overview.pdf"))
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "docs/fig_overview.png"), dpi=250, bbox_inches="tight", pad_inches=0.02)
