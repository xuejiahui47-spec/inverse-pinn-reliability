"""Generate the figures for the Restart or Re-Measure? paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Muted, colour-blind-friendly palette shared by all four figures.
FAIL = "#C0504D"
OK = "#356A97"
REMEDY = "#2E8B74"
NEUTRAL = "#8D97A5"
INK = "#26313D"
ARROW = "#4A5765"
GRID = "#DDE2E8"
FAIL_BG = "#F8E3DF"
OK_BG = "#E3ECF6"
GREEN_BG = "#E1F0EA"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.edgecolor": "#5B6573",
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "mathtext.fontset": "dejavusans",
})


def _style_axis(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#5B6573")
    ax.spines["bottom"].set_color("#5B6573")
    ax.tick_params(length=3, width=0.8)
    if grid_axis in {"x", "y", "both"}:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)


def _draw_box(ax, x, y, w, h, text, fc, ec, fontsize=9.2, weight="normal"):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        linewidth=1.25, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            fontweight=weight, color=INK, zorder=3, linespacing=1.25)


def _arrow(ax, x1, y1, x2, y2, rad=0.0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>", color=ARROW, lw=1.25,
            shrinkA=0, shrinkB=0, mutation_scale=11,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=1,
    )


def fig1_concept():
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.set_axis_off()
    ax.set_xlim(0, 12)
    ax.set_ylim(0.6, 7.0)

    # Top-level nodes.
    _draw_box(ax, 6.0, 6.35, 3.3, 0.66, "Inverse PINN failure", FAIL_BG, FAIL,
              fontsize=9.8, weight="semibold")
    _arrow(ax, 6.0, 5.99, 6.0, 5.25)
    _draw_box(ax, 6.0, 4.78, 5.5, 0.90,
              "Short pilot: compute current-estimate\n"
              "$r=I_s/I_s^{\\rm ref}$. Is $r<0.5$?",
              OK_BG, OK, fontsize=9.0)

    # Left branch: data-limited.
    _arrow(ax, 3.3, 4.52, 2.4, 3.58, rad=-0.05)
    _draw_box(ax, 2.4, 3.16, 3.15, 0.72, "Yes: data-limited", FAIL_BG, FAIL,
              fontsize=9.2, weight="semibold")
    _arrow(ax, 2.4, 2.78, 2.4, 2.06)
    _draw_box(ax, 2.4, 1.61, 4.65, 0.78, "Add / relocate observations", GREEN_BG,
              REMEDY, fontsize=8.9, weight="semibold")

    # Right branch: high sensitivity, two short initializations.
    _arrow(ax, 8.75, 4.52, 9.0, 3.88, rad=0.04)
    _draw_box(ax, 8.95, 3.36, 4.55, 0.92,
              "No: run two short initializations\n"
              "with fixed observations",
              OK_BG, OK, fontsize=8.7)

    # Agree / disagree outcomes.
    _arrow(ax, 8.55, 2.88, 7.25, 2.02, rad=0.04)
    _arrow(ax, 9.45, 2.88, 10.55, 2.02, rad=-0.04)
    ax.text(7.55, 2.43, "disagree", ha="center", va="center", fontsize=8.1,
            color=ARROW, bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                   ec="none", alpha=0.92))
    ax.text(10.25, 2.43, "agree", ha="center", va="center", fontsize=8.1,
            color=ARROW, bbox=dict(boxstyle="round,pad=0.18", fc="white",
                                   ec="none", alpha=0.92))
    _draw_box(ax, 6.9, 1.61, 3.75, 0.78, "Restart / multi-start", GREEN_BG,
              REMEDY, fontsize=9.2, weight="semibold")
    _draw_box(ax, 10.6, 1.61, 2.15, 0.78, "Stop", GREEN_BG, REMEDY,
              fontsize=9.2, weight="semibold")

    fig.savefig(FIG / "fig1_concept.pdf")
    fig.savefig(FIG / "fig1_concept.png", dpi=300)
    plt.close(fig)


def fig2_sensitivity():
    reaction = np.array([0.911, 0.176, 1.316, 1.587, 1.092])
    convection = np.array([1.624, 0.507, 1.422, 1.509, 0.870])
    heat2d = np.array([0.946, 0.946, 0.946])
    rf = np.array([False, True, False, False, False])
    cf = np.array([False, False, False, True, False])
    hf = np.array([True, True, True])

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.95), sharey=True)
    panels = [
        (axes[0], reaction, rf, "(a) Reaction (10 sensors)", "data seed", [1]),
        (axes[1], convection, cf, "(b) Convection (20 sensors)", "data seed", [3]),
        (axes[2], heat2d, hf, "(c) 2D heat (20 sensors)", "initialization", [0]),
    ]
    for ax, vals, fail, title, xlab, label_idx in panels:
        _style_axis(ax, grid_axis="y")
        xs = np.arange(len(vals))
        for i, (v, is_fail) in enumerate(zip(vals, fail)):
            c = FAIL if is_fail else OK
            ax.vlines(i, 0, v, color=c, alpha=0.32, lw=1.6, zorder=1)
            ax.scatter(i, v, s=58, color=c, edgecolors="white", linewidths=1.1,
                       zorder=4)
        ax.axhline(0.5, color="#6F7782", ls=(0, (4, 3)), lw=1.0, zorder=2)
        ax.set_xlim(-0.65, len(vals) - 0.35)
        ax.set_ylim(0, 1.86)
        ax.set_yticks([0, 0.5, 1.0, 1.5])
        ax.set_xticks(xs)
        ax.set_xticklabels([str(i) for i in xs])
        ax.set_title(title, pad=7)
        ax.set_xlabel(xlab)
        for i in label_idx:
            ax.annotate(f"{vals[i]:.3g}", xy=(i, vals[i]), xytext=(0, 9),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.0, color=FAIL, fontweight="semibold")
        if ax is axes[0]:
            ax.set_ylabel("relative sensitivity  $r=I_s/I_s^{\\rm ref}$")
            ax.text(4.42, 0.56, "threshold 0.5", ha="right", va="bottom",
                    fontsize=7.8, color="#5B6573")

    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OK,
               markeredgecolor="white", markersize=7, label="recovered"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=FAIL,
               markeredgecolor="white", markersize=7, label="failed run"),
        Line2D([0], [0], color="#6F7782", lw=1.0, ls=(0, (4, 3)),
               label="fixed threshold $r=0.5$"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.015), columnspacing=1.6, handletextpad=0.5)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.27, wspace=0.22)
    fig.savefig(FIG / "fig2_sensitivity.pdf")
    fig.savefig(FIG / "fig2_sensitivity.png", dpi=300)
    plt.close(fig)


def fig3_actions():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True)

    panels = [
        (axes[0], [26.24, 4.94], ["10 obs\nsingle", "10+5\n(oracle)"],
         [FAIL, REMEDY], "Reaction: add observations", ["26.24%", "4.94%"]),
        (axes[1], [85.39, 0.0297], ["single\n(init 3)", "restart\n(init 0)"],
         [FAIL, REMEDY], "Convection: restart", ["85.39%", "0.0297%"]),
    ]
    for ax, vals, labels, colors, title, text_labels in panels:
        _style_axis(ax, grid_axis="y")
        xs = np.arange(2)
        ax.bar(xs, vals, color=colors, width=0.55, zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(0.015, 260)
        ax.set_yticks([0.01, 0.1, 1, 10, 100])
        ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"])
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.55, 1.55)
        ax.axhline(20, color="#6F7782", ls=(0, (4, 3)), lw=1.0, zorder=2)
        ax.set_title(title, pad=7)
        for i, (v, txt) in enumerate(zip(vals, text_labels)):
            ax.text(i, v * 1.22, txt, ha="center", va="bottom", fontsize=8.8,
                    fontweight="semibold", color=INK)

    axes[0].set_ylabel("relative parameter error (%)")
    axes[1].text(1.48, 24, "20% failure threshold", ha="right", va="bottom",
                 fontsize=7.8, color="#5B6573")
    axes[1].tick_params(labelleft=True)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.88, bottom=0.20, wspace=0.18)
    fig.savefig(FIG / "fig3_actions.pdf")
    fig.savefig(FIG / "fig3_actions.png", dpi=300)
    plt.close(fig)


def fig4_cost():
    labels = ["Single run\n(per case)", "Decision rule", "Blind 5-seed\nensemble"]
    steps = [5000, 5600, 25000]
    failures = ["2/10 failures", "0/10 failures", "0/10 failures"]
    colors = [FAIL, REMEDY, NEUTRAL]

    fig, ax = plt.subplots(figsize=(6.6, 2.7))
    _style_axis(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    y = np.arange(3)[::-1]
    bars = ax.barh(y, steps, color=colors, height=0.52, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 34500)
    ax.set_xticks([0, 5000, 10000, 15000, 20000, 25000, 30000])
    ax.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k", "30k"])
    ax.set_xlabel("total optimizer steps (10 cases)")
    for bar, val, fail in zip(bars, steps, failures):
        ax.text(bar.get_width() + 450, bar.get_y() + bar.get_height() / 2,
                f"{val:,} steps  ·  {fail}", ha="left", va="center",
                fontsize=8.5, color=INK, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cost.pdf")
    fig.savefig(FIG / "fig4_cost.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1_concept()
    fig2_sensitivity()
    fig3_actions()
    fig4_cost()
    print("figures written to", FIG)
