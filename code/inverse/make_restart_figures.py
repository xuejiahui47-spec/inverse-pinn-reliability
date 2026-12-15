"""Generate the figures for the Restart or Re-Measure? paper."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
})


def fig1_concept():
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    box = dict(boxstyle="round,pad=0.3", facecolor="#eef3fb", edgecolor="#2b4c7e", linewidth=1.1)
    fail = dict(boxstyle="round,pad=0.3", facecolor="#fdecea", edgecolor="#b03a2e", linewidth=1.1)
    good = dict(boxstyle="round,pad=0.3", facecolor="#eaf4ea", edgecolor="#2e6b3a", linewidth=1.1)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.1))

    ax.text(0.5, 4.4, "Inverse PINN failure", bbox=fail)
    arrow(2.6, 4.2, 3.8, 3.5)
    ax.text(3.6, 3.3, "is observation sensitivity $I_s$ low?", bbox=box)
    arrow(3.2, 3.0, 2.2, 2.2)
    ax.text(1.3, 2.0, "yes: data-limited", bbox=fail)
    arrow(2.2, 1.8, 2.2, 0.9)
    ax.text(1.1, 0.55, "add / relocate observations", bbox=good)

    arrow(5.8, 3.0, 6.8, 2.2)
    ax.text(5.4, 2.0, "no: run two short\ninitializations", bbox=box)
    arrow(6.2, 1.8, 5.5, 0.9)
    ax.text(4.4, 0.55, "disagree: restart / consensus", bbox=good)
    arrow(7.9, 1.8, 8.6, 0.9)
    ax.text(8.15, 0.55, "agree: stop", bbox=good)
    fig.savefig(FIG / "fig1_concept.pdf")
    fig.savefig(FIG / "fig1_concept.png", dpi=200)
    plt.close(fig)


def fig2_sensitivity():
    reaction = np.array([0.911, 0.176, 1.316, 1.587, 1.092])
    convection = np.array([1.624, 0.507, 1.422, 1.509, 0.870])
    heat2d = np.array([0.952, 0.954, 0.954])
    rf = np.array([False, True, False, False, False])
    cf = np.array([False, False, False, True, False])
    hf = np.array([True, True, True])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    for ax, vals, fail, title, xlab in (
        (axes[0], reaction, rf, "Reaction, 10 sensors", "seed"),
        (axes[1], convection, cf, "Convection, 20 sensors", "seed"),
        (axes[2], heat2d, hf, "2D heat, 20 sensors", "init"),
    ):
        ax.bar(np.arange(len(vals)), vals,
               color=["#d95f5f" if f else "#4c72b0" for f in fail], width=0.65)
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels([str(i) for i in range(len(vals))])
        ax.set_xlabel(xlab)
        ax.set_ylabel("$I_s / I_s^{\\rm ref}$")
        ax.set_title(title, fontsize=9)
        for i, f in enumerate(fail):
            if f:
                ax.annotate("failure", xy=(i, vals[i]), xytext=(i, vals[i] * 0.92),
                            ha="center", va="top", fontsize=7, color="#b03a2e")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_sensitivity.pdf")
    fig.savefig(FIG / "fig2_sensitivity.png", dpi=200)
    plt.close(fig)


def fig3_actions():
    labels = ["reaction\n10 obs", "reaction\nre-measure", "convection\nsingle", "convection\nrestart"]
    err = [26.24, 4.94, 85.39, 0.0297]
    colors = ["#d95f5f", "#4c72b0", "#d95f5f", "#4c72b0"]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.bar(np.arange(4), err, color=colors, width=0.6)
    ax.set_yscale("log")
    ax.set_ylabel("relative parameter error (%)")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels)
    ax.axhline(20, color="k", ls="--", lw=0.8)
    ax.text(3.35, 23, "20% threshold", fontsize=8)
    for i, v in enumerate(err):
        ax.text(i, v * 1.15, f"{v:.3g}%", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_actions.pdf")
    fig.savefig(FIG / "fig3_actions.png", dpi=200)
    plt.close(fig)


def fig4_cost():
    labels = ["single\nrun", "decision\nrule", "blind\n5-seed"]
    steps = [5000, 5600, 25000]
    fails = [2, 0, 0]
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    bars = ax.bar(np.arange(3), steps, color=["#d95f5f", "#4c72b0", "#8c8c8c"], width=0.55)
    ax.set_ylabel("total optimizer steps (10 cases)")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(labels)
    for i, (b, f) in enumerate(zip(bars, fails)):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02,
                f"{b.get_height():,} steps\n{f} failures", ha="center", fontsize=8)
    ax.set_ylim(0, 28000)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_cost.pdf")
    fig.savefig(FIG / "fig4_cost.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig1_concept()
    fig2_sensitivity()
    fig3_actions()
    fig4_cost()
    print("figures written to", FIG)

