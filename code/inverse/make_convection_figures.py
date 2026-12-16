"""Generate convection figures from the frozen inverse runs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

K5 = "#356A97"
K3 = "#D08A3E"
K5_LIGHT = "#8FB3D1"
PINN = "#2E8B74"
PINN_LIGHT = "#8CC3B5"
PINNMAMBA = "#7B5EA7"
FAIL = "#C0504D"
MUTED = "#6F7782"
GRID = "#DDE2E8"
INK = "#26313D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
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


def load(name: str) -> dict:
    with open(RUNS / name, encoding="utf-8") as f:
        return json.load(f)


def run(prefix: str, k: int, seed: int) -> dict:
    return load(f"{prefix}_k{k}_s{seed}.json")


def base(model: str, seed: int) -> dict:
    return load(f"inv_conv_base_{model}_s{seed}.json")


def summary(js):
    s = js["summary"]
    return (100.0 * s["relative_beta_error"], s["relative_L1"], s["beta_hat"])


def style(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    noise_runs = {
        (0, 5): [run("inv_conv_core", 5, s) for s in range(5)],
        (0, 3): [run("inv_conv_core", 3, s) for s in range(5)],
        (1, 5): [run("inv_conv_noise1", 5, s) for s in range(5)],
        (1, 3): [run("inv_conv_noise1", 3, s) for s in range(5)],
        (5, 5): [run("inv_conv_noise5", 5, s) for s in range(5)],
        (5, 3): [run("inv_conv_noise5", 3, s) for s in range(5)],
    }
    st = {key: ([summary(j)[0] for j in rr],
                [summary(j)[1] for j in rr]) for key, rr in noise_runs.items()}

    # Figure 5: parameter and field error vs noise
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.85))
    xs = [0, 1, 5]
    jitter = np.linspace(-0.15, 0.15, 5)
    for ax, idx, ylabel, title in [
        (axes[0], 0, r"Relative $\beta$ error (%)", "(a) Parameter recovery"),
        (axes[1], 1, "Field relative $L_1$ error", "(b) Field accuracy"),
    ]:
        style(ax)
        for k, color, marker in [(5, K5, "o"), (3, K3, "s")]:
            meds, points = [], []
            for n in xs:
                vals = st[(n, k)][idx]
                meds.append(np.median(vals))
                points.append(vals)
            ax.plot(xs, meds, color=color, marker=marker, lw=1.6, ms=5.2,
                    label=f"$k={k}$ median", zorder=4)
            for xi, vals in zip(xs, points):
                ax.scatter(np.full(5, xi) + jitter, vals, color=color, s=14,
                           alpha=0.42, edgecolors="none", zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0", "1", "5"])
        ax.set_xlabel("Observation noise (%)")
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
        ax.set_title(title, pad=6)
    axes[0].set_ylim(0.002, 400)
    axes[0].axhline(20, color=MUTED, ls=(0, (4, 3)), lw=1.0, zorder=1)
    axes[0].text(5.0, 22, "20% threshold", ha="right", va="bottom",
                 fontsize=7.3, color=MUTED)
    axes[0].annotate("seed-3 collapse", xy=(0.05, 85.39), xytext=(0.7, 55),
                     fontsize=7.3, color=INK,
                     arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUTED,
                                     shrinkA=1, shrinkB=2))
    axes[0].legend(frameon=False, loc="lower right", handlelength=1.8)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.19, wspace=0.27)
    fig.savefig(FIGS / "fig5_convection_noise.pdf")
    fig.savefig(FIGS / "fig5_convection_noise.png", dpi=300)
    plt.close(fig)

    # Figure 6: trajectories
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    left = [
        ("$k=5$, core, seed 0", run("inv_conv_core", 5, 0), K5, "-"),
        ("$k=5$, core, seed 3", run("inv_conv_core", 5, 3), FAIL, ":"),
        ("$k=5$, 5% noise, seed 0", run("inv_conv_noise5", 5, 0), K5_LIGHT, "--"),
    ]
    right = [
        ("PINN, seed 0", base("pinn", 0), PINN, "-"),
        ("PINN, seed 2", base("pinn", 2), PINN_LIGHT, ":"),
        ("PINNMamba, seed 0", base("pinnmamba", 0), PINNMAMBA, "--"),
    ]
    for ax, runs, title in [(axes[0], left, "(a) PINNsFormer"),
                            (axes[1], right, "(b) Baselines")]:
        style(ax)
        ax.axhline(5.0, color=MUTED, lw=1.0, ls=(0, (4, 3)),
                   label=r"true $\beta$", zorder=1)
        for label, js, color, ls in runs:
            h = js["history"]
            ax.plot([r["it"] for r in h], [r["beta_hat"] for r in h],
                    color=color, ls=ls, lw=1.6, label=label, zorder=3)
        ax.set_xlim(0, 500)
        ax.set_ylim(-0.1, 6.0)
        ax.set_xlabel("LBFGS iteration")
        ax.set_title(title, pad=6)
        ax.legend(frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.95, fontsize=7.0, loc="center right",
                  handlelength=2.2)
    axes[0].set_ylabel(r"$\hat{\beta}$")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.19, wspace=0.12)
    fig.savefig(FIGS / "fig6_convection_trajectories.pdf")
    fig.savefig(FIGS / "fig6_convection_trajectories.png", dpi=300)
    plt.close(fig)

    print("wrote fig5/fig6 convection figures")


if __name__ == "__main__":
    main()
