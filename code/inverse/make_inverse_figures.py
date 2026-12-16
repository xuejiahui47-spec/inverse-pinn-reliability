"""Generate the inverse-problem figures from the frozen JSON runs."""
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

# Shared palette with the companion papers.
K5 = "#356A97"
K3 = "#D08A3E"
PINN = "#2E8B74"
PINNMAMBA = "#7B5EA7"
K5_LIGHT = "#8FB3D1"
K3_LIGHT = "#E8BE8B"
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


def core(prefix: str, k: int, seed: int) -> dict:
    return load(f"{prefix}_k{k}_s{seed}.json")


def base(model: str, seed: int) -> dict:
    return load(f"inv_base_{model}_s{seed}.json")


def summary(js):
    s = js["summary"]
    return (s["relative_k_error"], s["relative_L1"], s["k_hat"],
            s["total_wall_s"], js["history"][-1]["data"],
            js["history"][-1]["res"])


def stats(vals):
    a = np.asarray(vals, dtype=float)
    return a.mean(), a.std(ddof=1)


def style(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def main() -> None:
    # ---- data ---------------------------------------------------------
    noise_runs = {
        (0, 5): [core("inv_core", 5, s) for s in range(5)],
        (0, 3): [core("inv_core", 3, s) for s in range(5)],
        (1, 5): [core("inv_noise1", 5, s) for s in range(5)],
        (1, 3): [core("inv_noise1", 3, s) for s in range(5)],
        (5, 5): [core("inv_noise5", 5, s) for s in range(5)],
        (5, 3): [core("inv_noise5", 3, s) for s in range(5)],
    }
    noise_stats = {}
    for key, runs in noise_runs.items():
        vals = [summary(r)[0] * 100 for r in runs]
        rl1 = [summary(r)[1] for r in runs]
        noise_stats[key] = (stats(vals), stats(rl1), vals, rl1)

    sensor_runs = {
        (10, 5): [core("inv_sensor10", 5, s) for s in range(5)],
        (10, 3): [core("inv_sensor10", 3, s) for s in range(5)],
        (20, 5): [core("inv_core", 5, s) for s in range(5)],
        (20, 3): [core("inv_core", 3, s) for s in range(5)],
        (50, 5): [core("inv_sensor50", 5, s) for s in range(5)],
        (50, 3): [core("inv_sensor50", 3, s) for s in range(5)],
    }
    sensor_stats = {}
    for key, runs in sensor_runs.items():
        vals = [summary(r)[0] * 100 for r in runs]
        rl1 = [summary(r)[1] for r in runs]
        sensor_stats[key] = (stats(vals), stats(rl1), vals, rl1)

    base_runs = {
        "pinn": [base("pinn", s) for s in range(5)],
        "pinnmamba": [base("pinnmamba", s) for s in range(5)],
    }

    # ---- Figure 1: noise ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.75))
    noise_x = [0, 1, 5]
    offsets = np.linspace(-0.15, 0.15, 5)
    for ax, idx, ylabel, title in [
        (axes[0], 0, "Relative parameter error (%)", "(a) Parameter recovery"),
        (axes[1], 1, "Field relative $L_1$ error", "(b) Field accuracy"),
    ]:
        style(ax)
        for k, color, marker in [(5, K5, "o"), (3, K3, "s")]:
            means, sds, points = [], [], []
            for n in noise_x:
                st = noise_stats[(n, k)]
                (m, sd) = st[idx]
                vals = st[2 + idx]
                means.append(m)
                sds.append(sd)
                points.append(vals)
            ax.errorbar(noise_x, means, yerr=sds, color=color, marker=marker,
                        lw=1.6, ms=5.2, capsize=2.8, capthick=1.0,
                        label=f"$k={k}$", zorder=4)
            for xi, vals in zip(noise_x, points):
                ax.scatter(np.full(5, xi) + offsets, vals, color=color, s=14,
                           alpha=0.42, edgecolors="none", zorder=3)
        ax.set_xticks(noise_x)
        ax.set_xticklabels(["0", "1", "5"])
        ax.set_xlabel("Observation noise (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left", handlelength=1.8)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.19, wspace=0.27)
    fig.savefig(FIGS / "fig1_inverse_noise.pdf")
    fig.savefig(FIGS / "fig1_inverse_noise.png", dpi=300)
    plt.close(fig)

    # ---- Figure 2: sensor count --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.8))
    sensor_x = [10, 20, 50]
    jitter = np.linspace(-1.6, 1.6, 5)
    for ax, idx, ylabel, title in [
        (axes[0], 0, "Relative parameter error (%)", "(a) Parameter recovery"),
        (axes[1], 1, "Field relative $L_1$ error", "(b) Field accuracy"),
    ]:
        style(ax)
        for k, color, marker in [(5, K5, "o"), (3, K3, "s")]:
            means, sds, points = [], [], []
            for n in sensor_x:
                st = sensor_stats[(n, k)]
                (m, sd) = st[idx]
                vals = st[2 + idx]
                means.append(m)
                sds.append(sd)
                points.append(vals)
            if idx == 0:
                ax.plot(sensor_x, means, color=color, marker=marker,
                        lw=1.6, ms=5.2, label=f"$k={k}$", zorder=4)
            else:
                ax.errorbar(sensor_x, means, yerr=sds, color=color, marker=marker,
                            lw=1.6, ms=5.2, capsize=2.8, capthick=1.0,
                            label=f"$k={k}$", zorder=4)
            for xi, vals in zip(sensor_x, points):
                ax.scatter(np.full(5, xi) + jitter, vals, color=color, s=14,
                           alpha=0.42, edgecolors="none", zorder=3)
        ax.set_xticks(sensor_x)
        ax.set_xticklabels(["10", "20", "50"])
        ax.set_xlabel("Number of sensors")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=6)
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.07, 130)
    axes[0].axhline(20, color=MUTED, ls=(0, (4, 3)), lw=1.0, zorder=1)
    axes[0].text(50, 22, "20% threshold", ha="right", va="bottom",
                 fontsize=7.3, color=MUTED)
    axes[0].annotate("one $k=3$ seed:\n26.2%", xy=(10, 26.24),
                     xytext=(17, 55), fontsize=7.3, color=INK,
                     arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUTED,
                                     shrinkA=1, shrinkB=2))
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="lower left", handlelength=1.8)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.88, bottom=0.19, wspace=0.27)
    fig.savefig(FIGS / "fig2_inverse_sensors.pdf")
    fig.savefig(FIGS / "fig2_inverse_sensors.png", dpi=300)
    plt.close(fig)

    # ---- Figure 3: final data loss vs parameter error -----------------
    fig, ax = plt.subplots(figsize=(5.8, 3.95))
    style(ax, grid_axis="both")
    ax.axhspan(20, 250, color=FAIL, alpha=0.055, zorder=0)
    ax.axhline(20, color=MUTED, ls=(0, (4, 3)), lw=1.0, zorder=1)
    groups = [
        ("$k=5$ (20 core)", noise_runs[(0, 5)], K5, "o", 30, 0.92),
        ("$k=3$ (20 core)", noise_runs[(0, 3)], K3, "s", 30, 0.92),
        ("$k=5$ (10/50 sensors)",
         sensor_runs[(10, 5)] + sensor_runs[(50, 5)], K5_LIGHT, "o", 24, 0.92),
        ("$k=3$ (10/50 sensors)",
         sensor_runs[(10, 3)] + sensor_runs[(50, 3)], K3_LIGHT, "s", 24, 0.92),
        ("PINN", base_runs["pinn"], PINN, "^", 32, 0.95),
        ("PINNMamba", base_runs["pinnmamba"], PINNMAMBA, "D", 28, 0.92),
    ]
    for label, runs, color, marker, size, alpha in groups:
        xs = [summary(r)[4] for r in runs]
        ys = [summary(r)[0] * 100 for r in runs]
        ax.scatter(xs, ys, s=size, color=color, marker=marker, alpha=alpha,
                   edgecolors="white", linewidths=0.7, label=label, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.2e-7, 1.8e-3)
    ax.set_ylim(0.025, 180)
    ax.set_xlabel("Final data loss (0% noise runs)")
    ax.set_ylabel("Relative parameter error (%)")
    ax.text(1.5e-7, 23.5, "20% failure threshold", ha="left", va="bottom",
            fontsize=7.4, color=MUTED)
    ax.annotate("10 observations, $k=3$\n26.2% error",
                xy=(5.0e-6, 26.24), xytext=(1.3e-5, 58),
                fontsize=7.5, color=INK,
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=MUTED,
                                shrinkA=1, shrinkB=2))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.0, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, 0.01),
               columnspacing=1.4, handletextpad=0.35)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.285)
    fig.savefig(FIGS / "fig3_inverse_data_failure.pdf")
    fig.savefig(FIGS / "fig3_inverse_data_failure.png", dpi=300)
    plt.close(fig)

    # ---- Figure 4: k_hat trajectories --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    left = [
        ("$k=5$, 0% noise, seed 0", core("inv_core", 5, 0), K5, "-"),
        ("$k=5$, 5% noise, seed 0", core("inv_noise5", 5, 0), K5_LIGHT, "--"),
        ("$k=3$, 10 sensors, seed 1", core("inv_sensor10", 3, 1), K3, ":"),
    ]
    right = [
        ("PINN, seed 0", base("pinn", 0), PINN, "-"),
        ("PINNMamba, seed 1", base("pinnmamba", 1), PINNMAMBA, "--"),
        ("PINNMamba, seed 4", base("pinnmamba", 4), "#B7A3D1", ":"),
    ]
    for ax, runs, title in [(axes[0], left, "(a) PINNsFormer"),
                            (axes[1], right, "(b) Baselines")]:
        style(ax)
        ax.axhline(5.0, color=MUTED, lw=1.0, ls=(0, (4, 3)),
                   label=r"true $\kappa$", zorder=1)
        for label, js, color, ls in runs:
            h = js["history"]
            it = [r["it"] for r in h]
            kh = [r["k_hat"] for r in h]
            ax.plot(it, kh, color=color, ls=ls, lw=1.6, label=label, zorder=3)
        ax.set_xlim(0, 500)
        ax.set_ylim(0.8, 6.0)
        ax.set_xlabel("LBFGS iteration")
        ax.set_title(title, pad=6)
        ax.legend(frameon=True, facecolor="white", edgecolor="none",
                  framealpha=1.0, fontsize=7.0, loc="lower right",
                  handlelength=2.2)
    axes[0].set_ylabel(r"$\hat{\kappa}$")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.19, wspace=0.12)
    fig.savefig(FIGS / "fig4_inverse_trajectories.pdf")
    fig.savefig(FIGS / "fig4_inverse_trajectories.png", dpi=300)
    plt.close(fig)

    print("wrote:", *(p.name for p in sorted(FIGS.glob("fig[1-4]_inverse_*.pdf"))))


if __name__ == "__main__":
    main()
