"""Generate the inverse-problem figures from the frozen JSON runs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

COLORS = {
    "k5": "#1f77b4",
    "k3": "#d62728",
    "pinn": "#2ca02c",
    "pinnmamba": "#9467bd",
}
MARKERS = {"k5": "o", "k3": "s", "pinn": "^", "pinnmamba": "D"}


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


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(True, alpha=0.25, linewidth=0.6)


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
    base_stats = {}
    for model, runs in base_runs.items():
        vals = [summary(r)[0] * 100 for r in runs]
        base_stats[model] = (stats(vals), vals)
    # PINNsFormer 20-sensor 0% noise reference
    base_stats["pinnsformer_k5"] = (noise_stats[(0, 5)][0], noise_stats[(0, 5)][2])
    base_stats["pinnsformer_k3"] = (noise_stats[(0, 3)][0], noise_stats[(0, 3)][2])

    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "figure.dpi": 150,
    })

    # ---- Figure 1: noise ---------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    noise_x = [0, 1, 5]
    offsets = np.linspace(-0.10, 0.10, 5)
    for ax, idx, ylabel in [
        (axes[0], 0, "Relative parameter error (%)"),
        (axes[1], 1, "Field relative L1 error"),
    ]:
        for k, color, marker in [(5, COLORS["k5"], "o"), (3, COLORS["k3"], "s")]:
            means, sds, points = [], [], []
            for n in noise_x:
                st = noise_stats[(n, k)]
                (m, sd) = st[idx]
                vals = st[2 + idx]
                means.append(m)
                sds.append(sd)
                points.append(vals)
            ax.errorbar(noise_x, means, yerr=sds, color=color, marker=marker,
                        lw=1.4, ms=5, capsize=3, label=f"k{k}")
            for xi, vals in zip(noise_x, points):
                ax.scatter(np.full(5, xi) + offsets, vals, color=color, s=12,
                           alpha=0.55, edgecolors="none", zorder=3)
        ax.set_xticks(noise_x)
        ax.set_xlabel("Observation noise (%)")
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].set_title("(a) Parameter recovery")
    axes[1].set_title("(b) Field accuracy")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig1_inverse_noise.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig1_inverse_noise.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: sensor count --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    sensor_x = [10, 20, 50]
    for ax, idx, ylabel in [
        (axes[0], 0, "Relative parameter error (%)"),
        (axes[1], 1, "Field relative L1 error"),
    ]:
        for k, color, marker in [(5, COLORS["k5"], "o"), (3, COLORS["k3"], "s")]:
            means, sds, points = [], [], []
            for n in sensor_x:
                st = sensor_stats[(n, k)]
                (m, sd) = st[idx]
                vals = st[2 + idx]
                means.append(m)
                sds.append(sd)
                points.append(vals)
            if idx == 0:
                # SD spans orders of magnitude at 10 sensors; show the mean
                # and the per-seed points instead of an unreadable log error bar.
                ax.plot(sensor_x, means, color=color, marker=marker,
                        lw=1.4, ms=5, label=f"k{k}")
            else:
                ax.errorbar(sensor_x, means, yerr=sds, color=color, marker=marker,
                            lw=1.4, ms=5, capsize=3, label=f"k{k}")
            jitter = np.linspace(-1.5, 1.5, 5)
            for xi, vals in zip(sensor_x, points):
                ax.scatter(np.full(5, xi) + jitter, vals, color=color, s=12,
                           alpha=0.55, edgecolors="none", zorder=3)
        ax.set_xticks(sensor_x)
        ax.set_xlabel("Number of sensors")
        ax.set_ylabel(ylabel)
        style(ax)
    axes[0].set_yscale("log")
    axes[0].axhline(20, color="0.35", ls="--", lw=0.9)
    axes[0].text(11.5, 21.5, "20% failure threshold", fontsize=7, color="0.35")
    axes[0].annotate("26.2%", xy=(10, 26.24), xytext=(13, 35),
                     fontsize=7, color=COLORS["k3"],
                     arrowprops=dict(arrowstyle="->", lw=0.7,
                                     color=COLORS["k3"]))
    axes[0].set_title("(a) Parameter recovery")
    axes[1].set_title("(b) Field accuracy")
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "fig2_inverse_sensors.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig2_inverse_sensors.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: final data loss vs parameter error -----------------
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    groups = [
        ("k5 (20 core)", noise_runs[(0, 5)], COLORS["k5"], "o"),
        ("k3 (20 core)", noise_runs[(0, 3)], COLORS["k3"], "s"),
        ("k5 (10/50 sensors)", sensor_runs[(10, 5)] + sensor_runs[(50, 5)],
         "#17becf", "o"),
        ("k3 (10/50 sensors)", sensor_runs[(10, 3)] + sensor_runs[(50, 3)],
         "#ff7f0e", "s"),
        ("PINN", base_runs["pinn"], COLORS["pinn"], "^"),
        ("PINNMamba", base_runs["pinnmamba"], COLORS["pinnmamba"], "D"),
    ]
    for label, runs, color, marker in groups:
        xs = [summary(r)[4] for r in runs]
        ys = [summary(r)[0] * 100 for r in runs]
        ax.scatter(xs, ys, s=24, color=color, marker=marker, alpha=0.8,
                   edgecolors="white", linewidths=0.4, label=label, zorder=3)
    ax.axhline(20, color="0.35", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Final data loss (0% noise runs)")
    ax.set_ylabel("Relative parameter error (%)")
    ax.set_title(r"Low data loss does not imply correct $\kappa$")
    ax.text(5.5e-7, 22, "20% failure threshold", fontsize=7, color="0.35")
    # annotate the 10-observation k3 failure
    ax.annotate("10 observations, $k=3$\n26.2% error",
                xy=(5.0e-6, 26.24), xytext=(1.2e-5, 45),
                fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.8, color="0.3"))
    style(ax)
    ax.legend(frameon=False, fontsize=6.5, ncol=3,
              loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    fig.savefig(FIGS / "fig3_inverse_data_failure.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig3_inverse_data_failure.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: k_hat trajectories --------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    left = [
        ("k5, 0% noise, seed 0", core("inv_core", 5, 0), COLORS["k5"], "-"),
        ("k5, 5% noise, seed 0", core("inv_noise5", 5, 0), "#17becf", "--"),
        ("k3, 10 sensors, seed 1", core("inv_sensor10", 3, 1), COLORS["k3"], ":"),
    ]
    right = [
        ("PINN, seed 0", base("pinn", 0), COLORS["pinn"], "-"),
        ("PINNMamba, seed 1", base("pinnmamba", 1), COLORS["pinnmamba"], "--"),
        ("PINNMamba, seed 4", base("pinnmamba", 4), "#8c564b", ":"),
    ]
    for ax, runs, title in [(axes[0], left, "(a) PINNsFormer"),
                            (axes[1], right, "(b) Baselines")]:
        ax.axhline(5.0, color="0.3", lw=0.9, ls="--", label=r"true $\kappa$")
        for label, js, color, ls in runs:
            h = js["history"]
            it = [r["it"] for r in h]
            kh = [r["k_hat"] for r in h]
            ax.plot(it, kh, color=color, ls=ls, lw=1.4, label=label)
        ax.set_xlim(0, 500)
        ax.set_ylim(0.8, 6.0)
        ax.set_xlabel("LBFGS iteration")
        ax.set_title(title)
        ax.legend(frameon=True, framealpha=1.0, facecolor="white",
                  edgecolor="none", fontsize=6.8, loc="lower right")
        style(ax)
    axes[0].set_ylabel(r"$\hat{\kappa}$")
    fig.tight_layout()
    fig.savefig(FIGS / "fig4_inverse_trajectories.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig4_inverse_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("wrote:", *(p.name for p in sorted(FIGS.glob("fig*.pdf"))))


if __name__ == "__main__":
    main()
