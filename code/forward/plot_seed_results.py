"""Plot the 3-seed k=5 vs k=3 comparison (soft-IC failure and hard-IC fix).

  python plot_seed_results.py
  python plot_seed_results.py --out runs/seed_comparison.png
"""
import argparse
import json
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOFT = {
    "k=5, dt=1e-4": [
        "runs/clean_20.json",
        "runs/clean_k5_s1.json",
        "runs/clean_k5_s2.json",
    ],
    "k=3, dt=1e-2": [
        "runs/clean_k3dt1e2_20.json",
        "runs/clean_k3dt1e2_s1.json",
        "runs/clean_k3dt1e2_s2.json",
    ],
}
HARD = {
    "k=5, dt=1e-4": [f"runs/hardic_k5_s{s}.json" for s in (0, 1, 2)],
    "k=3, dt=1e-2": [f"runs/hardic_k3dt1e2_s{s}.json" for s in (0, 1, 2)],
}


def load_rl1(paths):
    vals = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            vals.append(json.load(f)["summary"]["relative_L1"])
    return np.asarray(vals)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/seed_comparison.png")
    args = p.parse_args()

    seeds = np.arange(3)
    soft = {k: load_rl1(v) for k, v in SOFT.items()}
    hard = {k: load_rl1(v) for k, v in HARD.items()}

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    # (a) soft-IC: seed 1 collapses for both configurations
    for i, ((label, vals), color, marker) in enumerate(zip(
        soft.items(), ("#1f77b4", "#d62728"), ("o", "s")
    )):
        axes[0].semilogy(seeds, vals, marker=marker, lw=1.5, color=color,
                         label=f"{label} (mean {statistics.mean(vals):.3f})")
        if i == 0:
            axes[0].annotate(f"{vals[1]:.3f}", (seeds[1], vals[1]),
                             textcoords="offset points", xytext=(-10, 10),
                             ha="right", fontsize=8, color=color,
                             bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
        else:
            axes[0].annotate(f"{vals[1]:.3f}", (seeds[1], vals[1]),
                             textcoords="offset points", xytext=(10, -16),
                             ha="left", fontsize=8, color=color,
                             bbox=dict(facecolor="white", edgecolor="none", alpha=0.8))
    axes[0].set_xticks(seeds)
    axes[0].set_xlim(-0.25, 2.25)
    axes[0].set_ylim(0.012, 1.6)
    axes[0].set_xlabel("seed")
    axes[0].set_ylabel("relative L1 (log scale)")
    axes[0].set_title("(a) soft-IC: seed 1 → trivial solution")
    axes[0].grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7)

    # (b) hard-IC: all seeds converge; paired lines show seed-level deltas
    for (label, vals), color, marker in zip(
        hard.items(), ("#1f77b4", "#d62728"), ("o", "s")
    ):
        m, s = statistics.mean(vals), statistics.stdev(vals)
        axes[1].plot(seeds, vals, marker=marker, lw=1.5, color=color,
                     label=f"{label}: {m:.4f} ± {s:.4f}")
        for x, y in zip(seeds, vals):
            axes[1].annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                             xytext=(0, 7), ha="center", fontsize=7, color=color)
    axes[1].set_xticks(seeds)
    axes[1].set_xlim(-0.25, 2.25)
    axes[1].set_xlabel("seed")
    axes[1].set_ylabel("relative L1")
    axes[1].set_title("(b) hard-IC: k=3 vs k=5 across seeds")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    axes[1].set_ylim(0, max(hard["k=5, dt=1e-4"].max(), hard["k=3, dt=1e-2"].max()) * 1.35)

    # (c) paired delta k3 - k5 under hard-IC
    d = hard["k=3, dt=1e-2"] - hard["k=5, dt=1e-4"]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in d]
    axes[2].bar(seeds, d, color=colors, width=0.55)
    axes[2].axhline(0, color="black", lw=1)
    for x, y in zip(seeds, d):
        axes[2].annotate(f"{y:+.4f}", (x, y), textcoords="offset points",
                         xytext=(0, 6 if y >= 0 else -12), ha="center", fontsize=8)
    axes[2].set_xticks(seeds)
    axes[2].set_xlim(-0.6, 2.6)
    axes[2].set_ylim(-0.008, 0.012)
    axes[2].set_xlabel("seed")
    axes[2].set_ylabel("rL1(k=3) - rL1(k=5)")
    axes[2].set_title("(c) hard-IC paired delta")
    axes[2].grid(alpha=0.3, axis="y")
    axes[2].text(
        0.03, 0.95,
        f"mean {statistics.mean(d):+.4f} ± {statistics.stdev(d):.4f}\n"
        "negative = k=3 better",
        transform=axes[2].transAxes, va="top", fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
