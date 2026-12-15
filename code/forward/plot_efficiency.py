"""Plot time-to-target and per-closure breakdown from fast-script JSON logs.

  python plot_efficiency.py
  python plot_efficiency.py --runs runs/legacy_20.json runs/clean_20.json runs/clean_k3dt1e2_20.json
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=[
        "runs/legacy_20.json",
        "runs/clean_20.json",
        "runs/clean_k3dt1e2_20.json",
        "runs/clean_d256_20.json",
    ])
    p.add_argument("--out", default="runs/efficiency_comparison.png")
    args = p.parse_args()

    data = [(path, load(path)) for path in args.runs]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))

    # (a) training loss vs cumulative wall-clock time
    for path, d in data:
        s = d["summary"]
        h = d["history"]
        t = np.cumsum([x["s_step"] for x in h])
        y = [x["sum"] for x in h]
        label = f"{s['variant']} k={s['k']} d={s['d_hidden']} (rL1={s.get('relative_L1', float('nan')):.4f})"
        axes[0].semilogy(t, y, marker="o", ms=3, lw=1.5, label=label)
    axes[0].set_xlabel("wall-clock seconds")
    axes[0].set_ylabel("training loss (res + bc + ic)")
    axes[0].set_title("(a) time-to-loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)

    # (b) seconds per outer step
    names = [f"{d['summary']['variant']}\nk={d['summary']['k']} d={d['summary']['d_hidden']}"
             for _, d in data]
    vals = [d["summary"]["mean_s_step"] for _, d in data]
    colors = ["#888888", "#1f77b4", "#2ca02c", "#d62728"][:len(vals)]
    axes[1].barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        axes[1].text(v, i, f" {v:.2f}s", va="center", fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("seconds / outer step")
    axes[1].set_title("(b) step time")

    # (c) per-closure breakdown for the first two runs
    show = data[:2]
    labels = [f"{d['summary']['variant']}" for _, d in show]
    parts = [
        ("forward", [d["summary"]["mean_fwd_s"] for _, d in show], "#4c78a8"),
        ("u_t grad", [d["summary"]["mean_grad_s"] for _, d in show], "#f58518"),
        ("loss", [d["summary"]["mean_loss_s"] for _, d in show], "#54a24b"),
        ("backward", [d["summary"]["mean_bwd_s"] for _, d in show], "#e45756"),
    ]
    bottom = np.zeros(len(show))
    for name, vals, color in parts:
        axes[2].bar(labels, vals, bottom=bottom, label=name, color=color)
        bottom += np.asarray(vals)
    for i, total in enumerate(bottom):
        axes[2].text(i, total, f" {total:.2f}s", ha="center", va="bottom", fontsize=8)
    axes[2].set_ylabel("seconds / closure")
    axes[2].set_title("(c) where the closure time goes")
    axes[2].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
