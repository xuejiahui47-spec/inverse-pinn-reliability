"""Figure: local identifiability indices versus observed parameter error."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results" / "analysis" / "identifiability_table.csv"
OUT = ROOT / "figures"

# Shared palette with the companion empirical paper.
COLORS = {
    "Reaction-10": "#356A97",
    "Convection-20": "#D08A3E",
    "Heat2D-20": "#7B5EA7",
}
MARKERS = {"Reaction-10": "o", "Convection-20": "s", "Heat2D-20": "^"}
LABELS = {
    "Reaction-10": "Reaction (10 obs)",
    "Convection-20": "Convection (20 obs)",
    "Heat2D-20": "2D heat (20 obs)",
}
INK = "#26313D"
MUTED = "#6F7782"
GRID = "#DDE2E8"
FAIL = "#C0504D"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "semibold",
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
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

rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
settings = [r["setting"] for r in rows]
r_cur = np.array([float(r["r_current"]) for r in rows])
crb = np.array([float(r["crb_true_1pct"]) for r in rows]) * 100
err = np.array([float(r["error"]) for r in rows]) * 100


def style_axis(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), sharey=True)

# Failure region above the 20% reporting threshold.
for ax in axes:
    style_axis(ax)
    ax.axhspan(20, 160, color=FAIL, alpha=0.055, zorder=0)
    ax.axhline(20, color=MUTED, ls=(0, (4, 3)), lw=1.0, zorder=1)

# Panel (a): relative observation sensitivity.
ax = axes[0]
ax.axvspan(0.05, 0.5, color=FAIL, alpha=0.045, zorder=0)
ax.axvline(0.5, color=MUTED, ls=(0, (4, 3)), lw=1.0, zorder=1)
for setting in COLORS:
    mask = np.array([s == setting for s in settings])
    ax.scatter(r_cur[mask], err[mask], s=54, marker=MARKERS[setting],
               color=COLORS[setting], edgecolor="white", linewidth=0.9,
               label=LABELS[setting], zorder=4)
ax.set_xscale("linear")
ax.set_yscale("log")
ax.set_xlim(0.05, 1.85)
ax.set_ylim(0.008, 160)
ax.set_xticks([0.2, 0.5, 1.0, 1.5])
ax.set_xticklabels(["0.2", "0.5", "1.0", "1.5"])
ax.set_xlabel("current-estimate relative sensitivity $r$")
ax.set_ylabel("final parameter error (%)")
ax.set_title("(a) Relative observation sensitivity", pad=7)
ax.text(0.55, 105, "failure region", ha="left", va="center", fontsize=7.4,
        color=FAIL, fontweight="semibold")
ax.text(0.5, 0.0105, "  $r=0.5$", ha="left", va="bottom", fontsize=7.4,
        color=MUTED)

# Panel (b): idealized Cramér–Rao bound.
ax = axes[1]
for setting in COLORS:
    mask = np.array([s == setting for s in settings])
    ax.scatter(crb[mask], err[mask], s=54, marker=MARKERS[setting],
               color=COLORS[setting], edgecolor="white", linewidth=0.9,
               label=LABELS[setting], zorder=4)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.0015, 5.0)
ax.set_ylim(0.008, 160)
ax.set_xticks([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
ax.set_xlabel("idealized CRB relative s.e. at 1% noise (%)")
ax.set_title("(b) Idealized Cramér–Rao bound", pad=7)
ax.text(4.7, 24, "failure region", ha="right", va="bottom", fontsize=7.4,
        color=FAIL, fontweight="semibold")

handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.015), columnspacing=1.6, handletextpad=0.5)
fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.27, wspace=0.10)
fig.savefig(OUT / "fig_identifiability.pdf")
fig.savefig(OUT / "fig_identifiability.png", dpi=300)
plt.close(fig)
print("saved", OUT / "fig_identifiability.pdf")
