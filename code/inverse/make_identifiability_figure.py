"""Figure: local identifiability indices versus observed parameter error."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "analysis" / "identifiability_table.csv"
OUT = ROOT / "analysis"

rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
settings = [r["setting"] for r in rows]
r_cur = np.array([float(r["r_current"]) for r in rows])
crb = np.array([float(r["crb_true_1pct"]) for r in rows]) * 100
err = np.array([float(r["error"]) for r in rows]) * 100

colors = {"Reaction-10": "#2b6cb0", "Convection-20": "#2f855a", "Heat2D-20": "#c53030"}
markers = {"Reaction-10": "o", "Convection-20": "s", "Heat2D-20": "^"}
labels = {"Reaction-10": "Reaction (10 obs)", "Convection-20": "Convection (20 obs)", "Heat2D-20": "2D heat (20 obs)"}

fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))

for setting in colors:
    mask = np.array([s == setting for s in settings])
    axes[0].scatter(r_cur[mask], err[mask], s=62, marker=markers[setting],
                    color=colors[setting], edgecolor="white", linewidth=0.7,
                    label=labels[setting], zorder=3)
    axes[1].scatter(crb[mask], err[mask], s=62, marker=markers[setting],
                    color=colors[setting], edgecolor="white", linewidth=0.7,
                    label=labels[setting], zorder=3)

axes[0].axvline(0.5, color="0.45", ls="--", lw=1.0)
axes[0].axhline(20, color="0.45", ls="--", lw=1.0)
axes[0].set_xlabel(r"current-estimate relative sensitivity $r$", fontsize=9.5)
axes[0].set_ylabel("final parameter error (%)", fontsize=9.5)
axes[0].set_xscale("linear")
axes[0].set_yscale("log")
axes[0].set_xlim(0.05, 1.85)
axes[0].set_ylim(0.008, 150)
axes[0].set_xticks([0.2, 0.5, 1.0, 1.5])
axes[0].set_title("(a) Relative observation sensitivity", fontsize=10)

axes[1].axhline(20, color="0.45", ls="--", lw=1.0)
axes[1].set_xlabel("idealized CRB relative s.e. at 1% noise (%)", fontsize=9.5)
axes[1].set_ylabel("final parameter error (%)", fontsize=9.5)
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlim(0.002, 4)
axes[1].set_ylim(0.008, 150)
axes[1].set_xticks([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
axes[1].set_title("(b) Local Fisher information", fontsize=10)


handles, labs = axes[0].get_legend_handles_labels()
fig.legend(handles, labs, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "fig_identifiability.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig_identifiability.png", dpi=200, bbox_inches="tight")
print("saved", OUT / "fig_identifiability.pdf")
