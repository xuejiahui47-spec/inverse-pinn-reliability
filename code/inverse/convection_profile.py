"""Post-hoc sensitivity and fixed-field residual profile for convection."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "code" / "inverse"
sys.path.insert(0, str(CODE))

RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
TRUE_BETA = 5.0

# Shared palette with the companion papers.
K5 = "#356A97"
FAIL = "#C0504D"
MUTED = "#6F7782"
GRID = "#DDE2E8"
INK = "#26313D"


def sensitivity_table():
    rows = {}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 2 * np.pi, 20)
        t = rng.uniform(0.15, 1.0, 20)
        u = np.sin(x - TRUE_BETA * t)
        s = -t * np.cos(x - TRUE_BETA * t)
        rows[seed] = {
            "x_mean": float(x.mean()),
            "t_mean": float(t.mean()),
            "raw_sensitivity": float(np.sum(s * s)),
            "normalized_sensitivity": float(np.sum(s * s) / np.sum(u * u)),
            "rms_sensitivity": float(np.sqrt(np.mean(s * s))),
            "rms_field": float(np.sqrt(np.mean(u * u))),
        }
    return rows


def residual_curve(seed: int):
    import torch

    from run_1d_reaction_fast import build_data, build_model
    from run_1d_convection_inverse import apply_hard_ic

    ckpt_path = RUNS / f"inv_conv_core_k5_s{seed}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = ckpt["args"]
    model = build_model(
        "cpu", d_hidden=args["d_hidden"], d_model=args["d_model"],
        heads=args["heads"], n_layers=args["n_layers"],
        model_type=args["model"],
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    data = build_data("cpu", k=args["k"], dt=args["dt"])
    for v in data.values():
        v.requires_grad_(False)
    x = data["x_res"].detach().clone().requires_grad_(True)
    t = data["t_res"].detach().clone().requires_grad_(True)
    raw = model(x, t)
    pred = apply_hard_ic(x, t, raw)
    ux = torch.autograd.grad(
        pred, x, grad_outputs=torch.ones_like(pred),
        retain_graph=True, create_graph=False,
    )[0]
    ut = torch.autograd.grad(
        pred, t, grad_outputs=torch.ones_like(pred),
        retain_graph=False, create_graph=False,
    )[0]
    betas = np.linspace(0.2, 6.0, 1161)
    res = []
    for b in betas:
        loss = torch.mean((ut + float(b) * ux) ** 2).item()
        res.append(loss)
    i = int(np.argmin(res))
    return {
        "seed": seed,
        "betas": betas.tolist(),
        "residual": res,
        "min_beta": float(betas[i]),
        "min_residual": float(res[i]),
        "beta_hat": float(ckpt["beta_hat"]),
    }


def plot_profile(curves) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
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

    fig, ax = plt.subplots(figsize=(5.0, 3.55))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    for c, color, marker in [(curves[0], K5, "o"), (curves[1], FAIL, "s")]:
        ax.plot(c["betas"], np.maximum(c["residual"], 1e-12),
                color=color, lw=1.8, zorder=3,
                label=f"seed {c['seed']} (min at {c['min_beta']:.2f})")
        ax.scatter([c["min_beta"]], [c["min_residual"]], s=34, color=color,
                   edgecolor="white", linewidth=0.8, zorder=5)
        if c["seed"] != curves[0]["seed"]:
            ax.axvline(c["min_beta"], color=color, lw=1.0,
                       ls=(0, (2, 2)), alpha=0.85, zorder=1)

    ax.axvline(TRUE_BETA, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1,
               label=r"true $\beta=5$")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 6.0)
    ax.set_ylim(1e-6, 1e5)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xlabel(r"Trial wave speed $\beta$")
    ax.set_ylabel("PDE residual mean")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.005), columnspacing=1.2,
               handletextpad=0.45)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.97, bottom=0.27)
    fig.savefig(FIGS / "fig7_convection_profile.pdf")
    fig.savefig(FIGS / "fig7_convection_profile.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true",
                        help="redraw from runs/conv_profile_sensitivity.json")
    args = parser.parse_args()

    FIGS.mkdir(exist_ok=True)
    if args.plot_only:
        payload = json.loads(
            (RUNS / "conv_profile_sensitivity.json").read_text(encoding="utf-8")
        )
        curves = payload["profiles"]
    else:
        sens = sensitivity_table()
        curves = [residual_curve(s) for s in (0, 3)]
        out = {
            "sensitivity": sens,
            "profiles": curves,
            "note": ("Network held fixed; this is a post-hoc fixed-field "
                     "residual profile, not a full profile likelihood with "
                     "weight re-optimization."),
        }
        (RUNS / "conv_profile_sensitivity.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({"sensitivity": sens, "profiles": [
            {k: v for k, v in c.items() if k not in ("betas", "residual")}
            for c in curves]}, indent=2))

    plot_profile(curves)


if __name__ == "__main__":
    main()
