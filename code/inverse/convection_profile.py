"""Post-hoc sensitivity and fixed-field residual profile for convection."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))

from run_1d_reaction_fast import build_data, build_model
from run_1d_convection_inverse import apply_hard_ic, exact_np

RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
TRUE_BETA = 5.0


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


def main():
    FIGS.mkdir(exist_ok=True)
    sens = sensitivity_table()
    curves = [residual_curve(s) for s in (0, 3)]
    out = {"sensitivity": sens, "profiles": curves,
           "note": "Network held fixed; this is a post-hoc fixed-field residual profile, not a full profile likelihood with weight re-optimization."}
    (RUNS / "conv_profile_sensitivity.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.size": 9, "figure.dpi": 150})
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for c, color, marker in [
        (curves[0], "#1f77b4", "o"),
        (curves[1], "#d62728", "s"),
    ]:
        ax.plot(c["betas"], np.maximum(c["residual"], 1e-12),
                color=color, lw=1.5,
                label=f"seed {c['seed']} (min at {c['min_beta']:.2f})")
        ax.axvline(c["beta_hat"], color=color, lw=0.8, ls=":")
    ax.axvline(TRUE_BETA, color="0.3", lw=1.0, ls="--", label="true beta=5")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 6.0)
    ax.set_xlabel(r"Trial wave speed $\beta$")
    ax.set_ylabel(r"PDE residual mean")
    ax.set_title("Fixed-field residual profile")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.25, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIGS / "fig7_convection_profile.pdf", bbox_inches="tight")
    fig.savefig(FIGS / "fig7_convection_profile.png", dpi=300,
                bbox_inches="tight")
    print(json.dumps({"sensitivity": sens, "profiles": [
        {k: v for k, v in c.items() if k not in ("betas", "residual")}
        for c in curves]}, indent=2))


if __name__ == "__main__":
    main()
