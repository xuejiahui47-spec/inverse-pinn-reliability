"""Systematic sensitivity / fixed-field profile scan for convection runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
sys.path.insert(0, str(CODE))
from run_1d_reaction_fast import build_data, build_model
from run_1d_convection_inverse import apply_hard_ic

RUNS = ROOT / "runs"
TRUE = 5.0


def sensitivity(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 2 * np.pi, 20)
    t = rng.uniform(0.15, 1.0, 20)
    u = np.sin(x - TRUE * t)
    s = -t * np.cos(x - TRUE * t)
    return float(np.sum(s * s) / np.sum(u * u))


def profile(name: str):
    ckpt = torch.load(RUNS / f"{name}.pt", map_location="cpu")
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
    pred = apply_hard_ic(x, t, model(x, t))
    ux = torch.autograd.grad(pred, x, torch.ones_like(pred),
                             retain_graph=True, create_graph=False)[0]
    ut = torch.autograd.grad(pred, t, torch.ones_like(pred),
                             retain_graph=False, create_graph=False)[0]

    def loss_at(b):
        return torch.mean((ut + float(b) * ux) ** 2).item()

    grid = np.linspace(0.0, 6.0, 121)
    vals = [loss_at(b) for b in grid]
    i = int(np.argmin(vals))
    lo = max(0.0, grid[i] - 0.15)
    hi = min(6.0, grid[i] + 0.15)
    fine = np.linspace(lo, hi, 301)
    fvals = [loss_at(b) for b in fine]
    j = int(np.argmin(fvals))
    return {
        "profile_min_beta": float(fine[j]),
        "profile_min_residual": float(fvals[j]),
        "profile_residual_at_true": float(loss_at(TRUE)),
    }


def main():
    blocks = {
        "core k5": [f"inv_conv_core_k5_s{s}" for s in range(5)],
        "core k3": [f"inv_conv_core_k3_s{s}" for s in range(5)],
        "noise1 k5": [f"inv_conv_noise1_k5_s{s}" for s in range(5)],
        "noise1 k3": [f"inv_conv_noise1_k3_s{s}" for s in range(5)],
        "noise5 k5": [f"inv_conv_noise5_k5_s{s}" for s in range(5)],
        "noise5 k3": [f"inv_conv_noise5_k3_s{s}" for s in range(5)],
        "PINN": [f"inv_conv_base_pinn_s{s}" for s in range(5)],
        "PINNMamba": [f"inv_conv_base_pinnmamba_s{s}" for s in range(5)],
    }
    rows = []
    for block, names in blocks.items():
        for name in names:
            js = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))
            s = js["summary"]
            p = profile(name)
            rows.append({
                "block": block, "run": name, "seed": s["seed"],
                "failure": bool(s["relative_beta_error"] > 0.20),
                "beta_hat": s["beta_hat"],
                "relative_beta_error": s["relative_beta_error"],
                "sensitivity": sensitivity(s["seed"]),
                **p,
            })
            print(name, json.dumps(rows[-1]), flush=True)
    (RUNS / "conv_diagnostic_all.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")

    print("\nSUMMARY")
    for block in blocks:
        rr = [r for r in rows if r["block"] == block]
        print(block, "n=", len(rr),
              "fail=", sum(r["failure"] for r in rr),
              "profile_near_true=", sum(abs(r["profile_min_beta"] - TRUE) / TRUE < 0.05 for r in rr),
              "median_sens=%.3f" % float(np.median([r["sensitivity"] for r in rr])),
              "min_betas=", [round(r["profile_min_beta"], 3) for r in rr])


if __name__ == "__main__":
    main()
