"""D-optimal augmented damped-convection inverse runner.

This runner compares a 20-point base design with a base+5 design selected
from a 500-point candidate pool.  It is separate from the scalar runners.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
sys.path.insert(0, str(CODE))

from run_1d_damped_convection_inverse import (  # noqa: E402
    TRUE_BETA, TRUE_GAMMA, apply_hard_ic, build_data, build_model,
    exact_np, train,
)
from util import make_time_sequence  # noqa: E402

TWO_PI = 2.0 * np.pi


def base_points(seed, n=20):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, TWO_PI, n)
    t = rng.uniform(0.15, 1.0, n)
    return x, t


def jac(x, t, beta, gamma):
    u = np.exp(-gamma * t) * np.sin(x - beta * t)
    jb = -t * np.exp(-gamma * t) * np.cos(x - beta * t)
    jg = -t * u
    return np.stack([jb, jg], axis=1), u


def select_dopt(base_x, base_t, seed, n_extra, beta, gamma, n_pool=500):
    rng = np.random.default_rng(10000 + seed)
    cx = rng.uniform(0.0, TWO_PI, n_pool)
    ct = rng.uniform(0.15, 1.0, n_pool)
    jb, ub = jac(base_x, base_t, beta, gamma)
    var = (0.01 * np.maximum(np.abs(ub), 1e-3)) ** 2
    F = jb.T @ (jb / var[:, None])

    def fisher_one(i):
        j, u = jac(cx[i:i + 1], ct[i:i + 1], beta, gamma)
        v = (0.01 * max(abs(u[0]), 1e-3)) ** 2
        return j.T @ j / v

    chosen = []
    for _ in range(n_extra):
        best, best_score = None, -np.inf
        for i in range(n_pool):
            if i in chosen:
                continue
            Fi = F + fisher_one(i)
            score = np.log(np.linalg.det(Fi + 1e-9 * np.eye(2)))
            if score > best_score:
                best_score = score
                best = i
        chosen.append(best)
        F = F + fisher_one(best)
    return cx[chosen], ct[chosen], chosen


def build_obs(device, k, dt, x, t, noise, data_seed):
    u = exact_np(x, t)
    if noise > 0:
        rng = np.random.default_rng(data_seed)
        u = u + noise * np.maximum(np.abs(u), 1e-3) * rng.standard_normal(len(u))
    seq = make_time_sequence(np.stack((x, t), axis=-1), num_step=k, step=dt)
    xo = torch.tensor(seq[:, :, 0:1], dtype=torch.float32, device=device)
    to = torch.tensor(seq[:, :, 1:2], dtype=torch.float32, device=device)
    uo = torch.tensor(u, dtype=torch.float32, device=device)
    return xo, to, uo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--n-base", type=int, default=20)
    p.add_argument("--n-extra", type=int, default=5)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--selection", choices=("dopt", "random"),
                   default="dopt")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    bx, bt = base_points(args.base_seed, args.n_base)
    # Use the 50-step pilot estimate when available; otherwise true values.
    pilot = RUNS / f"inv_conv_damped_k5_s{args.base_seed}_p50.json"
    if pilot.exists():
        s = json.loads(pilot.read_text())["summary"]
        beta, gamma = s["beta_hat"], s["gamma_hat"]
    else:
        beta, gamma = TRUE_BETA, TRUE_GAMMA
    if args.selection == "dopt":
        ex, et, chosen = select_dopt(bx, bt, args.base_seed, args.n_extra,
                                     beta, gamma)
    else:
        rng = np.random.default_rng(20000 + args.base_seed)
        cx = rng.uniform(0.0, TWO_PI, 500)
        ct = rng.uniform(0.15, 1.0, 500)
        idx = rng.choice(500, args.n_extra, replace=False)
        ex, et, chosen = cx[idx], ct[idx], idx.tolist()
    x = np.concatenate([bx, ex])
    t = np.concatenate([bt, et])
    xo, to, uo = build_obs(device, args.k, args.dt, x, t, args.noise,
                           args.base_seed)

    model = build_model(device, d_hidden=512, d_model=32, heads=2, n_layers=1,
                        model_type="pinnsformer")
    data = build_data(device, k=args.k, dt=args.dt)
    train_args = argparse.Namespace(
        model="pinnsformer", seed=0, data_seed=args.base_seed,
        k=args.k, dt=args.dt, iters=args.iters, n_obs=len(x),
        noise=args.noise, data_weight=10.0, eval_grid=101, lr=1.0,
        max_iter=20, history_size=100, log_every=10,
    )
    summary, history = train(model, data, xo, to, uo, device, train_args)
    summary.update({
        "base_seed": args.base_seed,
        "selection": args.selection,
        "n_base": args.n_base,
        "n_extra": args.n_extra,
        "extra_indices": chosen,
        "extra_points": [[float(a), float(b)] for a, b in zip(ex, et)],
        "selection_theta": [beta, gamma],
    })
    out = Path(args.json_out) if args.json_out else (
        RUNS / f"inv_conv_damped_active_{args.selection}_s{args.base_seed}_p{args.iters}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "history": history}, indent=2),
                   encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
