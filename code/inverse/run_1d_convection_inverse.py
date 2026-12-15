"""Inverse convection benchmark for PINNsFormer.

Recover the wave speed beta in
    u_t + beta u_x = 0,  x in [0, 2*pi], t in [0,1],
from sparse (possibly noisy) observations.  The forward solution and the
hard-IC parameterization are the same as in the convection benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import LBFGS

from run_1d_reaction_fast import build_data, build_model
from util import get_data, make_time_sequence

TRUE_BETA = 5.0
TWO_PI = 2.0 * np.pi
X_RANGE = [0.0, TWO_PI]
T_RANGE = [0.0, 1.0]


def u0_np(x):
    return np.sin(x)


def exact_np(x, t, beta=TRUE_BETA):
    return np.sin(x - beta * t)


def build_observations(device, k, dt, n_obs, noise, seed):
    rng = np.random.default_rng(seed)
    # Keep observations away from t=0 so that they carry phase information.
    x = rng.uniform(0.0, TWO_PI, n_obs)
    t = rng.uniform(0.15, 1.0, n_obs)
    u = exact_np(x, t)
    if noise > 0:
        scale = np.maximum(np.abs(u), 1e-3)
        u = u + noise * scale * rng.standard_normal(n_obs)
    seq = make_time_sequence(
        np.stack((x, t), axis=-1), num_step=k, step=dt,
    )
    x_obs = torch.tensor(seq[:, :, 0:1], dtype=torch.float32, device=device)
    t_obs = torch.tensor(seq[:, :, 1:2], dtype=torch.float32, device=device)
    u_obs = torch.tensor(u, dtype=torch.float32, device=device)
    return x_obs, t_obs, u_obs


def apply_hard_ic(x, t, raw):
    """Exact initial condition: u(x,0)=sin(x)."""
    return torch.sin(x) + t * raw


@torch.no_grad()
def evaluate(model, device, k=5, dt=1e-4, grid=101, hard_ic=True):
    res_test, _, _, _, _ = get_data(X_RANGE, T_RANGE, grid, grid)
    seq = make_time_sequence(res_test, num_step=k, step=dt)
    seq = torch.tensor(seq, dtype=torch.float32, device=device)
    raw = model(seq[:, :, 0:1], seq[:, :, 1:2])
    if hard_ic:
        raw = apply_hard_ic(seq[:, :, 0:1], seq[:, :, 1:2], raw)
    pred = raw[:, 0:1].cpu().numpy().reshape(grid, grid)
    u = exact_np(res_test[:, 0], res_test[:, 1]).reshape(grid, grid)
    rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
    rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
    return float(rl1), float(rl2), pred, u


def train(model, data, x_obs, t_obs, u_obs, device, args):
    for v in data.values():
        v.requires_grad_(False)
    data["x_res"].requires_grad_(True)
    data["t_res"].requires_grad_(True)

    log_beta = torch.tensor(
        [math.log(max(args.beta_init, 1e-6))], dtype=torch.float32,
        device=device, requires_grad=True,
    )
    params = list(model.parameters()) + [log_beta]
    optim = LBFGS(
        params, lr=args.lr, max_iter=args.max_iter,
        history_size=args.history_size,
        line_search_fn="strong_wolfe",
    )

    history = []
    total_calls = 0
    cum_wall = 0.0
    start = time.perf_counter()

    def fwd(x, t):
        raw = model(x, t)
        return apply_hard_ic(x, t, raw)

    for it in range(args.iters):
        t0 = time.perf_counter()

        def closure():
            nonlocal total_calls
            total_calls += 1
            pred_res = fwd(data["x_res"], data["t_res"])
            pred_upper = fwd(data["x_upper"], data["t_upper"])
            pred_lower = fwd(data["x_lower"], data["t_lower"])
            pred_obs = fwd(x_obs, t_obs)

            u_x = torch.autograd.grad(
                pred_res, data["x_res"],
                grad_outputs=torch.ones_like(pred_res),
                retain_graph=True, create_graph=True,
            )[0]
            u_t = torch.autograd.grad(
                pred_res, data["t_res"],
                grad_outputs=torch.ones_like(pred_res),
                retain_graph=True, create_graph=True,
            )[0]
            beta_hat = torch.exp(log_beta)
            loss_res = torch.mean((u_t + beta_hat * u_x) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_data = torch.mean((pred_obs[:, 0, 0] - u_obs) ** 2)
            loss = loss_res + loss_bc + args.data_weight * loss_data

            optim.zero_grad()
            loss.backward()
            closure.losses = (loss_res.item(), loss_bc.item(), loss_data.item(),
                              loss.item())
            return loss

        closure.losses = (None, None, None, None)
        optim.step(closure)
        s_step = time.perf_counter() - t0
        cum_wall += s_step
        res_l, bc_l, data_l, total_l = closure.losses
        history.append({
            "it": it, "s_step": s_step, "cum_wall_s": cum_wall,
            "res": res_l, "bc": bc_l, "data": data_l, "sum": total_l,
            "beta_hat": float(torch.exp(log_beta).detach().cpu()),
        })
        if it % args.log_every == 0 or it == args.iters - 1:
            print(
                f"[{it:4d}/{args.iters}] res={res_l:.3e} bc={bc_l:.3e} "
                f"data={data_l:.3e} beta_hat={float(torch.exp(log_beta)):.5f} "
                f"wall={cum_wall:.1f}s",
                flush=True,
            )

    beta_hat = float(torch.exp(log_beta).detach().cpu())
    rl1, rl2, _, _ = evaluate(
        model, device, args.k, args.dt, args.eval_grid, hard_ic=True,
    )
    summary = {
        "pde": "convection_inverse",
        "model": args.model,
        "seed": args.seed,
        "data_seed": getattr(args, "data_seed", args.seed),
        "k": args.k,
        "dt": args.dt,
        "true_beta": TRUE_BETA,
        "beta_hat": beta_hat,
        "relative_beta_error": abs(beta_hat - TRUE_BETA) / TRUE_BETA,
        "relative_L1": rl1,
        "relative_L2": rl2,
        "n_obs": args.n_obs,
        "noise": args.noise,
        "data_weight": args.data_weight,
        "iters": args.iters,
        "total_wall_s": time.perf_counter() - start,
        "mean_calls_step": total_calls / max(args.iters, 1),
    }
    return summary, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--model", choices=("pinnsformer", "pinn", "pinnmamba"),
                   default="pinnsformer")
    p.add_argument("--k", type=int, default=5,
                   help="pseudo-sequence length")
    p.add_argument("--dt", type=float, default=1e-4,
                   help="token spacing in the pseudo-sequence")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=None,
                   help="seed for observations/noise; defaults to --seed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-obs", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.0,
                   help="relative Gaussian noise level on observations")
    p.add_argument("--data-weight", type=float, default=10.0)
    p.add_argument("--beta-init", type=float, default=1.0)
    p.add_argument("--eval-grid", type=int, default=101)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--history-size", type=int, default=100)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--json-out", default=None)
    p.add_argument("--save", default=None)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    data_seed = args.data_seed if args.data_seed is not None else args.seed
    args.data_seed = data_seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = build_model(
        args.device, d_hidden=args.d_hidden, d_model=args.d_model,
        heads=args.heads, n_layers=args.n_layers, model_type=args.model,
    )
    data = build_data(args.device, k=args.k, dt=args.dt)
    x_obs, t_obs, u_obs = build_observations(
        args.device, args.k, args.dt, args.n_obs, args.noise, data_seed,
    )

    if args.mode == "eval":
        if not args.save:
            raise SystemExit("--save is required in eval mode")
        ckpt = torch.load(args.save, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        beta_hat = float(ckpt["beta_hat"])
        rl1, rl2, _, _ = evaluate(
            model, args.device, args.k, args.dt, args.eval_grid, hard_ic=True,
        )
        print(json.dumps({
            "beta_hat": beta_hat,
            "relative_beta_error": abs(beta_hat - TRUE_BETA) / TRUE_BETA,
            "relative_L1": rl1,
            "relative_L2": rl2,
        }, indent=2))
        return

    print(
        f"device={args.device} pde=convection_inverse k={args.k} "
        f"dt={args.dt:g} n_obs={args.n_obs} noise={args.noise:g} "
        f"params={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    summary, history = train(model, data, x_obs, t_obs, u_obs, args.device, args)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "beta_hat": summary["beta_hat"],
            "args": vars(args),
        }, args.save)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "history": history}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
