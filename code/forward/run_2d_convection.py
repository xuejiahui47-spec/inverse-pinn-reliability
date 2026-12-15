"""2D convection-diffusion benchmark for PINNsFormer.

PDE:
    u_t + beta*u_x + beta*u_y - nu*(u_xx + u_yy) = 0
on [0, 2*pi]^2 x [0, 1], with periodic boundaries and
    u(x, y, 0) = sin(x + y).
Exact solution:
    u*(x, y, t) = sin(x + y - 2*beta*t) * exp(-2*nu*t).

The hard-IC parameterization is u = u0(x, y) + t * NN(x, y, t).
This script is deliberately separate from the 1D benchmark scripts so the
existing reaction/convection/wave results remain untouched.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

from model.pinnsformer import PINNsformer

TWO_PI = 2.0 * np.pi
PDE = "advection"


def make_seq(x: np.ndarray, y: np.ndarray, t: np.ndarray, k: int, dt: float) -> np.ndarray:
    """Return an (N, k, 3) array of (x, y, t+j*dt) pseudo-sequences."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    t = np.asarray(t, dtype=np.float64).reshape(-1)
    tt = t[:, None] + np.arange(k, dtype=np.float64)[None, :] * dt
    xx = np.repeat(x[:, None], k, axis=1)
    yy = np.repeat(y[:, None], k, axis=1)
    return np.stack((xx, yy, tt), axis=-1)


def to_tensor(a: np.ndarray, device: str, grad: bool = True) -> torch.Tensor:
    return torch.tensor(
        np.ascontiguousarray(a), dtype=torch.float32, device=device,
        requires_grad=grad,
    )


def build_data(device: str, k: int, dt: float, n_train: int, n_time: int):
    xs = np.linspace(0.0, TWO_PI, n_train, endpoint=False)
    ys = np.linspace(0.0, TWO_PI, n_train, endpoint=False)
    ts = np.linspace(0.0, 1.0, n_time)

    X, Y, T = np.meshgrid(xs, ys, ts, indexing="ij")
    res = make_seq(X.ravel(), Y.ravel(), T.ravel(), k, dt)

    # Periodic boundary pairs: x=0 vs x=2*pi, and y=0 vs y=2*pi.
    Yb, Tb = np.meshgrid(ys, ts, indexing="ij")
    Xb, Tb2 = np.meshgrid(xs, ts, indexing="ij")
    left = make_seq(np.zeros_like(Yb).ravel(), Yb.ravel(), Tb.ravel(), k, dt)
    right = make_seq(np.full_like(Yb, TWO_PI).ravel(), Yb.ravel(), Tb.ravel(), k, dt)
    bottom = make_seq(Xb.ravel(), np.zeros_like(Xb).ravel(), Tb2.ravel(), k, dt)
    top = make_seq(Xb.ravel(), np.full_like(Xb, TWO_PI).ravel(), Tb2.ravel(), k, dt)

    def split(seq):
        return (
            to_tensor(seq[..., 0:1], device),
            to_tensor(seq[..., 1:2], device),
            to_tensor(seq[..., 2:3], device),
        )

    return {
        "res": split(res),
        "left": split(left),
        "right": split(right),
        "bottom": split(bottom),
        "top": split(top),
    }


def build_model(device: str, d_model=32, d_hidden=512, heads=2, n_layers=1) -> PINNsformer:
    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    model = PINNsformer(
        d_out=1, d_model=d_model, d_hidden=d_hidden, N=n_layers,
        heads=heads, in_dim=3,
    ).to(device)
    model.apply(init_weights)
    return model


def u0(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if PDE == "heat":
        return torch.sin(x) * torch.sin(y)
    return torch.sin(x + y)


def apply_hard_ic(raw, x, y, t):
    return u0(x, y) + t * raw


def exact(x: torch.Tensor, y: torch.Tensor, t: torch.Tensor,
          beta: float, nu: float) -> torch.Tensor:
    if PDE == "heat":
        return torch.sin(x) * torch.sin(y) * torch.exp(-2.0 * nu * t)
    return torch.sin(x + y - 2.0 * beta * t) * torch.exp(-2.0 * nu * t)


def relative_errors(pred: torch.Tensor, truth: torch.Tensor):
    diff = pred - truth
    l1 = torch.sum(torch.abs(diff)).item() / torch.sum(torch.abs(truth)).item()
    l2 = torch.sqrt(torch.sum(diff ** 2)).item() / torch.sqrt(torch.sum(truth ** 2)).item()
    return l1, l2


@torch.no_grad()
def evaluate(model, device, k, dt, beta, nu, grid=41, n_time=21, hard_ic=True):
    xs = np.linspace(0.0, TWO_PI, grid, endpoint=False)
    ys = np.linspace(0.0, TWO_PI, grid, endpoint=False)
    ts = np.linspace(0.0, 1.0, n_time)
    X, Y, T = np.meshgrid(xs, ys, ts, indexing="ij")
    seq = make_seq(X.ravel(), Y.ravel(), T.ravel(), k, dt)
    x = to_tensor(seq[..., 0:1], device, grad=False)
    y = to_tensor(seq[..., 1:2], device, grad=False)
    t = to_tensor(seq[..., 2:3], device, grad=False)
    raw = model(x, y, t)
    pred = apply_hard_ic(raw, x, y, t) if hard_ic else raw
    truth = exact(x, y, t, beta, nu)
    l1, l2 = relative_errors(pred, truth)
    return l1, l2, pred.detach().cpu().numpy(), truth.detach().cpu().numpy()


def train(model, data, device, args):
    x_res, y_res, t_res = data["res"]
    # Boundary tensors do not need input gradients.
    for key in ("left", "right", "bottom", "top"):
        for v in data[key]:
            v.requires_grad_(False)

    optim = LBFGS(
        model.parameters(), lr=args.lr, max_iter=args.max_iter,
        history_size=args.history_size,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9, tolerance_change=1e-12,
    )

    history = []
    total_calls = 0
    cum_wall = 0.0
    start = time.perf_counter()

    def closure():
        nonlocal total_calls
        total_calls += 1
        optim.zero_grad()
        raw = model(x_res, y_res, t_res)
        pred = apply_hard_ic(raw, x_res, y_res, t_res)

        u_t = torch.autograd.grad(
            pred, t_res, grad_outputs=torch.ones_like(pred),
            retain_graph=True, create_graph=True,
        )[0]
        u_x = torch.autograd.grad(
            pred, x_res, grad_outputs=torch.ones_like(pred),
            retain_graph=True, create_graph=True,
        )[0]
        u_y = torch.autograd.grad(
            pred, y_res, grad_outputs=torch.ones_like(pred),
            retain_graph=True, create_graph=True,
        )[0]
        diffusion = 0.0
        if args.nu != 0.0:
            u_xx = torch.autograd.grad(
                u_x, x_res, grad_outputs=torch.ones_like(u_x),
                retain_graph=True, create_graph=True,
            )[0]
            u_yy = torch.autograd.grad(
                u_y, y_res, grad_outputs=torch.ones_like(u_y),
                retain_graph=True, create_graph=True,
            )[0]
            diffusion = args.nu * (u_xx + u_yy)

        if PDE == "heat":
            residual = u_t - diffusion
        else:
            residual = u_t + args.beta * (u_x + u_y) - diffusion
        loss_res = torch.mean(residual ** 2)

        def bval(key):
            b = data[key]
            raw_b = model(*b)
            return apply_hard_ic(raw_b, *b)

        u_left, u_right = bval("left"), bval("right")
        u_bottom, u_top = bval("bottom"), bval("top")
        loss_bc = torch.mean((u_left - u_right) ** 2) + torch.mean((u_bottom - u_top) ** 2)
        loss = loss_res + loss_bc
        loss.backward()
        closure.losses = (loss_res.item(), loss_bc.item(), loss.item())
        return loss

    for it in range(args.iters):
        t0 = time.perf_counter()
        optim.step(closure)
        step_s = time.perf_counter() - t0
        cum_wall += step_s

        if it % args.log_every == 0 or it == args.iters - 1:
            hist = {
                "it": it,
                "s_step": step_s,
                "cum_wall_s": cum_wall,
                "res": closure.losses[0],
                "bc": closure.losses[1],
                "sum": closure.losses[2],
            }
            if args.eval_every and (it % args.eval_every == 0 or it == args.iters - 1):
                rl1, rl2, _, _ = evaluate(
                    model, device, args.k, args.dt, args.beta, args.nu,
                    args.eval_grid, args.eval_time, hard_ic=True,
                )
                hist.update(eval_rl1=rl1, eval_rl2=rl2)
            history.append(hist)
            print(
                f"[{it:4d}/{args.iters}] res={hist['res']:.3e} "
                f"bc={hist['bc']:.3e} sum={hist['sum']:.3e} "
                f"s/step={step_s:.2f} wall={cum_wall:.1f}s"
                + (f" | rL1={hist['eval_rl1']:.5f}" if "eval_rl1" in hist else ""),
                flush=True,
            )

    total_wall = time.perf_counter() - start
    rl1, rl2, pred, truth = evaluate(
        model, device, args.k, args.dt, args.beta, args.nu,
        args.eval_grid, args.eval_time, hard_ic=True,
    )
    summary = {
        "pde": f"2d_{PDE}",
        "params": sum(p.numel() for p in model.parameters()),
        "seed": args.seed,
        "k": args.k,
        "dt": args.dt,
        "beta": args.beta,
        "nu": args.nu,
        "iters": args.iters,
        "total_wall_s": total_wall,
        "mean_s_step": total_wall / max(args.iters, 1),
        "mean_calls_step": total_calls / max(args.iters, 1),
        "relative_L1": rl1,
        "relative_L2": rl2,
    }
    return summary, history, pred, truth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "eval"), default="train")
    p.add_argument("--pde", choices=("advection", "heat"), default="advection")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=5.0)
    p.add_argument("--nu", type=float, default=0.01)
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-train", type=int, default=25)
    p.add_argument("--n-time", type=int, default=11)
    p.add_argument("--eval-grid", type=int, default=41)
    p.add_argument("--eval-time", type=int, default=21)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--history-size", type=int, default=100)
    p.add_argument("--json-out", default=None)
    p.add_argument("--save", default=None)
    p.add_argument("--npz", default=None)
    args = p.parse_args()

    global PDE
    PDE = args.pde

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = build_model(
        args.device, d_model=args.d_model, d_hidden=args.d_hidden,
        heads=args.heads, n_layers=args.n_layers,
    )
    data = build_data(args.device, args.k, args.dt, args.n_train, args.n_time)

    print(
        f"device={args.device} pde=2d_convection k={args.k} dt={args.dt} "
        f"beta={args.beta} nu={args.nu} params={sum(p.numel() for p in model.parameters())}",
        flush=True,
    )

    if args.mode == "eval":
        if not args.save:
            raise SystemExit("--save is required for --mode eval")
        ckpt = torch.load(args.save, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        rl1, rl2, _, _ = evaluate(
            model, args.device, args.k, args.dt, args.beta, args.nu,
            args.eval_grid, args.eval_time, hard_ic=True,
        )
        print(json.dumps({"relative_L1": rl1, "relative_L2": rl2}, indent=2))
        return

    summary, history, pred, truth = train(model, data, args.device, args)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args)}, args.save)
    if args.npz:
        Path(args.npz).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.npz, pred=pred, truth=truth)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "history": history}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

