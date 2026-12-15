"""2D heat inverse pilot for the restart-vs-remeasure paper.

PDE: u_t = nu (u_xx + u_yy), (x,y) in [0,2*pi]^2, t in [0,1],
u(x,y,0)=sin(x)sin(y), exact solution exp(-2 nu t) sin(x)sin(y).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.optim import LBFGS

ROOT = Path(__file__).resolve().parents[2]
PINN_CODE = ROOT / "01_PINNsFormer_论文" / "10_代码工程" / "pinn" / "code" / "pinnsformer"
sys.path.insert(0, str(PINN_CODE))

import run_2d_convection as fwd  # noqa: E402
from model.pinnsformer import PINNsformer  # noqa: E402

fwd.PDE = "heat"
TWO_PI = 2.0 * np.pi
TRUE_NU = 0.1


def build_observations(device, k, dt, n_obs, noise, data_seed):
    rng = np.random.default_rng(data_seed)
    x = rng.uniform(0.0, TWO_PI, n_obs)
    y = rng.uniform(0.0, TWO_PI, n_obs)
    t = rng.uniform(0.15, 1.0, n_obs)
    u = np.sin(x) * np.sin(y) * np.exp(-2.0 * TRUE_NU * t)
    if noise > 0:
        u = u + noise * np.maximum(np.abs(u), 1e-3) * rng.standard_normal(n_obs)
    seq = fwd.make_seq(x, y, t, k, dt)
    xo = fwd.to_tensor(seq[..., 0:1], device)
    yo = fwd.to_tensor(seq[..., 1:2], device)
    to = fwd.to_tensor(seq[..., 2:3], device)
    uo = torch.tensor(u, dtype=torch.float32, device=device)
    return xo, yo, to, uo


def build_model(device, d_model, d_hidden, heads, n_layers):
    model = PINNsformer(
        d_out=1, d_model=d_model, d_hidden=d_hidden, N=n_layers,
        heads=heads, in_dim=3,
    ).to(device)
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            torch.nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
    return model


def train(model, data, obs, device, args):
    Xo, Yo, To, Uo = obs
    for key in ("left", "right", "bottom", "top"):
        for v in data[key]:
            v.requires_grad_(False)
    x_res, y_res, t_res = data["res"]
    # The res tensors are the ones used by the PDE residual.
    x_res.requires_grad_(True)
    y_res.requires_grad_(True)
    t_res.requires_grad_(True)

    log_nu = torch.tensor(
        [math.log(max(args.nu_init, 1e-8))], dtype=torch.float32,
        device=device, requires_grad=True,
    )
    params = list(model.parameters()) + [log_nu]
    optim = LBFGS(
        params, lr=args.lr, max_iter=args.max_iter,
        history_size=args.history_size, line_search_fn="strong_wolfe",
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
        pred = fwd.apply_hard_ic(raw, x_res, y_res, t_res)
        u_t = torch.autograd.grad(
            pred, t_res, torch.ones_like(pred), retain_graph=True, create_graph=True,
        )[0]
        u_x = torch.autograd.grad(
            pred, x_res, torch.ones_like(pred), retain_graph=True, create_graph=True,
        )[0]
        u_y = torch.autograd.grad(
            pred, y_res, torch.ones_like(pred), retain_graph=True, create_graph=True,
        )[0]
        u_xx = torch.autograd.grad(
            u_x, x_res, torch.ones_like(u_x), retain_graph=True, create_graph=True,
        )[0]
        u_yy = torch.autograd.grad(
            u_y, y_res, torch.ones_like(u_y), retain_graph=True, create_graph=True,
        )[0]
        nu_hat = torch.exp(log_nu)
        loss_res = torch.mean((u_t - nu_hat * (u_xx + u_yy)) ** 2)

        def bval(key):
            b = data[key]
            return fwd.apply_hard_ic(model(*b), *b)

        loss_bc = (
            torch.mean((bval("left") - bval("right")) ** 2)
            + torch.mean((bval("bottom") - bval("top")) ** 2)
        )
        pred_obs = fwd.apply_hard_ic(model(Xo, Yo, To), Xo, Yo, To)
        loss_data = torch.mean((pred_obs[:, 0, 0] - Uo) ** 2)
        loss = loss_res + loss_bc + args.data_weight * loss_data
        loss.backward()
        closure.losses = (loss_res.item(), loss_bc.item(), loss_data.item(),
                          loss.item())
        return loss

    for it in range(args.iters):
        t0 = time.perf_counter()
        optim.step(closure)
        step_s = time.perf_counter() - t0
        cum_wall += step_s
        if it % args.log_every == 0 or it == args.iters - 1:
            res, bc, data_l, total_l = closure.losses
            hist = {
                "it": it, "s_step": step_s, "cum_wall_s": cum_wall,
                "res": res, "bc": bc, "data": data_l, "sum": total_l,
                "nu_hat": float(torch.exp(log_nu).detach().cpu()),
            }
            history.append(hist)
            print(
                f"[{it:4d}/{args.iters}] res={res:.3e} bc={bc:.3e} "
                f"data={data_l:.3e} nu_hat={hist['nu_hat']:.6f} "
                f"wall={cum_wall:.1f}s", flush=True,
            )

    nu_hat = float(torch.exp(log_nu).detach().cpu())
    rl1, rl2, _, _ = fwd.evaluate(
        model, device, args.k, args.dt, 0.0, TRUE_NU,
        args.eval_grid, args.eval_time, hard_ic=True,
    )
    summary = {
        "pde": "2d_heat_inverse",
        "model": "pinnsformer",
        "seed": args.seed,
        "data_seed": args.data_seed,
        "k": args.k,
        "dt": args.dt,
        "true_nu": TRUE_NU,
        "nu_hat": nu_hat,
        "relative_nu_error": abs(nu_hat - TRUE_NU) / TRUE_NU,
        "relative_L1": rl1,
        "relative_L2": rl2,
        "n_obs": args.n_obs,
        "noise": args.noise,
        "n_train": args.n_train,
        "n_time": args.n_time,
        "iters": args.iters,
        "total_wall_s": time.perf_counter() - start,
        "mean_calls_step": total_calls / max(args.iters, 1),
    }
    return summary, history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--n-obs", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--nu-init", type=float, default=0.01)
    p.add_argument("--data-weight", type=float, default=10.0)
    p.add_argument("--n-train", type=int, default=12)
    p.add_argument("--n-time", type=int, default=6)
    p.add_argument("--eval-grid", type=int, default=31)
    p.add_argument("--eval-time", type=int, default=11)
    p.add_argument("--d-hidden", type=int, default=256)
    p.add_argument("--d-model", type=int, default=16)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--history-size", type=int, default=100)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model = build_model(args.device, args.d_model, args.d_hidden,
                        args.heads, args.n_layers)
    data = fwd.build_data(args.device, args.k, args.dt,
                          args.n_train, args.n_time)
    obs = build_observations(args.device, args.k, args.dt, args.n_obs,
                             args.noise, args.data_seed)

    print(
        f"device={args.device} pde=2d_heat_inverse k={args.k} "
        f"n_obs={args.n_obs} noise={args.noise:g} "
        f"params={sum(p.numel() for p in model.parameters()):,}", flush=True,
    )
    summary, history = train(model, data, obs, args.device, args)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "history": history},
                                  indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
