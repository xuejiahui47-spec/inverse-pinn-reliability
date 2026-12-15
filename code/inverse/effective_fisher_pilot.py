"""Pilot: effective observation sensitivity from implicit differentiation.

This is a proof-of-concept.  It uses finite-difference Hessian-vector products
on the *training objective* at a saved checkpoint.  If the run is too slow or
numerically unstable, do not use its numbers in the paper without checking.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

ROOT = Path(__file__).resolve().parent.parent
CODE = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
sys.path.insert(0, str(CODE))

from run_1d_reaction_fast import build_data, build_model  # noqa: E402
from run_1d_reaction_inverse import build_observations  # noqa: E402


def make_fwd(device, k, dt):
    model = build_model(device, d_hidden=512, d_model=32, heads=2, n_layers=1,
                        model_type="pinnsformer")

    def apply_hard_ic(x, t, raw):
        u0 = torch.exp(-(x - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))
        return u0 + t * raw

    return model, apply_hard_ic


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="inv_sensor10_k3_s1.pt")
    p.add_argument("--n-obs", type=int, default=10)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--epsilon", type=float, default=1e-3)
    p.add_argument("--theta-h", type=float, default=2e-2)
    p.add_argument("--maxiter", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="effective_fisher_pilot.json")
    args = p.parse_args()

    torch.manual_seed(0)
    device = args.device if torch.cuda.is_available() else "cpu"
    model, hard_ic = make_fwd(device, args.k, args.dt)
    ckpt = torch.load(RUNS / args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.train()
    params = list(model.parameters())
    theta_hat = float(ckpt.get("k_hat", 1.0))
    log_k_hat = math.log(theta_hat)

    data = build_data(device, k=args.k, dt=args.dt)
    for v in data.values():
        v.requires_grad_(False)
    data["x_res"].requires_grad_(True)
    data["t_res"].requires_grad_(True)
    x_obs, t_obs, u_obs = build_observations(
        device, args.k, args.dt, args.n_obs, 0.0, 1,
    )

    def loss_at(theta, vector=None):
        if vector is not None:
            vector_to_parameters(vector, params)
        log_k = torch.tensor([theta], dtype=torch.float32, device=device,
                             requires_grad=True)
        fwd = lambda x, t: hard_ic(x, t, model(x, t))
        pred_res = fwd(data["x_res"], data["t_res"])
        pred_left = fwd(data["x_left"], data["t_left"])
        pred_upper = fwd(data["x_upper"], data["t_upper"])
        pred_lower = fwd(data["x_lower"], data["t_lower"])
        pred_obs = fwd(x_obs, t_obs)
        u_t = torch.autograd.grad(
            pred_res, data["t_res"], grad_outputs=torch.ones_like(pred_res),
            retain_graph=True, create_graph=True,
        )[0]
        k_hat = torch.exp(log_k)
        loss_res = torch.mean((u_t - k_hat * pred_res * (1 - pred_res)) ** 2)
        loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
        loss_ic = torch.mean(
            (pred_left[:, 0, 0] - torch.sin(data["x_left"][:, 0, 0])) ** 2
        )
        loss_data = torch.mean((pred_obs[:, 0, 0] - u_obs) ** 2)
        loss = loss_res + loss_bc + 10.0 * loss_ic + 10.0 * loss_data
        return loss, log_k, pred_obs

    # Current gradient and derivative w.r.t. theta.
    t0 = time.perf_counter()
    loss, log_k, pred_obs = loss_at(log_k_hat)
    grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    g = parameters_to_vector([g if g is not None else torch.zeros_like(p)
                              for g, p in zip(grads, params)]).detach()
    dloss_dtheta = torch.autograd.grad(loss, log_k, retain_graph=False)[0].detach()
    print("loss", float(loss), "theta", theta_hat, "grad_norm", float(g.norm()),
          "dL/dtheta", float(dloss_dtheta), "time", time.perf_counter() - t0)

    # L_{psi, theta} by central difference of grad_psi wrt theta.
    def grad_at(theta):
        loss, _, _ = loss_at(theta)
        gg = torch.autograd.grad(loss, params, allow_unused=True)
        return parameters_to_vector([x if x is not None else torch.zeros_like(p)
                                     for x, p in zip(gg, params)]).detach()

    t0 = time.perf_counter()
    gp = grad_at(log_k_hat + args.theta_h)
    gm = grad_at(log_k_hat - args.theta_h)
    g_theta = (gp - gm) / (2 * args.theta_h)
    print("g_theta norm", float(g_theta.norm()), "time", time.perf_counter() - t0)

    base_vec = parameters_to_vector(params).detach().clone()

    def hvp(v):
        t0 = time.perf_counter()
        # Central difference of gradients for better symmetry.
        vp = base_vec + args.epsilon * v
        vm = base_vec - args.epsilon * v
        gp = grad_at_vec(vp)
        gm = grad_at_vec(vm)
        out = (gp - gm) / (2 * args.epsilon)
        print("hvp time", round(time.perf_counter() - t0, 2), "norm", float(out.norm()), flush=True)
        return out

    def grad_at_vec(vector):
        vector_to_parameters(vector, params)
        loss, _, _ = loss_at(log_k_hat)
        gg = torch.autograd.grad(loss, params, allow_unused=True)
        out = parameters_to_vector([x if x is not None else torch.zeros_like(p)
                                    for x, p in zip(gg, params)]).detach()
        return out

    # Solve (H + lambda I) v = -g_theta with MINRES.
    lam = 1e-3
    P = base_vec.numel()
    A = spla.LinearOperator((P, P), matvec=lambda v: hvp(torch.tensor(v, dtype=torch.float32, device=device)).cpu().numpy() + lam * v)
    b = -g_theta.cpu().numpy()
    t0 = time.perf_counter()
    v, info = spla.minres(A, b, maxiter=args.maxiter, rtol=1e-3, show=False)
    print("minres info", info, "time", time.perf_counter() - t0, "v norm", np.linalg.norm(v))
    v = torch.tensor(v, dtype=torch.float32, device=device)
    vector_to_parameters(base_vec + args.epsilon * v, params)
    with torch.no_grad():
        pred_pert = hard_ic(x_obs, t_obs, model(x_obs, t_obs))[:, 0, 0]
    vector_to_parameters(base_vec, params)
    with torch.no_grad():
        pred_base = hard_ic(x_obs, t_obs, model(x_obs, t_obs))[:, 0, 0]
    du = (pred_pert - pred_base) / args.epsilon
    print("du*theta", (du * theta_hat).cpu().numpy())

    result = {
        "checkpoint": args.checkpoint,
        "theta_hat": theta_hat,
        "loss": float(loss),
        "grad_norm": float(g.norm()),
        "g_theta_norm": float(g_theta.norm()),
        "minres_info": int(info),
        "v_norm": float(torch.tensor(v).norm()),
        "du_dtheta": du.cpu().tolist(),
    }
    (RUNS / args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
