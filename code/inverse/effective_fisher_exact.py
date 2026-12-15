"""Exact Hessian-vector-product pilot for effective observation sensitivity."""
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="inv_sensor10_k3_s1.pt")
    p.add_argument("--n-obs", type=int, default=10)
    p.add_argument("--data-seed", type=int, default=1)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--maxiter", type=int, default=5)
    p.add_argument("--damping", type=float, default=1e-3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default="effective_fisher_exact.json")
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    model = build_model(device, d_hidden=512, d_model=32, heads=2, n_layers=1,
                        model_type="pinnsformer")
    ckpt = torch.load(RUNS / args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    params = list(model.parameters())
    theta_hat = float(ckpt.get("k_hat", 1.0))
    log_k_hat = math.log(theta_hat)

    data = build_data(device, k=args.k, dt=args.dt)
    for v in data.values():
        v.requires_grad_(False)
    data["x_res"].requires_grad_(True)
    data["t_res"].requires_grad_(True)
    x_obs, t_obs, u_obs = build_observations(
        device, args.k, args.dt, args.n_obs, 0.0, args.data_seed,
    )

    def hard_ic(x, t, raw):
        u0 = torch.exp(-(x - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))
        return u0 + t * raw

    def loss_at(theta):
        log_k = torch.tensor([theta], dtype=torch.float32, device=device,
                             requires_grad=True)

        def fwd(x, t):
            return hard_ic(x, t, model(x, t))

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

    t0 = time.perf_counter()
    loss, log_k, pred_obs = loss_at(log_k_hat)
    gpsi = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)
    g = parameters_to_vector(gpsi).detach()
    gtheta = torch.autograd.grad(loss, log_k, retain_graph=True)[0].detach()
    print("loss", float(loss), "grad_norm", float(g.norm()),
          "dL/dtheta", float(gtheta), "time", time.perf_counter() - t0)

    def grad_psi_at(theta):
        loss, _, _ = loss_at(theta)
        gg = torch.autograd.grad(loss, params, allow_unused=True)
        return parameters_to_vector([x if x is not None else torch.zeros_like(p)
                                     for x, p in zip(gg, params)]).detach()

    h = 2e-2
    gp = grad_psi_at(log_k_hat + h)
    gm = grad_psi_at(log_k_hat - h)
    g_theta = (gp - gm) / (2 * h)
    print("g_theta_norm", float(g_theta.norm()))

    def to_tuple(vec):
        out = []
        off = 0
        for p in params:
            n = p.numel()
            out.append(vec[off:off + n].view_as(p))
            off += n
        return tuple(out)

    def hvp(v):
        t0 = time.perf_counter()
        out = torch.autograd.grad(gpsi, params, grad_outputs=to_tuple(v),
                                  retain_graph=True, allow_unused=True)
        out = parameters_to_vector([x if x is not None else torch.zeros_like(p)
                                    for x, p in zip(out, params)]).detach()
        print("hvp time", round(time.perf_counter() - t0, 2),
              "norm", float(out.norm()), flush=True)
        return out

    lam = args.damping
    P = g.numel()
    base = parameters_to_vector(params).detach().clone()
    A = spla.LinearOperator(
        (P, P),
        matvec=lambda v: hvp(torch.tensor(v, dtype=torch.float32, device=device)).cpu().numpy() + lam * v,
    )
    b = -g_theta.cpu().numpy()
    t0 = time.perf_counter()
    v, info = spla.minres(A, b, maxiter=args.maxiter, rtol=1e-3, show=False)
    print("minres info", info, "time", time.perf_counter() - t0,
          "v norm", np.linalg.norm(v))
    v = torch.tensor(v, dtype=torch.float32, device=device)
    eps = 1e-3
    vector_to_parameters(base + eps * v, params)
    with torch.no_grad():
        pred_pert = hard_ic(x_obs, t_obs, model(x_obs, t_obs))[:, 0, 0]
    vector_to_parameters(base, params)
    with torch.no_grad():
        pred_base = hard_ic(x_obs, t_obs, model(x_obs, t_obs))[:, 0, 0]
    du = (pred_pert - pred_base) / eps
    print("du_dtheta*theta", (du * theta_hat).cpu().numpy())

    # Idealized exact-forward Fisher information at the true reaction rate.
    from run_1d_reaction_inverse import exact_np

    x_np = x_obs[:, 0, 0].detach().cpu().numpy()
    t_np = t_obs[:, 0, 0].detach().cpu().numpy()
    u_exact = u_obs.detach().cpu().numpy()
    h_du = 1e-5
    du_ideal = (
        exact_np(x_np, t_np, 5.0 + h_du) - exact_np(x_np, t_np, 5.0 - h_du)
    ) / (2 * h_du) * 5.0
    var = (0.01 * np.maximum(np.abs(u_exact), 1e-3)) ** 2
    du_eff = du.detach().cpu().numpy()
    f_eff = float(np.sum(du_eff**2 / var))
    f_ideal = float(np.sum(du_ideal**2 / var))
    is_eff = float(np.sum(du_eff**2) / np.sum(u_exact**2))
    is_ideal = float(np.sum(du_ideal**2) / np.sum(u_exact**2))
    print("F_eff", f_eff, "F_ideal", f_ideal, "ratio", f_eff / f_ideal)
    print("I_s_eff", is_eff, "I_s_ideal", is_ideal)

    out = {
        "checkpoint": args.checkpoint,
        "data_seed": args.data_seed,
        "theta_hat": theta_hat,
        "loss": float(loss),
        "grad_norm": float(g.norm()),
        "g_theta_norm": float(g_theta.norm()),
        "minres_info": int(info),
        "v_norm": float(v.norm()),
        "du_dtheta": du.cpu().tolist(),
        "F_eff": f_eff,
        "F_ideal": f_ideal,
        "F_ratio": f_eff / f_ideal,
        "I_s_eff": is_eff,
        "I_s_ideal": is_ideal,
    }
    (RUNS / args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
