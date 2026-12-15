"""1D reaction-diffusion (PINNsFormer, ICLR 2024).

Reproduces demo/1d_reaction/1d_reaction_pinnsformer.ipynb as a CLI script.

  u_t = 5u(1-u),  x in [0, 2pi], t in [0, 1]
  u(x, 0) = exp(-(x-pi)^2 / (2*(pi/4)^2)), periodic BC

Usage:
  python run_1d_reaction.py --mode eval              # evaluate official checkpoint
  python run_1d_reaction.py --mode train --iters 500 # train from scratch
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

from model.pinnsformer import PINNsformer
from util import get_data, get_n_params, make_time_sequence

CURVE = 5.0
X_RANGE = [0.0, 2 * np.pi]
T_RANGE = [0.0, 1.0]
SEED = 0


def build_data(device):
    res, b_left, b_right, b_upper, b_lower = get_data(X_RANGE, T_RANGE, 51, 51)

    res = make_time_sequence(res, num_step=5, step=1e-4)
    b_left = make_time_sequence(b_left, num_step=5, step=1e-4)
    b_right = make_time_sequence(b_right, num_step=5, step=1e-4)
    b_upper = make_time_sequence(b_upper, num_step=5, step=1e-4)
    b_lower = make_time_sequence(b_lower, num_step=5, step=1e-4)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32, requires_grad=True, device=device)
    res, b_left, b_right, b_upper, b_lower = map(to_t, (res, b_left, b_right, b_upper, b_lower))

    return dict(
        x_res=res[:, :, 0:1], t_res=res[:, :, 1:2],
        x_left=b_left[:, :, 0:1], t_left=b_left[:, :, 1:2],
        x_right=b_right[:, :, 0:1], t_right=b_right[:, :, 1:2],
        x_upper=b_upper[:, :, 0:1], t_upper=b_upper[:, :, 1:2],
        x_lower=b_lower[:, :, 0:1], t_lower=b_lower[:, :, 1:2],
    )


def build_model(device):
    model = PINNsformer(d_out=1, d_hidden=512, d_model=32, N=1, heads=2).to(device)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

    model.apply(init_weights)
    return model


def analytic(x, t):
    h = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
    return h * np.exp(CURVE * t) / (h * np.exp(CURVE * t) + 1 - h)


@torch.no_grad()
def evaluate(model, device, grid=101):
    res_test, _, _, _, _ = get_data(X_RANGE, T_RANGE, grid, grid)
    seq = make_time_sequence(res_test, num_step=5, step=1e-4)
    seq = torch.tensor(seq, dtype=torch.float32, device=device)

    pred = model(seq[:, :, 0:1], seq[:, :, 1:2])[:, 0:1]
    pred = pred.cpu().numpy().reshape(grid, grid)

    u = analytic(res_test[:, 0], res_test[:, 1]).reshape(grid, grid)
    rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
    rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
    return float(rl1), float(rl2), pred, u


def train(model, data, device, iters, lr=1.0, log_every=10):
    optim = LBFGS(model.parameters(), lr=lr, line_search_fn="strong_wolfe")
    history = []

    for it in range(iters):
        t0 = time.time()

        def closure():
            pred_res = model(data["x_res"], data["t_res"])
            pred_left = model(data["x_left"], data["t_left"])
            pred_right = model(data["x_right"], data["t_right"])
            pred_upper = model(data["x_upper"], data["t_upper"])
            pred_lower = model(data["x_lower"], data["t_lower"])

            u_x = torch.autograd.grad(pred_res, data["x_res"], grad_outputs=torch.ones_like(pred_res),
                                      retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(pred_res, data["t_res"], grad_outputs=torch.ones_like(pred_res),
                                      retain_graph=True, create_graph=True)[0]

            loss_res = torch.mean((u_t - CURVE * pred_res * (1 - pred_res)) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_ic = torch.mean(
                (pred_left[:, 0] - torch.exp(-(data["x_left"][:, 0] - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))) ** 2
            )

            loss = loss_res + loss_bc + loss_ic
            optim.zero_grad()
            loss.backward()
            closure.losses = (loss_res.item(), loss_bc.item(), loss_ic.item())
            return loss

        optim.step(closure)
        res_l, bc_l, ic_l = closure.losses
        history.append([res_l, bc_l, ic_l, res_l + bc_l + ic_l])
        if it % log_every == 0 or it == iters - 1:
            print(f"[{it:4d}/{iters}] res={res_l:.3e} bc={bc_l:.3e} ic={ic_l:.3e} "
                  f"sum={res_l + bc_l + ic_l:.3e} ({time.time() - t0:.1f}s/it)", flush=True)

    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["eval", "train"], default="eval")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--ckpt", type=str, default="checkpoint/1dreaction_pinnsformer.pt")
    p.add_argument("--save", type=str, default="1dreaction_pinnsformer_retrained.pt")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args()

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    model = build_model(device)
    print(f"device={device}  params={get_n_params(model):,}")

    if args.mode == "train":
        data = build_data(device)
        t0 = time.time()
        hist = train(model, data, device, args.iters, log_every=args.log_every)
        print(f"training done in {(time.time() - t0) / 60:.1f} min")
        torch.save(model.state_dict(), args.save)
        print(f"saved -> {args.save}")
    else:
        state = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(state)
        print(f"loaded {args.ckpt}")

    rl1, rl2, pred, u = evaluate(model, device)
    print(json.dumps({"relative_L1": rl1, "relative_L2": rl2}, indent=2))

    np.savez("1dreaction_result.npz", pred=pred, exact=u)
    print("saved -> 1dreaction_result.npz")


if __name__ == "__main__":
    main()
