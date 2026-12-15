"""1D wave benchmark for PINNsFormer.

PDE:
    u_tt = c^2 u_xx,  x in [0, 2*pi], t in [0, 1]
    u(x, 0) = sin(x), u_t(x, 0) = 0, periodic boundary
    u*(x, t) = sin(x) cos(c t)

The hard-IC parameterization is
    u(x, t) = sin(x) + t^2 * NN(x, t),
which enforces both u(x,0)=sin(x) and u_t(x,0)=0 exactly.

Example:
  python run_1d_wave.py --mode train --hard-ic --c 1 \
      --iters 500 --k 5 --dt 1e-4 --device cuda --eval-every 10 \
      --json-out runs/wave_k5_s0.json \
      --save runs/wave_k5_s0.pt --npz runs/wave_k5_s0.npz
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

from run_1d_reaction_fast import build_data, build_model
from util import get_data, get_n_params, make_time_sequence

C_WAVE = 1.0
X_RANGE = [0.0, 2 * np.pi]
T_RANGE = [0.0, 1.0]
SEED = 0


def analytic(x, t):
    return np.sin(x) * np.cos(C_WAVE * t)


def apply_hard_ic(x, t, raw):
    """Exact IC: u(x,0)=sin(x), u_t(x,0)=0."""
    return torch.sin(x) + t * t * raw


@torch.no_grad()
def evaluate(model, device, k=5, dt=1e-4, grid=101, hard_ic=False):
    res_test, _, _, _, _ = get_data(X_RANGE, T_RANGE, grid, grid)
    seq = make_time_sequence(res_test, num_step=k, step=dt)
    seq = torch.tensor(seq, dtype=torch.float32, device=device)

    raw = model(seq[:, :, 0:1], seq[:, :, 1:2])
    if hard_ic:
        raw = apply_hard_ic(seq[:, :, 0:1], seq[:, :, 1:2], raw)
    pred = raw[:, 0:1].cpu().numpy().reshape(grid, grid)

    u = analytic(res_test[:, 0], res_test[:, 1]).reshape(grid, grid)
    rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
    rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
    return float(rl1), float(rl2), pred, u


def train(model, data, device, iters, lr=1.0, log_every=10,
          max_iter=20, history_size=100, max_eval=-1, hard_ic=False,
          meta=None, eval_every=0, eval_k=None, eval_dt=None,
          eval_grid=101, target_rl1=None, fail_rl1=None):
    # Only the residual inputs need autograd for u_t and u_x.
    for v in data.values():
        v.requires_grad_(False)
    data["x_res"].requires_grad_(True)
    data["t_res"].requires_grad_(True)

    optim = LBFGS(
        model.parameters(), lr=lr, max_iter=max_iter,
        history_size=history_size, max_eval=max_eval,
        line_search_fn="strong_wolfe",
    )

    history = []
    state = {"losses": None}
    total_calls = 0
    cum_wall_s = 0.0
    hit_target = False
    hit_step = None
    hit_cum_s = None
    failed_early = False
    fail_step = None
    fail_cum_s = None

    def fwd(x, t):
        raw = model(x, t)
        return apply_hard_ic(x, t, raw) if hard_ic else raw

    for it in range(iters):
        t0 = time.perf_counter()

        def closure():
            nonlocal total_calls
            total_calls += 1
            pred_res = fwd(data["x_res"], data["t_res"])
            pred_left = fwd(data["x_left"], data["t_left"])
            pred_upper = fwd(data["x_upper"], data["t_upper"])
            pred_lower = fwd(data["x_lower"], data["t_lower"])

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
            u_xx = torch.autograd.grad(
                u_x, data["x_res"],
                grad_outputs=torch.ones_like(u_x),
                retain_graph=True, create_graph=True,
            )[0]
            u_tt = torch.autograd.grad(
                u_t, data["t_res"],
                grad_outputs=torch.ones_like(u_t),
                retain_graph=True, create_graph=True,
            )[0]

            loss_res = torch.mean((u_tt - C_WAVE ** 2 * u_xx) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            loss_ic = torch.mean(
                (pred_left[:, 0] - torch.sin(data["x_left"][:, 0])) ** 2
            )
            loss = loss_res + loss_bc + loss_ic
            state["losses"] = (loss_res.item(), loss_bc.item(), loss_ic.item())
            optim.zero_grad()
            loss.backward()
            return loss

        optim.step(closure)
        s_step = time.perf_counter() - t0
        cum_wall_s += s_step
        res_l, bc_l, ic_l = state["losses"]

        eval_rl1 = eval_rl2 = None
        if eval_every > 0 and (it % eval_every == 0 or it == iters - 1):
            eval_rl1, eval_rl2, _, _ = evaluate(
                model, device, eval_k, eval_dt, eval_grid, hard_ic=hard_ic
            )
            if target_rl1 is not None and not hit_target and eval_rl1 <= target_rl1:
                hit_target = True
                hit_step = it
                hit_cum_s = cum_wall_s
            if fail_rl1 is not None and not failed_early and eval_rl1 > fail_rl1:
                failed_early = True
                fail_step = it
                fail_cum_s = cum_wall_s

        hist = {
            "it": it, "res": res_l, "bc": bc_l, "ic": ic_l,
            "sum": res_l + bc_l + ic_l, "s_step": s_step,
            "cum_wall_s": cum_wall_s,
        }
        if eval_rl1 is not None:
            hist.update({"eval_rl1": eval_rl1, "eval_rl2": eval_rl2})
        history.append(hist)

        if (it % log_every == 0 or it == iters - 1
                or eval_rl1 is not None):
            extra = ""
            if eval_rl1 is not None:
                extra = (f" | rL1={eval_rl1:.5f} rL2={eval_rl2:.5f} "
                         f"wall={cum_wall_s:.1f}s")
            print(f"[{it:4d}/{iters}] res={res_l:.3e} bc={bc_l:.3e} "
                  f"ic={ic_l:.3e} sum={hist['sum']:.3e} | "
                  f"s/step={s_step:.2f}{extra}", flush=True)

        if hit_target:
            print(f"target rL1 <= {target_rl1:g} reached at step {it} "
                  f"(rL1={eval_rl1:.5f}, wall={cum_wall_s:.2f}s)", flush=True)
            break
        if failed_early:
            print(f"FAILED EARLY: rL1 > {fail_rl1:g} at step {it} "
                  f"(rL1={eval_rl1:.5f}, wall={cum_wall_s:.2f}s)", flush=True)
            break

    steps_run = len(history)
    total_s = sum(h["s_step"] for h in history)
    summary = dict(meta or {})
    summary.update({
        "pde": "wave",
        "c": C_WAVE,
        "steps_run": steps_run,
        "total_s": total_s,
        "total_wall_s": cum_wall_s,
        "total_calls": total_calls,
        "mean_s_step": total_s / max(steps_run, 1),
        "mean_calls_step": total_calls / max(steps_run, 1),
        "mean_s_closure": total_s / max(total_calls, 1),
        "first_sum": history[0]["sum"] if history else None,
        "last_sum": history[-1]["sum"] if history else None,
        "hit_target": hit_target, "hit_step": hit_step,
        "hit_cum_s": hit_cum_s,
        "failed_early": failed_early, "fail_step": fail_step,
        "fail_cum_s": fail_cum_s,
    })
    return history, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "eval"], default="eval")
    p.add_argument("--variant", default="clean")
    p.add_argument("--model", default="pinnsformer",
                   choices=("pinnsformer", "scaleaware", "scaleaware_t"))
    p.add_argument("--c", type=float, default=1.0,
                   help="wave speed in u_tt = c^2 u_xx")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--history-size", type=int, default=100)
    p.add_argument("--max-eval", type=int, default=-1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--hard-ic", action="store_true")
    p.add_argument("--init-ckpt", type=str, default=None)
    p.add_argument("--ckpt", type=str,
                   default="checkpoint/wave_pinnsformer.pt")
    p.add_argument("--save", type=str, default="wave.pt")
    p.add_argument("--npz", type=str, default="wave_result.npz")
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--eval-k", type=int, default=None)
    p.add_argument("--eval-dt", type=float, default=None)
    p.add_argument("--eval-grid", type=int, default=101)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--target-rl1", type=float, default=None)
    p.add_argument("--fail-rl1", type=float, default=None)
    args = p.parse_args()

    global C_WAVE
    C_WAVE = args.c

    eval_k = args.eval_k if args.eval_k is not None else args.k
    eval_dt = args.eval_dt if args.eval_dt is not None else args.dt
    eval_every = args.eval_every
    if (args.target_rl1 is not None or args.fail_rl1 is not None) and eval_every <= 0:
        eval_every = max(1, args.log_every)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    model = build_model(
        device, args.d_hidden, args.d_model, args.heads, args.n_layers,
        model_type=args.model,
    )
    params = get_n_params(model)
    print(f"device={device} pde=wave model={args.model} params={params:,} "
          f"k={args.k} dt={args.dt:g} hard_ic={args.hard_ic}", flush=True)

    if args.mode == "eval":
        state = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(state)
        print(f"loaded {args.ckpt}", flush=True)
        rl1, rl2, pred, u = evaluate(
            model, device, eval_k, eval_dt, args.eval_grid, hard_ic=args.hard_ic
        )
        np.savez(args.npz, pred=pred, exact=u)
        print(json.dumps({"relative_L1": rl1, "relative_L2": rl2}, indent=2))
        return

    if args.init_ckpt:
        model.load_state_dict(torch.load(args.init_ckpt, map_location=device))
        print(f"initialized from {args.init_ckpt}", flush=True)

    data = build_data(device, args.k, args.dt)
    meta = {
        "params": params, "model": args.model, "seed": args.seed,
        "c": C_WAVE,
        "k": args.k, "dt": args.dt, "d_hidden": args.d_hidden,
        "d_model": args.d_model, "heads": args.heads, "n_layers": args.n_layers,
        "hard_ic": args.hard_ic, "device": str(device),
        "json_out": args.json_out, "eval_every": eval_every,
    }
    t0 = time.time()
    history, summary = train(
        model, data, device, args.iters, lr=args.lr, log_every=args.log_every,
        max_iter=args.max_iter, history_size=args.history_size,
        max_eval=args.max_eval, hard_ic=args.hard_ic, meta=meta,
        eval_every=eval_every, eval_k=eval_k, eval_dt=eval_dt,
        eval_grid=args.eval_grid, target_rl1=args.target_rl1,
        fail_rl1=args.fail_rl1,
    )
    print(f"training done in {(time.time() - t0) / 60:.1f} min", flush=True)

    rl1, rl2, pred, u = evaluate(
        model, device, eval_k, eval_dt, args.eval_grid, hard_ic=args.hard_ic
    )
    summary["relative_L1"] = rl1
    summary["relative_L2"] = rl2
    np.savez(args.npz, pred=pred, exact=u)
    torch.save(model.state_dict(), args.save)
    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "history": history}, f, indent=2)
        print(f"saved -> {path}", flush=True)
    print(json.dumps({"relative_L1": rl1, "relative_L2": rl2}, indent=2))


if __name__ == "__main__":
    main()
