"""Fast 1D reaction PINNsFormer training script.

This is an instrumented, computation-preserving rewrite of
`run_1d_reaction.py`.  For the default soft-IC path, the PDE,
pseudo-sequence, loss terms and LBFGS semantics are unchanged.  It only
removes computation that never enters the loss, and adds timing/counters
so that different variants can be compared fairly.  The optional
`--hard-ic` model changes the output parameterization (see below).

Variants (`--variant`):
  legacy : exact original closure: 5 forwards, u_x + u_t, every input
           tensor requires grad (reproduces the official cost).
  clean  : remove the unused u_x and pred_right, and freeze the input
           gradients that are never used (4 forwards, u_t only).
  fast   : clean + concatenate [res, IC, x=0, x=2pi] into one forward.
  hybrid : clean + concatenate only the three boundary/IC groups, keeping
           the residual forward separate so the u_t VJP stays small.

All four variants are mathematically equivalent for training: the removed
quantities do not appear in the loss, and freezing unused input gradients
does not change parameter gradients.

Usage:
  python run_1d_reaction_fast.py --mode train --variant fast --iters 20
  python run_1d_reaction_fast.py --mode eval
  python run_1d_reaction_fast.py --mode train --variant fast \
      --d-hidden 256 --k 3 --dt 1e-2 --iters 50

Hard-IC robustness option:
  python run_1d_reaction_fast.py --mode train --variant clean --hard-ic
  u(x,t) = u0(x) + t * NN(x,t) makes the t=0 initial condition exact,
  so the trivial solution u=0 is no longer available.  This changes the
  output parameterization; compare hard-IC runs with hard-IC runs, and
  report them separately from the original soft-IC baseline.
"""
import argparse
import json
import random
import time
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS

from model.pinnsformer import PINNsformer
from model.pinnsformer_scaleaware import ScaleAwarePINNsformer
from model.pinnsformer_scaleaware_t import ScaleAwareTPINNsformer
from model.baselines import PINNBaseline, PINNMambaBaseline
from util import get_data, get_n_params, make_time_sequence

CURVE = 5.0
X_RANGE = [0.0, 2 * np.pi]
T_RANGE = [0.0, 1.0]
SEED = 0
VARIANTS = ("legacy", "clean", "fast", "hybrid")


def build_data(device, k=5, dt=1e-4):
    """Build the same 51x51 grid / pseudo-sequences as the official demo."""
    res, b_left, b_right, b_upper, b_lower = get_data(X_RANGE, T_RANGE, 51, 51)
    seqs = [
        make_time_sequence(a, num_step=k, step=dt)
        for a in (res, b_left, b_right, b_upper, b_lower)
    ]

    def to_t(a):
        # Make every slice a real leaf so requires_grad_ can be changed later.
        return torch.tensor(
            np.ascontiguousarray(a), dtype=torch.float32,
            requires_grad=True, device=device,
        )

    res, b_left, b_right, b_upper, b_lower = seqs
    return dict(
        x_res=to_t(res[:, :, 0:1]), t_res=to_t(res[:, :, 1:2]),
        x_left=to_t(b_left[:, :, 0:1]), t_left=to_t(b_left[:, :, 1:2]),
        x_right=to_t(b_right[:, :, 0:1]), t_right=to_t(b_right[:, :, 1:2]),
        x_upper=to_t(b_upper[:, :, 0:1]), t_upper=to_t(b_upper[:, :, 1:2]),
        x_lower=to_t(b_lower[:, :, 0:1]), t_lower=to_t(b_lower[:, :, 1:2]),
    )


def build_att_data(device, att_scales):
    """Multi-scale ATT prototype: concatenate pseudo-sequences at several
    (k, dt) scales, sorted by physical time.  The transformer itself is
    unchanged; the base token (index 0) is used for prediction/evaluation.
    """
    bases = get_data(X_RANGE, T_RANGE, 51, 51)
    seqs = []
    for a in bases:
        parts = [make_time_sequence(a, num_step=k, step=dt)
                 for k, dt in att_scales]
        seq = np.concatenate(parts, axis=1)
        # Chronological order; duplicates at t0 are harmless.
        order = np.argsort(seq[:, :, 1], axis=1)
        seq = np.take_along_axis(seq, order[:, :, None], axis=1)
        seqs.append(seq)
    res, b_left, b_right, b_upper, b_lower = seqs

    def to_t(a):
        return torch.tensor(
            np.ascontiguousarray(a), dtype=torch.float32,
            requires_grad=True, device=device,
        )

    return dict(
        x_res=to_t(res[:, :, 0:1]), t_res=to_t(res[:, :, 1:2]),
        x_left=to_t(b_left[:, :, 0:1]), t_left=to_t(b_left[:, :, 1:2]),
        x_right=to_t(b_right[:, :, 0:1]), t_right=to_t(b_right[:, :, 1:2]),
        x_upper=to_t(b_upper[:, :, 0:1]), t_upper=to_t(b_upper[:, :, 1:2]),
        x_lower=to_t(b_lower[:, :, 0:1]), t_lower=to_t(b_lower[:, :, 1:2]),
    )


def build_model(device, d_hidden=512, d_model=32, heads=2, n_layers=1,
                model_type="pinnsformer"):
    def init_weights(m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                m.bias.data.fill_(0.01)

    def make_base():
        m = PINNsformer(
            d_out=1, d_hidden=d_hidden, d_model=d_model,
            N=n_layers, heads=heads,
        ).to(device)
        m.apply(init_weights)
        return m

    if model_type == "pinn":
        model = PINNBaseline(
            d_out=1, d_hidden=d_hidden, d_model=d_model,
            N=n_layers, heads=heads,
        ).to(device)
        model.apply(init_weights)
        return model
    if model_type == "pinnmamba":
        model = PINNMambaBaseline(
            d_out=1, d_hidden=d_hidden, d_model=d_model,
            N=n_layers, heads=heads,
        ).to(device)
        model.apply(init_weights)
        return model

    if model_type in ("scaleaware", "scaleaware_t"):
        # Build the baseline first and copy its backbone, so a given seed has
        # exactly the same backbone weights in baseline and SNAPE runs.
        base = make_base()
        model_cls = (
            ScaleAwareTPINNsformer
            if model_type == "scaleaware_t"
            else ScaleAwarePINNsformer
        )
        model = model_cls(
            d_out=1, d_hidden=d_hidden, d_model=d_model,
            N=n_layers, heads=heads,
        ).to(device)
        model.load_state_dict(base.state_dict(), strict=False)
        del base
        # Small random PE projection: zero init gives an almost-zero gradient
        # to pos_proj (verified after one LBFGS step), so the branch would
        # never learn.  The gate stays small, keeping the initial perturbation
        # close to the baseline while allowing gradients to grow.
        with torch.no_grad():
            nn.init.xavier_uniform_(model.pos_proj.weight)
            model.pos_proj.weight.mul_(0.1)
            model.pe_scale.fill_(-3.0)
    else:
        model = make_base()
    return model


def analytic(x, t):
    h = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
    return h * np.exp(CURVE * t) / (h * np.exp(CURVE * t) + 1 - h)


def apply_hard_ic(x, t, raw):
    """Exact initial condition by construction: u(x, 0) = u0(x).

    u = u0(x) + t * raw makes the t=0 slice independent of the network.
    u_t = raw + t * raw_t, so autograd through this expression still
    produces the correct time derivative.
    """
    u0 = torch.exp(-(x - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))
    return u0 + t * raw


@torch.no_grad()
def evaluate(model, device, k=5, dt=1e-4, grid=101, hard_ic=False,
             att_scales=None):
    res_test, _, _, _, _ = get_data(X_RANGE, T_RANGE, grid, grid)
    if att_scales:
        parts = [make_time_sequence(res_test, num_step=kk, step=dd)
                 for kk, dd in att_scales]
        seq = np.concatenate(parts, axis=1)
        order = np.argsort(seq[:, :, 1], axis=1)
        seq = np.take_along_axis(seq, order[:, :, None], axis=1)
    else:
        seq = make_time_sequence(res_test, num_step=k, step=dt)
    seq = torch.tensor(seq, dtype=torch.float32, device=device)

    raw = model(seq[:, :, 0:1], seq[:, :, 1:2])
    if hard_ic:
        raw = apply_hard_ic(seq[:, :, 0:1], seq[:, :, 1:2], raw)
    pred = raw[:, 0:1]
    pred = pred.cpu().numpy().reshape(grid, grid)

    u = analytic(res_test[:, 0], res_test[:, 1]).reshape(grid, grid)
    rl1 = np.sum(np.abs(u - pred)) / np.sum(np.abs(u))
    rl2 = np.sqrt(np.sum((u - pred) ** 2) / np.sum(u ** 2))
    return float(rl1), float(rl2), pred, u


def train(model, data, device, iters, variant, lr=1.0, log_every=10,
          max_iter=20, history_size=100, max_eval=-1, hard_ic=False, meta=None,
          eval_every=0, eval_k=None, eval_dt=None, eval_grid=101,
          target_rl1=None, fail_rl1=None, att_scales=None):
    # Input-gradient policy: only the tensors that autograd.grad needs keep
    # requires_grad=True.  The others are pure data.
    for v in data.values():
        v.requires_grad_(variant == "legacy")
    if variant in ("clean", "hybrid"):
        data["t_res"].requires_grad_(True)

    n_res = data["x_res"].shape[0]
    n_left = data["x_left"].shape[0]
    n_upper = data["x_upper"].shape[0]
    n_lower = data["x_lower"].shape[0]

    # Pre-build the merged batches once.  For `fast`, t_all is a leaf so that
    # the u_t VJP can target it directly; the boundary rows get zero gradient.
    if variant == "fast":
        x_all = torch.cat(
            [data["x_res"], data["x_left"], data["x_upper"], data["x_lower"]], dim=0
        ).detach()
        t_all = torch.cat(
            [data["t_res"], data["t_left"], data["t_upper"], data["t_lower"]], dim=0
        ).detach().requires_grad_(True)
    elif variant == "hybrid":
        x_bnd = torch.cat(
            [data["x_left"], data["x_upper"], data["x_lower"]], dim=0
        ).detach()
        t_bnd = torch.cat(
            [data["t_left"], data["t_upper"], data["t_lower"]], dim=0
        ).detach()

    optim = LBFGS(
        model.parameters(), lr=lr, line_search_fn="strong_wolfe",
        max_iter=max_iter, history_size=history_size,
        max_eval=None if max_eval <= 0 else max_eval,
    )

    def fwd(x, t):
        raw = model(x, t)
        return apply_hard_ic(x, t, raw) if hard_ic else raw

    timing = {"fwd": 0.0, "grad": 0.0, "loss": 0.0, "bwd": 0.0}
    history = []
    total_calls = 0
    cum_train_s = 0.0
    cum_wall_s = 0.0
    hit_target = False
    hit_step = None
    hit_cum_s = None
    failed_early = False
    fail_step = None
    fail_cum_s = None
    stopped_early = False
    if eval_k is None:
        eval_k = (meta or {}).get("k", 5)
    if eval_dt is None:
        eval_dt = (meta or {}).get("dt", 1e-4)

    for it in range(iters):
        snap = dict(timing)
        t_step0 = perf_counter()

        def closure():
            closure.calls += 1
            t_closure0 = perf_counter()

            # ---------------- forward ----------------
            t0 = perf_counter()
            if variant == "fast":
                pred_all = fwd(x_all, t_all)
                pred_res = pred_all[:n_res]
                pred_left = pred_all[n_res:n_res + n_left]
                pred_upper = pred_all[n_res + n_left:n_res + n_left + n_upper]
                pred_lower = pred_all[n_res + n_left + n_upper:]
            elif variant == "hybrid":
                pred_res = fwd(data["x_res"], data["t_res"])
                pred_bnd = fwd(x_bnd, t_bnd)
                pred_left = pred_bnd[:n_left]
                pred_upper = pred_bnd[n_left:n_left + n_upper]
                pred_lower = pred_bnd[n_left + n_upper:]
            else:
                pred_res = fwd(data["x_res"], data["t_res"])
                pred_left = fwd(data["x_left"], data["t_left"])
                if variant == "legacy":
                    # Unused, but kept so `legacy` reproduces the official cost.
                    _pred_right = fwd(data["x_right"], data["t_right"])
                pred_upper = fwd(data["x_upper"], data["t_upper"])
                pred_lower = fwd(data["x_lower"], data["t_lower"])
            timing["fwd"] += perf_counter() - t0

            # ---------------- derivatives ----------------
            t0 = perf_counter()
            if variant == "legacy":
                # Unused: reaction has no u_x.  Kept to reproduce the
                # official backward cost.
                _u_x = torch.autograd.grad(
                    pred_res, data["x_res"],
                    grad_outputs=torch.ones_like(pred_res),
                    retain_graph=True, create_graph=True,
                )[0]
                u_t = torch.autograd.grad(
                    pred_res, data["t_res"],
                    grad_outputs=torch.ones_like(pred_res),
                    retain_graph=True, create_graph=True,
                )[0]
            elif variant == "fast":
                u_t_all = torch.autograd.grad(
                    pred_res, t_all,
                    grad_outputs=torch.ones_like(pred_res),
                    retain_graph=True, create_graph=True,
                )[0]
                u_t = u_t_all[:n_res]
            else:
                u_t = torch.autograd.grad(
                    pred_res, data["t_res"],
                    grad_outputs=torch.ones_like(pred_res),
                    retain_graph=True, create_graph=True,
                )[0]
            timing["grad"] += perf_counter() - t0

            # ---------------- loss ----------------
            t0 = perf_counter()
            loss_res = torch.mean((u_t - CURVE * pred_res * (1 - pred_res)) ** 2)
            loss_bc = torch.mean((pred_upper - pred_lower) ** 2)
            x_ic = data["x_left"][:, 0].detach()
            u_ic = torch.exp(-(x_ic - torch.pi) ** 2 / (2 * (torch.pi / 4) ** 2))
            loss_ic = torch.mean((pred_left[:, 0] - u_ic) ** 2)
            loss = loss_res + loss_bc + loss_ic
            timing["loss"] += perf_counter() - t0

            # ---------------- backward ----------------
            t0 = perf_counter()
            optim.zero_grad()
            loss.backward()
            timing["bwd"] += perf_counter() - t0

            closure.losses = (loss_res.item(), loss_bc.item(), loss_ic.item())
            closure.total_s += perf_counter() - t_closure0
            return loss

        closure.calls = 0
        closure.total_s = 0.0
        optim.step(closure)
        s_step = perf_counter() - t_step0
        calls = closure.calls
        total_calls += calls

        res_l, bc_l, ic_l = closure.losses
        hist = {
            "it": it,
            "res": res_l, "bc": bc_l, "ic": ic_l,
            "sum": res_l + bc_l + ic_l,
            "calls": calls,
            "s_step": s_step,
            "s_closure": s_step / max(calls, 1),
            "fwd": (timing["fwd"] - snap["fwd"]) / max(calls, 1),
            "grad": (timing["grad"] - snap["grad"]) / max(calls, 1),
            "loss_t": (timing["loss"] - snap["loss"]) / max(calls, 1),
            "bwd": (timing["bwd"] - snap["bwd"]) / max(calls, 1),
            "closure_total": closure.total_s / max(calls, 1),
        }
        cum_train_s += s_step
        cum_wall_s += s_step
        eval_s = 0.0
        eval_rl1 = None
        eval_rl2 = None
        if eval_every > 0 and (it % eval_every == 0 or it == iters - 1):
            t_eval0 = perf_counter()
            eval_rl1, eval_rl2, _, _ = evaluate(
                model, device, eval_k, eval_dt, eval_grid, hard_ic=hard_ic,
                att_scales=att_scales,
            )
            eval_s = perf_counter() - t_eval0
            cum_wall_s += eval_s
            hist["eval_rl1"] = eval_rl1
            hist["eval_rl2"] = eval_rl2
            hist["eval_s"] = eval_s
            if target_rl1 is not None and not hit_target and eval_rl1 <= target_rl1:
                hit_target = True
                hit_step = it
                hit_cum_s = cum_wall_s
            if fail_rl1 is not None and not failed_early and eval_rl1 > fail_rl1:
                failed_early = True
                fail_step = it
                fail_cum_s = cum_wall_s
        hist["cum_train_s"] = cum_train_s
        hist["cum_wall_s"] = cum_wall_s
        history.append(hist)

        if it % log_every == 0 or it == iters - 1 or eval_rl1 is not None:
            extra = ""
            if eval_rl1 is not None:
                extra = (
                    f" | rL1={eval_rl1:.5f} rL2={eval_rl2:.5f} "
                    f"eval={eval_s:.2f}s wall={cum_wall_s:.1f}s"
                )
            print(
                f"[{it:4d}/{iters}] res={res_l:.3e} bc={bc_l:.3e} ic={ic_l:.3e} "
                f"sum={hist['sum']:.3e} | calls={calls} "
                f"s/step={s_step:.2f} s/clo={hist['s_closure']:.2f} "
                f"fwd={hist['fwd']:.2f} grad={hist['grad']:.2f} "
                f"bwd={hist['bwd']:.2f}{extra}",
                flush=True,
            )

        if hit_target:
            stopped_early = True
            print(
                f"target rL1 <= {target_rl1:g} reached at step {it} "
                f"(rL1={eval_rl1:.5f}, wall={cum_wall_s:.2f}s)",
                flush=True,
            )
            break

        if failed_early:
            stopped_early = True
            print(
                f"FAILED EARLY: rL1 > {fail_rl1:g} at step {it} "
                f"(rL1={eval_rl1:.5f}, wall={cum_wall_s:.2f}s)",
                flush=True,
            )
            break

    total_s = sum(h["s_step"] for h in history)
    total_eval_s = sum(h.get("eval_s", 0.0) for h in history)
    total_wall_s = total_s + total_eval_s
    steps_run = len(history)
    rest = history[1:] if len(history) > 1 else history
    summary = dict(meta or {})
    summary.update({
        "variant": variant,
        "iters": iters,
        "steps_run": steps_run,
        "total_s": total_s,
        "total_eval_s": total_eval_s,
        "total_wall_s": total_wall_s,
        "total_calls": total_calls,
        "mean_s_step": total_s / max(steps_run, 1),
        "mean_s_step_ex_first": sum(h["s_step"] for h in rest) / max(len(rest), 1),
        "mean_calls_step": total_calls / max(steps_run, 1),
        "mean_s_closure": total_s / max(total_calls, 1),
        "mean_fwd_s": timing["fwd"] / max(total_calls, 1),
        "mean_grad_s": timing["grad"] / max(total_calls, 1),
        "mean_loss_s": timing["loss"] / max(total_calls, 1),
        "mean_bwd_s": timing["bwd"] / max(total_calls, 1),
        "first_sum": history[0]["sum"] if history else None,
        "last_sum": history[-1]["sum"] if history else None,
        "first_res": history[0]["res"] if history else None,
        "last_res": history[-1]["res"] if history else None,
        "eval_every": eval_every,
        "eval_grid": eval_grid,
        "target_rl1": target_rl1,
        "fail_rl1": fail_rl1,
        "hit_target": hit_target,
        "hit_step": hit_step,
        "hit_cum_s": hit_cum_s,
        "failed_early": failed_early,
        "fail_step": fail_step,
        "fail_cum_s": fail_cum_s,
        "stopped_early": stopped_early,
    })

    if meta and meta.get("json_out"):
        path = Path(meta["json_out"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "history": history}, f, indent=2)
        print(f"saved -> {path}")

    return history, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["eval", "train"], default="eval")
    p.add_argument("--variant", choices=VARIANTS, default="fast")
    p.add_argument("--model",
                   choices=("pinnsformer", "scaleaware", "scaleaware_t",
                            "pinn", "pinnmamba"),
                   default="pinnsformer")
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--k", type=int, default=5, help="pseudo-sequence length")
    p.add_argument("--dt", type=float, default=1e-4, help="time step between tokens")
    p.add_argument("--d-hidden", type=int, default=512)
    p.add_argument("--d-model", type=int, default=32)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--lr", type=float, default=1.0)
    p.add_argument("--max-iter", type=int, default=20)
    p.add_argument("--history-size", type=int, default=100)
    p.add_argument("--max-eval", type=int, default=-1,
                   help="<=0 means PyTorch default (1.25 * max_iter)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=0,
                   help="0 = leave PyTorch default; >0 = torch.set_num_threads")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--hard-ic", action="store_true",
                   help="impose u(x,0)=u0(x) exactly via u=u0(x)+t*NN(x,t)")
    p.add_argument("--ckpt", type=str, default="checkpoint/1dreaction_pinnsformer.pt")
    p.add_argument("--init-ckpt", type=str, default=None,
                   help="optional checkpoint used to initialize training")
    p.add_argument("--save", type=str, default="1dreaction_fast.pt")
    p.add_argument("--npz", type=str, default="1dreaction_fast_result.npz")
    p.add_argument("--json-out", type=str, default=None)
    p.add_argument("--eval-k", type=int, default=None)
    p.add_argument("--eval-dt", type=float, default=None)
    p.add_argument("--eval-grid", type=int, default=101)
    p.add_argument("--eval-every", type=int, default=0,
                   help="0 = disabled; evaluate rL1 every N outer steps")
    p.add_argument("--target-rl1", type=float, default=None,
                   help="optional early-stop target; requires --eval-every")
    p.add_argument("--fail-rl1", type=float, default=None,
                   help="optional early-failure threshold; stop when rL1 > this")
    p.add_argument("--att-scales", nargs="+", default=None,
                   help="multi-scale tokens as k:dt pairs, e.g. 3:1e-4 3:1e-2")
    args = p.parse_args()

    att_scales = None
    if args.att_scales:
        att_scales = []
        for item in args.att_scales:
            k_s, dt_s = item.split(":")
            att_scales.append((int(k_s), float(dt_s)))

    eval_k = args.eval_k if args.eval_k is not None else args.k
    eval_dt = args.eval_dt if args.eval_dt is not None else args.dt
    eval_every = args.eval_every
    if (args.target_rl1 is not None or args.fail_rl1 is not None) and eval_every <= 0:
        eval_every = max(1, args.log_every)

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = torch.device(args.device)
    model = build_model(
        device, args.d_hidden, args.d_model, args.heads, args.n_layers,
        model_type=args.model,
    )
    params = get_n_params(model)
    print(
        f"device={device} model={args.model} variant={args.variant} params={params:,} "
        f"k={args.k} dt={args.dt:g} d_hidden={args.d_hidden} "
        f"max_iter={args.max_iter} history={args.history_size} "
        f"hard_ic={args.hard_ic}",
        flush=True,
    )

    if args.mode == "train" and args.init_ckpt:
        state = torch.load(args.init_ckpt, map_location=device)
        model.load_state_dict(state)
        print(f"initialized from {args.init_ckpt}", flush=True)

    if args.mode == "train":
        data = (build_att_data(device, att_scales) if att_scales
                else build_data(device, args.k, args.dt))
        meta = {
            "params": params,
            "model": args.model,
            "seed": args.seed,
            "k": args.k,
            "dt": args.dt,
            "d_hidden": args.d_hidden,
            "d_model": args.d_model,
            "heads": args.heads,
            "n_layers": args.n_layers,
            "lr": args.lr,
            "max_iter": args.max_iter,
            "history_size": args.history_size,
            "max_eval": args.max_eval,
            "hard_ic": args.hard_ic,
            "device": str(device),
            "json_out": args.json_out,
            "att_scales": att_scales,
            "eval_every": eval_every,
            "eval_grid": args.eval_grid,
            "target_rl1": args.target_rl1,
        }
        t0 = time.time()
        history, summary = train(
            model, data, device, args.iters, args.variant,
            lr=args.lr, log_every=args.log_every,
            max_iter=args.max_iter, history_size=args.history_size,
            max_eval=args.max_eval, hard_ic=args.hard_ic, meta=meta,
            eval_every=eval_every, eval_k=eval_k, eval_dt=eval_dt,
            eval_grid=args.eval_grid, target_rl1=args.target_rl1,
            fail_rl1=args.fail_rl1, att_scales=att_scales,
        )
        print(f"training done in {(time.time() - t0) / 60:.1f} min", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.save)
        print(f"saved -> {args.save}")
    else:
        state = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(state)
        print(f"loaded {args.ckpt}")

    rl1, rl2, pred, u = evaluate(
        model, device, eval_k, eval_dt, args.eval_grid, hard_ic=args.hard_ic,
        att_scales=att_scales,
    )
    print(json.dumps({"relative_L1": rl1, "relative_L2": rl2}, indent=2))

    if args.mode == "train":
        summary["relative_L1"] = rl1
        summary["relative_L2"] = rl2
        if args.json_out:
            path = Path(args.json_out)
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"summary": summary, "history": history}, f, indent=2)
            print(f"updated -> {path}")

    Path(args.npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.npz, pred=pred, exact=u)
    print(f"saved -> {args.npz}")


if __name__ == "__main__":
    main()
