"""Pilot: augment the failing 10-sensor reaction set with selected sensors.

This is a diagnostic/oracle pilot.  Extra points are selected from a candidate
pool using the true-parameter sensitivity; a practical version would use a
prior or the current estimate.  The purpose is to test whether the failure is
data-limited at all.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from run_1d_reaction_fast import build_data, build_model
from run_1d_reaction_inverse import TRUE_K, exact_np, train
from util import make_time_sequence

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def base_points(seed: int, n: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2.0 * np.pi, n)
    t = rng.uniform(0.15, 1.0, n)
    return x, t


def sensitivity(x, t, k=TRUE_K, h=1e-4):
    du = (exact_np(x, t, k + h) - exact_np(x, t, k - h)) / (2 * h)
    return np.abs(du)


def select_extra(base_x, base_t, n_extra: int, pool_seed: int,
                 n_pool: int = 500, k_select: float = TRUE_K):
    rng = np.random.default_rng(pool_seed)
    cand_x = rng.uniform(0.0, 2.0 * np.pi, n_pool)
    cand_t = rng.uniform(0.15, 1.0, n_pool)
    score = sensitivity(cand_x, cand_t, k_select)
    # Greedy score with a simple normalized non-clustering rule.
    chosen = []
    used = list(zip(base_x / (2 * np.pi), base_t))
    for idx in np.argsort(-score):
        p = (float(cand_x[idx] / (2 * np.pi)), float(cand_t[idx]))
        if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 0.08 ** 2 for q in used):
            continue
        chosen.append(idx)
        used.append(p)
        if len(chosen) >= n_extra:
            break
    return cand_x[chosen], cand_t[chosen], score[chosen], cand_x, cand_t


def select_random(base_x, base_t, n_extra: int, pool_seed: int, n_pool: int = 500):
    rng = np.random.default_rng(pool_seed)
    cand_x = rng.uniform(0.0, 2.0 * np.pi, n_pool)
    cand_t = rng.uniform(0.15, 1.0, n_pool)
    score = sensitivity(cand_x, cand_t)
    chosen = []
    used = list(zip(base_x / (2 * np.pi), base_t))
    for idx in rng.permutation(n_pool):
        p = (float(cand_x[idx] / (2 * np.pi)), float(cand_t[idx]))
        if any((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < 0.08 ** 2 for q in used):
            continue
        chosen.append(idx)
        used.append(p)
        if len(chosen) >= n_extra:
            break
    return cand_x[chosen], cand_t[chosen], score[chosen], cand_x, cand_t


def build_augmented(x, t, k, dt, device, noise=0.0, noise_seed=0):
    u = exact_np(x, t)
    if noise > 0:
        rng = np.random.default_rng(noise_seed)
        scale = np.maximum(np.abs(u), 1e-3)
        u = u + noise * scale * rng.standard_normal(len(u))
    seq = make_time_sequence(np.stack((x, t), axis=-1), num_step=k, step=dt)
    x_obs = torch.tensor(seq[:, :, 0:1], dtype=torch.float32, device=device)
    t_obs = torch.tensor(seq[:, :, 1:2], dtype=torch.float32, device=device)
    u_obs = torch.tensor(u, dtype=torch.float32, device=device)
    return x_obs, t_obs, u_obs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-seed", type=int, default=1)
    p.add_argument("--n-base", type=int, default=10)
    p.add_argument("--n-extra", type=int, default=5)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--init-seed", type=int, default=0)
    p.add_argument("--selection", choices=("sensitivity", "random"),
                   default="sensitivity")
    p.add_argument("--sensitivity-k", type=float, default=None,
                   help="parameter used for sensor scoring; defaults to true k")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    torch.manual_seed(args.init_seed)
    np.random.seed(args.init_seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.init_seed)

    bx, bt = base_points(args.base_seed, args.n_base)
    k_select = args.sensitivity_k if args.sensitivity_k is not None else TRUE_K
    if args.selection == "sensitivity":
        ex, et, es, _, _ = select_extra(
            bx, bt, args.n_extra, 10000 + args.base_seed, k_select=k_select,
        )
    else:
        ex, et, es, _, _ = select_random(
            bx, bt, args.n_extra, 10000 + args.base_seed,
        )
    x = np.concatenate([bx, ex])
    t = np.concatenate([bt, et])
    x_obs, t_obs, u_obs = build_augmented(
        x, t, args.k, args.dt, args.device, args.noise, args.base_seed,
    )

    model = build_model(
        args.device, d_hidden=512, d_model=32, heads=2, n_layers=1,
        model_type="pinnsformer",
    )
    data = build_data(args.device, k=args.k, dt=args.dt)
    train_args = argparse.Namespace(
        model="pinnsformer", seed=args.init_seed, data_seed=args.base_seed,
        k=args.k, dt=args.dt, iters=args.iters, n_obs=len(x),
        noise=args.noise, data_weight=10.0, k_init=1.0, eval_grid=101,
        lr=1.0, max_iter=20, history_size=100, log_every=10,
    )
    summary, history = train(model, data, x_obs, t_obs, u_obs, args.device,
                             train_args)
    summary.update({
        "augmentation": f"{args.selection}_k{k_select:g}",
        "sensitivity_k": k_select,
        "base_seed": args.base_seed,
        "n_base": args.n_base,
        "n_extra": args.n_extra,
        "extra_sensitivity": [float(v) for v in es],
    })
    out = Path(args.json_out) if args.json_out else (
        RUNS / f"restart_augment_reaction_base{args.base_seed}_extra{args.n_extra}_k{args.k}_init{args.init_seed}_p{args.iters}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "history": history}, indent=2),
                   encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
