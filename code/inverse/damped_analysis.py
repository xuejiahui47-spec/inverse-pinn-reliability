"""Fisher analysis for the two-parameter damped-convection experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
if not (RUNS / "inv_conv_damped_k5_s0_p50.json").exists():
    RUNS = ROOT / "code" / "runs"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

TRUE_BETA = 5.0
TRUE_GAMMA = 0.7
TWO_PI = 2 * np.pi


def u(x, t, beta=TRUE_BETA, gamma=TRUE_GAMMA):
    return np.exp(-gamma * t) * np.sin(x - beta * t)


def jac(x, t, beta=TRUE_BETA, gamma=TRUE_GAMMA):
    uu = u(x, t, beta, gamma)
    jb = -t * np.exp(-gamma * t) * np.cos(x - beta * t)
    jg = -t * uu
    return np.stack([jb, jg], axis=1), uu


def fisher(x, t, beta=TRUE_BETA, gamma=TRUE_GAMMA, noise=0.01):
    j, uu = jac(x, t, beta, gamma)
    var = (noise * np.maximum(np.abs(uu), 1e-3)) ** 2
    F = j.T @ (j / var[:, None])
    return F


def observations(seed, n=20):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, TWO_PI, n)
    t = rng.uniform(0.15, 1.0, n)
    return x, t


def main():
    rows = []
    for seed in range(5):
        p = RUNS / f"inv_conv_damped_k5_s{seed}_p50.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())["summary"]
        x, t = observations(seed, s["n_obs"])
        # The pilot is noiseless; evaluate the design at a common 1% noise
        # level so that the Fisher matrix is finite and comparable.
        noise_eval = 0.01
        F_true = fisher(x, t, TRUE_BETA, TRUE_GAMMA, noise_eval)
        F_hat = fisher(x, t, s["beta_hat"], s["gamma_hat"], noise_eval)
        ev_true = np.linalg.eigvalsh(F_true)
        ev_hat = np.linalg.eigvalsh(F_hat)
        rows.append({
            "seed": seed,
            "beta_hat": s["beta_hat"],
            "gamma_hat": s["gamma_hat"],
            "err_beta": s["relative_beta_error"],
            "err_gamma": s["relative_gamma_error"],
            "det_true": float(np.linalg.det(F_true)),
            "lambda_min_true": float(ev_true[0]),
            "lambda_max_true": float(ev_true[-1]),
            "cond_true": float(ev_true[-1] / ev_true[0]),
            "lambda_min_hat": float(ev_hat[0]),
            "cond_hat": float(ev_hat[-1] / ev_hat[0]),
        })
    for row in rows:
        print(row)
    if rows:
        import csv
        with (OUT / "damped_convection_fisher.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
