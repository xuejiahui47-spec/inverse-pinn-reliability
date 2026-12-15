"""Fisher/CRB analysis for the two-parameter damped convection benchmark."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

BETA = 5.0
GAMMA = 0.5


def design(seed, n=30):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi, n)
    t = rng.uniform(0.15, 1.0, n)
    return x, t


def sensitivities(x, t, beta=BETA, gamma=GAMMA):
    u = np.exp(-gamma * t) * np.sin(x - beta * t)
    ub = -t * np.exp(-gamma * t) * np.cos(x - beta * t)
    ug = -t * u
    return u, ub, ug


def fisher(x, t, noise=0.01):
    u, ub, ug = sensitivities(x, t)
    var = (noise * np.maximum(np.abs(u), 1e-3)) ** 2
    J = np.column_stack([ub, ug])
    F = J.T @ (J / var[:, None])
    return F, u, ub, ug


def main():
    rows = []
    for seed in range(5):
        x, t = design(seed)
        F, u, ub, ug = fisher(x, t)
        cov = np.linalg.inv(F)
        se_b = np.sqrt(cov[0, 0]) / BETA
        se_g = np.sqrt(cov[1, 1]) / GAMMA
        corr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
        cond = np.linalg.cond(F)
        # Observed neural error if a corresponding run exists.
        p = RUNS / f"damped_convection_k5_s{seed}_p500.json"
        err_b = err_g = None
        if p.exists():
            s = json.loads(p.read_text())["summary"]
            err_b = s["relative_beta_error"]
            err_g = s["relative_gamma_error"]
        rows.append([seed, se_b, se_g, corr, cond, err_b, err_g])
        print(seed, "se_beta", se_b, "se_gamma", se_g, "corr", corr,
              "cond", cond, "err_b", err_b, "err_g", err_g)

    with (OUT / "damped_convection_fisher.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "crb_rel_beta", "crb_rel_gamma", "corr", "cond",
                    "neural_beta_error", "neural_gamma_error"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
