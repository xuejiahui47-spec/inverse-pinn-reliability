"""D-optimal sensor augmentation for the damped-convection benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)
TRUE_BETA = 5.0
TRUE_GAMMA = 0.7
TWO_PI = 2 * np.pi


def jac(x, t, beta=TRUE_BETA, gamma=TRUE_GAMMA):
    u = np.exp(-gamma * t) * np.sin(x - beta * t)
    jb = -t * np.exp(-gamma * t) * np.cos(x - beta * t)
    jg = -t * u
    return np.stack([jb, jg], axis=1), u


def fisher(x, t, beta=TRUE_BETA, gamma=TRUE_GAMMA, noise=0.01):
    j, u = jac(x, t, beta, gamma)
    var = (noise * np.maximum(np.abs(u), 1e-3)) ** 2
    return j.T @ (j / var[:, None])


def logdet(F, ridge=1e-9):
    return float(np.log(np.linalg.det(F + ridge * np.eye(2))))


def d_optimal_select(base_x, base_t, cand_x, cand_t, m=5):
    F = fisher(base_x, base_t)
    chosen = []
    for _ in range(m):
        best = None
        best_score = -np.inf
        for i in range(len(cand_x)):
            if i in chosen:
                continue
            j, _ = jac(cand_x[i:i + 1], cand_t[i:i + 1])
            var = (0.01 * max(abs(np.exp(-TRUE_GAMMA * cand_t[i])
                                  * np.sin(cand_x[i] - TRUE_BETA * cand_t[i])), 1e-3)) ** 2
            Fi = F + j.T @ j / var
            score = logdet(Fi)
            if score > best_score:
                best_score = score
                best = i
        chosen.append(best)
        j, _ = jac(cand_x[best:best + 1], cand_t[best:best + 1])
        var = (0.01 * max(abs(np.exp(-TRUE_GAMMA * cand_t[best])
                              * np.sin(cand_x[best] - TRUE_BETA * cand_t[best])), 1e-3)) ** 2
        F = F + j.T @ j / var
    return np.array(chosen), F


def main():
    rng = np.random.default_rng(0)
    # base 20 observations from data seed 0
    bx = rng.uniform(0, TWO_PI, 20)
    bt = rng.uniform(0.15, 1.0, 20)
    cand_x = rng.uniform(0, TWO_PI, 500)
    cand_t = rng.uniform(0.15, 1.0, 500)
    chosen, F_sel = d_optimal_select(bx, bt, cand_x, cand_t, m=5)
    F_base = fisher(bx, bt)

    # random baselines: choose five from the same pool
    rng2 = np.random.default_rng(42)
    rand_logdet = []
    rand_lmin = []
    for _ in range(500):
        idx = rng2.choice(len(cand_x), 5, replace=False)
        F = F_base + fisher(cand_x[idx], cand_t[idx])
        rand_logdet.append(logdet(F))
        rand_lmin.append(float(np.linalg.eigvalsh(F)[0]))

    ev = np.linalg.eigvalsh(F_sel)
    ev_base = np.linalg.eigvalsh(F_base)
    result = {
        "base_logdet": logdet(F_base),
        "selected_logdet": logdet(F_sel),
        "random_logdet_median": float(np.median(rand_logdet)),
        "random_logdet_95": float(np.quantile(rand_logdet, 0.95)),
        "base_lambda_min": float(ev_base[0]),
        "base_cond": float(ev_base[-1] / ev_base[0]),
        "selected_lambda_min": float(ev[0]),
        "random_lambda_min_median": float(np.median(rand_lmin)),
        "selected_cond": float(ev[-1] / ev[0]),
        "selected_indices": chosen.tolist(),
        "selected_points": [[float(cand_x[i]), float(cand_t[i])] for i in chosen],
    }
    (OUT / "damped_optimal_design.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
