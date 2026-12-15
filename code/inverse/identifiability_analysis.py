"""Local identifiability analysis for inverse PINN observations.

Computes:
- current-estimate relative observation sensitivity r;
- true-parameter relative sensitivity r_true;
- idealized Cramer-Rao relative standard error at the true parameter;
and writes a CSV used by the identifiability manuscript.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)


def u0(x):
    return np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))


def ru(x, t, k):
    a = u0(x)
    e = np.exp(k * t)
    return a * e / (1 + a * (e - 1))


def rdu(x, t, k):
    h = 1e-5
    return (ru(x, t, k + h) - ru(x, t, k - h)) / (2 * h)


def cu(x, t, b):
    return np.sin(x - b * t)


def cdu(x, t, b):
    return -t * np.cos(x - b * t)


def hu(x, y, t, nu):
    return np.exp(-2 * nu * t) * np.sin(x) * np.sin(y)


def hdu(x, y, t, nu):
    return -2 * t * hu(x, y, t, nu)


def isval(u, du):
    return float(np.sum(du**2) / np.sum(u**2))


def crb_rel(u, du, theta, noise):
    var = (noise * np.maximum(np.abs(u), 1e-3)) ** 2
    F = float(np.sum(du**2 / var))
    return float(np.sqrt(1 / F) / theta)


def reference(fn, theta, n, nset=2000, seed=12345):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nset):
        x = rng.uniform(0, 2 * np.pi, n)
        t = rng.uniform(0.15, 1.0, n)
        vals.append(fn(x, t, theta))
    return float(np.median(vals))


def reaction_is(x, t, k):
    return isval(ru(x, t, k), rdu(x, t, k))


def convection_is(x, t, b):
    return isval(cu(x, t, b), cdu(x, t, b))


def heat_is(x, y, t, nu):
    return isval(hu(x, y, t, nu), hdu(x, y, t, nu))


def reaction_current(seed):
    d = json.loads((RUNS / f"inv_sensor10_k3_s{seed}.json").read_text())
    h = {z["it"]: z for z in d["history"]}
    cp = max(i for i in h if i <= 100)
    return float(h[cp]["k_hat"])


def convection_current(seed):
    d = json.loads((RUNS / f"inv_conv_core_k5_s{seed}.json").read_text())
    h = {z["it"]: z for z in d["history"]}
    cp = max(i for i in h if i <= 50)
    return float(h[cp]["beta_hat"])


def reaction_final(seed):
    d = json.loads((RUNS / f"inv_sensor10_k3_s{seed}.json").read_text())["summary"]
    return float(d["k_hat"]), float(d["relative_k_error"])


def convection_final(seed):
    d = json.loads((RUNS / f"inv_conv_core_k5_s{seed}.json").read_text())["summary"]
    return float(d["beta_hat"]), float(d["relative_beta_error"])


def heat_current(seed):
    d = json.loads((RUNS / f"pilot_2d_heat_n20_s{seed}_p500.json").read_text())
    return float(d["summary"]["nu_hat"])


def main():
    rows = []

    # Reaction, 10 observations, k=3.
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 2 * np.pi, 10)
        t = rng.uniform(0.15, 1.0, 10)
        khat = reaction_current(seed)
        kfinal, err = reaction_final(seed)
        r_cur = reaction_is(x, t, khat) / reference(reaction_is, khat, 10)
        r_true = reaction_is(x, t, 5.0) / reference(reaction_is, 5.0, 10)
        crb = crb_rel(ru(x, t, 5.0), rdu(x, t, 5.0), 5.0, 0.01)
        rows.append(["Reaction-10", seed, kfinal, r_cur, r_true, crb, err, err > 0.20])

    # Convection, 20 observations, k=5.
    for seed in range(5):
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 2 * np.pi, 20)
        t = rng.uniform(0.15, 1.0, 20)
        bhat = convection_current(seed)
        bfinal, err = convection_final(seed)
        r_cur = convection_is(x, t, bhat) / reference(convection_is, bhat, 20)
        r_true = convection_is(x, t, 5.0) / reference(convection_is, 5.0, 20)
        crb = crb_rel(cu(x, t, 5.0), cdu(x, t, 5.0), 5.0, 0.01)
        rows.append(["Convection-20", seed, bfinal, r_cur, r_true, crb, err, err > 0.20])

    # 2D heat, 20 observations, same data seed 0, three initializations.
    for seed in range(3):
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 2 * np.pi, 20)
        y = rng.uniform(0, 2 * np.pi, 20)
        t = rng.uniform(0.15, 1.0, 20)
        nuhat = heat_current(seed)
        # reference for 2D heat
        rngr = np.random.default_rng(12345)
        vals = []
        for _ in range(500):
            xx = rngr.uniform(0, 2 * np.pi, 20)
            yy = rngr.uniform(0, 2 * np.pi, 20)
            tt = rngr.uniform(0.15, 1.0, 20)
            vals.append(heat_is(xx, yy, tt, nuhat))
        r_cur = heat_is(x, y, t, nuhat) / float(np.median(vals))
        rngr = np.random.default_rng(12345)
        vals = []
        for _ in range(500):
            xx = rngr.uniform(0, 2 * np.pi, 20)
            yy = rngr.uniform(0, 2 * np.pi, 20)
            tt = rngr.uniform(0.15, 1.0, 20)
            vals.append(heat_is(xx, yy, tt, 0.1))
        r_true = heat_is(x, y, t, 0.1) / float(np.median(vals))
        err = abs(nuhat - 0.1) / 0.1
        crb = crb_rel(hu(x, y, t, 0.1), hdu(x, y, t, 0.1), 0.1, 0.01)
        rows.append(["Heat2D-20", seed, nuhat, r_cur, r_true, crb, err, err > 0.20])

    with open(OUT / "identifiability_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["setting", "seed", "estimate", "r_current", "r_true", "crb_true_1pct", "error", "failure"])
        for row in rows:
            w.writerow(row)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
