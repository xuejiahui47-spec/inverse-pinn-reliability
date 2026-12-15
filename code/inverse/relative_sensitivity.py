"""Relative observation sensitivity I_s / I_s_ref.

The reference is the median I_s of random observation sets with the same
number of points, evaluated at the same current parameter estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def u0(x):
    return np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))


def reaction_u(x, t, k):
    a = u0(x)
    return a * np.exp(k * t) / (1 + a * (np.exp(k * t) - 1))


def reaction_is(x, t, k):
    h = 1e-4
    du = (reaction_u(x, t, k + h) - reaction_u(x, t, k - h)) / (2 * h)
    return float(np.sum(du * du) / np.sum(reaction_u(x, t, k) ** 2))


def current_k(seed):
    d = json.loads((RUNS / f"inv_sensor10_k3_s{seed}.json").read_text())
    h = {z["it"]: z for z in d["history"]}
    cp = max(i for i in h if i <= 100)
    return float(h[cp]["k_hat"])


def current_beta(seed):
    d = json.loads((RUNS / f"inv_conv_core_k5_s{seed}.json").read_text())
    h = {z["it"]: z for z in d["history"]}
    cp = max(i for i in h if i <= 50)
    return float(h[cp]["beta_hat"])


def conv_is(x, t, beta):
    u = np.sin(x - beta * t)
    du = -t * np.cos(x - beta * t)
    return float(np.sum(du * du) / np.sum(u * u))


def heat_is(x, y, t, nu):
    u = np.exp(-2 * nu * t) * np.sin(x) * np.sin(y)
    du = -2 * t * u
    return float(np.sum(du * du) / np.sum(u * u))


def reaction_ref(k, n=10, nset=2000, seed=12345):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nset):
        x = rng.uniform(0, 2 * np.pi, n)
        t = rng.uniform(.15, 1, n)
        vals.append(reaction_is(x, t, k))
    return float(np.median(vals))


def conv_ref(beta, n=20, nset=2000, seed=12345):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nset):
        x = rng.uniform(0, 2 * np.pi, n)
        t = rng.uniform(.15, 1, n)
        vals.append(conv_is(x, t, beta))
    return float(np.median(vals))


def heat_ref(nu, n=20, nset=2000, seed=12345):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nset):
        x = rng.uniform(0, 2 * np.pi, n)
        y = rng.uniform(0, 2 * np.pi, n)
        t = rng.uniform(.15, 1, n)
        vals.append(heat_is(x, y, t, nu))
    return float(np.median(vals))


def main():
    print("REACTION 10 sensors")
    print("seed  k_est  I_s       I_ref     ratio")
    for s in range(5):
        k = current_k(s)
        d = json.loads((RUNS / f"inv_sensor10_k3_s{s}.json").read_text())
        # recover the observation draw from the same seed
        rng = np.random.default_rng(s)
        x = rng.uniform(0, 2 * np.pi, 10)
        t = rng.uniform(.15, 1, 10)
        isv = reaction_is(x, t, k)
        ref = reaction_ref(k)
        print(f"{s:4d}  {k:.3f}  {isv:.5f}  {ref:.5f}  {isv/ref:.3f}")

    print("\nCONVECTION 20 sensors")
    print("seed  beta_est  I_s      I_ref     ratio")
    for s in range(5):
        b = current_beta(s)
        rng = np.random.default_rng(s)
        x = rng.uniform(0, 2 * np.pi, 20)
        t = rng.uniform(.15, 1, 20)
        isv = conv_is(x, t, b)
        ref = conv_ref(b)
        print(f"{s:4d}  {b:.3f}  {isv:.4f}  {ref:.4f}  {isv/ref:.3f}")

    print("\n2D HEAT 20 sensors (three initializations, same data seed)")
    for s in range(3):
        p = RUNS / f"pilot_2d_heat_n20_s{s}_p500.json"
        d = json.loads(p.read_text())["summary"]
        nu = d["nu_hat"]
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 2 * np.pi, 20)
        y = rng.uniform(0, 2 * np.pi, 20)
        t = rng.uniform(.15, 1, 20)
        isv = heat_is(x, y, t, nu)
        ref = heat_ref(nu)
        print(f"init {s}: nu={nu:.5f} I_s={isv:.4f} I_ref={ref:.4f} ratio={isv/ref:.3f}")


if __name__ == "__main__":
    main()
