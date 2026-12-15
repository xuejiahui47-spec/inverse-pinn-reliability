"""Normalized observation sensitivity for the reaction inverse problem."""
from __future__ import annotations

import numpy as np


def u0(x):
    return np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))


def exact(x, t, k):
    a = u0(x)
    return a * np.exp(k * t) / (1.0 + a * (np.exp(k * t) - 1.0))


def obs(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2.0 * np.pi, n)
    t = rng.uniform(0.15, 1.0, n)
    return x, t


def info(seed, n=10, h=1e-4):
    x, t = obs(seed, n)
    u = exact(x, t, 5.0)
    du = (exact(x, t, 5.0 + h) - exact(x, t, 5.0 - h)) / (2 * h)
    return float(np.sum(du * du) / np.sum(u * u)), x, t


for n in (10, 20):
    print(f"n={n}")
    for s in range(5):
        val, x, t = info(s, n)
        print(f"seed {s}: I_s={val:.4f}  x={np.round(x,2).tolist()} t={np.round(t,2).tolist()}")
