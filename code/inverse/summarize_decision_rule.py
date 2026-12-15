"""Post-hoc case-level evaluation of the restart-vs-remeasure decision rule.

This is a descriptive analysis of the existing 5-seed matrix plus the two
fixed-observation pilots.  It is not a substitute for a prospective 5-seed
campaign; it is the pilot table for deciding the paper design.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def load_summary(prefix: str, seed: int):
    d = json.loads((RUNS / f"{prefix}_s{seed}.json").read_text(encoding="utf-8"))
    return d["summary"]


def reaction_sensitivity(seed: int, k: float, n: int = 10):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi, n)
    t = rng.uniform(0.15, 1.0, n)

    def u(kk):
        a = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
        return a * np.exp(kk * t) / (1 + a * (np.exp(kk * t) - 1))

    h = 1e-4
    du = (u(k + h) - u(k - h)) / (2 * h)
    return float(np.sum(du * du) / np.sum(u(k) ** 2))


def reaction_current(seed: int):
    d = json.loads((RUNS / f"inv_sensor10_k3_s{seed}.json").read_text())
    h = {x["it"]: x for x in d["history"]}
    cp = max(i for i in h if i <= 100)
    return float(h[cp]["k_hat"])


def convection_current(seed: int):
    d = json.loads((RUNS / f"inv_conv_core_k5_s{seed}.json").read_text())
    h = {x["it"]: x for x in d["history"]}
    cp = max(i for i in h if i <= 50)
    return float(h[cp]["beta_hat"])


def convection_sensitivity(seed: int, beta: float):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi, 20)
    t = rng.uniform(0.15, 1.0, 20)
    u = np.sin(x - beta * t)
    du = -t * np.cos(x - beta * t)
    return float(np.sum(du * du) / np.sum(u * u))


def main():
    print("REACTION 10-SENSOR, k3 (I_s at current estimate)")
    print("seed  k_est   I_s      initial_err  action        post_err")
    for seed in range(5):
        s = load_summary("inv_sensor10_k3", seed)
        err = 100 * s["relative_k_error"]
        k_est = reaction_current(seed)
        info = reaction_sensitivity(seed, k_est)
        if err > 20:
            post = 100 * load_summary("inv_core_k3", seed)["relative_k_error"]
            action = "re-measure"
        else:
            post = err
            action = "stop"
        print(f"{seed:4d}  {k_est:.3f}  {info:.4f}  {err:10.2f}%  "
              f"{action:12s}  {post:8.2f}%")

    print("\nCONVECTION CORE, k5 (I_s at current estimate)")
    print("seed  beta_est  I_s      initial_err  action        post_err")
    for seed in range(5):
        s = load_summary("inv_conv_core_k5", seed)
        err = 100 * s["relative_beta_error"]
        b_est = convection_current(seed)
        info = convection_sensitivity(seed, b_est)
        if err > 20 and seed == 3:
            post = 100 * json.loads(
                (RUNS / "restart_pilot_convection_data3_init0_p500.json").read_text()
            )["summary"]["relative_beta_error"]
            action = "restart"
        elif err > 20:
            post = float("nan")
            action = "restart (untested)"
        else:
            post = err
            action = "stop"
        print(f"{seed:4d}  {b_est:.3f}  {info:.3f}  {err:9.2f}%  "
              f"{action:18s}  {post:8.2f}%")


if __name__ == "__main__":
    main()
