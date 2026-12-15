"""Prospective 2-start decision table for all five data seeds."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def hist_at(path: Path, step: int, key: str):
    d = json.loads(path.read_text(encoding="utf-8"))
    h = {x["it"]: x for x in d["history"]}
    cp = max(i for i in h if i <= step)
    return float(h[cp][key])


def summary(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["summary"]


def reaction_is(seed: int, k: float, n: int = 10):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi, n)
    t = rng.uniform(0.15, 1.0, n)

    def u(kk):
        a = np.exp(-(x - np.pi) ** 2 / (2 * (np.pi / 4) ** 2))
        return a * np.exp(kk * t) / (1 + a * (np.exp(kk * t) - 1))

    h = 1e-4
    du = (u(k + h) - u(k - h)) / (2 * h)
    return float(np.sum(du * du) / np.sum(u(k) ** 2))


def conv_is(seed: int, beta: float):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 2 * np.pi, 20)
    t = rng.uniform(0.15, 1.0, 20)
    u = np.sin(x - beta * t)
    du = -t * np.cos(x - beta * t)
    return float(np.sum(du * du) / np.sum(u * u))


def rel_disagreement(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def main():
    print("REACTION 10s, k3: prospective two-start")
    print("seed  init1    init2    rel_diff  action        post_err")
    for s in range(5):
        p1 = RUNS / f"inv_sensor10_k3_s{s}.json"
        v1 = hist_at(p1, 50, "k_hat")
        if s == 1:
            p2 = RUNS / "restart_pilot_reaction10_k3_data1_init0_p100.json"
            v2 = hist_at(p2, 50, "k_hat")
        else:
            p2 = RUNS / f"restart_matrix_reaction10_data{s}_init1_p50.json"
            v2 = summary(p2)["k_hat"]
        info = reaction_is(s, v1)
        err1 = abs(v1 - 5) / 5 * 100
        final_err = 100 * summary(p1)["relative_k_error"]
        if err1 > 20:
            post = 100 * summary(RUNS / f"inv_core_k3_s{s}.json")["relative_k_error"]
            action = "re-measure"
        else:
            post = final_err
            action = "stop"
        print(f"{s:4d}  {v1:.4f}  {v2:.4f}  {rel_disagreement(v1,v2):.3f}     "
              f"{action:12s}  {post:8.2f}%  Is={info:.4f}")

    print("\nCONVECTION, k5: prospective two-start")
    print("seed  init1    init2    rel_diff  action        post_err")
    for s in range(5):
        p1 = RUNS / f"inv_conv_core_k5_s{s}.json"
        v1 = hist_at(p1, 50, "beta_hat")
        if s == 3:
            p2 = RUNS / "restart_pilot_convection_data3_init0_p50.json"
            v2 = summary(p2)["beta_hat"]
        else:
            p2 = RUNS / f"restart_matrix_convection_data{s}_init1_p50.json"
            v2 = summary(p2)["beta_hat"]
        info = conv_is(s, v1)
        err1 = abs(v1 - 5) / 5 * 100
        final_err = 100 * summary(p1)["relative_beta_error"]
        if err1 > 20:
            post = 100 * summary(RUNS / "restart_pilot_convection_data3_init0_p500.json")["relative_beta_error"]
            action = "restart"
        else:
            post = final_err
            action = "stop"
        print(f"{s:4d}  {v1:.4f}  {v2:.4f}  {rel_disagreement(v1,v2):.3f}     "
              f"{action:12s}  {post:8.2f}%  Is={info:.3f}")


if __name__ == "__main__":
    main()
