"""Compare the two 2D heat initializations and compute I_s."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def summary(seed):
    p = RUNS / f"pilot_2d_heat_n20_s{seed}_p500.json"
    return json.loads(p.read_text(encoding="utf-8"))["summary"]


def main():
    s0 = summary(0)
    print("seed 0:", s0["nu_hat"], 100 * s0["relative_nu_error"], s0["relative_L1"])
    p1 = RUNS / "pilot_2d_heat_n20_s1_p500.json"
    if p1.exists():
        s1 = summary(1)
        print("seed 1:", s1["nu_hat"], 100 * s1["relative_nu_error"], s1["relative_L1"])
        print("disagreement:", abs(s0["nu_hat"] - s1["nu_hat"]) /
              max(abs(s0["nu_hat"]), abs(s1["nu_hat"])))

    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 2 * np.pi, 20)
    y = rng.uniform(0.0, 2 * np.pi, 20)
    t = rng.uniform(0.15, 1.0, 20)
    # u = exp(-2 nu t) sin x sin y; du/dnu = -2t u
    u = np.exp(-0.2 * t) * np.sin(x) * np.sin(y)
    du = -2.0 * t * u
    print("I_s(true nu):", float(np.sum(du * du) / np.sum(u * u)))
    for nu in (0.027632, 0.1):
        uu = np.exp(-2.0 * nu * t) * np.sin(x) * np.sin(y)
        dd = -2.0 * t * uu
        print(f"I_s(nu={nu:g}):", float(np.sum(dd * dd) / np.sum(uu * uu)))


if __name__ == "__main__":
    main()
