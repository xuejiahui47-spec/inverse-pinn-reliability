"""Summarize the final 500-step five-initialization checks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def load(path):
    s = json.loads(path.read_text(encoding="utf-8"))["summary"]
    key = "k_hat" if "k_hat" in s else "beta_hat"
    ek = "relative_k_error" if "relative_k_error" in s else "relative_beta_error"
    return float(s[key]), 100 * float(s[ek])


def main():
    print("REACTION, data seed 1, 10 obs, k=3, 500 steps")
    vals = []
    paths = {
        0: RUNS / "restart_final_reaction10_data1_init0_p500.json",
        1: RUNS / "inv_sensor10_k3_s1.json",
        2: RUNS / "restart_final_reaction10_data1_init2_p500.json",
        3: RUNS / "restart_final_reaction10_data1_init3_p500.json",
        4: RUNS / "restart_final_reaction10_data1_init4_p500.json",
    }
    for s, p in paths.items():
        v, e = load(p)
        vals.append(v)
        print(f"init {s}: k_hat={v:.4f}, error={e:.3f}%")
    m = float(np.median(vals))
    print(f"median k_hat={m:.4f}, error={100*abs(m-5)/5:.3f}%")

    print("\nCONVECTION, data seed 3, 20 obs, k=5, 500 steps")
    vals = []
    paths = {
        0: RUNS / "restart_pilot_convection_data3_init0_p500.json",
        1: RUNS / "restart_final_convection_data3_init1_p500.json",
        2: RUNS / "restart_final_convection_data3_init2_p500.json",
        3: RUNS / "inv_conv_core_k5_s3.json",
        4: RUNS / "restart_final_convection_data3_init4_p500.json",
    }
    for s, p in paths.items():
        v, e = load(p)
        vals.append(v)
        print(f"init {s}: beta_hat={v:.4f}, error={e:.3f}%")
    m = float(np.median(vals))
    print(f"median beta_hat={m:.4f}, error={100*abs(m-5)/5:.3f}%")


if __name__ == "__main__":
    main()
