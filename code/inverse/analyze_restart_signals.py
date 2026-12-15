"""Inspect existing inverse training histories for early failure signals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")
GROUPS = {
    "reaction core k5": "inv_core_k5",
    "reaction core k3": "inv_core_k3",
    "reaction 10-sensor k5": "inv_sensor10_k5",
    "reaction 10-sensor k3": "inv_sensor10_k3",
    "convection core k5": "inv_conv_core_k5",
    "convection core k3": "inv_conv_core_k3",
    "convection 1% k5": "inv_conv_noise1_k5",
}
CHECKPOINTS = [25, 50, 100, 150, 200, 250, 300, 400, 500]


def load_group(prefix: str):
    out = []
    for p in sorted(RUNS.glob(f"{prefix}_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["summary"]
        hist = {h["it"]: h for h in d["history"]}
        key = "k_hat" if "k_hat" in s else "beta_hat"
        true = s.get("true_k", s.get("true_beta", 5.0))
        out.append((s["seed"], true, key, hist, s))
    return out


def main():
    for label, prefix in GROUPS.items():
        runs = load_group(prefix)
        if not runs:
            continue
        print(f"\n=== {label} ({prefix}) ===")
        true = runs[0][1]
        key = runs[0][2]
        for cp in CHECKPOINTS:
            vals = []
            for seed, _t, _k, hist, _s in runs:
                h = hist.get(cp, hist[max(k for k in hist if k <= cp)])
                vals.append(h[key])
            vals = np.asarray(vals)
            errs = np.abs(vals - true) / true * 100
            print(
                f"step {cp:3d}: vals={np.round(vals, 4).tolist()} "
                f"err%={np.round(errs, 2).tolist()} "
                f"range={np.ptp(vals):.4f} cv={np.std(vals)/max(abs(np.mean(vals)), 1e-12):.3f}"
            )
        # final failures
        for seed, _t, _k, hist, s in runs:
            key2 = "relative_k_error" if "relative_k_error" in s else "relative_beta_error"
            print(f"seed {seed}: final={s[key]:.4f}, err={100*s[key2]:.2f}%")


if __name__ == "__main__":
    main()
