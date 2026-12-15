"""Summarize the convection inverse runs."""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def load(pattern: str):
    out = []
    for path in sorted(RUNS.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            out.append((path.name, json.load(f)["summary"]))
    return out


def report(label: str, runs):
    if not runs:
        print(f"{label}: no runs")
        return
    errs = [100.0 * s["relative_beta_error"] for _, s in runs]
    fields = [s["relative_L1"] for _, s in runs]
    beta = [s["beta_hat"] for _, s in runs]
    failures = sum(e > 20.0 for e in errs)
    sd = st.stdev(errs) if len(errs) > 1 else 0.0
    print(
        f"{label:16s} n={len(errs):2d} "
        f"beta_err={st.mean(errs):7.3f}% +/- {sd:6.3f}% "
        f"field_rL1={st.mean(fields):.5f} "
        f"beta_hat={st.mean(beta):.4f} fail={failures}/{len(errs)}"
    )
    print("  per-seed:", ", ".join(f"{e:.2f}%" for e in errs))


def main() -> None:
    print("CONVECTION INVERSE")
    for k in (5, 3):
        report(f"core k{k}", load(f"inv_conv_core_k{k}_s*.json"))
    for k in (5, 3):
        report(f"noise1 k{k}", load(f"inv_conv_noise1_k{k}_s*.json"))
    for k in (5, 3):
        report(f"noise5 k{k}", load(f"inv_conv_noise5_k{k}_s*.json"))
    report("PINN", load("inv_conv_base_pinn_s*.json"))
    report("PINNMamba", load("inv_conv_base_pinnmamba_s*.json"))


if __name__ == "__main__":
    main()
