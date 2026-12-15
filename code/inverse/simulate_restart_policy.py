"""Offline pilot for an agreement-based multi-start policy.

NOTE: this preliminary simulation uses the existing seed matrix, where a
seed controls both the observation draw and the initialization.  It is useful
for checking whether early estimates separate, but it is not a valid restart
experiment: a real restart must keep observations fixed and vary only the
initialization.  The fixed-observation pilot is in restart_policy.py.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")
GROUPS = {
    "reaction core k5": "inv_core_k5",
    "reaction core k3": "inv_core_k3",
    "reaction 10s k5": "inv_sensor10_k5",
    "reaction 10s k3": "inv_sensor10_k3",
    "reaction 50s k3": "inv_sensor50_k3",
    "convection core k5": "inv_conv_core_k5",
    "convection core k3": "inv_conv_core_k3",
    "convection 1% k5": "inv_conv_noise1_k5",
    "convection 5% k5": "inv_conv_noise5_k5",
    "PINN reaction": "inv_base_pinn",
    "PINNMamba reaction": "inv_base_pinnmamba",
}
PILOT_STEP = 100
TAU = 0.05
PILOT_COST = PILOT_STEP / 500.0
RUN_COST = 1.0


def load(prefix: str):
    out = []
    for p in sorted(RUNS.glob(f"{prefix}_s*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["summary"]
        hist = {h["it"]: h for h in d["history"]}
        key = "k_hat" if "k_hat" in s else "beta_hat"
        err_key = "relative_k_error" if "relative_k_error" in s else "relative_beta_error"
        pilot_h = hist[max(k for k in hist if k <= PILOT_STEP)]
        out.append({
            "seed": s["seed"],
            "pilot": float(pilot_h[key]),
            "final": float(s[key]),
            "error": float(s[err_key]),
            "failure": bool(s[err_key] > 0.20),
        })
    out.sort(key=lambda r: r["seed"])
    return out


def disagree(a: float, b: float) -> bool:
    return abs(a - b) / max(abs(a), abs(b), 1e-12) > TAU


def median_pick(items, key: str = "final"):
    vals = np.asarray([r[key] for r in items])
    # pick the item whose selected value is closest to the median
    m = float(np.median(vals))
    return min(items, key=lambda r: abs(r[key] - m))


def evaluate(rows):
    # Single run baseline (all possible first seeds)
    singles = [r for r in rows]
    single_fail = sum(r["failure"] for r in singles) / len(singles)

    # 5-seed median
    med = median_pick(rows)
    med_fail = int(med["failure"])

    # 2-pilot policy; ordered because the first pilot is used on agreement.
    results = []
    for a, b in itertools.permutations(rows, 2):
        if disagree(a["pilot"], b["pilot"]):
            # add the remaining three pilots, choose median, then one full run
            extra = [r for r in rows if r["seed"] not in (a["seed"], b["seed"])]
            pick = median_pick(rows, key="pilot")
            cost = 2 * PILOT_COST + len(extra) * PILOT_COST + RUN_COST
            results.append((pick["failure"], pick["error"], cost, "disagree"))
        else:
            # trust the first pilot and continue it
            results.append((a["failure"], a["error"], 2 * PILOT_COST + RUN_COST, "agree"))
    fail = sum(x[0] for x in results) / len(results)
    mean_err = float(np.mean([x[1] for x in results]))
    mean_cost = float(np.mean([x[2] for x in results]))
    return single_fail, med_fail, fail, mean_err, mean_cost, results


def main():
    print(f"pilot_step={PILOT_STEP}, tau={TAU}")
    print("group | single_fail | 5seed_med_fail | policy_fail | policy_mean_err | policy_cost(x500) | branch_counts")
    for label, prefix in GROUPS.items():
        rows = load(prefix)
        if len(rows) < 2:
            continue
        sf, mf, pf, pe, pc, res = evaluate(rows)
        branches = {b: sum(1 for x in res if x[3] == b) for b in ("agree", "disagree")}
        print(f"{label:24s} | {sf:5.2f} | {mf:2d} | {pf:5.2f} | {pe:8.4f} | {pc:5.2f} | {branches}")


if __name__ == "__main__":
    main()
