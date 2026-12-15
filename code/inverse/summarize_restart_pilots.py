"""Summarize fixed-observation restart pilots."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("runs")


def main():
    paths = sorted(RUNS.glob("restart_pilot_reaction10_k3_data1_init*_p100.json"))
    rows = []
    for p in paths:
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d["summary"]
        rows.append((s["seed"], s["data_seed"], s["k_hat"],
                     100 * s["relative_k_error"], s["relative_L1"],
                     s["total_wall_s"]))
    print("seed  data  k_hat    error%   rL1      wall_s")
    for r in rows:
        print(f"{r[0]:>4}  {r[1]:>4}  {r[2]:.4f}  {r[3]:8.3f}  {r[4]:.5f}  {r[5]:8.1f}")
    if rows:
        vals = np.asarray([r[2] for r in rows])
        print("pilot spread (range/mean):", float(np.ptp(vals) / abs(np.mean(vals))))
        print("suggested selected init:", int(rows[int(np.argmin(np.abs(vals - np.median(vals))))][0]))


if __name__ == "__main__":
    main()
