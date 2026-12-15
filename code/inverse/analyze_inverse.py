"""Summarize inverse-problem JSON runs by configuration."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"


def group_summary(files: list[Path]) -> None:
    rows = []
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))["summary"]
        rows.append(d)
    if not rows:
        print("no runs")
        return
    for key in ("relative_k_error", "k_hat", "relative_L1", "relative_L2", "total_wall_s"):
        vals = [r[key] for r in rows]
        mean = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{key:20s} mean={mean:.6g} std={sd:.6g}")
    failures = sum(r["relative_k_error"] > 0.2 for r in rows)
    print(f"parameter failure rate (>20%): {failures}/{len(rows)}")
    print("seeds:", [r["seed"] for r in rows])


def main() -> None:
    for k in (5, 3):
        files = sorted(RUNS.glob(f"inv_core_k{k}_s*.json"))
        print(f"\n=== k={k} ({len(files)} runs) ===")
        group_summary(files)


if __name__ == "__main__":
    main()
