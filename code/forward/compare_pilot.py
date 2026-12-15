"""Compare the 50-step SNAPE pilot against the 500-step baseline at step 49.

The baseline is run for 500 steps so it can also serve as a matched-step
reference for the pilot.  This script only reads JSON logs; it does not
train anything.

Example:
  python compare_pilot.py --seeds 0 1 2
"""
import argparse
import json
import statistics
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
CONFIGS = {
    "k5": ("k=5, dt=1e-4", "k5"),
    "k3": ("k=3, dt=1e-2", "k3dt1e2"),
}


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def eval_at(doc, step):
    candidates = [
        h for h in doc.get("history", [])
        if "eval_rl1" in h and h["it"] <= step
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda h: h["it"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-tag", default="_gpu500")
    p.add_argument("--pilot-tag", default="_sa50")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    # Baseline eval_every=10 logs it=50 (51 outer steps); pilot --iters 50
    # logs it=49 (50 outer steps).  Using 50 is a slightly conservative
    # comparison for SNAPE (baseline has one extra step).
    p.add_argument("--step", type=int, default=50)
    args = p.parse_args()

    print(
        f"baseline tag={args.baseline_tag}  pilot tag={args.pilot_tag}  "
        f"baseline eval step<={args.step}"
    )
    for key, (label, slug) in CONFIGS.items():
        rows = []
        for seed in args.seeds:
            base_path = RUNS / f"hardic_{slug}{args.baseline_tag}_s{seed}.json"
            pilot_path = RUNS / f"hardic_{slug}{args.pilot_tag}_s{seed}.json"
            if not base_path.exists() or not pilot_path.exists():
                print(f"missing {base_path.name} or {pilot_path.name}")
                return
            base_doc = load(base_path)
            pilot_doc = load(pilot_path)
            b = eval_at(base_doc, args.step)
            if b is None:
                print(f"{base_path.name}: no eval at/before step {args.step}")
                return
            p_rl1 = pilot_doc["summary"]["relative_L1"]
            delta = p_rl1 - b["eval_rl1"]
            rel = 100.0 * (b["eval_rl1"] - p_rl1) / b["eval_rl1"]
            rows.append((seed, b["it"], b["eval_rl1"], p_rl1, delta, rel))

        print()
        print(f"### {label}")
        print("| seed | baseline step | baseline rL1 | SNAPE rL1 | delta | improvement |")
        print("|---:|---:|---:|---:|---:|---:|")
        for seed, it, b, s, d, rel in rows:
            print(f"| {seed} | {it} | {b:.6f} | {s:.6f} | {d:+.6f} | {rel:+.1f}% |")
        bvals = [r[2] for r in rows]
        svals = [r[3] for r in rows]
        dvals = [r[4] for r in rows]
        bm = statistics.mean(bvals)
        sm = statistics.mean(svals)
        dm = statistics.mean(dvals)
        bsd = statistics.stdev(bvals) if len(bvals) > 1 else 0.0
        ssd = statistics.stdev(svals) if len(svals) > 1 else 0.0
        dsd = statistics.stdev(dvals) if len(dvals) > 1 else 0.0
        wins = sum(1 for d in dvals if d < 0)
        print(
            f"| **mean** |  | **{bm:.6f} +/- {bsd:.6f}** | "
            f"**{sm:.6f} +/- {ssd:.6f}** | **{dm:+.6f} +/- {dsd:.6f}** | "
            f"**{100.0 * (bm - sm) / bm:+.1f}%** |"
        )
        print(f"paired wins (SNAPE lower): {wins}/{len(rows)}")


if __name__ == "__main__":
    main()
