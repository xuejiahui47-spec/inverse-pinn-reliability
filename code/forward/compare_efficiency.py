"""Compare JSON logs produced by run_1d_reaction_fast.py.

  python compare_efficiency.py runs/legacy_20.json runs/clean_20.json \
      runs/fast_20.json runs/hybrid_20.json --traj
"""
import argparse
import json
from pathlib import Path


def fmt(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float):
        if abs(x) >= 1e-3 and abs(x) < 1e4:
            return f"{x:.{nd}f}"
        return f"{x:.3e}"
    return str(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jsons", nargs="+")
    p.add_argument("--traj", action="store_true", help="also print loss trajectory")
    args = p.parse_args()

    rows = []
    for j in args.jsons:
        with open(j, encoding="utf-8") as f:
            d = json.load(f)
        rows.append((Path(j).stem, d["summary"], d["history"]))

    base = rows[0][1].get("mean_s_step") or 1.0
    print("| run | variant | params | k | dt | d_hidden | s/step | s/step(ex1) | "
          "calls/step | s/closure | fwd | grad | loss | bwd | first sum | last sum | "
          "rL1 | rL2 | speedup |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, s, _ in rows:
        speed = base / s["mean_s_step"] if s.get("mean_s_step") else None
        print(
            f"| {name} | {s.get('variant')} | {int(s.get('params') or 0):,} | "
            f"{s.get('k')} | {s.get('dt')} | {s.get('d_hidden')} | "
            f"{fmt(s.get('mean_s_step'))} | {fmt(s.get('mean_s_step_ex_first'))} | "
            f"{fmt(s.get('mean_calls_step'))} | {fmt(s.get('mean_s_closure'))} | "
            f"{fmt(s.get('mean_fwd_s'))} | {fmt(s.get('mean_grad_s'))} | "
            f"{fmt(s.get('mean_loss_s'))} | {fmt(s.get('mean_bwd_s'))} | "
            f"{fmt(s.get('first_sum'), 3)} | {fmt(s.get('last_sum'), 3)} | "
            f"{fmt(s.get('relative_L1'), 4)} | {fmt(s.get('relative_L2'), 4)} | "
            f"{fmt(speed, 2) if speed else '-'} |"
        )

    if args.traj:
        print("\nLoss trajectory (sum):")
        its = sorted({h["it"] for _, _, hist in rows for h in hist})
        names = [name for name, _, _ in rows]
        print("| it | " + " | ".join(names) + " |")
        print("|---:|" + "---:|" * len(names))
        for it in its:
            vals = []
            for _, _, hist in rows:
                m = {h["it"]: h["sum"] for h in hist}
                vals.append(fmt(m.get(it), 3))
            print(f"| {it} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
