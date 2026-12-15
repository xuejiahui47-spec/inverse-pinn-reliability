"""Summarize final error and time-to-target from training JSON logs.

Example (after a 5-seed GPU run tagged _gpu500):

  python summarize_time_to_target.py --tag _gpu500 --seeds 0 1 2 3 4 \
      --targets 0.01 0.005 0.003

Each JSON is produced by run_1d_reaction_fast.py --eval-every N.  The
time-to-target uses ``cum_wall_s`` from the history, so it includes both
training and intermediate evaluation overhead.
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


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def first_hit(doc, target):
    for h in doc.get("history", []):
        if "eval_rl1" in h and h["eval_rl1"] <= target:
            return h
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--targets", nargs="+", type=float,
                   default=[0.01, 0.005, 0.003])
    args = p.parse_args()

    docs = {}
    for key, (label, slug) in CONFIGS.items():
        docs[key] = {}
        for seed in args.seeds:
            path = RUNS / f"hardic_{slug}{args.tag}_s{seed}.json"
            if not path.exists():
                print(f"missing {path}")
                return
            docs[key][seed] = load_summary(path)

    print("| config | " + " | ".join(f"seed {s}" for s in args.seeds)
          + " | mean +/- std |")
    print("|---|" + "---:|" * len(args.seeds) + "---:|")
    for key, (label, _) in CONFIGS.items():
        vals = [docs[key][s]["summary"]["relative_L1"] for s in args.seeds]
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cells = " | ".join(f"{v:.6f}" for v in vals)
        print(f"| {label} | {cells} | **{m:.6f} +/- {sd:.6f}** |")

    for target in args.targets:
        print()
        print(f"Time to rL1 <= {target:g} (wall-clock, includes eval):")
        print("| config | " + " | ".join(f"seed {s}" for s in args.seeds)
              + " | hit rate | mean +/- std (hit) |")
        print("|---|" + "---:|" * len(args.seeds) + "---:|---:|")
        for key, (label, _) in CONFIGS.items():
            cells, hits = [], []
            for seed in args.seeds:
                h = first_hit(docs[key][seed], target)
                if h is None:
                    cells.append("miss")
                else:
                    t = h["cum_wall_s"]
                    final = docs[key][seed]["summary"]["relative_L1"]
                    # * means the target was hit transiently but the final
                    # rL1 is above it (validation is not monotone).
                    star = "*" if final > target else ""
                    cells.append(f"{t:.1f}s / step {h['it']}{star}")
                    hits.append(t)
            rate = f"{len(hits)}/{len(args.seeds)}"
            if hits:
                m = statistics.mean(hits)
                sd = statistics.stdev(hits) if len(hits) > 1 else 0.0
                mean_txt = f"{m:.1f}s +/- {sd:.1f}s"
            else:
                mean_txt = "n/a"
            print(f"| {label} | " + " | ".join(cells)
                  + f" | {rate} | {mean_txt} |")
        print("  (* = target hit transiently; final rL1 is above the target)")


if __name__ == "__main__":
    main()
