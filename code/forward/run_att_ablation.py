"""Run one ATT multi-scale configuration for several seeds.

Example:
  python run_att_ablation.py --name M2 --scales 3:1e-4 5:1e-3 --seeds 0 1 2
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["summary"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True,
                   help="short experiment name, e.g. M2")
    p.add_argument("--scales", nargs="+", required=True,
                   help="k:dt pairs, e.g. 3:1e-4 5:1e-3")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    scales = []
    for item in args.scales:
        k_s, dt_s = item.split(":")
        scales.append((int(k_s), float(dt_s)))
    scale_args = [f"{k}:{dt:g}" for k, dt in scales]

    rows = []
    for seed in args.seeds:
        stem = f"att_{args.name}_s{seed}"
        json_path = RUNS / f"{stem}.json"
        log_path = RUNS / f"{stem}.log"
        if json_path.exists() and not args.force:
            print(f"skip {stem} (exists)", flush=True)
        else:
            cmd = [
                sys.executable, "run_1d_reaction_fast.py",
                "--mode", "train", "--variant", "clean", "--hard-ic",
                "--iters", str(args.iters), "--k", "5", "--dt", "1e-4",
                "--att-scales", *scale_args,
                "--seed", str(seed), "--device", args.device,
                "--log-every", "5", "--eval-every", str(args.eval_every),
                "--json-out", str(json_path),
                "--save", str(RUNS / f"{stem}.pt"),
                "--npz", str(RUNS / f"{stem}.npz"),
            ]
            print(f"run  {stem} ...", flush=True)
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=HERE, stdout=log,
                                      stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                print(f"FAILED {stem} (returncode={proc.returncode})",
                      flush=True)
                continue
        s = load_summary(json_path)
        rows.append(s)
        print(f"done {stem} in {s['total_wall_s'] / 60:.1f} min  "
              f"rL1={s['relative_L1']:.6f} rL2={s['relative_L2']:.6f}",
              flush=True)

    if not rows:
        return
    rl1 = [r["relative_L1"] for r in rows]
    rl2 = [r["relative_L2"] for r in rows]
    wall = [r["total_wall_s"] for r in rows]
    print("\nsummary")
    print(f"n={len(rows)}")
    print(f"rL1={statistics.mean(rl1):.6f} +/- "
          f"{statistics.stdev(rl1) if len(rl1) > 1 else 0.0:.6f}")
    print(f"rL2={statistics.mean(rl2):.6f} +/- "
          f"{statistics.stdev(rl2) if len(rl2) > 1 else 0.0:.6f}")
    print(f"wall={statistics.mean(wall):.1f} s")


if __name__ == "__main__":
    main()
