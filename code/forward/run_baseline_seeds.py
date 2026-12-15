"""Run external PINN / PINNMamba baselines on reaction or convection."""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("pinn", "pinnmamba"), required=True)
    p.add_argument("--pde", choices=("reaction", "convection"), default="reaction")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    k = args.k if args.k is not None else (1 if args.model == "pinn" else 5)
    tag = args.tag or f"{args.model}_{args.pde[:4]}"
    rows = []
    for seed in args.seeds:
        stem = f"{tag}_s{seed}"
        json_path = RUNS / f"{stem}.json"
        log_path = RUNS / f"{stem}.log"
        if json_path.exists() and not args.force:
            print(f"skip {stem} (exists)", flush=True)
        else:
            if args.pde == "reaction":
                cmd = [
                    sys.executable, "run_1d_reaction_fast.py",
                    "--mode", "train", "--variant", "clean", "--hard-ic",
                    "--model", args.model, "--k", str(k), "--dt", "1e-4",
                    "--iters", str(args.iters), "--seed", str(seed),
                    "--device", args.device, "--log-every", "10",
                    "--eval-every", str(args.eval_every),
                    "--json-out", str(json_path),
                    "--save", str(RUNS / f"{stem}.pt"),
                    "--npz", str(RUNS / f"{stem}.npz"),
                ]
            else:
                cmd = [
                    sys.executable, "run_1d_convection.py",
                    "--mode", "train", "--variant", "clean", "--hard-ic",
                    "--model", args.model, "--beta", "5",
                    "--k", str(k), "--dt", "1e-4",
                    "--iters", str(args.iters), "--seed", str(seed),
                    "--device", args.device, "--log-every", "10",
                    "--eval-every", str(args.eval_every),
                    "--json-out", str(json_path),
                    "--save", str(RUNS / f"{stem}.pt"),
                    "--npz", str(RUNS / f"{stem}.npz"),
                ]
            print(f"run  {stem} ...", flush=True)
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=HERE, stdout=log,
                                      stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                print(f"FAILED {stem}", flush=True)
                continue
        q = load(json_path)["summary"]
        rows.append(q)
        print(f"done {stem} rL1={q['relative_L1']:.6f} "
              f"rL2={q['relative_L2']:.6f} wall={q['total_wall_s']:.1f}s",
              flush=True)

    if rows:
        rl1 = [q["relative_L1"] for q in rows]
        rl2 = [q["relative_L2"] for q in rows]
        print(f"\n{args.model} n={len(rows)} "
              f"rL1={statistics.mean(rl1):.6f} +/- "
              f"{statistics.stdev(rl1) if len(rl1) > 1 else 0.0:.6f} "
              f"rL2={statistics.mean(rl2):.6f}")


if __name__ == "__main__":
    main()

