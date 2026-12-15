"""Run arbitrary k/dt configurations for the 1D reaction factorial study.

Example:
  python run_factorial.py --configs 5:0.01 3:0.0001 --experiment fact500
  python run_factorial.py --configs 5:0.001 5:0.05 --experiment sweep500

Each config/seed produces:
  runs/hardic_k{k}dt{dt}_{experiment}_s{seed}.json / .pt / .npz / .log
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def dt_tag(dt):
    return f"{dt:g}".replace(".", "p").replace("-", "m")


def config_tag(k, dt):
    return f"k{k}dt{dt_tag(dt)}"


def load_summary(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["summary"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True,
                   help="k:dt pairs, e.g. 5:0.01 3:0.0001")
    p.add_argument("--experiment", default="fact500")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="pinnsformer")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    configs = []
    for item in args.configs:
        k_s, dt_s = item.split(":")
        configs.append((int(k_s), float(dt_s)))

    failures = []
    for k, dt in configs:
        tag = config_tag(k, dt)
        print(f"\n=== {tag} ({args.experiment}) ===", flush=True)
        for seed in args.seeds:
            stem = f"hardic_{tag}_{args.experiment}_s{seed}"
            json_path = RUNS / f"{stem}.json"
            log_path = RUNS / f"{stem}.log"
            if json_path.exists() and not args.force:
                print(f"skip {stem} (exists)", flush=True)
                continue

            cmd = [
                sys.executable, "run_1d_reaction_fast.py",
                "--mode", "train", "--variant", "clean",
                "--hard-ic", "--model", args.model,
                "--iters", str(args.iters),
                "--k", str(k), "--dt", str(dt),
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
                failures.append(stem)
                print(f"FAILED {stem} (returncode={proc.returncode})",
                      flush=True)
                continue
            s = load_summary(json_path)
            print(
                f"done {stem} in {s['total_wall_s'] / 60:.1f} min  "
                f"rL1={s['relative_L1']:.5f} rL2={s['relative_L2']:.5f}",
                flush=True,
            )

    print("\n=== final summary ===", flush=True)
    print("| config | seeds | final rL1 | final rL2 | wall (s) | "
          "calls/step | s/closure |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|", flush=True)
    for k, dt in configs:
        tag = config_tag(k, dt)
        rows = []
        for seed in args.seeds:
            path = RUNS / f"hardic_{tag}_{args.experiment}_s{seed}.json"
            if path.exists():
                rows.append(load_summary(path))
        if not rows:
            print(f"| {tag} | 0 | n/a | n/a | n/a | n/a | n/a |", flush=True)
            continue
        rl1 = [r["relative_L1"] for r in rows]
        rl2 = [r["relative_L2"] for r in rows]
        wall = [r["total_wall_s"] for r in rows]
        calls = [r["mean_calls_step"] for r in rows]
        clo = [r["mean_s_closure"] for r in rows]
        mean = statistics.mean
        sd = statistics.stdev if len(rows) > 1 else (lambda _: 0.0)
        print(
            f"| {tag} | {len(rows)} | "
            f"{mean(rl1):.6f} +/- {sd(rl1):.6f} | "
            f"{mean(rl2):.6f} +/- {sd(rl2):.6f} | "
            f"{mean(wall):.1f} | {mean(calls):.2f} | {mean(clo):.4f} |",
            flush=True,
        )
    if failures:
        print("\nfailures (retry these): " + " ".join(failures), flush=True)


if __name__ == "__main__":
    main()
