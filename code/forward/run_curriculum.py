"""Two-stage scale curriculum for the 1D reaction.

Stage 1: k=3, dt=1e-4 for fast early convergence.
Stage 2: k=5, dt=1e-4 for final accuracy, initialized from stage 1.

Example:
  python run_curriculum.py --seeds 0 1 2 --stage1-iters 200 --stage2-iters 300
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
S1_TAG = "k3dt0p0001"
S2_TAG = "k5dt0p0001"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_cmd(cmd, log_path):
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.run(cmd, cwd=HERE, stdout=log,
                              stderr=subprocess.STDOUT)


def first_hit(doc, target):
    for h in doc.get("history", []):
        if "eval_rl1" in h and h["eval_rl1"] <= target:
            return h
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--stage1-iters", type=int, default=200)
    p.add_argument("--stage2-iters", type=int, default=300)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    rows = []
    for seed in args.seeds:
        s1 = RUNS / f"hardic_curr_s1_{S1_TAG}_s{seed}"
        s2 = RUNS / f"hardic_curr_s2_{S2_TAG}_s{seed}"
        s1_json = Path(str(s1) + ".json")
        s2_json = Path(str(s2) + ".json")

        if not s1_json.exists() or args.force:
            cmd1 = [
                sys.executable, "run_1d_reaction_fast.py",
                "--mode", "train", "--variant", "clean", "--hard-ic",
                "--iters", str(args.stage1_iters),
                "--k", "3", "--dt", "1e-4",
                "--seed", str(seed), "--device", args.device,
                "--log-every", "5", "--eval-every", str(args.eval_every),
                "--json-out", str(s1_json),
                "--save", str(s1) + ".pt",
                "--npz", str(s1) + ".npz",
            ]
            print(f"run  stage1 seed {seed} ...", flush=True)
            proc = run_cmd(cmd1, Path(str(s1) + ".log"))
            if proc.returncode != 0:
                print(f"FAILED stage1 seed {seed}", flush=True)
                continue
            q1 = load(s1_json)["summary"]
            print(f"done stage1 seed {seed} rL1={q1['relative_L1']:.5f} "
                  f"wall={q1['total_wall_s']:.1f}s", flush=True)
        else:
            print(f"skip stage1 seed {seed} (exists)", flush=True)

        if not s2_json.exists() or args.force:
            cmd2 = [
                sys.executable, "run_1d_reaction_fast.py",
                "--mode", "train", "--variant", "clean", "--hard-ic",
                "--iters", str(args.stage2_iters),
                "--k", "5", "--dt", "1e-4",
                "--seed", str(seed), "--device", args.device,
                "--init-ckpt", str(s1) + ".pt",
                "--log-every", "5", "--eval-every", str(args.eval_every),
                "--json-out", str(s2_json),
                "--save", str(s2) + ".pt",
                "--npz", str(s2) + ".npz",
            ]
            print(f"run  stage2 seed {seed} ...", flush=True)
            proc = run_cmd(cmd2, Path(str(s2) + ".log"))
            if proc.returncode != 0:
                print(f"FAILED stage2 seed {seed}", flush=True)
                continue
            q2 = load(s2_json)["summary"]
            print(f"done stage2 seed {seed} rL1={q2['relative_L1']:.5f} "
                  f"wall={q2['total_wall_s']:.1f}s", flush=True)

        q1 = load(s1_json)["summary"]
        q2 = load(s2_json)["summary"]
        rows.append((seed, q1, q2))

    print("\n=== curriculum summary ===")
    print("| seed | stage1 rL1 | stage2 rL1 | stage1 wall | stage2 wall | "
          "total wall |")
    print("|---:|---:|---:|---:|---:|---:|")
    for seed, q1, q2 in rows:
        print(f"| {seed} | {q1['relative_L1']:.6f} | "
              f"{q2['relative_L1']:.6f} | {q1['total_wall_s']:.1f} | "
              f"{q2['total_wall_s']:.1f} | "
              f"{q1['total_wall_s'] + q2['total_wall_s']:.1f} |")
    if rows:
        rl1 = [q2["relative_L1"] for _, _, q2 in rows]
        wall = [q1["total_wall_s"] + q2["total_wall_s"]
                for _, q1, q2 in rows]
        print(f"\nfinal rL1: {statistics.mean(rl1):.6f} +/- "
              f"{statistics.stdev(rl1) if len(rl1) > 1 else 0.0:.6f}")
        print(f"total wall: {statistics.mean(wall):.1f} s")

    print("\n=== curriculum time-to-target ===")
    print("| target | seed | hit stage | wall (s) | note |")
    print("|---|---:|---|---:|---|")
    for target in (0.01, 0.005, 0.003):
        for seed, q1, q2 in rows:
            s1_json = RUNS / f"hardic_curr_s1_{S1_TAG}_s{seed}.json"
            s2_json = RUNS / f"hardic_curr_s2_{S2_TAG}_s{seed}.json"
            d1, d2 = load(s1_json), load(s2_json)
            h1 = first_hit(d1, target)
            h2 = first_hit(d2, target)
            final = q2["relative_L1"]
            if h1 is not None:
                t = h1["cum_wall_s"]
                stage = 1
            elif h2 is not None:
                t = q1["total_wall_s"] + h2["cum_wall_s"]
                stage = 2
            else:
                print(f"| {target:g} | {seed} | miss | n/a | final={final:.5f} |")
                continue
            note = "transient" if final > target else "final"
            print(f"| {target:g} | {seed} | {stage} | {t:.1f} | {note} |")


if __name__ == "__main__":
    main()
