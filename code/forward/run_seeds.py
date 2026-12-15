"""Run the remaining seeds for the k=5 vs k=3 reaction comparison, then aggregate.

Soft-IC (default, matches the original training protocol):
  seed 0 already exists:
    runs/clean_20.json             (k=5,  dt=1e-4)
    runs/clean_k3dt1e2_20.json     (k=3,  dt=1e-2)
  seeds 1 and 2 are written to runs/clean_k5_s{1,2}.json and
  runs/clean_k3dt1e2_s{1,2}.json.

Hard-IC (--hard-ic, u = u0(x) + t * NN(x,t)):
  all three seeds are written to runs/hardic_k5_s{0,1,2}.json and
  runs/hardic_k3dt1e2_s{0,1,2}.json.

The default device is CPU so the existing CPU result paths stay reproducible.
For GPU runs, pass --device cuda and a distinct --tag, e.g.:
  python run_seeds.py --hard-ic --device cuda --tag _gpu500 --iters 500 --eval-every 10 --seeds 0 1 2 3 4

  python run_seeds.py                         # soft-IC seeds 1, 2
  python run_seeds.py --aggregate-only        # aggregate existing soft-IC runs
  python run_seeds.py --hard-ic               # hard-IC seeds 0, 1, 2 (skip existing)
  python run_seeds.py --hard-ic --aggregate-only
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"


def soft_configs(tag="", seeds=(0, 1, 2)):
    k5_paths = {}
    k3_paths = {}
    for seed in seeds:
        if seed == 0:
            k5_paths[seed] = RUNS / (
                "clean_20.json" if not tag else f"clean_k5{tag}_s0.json"
            )
            k3_paths[seed] = RUNS / (
                "clean_k3dt1e2_20.json" if not tag
                else f"clean_k3dt1e2{tag}_s0.json"
            )
        else:
            k5_paths[seed] = RUNS / f"clean_k5{tag}_s{seed}.json"
            k3_paths[seed] = RUNS / f"clean_k3dt1e2{tag}_s{seed}.json"
    return [
        {
            "name": "k=5, dt=1e-4",
            "slug": "k5",
            "prefix": "clean",
            "hard_ic": False,
            "k": 5,
            "dt": 1e-4,
            "paths": k5_paths,
        },
        {
            "name": "k=3, dt=1e-2",
            "slug": "k3dt1e2",
            "prefix": "clean",
            "hard_ic": False,
            "k": 3,
            "dt": 1e-2,
            "paths": k3_paths,
        },
    ]


def hard_configs(tag="", seeds=(0, 1, 2)):
    return [
        {
            "name": "k=5, dt=1e-4 (hard-IC)",
            "slug": "k5",
            "prefix": "hardic",
            "hard_ic": True,
            "k": 5,
            "dt": 1e-4,
            "paths": {s: RUNS / f"hardic_k5{tag}_s{s}.json" for s in seeds},
        },
        {
            "name": "k=3, dt=1e-2 (hard-IC)",
            "slug": "k3dt1e2",
            "prefix": "hardic",
            "hard_ic": True,
            "k": 3,
            "dt": 1e-2,
            "paths": {
                s: RUNS / f"hardic_k3dt1e2{tag}_s{s}.json" for s in seeds
            },
        },
    ]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_one(cfg, seed, force=False, device="cpu", iters=20,
            eval_every=0, target_rl1=None, fail_rl1=None,
            model="pinnsformer"):
    json_path = cfg["paths"][seed]
    tag = json_path.stem
    if json_path.exists() and not force:
        print(f"skip {tag} (exists)")
        return

    cmd = [
        sys.executable, "run_1d_reaction_fast.py",
        "--mode", "train", "--variant", "clean", "--model", model,
        "--iters", str(iters), "--log-every", "5", "--seed", str(seed),
        "--k", str(cfg["k"]), "--dt", str(cfg["dt"]),
        "--device", device, "--eval-every", str(eval_every),
        "--json-out", str(json_path),
        "--save", str(json_path.with_suffix(".pt")),
        "--npz", str(json_path.with_suffix(".npz")),
    ]
    if target_rl1 is not None:
        cmd.extend(["--target-rl1", str(target_rl1)])
    if fail_rl1 is not None:
        cmd.extend(["--fail-rl1", str(fail_rl1)])
    if cfg["hard_ic"]:
        cmd.append("--hard-ic")
    print(f"run  {tag} ...", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    json_path.with_suffix(".log").write_text(out, encoding="utf-8")
    if proc.returncode != 0:
        print(f"FAILED {tag} (returncode={proc.returncode})")
        print("\n".join(out.splitlines()[-30:]))
        raise SystemExit(1)
    d = load(json_path)["summary"]
    print(
        f"done {tag} in {(time.time() - t0) / 60:.1f} min  "
        f"rL1={d['relative_L1']:.5f} rL2={d['relative_L2']:.5f} "
        f"s/step={d['mean_s_step']:.2f}",
        flush=True,
    )


def _mean_std(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def aggregate(configs, seeds):
    seeds = sorted(seeds)
    header = "| config | " + " | ".join(f"seed {s}" for s in seeds) + " | mean +/- std |"
    sep = "|---|" + "---:|" * len(seeds) + "---:|"
    print()
    print(header)
    print(sep)
    all_rows = {}
    for cfg in configs:
        vals1, vals2 = [], []
        for seed in seeds:
            path = cfg["paths"][seed]
            if not path.exists():
                print(f"missing {path}; run without --aggregate-only first")
                return
            s = load(path)["summary"]
            vals1.append(s["relative_L1"])
            vals2.append(s["relative_L2"])
        all_rows[cfg["slug"]] = (vals1, vals2)
        m1, s1 = _mean_std(vals1)
        m2, s2 = _mean_std(vals2)
        cfg["mean_rl1"], cfg["std_rl1"] = m1, s1
        cfg["mean_rl2"], cfg["std_rl2"] = m2, s2
        cells = " | ".join(f"{v:.5f}" for v in vals1)
        print(f"| {cfg['name']} | {cells} | **{m1:.5f} +/- {s1:.5f}** |")
    print()
    header2 = (
        "| config | " + " | ".join(f"rL2 seed {s}" for s in seeds)
        + " | mean +/- std |"
    )
    print(header2)
    print(sep)
    for cfg in configs:
        vals2 = all_rows[cfg["slug"]][1]
        cells = " | ".join(f"{v:.5f}" for v in vals2)
        print(
            f"| {cfg['name']} | {cells} | "
            f"**{cfg['mean_rl2']:.5f} +/- {cfg['std_rl2']:.5f}** |"
        )

    k5 = all_rows["k5"]
    k3 = all_rows["k3dt1e2"]
    d1 = [b - a for a, b in zip(k5[0], k3[0])]
    d2 = [b - a for a, b in zip(k5[1], k3[1])]
    m1, s1 = _mean_std(d1)
    m2, s2 = _mean_std(d2)
    print()
    print("Per-seed delta (k3 - k5):")
    print(f"- rL1: {['%+.5f' % x for x in d1]}; "
          f"mean {m1:+.5f} +/- {s1:.5f}")
    print(f"- rL2: {['%+.5f' % x for x in d2]}; "
          f"mean {m2:+.5f} +/- {s2:.5f}")
    print()
    print("Note: negative delta means k=3 is better on that seed.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="default: 1 2 for soft-IC, 0 1 2 for --hard-ic")
    p.add_argument("--force", action="store_true")
    p.add_argument("--aggregate-only", action="store_true")
    p.add_argument("--hard-ic", action="store_true",
                   help="use the hard-IC runs/paths instead of soft-IC")
    p.add_argument("--model",
                   choices=("pinnsformer", "scaleaware", "scaleaware_t"),
                   default="pinnsformer",
                   help="model backbone (scaleaware = cut-A pilot)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                   help="default: cpu (keeps the existing CPU paths reproducible)")
    p.add_argument("--tag", default="",
                   help="suffix inserted before _s{seed}, e.g. _gpu500; "
                        "use a distinct tag for GPU runs")
    p.add_argument("--iters", type=int, default=20,
                   help="outer LBFGS steps per seed (default: 20)")
    p.add_argument("--eval-every", type=int, default=0,
                   help="evaluate rL1 every N outer steps (0 = disabled)")
    p.add_argument("--target-rl1", type=float, default=None,
                   help="optional early-stop target")
    p.add_argument("--fail-rl1", type=float, default=None,
                   help="optional early-failure threshold; stop when rL1 > this")
    args = p.parse_args()

    seeds = args.seeds
    if seeds is None:
        seeds = [0, 1, 2] if args.hard_ic else [1, 2]
    configs = (
        hard_configs(args.tag, seeds) if args.hard_ic
        else soft_configs(args.tag, seeds)
    )
    print(
        f"model={args.model} device={args.device} tag={args.tag or '(none)'} "
        f"iters={args.iters} eval_every={args.eval_every}"
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    if not args.aggregate_only:
        for cfg in configs:
            for seed in seeds:
                run_one(
                    cfg, seed, force=args.force, device=args.device, iters=args.iters,
                    eval_every=args.eval_every, target_rl1=args.target_rl1,
                    fail_rl1=args.fail_rl1, model=args.model,
                )
    aggregate(configs, seeds)


if __name__ == "__main__":
    main()
