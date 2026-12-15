"""Selective multi-start / restart policy for inverse PINN runs.

The observations are fixed by ``--data-seed``.  Only the network
initialization is varied.  The policy first runs two 100-step pilots; if their
parameter estimates agree, it continues the first initialization to the full
budget.  If they disagree, it runs additional pilots and continues the median
initialization.  The cost is reported in optimizer-step units.

This is an evaluation driver; it calls the existing reaction/convection
inverse runners as subprocesses so that their training semantics stay fixed.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code"
RUNS = ROOT / "runs"


def run_one(pde: str, args, init_seed: int, iters: int, tag: str):
    runner = CODE / (
        "run_1d_reaction_inverse.py" if pde == "reaction"
        else "run_1d_convection_inverse.py"
    )
    out = RUNS / f"{tag}_init{init_seed}_p{iters}.json"
    log = RUNS / f"{tag}_init{init_seed}_p{iters}.log"
    cmd = [
        sys.executable, str(runner),
        "--iters", str(iters),
        "--seed", str(init_seed),
        "--data-seed", str(args.data_seed),
        "--n-obs", str(args.n_obs),
        "--noise", str(args.noise),
        "--k", str(args.k),
        "--dt", str(args.dt),
        "--device", args.device,
        "--json-out", str(out),
    ]
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    d = json.loads(out.read_text(encoding="utf-8"))
    s = d["summary"]
    key = "k_hat" if pde == "reaction" else "beta_hat"
    err_key = "relative_k_error" if pde == "reaction" else "relative_beta_error"
    return {
        "init_seed": init_seed,
        "iters": iters,
        "parameter": float(s[key]),
        "relative_error": float(s[err_key]),
        "failure": bool(s[err_key] > 0.20),
        "json": str(out),
        "log": str(log),
        "wall_s": float(time.perf_counter() - t0),
    }


def median_item(items):
    vals = np.asarray([x["parameter"] for x in items])
    m = float(np.median(vals))
    return min(items, key=lambda x: abs(x["parameter"] - m))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pde", choices=("reaction", "convection"), required=True)
    p.add_argument("--data-seed", type=int, default=1)
    p.add_argument("--init-seeds", default="0,1")
    p.add_argument("--pilot-steps", type=int, default=100)
    p.add_argument("--total-steps", type=int, default=500)
    p.add_argument("--max-pilots", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--n-obs", type=int, default=20)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--dt", type=float, default=1e-4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--tag", default=None)
    args = p.parse_args()

    seeds = [int(x) for x in args.init_seeds.split(",") if x.strip()]
    tag = args.tag or f"restart_{args.pde}_data{args.data_seed}_k{args.k}_n{args.n_obs}"
    RUNS.mkdir(exist_ok=True)

    pilots = []
    for s in seeds[:2]:
        pilots.append(run_one(args.pde, args, s, args.pilot_steps, tag))
        print("pilot", pilots[-1], flush=True)

    def spread(items):
        vals = np.asarray([x["parameter"] for x in items])
        return float(np.ptp(vals) / max(abs(np.mean(vals)), 1e-12))

    if len(pilots) >= 2 and spread(pilots) <= args.threshold:
        selected = pilots[0]
        reason = "pilot agreement"
    else:
        remaining = [s for s in seeds[2:] if s not in {x["init_seed"] for x in pilots}]
        while len(pilots) < min(args.max_pilots, len(seeds)) and remaining:
            s = remaining.pop(0)
            pilots.append(run_one(args.pde, args, s, args.pilot_steps, tag))
            print("pilot", pilots[-1], flush=True)
        selected = median_item(pilots)
        reason = "pilot disagreement; median restart"

    final = run_one(args.pde, args, selected["init_seed"], args.total_steps, tag)
    total_steps = args.pilot_steps * len(pilots) + args.total_steps
    result = {
        "pde": args.pde,
        "data_seed": args.data_seed,
        "k": args.k,
        "dt": args.dt,
        "n_obs": args.n_obs,
        "noise": args.noise,
        "pilot_steps": args.pilot_steps,
        "total_steps": args.total_steps,
        "threshold": args.threshold,
        "pilots": pilots,
        "selected_init": selected["init_seed"],
        "reason": reason,
        "final": final,
        "total_optimizer_steps": total_steps,
        "wall_s": float(sum(x["wall_s"] for x in pilots) + final["wall_s"]),
    }
    out = RUNS / f"{tag}_policy.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print("policy json:", out, flush=True)


if __name__ == "__main__":
    main()
