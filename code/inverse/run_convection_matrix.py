"""Run the convection inverse benchmark used for the JCP extension.

Matrix (40 formal runs):
  core:    k5/k3, 20 observations, 0% noise, 5 seeds
  noise:   k5/k3, 20 observations, 1% and 5% noise, 5 seeds
  baseline: PINN (k=1), PINNMamba (k=5), 20 observations, 0% noise, 5 seeds
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code" / "run_1d_convection_inverse.py"
RUNS = ROOT / "runs"


def run_one(name: str, model: str, k: int, noise: float, seed: int) -> None:
    out = RUNS / f"{name}.json"
    if out.exists():
        print(f"skip {out.name}", flush=True)
        return
    env = os.environ.copy()
    env["CUDA_LAUNCH_BLOCKING"] = "1"
    cmd = [
        sys.executable, str(CODE),
        "--mode", "train", "--model", model,
        "--k", str(k), "--dt", "1e-4", "--iters", "500",
        "--seed", str(seed), "--device", "cuda",
        "--n-obs", "20", "--noise", str(noise),
        "--data-weight", "10", "--beta-init", "1",
        "--log-every", "50",
        "--json-out", str(out),
        "--save", str(out.with_suffix(".pt")),
    ]
    print(f"RUN {name} model={model} k={k} noise={noise} seed={seed}",
          flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True)
    log = out.with_suffix(".log")
    log.write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        print(f"FAILED {name}; see {log.name}", flush=True)
    else:
        print(f"done {name}", flush=True)


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    for k in (5, 3):
        for seed in range(5):
            run_one(f"inv_conv_core_k{k}_s{seed}", "pinnsformer", k, 0.0, seed)
    for noise in (0.01, 0.05):
        tag = "noise1" if noise == 0.01 else "noise5"
        for k in (5, 3):
            for seed in range(5):
                run_one(f"inv_conv_{tag}_k{k}_s{seed}",
                        "pinnsformer", k, noise, seed)
    for seed in range(5):
        run_one(f"inv_conv_base_pinn_s{seed}", "pinn", 1, 0.0, seed)
    for seed in range(5):
        run_one(f"inv_conv_base_pinnmamba_s{seed}", "pinnmamba", 5, 0.0, seed)


if __name__ == "__main__":
    main()
