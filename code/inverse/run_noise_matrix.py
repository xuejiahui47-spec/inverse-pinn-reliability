"""Run the inverse noise matrix sequentially, skipping completed JSONs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "code" / "run_1d_reaction_inverse.py"
RUNS = ROOT / "runs"


def main() -> None:
    env = os.environ.copy()
    env["CUDA_LAUNCH_BLOCKING"] = "1"
    cases = [(0.01, "1"), (0.05, "5")]
    for noise, tag in cases:
        for k in (5, 3):
            for seed in range(5):
                out = RUNS / f"inv_noise{tag}_k{k}_s{seed}.json"
                if out.exists():
                    print(f"skip {out.name}", flush=True)
                    continue
                cmd = [
                    sys.executable, str(CODE),
                    "--mode", "train",
                    "--k", str(k), "--dt", "1e-4", "--iters", "500",
                    "--seed", str(seed), "--device", "cuda",
                    "--n-obs", "20", "--noise", str(noise),
                    "--data-weight", "10", "--k-init", "1",
                    "--log-every", "50",
                    "--json-out", str(out),
                    "--save", str(out.with_suffix(".pt")),
                ]
                print(f"RUN noise={noise} k={k} seed={seed}", flush=True)
                proc = subprocess.run(cmd, cwd=ROOT, env=env,
                                      stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT,
                                      text=True)
                log = RUNS / out.with_suffix(".log").name
                log.write_text(proc.stdout, encoding="utf-8")
                if proc.returncode != 0:
                    print(f"FAILED {out.name}; see {log.name}", flush=True)
                else:
                    print(f"done {out.name}", flush=True)


if __name__ == "__main__":
    main()
