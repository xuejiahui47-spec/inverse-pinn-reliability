# Inverse PINN Reliability: Code and Results

Code and lightweight results accompanying the inverse-PINN reliability papers:

1. **Transformer PINNs for inverse PDE problems** — reaction and convection inverse benchmarks with PINNsFormer, PINN, PINNMamba and classical least-squares references.
2. **Restart or Re-Measure? Diagnosing Data-Limited and Optimization-Limited Failures in Inverse PINNs** — the action/diagnostic study.
3. **When Can Inverse PINNs Be Trusted? Effective Identifiability and Adaptive Measurement** — the local-identifiability and damped-convection study.

## Repository layout

```text
code/
  forward/                  # PINNsFormer forward source (Paper 1)
  inverse/                  # inverse runners, diagnostics, active design and analysis
                              # (make_restart_figures.py generates Paper 3 figures)
runs/                       # JSON and log results from the inverse experiments
results/analysis/           # compact CSV/JSON/PDF analysis outputs
figures/                    # vector figures used in the identifiability paper
forward_release/            # self-contained Paper 1 forward benchmark archive
                            # (code, tools, per-seed JSON logs; zipped)
docs/REPRODUCING.md         # commands and environment notes
docs/GITHUB_ZENODO.md       # GitHub release + Zenodo DOI steps
```

Large checkpoints (`*.pt`) and virtual environments are intentionally not committed.
The inverse scripts can be run from `code/inverse/` with the JSON logs in `runs/`.

## Environment

Python 3.13, PyTorch 2.6 with CUDA 12.6, NumPy, SciPy, Matplotlib and tqdm. See
`requirements.txt` for the minimal package set.

The inverse experiments were run on an NVIDIA GeForce RTX 4060 Laptop GPU. For
the damped-convection / multi-parameter experiments, set
`CUDA_LAUNCH_BLOCKING=1` to avoid intermittent CUDA illegal-instruction errors.
Wall-clock numbers are only comparable within the same machine and CUDA setting.

## Selected commands

From the repository root (`code_release/`):

```powershell
# reaction inverse
python code/inverse/run_1d_reaction_inverse.py --iters 500 --seed 1 --data-seed 1 `
  --n-obs 10 --k 3 --json-out runs/reaction_demo.json --save runs/reaction_demo.pt

# convection inverse
python code/inverse/run_1d_convection_inverse.py --iters 500 --seed 3 --data-seed 3 `
  --n-obs 20 --k 5 --json-out runs/convection_demo.json --save runs/convection_demo.pt

# damped convection (two parameters: beta, gamma)
$env:CUDA_LAUNCH_BLOCKING='1'
python code/inverse/run_1d_damped_convection_inverse.py --iters 500 --seed 0 --data-seed 0 `
  --n-obs 20 --k 5 --json-out runs/damped_demo.json --save runs/damped_demo.pt
```

Additional commands and the full B experiment queue are in
`docs/REPRODUCING.md` and `code/inverse/run_B_damped_matrix.ps1`.

## Results and scope

- `runs/` contains the JSON summaries and logs for the reverse experiments,
  including the damped-convection 500-step, noise and D-optimal runs.
- `results/analysis/` contains the compact identifiability table, Fisher-matrix
  design metrics and the generated figure data.
- The 500-step damped-convection check uses two seeds; the 1%/5% noise sweep
  uses 100 steps and five seeds.  The noise failures are reported as a
  budget/noise boundary, not as a 500-step conclusion.

## Citation

This repository is archived on Zenodo under the concept DOI
<https://doi.org/10.5281/zenodo.25230245>; cite the version record
corresponding to release `v1.1.0` (the current version DOI is listed on the
Zenodo record and in the GitHub release notes).  A suggested paper statement
is:

```text
The code and data are available at https://github.com/xuejiahui47-spec/inverse-pinn-reliability
(tag v1.1.0) and archived at the Zenodo version DOI.
```

Author metadata: Jiahui Xue, Xiamen University (ORCID:
<https://orcid.org/0009-0008-2008-2564>).

## License

MIT for code; see `LICENSE`.  If the data/results are released under a
different license, update `LICENSE` and the citation metadata before publishing.
