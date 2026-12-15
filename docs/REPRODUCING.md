# Reproducing the inverse experiments

Run commands from the repository root (`code_release/`).  The scripts import
their local `model/` and `util.py` modules from `code/inverse/`.

## Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For CUDA experiments, verify:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Set `CUDA_LAUNCH_BLOCKING=1` for the damped-convection and multi-parameter
experiments.  Do not compare wall-clock times across machines.

## Scalar inverse benchmarks

```powershell
# reaction, 10 observations, failure seed 1
python code/inverse/run_1d_reaction_inverse.py --iters 500 --seed 1 --data-seed 1 `
  --n-obs 10 --k 3 --json-out runs/reaction_s1.json

# convection, 20 observations, failure seed 3
python code/inverse/run_1d_convection_inverse.py --iters 500 --seed 3 --data-seed 3 `
  --n-obs 20 --k 5 --json-out runs/convection_s3.json
```

The action/diagnostic scripts:

```powershell
python code/inverse/relative_sensitivity.py
python code/inverse/identifiability_analysis.py
python code/inverse/make_identifiability_figure.py
```

`relative_sensitivity.py` and `identifiability_analysis.py` read JSON files
from `runs/` using the names produced by the experiment matrix.

## Damped convection (two parameters)

```powershell
$env:CUDA_LAUNCH_BLOCKING='1'
python code/inverse/run_1d_damped_convection_inverse.py --iters 500 --seed 0 --data-seed 0 `
  --n-obs 20 --k 5 --json-out runs/inv_conv_damped_k5_s0_p500.json `
  --save runs/inv_conv_damped_k5_s0_p500.pt
```

The D-optimal design and active comparison:

```powershell
python code/inverse/damped_optimal_design.py
python code/inverse/run_1d_damped_convection_active.py --base-seed 0 --iters 100 `
  --selection dopt --json-out runs/inv_conv_damped_active_dopt_s0_p100.json
python code/inverse/run_1d_damped_convection_active.py --base-seed 0 --iters 100 `
  --selection random --json-out runs/inv_conv_damped_active_random_s0_p100.json
```

The full queue used for the paper is in
`code/inverse/run_B_damped_matrix.ps1`.  On Windows PowerShell, run it after
activating the environment; it locates the repository root and writes to
`runs/` there.

## Interpretation notes

- 500-step damped-convection validation uses seeds 0 and 1.
- The 1%/5% noise sweep uses 100 steps and five seeds.  All five seeds fail at
  both noise levels; this is a budget/noise boundary, not a 500-step conclusion.
- D-optimal and random 100-step retraining are both accurate in the clean
  regime; the design difference is visible in Fisher-matrix metrics.
- The `F_eff` Hessian-vector-product pilot is exploratory and is not used for
  the paper's main numerical tables.
