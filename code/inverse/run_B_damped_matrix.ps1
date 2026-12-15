# Option B experiment queue for the damped-convection benchmark.
$ErrorActionPreference = 'Stop'
$py = 'python'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = Split-Path -Parent (Split-Path -Parent $scriptDir)
Set-Location $scriptDir

# CUDA_LAUNCH_BLOCKING avoids the intermittent illegal-instruction error.
$env:CUDA_LAUNCH_BLOCKING = '1'

# 1) 500-step main validation, two seeds.
foreach ($s in 0,1) {
    & $py run_1d_damped_convection_inverse.py --iters 500 --seed $s --data-seed $s --n-obs 20 --k 5 --json-out "$repo\runs\inv_conv_damped_k5_s${s}_p500.json" --save "$repo\runs\inv_conv_damped_k5_s${s}_p500.pt"
}

# 2) 100-step noise sweep, five seeds at 1% and 5% noise.
foreach ($n in 1,5) {
    foreach ($s in 0..4) {
        & $py run_1d_damped_convection_inverse.py --iters 100 --seed $s --data-seed $s --n-obs 20 --k 5 --noise $n --json-out "$repo\runs\inv_conv_damped_k5_s${s}_noise${n}_p100.json"
    }
}

# 3) D-optimal vs random sensor augmentation, two seeds.
foreach ($s in 0,1) {
    foreach ($sel in 'dopt','random') {
        & $py run_1d_damped_convection_active.py --base-seed $s --iters 100 --selection $sel --json-out "$repo\runs\inv_conv_damped_active_${sel}_s${s}_p100.json"
    }
}
