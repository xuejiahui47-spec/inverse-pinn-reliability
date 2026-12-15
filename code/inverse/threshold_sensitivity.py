"""Threshold sensitivity for the relative sensitivity rule."""
from __future__ import annotations

import numpy as np

reaction = np.array([0.911, 0.176, 1.316, 1.587, 1.092])
conv = np.array([1.624, 0.507, 1.422, 1.509, 0.870])
heat = np.array([0.952, 0.954, 0.954])
reaction_fail = np.array([False, True, False, False, False])
conv_fail = np.array([False, False, False, True, False])

print("tau  reaction_FP  convection_FP  2D_FP  reaction_failure_flagged  conv_failure_low")
for tau in (0.3, 0.4, 0.5, 0.6, 0.7):
    print(
        f"{tau:.1f}  {int(np.sum(reaction[~reaction_fail] < tau)):11d}"
        f"  {int(np.sum(conv[~conv_fail] < tau)):13d}"
        f"  {int(np.sum(heat < tau)):5d}"
        f"  {str(bool(reaction[1] < tau)):24s}"
        f"  {str(bool(conv[3] < tau))}"
    )
