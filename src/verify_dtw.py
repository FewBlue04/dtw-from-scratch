"""Check our from-scratch DTW against the tslearn library implementation.

Success criterion (from the proposal): our distances agree with tslearn
within 1e-6 on 100 random pairs, both unconstrained and with a
Sakoe-Chiba window.

Expects src/dtw.py to define:
    dtw_distance(a, b, window=None) -> float
where `window` is the Sakoe-Chiba radius in time steps (None = no limit),
and the returned value is sqrt(D(n, m)) as in the proposal.

Usage:
    python src/verify_dtw.py
"""

import numpy as np
from tslearn.metrics import dtw as tslearn_dtw

from data import load
from dtw import dtw_distance

N_PAIRS = 100
rng = np.random.default_rng(0)

for name in ["UWaveGestureLibraryX", "ItalyPowerDemand"]:
    X_tr, _, X_te, _ = load(name)
    X = np.vstack([X_tr, X_te])
    length = X.shape[1]

    # None = unconstrained; the others are windows of 5% and 10% of the length.
    for window in [None, round(0.05 * length), round(0.10 * length)]:
        worst = 0.0
        for _ in range(N_PAIRS):
            i, j = rng.choice(len(X), size=2, replace=False)
            ours = dtw_distance(X[i], X[j], window)
            if window is None:
                ref = tslearn_dtw(X[i], X[j])
            else:
                ref = tslearn_dtw(X[i], X[j], global_constraint="sakoe_chiba",
                                  sakoe_chiba_radius=window)
            worst = max(worst, abs(ours - ref))
        status = "PASS" if worst < 1e-6 else "FAIL"
        print(f"{status}  {name:22s} window={str(window):5s} "
              f"max |ours - tslearn| over {N_PAIRS} pairs = {worst:.2e}")
