"""Tune D2 so that mu = 0 sits in the centre gap (normalised 0.1039) between Kronrod nodes 0 and 0.2078 of its
uniform panel, with larger D and delta so that K15 - G7 stays below tol."""
import os, sys, numpy as np, math, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_prior_mode import make, run
from bottomless.oracle import Oracle, _LogPost

def pos(D1, D2, delta, thr):
    inst, a1, a2 = make(D1, D2, delta, thr)
    X = np.zeros((1, 3))
    o = Oracle(inst)
    lp = _LogPost(inst, inst.latents_from_features(X))
    lo, hi, m, info = o._locate(lp)
    p = (hi[0] - lo[0]) / 32
    t = (0 - lo[0]) / p
    k = math.floor(t)
    return -1 + 2 * (t - k), k, p

for D1, delta in ((2600.0, 8.0), (3000.0, 8.0), (3000.0, 6.0)):
    thr = 1000.0
    # secant on D2 near the value that puts 0 at normalised 0.1039 in panel 15
    target = 0.1039
    D2 = 15.552 * (D1 + 2) / (32 - 15.552)
    for it in range(6):
        x, k, p = pos(D1, D2, delta, thr)
        if k != 15:
            print("panel index", k)
        x_abs = (x - target) * p / 2  # how far 0 is past the target point, in z
        # moving D2 by dD shifts lo by -dD and p by dD/32: position of 0 relative moves ~ dD (1 - t/32)
        D2 = D2 - x_abs / (1 - (k + 0.55) / 32)
    x, k, p = pos(D1, D2, delta, thr)
    P, T, err, w = run(D1, D2, delta=delta, thr=thr)
    print(f"D1={D1} D2={D2:.4f} delta={delta} pos={x:.4f} panel width={p:.2f} P={P} T={T} |dP|={abs(P[0]-T[0]):.3e} err={err:.3e} warnings={w}")
