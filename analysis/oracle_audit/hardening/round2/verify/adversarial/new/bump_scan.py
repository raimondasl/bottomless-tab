"""hidden_bump.py with few pairs (N = 1..5, generator-sized child counts up to 10) and many bump positions across the
hull boundary (inside, in the padded cell, just outside), both bump widths inside one cell and straddling a grid point,
and r0 a just under 1 nat per child. Closed-form truth. Reports silent rows (|dP| > 1e-8, err <= 1e-8) and the
largest unflagged |dP| per N, to see how many children the hidden-bump gap needs."""
import sys, os, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_bump import make, truth
from bottomless.oracle import Oracle

for N in (1, 2, 3, 5, 10, 15, 20, 24, 26):
    worst, sil, n = 0.0, 0, 0
    for start in np.arange(7.0, 9.6, 0.013):
        for width in (0.004, 0.02, 0.05):
            z1, z2 = float(start), float(start + width)
            for r0, ra in ((20.0, 0.99), (3.0, 0.99), (1.0, 0.45)):
                inst, x, g = make(N, z1, z2, r0=r0, ra=ra, thr=(0.5, 8.0, 9.0))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    P, err = Oracle(inst).class_probs(x)
                T, wb = truth(N, g, z1, z2, inst.thresholds)
                d = float(np.abs(P[0] - T).max())
                n += 1
                if err[0] <= 1e-8:
                    worst = max(worst, d)
                    sil += d > 1e-8
    print(f"N={N} pairs ({2 * N} children): rows={n} SILENT(>1e-8)={sil} worst unflagged |dP|={worst:.2e}", flush=True)
