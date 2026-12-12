"""The sub-tv_frac step at the generator's sharpness floor (sd / max|f'| = 0.05, i.e. max slope 20 sd per unit of z):
b = 20 sd / A. Also 4x and 20x above the floor. Fine scan of the step position (121 positions over 1.2 units)."""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step_feature import make, truth
from bottomless.oracle import Oracle
for floor_mult in (1.0, 4.0, 20.0):
    for prior_fam in ("gaussian", "laplace"):
        for a in (0.5, 0.99):
            for r in (0.0, 2.0, 4.0, 6.0):
                A = a / 2; b = 20.0 / A / floor_mult  # sd_c = 1
                worst = (0, None); ns = nf = 0
                for c in np.linspace(0.3, 1.5, 121):
                    inst = make(A, b, c, prior_fam=prior_fam)
                    X = np.array([[0.0, r]])
                    with warnings.catch_warnings(record=True) as wl:
                        warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore"); T = truth(inst, A, b, c, r, 1.0, (-1.5, 2.5), 2.0, prior_fam)
                    d = float(np.abs(P[0] - T).max()); fl = (not np.isfinite(err[0])) or bool(wl)
                    if d > 1e-9 and d > err[0] and not fl:
                        ns += 1
                        if d > worst[0]: worst = (d, (c, err[0]))
                    nf += fl
                print(f"sharpness {0.05*floor_mult:.2f} (b={b:.1f}) {prior_fam} a={a} r={r}: 121 positions, silent={ns}, flagged={nf}"
                      + (f", worst silent |dP|={worst[0]:.1e} (c={worst[1][0]:.3f}, err={worst[1][1]:.1e})" if ns else ""), flush=True)
