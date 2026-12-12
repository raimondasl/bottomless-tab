"""Precision floor, continued. (a) prior-dominated rows with |MU| / S large (as precision_floor.py, invalid threshold
sets skipped); (b) a strongly informative linear child x_c = w z + N(0, 1) with mu = 0.5, S = 1: the posterior sd is
~1/w and the mode sits where the child's residual is ~0, so the floor's slope terms vanish at zmax while every node is
rounded to ulp(z) and the residual w z is rounded to ulp(w z). SCM rows of each card. Truth closed form (fractions)."""
import math, sys, os, warnings
from fractions import Fraction as F
import numpy as np
from scipy.special import ndtr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_floor import make, truth
from bottomless.oracle import Oracle, OracleError, checked_class_probs

def run(MU, S, offs, wc, n=8, seed=1):
    try:
        inst = make(MU, S, offs, wc)
    except ValueError:
        return None
    rng = np.random.default_rng(seed)
    zs = MU + S * rng.standard_normal(n)
    xc = wc * zs + rng.standard_normal(n)
    X = np.column_stack([np.zeros(n), xc])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(X)
    T = np.array([truth(inst, MU, S, xc[i], wc, 1.0) for i in range(n)])
    d = np.abs(P - T).max(axis=1)
    fl = ~(err <= 1e-8)
    try:
        checked_class_probs(inst, X); st = "accepts"
    except OracleError as e:
        st = f"raises on {e.rows.size} rows"
    return d, err, fl, st, P, T

worst = (0, "")
print("(a) prior-dominated rows, child uninformative (w = 0)")
for S in (1.0, 1e-3, 1e-6):
    for ratio in (1e10, 1e11, 1e12, 3e12, 1e13, 1e14):
        MU = ratio * S
        for offs in ((0.3 * S,), (1e-7 * S, 0.7 * S), (-0.5 * S, 1e-3 * S), (2e-3 * S,)):
            out = run(MU, S, offs, 0.0)
            if out is None:
                continue
            d, err, fl, st, P, T = out
            sil = (d > 1e-8) & ~fl
            k = int(np.argmax(np.where(fl, -1, d)))
            msg = (f"  S={S:g} MU={MU:g} (|MU|/S={ratio:g}) thr offsets/S={[o / S for o in offs]}: flagged {fl.sum()}/8, "
                   f"SILENT(>1e-8) {sil.sum()}/8, worst unflagged |dP|={d[k]:.2e} (err {err[k]:.1e}); checked_class_probs {st}")
            print(msg, flush=True)
            if sil.any() and d[sil].max() > worst[0]:
                worst = (d[sil].max(), msg)
print("(b) informative linear child x_c = w z + N(0,1), mu = 0.5, S = 1, thresholds at 0.5 + offsets")
for wc in (1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12):
    for offs in ((0.3,), (0.0, 0.7), (-0.5, 1e-3)):
        out = run(0.5, 1.0, offs, wc)
        if out is None:
            continue
        d, err, fl, st, P, T = out
        # thresholds far from the posterior give trivial P; report the rows anyway
        sil = (d > 1e-8) & ~fl
        k = int(np.argmax(np.where(fl, -1, d)))
        msg = (f"  w={wc:g} thr={[0.5 + o for o in offs]}: flagged {fl.sum()}/8, SILENT(>1e-8) {sil.sum()}/8, "
               f"worst unflagged |dP|={d[k]:.2e} (err {err[k]:.1e}, P={np.round(P[k], 10)}, truth={np.round(T[k], 10)}); checked_class_probs {st}")
        print(msg, flush=True)
        if sil.any() and d[sil].max() > worst[0]:
            worst = (d[sil].max(), msg)
print("WORST SILENT:", worst)
