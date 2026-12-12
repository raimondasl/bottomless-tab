"""Broader scan of the three-root construction: how large can the silent error get?"""
import math, sys, os, warnings
import numpy as np
from scipy import optimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from three_roots import make, f_of, roots, truth
from bottomless.oracle import Oracle, _LogPost
worst_all = (0, None)
for sd_c in (1.0, 3.0, 6.0):
    for A, w in ((0.02, 0.004), (0.05, 0.01), (0.1, 0.02)):
        inst = make(A=A, w=w, sd_c=sd_c)
        zm = optimize.minimize_scalar(lambda z: -float(f_of(inst, np.array([z]))[0]), bounds=(-3 * w, 0), method="bounded",
                                      options={"xatol": 1e-14}).x
        fmax = float(f_of(inst, np.array([zm]))[0])
        for delta in (5e-5, 1e-4, 2e-4, 4e-4):
            xc = fmax - delta
            rts = roots(inst, xc, zm - 5 * w, zm + 5 * A + 10 * w)
            mus = np.linspace(-1.0, 1.0, 121)
            X = np.column_stack([mus, np.full(mus.size, xc)])
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
            T = np.array([truth(inst, mu, xc, rts) for mu in mus])
            d = np.abs(P[:, 0] - T)
            silent = (d > 1e-9) & (d > err) & np.isfinite(err)
            flagged = ~np.isfinite(err)
            i = int(np.argmax(np.where(silent, d, 0)))
            msg = f" worst silent |dP|={d[i]:.2e} (err {err[i]:.1e}, mu {mus[i]:+.3f}, P0 {P[i,0]:.10f} vs {T[i]:.10f})" if silent.any() else ""
            print(f"sd_c={sd_c} A={A} w={w} delta={delta:.0e} gap={rts[1]-rts[0]:.1e}: 121 rows, flagged={flagged.sum()}, "
                  f"silent={silent.sum()}, silent>1e-8={(silent & (d > 1e-8)).sum()}, batch warning={'yes' if wl else 'no'};{msg}", flush=True)
            if silent.any() and d[i] > worst_all[0]:
                worst_all = (d[i], (sd_c, A, w, delta, mus[i]))
print("worst silent overall", worst_all)
