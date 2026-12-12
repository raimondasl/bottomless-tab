"""Independent check of the hidden-bump truth: log posterior written out from the card's own mechanisms
(Mechanism.__call__, the sampler path) and scipy.stats densities, integrated with scipy quad split at z1, z2 and the
threshold (the likelihood is piecewise constant away from 1e-11 of z1, z2); plus the oracle's internals for the row."""
import math, sys, os, warnings
import numpy as np
from scipy import integrate, stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_bump import make, truth
from bottomless.oracle import Oracle, _LogPost

for N, z1, z2 in ((27, 9.005, 9.055), (35, 9.49, 9.53), (48, 9.005, 9.055)):
    inst, x, g = make(N, z1, z2)
    kids = inst.children(1)
    xc = x[0, 1:]
    def logpost(z):
        out = stats.norm.logpdf(z, 0.0, 1.0)
        for col, c in enumerate(kids):
            f = float(inst.nodes[c].mechanism(np.array([[z]]))[0])
            out += stats.norm.logpdf(xc[col] - f, 0.0, 1.0)
        return out
    ref = logpost(0.0)
    f = lambda z: math.exp(logpost(z) - ref)
    thr = inst.thresholds[0]
    cuts = [-14.0, thr, z1, z2, 14.0]
    parts = [integrate.quad(f, a, b, limit=500, epsabs=0.0, epsrel=1e-12)[0] for a, b in zip(cuts[:-1], cuts[1:])]
    P0 = parts[0] / sum(parts)
    T, wb = truth(N, g, z1, z2, inst.thresholds)
    o = Oracle(inst)
    lp = _LogPost(inst, inst.latents_from_features(x))
    lo, hi, m, info = o._locate(lp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = o.class_probs(x)
    print(f"N={N} [{z1},{z2}]: log post rel. to z=0 at 8.94 {logpost(8.94)-ref:.2f}, 9.0 {logpost(9.0)-ref:.2f}, "
          f"9.06 {logpost(9.06)-ref:.2f}, bump middle {logpost(0.5*(z1+z2))-ref:.2f}; quad P0={P0:.12f} closed form {T[0]:.12f} "
          f"|quad-closed|={abs(P0-T[0]):.1e}; oracle P0={P[0,0]:.12f} err={err[0]:.1e}; oracle mass interval [{lo[0]:.3f}, {hi[0]:.3f}], "
          f"grid max m - lmax={m[0]-lp.lmax:.1f}, flagged={bool(info['flagged'][0])}")
