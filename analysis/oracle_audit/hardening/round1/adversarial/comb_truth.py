"""Truth for the comb (square-wave child) row: f is piecewise constant between the 400 transitions (width 1e-15),
so the posterior mass is a sum of closed-form Gaussian integrals."""
import os, sys, warnings, math
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "comb_row.py")).read().split("rng = np.random.default_rng(5)")[0]
exec(src)
from bottomless.oracle import Oracle
for z0, xprime, z2, off in ((0.4, 1.0, 0.3, 0.5), (-0.7, 0.97, -1.2, 0.0), (1.1, 1.02, 2.0, -0.8)):
    z = np.array([z0, xprime, z2, 0.0])
    z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + off
    X = inst.observe(z[None, :])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
    mu, sdy = 0.5 * z0, 1.0
    t = np.sort(cprime - 100.0 * xprime)  # transition points in z
    edges = np.concatenate([[-np.inf], t, [np.inf]])
    vs = v[np.argsort(cprime - 100.0 * xprime)]
    thr = inst.thresholds[0]
    m0 = m1 = 0.0
    for k in range(len(edges) - 1):
        f = vs[:k].sum() - vs[k:].sum()  # units with transitions below the segment are +1, the rest -1
        lik = norm.pdf(z[3] - f)
        a, b = edges[k], edges[k + 1]
        lo_mass = norm.cdf(min(b, thr), mu, sdy) - norm.cdf(a, mu, sdy) if a < thr else 0.0
        hi_mass = norm.cdf(b, mu, sdy) - norm.cdf(max(a, thr), mu, sdy) if b > thr else 0.0
        m0 += lik * max(lo_mass, 0.0); m1 += lik * max(hi_mass, 0.0)
    T = np.array([m0, m1]) / (m0 + m1)
    print(f"x'={xprime} z_y={z2} offset={off}: oracle P={P[0]} err={err[0]:.1e} warnings={len(wl)} | closed form {T} | |dP|={np.abs(P[0]-T).max():.1e}", flush=True)
