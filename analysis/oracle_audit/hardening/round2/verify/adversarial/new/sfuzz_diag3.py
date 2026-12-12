# sfuzz_diag2 with a +-100 prior-sd window
"""Second truth for a sharp_fuzz row: scipy quad over the posterior split at every root (found on a 2e7-point grid
of the mass region), every unit centre +- 2^k/|W|, the thresholds and mu; plus the reference oracle. Usage: seed row"""
import math
import os
import sys
import warnings

import numpy as np
from scipy import integrate, optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
import sharp_fuzz as sf  # noqa: E402
from reference_oracle import ReferenceOracle  # noqa: E402

from bottomless.oracle import Oracle  # noqa: E402

seed, row = int(sys.argv[1]), int(sys.argv[2])
inst, r = sf.rcard(seed)
Z = sf.rows_for(inst, r)
X = inst.observe(Z)
z = Z[row]
R = sf.Row(inst, z)
sd = R.prior.sd
a, b = R.mu - 100 * sd, R.mu + 100 * sd
g = np.linspace(a, b, 20_000_001)
roots = []
for k, (mech, _, xc, nz) in enumerate(R.ch):
    if nz.family != "laplace":
        continue
    rr = xc - R.f(k, g)
    idx = np.flatnonzero(np.sign(rr[:-1]) * np.sign(rr[1:]) < 0)
    fn = lambda zz, k=k, xc=xc: xc - float(R.f(k, np.array([zz]))[0])  # noqa: E731
    roots += [optimize.brentq(fn, g[i], g[i + 1], xtol=1e-300, rtol=1e-15) for i in idx]
print("roots", np.round(roots, 10).tolist())
lpg = R.lp(g[::50])
top = lpg.max()
pts = [R.mu] + list(inst.thresholds) + roots
for mech, *_ in R.ch:
    cs, ws = sf.unit_centres(mech, z)
    for c, w in zip(cs, ws):
        pts += [c + s * 2.0 ** e / w for s in (-1, 1) for e in range(-3, 9)] + [c]
cuts = np.unique(np.clip([a, b] + pts, a, b))
f = lambda zz: math.exp(float(R.lp(np.array([zz]))[0]) - top)  # noqa: E731
parts = np.array([integrate.quad(f, e0, e1, limit=500, epsabs=0.0, epsrel=1e-13)[0] for e0, e1 in zip(cuts[:-1], cuts[1:])])
cls = np.searchsorted(np.asarray(inst.thresholds), 0.5 * (cuts[:-1] + cuts[1:]))
Pq = np.array([parts[cls == c].sum() for c in range(inst.n_classes)]) / parts.sum()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = Oracle(inst).class_probs(X[row:row + 1])
T = sf.truth(inst, z)
try:
    q = ReferenceOracle(inst).quadrature(X[row:row + 1])
    Pr = q["P"][0]
except Exception as e:  # noqa: BLE001
    Pr = f"raised {type(e).__name__}"
print("production", P[0], "err", err[0])
print("quad truth", Pq, "|prod - quad|", np.abs(P[0] - Pq).max())
print("GL truth  ", T, "|GL - quad|", np.abs(T - Pq).max())
print("reference ", Pr)
