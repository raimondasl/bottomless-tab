"""Truth for a sharp_fuzz row whose only child is a product (quadratic) with a narrow Gaussian likelihood: the
residual's roots are found from the quadratic directly, and scipy quad integrates pieces split at each root
+- k x (noise sd / |f'(root)|), the thresholds and mu, over mu +- 100 prior sds. Usage: seed row"""
import math
import os
import sys
import warnings

import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sharp_fuzz as sf  # noqa: E402

from bottomless.oracle import Oracle  # noqa: E402

seed, row = int(sys.argv[1]), int(sys.argv[2])
inst, r = sf.rcard(seed)
Z = sf.rows_for(inst, r)
X = inst.observe(Z)
z = Z[row]
R = sf.Row(inst, z)
print("child params", [(inst.nodes[c].mechanism.kind, inst.nodes[c].mechanism.params, inst.nodes[c].noise) for c in range(3, inst.d)])
pts = [R.mu] + list(inst.thresholds)
for k, (mech, cop, xc, nz) in enumerate(R.ch):
    if mech.kind != "product":
        continue
    p = mech.params
    C = sum(float(q) for i, j, q in p["pairs"] if i == 0 and j == 0)
    B = float(p["w"][0]) + sum(float(q) * cop for i, j, q in p["pairs"] if (i == 0) != (j == 0))
    A0 = float(p["b"]) + float(p["w"][1]) * cop + sum(float(q) * cop * cop for i, j, q in p["pairs"] if i == 1 and j == 1)
    # residual xc - (A0 + B z + C z^2) = 0
    disc = B * B - 4 * C * (A0 - xc)
    print(f"child {k}: f = {A0:.6g} + {B:.6g} z + {C:.6g} z^2, observed {xc:.6g}; discriminant {disc:.6g}")
    if disc > 0:
        for s in (-1, 1):
            rt = (-B + s * math.sqrt(disc)) / (2 * C)
            slope = abs(B + 2 * C * rt)
            w = nz.sd / slope
            print(f"   root {rt:.9f}, |f'| {slope:.4g}, likelihood width {w:.3g}")
            pts += [rt] + [rt + sg * m * w for sg in (-1, 1) for m in (0.5, 1, 2, 4, 8, 16, 40, 100)]
sd = R.prior.sd
a, b = R.mu - 100 * sd, R.mu + 100 * sd
cuts = np.unique(np.clip([a, b] + pts, a, b))
mid = 0.5 * (cuts[1:] + cuts[:-1])
top = float(np.max(R.lp(np.concatenate([cuts, mid]))))
f = lambda zz: math.exp(float(R.lp(np.array([zz]))[0]) - top)  # noqa: E731
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    parts = np.array([integrate.quad(f, e0, e1, limit=1000, epsabs=0.0, epsrel=1e-13)[0] for e0, e1 in zip(cuts[:-1], cuts[1:])])
    P, err = Oracle(inst).class_probs(X[row:row + 1])
cls = np.searchsorted(np.asarray(inst.thresholds), mid)
Pq = np.array([parts[cls == c].sum() for c in range(inst.n_classes)]) / parts.sum()
print("production", P[0], "err", err[0])
print("quad truth (split at roots)", Pq, "|prod - quad|", np.abs(P[0] - Pq).max())
print("sharp_fuzz GL truth", sf.truth(inst, z))
