"""Compare the oracle against the float data generator's own likelihood: evaluate the child's mean with
Mechanism.__call__ (exactly what Instance.sample uses, on [z, x2]) on a very fine grid around the transition, and
integrate. Also report where the generator's float transition sits relative to the exact and the oracle offset."""
import sys
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node

W = float(sys.argv[1])
rows = [int(x) for x in sys.argv[2].split(",")]
a, s, thr = 1.0, 0.3, 0.0
nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
         Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [thr], [0, 2, 3])
S = inst.sample(64, np.random.default_rng(12345))
mech = inst.nodes[3].mechanism
P, err = Oracle(inst).class_probs(S.X[rows])
for k, i in enumerate(rows):
    x2, xc = S.X[i, 1], S.X[i, 2]
    off_exact = float(Fraction(x2) * Fraction(0.1) - Fraction(10) ** 12)
    zs = -off_exact / W
    # fine midpoint rule: 4e6 cells over the transition zone +-40/W, coarse GL elsewhere (smooth there)
    h = 80.0 / W / 4_000_000
    zc = zs - 40.0 / W + h * (np.arange(4_000_000) + 0.5)
    f = np.empty_like(zc)
    for b0 in range(0, zc.size, 200_000):
        zz = zc[b0:b0 + 200_000]
        Pm = np.column_stack([zz, np.full(zz.size, x2)])
        f[b0:b0 + 200_000] = mech(Pm)
    lw_mid = -0.5 * zc * zc - 0.5 * ((xc - f) / s) ** 2 + np.log(h)
    # outside the zone the unit is saturated (|tanh| = 1 to round-off); integrate the rest with fine GL
    GL_X, GL_W = np.polynomial.legendre.leggauss(40)
    parts_lw, parts_below = [lw_mid], [zc < thr]
    for lo, hi, sign in ((-14.0, zs - 40.0 / W, -1.0), (zs + 40.0 / W, 14.0, 1.0)):
        e = np.linspace(lo, hi, 2001)
        pa, pb = e[:-1], e[1:]
        z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
        fz = a * np.tanh(W * z + off_exact)
        lw = -0.5 * z * z - 0.5 * ((xc - fz) / s) ** 2 + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)
        parts_lw.append(lw.ravel())
        parts_below.append(np.repeat(0.5 * (pa + pb) < thr, GL_X.size))
    lw = np.concatenate(parts_lw)
    below = np.concatenate(parts_below)
    Tgen = float(np.exp(logsumexp(lw[below]) - logsumexp(lw)))
    # where does the generator put the transition? the z where its pre-activation changes sign
    zz = zs + np.linspace(-2e-6, 2e-6, 4001) * (100.0 / W)
    pre = np.column_stack([zz, np.full(zz.size, x2)]) @ np.asarray(mech.params["w"], float) + mech.params["b"]
    zgen = zz[np.argmax(pre > 0)] if (pre > 0).any() else np.nan
    off_or = float(np.float64(x2) * 0.1 - 1e12)
    print(f"row {i}: oracle P0 {P[k,0]:.12f}  float-generator truth {Tgen:.12f}  |dP| {abs(P[k,0]-Tgen):.2e}  err {err[k]:.2e}")
    print(f"   transition: exact {zs:+.10f}  oracle {-off_or/W:+.10f}  generator (pre > 0 first) {zgen:+.10f}")
