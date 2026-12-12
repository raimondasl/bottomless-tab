"""Check the unit_shift rows: (1) the oracle against a graded truth that uses the oracle's own rounded offset (so
integration error is isolated), (2) against the exact-offset truth with two grading resolutions, (3) the round-off
estimate's inputs (quantile nodes, peak density, slope of the unit there)."""
import sys
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, _LogPost
from bottomless.scm import Instance, Node

W = float(sys.argv[1])
rows = [int(x) for x in sys.argv[2].split(",")]
n = 64
a, s, thr = 1.0, 0.3, 0.0
nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
         Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [thr], [0, 2, 3])
S = inst.sample(n, np.random.default_rng(12345))
GL_X, GL_W = np.polynomial.legendre.leggauss(20)


def graded(off, xc, panels):
    zs = -off / W
    logf = lambda z: -0.5 * z * z - 0.5 * ((xc - a * np.tanh(W * z + off)) / s) ** 2  # noqa: E731
    lo, hi = -14.0, 14.0
    pts = [lo, hi, thr, zs]
    k = 1.0 / (4 * W)
    while k < hi - lo:
        pts += [zs - k, zs + k]
        k *= 2
    pts = np.unique(np.clip(pts, lo, hi))
    A, B = pts[:-1], pts[1:]
    e = np.linspace(0, 1, panels + 1)
    pa = (A[:, None] + (B - A)[:, None] * e[:-1]).ravel()
    pb = (A[:, None] + (B - A)[:, None] * e[1:]).ravel()
    z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
    lw = logf(z) + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)
    below = (0.5 * (pa + pb)) < thr
    return float(np.exp(logsumexp(lw[below]) - logsumexp(lw)))


o = Oracle(inst)
X = S.X[rows]
P, err = o.class_probs(X)
# capture the round-off inputs
cap = {}
orig = Oracle._round_off


def spy(lp, z, dens):
    cap.setdefault("z", []).append(z.copy())
    cap["dens"] = dens.copy()
    return orig(lp, z, dens)


Oracle._round_off = staticmethod(spy)
o.class_probs(X)
Oracle._round_off = staticmethod(orig)
for k, i in enumerate(rows):
    x2, xc = S.X[i, 1], S.X[i, 2]
    off_exact = float(Fraction(x2) * Fraction(0.1) - Fraction(10) ** 12)
    off_oracle = float(np.float64(x2) * 0.1 - 1e12)
    t8, t16 = graded(off_exact, xc, 8), graded(off_exact, xc, 16)
    to = graded(off_oracle, xc, 8)
    zq = [c[k] for c in cap["z"]]
    pre = [W * z + off_oracle for z in zq]
    print(f"row {i}: P0 {P[k,0]:.13f} err {err[k]:.2e}")
    print(f"   truth(exact offset) {t8:.13f} / {t16:.13f} (8 vs 16 panels)  |dP| {abs(P[k,0]-t8):.2e}")
    print(f"   oracle-model truth (rounded offset) {to:.13f}  |dP| {abs(P[k,0]-to):.2e}")
    print(f"   z* {-off_exact/W:+.6f} transition shift {(off_exact-off_oracle)/W:+.2e} xc {xc:+.4f}")
    print(f"   quantile nodes {zq}  sech^2 there {[1-np.tanh(p)**2 for p in pre]}  dens {cap['dens'][k]:.3g}")
