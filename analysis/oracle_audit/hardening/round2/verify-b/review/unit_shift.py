"""Probe: round-off in a sharp unit's pre-activation shifts its transition, and the round-off estimate (taken at the
posterior's 1%/99% quantile nodes, where a sharp unit is saturated) does not see it.

Card (passes Instance.validate): target y ~ N(0,1); a co-parent x2 = 1e13 + N(0, 10); one Gaussian child
c = a tanh(W y + 0.1 x2 - 1e12) + N(0, s). On SCM rows 0.1 x2 - 1e12 ~ N(0, 1), so the transition sits at
z* ~ N(0, 1/W^2), inside the posterior's bulk. The oracle computes the offset as fl(x2 * 0.1) - 1e12, which is off by
up to ulp(1e12)/2 = 6e-5, so the transition moves by up to 6e-5 / W.

Truth: the same density with the offset computed exactly (Fraction), integrated by composite Gauss-Legendre graded
around the transition (float64 is enough once the offset is exact: W z + offset is O(100)).
Usage: uv run python unit_shift.py W n
"""
import sys
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node

W = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
a, s, thr = 1.0, 0.3, 0.0

nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
         Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [thr], [0, 2, 3])
inst.validate()
rng = np.random.default_rng(12345)
S = inst.sample(n, rng)
P, err = Oracle(inst).class_probs(S.X)

GL_X, GL_W = np.polynomial.legendre.leggauss(20)


def truth(x2, xc):
    off = float(Fraction(x2) * Fraction(0.1) - Fraction(10) ** 12)  # exact offset, rounded once at O(1)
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
    e = np.linspace(0, 1, 9)
    pa = (A[:, None] + (B - A)[:, None] * e[:-1]).ravel()
    pb = (A[:, None] + (B - A)[:, None] * e[1:]).ravel()
    z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
    lw = logf(z) + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)
    below = (0.5 * (pa + pb)) < thr
    return float(np.exp(logsumexp(lw[below]) - logsumexp(lw))), off, float(Fraction(x2) * Fraction(0.1) - Fraction(10) ** 12 - Fraction(np.float64(x2) * 0.1 - 1e12))


worst = (0, None)
silent = 0
for i in range(n):
    x2, xc = S.X[i, 1], S.X[i, 2]
    T, off, shift = truth(x2, xc)
    d = abs(P[i, 0] - T)
    if d > 1e-8 and err[i] <= 1e-8:
        silent += 1
    if d > worst[0]:
        worst = (d, (i, P[i, 0], T, err[i], off, shift))
    if i < 8:
        print(f"row {i}: P0 {P[i,0]:.12f} truth {T:.12f} |dP| {d:.2e} err {err[i]:.2e} offset {off:+.4f} "
              f"offset round-off {shift:+.2e}")
print(f"W={W}: rows {n}, silent (|dP|>1e-8, err<=1e-8) {silent}, worst |dP| {worst[0]:.3e} at {worst[1]}")
print("max err", err.max())
