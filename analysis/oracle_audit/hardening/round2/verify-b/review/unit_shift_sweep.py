"""unit_shift over more rows and slopes, current oracle vs the round-2 snapshot (scratchpad/round3/oracle_r2.py) and
round 1 (607a198 copy). Truth: exact offset (Fraction), graded Gauss-Legendre. Silent: |dP| > 1e-8 and err <= 1e-8.
Usage: uv run python unit_shift_sweep.py n W1,W2,..."""
import importlib.util
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node

HERE = os.path.dirname(os.path.abspath(__file__))  # oracle_r2.py: the round-2 snapshot, from git and ../../r2.patch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


r2 = load(HERE + "/oracle_r2.py", "oracle_r2")
n = int(sys.argv[1])
Ws = [float(w) for w in sys.argv[2].split(",")]
a, s, thr = 1.0, 0.3, 0.0
GL_X, GL_W = np.polynomial.legendre.leggauss(20)


def graded(off, xc, W):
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
    return float(np.exp(logsumexp(lw[below]) - logsumexp(lw)))


for W in Ws:
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
             Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
    inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [thr], [0, 2, 3])
    inst.validate()
    S = inst.sample(n, np.random.default_rng(777))
    T = np.array([graded(float(Fraction(S.X[i, 1]) * Fraction(0.1) - Fraction(10) ** 12), S.X[i, 2], W) for i in range(n)])
    for name, mod in (("r2b(current)", None), ("r2", r2)):
        O = Oracle if mod is None else mod.Oracle
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = O(inst).class_probs(S.X)
        d = np.abs(P[:, 0] - T)
        silent = (d > 1e-8) & (err <= 1e-8)
        print(f"W={W:g} {name:13s}: rows {n}, silent {silent.sum()}, flagged {(err > 1e-8).sum()}, "
              f"worst silent |dP| {d[silent].max() if silent.any() else 0:.2e} (err there "
              f"{err[silent][np.argmax(d[silent])] if silent.any() else 0:.1e}), max |dP| {d.max():.2e}")
    sys.stdout.flush()
