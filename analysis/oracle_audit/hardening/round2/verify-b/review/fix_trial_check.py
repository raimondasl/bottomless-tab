"""Fix trial: a unit's round-off slope taken as min(1, 16 dens / |W|) wherever the node is. (1) the unit_shift probe
rows, (2) err on SCM rows of the 12 admitted cards (512 rows each, the fast-path test's rows) against the current code,
and (3) P unchanged (the estimate cannot move P)."""
import importlib.util
import json
import os
import sys
import warnings
from fractions import Fraction

import numpy as np
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng

HERE = os.path.dirname(os.path.abspath(__file__))  # oracle_fix_trial.py: r3 plus the fix trial, from git
spec = importlib.util.spec_from_file_location("oracle_fix_trial", HERE + "/oracle_fix_trial.py")
fx = importlib.util.module_from_spec(spec)
sys.modules["oracle_fix_trial"] = fx
spec.loader.exec_module(fx)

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


for W in (100.0, 1000.0, 3000.0):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
             Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
    inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [thr], [0, 2, 3])
    S = inst.sample(400, np.random.default_rng(777))
    T = np.array([graded(float(Fraction(S.X[i, 1]) * Fraction(0.1) - Fraction(10) ** 12), S.X[i, 2], W) for i in range(400)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = fx.Oracle(inst).class_probs(S.X)
    d = np.abs(P[:, 0] - T)
    silent = (d > 1e-8) & (err <= 1e-8)
    print(f"fix trial W={W:g}: silent {silent.sum()} of 400, flagged {(err > 1e-8).sum()}, "
          f"rows within budget but flagged {((d <= 1e-8) & (err > 1e-8)).sum()}")
for p in sorted((REPO_ROOT / "instances").glob("*.json")):
    inst = Instance.from_card(json.loads(p.read_text()))
    X = inst.sample(512, rng(PUBLIC_TEST_KEY, "hardening", "tail", p.stem)).X
    P0, e0 = Oracle(inst).class_probs(X, strict=True)
    P1, e1 = fx.Oracle(inst).class_probs(X, strict=True)
    print(f"{p.stem}: max err current {e0.max():.2e}  fix trial {e1.max():.2e}  P identical {np.array_equal(P0, P1)}")
    sys.stdout.flush()
