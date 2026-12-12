"""Attack: the fine stage's panels follow residual change and unit zones, not the prior's own scale. Two Gaussian
children with large-amplitude tanh mechanisms create far modes at +D1 and -D2 that sit delta nats above the prior's
mode at mu = 0, so the 40-nat hull spans thousands of prior sds and the uniform panels are ~100 prior sds wide. If mu
falls in the gap between two Kronrod nodes of its panel, K15 and G7 both miss the prior's mode.

Truth: graded composite Gauss-Legendre around each mode (log-space)."""
import math
import os
import sys
import warnings

import numpy as np
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, QuadConfig, _LogPost
from bottomless.scm import Instance, Node

GL_X, GL_W = np.polynomial.legendre.leggauss(20)


def make(D1, D2, delta, thr):
    a1 = math.sqrt(D1 * D1 + 2 * delta)
    a2 = math.sqrt(D2 * D2 + 2 * delta)
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": -D1}, 0.0, a1), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": D2}, 0.0, a2), Noise("gaussian", 1.0))]
    inst = Instance("attack-hidden-prior", "classification", 2, nodes, 1, [thr], [0, 2, 3])
    inst.validate()
    return inst, a1, a2


def graded(logf, lo, hi, thresholds, features, panels=8):
    pts = [lo, hi, *thresholds]
    for c, w in features:
        pts.append(c)
        k = w / 4.0
        while k < hi - lo:
            pts += [c - k, c + k]
            k *= 2.0
    pts = np.unique(np.clip(pts, lo, hi))
    a, b = pts[:-1], pts[1:]
    e = np.linspace(0.0, 1.0, panels + 1)
    pa, pb = (a[:, None] + (b - a)[:, None] * e[:-1]).ravel(), (a[:, None] + (b - a)[:, None] * e[1:]).ravel()
    z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
    lw = logf(z) + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)
    cls = np.repeat(np.searchsorted(thresholds, 0.5 * (a + b)), panels)
    total = logsumexp(lw)
    return np.array([math.exp(logsumexp(lw[cls == k]) - total) for k in range(len(thresholds) + 1)])


def run(D1, D2, delta=5.0, thr=1000.0, verbose=False):
    inst, a1, a2 = make(D1, D2, delta, thr)
    X = np.zeros((1, 3))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(X)
    logf = lambda z: -0.5 * z * z - 0.5 * (a1 * np.tanh(z - D1)) ** 2 - 0.5 * (a2 * np.tanh(z + D2)) ** 2
    T = graded(logf, -D2 - 60.0, D1 + 60.0, [thr], [(0.0, 1.0), (D1, 1.0 / a1), (-D2, 1.0 / a2)])
    if verbose:
        o = Oracle(inst)
        lp = _LogPost(inst, inst.latents_from_features(X))
        lo, hi, m, info = o._locate(lp)
        print("lo hi m", lo, hi, m, "refined", info["refined"][0].size, "flag", info["flagged"], "dead", info["dead"])
        p = (hi - lo) / 32
        k = np.floor((0 - lo) / p)
        print("panel width", p, "mu position in panel (normalised)", -1 + 2 * ((0 - lo) / p - k))
    return P[0], T, err[0], [str(w.message)[:80] for w in wl]


if __name__ == "__main__":
    P, T, err, w = run(2400.0, 2400.0, verbose=True)
    print("symmetric", P, T, err, w)
    for D2 in np.linspace(2000.0, 2600.0, 25):
        P, T, err, w = run(2400.0, float(D2))
        bad = abs(P[0] - T[0])
        tag = "SILENT" if bad > 1e-8 and err <= 1e-8 else ("flagged" if err > 1e-8 else "ok")
        print(f"D2={D2:8.2f} P0={P[0]:.12f} T0={T[0]:.12f} |dP|={bad:.2e} err={err:.2e} {tag} {w}")
