"""pieces_skip.py at the 6416-point scan grid: child A slope 250 (posterior sd 4e-3, grid stops at 6416 points), a
smooth, active H-unit mlp child (W ~ N(0, 1), v ~ N(0, 0.1)), and the sharp tanh spike 0.05 from child A's peak.
_resolve's block is point_budget // (6416 x H) rows, 0 from H = 312. Truth: graded Gauss-Legendre written out from the
card (scipy.stats), breakpoints at the spike."""
import math
import warnings

import numpy as np
from scipy import stats
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node


def make(H, zA=0.3, d=0.05, thr_off=0.025, b=1e6, A=1.0, sdC=1.0 / 14.1, slope=250.0):
    c = zA + d
    rng = np.random.default_rng(9)
    W = rng.normal(size=(1, H))
    cc = rng.normal(size=H)
    v = rng.normal(scale=0.1, size=H)
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [slope], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": W.tolist(), "c": cc.tolist(), "v": v.tolist()}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}, 0.0, A), Noise("gaussian", sdC))]
    inst = Instance("adv-pieces2", "classification", 2, nodes, 1, [zA + thr_off], [0, 2, 3, 4])
    inst.validate()
    x3 = float(nodes[3].mechanism(np.array([[zA]]))[0])
    x = np.array([[0.0, slope * zA, x3, 0.0]])
    return inst, x, c


def truth(inst, x, c, b, zA):
    nodes = inst.nodes

    def lp(z):
        out = stats.norm.logpdf(z, 0.0, 1.0)
        for col, k in ((1, 2), (2, 3), (3, 4)):
            out = out + stats.norm.logpdf(x[0, col] - nodes[k].mechanism(z[:, None]), 0.0, nodes[k].noise.sd)
        return out

    thr = inst.thresholds[0]
    w = 1.0 / b
    cuts = sorted(set([zA - 0.2, zA + 0.2, thr, c] + [c + s * k * w for s in (-1, 1) for k in (1, 3, 10, 30, 100, 1000)]))
    xg, wg = np.polynomial.legendre.leggauss(40)
    ms, below = [], []
    for a, e in zip(cuts[:-1], cuts[1:]):
        bnd = np.linspace(a, e, 401)
        mid = 0.5 * (bnd[:-1] + bnd[1:])
        hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * xg).ravel()
        ww = (hw[:, None] * wg).ravel()
        ms.append(logsumexp(lp(z) + np.log(ww)))
        below.append(e <= thr)
    ms, below = np.array(ms), np.array(below)
    p0 = math.exp(logsumexp(ms[below]) - logsumexp(ms))
    return np.array([p0, 1 - p0])


for H in (5, 311, 312, 400):
    inst, x, c = make(H)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(x)
    T = truth(inst, x, c, 1e6, 0.3)
    dd = float(np.abs(P[0] - T).max())
    try:
        checked_class_probs(inst, x)
        st = "accepts"
    except OracleError as e:
        st = f"raises (rows {e.rows.tolist()})"
    status = "SILENT" if (dd > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
    print(f"H={H} (2e6 // (6416 x H) = {2_000_000 // (6416 * H)}): P={P[0]} err={err[0]:.1e} | truth={T} |dP|={dd:.2e} "
          f"checked_class_probs {st} -> {status}", flush=True)
