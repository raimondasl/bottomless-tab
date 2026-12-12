"""_pieces(n, 0) yields only empty slices (slice(s, min(n, s + 0))). _resolve scans rows in blocks of
point_budget // (g x units) rows, which is 0 once g x units > point_budget (g = 25664 scan points: units >= 78), so
such rows skip the cell-by-cell resolution entirely. Card: prior N(0,1); child A linear (slope 1000, sd 1) -> posterior
sd ~1e-3, grid quadruples to 25664 points; child B an mlp with H units and v = 0 (contributes nothing, only sets
units); child C a sharp tanh spike (A = 1, b = 1e6, sd 1/14.1, observed 0) d = 0.012 from child A's peak, 28 nats above
it and 7e-8 wide, between grid points. Truth: brute-force graded Gauss-Legendre on the log density written out from the
card (scipy.stats), with breakpoints at the spike centre."""
import math, sys, warnings
import numpy as np
from scipy import stats
from scipy.special import logsumexp
from bottomless.components import Mechanism, Noise
from bottomless.scm import Instance, Node
from bottomless.oracle import Oracle, OracleError, checked_class_probs
import bottomless.oracle as O

def make(H, zA, d, thr_off, b=1e6, A=1.0, sdC=1.0 / 14.1):
    c = zA + d
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [1000.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": [[1.0] * H], "c": [0.0] * H, "v": [0.0] * H}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}, 0.0, A), Noise("gaussian", sdC))]
    inst = Instance("adv-pieces", "classification", 2, nodes, 1, [zA + thr_off], [0, 2, 3, 4])
    inst.validate()
    x = np.array([[0.0, 1000.0 * zA, 0.0, 0.0]])
    return inst, x, c

def truth(inst, x, c, b, zA):
    nodes = inst.nodes
    def lp(z):
        out = stats.norm.logpdf(z, 0.0, 1.0)
        for col, k in ((1, 2), (2, 3), (3, 4)):
            f = nodes[k].mechanism(z[:, None])
            out = out + stats.norm.logpdf(x[0, col] - f, 0.0, nodes[k].noise.sd)
        return out
    thr = inst.thresholds[0]
    w = 1.0 / b
    cuts = sorted(set([zA - 0.05, zA + 0.05, thr, c] + [c + s * k * w for s in (-1, 1) for k in (1, 3, 10, 30, 100, 1000)]
                      + [zA + s * k * 1e-3 for s in (-1, 1) for k in (1, 3, 10)]))
    xg, wg = np.polynomial.legendre.leggauss(40)
    ms, below = [], []
    for a, e in zip(cuts[:-1], cuts[1:]):
        n = 200
        bnd = np.linspace(a, e, n + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * xg).ravel(); ww = (hw[:, None] * wg).ravel()
        ms.append(logsumexp(lp(z) + np.log(ww))); below.append(e <= thr)
    ms, below = np.array(ms), np.array(below)
    L = logsumexp(ms)
    p0 = math.exp(logsumexp(ms[below]) - L)
    return np.array([p0, 1 - p0])

if __name__ == "__main__":
    for H in (5, 77, 78, 100):
        for d, thr_off in ((0.012, 0.006), (0.012, 0.02), (0.015, 0.006)):
            zA = 0.3
            inst, x, c = make(H, zA, d, thr_off)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(x)
            T = truth(inst, x, c, 1e6, zA)
            dd = float(np.abs(P[0] - T).max())
            try:
                checked_class_probs(inst, x); st = "accepts"
            except OracleError as e:
                st = f"raises (rows {e.rows.tolist()})"
            lp = O._LogPost(inst, inst.latents_from_features(x))
            # which scan grid did the row end on, and how many points does _resolve's block hold?
            g = 25664
            blk = O.QuadConfig().point_budget // (g * lp.units)
            status = "SILENT" if (dd > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            print(f"H={H} (units={lp.units}, point_budget // (25664 x units) = {blk}) spike at zA+{d}, thr zA+{thr_off}: "
                  f"P={P[0]} err={err[0]:.1e} | truth={T} |dP|={dd:.2e} checked_class_probs {st} -> {status}", flush=True)
