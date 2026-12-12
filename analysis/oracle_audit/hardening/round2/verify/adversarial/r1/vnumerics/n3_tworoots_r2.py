# round-2 port: kink counts removed (internal API changed); "missed" now means all rows
"""N3, doc §6 scenario with production unmodified: a Laplace child quadratic in z_y, f = (z - c)^2, observed at
delta^2, so its residual has two roots c +- delta. When both fall in one cell of the 1025-point kink grid, neither
is inserted. Is |K15 - G7| still an honest error estimate? Truth: brute force split exactly at c +- delta."""
import os, sys, warnings, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "round1", "adversarial", "vnumerics"))  # round1: vcommon
from vcommon import *
from bottomless.scm import Node
from bottomless.components import Mechanism, Noise
from bottomless.oracle import _LogPost
SD_L = 0.3
def make(c, thr):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("product", 1, {"w": [-2 * c], "b": c * c, "pairs": [[0, 0, 1.0]]}), Noise("laplace", SD_L))]
    return Instance("synthetic-n3", "classification", 2, nodes, 1, [thr], [0, 2])
bl = SD_L / math.sqrt(2)
def brute(c, d, thr):
    lp = lambda z: -0.5 * z * z - np.abs(d * d - (z - c) ** 2) / bl
    edges = sorted({-12.0, c - d, c + d, thr, 12.0})
    m0, m1 = [], []
    for a, e in zip(edges[:-1], edges[1:]):
        n = 2_000_001 if e - a < 0.1 else 2_000_001
        # Gauss-Legendre on smooth pieces: composite with 400 sub-panels x 20 nodes
        x, w = np.polynomial.legendre.leggauss(20)
        K = 2000
        bnd = np.linspace(a, e, K + 1)
        mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * (bnd[1:] - bnd[:-1])
        zz = (mid[:, None] + hw[:, None] * x[None, :]).ravel(); ww = (hw[:, None] * w[None, :]).ravel()
        val = logsumexp(lp(zz) + np.log(ww))
        (m0 if e <= thr + 1e-15 else m1).append(val)
    L0, L1 = logsumexp(m0), logsumexp(m1)
    return math.exp(L0 - logsumexp([L0, L1]))
rows = []
rng_ = np.random.default_rng(7)
for d in [1e-3, 2e-3, 3e-3, 4e-3]:
    for c in rng_.uniform(-0.5, 0.5, 40):
        thr = c + 0.4
        inst = make(c, thr)
        X = np.array([[0.0, d * d]])

        orc = Oracle(inst)

        lo, hi = np.array([0.0]), np.array([1024.0])
        found = -1
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always"); P, err = orc.class_probs(X)
        tb = brute(c, d, thr)
        rows.append((d, c, found, P[0, 0], err[0], tb, abs(P[0, 0] - tb), len(wl), (hi - lo)[0] / 1024))
rows = np.array(rows)
for d in np.unique(rows[:, 0]):
    R = rows[rows[:, 0] == d]
    miss = R
    dishonest = miss[(miss[:, 6] > miss[:, 4]) & (miss[:, 6] > 1e-12)]
    print(f"delta={d:.0e} (root gap {2*d:.0e}, kink-grid cell {R[0,8]:.1e}): rows={len(R)}, roots missed={len(miss)}, "
          f"max true err (missed)={miss[:,6].max() if len(miss) else 0:.2e}, max est (missed)={miss[:,4].max() if len(miss) else 0:.1e}, "
          f"true>est & >1e-12: {len(dishonest)}, true>1e-10 & est<=1e-10: {int(((miss[:,6]>1e-10)&(miss[:,4]<=1e-10)).sum())}; "
          f"rows with roots found: max true err {R[R[:,2]>0][:,6].max() if (R[:,2]>0).any() else 0:.1e}; warnings={int(R[:,7].sum())}")
