"""Precision floor on the PIT path (posterior with z_true as the breakpoint, as analysis/oracle_g0.py uses it), SCM rows:
(a) prior-dominated card (child w = 0) with |MU| / S large; (b) informative linear child w z + N(0,1), mu = 0.5, S = 1.
Truth: Gaussian posterior cdf at z_true, offsets exact (fractions)."""
import math, sys, os, warnings
from fractions import Fraction as F
import numpy as np
from scipy.special import ndtr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_floor import make
from bottomless.oracle import Oracle, OracleError

def cdf_truth(MU, S, xc, wc, z):
    prec = F(1) / F(S) ** 2 + F(wc) ** 2
    m = (F(MU) / F(S) ** 2 + F(wc) * F(xc)) / prec
    return float(ndtr(float(F(z) - m) / math.sqrt(float(1 / prec))))

worst = (0, "")
for label, MU, S, wc in ([("a", r * 1.0, 1.0, 0.0) for r in (1e9, 1e10, 1e11, 1e12, 1e13, 1e14)]
                         + [("a", r * 1e-6, 1e-6, 0.0) for r in (1e10, 1e11, 1e12, 1e13, 1e14)]
                         + [("b", 0.5, 1.0, w) for w in (1e6, 1e7, 1e8, 3e8, 1e9, 1e10)]):
    inst = make(MU, S, (MU + S if MU != 0.5 else 1.5) - MU and (S,), wc) if False else make(MU, S, (S,), wc)
    rng = np.random.default_rng(7)
    n = 64
    zs = MU + S * rng.standard_normal(n)
    xc = wc * zs + rng.standard_normal(n)
    X = np.column_stack([np.zeros(n), xc])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        post = Oracle(inst).posterior(X, breaks=zs[:, None])
    T = np.array([cdf_truth(MU, S, xc[i], wc, zs[i]) for i in range(n)])
    d = np.abs(post.cdf[:, 0] - T)
    err = post.err
    fl = ~(err <= 1e-8)
    sil = (d > 1e-8) & ~fl
    k = int(np.argmax(np.where(fl, -1, d)))
    msg = (f"({label}) MU={MU:g} S={S:g} w={wc:g}: 64 SCM rows, flagged {fl.sum()}, SILENT(>1e-8) {sil.sum()}, "
           f"worst unflagged |dcdf|={d[k]:.2e} (err {err[k]:.1e}), median err {np.median(err):.1e}, strict would {'raise' if fl.any() else 'accept'}")
    print(msg, flush=True)
    if sil.any() and d[sil].max() > worst[0]:
        worst = (d[sil].max(), msg)
print("WORST SILENT:", worst)
