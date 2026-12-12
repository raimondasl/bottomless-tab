"""Shift control and an independent truth for the silent product row (s=1e-3, q=1e11, roots 0 and 1.7, mu=-2.8):
the same posterior translated by -1.7 (roots -1.7 and 0, mu -4.5) puts the minority bump at 0 where floats are dense.
Independent truth: composite Gauss-Legendre (60 nodes x 400 panels per bump over u in [-40, 40], log space)."""
import math
import warnings
import numpy as np
from scipy.special import logsumexp
from minority_product_gauss import make, truth
from bottomless.oracle import Oracle, QuadConfig


def gl_truth(q, s, mu, r0, r1):
    xg, wg = np.polynomial.legendre.leggauss(60)
    out = []
    for root, other in ((r0, r1), (r1, r0)):
        e = np.linspace(-40.0, 40.0, 401)
        u = (0.5 * (e[:-1] + e[1:])[:, None] + 0.5 * np.diff(e)[:, None] * xg).ravel()
        w = (0.5 * np.diff(e)[:, None] * wg).ravel()
        lv = -0.5 * (root + u * s / q - mu) ** 2 - 0.5 * (u * (root - other + u * s / q)) ** 2
        out.append(logsumexp(lv + np.log(w)) + math.log(s / q))
    return math.exp(out[1] - np.logaddexp(out[0], out[1]))


for s, q, r0, r1, mu in ((1e-3, 1e11, 0.0, 1.7, -2.8), (1e-3, 1e11, -1.7, 0.0, -4.5),
                         (1.0, 1e13, 0.0, 1.0, -5.0), (1.0, 1e13, -1.0, 0.0, -6.0),
                         (1.0, 1e13, 0.0, 3.0, -1.0), (1.0, 1e13, -3.0, 0.0, -4.0)):
    thr = 0.5 * (r0 + r1)
    inst = make(q, s, mu, r0, r1, thr)
    T, Tg = truth(q, s, mu, r0, r1), gl_truth(q, s, mu, r0, r1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = Oracle(inst).class_probs(np.array([[0.0, 0.0]]))
        Pf, errf = Oracle(inst, QuadConfig(panels=256, max_panels=16384, panel_tv=0.25, unit_width=0.25)).class_probs(np.array([[0.0, 0.0]]))
    print(f"s={s} q={q:.0e} roots ({r0}, {r1}) mu={mu}: P1={P[0, 1]:.10e} err={err[0]:.1e} | quad truth {T:.10e} GL truth {Tg:.10e} "
          f"(|quad-GL| {abs(T - Tg):.1e}) | |dP|={abs(P[0, 1] - T):.2e} | finer config: |dP|={abs(Pf[0, 1] - T):.2e} err={errf[0]:.1e}",
          flush=True)
