"""Verifier for DER-2: clipped log-loss and F = P optimality.

(a) production float64: exact_log_loss_rows(P, P) - min over a fine family of admissible F, for small P2;
(b) mpmath (50 digits) re-derivation of the same gain; analytic delta*(eps - delta) for sum-1 F;
(c) the row-sum tolerance: F = (1 + 0.000999, 0) passes check_proba and gains ~ eps * 0.000999;
(d) on admitted cards (20k rows each): share of rows with min_k P_k < 1e-6, and the largest achievable
    mean gain over F = P (per-row optimum Q2 = max(delta, Q2_min)), sum-1 F and tolerant F.
"""
import glob
import json
import os

import sys; sys.path.insert(0, os.path.dirname(__file__)); import mpshim as mp
import numpy as np

from bottomless import risk
from bottomless.admission import loss_matrix, exact_moments
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

mp.mp.dps = 50
eps = 1e-6


def mp_loss(P, F):
    Fc = [max(mp.mpf(f), mp.mpf(eps)) for f in F]
    S = sum(Fc)
    return -sum(mp.mpf(p) * mp.log(f / S) for p, f in zip(P, Fc))


print("(a)/(b) sum-1 F")
for d in [1e-9, 1e-8, 1e-7, 2.5e-7, 5e-7, 7.5e-7, 9.99e-7, 1e-6, 2e-6]:
    Pm = [1 - mp.mpf(d), mp.mpf(d)]
    g_mp = mp_loss(Pm, Pm) - mp_loss(Pm, [1, 0])
    P = np.array([[1 - d, d]])
    g64 = float(risk.exact_log_loss_rows(P, P)[0] - risk.exact_log_loss_rows(P, np.array([[1.0, 0.0]]))[0])
    # same through admission's loss_matrix path (R_bayes)
    g_adm = float((P * loss_matrix(P, "log_loss")).sum() - (P * loss_matrix(np.array([[1.0, 0.0]]), "log_loss")).sum())
    print(f"  P2={d:.3g}  gain_mp={mp.nstr(g_mp, 8):>14}  analytic d(eps-d)={d*(eps-d):.6g}  float64={g64:.5g}  admission_path={g_adm:.5g}")

print("(c) row-sum tolerance")
F_tol = np.array([[1.000999, 0.0]])
risk.check_proba(F_tol, 1, 2)  # raises if rejected
print("  check_proba accepts F = (1.000999, 0)")
for d in [1e-9, 1e-7, 5e-7]:
    Pm = [1 - mp.mpf(d), mp.mpf(d)]
    g_mp = mp_loss(Pm, Pm) - mp_loss(Pm, ["1.000999", 0])
    print(f"  P2={d:.3g}  gain_mp={mp.nstr(g_mp, 8)}")
# multi-class worst case (K = 3, two tiny classes) for completeness
Pm = [1 - mp.mpf("2e-9"), mp.mpf("1e-9"), mp.mpf("1e-9")]
print("  K=3, two classes at 1e-9: gain_mp =", mp.nstr(mp_loss(Pm, Pm) - mp_loss(Pm, ["1.000999", 0, 0]), 8))

print("(d) admitted cards, 20k rows each")
tot = {}
for path in sorted(glob.glob("instances/*.json")):
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    s = inst.sample(20_000, rng(PUBLIC_TEST_KEY, "audit", "verify-derivation-clip", iid))
    P, err = Oracle(inst).class_probs(s.X)
    pmin = P.min(axis=1)
    frac = float(np.mean(pmin < eps))
    base = risk.exact_log_loss_rows(P, P)
    k = P.argmin(axis=1)
    best = []
    for s_tot in (1.0, 1.000999):
        F = np.zeros_like(P)
        F[np.arange(len(P)), 1 - k] = s_tot
        alt = risk.exact_log_loss_rows(P, F)
        best.append(float(np.mean(np.maximum(base - alt, 0.0))))
    tot[iid] = (frac, best)
    print(f"  {iid}: share rows min P < 1e-6 = {frac:.4f}   max mean gain sum-1 = {best[0]:.3g}   tolerant = {best[1]:.3g}   "
          f"R_bayes={exact_moments(P, loss_matrix(P, 'log_loss'))[0]:.6f}")
