"""DER-2 follow-up: production clip_renorm clips F to [eps, 1.0] (risk.py:46), so a binary F = (1.000999, 0)
is scored exactly like (1, 0). The ~1e-9 row-sum-tolerance gain needs K >= 3 (spread mass, each F_k <= 1)."""
import os, sys
from decimal import Decimal, getcontext
import numpy as np
from bottomless import risk
getcontext().prec = 50
eps = risk.CLIP_EPS

def dec_loss(P, F):  # exact model of clip_renorm: clip to [eps, 1] then renormalise
    Fc = [min(max(Decimal(repr(float(f))), Decimal(repr(eps))), Decimal(1)) for f in F]
    S = sum(Fc)
    return -sum(Decimal(repr(float(p))) * (f / S).ln() for p, f in zip(P, Fc))

print("clip_renorm([[1.000999, 0]]) =", risk.clip_renorm(np.array([[1.000999, 0.0]])).tolist())
print("clip_renorm([[1.0, 0]])      =", risk.clip_renorm(np.array([[1.0, 0.0]])).tolist())
for d in (1e-9, 1e-7, 5e-7):
    P = np.array([[1 - d, d]])
    risk.check_proba(np.array([[1.000999, 0.0]]), 1, 2)
    g64_tol = risk.exact_log_loss_rows(P, P)[0] - risk.exact_log_loss_rows(P, np.array([[1.000999, 0.0]]))[0]
    g64_one = risk.exact_log_loss_rows(P, P)[0] - risk.exact_log_loss_rows(P, np.array([[1.0, 0.0]]))[0]
    gd_tol = dec_loss(P[0], P[0]) - dec_loss(P[0], [1.000999, 0])
    gd_one = dec_loss(P[0], P[0]) - dec_loss(P[0], [1.0, 0])
    print(f"binary P2={d:g}: float64 gain tolerant-F={g64_tol:.4g} sum1-F={g64_one:.4g} | decimal (with upper clip) tolerant={float(gd_tol):.4g} sum1={float(gd_one):.4g}")
# K = 3: the tolerance trick works when the remaining mass is spread over >= 2 classes
for d in (1e-9, 5e-7):
    P = np.array([[0.5 - d / 2, 0.5 - d / 2, d]])
    F = np.array([[0.5005 - 1e-7, 0.5005 - 1e-7, 0.0]])
    risk.check_proba(F, 1, 3)
    g64 = risk.exact_log_loss_rows(P, P)[0] - risk.exact_log_loss_rows(P, F)[0]
    gd = dec_loss(P[0], P[0]) - dec_loss(P[0], F[0])
    print(f"K=3 P3={d:g}: gain of F=(0.5005,0.5005,0) over F=P: float64={g64:.4g} decimal={float(gd):.4g}")
