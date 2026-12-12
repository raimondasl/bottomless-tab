"""Does F = P minimise the clipped exact log-loss (risk.exact_log_loss_rows)? Brute force over F for tiny P_k.

Analytic (binary, row sums exactly 1): gain of the best F over F = P is P1 (eps - P1) <= eps^2 / 4 when P1 < eps.
With row sums allowed to be off by ROW_SUM_TOL the achievable Q1 extends to eps / (1 + 1e-3 + eps).
"""
import json
import numpy as np
from decimal import Decimal as mpf, getcontext
getcontext().prec = 40
mlog = lambda v: v.ln()
from bottomless import risk

eps = risk.CLIP_EPS
out = {}
def L(P1, F1, s=1.0):
    # exact clipped log-loss in high precision, F = (s - F1, F1)
    P1 = mpf(repr(P1)); F0 = mpf(repr(s)) - mpf(repr(F1)); F1 = mpf(repr(F1))
    q0, q1 = max(F0, mpf(repr(eps))), max(F1, mpf(repr(eps)))
    S = q0 + q1
    return -(1 - P1) * mlog(q0 / S) - P1 * mlog(q1 / S)
gains = {}
for P1 in (1e-9, 1e-7, 5e-7, 9e-7, 2e-6):
    base = L(P1, P1)
    best = min(L(P1, f) for f in [0.0, 1e-12, 1e-9, P1, eps / 2, eps])
    best_sum = min(L(P1, 0.0, s) for s in (1.0, 1.0 + 9.99e-4))
    gains[str(P1)] = {"gain_rowsum1": float(base - best), "gain_rowsum_tol": float(base - min(best, best_sum)),
                      "analytic_P1(eps-P1)": max(0.0, P1 * (eps - P1))}
out["binary_gain_over_F=P"] = gains
# float64 production function agrees on the sign/size?
P = np.array([[1 - 5e-7, 5e-7]]); F = np.array([[1.0, 0.0]])
out["float64_exact_ll_P_minus_F"] = float(risk.exact_log_loss_rows(P, P)[0] - risk.exact_log_loss_rows(P, F)[0])
print(json.dumps(out, indent=1))
