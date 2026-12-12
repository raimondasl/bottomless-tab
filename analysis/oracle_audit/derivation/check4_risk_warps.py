"""Checks (g) algebraic identities of risk.py and (b) warp domains / boundaries / Jacobian sign.

(g) For any P and F: EXACT[m](P, F)_i == sum_k P_ik * SAMPLED[m](k, F)_i exactly (to round-off), including
    F with ties, exact zeros, values below the clip, rows that do not sum to 1 (within the 1e-3 tolerance),
    K = 2 and K = 3. Tie rule: argmax goes to the lowest index in both.
(b) exp / sinh / affine warps: round trip over the range seen in 1e6 rows; inverse at x <= 0, x = inf, and
    what Oracle.posterior does with such inputs; Jacobian sign for a negative affine slope.
"""
import json
import warnings

import numpy as np

from bottomless import risk
from bottomless.components import Warp
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

out = {}
g = np.random.default_rng(11)
for K in (2, 3):
    n = 5000
    P = g.dirichlet(np.ones(K), n)
    P[:50] = np.eye(K)[g.integers(0, K, 50)]  # degenerate rows
    F = g.dirichlet(np.ones(K) * 0.3, n)
    F[:200] = 1.0 / K  # full ties
    F[200:400, 0] = 0.0
    F[200:400] /= F[200:400].sum(axis=1, keepdims=True)
    F[400:600] = np.clip(F[400:600], 1e-9, None)
    F[600:800] *= 1.0 + 9e-4  # row sums off by < 1e-3
    if K == 3:
        F[800:1000] = np.array([0.4, 0.4, 0.2])  # partial tie at the top
    risk.check_proba(F, n, K)
    for m in ("log_loss", "error", "brier"):
        ex = risk.EXACT[m](P, F)
        mix = sum(P[:, k] * risk.SAMPLED[m](np.full(n, k), F) for k in range(K))
        out[f"K{K}_{m}_max_abs_identity_gap"] = float(np.max(np.abs(ex - mix)))
    out[f"K{K}_tie_label_full_ties"] = sorted(set(risk.hard_labels(F[:200]).tolist()))
    if K == 3:
        out["K3_tie_label_partial"] = sorted(set(risk.hard_labels(F[800:1000]).tolist()))
    out[f"K{K}_logloss_finite_with_zeros"] = bool(np.all(np.isfinite(risk.exact_log_loss_rows(P, F))))

# (b) warps
rows = {}
for w in (Warp("exp", 0.3), Warp("exp", 1.6), Warp("sinh", 0.5), Warp("sinh", 1.4), Warp("affine", -2.7, -2.7)):
    z = np.linspace(-12, 12, 200001)
    rt = w.inverse(w.forward(z))
    rows[f"{w.kind}_{w.a}"] = float(np.max(np.abs(rt - z)))
out["warp_roundtrip_max_abs_on_[-12,12]"] = rows
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    e = Warp("exp", 1.0)
    out["exp_inverse_at_0_-1_inf"] = [str(v) for v in e.inverse(np.array([0.0, -1.0, np.inf]))]
    out["exp_forward_overflow_z"] = float(np.log(np.finfo(float).max) / 1.6)
    s = Warp("sinh", 1.4)
    out["sinh_inverse_at_1e300"] = float(s.inverse(np.array([1e300]))[0])

# Oracle behaviour on invalid exp-warped inputs (pool-002 has exp-warped children of the target)
card = json.load(open("instances/pool-002.json"))
inst = Instance.from_card(card)
smp = inst.sample(4, rng(PUBLIC_TEST_KEY, "audit", "warps"))
col = [i for i, j in enumerate(inst.feature_nodes) if inst.nodes[j].warp.kind == "exp" and inst.target in inst.nodes[j].parents][0]
res = {}
for bad in (0.0, -1.0, np.inf, np.nan):
    X = smp.X.copy()
    X[0, col] = bad
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Oracle(inst).class_probs(X)
        res[str(bad)] = "no error (silent)"
    except Exception as ex:  # noqa: BLE001
        res[str(bad)] = f"{type(ex).__name__}: {ex}"
out["oracle_on_bad_exp_inputs"] = res
# a tiny positive x for an exp-warped child is legal and must give a finite answer
X = smp.X.copy()
X[0, col] = 1e-300
try:
    P, err = Oracle(inst).class_probs(X)
    out["oracle_on_x=1e-300"] = {"P": P[0].tolist(), "err": float(err[0])}
except Exception as ex:  # noqa: BLE001
    out["oracle_on_x=1e-300"] = f"{type(ex).__name__}: {ex}"
print(json.dumps(out, indent=1))
