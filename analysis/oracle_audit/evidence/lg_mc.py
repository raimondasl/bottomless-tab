"""PLAN G0 criterion 1, item 3: "Monte Carlo matches analytic risk within 3 SE on linear-Gaussian instances".

No test in tests/ does this, so the audit does it here. Instance: tests/helpers.linear_gaussian_instance (warps,
co-parents, a grandchild), binary and 3-class. Everything in the blanket is linear-Gaussian, so the posterior is
N(m(x), v) with a constant v, and m(x) is a linear function of jointly Gaussian latents, hence Gaussian with
E[m] = E[z_y] and Var(m) = Var(z_y) - v (law of total variance). The population Bayes risk is then a 1-D integral
over m, computed here by scipy quad, using only the SEM's parameters (no sampling, no oracle):
    R_ll  = E_m[ H(P(.|m)) ],   R_err = E_m[ 1 - max_k P(k|m) ].
Monte Carlo: n rows sampled from the instance, P from the production oracle;
  (a) MC over x with exact labels: mean_i sum_k P_ik (-log P_ik)  vs R_ll   (and the 0-1 analogue);
  (b) MC over x and labels: mean_i -log P_{i, y_i}                 vs R_ll   (and the 0-1 analogue).
Usage: uv run python lg_mc.py <n>
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, str(Path("tests").resolve()))
from helpers import linear_gaussian_instance  # noqa: E402

from bottomless import risk  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

warnings.filterwarnings("error", message=".*estimated error above.*")
n = int(sys.argv[1])


def sem_moments(inst):
    """Mean and covariance of all latents of a linear-Gaussian SEM (exact; non-linear nodes are skipped
    because they are downstream of the blanket)."""
    d = inst.d
    mean = np.zeros(d)
    B = np.zeros((d, d))  # z = c + B z + e
    c = np.zeros(d)
    lin = []
    for j, node in enumerate(inst.nodes):
        if node.mechanism is None:
            lin.append(j)
            continue
        if node.mechanism.kind != "linear":
            continue
        w = np.asarray(node.mechanism.params["w"], float)
        S, sh, b = node.mechanism.scale, node.mechanism.shift, float(node.mechanism.params["b"])
        for p, wp in zip(node.parents, w):
            B[j, p] = S * wp
        c[j] = S * (b - sh)
        lin.append(j)
    lin = np.array(lin)
    Bl = B[np.ix_(lin, lin)]
    A = np.linalg.inv(np.eye(len(lin)) - Bl)
    D = np.diag([inst.nodes[j].noise.sd ** 2 for j in lin])
    mean_l = A @ c[lin]
    cov_l = A @ D @ A.T
    return dict(zip(lin.tolist(), mean_l)), {(a, b): cov_l[i, k] for i, a in enumerate(lin) for k, b in enumerate(lin)}


def post_var(inst):
    t = inst.target
    lam = 1.0 / inst.nodes[t].noise.sd ** 2
    for cnode in inst.children(t):
        node = inst.nodes[cnode]
        j = node.parents.index(t)
        a = node.mechanism.scale * node.mechanism.params["w"][j]
        lam += a ** 2 / node.noise.sd ** 2
    return 1.0 / lam


out = {}
for K in (2, 3):
    inst = linear_gaussian_instance("classification", K)
    t = inst.target
    mu, cov = sem_moments(inst)
    v = post_var(inst)
    Em, Vm = mu[t], cov[(t, t)] - v
    thr = np.asarray(inst.thresholds)

    def probs(m):
        cdf = np.concatenate([[0.0], stats.norm.cdf((thr - m) / np.sqrt(v)), [1.0]])
        return np.clip(np.diff(cdf), 0, None)

    def H(m):
        p = probs(m)
        p = p[p > 0]
        return float(-(p * np.log(p)).sum())

    def E01(m):
        return 1.0 - float(probs(m).max())

    dens = stats.norm(Em, np.sqrt(Vm)).pdf
    lo, hi = Em - 14 * np.sqrt(Vm), Em + 14 * np.sqrt(Vm)
    brk = list(thr) + ([0.5 * (thr[0] + thr[1])] if K == 3 else [])
    R_ll = integrate.quad(lambda m: H(m) * dens(m), lo, hi, points=brk, epsabs=1e-14, epsrel=1e-13, limit=500)[0]
    R_err = integrate.quad(lambda m: E01(m) * dens(m), lo, hi, points=brk, epsabs=1e-14, epsrel=1e-13, limit=500)[0]

    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "evidence", "lg-mc", str(K), str(n)))
    P, err = Oracle(inst).class_probs(s.X)
    rows = {}
    for name, xs_only, analytic in (
            ("log_loss_exact_labels", risk.exact_log_loss_rows(P, P), R_ll),
            ("log_loss_sampled_labels", risk.log_loss_rows(s.y, P), R_ll),
            ("error_exact_labels", risk.exact_error_rows(P, P), R_err),
            ("error_sampled_labels", risk.error_rows(s.y, P), R_err)):
        m_, se = risk.mean_and_se(xs_only)
        rows[name] = {"mc": m_, "se": se, "analytic": analytic, "z": (m_ - analytic) / se}
    # also check the empirical moments of the oracle posterior mean against the analytic marginal of m
    mean_post = Oracle(inst).moments(s.X[:20000])[0]
    rows["posterior_mean_marginal"] = {"E_m_analytic": Em, "E_m_mc": float(mean_post.mean()),
                                       "Var_m_analytic": Vm, "Var_m_mc": float(mean_post.var())}
    rows["posterior_var"] = {"analytic_v": v, "oracle_v_range": [float(x) for x in
                             (lambda vv: (vv.min(), vv.max()))(Oracle(inst).moments(s.X[:2000])[1])]}
    rows["oracle_err_max"] = float(err.max())
    out[f"K={K}"] = rows
print(json.dumps(out, indent=1))
