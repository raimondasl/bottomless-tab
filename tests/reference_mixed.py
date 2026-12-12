"""An independent second implementation of ``analysis/mixed_model.py``'s estimates, for the tests only (PREREG freeze
list row 49: "Build the model in analysis/ with tests and an independent second implementation"). It shares no code
with the module.

- ``reml_dense``: the linear mixed model by brute force: the full N x N covariance
  V = σ_u² Z_u Z_u' + σ_v² Z_v Z_v' + σ_e² I, the REML criterion with all its terms (log|V| by slogdet, V⁻¹ by
  inversion), minimised over the three log-variances by Nelder-Mead; no profiling, no blocks, no Cholesky.
- ``loglink_grid``: the log-link model's marginal log-likelihood by brute-force integration on a uniform grid over
  ±8 SD of each random intercept (a Riemann sum in log space), nested for the draw term; no quadrature nodes, no
  mode, no adaptation. The residual SD is one value or one per row (so any residual model maps onto it).
- ``loglink_fit_grid``: that likelihood maximised by Nelder-Mead, instance-only or nested.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import optimize
from scipy.special import logsumexp


def _onehot(keys) -> np.ndarray:
    levels = sorted(set(keys), key=str)
    return np.array([[float(k == lv) for lv in levels] for k in keys])


def reml_dense(y, X, inst, draw, draw_term: bool = True) -> dict:
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(y.size, -1)
    N, p = X.shape
    Zu = _onehot(list(inst))
    Zv = _onehot([(i, d) for i, d in zip(inst, draw)])
    Ku, Kv = Zu @ Zu.T, Zv @ Zv.T

    def parts(lv):
        su2, se2 = math.exp(lv[0]), math.exp(lv[-1])
        sv2 = math.exp(lv[1]) if draw_term else 0.0
        V = su2 * Ku + sv2 * Kv + se2 * np.eye(N)
        Vi = np.linalg.inv(V)
        M = X.T @ Vi @ X
        beta = np.linalg.solve(M, X.T @ Vi @ y)
        r = y - X @ beta
        crit = np.linalg.slogdet(V)[1] + np.linalg.slogdet(M)[1] + r @ Vi @ r + (N - p) * math.log(2 * math.pi)
        return crit, beta, M, (su2, sv2, se2)

    v0 = math.log(np.var(y) / 3 + 1e-12)
    best = None
    for x0 in ([v0] * (3 if draw_term else 2), [v0 - 3] * (3 if draw_term else 2)):
        r = optimize.minimize(lambda lv: parts(lv)[0], np.array(x0), method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 40000, "maxfev": 40000})
        if best is None or r.fun < best.fun:
            best = r
    crit, beta, M, (su2, sv2, se2) = parts(best.x)
    return {"beta": beta, "cov": np.linalg.inv(M), "sd_u": math.sqrt(su2), "sd_v": math.sqrt(sv2),
            "sd_e": math.sqrt(se2), "neg2ll": crit}


def _norm_logpdf(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - np.log(s) - 0.5 * math.log(2 * math.pi)


def loglink_grid(O, n, inst, draw, a, b, sigma, sd_u, sd_v=None, points: int = 1601) -> float:
    """``sigma``: one residual SD, or one per row of O."""
    O = np.asarray(O, float)
    ln = np.log(np.asarray(n, float))
    sig = np.broadcast_to(np.asarray(sigma, float), O.shape)
    total = 0.0
    gu = np.linspace(-8 * sd_u, 8 * sd_u, points)
    lu = _norm_logpdf(gu, 0.0, sd_u) + math.log(gu[1] - gu[0])
    for i in sorted(set(inst), key=str):
        rows = [k for k, x in enumerate(inst) if x == i]
        if sd_v is None:
            mu = np.exp(a + b * ln[rows][None, :] + gu[:, None])
            total += float(logsumexp(_norm_logpdf(O[rows][None, :], mu, sig[rows][None, :]).sum(1) + lu))
            continue
        gv = np.linspace(-8 * sd_v, 8 * sd_v, points)
        lv = _norm_logpdf(gv, 0.0, sd_v) + math.log(gv[1] - gv[0])
        acc = lu.copy()
        for d in sorted({draw[k] for k in rows}, key=str):
            rd = [k for k in rows if draw[k] == d]
            mu = np.exp(a + b * ln[rd][None, None, :] + gu[:, None, None] + gv[None, :, None])
            inner = logsumexp(_norm_logpdf(O[rd][None, None, :], mu, sig[rd][None, None, :]).sum(2) + lv[None, :],
                              axis=1)
            acc = acc + inner
        total += float(logsumexp(acc))
    return total


def loglink_fit_grid(O, n, inst, x0, draw=None, points: int = 801) -> np.ndarray:
    """(a, b, log σ, log SD instance[, log SD draw]) maximising the grid likelihood (nested when ``draw`` is given),
    by Nelder-Mead from x0."""
    def f(t):
        sd_v = math.exp(t[4]) if draw is not None else None
        return -loglink_grid(O, n, inst, draw, t[0], t[1], math.exp(t[2]), math.exp(t[3]), sd_v, points=points)
    r = optimize.minimize(f, np.asarray(x0, float), method="Nelder-Mead",
                          options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 20000, "maxfev": 20000})
    return r.x
