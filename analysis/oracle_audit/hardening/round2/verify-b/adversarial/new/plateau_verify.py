"""Cross-checks for plateau_spikes.py:
(1) the oracle's own log normaliser vs the truth's spike mass (does the oracle integrate the spikes right, so the whole
    |dP| is the dropped plateau?);
(2) the same oracle with drop_nats = 60 (hull then includes the plateau) must match the truth;
(3) an independent brute force: composite Gauss-Legendre on [-14, 14] with the log density written out in log space
    (scipy-free), graded around every spike in the variable p = W (z - z_k), plateau segments plain GL;
(4) larger W (|dP| scales with W0), the PIT path (posterior(breaks=z)) and moments, and a 512-row batch where the bad
    row sits among ordinary rows (are the ordinary rows unaffected, is the bad row still accepted)."""
import math
import warnings

import numpy as np
from scipy.special import logsumexp, ndtr

from plateau_spikes import make, truth
from bottomless.oracle import Oracle, OracleError, QuadConfig, checked_class_probs


def brute(zk, Ws, kappa, thr, s=1.0):
    A = s * math.sqrt(2.0 * kappa)
    xg, wg = np.polynomial.legendre.leggauss(60)
    order = np.argsort(zk)
    zk, Ws = zk[order], Ws[order]
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])

    def logf_spike(k, p):  # z = zk[k] + p / W_k; other units saturated exactly
        z = zk[k] + p / Ws[k]
        f = A * signs[k] * np.tanh(p)  # others sum to 0 at this spike (alternating saturated units)
        return -0.5 * z * z - 0.5 * math.log(2 * math.pi) - 0.5 * (f / s) ** 2, z

    logs, zs = [], []
    # spikes: p in [-60, 60], graded
    pcuts = np.concatenate([-np.logspace(math.log10(60), -6, 80), [0.0], np.logspace(-6, math.log10(60), 80)])
    for k in range(5):
        for a, b in zip(pcuts[:-1], pcuts[1:]):
            p = 0.5 * (a + b) + 0.5 * (b - a) * xg
            lv, z = logf_spike(k, p)
            logs.append(lv + np.log(0.5 * (b - a) * wg / Ws[k])); zs.append(z)
    # plateau: everything outside the spike windows, density exp(-kappa) * phi(z) (units saturated)
    edges = [-14.0]
    for k in range(5):
        edges += [zk[k] - 60.0 / Ws[k], zk[k] + 60.0 / Ws[k]]
    edges.append(14.0)
    for a, b in zip(edges[0::2], edges[1::2]):
        cuts = np.unique(np.concatenate([np.linspace(a, b, 400), [t for t in thr if a < t < b]]))
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            z = 0.5 * (c0 + c1) + 0.5 * (c1 - c0) * xg
            lv = -0.5 * z * z - 0.5 * math.log(2 * math.pi) - kappa
            logs.append(lv + np.log(0.5 * (c1 - c0) * wg)); zs.append(z)
    L, Z = np.concatenate(logs), np.concatenate(zs)
    tot = logsumexp(L)
    cdf = [math.exp(logsumexp(L[Z <= t]) - tot) if np.any(Z <= t) else 0.0 for t in thr]
    return np.diff(np.concatenate([[0.0], cdf, [1.0]])), tot


if __name__ == "__main__":
    for W0, Wk, kappa, thr in ((1e11, 1e14, 40.3, (0.5,)), (1e12, 3e14, 40.3, (0.5,)), (1e13, 3e15, 40.3, (0.5,)),
                               (1e12, 3e14, 42.0, (0.5,)), (1e12, 3e14, 50.0, (0.5,)), (1e13, 3e15, 50.0, (0.5,))):
        inst, zk, Ws, A = make(W0, Wk, kappa, thr)
        x = np.array([[0.0, 0.0]])
        T, S, plat = truth(zk, Ws, kappa, thr)
        B, logZb = brute(zk, Ws, kappa, thr)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            post = Oracle(inst).posterior(x, breaks=np.asarray(thr))
            P, err = Oracle(inst).class_probs(x)
            P60, err60 = Oracle(inst, QuadConfig(drop_nats=60.0, tail_margin=60.0)).class_probs(x)
        try:
            checked_class_probs(inst, x); st = "accepts"
        except OracleError as e:
            st = f"raises({e.rows.tolist()})"
        logZ_truth_spikes = math.log(S.sum())
        print(f"W0={W0:.0e} Wk={Wk:.0e} kappa={kappa}: oracle P1={P[0, 1]:.6e} err={err[0]:.2e} checked_class_probs {st}; "
              f"truth P1={T[1]:.6e} brute P1={B[1]:.6e} (truth vs brute {abs(T[1] - B[1]):.1e}); |dP|={abs(P[0, 1] - T[1]):.2e}; "
              f"oracle log Z={post.log_norm[0]:.10f} vs log(spike mass)={logZ_truth_spikes:.10f} vs log Z (with plateau)="
              f"{math.log(S.sum() + plat):.10f}; drop_nats=60 oracle: P1={P60[0, 1]:.6e} err={err60[0]:.1e} |dP|={abs(P60[0, 1] - T[1]):.1e}; "
              f"warnings={len(wl)}", flush=True)
    # PIT path and moments on the strongest card
    inst, zk, Ws, A = make(1e13, 3e15, 40.3, (0.5,))
    x = np.array([[0.0, 0.0]])
    T, S, plat = truth(zk, Ws, 40.3, (0.5,))
    for zt in (0.5, 2.0, -1.0):
        post = Oracle(inst).posterior(x, breaks=np.array([zt]))
        Tz = (plat * ndtr(zt) + S[zk <= zt].sum()) / (plat + S.sum())
        print(f"PIT z={zt}: oracle cdf={post.cdf[0, 0]:.15f} err={post.err[0]:.1e} truth={Tz:.15f} |d|={abs(post.cdf[0, 0] - Tz):.2e}")
    mean, var, errm = Oracle(inst).moments(x)
    # truth moments: plateau contributes plat * (0, 1) for (E z, E z^2) about 0; spikes approx at zk with their mass
    Zt = plat + S.sum()
    m1 = (S * zk).sum() / Zt
    m2 = (plat * 1.0 + (S * zk ** 2).sum()) / Zt
    print(f"moments: oracle mean={mean[0]:.6e} var={var[0]:.6e} err={errm[0]:.1e}; truth (spikes as points) mean={m1:.6e} var={m2 - m1 * m1:.6e}")
    # mixed batch: the bad row among 511 ordinary rows of the same card (prior rows conditioned elsewhere)
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=512), np.full(512, 0.0)])
    X[17] = [0.0, 0.0]
    P_all, err_all = Oracle(inst).class_probs(X)
    P_one, err_one = Oracle(inst).class_probs(X[17:18])
    print(f"batch: row 17 P1={P_all[17, 1]:.3e} err={err_all[17]:.1e} (alone: {P_one[0, 1]:.3e}); flagged rows in batch: "
          f"{int((~(err_all <= 1e-8)).sum())}; max err over the batch={err_all.max():.2e}")
