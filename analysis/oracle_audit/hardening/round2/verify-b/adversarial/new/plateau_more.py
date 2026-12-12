"""plateau_spikes card, part 2.
(a) PIT path, moments and a mixed 512-row batch on the accepted card W0=1e12, Wk=3e14, kappa=40.3.
(b) Round-off in a minority component: kappa = 60 (plateau mass ~1e-15, irrelevant), thresholds BETWEEN spikes, so P
    depends on the outer spikes' masses (each ~0.1-0.3% of the total, all outside the 1%/99% quantile nodes where the
    round-off estimate is taken). Their pre-activations W_k z ~ 1e13 carry rounding of ~1e-3 of the unit's width."""
import math
import warnings

import numpy as np
from scipy.special import ndtr

from plateau_spikes import make, truth
from bottomless.oracle import Oracle, OracleError, checked_class_probs

if __name__ == "__main__":
    inst, zk, Ws, A = make(1e12, 3e14, 40.3, (0.5,))
    x = np.array([[0.0, 0.0]])
    T, S, plat = truth(zk, Ws, 40.3, (0.5,))
    for zt in (0.5, 2.0, -1.0, 0.03):
        post = Oracle(inst).posterior(x, breaks=np.array([zt]))
        Tz = (plat * ndtr(zt) + S[zk <= zt].sum()) / (plat + S.sum())
        print(f"PIT z={zt} (err<=1e-8 means strict accepts): oracle cdf={post.cdf[0, 0]:.15f} err={post.err[0]:.1e} truth={Tz:.15f} "
              f"|d|={abs(post.cdf[0, 0] - Tz):.2e}", flush=True)
    mean, var, errm = Oracle(inst).moments(x)
    Zt = plat + S.sum()
    m1 = (S * zk).sum() / Zt
    m2 = (plat * 1.0 + (S * zk ** 2).sum()) / Zt
    print(f"moments: oracle mean={mean[0]:.6e} var={var[0]:.6e} err={errm[0]:.1e}; truth (spikes as points, plateau N(0,1)) "
          f"mean={m1:.6e} var={m2 - m1 * m1:.6e} (|dvar|={abs(var[0] - (m2 - m1 * m1)):.1e})", flush=True)
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=512), np.zeros(512)])
    X[17] = [0.0, 0.0]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P_all, err_all = Oracle(inst).class_probs(X)
    P_one, err_one = Oracle(inst).class_probs(X[17:18])
    try:
        checked_class_probs(inst, X); st = "accepts the batch"
    except OracleError as e:
        st = f"raises on rows {e.rows.tolist()[:10]}"
    print(f"batch of 512: row 17 P1={P_all[17, 1]:.3e} err={err_all[17]:.1e} (alone {P_one[0, 1]:.3e}, truth {T[1]:.3e}); "
          f"rows flagged: {int((~(err_all <= 1e-8)).sum())}; max err={err_all.max():.1e}; checked_class_probs {st}", flush=True)

    print("\n(b) round-off in minority spikes, kappa = 60, thresholds between spikes")
    for W0, Wk in ((1e10, 1e13), (1e11, 3e13), (1e11, 1e14), (1e12, 3e14), (1e12, 1e15)):
        for thr in ((0.09,), (-0.09,), (0.03,), (-0.03,)):
            inst, zk, Ws, A = make(W0, Wk, 60.0, thr)
            T, S, plat = truth(zk, Ws, 60.0, thr)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(x)
            d = float(np.abs(P[0] - T).max())
            status = "SILENT" if (d > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            print(f"W0={W0:.0e} Wk={Wk:.0e} thr={thr}: P0={P[0, 0]:.12f} truth={T[0]:.12f} |dP|={d:.2e} err={err[0]:.1e} "
                  f"-> {status}; outer spike shares {np.round(S / S.sum(), 5).tolist()}", flush=True)
