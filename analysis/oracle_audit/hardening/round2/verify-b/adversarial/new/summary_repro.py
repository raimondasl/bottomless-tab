"""One-shot repro of this verifier's failing rows (public API only; each card passes Instance.validate).
 1. plateau below drop_nats outside the scan hull (plateau_spikes.py card W0=1e12, Wk=3e14, kappa=40.3, thr 0.5):
    class path via checked_class_probs and PIT path via posterior(strict=True);
 2. round-off in a minority component, single Gaussian product child (minority_product_gauss.py row);
 3. the same gap with a two-spike mlp child (minority_natural.py row), plus the translated control;
 4. zones() with reach = inf (zone_inf.py tiny_sd card, W = 1e20): one row and a 64-row batch raise ValueError."""
import math
import warnings

import numpy as np
from scipy.special import ndtr

import minority_natural as MN
import minority_product_gauss as MPG
import plateau_spikes as PS
import zone_inf as ZI
from bottomless.oracle import Oracle, checked_class_probs

warnings.simplefilter("ignore")
# 1
inst, zk, Ws, A = PS.make(1e12, 3e14, 40.3, (0.5,))
x = np.array([[0.0, 0.0]])
T, S, plat = PS.truth(zk, Ws, 40.3, (0.5,))
P, emax = checked_class_probs(inst, x)
print(f"1 plateau: checked_class_probs ACCEPTS, P1={P[0, 1]:.3e}, err_max={emax:.1e}; truth P1={T[1]:.6e}; |dP|={abs(P[0, 1] - T[1]):.2e}")
post = Oracle(inst).posterior(x, breaks=np.array([-1.0]), strict=True)
Tz = (plat * ndtr(-1.0) + S[zk <= -1.0].sum()) / (plat + S.sum())
print(f"  PIT z=-1 posterior(strict=True) ACCEPTS: cdf={post.cdf[0, 0]:.3e} err={post.err[0]:.1e}; truth {Tz:.6e}")
# 2
s, q, r0, r1, mu = 1e-3, 1e11, 0.0, 1.7, -2.8
inst = MPG.make(q, s, mu, r0, r1, 0.85)
T = MPG.truth(q, s, mu, r0, r1)
P, emax = checked_class_probs(inst, np.array([[0.0, 0.0]]))
print(f"2 product child, minority bump at z=1.7: checked_class_probs ACCEPTS, P1={P[0, 1]:.6e}, err_max={emax:.1e}; "
      f"truth {T:.6e}; |dP|={abs(P[0, 1] - T):.2e}")
# 3
W0, W1, z1, kappa = 3e11, 9e13, 0.7071, 60.0
inst, A = MN.make(W0, W1, 0.0, z1, kappa, 0.5 * z1)
T, S, plat = MN.truth(W0, W1, 0.0, z1, kappa, 0.5 * z1)
P, emax = checked_class_probs(inst, np.array([[0.0, A]]))
print(f"3 mlp two-spike child, minority spike at z=0.7071: checked_class_probs ACCEPTS, P1={P[0, 1]:.6e}, "
      f"err_max={emax:.1e}; truth {T[1]:.6e}; |dP|={abs(P[0, 1] - T[1]):.2e}")
# 4
inst, xi = ZI.card("tiny_sd", 1e20)
for n in (1, 64):
    rng = np.random.default_rng(0)
    X = np.column_stack([np.zeros(n), rng.normal(size=n), np.full(n, xi)])
    try:
        Oracle(inst).class_probs(X)
        print(f"4 zone overflow, {n} rows: returned")
    except Exception as e:  # noqa: BLE001
        print(f"4 zone overflow, {n} rows: RAISED {type(e).__name__}: {e}")
