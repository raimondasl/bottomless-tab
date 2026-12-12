"""Attack on step 3 (mass interval): the hull is built from SCAN points within drop_nats of the scan maximum, and mass
inside the window but outside [lo, hi] is not certified (only mass beyond the window is, by the tail bound).

Card: prior N(0, 1); one Gaussian child (sd s) with a 5-unit mlp square wave f = A sum_k (-1)^k tanh(W_k (z - z_k)),
observed at 0. Its residual is +-A on every plateau (log density kappa = A^2 / (2 s^2) nats below its peak) and 0 at
each transition z_k, so the posterior is 5 narrow spikes on a plateau kappa nats lower. The z_k are put EXACTLY on the
first scan grid (mu + 12 * linspace(-1, 1, 401)[198:203] = -0.12, -0.06, 0, 0.06, 0.12), so the scan sees all five
spikes, 5 points lie within 4 nats of the max (peak_ok), and every plateau point is kappa > 40 nats below: the hull is
[-0.18, 0.18] and the plateau outside it is dropped. Spike 0 (at z = mu = 0, W_0) carries almost all the spike mass
and has no round-off (its pre-activation terms are ~1); spikes 1-4 are 1000x narrower, so both posterior quantile nodes
(where the round-off estimate is taken) sit in spike 0.

Truth (cancellation-free): Z = e^-kappa * 1 + sum_k S_k, S_k = int phi(z) (exp(-kappa g(z)) - e^-kappa) dz over the
spike in the variable p = W_k (z - z_k) (scipy quad, exact tanh, no rounding of W z), g = tanh^2(p)."""
import math
import sys
import warnings

import numpy as np
from scipy import integrate
from scipy.special import ndtr

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, QuadConfig, _LogPost, checked_class_probs
from bottomless.scm import Instance, Node


def make(W0, Wk, kappa, thr, s=1.0):
    A = s * math.sqrt(2.0 * kappa)
    u = np.linspace(-1.0, 1.0, 401)
    zk = 0.0 + 12.0 * u[198:203]  # exactly the oracle's first scan points (mu = 0, half = 12 sd)
    Ws = np.array([Wk, Wk, W0, Wk, Wk])
    c = -(zk * Ws)  # pre-activation exactly 0 at each z_k in the oracle's float arithmetic
    v = A * np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    mech = Mechanism("mlp", 1, {"W": [Ws.tolist()], "c": c.tolist(), "v": v.tolist()})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("gaussian", s))]
    inst = Instance("adv-plateau-spikes", "classification", len(thr) + 1, nodes, 1, list(thr), [0, 2])
    inst.validate()
    return inst, zk, Ws, A


def truth(zk, Ws, kappa, thr):
    phi = lambda z: math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)  # noqa: E731
    S = []
    for z0, W in zip(zk, Ws):
        f = lambda p: phi(z0 + p / W) * (math.exp(-kappa * math.tanh(p) ** 2) - math.exp(-kappa)) / W  # noqa: E731
        val = sum(integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-13, limit=500)[0]
                  for a, b in ((-40.0, -2.0), (-2.0, 0.0), (0.0, 2.0), (2.0, 40.0)))
        S.append(val)
    S = np.array(S)
    plateau = math.exp(-kappa)
    Z = plateau + S.sum()
    cdf = [(plateau * ndtr(t) + S[zk <= t].sum()) / Z for t in thr]
    return np.diff(np.concatenate([[0.0], cdf, [1.0]])), S, plateau


if __name__ == "__main__":
    print("columns: W0 Wk kappa thr | oracle P | err | truth P | |dP| | strict | status | lo, hi")
    for W0, Wk in ((1e9, 1e12), (1e10, 1e13), (1e11, 1e14), (1e11, 1e13)):
        for kappa in (40.3, 41.0, 45.0):
            for thr in ((0.5,), (-0.5,), (0.03,)):
                inst, zk, Ws, A = make(W0, Wk, kappa, thr)
                x = np.array([[0.0, 0.0]])
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    P, err = Oracle(inst).class_probs(x)
                T, S, plateau = truth(zk, Ws, kappa, thr)
                d = float(np.abs(P[0] - T).max())
                try:
                    checked_class_probs(inst, x)
                    st = "accepts"
                except OracleError as e:
                    st = f"raises({e.rows.tolist()})"
                o = Oracle(inst)
                lp = _LogPost(inst, inst.latents_from_features(x))
                lo, hi, m, info = o._locate(lp)
                status = "SILENT" if (d > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
                print(f"W0={W0:.0e} Wk={Wk:.0e} kappa={kappa} thr={thr} | P={P[0].tolist()} | err={err[0]:.2e} | "
                      f"truth={T.tolist()} | |dP|={d:.2e} | {st} | {status} | hull=[{lo[0]:.4f}, {hi[0]:.4f}] "
                      f"spike mass shares {np.round(S / S.sum(), 5).tolist()} plateau/Z={plateau / (plateau + S.sum()):.2e}",
                      flush=True)
