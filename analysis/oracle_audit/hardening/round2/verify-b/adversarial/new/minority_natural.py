"""The minority round-off gap without any grid alignment: two spikes only, at arbitrary positions. Card: prior N(0, 1);
one Gaussian child (sd 1) with a 2-unit mlp f = A [tanh(W0 (z - z0)) - tanh(W1 (z - z1))], observed at A, so the
residual is +-A on the plateaus (kappa = A^2 / 2 nats below the peak) and 0 at z0 and z1. The dominant spike sits near
0 (z0 = 1e-3, little round-off), the minority spike at z1 (0.3 to 2) is ratio times narrower (0.1-1% of the mass) and
its pre-activation W1 z ~ 1e13-1e14 carries round-off; both 1%/99% quantile nodes, where the round-off estimate is
taken, lie in the dominant spike. Threshold between the spikes, so P1 = the minority share. Truth: quad per spike in
p = W (z - z_k) (exact tanh) plus the plateau in closed form."""
import math
import warnings

import numpy as np
from scipy import integrate
from scipy.special import ndtr

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node


def make(W0, W1, z0, z1, kappa, thr):
    A = math.sqrt(2.0 * kappa)
    mech = Mechanism("mlp", 1, {"W": [[W0, W1]], "c": [-W0 * z0, -W1 * z1], "v": [A, -A]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("gaussian", 1.0))]
    inst = Instance("adv-minority", "classification", 2, nodes, 1, [thr], [0, 2])
    inst.validate()
    return inst, A


def truth(W0, W1, z0, z1, kappa, thr):
    phi = lambda z: math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)  # noqa: E731
    S = []
    for zc, W in ((-W0 * z0 / -W0, W0), (-W1 * z1 / -W1, W1)):  # centre -c / W as the card defines it
        f = lambda p: phi(zc + p / W) * (math.exp(-kappa * math.tanh(p) ** 2) - math.exp(-kappa)) / W  # noqa: E731
        S.append(sum(integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-13, limit=500)[0]
                     for a, b in ((-40.0, -2.0), (-2.0, 0.0), (0.0, 2.0), (2.0, 40.0))))
    plat = math.exp(-kappa)
    Z = plat + sum(S)
    p0 = (plat * ndtr(thr) + S[0]) / Z
    return np.array([p0, 1.0 - p0]), S, plat


Z0 = 0.0

if __name__ == "__main__":
    import sys
    Z0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    n = silent = flagged = 0
    worst = (0.0, "")
    for kappa in (50.0, 60.0):
        for W0 in (3e10, 1e11, 3e11):
            for ratio in (150.0, 300.0, 1000.0):
                for z1 in (0.3137, 0.7071, 1.2345, 1.9):
                    W1 = W0 * ratio
                    z0 = Z0
                    thr = 0.5 * (z0 + z1)
                    inst, A = make(W0, W1, z0, z1, kappa, thr)
                    T, S, plat = truth(W0, W1, z0, z1, kappa, thr)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        P, err = Oracle(inst).class_probs(np.array([[0.0, A]]))
                    d = float(np.abs(P[0] - T).max())
                    n += 1
                    fl = not err[0] <= 1e-8
                    flagged += fl
                    line = (f"kappa={kappa} W0={W0:.0e} W1={W1:.1e} z1={z1}: P1={P[0, 1]:.10e} truth={T[1]:.10e} "
                            f"|dP|={d:.2e} err={err[0]:.1e} minority share {S[1] / sum(S):.2e} W1*z1={W1 * z1:.1e}")
                    if d > 1e-8 and not fl:
                        silent += 1
                        print("SILENT", line, flush=True)
                        if d > worst[0]:
                            worst = (d, line)
    print(f"rows={n} flagged={flagged} silent(>1e-8, err<=1e-8)={silent}")
    print("worst:", worst)
