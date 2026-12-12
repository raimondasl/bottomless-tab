"""Is the minority_natural error round-off? The same posterior shifted by -z1 (exact arithmetic would give the same
P): card A has the dominant spike at 0 and the minority spike at z1; card B has the prior mean at -z1, the dominant
spike at -z1 and the minority spike at 0, where floats are dense. Truths computed the same way for both."""
import math
import warnings
import numpy as np
from scipy import integrate
from scipy.special import ndtr
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node


def card(W0, W1, z0, z1, kappa, thr, mu):
    A = math.sqrt(2.0 * kappa)
    mech = Mechanism("mlp", 1, {"W": [[W0, W1]], "c": [-W0 * z0, -W1 * z1], "v": [A, -A]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": mu}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("gaussian", 1.0))]
    return Instance("adv-minority-shift", "classification", 2, nodes, 1, [thr], [0, 2]), A


def truth(W0, W1, z0, z1, kappa, thr, mu):
    phi = lambda z: math.exp(-0.5 * (z - mu) ** 2) / math.sqrt(2.0 * math.pi)  # noqa: E731
    S = []
    for zc, W in ((z0, W0), (z1, W1)):
        f = lambda p: phi(zc + p / W) * (math.exp(-kappa * math.tanh(p) ** 2) - math.exp(-kappa)) / W  # noqa: E731
        S.append(sum(integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-13, limit=500)[0]
                     for a, b in ((-40.0, -2.0), (-2.0, 0.0), (0.0, 2.0), (2.0, 40.0))))
    plat = math.exp(-kappa)
    p0 = (plat * ndtr(thr - mu) + S[0]) / (plat + sum(S))
    return np.array([p0, 1.0 - p0])


for kappa, W0, W1, z1 in ((60.0, 3e11, 9e13, 0.7071), (60.0, 1e11, 3e13, 0.7071), (50.0, 3e11, 9e13, 1.2345)):
    for name, z0_, z1_, mu in (("A: minority at z1", 0.0, z1, 0.0), ("B: shifted, minority at 0", -z1, 0.0, -z1)):
        thr = 0.5 * (z0_ + z1_)
        inst, A = card(W0, W1, z0_, z1_, kappa, thr, mu)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = Oracle(inst).class_probs(np.array([[0.0, A]]))
        T = truth(W0, W1, z0_, z1_, kappa, thr, mu)
        print(f"kappa={kappa} W0={W0:.0e} W1={W1:.0e} z1={z1} {name}: P1={P[0, 1]:.10e} truth={T[1]:.10e} "
              f"|dP|={abs(P[0, 1] - T[1]):.2e} err={err[0]:.1e}", flush=True)
