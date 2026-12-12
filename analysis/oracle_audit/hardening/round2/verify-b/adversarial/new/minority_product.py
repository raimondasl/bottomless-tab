"""The minority round-off gap with no mlp and no grid alignment: one Laplace child with a PRODUCT mechanism
f = q z^2 - q z (roots at 0 and 1), observed at 0, so the likelihood is two V-spikes of width b / q at z = 0 and z = 1
(|f'| = q at both roots), dead elsewhere. The target prior N(mu, 1) with mu = -5 puts e^-5.5 / (1 + e^-5.5) = 0.41% of
the mass on the spike at z = 1, where f's terms q z^2 and q z are ~q and cancel: the residual is computed with an
absolute error ~eps q, i.e. the kink moves by ~eps of the unit interval, a few % of the spike width. Both 1%/99%
quantile nodes lie in the z = 0 spike, where the terms are ~1, so the round-off estimate is ~1e-14.
Truth: P1 = phi(6) / (phi(5) + phi(6)) up to relative O(b / q) (each spike's mass is phi(root - mu) 2b / q
(1 + O(b/q))); computed exactly below with the quadratic written out, per spike in u = q (z - root) / b.
Also the shifted control (mu = -6, roots at -1 and 0: the same posterior translated by -1, minority spike at 0)."""
import math
import warnings

import numpy as np
from scipy import integrate

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node


def make(q, b, mu, r0, r1, thr):
    # f = q (z - r0) (z - r1) = q z^2 - q (r0 + r1) z + q r0 r1
    lap_sd = b * math.sqrt(2.0)
    mech = Mechanism("product", 1, {"w": [-q * (r0 + r1)], "b": q * r0 * r1, "pairs": [[0, 0, q]]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": mu}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("laplace", lap_sd))]
    inst = Instance("adv-minority-product", "classification", 2, nodes, 1, [thr], [0, 2])
    inst.validate()
    return inst


def truth(q, b, mu, r0, r1):
    S = []
    for root, other in ((r0, r1), (r1, r0)):
        # z = root + u b / q; |f| = q |z - root| |z - other| = b |u| |root - other + u b / q|
        g = lambda u: math.exp(-0.5 * (root + u * b / q - mu) ** 2 - abs(u) * abs(root - other + u * b / q)) * b / q  # noqa: E731
        S.append(sum(integrate.quad(g, a, e, epsabs=0.0, epsrel=1e-13, limit=500)[0]
                     for a, e in ((-200.0, -20.0), (-20.0, 0.0), (0.0, 20.0), (20.0, 200.0))))
    return S[1] / (S[0] + S[1])


if __name__ == "__main__":
    for b, q in ((1.0, 1e10), (1.0, 1e12), (1.0, 1e13), (1.0, 1e14), (1e-3, 1e11), (1e-3, 1e12)):
        for name, mu, r0, r1 in (("roots 0, 1; mu -5", -5.0, 0.0, 1.0), ("shifted: roots -1, 0; mu -6", -6.0, -1.0, 0.0),
                                 ("roots 0, 3; mu -1 (minority at 3)", -1.0, 0.0, 3.0)):
            thr = 0.5 * (r0 + r1)
            inst = make(q, b, mu, r0, r1, thr)
            T = truth(q, b, mu, r0, r1)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(np.array([[0.0, 0.0]]))
            d = abs(P[0, 1] - T)
            try:
                checked_class_probs(inst, np.array([[0.0, 0.0]])); st = "accepts"
            except OracleError:
                st = "raises"
            status = "SILENT" if (d > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            print(f"b={b} q={q:.0e} (spike width {b / q:.0e}) {name}: P1={P[0, 1]:.10e} truth={T:.10e} |dP|={d:.2e} "
                  f"err={err[0]:.1e} checked_class_probs {st} -> {status}", flush=True)
