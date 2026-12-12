"""minority_product.py with a GAUSSIAN child (no kinks): f = q (z - r0)(z - r1), observed at 0, noise sd s, so the
likelihood is two Gaussian bumps of width s / q at the roots; the minority bump's terms q z^2, q z cancel. Truth per
bump in u = q (z - root) / s with the quadratic written out (scipy quad). Shifted control as before."""
import math
import warnings
import numpy as np
from scipy import integrate
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node


def make(q, s, mu, r0, r1, thr):
    mech = Mechanism("product", 1, {"w": [-q * (r0 + r1)], "b": q * r0 * r1, "pairs": [[0, 0, q]]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": mu}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("gaussian", s))]
    inst = Instance("adv-minority-product-g", "classification", 2, nodes, 1, [thr], [0, 2])
    inst.validate()
    return inst


def truth(q, s, mu, r0, r1):
    S = []
    for root, other in ((r0, r1), (r1, r0)):
        g = lambda u: math.exp(-0.5 * (root + u * s / q - mu) ** 2 - 0.5 * (u * (root - other + u * s / q)) ** 2) * s / q  # noqa: E731
        S.append(sum(integrate.quad(g, a, e, epsabs=0.0, epsrel=1e-13, limit=500)[0]
                     for a, e in ((-60.0, -5.0), (-5.0, 0.0), (0.0, 5.0), (5.0, 60.0))))
    return S[1] / (S[0] + S[1])



if __name__ == "__main__":
    n = silent = 0
    for s, q in ((1.0, 1e10), (1.0, 1e11), (1.0, 1e12), (1.0, 1e13), (1.0, 1e14), (1e-3, 1e11), (1e-3, 1e12)):
        for name, mu, r0, r1 in (("roots 0, 1; mu -5", -5.0, 0.0, 1.0), ("shifted: roots -1, 0; mu -6", -6.0, -1.0, 0.0),
                                 ("roots 0, 3; mu -1", -1.0, 0.0, 3.0), ("roots 0, 0.37; mu -14", -14.0, 0.0, 0.37),
                                 ("roots 0, 1.7; mu -2.8", -2.8, 0.0, 1.7)):
            thr = 0.5 * (r0 + r1)
            inst = make(q, s, mu, r0, r1, thr)
            T = truth(q, s, mu, r0, r1)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(np.array([[0.0, 0.0]]))
            d = abs(P[0, 1] - T)
            status = "SILENT" if (d > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            n += 1; silent += status == "SILENT"
            print(f"s={s} q={q:.0e} (bump width {s / q:.0e}) {name}: P1={P[0, 1]:.10e} truth={T:.10e} |dP|={d:.2e} "
                  f"err={err[0]:.1e} -> {status}", flush=True)
    print(f"rows={n} silent={silent}")
