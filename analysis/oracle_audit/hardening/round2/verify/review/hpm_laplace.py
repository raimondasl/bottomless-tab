"""Laplace-target variant of the hidden prior mode: mu is a panel edge (kink), but the prior's exponential flank
(scale b) decays within the gap between the edge and the panel's first Kronrod node (0.0043 of the panel) when the
hull spans ~1e5 b. Far modes from two Gaussian children with tanh mechanisms of amplitude ~500 noise sds."""
import os, sys, math, warnings, numpy as np
from scipy import integrate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bottomless
print("oracle from", bottomless.__file__)
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, checked_class_probs, OracleError
from bottomless.scm import Instance, Node

def make(D1, D2, delta, thr):
    b = Noise("laplace", 1.0).scale
    a1 = math.sqrt(2 * D1 / b + 2 * delta)
    a2 = math.sqrt(2 * D2 / b + 2 * delta)
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("laplace", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": -D1}, 0.0, a1), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": D2}, 0.0, a2), Noise("gaussian", 1.0))]
    inst = Instance("attack-hidden-laplace", "classification", 2, nodes, 1, [thr], [0, 2, 3])
    inst.validate()
    return inst, a1, a2, b

for D1, D2, delta in ((9e4, 9e4, 5.0), (9e4, 7e4, 5.0), (3e4, 3e4, 5.0)):
    thr = 1000.0
    inst, a1, a2, b = make(D1, D2, delta, thr)
    X = np.zeros((1, 3))
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(X)
    # truth: offset off = -(a1^2 + a2^2)/2; near mu the children are saturated (tanh = -1, +1 exactly)
    def g(z):
        s1 = 1.0 / np.cosh(z - D1); s2 = 1.0 / np.cosh(z + D2)
        return np.exp(-np.abs(z) / b + 0.5 * a1 * a1 * s1 * s1 + 0.5 * a2 * a2 * s2 * s2)
    mu_mass = 2 * b
    def far(c, a):
        w = 1.0 / a
        pts = [c - 60 * w, c - 10 * w, c - 3 * w, c, c + 3 * w, c + 10 * w, c + 60 * w]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sum(integrate.quad(g, lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0] for lo, hi in zip(pts[:-1], pts[1:]))
    mR, mL = far(D1, a1), far(-D2, a2)
    T0 = (mu_mass + mL) / (mu_mass + mL + mR)
    try:
        checked_class_probs(inst, X); strict = "checked_class_probs ACCEPTS"
    except OracleError as e:
        strict = "checked_class_probs raises"
    print(f"D1={D1:g} D2={D2:g} a1={a1:.1f} a2={a2:.1f} masses mu/left/right={mu_mass:.4f}/{mL:.4f}/{mR:.4f} truth P0={T0:.10f} "
          f"prod P0={P[0,0]:.10f} |dP|={abs(P[0,0]-T0):.3e} err={err[0]:.3e} warnings={len(wl)} {strict}")
