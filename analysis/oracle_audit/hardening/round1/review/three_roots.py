"""A Laplace mlp child whose residual has three roots inside one sign-change cell of the kink grid:
f(z) = (1/eps) tanh(eps z) - 2 delta tanh((z - z0) / delta), observed at f(z0). Roots at z0 and about z0 +- 1.915 delta.
max |f'| is about 1, so sd/slope passes the families' 0.05 floor. Truth from scipy quad split at the exact roots."""
import math, sys, warnings
import numpy as np
from scipy import integrate, optimize
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, QuadConfig, _LogPost
from bottomless.scm import Instance, Node

EPS = 1e-3

def inst_for(delta, z0, sd_l):
    W = [[EPS, 1.0 / delta]]
    mech = Mechanism("mlp", 1, {"W": W, "c": [0.0, -z0 / delta], "v": [1.0 / EPS, -2.0 * delta]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("laplace", sd_l))]
    return Instance("synthetic-3roots", "classification", 2, nodes, 1, [z0 + 0.3], [0, 2]), mech

def truth(mech, delta, z0, sd_l, x, thr):
    b = sd_l / math.sqrt(2.0)
    f = lambda z: float(mech(np.array([[z]]))[0])
    r = lambda z: x - f(z)
    # roots: z0 and the two outer ones
    roots = [z0]
    for s in (-1, 1):
        a, c = z0 + s * 1.0 * delta, z0 + s * 3.0 * delta
        roots.append(optimize.brentq(r, min(a, c), max(a, c), xtol=1e-300, rtol=1e-15))
    dens = lambda z: math.exp(-0.5 * z * z - abs(r(z)) / b)
    cuts = sorted(set([-12.0, 12.0, thr] + roots + [z0 - 10 * delta, z0 + 10 * delta]))
    parts = [integrate.quad(dens, a, e, limit=1000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    return sum(p for p, e in zip(parts, cuts[1:]) if e <= thr) / sum(parts), sorted(roots)

for sd_l in (0.07, 0.2):
    for delta in (1e-3, 1e-4, 3e-5, 1e-5, 3e-6):
        for z0 in (0.0, 0.1234, -0.377):
            inst, mech = inst_for(delta, z0, sd_l)
            x = float(mech(np.array([[z0]]))[0])
            X = np.array([[0.0, x]])
            lp = _LogPost(inst, inst.latents_from_features(X))
            o = Oracle(inst)
            lo, hi, _, info = o._locate(lp)
            k, flag = lp.kinks(lo, hi, QuadConfig())
            found = np.sort(k[0][np.isfinite(k[0])]) if k is not None else []
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                P, err = o.class_probs(X)
            t, roots = truth(mech, delta, z0, sd_l, x, z0 + 0.3)
            d = abs(P[0, 0] - t)
            silent = d > max(err[0], 1e-10) and not w
            print(f"sd_l={sd_l} delta={delta:.0e} z0={z0:+.4f}: roots found {len(found)}/3, kink flag {bool(flag[0])}, "
                  f"P0={P[0,0]:.12f} truth={t:.12f} |dP|={d:.2e} err={err[0]:.2e} warn={len(w)} detail_refined={info['refined'] is not None}"
                  + ("  SILENT" if silent else ""))
            sys.stdout.flush()
