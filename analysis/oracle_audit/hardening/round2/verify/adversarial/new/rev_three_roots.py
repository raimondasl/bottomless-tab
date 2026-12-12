"""Round-1 review card (review/three_roots.py + three_roots_check.py) on the round-2 oracle, public API only:
f(z) = (1/eps) tanh(eps z) - 2 delta tanh((z - z0) / delta), Laplace child observed at f(z0) (3 roots: z0, z0 +- 1.915 delta).
Truth: scipy quad split at the exact roots (brentq); spot rows cross-checked by a graded Gauss-Legendre integral.
Wider scan than round 1: delta 3e-7..1e-2, z0 over 41 values, sd_l in {0.02, 0.07, 0.2, 1.0}, row mu offsets."""
import math, sys, warnings
import numpy as np
from scipy import integrate, optimize
from scipy.special import logsumexp
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError
from bottomless.scm import Instance, Node

EPS = 1e-3

def inst_for(delta, z0, sd_l, thr_off=0.3):
    W = [[EPS, 1.0 / delta]]
    mech = Mechanism("mlp", 1, {"W": W, "c": [0.0, -z0 / delta], "v": [1.0 / EPS, -2.0 * delta]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("laplace", sd_l))]
    inst = Instance("synthetic-3roots", "classification", 2, nodes, 1, [z0 + thr_off], [0, 2])
    inst.validate()
    return inst, mech

def roots_of(mech, x, z0, delta):
    r = lambda z: x - float(mech(np.array([[z]]))[0])
    out = [z0]
    for s in (-1, 1):
        a, c = z0 + s * 1.0 * delta, z0 + s * 3.0 * delta
        if np.sign(r(a)) != np.sign(r(c)):
            out.append(optimize.brentq(r, min(a, c), max(a, c), xtol=1e-300, rtol=1e-15))
    return sorted(out)

def truth(mech, mu, x, sd_l, thr, rts, delta):
    b = sd_l / math.sqrt(2.0)
    f = lambda z: math.exp(-0.5 * (z - mu) ** 2 - abs(x - float(mech(np.array([[z]]))[0])) / b)
    z0 = rts[len(rts) // 2]
    cuts = sorted(set([mu - 13.0, mu + 13.0, thr] + rts + [z0 - 10 * delta, z0 + 10 * delta]))
    parts = [integrate.quad(f, a, e, limit=2000, epsabs=1e-300, epsrel=1e-14)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    return sum(p for p, e in zip(parts, cuts[1:]) if e <= thr + 1e-15) / sum(parts)

def gl_truth(mech, mu, x, sd_l, thr, rts, delta, K=4000):
    b = sd_l / math.sqrt(2.0)
    z0 = rts[len(rts) // 2]
    cuts = sorted(set([mu - 13.0, mu + 13.0, thr] + rts + [z0 + k * delta for k in (-30, -10, -3, 3, 10, 30)]))
    xg, wq = np.polynomial.legendre.leggauss(30)
    m0, m1 = [], []
    for a, e in zip(cuts[:-1], cuts[1:]):
        bnd = np.linspace(a, e, K + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * xg).ravel(); ww = (hw[:, None] * wq).ravel()
        lv = -0.5 * (z - mu) ** 2 - np.abs(x - mech(z[:, None])) / b
        (m0 if e <= thr + 1e-15 else m1).append(logsumexp(lv + np.log(ww)))
    L0, L1 = logsumexp(m0), logsumexp(m1)
    return math.exp(L0 - np.logaddexp(L0, L1))

if __name__ == "__main__":
    tot = dict(rows=0, silent8=0, silent9=0, flagged=0)
    worst = (0.0, "")
    for sd_l in (0.02, 0.07, 0.2, 1.0):
        for delta in (3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3, 1e-2):
            line = dict(rows=0, silent8=0, silent9=0, flagged=0, maxd=0.0, maxerr=0.0)
            for z0 in np.linspace(-0.5, 0.5, 41):
                z0 = float(z0)
                inst, mech = inst_for(delta, z0, sd_l)
                x = float(mech(np.array([[z0]]))[0])
                rts = roots_of(mech, x, z0, delta)
                mus = np.array([0.0, z0 - 0.5, z0 + 0.25])
                X = np.column_stack([mus, np.full(3, x)])
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    P, err = Oracle(inst).class_probs(X)
                for i, mu in enumerate(mus):
                    T = truth(mech, mu, x, sd_l, z0 + 0.3, rts, delta)
                    d = abs(P[i, 0] - T) if np.isfinite(P[i, 0]) else np.inf
                    fl = not (err[i] <= 1e-8)
                    line["rows"] += 1; line["flagged"] += fl
                    if not fl:
                        line["maxd"] = max(line["maxd"], d); line["maxerr"] = max(line["maxerr"], err[i])
                        if d > 1e-8:
                            line["silent8"] += 1
                        if d > 1e-9 and d > err[i]:
                            line["silent9"] += 1
                            G = gl_truth(mech, mu, x, sd_l, z0 + 0.3, rts, delta)
                            msg = f"sd_l={sd_l} delta={delta:g} z0={z0:+.3f} mu={mu:+.3f}: P0={P[i,0]:.15f} quad={T:.15f} GL={G:.15f} err={err[i]:.1e}"
                            print("  UNDER-REPORTED", msg, flush=True)
                            if d > worst[0]:
                                worst = (d, msg)
            for k in tot:
                tot[k] += line[k]
            print(f"sd_l={sd_l} delta={delta:g}: rows={line['rows']} flagged={line['flagged']} silent(>1e-8)={line['silent8']} "
                  f"under-reported(>1e-9,>err)={line['silent9']} max|dP| unflagged={line['maxd']:.1e} max err={line['maxerr']:.1e}", flush=True)
    print("TOTAL", tot, "worst", worst)
