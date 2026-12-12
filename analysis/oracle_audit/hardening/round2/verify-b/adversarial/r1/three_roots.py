"""Adversarial N3: a Laplace child whose residual has THREE roots inside one cell of the 129-point kink grid, so the
cell shows a sign change and is bracketed once: bisection finds one root, and the 'hides' test (no sign change) never
looks at the other two. The extra pair is a shallow dip (depth delta, width eps) near a local max of an N-shaped mlp
child f(z) = alpha*L*tanh(z/L) - A*tanh(z/w); if no Kronrod node lands in the dip the node check misses it too.
Truth: scipy quad split at all three roots (found by brentq on a 1e6-point grid of the N region), the threshold and mu.
"""
import math, os, sys, warnings
import numpy as np
from scipy import integrate, optimize
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")))  # repo root
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, QuadConfig, _LogPost
from bottomless.scm import Instance, Node
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from compat import kinks_compat

def make(A=0.02, w=0.004, alpha=1.0, L=100.0, sd_c=3.0, thr=0.5, sd_y=1.0):
    mlp = Mechanism("mlp", 1, {"W": [[1.0 / L, 1.0 / w]], "c": [0.0, 0.0], "v": [alpha * L, -A]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", sd_y)),
             Node([1], mlp, Noise("laplace", sd_c))]
    return Instance("adv-three-roots", "classification", 2, nodes, 1, [thr], [0, 2])

def f_of(inst, z):
    return inst.nodes[2].mechanism(np.asarray(z, float)[:, None])

def roots(inst, xc, a, b, n=1_000_001):
    g = np.linspace(a, b, n); r = xc - f_of(inst, g)
    idx = np.flatnonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0)
    fn = lambda z: xc - float(f_of(inst, np.array([z]))[0])
    return [optimize.brentq(fn, g[i], g[i + 1], xtol=1e-17, rtol=1e-15) for i in idx if r[i] != r[i + 1]]

def truth(inst, mu, xc, rts):
    pr, ch = inst.nodes[1].noise, inst.nodes[2].noise
    b = ch.scale
    f = lambda z: math.exp(-0.5 * ((z - mu) / pr.sd) ** 2 - abs(xc - float(f_of(inst, np.array([z]))[0])) / b)
    thr = inst.thresholds[0]
    cuts = sorted(set([mu - 14 * pr.sd, mu + 14 * pr.sd, thr] + list(rts)))
    parts = [integrate.quad(f, a, e, limit=2000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    lo = sum(p for p, e in zip(parts, cuts[1:]) if e <= thr + 1e-15)
    return lo / sum(parts)

if __name__ == "__main__":
    out = []
    for A, w in ((0.02, 0.004), (0.05, 0.01)):
        inst = make(A=A, w=w)
        u = -math.atanh(math.sqrt(1 - w / A)) * w  # local max of f where f' = 0 (alpha = 1, L large)
        zm = optimize.minimize_scalar(lambda z: -float(f_of(inst, np.array([z]))[0]), bounds=(u - w, u + w), method="bounded",
                                      options={"xatol": 1e-14}).x
        fmax = float(f_of(inst, np.array([zm]))[0])
        for delta in (1e-5, 1e-4, 1e-3):
            xc = fmax - delta
            rts = roots(inst, xc, zm - 5 * w, zm + 5 * A + 10 * w)
            n_silent = n_flag = n_ok = n_onecell = 0
            worst = (0.0, None)
            for mu in np.linspace(-1.0, 1.0, 81):
                X = np.array([[mu, xc]])
                lp = _LogPost(inst, inst.latents_from_features(X))
                o = Oracle(inst)
                lo, hi, m, info = o._locate(lp)
                grid = lo[0] + (hi[0] - lo[0]) * np.linspace(0, 1, o.cfg.kink_grid)
                cell = np.searchsorted(grid, rts)
                onecell = len(set(cell.tolist())) == 1
                k, flag = kinks_compat(lp, lo, hi, o.cfg)
                found = np.sort(k[0][np.isfinite(k[0])])
                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    P, err = o.class_probs(X)
                T = truth(inst, mu, xc, rts)
                d = abs(P[0, 0] - T)
                silent = d > 1e-9 and d > err[0] and not wl
                n_onecell += onecell
                n_silent += silent; n_flag += bool(np.isinf(err[0]) or wl); n_ok += (d <= max(1e-9, err[0]))
                if silent and d > worst[0]:
                    worst = (d, dict(mu=mu, P0=P[0, 0], truth=T, err=err[0], found=found.tolist(), roots=rts, onecell=onecell))
                out.append((A, w, delta, mu, onecell, len(found), P[0, 0], T, d, err[0], len(wl)))
            eps = rts[1] - rts[0] if len(rts) == 3 else float("nan")
            print(f"A={A} w={w} delta={delta:.0e}: roots={np.round(rts, 6).tolist()} pair gap={eps:.2e}; rows=81, "
                  f"all 3 roots in one kink cell: {n_onecell}; SILENT (|dP|>1e-9, >err, no warning): {n_silent}; "
                  f"flagged/warned: {n_flag}; correct: {n_ok}", flush=True)
            if worst[1]:
                print("   worst silent:", {k: (np.round(v, 12) if isinstance(v, float) else v) for k, v in worst[1].items()}, f"|dP|={worst[0]:.2e}")
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "three_roots_rows_new.npy"), np.array(out))
