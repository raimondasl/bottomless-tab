"""N2 adversarial: (a) the audit's plateau + spike card at far sharper spikes than the regression test (b up to 1e17);
(b) K aligned tanh children, each with its residual change per grid step just under tv_frac (the rule takes the max
over children, not the sum), so the combined spike is sqrt(K) narrower than any single child resolves, on a plateau;
(c) the same with Laplace children (K coincident kinks); (d) spikes just above / below the 40-nat live cut.
Truth: scipy quad on the 1-D posterior written out here, split at the spike centre +- 60 widths and the threshold."""
import math
import os
import sys
import warnings

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))  # repo root
from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402


def inst_k(K, b, centre, A, sd_c, fam="gaussian", sd_prior=2.0, thr=0.5):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", sd_prior))]
    for _ in range(K):
        nodes.append(Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * centre}, 0.0, A), Noise(fam, sd_c)))
    return Instance("adv-n2", "classification", 2, nodes, 1, [thr], [0] + list(range(2, 2 + K)))


def truth(inst, K, b, centre, A, sd_c, fam, xc, sd_prior=2.0, thr=0.5):
    nz = Noise(fam, sd_c)

    def logf(z):
        r = xc - A * np.tanh(b * (z - centre))
        return stats.norm.logpdf(z, 0, sd_prior) + K * nz.logpdf(np.atleast_1d(r))[0]

    zs = np.linspace(-12 * sd_prior, 12 * sd_prior, 200001)
    top = max(float(np.max([logf(z) for z in zs[::50]])), float(logf(centre)))
    f = lambda z: math.exp(logf(z) - top)  # noqa: E731
    w = 60.0 / (b * A / sd_c) if b * A / sd_c > 0 else 1.0
    cuts = sorted(set([-12 * sd_prior, 12 * sd_prior, thr, centre, max(-12 * sd_prior, centre - w), min(12 * sd_prior, centre + w)]))
    parts = [integrate.quad(f, a, e, limit=2000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    return sum(p for p, e in zip(parts, cuts[1:]) if e <= thr + 1e-15) / sum(parts)


def check(label, K, b, centre, A, sd_c, fam="gaussian", xc=0.0):
    inst = inst_k(K, b, centre, A, sd_c, fam)
    X = np.concatenate([[0.0], np.full(K, xc)])[None, :]
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = Oracle(inst).class_probs(X)
        T = truth(inst, K, b, centre, A, sd_c, fam, xc)
        d = abs(P[0, 0] - T)
        status = "ok" if d <= max(1e-9, err[0]) else ("FLAGGED" if (not np.isfinite(err[0]) or wl) else "SILENT")
        print(f"{label}: P0={P[0,0]:.12f} err={err[0]:.1e} warn={len(wl)} truth={T:.12f} |dP|={d:.1e} -> {status}", flush=True)
        return status
    except Exception as e:  # noqa: BLE001
        print(f"{label}: RAISED {type(e).__name__}: {str(e)[:80]}", flush=True)
        return "RAISED"


res = []
print("(a) plateau + spike, one tanh child (A/sd = 6.3), sharper than the regression test")
for b in (1e8, 1e10, 1e12, 1e14, 1e15, 1e16, 1e17):
    for centre in (0.06, 0.0137, 0.031):
        res.append(check(f"  b={b:.0e} centre={centre}", 1, b, centre, 1.0, 1.0 / 6.3))
print("(b) K aligned gaussian tanh children, each just under tv_frac per step (rho ~ 0.99); A/sd = 2 -> plateau 2K nats")
step = 2 * 12 * 2.0 / 400
for K in (4, 10, 20):
    for rho in (0.5, 0.99):
        sd_c = 1.0
        A = 2.0
        b = rho * sd_c / (A * step)
        for centre in (0.0, step / 2, step / 3, 0.0137):
            res.append(check(f"  K={K} rho={rho} b={b:.3g} centre={centre:.4f}", K, b, centre, A, sd_c))
print("(c) the same with laplace children (K coincident kinks)")
for K in (4, 10, 20):
    for rho in (0.5, 0.99):
        A, sd_c = 2.0, 1.0
        b = rho * Noise("laplace", sd_c).scale / (A * step)
        for centre in (0.0, step / 2, 0.0137):
            res.append(check(f"  K={K} rho={rho} b={b:.3g} centre={centre:.4f}", K, b, centre, A, sd_c, "laplace"))
print("(d) spike height relative to the plateau near the 40-nat live cut: A/sd chosen so the plateau sits 35..45 nats down")
for A_over in (8.37, 8.94, 9.0, 9.49):
    for b in (1e3, 1e6):
        res.append(check(f"  plateau {A_over**2/2:.1f} nats down b={b:.0e}", 1, b, 0.0137, 1.0, 1.0 / A_over))
print("summary:", {k: res.count(k) for k in set(res)})
