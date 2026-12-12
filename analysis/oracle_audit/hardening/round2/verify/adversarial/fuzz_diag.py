"""Diagnose fuzzer candidates: independent truth by composite Gauss-Legendre on a rigorous window (40 nodes per panel,
panel count doubled until the class probabilities agree to 1e-14; split at thresholds, Laplace-target kink and every
Laplace-child root found on a 2e6-point grid), plus production internals (window, hull, panels, flags)."""
import json
import math
import os
import sys
import warnings

import numpy as np
from scipy import optimize
from scipy.special import logsumexp

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
from reference_oracle import ReferenceOracle  # noqa: E402
from bottomless.oracle import Oracle, QuadConfig, _LogPost  # noqa: E402
from bottomless.scm import Instance  # noqa: E402

A = os.path.dirname(os.path.abspath(__file__))
recs = [json.loads(line) for line in open(os.path.join(A, "fuzz.jsonl"))]


def logpost(lp, z):
    return lp(z[None, :])[0]


def gl_truth(inst, lp, lo, hi, cuts, K0=2000):
    thr = np.asarray(inst.thresholds)
    x, wq = np.polynomial.legendre.leggauss(40)
    edges = sorted(set([lo, hi] + [c for c in cuts if lo < c < hi]))
    prev = None
    for K in (K0, 2 * K0, 4 * K0, 8 * K0):
        masses, cls = [], []
        for a, e in zip(edges[:-1], edges[1:]):
            n = max(4, int(K * (e - a) / (hi - lo)))
            bnd = np.linspace(a, e, n + 1)
            mid, hw = 0.5 * (bnd[:-1] + bnd[1:]), 0.5 * np.diff(bnd)
            z = (mid[:, None] + hw[:, None] * x).ravel()
            ww = (hw[:, None] * wq).ravel()
            masses.append(logsumexp(logpost(lp, z) + np.log(ww)))
            cls.append(int(np.searchsorted(thr, 0.5 * (a + e))))
        masses, cls = np.array(masses), np.array(cls)
        L = logsumexp(masses)
        P = np.array([math.exp(logsumexp(masses[cls == k]) - L) if (cls == k).any() else 0.0 for k in range(len(thr) + 1)])
        if prev is not None and np.abs(P - prev).max() < 1e-14:
            return P, np.abs(P - prev).max()
        prev = P
    return P, np.abs(P - prev).max()


for rec in recs:
    inst = Instance.from_card(rec["card"])
    X = np.array([rec["x"]])
    lp = _LogPost(inst, inst.latents_from_features(X))
    o = Oracle(inst)
    lo, hi, m, info = o._locate(lp)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        post = o.posterior(X, breaks=np.asarray(inst.thresholds))
        P, err = o.class_probs(X)
    # rigorous wide window for the truth: mu +- 40 prior sd, refined around the mass
    mu, sd = float(lp.mu[0]), inst.nodes[inst.target].noise.sd
    zz = np.linspace(mu - 40 * sd, mu + 40 * sd, 2_000_001)
    v = logpost(lp, zz)
    keep = np.flatnonzero(v > v.max() - 80)
    a, b = zz[max(keep[0] - 10, 0)], zz[min(keep[-1] + 10, zz.size - 1)]
    cuts = list(inst.thresholds)
    if inst.nodes[inst.target].noise.family == "laplace":
        cuts.append(mu)
    for mech, fixed, j, zc, nz in lp.children:
        if nz.family != "laplace":
            continue
        g = np.linspace(a, b, 2_000_001)
        r = zc[0] - mech.varying(fixed, j, g[None, :])[0]
        for i in np.flatnonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0):
            fn = lambda t: zc[0] - float(mech.varying(fixed, j, np.array([[t]]))[0, 0])  # noqa: E731
            cuts.append(optimize.brentq(fn, g[i], g[i + 1], xtol=1e-17) if r[i] != 0 else g[i])
    Pt, res = gl_truth(inst, lp, a, b, cuts)
    q = ReferenceOracle(inst).quadrature(X)
    kinds = [(inst.nodes[c].mechanism.kind, inst.nodes[c].noise.family, round(inst.nodes[c].noise.sd, 3))
             for c in inst.children(inst.target)]
    print(f"seed {rec['seed']} row {rec['row']}: target {inst.nodes[inst.target].noise.family} sd {sd:.3f}, children {kinds}, thr {np.round(inst.thresholds, 4)}")
    print(f"   production P={P[0]} err={err[0]:.1e} warnings={len(wl)} panels={post.panels[0]} window lo,hi=[{lo[0]:.5f},{hi[0]:.5f}] "
          f"m={m[0]:.4g} refined={'yes' if info['refined'] is not None else 'no'} flagged={info['flagged'][0]}")
    print(f"   GL truth   P={Pt} (resolution {res:.0e}), mass region [{a:.4f},{b:.4f}], cuts {np.round(sorted(cuts), 5).tolist()[:8]}")
    print(f"   reference  P={q['P'][0]} rel_err={q['rel_err'][0]:.1e} flags={q['flags'][0]}")
    print(f"   |prod-GL|={np.abs(P[0] - Pt).max():.2e}  |ref-GL|={np.abs(q['P'][0] - Pt).max():.2e}")
    # does a tighter production config fix it?
    for name, cfg in (("max_panels=8192,tol=1e-13", QuadConfig(max_panels=8192, tol=1e-13)),
                      ("coarse_points=1601", QuadConfig(coarse_points=1601, max_coarse_points=1601 * 64)),
                      ("panels=256", QuadConfig(panels=256))):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P2, e2 = Oracle(inst, cfg).class_probs(X)
        print(f"   production {name}: P={P2[0]} err={e2[0]:.1e} |dP|={np.abs(P2[0] - Pt).max():.1e}")
    np.savez(os.path.join(A, f"fuzz_diag_{rec['seed']}_{rec['row']}.npz"), zz=zz[::100], v=v[::100], lo=lo, hi=hi)
