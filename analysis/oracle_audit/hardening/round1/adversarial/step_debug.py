"""Debug the worst silent step row: panels around the step, K and G per panel, and the true panel masses."""
import math
import os
import sys
import warnings

import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step_feature import make, truth  # noqa: E402
from bottomless.oracle import NODES, W_GAUSS, W_KRONROD, Oracle, _LogPost  # noqa: E402

for prior_fam, a, r, b, c in (("laplace", 0.99, 4.0, 1e6, 0.3), ("gaussian", 0.6, 4.0, 1e6, None), ("gaussian", 0.99, 0.0, 1e3, 0.8)):
    A = a / 2
    cs = [c] if c is not None else list(np.linspace(0.3, 1.7, 29))
    for c in cs:
        inst = make(A, b, c, prior_fam=prior_fam)
        X = np.array([[0.0, r]])
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            o = Oracle(inst)
            post = o.posterior(X, breaks=np.asarray(inst.thresholds))
            P, err = o.class_probs(X)
        T = truth(inst, A, b, c, r, 1.0, (-1.5, 2.5), 2.0, prior_fam)
        d = np.abs(P[0] - T).max()
        if not (d > 1e-9 and d > err[0] and not wl):
            continue
        lp = _LogPost(inst, inst.latents_from_features(X))
        lo, hi, m, info = o._locate(lp)
        ref = info["refined"]
        print(f"{prior_fam} a={a} r={r} b={b:.0e} c={c:.4f}: P={P[0]} T={T} |dP|={d:.1e} err={err[0]:.1e} panels={post.panels[0]}")
        print(f"   hull [{lo[0]:.4f},{hi[0]:.4f}] m={m[0]:.3f} refined edges: {None if ref is None else np.round(ref[0][np.isfinite(ref[0])], 4).tolist()[:12]}")
        P_ = post.panels[0]
        extra = [] if ref is None else [ref]
        if prior_fam == "laplace":
            extra = [lp.mu[:, None]] + extra
        allb = [lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, P_ + 1)[None, :], np.asarray(inst.thresholds)[None, :]] + extra
        edges = np.unique(np.clip(np.concatenate(allb, axis=1)[0], lo[0], hi[0]))
        k = np.searchsorted(edges, c)
        pa, pb = edges[k - 1], edges[k]
        z = 0.5 * (pa + pb) + 0.5 * (pb - pa) * NODES
        nodes_rel = (z - c) * b
        print(f"   step panel [{pa:.5f},{pb:.5f}] width {pb-pa:.4f}; step offset from nodes in step widths (1/b): "
              f"min |z-c|*b = {np.abs(nodes_rel).min():.1f}")
        f = lambda t: math.exp(lp(np.array([[t]]))[0, 0] - m[0])  # noqa: E731
        vals = np.exp(lp(z[None, :])[0] - m[0]) * 0.5 * (pb - pa)
        Kp, Gp = (vals * W_KRONROD).sum(), (vals * W_GAUSS).sum()
        Tp = integrate.quad(f, pa, c, epsabs=1e-300, epsrel=1e-13, limit=500)[0] + integrate.quad(f, c, pb, epsabs=1e-300, epsrel=1e-13, limit=500)[0]
        print(f"   that panel: K={Kp:.8e} G={Gp:.8e} true={Tp:.8e}  |K-T|/T={abs(Kp-Tp)/Tp:.1e} |K-G|/T={abs(Kp-Gp)/Tp:.1e}")
        print(f"   log post around the step:", np.round(lp(np.array([[c - 1e-3, c - 3 / b, c, c + 3 / b, c + 1e-3]]))[0] - m[0], 3).tolist())
        break
