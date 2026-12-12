"""Independent check of two silent step rows: composite Gauss-Legendre truth (40 nodes x 200k panels over +-60 prior
sds, split at mu, the step centre and the thresholds), the reference oracle, and production at tighter settings."""
import math, os, sys, warnings
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial"))  # round1/adversarial: step_feature
from step_feature import make, truth
from reference_oracle import ReferenceOracle
from bottomless.oracle import Oracle, QuadConfig, _LogPost, checked_class_probs
def gl(inst, X, cuts, L, K):
    lp = _LogPost(inst, inst.latents_from_features(X)); thr = np.asarray(inst.thresholds)
    x, wq = np.polynomial.legendre.leggauss(40); edges = sorted(set([-L, L] + cuts))
    ms, cl = [], []
    for a, e in zip(edges[:-1], edges[1:]):
        n = max(8, int(K * (e - a) / (2 * L)))
        bnd = np.linspace(a, e, n + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * x).ravel(); ww = (hw[:, None] * wq).ravel()
        ms.append(logsumexp(lp(z[None, :])[0] + np.log(ww))); cl.append(np.searchsorted(thr, 0.5 * (a + e)))
    ms, cl = np.array(ms), np.array(cl); Lt = logsumexp(ms)
    return np.array([math.exp(logsumexp(ms[cl == k]) - Lt) for k in range(len(thr) + 1)])
for prior, a, r, b, c in (("laplace", 0.5, 0.0, 80.0, 0.42), ("laplace", 0.99, 4.0, 1e6, 0.3), ("gaussian", 0.99, 1.0, 1e6, None)):
    A = a / 2
    if c is None:  # find the silent position for this setting
        for cc in np.linspace(0.3, 1.7, 29):
            inst = make(A, b, cc, prior_fam=prior); X = np.array([[0.0, r]])
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
            T = truth(inst, A, b, cc, r, 1.0, (-1.5, 2.5), 2.0, prior)
            if np.abs(P[0] - T).max() > max(1e-9, err[0]) and not wl and np.isfinite(err[0]):
                c = cc; break
    if c is None:
        print(f'{prior} a={a} r={r} b={b:.0e}: no silent position among 29 (the round-1 search found one)'); continue
    inst = make(A, b, c, prior_fam=prior); X = np.array([[0.0, r]])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
    cuts = [0.0, c, -1.5, 2.5] + [c - k / b for k in (1, 3, 10, 40)] + [c + k / b for k in (1, 3, 10, 40)]
    G1, G2 = gl(inst, X, cuts, 120.0, 200_000), gl(inst, X, cuts, 120.0, 400_000)
    try:
        q = ReferenceOracle(inst).quadrature(X); rs = f"ref P={q['P'][0]} rel_err={q['rel_err'][0]:.0e} |ref-GL|={np.abs(q['P'][0]-G2).max():.1e}"
    except Exception as e:
        rs = f"ref raised {type(e).__name__}"
    try:
        Pc, em = checked_class_probs(inst, X); cs = f"checked_class_probs ACCEPTS (err_max {em:.1e})"
    except Exception as e:
        cs = f"checked_class_probs raises {type(e).__name__}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); Pt, et = Oracle(inst, QuadConfig(panels=512)).class_probs(X)
    print(f"{prior} a={a} r={r} b={b:g} c={c:.4f} (child sd/max slope = {1/(A*b):.3g}):")
    print(f"   production P={P[0]} err={err[0]:.1e} warnings={len(wl)} | GL truth {G2} (GL res {np.abs(G1-G2).max():.0e}) | |dP|={np.abs(P[0]-G2).max():.2e}")
    print(f"   {rs}; {cs}; production panels=512: |dP|={np.abs(Pt[0]-G2).max():.1e} err={et[0]:.1e}")
