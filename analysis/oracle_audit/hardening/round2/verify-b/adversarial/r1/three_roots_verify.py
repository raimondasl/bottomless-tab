"""Verify the silent three-root rows: (1) independent truth by composite Gauss-Legendre (40 nodes x 20,000 panels per
piece, split at all roots / threshold), (2) production with every root inserted (monkeypatched kinks) must match,
(3) strict / checked_class_probs accept the wrong answer, (4) the pre-hardening oracle, (5) reference oracle."""
import math, sys, os, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1"))  # round1/: oracle_old (b3782e1, from git)
from three_roots import make, f_of, roots, truth
from scipy import optimize
from scipy.special import logsumexp
import bottomless.oracle as O
from bottomless.oracle import Oracle, _LogPost, checked_class_probs
import oracle_old
from reference_oracle import ReferenceOracle

def gl_truth(inst, mu, xc, rts, K=20000):
    pr, ch = inst.nodes[1].noise, inst.nodes[2].noise
    thr = inst.thresholds[0]
    cuts = sorted(set([mu - 14 * pr.sd, mu + 14 * pr.sd, thr] + list(rts)))
    x, wq = np.polynomial.legendre.leggauss(40)
    m0, m1 = [], []
    for a, e in zip(cuts[:-1], cuts[1:]):
        bnd = np.linspace(a, e, K + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * x).ravel(); ww = (hw[:, None] * wq).ravel()
        lv = -0.5 * ((z - mu) / pr.sd) ** 2 - np.abs(xc - f_of(inst, z)) / ch.scale
        (m0 if e <= thr + 1e-15 else m1).append(logsumexp(lv + np.log(ww)))
    L0, L1 = logsumexp(m0), logsumexp(m1)
    return math.exp(L0 - np.logaddexp(L0, L1))

cases = [(0.02, 0.004, 1e-4), (0.05, 0.01, 1e-4)]
rows = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "three_roots_rows.npy"))  # round 1's rows (round1/adversarial/three_roots.py)
for A, w, delta in cases:
    inst = make(A=A, w=w)
    sel = rows[(rows[:, 0] == A) & (rows[:, 1] == w) & (rows[:, 2] == delta)]
    silent = sel[(sel[:, 8] > 1e-9) & (sel[:, 8] > sel[:, 9]) & (sel[:, 10] == 0)]
    for row in silent:
        mu = row[3]
        zm = optimize.minimize_scalar(lambda z: -float(f_of(inst, np.array([z]))[0]), bounds=(-3 * w, 0), method="bounded",
                                      options={"xatol": 1e-14}).x
        xc = float(f_of(inst, np.array([zm]))[0]) - delta
        rts = roots(inst, xc, zm - 5 * w, zm + 5 * A + 10 * w)
        X = np.array([[mu, xc]])
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
        T1, T2 = truth(inst, mu, xc, rts), gl_truth(inst, mu, xc, rts)
        orig = O._LogPost.kinks
        O._LogPost.kinks = lambda self, rows, lo, hi, cfg: (np.zeros(len(rts), dtype=int), np.array(rts, dtype=float), np.zeros(self.mu.shape[0], dtype=bool))
        try:
            Pk, ek = Oracle(inst).class_probs(X)
        finally:
            O._LogPost.kinks = orig
        try:
            Ps, es = checked_class_probs(inst, X); strict = f"checked_class_probs ACCEPTS: P0={Ps[0,0]:.12f} err_max={es:.1e}"
        except Exception as e:
            strict = f"checked_class_probs raises {type(e).__name__}"
        with warnings.catch_warnings(record=True) as wo:
            warnings.simplefilter("always"); Po, eo = oracle_old.Oracle(inst).class_probs(X)
        try:
            q = ReferenceOracle(inst).quadrature(X); rs = f"ref P0={q['P'][0,0]:.12f} flags={q['flags'][0]} rel_err={q['rel_err'][0]:.1e}"
        except Exception as e:
            rs = f"ref raises {type(e).__name__}: {str(e)[:60]}"
        print(f"A={A} w={w} delta={delta:g} mu={mu:+.3f}: roots={np.round(rts, 6).tolist()}")
        print(f"   hardened P0={P[0,0]:.12f} err={err[0]:.1e} warnings={len(wl)} | truth quad={T1:.12f} GL={T2:.12f} |quad-GL|={abs(T1-T2):.1e}"
              f" | |dP|={abs(P[0,0]-T2):.2e}")
        print(f"   hardened with all 3 roots inserted: P0={Pk[0,0]:.12f} err={ek[0]:.1e} |dP|={abs(Pk[0,0]-T2):.1e}")
        print(f"   {strict}")
        print(f"   pre-hardening oracle: P0={Po[0,0]:.12f} err={eo[0]:.1e} warnings={len(wo)} |dP|={abs(Po[0,0]-T2):.2e}")
        print(f"   {rs} |ref-truth|={abs(q['P'][0,0]-T2) if 'q' in dir() else float('nan'):.1e}", flush=True)
