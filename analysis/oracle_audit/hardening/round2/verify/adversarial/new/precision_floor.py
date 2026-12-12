"""New attack on the round-off floor term (oracle._round_off): it is evaluated at the single node zmax with the largest
log density, using the prior's slope there. A Gaussian prior's slope vanishes at mu, so when a node sits next to mu
(a class threshold just above mu makes a tiny panel [mu, thr]) the estimate drops to ~1e-14 although every node is
rounded to ulp(|z|) and the integrand is off by ~ulp(|mu|) / sd everywhere else.
Card: target z = MU + eps (linear w = 0, bias MU), sd S; child linear in z (w = 0: uninformative, or w = 1, sd 1).
Truth is closed form (Gaussian posterior), offsets computed exactly with fractions."""
import math, sys, warnings
from fractions import Fraction as F
import numpy as np
from scipy.special import ndtr
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node

def make(MU, S, offs, wc=0.0, sc=1.0):
    thr = [MU + o for o in offs]
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": MU}), Noise("gaussian", S)),
             Node([1], Mechanism("linear", 1, {"w": [wc], "b": 0.0}), Noise("gaussian", sc))]
    inst = Instance("adv-floor", "classification", len(thr) + 1, nodes, 1, thr, [0, 2])
    inst.validate()
    return inst

def truth(inst, MU, S, xc, wc, sc):
    # posterior N(m, v): precision 1/S^2 + wc^2/sc^2, m = (MU/S^2 + wc xc / sc^2) / precision (exact offsets)
    prec = F(1) / F(S) ** 2 + F(wc) ** 2 / F(sc) ** 2
    m = (F(MU) / F(S) ** 2 + F(wc) * F(xc) / F(sc) ** 2) / prec
    sd = math.sqrt(float(1 / prec))
    cdf = [float(ndtr(float((F(t) - m)) / sd)) for t in inst.thresholds]
    return np.diff(np.concatenate([[0.0], cdf, [1.0]]))

if __name__ == "__main__":
    worst = (0, "")
    for wc in (0.0, 1.0):
        for S in (1.0, 1e-6):
            for MU in (1e6, 1e8, 1e9, 3e9, 1e10, 3e10, 1e11):
                for offs in ((0.3 * S,), (1e-7 * S, 0.7 * S), (-0.5 * S, 1e-9 * S), (2e-3 * S,)):
                    inst = make(MU, S, offs, wc)
                    rng = np.random.default_rng(1)
                    zs = MU + S * rng.standard_normal(8)
                    xc = wc * zs + rng.standard_normal(8)  # SCM rows of this card
                    X = np.column_stack([np.zeros(8), xc])
                    with warnings.catch_warnings(record=True) as wl:
                        warnings.simplefilter("always")
                        P, err = Oracle(inst).class_probs(X)
                    T = np.array([truth(inst, MU, S, xc[i], wc, 1.0) for i in range(8)])
                    d = np.abs(P - T).max(axis=1)
                    fl = ~(err <= 1e-8)
                    sil = (d > 1e-8) & ~fl
                    k = int(np.argmax(np.where(fl, -1, d)))
                    msg = (f"wc={wc} S={S:g} MU={MU:g} offs/S={[o / S for o in offs]}: rows 8, flagged {fl.sum()}, SILENT(>1e-8) {sil.sum()}; "
                           f"worst unflagged |dP|={d[k] if not fl[k] else float('nan'):.2e} with err {err[k]:.1e}; max err {err.max():.1e}")
                    print(msg, flush=True)
                    if sil.any() and d[sil].max() > worst[0]:
                        worst = (d[sil].max(), msg)
    print("WORST SILENT:", worst)
