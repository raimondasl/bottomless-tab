import os, sys, numpy as np, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_prior_mode import make
from bottomless.oracle import Oracle, _LogPost, NODES
import bottomless.oracle as O
for D2 in (2000.0, 2300.0):
    inst, a1, a2 = make(2400.0, D2, 5.0, 1000.0)
    X = np.zeros((1, 3))
    post = Oracle(inst).posterior(X, breaks=np.array([1000.0]))
    print("D2", D2, "panels used", post.panels, "err", post.err)
    # capture edges of the first fine pass
    orig = O.Oracle._fine
    def spy(self, lp, lo, hi, m, breaks, extra, moments, pieces):
        r = orig(self, lp, lo, hi, m, breaks, extra, moments, pieces)
        P = self.cfg.panels
        e = np.sort(np.concatenate([lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, P + 1)[None, :], breaks, extra if extra is not None else np.zeros((1,0))], axis=1)[0])
        e = e[np.isfinite(e)]
        k = np.searchsorted(e, 0.0)
        a, b = e[k-1], e[k]
        print("  pieces", pieces, "err", r["err"], "panel holding 0:", a, b, "width", b - a, "norm pos", (0 - 0.5*(a+b))/(0.5*(b-a)))
        return r
    O.Oracle._fine = spy
    Oracle(inst).posterior(X, breaks=np.array([1000.0]))
    O.Oracle._fine = orig
