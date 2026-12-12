"""Fix trial (scratch, in-process): when the uniform panel is wider than 2 prior sds, add panel edges at mu + k sd,
k = -12..12, inside [lo, hi]. Does the hidden-prior-mode row become correct?"""
import os, sys, warnings, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_prior_mode import make
import bottomless.oracle as O
orig = O._LogPost.zones
def zones(self, rows, lo, hi, m, cfg):
    er, ez, flag = orig(self, rows, lo, hi, m, cfg)
    sd = self.prior.sd
    wide = rows[(hi[rows] - lo[rows]) / cfg.panels > 2.0 * sd]
    k = np.arange(-12, 13) * sd
    pr = np.repeat(wide, k.size)
    pz = (self.mu[wide][:, None] + k[None, :]).ravel()
    return np.concatenate([er, pr]), np.concatenate([ez, pz]), flag
inst, a1, a2 = make(3000.0, 2836.5057, 6.0, 1000.0)
X = np.zeros((1, 3))
for name in ("current", "with prior edges"):
    if name != "current":
        O._LogPost.zones = zones
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = O.Oracle(inst).class_probs(X)
    print(f"{name}: P0 {P[0,0]:.10f} (truth 0.8477457608) err {err[0]:.2e} warned {len(wl) > 0}")
O._LogPost.zones = orig
