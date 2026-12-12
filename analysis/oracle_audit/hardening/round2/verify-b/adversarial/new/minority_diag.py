"""Where does the W0=1e11, Wk=3e13, kappa=60, thr=0.03 error come from? Per-spike masses (oracle posterior with breaks
between the spikes) vs the quad truth and the independent graded Gauss-Legendre brute force."""
import warnings

import numpy as np

from plateau_spikes import make, truth
from plateau_verify import brute
from bottomless.oracle import Oracle, QuadConfig

if __name__ == "__main__":
    np.set_printoptions(precision=12, linewidth=200)
    for W0, Wk in ((1e11, 3e13), (3e10, 1e13), (1e11, 1e13), (1e9, 1e12)):
        kappa = 60.0
        mids = (-0.09, -0.03, 0.03, 0.09)
        inst, zk, Ws, A = make(W0, Wk, kappa, mids)
        T, S, plat = truth(zk, Ws, kappa, mids)
        B, _ = brute(zk, Ws, kappa, mids)
        x = np.array([[0.0, 0.0]])
        for name, cfg in (("production", None), ("finer", QuadConfig(panels=128, max_panels=8192, unit_width=0.5))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                post = Oracle(inst, cfg).posterior(x, breaks=np.array(mids))
            cdf = np.concatenate([[0.0], post.cdf[0], [1.0]])
            share = np.diff(cdf)
            print(f"W0={W0:.0e} Wk={Wk:.0e} {name}: oracle shares {share}\n   truth  {T}\n   brute  {B}\n"
                  f"   oracle-truth {share - T}  (err {post.err[0]:.1e}); truth-brute max {np.abs(T - B).max():.1e}",
                  flush=True)
