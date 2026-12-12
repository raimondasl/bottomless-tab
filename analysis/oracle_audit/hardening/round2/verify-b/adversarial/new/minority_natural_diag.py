import warnings
import numpy as np
from minority_natural import make, truth
from bottomless.oracle import Oracle, _LogPost
for kappa, W0, ratio, z1 in ((50.0, 3e10, 150.0, 0.3137), (60.0, 1e11, 300.0, 0.7071), (50.0, 3e11, 1000.0, 1.2345)):
    W1 = W0 * ratio; z0 = 1e-3; thr = 0.5 * (z0 + z1)
    inst, A = make(W0, W1, z0, z1, kappa, thr)
    x = np.array([[0.0, A]])
    o = Oracle(inst); lp = _LogPost(inst, inst.latents_from_features(x))
    lo, hi, m, info = o._locate(lp)
    kr, kz, kf = lp.kinks(np.array([0]), lo, hi, o.cfg)
    ur, uz, uf = lp.zones(np.array([0]), lo, hi, m, o.cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        post = o.posterior(x, breaks=np.array([thr]))
    T, S, plat = truth(W0, W1, z0, z1, kappa, thr)
    print(f"kappa={kappa} W0={W0:.0e} W1={W1:.1e} z1={z1}: lo,hi=({lo[0]:.3f},{hi[0]:.3f}) m={m[0]:.2f} flagged(resolve)={info['flagged'][0]} dead={info['dead'][0]} "
          f"refined edges={info['refined'][0].size} zone edges={uz.size} zone flag={uf[0]} err={post.err[0]:.2e} cdf={post.cdf[0,0]:.12f} truth={T[0]:.12f}")
