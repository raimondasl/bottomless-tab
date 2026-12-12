"""Why are comb rows that round 1 computed exactly now flagged? Locate-stage flags (refine caps), zone flags, kinks."""
import os
import numpy as np, warnings
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "comb_row.py")).read().split("rng = np.random.default_rng(5)")[0]
exec(src)
import bottomless.oracle as O
for z0, xprime, z2, off in ((0.4, 1.0, 0.3, 0.5), (-0.7, 0.97, -1.2, 0.0), (1.1, 1.02, 2.0, -0.8)):
    z = np.array([z0, xprime, z2, 0.0]); z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + off
    X = inst.observe(z[None, :])
    o = O.Oracle(inst); lp = O._LogPost(inst, inst.latents_from_features(X))
    lo, hi, m, info = o._locate(lp)
    alive = np.flatnonzero(~info["dead"])
    ur, uz, uflag = lp.zones(alive, lo, hi, m, o.cfg)
    print(f"x'={xprime}: locate flagged={bool(info['flagged'][0])} dead={bool(info['dead'][0])} refined edges={info['refined'][0].size} "
          f"zone edges={uz.size} zone flag={bool(uflag[0])} [lo,hi]=[{lo[0]:.3f},{hi[0]:.3f}]")
