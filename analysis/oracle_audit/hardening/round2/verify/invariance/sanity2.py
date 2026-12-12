"""inv.py's group counter (fine calls with more than 64 extra edges) fires on the comb row."""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
import sanity  # noqa: E402  (runs the first checks, instruments)
T = sanity.T
inst = T.comb_instance()
S = inst.sample(600, T.make_rng("hardening", "comb"))
Xn = S.X[np.abs(S.Z[:, 1] - 1.0) > 0.3][:127]
z = S.Z[0].copy()
z[1], z[2] = 1.0, 0.3
z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + 0.5
o = sanity.run("comb", inst, np.vstack([Xn, inst.observe(z[None, :])]), ["width_gt64", "zone_rows", "fast_miss"])
assert o["width_gt64"] == 1
print("sanity2 OK")
