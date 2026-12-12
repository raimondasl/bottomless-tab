import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from bottomless.oracle import _LogPost
inst = cards()["pool-035"]; t = inst.target; thr = inst.thresholds[0]
r = derive_rng(PUBLIC_TEST_KEY, "audit", "fpe", "pool-035")
Z1, eps = simulate(inst, 1, r)
Z2, _ = simulate(inst, 1, r, override={16: 1e4}, eps=eps)
Z3 = Z2[0].copy(); Z3[24] = child_value(inst, Z3, 24, thr)
X = inst.observe(Z3[None, :]); Zr = inst.latents_from_features(X)
orc = Oracle(inst); lp = _LogPost(inst, Zr)
lo, hi, m = orc._locate(lp)
print("mu", lp.mu, "lo hi", lo, hi, "hull width", hi - lo, "coarse max m", m)
zz = np.linspace(lo[0], hi[0], 200001)[None, :]
v = lp(zz)[0]
print("true max over hull (fine grid)", v.max(), "excess over coarse max", v.max() - m[0], "at z", zz[0, v.argmax()])
