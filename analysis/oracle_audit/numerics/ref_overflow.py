import os, sys, traceback, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from hidden_mode import set_mu
from reference_oracle import ReferenceOracle
C = cards(); inst = C["pool-029"]; t = inst.target
r = derive_rng(PUBLIC_TEST_KEY, "audit", "hidden", "pool-029")
Zpop, _ = simulate(inst, 2000, r); base = Zpop[0].copy()
z1, p = set_mu(inst, base, -5.0)
z2 = z1.copy(); z2[20] = child_value(inst, base, 20, 200.0) - 20.0
X = inst.observe(z2[None, :])
ref = ReferenceOracle(inst)
row = ref.row(ref.latents(X)[0])
print("lo,hi", row.lo, row.hi, "ell_ref", row.ell_ref, "modes", row.modes, "grid max", row.ell_grid.max(), "n grid", row.grid.size, "h", row.diag)
zz = np.linspace(row.lo, row.hi, 11)
print([round(row.ell(float(z)) - row.ell_ref, 2) for z in zz])
try:
    ref.quadrature(X)
except Exception:
    traceback.print_exc(limit=3)
