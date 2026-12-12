"""Root cause of hidden_bump: the bump cell [9.0, 9.06] is live (cell_ub >= m - 40) but every child's variation is
0.99 nat <= cell_nats, so it is neither bisected nor added to the mass interval [lo, hi] (which comes from grid values
only); its sum over children is N g."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_bump import make
import bottomless.oracle as O
N = 48
inst, x, g = make(N, 9.005, 9.055)
lp = O._LogPost(inst, inst.latents_from_features(x))
o = O.Oracle(inst)
calls = {}
orig = O.Oracle._resolve
def spy(self, lp_, rows, half, G, lo, hi, m):
    calls["rows"] = rows.tolist(); calls["G"] = G[rows].tolist()
    return orig(self, lp_, rows, half, G, lo, hi, m)
O.Oracle._resolve = spy
lo, hi, m, info = o._locate(lp)
za, zb = np.array([[9.0]]), np.array([[9.06]])
_, ra = lp.parts(za); _, rb = lp.parts(zb)
tv = lp.tv(za, zb, ra, rb)
ub = lp.cell_ub(za, zb, ra, rb, tv)
var_each = [O._variation(nz, a, b, t)[0, 0] for (*_, nz), a, b, t in zip(lp.children, ra, rb, tv)]
print(f"_resolve called for rows {calls.get('rows')} at grid size {calls.get('G')}; mass interval [{lo[0]:.3f}, {hi[0]:.3f}], m={m[0]:.2f}")
print(f"bump cell [9.0, 9.06]: cell_ub - m = {ub[0,0] - m[0]:.2f} (live if >= -40); max child variation {max(var_each):.3f} nat "
      f"(<= cell_nats 1 -> not bisected); sum of child variations {sum(var_each):.1f} nat; refined edges {info['refined'][0].size}")
