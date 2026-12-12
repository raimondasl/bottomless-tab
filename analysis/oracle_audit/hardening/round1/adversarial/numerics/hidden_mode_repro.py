"""Minimal repro: a dominant posterior mode outside production's scanned window (pool-029, admitted card).

Row: a sampled row with target parent node 13 moved so that mu(x) = -20, and child node 20 (mlp, saturating
in z_y) observed 100 units beyond the value its mechanism reaches as z_y -> +inf.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
from hidden_mode import set_mu  # noqa: E402
from bottomless.oracle import _LogPost  # noqa: E402

inst = cards()["pool-029"]
t, child = inst.target, 20
r = derive_rng(PUBLIC_TEST_KEY, "audit", "hidden", "pool-029")
Zpop, _ = simulate(inst, 2000, r)
base = Zpop[0].copy()
z1, p = set_mu(inst, base, -20.0)
z1[child] = child_value(inst, base, child, 200.0) - 100.0
X = inst.observe(z1[None, :])
Zr = inst.latents_from_features(X)
P, err, w = run_production(inst, X)
lp = _LogPost(inst, Zr)
orc = Oracle(inst)
lo, hi, m = orc._locate(lp)[:3]
print(f"moved target parent node {p} from {base[p]:.2f} to {z1[p]:.2f} ({abs(z1[p] - Zpop[:, p].mean()) / Zpop[:, p].std():.1f} sd); mu(x) = {lp.mu[0]:.3f}; child {child} residual vs f(z=+inf): {100 / inst.nodes[child].noise.sd:.0f} noise sd")
print(f"production: P = {P[0]}, err = {err[0]:.1e}, warnings = {w}, mass window [lo, hi] = [{lo[0]:.3f}, {hi[0]:.3f}]")
Pb, info = brute_row(inst, Zr[0])
print(f"brute force: P = {Pb}, brute err {info['brute_err']:.1e}, rigorous window +-{info['w']:.1f}, modes (z, nats rel. max) = "
      f"{list(zip(np.round(info['mode_z'], 3), np.round(info['mode_v'], 1)))}")
zz = np.array([[lp.mu[0], lo[0], hi[0], lp.mu[0] - 12 * inst.nodes[t].noise.sd, lp.mu[0] + 12 * inst.nodes[t].noise.sd, info["mode_z"][0]]])
v = lp(zz)[0]
print("log posterior at mu, lo, hi, window edges mu-+12sd, far mode:", np.round(v - v.max(), 1))
# the scanned window after doubling: where does the posterior go between hi and the far mode?
zs = np.linspace(hi[0], info["mode_z"][0], 12)[None, :]
print("log posterior from hi to the far mode:", np.round(lp(zs)[0] - v.max(), 0))
