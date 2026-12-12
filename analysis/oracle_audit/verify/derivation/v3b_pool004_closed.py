"""DER-3 follow-up: pool-004 (Gaussian target, one linear-Gaussian child) has a Gaussian posterior in closed
form. Standardised residual r = (z_true - m(x)) / s(x) must be N(0,1). 4M fresh rows in 1M chunks.
Also cross-checks the closed form against Oracle.moments on 2000 rows."""
import json
import numpy as np
from scipy import stats
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

inst = Instance.from_card(json.load(open("instances/pool-004.json")))
t = inst.target
(c,) = inst.children(t)
node = inst.nodes[c]
assert node.mechanism.kind == "linear" and node.noise.family == "gaussian" and inst.nodes[t].noise.family == "gaussian"
j = node.parents.index(t)
beta = node.mechanism.scale * node.mechanism._arrays["w"][j]
s0, sc = inst.nodes[t].noise.sd, node.noise.sd

def closed(Zobs):
    mu = inst.nodes[t].mean(Zobs)
    fixed = Zobs[:, node.parents].copy(); fixed[:, j] = 0.0
    alpha = node.mechanism(fixed)  # f_c with z_y = 0
    prec = 1 / s0**2 + beta**2 / sc**2
    m = (mu / s0**2 + beta * (Zobs[:, c] - alpha) / sc**2) / prec
    return m, np.full(len(m), 1 / prec)

g = rng(PUBLIC_TEST_KEY, "audit", "verify-derivation-004closed")
s = inst.sample(2000, g)
m, v = closed(inst.latents_from_features(s.X))
mo, vo, err = Oracle(inst).moments(s.X)
print("closed form vs oracle: max|dmean|/sd =", float(np.max(np.abs(m - mo) / np.sqrt(v))), " max|dvar/var| =", float(np.max(np.abs(vo / v - 1))))
rs = []
for k in range(4):
    s = inst.sample(1_000_000, g)
    m, v = closed(inst.latents_from_features(s.X))
    rs.append((s.Z[:, t] - m) / np.sqrt(v))
r = np.concatenate(rs)
n = r.size
print(f"n={n} mean z={r.mean() / np.sqrt(1 / n):+.3f}  var={r.var():.5f} (z={(r.var() - 1) / np.sqrt(2 / n):+.2f})  KS p={stats.kstest(r, 'norm').pvalue:.3f}")
