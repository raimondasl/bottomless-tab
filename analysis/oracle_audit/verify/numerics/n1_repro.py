import warnings
from vcommon import *
from bottomless.oracle import _LogPost
from scipy.optimize import brentq
inst = card("pool-029")
t = inst.target
r = drng(PUBLIC_TEST_KEY, "audit", "verify-n1")
s = inst.sample(50, r)
zrow = s.Z[0].copy()
tn = inst.nodes[t]
p = 6
def mu_of(v):
    z = zrow.copy(); z[p] = v
    return float(tn.mechanism(z[None, tn.parents])[0])
print("mu at base", mu_of(zrow[p]), "mu at -30", mu_of(-30.0))
v = brentq(lambda v: mu_of(v) + 20.0, -200, 200) if np.sign(mu_of(-200)+20) != np.sign(mu_of(200)+20) else None
print("node6 value for mu=-20:", v)
zrow[p] = v
child = 20
node = inst.nodes[child]
def fch(zy):
    M = np.tile(zrow[node.parents], (np.size(zy), 1)); M[:, node.parents.index(t)] = zy
    return node.mechanism(M)
print("child20 f at z=-200,-20,0,+200:", fch(np.array([-200.,-20.,0.,200.])))
zrow[child] = fch(np.array([200.0]))[0] - 100.0
zrow[t] = np.nan
X = inst.observe(np.nan_to_num(zrow)[None, :])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    P, err = Oracle(inst).class_probs(X)
print("production P", P[0], "err", err[0], "warnings", [str(x.message) for x in w])
lp = _LogPost(inst, inst.latents_from_features(X))
lo, hi, m = Oracle(inst)._locate(lp)
print("production hull", lo[0], hi[0])
# brute force on [-300, 300]
g = np.linspace(-300, 300, 600001)
vv, mu = logpost_full(inst, np.nan_to_num(zrow), g)
i = vv.argmax(); print("brute mode z", g[i], "mu", mu, "max logpost", vv.max())
print("logpost rel max at mu:", logpost_full(inst, np.nan_to_num(zrow), np.array([mu]))[0][0] - vv.max())
Pb, L = brute_probs(inst, np.nan_to_num(zrow), -300, 300, 6_000_000)
Pb2, L2 = brute_probs(inst, np.nan_to_num(zrow), -300, 300, 3_000_000)
print("brute P", Pb, "half-grid P", Pb2, "logZ", L, L2)
print("prod log_norm", Oracle(inst).posterior(X, breaks=np.asarray(inst.thresholds)).log_norm[0])
# tail check: bound beyond +-300 : prior logpdf at 280 sd away + sum log max child densities
