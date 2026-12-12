"""N1 follow-up: brute force on the rows of n6_ref.py, and a scan of milder settings to see where production
starts to miss the far mode on pool-029 child 20."""
import warnings
from vcommon import *
from scipy.optimize import brentq
inst = card("pool-029"); t = inst.target
s = inst.sample(50, drng(PUBLIC_TEST_KEY, "audit", "verify-n1"))
tn = inst.nodes[t]; node = inst.nodes[20]
def build(mu_target, beyond):
    z = s.Z[0].copy()
    def mu_of(v):
        zz = z.copy(); zz[6] = v; return float(tn.mechanism(zz[None, tn.parents])[0])
    z[6] = brentq(lambda v: mu_of(v) - mu_target, -500, 500)
    M = z[node.parents].copy()[None, :]; M[0, node.parents.index(t)] = 200.0
    z[20] = float(node.mechanism(M)[0]) - beyond
    return z
for mu_t in [-20.0, -12.0, -8.0, -6.0, -4.0]:
    for beyond in [5.0, 10.0, 30.0, 100.0]:
        z = build(mu_t, beyond)
        X = inst.observe(z[None, :])
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
        Pb, L = brute_probs(inst, z, -150, 150, 3_000_000)
        flag = "MISS" if abs(P[0, 0] - Pb[0]) > 1e-6 else "ok"
        print(f"mu={mu_t:6.1f} beyond={beyond:6.1f} ({beyond/node.noise.sd:5.0f} sd): prod P0={P[0,0]:.6e} err={err[0]:.1e} warn={len(wl)} | brute P0={Pb[0]:.6e} |dP|={abs(P[0,0]-Pb[0]):.1e} {flag}")
