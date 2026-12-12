"""N6: does the independent reference survive the N1 row (pool-029) and a milder conflict row?"""
import sys, traceback, warnings
from vcommon import *
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(REPO, "tests"))
from reference_oracle import ReferenceOracle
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
    return inst.observe(z[None, :])
for mu_t, beyond in [(-20.0, 100.0), (-8.0, 30.0), (-4.0, 10.0)]:
    X = build(mu_t, beyond)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); P, err = Oracle(inst).class_probs(X)
    try:
        ref = ReferenceOracle(inst).quadrature(X)
        print(f"mu={mu_t} beyond={beyond}: prod P={P[0]} err={err[0]:.1e}; ref keys={list(ref)} ref P={ref.get('P')}")
    except Exception as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        print(f"mu={mu_t} beyond={beyond}: prod P={P[0]} err={err[0]:.1e}; REF RAISED {type(e).__name__}: {e} at {os.path.basename(tb.filename)}:{tb.lineno}")
