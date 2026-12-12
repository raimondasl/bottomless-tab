"""N5: pool-035, child 24 slope = 0.3*(w + q*z16). Huge z16 + child pinned at the threshold + far prior centre.
Does the batch raise? Is a normal row in the same batch lost?"""
import warnings, traceback
from vcommon import *
from scipy.optimize import brentq
from bottomless.oracle import _LogPost
inst = card("pool-035"); t = inst.target; thr = inst.thresholds[0]
s = inst.sample(5, drng(PUBLIC_TEST_KEY, "audit", "verify-n5"))
tn = inst.nodes[t]; ch = inst.nodes[24]
def mu_of(z): return float(tn.mechanism(z[None, tn.parents])[0])
def f24(z, zy):
    M = z[ch.parents].copy()[None, :]; M[0, ch.parents.index(t)] = zy; return float(ch.mechanism(M)[0])
p = tn.parents[0]
for z16, off in [(1e4, 1500.0), (1e4, 200.0), (1e3, 1500.0), (1e3, 50.0), (300.0, 50.0)]:
    z = s.Z[0].copy(); z[16] = z16
    # move one target parent so mu = thr + off (target mechanism is a product: solve numerically)
    best = None
    for pp in tn.parents:
        g = lambda v: (lambda zz: (zz.__setitem__(pp, v), mu_of(zz))[1])(z.copy()) - (thr + off)
        try:
            v = brentq(g, -1e6, 1e6); best = (pp, v); break
        except ValueError:
            continue
    pp, v = best; z[pp] = v
    z[24] = f24(z, thr)  # child pinned: implied z_y = threshold
    X = inst.observe(z[None, :])
    lp = _LogPost(inst, inst.latents_from_features(X))
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = Oracle(inst).class_probs(X)
        print(f"z16={z16:g} mu-thr={off:g} (parent {pp} -> {v:.1f}): P={P[0]} err={err[0]:.1e} warn={len(wl)}")
    except Exception as e:
        print(f"z16={z16:g} mu-thr={off:g} (parent {pp} -> {v:.1f}): RAISED {type(e).__name__}: {e}")
        try:
            lo, hi, m = Oracle(inst)._locate(lp)
            g = np.linspace(lo[0], hi[0], 2_000_001)[None, :]
            print(f"    coarse max m={m[0]:.6g}, true max on hull (2e6 pts)={lp(g).max():.6g}, gap={lp(g).max()-m[0]:.6g} nats, hull=[{lo[0]:.4f},{hi[0]:.4f}]")
        except Exception as e2:
            print("    locate raised", type(e2).__name__, e2)
        # batch effect: a normal SCM row together with the bad row
        Xb = np.vstack([s.X[1:3], X])
        try:
            Oracle(inst).class_probs(Xb); print("    batch with normal rows: ok")
        except Exception as e3:
            print(f"    batch with 2 normal rows + this row: RAISED {type(e3).__name__} (normal rows lost)")
