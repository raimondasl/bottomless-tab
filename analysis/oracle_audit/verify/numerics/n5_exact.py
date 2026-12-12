"""pool-035 rows from n5_fpe.py that did not raise: posterior is exactly Gaussian when every child is linear in z_y?
No: children 21, 23 are mlp. So use a dense brute force on a tight window around the analytic sharp peak."""
import warnings
from vcommon import *
from scipy.optimize import brentq
from scipy.stats import norm
inst = card("pool-035"); t = inst.target; thr = inst.thresholds[0]
s = inst.sample(5, drng(PUBLIC_TEST_KEY, "audit", "verify-n5"))
tn = inst.nodes[t]; ch = inst.nodes[24]
def mu_of(z): return float(tn.mechanism(z[None, tn.parents])[0])
def f24(z, zy):
    M = z[ch.parents].copy()[None, :]; M[0, ch.parents.index(t)] = zy; return float(ch.mechanism(M)[0])
for z16, off in [(1e4, 200.0), (1e3, 1500.0), (1e3, 50.0), (300.0, 50.0)]:
    z = s.Z[0].copy(); z[16] = z16
    pp = tn.parents[0]
    g = lambda v: (lambda zz: (zz.__setitem__(pp, v), mu_of(zz))[1])(z.copy()) - (thr + off)
    z[pp] = brentq(g, -1e6, 1e6)
    z[24] = f24(z, thr)
    X = inst.observe(z[None, :])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); P, err = Oracle(inst).class_probs(X)
    slope = (f24(z, 1.0) - f24(z, 0.0))
    sdl = ch.noise.sd / abs(slope)
    # brute: window +-60 likelihood sds around the sharp-likelihood centre; tails beyond carry < exp(-1800) relative
    zz = z.copy()
    lo, hi = thr - 60 * sdl, thr + 60 * sdl
    Pb, L = brute_probs(inst, zz, lo, hi, 4_000_000)
    print(f"z16={z16:g} off={off:g}: likelihood sd={sdl:.2e}; prod P0={P[0,0]:.12g} err={err[0]:.1e}; brute P0={Pb[0]:.12g}; |dP|={abs(P[0,0]-Pb[0]):.1e}")
