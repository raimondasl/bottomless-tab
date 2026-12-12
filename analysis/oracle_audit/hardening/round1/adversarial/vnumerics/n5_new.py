"""N5 rerun: pool-035 sharp conflicting rows (z16 huge, prior centre far from the threshold, child 24 pinned so its
implied z_y is the threshold). Hardened oracle: P vs a dense brute force on +-60 likelihood sds around the
threshold (Simpson, 4e6 points, two resolutions), and a batch with 2 normal rows (must be unchanged)."""
import warnings, sys, os
from vcommon import *
from scipy.optimize import brentq
from scipy.integrate import simpson
from bottomless.oracle import _LogPost
inst = card("pool-035"); t = inst.target; thr = inst.thresholds[0]
s = inst.sample(5, drng(PUBLIC_TEST_KEY, "audit", "verify-n5"))
tn = inst.nodes[t]; ch = inst.nodes[24]
def mu_of(z): return float(tn.mechanism(z[None, tn.parents])[0])
def f24(z, zy):
    M = z[ch.parents].copy()[None, :]; M[0, ch.parents.index(t)] = zy; return float(ch.mechanism(M)[0])
alone, _ = Oracle(inst).class_probs(s.X[1:3])
def brute(z, lo, hi, n):
    out = []
    for nn in (n, n // 2):
        edges = [lo, thr, hi]; ms = []
        for a, b in zip(edges[:-1], edges[1:]):
            g = np.linspace(a, b, nn + 1)
            v, _ = logpost_full(inst, z, g)
            ms.append((v.max(), simpson(np.exp(v - v.max()), x=g)))
        top = max(m for m, _ in ms)
        m0, m1 = (w * np.exp(m - top) for m, w in ms)
        out.append(m0 / (m0 + m1))
    return out[0], abs(out[0] - out[1])
cases = [(1e4, 1500.0), (1e4, -1500.0), (1e4, 200.0), (1e3, 1500.0), (1e3, 50.0), (300.0, 50.0), (1e5, 1500.0),
         (1e5, 5000.0), (1e6, 1500.0), (1e6, 20000.0)]
for z16, off in cases:
    z = s.Z[0].copy(); z[16] = z16
    pp = tn.parents[0]
    g = lambda v: (lambda zz: (zz.__setitem__(pp, v), mu_of(zz))[1])(z.copy()) - (thr + off)
    try:
        z[pp] = brentq(g, -1e7, 1e7)
    except ValueError:
        print(f"z16={z16:g} off={off:g}: cannot set mu"); continue
    z[24] = f24(z, thr)
    X = inst.observe(z[None, :])
    slope = (f24(z, 1.0) - f24(z, 0.0)); sdl = ch.noise.sd / abs(slope)
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
        msg = f"P0={P[0,0]:.12g} err={err[0]:.1e} warn={len(wl)}"
    except Exception as e:
        P = None; msg = f"RAISED {type(e).__name__}: {str(e)[:80]}"
    Pb, be = brute(z, thr - 60 * sdl, thr + 60 * sdl, 4_000_000)
    d = "" if P is None else f"|dP|={abs(P[0,0]-Pb):.1e}"
    try:
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always"); Pbt, eb = Oracle(inst).class_probs(np.vstack([s.X[1:3], X]))
        bmsg = f"batch: normal rows max|dP| vs alone={np.abs(Pbt[:2]-alone).max():.1e}, bad-row P0 same={Pbt[2,0]==(P[0,0] if P is not None else None)}"
    except Exception as e:
        bmsg = f"batch RAISED {type(e).__name__}"
    print(f"z16={z16:g} mu-thr={off:g} lik sd={sdl:.1e}: {msg} | brute P0={Pb:.12g} (res {be:.0e}) {d} | {bmsg}", flush=True)
