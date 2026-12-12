"""N5 extreme rows (pool-035, z16 up to 1e6, prior centre up to 20,000 above the threshold): is the hardened oracle's
small discrepancy against the naive brute force real? The naive log posterior evaluates (z - mu)^2 with |mu| ~ 2e4,
so z - mu is quantised at ulp(2e4) = 3.6e-12 and the log prior carries ~3e-7 nats of rounding noise per point.
Precise truth: expand the prior around the threshold c: log prior = -(2 d0 u + u^2) / (2 s^2) + const, u = z - c,
d0 = c - mu (its rounding only tilts the density by ~1e-16 nats), children evaluated at z = c + u as usual.
Gauss-Legendre (40 nodes x 4000 panels per side of the threshold) on +-60 likelihood sds, checked at 2000 panels."""
import math
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from vcommon import *  # noqa: F401,F403

inst = card("pool-035"); t = inst.target; thr = inst.thresholds[0]
s = inst.sample(5, drng(PUBLIC_TEST_KEY, "audit", "verify-n5"))
tn = inst.nodes[t]; ch = inst.nodes[24]
sd_y = tn.noise.sd


def mu_of(z):
    return float(tn.mechanism(z[None, tn.parents])[0])


def f24(z, zy):
    M = z[ch.parents].copy()[None, :]; M[0, ch.parents.index(t)] = zy; return float(ch.mechanism(M)[0])


def log_children(zrow, zg):
    out = np.zeros_like(zg)
    for c in inst.children(t):
        node = inst.nodes[c]
        M = np.tile(zrow[node.parents], (zg.size, 1)); M[:, node.parents.index(t)] = zg
        out = out + logpdf(node.noise, zrow[c] - node.mechanism(M))
    return out


def precise(zrow, mu, W, K):
    d0 = thr - mu
    x, wq = np.polynomial.legendre.leggauss(40)
    mass = []
    for a, b in ((-W, 0.0), (0.0, W)):
        bnd = np.linspace(a, b, K + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        u = (mid[:, None] + hw[:, None] * x).ravel(); ww = (hw[:, None] * wq).ravel()
        lv = -(2.0 * d0 * u + u * u) / (2.0 * sd_y ** 2) + log_children(zrow, thr + u)
        mass.append(logsumexp(lv + np.log(ww)))
    return math.exp(mass[0] - np.logaddexp(*mass))


def naive(zrow, mu, W, K):
    x, wq = np.polynomial.legendre.leggauss(40)
    mass = []
    for a, b in ((thr - W, thr), (thr, thr + W)):
        bnd = np.linspace(a, b, K + 1); mid = 0.5 * (bnd[:-1] + bnd[1:]); hw = 0.5 * np.diff(bnd)
        z = (mid[:, None] + hw[:, None] * x).ravel(); ww = (hw[:, None] * wq).ravel()
        lv = logpdf(tn.noise, z - mu) + log_children(zrow, z)
        mass.append(logsumexp(lv + np.log(ww)))
    return math.exp(mass[0] - np.logaddexp(*mass))


for z16, off in [(1e4, 1500.0), (1e5, 1500.0), (1e5, 5000.0), (1e6, 1500.0), (1e6, 20000.0), (1e6, -20000.0),
                 (1e6, 1e5), (1e7, 1e5)]:
    z = s.Z[0].copy(); z[16] = z16
    pp = tn.parents[0]
    g = lambda v: (lambda zz: (zz.__setitem__(pp, v), mu_of(zz))[1])(z.copy()) - (thr + off)  # noqa: E731
    try:
        z[pp] = brentq(g, -1e9, 1e9)
    except ValueError:
        print(f"z16={z16:g} off={off:g}: cannot set mu"); continue
    z[24] = f24(z, thr)
    X = inst.observe(z[None, :])
    zr = inst.latents_from_features(X)[0]
    mu = mu_of(zr)
    sdl = ch.noise.sd / abs(f24(zr, 1.0) - f24(zr, 0.0))
    try:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(X)
        pm = f"P0={P[0, 0]:.13f} err={err[0]:.1e} warn={len(wl)}"
    except Exception as e:  # noqa: BLE001
        P = None; pm = f"RAISED {type(e).__name__}: {str(e)[:60]}"
    T1, T2 = precise(zr, mu, 60 * sdl, 4000), precise(zr, mu, 60 * sdl, 2000)
    N1 = naive(zr, mu, 60 * sdl, 4000)
    d = "" if P is None else f"|dP| vs precise={abs(P[0, 0] - T1):.1e} ({'within err' if abs(P[0, 0] - T1) <= err[0] else 'ABOVE err'})"
    print(f"z16={z16:g} mu-thr={off:g} lik sd={sdl:.1e}: {pm} | precise P0={T1:.13f} (res {abs(T1 - T2):.0e}) "
          f"naive={N1:.13f} (|naive-precise|={abs(N1 - T1):.1e}) | {d}", flush=True)
