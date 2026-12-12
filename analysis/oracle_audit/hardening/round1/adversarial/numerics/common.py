"""Numerics audit helpers: card loading, adversarial rows, an independent brute-force integral.

Brute force (independent of bottomless/oracle.py):
- log posterior built from the card through Mechanism.__call__ (the sampler path, not raw_varying) and
  scipy.stats / hand-written densities;
- a rigorous prior window from the tail bound  mass outside [mu-w, mu+w] <= C * P_prior(|eps|>w) / Z,
  C = prod_c max p_c;
- a scan over that window with spacing <= width/4, where width is an analytic lower bound on the local
  scale of ANY feature of the log posterior (curvature bound from max|f'|, max|f''| of every child on
  the window, and the decay rate of Laplace factors), so no mode can hide between scan points;
- composite Simpson on [hull of points within 60 nats of the max] +- 10 widths, split at the class
  thresholds, the Laplace-target kink and every Laplace-child kink (brentq), spacing <= width/30 and
  at least 2e5 points; repeated at half the points for a Richardson error estimate.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import warnings

import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

from bottomless.oracle import Oracle, QuadConfig  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY  # noqa: E402
from bottomless.seeds import rng as derive_rng  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))


def cards() -> dict[str, Instance]:
    out = {}
    for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json"))):
        with open(f) as fh:
            inst = Instance.from_card(json.load(fh))
        out[inst.instance_id] = inst
    return out


def blanket(inst: Instance) -> list[int]:
    t = inst.target
    b = set(inst.nodes[t].parents)
    for c in inst.children(t):
        b.add(c)
        b.update(inst.nodes[c].parents)
    b.discard(t)
    return sorted(b)


# ------------------------------------------------------------------------------------------ densities
def noise_scale(nz) -> float:
    if nz.family == "gaussian":
        return nz.sd
    if nz.family == "laplace":
        return nz.sd / math.sqrt(2.0)
    return nz.sd * math.sqrt((nz.nu - 2.0) / nz.nu)


def logpdf(nz, u):
    s = noise_scale(nz)
    if nz.family == "gaussian":
        return stats.norm.logpdf(u, scale=s)
    if nz.family == "laplace":
        return -np.abs(u) / s - math.log(2.0 * s)
    return stats.t.logpdf(u, nz.nu, scale=s)


def log_max(nz) -> float:
    return float(logpdf(nz, np.array([0.0]))[0])


class RowModel:
    """Log posterior of z_y for one latent row, through Mechanism.__call__."""

    def __init__(self, inst: Instance, zrow: np.ndarray):
        self.inst = inst
        t = inst.target
        tn = inst.nodes[t]
        self.mu = float(tn.mechanism(zrow[tn.parents][None, :])[0])
        self.prior = tn.noise
        self.s = noise_scale(tn.noise)
        self.ch = []
        for c in inst.children(t):
            node = inst.nodes[c]
            P = zrow[node.parents].astype(float).copy()
            j = node.parents.index(t)
            P[j] = 0.0
            self.ch.append((node.mechanism, P, j, float(zrow[c]), node.noise))
        self.log_c = sum(log_max(nz) for _, _, _, _, nz in self.ch)

    def f(self, k, z):
        mech, P, j, _, _ = self.ch[k]
        M = np.empty((z.size, P.size))
        M[:] = P
        M[:, j] = z
        return mech(M)

    def lp(self, z, chunk=400_000):
        z = np.asarray(z, dtype=float)
        out = np.empty(z.size)
        for s in range(0, z.size, chunk):
            zz = z[s:s + chunk]
            v = logpdf(self.prior, zz - self.mu)
            for k, (_, _, _, xc, nz) in enumerate(self.ch):
                v = v + logpdf(nz, xc - self.f(k, zz))
            out[s:s + chunk] = v
        return out

    def tail_halfwidth(self, log_mass: float) -> float:
        log_mass = min(log_mass, 0.0)
        if self.prior.family == "laplace":
            return -self.s * log_mass
        if log_mass > -700:
            return float(self.s * -stats.norm.ppf(math.exp(log_mass) / 2.0))
        return float(self.s * math.sqrt(-2.0 * log_mass))

    def width_bound(self, lo, hi, n=50_001) -> float:
        """Lower bound on the local scale of the log posterior on [lo, hi]."""
        g = np.linspace(lo, hi, n)
        h = g[1] - g[0]
        curv = 1.0 / self.s ** 2 if self.prior.family == "gaussian" else 0.0
        rate = 1.0 / self.s if self.prior.family == "laplace" else 0.0
        for k, (_, _, _, xc, nz) in enumerate(self.ch):
            fv = self.f(k, g)
            d1 = np.abs(np.gradient(fv, h)).max() * 1.05
            d2 = np.abs(np.diff(fv, 2)).max() / h ** 2 * 2.0 if fv.size > 2 else 0.0
            dev = np.abs(xc - fv).max()
            sc = noise_scale(nz)
            if nz.family == "gaussian":
                curv += (d1 ** 2 + dev * d2) / sc ** 2
            elif nz.family == "laplace":
                rate += d1 / sc
                curv += d2 / sc
            else:
                nu = nz.nu
                curv += (nu + 1.0) / (nu * sc ** 2) * d1 ** 2 + (nu + 1.0) / (2.0 * math.sqrt(nu) * sc) * d2
        w = 1.0 / math.sqrt(curv) if curv > 0 else np.inf
        if rate > 0:
            w = min(w, 1.0 / rate)
        return w

    def kinks(self, g, lpv_mask=None):
        out = []
        if self.prior.family == "laplace":
            out.append(self.mu)
        for k, (mech, P, j, xc, nz) in enumerate(self.ch):
            if nz.family != "laplace":
                continue
            r = xc - self.f(k, g)
            idx = np.nonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0)[0]
            for i in idx:
                a, b = float(g[i]), float(g[i + 1])
                if r[i] == 0:
                    out.append(a)
                elif r[i + 1] != 0:
                    fn = lambda z, k=k, xc=xc: xc - float(self.f(k, np.array([z]))[0])
                    out.append(optimize.brentq(fn, a, b, xtol=1e-15, rtol=1e-15, maxiter=500))
        return out


def simpson(y, h):
    n = y.size - 1  # even
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum() + 2.0 * y[2:-1:2].sum())


def brute_row(inst: Instance, zrow: np.ndarray, tail_tol=1e-18, max_scan=20_000_000, max_fine=8_000_000):
    rm = RowModel(inst, zrow)
    s = rm.s
    w = 12.0 * s if rm.prior.family == "gaussian" else 40.0 * s
    # 1) rigorous window
    for _ in range(30):
        g = np.linspace(rm.mu - w, rm.mu + w, 20001)
        lg = rm.lp(g)
        log_z = float(logsumexp(lg) + math.log(g[1] - g[0]))
        w_need = rm.tail_halfwidth(math.log(tail_tol) + log_z - rm.log_c)
        if w_need <= w:
            break
        w = 1.25 * w_need
    else:
        raise RuntimeError("window")
    lo, hi = rm.mu - w, rm.mu + w
    width = rm.width_bound(lo, hi)
    h1 = min(width / 4.0, 2 * w / 20000)
    n1 = int(math.ceil(2 * w / h1)) + 1
    if n1 > max_scan:
        return None, {"reason": f"scan needs {n1} points", "width": width, "w": w}
    # 2) scan in chunks: max and hull of points within 60 nats
    best = -np.inf
    vals_chunks = []
    gs = np.linspace(lo, hi, n1)
    lpv = rm.lp(gs)
    best = lpv.max()
    keep = np.nonzero(lpv > best - 60.0)[0]
    a = gs[keep[0]] - 2 * h1 - 10 * width
    b = gs[keep[-1]] + 2 * h1 + 10 * width
    a, b = max(a, lo), min(b, hi)
    # count modes (local maxima within 40 nats) on the scan
    inner = lpv[1:-1]
    modes = np.nonzero((inner > lpv[:-2]) & (inner >= lpv[2:]) & (inner > best - 40.0))[0] + 1
    mode_z = gs[modes]
    mode_v = lpv[modes] - best
    # 3) breakpoints
    sub = gs[(gs >= a) & (gs <= b)]
    if sub.size < 3:
        sub = np.linspace(a, b, 1001)
    bps = [float(x) for x in inst.thresholds] + rm.kinks(sub)
    bps = sorted(p for p in bps if a < p < b)
    edges = [a] + bps + [b]
    h2 = min(width / 30.0, (b - a) / 200_000)
    res = {}
    for label, factor in (("full", 1), ("half", 2)):
        seg_mass = []
        total_pts = 0
        for e0, e1 in zip(edges[:-1], edges[1:]):
            L = e1 - e0
            if L <= 0:
                seg_mass.append(0.0)
                continue
            n = max(int(math.ceil(L / (h2 * factor))), 200 // factor)
            n += n % 2
            total_pts += n
            if total_pts > max_fine * 2:
                return None, {"reason": "fine grid too large", "width": width, "w": w}
            z = np.linspace(e0, e1, n + 1)
            y = np.exp(rm.lp(z) - best)
            seg_mass.append(simpson(y, L / n))
        seg_mass = np.array(seg_mass)
        total = seg_mass.sum()
        K = inst.n_classes
        Pk = np.zeros(K)
        for i, m in enumerate(seg_mass):
            mid = 0.5 * (edges[i] + edges[i + 1])
            k = int(np.searchsorted(np.asarray(inst.thresholds), mid, side="left"))
            Pk[k] += m
        res[label] = (Pk / total, math.log(total) + best)
    P, logz = res["full"]
    err = float(np.abs(res["full"][0] - res["half"][0]).max()) / 15.0
    info = {"brute_err": err, "log_norm": logz, "width": width, "w": w, "a": a, "b": b, "n_modes": int(modes.size),
            "mode_z": mode_z.tolist()[:6], "mode_v": mode_v.tolist()[:6], "mu": rm.mu, "n_bps": len(bps)}
    return P, info


# ------------------------------------------------------------------------------------------ rows
def simulate(inst: Instance, n: int, rng: np.random.Generator, override: dict | None = None,
             eps: np.ndarray | None = None) -> np.ndarray:
    """Latent rows; override {node: value or array} replaces a node's value (descendants recomputed)."""
    override = override or {}
    if eps is None:
        eps = np.column_stack([node.noise.sample(rng, n) for node in inst.nodes])
    Z = np.empty((n, inst.d))
    for j, node in enumerate(inst.nodes):
        if j in override:
            Z[:, j] = override[j]
        else:
            Z[:, j] = node.mean(Z) + eps[:, j]
    return Z, eps


def child_value(inst: Instance, zrow: np.ndarray, c: int, zt: float) -> float:
    node = inst.nodes[c]
    P = zrow[node.parents].astype(float).copy()
    P[node.parents.index(inst.target)] = zt
    return float(node.mechanism(P[None, :])[0])


def run_production(inst: Instance, X: np.ndarray, cfg: QuadConfig | None = None):
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        P, err = Oracle(inst, cfg).class_probs(X)
    return P, err, [str(w.message) for w in wlist]


def latent_to_X(inst: Instance, Z: np.ndarray) -> np.ndarray:
    return inst.observe(Z)
