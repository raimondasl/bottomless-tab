"""Independent helpers for verifying the numerics audit (written from scratch, not reusing numerics/common.py)."""
import json, math, os, sys, glob, warnings
import numpy as np
from scipy.special import logsumexp
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
from bottomless.scm import Instance
from bottomless.oracle import Oracle, _LogPost, QuadConfig
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng

def card(name):
    with open(os.path.join(REPO, "instances", name + ".json")) as f:
        return Instance.from_card(json.load(f))

def logpdf(nz, u):
    if nz.family == "gaussian":
        s = nz.sd
        return -0.5 * (u / s) ** 2 - math.log(s) - 0.5 * math.log(2 * math.pi)
    if nz.family == "laplace":
        b = nz.sd / math.sqrt(2)
        return -np.abs(u) / b - math.log(2 * b)
    from scipy import stats
    s = nz.sd * math.sqrt((nz.nu - 2) / nz.nu)
    return stats.t.logpdf(u, nz.nu, scale=s)

def logpost_full(inst, zrow, zgrid):
    """Unnormalised log posterior of z_y on zgrid via full Mechanism.__call__ on copies of the row."""
    t = inst.target
    tn = inst.nodes[t]
    mu = float(tn.mechanism(zrow[None, tn.parents])[0])
    out = logpdf(tn.noise, zgrid - mu)
    for c in inst.children(t):
        node = inst.nodes[c]
        M = np.tile(zrow[node.parents], (zgrid.size, 1))
        M[:, node.parents.index(t)] = zgrid
        out = out + logpdf(node.noise, zrow[c] - node.mechanism(M))
    return out, mu

def brute_probs(inst, zrow, lo, hi, n):
    """Trapezoid on a uniform grid with threshold breakpoints; returns class probs and log normaliser."""
    edges = np.concatenate([[lo], [t for t in inst.thresholds if lo < t < hi], [hi]])
    masses = []
    for a, b in zip(edges[:-1], edges[1:]):
        k = max(int(n * (b - a) / (hi - lo)), 1001)
        g = np.linspace(a, b, k)
        v, _ = logpost_full(inst, zrow, g)
        w = np.full(k, (b - a) / (k - 1)); w[0] *= 0.5; w[-1] *= 0.5
        masses.append(logsumexp(v + np.log(w)))
    masses = np.array(masses)
    # classes: below thresholds
    thr = np.asarray(inst.thresholds)
    cls = np.searchsorted(thr, 0.5 * (edges[:-1] + edges[1:]))
    L = logsumexp(masses)
    P = np.zeros(inst.n_classes)
    for k in range(inst.n_classes):
        sel = cls == k
        if sel.any():
            P[k] = np.exp(logsumexp(masses[sel]) - L)
    return P, L
