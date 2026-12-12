"""Verifier for DER-1: the Markov-blanket reduction against the full joint, written independently of the
derivation auditor's indep.py.

Full joint: log p(x, z_y = z) = sum over ALL nodes j of log p_eps_j(z_j - f_j(z_pa(j))) + sum over observed
columns of log|d g_j^{-1}/dx_j|. Mechanisms are evaluated through the production forward path
Mechanism.__call__ on the full latent matrix (a different code path from Mechanism.varying used by the
oracle); noise densities come from scipy.stats with scale conversions written here.

(1) (full - _LogPost) must be constant in z per row (random z values, including far tails).
(2) End to end: P(y = 1 | x) from scipy.integrate.quad over exp(full joint) vs Oracle.class_probs.
(3) Negative controls: drop one child factor; drop the target's own factor.
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
from scipy import integrate, stats

from bottomless.oracle import Oracle, _LogPost
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng


def dist(nz):
    if nz.family == "gaussian":
        return stats.norm(0, nz.sd)
    if nz.family == "laplace":
        return stats.laplace(0, nz.sd / math.sqrt(2))
    return stats.t(nz.nu, 0, nz.sd * math.sqrt((nz.nu - 2) / nz.nu))


def logjac(w, x):
    if w.kind == "identity":
        return np.zeros_like(x)
    if w.kind == "affine":
        return np.full_like(x, -math.log(abs(w.a)))
    if w.kind == "exp":
        return -np.log(w.a * x)
    return -0.5 * np.log1p((w.a * x) ** 2)


def full_joint_rows(inst, D, Zobs, lj, zvals, skip=()):
    """Zobs [n, d] (target NaN), zvals [n, G] -> [n, G]."""
    n, G = zvals.shape
    t = inst.target
    Z = np.repeat(Zobs[:, None, :], G, axis=1).reshape(n * G, inst.d)
    Z[:, t] = zvals.reshape(-1)
    out = np.repeat(lj, G)
    for j, node in enumerate(inst.nodes):
        if j in skip:
            continue
        mean = np.zeros(n * G) if node.mechanism is None else node.mechanism(Z[:, node.parents])
        out = out + D[j].logpdf(Z[:, j] - mean)
    return out.reshape(n, G)


res = {}
N_ROWS = int(os.environ.get("N_ROWS", "300"))
N_QUAD = int(os.environ.get("N_QUAD", "25"))
for path in sorted(glob.glob("instances/*.json")):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    t = inst.target
    D = [dist(nd.noise) for nd in inst.nodes]
    g = rng(PUBLIC_TEST_KEY, "audit", "verify-derivation", iid)
    s = inst.sample(N_ROWS, g)
    Zobs = inst.latents_from_features(s.X)
    lj = np.zeros(N_ROWS)
    for col, j in enumerate(inst.feature_nodes):
        lj += logjac(inst.nodes[j].warp, s.X[:, col])
    sd0 = inst.nodes[t].noise.sd
    zt = s.Z[:, t]
    # 20 z values per row: true value, random offsets up to 8 prior sds, two far-tail points
    offs = np.concatenate([np.zeros((N_ROWS, 1)), g.uniform(-8, 8, (N_ROWS, 17)) * sd0,
                           np.full((N_ROWS, 1), -15 * sd0), np.full((N_ROWS, 1), 15 * sd0)], axis=1)
    zv = zt[:, None] + offs
    lp = _LogPost(inst, Zobs)(zv)
    full = full_joint_rows(inst, D, Zobs, lj, zv)
    diff = full - lp
    spread = diff.max(1) - diff.min(1)
    ch = inst.children(t)
    my_ch = [c for c in range(inst.d) if t in inst.nodes[c].parents]
    d1 = full_joint_rows(inst, D, Zobs, lj, zv, skip=(ch[-1],)) - lp
    d2 = full_joint_rows(inst, D, Zobs, lj, zv, skip=(t,)) - lp
    rec = {"children_match": my_ch == ch, "n_children": len(ch),
           "spread_max": float(spread.max()), "spread_rel_max": float((spread / np.maximum(1, np.abs(full).max(1))).max()),
           "negctl_drop_child_spread_median": float(np.median(d1.max(1) - d1.min(1))),
           "negctl_drop_target_spread_median": float(np.median(d2.max(1) - d2.min(1)))}
    # (2) end-to-end P via quad over the full joint (no blanket reduction)
    P_or, err_or = Oracle(inst).class_probs(s.X[:N_QUAD])
    thr = inst.thresholds[0]
    lap = inst.nodes[t].noise.family == "laplace"
    W = (40 if lap else 16) * sd0
    dP = []
    for r in range(N_QUAD):
        mu = inst.nodes[t].mean(Zobs[r : r + 1])[0]
        grid = np.linspace(mu - W, mu + W, 40001)
        vals = full_joint_rows(inst, D, Zobs[r : r + 1], lj[r : r + 1], grid[None, :])[0]
        mx = vals.max()
        assert vals[0] < mx - 60 and vals[-1] < mx - 60, (iid, r, "window too small")
        keep = np.flatnonzero(vals > mx - 60)
        a, b = grid[max(keep[0] - 1, 0)], grid[min(keep[-1] + 1, grid.size - 1)]
        f = lambda z: math.exp(full_joint_rows(inst, D, Zobs[r : r + 1], lj[r : r + 1], np.array([[z]]))[0, 0] - mx)
        pts = [p for p in ([thr, mu, grid[vals.argmax()]] if lap else [thr, grid[vals.argmax()]]) if a < p < b]
        # also split at laplace-child kinks located on the grid
        for c in ch:
            if inst.nodes[c].noise.family == "laplace":
                node = inst.nodes[c]
                Zg = np.repeat(Zobs[r : r + 1], grid.size, axis=0)
                Zg[:, t] = grid
                resid = Zg[:, c] - node.mechanism(Zg[:, node.parents])
                sc = np.flatnonzero(np.sign(resid[:-1]) != np.sign(resid[1:]))
                pts += [0.5 * (grid[i] + grid[i + 1]) for i in sc if a < grid[i] < b]
        pts = sorted(set(pts))
        segs = [a] + pts + [b]
        lo_mass = hi_mass = 0.0
        for u, v in zip(segs[:-1], segs[1:]):
            # mass below / above the threshold
            if v <= thr:
                lo_mass += integrate.quad(f, u, v, epsabs=0, epsrel=1e-12, limit=500)[0]
            elif u >= thr:
                hi_mass += integrate.quad(f, u, v, epsabs=0, epsrel=1e-12, limit=500)[0]
            else:
                lo_mass += integrate.quad(f, u, thr, epsabs=0, epsrel=1e-12, limit=500)[0]
                hi_mass += integrate.quad(f, thr, v, epsabs=0, epsrel=1e-12, limit=500)[0]
        p1 = hi_mass / (lo_mass + hi_mass)
        dP.append(abs(p1 - P_or[r, 1]))
    rec["quad_full_joint_vs_oracle_maxabs_dP"] = float(max(dP))
    rec["oracle_err_max"] = float(err_or.max())
    rec["seconds"] = round(time.time() - t0, 1)
    res[iid] = rec
    print(iid, json.dumps(rec), flush=True)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "v1_joint.json"), "w"), indent=1)
