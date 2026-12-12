"""Independent brute-force posterior P(z_y <= t | x) for admitted cards (read-only).

Written from the card JSON only: own warp inverses, own mechanism evaluation, scipy.stats noise densities,
own window search and piecewise Gauss-Legendre integration with breakpoints (thresholds, Laplace target
location, Laplace child kinks via brentq). Adversarial rows are picked from a large sample by cheap
criteria and compared with the production oracle.
"""
import json
import math
import sys
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import optimize, stats

from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

GLX, GLW = leggauss(24)


def winv(w, x):
    k, a, b = w["kind"], float(w.get("a", 1.0)), float(w.get("b", 0.0))
    if k == "identity":
        return x
    if k == "affine":
        return (x - b) / a
    if k == "exp":
        return np.log(x) / a
    if k == "sinh":
        return np.arcsinh(a * x) / a
    raise ValueError(k)


def mech_eval(m, P):
    """m: card dict; P: [N, p]."""
    k, pr = m["kind"], m["params"]
    if k in ("linear", "tanh", "threshold", "product"):
        pre = P @ np.asarray(pr["w"], float) + float(pr["b"])
        if k == "tanh":
            pre = np.tanh(pre)
        elif k == "threshold":
            pre = 1.0 / (1.0 + np.exp(-pre))
        elif k == "product":
            for i, kk, q in pr.get("pairs", []):
                pre = pre + float(q) * P[:, int(i)] * P[:, int(kk)]
        raw = pre
    elif k == "mlp":
        raw = np.tanh(P @ np.asarray(pr["W"], float) + np.asarray(pr["c"], float)) @ np.asarray(pr["v"], float)
    else:
        raise ValueError(k)
    return float(m["scale"]) * (raw - float(m["shift"]))


def logpdf(nz, u):
    fam, sd = nz["family"], float(nz["sd"])
    if fam == "gaussian":
        return stats.norm.logpdf(u, scale=sd)
    if fam == "laplace":
        return stats.laplace.logpdf(u, scale=sd / math.sqrt(2))
    nu = float(nz["nu"])
    return stats.t.logpdf(u, df=nu, scale=sd * math.sqrt((nu - 2) / nu))


class Brute:
    def __init__(self, card):
        self.c = card
        self.t = int(card["target"])
        self.nodes = card["nodes"]
        self.kids = [j for j, nd in enumerate(self.nodes) if self.t in nd["parents"]]
        self.fn = [int(j) for j in card["feature_nodes"]]
        self.thr = [float(v) for v in card["thresholds"]]

    def setup(self, x):
        d = len(self.nodes)
        z = np.full(d, np.nan)
        for col, j in enumerate(self.fn):
            z[j] = winv(self.nodes[j]["warp"], np.array([x[col]]))[0]
        self.z = z
        nt = self.nodes[self.t]
        self.mu = mech_eval(nt["mechanism"], z[nt["parents"]][None, :])[0]

    def logpost(self, zg):
        nt = self.nodes[self.t]
        out = logpdf(nt["noise"], zg - self.mu)
        for c in self.kids:
            nd = self.nodes[c]
            par = nd["parents"]
            P = np.repeat(self.z[par][None, :], zg.size, axis=0)
            P[:, par.index(self.t)] = zg
            out = out + logpdf(nd["noise"], self.z[c] - mech_eval(nd["mechanism"], P))
        return out

    def kinks(self, lo, hi):
        pts = []
        if self.nodes[self.t]["noise"]["family"] == "laplace":
            pts.append(self.mu)
        for c in self.kids:
            nd = self.nodes[c]
            if nd["noise"]["family"] != "laplace":
                continue
            par = nd["parents"]

            def res(zv, nd=nd, par=par, c=c):
                zv = np.atleast_1d(zv)
                P = np.repeat(self.z[par][None, :], zv.size, axis=0)
                P[:, par.index(self.t)] = zv
                return self.z[c] - mech_eval(nd["mechanism"], P)

            g = np.linspace(lo, hi, 20001)
            r = res(g)
            for i in np.flatnonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0):
                if r[i] == 0:
                    pts.append(g[i])
                    continue
                if r[i + 1] == 0:
                    continue
                pts.append(optimize.brentq(lambda v: res(v)[0], g[i], g[i + 1], xtol=1e-15, rtol=1e-15))
        return pts

    def cdf(self, x, panels=3000):
        self.setup(x)
        sd = float(self.nodes[self.t]["noise"]["sd"])
        half = 60 * sd
        while True:
            g = np.linspace(self.mu - half, self.mu + half, 40001)
            v = self.logpost(g)
            mx = v.max()
            keep = v > mx - 60
            if keep[0] or keep[-1]:
                half *= 2
                continue
            break
        i0, i1 = np.flatnonzero(keep)[[0, -1]]
        lo, hi = g[max(i0 - 2, 0)], g[min(i1 + 2, g.size - 1)]
        edges = np.linspace(lo, hi, panels + 1)
        extra = [p for p in self.thr + self.kinks(lo, hi) if lo < p < hi]
        edges = np.unique(np.concatenate([edges, extra]))
        a, b = edges[:-1], edges[1:]
        zq = (0.5 * (a + b))[:, None] + (0.5 * (b - a))[:, None] * GLX[None, :]
        lv = self.logpost(zq.ravel()).reshape(zq.shape)
        w = np.exp(lv - mx) * (0.5 * (b - a))[:, None] * GLW[None, :]
        pan = w.sum(axis=1)
        cum = np.concatenate([[0.0], np.cumsum(pan)])
        tot = cum[-1]
        out = []
        for t in self.thr:
            if t <= lo:
                out.append(0.0)
            elif t >= hi:
                out.append(1.0)
            else:
                out.append(cum[np.searchsorted(edges, t)] / tot)
        return np.array(out)


def pick_rows(inst, n_big, n_rand, key):
    s = inst.sample(n_big, rng(PUBLIC_TEST_KEY, "audit", "families", "brute", key))
    t = inst.target
    mu = inst.nodes[t].mean(s.Z)
    sel = {}
    k = 6

    def add(name, idx):
        sel[name] = [int(i) for i in idx]

    add("mu_max", np.argsort(mu)[-k:])
    add("mu_min", np.argsort(mu)[:k])
    add("zy_extreme", np.argsort(np.abs(s.Z[:, t]))[-k:])
    add("prior_surprise", np.argsort(np.abs(s.Z[:, t] - mu))[-k:])
    for c in inst.children(t):
        nd = inst.nodes[c]
        r = (s.Z[:, c] - nd.mean(s.Z)) / nd.noise.sd
        add(f"child{c}_resid", np.argsort(np.abs(r))[-4:])
    feat_abs = np.abs(s.Z[:, [j for j in range(inst.d) if j != t]]).max(axis=1)
    add("any_latent_extreme", np.argsort(feat_abs)[-k:])
    add("near_threshold", np.argsort(np.abs(s.Z[:, t] - inst.thresholds[0]))[:k])
    add("random", np.arange(n_rand))
    idx = sorted(set(i for v in sel.values() for i in v))
    return s, idx, sel


if __name__ == "__main__":
    ids = sys.argv[1].split(",")
    n_big, n_rand, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    res = {}
    for iid in ids:
        t0 = time.time()
        card = json.load(open(f"instances/{iid}.json"))
        inst = Instance.from_card(card)
        s, idx, sel = pick_rows(inst, n_big, n_rand, iid)
        X = s.X[idx]
        post = Oracle(inst).posterior(X, breaks=np.asarray(inst.thresholds))
        B = Brute(card)
        bc = np.array([B.cdf(x) for x in X])
        d = np.abs(bc - post.cdf).max(axis=1)
        worst = int(np.argmax(d))
        name_of = {i: n for n, v in sel.items() for i in v}
        res[iid] = dict(family=inst.family, n_rows=len(idx), max_abs_diff=float(d.max()),
                        worst_row_kind=name_of.get(idx[worst]),
                        worst_cdf_oracle=float(post.cdf[worst, 0]), worst_cdf_brute=float(bc[worst, 0]),
                        oracle_err_max=float(post.err.max()), panels_max=int(post.panels.max()),
                        per_kind_max={n: float(max(d[idx.index(i)] for i in v)) for n, v in sel.items()},
                        secs=round(time.time() - t0, 1))
        print(iid, inst.family, json.dumps(res[iid]), flush=True)
    json.dump(res, open(out, "w"), indent=1)
