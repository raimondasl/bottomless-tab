"""Independent brute-force check of the production oracle on the ADMITTED cards (verifies F1's missing check).

Brute force, written for this audit without reusing oracle.py internals:
- warps inverted by own formulas; noise log densities from scipy.stats with the scale derived from sd here;
- every mechanism evaluated through Mechanism.__call__ on a full parent matrix with the target column set to
  each grid value (the sampler's code path, not Mechanism.varying);
- per row: a window mu +- W, widened until both edges are > 60 nats below the max; breakpoints at the
  threshold, at mu for a Laplace target, and at every Laplace-child kink (sign change of the residual on the
  grid, bisected 80 times); composite Simpson on each segment with step <= h_max.
Also runs tests/reference_oracle.ReferenceOracle.quadrature on the same rows.

usage: brute.py <ids comma|all> <n_rows> <n_check> <out.json>
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]  # repo root
sys.path.insert(0, str(ROOT / "tests"))
from reference_oracle import ReferenceOracle  # noqa: E402

from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402


def scale_of(nz):
    if nz.family == "gaussian":
        return nz.sd
    if nz.family == "laplace":
        return nz.sd / math.sqrt(2.0)
    return nz.sd * math.sqrt((nz.nu - 2.0) / nz.nu)


def logpdf(nz, u):
    s = scale_of(nz)
    if nz.family == "gaussian":
        return stats.norm.logpdf(u, scale=s)
    if nz.family == "laplace":
        return stats.laplace.logpdf(u, scale=s)
    return stats.t.logpdf(u, df=nz.nu, scale=s)


def inv_warp(w, x):
    if w.kind == "identity":
        return np.array(x, dtype=float)
    if w.kind == "affine":
        return (x - w.b) / w.a
    if w.kind == "exp":
        return np.log(x) / w.a
    return np.arcsinh(w.a * x) / w.a


def simpson(f, h):
    # f has odd length
    return h / 3.0 * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum())


class Brute:
    def __init__(self, inst):
        self.inst = inst
        self.t = inst.target
        self.ch = inst.children(self.t)

    def latents(self, X):
        inst = self.inst
        Z = np.full((X.shape[0], inst.d), np.nan)
        for col, j in enumerate(inst.feature_nodes):
            Z[:, j] = inv_warp(inst.nodes[j].warp, X[:, col])
        return Z

    def logpost(self, zrow, zg):
        inst, t = self.inst, self.t
        nt = inst.nodes[t]
        mu = float(nt.mechanism(zrow[nt.parents][None, :])[0])
        out = logpdf(nt.noise, zg - mu)
        for c in self.ch:
            nd = inst.nodes[c]
            P = np.repeat(zrow[nd.parents][None, :], zg.size, axis=0)
            P[:, nd.parents.index(t)] = zg
            out = out + logpdf(nd.noise, zrow[c] - nd.mechanism(P))
        return out, mu

    def residual(self, zrow, c, zg):
        nd = self.inst.nodes[c]
        P = np.repeat(zrow[nd.parents][None, :], np.size(zg), axis=0)
        P[:, nd.parents.index(self.t)] = zg
        return zrow[c] - nd.mechanism(P)

    def row(self, zrow, cuts, h_max=2e-4):
        inst, t = self.inst, self.t
        nt = inst.nodes[t]
        _, mu = self.logpost(zrow, np.array([0.0]))
        W = (20.0 if nt.noise.family == "gaussian" else 60.0) * nt.noise.sd
        for _ in range(20):
            g = np.linspace(mu - W, mu + W, 4001)
            lp, _ = self.logpost(zrow, g)
            mx = lp.max()
            if max(lp[0], lp[-1]) < mx - 60:
                break
            W *= 2
        else:
            raise RuntimeError("window")
        keep = np.flatnonzero(lp > mx - 60)
        lo, hi = g[max(keep[0] - 1, 0)], g[min(keep[-1] + 1, g.size - 1)]
        brk = [lo, hi] + [c for c in cuts if lo < c < hi]
        if nt.noise.family == "laplace" and lo < mu < hi:
            brk.append(mu)
        gk = np.linspace(lo, hi, 20001)
        for c in self.ch:
            if inst.nodes[c].noise.family != "laplace":
                continue
            r = self.residual(zrow, c, gk)
            idx = np.flatnonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0)
            for i in idx:
                a, b = gk[i], gk[i + 1]
                fa = r[i]
                for _ in range(80):
                    m = 0.5 * (a + b)
                    fm = self.residual(zrow, c, np.array([m]))[0]
                    if np.sign(fm) == np.sign(fa):
                        a, fa = m, fm
                    else:
                        b = m
                brk.append(0.5 * (a + b))
        brk = np.unique(np.array(brk))
        masses = []
        for a, b in zip(brk[:-1], brk[1:]):
            n = max(2, int(math.ceil((b - a) / h_max)))
            n += n % 2  # even number of intervals
            zz = np.linspace(a, b, n + 1)
            lpz, _ = self.logpost(zrow, zz)
            masses.append(simpson(np.exp(lpz - mx), (b - a) / n))
        masses = np.array(masses)
        total = masses.sum()
        cdf = [masses[brk[1:] <= c + 1e-300].sum() / total for c in cuts]
        return np.array(cdf)


def main():
    ids = sys.argv[1]
    n_rows, n_check, out_path = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    all_ids = sorted(p.stem for p in (ROOT / "instances").glob("*.json"))
    ids = all_ids if ids == "all" else ids.split(",")
    res = {}
    for iid in ids:
        t0 = time.time()
        card = json.loads((ROOT / "instances" / f"{iid}.json").read_text())
        inst = Instance.from_card(card)
        assert inst.card_hash() == card["meta"]["admission"]["card_hash"]
        s = inst.sample(n_rows, rng(PUBLIC_TEST_KEY, "audit", "verify-families", iid))
        P, err = Oracle(inst).class_probs(s.X)
        g = np.random.default_rng(0)
        rand = g.choice(n_rows, size=n_check, replace=False)
        near = np.argsort(np.abs(P[:, 1] - 0.5))[:10]
        mu = inst.nodes[inst.target].mean(s.Z)
        ext = np.argsort(-np.abs(mu - np.median(mu)))[:5]
        rows = np.unique(np.r_[rand, near, ext])
        br = Brute(inst)
        Zl = br.latents(s.X[rows])
        cuts = list(inst.thresholds)
        Pb = np.array([br.row(Zl[i], cuts) for i in range(rows.size)])  # cdf at threshold = P(y=0)
        d_brute = np.abs(Pb[:, 0] - P[rows, 0])
        ref = ReferenceOracle(inst).quadrature(s.X[rows], cdf_points=np.repeat(np.asarray(cuts)[None, :], rows.size, 0))
        d_ref = np.abs(ref["P"] - P[rows]).max(axis=1)
        res[iid] = {"n_rows": n_rows, "n_compared": int(rows.size), "oracle_err_max": float(err.max()),
                    "max_abs_dP_brute": float(d_brute.max()), "max_abs_dP_reference": float(d_ref.max()),
                    "brute_vs_ref": float(np.abs(Pb[:, 0] - ref["P"][:, 0]).max()),
                    "seconds": round(time.time() - t0, 1)}
        print(json.dumps({iid: res[iid]}), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
