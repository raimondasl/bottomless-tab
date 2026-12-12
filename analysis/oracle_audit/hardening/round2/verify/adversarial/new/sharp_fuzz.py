"""Fuzzer aimed at the round-2 rules: small random cards (1-5 children, mlp up to 8 units) whose target weights span
1e-1..1e6 (sharp units), amplitudes 1e-2..10, all noise families; rows: SCM samples, children moved to residual 0 at a
sharp transition, to just inside a local extremum, and conflicts up to 30 noise sds. Truth: composite Gauss-Legendre
written out from the card (Mechanism.__call__ + Noise.logpdf), panels graded geometrically around every unit centre
(+-2^k / |W|), split at the thresholds, mu and every Laplace root (dense sign scan + brentq), over mu +- 40 prior sds;
computed twice (GL20 x n panels, GL30 x 2n panels) and kept only when the two agree to 1e-11.
Silent: |dP| > 1e-8 with err <= 1e-8. Usage: sharp_fuzz.py seed0 seed1"""
import math
import sys
import time
import warnings

import numpy as np
from scipy import optimize
from scipy.special import log_ndtr, logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node


def lu(r, a, b):
    return float(np.exp(r.uniform(np.log(a), np.log(b))))


def rnoise(r):
    fam = str(r.choice(["gaussian", "laplace", "student_t"]))
    return Noise(fam, lu(r, 0.01, 2.0), float(r.uniform(3, 10)) if fam == "student_t" else None)


def sg(r):
    return float(r.choice([-1.0, 1.0]))


def rmech(r):
    kind = str(r.choice(["tanh", "threshold", "mlp", "mlp", "product", "linear"]))
    if kind in ("tanh", "threshold"):
        k = sg(r) * lu(r, 0.1, 1e6)
        return Mechanism(kind, 2, {"w": [k, float(r.normal())], "b": -k * float(r.normal())}, 0.0, lu(r, 0.01, 10))
    if kind == "mlp":
        H = int(r.integers(2, 9))
        W = np.vstack([[sg(r) * lu(r, 0.1, 1e6) for _ in range(H)], r.normal(size=H)])
        c = -W[0] * r.normal(size=H)
        v = np.array([sg(r) * lu(r, 0.01, 5) for _ in range(H)])
        return Mechanism("mlp", 2, {"W": W.tolist(), "c": c.tolist(), "v": v.tolist()})
    if kind == "product":
        return Mechanism("product", 2, {"w": [float(r.normal()) * 3, float(r.normal())], "b": float(r.normal()),
                                        "pairs": [[0, 0, sg(r) * lu(r, 0.01, 100)], [0, 1, float(r.normal())]]})
    return Mechanism("linear", 2, {"w": [sg(r) * lu(r, 0.1, 1e4), float(r.normal())], "b": float(r.normal())})


def rcard(seed):
    r = np.random.default_rng(seed)
    nch = int(r.integers(1, 6))
    tfam = str(r.choice(["gaussian", "laplace"]))
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [float(r.normal())], "b": 0.0}), Noise(tfam, lu(r, 0.3, 2.0)))]
    for _ in range(nch):
        nodes.append(Node([2, 1], rmech(r), rnoise(r)))
    thr = sorted(r.normal(scale=0.7, size=int(r.integers(1, 3))).tolist())
    return Instance(f"sfuzz-{seed}", "classification", len(thr) + 1, nodes, 2, thr, [0, 1] + list(range(3, 3 + nch))), r


def unit_centres(mech, zrow):
    """Centres -beta/W and |W| of every tanh unit of a child (input 0 = target, input 1 = coparent zrow[1])."""
    p = mech.params
    if mech.kind == "mlp":
        W = np.asarray(p["W"], float)
        c = np.asarray(p["c"], float)
        beta = W[1] * zrow[1] + c
        return -beta / W[0], np.abs(W[0])
    if mech.kind in ("tanh", "threshold"):
        w = np.asarray(p["w"], float)
        beta = w[1] * zrow[1] + float(p["b"])
        return np.array([-beta / w[0]]), np.array([abs(w[0])])
    return np.array([]), np.array([])


class Row:
    def __init__(self, inst, z):
        t = inst.nodes[2]
        self.mu = float(t.mechanism(np.array([[z[0]]]))[0])
        self.prior = t.noise
        self.ch = [(inst.nodes[c].mechanism, z[1], z[c], inst.nodes[c].noise) for c in range(3, inst.d)]

    def f(self, k, zz):
        mech, cop, _, _ = self.ch[k]
        return mech(np.column_stack([zz, np.full(zz.size, cop)]))

    def lp(self, zz):
        out = self.prior.logpdf(zz - self.mu)
        for k, (_, _, xc, nz) in enumerate(self.ch):
            out = out + nz.logpdf(xc - self.f(k, zz))
        return out


def truth(inst, z):
    """Window mu +- L, L = 40 prior sds, doubled (up to 640 sds) until the certified mass beyond it,
    C x P_prior(|eps| > L) with C the product of the children's peak densities, is e^-35 below the integral."""
    R = Row(inst, z)
    sd = R.prior.sd
    log_cmax = sum(float(nz.logpdf(np.zeros(1))[0]) for *_, nz in R.ch)
    for L in (40.0 * sd, 80.0 * sd, 160.0 * sd, 320.0 * sd, 640.0 * sd):
        out = truth_window(inst, z, R, L)
        if out is None:
            return None
        P, L2 = out
        if R.prior.family == "laplace":
            log_tail = -L / R.prior.scale
        else:
            log_tail = math.log(2.0) + float(log_ndtr(-L / sd))
        if log_cmax + log_tail < L2 - 35.0:
            return P
    return None


def truth_window(inst, z, R, L):
    sd = R.prior.sd
    a, b = R.mu - L, R.mu + L
    bps = [a, b, R.mu] + list(inst.thresholds)
    for mech, cop, xc, nz in R.ch:  # linear and product children: graded edges around residual roots and vertex
        p = mech.params
        if mech.kind in ("linear", "product"):
            pairs = p.get("pairs", [])
            C = sum(float(q) for i, j, q in pairs if i == 0 and j == 0)
            B = float(p["w"][0]) + sum(float(q) * cop for i, j, q in pairs if (i == 0) != (j == 0))
            A0 = float(p["b"]) + float(p["w"][1]) * cop + sum(float(q) * cop * cop for i, j, q in pairs if i == 1 and j == 1)
            rts = []
            if C == 0.0:
                rts = [(xc - A0) / B] if B != 0 else []
            else:
                rts = [-B / (2 * C)]
                disc = B * B - 4 * C * (A0 - xc)
                if disc > 0:
                    rts += [(-B + s * math.sqrt(disc)) / (2 * C) for s in (-1, 1)]
            for rt in rts:
                slope = max(abs(B + 2 * C * rt), math.sqrt(abs(C) * nz.sd), 1e-300)
                w = nz.sd / slope
                bps += [rt] + [rt + s * 2.0 ** e * w for s in (-1, 1) for e in range(-2, 12)]
    for mech, _, _, _ in R.ch:
        cs, ws = unit_centres(mech, np.asarray(z))
        for c, w in zip(cs, ws):
            if a < c < b:
                bps += [c + s * 2.0 ** e / w for s in (-1, 1) for e in range(-6, 9)] + [c]
    bps = np.unique(np.clip(bps, a, b))
    roots = []
    base = np.unique(np.concatenate([bps, np.linspace(a, b, 400001)]))
    fine = np.unique(np.concatenate([base, 0.5 * (base[1:] + base[:-1]), 0.25 * base[1:] + 0.75 * base[:-1],
                                     0.75 * base[1:] + 0.25 * base[:-1]]))
    for k, (mech, _, xc, nz) in enumerate(R.ch):
        if nz.family != "laplace":
            continue
        rr = xc - R.f(k, fine)
        idx = np.flatnonzero(np.sign(rr[:-1]) * np.sign(rr[1:]) < 0)
        if idx.size > 200:
            return None

        def g(zz, k=k, xc=xc):
            return xc - float(R.f(k, np.array([zz]))[0])

        roots += [optimize.brentq(g, fine[i], fine[i + 1], xtol=1e-300, rtol=1e-15) for i in idx]
        roots += list(fine[np.flatnonzero(rr == 0)])
    edges = np.unique(np.concatenate([bps, roots]))
    out = []
    for nodes, mult in ((20, 1), (30, 2)):
        xg, wg = np.polynomial.legendre.leggauss(nodes)
        seg_m, seg_cls = [], []
        for e0, e1 in zip(edges[:-1], edges[1:]):
            if e1 <= e0:
                continue
            n = mult * max(2, int(math.ceil((e1 - e0) / (0.02 * sd))))
            bnd = np.linspace(e0, e1, n + 1)
            mid = 0.5 * (bnd[1:] + bnd[:-1])
            hw = 0.5 * np.diff(bnd)
            zz = (mid[:, None] + hw[:, None] * xg).ravel()
            ww = (hw[:, None] * wg).ravel()
            seg_m.append(logsumexp(R.lp(zz) + np.log(ww)))
            seg_cls.append(int(np.searchsorted(np.asarray(inst.thresholds), 0.5 * (e0 + e1))))
        seg_m, seg_cls = np.array(seg_m), np.array(seg_cls)
        Lt = logsumexp(seg_m)
        P = np.array([math.exp(logsumexp(seg_m[seg_cls == c]) - Lt) if np.any(seg_cls == c) else 0.0
                      for c in range(inst.n_classes)])
        out.append((P, Lt))
    (P1, _), (P2, L2) = out
    if np.abs(P1 - P2).max() > 1e-11:
        return None
    return P2, L2


def rows_for(inst, r):
    S = inst.sample(6, r)
    Z = [S.Z[i].copy() for i in range(6)]
    for i in range(10):
        z = S.Z[i % 6].copy()
        c = int(r.integers(3, inst.d))
        mech, nz = inst.nodes[c].mechanism, inst.nodes[c].noise
        mode = i % 3
        cs, ws = unit_centres(mech, z)
        if mode == 0 and cs.size:  # residual ~0 at a sharp transition
            h = int(r.integers(0, cs.size))
            z[c] = float(mech(np.array([[cs[h] + r.normal() * 0.5 / ws[h], z[1]]]))[0]) + r.normal() * 1e-3 * nz.sd
        elif mode == 1:  # just inside a local extremum of f
            g = np.linspace(z[2] - 6, z[2] + 6, 200001)
            fv = mech(np.column_stack([g, np.full(g.size, z[1])]))
            d = np.diff(np.sign(np.diff(fv)))
            ext = np.flatnonzero(d != 0) + 1
            if ext.size:
                k = int(r.choice(ext))
                z[c] = float(fv[k]) + (1 if d[k - 1] > 0 else -1) * lu(r, 1e-7, 1e-1) * nz.sd
        else:  # conflict
            z[c] = z[c] + sg(r) * r.uniform(3, 30) * nz.sd
        Z.append(z)
    return np.array(Z)


if __name__ == "__main__":
    s0, s1 = int(sys.argv[1]), int(sys.argv[2])
    st = dict(cards=0, rows=0, checked=0, silent=0, flagged=0, no_truth=0, under=0)
    t0 = time.time()
    for seed in range(s0, s1):
        try:
            inst, r = rcard(seed)
            Z = rows_for(inst, r)
        except Exception:  # noqa: BLE001
            continue
        X = inst.observe(Z)
        st["cards"] += 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                P, err = Oracle(inst).class_probs(X)
            except Exception as e:  # noqa: BLE001
                print(f"seed {seed}: batch RAISED {type(e).__name__}: {e}", flush=True)
                continue
        for i in range(len(X)):
            st["rows"] += 1
            if not err[i] <= 1e-8:
                st["flagged"] += 1
                continue
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                try:
                    T = truth(inst, Z[i])
                except Exception:  # noqa: BLE001
                    T = None
            if T is None:
                st["no_truth"] += 1
                continue
            st["checked"] += 1
            d = float(np.abs(P[i] - T).max())
            if d > 1e-8:
                st["silent"] += 1
                kinds = [inst.nodes[c].mechanism.kind + "/" + inst.nodes[c].noise.family for c in range(3, inst.d)]
                print(f"SILENT seed {seed} row {i}: P={P[i]} truth={T} |dP|={d:.2e} err={err[i]:.1e} kinds={kinds}",
                      flush=True)
            elif d > 1e-10 and d > 10 * err[i]:
                st["under"] += 1
                print(f"  under-reported seed {seed} row {i}: |dP|={d:.1e} err={err[i]:.1e}", flush=True)
        if (seed - s0) % 20 == 19:
            print(f"seed {seed}: {st} {time.time() - t0:.0f}s", flush=True)
    print("DONE", s0, s1, st, f"{time.time() - t0:.0f}s", flush=True)
