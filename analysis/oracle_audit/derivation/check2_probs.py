"""Check (f): P(y=k|x) from my own integration of the FULL joint density (all nodes) vs Oracle.class_probs.

Per row: dense grid (40001 pts) over mu +- L sd0 of the full joint, widened until both edges are 60 nats
below the max; integration window = hull of points within 70 nats, padded; Gauss-Legendre-32 on 1000
(and 2000, for a self-check) uniform panels with extra edges at the class thresholds, at mu (Laplace target)
and at every root of a Laplace child's residual (sign changes on the grid, refined with brentq).
Rows: random rows plus adversarial rows (sharpest posterior, largest oracle error estimate, P nearest 0.5,
lowest log normaliser = most surprising x).
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(__file__))
from indep import Card  # noqa: E402

from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

GL_X, GL_W = np.polynomial.legendre.leggauss(32)
N_POOL = int(os.environ.get("N_POOL", "20000"))
N_RAND = int(os.environ.get("N_RAND", "60"))
N_ADV = int(os.environ.get("N_ADV", "10"))  # per adversarial criterion


def full_joint_row(C: Card, zo: np.ndarray, lj: float, z: np.ndarray) -> np.ndarray:
    Z = np.repeat(zo[None, :], z.size, axis=0)
    Z[:, C.t] = z
    out = np.full(z.size, lj)
    for j in range(C.d):
        out = out + C.dists[j].logpdf(Z[:, j] - C.mean_of(j, Z))
    return out


def gl_integrate(C, zo, lj, edges, m):
    a, b = edges[:-1], edges[1:]
    h = b - a
    keep = h > 0
    a, b, h = a[keep], b[keep], h[keep]
    z = (0.5 * (a + b))[:, None] + (0.5 * h)[:, None] * GL_X[None, :]
    v = np.exp(full_joint_row(C, zo, lj, z.ravel()).reshape(z.shape) - m)
    pan = (v * GL_W[None, :]).sum(axis=1) * 0.5 * h
    return a, b, pan


def row_probs(C: Card, zo: np.ndarray, lj: float):
    t = C.t
    mu = float(C.mean_of(t, zo[None, :])[0])
    sd0 = C.nodes[t]["noise"]["sd"]
    L = 40.0 if C.nodes[t]["noise"]["family"] == "laplace" else 16.0
    for _ in range(20):
        zg = np.linspace(mu - L * sd0, mu + L * sd0, 40001)
        v = full_joint_row(C, zo, lj, zg)
        m = v.max()
        if max(v[0], v[-1]) < m - 60:
            break
        L *= 2
    else:
        raise RuntimeError("window")
    step = zg[1] - zg[0]
    idx = np.flatnonzero(v > m - 70)
    lo, hi = zg[idx[0]] - 2 * step, zg[idx[-1]] + 2 * step
    brk = [tk for tk in C.thr if lo < tk < hi]
    if C.nodes[t]["noise"]["family"] == "laplace" and lo < mu < hi:
        brk.append(mu)
    # kinks of Laplace children (residual roots)
    zf = np.linspace(lo, hi, 40001)
    Zf = np.repeat(zo[None, :], zf.size, axis=0)
    Zf[:, t] = zf
    for c in range(C.d):
        if t in C.nodes[c]["parents"] and C.nodes[c]["noise"]["family"] == "laplace":
            res = Zf[:, c] - C.mean_of(c, Zf)

            def f(zz, c=c):
                Zr = zo.copy()
                Zr[t] = zz
                return float(Zr[c] - C.mean_of(c, Zr[None, :])[0])
            for i in np.flatnonzero(np.sign(res[:-1]) * np.sign(res[1:]) <= 0):
                if res[i] == 0:
                    brk.append(zf[i])
                else:
                    brk.append(optimize.brentq(f, zf[i], zf[i + 1], xtol=1e-15, rtol=1e-15))
    outs = []
    for P in (1000, 2000):
        edges = np.unique(np.concatenate([np.linspace(lo, hi, P + 1), np.asarray(brk, dtype=float)]))
        a, b, pan = gl_integrate(C, zo, lj, edges, m)
        tot = pan.sum()
        cdf = [pan[b <= tk + 1e-300].sum() / tot if tk > lo else 0.0 for tk in C.thr]
        cdf = [min(1.0, c) if tk < hi else 1.0 for c, tk in zip(cdf, C.thr)]
        pk = np.diff(np.concatenate([[0.0], cdf, [1.0]]))
        outs.append((pk, np.log(tot) + m))
    return outs[0][0], abs(outs[0][0] - outs[1][0]).max(), outs[0][1], len(brk)


res_all = {}
for path in sorted(glob.glob(os.environ.get("CARDS", "instances/*.json"))):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    C = Card(path)
    s = inst.sample(N_POOL, rng(PUBLIC_TEST_KEY, "audit", "derivation-probs", iid))
    ora = Oracle(inst)
    post = ora.posterior(s.X, breaks=np.asarray(inst.thresholds), moments=True)
    P_prod, err_prod = ora.class_probs(s.X)
    g = np.random.default_rng(7)
    sel = {"random": g.choice(N_POOL, N_RAND, replace=False).tolist(),
           "sharpest": np.argsort(post.var)[:N_ADV].tolist(),
           "max_err": np.argsort(-err_prod)[:N_ADV].tolist(),
           "near_half": np.argsort(np.abs(P_prod[:, 0] - 0.5))[:N_ADV].tolist(),
           "surprising": np.argsort(post.log_norm)[:N_ADV].tolist()}
    Zo_all, lj_all = C.latents(s.X)
    rec = {}
    worst = {"dP": 0.0}
    for name, rows in sel.items():
        dP, selfchk, dlogZ, ratio = [], [], [], []
        for r in rows:
            pk, sc, logZ, nb = row_probs(C, Zo_all[r], lj_all[r])
            d = float(np.abs(pk - P_prod[r]).max())
            dP.append(d)
            selfchk.append(sc)
            # production log_norm excludes non-blanket factors and Jacobians: compare via constant offset later
            ratio.append(d / max(err_prod[r], 1e-17))
            if d > worst["dP"]:
                worst = {"dP": d, "row": int(r), "crit": name, "P_prod": P_prod[r].tolist(), "P_mine": pk.tolist(),
                         "err_prod": float(err_prod[r]), "post_sd": float(np.sqrt(post.var[r])), "n_kinks": nb}
        rec[name] = {"max_dP": max(dP), "median_dP": float(np.median(dP)), "self_check_max": max(selfchk),
                     "max_dP_over_err_est": max(ratio)}
    rec["worst"] = worst
    rec["oracle_err_max_pool"] = float(err_prod.max())
    rec["min_post_sd_pool"] = float(np.sqrt(post.var.min()))
    rec["seconds"] = round(time.time() - t0, 1)
    res_all[iid] = rec
    print(iid, json.dumps(rec), flush=True)
json.dump(res_all, open(os.path.join(os.path.dirname(__file__), "check2_probs.json"), "w"), indent=1)
