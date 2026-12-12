"""Adversarial-row audit of the production oracle on one admitted card.

usage: uv run python audit_card.py pool-007 [--fast]
Writes results/<iid>.json with per-row production / reference / brute-force probabilities.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
from bottomless.oracle import _LogPost  # noqa: E402
from reference_oracle import ReferenceOracle  # noqa: E402


def build_rows(inst, iid):
    r = derive_rng(PUBLIC_TEST_KEY, "audit", "numerics", iid)
    t = inst.target
    tn = inst.nodes[t]
    s = tn.noise.sd
    rows, cats = [], []

    def add(Z, cat):
        Z = np.atleast_2d(Z)
        for z in Z:
            rows.append(z.copy())
            cats.append(cat)

    # population scale per node
    Zpop, _ = simulate(inst, 50_000, r)
    mean, sd = Zpop.mean(0), Zpop.std(0)
    mu_pop = tn.mean(Zpop)

    # A random
    add(Zpop[:150], "A_random")

    # B pool extremes (20k pool, production on it)
    pool = Zpop[:20_000]
    Xpool = inst.observe(pool)
    Ppool, errpool, _ = run_production(inst, Xpool)
    eps_y = pool[:, t] - mu_pop[:20_000]
    add(pool[np.argsort(-np.abs(eps_y))[:10]], "B_target_resid_extreme")
    add(pool[np.argsort(-np.abs(mu_pop[:20_000] - np.median(mu_pop)))[:10]], "B_mu_extreme")
    cres = []
    for c in inst.children(t):
        node = inst.nodes[c]
        cres.append(np.abs(pool[:, c] - node.mean(pool)) / node.noise.sd)
    cres = np.max(np.array(cres), axis=0)
    add(pool[np.argsort(-cres)[:10]], "B_child_resid_extreme")
    add(pool[np.argsort(np.abs(Ppool[:, 0] - 0.5))[:10]], "B_P_near_half")
    add(pool[np.argsort(-errpool)[:10]], "B_largest_prod_err")
    orc = Oracle(inst)
    lp = _LogPost(inst, inst.latents_from_features(Xpool))
    lo, hi, _ = orc._locate(lp)
    add(pool[np.argsort(hi - lo)[:10]], "B_narrowest_hull")

    base = Zpop[150:152]
    bl = blanket(inst)
    # C far-tail single-node pushes (no resimulation: conflict)
    for b in bl:
        for k in (-20, -10, -6, 6, 10, 20):
            Z = base.copy()
            Z[:, b] = mean[b] + k * sd[b]
            add(Z, "C_push_conflict")
    # D consistent far tail: push a target parent, resimulate descendants with the same noise
    eps_base = None
    for p in tn.parents:
        for k in (-20, -10, -6, 6, 10, 20):
            Z1, eps = simulate(inst, 1, r)
            Z2, _ = simulate(inst, 1, r, override={p: mean[p] + k * sd[p]}, eps=eps)
            add(Z2, "D_push_consistent")
    # E conflicts: child c consistent with z = mu + k s (no child noise)
    z0 = Zpop[152].copy()
    mu0 = float(tn.mean(z0[None, :])[0])
    ch = inst.children(t)
    for c in ch:
        for k in (-50, -20, -10, -6, -3, 3, 6, 10, 20, 50):
            Z = z0.copy()
            Z[c] = child_value(inst, z0, c, mu0 + k * s)
            add(Z, "E_conflict_one_child")
    for k in (-50, -20, -10, -6, -3, 3, 6, 10, 20, 50):
        Z = z0.copy()
        for c in ch:
            Z[c] = child_value(inst, z0, c, mu0 + k * s)
        add(Z, "E_conflict_all_children")
    if len(ch) >= 2:
        for k in (3, 6, 10, 20, 50):
            Z = z0.copy()
            for i, c in enumerate(ch):
                Z[c] = child_value(inst, z0, c, mu0 + (k if i % 2 == 0 else -k) * s)
            add(Z, "E_split_pull")
            Z = z0.copy()
            for i, c in enumerate(ch):
                Z[c] = child_value(inst, z0, c, mu0 + (k if i == 0 else -k) * s)
            add(Z, "E_one_vs_rest")
    # F child beyond its own value range (saturating mechanisms -> plateaus / bimodality)
    for c in ch:
        node = inst.nodes[c]
        for d in (-100, -30, -10, -5, 5, 10, 30, 100):
            Z = z0.copy()
            Z[c] = child_value(inst, z0, c, mu0) + d * node.noise.sd
            add(Z, "F_child_beyond_range")
    # H threshold-centred: prior near threshold, z_y forced to the threshold, children consistent
    thr = inst.thresholds[0]
    near = np.argsort(np.abs(mu_pop - thr))[:10]
    for i in near:
        Zi = Zpop[i:i + 1]
        eps = np.zeros((1, inst.d))
        for j, node in enumerate(inst.nodes):
            pass
        # recover this row's noise, then override the target with the threshold
        eps = Zi - np.array([[0.0] * inst.d])
        Zc = Zi.copy()
        Zc[0, t] = thr
        for c in range(t + 1, inst.d):
            node = inst.nodes[c]
            e = Zi[0, c] - node.mean(Zi)[0]
            Zc[0, c] = node.mean(Zc)[0] + e
        add(Zc, "H_threshold_centred")
    return np.array(rows), cats, {"mean": mean.tolist(), "sd": sd.tolist()}


def special_rows(inst, iid, stats_):
    """Card-specific constructions."""
    rows, cats = [], []
    r = derive_rng(PUBLIC_TEST_KEY, "audit", "numerics-special", iid)
    t = inst.target
    tn = inst.nodes[t]
    mean, sd = np.array(stats_["mean"]), np.array(stats_["sd"])
    # product child with the target in a pair: slope grows with the co-parent -> very sharp posteriors
    for c in inst.children(t):
        node = inst.nodes[c]
        if node.mechanism.kind != "product":
            continue
        j = node.parents.index(t)
        for i, k, q in node.mechanism._pairs:
            if j not in (i, k) or i == k:
                continue
            other = node.parents[k if i == j else i]
            for val in (-1e4, -1e3, -100, -30, -10, -5, 5, 10, 30, 100, 1e3, 1e4):
                Z1, eps = simulate(inst, 1, r)
                Z2, _ = simulate(inst, 1, r, override={other: val}, eps=eps)
                rows.append(Z2[0]); cats.append(f"G_sharp_coparent_{other}")
                # same, but the child pins z_y just next to the threshold
                for off in (-1e-3, 0.0, 1e-3):
                    Z3 = Z2[0].copy()
                    Z3[c] = child_value(inst, Z3, c, inst.thresholds[0] + off)
                    rows.append(Z3); cats.append(f"G_sharp_at_threshold_{other}")
    return rows, cats


def main():
    iid = sys.argv[1]
    C = cards()
    inst = C[iid]
    t0 = time.time()
    Zrows, cats, st = build_rows(inst, iid)
    sr, sc = special_rows(inst, iid, st)
    if sr:
        Zrows = np.vstack([Zrows, np.array(sr)])
        cats = cats + sc
    X = inst.observe(Zrows)
    finite = np.all(np.isfinite(X), axis=1)
    X, Zrows = X[finite], Zrows[finite]
    cats = [c for c, f in zip(cats, finite) if f]
    Zr = inst.latents_from_features(X)
    n = X.shape[0]
    print(iid, "rows", n, "build", round(time.time() - t0, 1), "s", flush=True)

    # production, per category (an exception in one category does not hide the others)
    Pp = np.full((n, inst.n_classes), np.nan)
    ep = np.full(n, np.nan)
    prod_exc = {}
    warn = []
    cats_arr = np.array(cats)
    for cat in sorted(set(cats)):
        idx = np.flatnonzero(cats_arr == cat)
        try:
            P, err, w = run_production(inst, X[idx])
            Pp[idx], ep[idx] = P, err
            warn += [f"{cat}: {m}" for m in w]
        except Exception as e:  # noqa: BLE001
            for i in idx:
                try:
                    P, err, w = run_production(inst, X[i:i + 1])
                    Pp[i], ep[i] = P[0], err[0]
                    warn += [f"{cat} row {i}: {m}" for m in w]
                except Exception as e2:  # noqa: BLE001
                    prod_exc[int(i)] = f"{type(e2).__name__}: {e2}"
    # the whole batch at once, shuffled (chunking / mixed rows)
    perm = derive_rng(PUBLIC_TEST_KEY, "audit", "perm", iid).permutation(n)
    ok = np.array([i not in prod_exc for i in range(n)])
    pidx = perm[ok[perm]]
    Pb_all, eb_all, wb = run_production(inst, X[pidx])
    batch_dev = float(np.abs(Pb_all - Pp[pidx]).max())
    print("  production done", round(time.time() - t0, 1), "s; exceptions", len(prod_exc), "batch dev", batch_dev, flush=True)

    # reference
    ref = ReferenceOracle(inst)
    Pr = np.full((n, inst.n_classes), np.nan)
    rerr = np.full(n, np.nan)
    ref_exc = {}
    rflags = {}
    for i in range(n):
        try:
            q = ref.quadrature(X[i:i + 1])
            Pr[i], rerr[i] = q["P"][0], q["rel_err"][0]
            if q["flags"][0]:
                rflags[i] = q["flags"][0][:2]
        except Exception as e:  # noqa: BLE001
            ref_exc[i] = f"{type(e).__name__}: {e}"[:200]
    print("  reference done", round(time.time() - t0, 1), "s; exceptions", len(ref_exc), flush=True)

    # brute force
    Pbf = np.full((n, inst.n_classes), np.nan)
    bf_info = [None] * n
    bf_exc = {}
    for i in range(n):
        try:
            P, info = brute_row(inst, Zr[i])
            if P is None:
                bf_exc[i] = info["reason"]
                bf_info[i] = info
            else:
                Pbf[i] = P
                bf_info[i] = info
        except Exception as e:  # noqa: BLE001
            bf_exc[i] = f"{type(e).__name__}: {e}"[:200]
    print("  brute done", round(time.time() - t0, 1), "s; exceptions", len(bf_exc), flush=True)

    out = {"iid": iid, "n": n, "cats": cats, "X": X.tolist(), "P_prod": Pp.tolist(), "err_prod": ep.tolist(),
           "P_ref": Pr.tolist(), "relerr_ref": rerr.tolist(), "P_brute": Pbf.tolist(),
           "brute_info": bf_info, "prod_exc": prod_exc, "ref_exc": ref_exc, "ref_flags": rflags,
           "brute_exc": bf_exc, "warnings": warn, "batch_dev": batch_dev,
           "seconds": time.time() - t0}
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
    with open(os.path.join(OUT, "results", f"{iid}.json"), "w") as fh:
        json.dump(out, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("  wrote", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
