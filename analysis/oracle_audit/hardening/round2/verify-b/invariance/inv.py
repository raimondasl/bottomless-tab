"""Round 2-b invariance check on SCM rows of one admitted card (PUBLIC_TEST_KEY, fresh label "oracle-r2-verify-b").

Oracles: r3 = the working tree's bottomless/oracle.py (round 2-b), r1 = 607a198 (round 1), r0 = b3782e1 (pre-audit),
and optionally r2 = the round-2 snapshot the implementer compared against (scratchpad/round3/oracle_r2.py).

usage: uv run python inv.py CARD N PATH [--r2]      PATH in {class, pit}; appends one JSON line to results.jsonl

class: Oracle.class_probs (the K1 / admission / oracle-G0 Bayes path). pit: posterior with z_true as the only breakpoint
(as analysis/oracle_g0.py does). Each oracle runs once, instrumented by pass-through wrappers that record the code path
every row took. Timing is measured separately (timing.py) without the wrappers; the CPU here is only indicative.
"""
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
R3DIR = HERE  # oracle_r2.py: the round-2 snapshot, rebuilt from git and ../../r2.patch
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from threadpoolctl import threadpool_limits  # noqa: E402

import bottomless.oracle as N  # noqa: E402
import oracle_r0 as R0  # noqa: E402
import oracle_r1 as R1  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

REC: dict = {}
ON = [True]
IN_KINK = [False]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def push(key, val):
    if ON[0]:
        REC.setdefault(key, []).append(val)


def wrap(owner, name, post, pre=None, static=False):
    orig = getattr(owner, name)

    def f(*a, **k):
        if pre:
            pre(a, k)
        try:
            out = orig(*a, **k)
        finally:
            if pre:
                IN_KINK[0] = False
        post(a, k, out)
        return out

    setattr(owner, name, staticmethod(f) if static else f)


def instrument(mods):
    for tag, mod in mods.items():
        wrap(mod.Oracle, "_scan", lambda a, k, out, t=tag: push(f"{t}_scan", (a[1].mu.shape[0], int(a[4]),
                                                                               float(np.sum(a[3])))))
        wrap(mod.Oracle, "_solve", lambda a, k, out, t=tag: push(f"{t}_solve", {kk: np.copy(out[kk]) for kk in
                                                                                ("panels", "err", "log_norm")}))
    for tag in ("r3", "r2", "r1"):
        if tag not in mods:
            continue
        mod = mods[tag]
        wrap(mod.Oracle, "_extension", lambda a, k, out, t=tag: push(f"{t}_ext", (a[2].size, int(np.sum(out[0])))))
        wrap(mod.Oracle, "_resolve", lambda a, k, out, t=tag: push(f"{t}_resolve", (a[2].size, int(np.sum(out[1])))))
    for tag in ("r3", "r2"):
        if tag not in mods:
            continue
        mod = mods[tag]
        wrap(mod.Oracle, "_locate", lambda a, k, out, t=tag: push(f"{t}_locate", (
            out[0].copy(), out[1].copy(), out[2].copy(), out[3]["flagged"].copy(), out[3]["dead"].copy(),
            np.unique(out[3]["refined"][0]).size, out[3]["log_tail"].copy())))
        wrap(mod.Oracle, "_fast_path", lambda a, k, out, t=tag: push(f"{t}_fast", (out.size, int(np.sum(~out)))))
        wrap(mod._LogPost, "kinks", lambda a, k, out, t=tag: push(f"{t}_kinks", (
            a[0].mu.shape[0], out[0].copy(), out[1].copy(), out[2].copy())),
            pre=(lambda a, k: IN_KINK.__setitem__(0, True)) if tag == "r3" else None)
        wrap(mod._LogPost, "zones", lambda a, k, out, t=tag: push(f"{t}_zones", (
            np.unique(out[0]).size, out[0].size, int(np.sum(out[2])))))
        wrap(mod.Oracle, "_fine", lambda a, k, out, t=tag: push(f"{t}_fine", (
            a[2].size, 0 if a[6] is None else a[6].shape[1], int(a[8]), int(np.sum(out["missed"])),
            int(np.sum(out["lost"])), np.copy(out["err"]))))
        wrap(mod.Oracle, "_round_off", lambda a, k, out, t=tag: push(f"{t}_floor", np.copy(out)), static=True)
    wrap(R1.Oracle, "_locate", lambda a, k, out: push("r1_locate", (
        out[0].copy(), out[1].copy(), out[2].copy(), out[3]["flagged"].copy(),
        0 if out[3]["refined"] is None else int(np.sum(np.any(~np.isnan(out[3]["refined"]), axis=1))),
        out[3]["log_tail"].copy())))
    wrap(R0.Oracle, "_locate", lambda a, k, out: push("r0_locate", (out[0].copy(), out[1].copy(), out[2].copy())))
    wrap(R1._LogPost, "kinks", lambda a, k, out: push("r1_kinks", (None if out[0] is None else out[0].copy(),
                                                                   out[1].copy())))
    wrap(R0._LogPost, "kinks", lambda a, k, out: push("r0_kinks", None if out is None else out.copy()))
    wrap(R1.Oracle, "_fine", lambda a, k, out: push("r1_fine", (a[2].size, 0 if a[6] is None else a[6].shape[1],
                                                                int(a[8]), int(np.sum(out["missed"])))))
    orig_tv = N._tv

    def tv(mech, fixed, j, zc, za, zb, ra, rb):
        if IN_KINK[0] and za.ndim == 2 and za.shape[1] == 1:  # tv_cells: a depth >= 1 cell of the kink search
            push("r3_kink_cells", za.shape[0])
        return orig_tv(mech, fixed, j, zc, za, zb, ra, rb)

    N._tv = tv


def roots_new(recs, n):
    out = []
    for r, kr, kz, _ in recs:
        order = np.lexsort((kz, kr))
        kr, kz = kr[order], kz[order]
        cuts = np.searchsorted(kr, np.arange(r + 1))
        out.extend(kz[cuts[i]:cuts[i + 1]] for i in range(r))
    assert len(out) == n, (len(out), n)
    return out


def roots_old(arrs, n):
    out = []
    for a in arrs:
        if a is None:
            return None
        for row in a:
            out.append(np.sort(row[~np.isnan(row)]))
    assert len(out) == n
    return out


def cmp_roots(ra, rb):
    ca, cb = np.array([x.size for x in ra]), np.array([x.size for x in rb])
    same = ca == cb
    dz = max((float(np.max(np.abs(a - b))) for a, b, s in zip(ra, rb, same) if s and a.size), default=0.0)
    return {"rows_count_differs": int(np.sum(~same)), "max_abs_root_diff": dz,
            "total_roots": [int(ca.sum()), int(cb.sum())],
            "max_roots_per_row": [int(ca.max(initial=0)), int(cb.max(initial=0))]}, ~same


def floors(recs, sizes):
    """_round_off is called twice per row block (1% and 99% quantile nodes); max of each consecutive pair."""
    out, i = [], 0
    for r in sizes:
        got = 0
        parts = []
        while got < r:
            a, b = recs[i], recs[i + 1]
            assert a.shape == b.shape
            parts.append(np.maximum(a, b))
            got += a.size
            i += 2
        out.append(np.concatenate(parts))
    assert i == len(recs)
    return np.concatenate(out)


def call(mod, inst, X, path, breaks):
    REC.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t0 = time.process_time()
        if path == "class":
            P, err = mod.Oracle(inst).class_probs(X)
            val = P
        else:
            post = mod.Oracle(inst).posterior(X, breaks=breaks)
            val, err = post.cdf[:, 0].copy(), post.err
        dt = time.process_time() - t0
    return {"val": val, "err": np.asarray(err).copy(), "rec": dict(REC), "warn": [str(x.message) for x in w],
            "cpu": dt}


def paths_new(R, tag, n, err):
    lo, hi, m, fl, dead, _, ltail = (np.concatenate([x[i] for x in R[f"{tag}_locate"]]) if i != 5 else None
                                     for i in range(7))
    nref = int(sum(x[5] for x in R[f"{tag}_locate"]))
    sol = {k: np.concatenate([x[k] for x in R[f"{tag}_solve"]]) for k in ("panels", "err", "log_norm")}
    sizes = [x["err"].size for x in R[f"{tag}_solve"]]
    floor = floors(R[f"{tag}_floor"], sizes) if tag == "r3" else np.concatenate(R[f"{tag}_floor"])
    fine = R[f"{tag}_fine"]
    quad = np.concatenate([x[5] for x in fine]) if all(x[2] == 1 for x in fine) and len(fine) == len(sizes) else None
    trunc = np.exp(ltail - sol["log_norm"])
    p = {"locate_flagged": int(fl.sum()), "dead": int(dead.sum()), "refined_rows": nref,
         "fast_path_rows": int(sum(x[0] for x in R.get(f"{tag}_fast", []))),
         "fast_path_misses": int(sum(x[1] for x in R.get(f"{tag}_fast", []))),
         "resolve_rows": int(sum(x[0] for x in R.get(f"{tag}_resolve", []))),
         "resolve_flagged": int(sum(x[1] for x in R.get(f"{tag}_resolve", []))),
         "extension_rows": int(sum(x[0] for x in R.get(f"{tag}_ext", []))),
         "extension_certified": int(sum(x[1] for x in R.get(f"{tag}_ext", []))),
         "scans": len(R[f"{tag}_scan"]), "scan_rows_total": int(sum(x[0] for x in R[f"{tag}_scan"])),
         "scan_G_gt_401_rows": int(sum(x[0] for x in R[f"{tag}_scan"] if x[1] > 401)),
         "kink_flagged": int(sum(int(np.sum(x[3])) for x in R.get(f"{tag}_kinks", []))),
         "kink_bisect_cells": int(sum(R.get(f"{tag}_kink_cells", []))),
         "zone_rows": int(sum(x[0] for x in R.get(f"{tag}_zones", []))),
         "zone_edges": int(sum(x[1] for x in R.get(f"{tag}_zones", []))),
         "zone_flagged": int(sum(x[2] for x in R.get(f"{tag}_zones", []))),
         "fine_calls": len(fine), "fine_max_extra_width": int(max((x[1] for x in fine), default=0)),
         "fine_pieces_gt1_rows": int(sum(x[0] for x in fine if x[2] > 1)),
         "fine_missed": int(sum(x[3] for x in fine)), "fine_lost": int(sum(x[4] for x in fine)),
         "panels_values": sorted(set(int(v) for v in np.unique(sol["panels"]))),
         "err_inf_rows": int(np.sum(~np.isfinite(err))),
         "floor_max": float(floor.max()), "floor_median": float(np.median(floor)),
         "rows_floor_is_err": int(np.sum(floor >= err)),
         "max_trunc_rel": float(trunc.max())}
    if quad is not None:
        p["quad_err_max"] = float(quad.max())
        p["rows_quad_is_err"] = int(np.sum(quad >= err))
    arr = {"lo": lo, "hi": hi, "m": m, "panels": sol["panels"], "log_norm": sol["log_norm"], "floor": floor}
    return p, arr


def main():
    card_id, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with_r2 = "--r2" in sys.argv
    oracle_path = os.path.join(REPO, "bottomless", "oracle.py")
    h0 = sha(oracle_path)
    card = json.load(open(os.path.join(REPO, "instances", f"{card_id}.json")))
    inst = Instance.from_card(card)
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify-b", "invariance", f"n{n}", inst.instance_id))
    X = s.X
    breaks = s.Z[:, inst.target][:, None] if path == "pit" else None
    mods = {"r3": N, "r1": R1, "r0": R0}
    if with_r2:
        sys.path.insert(0, R3DIR)
        import oracle_r2 as R2
        mods["r2"] = R2
    instrument(mods)
    first = {}
    with threadpool_limits(1):
        for tag in mods:
            ON[0] = True
            first[tag] = call(mods[tag], inst, X, path, breaks)
    ON[0] = False
    h1 = sha(oracle_path)
    out = {"card": card_id, "n": n, "path": path, "family": inst.family, "n_classes": inst.n_classes,
           "card_hash_ok": inst.card_hash() == card["meta"]["admission"]["card_hash"],
           "oracle_sha_start": h0, "oracle_sha_end": h1,
           "children": [(inst.nodes[c].mechanism.kind, inst.nodes[c].noise.family) for c in inst.children(inst.target)],
           "target_noise": inst.nodes[inst.target].noise.family,
           "cpu_instrumented": {t: first[t]["cpu"] for t in first},
           "warn": {t: first[t]["warn"] for t in first}}
    v3 = first["r3"]["val"]
    out["all_finite_r3"] = bool(np.all(np.isfinite(v3)))
    for t in [x for x in mods if x != "r3"]:
        d = np.abs(v3 - first[t]["val"])
        if d.ndim == 1:
            d = d[:, None]
        out[f"max_abs_d_{t}"] = float(d.max())
        out[f"rows_d_{t}_nonzero"] = int(np.sum(d.max(axis=1) > 0))
        out[f"rows_d_{t}_gt_1e-12"] = int(np.sum(d.max(axis=1) > 1e-12))
        out[f"bit_identical_{t}"] = bool(np.array_equal(v3, first[t]["val"]))
        if path == "class":
            out[f"argmax_flips_{t}"] = int(np.sum(v3.argmax(1) != first[t]["val"].argmax(1)))
    for t in first:
        e = first[t]["err"]
        out[f"err_{t}"] = {"max": float(np.max(e)), "median": float(np.median(e)), "inf": int(np.sum(~np.isfinite(e))),
                           "gt_1e-13": int(np.sum(e > 1e-13)), "gt_1e-12": int(np.sum(e > 1e-12)),
                           "gt_tol": int(np.sum(e > 1e-10)), "gt_budget": int(np.sum(e > 1e-8))}
    R = first["r3"]["rec"]
    out["paths_r3"], a3 = paths_new(R, "r3", n, first["r3"]["err"])
    if with_r2:
        out["paths_r2"], a2 = paths_new(first["r2"]["rec"], "r2", n, first["r2"]["err"])
    Q = first["r1"]["rec"]
    lo1, hi1, m1, fl1 = (np.concatenate([x[i] for x in Q["r1_locate"]]) for i in range(4))
    sol1 = {k: np.concatenate([x[k] for x in Q["r1_solve"]]) for k in ("panels", "err", "log_norm")}
    fine1 = Q["r1_fine"]
    out["paths_r1"] = {
        "locate_flagged": int(fl1.sum()), "refined_rows": int(sum(x[4] for x in Q["r1_locate"])),
        "resolve_rows": int(sum(x[0] for x in Q.get("r1_resolve", []))),
        "resolve_flagged": int(sum(x[1] for x in Q.get("r1_resolve", []))),
        "extension_rows": int(sum(x[0] for x in Q.get("r1_ext", []))),
        "extension_certified": int(sum(x[1] for x in Q.get("r1_ext", []))),
        "scans": len(Q["r1_scan"]), "scan_rows_total": int(sum(x[0] for x in Q["r1_scan"])),
        "kink_flagged": int(sum(int(np.sum(x[1])) for x in Q.get("r1_kinks", []))),
        "fine_max_extra_width": int(max((x[1] for x in fine1), default=0)),
        "fine_P_gt32_rows": int(sum(x[0] for x in fine1 if x[2] > 32)),
        "fine_missed": int(sum(x[3] for x in fine1)),
        "panels_values": sorted(set(int(p) for p in np.unique(sol1["panels"])))}
    Z = first["r0"]["rec"]
    lo0, hi0, m0 = (np.concatenate([x[i] for x in Z["r0_locate"]]) for i in range(3))
    sol0 = {k: np.concatenate([x[k] for x in Z["r0_solve"]]) for k in ("panels", "err", "log_norm")}
    out["paths_r0"] = {"scans": len(Z["r0_scan"]), "scan_rows_total": int(sum(x[0] for x in Z["r0_scan"])),
                       "panels_values": sorted(set(int(p) for p in np.unique(sol0["panels"])))}
    lo, hi, m = a3["lo"], a3["hi"], a3["m"]
    diff = {"scan_sequence_identical_r1": Q["r1_scan"] == R["r3_scan"],
            "scan_sequence_identical_r0": Z["r0_scan"] == R["r3_scan"],
            "window_rows_differ_r1": int(np.sum((lo != lo1) | (hi != hi1) | (m != m1))),
            "window_rows_differ_r0": int(np.sum((lo != lo0) | (hi != hi0) | (m != m0))),
            "panels_rows_differ_r1": int(np.sum(a3["panels"] != sol1["panels"])),
            "panels_rows_differ_r0": int(np.sum(a3["panels"] != sol0["panels"])),
            "log_norm_max_abs_d_r1": float(np.max(np.abs(a3["log_norm"] - sol1["log_norm"]))),
            "log_norm_max_abs_d_r0": float(np.max(np.abs(a3["log_norm"] - sol0["log_norm"])))}
    if with_r2:
        diff.update(scan_sequence_identical_r2=first["r2"]["rec"]["r2_scan"] == R["r3_scan"],
                    window_rows_differ_r2=int(np.sum((lo != a2["lo"]) | (hi != a2["hi"]) | (m != a2["m"]))),
                    panels_rows_differ_r2=int(np.sum(a3["panels"] != a2["panels"])),
                    log_norm_max_abs_d_r2=float(np.max(np.abs(a3["log_norm"] - a2["log_norm"]))))
    path_diff = (lo != lo1) | (hi != hi1) | (m != m1) | (a3["panels"] != sol1["panels"])
    kinks_n = R.get("r3_kinks", [])
    if kinks_n:
        kn = roots_new(kinks_n, n)
        diff["kinks_total_r3"] = int(sum(x.size for x in kn))
        ko1 = roots_old([x[0] for x in Q["r1_kinks"]], n)
        ko0 = roots_old(Z["r0_kinks"], n)
        if ko1 is not None:
            diff["kinks_vs_r1"], cd1 = cmp_roots(kn, ko1)
            path_diff |= cd1
        if ko0 is not None:
            diff["kinks_vs_r0"], _ = cmp_roots(kn, ko0)
        if with_r2:
            diff["kinks_vs_r2"], _ = cmp_roots(kn, roots_new(first["r2"]["rec"]["r2_kinks"], n))
    diff["rows_any_path_difference_r1"] = int(np.sum(path_diff))
    out["diff"] = diff
    np.savez_compressed(os.path.join(HERE, "arrays", f"{card_id}_{n}_{path}.npz"),
                        **{f"v_{t}": first[t]["val"] for t in first}, **{f"e_{t}": first[t]["err"] for t in first},
                        floor=a3["floor"], panels3=a3["panels"], panels1=sol1["panels"], lo=lo, hi=hi, m=m, lo1=lo1,
                        hi1=hi1, m1=m1)
    line = json.dumps(out)
    print(line, flush=True)
    with open(os.path.join(HERE, os.environ.get("INV_OUT", "results.jsonl")), "a") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main()
