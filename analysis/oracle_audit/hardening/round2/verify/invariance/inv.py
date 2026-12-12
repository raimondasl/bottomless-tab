"""Round-2 invariance check: current oracle (r2, the working tree) vs round 1 (607a198, r1) vs pre-audit (b3782e1, r0)
on SCM rows of one admitted card (public test key, fresh label), one path per call.

usage: uv run python inv.py CARD N PATH REPS      PATH in {class, pit}; appends one JSON line to results.jsonl

class: Oracle.class_probs (the K1 / admission / oracle-G0 Bayes path).  pit: posterior with z_true as the only
breakpoint (as analysis/oracle_g0.py does). Each oracle is instrumented (pass-through wrappers) to expose the code path
every row took; only the first run of each oracle is recorded. Timing: process_time per run, runs alternate
(r1, r2, r0, then r2, r1, r1, r2, ... for REPS repetitions of r1 / r2; r0 once).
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


def instrument():
    for tag, mod in (("n", N), ("o1", R1), ("o0", R0)):
        wrap(mod.Oracle, "_scan", lambda a, k, out, t=tag: push(f"{t}_scan", (a[1].mu.shape[0], int(a[4]),
                                                                               float(np.sum(a[3])))))
        wrap(mod.Oracle, "_solve", lambda a, k, out, t=tag: push(f"{t}_solve", {kk: np.copy(out[kk]) for kk in
                                                                                ("panels", "err", "log_norm")}))
    for tag, mod in (("n", N), ("o1", R1)):
        wrap(mod.Oracle, "_extension", lambda a, k, out, t=tag: push(f"{t}_ext", (a[2].size, int(np.sum(out[0])))))
        wrap(mod.Oracle, "_resolve", lambda a, k, out, t=tag: push(f"{t}_resolve", (a[2].size, int(np.sum(out[1])))))
    # locate: final window per row, flags
    wrap(N.Oracle, "_locate", lambda a, k, out: push("n_locate", (out[0].copy(), out[1].copy(), out[2].copy(),
                                                                  out[3]["flagged"].copy(), out[3]["dead"].copy(),
                                                                  np.unique(out[3]["refined"][0]).size,
                                                                  out[3]["log_tail"].copy())))
    wrap(R1.Oracle, "_locate", lambda a, k, out: push("o1_locate", (out[0].copy(), out[1].copy(), out[2].copy(),
                                                                    out[3]["flagged"].copy(),
                                                                    0 if out[3]["refined"] is None else int(np.sum(
                                                                        np.any(~np.isnan(out[3]["refined"]), axis=1))),
                                                                    out[3]["log_tail"].copy())))
    wrap(R0.Oracle, "_locate", lambda a, k, out: push("o0_locate", (out[0].copy(), out[1].copy(), out[2].copy())))
    wrap(N.Oracle, "_fast_path", lambda a, k, out: push("n_fast", (out.size, int(np.sum(~out)))))
    # kinks
    def kpre(a, k):
        IN_KINK[0] = True
    wrap(N._LogPost, "kinks", lambda a, k, out: push("n_kinks", (a[0].mu.shape[0], out[0].copy(), out[1].copy(),
                                                                 out[2].copy())), pre=kpre)
    wrap(R1._LogPost, "kinks", lambda a, k, out: push("o1_kinks", (None if out[0] is None else out[0].copy(),
                                                                   out[1].copy())))
    wrap(R0._LogPost, "kinks", lambda a, k, out: push("o0_kinks", None if out is None else out.copy()))
    orig_tv = N._tv

    def tv(mech, fixed, j, zc, za, zb, ra, rb):
        if IN_KINK[0] and za.ndim == 2 and za.shape[1] == 1:  # tv_cells: a depth >= 1 cell of the kink certificate
            push("n_kink_cells", za.shape[0])
        return orig_tv(mech, fixed, j, zc, za, zb, ra, rb)

    N._tv = tv
    wrap(N._LogPost, "zones", lambda a, k, out: push("n_zones", (np.unique(out[0]).size, out[0].size,
                                                                 int(np.sum(out[2])))))
    wrap(N.Oracle, "_fine", lambda a, k, out: push("n_fine", (a[2].size, 0 if a[6] is None else a[6].shape[1],
                                                              int(a[8]), int(np.sum(out["missed"])),
                                                              int(np.sum(out["lost"])))))
    wrap(R1.Oracle, "_fine", lambda a, k, out: push("o1_fine", (a[2].size, 0 if a[6] is None else a[6].shape[1],
                                                                int(a[8]), int(np.sum(out["missed"])))))
    wrap(N.Oracle, "_round_off", lambda a, k, out: push("n_floor", np.copy(out)), static=True)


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
    return {"rows_count_differs": int(np.sum(~same)), "max_abs_root_diff": dz, "total_roots": [int(ca.sum()),
                                                                                                  int(cb.sum())],
            "max_roots_per_row": [int(ca.max(initial=0)), int(cb.max(initial=0))]}, ~same


def call(mod, tag, inst, X, path, breaks):
    REC.clear()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t0, w0 = time.process_time(), time.perf_counter()
        if path == "class":
            P, err = mod.Oracle(inst).class_probs(X)
            val = P
        else:
            post = mod.Oracle(inst).posterior(X, breaks=breaks)
            val, err = post.cdf[:, 0].copy(), post.err
        dt, dw = time.process_time() - t0, time.perf_counter() - w0
    return {"val": val, "err": np.asarray(err).copy(), "rec": dict(REC), "warn": [str(x.message) for x in w],
            "cpu": dt, "wall": dw}


def main():
    card_id, n, path, reps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    h0 = sha(os.path.join(REPO, "bottomless", "oracle.py"))
    card = json.load(open(os.path.join(REPO, "instances", f"{card_id}.json")))
    inst = Instance.from_card(card)
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify", "invariance", f"n{n}", inst.instance_id))
    X = s.X
    breaks = s.Z[:, inst.target][:, None] if path == "pit" else None
    instrument()
    mods = {"r2": N, "r1": R1, "r0": R0}
    seq = []
    for rep in range(reps):
        seq += ["r1", "r2"] if rep % 2 == 0 else ["r2", "r1"]
        if rep == 0:
            seq.append("r0")
    first, cpu, wall = {}, {"r2": [], "r1": [], "r0": []}, {"r2": [], "r1": [], "r0": []}
    with threadpool_limits(1):
        for tag in seq:
            ON[0] = tag not in first
            res = call(mods[tag], tag, inst, X, path, breaks)
            cpu[tag].append(res["cpu"]), wall[tag].append(res["wall"])
            if tag not in first:
                first[tag] = res
    ON[0] = False
    h1 = sha(os.path.join(REPO, "bottomless", "oracle.py"))
    r2, r1, r0 = first["r2"], first["r1"], first["r0"]
    out = {"card": card_id, "n": n, "path": path, "reps": reps, "family": inst.family, "n_classes": inst.n_classes,
           "card_hash_ok": inst.card_hash() == card["meta"]["admission"]["card_hash"],
           "oracle_sha_start": h0, "oracle_sha_end": h1,
           "children_noise": [inst.nodes[c].noise.family for c in inst.children(inst.target)],
           "children_mech": [inst.nodes[c].mechanism.kind for c in inst.children(inst.target)],
           "target_noise": inst.nodes[inst.target].noise.family,
           "cpu": cpu, "wall": wall,
           "warn": {t: first[t]["warn"] for t in first}}
    v2, v1, v0 = r2["val"], r1["val"], r0["val"]
    d21, d20, d10 = np.abs(v2 - v1), np.abs(v2 - v0), np.abs(v1 - v0)
    if d21.ndim == 1:
        d21, d20, d10 = d21[:, None], d20[:, None], d10[:, None]
    out.update(max_abs_d_r1=float(d21.max()), rows_d_r1_nonzero=int(np.sum(d21.max(axis=1) > 0)),
               bit_identical_r1=bool(np.array_equal(v2, v1)),
               max_abs_d_r0=float(d20.max()), rows_d_r0_nonzero=int(np.sum(d20.max(axis=1) > 0)),
               max_abs_d_r1_r0=float(d10.max()),
               all_finite_r2=bool(np.all(np.isfinite(v2))))
    if path == "class":
        out.update(argmax_flips_r1=int(np.sum(v2.argmax(1) != v1.argmax(1))),
                   argmax_flips_r0=int(np.sum(v2.argmax(1) != v0.argmax(1))))
    for t in ("r2", "r1", "r0"):
        e = first[t]["err"]
        out[f"err_{t}"] = {"max": float(np.max(e)), "median": float(np.median(e)), "inf": int(np.sum(~np.isfinite(e))),
                           "gt_1e-12": int(np.sum(e > 1e-12)), "gt_tol": int(np.sum(e > 1e-10)),
                           "gt_budget": int(np.sum(e > 1e-8))}
    # ---- code paths, r2
    R = r2["rec"]
    lo, hi, m, fl, dead, nref, ltail = (np.concatenate([x[i] for x in R["n_locate"]]) if i not in (5,) else
                                        int(sum(x[5] for x in R["n_locate"])) for i in range(7))
    sol = {k: np.concatenate([x[k] for x in R["n_solve"]]) for k in ("panels", "err", "log_norm")}
    floor = np.concatenate(R["n_floor"])
    kinks_n = R.get("n_kinks", [])
    kflag = int(sum(int(np.sum(x[3])) for x in kinks_n))
    fine = R["n_fine"]
    p2 = {"locate_flagged": int(fl.sum()), "dead": int(dead.sum()), "refined_rows": nref,
          "fast_path_misses": int(sum(x[1] for x in R.get("n_fast", []))),
          "fast_path_rows": int(sum(x[0] for x in R.get("n_fast", []))),
          "resolve_rows": int(sum(x[0] for x in R.get("n_resolve", []))),
          "resolve_flagged": int(sum(x[1] for x in R.get("n_resolve", []))),
          "extension_rows": int(sum(x[0] for x in R.get("n_ext", []))),
          "extension_certified": int(sum(x[1] for x in R.get("n_ext", []))),
          "scans": len(R["n_scan"]), "scan_rows_total": int(sum(x[0] for x in R["n_scan"])),
          "scan_G_gt_401_rows": int(sum(x[0] for x in R["n_scan"] if x[1] > 401)),
          "kink_flagged": kflag, "kink_bisect_cells": int(sum(R.get("n_kink_cells", []))),
          "zone_rows": int(sum(x[0] for x in R.get("n_zones", []))),
          "zone_edges": int(sum(x[1] for x in R.get("n_zones", []))),
          "zone_flagged": int(sum(x[2] for x in R.get("n_zones", []))),
          "fine_calls": len(fine), "fine_max_extra_width": int(max((x[1] for x in fine), default=0)),
          "fine_pieces_gt1_rows": int(sum(x[0] for x in fine if x[2] > 1)),
          "fine_group_rows_width_gt64": int(sum(x[0] for x in fine if x[1] > 64)),
          "fine_missed": int(sum(x[3] for x in fine)), "fine_lost": int(sum(x[4] for x in fine)),
          "panels_values": sorted(set(int(p) for p in np.unique(sol["panels"]))),
          "floor_max": float(floor.max()), "floor_median": float(np.median(floor)),
          "rows_floor_dominates": int(np.sum(floor >= r2["err"] - 0.0)),
          "max_trunc_rel": float(np.max(np.exp(ltail - sol["log_norm"])))}
    out["paths_r2"] = p2
    # ---- code paths, r1
    Q = r1["rec"]
    lo1, hi1, m1, fl1 = (np.concatenate([x[i] for x in Q["o1_locate"]]) for i in range(4))
    sol1 = {k: np.concatenate([x[k] for x in Q["o1_solve"]]) for k in ("panels", "err", "log_norm")}
    fine1 = Q["o1_fine"]
    p1 = {"locate_flagged": int(fl1.sum()), "refined_rows": int(sum(x[4] for x in Q["o1_locate"])),
          "resolve_rows": int(sum(x[0] for x in Q.get("o1_resolve", []))),
          "extension_rows": int(sum(x[0] for x in Q.get("o1_ext", []))),
          "extension_certified": int(sum(x[1] for x in Q.get("o1_ext", []))),
          "scans": len(Q["o1_scan"]), "scan_rows_total": int(sum(x[0] for x in Q["o1_scan"])),
          "kink_flagged": int(sum(int(np.sum(x[1])) for x in Q.get("o1_kinks", []))),
          "fine_max_extra_width": int(max((x[1] for x in fine1), default=0)),
          "fine_P_gt32_rows": int(sum(x[0] for x in fine1 if x[2] > 32)),
          "fine_missed": int(sum(x[3] for x in fine1)),
          "panels_values": sorted(set(int(p) for p in np.unique(sol1["panels"])))}
    out["paths_r1"] = p1
    # ---- r0
    Z = r0["rec"]
    lo0, hi0, m0 = (np.concatenate([x[i] for x in Z["o0_locate"]]) for i in range(3))
    sol0 = {k: np.concatenate([x[k] for x in Z["o0_solve"]]) for k in ("panels", "err", "log_norm")}
    out["paths_r0"] = {"scans": len(Z["o0_scan"]), "scan_rows_total": int(sum(x[0] for x in Z["o0_scan"])),
                       "panels_values": sorted(set(int(p) for p in np.unique(sol0["panels"])))}
    # ---- differences
    diff = {"scan_sequence_identical_r1": Q["o1_scan"] == R["n_scan"],
            "scan_sequence_identical_r0": Z["o0_scan"] == R["n_scan"],
            "window_rows_differ_r1": int(np.sum((lo != lo1) | (hi != hi1) | (m != m1))),
            "window_rows_differ_r0": int(np.sum((lo != lo0) | (hi != hi0) | (m != m0))),
            "panels_rows_differ_r1": int(np.sum(sol["panels"] != sol1["panels"])),
            "panels_rows_differ_r0": int(np.sum(sol["panels"] != sol0["panels"])),
            "log_norm_max_abs_d_r1": float(np.max(np.abs(sol["log_norm"] - sol1["log_norm"]))),
            "log_norm_max_abs_d_r0": float(np.max(np.abs(sol["log_norm"] - sol0["log_norm"])))}
    path_diff_rows = (lo != lo1) | (hi != hi1) | (m != m1) | (sol["panels"] != sol1["panels"])
    if kinks_n:
        kn = roots_new(kinks_n, n)
        ko1 = roots_old([x[0] for x in Q["o1_kinks"]], n)
        ko0 = roots_old(Z["o0_kinks"], n)
        diff["kinks_total_r2"] = int(sum(x.size for x in kn))
        if ko1 is not None:
            diff["kinks_vs_r1"], cd1 = cmp_roots(kn, ko1)
            path_diff_rows |= cd1
        if ko0 is not None:
            diff["kinks_vs_r0"], _ = cmp_roots(kn, ko0)
    diff["rows_any_path_difference_r1"] = int(np.sum(path_diff_rows))
    out["diff"] = diff
    # ---- timing
    out["cpu_min"] = {t: min(v) for t, v in cpu.items()}
    out["cpu_per_row_us"] = {t: 1e6 * min(v) / n for t, v in cpu.items()}
    out["ratio_r2_r1_min"] = min(cpu["r2"]) / min(cpu["r1"])
    out["ratio_r2_r1_sum"] = sum(cpu["r2"]) / sum(cpu["r1"])
    np.savez_compressed(os.path.join(HERE, "arrays", f"{card_id}_{n}_{path}.npz"),
                        v2=v2, v1=v1, v0=v0, e2=r2["err"], e1=r1["err"], e0=r0["err"], floor=floor,
                        panels2=sol["panels"], panels1=sol1["panels"], lo=lo, hi=hi, m=m, lo1=lo1, hi1=hi1, m1=m1)
    line = json.dumps(out)
    print(line, flush=True)
    with open(os.path.join(HERE, os.environ.get("INV_OUT", "results.jsonl")), "a") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main()
