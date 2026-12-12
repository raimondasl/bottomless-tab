"""Old (HEAD b3782e1) vs hardened oracle on SCM rows of the admitted cards (public test key).

usage: uv run python compare.py [n_rows] [card ...]     appends one JSON line per card to compare.jsonl

Per card: class_probs (the K1 / admission / oracle-G0 Bayes path) and the PIT path (posterior with z_true as the
only breakpoint, as analysis/oracle_g0.py does). Both oracles are instrumented to expose the code path each row took:
window (lo, hi, m), the scan sequence, the extension band and cell-by-cell resolution (new only), kinks, panels and
flags. Arrays are saved to npz for re-checking.
"""
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))  # round1/: oracle_old (b3782e1, from git)

from threadpoolctl import threadpool_limits  # noqa: E402

import bottomless.oracle as N  # noqa: E402
import oracle_old as O  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

REC: dict = {}


def _wrap(cls, name, post):
    orig = getattr(cls, name)

    def f(self, *a, **k):
        out = orig(self, *a, **k)
        post(self, a, k, out)
        return out

    setattr(cls, name, f)


def _push(key, val):
    REC.setdefault(key, []).append(val)


def _instrument():
    # window
    _wrap(O.Oracle, "_locate", lambda s, a, k, out: _push("old_locate", out))
    _wrap(N.Oracle, "_locate", lambda s, a, k, out: _push("new_locate", out))
    _wrap(O.Oracle, "_scan", lambda s, a, k, out: _push("old_scan", (a[0].mu.shape[0], int(a[3]), float(np.sum(a[2])))))
    _wrap(N.Oracle, "_scan", lambda s, a, k, out: _push("new_scan", (a[0].mu.shape[0], int(a[3]), float(np.sum(a[2])))))
    _wrap(N.Oracle, "_extension", lambda s, a, k, out: _push("new_ext", (a[1].size, int(np.sum(out[0])))))
    _wrap(N.Oracle, "_resolve", lambda s, a, k, out: _push("new_resolve", (a[1].size, int(np.sum(out[1])))))
    # kinks and the fine stage
    _wrap(O._LogPost, "kinks", lambda s, a, k, out: _push("old_kinks", out))
    _wrap(N._LogPost, "kinks", lambda s, a, k, out: _push("new_kinks", out))
    _wrap(O.Oracle, "_solve", lambda s, a, k, out: _push("old_solve", {kk: np.copy(v) for kk, v in out.items()}))
    _wrap(N.Oracle, "_solve", lambda s, a, k, out: _push("new_solve", {kk: np.copy(v) for kk, v in out.items()}))


def _roots(arrs, n):
    """Per-row sorted kink lists from the per-chunk outputs (None for no Laplace child)."""
    out = []
    for a in arrs:
        if a is None:
            return None
        for row in a:
            out.append(np.sort(row[~np.isnan(row)]))
    assert len(out) == n
    return out


def run_path(inst, X, breaks):
    """Run old and new posterior with the given breaks; return outputs and the path records."""
    res = {}
    for tag, mod in (("old", O), ("new", N)):
        REC.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            t0 = time.process_time()
            post = mod.Oracle(inst).posterior(X, breaks=breaks)
            dt = time.process_time() - t0
        res[tag] = {"post": post, "rec": dict(REC), "warn": [str(x.message) for x in w], "sec": dt}
    return res


def probs(post, n):
    cdf = np.concatenate([np.zeros((n, 1)), post.cdf, np.ones((n, 1))], axis=1)
    P = np.clip(np.diff(cdf, axis=1), 0.0, None)
    return P / P.sum(axis=1, keepdims=True)


def path_stats(res, n):
    o, w = res["old"]["rec"], res["new"]["rec"]
    lo_o, hi_o, m_o = (np.concatenate([x[i] for x in o["old_locate"]]) for i in range(3))
    lo_n, hi_n, m_n = (np.concatenate([x[i] for x in w["new_locate"]]) for i in range(3))
    log_tail = np.concatenate([x[3]["log_tail"] for x in w["new_locate"]])
    refined_rows = sum(int(np.sum(np.any(~np.isnan(x[3]["refined"]), axis=1))) for x in w["new_locate"]
                       if x[3]["refined"] is not None)
    flagged = int(sum(np.sum(x[3]["flagged"]) for x in w["new_locate"]))
    win_diff = (lo_o != lo_n) | (hi_o != hi_n) | (m_o != m_n)
    ext = w.get("new_ext", [])
    resolve = w.get("new_resolve", [])
    ko, kn = _roots(o.get("old_kinks", [None]), n), None
    if w.get("new_kinks"):
        kn = _roots([x[0] for x in w["new_kinks"]], n)
        k_flag = int(sum(np.sum(x[1]) for x in w["new_kinks"]))
    else:
        k_flag = 0
    kink = {"laplace_children": ko is not None}
    if ko is not None:
        cnt_o, cnt_n = np.array([r.size for r in ko]), np.array([r.size for r in kn])
        same = cnt_o == cnt_n
        dz = max((float(np.max(np.abs(a - b))) for a, b, s in zip(ko, kn, same) if s and a.size), default=0.0)
        kink.update(rows_count_differs=int(np.sum(~same)), max_roots_old=int(cnt_o.max()), max_roots_new=int(cnt_n.max()),
                    total_roots_old=int(cnt_o.sum()), total_roots_new=int(cnt_n.sum()), max_abs_root_diff=dz,
                    new_flagged=k_flag, old_hit_cap16=int(np.sum(cnt_o >= 16)))
    so = {k: np.concatenate([x[k] for x in o["old_solve"]]) for k in ("panels", "err", "log_norm")}
    sn = {k: np.concatenate([x[k] for x in w["new_solve"]]) for k in ("panels", "err", "log_norm")}
    trunc = np.exp(log_tail - sn["log_norm"])
    return {
        "window_rows_differ": int(np.sum(win_diff)),
        "max_abs_dlo": float(np.max(np.abs(lo_o - lo_n))), "max_abs_dhi": float(np.max(np.abs(hi_o - hi_n))),
        "max_abs_dm": float(np.max(np.abs(m_o - m_n))),
        "scan_sequence_identical": o["old_scan"] == w["new_scan"],
        "scan_points_old": int(sum(r * g for r, g, _ in o["old_scan"])),
        "scan_points_new": int(sum(r * g for r, g, _ in w["new_scan"])),
        "extension_rows": int(sum(e[0] for e in ext)), "extension_certified": int(sum(e[1] for e in ext)),
        "resolve_rows": int(sum(r[0] for r in resolve)), "resolve_flagged": int(sum(r[1] for r in resolve)),
        "refined_rows": refined_rows, "locate_flagged": flagged,
        "kinks": kink,
        "panels_rows_differ": int(np.sum(so["panels"] != sn["panels"])),
        "panels_max_old": int(so["panels"].max()), "panels_max_new": int(sn["panels"].max()),
        "rows_panels_gt32_old": int(np.sum(so["panels"] > 32)), "rows_panels_gt32_new": int(np.sum(sn["panels"] > 32)),
        "inf_err_rows_new": int(np.sum(~np.isfinite(sn["err"]))),
        "max_trunc_rel": float(trunc.max()), "rows_trunc_dominates_err": int(np.sum(trunc > np.where(np.isfinite(so["err"]), so["err"], 0))),
        "max_abs_dlog_norm": float(np.max(np.abs(so["log_norm"] - sn["log_norm"]))),
    }, {"lo_o": lo_o, "lo_n": lo_n, "hi_o": hi_o, "hi_n": hi_n, "m_o": m_o, "m_n": m_n, "log_tail": log_tail,
        "panels_o": so["panels"], "panels_n": sn["panels"]}


def main():
    args = sys.argv[1:]
    n = int(args.pop(0)) if args and args[0].isdigit() else 20_000
    files = sorted(glob.glob(os.path.join(REPO, "instances", "*.json")))
    if args:
        files = [f for f in files if os.path.basename(f)[:-5] in args]
    _instrument()
    with threadpool_limits(1):
        for f in files:
            card = json.load(open(f))
            inst = Instance.from_card(card)
            hash_ok = inst.card_hash() == card["meta"]["admission"]["card_hash"]
            s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance", inst.instance_id))
            out = {"instance": inst.instance_id, "family": inst.family, "n_classes": inst.n_classes, "n_rows": n,
                   "card_hash_ok": hash_ok,
                   "children_noise": [inst.nodes[c].noise.family for c in inst.children(inst.target)],
                   "target_noise": inst.nodes[inst.target].noise.family}
            arrays = {}
            for name, breaks in (("class", np.asarray(inst.thresholds)), ("pit", s.Z[:, inst.target][:, None])):
                try:
                    res = run_path(inst, s.X, breaks)
                except Exception as e:  # noqa: BLE001
                    out[name] = {"error": f"{type(e).__name__}: {e}"}
                    continue
                po, pn = res["old"]["post"], res["new"]["post"]
                st, arr = path_stats(res, n)
                d = {"sec_old": round(res["old"]["sec"], 3), "sec_new": round(res["new"]["sec"], 3),
                     "warn_old": res["old"]["warn"], "warn_new": res["new"]["warn"],
                     "max_err_old": float(po.err.max()), "max_err_new": float(pn.err.max()),
                     "rows_err_differ": int(np.sum(po.err != pn.err)),
                     "max_abs_derr": float(np.max(np.abs(po.err - pn.err))), **st}
                if name == "class":
                    Po, Pn = probs(po, n), probs(pn, n)
                    dP = np.abs(Po - Pn)
                    big = Po >= 1e-6  # risk.CLIP_EPS: below it the clipped log-loss does not see P
                    d.update(max_abs_dP=float(dP.max()), rows_dP_nonzero=int(np.sum(dP.max(axis=1) > 0)),
                             max_rel_dP_above_clip=float(np.max(dP[big] / Po[big])),
                             argmax_flips=int(np.sum(Po.argmax(1) != Pn.argmax(1))),
                             min_P=float(Po.min()))
                    # the same quantities as the old class_probs public API (sanity: identical to probs())
                    arrays.update(P_old=Po, P_new=Pn)
                else:
                    dc = np.abs(po.cdf - pn.cdf)
                    d.update(max_abs_dcdf=float(dc.max()), rows_dcdf_nonzero=int(np.sum(dc.max(axis=1) > 0)))
                    arrays.update(u_old=po.cdf[:, 0], u_new=pn.cdf[:, 0])
                arrays.update({f"{name}_{k}": v for k, v in arr.items()},
                              **{f"{name}_err_old": po.err, f"{name}_err_new": pn.err})
                out[name] = d
            np.savez_compressed(os.path.join(HERE, f"arrays_{inst.instance_id}.npz"), **arrays)
            line = json.dumps(out)
            print(line, flush=True)
            with open(os.path.join(HERE, "compare.jsonl"), "a") as fh:
                fh.write(line + "\n")


if __name__ == "__main__":
    main()
