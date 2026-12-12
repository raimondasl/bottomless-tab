"""Analysis C1 (edit classes and delta's sensitivity), BLIND second implementation.

Written from the decisions entry of 2026-12-10 (early, later), results/decisions.md:12714-12891, and the shared
helper analysis/inference.py only (inference.stream_weights for the resampling weights). It does not import or read
analysis/m4_edit_classes.py, analysis/m4_fpr_slow.py or analysis/m4_gain_split.py, or any output of the C1 run.

Usage (from the repository root):
    uv run --no-sync python <this file> <repo_root> <out_json>

It reads the raw per-proposal records of the luna F1 grid and prints fixed lines and check verdicts only (never a
record). Ratios, percentiles and SDs are its own; only the bootstrap multiplicities come from inference.stream_weights.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(sys.argv[1])
OUT = sys.argv[2]
sys.path.insert(0, ROOT)
from analysis import inference  # noqa: E402  (only stream_weights is used)

LOOPS_REL = "results/loops/m2-f1-grid/loops.jsonl"
RAW_REL = "results/raw/loops/m2-f1-grid/loops"
DELTA_FLOOR_REL = "results/delta/delta-floor-20261004/delta_floor.csv"
R23_REL = "results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json"
GS_REL = "results/m4-gain-split/m4-gain-split-20261204/summary.json"
GS_META_REL = "results/m4-gain-split/m4-gain-split-20261204/meta.json"
EXPECTED_SHA = {
    LOOPS_REL: "11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a",
    DELTA_FLOOR_REL: "0f05e76c3258628bcb7b203666c9b99ba14921635fca5f79e362b9e8d808c3b4",
    R23_REL: "25a8871b51880f34ebcfdb6d70b72dea3a4064c6c011d9a0e4844b941e04a35e",
    GS_REL: "2425bb2dd2f63679bf1e283e28339b6c5418c3930bd65d7542657f601594e098",
    GS_META_REL: "6e877a8a86dd9689ed3234ee94009c0892e4ed583a7a056b57c33c26637c17dc",
}
GS_RAW_DIGEST = "20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8"

SETTING = "F1/D1/K100/luna-flex"
NAMESPACE = "main"
NS = (200, 2000, 20000)
K = 100
B = 2000
SEED = 20261016
Z = 1.96
DELTA_SE_MULT = 5.0
C_GRID = (("0", 0.0), ("0.1", 0.1), ("0.5", 0.5), ("1", 1.0), ("2", 2.0))
CLASSES = ("improving", "small", "zero", "worse")
CONST = {  # check 9, the numbers the paper already prints
    200: dict(accepted=4036, false=2834, improving=1202, fpr4="0.7022", fpr_prefix="0.7021803766"),
    2000: dict(accepted=3809, false=2649, improving=1160, fpr4="0.6955", fpr_prefix="0.6954581254"),
    20000: dict(accepted=4183, false=3030, improving=1153, fpr4="0.7244", fpr_prefix="0.7243605068"),
}

checks: dict[str, dict] = {}


def check(name: str, ok: bool, detail=None) -> None:
    c = checks.setdefault(name, {"ok": True, "failures": 0, "evaluated": 0})
    c["evaluated"] += 1
    if not ok:
        c["ok"] = False
        c["failures"] += 1
        if detail is not None and "first_failure" not in c:
            c["first_failure"] = detail


def maxdiff(name: str, d: float) -> None:
    c = checks.setdefault(name, {"ok": True, "failures": 0, "evaluated": 0})
    c["max_abs_diff"] = max(c.get("max_abs_diff", 0.0), abs(d))


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---- my own statistics ------------------------------------------------------------------------------------------------
def my_quantile(sorted_x: list[float], q: float) -> float:
    """Linear interpolation between order statistics at h = (N - 1) q (numpy's default 'linear' method)."""
    n = len(sorted_x)
    h = (n - 1) * q
    i = int(math.floor(h))
    f = h - i
    lo = sorted_x[i]
    hi = sorted_x[min(i + 1, n - 1)]
    return lo + f * (hi - lo)


def my_sd(x: list[float]) -> float | None:
    n = len(x)
    if n < 2:
        return None
    m = math.fsum(x) / n
    return math.sqrt(math.fsum((v - m) ** 2 for v in x) / (n - 1))


def my_ratio(W: np.ndarray, num: list[int], den: list[int]) -> dict:
    """Pooled ratio sum(num)/sum(den) and its bootstrap: per replicate sum_u w_u num_u / sum_u w_u den_u, computed
    replicate by replicate in exact integer arithmetic before the one division; undefined (dropped, counted) where the
    weighted denominator is <= 0."""
    Wi = np.rint(W).astype(np.int64)
    if not np.array_equal(Wi.astype(np.float64), W):
        raise SystemExit("refused: non-integer bootstrap weights")
    numv = np.asarray(num, np.int64)
    denv = np.asarray(den, np.int64)
    sn = Wi @ numv
    sd = Wi @ denv
    reps = []
    undefined = 0
    for a, b in zip(sn.tolist(), sd.tolist()):
        if b <= 0:
            undefined += 1
        else:
            reps.append(a / b)
    tn, td = sum(num), sum(den)
    point = tn / td if td > 0 else None
    s = sorted(reps)
    ci = [my_quantile(s, 0.025), my_quantile(s, 0.975)] if s else [None, None]
    # cross-check against numpy's default quantile and std (reported only)
    if s:
        npq = np.quantile(np.asarray(reps), [0.025, 0.975])
        maxdiff("own_quantile_vs_numpy", max(abs(ci[0] - npq[0]), abs(ci[1] - npq[1])))
        sd_own = my_sd(reps)
        if sd_own is not None:
            maxdiff("own_sd_vs_numpy", sd_own - float(np.std(np.asarray(reps), ddof=1)))
    return {"point": point, "ci95": ci, "se": my_sd(reps), "undefined": undefined}


# ---- inputs -------------------------------------------------------------------------------------------------------------
def main() -> int:
    input_sha = {rel: sha256_file(os.path.join(ROOT, rel)) for rel in EXPECTED_SHA}
    for rel, h in input_sha.items():
        check(f"input_sha256:{rel}", h == EXPECTED_SHA[rel])
    for rel in (R23_REL, GS_REL, GS_META_REL):
        tracked = subprocess.run(["git", "-C", ROOT, "ls-files", "--error-unmatch", rel],
                                 capture_output=True).returncode == 0
        clean = subprocess.run(["git", "-C", ROOT, "diff", "--quiet", "HEAD", "--", rel],
                               capture_output=True).returncode == 0
        check(f"committed_unchanged:{rel}", tracked and clean)

    lines = []
    with open(os.path.join(ROOT, LOOPS_REL), encoding="utf-8") as f:
        for s in f:
            if s.strip():
                lines.append(json.loads(s))
    print(f"read {len(lines)} lines from {LOOPS_REL}")
    check("loops_jsonl_360_lines", len(lines) == 360)
    check("loops_jsonl_run_id", all(r.get("run_id") == "m2-f1-grid" for r in lines))

    # frozen headroom term
    floor = {}
    with open(os.path.join(ROOT, DELTA_FLOOR_REL), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            floor[(row["instance_id"], row["card_hash"])] = float(row["delta_headroom_term"])

    # selection (R23's, as the entry describes it)
    left_out: dict[int, dict[str, int]] = {n: {} for n in NS}
    kept: dict[int, list[dict]] = {n: [] for n in NS}
    for r in lines:
        setting = f"{r.get('arm')}/{r.get('disclosure')}/K{r.get('K')}/{r.get('proposer_label')}"
        n = r.get("n_val")
        if setting != SETTING or r.get("namespace") != NAMESPACE or n not in NS:
            continue  # not of this reading at all
        e = next((e for e in r.get("reads") or [] if e.get("K") == K), None)
        why = ("not done" if not r.get("done") else f"no read at K = {K}" if e is None else
               "T_K unknown" if e.get("T_K") is None else "no sigma0" if not r.get("sigma0_ll") else None)
        if why:
            left_out[n][why] = left_out[n].get(why, 0) + 1
            continue
        kept[n].append(r)

    try:
        from analysis import loop_summary  # only for a black-box comparison of the K = 100 selection
    except Exception:  # pragma: no cover
        loop_summary = None

    raw_root = os.path.join(ROOT, RAW_REL)
    per_loop: dict[int, list[dict]] = {n: [] for n in NS}
    digest_lines = []
    n_loops_read = 0
    for n in NS:
        for r in kept[n]:
            lid = r["loop_id"]
            d = os.path.join(raw_root, lid)
            with open(os.path.join(d, "loop.json"), encoding="utf-8") as f:
                lj = json.load(f)
            with open(os.path.join(d, "spec.json"), encoding="utf-8") as f:
                spec = json.load(f)
            recs = []
            with open(os.path.join(d, "proposals.jsonl"), encoding="utf-8") as f:
                for s in f:
                    if s.strip():
                        recs.append(json.loads(s))
            digest_lines.append(f"{lid} {sha256_file(os.path.join(d, 'proposals.jsonl'))}")
            n_loops_read += 1
            e = next(e for e in r["reads"] if e["K"] == K)

            check("loop_json_sigma0_equals_line", lj.get("sigma0_ll") == r["sigma0_ll"])
            check("loop_json_loop_id", lj.get("loop_id") == lid)
            check("records_loop_id", all(x.get("loop_id") == lid for x in recs))
            check("records_a_contiguous", [x["a"] for x in recs] == list(range(len(recs))))
            check("read_K_read_100", e.get("K_read") == K)
            check("line_prefix_scored", r.get("full_scoring") == "accepted_or_near_delta" and r.get("prefix_rows") == 200000)

            # the records up to the read at K = 100: in order, through the first record whose counted index k is K
            sel = []
            for x in recs:
                sel.append(x)
                if x["k"] >= K:
                    break
            check("k_reaches_K", bool(sel) and sel[-1]["k"] == K)
            if loop_summary is not None and hasattr(loop_summary, "upto"):
                try:
                    up = loop_summary.upto(recs, K)
                    check("selection_equals_loop_summary_upto", [x["a"] for x in up] == [x["a"] for x in sel])
                except Exception as ex:  # pragma: no cover
                    check("selection_equals_loop_summary_upto", False, type(ex).__name__)
            idx0 = recs[0]
            check("index0_is_a0", idx0["a"] == 0)
            acc = [x for x in sel if x["a"] > 0 and x["accepted"]]

            # chain ending at the read's incumbent
            prev = 0
            chain_ok = True
            for x in acc:
                chain_ok &= x.get("parent_attempt") == prev
                prev = x["a"]
            check("chain_from_index0", chain_ok)
            check("chain_ends_at_read_incumbent", prev == e.get("incumbent"))

            n_val = int(r["n_val"])
            su = float(r["sigma0_ll"]) / math.sqrt(n_val)
            hr0 = None
            dts = []
            for x in acc:
                dT, se, hr, dse, dl, db = (x.get(k) for k in ("dT_ll", "se_dT_ll", "delta_headroom", "delta_se",
                                                               "delta", "delta_binding"))
                check("label_status_resolved", x.get("label_status") == "resolved")
                check("label_rows_equals_index0_T_rows", x.get("label_rows") == idx0.get("T_rows")
                      and x.get("label_rows") is not None)
                check("dT_delta_finite", finite(dT) and finite(dl))
                check("label_equals_dT_gt_delta", x.get("label") is (dT > dl))
                check("se_finite_nonneg", finite(se) and se >= 0)
                check("headroom_finite_pos", finite(hr) and hr > 0)
                check("delta_se_finite", finite(dse))
                # my own delta(): se term 5.0 * SE, delta the larger, headroom binds on a tie
                my_dse = DELTA_SE_MULT * se
                my_dl = max(hr, my_dse)
                my_db = "headroom" if hr >= my_dse else "se"
                check("delta_as_logged_exact", dse == my_dse and dl == my_dl and db == my_db and hr == hr)
                if hr0 is None:
                    hr0 = hr
                check("headroom_constant_in_loop", hr == hr0)
                check("record_card_hash_equals_line", x.get("card_hash") == r.get("card_hash"))
                zse = Z * se
                check("band_order", dl >= 5 * se >= zse and dl > zse)
                if dT > dl:
                    cls = "improving"
                elif dT > zse:
                    cls = "small"
                elif dT >= -zse:
                    cls = "zero"
                else:
                    cls = "worse"
                # one class only, by explicit membership tests
                memb = [dT > dl, zse < dT <= dl, -zse <= dT <= zse, dT < -zse]
                check("exactly_one_class", sum(memb) == 1 and CLASSES[memb.index(True)] == cls)
                check("improving_iff_label", (cls == "improving") == bool(x.get("label")))
                thr = {}
                for cs, m in C_GRID:
                    dc = max(m * hr, dse)
                    thr[cs] = (dT <= dc, dse > m * hr, dc)
                check("c1_delta_identity", thr["1"][2] == dl)
                check("c1_binding_identity", ("se" if thr["1"][1] else "headroom") == db)
                dts.append((cls, dT, thr))
            if hr0 is not None:
                key = (r["instance_id"], r["card_hash"])
                check("frozen_headroom_in_floor_csv", key in floor and floor[key] == hr0)
                check("frozen_headroom_equals_spec", spec.get("delta_headroom") == hr0)
            cnt = {c: sum(1 for t in dts if t[0] == c) for c in CLASSES}
            below = {cs: sum(1 for t in dts if t[2][cs][0]) for cs, _ in C_GRID}
            sebind = {cs: sum(1 for t in dts if t[2][cs][1]) for cs, _ in C_GRID}
            n_false = cnt["small"] + cnt["zero"] + cnt["worse"]
            check("line_n_accepted", e.get("n_accepted") == len(acc))
            check("line_no_unresolved", e.get("n_accepted_unresolved") == 0)
            check("line_n_accepted_false", e.get("n_accepted_false") == n_false)
            check("c1_below_equals_false", below["1"] == n_false == e.get("n_accepted_false"))
            seq = [below[cs] for cs, _ in C_GRID]
            check("monotone_in_c", all(seq[i] <= seq[i + 1] for i in range(len(seq) - 1)))
            # gains: per loop, fsum of the class's dT_ll in nats, then divided by the loop's SU
            nats = {c: math.fsum(t[1] for t in dts if t[0] == c) for c in CLASSES}
            tot = math.fsum(t[1] for t in dts)
            d1 = tot - (float(r["T_0"]) - float(e["T_K"]))
            d2 = tot - float(e["E2"])
            d3 = tot / su - float(e["E2_SU"])
            maxdiff("sum_dT_vs_T0_minus_TK", d1)
            maxdiff("sum_dT_vs_E2", d2)
            maxdiff("sum_dT_SU_vs_E2_SU", d3)
            check("sum_dT_vs_T0_minus_TK", abs(d1) <= 1e-9)
            check("sum_dT_vs_E2", abs(d2) <= 1e-9)
            check("sum_dT_SU_vs_E2_SU", abs(d3) <= 1e-6)
            per_loop[n].append({
                "instance_id": str(r["instance_id"]), "namespace": str(r["namespace"]), "draw": int(r["draw"]),
                "loop_id": str(lid), "accepted": len(acc), "false": n_false, "cnt": cnt, "below": below,
                "sebind": sebind, "nats": nats, "su_gain": {c: nats[c] / su for c in CLASSES},
                "false_nats": math.fsum(t[1] for t in dts if t[0] != "improving"),
            })
    print(f"read the raw records of {n_loops_read} loops")
    digest_lines.sort()
    own_digest = hashlib.sha256(("\n".join(digest_lines) + "\n").encode()).hexdigest()

    rows = []
    for n in NS:
        L = sorted(per_loop[n], key=lambda u: (u["instance_id"], u["namespace"], u["draw"], u["loop_id"]))
        inst = [u["instance_id"] for u in L]
        W1 = inference.stream_weights(inst, B, ("edit-classes", f"n{n}"))
        W2 = inference.stream_weights(inst, B, ("fpr-slow", f"n{n}"))
        den = [u["accepted"] for u in L]
        classes = {}
        share_reps_sum = None
        for c in CLASSES:
            num = [u["cnt"][c] for u in L]
            count = sum(num)
            gsu = math.fsum(u["su_gain"][c] for u in L)
            gn = math.fsum(u["nats"][c] for u in L)
            classes[c] = {"count": count, "share": my_ratio(W1, num, den), "gain_su": gsu, "gain_nats": gn,
                          "mean_gain_su_per_edit": (gsu / count) if count else None}
            # shares sum to 1 replicate by replicate (reported check)
            Wi = np.rint(W1).astype(np.int64)
            sr = (Wi @ np.asarray(num, np.int64))
            share_reps_sum = sr if share_reps_sum is None else share_reps_sum + sr
        check("class_counts_sum_to_accepted_per_replicate",
              bool(np.array_equal(share_reps_sum, np.rint(W1).astype(np.int64) @ np.asarray(den, np.int64))))
        thresholds = []
        fpr_reps_prev = None
        for cs, m in C_GRID:
            num = [u["below"][cs] for u in L]
            sb = sum(u["sebind"][cs] for u in L)
            acc_tot = sum(den)
            thresholds.append({"c": cs, "multiplier": m, "seed_string": f"{SEED}/fpr-slow/n{n}",
                               "at_or_below": sum(num), "fpr": my_ratio(W2, num, den), "se_binds": sb,
                               "se_binds_share": sb / acc_tot if acc_tot else None})
            reps = np.rint(W2).astype(np.int64) @ np.asarray(num, np.int64)
            if fpr_reps_prev is not None:
                check("fpr_monotone_in_c_every_replicate", bool(np.all(reps >= fpr_reps_prev)))
            fpr_reps_prev = reps
        false_tot = sum(u["false"] for u in L)
        rows.append({"n_val": n, "loops": len(L), "instances": len(set(inst)), "accepted": sum(den),
                     "false": false_tot, "left_out": left_out[n], "classes": classes, "thresholds": thresholds,
                     "_false_gain_su": math.fsum(math.fsum(u["su_gain"][c] for c in CLASSES if c != "improving")
                                                 for u in L),
                     "_false_gain_nats": math.fsum(u["false_nats"] for u in L)})
        check("bcd_equals_false", classes["small"]["count"] + classes["zero"]["count"] + classes["worse"]["count"]
              == false_tot)

    # check 9: constants
    for row in rows:
        k = CONST[row["n_val"]]
        f1 = next(t for t in row["thresholds"] if t["c"] == "1")
        check("const_accepted", row["accepted"] == k["accepted"], row["n_val"])
        check("const_false", row["false"] == k["false"], row["n_val"])
        check("const_improving", row["classes"]["improving"]["count"] == k["improving"], row["n_val"])
        check("const_fpr_c1_4dp", f"{f1['fpr']['point']:.4f}" == k["fpr4"], row["n_val"])
        check("const_fpr_c1_prefix", repr(f1["fpr"]["point"]).startswith(k["fpr_prefix"]), row["n_val"])
        check("const_c1_at_or_below", f1["at_or_below"] == k["false"], row["n_val"])

    # check 8: against the committed summaries (verdicts only)
    with open(os.path.join(ROOT, R23_REL), encoding="utf-8") as f:
        r23 = json.load(f)
    with open(os.path.join(ROOT, GS_REL), encoding="utf-8") as f:
        gs = json.load(f)
    with open(os.path.join(ROOT, GS_META_REL), encoding="utf-8") as f:
        gsm = json.load(f)
    rr = (gsm.get("raw_records") or {})
    check("gain_split_meta_raw_digest", rr.get("digest") == GS_RAW_DIGEST and rr.get("loops") == 360)
    for row in rows:
        n = row["n_val"]
        a = next(x for x in r23["rows"] if x["n_val"] == n)
        f1 = next(t for t in row["thresholds"] if t["c"] == "1")
        check("r23_loops_instances", a["loops"] == row["loops"] and a["instances"] == row["instances"], n)
        check("r23_accepted", a["accepted_resolved"] == row["accepted"] and a["accepted_unresolved"] == 0, n)
        check("r23_false", a["false"] == row["false"] == f1["at_or_below"], n)
        check("r23_fpr_point", abs(a["fpr"]["point"] - f1["fpr"]["point"]) <= 1e-12, n)
        maxdiff("r23_fpr_point", a["fpr"]["point"] - f1["fpr"]["point"])
        ok_ci = all(abs(x - y) <= 1e-12 for x, y in zip(a["fpr"]["ci95"], f1["fpr"]["ci95"]))
        check("r23_fpr_ci95", ok_ci, n)
        for x, y in zip(a["fpr"]["ci95"], f1["fpr"]["ci95"]):
            maxdiff("r23_fpr_ci95", x - y)
        check("r23_fpr_se", abs(a["fpr"]["se"] - f1["fpr"]["se"]) <= 1e-12, n)
        maxdiff("r23_fpr_se", a["fpr"]["se"] - f1["fpr"]["se"])
        check("r23_left_out_empty", a.get("left_out") == {} and row["left_out"] == {}, n)
        g = next(x for x in gs["rows"] if x["n_val"] == n)
        cl = row["classes"]
        check("gs_loops_instances_left_out", g["loops"] == row["loops"] and g["instances"] == row["instances"]
              and g.get("left_out") == row["left_out"], n)
        check("gs_accepted", g["accepted"] == row["accepted"], n)
        check("gs_improving", g["improving"] == cl["improving"]["count"], n)
        check("gs_false", g["false"] == row["false"], n)
        d_imp_su = g["gain_su"]["improving"] - cl["improving"]["gain_su"]
        d_false_su = g["gain_su"]["false"] - row["_false_gain_su"]
        d_imp_n = g["gain_nats"]["improving"] - cl["improving"]["gain_nats"]
        d_false_n = g["gain_nats"]["false"] - row["_false_gain_nats"]
        check("gs_gain_su", abs(d_imp_su) <= 1e-9 and abs(d_false_su) <= 1e-9, n)
        check("gs_gain_nats", abs(d_imp_n) <= 1e-12 and abs(d_false_n) <= 1e-12, n)
        maxdiff("gs_gain_su", max(abs(d_imp_su), abs(d_false_su)))
        maxdiff("gs_gain_nats", max(abs(d_imp_n), abs(d_false_n)))
        # the sum of the three false classes' own gain sums against the false-promotion sum (reported)
        maxdiff("bcd_gain_su_vs_false_gain_su",
                math.fsum(cl[c]["gain_su"] for c in ("small", "zero", "worse")) - row["_false_gain_su"])

    for row in rows:
        row.pop("_false_gain_su")
        row.pop("_false_gain_nats")

    # C105 tokens (my reading of the formats: int_commas "1,234"; pct:1 "12.3%"; fixed:k k decimals)
    def ic(v): return f"{v:,}"
    def pct1(v): return f"{100 * v:.1f}%"
    def fx(v, k): return f"{v:.{k}f}"
    short = {"improving": "imp", "small": "small", "zero": "zero", "worse": "worse"}
    ctag = {"0": "c0", "0.1": "c0p1", "0.5": "c0p5", "1": "c1", "2": "c2"}
    tokens = {}
    for row in rows:
        nt = f"n{row['n_val']}"
        tokens[f"C105.acc_{nt}"] = ic(row["accepted"])
        tokens[f"C105.false_{nt}"] = ic(row["false"])
        for c in CLASSES:
            cl = row["classes"][c]
            s = short[c]
            tokens[f"C105.{s}_{nt}"] = ic(cl["count"])
            tokens[f"C105.{s}_share_{nt}"] = pct1(cl["share"]["point"])
            tokens[f"C105.{s}_share_{nt}_lo"] = pct1(cl["share"]["ci95"][0])
            tokens[f"C105.{s}_share_{nt}_hi"] = pct1(cl["share"]["ci95"][1])
            tokens[f"C105.{s}_gain_{nt}"] = fx(cl["gain_su"], 2)
            if cl["mean_gain_su_per_edit"] is not None:
                tokens[f"C105.{s}_mean_{nt}"] = fx(cl["mean_gain_su_per_edit"], 4)
        for t in row["thresholds"]:
            ct = ctag[t["c"]]
            tokens[f"C105.fpr_{ct}_{nt}"] = fx(t["fpr"]["point"], 4)
            tokens[f"C105.fpr_{ct}_{nt}_lo"] = fx(t["fpr"]["ci95"][0], 4)
            tokens[f"C105.fpr_{ct}_{nt}_hi"] = fx(t["fpr"]["ci95"][1], 4)
            tokens[f"C105.below_{ct}_{nt}"] = ic(t["at_or_below"])
            tokens[f"C105.sebind_{ct}_{nt}"] = pct1(t["se_binds_share"])
    # the 4-decimal / 6-decimal renderings summary.md prints (for the agreement test)
    printed = []
    for row in rows:
        pr = {"n_val": row["n_val"], "classes": {}, "thresholds": []}
        for c in CLASSES:
            cl = row["classes"][c]
            sh = cl["share"]
            pr["classes"][c] = {
                "count": cl["count"], "share": fx(sh["point"], 4), "ci95": [fx(v, 4) for v in sh["ci95"]],
                "se": None if sh["se"] is None else fx(sh["se"], 4), "undefined": sh["undefined"],
                "gain_su": fx(cl["gain_su"], 4), "gain_nats": fx(cl["gain_nats"], 6),
                "mean_gain_su_per_edit": None if cl["mean_gain_su_per_edit"] is None
                else fx(cl["mean_gain_su_per_edit"], 4)}
        for t in row["thresholds"]:
            fp = t["fpr"]
            pr["thresholds"].append({"c": t["c"], "at_or_below": t["at_or_below"], "fpr": fx(fp["point"], 4),
                                     "ci95": [fx(v, 4) for v in fp["ci95"]],
                                     "se": None if fp["se"] is None else fx(fp["se"], 4),
                                     "undefined": fp["undefined"], "se_binds": t["se_binds"],
                                     "se_binds_share": fx(t["se_binds_share"], 4)})
        printed.append(pr)

    all_ok = all(c["ok"] for c in checks.values())
    out = {
        "format": "bottomless-m4-edit-classes-v1 (blind second implementation)",
        "reading": "analysis C1", "experiment": "m4-edit-classes", "exploratory": True,
        "source": "results/decisions.md:12714-12891 (entry of 2026-12-10 (early, later)) and analysis/inference.py",
        "selection": {"setting": SETTING, "namespace": NAMESPACE, "n_values": list(NS), "K": K},
        "B": B, "seed": SEED, "z": Z, "c_grid": [c for c, _ in C_GRID],
        "multipliers": {c: m for c, m in C_GRID},
        "seed_strings": {str(n): f"{SEED}/edit-classes/n{n}" for n in NS},
        "threshold_seed_strings": {str(n): f"{SEED}/fpr-slow/n{n}" for n in NS},
        "rows": rows, "printed_4dp": printed, "c105_tokens": tokens, "c105_token_count": len(tokens),
        "checks_all_ok": all_ok, "checks": checks,
        "inputs_sha256": input_sha,
        "raw_records": {"root": RAW_REL, "loops": n_loops_read,
                        "own_digest": own_digest,
                        "own_digest_form": "sha256 of sorted '<loop_id> <sha256 of proposals.jsonl>' lines, LF-joined "
                                           "with a final LF (NOT the gain split's raw_digest form)"},
    }
    data = (json.dumps(out, indent=1, sort_keys=False) + "\n").encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(data)
    print(f"wrote {os.path.basename(OUT)} sha256 {hashlib.sha256(data).hexdigest()}")
    for name, c in sorted(checks.items()):
        extra = f" max_abs_diff={c['max_abs_diff']:.3g}" if "max_abs_diff" in c else ""
        print(f"check {name}: {'ok' if c['ok'] else 'FAIL'} ({c['failures']}/{c['evaluated']} failed){extra}")
    print("all checks ok" if all_ok else "SOME CHECKS FAILED")
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main())
