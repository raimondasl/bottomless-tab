"""An independent, plain-loop implementation of definition 8's logged replay, written from PLAN §10 and design §5.9
to check ``analysis/loop_replay.py`` (design §11). It never imports that module or ``harness.rules``: it reads a loop
folder's files itself (spec.json, loop.json, proposals.jsonl, attempts' arrays.npz) and implements the acceptance
rules, the nested K read and the T row sets from their definitions:

- greedy (F1 on V, F0 on the CV score): accept iff parent − child > 0, on the full-precision means or, at "display"
  precision, on both rounded to the feedback digits (round half to even, as Python's float formatting does);
- the F3 ladder: d = parent rows − child rows, eta = mult × sd(d, ddof 1) / sqrt(rows), accept iff dV > 0 and
  dV ≥ eta;
- the read at K: the incumbent after the last record whose counting index is ≤ K; above the last k only a truncated
  loop is read (carry_forward: its final incumbent; read_at_t_max: the same; exclude: no read);
- T on the common rows (all private rows for full-scored loops, else max(prefix_rows, R n)) from the stored float32
  per-row losses, as sums; the leave-set-out T of shadow s removes set s's rows from the sum; "mixed" T is the full-set
  T where it is known (index 0, full-row records, accepted ones through dT_full), otherwise the record's T_ll;
- the candidate sets: the valid proposals, plus the failed ones that kept their scores by kind: impure (a failed
  purity check), completion (a failed completion), or both;
- the predict headroom rule (the spec's ``accept_predict_headroom``; absent: no rule): a candidate the loop marked
  ``accept_blocked``, or whose larger logged share of a predict time limit (``predict_headroom_used``, or
  ``stage_b_headroom_used`` where a stage-B prediction finished) is above the rule's share, is never accepted in any
  replay; the rule picks among the other candidates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def load(loop_dir: Path) -> tuple[dict, dict, list[dict]]:
    d = Path(loop_dir)
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
    info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
    text = (d / "proposals.jsonl").read_text(encoding="utf-8")
    recs = [json.loads(line) for line in text.split("\n")[:-1]]
    recs.sort(key=lambda r: r["a"])
    return spec, info, recs


def rounded(x: float, digits: int) -> float:
    return float(f"{x:.{digits - 1}e}")


def accepts(spec: dict, child: dict, parent: dict) -> bool:
    arm = spec["arm"]
    if arm in ("F1", "F0"):
        key = "mean" if arm == "F1" else "cv"
        c, p = child[key], parent[key]
        if spec["accept_precision"] == "display":
            c, p = rounded(c, spec["feedback_digits"]), rounded(p, spec["feedback_digits"])
        return p - c > 0
    if arm == "F3":
        pr = [float(x) for x in parent["rows"]]
        cr = [float(x) for x in child["rows"]]
        diffs = [p - c for p, c in zip(pr, cr)]
        k = len(diffs)
        mean_d = math.fsum(diffs) / k
        sd = math.sqrt(math.fsum((x - mean_d) ** 2 for x in diffs) / (k - 1))
        eta = spec["f3_eta_mult"] * sd / math.sqrt(k)
        dv = math.fsum(pr) / k - math.fsum(cr) / k
        return dv > 0 and dv >= eta
    raise ValueError(arm)


def incumbent_at(recs: list[dict], K: int, rule: str, exit_reason: str) -> tuple[int | None, bool] | None:
    """(incumbent attempt or None, read above the last k) at K; None when the loop has no read there."""
    last_k = recs[-1]["k"]
    if K <= last_k:
        inc = 0
        for r in recs:
            if r["k"] <= K:
                inc = r["incumbent_after"]
        return inc, False
    if exit_reason != "truncated":
        return None
    return (None if rule == "exclude" else recs[-1]["incumbent_after"]), True


def replay(loop_dir: Path) -> dict:
    """{candidate set: {K: values}} for a done loop folder; values in metric units."""
    spec, info, recs = load(loop_dir)
    d = Path(loop_dir)
    n, R = spec["n_val"], spec["shadow_R"]
    M_full = recs[0]["T_rows"]
    M = M_full if spec["full_scoring"] == "all" else max(spec["prefix_rows"], R * n)
    needs_rows = spec["arm"] == "F3"
    share = spec.get("accept_predict_headroom")

    def may_accept(r: dict) -> bool:
        if share is None:
            return True
        known = [u for u in (r.get("predict_headroom_used"), r.get("stage_b_headroom_used")) if u is not None]
        return r.get("accept_blocked") is None and (not known or max(known) <= share)

    # the full-set T where it is known, in attempt order (an accepted proposal's parent comes before it)
    full: dict[int, float] = {}
    for r in recs:
        if r["V_ll"] is None:
            continue
        if r["T_rows"] == M_full:
            full[r["a"]] = r["T_ll"]
        elif r["accepted"] and r["dT_full"] is not None and r["parent_attempt"] in full:
            full[r["a"]] = full[r["parent_attempt"]] - r["dT_full"]

    cand: dict[int, dict] = {}
    for r in recs:
        if r["status"] == "valid":
            what = "valid"
        elif r["failure_kind"] == "impure":
            what = "impure"
        elif r["failed_at"] == "completion":
            what = "completion"
        else:
            continue
        if r["V_ll"] is None or not r["arrays_path"]:
            continue
        with np.load(d / r["arrays_path"]) as z:
            t = [float(x) for x in z["t_ll"][:M]]
            rows = {k: z[k].astype(np.float64) for k in ("v_ll", "v2_ll", "sh_ll")} if needs_rows else None
        total = math.fsum(t)
        c = {"a": r["a"], "what": what, "V": r["V_ll"], "V2": r["V2_ll"], "cv": r["cv_ll"],
             "T": total / M, "T_mixed": full.get(r["a"], r["T_ll"]), "S": [], "T_loo": [], "ok": may_accept(r)}
        for s in range(R):
            c["S"].append(float(r["shadow_ll"][s]))
            c["T_loo"].append((total - math.fsum(t[s * n:(s + 1) * n])) / (M - n))
        c["rows"] = rows
        cand[r["a"]] = c

    def on_set(c: dict, which: str, s: int = 0) -> dict:
        if which == "V":
            return {"mean": c["V"], "cv": c["cv"], "rows": c["rows"]["v_ll"] if c["rows"] else None}
        if which == "V2":
            return {"mean": c["V2"], "cv": c["cv"], "rows": c["rows"]["v2_ll"] if c["rows"] else None}
        return {"mean": c["S"][s], "cv": c["cv"], "rows": c["rows"]["sh_ll"][s] if c["rows"] else None}

    def run_rule(cs: list[dict], which: str, s: int = 0) -> tuple[dict, int]:
        inc, k = cand[0], 0
        for c in cs:
            if c["ok"] and accepts(spec, on_set(c, which, s), on_set(inc, which, s)):
                inc, k = c, k + 1
        return inc, k

    reads = sorted({k for k in (10, 30, 100, 300) if k <= spec["K"]} | {spec["K"]})
    sets = {"valid": ["valid"], "valid+impure": ["valid", "impure"], "valid+completion": ["valid", "completion"],
            "all_scored": ["valid", "impure", "completion"]}
    out: dict[str, dict[int, dict]] = {name: {} for name in sets}
    c0 = cand[0]
    for cset, by_K in out.items():
        for K in reads:
            got = incumbent_at(recs, K, spec["truncated_K_rule"], info["exit_reason"])
            if got is None or got[0] is None:
                continue
            inc_a, _ = got
            made = [r["a"] for r in recs if r["a"] > 0 and (got[1] or r["k"] <= K)]
            cs = [cand[a] for a in made if a in cand and cand[a]["what"] in sets[cset]]
            cK = cand[inc_a]
            e = {"O_K_common": (c0["V"] - c0["T"]) - (cK["V"] - cK["T"]),
                 "Op_K": (c0["V2"] - c0["T"]) - (cK["V2"] - cK["T"]),
                 "O_K": (c0["V"] - cK["V"]) - (full[0] - full[inc_a]) if inc_a in full else None}
            opt, opt_mixed, nacc = [], [], []
            for s in range(R):
                w, k = run_rule(cs, "S", s)
                opt.append((c0["S"][s] - c0["T_loo"][s]) - (w["S"][s] - w["T_loo"][s]))
                opt_mixed.append((c0["S"][s] - c0["T_mixed"]) - (w["S"][s] - w["T_mixed"]))
                nacc.append(k)
            e["S_K"] = math.fsum(opt) / R
            e["S_K_mixed"] = math.fsum(opt_mixed) / R
            e["N_acc_shadow"] = sum(nacc) / R
            e["A_K"] = e["O_K_common"] - e["S_K"]
            e["A_K_mixed"] = e["O_K"] - e["S_K_mixed"] if e["O_K"] is not None else None
            wp, _ = run_rule(cs, "V2")
            e["Ap_K"] = (c0["V2"] - c0["T"]) - (wp["V2"] - wp["T"]) - e["S_K"]
            by_K[K] = e
    return out
