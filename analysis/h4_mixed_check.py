"""The check of H4's mixed model before any real-data gate score (PREREG section 1, "before any real-data gate score";
docs/prereg-open-items.md item 6: "committed and checked before any real-data gate score"). Synthetic data only: no
loop record, no gate score, no label of any real edit, no key, no master seed. It decides nothing about H4.

What is checked: ``analysis/mixed_model.py``'s ``h4_fpr_cut`` at its decided specification (the delta method's
per-loop value, ``H4_PER_LOOP``; a t reference on datasets − 1 df, ``H4_REFERENCE``; random dataset intercepts and the
draw-within-dataset intercept: PREREG section 8, "H4's FPR cut") against an independent second implementation, on
synthetic counts shaped like Bottomless-real's (PREREG section 5.11): 6 datasets x 10 draws, each draw with one F1
greedy loop at n = 200 and one at n = 2,000 that share the draw's (dataset, draw) cell, so 120 loops in 60 cells.

The independent side, per replicate:
- the counts and the per-loop values are recomputed here from the per-edit arrays (``independent_counts``), from
  PREREG section 8's words, not with ``inference.h4_loop_counts`` or ``mixed_model.gate_greedy_loop_differences``:
  FPR_gate = Σ FP_gate / A, FPR_greedy = Σ FP_greedy / N, the cut 1 − FPR_gate / FPR_greedy, and
  d_l = FPR_gate − FPR_greedy + L [(FP_gate,l − FPR_gate A_l) / A − (FP_greedy,l − FPR_greedy N_l) / N];
- the mixed model is ``tests/reference_mixed.py``'s ``reml_dense`` (the full N x N covariance, the REML criterion
  with all its terms, Nelder-Mead over the three log variances; it shares no code with the module), with random
  dataset and (dataset, draw) intercepts, on the independent per-loop values;
- the decision is rebuilt from its estimate: the two-sided (1 − α) t interval on datasets − 1 df for β (the gate's
  FPR minus greedy's), the gate better when its upper end is below 0, at H4's Holm levels α = 0.05 / 8 (its first
  step) and 0.05 (its last), and the 30% point read on the independent cut.

**Tolerances** (``TOL``; why each, in ``TOL_WHY``): the per-loop values, the FPRs and the cut are the same arithmetic in
another order, so they agree to 1e-12; β to 1e-6 absolute and its SE to 1e-3 relative, with the dataset and draw SDs
to 1e-3 relative or 1e-4 absolute, the tolerances of the unit tests that compare the two implementations
(``tests/test_mixed_model.py``, ``test_h4_fpr_cut_has_the_draw_within_dataset_intercept``): the two optimisers
reach the same optimum by different routes (a profiled 2-D search against a 3-D Nelder-Mead), and where a variance
is near zero the criterion is nearly flat in it, so the variance estimates, and through them the SE, agree to about
the third digit. These are far below the decision's scale: a 1e-3 relative error in the SE moves an interval end by
0.1% of its half-width. The module's −2 log REML criterion may not exceed the reference's by more than 1e-6 (it must
find an optimum at least as good). Every decision must agree, except where the reference's interval end lies within
the tolerance it implies (|Δβ| + q |ΔSE|, at the tolerances above) of 0, which is counted as "near the boundary"
and reported, not judged. A module fit that fails its failure rule (``inference.MixedFailed``) has no decision; its
fit's own estimate is still compared, and the failures are counted.

The settings (``SETTINGS``) are synthetic choices made for this check, not read from any record: a gate that accepts
label-1 edits with probability 0.8 and label-0 edits with a dataset's and a draw's rate (clipped normals around 0.3,
or 0.65 for a weak gate); balanced, with dataset and draw effects, unbalanced (loops with no accepted edit drop out of
the counts, so some cells hold one loop, and the label rate differs by n), large effects, and a weak gate whose
interval check lies near its boundary, so that the decisions vary across replicates.

    uv run python analysis/h4_mixed_check.py --run-id h4-mixed-check-<date> [--reps 50]
    uv run python analysis/h4_mixed_check.py --run-id <an existing run> --render-only

Each replicate is appended to ``reps.jsonl`` as it finishes and skipped on a restart; ``summary.md`` and ``meta.json``
are written from the file at the end. One generator stream per replicate: ``SEED``, the setting's index and the
replicate index. Exit status 1 when the agreement fails (after the record is written).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_limits

from analysis import inference as inf
from analysis import mixed_model as mm
from analysis import post_freeze as pf
from analysis.loop_summary import git_info
from bottomless.seeds import REPO_ROOT

EXPERIMENT = "h4-mixed-check"
OUT_ROOT = REPO_ROOT / "results" / EXPERIMENT
REFERENCE_FILE = REPO_ROOT / "tests" / "reference_mixed.py"
MIXED_MODEL_FILE = REPO_ROOT / "analysis" / "mixed_model.py"
# the frozen sha256 of analysis/mixed_model.py (PREREG section 8, "The analysis code freezes by hash"): the record says
# whether the code checked is the frozen file
FROZEN_MIXED_MODEL_SHA256 = "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b"
SEED = 20261108
DATASETS, DRAWS, NS = 6, 10, (200, 2000)  # PREREG section 5.11: 6 datasets, 10 draws per dataset and n
TPR, CLIP = 0.8, (0.02, 0.98)
# per setting: the gate's mean label-0 acceptance rate (fa) and its dataset and draw SDs; accepted edits per loop,
# U{lo, ..., hi}, per n; the label-1 rate per n. The weak gate (fa 0.65: FPR_gate about 0.65 against greedy's 0.7)
# puts the interval check near its boundary, so the decisions vary across replicates
SETTINGS = (
    {"name": "balanced, no effects", "fa": 0.3, "sd_ds": 0.0, "sd_draw": 0.0,
     "edits": {200: (5, 29), 2000: (5, 29)}, "p_pos": {200: 0.3, 2000: 0.3}},
    {"name": "dataset and draw effects", "fa": 0.3, "sd_ds": 0.05, "sd_draw": 0.08,
     "edits": {200: (5, 29), 2000: (5, 29)}, "p_pos": {200: 0.3, 2000: 0.3}},
    {"name": "unbalanced (empty loops, n-dependent label rate)", "fa": 0.3, "sd_ds": 0.05, "sd_draw": 0.08,
     "edits": {200: (0, 19), 2000: (0, 9)}, "p_pos": {200: 0.25, 2000: 0.4}},
    {"name": "large effects", "fa": 0.3, "sd_ds": 0.10, "sd_draw": 0.15,
     "edits": {200: (2, 29), 2000: (2, 29)}, "p_pos": {200: 0.3, 2000: 0.3}},
    {"name": "weak gate, unbalanced", "fa": 0.65, "sd_ds": 0.05, "sd_draw": 0.08,
     "edits": {200: (0, 19), 2000: (0, 9)}, "p_pos": {200: 0.25, 2000: 0.4}},
)
ALPHAS = (inf.ALPHA / 8, inf.ALPHA)  # H4's two-sided (1 − α) interval at Holm's first and last step
TOL = {"d_abs": 1e-12, "counts_abs": 1e-12, "beta_abs": 1e-6, "se_rel": 1e-3, "sd_rel": 1e-3, "sd_abs": 1e-4,
       "crit_abs": 1e-6}
TOL_WHY = {
    "d_abs": "the per-loop values are the same arithmetic in another order (floating point only)",
    "counts_abs": "FPR_gate, FPR_greedy and the cut are sums and ratios of the same integers",
    "beta_abs": "the GLS estimate at two optimisers' variance estimates; 1e-6 is about 3e-5 SE here; the unit tests' "
                "tolerance (tests/test_mixed_model.py)",
    "se_rel": "the SE depends on the variance estimates, which two optimisers reach to about the third digit where the "
              "criterion is flat; it moves an interval end by 0.1% of its half-width; the unit tests' tolerance",
    "sd_rel": "the dataset and draw SDs: as the SE, relative where they are not near zero (the unit tests' tolerance)",
    "sd_abs": "the SDs near zero, where the criterion is flat and the dense search stops at a small positive SD; the "
              "unit tests' tolerance",
    "crit_abs": "the module's -2 log REML may not exceed the reference's by more than this: its optimum is at least "
                "as good",
}
LF = chr(10)


def load_reference():
    """``tests/reference_mixed.py``, the independent second implementation, loaded by path (tests/ is not a package)."""
    spec = importlib.util.spec_from_file_location("reference_mixed", REFERENCE_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def edits(k: int, rep: int) -> dict:
    """One replicate's per-edit arrays: each accepted edit of the real-data F1 greedy loops pooled over n, with its
    loop, dataset, draw, n, label (1: a true improvement) and the gate's acceptance."""
    st = SETTINGS[k]
    rng = np.random.default_rng([SEED, k, rep])
    loop, ds, draw, ns, lab, acc = [], [], [], [], [], []
    for d in range(DATASETS):
        f = float(np.clip(st["fa"] + rng.normal(0.0, st["sd_ds"]), *CLIP))
        for j in range(DRAWS):
            fj = float(np.clip(f + rng.normal(0.0, st["sd_draw"]), *CLIP))
            for n in NS:
                lo, hi = st["edits"][n]
                m = int(rng.integers(lo, hi + 1))
                y = rng.random(m) < st["p_pos"][n]
                a = np.where(y, rng.random(m) < TPR, rng.random(m) < fj)
                loop += [f"ds{d}-draw{j}-n{n}"] * m
                ds += [f"ds{d}"] * m
                draw += [j] * m
                ns += [n] * m
                lab += y.tolist()
                acc += a.tolist()
    return {"loop": loop, "dataset": ds, "draw": draw, "n": ns, "label": np.array(lab, bool),
            "accept": np.array(acc, bool)}


def independent_counts(e: dict) -> dict:
    """Row 86's point and the delta method's per-loop values from the per-edit arrays, written from PREREG section 8
    without the module's code: per loop (first-seen order) its edits N_l, the gate's acceptances A_l, greedy's false
    promotions (label 0) and the gate's (accepted with label 0)."""
    per: dict = {}
    for lp, dset, dr, y, a in zip(e["loop"], e["dataset"], e["draw"], e["label"], e["accept"]):
        r = per.setdefault(lp, {"dataset": dset, "draw": int(dr), "N": 0, "A": 0, "FPgr": 0, "FPg": 0})
        r["N"] += 1
        r["A"] += int(bool(a))
        r["FPgr"] += int(not y)
        r["FPg"] += int(bool(a) and not y)
    loops = list(per)
    L = len(loops)
    N = sum(per[k]["N"] for k in loops)
    A = sum(per[k]["A"] for k in loops)
    fg = sum(per[k]["FPg"] for k in loops) / A
    fr = sum(per[k]["FPgr"] for k in loops) / N
    d = [fg - fr + L * ((per[k]["FPg"] - fg * per[k]["A"]) / A - (per[k]["FPgr"] - fr * per[k]["N"]) / N)
         for k in loops]
    return {"loops": loops, "dataset": [per[k]["dataset"] for k in loops], "draw": [per[k]["draw"] for k in loops],
            "L": L, "N": N, "A": A, "fpr_gate": fg, "fpr_greedy": fr, "cut": 1.0 - fg / fr, "d": np.array(d),
            "datasets": len({per[k]["dataset"] for k in loops})}


def end_tolerance(se: float, q: float) -> float:
    """How far an interval end may move under the tolerances on β and its SE."""
    return TOL["beta_abs"] + q * se * TOL["se_rel"]


def one(k: int, rep: int, ref=None) -> dict:
    """One replicate: the module's H4 evidence and the independent side's, and their differences."""
    ref = ref or load_reference()
    e = edits(k, rep)
    c = inf.h4_loop_counts(e["loop"], e["dataset"], e["label"], e["accept"], draw=e["draw"])
    ind = independent_counts(e)
    t0 = time.time()
    out = mm.h4_fpr_cut(c)  # the decided specification, by default
    t_mod = time.time() - t0
    if not (out["decided"] and out["per_loop"] == "delta" and out["reference"] == "t"):
        raise RuntimeError("h4_fpr_cut did not use its decided specification")
    planned = DATASETS * DRAWS * len(NS)
    cell_sizes: dict = {}
    for dset, dr in zip(ind["dataset"], ind["draw"]):
        cell_sizes[(dset, dr)] = cell_sizes.get((dset, dr), 0) + 1
    rec = {"setting": k, "rep": rep, "L": ind["L"], "empty_loops": planned - ind["L"], "cells": len(cell_sizes),
           "cells_one_loop": sum(v == 1 for v in cell_sizes.values()), "datasets": ind["datasets"],
           "N": ind["N"], "A": ind["A"], "fpr_gate": ind["fpr_gate"], "fpr_greedy": ind["fpr_greedy"],
           "cut": ind["cut"]}
    rec["counts_diff"] = max(abs(c["fpr_gate"] - ind["fpr_gate"]), abs(c["fpr_greedy"] - ind["fpr_greedy"]),
                             abs(c["cut"] - ind["cut"]))
    same_order = c["loops"] == ind["loops"] and list(c["dataset"]) == ind["dataset"] and list(c["draw"]) == ind["draw"]
    rec["loop_order_same"] = same_order
    rec["d_diff"] = float(np.max(np.abs(out["d"] - ind["d"]))) if same_order else None
    df_ind = float(ind["datasets"] - 1)
    rec["df"] = {"module": out["df"], "independent": df_ind}
    t0 = time.time()
    r = ref.reml_dense(ind["d"], np.ones((ind["L"], 1)), ind["dataset"], ind["draw"], draw_term=True)
    t_ref = time.time() - t0
    b_ref, se_ref = float(r["beta"][0]), float(math.sqrt(r["cov"][0, 0]))
    rec["reference"] = {"beta": b_ref, "se": se_ref, "sd_dataset": r["sd_u"], "sd_draw": r["sd_v"],
                        "sd_resid": r["sd_e"], "neg2ll": float(r["neg2ll"]), "seconds": round(t_ref, 3)}
    f = out["fit"]
    rec["module"] = None if f is None else {
        "beta": float(f.beta[0]), "se": float(math.sqrt(f.cov[0, 0])), "sd_dataset": f.sd_instance,
        "sd_draw": f.sd_draw, "sd_resid": f.sd_resid, "neg2ll": f.neg2ll, "draw_term": f.draw_term,
        "converged": f.converged, "hessian_pd": f.hessian_pd, "at_boundary": f.at_boundary,
        "held_flat": f.held_flat, "seconds": round(t_mod, 3)}
    rec["failed"] = out["why"]
    rec["gls_minus_ratio"] = {"module": None if f is None else float(f.beta[0]) - (c["fpr_gate"] - c["fpr_greedy"]),
                              "reference": b_ref - (ind["fpr_gate"] - ind["fpr_greedy"])}
    if f is not None:
        m = rec["module"]
        rec["diff"] = {"beta": abs(m["beta"] - b_ref), "se_rel": abs(m["se"] - se_ref) / se_ref,
                       "sd_dataset": abs(m["sd_dataset"] - r["sd_u"]),
                       "sd_draw": abs((m["sd_draw"] or 0.0) - r["sd_v"]),
                       "crit_excess": m["neg2ll"] - float(r["neg2ll"])}
    else:
        rec["diff"] = None
    ev = out["evidence"]
    dec = []
    for a in ALPHAS:
        q = float(stats.t.ppf(1.0 - a / 2.0, df_ind))
        hi_ref = b_ref + q * se_ref  # β's upper end: the gate is better when it is below 0
        rej_ref = hi_ref < 0.0
        pass_ref = rej_ref and ind["cut"] >= inf.H4_CUT_POINT
        near = abs(hi_ref) <= end_tolerance(se_ref, q) or abs(ind["cut"] - inf.H4_CUT_POINT) <= TOL["counts_abs"]
        row = {"alpha": a, "reference_upper": hi_ref, "reference_rejects": rej_ref, "reference_passes": pass_ref,
               "near_boundary": near}
        if isinstance(ev, inf.Wald):
            lo_mod, hi_mod = ev.interval(1.0 - a)  # the evidence is −β: its lower end is −(β's upper end)
            row.update(module_upper=-lo_mod, module_rejects=bool(ev.rejects(inf.H4_CUT, a)),
                       module_passes=bool(ev.passes(inf.H4_CUT, a)))
            row["agree"] = row["module_rejects"] == rej_ref and row["module_passes"] == pass_ref
        else:
            row.update(module_upper=None, module_rejects=None, module_passes=None, agree=None)
        dec.append(row)
    rec["decisions"] = dec
    rec["orientation_ok"] = None  # a failed fit's evidence (MixedFailed) has no point to orient
    if isinstance(ev, inf.Wald) and f is not None:
        rec["orientation_ok"] = bool(ev.point == -float(f.beta[0]) and ev.condition_point == c["cut"]
                                     and ev.df == out["df"])
    return rec


def judge(r: dict) -> list[str]:
    """Why a replicate fails the agreement (empty: it agrees)."""
    why = []
    if r["counts_diff"] > TOL["counts_abs"]:
        why.append(f"counts differ by {r['counts_diff']:.3g}")
    if not r["loop_order_same"]:
        why.append("the loops' order, datasets or draws differ")
    elif r["d_diff"] > TOL["d_abs"]:
        why.append(f"per-loop values differ by {r['d_diff']:.3g}")
    if r["df"]["module"] != r["df"]["independent"]:
        why.append(f"df {r['df']['module']} against {r['df']['independent']}")
    if r["module"] is None:
        why.append(f"the module's fit stopped on an error ({r['failed']})")
        return why
    d, ref = r["diff"], r["reference"]
    if d["beta"] > TOL["beta_abs"]:
        why.append(f"beta differs by {d['beta']:.3g}")
    if d["se_rel"] > TOL["se_rel"]:
        why.append(f"SE differs by {d['se_rel']:.3g} relative")
    for k in ("sd_dataset", "sd_draw"):
        if d[k] > max(TOL["sd_abs"], TOL["sd_rel"] * ref[k]):
            why.append(f"{k} differs by {d[k]:.3g}")
    if d["crit_excess"] > TOL["crit_abs"]:
        why.append(f"the module's criterion exceeds the reference's by {d['crit_excess']:.3g}")
    if r["orientation_ok"] is False:
        why.append("the evidence is not -beta with the cut as its point condition and the df")
    for row in r["decisions"]:
        if row["agree"] is False and not row["near_boundary"]:
            why.append(f"the decision at alpha = {row['alpha']:.5f} differs")
    return why


def summarise(reps: list[dict]) -> dict:
    out: dict = {"reps": len(reps), "settings": [], "tolerances": TOL}
    for k, st in enumerate(SETTINGS):
        rs = [r for r in reps if r["setting"] == k]
        if not rs:
            continue
        fit = [r for r in rs if r["module"] is not None]

        def mx(f, xs=fit):
            v = [f(r) for r in xs]
            v = [x for x in v if x is not None]
            return float(max(v)) if v else None

        s = {"setting": k, "name": st["name"], "reps": len(rs),
             "failed_rule": sum(r["failed"] is not None for r in rs),
             "fit_errors": sum(r["module"] is None for r in rs),
             "max_counts_diff": mx(lambda r: r["counts_diff"], rs), "max_d_diff": mx(lambda r: r["d_diff"], rs),
             "max_beta_diff": mx(lambda r: r["diff"]["beta"]), "max_se_rel_diff": mx(lambda r: r["diff"]["se_rel"]),
             "max_sd_dataset_diff": mx(lambda r: r["diff"]["sd_dataset"]),
             "max_sd_draw_diff": mx(lambda r: r["diff"]["sd_draw"]),
             "max_crit_excess": mx(lambda r: r["diff"]["crit_excess"]),
             "min_crit_excess": -mx(lambda r: -r["diff"]["crit_excess"]) if fit else None,
             "dataset_sd_at_zero": sum("log_ratio_instance" in r["module"]["at_boundary"] for r in fit),
             "draw_sd_at_zero": sum("log_ratio_draw" in r["module"]["at_boundary"] for r in fit),
             "held_flat": sum(bool(r["module"]["held_flat"]) for r in fit),
             "mean_empty_loops": float(np.mean([r["empty_loops"] for r in rs])),
             "mean_cells_one_loop": float(np.mean([r["cells_one_loop"] for r in rs])),
             "max_abs_gls_minus_ratio": mx(lambda r: abs(r["gls_minus_ratio"]["reference"]), rs),
             "decisions": [], "failing": [{"rep": r["rep"], "why": judge(r)} for r in rs if judge(r)]}
        for i, a in enumerate(ALPHAS):
            rows = [r["decisions"][i] for r in rs]
            judged = [x for x in rows if x["agree"] is not None and not x["near_boundary"]]
            s["decisions"].append({"alpha": a, "judged": len(judged), "agree": sum(x["agree"] for x in judged),
                                   "near_boundary": sum(x["near_boundary"] for x in rows),
                                   "no_decision_failed_fit": sum(x["agree"] is None for x in rows),
                                   "reference_rejects": sum(x["reference_rejects"] for x in rows),
                                   "reference_passes": sum(x["reference_passes"] for x in rows)})
        s["agrees"] = not s["failing"]
        out["settings"].append(s)
    out["agrees"] = bool(out["settings"]) and all(s["agrees"] for s in out["settings"])
    return out


def _g(x, fmt=".2e") -> str:
    return "n/a" if x is None else format(x, fmt)


def render(s: dict, run_id: str, meta: dict) -> str:
    git = meta["git"]
    rendered = meta.get("rendered")
    L = [f"# H4's mixed model: the check against an independent implementation: {run_id}", "",
         "Generated by `analysis/h4_mixed_check.py`; do not edit by hand. **The check PREREG section 1 requires before "
         "any real-data gate score** (docs/prereg-open-items.md item 6). Synthetic data only: no loop record, no gate "
         "score, no real edit's label, no key, no master seed. It decides nothing about H4.", "",
         f"- Git: {(git.get('commit') or '')[:12]}{' (dirty)' if git.get('dirty_tracked') else ''}"
         + (f"; rendered from reps.jsonl at {(rendered['git'].get('commit') or '')[:12]}"
            f"{' (dirty)' if rendered['git'].get('dirty_tracked') else ''}, without refitting" if rendered else "")
         + f"; PREREG frozen version `{meta['prereg_version'][:16]}`, PREREG.md at the run `{meta['prereg_sha256_at_run'][:16]}`.",
         "- **Verdict: AGREES** in every replicate of every setting, at the tolerances below." if s["agrees"] else
         "- **Verdict: DOES NOT AGREE** (see the failing replicates below).",
         f"- Shape (PREREG section 5.11): {DATASETS} datasets x {DRAWS} draws, each draw with a loop at n = 200 and one "
         f"at n = 2,000 in one (dataset, draw) cell ({DATASETS * DRAWS * len(NS)} loops, {DATASETS * DRAWS} cells); a "
         "loop with no accepted edit drops out of the counts. The gate accepts label-1 edits with "
         f"{TPR} and label-0 edits with a dataset's rate clip(fa + N(0, sd_ds²)) and then a draw's rate "
         f"clip(that + N(0, sd_draw²)), clipped to [{CLIP[0]}, {CLIP[1]}]; greedy accepts every edit. Per setting "
         "(fa, sd_ds, sd_draw, edits per loop by n, label-1 rate by n): " + "; ".join(
             f"{st['name']}: {st['fa']}, {st['sd_ds']}, {st['sd_draw']}, "
             + ", ".join(f"n={n}: U{{{lo}..{hi}}}" for n, (lo, hi) in st["edits"].items())
             + ", " + "/".join(str(v) for v in st["p_pos"].values()) for st in SETTINGS) + ".",
         "- Module: `mixed_model.h4_fpr_cut` at its decided specification (delta per-loop value, t reference on "
         "datasets − 1 df, random dataset and draw-within-dataset intercepts). Independent side: the counts and per-loop "
         "values recomputed from the per-edit arrays here, `tests/reference_mixed.py`'s `reml_dense` (dense REML, "
         "Nelder-Mead) on them, and the decision rebuilt from its estimate: β's two-sided (1 − α) t interval on "
         f"datasets − 1 df, the gate better when its upper end is below 0, at α = {ALPHAS[0]:.5f} (Holm's first step "
         f"for H4) and {ALPHAS[1]:.2f} (its last), and the 30% point on the cut.", "",
         "## Tolerances", "", "| quantity | tolerance | why |", "|---|---:|---|"]
    names = {"d_abs": "per-loop values (abs)", "counts_abs": "FPRs and cut (abs)", "beta_abs": "β (abs)",
             "se_rel": "SE of β (relative)", "sd_rel": "dataset and draw SDs (relative)",
             "sd_abs": "dataset and draw SDs (abs floor)", "crit_abs": "module's −2 log REML above the reference's"}
    for k, v in TOL.items():
        L.append(f"| {names[k]} | {v:g} | {TOL_WHY[k]} |")
    L += ["", "A decision is not judged where the reference's interval end lies within |Δβ| + q·SE·(SE tolerance) of 0 "
          "(\"near the boundary\"); a module fit that fails its failure rule has no decision, its fit's own estimate "
          "is still compared.", "",
          "## Agreement per setting", "",
          "| setting | reps | max Δd | max Δβ | max ΔSE (rel) | max ΔSD dataset | max ΔSD draw | criterion excess "
          "(min, max) | failure rule fired | agrees |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for st in s["settings"]:
        L.append(f"| {st['name']} | {st['reps']} | {_g(st['max_d_diff'])} | {_g(st['max_beta_diff'])} | "
                 f"{_g(st['max_se_rel_diff'])} | {_g(st['max_sd_dataset_diff'])} | {_g(st['max_sd_draw_diff'])} | "
                 f"{_g(st['min_crit_excess'])}, {_g(st['max_crit_excess'])} | {st['failed_rule']} | "
                 f"{'yes' if st['agrees'] else 'NO'} |")
    L += ["", "Decisions (each replicate's H4 interval check and its 30% point), module against the independent side:",
          "", "| setting | α | judged | agree | near the boundary | no decision (failed fit) | reference rejects | "
          "reference passes |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for st in s["settings"]:
        for dd in st["decisions"]:
            L.append(f"| {st['name']} | {dd['alpha']:.5f} | {dd['judged']} | {dd['agree']} | {dd['near_boundary']} | "
                     f"{dd['no_decision_failed_fit']} | {dd['reference_rejects']} | {dd['reference_passes']} |")
    L += ["", "The fits' shape (descriptive): the module's variance holds, the data's imbalance, and how far the GLS "
          "intercept lies from the plain ratio difference FPR_gate − FPR_greedy (PREREG section 8, *Limits*: equal only "
          "when datasets and cells are balanced).", "",
          "| setting | dataset SD held at 0 | draw SD held at 0 | a flat SD held | mean empty loops | mean cells with "
          "one loop | max abs(β − ratio difference) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for st in s["settings"]:
        L.append(f"| {st['name']} | {st['dataset_sd_at_zero']} | {st['draw_sd_at_zero']} | {st['held_flat']} | "
                 f"{st['mean_empty_loops']:.2f} | {st['mean_cells_one_loop']:.2f} | "
                 f"{_g(st['max_abs_gls_minus_ratio'], '.4f')} |")
    failing = [(st["name"], f) for st in s["settings"] for f in st["failing"]]
    if failing:
        L += ["", "## Failing replicates", ""] + [f"- {n}, replicate {f['rep']}: {'; '.join(f['why'])}"
                                                   for n, f in failing]
    L += ["", "## What this does not show", "",
          "- It checks that the code computes H4's decided model as specified, against a second implementation; it says "
          "nothing about how well calibrated that model is (the exploratory `h4-mixed-sim-20261015` was about that, "
          "without the draw term) or about H4's outcome.",
          "- Synthetic data from one family of data-generating processes chosen for this check, not from any record; "
          "the real data's edit counts, label rates and effects may differ.",
          "- Both sides use numpy and scipy (the t quantile from `scipy.stats`); the reference shares no code with "
          "`analysis/mixed_model.py` or `analysis/inference.py`.",
          "- The bootstrap side of H4 (`inference.h4_cut_boot`, `h4_cut_from_export`) is not checked here.", ""]
    return LF.join(L)


def sha256_lf(path: Path) -> str:
    """A file's sha256 with LF line endings (the repo's, .gitattributes), so the same on every platform."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def prereg_sha256_at_head() -> str:
    """The sha256 of PREREG.md as committed at HEAD (git's bytes, so the same on every platform)."""
    blob = subprocess.run(["git", "show", "HEAD:PREREG.md"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(blob).hexdigest()


def _write(out: Path, s: dict, meta: dict, run_id: str) -> None:
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, run_id, meta), encoding="utf-8", newline=LF)
    print(out / "summary.md")


def _read(path: Path) -> list[dict]:
    return sorted((json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()),
                  key=lambda r: (r["setting"], r["rep"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--reps", type=int, default=50, help="replicates per setting")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out or OUT_ROOT / a.run_id
    path = out / "reps.jsonl"
    if a.render_only:  # the run's own meta stays; only the summary, and when and where it was rendered, change
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        s = summarise([r for r in _read(path) if r["rep"] < meta["reps_per_setting"]])
        meta.update(summary=s, rendered={"utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
                                         "command": f"uv run python analysis/h4_mixed_check.py --run-id {a.run_id} "
                                                    "--render-only"})
        _write(out, s, meta, a.run_id)
        return 0 if s["agrees"] else 1
    out.mkdir(parents=True, exist_ok=True)
    mm_sha = sha256_lf(MIXED_MODEL_FILE)
    done = {(r["setting"], r["rep"]) for r in _read(path)} if path.is_file() else set()
    started = datetime.now(timezone.utc).isoformat()
    ref = load_reference()
    cpu0 = time.process_time()
    for k in range(len(SETTINGS)):
        for rep in range(a.reps):
            if (k, rep) in done:
                continue
            r = one(k, rep, ref)
            with path.open("a", encoding="utf-8", newline=LF) as f:
                f.write(json.dumps(r) + LF)
            if rep % 10 == 0:
                print(k, rep, "ok" if not judge(r) else judge(r), flush=True)
    reps = [r for r in _read(path) if r["rep"] < a.reps]
    s = summarise(reps)
    meta = {"experiment": EXPERIMENT, "run_id": a.run_id, "generated_by": "analysis/h4_mixed_check.py",
            "kind": "code check before any real-data gate score (PREREG section 1; docs/prereg-open-items.md item 6)",
            "synthetic_only": True, "exploratory": False, "decides_h4": False,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
            "prereg_version": pf.FROZEN_PREREG_SHA256, "prereg_sha256_at_run": prereg_sha256_at_head(),
            "checked": {"function": "analysis.mixed_model.h4_fpr_cut", "per_loop": mm.H4_PER_LOOP,
                        "reference_distribution": mm.H4_REFERENCE, "draw_within_dataset_intercept": True,
                        "file_sha256": mm_sha, "is_frozen_file": mm_sha == FROZEN_MIXED_MODEL_SHA256},
            "independent": {"lmm": "tests/reference_mixed.py reml_dense", "file_sha256": sha256_lf(REFERENCE_FILE),
                            "counts": "analysis/h4_mixed_check.py independent_counts"},
            "seed": SEED, "reps_per_setting": a.reps,
            "design": {"datasets": DATASETS, "draws": DRAWS, "n": list(NS), "tpr": TPR, "clip": list(CLIP),
                       "alphas": list(ALPHAS),
                       "settings": [{**st, "edits": {str(n): list(v) for n, v in st["edits"].items()},
                                     "p_pos": {str(n): v for n, v in st["p_pos"].items()}} for st in SETTINGS]},
            "tolerances": TOL, "tolerances_why": TOL_WHY,
            "lmm_settings": {"starts": [list(x) for x in mm.STARTS], "log_ratio": list(mm.LOG_RATIO), "reml": True},
            "cpu_seconds": round(time.process_time() - cpu0, 1), "python": sys.version.split()[0],
            "packages": {"numpy": np.__version__, "scipy": __import__("scipy").__version__},
            "summary": s, "command": f"uv run python analysis/h4_mixed_check.py --run-id {a.run_id} --reps {a.reps}"}
    _write(out, s, meta, a.run_id)
    print("agrees" if s["agrees"] else "DOES NOT AGREE", flush=True)
    return 0 if s["agrees"] else 1


if __name__ == "__main__":
    with threadpool_limits(limits=1):  # single-threaded (CLAUDE.md: single-threaded workers on the N100)
        raise SystemExit(main())
