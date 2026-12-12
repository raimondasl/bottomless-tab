"""Worker-hour projection for the M1 pilot, the pre-M2 set-up and the M2 grid on the N100 (M0 item; G0 entry).

Inputs:
- timing runs under results/timing/ (analysis/timing.py): the main run (host fits and predictions on four cards
  under 3 concurrent workers, sandbox overhead, container imports), plus optional extra runs: the sandbox under 3
  concurrent workers (``sbx3``), the host alone (``solo``) and oracle-scored TPE trials (``tpe``);
- analysis/compute_items.json: the CPU workloads M1 and M2 imply, with low and high counts read from PLAN.md,
  results/decisions.md and the code. Counts the plan leaves open are marked as inferred: they are readings of
  the plan, not decisions.

A worker-hour is an hour of one single-threaded worker slot; CLAUDE.md allows 3 on the N100. Container start-up
and file I/O occupy a slot even when they are not pure CPU, so they are counted the same way. (The earlier
"core-hour" figures in decisions.md, 1,250 for 4 cores and review C1's 1,000-1,800, count 4 cores, not 3 slots.)

One unit of an item costs, in worker-seconds:

    fits x fit + predict(rows) + score(rows) + containers x start-up + rows x container I/O + oracle rows x oracle

predict(rows) and score(rows) pass exactly through the measured 1e5 and 1e6 row times and are proportional below
1e5. Fit and predict costs come from a model mix (``unit_costs``); start-up and I/O come from the sandbox runs,
with I/O scaled from the timed card's feature count to the admitted cards' mean. ``RULES`` says how each item is
costed; items the formula cannot size carry a stated assumption (``ASSUMED``).

Scenarios: "low" takes every item's low count with its cheaper reading, and "high" its high count with its costlier
reading, both under the "mixed" model (the mean of the four measured models over the four cards) for LLM-written
proposals. They are the range of the plan's readings under that model, not bounds and not a forecast: the M1
pilot measures what proposals really cost. Sensitivities and readings left out are listed with their sizes.

    uv run python analysis/compute_projection.py --run-id projection-YYYYMMDD [--timing timing-20261003]
        [--extra timing-20261004-solo,timing-20261004-sbx3-a,...]

Writes results/compute-projection/<run_id>/items.csv, summary.md and meta.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
from collections import defaultdict
from datetime import date, datetime, timezone

from bottomless.seeds import REPO_ROOT

WORKERS = 3
WINDOWS = {  # PLAN §12 dates, inclusive
    "before M1 (Oct 5-9)": (date(2026, 10, 5), date(2026, 10, 9)),
    "M1 (Oct 10-16)": (date(2026, 10, 10), date(2026, 10, 16)),
    "PREREG (Oct 17-18)": (date(2026, 10, 17), date(2026, 10, 18)),
    "M2 (Oct 19-Nov 1)": (date(2026, 10, 19), date(2026, 11, 1)),
}
MODELS = ("starter_logistic", "lgbm_default", "mlp_default", "ref")
HEAVY = ("pool-029", "ref")  # the stack recipe: the costliest measured model
LO, HI = 100_000, 1_000_000
TPE_EVAL_ROWS = 20_000
TEST_SUITE_SECONDS = 1050  # measured on the N100, 2026-10-03 (259 tests, single-threaded)
SPAN = "M1+M2"  # items whose work spans both milestones; shown as "spans M1-M2" and split by M1_SHARE

# Items whose readings put LLM proposals on the full 10^6 rows (F1 per-edit labels); the prefix sensitivity
# moves 85% of their full-set proposals to the 1-2e5 prefix.
F1_LABELLED = {"m2-f1-grid", "m1-pilot-f1-llm", "m1-criterion3-extra-pilot", "m2-power-topup-draws", "m2-k300", "m2-d2",
               "m1-second-proposer-smoke", "m1-harness-smoke-and-reruns", "m1m2-new-arm-pilots",
               "m1m2-failed-proposal-replacement"}
# Sandboxed proposals that would each get one more predict container if the purity check ran per proposal.
PURITY_ITEMS = {"m1-pilot-f1-llm", "m1-second-proposer-smoke", "m1-criterion3-extra-pilot", "m1-harness-smoke-and-reruns",
                "m1m2-new-arm-pilots", "m2-f1-grid", "m2-f0", "m2-f3", "m2-k300", "m2-d2", "m2-power-topup-draws",
                "m1m2-failed-proposal-replacement", "m1-pilot-c5", "m2-c5"}
# Per-instance M2 grid items, which scale by up to 15/12 if three 3-class tasks are added rather than swapped in.
PER_INSTANCE_M2 = {"m2-f1-grid", "m2-f0", "m2-f3", "m2-k300", "m2-d2", "m2-c2", "m2-c3", "m2-c5", "m2-gate-train-cv",
                   "m2-gate-fresh-seed", "m2-gate-occam-reproductions", "m2-power-topup-draws"}

# How each item is costed. model: mix name ("llm" = the scenario's LLM mix); containers / fits: (low, high), fits
# overriding the item's; oracle: (low, high) total rows; seconds: (low, high) per unit for items the formula cannot
# size; shares: (low list, high list) of (fraction of the count, sub-rule); exclude: reason.
LLM = {"model": "llm"}
NEAR_DELTA = (  # pool shares from the item's count_basis: LLM arms, C2, C3 (+ M1 control pilots), C5
    [(0.456, {"model": "llm", "fits": (0, 0), "containers": (1, 1)}), (0.230, {"model": "boosting", "fits": (0, 0)}),
     (0.246, {"model": "mixed", "fits": (0, 0)}), (0.068, {"model": "mixed", "fits": (0, 0)})],
    [(0.164, {"model": "llm", "fits": (1, 1), "containers": (2, 2)}), (0.181, {"model": "boosting", "fits": (1, 1)}),
     (0.362, {"model": "mixed", "fits": (1, 1)}), (0.293, {"model": "mixed", "fits": (1, 1), "containers": (2, 2)})])
RULES: dict[str, dict] = {
    "pre-m2-oracle-main-private": {"oracle": (1.2e7, 1.2e7)},
    "m1-oracle-pilot-private": {"oracle": (0, 4e6)},
    "pre-m2-oracle-spotcheck-sets": {"oracle": (1.2e7, 1.2e7)},
    "pre-m2-draw-setup": {"model": "starter"},
    "m1-ref-hpo-pilot": {"model": "tpe"},
    "pre-m2-ref-hpo-main": {"model": "tpe"},
    "pre-m2-ref-final-scoring": {"model": "mixed"},
    "pre-m2-family-fit-anchor": {"exclude": "unmeasured: CPU transformer inference; decision 7 open; needs a weights download"},
    "pre-m2-3class-candidates": {"model": "mixed", "oracle": (6e4, 9.6e5)},
    "pre-m2-replacement-candidates": {"model": "mixed", "oracle": (0, 4.8e5)},
    "pre-m2-added-instance-setup": {"model": "tpe", "fits": (9030, 18120), "oracle": (0, 1.4e7)},
    "m1-pilot-f1-llm": {**LLM, "containers": (2, 2)},
    "m1-second-proposer-smoke": {**LLM, "containers": (2, 2)},
    "m1-pilot-c2": {"model": "boosting"},
    "m1-pilot-c3": {"model": "tpe"},
    "m1-pilot-c5": {"model": "mixed", "containers": (0, 2)},
    "m1-criterion3-extra-pilot": {**LLM, "containers": (2, 2)},
    "m1-harness-smoke-and-reruns": {**LLM, "containers": (2, 2)},
    "m1m2-new-arm-pilots": {"shares": ([(1.0, {**LLM, "containers": (2, 2)})],
                                       [(5 / 6, {**LLM, "containers": (2, 2)}),
                                        (1 / 6, {**LLM, "fits": (6, 6), "containers": (12, 12)})])},
    "m2-f1-grid": {**LLM, "containers": (2, 2)},
    "m2-f0": {**LLM, "containers": (3, 12)},
    "m2-f3": {**LLM, "containers": (2, 2)},
    "m2-k300": {**LLM, "containers": (2, 2)},
    "m2-d2": {**LLM, "containers": (2, 2)},
    "m2-c1": {"seconds": (5, 15), "oracle": (0, 1.2e7)},
    "m2-c2": {"model": "boosting"},
    "m2-c3": {"model": "tpe"},
    "m2-c5": {"model": "mixed", "containers": (0, 2)},
    "m1m2-shadow-n20k-extra": {"model": "mixed"},
    "m1m2-near-delta-rescore": {"shares": NEAR_DELTA},
    "m2-gate-train-cv": {**LLM, "containers": (1, 10)},
    "m2-gate-fresh-seed": {**LLM, "fits": (3, 6), "containers": (6, 12)},
    "m2-gate-occam-reproductions": {**LLM, "containers": (2, 2)},
    "m2-gates-score-only-and-judge": {"exclude": "LLM calls only; about zero CPU"},
    "m2-strategy-tagging": {"exclude": "LLM calls only; about zero CPU"},
    "m2-spotcheck-scoring": {**LLM, "containers": (2, 2)},
    "m2-power-topup-draws": {**LLM, "containers": (2, 2)},
    "m1m2-analysis": {"seconds": (60, 300)},
    "m1m2-timeouts": {"timeout": (300, 600)},
    "m1m2-failed-proposal-replacement": {**LLM, "containers": (2, 2)},
    "m1m2-container-launches": {"exclude": "inside the sandboxed items; the purity-check reading is its own row"},
    "m1m2-oracle-recompute-hazard": {"exclude": "avoided by caching each private set's P once (a harness requirement); "
                                                "its size is listed under readings left out"},
    "m1m2-test-suite-runs": {"seconds": (TEST_SUITE_SECONDS, TEST_SUITE_SECONDS)},
}
ASSUMED = {
    "m2-c1": "5-15 s per salted run (3 hash-vote passes over 10^6 keys; about 4 s on the dev machine from K1's meta)",
    "m1m2-analysis": "1-5 worker-minutes per loop (shadow-chain replay, bootstrap share)",
    "m1m2-timeouts": "the 300 s train limit (600 s if the predict limit is hit too) minus the normal unit it replaces "
                     "(an F3 unit at low, an F1 unit at high)",
    "m1m2-test-suite-runs": f"{TEST_SUITE_SECONDS} s per full test run (measured)",
    "m1m2-near-delta-rescore": "split by pool share: LLM arms sandboxed; C2, C3 in-process; C5 in-process (low) or sandboxed (high)",
    "m2-c3": "TPE-trial cost of the reference library stands in for C3's undefined search space",
    "m1-pilot-c3": "TPE-trial cost of the reference library stands in for C3's undefined search space",
}


def load_runs(runs: list[str]) -> dict[str, list[dict]]:
    """Every unit record of each timing run, read from the raw units-*.jsonl files."""
    out = {}
    for run in runs:
        recs = []
        for path in sorted((REPO_ROOT / "results" / "timing" / run).glob("units-*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    recs += json.loads(line)["records"]
        if not recs:
            raise SystemExit(f"no timing units in results/timing/{run}")
        out[run] = recs
    return out


def two_point(t_lo: float, t_hi: float) -> dict:
    """Cost at LO and the slope above it: exact at both measured points, proportional below LO."""
    return {"at_lo": t_lo, "slope": (t_hi - t_lo) / (HI - LO)}


def at(line: dict, rows: float) -> float:
    if rows <= 0:
        return 0.0
    if rows <= LO:
        return line["at_lo"] * rows / LO
    return line["at_lo"] + (rows - LO) * line["slope"]


def mean_line(lines: list[dict]) -> dict:
    return {k: statistics.fmean(l[k] for l in lines) for k in ("at_lo", "slope")}


def unit_costs(runs: dict[str, list[dict]], main: str) -> dict:
    recs = runs[main]
    by = {(r["instance"], r["model"].split(":")[0], r["step"]): r["seconds"] for r in recs}
    cards = sorted({r["instance"] for r in recs if r["model"] == "oracle"})
    models = {(c, m): {"fit": by[(c, m, "fit_3000")], "predict": two_point(by[(c, m, f"predict_{LO}")], by[(c, m, f"predict_{HI}")])}
              for c in cards for m in MODELS}

    def mix(keys):
        return {"fit": statistics.fmean(models[k]["fit"] for k in keys), "predict": mean_line([models[k]["predict"] for k in keys])}

    mixes = {"mixed": mix(list(models)), "boosting": mix([(c, "lgbm_default") for c in cards]),
             "starter": mix([(c, "starter_logistic") for c in cards]), "heavy": mix([HEAVY])}
    score = mean_line([two_point(by[(c, "scorer", f"score_{LO}")], by[(c, "scorer", f"score_{HI}")]) for c in cards])
    oracle = {c: by[(c, "oracle", f"oracle_{LO}")] / LO for c in cards}

    def containers(run_ids: list[str]) -> tuple[float, float, dict, list[dict]]:
        """Train start-up, predict start-up (line intercept) and the I/O line over the given sandbox runs."""
        sb = [r for run in run_ids for r in runs[run] if r["model"].startswith("sandbox:")]
        lines = []
        for run in run_ids:
            for m in {r["model"] for r in runs[run] if r["model"].startswith("sandbox:")}:
                s = {r["step"]: r["overhead_seconds"] for r in runs[run] if r["model"] == m}
                lines.append(two_point(s[f"sandbox_predict_{LO}"], s[f"sandbox_predict_{HI}"]))
        line = mean_line(lines)
        return (statistics.fmean(r["overhead_seconds"] for r in sb if r["step"] == "sandbox_train"),
                line["at_lo"] - line["slope"] * LO, line, sb)

    # sandbox: prefer runs timed under 3 concurrent workers (dev image), else the main run's single-worker units
    sbx_runs = [r for r in runs if "sbx3" in r] or [main]
    train_ovh, predict_ovh, io, sbx = containers(sbx_runs)
    bc_runs = [r for r in runs if "bytecode3" in r]
    bytecode_loaded = None
    if bc_runs:
        bt, bp, _, _ = containers(bc_runs)
        bytecode_loaded = statistics.fmean([train_ovh, predict_ovh]) - statistics.fmean([bt, bp])
    feats = {json.loads(p.read_text())["instance_id"]: len(json.loads(p.read_text())["feature_nodes"])
             for p in (REPO_ROOT / "instances").glob("*.json")}
    sbx_card = sbx[0]["instance"]
    io_scale = statistics.fmean(feats.values()) / feats[sbx_card]
    inner = {}
    for run in sbx_runs:
        for r in runs[run]:
            if r["model"].startswith("sandbox:"):
                inner.setdefault((r["model"].removeprefix("sandbox:"), r["step"]), []).append(r["inner_seconds"])

    imports = {(r["model"].removeprefix("image:"), r["step"]): r["seconds"] for r in recs if r["model"].startswith("image:")}
    images = sorted({k[0] for k in imports})
    bytecode = None
    if any("bytecode" in i for i in images) and len(images) == 2:
        new = next(i for i in images if "bytecode" in i)
        old = next(i for i in images if i != new)
        bytecode = statistics.fmean(imports[(old, f"container_{lib}")] - imports[(new, f"container_{lib}")]
                                    for lib in ("sklearn", "lightgbm"))
    bytecode_source = "one worker, imports only"
    if bytecode_loaded is not None:
        bytecode, bytecode_source = bytecode_loaded, "3 concurrent workers, whole containers"

    tpe = {r["model"].removeprefix("tpe:"): r["seconds"] for run in runs for r in runs[run] if r["model"].startswith("tpe:")}
    tuned = {k: v for k, v in tpe.items() if k != "stack"}
    solo = {}
    for run in runs:
        if "solo" in run:
            solo = {(r["model"].split(":")[0], r["step"]): r["seconds"] for r in runs[run] if r["instance"] == cards[0]}
    return {
        "cards": cards, "features": feats, "mixes": mixes, "score": score, "oracle_per_row": statistics.fmean(oracle.values()),
        "oracle_per_row_by_card": oracle, "container_train": train_ovh, "container_predict": predict_ovh,
        "container": statistics.fmean([train_ovh, predict_ovh]), "container_io_per_row": io["slope"] * io_scale,
        "container_io_scale": io_scale, "sandbox_runs": sbx_runs, "sandbox_inner": {f"{m}|{s}": statistics.fmean(v) for (m, s), v in inner.items()},
        "bytecode_saving_per_container": bytecode, "bytecode_source": bytecode_source, "bytecode_runs": bc_runs,
        "imports": {f"{i}|{s}": v for (i, s), v in imports.items()},
        "tpe_trial_by_recipe": tpe, "tpe_trial": statistics.fmean(tuned.values()) if tuned else None,
        "host_main_card0": {f"{m}|{s}": by[(cards[0], m, s)] for m in MODELS for s in ("fit_3000", f"predict_{LO}", f"predict_{HI}")},
        "host_solo_card0": {f"{m}|{s}": v for (m, s), v in solo.items()},
    }


def unit_seconds(item: dict, rule: dict, end: int, c: dict, llm_mix: str, container: float, rows: float) -> float:
    """Worker-seconds for one unit; end 0 = low reading, 1 = high reading."""
    if "seconds" in rule:
        return rule["seconds"][end]
    name = rule.get("model", "mixed")
    name = llm_mix if name == "llm" else name
    fits = rule.get("fits", (item["fits_per_unit"], item["fits_per_unit"]))[end]
    cont = rule.get("containers", (0, 0))[end]
    if name == "tpe" and c["tpe_trial"] is not None:
        # one oracle-scored trial = one fit + predict of TPE_EVAL_ROWS + exact risk; rows beyond the trials' own
        # evaluation rows at the mixed rate (fits > 1 when a unit is a whole instance's reference HPO)
        mixed = c["mixes"]["mixed"]["predict"]
        s = fits * c["tpe_trial"] + max(at(mixed, rows) - fits * at(mixed, TPE_EVAL_ROWS), 0.0)
    else:
        mix = c["mixes"]["mixed" if name == "tpe" else name]
        s = fits * mix["fit"] + at(mix["predict"], rows)
    s += at(c["score"], rows)
    if cont and rows:
        s += rows * c["container_io_per_row"]
    return s + cont * container


def item_hours(it: dict, end: int, c: dict, llm_mix: str, container: float, f1_prefix: bool) -> float:
    rule = RULES[it["id"]]
    n = (it["count_low"], it["count_high"])[end]
    rows = (it["predict_rows_per_unit_low"], it["predict_rows_per_unit_high"])[end]
    if f1_prefix and it["id"] in F1_LABELLED and rows >= HI:
        rows = 0.85 * (100_400, 200_400)[end] + 0.15 * rows
    if "timeout" in rule:  # the excess over the normal unit each timed-out run replaces (F3 low, F1 high)
        ref = next(i for i in ITEMS if i["id"] == ("m2-f3" if end == 0 else "m2-f1-grid"))
        ref_rows = (ref["predict_rows_per_unit_low"], ref["predict_rows_per_unit_high"])[end]
        if f1_prefix and ref["id"] in F1_LABELLED and ref_rows >= HI:
            ref_rows = 0.85 * (100_400, 200_400)[end] + 0.15 * ref_rows
        u = unit_seconds(ref, RULES[ref["id"]], end, c, llm_mix, container, ref_rows)
        return n * max(rule["timeout"][end] - u, 0.0) / 3600
    if "shares" in rule:
        per = sum(f * unit_seconds(it, sub, end, c, llm_mix, container, rows) for f, sub in rule["shares"][end])
    else:
        per = unit_seconds(it, rule, end, c, llm_mix, container, rows)
    return (n * per + rule.get("oracle", (0, 0))[end] * c["oracle_per_row"]) / 3600


ITEMS: list[dict] = []


def project(c: dict, llm_mix: str = "mixed", container: float | None = None, f1_prefix: bool = False) -> list[dict]:
    container = c["container"] if container is None else container
    out = []
    for it in ITEMS:
        rule = RULES[it["id"]]
        row = {"id": it["id"], "milestone": it["milestone"], "count_low": it["count_low"], "count_high": it["count_high"],
               "explicit_in_plan": it["explicit_in_plan"], "excluded": rule.get("exclude", "")}
        for end, key in ((0, "hours_low"), (1, "hours_high")):
            row[key] = 0.0 if "exclude" in rule else item_hours(it, end, c, llm_mix, container, f1_prefix)
        out.append(row)
    # the costlier reading of the container-launches item: one purity-check predict container (500 rows,
    # harness.sandbox.purity_check) per sandboxed proposal, split by the milestone of the proposals it checks
    predict_container = c["container_predict"] - (c["container"] - container)  # same bytecode saving, if any
    for ms in ("M1", "M2"):
        n_high = sum(it["count_high"] for it in ITEMS if it["id"] in PURITY_ITEMS and it["milestone"] == ms)
        out.append({"id": f"purity-check-per-proposal ({ms})", "milestone": ms, "count_low": 0, "count_high": n_high,
                    "explicit_in_plan": False, "excluded": "", "hours_low": 0.0,
                    "hours_high": n_high * (predict_container + 500 * c["container_io_per_row"]) / 3600})
    return out


# Share of each spanning item's work that falls before Oct 19 (M1), low and high, from its count_basis.
M1_SHARE = {
    "m1m2-timeouts": (0.03, 0.088),  # M1 LLM runs: about 3k of 98k (low), 30.9k of 350k (high)
    "m1m2-failed-proposal-replacement": (0.0, 0.172),  # up to 15k of 87k proposals
    "m1m2-analysis": (0.031, 0.052),  # pilot loops: about 30 of 970, 130 of 2,500
    "m1m2-shadow-n20k-extra": (0.0, 0.054),  # M1 control pilots at n=20k: about 3,200 of 58,900
    "m1m2-near-delta-rescore": (0.017, 0.045),  # M1 control pilots: 903 of 52.6k, 9.7k of 214.9k
    "m1m2-new-arm-pilots": (0.5, 0.5),  # 'late in M1 or early in M2'
    "m1m2-test-suite-runs": (0.5, 0.5),  # spread over Oct 5 - Nov 1
}


def windows(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """Work in capacity windows: pre-M2 and M1 before Oct 19, M2 from Oct 19; spanning items split by M1_SHARE."""
    w = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        for end, key in ((0, "hours_low"), (1, "hours_high")):
            h = r[key]
            early = h if r["milestone"] in ("M1", "pre-M2") else h * M1_SHARE.get(r["id"], (0, 0))[end] \
                if r["milestone"] == SPAN else 0.0
            w["Oct 5-18"][end] += early
            w["Oct 19-Nov 1"][end] += h - early
            w[r["milestone"]][end] += h
            w["all"][end] += h
            if r["milestone"] == "M1" or (r["milestone"] == SPAN and early):
                w["M1 incl. its share of spanning items"][end] += early if r["milestone"] == SPAN else h
    return {k: tuple(v) for k, v in w.items()}


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    global ITEMS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--timing", default="timing-20261003")
    ap.add_argument("--extra", default="", help="comma-separated extra timing runs (sbx3, solo, tpe)")
    a = ap.parse_args()
    items_path = REPO_ROOT / "analysis" / "compute_items.json"
    ITEMS = json.loads(items_path.read_text(encoding="utf-8"))["items"]
    if {it["id"] for it in ITEMS} != set(RULES):
        raise SystemExit(f"items and RULES disagree: {sorted({it['id'] for it in ITEMS} ^ set(RULES))}")
    runs = load_runs([a.timing] + [r for r in a.extra.split(",") if r])
    c = unit_costs(runs, a.timing)
    base = project(c)
    tot = windows(base)
    sens = {"heavy model (stack recipe) for every LLM-written model": windows(project(c, llm_mix="heavy")),
            "boosting model (LightGBM default) for every LLM-written model": windows(project(c, llm_mix="boosting")),
            "F1-labelled proposals scored on the prefix (85%)": windows(project(c, f1_prefix=True))}
    if c["bytecode_saving_per_container"] is not None:
        bc = c["container"] - c["bytecode_saving_per_container"]
        sens["bytecode-compiled sandbox image"] = windows(project(c, container=bc))
        sens["bytecode image, heavy model"] = windows(project(c, llm_mix="heavy", container=bc))
        sens["bytecode image, boosting model"] = windows(project(c, llm_mix="boosting", container=bc))
        sens["bytecode image, F1-labelled proposals on the prefix"] = windows(project(c, container=bc, f1_prefix=True))
    cap = {w: ((e - s).days + 1) * 24 * WORKERS for w, (s, e) in WINDOWS.items()}
    cap_split = {"Oct 5-18": sum(v for k, v in cap.items() if not k.startswith("M2")), "Oct 19-Nov 1": cap["M2 (Oct 19-Nov 1)"]}
    hours = {r["id"]: r for r in base}
    grows = lambda r, end: (r["hours_low"], r["hours_high"])[end] * (
        1.0 if r["id"] in PER_INSTANCE_M2 or r["id"] == "purity-check-per-proposal (M2)"
        else 1 - M1_SHARE.get(r["id"], (0, 0))[end] if r["milestone"] == SPAN else 0.0)
    left_out = {
        "3-class tasks added rather than swapped in (+3/12 of the per-instance M2 grid items and the M2 part of the "
        "spanning items)": tuple(sum(grows(r, end) for r in base) * 3 / 12 for end in (0, 1)),
        "near-delta rescoring also re-predicts the parent on the full set (up to 2x; caching parent predictions avoids it)":
            (0.0, hours["m1m2-near-delta-rescore"]["hours_high"]),
        "the oracle recomputed in every runner session (no P cache), at most 2,500 sessions":
            (0.0, 2500 * 1e6 * c["oracle_per_row"] / 3600),
    }

    out = REPO_ROOT / "results" / "compute-projection" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(base[0]))
        w.writeheader()
        w.writerows({**r, "hours_low": round(r["hours_low"], 2), "hours_high": round(r["hours_high"], 2)} for r in base)

    mx, fmt = c["mixes"], (lambda v: f"{v:,.0f}")
    per_m = lambda line: (line["at_lo"] + (HI - LO) * line["slope"])
    L = [f"# Compute projection: {a.run_id}", "",
         f"Generated by `analysis/compute_projection.py` from timing runs {', '.join(runs)} and `analysis/compute_items.json`; "
         "do not edit by hand. Worker-hours are hours of one single-threaded worker slot; capacity is "
         f"{WORKERS} slots around the clock. Low and high are the range of the plan's readings under the mixed model, "
         "not bounds and not a forecast.", "",
         "**The mixed model is a placeholder.** LLM-written models are costed as the mean of four measured models (the "
         "logistic starter, default LightGBM, default MLP and each card's reference recipe, over four cards). Nobody has "
         "measured LLM-written code yet; the M1 pilot does. The heavy and boosting rows below show how much this matters.", "",
         "## Measured unit costs (N100)", "", "| quantity | value | measured under |", "|---|---:|---|",
         f"| fit on 3,000 rows, mixed model (4 models x 4 cards) | {mx['mixed']['fit']:.2f} s | host, 3 workers |",
         f"| predict 10^6 rows, mixed model | {per_m(mx['mixed']['predict']):.1f} s | host, 3 workers |",
         f"| fit / predict 10^6, boosting (LightGBM default) | {mx['boosting']['fit']:.2f} s / {per_m(mx['boosting']['predict']):.1f} s | host, 3 workers |",
         f"| fit / predict 10^6, heavy (stack recipe, pool-029) | {mx['heavy']['fit']:.2f} s / {per_m(mx['heavy']['predict']):.1f} s | host, 3 workers |",
         f"| scorer, 10^6 rows | {per_m(c['score']):.2f} s | host, 3 workers |",
         f"| oracle (checked), mean of 4 cards | {c['oracle_per_row'] * 1e3:.2f} ms per row "
         f"({min(c['oracle_per_row_by_card'].values()) * 1e3:.2f}-{max(c['oracle_per_row_by_card'].values()) * 1e3:.2f}) | host, 3 workers |",
         f"| container start-up, train / predict | {c['container_train']:.1f} s / {c['container_predict']:.1f} s | "
         f"{'3 concurrent workers' if any('sbx3' in r for r in c['sandbox_runs']) else 'one worker'} |",
         f"| container I/O, 10^6 rows | {c['container_io_per_row'] * 1e6:.2f} s | scaled to {statistics.fmean(c['features'].values()):.1f} features |"]
    if c["tpe_trial"] is not None:
        L.append(f"| oracle-scored TPE trial, mean of {len([k for k in c['tpe_trial_by_recipe'] if k != 'stack'])} tuned recipes "
                 f"({TPE_EVAL_ROWS:,} eval rows) | {c['tpe_trial']:.2f} s | pool-000 only; 12 trials per recipe, 10 of them "
                 "TPE's random start-up; 1-3 workers (per recipe in `meta.json`) |")
    if c["bytecode_saving_per_container"] is not None:
        L.append(f"| saving per container, bytecode compiled into the image | {c['bytecode_saving_per_container']:.1f} s | "
                 f"{c['bytecode_source']}; test image `bottomless-sandbox:bytecode-test`, not adopted |")
    if c["host_solo_card0"]:
        L += ["", f"Host alone vs host under 3 workers vs inside the container ({c['cards'][0]}):", "",
              "| model, step | host, 3 workers | host, alone | container |", "|---|---:|---:|---:|"]
        for m, step, sb in (("lgbm_default", "fit_3000", "sandbox_train"), ("lgbm_default", f"predict_{HI}", f"sandbox_predict_{HI}"),
                            ("starter_logistic", "fit_3000", "sandbox_train"), ("starter_logistic", f"predict_{HI}", f"sandbox_predict_{HI}")):
            inner = c["sandbox_inner"].get(f"{m}|{sb}", float("nan"))
            L.append(f"| {m}, {step} | {c['host_main_card0'][f'{m}|{step}']:.2f} | "
                     f"{c['host_solo_card0'].get(f'{m}|{step}', float('nan')):.2f} | {inner:.2f} |")
    L += ["", "## Against capacity (worker-hours, mixed model)", "", "| window | work, low | work, high | capacity |",
          "|---|---:|---:|---:|"]
    for k in ("Oct 5-18", "Oct 19-Nov 1"):
        L.append(f"| {k} | {fmt(tot[k][0])} | {fmt(tot[k][1])} | {fmt(cap_split[k])} |")
    L.append(f"| total | {fmt(tot['all'][0])} | {fmt(tot['all'][1])} | {fmt(sum(cap.values()))} |")
    m1k = "M1 incl. its share of spanning items"
    L += ["", "Oct 5-18 holds the pre-M2 and M1 items plus the M1 share of the items spanning M1 and M2 (shares from each "
          "item's count basis, `M1_SHARE`); Oct 19-Nov 1 holds M2 and the rest. Pre-M2 work can start only once its "
          "code exists (the reference-HPO runner, the P cache). Capacity assumes the 3 slots never idle, which needs "
          "more concurrent loops than slots while loops wait on the API.", "",
          "| bucket | low | high | own window |", "|---|---:|---:|---:|"]
    for k, label, capk in (("M1", "M1", ""), (m1k, "M1 with its share of spanning work", f"{fmt(cap['M1 (Oct 10-16)'])} (Oct 10-16)"),
                           ("pre-M2", "pre-M2", "any time before Oct 19"), ("M2", "M2", ""), (SPAN, "spans M1-M2", "")):
        if k in tot:
            L.append(f"| {label} | {fmt(tot[k][0])} | {fmt(tot[k][1])} | {capk} |")
    m2w = "Oct 19-Nov 1"
    L += ["", "## Sensitivities (worker-hours)", "",
          f"| variant | total, low | total, high | Oct 19-Nov 1, low | Oct 19-Nov 1, high (capacity {fmt(cap_split[m2w])}) |",
          "|---|---:|---:|---:|---:|",
          f"| as above (mixed model) | {fmt(tot['all'][0])} | {fmt(tot['all'][1])} | {fmt(tot[m2w][0])} | {fmt(tot[m2w][1])} |"]
    L += [f"| {name} | {fmt(v['all'][0])} | {fmt(v['all'][1])} | {fmt(v[m2w][0])} | {fmt(v[m2w][1])} |" for name, v in sens.items()]
    if c["bytecode_saving_per_container"] is not None:
        L += ["", "The bytecode rows subtract only the container start-up saving. The same runs show model compute inside "
              "the containers about 15% faster (LightGBM, 3 workers), which these rows leave out, so they are conservative "
              "on that point. The image was a test build; adopting it needs the researcher's approval and a red-team rerun."]
    L += ["", "## Readings left out of the totals (worker-hours)", "", "| reading | low | high |", "|---|---:|---:|"]
    L += [f"| {k} | {fmt(v[0])} | {fmt(v[1])} |" for k, v in left_out.items()]
    L += ["| the family-fit anchor (decision 7) | unmeasured | unmeasured |"]
    L += ["", "## Items (worker-hours)", "", "| item | milestone | count | in plan | low | high | note |",
          "|---|---|---|:-:|---:|---:|---|"]
    for r in sorted(base, key=lambda r: -r["hours_high"]):
        note = r["excluded"] or ASSUMED.get(r["id"], "")
        if r["id"].startswith("purity-check-per-proposal"):
            note = "costlier reading of the container-launches item: one extra predict container per sandboxed proposal"
        L.append(f"| {r['id']} | {'spans M1-M2' if r['milestone'] == SPAN else r['milestone']} | "
                 f"{r['count_low']:,.0f}-{r['count_high']:,.0f} | {'yes' if r['explicit_in_plan'] else 'inferred'} | "
                 f"{r['hours_low']:,.1f} | {r['hours_high']:,.1f} | {note} |")
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"experiment": "compute-projection", "run_id": a.run_id, "timing_runs": list(runs),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "sha256": {"analysis/compute_items.json": sha256(items_path),
                       "analysis/compute_projection.py": sha256(REPO_ROOT / "analysis" / "compute_projection.py")},
            "unit_costs": c, "totals": tot, "sensitivities": sens, "left_out": left_out, "capacity": cap,
            "workers": WORKERS, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "completed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print("\n".join(L[: L.index("## Items (worker-hours)")]))


if __name__ == "__main__":
    main()
