"""G1's budget re-plan: PLAN §13's phase totals with the primary proposer's cost per loop as the pilot measured it
(PLAN §12 G1 "Measured cost per loop -> re-plan the budget"). PLANNING ARITHMETIC: no result, not pre-registered.

    uv run python analysis/g1_budget.py --run-id g1-budget-<date> --loops results/loops/<run>/loops.jsonl
        [--raw-root <results/raw/loops>] [--costs-csv <results/costs.csv>]

Reads:
- the primary proposer's finished pilot loops: committed ``loops.jsonl`` files of ``analysis/loop_summary.py``
  (``cost_usd_list`` and ``cost_usd_billed_est`` per loop, from the run's ledger), only loops whose loop.json said
  ``done`` and whose proposer is the primary's model and tier;
- ``results/diag/diag-20261007/proposers.csv`` (``analysis/diag_proposers.py``): the diagnostic's one-step cost per loop
  for every proposer, shown beside the measured one, and still the only figure for GLM-5.3 (v7s) and gpt-6.1-sol (v4s),
  which have run no loop yet;
- recorded spend: ``budget.spend_summary`` (costs.csv plus every run's unbatched ledger calls, as ``runner budget``);
- the grid items and the other items of PLAN §13: ``diag_proposers.GRID`` and ``m1_budget_order.OTHER``, the inputs
  of the 2026-10-08 re-plan (``m1_budget_order.phase_totals``), so the two can be read side by side.

Rules of the arithmetic:
- The measured cost per loop is the mean over the finished loops (list and billed), with its range and a bootstrap
  95% interval over loops (2,000 resamples, seed fixed); it is shown by n and pooled. The pooled mean is what the
  phase totals use.
- **M1** is its recorded spend plus what is left of its approved items: the primary's pilot loops not yet finished
  (of the 32 in PLAN §12) at the measured cost, the six GLM-5.3 smoke loops and the two frontier loops at the
  diagnostic's cost. M2 and M3 are their GRID items (the primary's at the measured cost) plus OTHER.
- Each phase is given twice: with OTHER's compute lines as PLAN §13 states them, and with compute at $0, since the
  researcher decided on 2026-10-08 that no CPU is rented (decisions.md).
- PLAN §13's descoping step 5 (the second-proposer subset cut to 40 loops) is the only step that changes $ by itself
  here; the other steps cut primary-proposer loops whose loop-equivalents this script does not split, so they are
  not computed.

**Quiet attempts only** (``--contention <attempts.csv>``; exploratory, not pre-registered; decisions.md, 2026-10-12
(evening), item 2). Claude's own commands ran beside part of the pilot and pushed some proposals over their predict
limit, so failures, and with them attempts and $ per loop, are inflated. With a contention record
(``analysis/pilot_contention.py``), the primary's cost per loop is re-estimated from its quiet attempts
(``analysis/contention_rules.py``: no overlap with the container phase, or no container phase at all) and, as a
sensitivity, from those with an overlap share below 0.5: per attempt, the $ of its ledger calls (every call row of
the attempt, each call id once, as loop_summary's per-loop cost) from the runs' ``ledger.jsonl`` under
``--raw-root``; failure rate; attempts per loop = 100 / (1 - failure rate), at most 150 (diag_proposers' rule); $ per
loop = attempts x the mean $ per attempt. Only attempts of the finished primary loops read from loops.jsonl count. The
same formula on every attempt the record covers is shown beside them, so the coverage is held fixed. The phase totals
follow with each re-estimated cost per loop in place of the measured one, everything else as above. The record is of
one pilot run (its meta.json's ``pilot_run``) and loop ids repeat across runs (``pilot-luna-20261009`` shares
``pilot-luna-20261010``'s), so the option is refused unless the record names its pilot run and every finished primary
loop read is of that run; only that run's ledger is read. Without the option none of this is computed and the outputs
are as before.

**Inputs written with loops left out.** A loops.jsonl that ``analysis/loop_summary.py`` wrote as a sensitivity reading
(``--exclude-loops``, ``--exclude-affected``) carries a ``sensitivity`` field on every line. summary.md then opens
with which loops were left out and why, and meta.json records the tags (``inputs_sensitivity``). The measured cost per
loop is over the loops kept; a left-out primary loop that was done is not counted among the pilot loops not finished
yet (its spend is already in the recorded spend), so M1's remainder does not cost it again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from datetime import datetime, timezone
from pathlib import Path

from analysis import contention_rules as cr
from analysis import diag_proposers as dp
from analysis import m1_budget_order as mbo
from bottomless.seeds import REPO_ROOT
from harness import budget, llm
from harness.gitstate import git_state

OUT_ROOT = REPO_ROOT / "results" / "g1-budget"
LF = chr(10)
PRIMARY_MODEL, PRIMARY_TIER = "gpt-6-luna", "flex"
PILOT_LOOPS = 32  # PLAN §12: 24 pilot loops and 8 criterion-3 probes
M1_LEFT = (("second-proposer smoke test, 6 GLM-5.3 loops (PLAN §12)", dp.SECOND, 6),
           ("frontier pilot, 2 gpt-6.1-sol loops (PLAN §6.5)", dp.FRONTIER, 2))
STEP5_CUT = 20  # PLAN §13 descoping step 5: the second-proposer subset from 60 to 40 loops
BOOT_REPS, BOOT_SEED = 2000, 20261011


def read_loops(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows


def primary_loops(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """The done loops of the primary proposer; the ids of its loops not done."""
    mine = [r for r in rows if r.get("model_requested") == PRIMARY_MODEL and r.get("tier") == PRIMARY_TIER]
    return [r for r in mine if r.get("done")], sorted(r["loop_id"] for r in mine if not r.get("done"))


def boot_ci(xs: list[float]) -> tuple[float, float] | None:
    if len(xs) < 2:
        return None
    rng = random.Random(BOOT_SEED)
    ms = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(BOOT_REPS))
    return ms[int(0.025 * BOOT_REPS)], ms[int(0.975 * BOOT_REPS) - 1]


def measured(done: list[dict]) -> dict:
    """Cost per loop (list and billed), pooled and by n."""
    def stat(rs):
        li = [float(r["cost_usd_list"]) for r in rs]
        bi = [float(r["cost_usd_billed_est"]) for r in rs]
        return {"loops": len(rs), "list_mean": statistics.fmean(li) if li else None,
                "list_min": min(li) if li else None, "list_max": max(li) if li else None, "list_ci95": boot_ci(li),
                "billed_mean": statistics.fmean(bi) if bi else None,
                "attempts_mean": statistics.fmean([r["n_calls"] for r in rs]) if rs else None}
    by_n = {n: stat([r for r in done if r["n_val"] == n]) for n in sorted({r["n_val"] for r in done})}
    return {"pooled": stat(done), "by_n": by_n}


def phases(costs: dict[str, dict], meas: dict, recorded_m1: float, pilot_left: int, compute_zero: bool) -> dict:
    """Per phase (low, high) at list and billed; M1 from its recorded spend and what is left."""
    def per_loop(v):
        if v == dp.PRIMARY and meas["pooled"]["list_mean"] is not None:
            return meas["pooled"]["list_mean"], meas["pooled"]["billed_mean"]
        return float(costs[v]["usd_per_loop_list"]), float(costs[v]["usd_per_loop_billed_est"])

    other = {ms: {k: ((0.0, 0.0) if compute_zero and k == "compute" else v) for k, v in items.items()}
             for ms, items in mbo.OTHER.items()}
    out = {}
    for ms in ("M0", "M1", "M2", "M3", "M4"):
        items = []
        if ms == "M1":
            items.append(("recorded M1 spend (costs.csv and unbatched ledgers)", recorded_m1, recorded_m1,
                          recorded_m1, recorded_m1))
            li, bi = per_loop(dp.PRIMARY)
            items.append((f"pilot loops not finished yet: {pilot_left} of {PILOT_LOOPS}, {dp.PRIMARY} (measured)",
                          pilot_left * li, pilot_left * li, pilot_left * bi, pilot_left * bi))
            for item, v, n in M1_LEFT:
                li, bi = per_loop(v)
                items.append((f"{item}, {v} (diagnostic)", n * li, n * li, n * bi, n * bi))
        else:
            for gms, item, v, n in dp.GRID:
                if gms == ms:
                    li, bi = per_loop(v)
                    src = "measured" if v == dp.PRIMARY else "diagnostic"
                    items.append((f"{item}, {v} ({src})", n * li, n * li, n * bi, n * bi))
        for item, (lo, hi) in other.get(ms, {}).items():
            items.append((item, lo, hi, lo, hi))
        out[ms] = {"items": items, "list": (sum(i[1] for i in items), sum(i[2] for i in items)),
                   "billed": (sum(i[3] for i in items), sum(i[4] for i in items)),
                   "cap": budget.MILESTONE_CAPS.get(ms)}
    out["MVP"] = {"list": tuple(sum(out[m]["list"][j] for m in ("M0", "M1", "M2", "M3", "M4")) for j in (0, 1)),
                  "billed": tuple(sum(out[m]["billed"][j] for m in ("M0", "M1", "M2", "M3", "M4")) for j in (0, 1)),
                  "cap": mbo.MVP_CAP}
    return out


# quiet attempts only (--contention) -----------------------------------------------------------------------------------
QUIET_SETS = (("covered", "every attempt in the record (any exposure)"), ("quiet", "quiet: no overlap"),
              ("not_busy", "not busy: share below 0.5 (sensitivity)"))
QUIET_CLASSES = {"covered": cr.CLASSES, **cr.READING_CLASSES}


def attempt_costs(raw_root: Path, run_id: str) -> dict[tuple[str, int], dict]:
    """Per attempt (loop_id, a) of one run: the list and billed $ of its ledger calls (call, call_unknown and
    call_failed rows, each call id once: loop_summary's per-loop cost, by attempt) and how many there are. One run
    only: loop ids repeat across runs, so two runs' calls would add into the same attempts."""
    out: dict[tuple[str, int], dict] = {}
    led = budget.Ledger(Path(raw_root) / run_id / budget.LEDGER, owner=False)
    for c in led.calls.values():
        x = out.setdefault((c["loop_id"], int(c["a"])), {"list": 0.0, "billed": 0.0, "calls": 0})
        x["list"] += float(c.get("cost_usd_list") or 0.0)
        x["billed"] += float(c.get("cost_usd") or 0.0)
        x["calls"] += 1
    return out


def contention_run(rec: cr.Record, done: list[dict]) -> str:
    """The pilot run the record covers, checked against the finished primary loops read: the record must name it
    (meta.json's ``pilot_run``) and every finished loop must be of it, since the record's attempts and the ledger's
    calls are matched to the loops by (loop_id, a) within that one run."""
    label = cr.rel(rec.path)
    run = rec.meta.get("pilot_run")
    if not run:
        raise SystemExit(f"--contention: {label} has no meta.json naming its pilot run")
    runs = sorted({str(r.get("run_id")) for r in done})
    if runs != [run]:
        raise SystemExit(f"--contention: {label} is a record of {run}, but the finished primary loops read are of "
                         f"{', '.join(runs) or 'no run'}; pass {run}'s loops.jsonl alone")
    return run


def cost_stat(rows: list[dict], acost: dict) -> dict:
    """A set of attempts: failures, attempts per K = 100 loop (100 / (1 - failure rate), at most 150), the mean list
    and billed $ per attempt over the attempts with ledger calls, and $ per loop = attempts x $ per attempt."""
    n = len(rows)
    if not n:
        return {"attempts": 0, "loops": 0, "list_per_loop": None, "billed_per_loop": None}
    k = sum(r["status"] != "valid" for r in rows)
    raw = dp.K / (1 - k / n) if k < n else math.inf
    a = min(raw, dp.MAX_ATTEMPTS)
    priced = [acost[(r["loop_id"], r["a"])] for r in rows if (r["loop_id"], r["a"]) in acost]
    li = statistics.fmean(x["list"] for x in priced) if priced else None
    bi = statistics.fmean(x["billed"] for x in priced) if priced else None
    return {"attempts": n, "loops": len({r["loop_id"] for r in rows}), "failed": k, "fail": k / n,
            "attempts_per_loop": a, "capped": raw > dp.MAX_ATTEMPTS, "unpriced": n - len(priced),
            "list_per_attempt": li, "billed_per_attempt": bi,
            "list_per_loop": None if li is None else a * li, "billed_per_loop": None if bi is None else a * bi}


def quiet_costs(rows: list[dict], done: list[dict], acost: dict) -> dict:
    """The primary's cost per loop from the record's attempts of its finished loops, per set (QUIET_SETS), pooled
    and, for the quiet reading, by n."""
    loops = {r["loop_id"] for r in done}
    cls = cr.classes(rows)
    att = [r for r in rows if r["loop_id"] in loops]
    sets = {k: [r for r in att if cls[(r["loop_id"], r["a"])] in QUIET_CLASSES[k]] for k, _ in QUIET_SETS}
    ns = sorted({r["n_val"] for r in att if r["n_val"] is not None})
    return {"loops": len(loops), "rows": len(rows), "rows_of_other_loops": len(rows) - len(att),
            "done_loops_not_in_record": sorted(loops - {r["loop_id"] for r in rows}),
            "classes": {c: sum(cls[(r["loop_id"], r["a"])] == c for r in att) for c in cr.CLASSES},
            "sets": {k: cost_stat(v, acost) for k, v in sets.items()},
            "quiet_by_n": {n: cost_stat([r for r in sets["quiet"] if r["n_val"] == n], acost) for n in ns}}


def quiet_phases(costs: dict, q: dict, recorded_m1: float, pilot_left: int) -> dict:
    """The phase totals with each set's cost per loop in place of the measured one, PLAN §13's compute lines and
    compute at $0."""
    out = {}
    for k, _ in QUIET_SETS:
        s = q["sets"][k]
        if s["list_per_loop"] is None:
            continue
        m = {"pooled": {"list_mean": s["list_per_loop"], "billed_mean": s["billed_per_loop"]}}
        out[k] = {"plan": phases(costs, m, recorded_m1, pilot_left, compute_zero=False),
                  "zero": phases(costs, m, recorded_m1, pilot_left, compute_zero=True)}
    return out


def quiet_section(q: dict, qph: dict, meas: dict, ph_plan: dict, ph_zero: dict, rec: dict) -> list[str]:
    """summary.md's section for --contention."""
    labels = dict(QUIET_SETS)
    cov = f", coverage to {rec['coverage_end_utc']}" if rec.get("coverage_end_utc") else ""
    bad = (" **Its SHA256 differs from the one the record's meta.json holds.**"
           if rec.get("csv_matches_meta") is False else "")
    pm = meas["pooled"]
    L = ["## Quiet attempts only: the primary's cost per loop without Claude's load (sensitivity)", "",
         f"Exploratory, not pre-registered ({cr.DECISION}). Contention record `{rec['path']}` (SHA256 "
         f"{rec['sha256'][:12]}{cov}).{bad} An attempt is *quiet* when none of Claude's commands overlapped its "
         "container phase (overlap share 0), or when it had no container phase (a reply that failed before training: "
         f"{cr.QUIET_DECIDED}); "
         "*not busy* adds those with some overlap but a share below 0.5. $ per attempt: its ledger calls (list and "
         "billed); attempts per loop = 100 / (1 - failure rate), at most 150; $ per loop = attempts x $ per attempt. "
         f"Only attempts of the {q['loops']} finished primary loops count; *every attempt in the record* uses the same "
         "formula with any exposure, so comparing with it holds the coverage fixed. Beside them, the measured mean "
         f"over finished loops: {d(pm['list_mean'], 4)} at list.", ""]
    cl = q["classes"]
    L.append(f"The record's attempts of those loops: quiet {cl['quiet']}, some overlap below 0.5 {cl['low']}, busy "
             f"{cl['busy']}, exposure unknown (in no reading) {cl['unknown']}; rows of other loops "
             f"{q['rows_of_other_loops']}" + (f"; finished loops with no row in the record (none of their attempts "
                                              f"count): {len(q['done_loops_not_in_record'])}"
                                              if q["done_loops_not_in_record"] else "") + ".")
    L += ["", "| set | attempts | loops | failure rate | attempts per loop | list per attempt | list per loop | "
              "billed per loop | attempts without ledger calls |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def srow(label: str, s: dict) -> str:
        if not s["attempts"]:
            return f"| {label} | 0 | — | — | — | — | — | — | — |"
        return (f"| {label} | {s['attempts']:,} | {s['loops']} | {s['failed']}/{s['attempts']} = {s['fail']:.3f} | "
                f"{s['attempts_per_loop']:.1f}" + (" (capped)" if s["capped"] else "") +
                f" | {d(s['list_per_attempt'], 5)} | {d(s['list_per_loop'], 4)} | {d(s['billed_per_loop'], 4)} | "
                f"{s['unpriced']} |")
    L += [srow(labels[k], q["sets"][k]) for k, _ in QUIET_SETS]
    L += [srow(f"quiet, n = {n:,}", s) for n, s in q["quiet_by_n"].items()]
    keys = [k for k, _ in QUIET_SETS if k in qph]
    for title, base, which in (("PLAN §13's compute lines", ph_plan, "plan"), ("compute at $0", ph_zero, "zero")):
        L += ["", f"Phase totals at list, {title}: measured cost per loop (as above) beside each re-estimate.", "",
              "| phase | measured | " + " | ".join(labels[k] for k in keys) + " | cap |",
              "|---|---:|" + "---:|" * len(keys) + "---:|"]
        for ms in ("M0", "M1", "M2", "M3", "M4", "MVP"):
            L.append(f"| {ms} | {rng(base[ms]['list'])} | " + " | ".join(rng(qph[k][which][ms]["list"]) for k in keys)
                     + f" | {d(base[ms]['cap'], 0)} |")
    L += ["", "What this does not show: quiet and busy attempts differ in when they ran (hour, loop phase), so the "
              "quiet rate is not stratified like the record's own comparison; the record marks only Claude's commands, "
              "not other load; a time-out under load changed its loop's later path, which quiet attempts keep; attempts "
              "committed after the record's coverage ended, or of unknown exposure, are in no reading; whether the load "
              "also changed the $ per attempt (through the failures shown in later prompts, say) is not separated."]
    return L


# inputs written with loops left out -----------------------------------------------------------------------------------
def upstream_left_out(tags: list[dict]) -> list[dict]:
    """The loops the input loops.jsonl files were written without (loop_summary's ``sensitivity`` tags), each once
    by (run_id, loop_id), in order."""
    out, seen = [], set()
    for t in tags:
        for y in t.get("left_out") or []:
            key = (y.get("run_id"), y.get("loop_id"))
            if key not in seen:
                seen.add(key)
                out.append(y)
    return out


def left_out_done_primary(left: list[dict]) -> list[dict]:
    """The left-out loops that were done and are the primary's (model and tier): finished, their spend recorded."""
    return [y for y in left if y.get("done") and y.get("model_requested") == PRIMARY_MODEL
            and y.get("tier") == PRIMARY_TIER]


def upstream_section(tags: list[dict], left: list[dict], left_done: list[dict]) -> list[str]:
    """summary.md's opening note for inputs written with loops left out; nothing without them."""
    if not tags:
        return []
    L = [f"**Sensitivity reading: the --loops files were written by `analysis/loop_summary.py` with {len(left)} "
         "loop(s) left out** (" + "; ".join(sorted({str(t.get("what")) for t in tags})) + "). The measured cost per "
         f"loop is over the loops kept. {len(left_done)} of the left-out loops were finished primary loops: they are "
         "not counted among the pilot loops not finished yet, since their spend is in the recorded spend."]
    L += [f"- Left out: `{y.get('run_id')}/{y.get('loop_id')}`" + ("" if y.get("done") else " (not done)")
          + f": {y.get('why')}." for y in left]
    return L + [""]


def d(x, n=2) -> str:
    return "—" if x is None else f"${x:,.{n}f}"


def rng(t, n=2) -> str:
    return d(t[0], n) if abs(t[0] - t[1]) < 1e-9 else f"{d(t[0], n)}-{d(t[1], n)}"


def phase_table(ph: dict) -> list[str]:
    L = ["| phase | list | billed | cap | list over cap? |", "|---|---:|---:|---:|---|"]
    for ms in ("M0", "M1", "M2", "M3", "M4", "MVP"):
        p = ph[ms]
        over = "—" if p["cap"] is None else ("yes" if p["list"][0] > p["cap"] else
                                             ("at the high end" if p["list"][1] > p["cap"] else "no"))
        L.append(f"| {ms} | {rng(p['list'])} | {rng(p['billed'])} | {d(p['cap'], 0)} | {over} |")
    return L


def render(run_id, meas, not_done, costs, spend, ph_plan, ph_zero, inputs, quiet: list[str] | None = None,
           upstream: list[str] | None = None) -> str:
    pm, prim = meas["pooled"], costs[dp.PRIMARY]
    glm = costs[dp.SECOND]
    L = [f"# G1 budget re-plan: {run_id}", "",
         "Generated by `analysis/g1_budget.py`; do not edit by hand. PLANNING ARITHMETIC: no result, not "
         "pre-registered. 'List' is what the caps count (each costs.csv row at the larger of list and billed); "
         "'billed' is the providers' own cost.", "",
         "## Headline", "",
         f"- **The primary proposer's measured cost per K = 100 loop:** {d(pm['list_mean'], 4)} at list "
         f"({pm['loops']} finished pilot loops; range {d(pm['list_min'], 4)}-{d(pm['list_max'], 4)}; bootstrap 95% "
         + (f"{d(pm['list_ci95'][0], 4)}-{d(pm['list_ci95'][1], 4)}" if pm["list_ci95"] else "—")
         + f"), against the diagnostic's {d(float(prim['usd_per_loop_list']), 4)}.",
         f"- **Recorded spend:** {d(spend.total, 4)} in all (costs.csv {d(spend.costs_csv, 4)} + unbatched ledgers "
         f"{d(spend.unbatched, 4)}); M1 {d(spend.milestone, 4)}.",
         f"- **MVP total at list:** {rng(ph_plan['MVP']['list'])} with PLAN §13's compute lines, "
         f"{rng(ph_zero['MVP']['list'])} with compute at $0; the cap is {d(mbo.MVP_CAP, 0)}.",
         f"- **M3 at list:** {rng(ph_plan['M3']['list'])} ({rng(ph_zero['M3']['list'])} with compute at $0) against "
         f"its {d(budget.MILESTONE_CAPS['M3'], 0)} cap. The 60 GLM-5.3 loops are "
         f"{d(60 * float(glm['usd_per_loop_list']))} of it at the diagnostic's cost (no GLM-5.3 loop has run). "
         f"Descoping step 5 (40 loops) saves {d(STEP5_CUT * float(glm['usd_per_loop_list']))} at list.", "",
         "## The primary proposer's cost per loop, measured", "",
         "| n | loops | list, mean | list, range | list, bootstrap 95% | billed, mean | attempts per loop |",
         "|---|---:|---:|---|---|---:|---:|"]
    for n, s in [("pooled", pm), *meas["by_n"].items()]:
        ci = f"{d(s['list_ci95'][0], 4)}-{d(s['list_ci95'][1], 4)}" if s["list_ci95"] else "—"
        L.append(f"| {n} | {s['loops']} | {d(s['list_mean'], 4)} | {d(s['list_min'], 4)}-{d(s['list_max'], 4)} | "
                 f"{ci} | {d(s['billed_mean'], 4)} | {s['attempts_mean']:.1f} |" if s["loops"] else
                 f"| {n} | 0 | — | — | — | — | — |")
    L += ["", f"Pilot loops of the primary not done yet (not used): {len(not_done)}.", "",
          "## The diagnostic's cost per loop (one-step replies; `results/diag/diag-20261007/proposers.csv`)", "",
          "| variant | setting | failure rate | attempts per loop | list per loop | billed per loop |",
          "|---|---|---:|---:|---:|---:|"]
    for v in (dp.PRIMARY, dp.SECOND, dp.FRONTIER):
        c = costs[v]
        L.append(f"| {v} | {c['setting']} | {float(c['failure_rate']):.3f} | {float(c['attempts_per_loop']):.1f} | "
                 f"{d(float(c['usd_per_loop_list']), 4)} | {d(float(c['usd_per_loop_billed_est']), 4)} |")
    for title, ph in (("Phase totals, PLAN §13's compute lines", ph_plan), ("Phase totals, compute at $0", ph_zero)):
        L += ["", f"## {title}", ""] + phase_table(ph) + ["", "Items:", ""]
        for ms in ("M0", "M1", "M2", "M3", "M4"):
            for item, lo, hi, blo, bhi in ph[ms]["items"]:
                L.append(f"- {ms}: {item}: list {rng((lo, hi))}, billed {rng((blo, bhi))}")
    if quiet:
        L += [""] + quiet
    L += ["", "## Inputs", "", "| file | SHA256 (12) |", "|---|---|"]
    L += [f"| `{k}` | {v[:12]} |" for k, v in inputs.items()]
    L += ["", "## What this does not show", "",
          "- GLM-5.3 and gpt-6.1-sol have run no loop; their figures are the diagnostic's one-step rates.",
          "- The measured cost is the pilot's (4 instances, n = 200, 2,000 and 20,000, K = 100, F1). Other arms (F0, "
          "F3, D2, K = 300) carry the plan's loop-equivalents at this rate; their prompts and failure rates may differ.",
          "- OTHER's items (Occam, judge, tagger, best-of-N) are PLAN §13's estimates, not measured.", ""]
    if upstream:
        i = L.index("## Headline")
        L[i:i] = upstream
    return LF.join(L)


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", action="append", required=True, type=Path)
    ap.add_argument("--raw-root", type=Path, default=budget.RAW_ROOT, help="the loops' raw root (ledgers)")
    ap.add_argument("--costs-csv", type=Path, default=llm.COSTS_CSV)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--contention", type=Path, default=None, metavar="ATTEMPTS_CSV",
                    help="a contention record's attempts.csv: adds the cost per loop from quiet attempts only")
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    paths = [p if p.is_absolute() else REPO_ROOT / p for p in a.loops]
    rows = read_loops(paths)
    tags = cr.upstream_tags(rows)  # inputs loop_summary wrote with loops left out
    left = upstream_left_out(tags)
    left_done = left_out_done_primary(left)
    done, not_done = primary_loops(rows)
    meas = measured(done)
    costs = mbo.per_loop_costs()
    spend = budget.spend_summary(a.raw_root, "M1", a.costs_csv)
    if spend.lost_batches:
        raise SystemExit(budget.lost_message(spend.lost_batches))
    pilot_left = max(0, PILOT_LOOPS - len(done) - len(left_done))
    ph_plan = phases(costs, meas, spend.milestone, pilot_left, compute_zero=False)
    ph_zero = phases(costs, meas, spend.milestone, pilot_left, compute_zero=True)
    quiet = None
    if a.contention is not None:
        try:
            rec = cr.read_record(a.contention)
        except (cr.SelectionError, OSError) as e:
            raise SystemExit(f"--contention: {e}") from None
        q = quiet_costs(rec.rows, done, attempt_costs(a.raw_root, contention_run(rec, done)))
        qph = quiet_phases(costs, q, spend.milestone, pilot_left)
        quiet = {"record": {"path": cr.rel(rec.path), "sha256": rec.sha256, **rec.meta}, "costs": q,
                 "phases": qph}

    def rel(p):
        p = Path(p).resolve()
        return p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else p.as_posix()
    inputs = {rel(p): sha256(p) for p in [*paths, mbo.PROPOSERS_CSV, a.costs_csv]}
    if quiet is not None:
        inputs[quiet["record"]["path"]] = quiet["record"]["sha256"]
    out = a.out or OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    qlines = None if quiet is None else quiet_section(quiet["costs"], quiet["phases"], meas, ph_plan, ph_zero,
                                                      quiet["record"])
    (out / "summary.md").write_text(render(a.run_id, meas, not_done, costs, spend, ph_plan, ph_zero, inputs, qlines,
                                           upstream_section(tags, left, left_done)),
                                    encoding="utf-8", newline=LF)
    gs = git_state()
    meta = {"experiment": "g1-budget", "run_id": a.run_id, "git_commit": gs["git_commit"],
            "git_dirty": gs["git_dirty_tracked"], "git_untracked_code": gs["git_untracked_code"],
            "prereg_version": None, "inputs": inputs, "raw_root": rel(a.raw_root),
            "spend": {"costs_csv_usd": spend.costs_csv, "costs_csv_M1_usd": spend.costs_csv_milestone,
                      "unbatched_usd": spend.unbatched, "unbatched_M1_usd": spend.unbatched_milestone},
            "measured": meas, "pilot_loops_not_done": not_done,
            "phases": {"plan_compute": ph_plan, "compute_zero": ph_zero},
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "completed"}
    if quiet is not None:
        meta["contention"] = {"what": f"quiet attempts only: exploratory, not pre-registered ({cr.DECISION})",
                              "classes_rule": "analysis/contention_rules.py", **quiet}
    if tags:
        meta["inputs_sensitivity"] = tags
        meta["pilot_loops_left_out_done"] = [f"{y.get('run_id')}/{y.get('loop_id')}" for y in left_done]
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=list) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
