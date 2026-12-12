r"""The 285H's timing rounds for G1: 6 containers at once beside 3 and 8 on the same day (docs/h285-g1-runs.md §2).

Run A of the brief. It reads only committed timing runs under results/timing/ (``analysis/timing.py --sandbox``):
- the 285H on day D (--date): ``timing-D-h285-sbx3-{a,b,c}``, ``timing-D-h285-sbx6-{a..f}``,
  ``timing-D-h285-sbx8-{a..h}``;
- the N100 on the current image and launch code: ``timing-20261009-n100-sbx3-{a,b,c}``;
- for reference, the calibration's 285H rounds ``timing-20261010-h285-sbx3-*`` and ``timing-20261010-h285-sbx8-*``.

Every number is computed as analysis/machine_calibration.py computes its 8-container table, with that script's own
functions (``timing_groups``, ``load_timing_run``, ``combine_group``, ``ratio``, the ``Reader`` that hashes each input,
the number format; nothing in it changes): per (model, step), each process's median of its back-to-back repeats, then
the median over the round's processes, of the whole call, the compute inside the container (``inner_seconds``) and the
overhead (call minus inner). From these: 6 over 3 and 8 over 3 on day D (call and inner) beside the calibration's 8
over 3; each round over the N100's 3-at-once round (call, inner, overhead); and per ratio its median and range over
the steps.

Into --out (default results/machine-calibration/g1-timing-D-h285/) it writes summary.md (byte-identical on a rerun of
the same inputs) and meta.json (commit, both git flags, each input's path and SHA256, the time it ran); it refuses an
--out that holds a summary.md or meta.json another script wrote. It never queries the machine: the one process it
starts is git, which reads the repository. A round with no run gives "not run" lines.

    uv run python analysis/h285_g1_timing.py [--date YYYYMMDD] [--out DIR] [--repo-root DIR]

Quantiles are numpy's ``quantile(method="linear")`` (Hyndman-Fan type 7). Exploratory: no hypothesis is tested.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from analysis import machine_calibration as mc

REPO_ROOT = mc.REPO_ROOT
LF = mc.LF
DEFAULT_DATE = "20261011"
DATE_RE = re.compile(r"\d{8}")
OUT_FMT = "results/machine-calibration/g1-timing-{date}-h285"
DAY = ("d3", "d6", "d8")  # day D's rounds, in the order the brief runs them
MEASURES = (("call", "seconds"), ("inner", "inner"), ("overhead", "overhead"))  # (name, combine_group field)
WORDS = {"call": "the whole call", "inner": "the compute inside the container", "overhead": "the overhead"}


def rounds(date: str) -> list[mc.TGroup]:
    """The rounds compared. Day D's 3 and 8 are machine_calibration's timing_groups under the prefix timing-D-h285,
    with a 6-container group beside them under the same prefix; the N100's and the calibration's are its groups as
    they are."""
    prefix = f"timing-{date}-h285"
    day = {g.key: g for g in mc.timing_groups(prefix)}
    cal = {g.key: g for g in mc.timing_groups(mc.H285_TIMING_PREFIX)}
    six = mc.TGroup("d6", "285H", "sandbox", 6, tuple(f"{prefix}-sbx6-{c}" for c in "abcdef"), "")
    gs = [day["h285-sbx-3"]._replace(key="d3"), six, day["h285-sbx-8"]._replace(key="d8"),
          cal["n100-sbx-3-current"]._replace(key="n100"), cal["h285-sbx-3"]._replace(key="cal3"),
          cal["h285-sbx-8"]._replace(key="cal8")]
    names = {"d3": "285H, 3 at once", "d6": "285H, 6 at once", "d8": "285H, 8 at once",
             "n100": "N100, 3 at once, current image and launch code", "cal3": "285H calibration, 3 at once",
             "cal8": "285H calibration, 8 at once"}
    return [g._replace(note=f"{names[g.key]} (`{g.runs[0].rsplit('-', 1)[0]}-*`)") for g in gs]


# ------------------------------------------------------------------------------------------------------- the inputs
def load(date: str, repo_root: Path = REPO_ROOT, out: Path | None = None) -> dict:
    """Every round's runs (absent ones not present), their sessions' finish events, and the combined medians."""
    repo_root = Path(repo_root)
    out = Path(out) if out else repo_root / OUT_FMT.format(date=date)
    rd = mc.Reader(repo_root, out)
    troot = repo_root / mc.TIMING_DIR
    T = {}
    for g in rounds(date):
        runs = [mc.load_timing_run(rd, troot, rid, g.kind) for rid in g.runs]
        for r in runs:  # load_timing_run keeps the start sessions; the finish events give each run's end
            sess = (rd.jsonl(troot / r["run_id"] / "sessions.jsonl") or []) if r["present"] else []
            r["finishes"] = [s for s in sess if s.get("event") == "finish"]
        T[g.key] = {"group": g, "runs": runs, "combined": mc.combine_group(runs)}
    return {"reader": rd, "date": date, "out": out, "rounds": T}


def ran(T: dict, key: str) -> bool:
    return any(r["present"] for r in T[key]["runs"])


def tval(T: dict, key: str, k: tuple, fld: str):
    c = T[key]["combined"].get(k)
    return None if c is None else c[fld]


def run_span(r: dict) -> dict:
    """A run's first start (its kept start sessions) and its last finish among those sessions; the sessions with no
    finish event."""
    ids = [s.get("session") for s in r["sessions"]]
    fins = [s for s in r["finishes"] if s.get("session") in ids]
    done = {s.get("session") for s in fins}
    return {"start": min((mc.utc(s["utc"]) for s in r["sessions"] if s.get("utc")), default=None),
            "end": max((mc.utc(s["utc"]) for s in fins if s.get("utc")), default=None),
            "unfinished": [i for i in ids if i not in done]}


def round_info(t: dict) -> dict:
    """A round's present runs, sessions (workers recorded, images, commits, dirty flags), time span and start
    spread."""
    g = t["group"]
    pres = [r for r in t["runs"] if r["present"]]
    spans = {r["run_id"]: run_span(r) for r in pres}
    sess = [s for r in pres for s in r["sessions"]]
    starts = [x["start"] for x in spans.values() if x["start"] is not None]
    ends = [x["end"] for x in spans.values() if x["end"] is not None]
    return {"present": pres, "sessions": sess,
            "workers": sorted({str(s.get("workers")) for s in sess}),
            "wrong_workers": sorted(r["run_id"] for r in pres
                                    if any(s.get("workers") != g.workers for s in r["sessions"])),
            "no_session": sorted(r["run_id"] for r in pres if not r["sessions"]),
            "unfinished": sorted(rid for rid, x in spans.items() if x["unfinished"]),
            "images": sorted({str(s.get("image_id")) for s in sess}),
            "commits": sorted({str(s.get("git_commit"))[:7] for s in sess}),
            "dirty": sum(1 for s in sess if s.get("git_dirty")),
            "start": min(starts, default=None), "end": max(ends, default=None),
            "spread_s": (max(starts) - min(starts)).total_seconds() if starts else None}


# ------------------------------------------------------------------------------------------------------- the ratios
def series(T: dict, keys: list[tuple]) -> list[tuple[str, tuple[str, str], list[float]]]:
    """(label, (numerator round, denominator round), the per-step ratios where both sides have a value)."""
    out = []

    def vals(num, den, fld):
        return [x for x in (mc.ratio(tval(T, num, k, fld), tval(T, den, k, fld)) for k in keys) if x is not None]
    for num, den, tag in (("d6", "d3", "6 / 3, same day"), ("d8", "d3", "8 / 3, same day"),
                          ("cal8", "cal3", "8 / 3, calibration")):
        for name, fld in MEASURES[:2]:
            out.append((f"{name}, {tag}", (num, den), vals(num, den, fld)))
    for name, fld in MEASURES:
        for num in DAY:
            out.append((f"{name}, {T[num]['group'].workers} at once / N100", (num, "n100"), vals(num, "n100", fld)))
    return out


def med_range(vals: list[float]) -> str:
    s = mc.stats(vals)
    if s is None:
        return "no step with a value on both sides"
    return (f"median {mc.f(s['median'])} over {s['n']} {mc._plural(s['n'], 'step', 'steps')} "
            f"(steps range from {mc.f(s['min'])} to {mc.f(s['max'])})")


# ---------------------------------------------------------------------------------------------------- the summary
RUN_DATE_RE = re.compile(r"timing-(\d{8})-")


def _utc_days(d: dict) -> list[str]:
    """The rounds whose UTC dates (first start, last end) differ from the date in their run ids, with those dates."""
    out = []
    for t in d["rounds"].values():
        x, m = round_info(t), RUN_DATE_RE.match(t["group"].runs[0])
        if not m or x["start"] is None:
            continue
        days = sorted({y.strftime("%Y-%m-%d") for y in (x["start"], x["end"]) if y is not None})
        if any(day.replace("-", "") != m[1] for day in days):
            out.append(f"{t['group'].note} ran on {' and '.join(days)} by UTC")
    return out


def s_head(d: dict) -> list[str]:
    other = _utc_days(d)
    return [f"# The 285H's timing rounds for G1: 6 containers at once beside 3 and 8 (day {d['date']})", "",
            "Generated by `analysis/h285_g1_timing.py` from committed files; do not edit by hand. Exploratory "
            "(docs/h285-g1-runs.md §2, Run A): no hypothesis is tested.", "",
            "The timing suite (`analysis/timing.py --sandbox`) runs its models through the train and predict "
            "containers on one card, and each process times every step back to back and keeps the median. A round is "
            "several such processes started at once. For each step a round's value is the median over its processes, "
            "computed as `analysis/machine_calibration.py` computes its 8-container table: the whole call, the compute "
            "inside the container (`inner_seconds`) and the per-container overhead (call minus inner). A ratio above 1 "
            "means slower than the round it is divided by. Quantiles: numpy `quantile(method=\"linear\")` (type 7).",
            "",
            f"\"Day {d['date']}\" and \"same day\" mean the date in the run ids (`timing-{d['date']}-h285-*`), not the "
            "UTC date" + (": " + "; ".join(other) if other else "") + ".",
            "",
            "This summary chooses nothing: the slot count and the factor the time limits are scaled by are for the "
            "researcher at G1 (docs/h285-g1-runs.md §5).", ""]


def s_brief(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    S = {lab: (need, v) for lab, need, v in series(T, keys)}
    L = ["## In brief", ""]

    def both(tag: str, need: tuple[str, str]) -> str:
        miss = [T[k]["group"].note for k in need if not ran(T, k)]
        if miss:
            return "not run: " + ", ".join(miss)
        return (f"the whole call {med_range(S[f'call, {tag}'][1])}; the compute inside the container "
                f"{med_range(S[f'inner, {tag}'][1])}")
    L += [f"- 6 at once over 3 at once, same day: {both('6 / 3, same day', ('d6', 'd3'))}.",
          f"- 8 at once over 3 at once, same day: {both('8 / 3, same day', ('d8', 'd3'))}.",
          f"- The calibration's 8 over 3, for reference: {both('8 / 3, calibration', ('cal8', 'cal3'))}."]
    if not ran(T, "n100"):
        L.append(f"- Against the N100: not run: {T['n100']['group'].note}.")
    else:
        for name, _ in MEASURES:
            parts = []
            for k in DAY:
                s = mc.stats(S[f"{name}, {T[k]['group'].workers} at once / N100"][1])
                parts.append(f"{T[k]['group'].workers} at once " + ("not run" if not ran(T, k) else
                                                                   mc.f(s["median"]) if s else "-"))
            L.append(f"- 285H time over the N100's at 3 at once (below 1 = the 285H is faster), {WORDS[name]} (the "
                     "median over the steps): " + ", ".join(parts) + ".")
    return L + ["", "Each step's ratio is in sections 2 and 3; the medians and ranges over the steps in section 4.", ""]


def s_runs(d: dict) -> list[str]:
    T = d["rounds"]
    L = ["## Runs", "",
         "| round | runs present | sessions (workers recorded) | image (sessions) | commit (sessions) | "
         "dirty sessions | first start (UTC) | last end (UTC) | start spread (s) |",
         "|---|---|---|---|---|---:|---|---|---:|"]
    info = {k: round_info(t) for k, t in T.items()}
    for k, t in T.items():
        g, x = t["group"], info[k]
        if not x["present"]:
            L.append(f"| {g.note} | 0 of {len(g.runs)} (not run) | | | | | | | |")
            continue
        L.append(f"| {g.note} | {len(x['present'])} of {len(g.runs)} | {len(x['sessions'])} "
                 f"({', '.join(x['workers']) or '-'}) | {', '.join(i[:15] for i in x['images']) or '-'} | "
                 f"{', '.join(x['commits']) or '-'} | {x['dirty']} | {mc.hhmm(x['start'])} | {mc.hhmm(x['end'])} | "
                 f"{mc.f(x['spread_s'], 1)} |")
    absent = [r["run_id"] for t in T.values() for r in t["runs"] if not r["present"]]
    partial = [t["group"].note for k, t in T.items()
               if info[k]["present"] and len(info[k]["present"]) < len(t["group"].runs)]
    L += ["", "The start spread is the time between the first and the last process's first start in the round; the "
          "brief starts every process of a round at once. Sessions are those `machine_calibration.load_timing_run` "
          "keeps (sandbox starts); the last end is the last `finish` event among them.", ""]
    wrong = [f"`{rid}`" for k in T for rid in info[k]["wrong_workers"]]
    nosess = [f"`{rid}`" for k in T for rid in info[k]["no_session"]]
    unfin = [f"`{rid}`" for k in T for rid in info[k]["unfinished"]]
    imgs = sorted({i for x in info.values() for i in x["images"]})
    day = [(k, info[k]) for k in DAY if info[k]["start"] is not None and info[k]["end"] is not None]
    overlap = [f"{T[a]['group'].note} and {T[b]['group'].note}" for i, (a, x) in enumerate(day) for b, y in day[i + 1:]
               if x["start"] < y["end"] and y["start"] < x["end"]]
    L += ["Checks:",
          "- Runs not present: " + (", ".join(f"`{r}`" for r in absent) or "none") + ".",
          "- Rounds with only some of their runs: " + ("; ".join(partial) or "none") + ".",
          "- Workers recorded differing from the round's count: " + (", ".join(wrong) or "none") + ".",
          "- Runs with records but no sandbox start session: " + (", ".join(nosess) or "none") + ".",
          "- Runs with a start session but no finish event for it: " + (", ".join(unfin) or "none") + ".",
          f"- Day {d['date']}'s rounds overlapping in time: " + ("; ".join(overlap) or "none") + ".",
          "- Images recorded across all rounds: " + (", ".join(f"`{i}`" for i in imgs) or "none") + "."]
    same = [k for k in ("d3", "d8") if T[k]["group"].runs == T["cal" + k[1]]["group"].runs]
    if same:
        L.append(f"- Day {d['date']}'s " + " and ".join(f"{T[k]['group'].workers}-container" for k in same)
                 + " rounds are the calibration's own runs, so the same-day and calibration ratios coincide.")
    return L + [""]


REFERENCE = ("n100", "cal3", "cal8")  # the rounds every day-D ratio is set against
SHORT_INNER_S = 0.1  # inner_seconds is printed to 1 ms (harness/entry.py, %.3f): over 1% of a step shorter than this


def _seconds_table(T: dict, keys: list[tuple], rounds_: tuple[str, ...], heads: tuple[str, ...]) -> list[str]:
    L = [f"{T[k]['group'].note}: not run." for k in rounds_ if not ran(T, k)]
    L += ([""] if L else [])
    L += ["| model | step | " + " | ".join(f"{h}: {m}" for h in heads for m, _ in MEASURES) + " |",
          "|---|---|" + "---:|" * (3 * len(rounds_))]
    for k in keys:
        L.append(f"| {k[1]} | {k[2]} | "
                 + " | ".join(mc.f(tval(T, r, k, fld)) for r in rounds_ for _, fld in MEASURES) + " |")
    if not keys:
        L.append("| not available |" + " |" * (1 + 3 * len(rounds_)))
    return L + [""]


def s_seconds(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    L = ["## 1. Median seconds per round", "",
         "Per step, the median over the round's processes of each process's median seconds: the whole call, the "
         "compute inside the container (inner) and the overhead (call minus inner). Every ratio below is a quotient "
         "of two of these.", "", f"Day {d['date']}:", ""]
    L += _seconds_table(T, keys, DAY, ("3", "6", "8"))
    L += ["The rounds the ratios are set against: the N100 at 3 at once on the current image and launch code, and "
          "the calibration's 285H rounds at 3 and 8 at once:", ""]
    return L + _seconds_table(T, keys, REFERENCE, ("N100 3", "calibration 3", "calibration 8"))


def s_same_day(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    L = ["## 2. Same day: 6 and 8 at once over 3 at once", "",
         "Each round's median over the 3-at-once round's, per step, beside the calibration's 8 over 3.", ""]
    miss = [T[k]["group"].note for k in ("d3", "d6", "d8", "cal3", "cal8") if not ran(T, k)]
    L += ([f"Not run: {'; '.join(miss)}.", ""] if miss else [])
    L += ["| model | step | call 6 / 3 | inner 6 / 3 | call 8 / 3 | inner 8 / 3 | calibration call 8 / 3 | "
          "calibration inner 8 / 3 |", "|---|---|" + "---:|" * 6]
    for k in keys:
        cells = [mc.ratio(tval(T, num, k, fld), tval(T, den, k, fld))
                 for num, den in (("d6", "d3"), ("d8", "d3"), ("cal8", "cal3")) for _, fld in MEASURES[:2]]
        L.append(f"| {k[1]} | {k[2]} | " + " | ".join(mc.f(x) for x in cells) + " |")
    if not keys:
        L.append("| not available |" + " |" * 7)
    return L + [""]


def s_n100(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    L = ["## 3. Each round over the N100", "",
         "Each of day " + d["date"] + "'s rounds over the N100's 3-at-once round on the current image and launch code "
         "(`timing-20261009-n100-sbx3-*`), per step, for the whole call, the compute inside the container and the "
         "overhead. The N100 column is its median seconds.", ""]
    miss = [T[k]["group"].note for k in ("n100", *DAY) if not ran(T, k)]
    L += ([f"Not run: {'; '.join(miss)}.", ""] if miss else [])
    for name, fld in MEASURES:
        L += [f"{name.capitalize()}:", "", "| model | step | N100 (s) | 3 at once / N100 | 6 at once / N100 | "
              "8 at once / N100 |", "|---|---|---:|---:|---:|---:|"]
        for k in keys:
            n = tval(T, "n100", k, fld)
            L.append(f"| {k[1]} | {k[2]} | {mc.f(n)} | "
                     + " | ".join(mc.f(mc.ratio(tval(T, r, k, fld), n)) for r in DAY) + " |")
        if not keys:
            L.append("| not available | | | | | |")
        L.append("")
    return L


def s_pooled(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    L = ["## 4. Over the steps", "",
         "Each ratio's median, lowest and highest value over the steps with a value on both sides.", "",
         "| ratio | steps | median | min | max |", "|---|---:|---:|---:|---:|"]
    for lab, need, vals in series(T, keys):
        if not all(ran(T, k) for k in need):
            L.append(f"| {lab} | not run | | | |")
            continue
        s = mc.stats(vals)
        L.append(f"| {lab} | 0 | - | - | - |" if s is None else
                 f"| {lab} | {s['n']} | {mc.f(s['median'])} | {mc.f(s['min'])} | {mc.f(s['max'])} |")
    return L + [""]


def s_limits(d: dict, keys: list[tuple]) -> list[str]:
    T = d["rounds"]
    calls = [x for r in DAY for k in keys if (x := tval(T, r, k, "seconds")) is not None]
    inner = [x for r in DAY for k in keys if (x := tval(T, r, k, "inner")) is not None]
    span = (f" In day {d['date']}'s rounds a step's whole call took {mc.f(min(calls))} to {mc.f(max(calls))} s and its "
            f"compute inside the container {mc.f(min(inner))} to {mc.f(max(inner))} s." if calls and inner else "")
    same8 = T["d8"]["group"].runs == T["cal8"]["group"].runs
    repeat = ("the calibration's 8-container round is this day's own, so there is no repeat" if same8 else
              "the calibration's 8 over 3 beside the same-day one is the only repeat")
    every = ("d3", "d6", "d8", *REFERENCE)
    low = {k: min(v) for k in keys if (v := [x for r in every if (x := tval(T, r, k, "inner")) is not None])}
    short = sorted((k for k, x in low.items() if x < SHORT_INNER_S), key=lambda k: (low[k], k))
    base = next((r for r in ("d3", "cal3") if ran(T, r)), None)
    longest = max((k for k in keys if tval(T, base, k, "inner") is not None),
                  key=lambda k: (tval(T, base, k, "inner"), k), default=None) if base else None
    precision = []
    if short:
        least = min(low[k] for k in short)
        precision = [
            "- The compute inside the container to better than a few percent for the shortest steps (a "
            f"{mc.f(least)} s inner median printed to 1 ms carries up to about ±{100 * 0.0005 / least:.0f}%). "
            "`inner_seconds` is the entry point's own timer printed to 1 ms (`harness/entry.py`, `%.3f`), so a step "
            "that computes for tens of milliseconds carries several percent of rounding in its inner ratios, and such "
            "steps can set the ends of the inner ranges in section 4 and In brief. Steps whose inner median is under "
            f"{SHORT_INNER_S:g} s in some round (its lowest in brackets): "
            + ", ".join(f"{k[1]} {k[2]} ({mc.f(low[k])} s)" for k in short) + "."
            + (f" The step least affected is the one with the longest compute, {longest[1]} {longest[2]} "
               f"({mc.f(tval(T, base, longest, 'inner'))} s inside the container in "
               f"{T[base]['group'].note.split(' (')[0]})." if longest else "")]
    return ["## 5. What this does not show", "",
            "- Real proposals at 6 at once. The suite times a few small, fixed models on one card; its calls are short "
            "and much of each is the per-container overhead." + span + " The brief notes that this is far lighter than "
            "a real proposal's predict on 10^6 rows. A figure for real proposals at 6 would scale the recheck's "
            "3-at-once ratio by this 6-over-3 slowdown, which assumes heavy replies slow down as these calls do "
            "(docs/h285-g1-runs.md §5)." + _heaviest(d, keys) + " Which ratio to scale by is the researcher's choice. "
            "Run B ran only at 6 at once, so it gives no heavy-load 6 over 3.",
            "- The harness at 6 or 8 slots. timing.py takes no CPU slot; the slot pool runs at most 3 "
            "(`N_SLOTS = 3`), and any change is a reviewed proposal.",
            "- Memory. The timed models are small, so neither the 6- nor the 8-container round tests the sandbox's 3 GB "
            "limit per container against WSL's 20 GB (6 x 3 GB = 18 GB, 8 x 3 GB = 24 GB; docs/h285-g1-runs.md).",
            *_order(d),
            f"- Spread between days, or the machine once hot. Each round ran once; {repeat}. Run B "
            "(`analysis/soak.py`) measures two hours under a heavy, fixed load at 6 at once; longer runs are not "
            "measured.", *precision,
            f"- The conditions. Conditions before Run A are in `{CONDITIONS_BEFORE}` (not committed), and the PR "
            "description gives them. The committed soak summary "
            f"(`results/soak/heavy-{d['date']}-h285/`) records conditions only from Run B's start, after Run A.", ""]


CONDITIONS_BEFORE = "results/raw/soak/g1-conditions/before-run-a.json"  # recorded before Run A (docs/h285-g1-runs.md §1)


def _heaviest(d: dict, keys: list[tuple]) -> str:
    """The heaviest step (the longest inner at 3 at once on day D) and its 6 over 3, each marked where it is the lowest
    or highest over the steps, beside the medians over the steps; empty where day D's 3 or 6 did not run."""
    T = d["rounds"]
    if not (ran(T, "d3") and ran(T, "d6")):
        return ""
    k = max((k for k in keys if tval(T, "d3", k, "inner") is not None), key=lambda k: (tval(T, "d3", k, "inner"), k),
            default=None)
    if k is None:
        return ""
    S = {lab: v for lab, _, v in series(T, keys)}
    parts, meds = [], []
    for name, fld in MEASURES[:2]:
        x, vals = mc.ratio(tval(T, "d6", k, fld), tval(T, "d3", k, fld)), S[f"{name}, 6 / 3, same day"]
        rank = ("the lowest" if x is not None and vals and x <= min(vals) else
                "the highest" if x is not None and vals and x >= max(vals) else None)
        parts.append(f"{WORDS[name]} {mc.f(x)}" + (f" ({rank} of the {len(vals)} steps)" if rank else ""))
        s = mc.stats(vals)
        meds.append(mc.f(s["median"]) if s else "-")
    return (f" The heaviest step (the longest compute inside the container at 3 at once), {k[1]} {k[2]}, has 6 / 3: "
            + "; ".join(parts) + f". The medians over the steps are {meds[0]} and {meds[1]} (In brief).")


def _order(d: dict) -> list[str]:
    """Day D's rounds in the order they ran (by first start), their span and the pauses between them."""
    info = [(k, round_info(d["rounds"][k])) for k in DAY]
    info = sorted(((k, x) for k, x in info if x["start"] is not None and x["end"] is not None),
                  key=lambda kx: kx[1]["start"])
    if len(info) < 2:
        return []
    T = d["rounds"]
    pauses = [(y["start"] - x["end"]).total_seconds() for (_, x), (_, y) in zip(info, info[1:])]
    first, last = info[0][1]["start"], max(x["end"] for _, x in info)
    return [f"- Order. The rounds ran once each, in a fixed order ("
            + ", ".join(str(T[k]["group"].workers) for k, _ in info) + f" at once), from {mc.hhmm(first)} to "
            f"{mc.hhmm(last)} UTC ({(last - first).total_seconds() / 60:.1f} min), with "
            + " and ".join(f"{p:.0f} s" for p in pauses) + " between one round's last end and the next one's first "
            "start. Warming over that time is not told apart from the number of containers. 6 over 3 has no repeat."]


def s_inputs(d: dict) -> list[str]:
    rd = d["reader"]
    L = ["## Inputs", "",
         "Every file read, with the first 12 hex digits of its SHA256 (the full digests are in meta.json):", "",
         "| input | SHA256 | bytes |", "|---|---|---:|"]
    L += [f"| `{k}` | {v['sha256'][:12]} | {v['bytes']} |" for k, v in sorted(rd.inputs.items())]
    if not rd.inputs:
        L.append("| none | | |")
    absent = sorted(set(rd.absent))
    return L + ["", "Not present: " + (", ".join(f"`{a}`" for a in absent) or "none") + ".", ""]


def build_summary(d: dict) -> str:
    keys = sorted({k for t in d["rounds"].values() for k in t["combined"]})
    L = s_head(d) + s_brief(d, keys) + s_runs(d)
    for part in (s_seconds, s_same_day, s_n100, s_pooled, s_limits):
        L += part(d, keys)
    L += s_inputs(d)
    return LF.join(L).rstrip(LF) + LF


SCRIPT = "analysis/h285_g1_timing.py"
MARK = f"Generated by `{SCRIPT}`"


class Refused(ValueError):
    pass


def foreign_output(out: Path, repo_root: Path) -> str | None:
    """Why --out must not be written: a summary.md or meta.json there that this script did not write (the committed
    calibration folder, say, whose summary must regenerate byte for byte)."""
    s, m = Path(out) / "summary.md", Path(out) / "meta.json"
    if s.is_file() and MARK not in "\n".join(s.read_text(encoding="utf-8", errors="replace").splitlines()[:5]):
        return f"{mc.show_path(s, repo_root)} was not written by {SCRIPT}"
    if m.is_file():
        try:
            script = json.loads(m.read_text(encoding="utf-8")).get("script")
        except (ValueError, AttributeError):
            script = None
        if script != SCRIPT:
            return f"{mc.show_path(m, repo_root)} was not written by {SCRIPT} (its script: {script!r})"
    return None


def summarise(date: str = DEFAULT_DATE, repo_root: Path = REPO_ROOT, out: Path | None = None) -> str:
    """Write <out>/summary.md and <out>/meta.json; return the summary's text. Reads files only. Refused where --out
    holds a summary.md or meta.json another script wrote."""
    repo_root = Path(repo_root)
    out = Path(out) if out else repo_root / OUT_FMT.format(date=date)
    why = foreign_output(out, repo_root)
    if why:
        raise Refused(f"refused: {why}; choose another --out")
    git = mc.git_state(repo_root)  # before anything is written
    d = load(date, repo_root, out)
    text = build_summary(d)
    out.mkdir(parents=True, exist_ok=True)
    mc.write_text(out / "summary.md", text)
    rd = d["reader"]
    meta = {"experiment": "machine-calibration", "step": "g1-timing", "script": SCRIPT,
            "exploratory": True, "prereg_version": None, **git, "date": date, "out_dir": mc.show_path(out, repo_root),
            "rounds": {k: {"label": t["group"].note, "machine": t["group"].machine, "workers": t["group"].workers,
                           "runs": list(t["group"].runs), "present": [r["run_id"] for r in t["runs"] if r["present"]]}
                       for k, t in d["rounds"].items()},
            "inputs": [{"path": k, **v} for k, v in sorted(rd.inputs.items())], "absent": sorted(set(rd.absent)),
            "summary": {"path": "summary.md", "sha256": mc.sha256_bytes(text.encode("utf-8"))},
            "created_utc": datetime.now(timezone.utc).isoformat()}
    mc.write_json(out / "meta.json", meta)
    return text


# -------------------------------------------------------------------------------------------------------------- CLI
def _date(s: str) -> str:
    if not DATE_RE.fullmatch(s):
        raise argparse.ArgumentTypeError(f"--date must be YYYYMMDD, got {s!r}")
    return s


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=DEFAULT_DATE, type=_date, help="day D of the 285H's rounds, as in their run ids")
    ap.add_argument("--out", default="",
                    help="the folder to write (default results/machine-calibration/g1-timing-D-h285)")
    ap.add_argument("--repo-root", default=str(REPO_ROOT), help="the repository whose committed files are read")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        text = summarise(a.date, Path(a.repo_root), Path(a.out) if a.out else None)
    except Refused as e:
        print(e)
        return 1
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
