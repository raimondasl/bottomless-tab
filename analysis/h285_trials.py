"""The 285H's trial loops against the N100 pilot (issue #67, step 3; docs/h285-support-design.md section 11).

    uv run python -m analysis.h285_trials --run luna=h285-trial-luna12-20261015 \
        --run luna4-stopped=h285-trial-luna-20261015 --run glm=h285-trial-glm-20261015 \
        --run sol=h285-trial-sol-20261015 --memlog trial --run-id h285-trials-20261015

It reads, and writes nothing but its own outputs (``results/h285-trials/<run-id>/summary.md``, ``summary.json``,
``meta.json``; it refuses an output folder that already exists):
- each trial run's raw records, ``results/raw/loops/<run>/loops/*/proposals.jsonl``, ``spec.json`` and ``loop.json``
  (gitignored; their SHA256s go into meta.json);
- the N100 pilot's committed contention record ``results/contention/contention-20261014/attempts.csv`` under its
  decided quiet reading (``analysis.contention_rules``: no overlap with Claude's commands, plus the reply failures
  that had no container phase; decisions.md, 2026-10-12 (night));
- the memory logger's raw samples ``results/raw/memlog/<name>.csv`` (gitignored; its SHA256 goes into meta.json);
- figures cited from committed files (``CITED``; a test checks each against the text it cites).

**The factor rule (the researcher's decision of 2026-10-15; this alone decides).** ``docs/prereg-open-items.md``
Part 1 item 1 ("1-16 as recommended", #80), from ``results/decisions.md`` 2026-10-15 (later) item 12, as posted on
issue #67 at 2026-10-15 16:57 UTC. The factor 0.303 stands unless the 12-loop luna run's 95% interval for its
predict time-out rate excludes the N100's quiet rate. It is read in both directions.
- The threshold is 270/3,464 = 0.077945 (``RULE_THRESHOLD``), a fixed constant with no sampling error of its own.
- The trial side is every committed attempt (a >= 1) of ``h285-trial-luna12-20261015`` (``RULE_RUN``). Reply
  failures before training count, whatever state each loop ended in. A predict time-out is
  ``failure_kind == "predict_timeout"``, the field ``analysis.pilot_contention`` counts on the N100 side. The stopped
  4-loop run stays out. There is no exposure filter; the summary says whether any other run given overlapped the
  12-loop run's window.
- The estimate is the total time-outs over the total attempts. Its interval is the two-sided 95% percentile bootstrap
  that resamples loops with replacement within each n (4 per n): ``RULE_REPS`` = 10,000 replicates, seed
  ``RULE_SEED``, numpy's default (linear) quantiles. Each replicate's statistic is its total time-outs over its total
  attempts.
- "Excludes" means the interval's lower end is above the threshold ("fires (above)") or its upper end is below it
  ("fires (below)"); otherwise 0.303 stands.
- It is read once, after all 12 loops have ended. A loop has ended when its ``loop.json`` says ``done`` (exit
  ``done`` or ``truncated``; any other exit is a pause, and the loop resumes). Until every one of the 12 has ended,
  the script refuses to run with the rule's run at all, so no section shows its rates. It reads the rule only when
  the run is exactly the 12 pilot draw-0 cells (``RULE_CELLS``) and no attempt has two records.

Reported beside it, none of which decides: the Wilson 95% interval on attempts; the failure rate against 412/3,464;
row 19's paired, by-cell differences against the N100's quiet attempts on the same 12 cells (``docs/prereg-freeze-
list.md``), each the mean over the cells of the trial's rate minus the N100's, with a 95% percentile bootstrap that
resamples cells (the loop pairs) within each n (10,000 replicates, seed ``ROW19_SEED``), "material" when the
interval excludes 0 and the mean passes the 0.05 margin (``ROW19_MARGIN``; row 19 proposed it for failures, and the
script applies the same margin to the predict leg); and the WSL memory at the memory log's samples while the luna run
had 6 containers running, against the 20 GB WSL setting (row 20). Containers running at a sample are estimated from
the records: an attempt's container runs from its slot start (created + API + slot wait) for its ``cpu_seconds``.

Limits, stated and not corrected: with 12 loops the interval is probably too narrow; the trial runs full-stream F1
(the pilot's config), while M2's F1 is prefix-scored, so the verdict covers the full-stream predict only and checks
no stage-A or completion-container time-outs; the F0/F3 pilots give the first prefix-stage evidence on the 285H,
reported descriptively against the same 0.077945. If the rule fires, Claude proposes another reading from
docs/h285-support-design.md section 4 in the results PR; the researcher decides.

**Also reported, as description.**
1. Per trial run: attempts (index 0, the cached starter, left out), failures by kind with Wilson 95% intervals, train
   and predict time-outs, and the predict headroom rule's blocked proposals (``accept_blocked``).
2. luna against the N100 pilot's quiet attempts, on the same cells and on all 32 loops: the rates and their
   differences with Newcombe 95% intervals.
3. The share of its limit an attempt used (``predict_seconds / predict_timeout_s``; ``train_seconds`` over the spec's
   train limit), valid attempts only: medians and quartiles on both machines, and luna's ratio of medians (285H over
   N100, same cells) with a bootstrap 95% interval (attempts resampled within each machine; too narrow if a loop's
   attempts are correlated).
4. How many containers ran at once in each trial run: attempt phases (from created + API + slot wait to committed,
   as ``analysis.pilot_contention`` reads them) and slots busy (container slot-seconds over wall time).
5. Cost, wall time and slot-seconds per loop and per attempt, against the pilot's cost per loop and ``compute_g1``'s
   285H projection.
6. Memory per run: the memory log's WSL and commit-charge peaks inside each run's window, against the 2-hour heavy
   soak.

**Superseded before the reading, kept as description (it decides nothing).** Claude's own reading rule, written
2026-10-15 before any trial ended: with the factor F applied, a luna attempt's share of its limit on the 285H, over
the same cell's share on the N100 (3 containers at once), is F6 x s(c) / (s(6) x 0.303), where F6 is the true factor
at 6 at once and s(c) the 285H's slowdown at c containers at once relative to 3. s is read from the 285H's committed
figures, linearly between them: s(1) = 0.82 (one worker against three, the calibration), s(3) = 1, s(6) = 1.466
(Run A, the median over the steps); this interpolation is an assumption. So the trial implies F6 = 0.303 x observed
ratio x s(6) / s(c), with c the attempt phases the luna run's valid attempts saw open during their own. Its call was
**consistent** if the implied F6's 95% interval contains 0.303, otherwise **too loose** (below) or **too tight**
(above). That c counts attempt phases, not running containers (on the luna run it reached 12 at once on 6 slots), so
after the luna results Claude added, post hoc, readings with c taken as the slots busy on average (container
slot-seconds over wall time), over the run and over the window while every loop was still running.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import contention_rules as cr
from analysis import memlog as ml
from analysis import pilot_contention as pc

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = REPO_ROOT / "results" / "raw"
OUT_ROOT = REPO_ROOT / "results" / "h285-trials"
CONTENTION = REPO_ROOT / "results" / "contention" / "contention-20261014" / "attempts.csv"
MEMLOG_ROOT = RAW_ROOT / "memlog"
LF = "\n"
Z95 = 1.959963984540054
BOOT_REPS, BOOT_SEED = 2000, 20261015
N100_TRAIN_LIMIT_S = 300.0  # sandbox.Limits().train_seconds, the N100's (every pilot spec's limits.train_seconds)
FACTOR = 0.303  # machines.PROFILES["h285"].time_factor (checked by a test)

# The factor rule (module docstring; the researcher's decision of 2026-10-15).
RULE_RUN = "h285-trial-luna12-20261015"
N100_QUIET = {"attempts": 3464, "failed": 412, "predict_timeout": 270}  # contention-20261014, quiet (a test checks)
RULE_THRESHOLD = N100_QUIET["predict_timeout"] / N100_QUIET["attempts"]  # 0.077945..., fixed
RULE_CELLS = frozenset((i, n, 0) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for n in (200, 2000, 20000))
# (instance_id, n_val, draw) of the 12 pilot draw-0 cells (h285-trial-luna.json), 4 per n
RULE_REPS, RULE_SEED = 10_000, 2026101567
ROW19_MARGIN, ROW19_SEED = 0.05, 2026101519
WSL_MEMORY_GB = 20  # the 285H's .wslconfig (cited)
FULL_LOAD = 6  # the 285H's slots: the load the factor assumes

# Figures from committed files: (value, the file, the text it appears in). A test checks each text is in its file.
CITED = {
    "s1": (0.82, "results/decisions.md", "one worker ran at 0.82 of the time it took at three"),
    "s6": (1.466, "results/machine-calibration/g1-timing-20261011-h285/summary.md", "1.466"),
    "pilot_cost_per_loop": (0.1314, "results/decisions.md", "$0.1314 per K = 100 loop at list"),
    "n100_slot_s_per_attempt": (287.3, "results/compute-g1/g1-compute-20261014/summary.md",
                                "| pilot, every committed attempt | 3,756 | 32 |"),
    "ratio_at_3": (0.190, "results/compute-g1/g1-compute-20261014/summary.md",
                   "**The 285H** takes 0.190 of the N100's time for M2's work"),
    "soak_wsl_peak_gib": (4.33, "results/soak/heavy-20261011-h285/summary.md", "peak 4.33 GiB"),
    "soak_commit_peak_pct": (65.5, "results/soak/heavy-20261011-h285/summary.md", "peak 65.5 %"),
    "wsl_memory_gb": (WSL_MEMORY_GB, "docs/second-machine.md", "memory=20GB"),
    "n100_quiet_predict_timeouts": (270, "results/decisions.md", "predict time-outs 270 of 3,464"),
}


def cited(key: str) -> float:
    return CITED[key][0]


# small statistics ---------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float] | None:
    """p1 - p2 and its Newcombe (hybrid Wilson score) 95% interval."""
    w1, w2 = wilson(k1, n1), wilson(k2, n2)
    if w1 is None or w2 is None:
        return None
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    lo = d - math.sqrt((p1 - w1[0]) ** 2 + (w2[1] - p2) ** 2)
    hi = d + math.sqrt((w1[1] - p1) ** 2 + (p2 - w2[0]) ** 2)
    return d, lo, hi


def quartiles(v: list[float]) -> dict | None:
    if not v:
        return None
    a = np.asarray(v, dtype=float)
    q1, med, q3 = (float(x) for x in np.quantile(a, [0.25, 0.5, 0.75]))
    return {"n": len(v), "q1": q1, "median": med, "q3": q3}


def ratio_of_medians(num: list[float], den: list[float], reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> dict | None:
    """median(num) / median(den) and a bootstrap 95% percentile interval, attempts resampled within each side."""
    if not num or not den:
        return None
    a, b = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if np.median(b) <= 0:
        return None
    rng = np.random.default_rng(seed)
    ra = np.median(a[rng.integers(0, len(a), size=(reps, len(a)))], axis=1)
    rb = np.median(b[rng.integers(0, len(b), size=(reps, len(b)))], axis=1)
    ok = rb > 0
    r = ra[ok] / rb[ok]
    lo, hi = (float(x) for x in np.quantile(r, [0.025, 0.975]))
    return {"ratio": float(np.median(a) / np.median(b)), "lo": lo, "hi": hi, "reps": int(ok.sum())}


def _n_order(n) -> tuple:
    return (n is None, n if isinstance(n, (int, float)) else 0)


def cluster_rate(per_loop: list[dict], key: str, reps: int = RULE_REPS, seed: int = RULE_SEED) -> dict | None:
    """sum(key) / sum(attempts) over the loops, and its two-sided 95% percentile bootstrap. In each replicate every n
    contributes as many loops as it has, drawn with replacement from that n's loops; the statistic is the replicate's
    total events over its total attempts. The draws: for each n in increasing order, one ``rng.integers`` block of
    shape (reps, loops of that n) indexing that n's loops in the order given (loop-id order from the callers)."""
    events, attempts = sum(p[key] for p in per_loop), sum(p["attempts"] for p in per_loop)
    if attempts <= 0:
        return None
    groups: dict = {}
    for p in per_loop:
        groups.setdefault(p["n_val"], []).append(p)
    rng = np.random.default_rng(seed)
    ev, at = np.zeros(reps), np.zeros(reps)
    for n in sorted(groups, key=_n_order):
        g = groups[n]
        e = np.asarray([p[key] for p in g], dtype=float)
        m = np.asarray([p["attempts"] for p in g], dtype=float)
        idx = rng.integers(0, len(g), size=(reps, len(g)))
        ev += e[idx].sum(axis=1)
        at += m[idx].sum(axis=1)
    ok = at > 0
    lo, hi = (float(x) for x in np.quantile(ev[ok] / at[ok], [0.025, 0.975]))
    return {"events": int(events), "attempts": int(attempts), "rate": events / attempts, "lo": lo, "hi": hi,
            "reps": reps, "reps_used": int(ok.sum()), "seed": seed}


def cluster_mean_diff(cells: list[dict], key: str, rng: np.random.Generator, reps: int = RULE_REPS) -> dict | None:
    """The mean over the cells of ``cell[key]``, and its two-sided 95% percentile bootstrap: in each replicate every n
    contributes as many cells as it has, drawn with replacement from that n's cells, and the statistic is the mean of
    all of them. The draws: for each n in increasing order, one ``rng.integers`` block of shape (reps, cells of that
    n), from the generator given (so the two legs of row 19 use consecutive draws of one stream)."""
    if not cells:
        return None
    groups: dict = {}
    for c in cells:
        groups.setdefault(c["n_val"], []).append(c[key])
    tot, cnt = np.zeros(reps), 0
    for n in sorted(groups, key=_n_order):
        d = np.asarray(groups[n], dtype=float)
        tot += d[rng.integers(0, len(d), size=(reps, len(d)))].sum(axis=1)
        cnt += len(d)
    lo, hi = (float(x) for x in np.quantile(tot / cnt, [0.025, 0.975]))
    return {"mean": float(np.mean([c[key] for c in cells])), "lo": lo, "hi": hi, "cells": len(cells), "reps": reps}


def rule_verdict(lo: float, hi: float, threshold: float = RULE_THRESHOLD) -> str:
    """"Excludes": the interval's lower end above the threshold, or its upper end below it."""
    return "fires (above)" if lo > threshold else ("fires (below)" if hi < threshold else "stands")


def slowdown(c: float | None) -> float | None:
    """The 285H's time at c containers at once relative to 3 (module docstring): linear through (1, s1), (3, 1),
    (6, s6), flat outside [1, 6]."""
    if c is None:
        return None
    s1, s6 = cited("s1"), cited("s6")
    if c <= 1:
        return s1
    if c <= 3:
        return s1 + (1.0 - s1) * (c - 1) / 2
    if c <= 6:
        return 1.0 + (s6 - 1.0) * (c - 3) / 3
    return s6


# the trial records -----------------------------------------------------------------------------------------------------
def _sha(files: dict, label: str, b: bytes) -> None:
    files[label] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}


def read_run(raw_root: Path, run: str, files: dict) -> tuple[dict[str, list[dict]], dict[str, dict], dict]:
    """{loop folder: records}, {loop folder: spec} and {loop folder: loop.json (None if absent)} of a trial run, and
    the torn last lines skipped under ``files["_torn"][run]``; each file's SHA256 and size into ``files``."""
    loops, torn = pc.read_pilot(raw_root, run, files)
    files.setdefault("_torn", {})[run] = torn
    specs, ends = {}, {}
    for folder in loops:
        d = Path(raw_root) / "loops" / run / "loops" / folder
        b = (d / "spec.json").read_bytes()
        _sha(files, f"raw:loops/{run}/loops/{folder}/spec.json", b)
        specs[folder] = json.loads(b.decode("utf-8"))
        lj = d / "loop.json"
        if lj.is_file():
            b = lj.read_bytes()
            _sha(files, f"raw:loops/{run}/loops/{folder}/loop.json", b)
            ends[folder] = json.loads(b.decode("utf-8"))
        else:
            ends[folder] = None
    return loops, specs, ends


def _is_attempt(r: dict) -> bool:
    a = r.get("a")
    return isinstance(a, int) and not isinstance(a, bool) and a >= 1


def attempts_of(loops: dict[str, list[dict]]) -> list[dict]:
    """Every attempt with a >= 1, in loop and attempt order."""
    out = []
    for folder in sorted(loops):
        for r in sorted(loops[folder], key=lambda r: r.get("a") if isinstance(r.get("a"), int) else -1):
            if _is_attempt(r):
                out.append({**r, "_folder": folder})
    return out


def duplicates(rows: list[dict]) -> int:
    """Attempts (loop, a) with more than one record."""
    return sum(n - 1 for n in Counter((r["_folder"], r["a"]) for r in rows).values() if n > 1)


def _f(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def rates(rows: list[dict], kind_of) -> dict:
    """Counts and Wilson intervals: every failure, predict and train time-outs, and the other failure kinds."""
    n = len(rows)
    kinds = [kind_of(r) for r in rows]
    failed = sum(k != "valid" for k in kinds)
    out = {"attempts": n, "failed": failed, "predict_timeout": kinds.count("predict_timeout"),
           "train_timeout": kinds.count("train_timeout"),
           "kinds": {k: kinds.count(k) for k in sorted(set(kinds)) if k != "valid"}}
    for key in ("failed", "predict_timeout", "train_timeout"):
        out[f"{key}_rate"] = out[key] / n if n else None
        out[f"{key}_ci"] = wilson(out[key], n)
    return out


def trial_kind(r: dict) -> str:
    return "valid" if r.get("status") == "valid" else (r.get("failure_kind") or "failed")


def per_loop_counts(loops: dict[str, list[dict]], specs: dict[str, dict]) -> list[dict]:
    """Per loop (in loop-id order): its n (the spec's ``n_val``), committed attempts (a >= 1), failures (status not
    valid) and predict time-outs (``failure_kind == "predict_timeout"``)."""
    out = []
    for folder in sorted(loops):
        recs = [r for r in loops[folder] if _is_attempt(r)]
        out.append({"loop": folder, "n_val": (specs.get(folder) or {}).get("n_val"), "attempts": len(recs),
                    "failed": sum(r.get("status") != "valid" for r in recs),
                    "predict_timeout": sum(r.get("failure_kind") == "predict_timeout" for r in recs)})
    return out


def blocked(rows: list[dict]) -> dict:
    """The predict headroom rule's blocked proposals: among attempts and among would-be-accepted ones."""
    b = sum(r.get("accept_blocked") == "predict_headroom" for r in rows)
    wa = sum(bool(r.get("would_accept")) for r in rows)
    return {"blocked": b, "attempts": len(rows), "would_accept": wa,
            "share_of_attempts": b / len(rows) if rows else None, "share_of_would_accept": b / wa if wa else None}


def shares(rows: list[dict], train_limit_of) -> dict[str, list[float]]:
    """The share of its limit each valid attempt used: predict (seconds over its own time-out) and train."""
    pred, train = [], []
    for r in rows:
        if r.get("status") != "valid":
            continue
        ps, pt = _f(r.get("predict_seconds")), _f(r.get("predict_timeout_s"))
        if ps is not None and pt:
            pred.append(ps / pt)
        ts, tl = _f(r.get("train_seconds")), train_limit_of(r)
        if ts is not None and tl:
            train.append(ts / tl)
    return {"predict": pred, "train": train}


def _phase(r: dict) -> tuple[float, float] | None:
    """An attempt's container phase: from created + API + slot wait to committed (as analysis.pilot_contention)."""
    created, committed = pc.parse_ts(r.get("created_utc")), pc.parse_ts(r.get("committed_utc"))
    if created is None or committed is None or _f(r.get("train_seconds")) is None:
        return None
    start = created + (_f(r.get("api_seconds")) or 0.0) + (_f(r.get("slot_wait_seconds")) or 0.0)
    return (start, committed) if committed > start else None


def concurrency(rows: list[dict]) -> dict | None:
    """Containers at once. ``mean``: the time-weighted mean, over the time any container phase was open, of how many
    were; ``attempt_mean``: for each valid attempt, the time-averaged number open during its own phase (itself
    included), averaged over those attempts (the superseded reading's c); and the most at once."""
    phases = [(r, _phase(r)) for r in rows]
    ev = sorted([(p[0], 1) for _, p in phases if p] + [(p[1], -1) for _, p in phases if p])
    if not ev:
        return None
    ts, cs = [ev[0][0]], []  # breakpoints, and the count open on [ts[i], ts[i + 1])
    cur = peak = 0
    for t, d in ev:
        if t > ts[-1]:
            cs.append(cur)
            ts.append(t)
        cur += d
        peak = max(peak, cur)
    t_arr, c_arr = np.asarray(ts), np.asarray(cs, dtype=float)
    seg = np.diff(t_arr)
    area = np.concatenate([[0.0], np.cumsum(c_arr * seg)])  # the integral of the count up to each breakpoint
    busy = float(seg[c_arr > 0].sum())
    seen = [(np.interp(e, t_arr, area) - np.interp(s, t_arr, area)) / (e - s)
            for r, p in phases if p and r.get("status") == "valid" for s, e in [p]]
    out = {"mean": float(area[-1] / busy) if busy else None, "max": peak, "busy_hours": busy / 3600.0,
           "attempt_mean": float(np.mean(seen)) if seen else None, "attempts": len(seen)}
    out.update(slots_busy(rows))
    return out


def slots_busy(rows: list[dict]) -> dict:
    """Slots busy on average (post hoc; module docstring): container slot-seconds (``cpu_seconds``) over wall time,
    over the run (the first phase's start to the last commit) and over the window while every loop was still running
    (to the earliest of the loops' last commits; the slot-seconds of the attempts committed in it)."""
    ph = [(r, _phase(r)) for r in rows]
    ph = [(r, p) for r, p in ph if p]
    if not ph:
        return {"slots_busy_run": None, "slots_busy_full": None, "full_window_hours": None}
    t0 = min(p[0] for _, p in ph)
    t1 = max(p[1] for _, p in ph)
    last: dict[str, float] = {}
    for r, p in ph:
        last[r["_folder"]] = max(last.get(r["_folder"], p[1]), p[1])
    tf = min(last.values())
    cpu = [(_f(r.get("cpu_seconds")) or 0.0, p[1]) for r, p in ph]
    run = sum(c for c, _ in cpu) / (t1 - t0) if t1 > t0 else None
    full = sum(c for c, e in cpu if e <= tf) / (tf - t0) if tf > t0 else None
    return {"slots_busy_run": run, "slots_busy_full": full, "full_window_hours": (tf - t0) / 3600.0}


def per_loop(loops: dict[str, list[dict]]) -> list[dict]:
    """Per loop: attempts, valid, wall hours (first created to last committed), the records' list cost, their
    slot-seconds (cpu_seconds, index 0 left out) and slot-seconds per attempt."""
    out = []
    for folder in sorted(loops):
        recs = [r for r in loops[folder] if _is_attempt(r)]
        t0 = [pc.parse_ts(r.get("created_utc")) for r in recs]
        t1 = [pc.parse_ts(r.get("committed_utc")) for r in recs]
        t0, t1 = [x for x in t0 if x is not None], [x for x in t1 if x is not None]
        cpu = [_f(r.get("cpu_seconds")) for r in recs]
        cpu = [x for x in cpu if x is not None]
        out.append({"loop": folder, "attempts": len(recs), "valid": sum(r.get("status") == "valid" for r in recs),
                    "wall_hours": (max(t1) - min(t0)) / 3600.0 if t0 and t1 else None,
                    "cost_usd_list": sum(_f(r.get("cost_usd_list")) or 0.0 for r in recs),
                    "slot_seconds": sum(cpu), "slot_s_per_attempt": sum(cpu) / len(cpu) if cpu else None})
    return out


# memory -----------------------------------------------------------------------------------------------------------------
def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat()


def run_window(rows: list[dict]) -> tuple[float, float] | None:
    """A run's window: its first container phase's start to its last commit."""
    ph = [p for p in (_phase(r) for r in rows) if p]
    return (min(p[0] for p in ph), max(p[1] for p in ph)) if ph else None


def memory_in_run(samples: list[dict], rows: list[dict]) -> dict | None:
    """The memory log's samples inside a run's window: WSL memory and commit charge, their peaks, and the containers
    running at each sample, estimated from the records (an attempt's container runs from its slot start, created +
    API + slot wait, for its ``cpu_seconds``); the peaks among the samples with ``FULL_LOAD`` or more running."""
    win = run_window(rows)
    if win is None:
        return None
    runs = []
    for r in rows:
        p = _phase(r)
        if p:
            runs.append((p[0], p[0] + (_f(r.get("cpu_seconds")) or 0.0)))
    pts = []
    for s in samples:
        t = s["t"].timestamp()
        if win[0] <= t <= win[1]:
            pts.append({"t": t, "running": sum(a <= t < b for a, b in runs), "vmmem_gib": s.get("vmmem_gib"),
                        "commit_pct": s.get("commit_pct")})

    def peak(ps, key):
        ps = [p for p in ps if p.get(key) is not None]
        if not ps:
            return None
        top = min(ps, key=lambda p: (-p[key], p["t"]))
        return {"value": top[key], "utc": _iso(top["t"]), "running": top["running"]}

    full = [p for p in pts if p["running"] >= FULL_LOAD]
    return {"window_utc": [_iso(win[0]), _iso(win[1])], "samples": len(pts),
            "max_running": max((p["running"] for p in pts), default=None),
            "running_counts": {str(k): v for k, v in sorted(Counter(p["running"] for p in pts).items())},
            "vmmem_peak": peak(pts, "vmmem_gib"), "commit_peak": peak(pts, "commit_pct"),
            "full_load_samples": len(full), "full_load_vmmem_peak": peak(full, "vmmem_gib"),
            "full_load_commit_peak": peak(full, "commit_pct")}


# the N100 side ----------------------------------------------------------------------------------------------------------
def n100_quiet(path: Path = CONTENTION) -> tuple[list[dict], dict]:
    """The pilot's attempts in the decided quiet reading, with their outcome and seconds; and the record's facts."""
    b = Path(path).read_bytes()
    rec = cr.read_record(Path(path), b)
    cls = cr.classes(rec.rows)
    out = []
    for r in csv.DictReader(io.StringIO(b.decode("utf-8"))):
        if not cr.in_reading(cls.get((r["loop_id"], int(r["a"]))), "quiet"):
            continue
        out.append({"loop_id": r["loop_id"], "a": int(r["a"]), "status": r["status"], "outcome": r["outcome"],
                    "failure_stage": r.get("failure_stage") or None,
                    "predict_seconds": float(r["predict_seconds"]) if r["predict_seconds"] else None,
                    "predict_timeout_s": float(r["predict_timeout_s"]) if r["predict_timeout_s"] else None,
                    "train_seconds": float(r["train_seconds"]) if r["train_seconds"] else None})
    return out, {"path": cr.rel(Path(path)), "sha256": rec.sha256, "run_id": rec.meta.get("run_id"),
                 "attempts": len(rec.rows), "quiet": len(out)}


def n100_kind(r: dict) -> str:
    return r["outcome"] or ("valid" if r["status"] == "valid" else "failed")


# the factor rule and what is reported beside it -------------------------------------------------------------------------
def factor_rule(run: str, loops: dict[str, list[dict]], specs: dict[str, dict], ends: dict[str, dict | None],
                rows: list[dict], torn: int) -> dict:
    """The researcher's rule (module docstring), read only when every loop has ended, the run is exactly the 12 pilot
    draw-0 cells and no attempt has two records; otherwise ``verdict`` says why it was not read."""
    counts = per_loop_counts(loops, specs)
    per_n = Counter(p["n_val"] for p in counts)
    cells = [((specs.get(f) or {}).get("instance_id"), (specs.get(f) or {}).get("n_val"), (specs.get(f) or {}).get("draw"))
             for f in sorted(loops)]
    out = {"run_id": run, "threshold": RULE_THRESHOLD, "threshold_counts": [N100_QUIET["predict_timeout"],
                                                                            N100_QUIET["attempts"]],
           "reps": RULE_REPS, "seed": RULE_SEED, "loops": len(counts),
           "per_n": {str(k): v for k, v in sorted(per_n.items(), key=lambda kv: _n_order(kv[0]))},
           "cells_ok": len(cells) == len(RULE_CELLS) and set(cells) == RULE_CELLS,
           "not_ended": sorted(f for f in loops if not (ends.get(f) or {}).get("done")),
           "exit_reasons": dict(Counter(str((ends.get(f) or {}).get("exit_reason")) for f in loops)),
           "duplicates": duplicates(rows), "torn_lines": torn}
    why = []
    if not out["cells_ok"]:
        why.append(f"the run is not exactly the 12 pilot draw-0 cells (loops per n: {out['per_n']})")
    if out["not_ended"]:
        why.append(f"{len(out['not_ended'])} of its loops have not ended")
    if out["duplicates"]:
        why.append(f"{out['duplicates']} attempts have more than one record")
    c = None if why else cluster_rate(counts, "predict_timeout")
    if not why and c is None:
        why.append("it has no committed attempts")
    if why:
        out["verdict"] = "not read: " + "; ".join(why)
        return out
    out.update(c)
    out["verdict"] = rule_verdict(c["lo"], c["hi"])
    out["wilson"] = wilson(c["events"], c["attempts"])
    out["per_loop"] = counts
    return out


def row19(counts: list[dict], n100_rows: list[dict]) -> dict:
    """Row 19's paired criterion, reported only: per cell the trial's rate minus the N100's quiet rate on the same
    pilot loop; the mean over the cells with a loop-pair bootstrap within n; material when the interval excludes 0
    and the mean passes ``ROW19_MARGIN``."""
    n100: dict[str, dict] = {}
    for r in n100_rows:
        d = n100.setdefault(r["loop_id"], {"attempts": 0, "failed": 0, "predict_timeout": 0})
        k = n100_kind(r)
        d["attempts"] += 1
        d["failed"] += k != "valid"
        d["predict_timeout"] += k == "predict_timeout"
    cells, missing = [], []
    for p in counts:
        q = n100.get(p["loop"])
        if not q or not q["attempts"] or not p["attempts"]:
            missing.append(p["loop"])
            continue
        cell = {"loop": p["loop"], "n_val": p["n_val"], "trial": {k: p[k] for k in ("attempts", "failed",
                                                                                     "predict_timeout")}, "n100": q}
        for k in ("failed", "predict_timeout"):
            cell[f"d_{k}"] = p[k] / p["attempts"] - q[k] / q["attempts"]
        cells.append(cell)
    rng = np.random.default_rng(ROW19_SEED)
    out = {"margin": ROW19_MARGIN, "seed": ROW19_SEED, "cells": cells, "missing": missing}
    for k in ("failed", "predict_timeout"):
        m = cluster_mean_diff(cells, f"d_{k}", rng)
        if m is not None:
            m["excludes_0"] = m["lo"] > 0 or m["hi"] < 0
            m["passes_margin"] = abs(m["mean"]) > ROW19_MARGIN
            m["material"] = m["excludes_0"] and m["passes_margin"]
        out[k] = m
    return out


# assembling -------------------------------------------------------------------------------------------------------------
# Runs with a rule read once, after all their loops end (2026-10-16): the load trial's (analysis/h285_load_trial.py,
# its LOAD_RUN, 24 loops). This script refuses to report one before then too, so no section shows its rates early.
GUARDED_RUNS = {"h285-trial-luna24-20261016": 24}


def run_keys(raw_root: Path, run: str) -> set[str]:
    """The names a run id stands for, as keys: the folder actually read ("run/", "./run" and "run/loops/.." name the
    same folder) and the name as typed (in case the run folder is itself a link to a folder with another name)."""
    names = (Path(run.strip()).name, (Path(raw_root) / "loops" / run).resolve().name)
    return {k for k in (n.casefold().rstrip(". ") for n in names) if k}


def guarded_count(raw_root: Path, run: str) -> int | None:
    """The loop count of the ``GUARDED_RUNS`` entry a run id stands for, typed or as read; None if it stands for none."""
    hit = [GUARDED_RUNS[k] for k in run_keys(raw_root, run) if k in GUARDED_RUNS]
    return max(hit) if hit else None


def refuse_before_the_end(run: str, loops: dict, ends: dict, expected: int = len(RULE_CELLS)) -> None:
    """The rule is read once, after every one of its 12 loops has ended, with no interim look at the rate: so the
    rule's run is not reported in any section before then (likewise a run of ``GUARDED_RUNS``, with its count)."""
    open_ = sorted(f for f in loops if not (ends.get(f) or {}).get("done"))
    if open_ or len(loops) < expected:
        raise SystemExit(f"{run}: {len(open_)} of its {len(loops)} loops have not ended ({expected} expected). "
                         "The factor rule is read once, after all of them end, with no interim look at the rate, so "
                         "this script does not report the run before then; leave it out of --run to report the others.")


def analyse(runs: dict[str, str], raw_root: Path = RAW_ROOT, contention: Path = CONTENTION,
            memlog: list[dict] | None = None, rule_run: str = RULE_RUN, memlog_bad: int = 0) -> dict:
    files: dict = {}
    n100_rows, n100_meta = n100_quiet(contention)
    out = {"runs": {}, "n100": n100_meta, "rule": None}
    windows: dict[str, tuple[float, float] | None] = {}
    rule_keys = run_keys(raw_root, rule_run)
    for label, run in runs.items():
        if run != rule_run and run_keys(raw_root, run) & rule_keys:  # typed, or the folder actually read
            raise SystemExit(f"{run!r} names the rule's run {rule_run!r}; spell it exactly")
        loops, specs, ends = read_run(raw_root, run, files)
        if run == rule_run:  # with a guarded run's count if it names one (--rule-run is for tests only)
            refuse_before_the_end(run, loops, ends, max(len(RULE_CELLS), guarded_count(raw_root, run) or 0))
        elif (expected := guarded_count(raw_root, run)) is not None:
            refuse_before_the_end(run, loops, ends, expected)
        rows = attempts_of(loops)
        windows[label] = run_window(rows)

        def train_limit(r, specs=specs):
            return _f(((specs.get(r["_folder"]) or {}).get("limits") or {}).get("train_seconds"))

        sh = shares(rows, train_limit)
        machines = sorted({str(s.get("machine")) for s in specs.values()})
        factors = sorted({str(s.get("machine_time_factor")) for s in specs.values()})
        out["runs"][label] = {"run_id": run, "loops": sorted(loops), "machines": machines, "factors": factors,
                              "rates": rates(rows, trial_kind), "blocked": blocked(rows),
                              "shares": {k: quartiles(v) for k, v in sh.items()}, "concurrency": concurrency(rows),
                              "per_loop": per_loop(loops), "duplicates": duplicates(rows),
                              "torn_lines": files["_torn"][run],
                              "window_utc": [_iso(t) for t in windows[label]] if windows[label] else None,
                              "memory": memory_in_run(memlog, rows) if memlog is not None else None, "_shares": sh}
        if run == rule_run:
            rule = factor_rule(run, loops, specs, ends, rows, files["_torn"][run])
            rule["label"] = label
            if rule.get("per_loop"):
                rule["row19"] = row19(rule["per_loop"], n100_rows)
                lr = out["runs"][label]["rates"]
                rule["failed"] = {"events": lr["failed"], "attempts": lr["attempts"], "rate": lr["failed_rate"],
                                  "wilson": lr["failed_ci"], "n100": [N100_QUIET["failed"], N100_QUIET["attempts"]],
                                  "n100_rate": N100_QUIET["failed"] / N100_QUIET["attempts"],
                                  "diff": newcombe(lr["failed"], lr["attempts"], N100_QUIET["failed"],
                                                   N100_QUIET["attempts"])}
            out["rule"] = rule
    if out["rule"] is not None:  # the other runs given, against the rule run's window (no exposure filter)
        lab, w0 = out["rule"]["label"], windows[out["rule"]["label"]]
        out["rule"]["overlapping_runs"] = [
            {"label": k, "run_id": runs[k], "overlap_hours": (min(w0[1], w[1]) - max(w0[0], w[0])) / 3600.0}
            for k, w in windows.items() if k != lab and w and w0 and min(w0[1], w[1]) > max(w0[0], w[0])]
    all_n100 = rates(n100_rows, n100_kind)
    out["n100"]["quiet_counts"] = {k: all_n100[k] for k in N100_QUIET}
    out["n100"]["matches_rule_constants"] = all(all_n100[k] == v for k, v in N100_QUIET.items())
    luna = out["runs"].get("luna")
    if luna is not None:
        cells = set(luna["loops"])
        same = [r for r in n100_rows if r["loop_id"] in cells]
        n100_sh_same = shares(same, lambda r: N100_TRAIN_LIMIT_S)
        n100_sh_all = shares(n100_rows, lambda r: N100_TRAIN_LIMIT_S)
        cmp = {"same_cells": rates(same, n100_kind), "all_loops": all_n100}
        lr = luna["rates"]
        cmp["diff_same_cells"] = {k: newcombe(lr[k], lr["attempts"], cmp["same_cells"][k], cmp["same_cells"]["attempts"])
                                  for k in ("failed", "predict_timeout", "train_timeout")}
        cmp["diff_all_loops"] = {k: newcombe(lr[k], lr["attempts"], cmp["all_loops"][k], cmp["all_loops"]["attempts"])
                                 for k in ("failed", "predict_timeout", "train_timeout")}
        cmp["n100_shares_same_cells"] = {k: quartiles(v) for k, v in n100_sh_same.items()}
        cmp["n100_shares_all_loops"] = {k: quartiles(v) for k, v in n100_sh_all.items()}
        cmp["ratio_predict"] = ratio_of_medians(luna["_shares"]["predict"], n100_sh_same["predict"])
        cmp["ratio_train"] = ratio_of_medians(luna["_shares"]["train"], n100_sh_same["train"])
        lc = luna["concurrency"] or {}
        cmp["factor_predict"] = factor_check(cmp["ratio_predict"], lc.get("attempt_mean"))  # superseded
        cmp["factor_train"] = factor_check(cmp["ratio_train"], lc.get("attempt_mean"))
        cmp["factor_predict_slots_full"] = factor_check(cmp["ratio_predict"], lc.get("slots_busy_full"))  # post hoc
        cmp["factor_predict_slots_run"] = factor_check(cmp["ratio_predict"], lc.get("slots_busy_run"))  # post hoc
        cmp["cells"] = len(cells)
        out["luna_vs_n100"] = cmp
    for v in out["runs"].values():
        v.pop("_shares")
    out["projection"] = {"n100_slot_s_per_attempt": cited("n100_slot_s_per_attempt"), "ratio_at_3": cited("ratio_at_3"),
                         "at_3": cited("n100_slot_s_per_attempt") * cited("ratio_at_3"),
                         "at_6": cited("n100_slot_s_per_attempt") * cited("ratio_at_3") * cited("s6")}
    out["memlog"] = ml.summarise_rows(memlog, memlog_bad, float(WSL_MEMORY_GB)) if memlog is not None else None
    files.pop("_torn", None)
    out["files"] = files
    return out


def factor_check(ratio: dict | None, c: float | None) -> dict | None:
    """The superseded reading (module docstring): implied F6 = FACTOR x observed ratio x s(6) / s(c), its interval
    from the ratio's, and that reading's call."""
    sc = slowdown(c)
    if ratio is None or sc is None:
        return None
    k = FACTOR * cited("s6") / sc
    implied, lo, hi = ratio["ratio"] * k, ratio["lo"] * k, ratio["hi"] * k
    call = "consistent" if lo <= FACTOR <= hi else ("too loose" if hi < FACTOR else "too tight")
    return {"concurrency": c, "slowdown_c": sc, "expected_ratio": sc / cited("s6"), "observed_ratio": ratio["ratio"],
            "implied_factor": implied, "implied_lo": lo, "implied_hi": hi, "call": call}


# rendering --------------------------------------------------------------------------------------------------------------
def pct(x, d: int = 1) -> str:
    return "—" if x is None else f"{100 * x:.{d}f}%"


def ci(c, d: int = 1) -> str:
    return "—" if not c else f"{100 * c[0]:.{d}f}-{100 * c[1]:.{d}f}%"


def num(x, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def pp(t) -> str:
    return "—" if not t else f"{100 * t[0]:+.1f} pp ({100 * t[1]:+.1f} to {100 * t[2]:+.1f})"


def q(d: dict | None) -> str:
    return "—" if not d else f"{d['median']:.3f} ({d['q1']:.3f}-{d['q3']:.3f}; n = {d['n']})"


VERDICT_TEXT = {
    "stands": "the interval contains the threshold, so **0.303 stands**",
    "fires (above)": "the interval's lower end is above the threshold, so **the rule fires (above)**: a higher predict "
                     "time-out rate than the N100's quiet attempts. Claude proposes another reading from "
                     "docs/h285-support-design.md section 4 in the results PR; the researcher decides",
    "fires (below)": "the interval's upper end is below the threshold, so **the rule fires (below)**: a lower predict "
                     "time-out rate than the N100's quiet attempts. Claude proposes another reading from "
                     "docs/h285-support-design.md section 4 in the results PR; the researcher decides",
}


def render_rule(s: dict) -> list[str]:
    r = s.get("rule")
    w = ["## 1. The factor rule (the researcher's decision of 2026-10-15; this alone decides)", "",
         "docs/prereg-open-items.md Part 1 item 1 (#80), from results/decisions.md 2026-10-15 (later) item 12; issue "
         "#67, 2026-10-15 16:57 UTC. 0.303 stands unless the 12-loop luna run's 95% interval for its predict time-out "
         f"rate excludes the N100's quiet rate, {N100_QUIET['predict_timeout']}/{N100_QUIET['attempts']:,} = "
         f"{RULE_THRESHOLD:.6f} (fixed). Read in both directions.", ""]
    if r is None:
        return w + [f"Not read: the rule's run (`{RULE_RUN}`) was not given.", ""]
    w.append(f"- **Run:** `{r['run_id']}` (label {r['label']}): {r['loops']} loops, per n {r['per_n']}; exactly the 12 "
             f"pilot draw-0 cells: {'yes' if r['cells_ok'] else 'no'}; loop exits {r['exit_reasons']}; attempts with two "
             f"records: {r['duplicates']}; torn last lines skipped: {r['torn_lines']}.")
    w.append("- **The trial side:** every committed attempt (a >= 1) counts, reply failures before training included, "
             "whatever state each loop ended in; a predict time-out is `failure_kind == \"predict_timeout\"`. The "
             "stopped 4-loop run is left out. There is no exposure filter.")
    ov = r.get("overlapping_runs") or []
    w.append("- **Other runs given that overlapped this run's window:** " + (
        "; ".join(f"{o['label']} (`{o['run_id']}`), {o['overlap_hours']:.2f} h" for o in ov) if ov else "none")
        + ". (The script sees only the runs it is given; anything else on the 285H is for the results PR to say.)")
    if r["verdict"].startswith("not read"):
        return w + [f"- **{r['verdict']}.**", ""]
    w += [f"- **Predict time-outs:** {r['events']} of {r['attempts']:,} committed attempts = {r['rate']:.6f}.",
          f"- **95% interval** (percentile bootstrap, loops resampled with replacement within each n, {r['reps']:,} "
          f"replicates, seed {r['seed']}): {r['lo']:.6f} to {r['hi']:.6f}.",
          f"- **Reading:** against {RULE_THRESHOLD:.6f}, {VERDICT_TEXT[r['verdict']]}.", "",
          "| loop | n | attempts | predict time-outs | failed |", "|---|---:|---:|---:|---:|"]
    for p in r["per_loop"]:
        w.append(f"| {p['loop']} | {p['n_val']:,} | {p['attempts']} | {p['predict_timeout']} | {p['failed']} |")
    w += ["", "**Limits, stated and not corrected.** With 12 loops the interval is probably too narrow. The trial runs "
          "full-stream F1 (the pilot's config), while M2's F1 is prefix-scored, so the verdict covers the full-stream "
          "predict only and checks no stage-A or completion-container time-outs; the F0/F3 pilots give the first "
          f"prefix-stage evidence on the 285H, reported descriptively against the same {RULE_THRESHOLD:.6f}.", ""]
    w += ["## 2. Reported beside the rule (none of these decides)", ""]
    w.append(f"- **Wilson 95% on attempts:** {r['events']}/{r['attempts']:,} = {pct(r['rate'], 2)} "
             f"({ci(r['wilson'], 2)}), against {pct(RULE_THRESHOLD, 2)}.")
    f = r["failed"]
    w.append(f"- **Failure rate:** {f['events']}/{f['attempts']:,} = {pct(f['rate'], 2)} (Wilson {ci(f['wilson'], 2)}) "
             f"against the N100's quiet {f['n100'][0]}/{f['n100'][1]:,} = {pct(f['n100_rate'], 2)}; difference "
             f"{pp(f['diff'])} (Newcombe 95%).")
    m, qc = s["n100"], s["n100"].get("quiet_counts") or {}
    w.append(f"- **The N100 constants against its record:** the quiet reading of `{m['path']}` gives "
             f"{qc.get('attempts')} attempts, {qc.get('failed')} failed and {qc.get('predict_timeout')} predict time-outs; "
             f"the constants are {N100_QUIET['attempts']}, {N100_QUIET['failed']} and {N100_QUIET['predict_timeout']}: "
             + ("the same." if m.get("matches_rule_constants") else "**they differ.**"))
    r19 = r["row19"]
    w += ["", "**Row 19's paired criterion (reported only).** Per cell, the trial's rate minus the N100's quiet rate on "
          "the same pilot loop; the mean over the cells, with a 95% percentile bootstrap that resamples the cells (loop "
          f"pairs) within each n ({RULE_REPS:,} replicates, seed {r19['seed']}). Material when the interval excludes 0 "
          f"and the mean passes the {r19['margin']} margin (row 19 proposed it for failures; the same margin is applied "
          "to the predict leg).", ""]
    for k, name in (("failed", "failures"), ("predict_timeout", "predict time-outs")):
        d = r19.get(k)
        if d is None:
            w.append(f"- {name}: not computable.")
            continue
        w.append(f"- **{name}:** mean {100 * d['mean']:+.2f} pp ({100 * d['lo']:+.2f} to {100 * d['hi']:+.2f}) over "
                 f"{d['cells']} cells; excludes 0: {'yes' if d['excludes_0'] else 'no'}; passes the margin: "
                 f"{'yes' if d['passes_margin'] else 'no'}; material: {'yes' if d['material'] else 'no'}.")
    if r19["missing"]:
        w.append(f"- Cells left out (no attempts on one side): {', '.join(r19['missing'])}.")
    w += ["", "| cell | n | 285H attempts | failed | predict time-outs | N100 quiet attempts | failed | predict "
          "time-outs | difference: failed | difference: predict time-outs |", "|---|---:|---:|---:|---:|---:|---:|---:|"
          "---:|---:|"]
    for c in r19["cells"]:
        t, n = c["trial"], c["n100"]
        w.append(f"| {c['loop']} | {c['n_val']:,} | {t['attempts']} | {t['failed']} | {t['predict_timeout']} | "
                 f"{n['attempts']} | {n['failed']} | {n['predict_timeout']} | {100 * c['d_failed']:+.1f} pp | "
                 f"{100 * c['d_predict_timeout']:+.1f} pp |")
    mem = s["runs"][r["label"]].get("memory")
    iv = ", ".join(f"{x:g}" for x in ((s.get("memlog") or {}).get("interval_s") or [])) or "—"
    w += ["", f"**Memory at {FULL_LOAD} containers (row 20).** Against the {WSL_MEMORY_GB} GB WSL setting "
          "(`memory=20GB`). Containers running at a memory-log sample are estimated from the records (an attempt's "
          f"container runs from its slot start for its `cpu_seconds`); the log samples every {iv} s, so it misses "
          "peaks between samples and does not show which containers held the memory.", ""]
    if not mem:
        w.append("- No memory log was given, or the run has no container phases.")
    else:
        vp, cp, fv, fc = mem["vmmem_peak"], mem["commit_peak"], mem["full_load_vmmem_peak"], mem["full_load_commit_peak"]
        w.append(f"- {mem['samples']} samples in the run's window ({mem['window_utc'][0]} to {mem['window_utc'][1]}); "
                 f"containers running at the samples: {mem['running_counts']} (most {mem['max_running']}).")
        w.append("- In the window: WSL memory peak "
                 + (f"{vp['value']:.2f} GiB at {vp['utc']} ({vp['running']} running)" if vp else "not read (no WSL "
                    "reading at these samples)")
                 + "; commit charge peak "
                 + (f"{cp['value']:.1f} % at {cp['utc']} ({cp['running']} running)." if cp else "not read."))
        if not mem["full_load_samples"]:
            w.append(f"- **With {FULL_LOAD} or more running:** no sample had {FULL_LOAD} running, so the memory at "
                     f"{FULL_LOAD} was not observed.")
        else:
            w.append(f"- **With {FULL_LOAD} or more running** ({mem['full_load_samples']} samples): WSL memory peak "
                     + (f"{fv['value']:.2f} GiB at {fv['utc']}, against {WSL_MEMORY_GB} GB" if fv else
                        "not read (no WSL reading at those samples)")
                     + "; commit charge peak " + (f"{fc['value']:.1f} %." if fc else "not read."))
    return w + [""]


def render(s: dict, run_id: str, command: str) -> str:
    w = [f"# The 285H's trial loops against the N100 pilot ({run_id})", "",
         f"Generated by `analysis/h285_trials.py` ({command}); do not edit by hand. Issue #67, step 3; "
         "docs/h285-support-design.md section 11. Index 0 (the cached starter) is left out of every count.", ""]
    w += render_rule(s)
    w += ["## 3. Failures, time-outs and the headroom rule, per trial run", "",
          "Sections 3-8 are description: none of them decides (the rule is section 1). Their intervals treat attempts "
          "as independent and, against the N100, treat its quiet rate as sampled.", "",
          "| run | machine (factor) | loops | attempts | failed | predict time-outs | train time-outs | other kinds | "
          "headroom-blocked (of would-accept) | attempt phases at once: as attempts saw it; over busy time (max) | "
          "slots busy (slot-seconds over wall time): run; while every loop ran |",
          "|---|---|---|---:|---|---|---|---|---|---|---|"]
    for label, v in s["runs"].items():
        r, b, c = v["rates"], v["blocked"], v["concurrency"] or {}
        other = ", ".join(f"{k} {n}" for k, n in r["kinds"].items() if k not in ("predict_timeout", "train_timeout"))
        w.append(f"| {label} (`{v['run_id']}`) | {', '.join(v['machines'])} ({', '.join(v['factors'])}) | "
                 f"{len(v['loops'])} | {r['attempts']} | {r['failed']} = {pct(r['failed_rate'])} "
                 f"({ci(r['failed_ci'])}) | {r['predict_timeout']} = {pct(r['predict_timeout_rate'])} "
                 f"({ci(r['predict_timeout_ci'])}) | {r['train_timeout']} = {pct(r['train_timeout_rate'])} | "
                 f"{other or '—'} | {b['blocked']} ({b['would_accept']}) | {num(c.get('attempt_mean'), 2)}; "
                 f"{num(c.get('mean'), 2)} ({c.get('max', '—')}) | {num(c.get('slots_busy_run'), 2)}; "
                 f"{num(c.get('slots_busy_full'), 2)} |")
    cmp = s.get("luna_vs_n100")
    if cmp:
        n1 = s["n100"]
        w += ["", "## 4. luna on the 285H against the N100 pilot's quiet attempts", "",
              f"The N100 side: `{n1['path']}` (SHA256 `{n1['sha256'][:12]}…`), {n1['quiet']} of its {n1['attempts']} "
              f"attempts in the decided quiet reading. The same cells are the {cmp['cells']} pilot loops the luna trial ran.", "",
              "| set | attempts | failed | predict time-outs | train time-outs |", "|---|---:|---|---|---|"]
        lr = s["runs"]["luna"]["rates"]
        for name, r in (("285H luna trial", lr), (f"N100 quiet, same {cmp['cells']} cells", cmp["same_cells"]),
                        ("N100 quiet, all 32 loops", cmp["all_loops"])):
            w.append(f"| {name} | {r['attempts']} | {pct(r['failed_rate'])} ({ci(r['failed_ci'])}) | "
                     f"{pct(r['predict_timeout_rate'])} ({ci(r['predict_timeout_ci'])}) | "
                     f"{pct(r['train_timeout_rate'])} ({ci(r['train_timeout_ci'])}) |")
        w += ["", "Differences, 285H minus N100 (Newcombe 95%):", ""]
        for name, d in ((f"same {cmp['cells']} cells", cmp["diff_same_cells"]), ("all 32 loops", cmp["diff_all_loops"])):
            w.append(f"- {name}: failed {pp(d['failed'])}; predict time-outs {pp(d['predict_timeout'])}; "
                     f"train time-outs {pp(d['train_timeout'])}.")
        w += ["", "## 5. The share of its limit a valid attempt used", "",
              "Median (quartiles; n). predict: `predict_seconds / predict_timeout_s`; train: `train_seconds` over the "
              f"spec's train limit (the N100's {N100_TRAIN_LIMIT_S:g} s).", "",
              "| set | predict | train |", "|---|---|---|"]
        for label, v in s["runs"].items():
            w.append(f"| 285H {label} | {q(v['shares']['predict'])} | {q(v['shares']['train'])} |")
        w.append(f"| N100 quiet, luna's {cmp['cells']} cells | {q(cmp['n100_shares_same_cells']['predict'])} | "
                 f"{q(cmp['n100_shares_same_cells']['train'])} |")
        w.append(f"| N100 quiet, all 32 loops | {q(cmp['n100_shares_all_loops']['predict'])} | "
                 f"{q(cmp['n100_shares_all_loops']['train'])} |")
        lc = s["runs"]["luna"]["concurrency"] or {}
        w += ["", "## 6. The implied factor from the shares of the limit (superseded before the reading; decides "
              "nothing)", "",
              "Claude's own reading rule, written before any trial ended and superseded by the researcher's rule "
              "(section 1); kept as description (module docstring). Its c, the attempt phases open at once, reached "
              f"{lc.get('max', '—')} on 6 slots: it counts phases from the slot to the commit, not running containers. "
              "The readings with c from container slot-seconds over wall time were added after the luna results "
              "(post hoc).", ""]
        rows6 = (("predict (c: attempt phases as attempts saw them)", cmp["factor_predict"]),
                 ("train, beside it (same c)", cmp["factor_train"]),
                 ("predict, post hoc (c: slots busy while every loop ran)", cmp["factor_predict_slots_full"]),
                 ("predict, post hoc (c: slots busy over the whole run)", cmp["factor_predict_slots_run"]))
        for name, f in rows6:
            if f is None:
                w.append(f"- {name}: not computable.")
                continue
            w.append(f"- {name}: observed ratio 285H/N100 of median shares {num(f['observed_ratio'])}; c = "
                     f"{num(f['concurrency'], 2)}, so s(c) = {num(f['slowdown_c'])} and the ratio expected if the factor "
                     f"were right is {num(f['expected_ratio'])}. Implied factor at 6 at once {num(f['implied_factor'])} "
                     f"(95% {num(f['implied_lo'])}-{num(f['implied_hi'])}); the superseded reading's call: {f['call']}.")
        busy = lc.get("slots_busy_full")
        w += ["", "What this does not show: "
              + (f"the luna run kept about {busy:.1f} of 6 slots busy while every loop ran, not 6, so "
                 if busy is not None and busy < 5.5 else "")
              + "these readings lean on the interpolated slowdown s(c), an assumption; the bootstrap resamples "
              f"attempts, not loops ({len(s['runs']['luna']['loops'])} loops), so its interval is too narrow if a "
              "loop's attempts are correlated; GLM-5.3 and sol never ran on the N100."]
    w += ["", "## 7. Cost, wall time and slot-seconds per loop", "",
          f"The pilot's luna cost: ${cited('pilot_cost_per_loop'):.4f} per K = 100 loop at list. compute_g1's 285H "
          f"projection for luna: {s['projection']['at_3']:.1f} slot-s per attempt at 3 at once "
          f"({cited('n100_slot_s_per_attempt')} x {cited('ratio_at_3')}), {s['projection']['at_6']:.1f} at 6 "
          f"(x {cited('s6')}).", "",
          "| run | loop | attempts | valid | wall h | list cost $ | slot-s per attempt |", "|---|---|---:|---:|---:|---:|---:|"]
    for label, v in s["runs"].items():
        for p in v["per_loop"]:
            w.append(f"| {label} | {p['loop']} | {p['attempts']} | {p['valid']} | {num(p['wall_hours'], 2)} | "
                     f"{p['cost_usd_list']:.4f} | {num(p['slot_s_per_attempt'], 1)} |")
    w += ["", "## 8. Memory per run", ""]
    m = s.get("memlog")
    if not m:
        w.append("No memory log was given.")
    else:
        ms = m.get("measures") or {}
        wsl, com = ms.get("vmmem_gib") or {}, ms.get("commit_pct") or {}
        w.append(f"The memory logger (`{s.get('memlog_path')}`): {m.get('samples')} samples over "
                 f"{num(m.get('hours'), 1)} h, WSL peak {num(wsl.get('peak'), 2)} GiB and commit charge peak "
                 f"{num(com.get('peak'), 1)} % over the whole log, against the 2-hour heavy soak's "
                 f"{cited('soak_wsl_peak_gib')} GiB and {cited('soak_commit_peak_pct')} %.")
        w += ["", "| run | samples in its window | most containers running at a sample | WSL peak GiB | "
              "commit charge peak % |", "|---|---:|---:|---:|---:|"]
        for label, v in s["runs"].items():
            mm = v.get("memory") or {}
            vp, cp = mm.get("vmmem_peak") or {}, mm.get("commit_peak") or {}
            w.append(f"| {label} | {mm.get('samples', '—')} | {mm.get('max_running', '—')} | "
                     f"{num(vp.get('value'), 2)} | {num(cp.get('value'), 1)} |")
    return LF.join(w) + LF


def git_info() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"git_commit": run("rev-parse", "HEAD"), "git_dirty_tracked": bool(run("status", "--porcelain",
                                                                                      "--untracked-files=no"))}
    except OSError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_error": str(e)}


RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner's run id rule
LABEL_RE = re.compile(r"^[a-z0-9-]{1,24}$")


def _run_arg(s: str) -> tuple[str, str]:
    label, sep, run = s.partition("=")
    if not sep or not LABEL_RE.match(label) or not RUN_ID_RE.match(run):
        raise argparse.ArgumentTypeError(f"--run takes label=run-id, not {s!r}")
    return label, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", type=_run_arg, required=True, help="label=run-id (luna is compared)")
    ap.add_argument("--run-id", required=True, help="the output folder's name under results/h285-trials/")
    ap.add_argument("--memlog", default=None, help="a memory log's name (results/raw/memlog/<name>.csv)")
    ap.add_argument("--rule-run", default=RULE_RUN, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--contention", type=Path, default=CONTENTION)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--memlog-root", type=Path, default=MEMLOG_ROOT)
    a = ap.parse_args(argv)
    if a.rule_run != RULE_RUN and Path(a.raw_root).resolve() == Path(RAW_ROOT).resolve():
        raise SystemExit(f"--rule-run {a.rule_run!r}: under the default raw root only {RULE_RUN!r}")
    runs = dict(a.run)
    if len(runs) != len(a.run):
        raise SystemExit("each --run label once")
    if len(set(runs.values())) != len(runs):
        raise SystemExit("each run once")
    if not RUN_ID_RE.match(a.run_id):
        raise SystemExit(f"--run-id {a.run_id!r}: letters, digits, '.', '_' and '-' only")
    out = Path(a.out_root) / a.run_id
    if out.exists():
        raise SystemExit(f"{cr.rel(out)} exists; this script never overwrites an output")
    samples, memlog_file, bad = None, None, 0
    if a.memlog:
        mp = Path(a.memlog_root) / f"{a.memlog}.csv"
        b = mp.read_bytes()
        samples, bad = ml.read_rows(b.decode("utf-8"))
        memlog_file = {"path": cr.rel(mp), "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
                       "unreadable_rows": bad}
    s = analyse(runs, a.raw_root, a.contention, samples, a.rule_run, bad)
    s["memlog_path"] = memlog_file["path"] if memlog_file else None
    command = "uv run python -m analysis.h285_trials " + " ".join(
        [f"--run {k}={v}" for k, v in runs.items()] + ([f"--memlog {a.memlog}"] if a.memlog else []) +
        [f"--run-id {a.run_id}"])
    out.mkdir(parents=True)
    meta = {"run_id": a.run_id, "generated_utc": datetime.now(timezone.utc).isoformat(), "command": command,
            **git_info(), "runs": runs, "contention": s["n100"], "memlog": memlog_file, "inputs": s["files"],
            "rule": {"run": a.rule_run, "threshold": RULE_THRESHOLD, "n100_quiet": N100_QUIET, "cells": sorted(RULE_CELLS),
                     "reps": RULE_REPS, "seed": RULE_SEED, "row19_margin": ROW19_MARGIN, "row19_seed": ROW19_SEED},
            "cited": {k: {"value": v, "file": f, "text": t} for k, (v, f, t) in CITED.items()},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__}}
    (out / "summary.json").write_text(json.dumps({k: v for k, v in s.items() if k != "files"}, indent=1,
                                                 sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, a.run_id, command), encoding="utf-8", newline=LF)
    print(json.dumps({"out": cr.rel(out), "factor_rule": (s.get("rule") or {}).get("verdict")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
