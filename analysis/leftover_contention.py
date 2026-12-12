r"""Compute fields only, exploratory, for the decisions entry of 2026-11-01 (#67, the researcher's answer 2(a)): did
stage times on the 285H rise with the number of leftover monitor processes (``analysis/leftover_monitors.py``)?
Like ``analysis/replay_contention_hours.py``, it reads only status, failure stage and kind, stage seconds, the
predict share of its limit, attempt indexes, cell keys and times: no score, loss, label, decision, accept flag or edit
count. F0/F3's predict seconds and predict time-outs are not read (the researcher's answer 12(a), 2026-11-01): stage
B's part of them runs only for an attempt near delta or one its rule would accept, so it depends on scores.

    uv run python analysis/leftover_contention.py --transcript <main session .jsonl> --inputs <inputs.json> [--repo .]
        --out <a file in a gitignored folder>

The leftover count at each moment is ``leftover_monitors.leftovers`` run on the transcripts, each read only up to the
size #153's record holds (``leftover_monitors.recorded_reads``; the researcher's rule of 2026-11-01), with the end
events of the same local inputs file. The runs are Occam (``results/raw/gates/m2-occam``, its reproduction units,
sessions from its meta.json) and F0/F3 (``results/raw/loops/m2-f0f3``, every attempt in ``proposals.jsonl``, sessions
from the start and exit lines of ``results/loops/m2-f0f3/sessions.jsonl``). The leftovers reach Occam sessions 10-16
and F0/F3 sessions 3-4; the run's other sessions are the comparison. Each loop's index-0 record, its starter (status
valid, no train seconds, committed at the loop's start), is not an attempt and is skipped: ``a`` 0, or a kind in
``harness.records.INDEX0_KINDS`` (the N100's review of #154, 2026-11-01). An Occam edit is never index 0.

- **Attempt third** (the approval page's item 21.1, 2026-11-02): third 1 holds attempt indexes 1-50, third 2 51-100 and
  third 3 101-150 (``third``), the thirds of the 150-attempt cap (``MAX_ATTEMPTS``): F0/F3's own index ``a``, and for
  Occam the source edit's (the ``a<index>`` that ends its edit path), whose grid has the same cap. Later attempts are
  heavier, so every cell below lies within one third. An index outside 1-150 is a stop. At K = 100 with failures not
  counting, a loop stops at attempt 100 plus its failures (about 102-103 on average in F0/F3 sessions 3-4), so thirds 1
  and 2 are in effect the two halves of a loop, and third 3 is a tail of a few percent of rows. From that arithmetic,
  some third-3 cells are expected to fall under 20 rows and get no ratio (an expectation, not checked on the records
  before B6).
- **Ratio:** a stage's seconds over the median of its cell across all the run's sessions, from the cell's rows whose
  stage seconds are whole, for cells of at least ``MIN_GROUP`` (20) such rows with a median over 5 s: no ratio comes
  from a reference cell under 20 rows (item 21.1). Occam's cell is (the source loop's instance and n_val, read from
  the edit's path; the unit's stage, validation or full; the attempt third; fit or predict), and its whole rows are
  the units that didn't fail (a crash records its partial seconds and a time-out its limit; the time-outs have their
  own share). F0/F3's cell is (instance, n_val, arm, the attempt third; train), and its whole rows are the attempts
  whose training finished (item 20): status valid, or a failure at a later stage (``failure_stage`` predict or cv,
  ``TRAINED_STAGES``), chosen by stage only, never by ``failed_at`` or a field linked to scores. A train failure
  records its partial seconds or its limit, and a reply failure none.
- **Time-outs:** the share of units (Occam) that failed with ``train_timeout`` or ``predict_timeout``, or of attempts
  (F0/F3) that failed with ``train_timeout``, and for Occam also the predict headroom rule
  (``rules.ACCEPT_BLOCKED_HEADROOM``). Occam's ``predict_fraction`` (the predict container's share of its limit) is
  shown as a median and 90th percentile too, over all its units.
- **Time:** a unit's ``utc`` (Occam) or an attempt's ``committed_utc`` (F0/F3), its session, its 2-hour bin since the
  session's start, and the leftover count then.

It writes, for each run: (1) per session and 2-hour bin, the leftover count's range at the rows' times and the
measures above; (2) the same by leftover-count band across sessions; (3) the reset point, where a restart ended every
leftover (item 21.2): the measures of the 3 hours before it and after it, and the comparison within loop and third.

- **Occam: the 285H's restart at 2026-10-30 13:35:18 UTC,** between sessions 14 and 15. "Before" is the 3 hours of
  units to the end of the last session that started before the restart (or to the restart, if that session has no
  recorded end before it: a hard kill, taken to end at the next start; the output then names the restart as the
  edge), and "after" the 3 hours from the start of the first session that started at or after it, so a session
  hard-killed by the restart doesn't start "after" at the restart (the N100's review). The restart also reset the
  Docker VM's memory growth (the recorded cause of Occam session 14's stop), so this point can't separate the two.
- **F0/F3: Claude's update and restart, within session 4.** Claude Code's update began at 23:19 UTC on 2026-10-31 (to
  the minute; ``UPDATE_START``) and it was back up at 23:23:27; both are a load in themselves. "Before" is the 3 hours
  of attempts to 23:19, and "after" the 3 hours from 23:33:27, 10 minutes after the restart (``SETTLE``; item 21.2).
  The session runs on through both, so Occam's session rule (the N100's nit above) is not used for this reset: the
  check stops unless one F0/F3 session runs from 23:19 or earlier to 23:33:27 or later, but the windows are fixed
  times, not clipped to that session, so if it started under 3 hours before 23:19 or ended under 3 hours after
  23:33:27, a window reaches past it (into another session's attempts, or a time with none). The 2-hour bin holding
  23:19-23:33 is marked ``*`` in F0/F3's table, and only there: that reset is F0/F3's, and a mark in Occam's table
  would add a time to Occam's sessions. The attempts of 23:19-23:33:27 are in neither window, but they are in the
  by-leftover-count bands, each in the band of its leftover count then, and the output says so beside the mark.
- **Within loop and third** (item 21.1): a comparison cell is (loop, Occam's or F0/F3's cell, attempt third, stage),
  the loop being the source loop for Occam and the loop folder for F0/F3. In each, the whole rows of the "after"
  window are compared with those of the "before" window as medians: the cell's ratio is the median after over the
  median before, and a cell with fewer than ``MIN_GROUP`` (20) whole rows on either side, or a median before of 5 s
  or less, is "few" and gives no ratio (the "before" side is its reference cell, so no ratio comes from one under 20
  rows). The summary rule: per stage, the line gives the median and 90th percentile of the cells' ratios, each cell
  weighing the same, or "few" when fewer than ``MIN_GROUP`` cells have one, as every group of the output does. No
  cell is written by itself, and no loop id and no count of rows, cells or loops is written. Each cell needs 20 whole
  rows on each side of the reset in one loop and third, so F0/F3's within-loop line will almost surely read "few": at
  most 24 cells can exist, one per loop running across 23:19-23:33:27, and at session 4's pace typically 0-3 of them
  qualify. Occam's line likely reads "few" too.

A session with no recorded end (a hard kill) is taken to end at the next session's start. An Occam session with no
reproduction units (one that paused, or hit its time limit, while describing) is skipped and named in the output (the
researcher's answer 11(a)).

**A limit: Occam's cell pools different edits.** Its cell (instance, n_val, stage, third) holds the reproductions of
every edit from those loops in that third, and edits differ in how long they take. So the mix of edits over time
confounds the per-bin ratios, and the reset point compares different edits too, within loop and third as well. On the
N100, the time-outs clustered by loop, not by hour.

Other limits, found in review (2026-11-01):
- Occam runs a session's reproductions in (namespace, instance, draw) order, so within a session the edit mix moves
  with the hour bin in a fixed order, not at random.
- F0/F3's cell (instance, n_val, arm, third) pools proposals, loops and draws the same way, and its sessions 3-4
  (draws 4-7) ran other draws than the comparison sessions 1-2 (draws 0-3).
- Failed units are left out of Occam's ratios, and one kind of failure is not chance: Occam's headroom rule fails a
  unit whose predict was slow, so where slowness tripped the rule the predict ratio understates it (the headroom share
  and the predict share of its limit show it). F0/F3's train ratio reads every attempt whose training finished,
  chosen by stage (item 20, above), so which attempts it reads doesn't depend on scores. But an F0/F3 row is placed at
  its ``committed_utc``, which trails its training by what ran after it: its predict stage, F0's CV, and for some
  attempts a stage-B completion or near-delta rescore (one its rule would accept, or one near delta) and a purity
  check (every attempt its rule would accept, and a sample drawn by attempt index; ``harness/loop.py``, ``_stage_b``
  and ``_purity``; ``harness/config.py``, purity). So a row's time, and with it its bin, window and leftover count,
  trails its training by a delay that depends on scores, slightly.
- Time-outs counted: Occam's ``train_timeout`` and ``predict_timeout``, F0/F3's ``train_timeout``. F0's
  ``cv_timeout``, F0/F3's predict time-outs (a stage-B completion's among them), a completion's ``predict_error``,
  the ``full_timeout`` of an unresolved near-delta rescore (whose attempt stays valid) and a purity container's
  time-out (recorded as ``impure``; ``harness/evaluator.py``, ``purity``; run for attempts the rule would accept and a
  sample) are not counted. F0's CV container (``cv_seconds_used``) is not read.
- The windows after a reset need not be free of leftovers. F0/F3's has some again from 23:54 UTC, about 20 minutes
  into its window (#153's ``summary.md``), so for most of its 3 hours. The output shows each window's range.
- F0/F3's comparison sessions ran beside a heavier watcher (measured later that day, in
  ``results/contention/side-loads-20261101``): sessions 1-2 beside watchers that asked ``detach status`` about every
  job, about 0.7-0.9 of a core; sessions 3-4, the ones the leftovers reached, beside one that asked about its own job,
  under 0.05 of a core. So F0/F3's comparison mixes the two loads, and they point opposite ways. All of Occam's
  sessions had the same light watcher.
- No comparison session is load-free (the approval page's item 9, 2026-11-01): watchers, memory loggers and checks
  by hand ran beside every session, the leftovers aside (``results/contention/side-loads-20261101``), and Claude Code
  itself ran at Normal priority beside every session (item 21.3). The unknown about older Claude Code versions (on
  2.1.309 a monitor of another shape, a single command or a bash loop, is cleaned up, but older versions can't be
  tested now, so it can't be ruled out that one outlived its time limit; ``analysis/leftover_monitors.py``) reaches
  exactly the comparison sessions, Occam 1-9 and F0/F3 1-2 (item 21.3). So the comparison is between loads, not
  against none.

**No count is written.** A count of Occam's units would give the grid's accepted-edit count, so the output holds only
medians, 90th percentiles and shares, and a group with fewer than 20 units or attempts is shown as "few" with no
measures; the comparison within loop and third gives only the median and p90 over its cells, or "few", with no cell,
loop id or count of its own. The time-out and headroom-rule shares are given only in bands (0, under 1%, 1-2%, 2-5%,
5-10%, 10% or more; each band holds its lower bound), never as values: at two significant figures, a group with one
time-out gives its size (0.043 fits only 23), and summing the groups would come close to the run's unit count. (The
predict share of its limit is a container's fraction, not a share of units, and is shown as a median and p90.)
Besides these, the file holds the session and 2-hour bin labels, the mark on F0/F3's bin that holds the update (with
the update's start and the end of the 10 minutes after the restart), the Occam sessions skipped, each group's
leftover-count range (a count of monitor processes, not of units), the reset windows' two times, and a header with the
script's commit and the SHA256 of what it read (no sizes). F0/F3 is written the same way.

**Nobody reads the output before B6** (the gate sessions and F0/F3 sessions 3-4, decided 2026-11-01; and every Occam
session is a gate session), so ``--out`` must be a new file whose folder is itself gitignored (not a file pattern such
as ``*.npy`` in a tracked folder) and which is ignored itself (not freed by a negation such as ``!X/*.txt``), checked
before any folder is made; its name, as given and once resolved, must hold no ':' other than the drive's
(``<ignored file>:x`` passes the other checks and would write into a hidden Windows file stream of that file, such as
one of ``private/master_seed``; the N100's review of #154), refused before anything is made; the file is created at
once, before anything is read, and removed again on a stop while still empty, so that it can never replace an inputs
file, a gate record or ``private/master_seed``; and the script fails loudly instead of writing a wrong file. It stops
with an error, printing no count, no path, no time and no session, if the inputs' end events don't hold both reset
times, compared at whole seconds (a stale inputs file stretches every leftover's span and would still pass the overlap
stop below; the N100's review), if any reproduction unit's edit path doesn't parse, if an attempt index is outside
1-150, if nothing was read for a run, if most of Occam's sessions have no reproduction units, if an F0/F3 session has no
attempts (item 19: each F0/F3 session ran all its 48 loops, so an empty one almost surely means a wrong input file), if
no unit or attempt of a run falls at a time with a leftover (13(a): both runs had some, so that would mean a wrong
``--transcript`` or inputs file), if a stage's seconds are missing from most of a run's rows that should have them
whole, if no session gives an edge of Occam's reset windows, or if no F0/F3 session runs through Claude's update and
restart (a stale or wrong sessions.jsonl). Any other exception stops it with a message naming only the exception's type,
so no edit path, loop id or count can reach it (item 9). On success it prints only where it wrote, with the user folder
as ~.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import statistics as stt
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import leftover_monitors as lm  # run as a script: its own folder comes first on sys.path
except ImportError:
    from analysis import leftover_monitors as lm
from harness import records, rules

REPO_ROOT = Path(__file__).resolve().parents[1]
RESETS = {"m2-occam": "2026-10-30T13:35:18Z", "m2-f0f3": "2026-10-31T23:23:27Z"}  # both among the inputs' end events
RESET_TEXT = {  # (what the reset is, where "before" ends, where "after" starts), as the output words them
    "m2-occam": ("the 285H's restart", "the end of the last session before it",
                 "the start of the first session at or after it"),
    "m2-f0f3": ("Claude's restart", "the start of Claude's update", "10 minutes after the restart")}
AT_RESET = "the restart itself, as the last session before it has no recorded end before it"  # Occam's hard kill
UPDATE_START = "2026-10-31T23:19:00Z"  # Claude Code's update began, to the minute (leftover_monitors.CLAUDE_RESTART)
SETTLE = timedelta(minutes=10)  # F0/F3's "after" starts this long after Claude's restart (item 21.2)
WINDOW = timedelta(hours=3)
STAGES = {"m2-occam": ("fit", "predict"), "m2-f0f3": ("train",)}
TRAINED_STAGES = ("predict", "cv")  # the §3.4 failure stages after training (records.FAILURES; loop._run): item 20
MAX_ATTEMPTS = 150  # "a 150-attempt cap": the "comment" of harness/configs/m2-f1-grid.json and m2-f0f3.json
THIRD = MAX_ATTEMPTS // 3  # attempts 1-50, 51-100, 101-150
MIN_GROUP = 20
BANDS = ((0, 0), (1, 9), (10, 19), (20, 29), (30, 10 ** 6))
SHARE_BANDS = ((0.01, "under 1%"), (0.02, "1-2%"), (0.05, "2-5%"), (0.10, "5-10%"))  # (upper bound, label)
# <source run>/<loop id>/a<attempt>, the loop id <namespace>-<instance>-d<draw>-n<n_val>-... (gates/common.py,
# Edit.edit_id; harness/config.py, loop_id)
EDIT_PATH = re.compile(r"^[^/]+/((.+)-d\d+-n(\d+)-[^/]*)/a(\d+)$")


def ts(s) -> datetime | None:
    return lm.ts(s) if isinstance(s, str) and s else None


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def third(run: str, a) -> int:
    """The attempt third of attempt index ``a``: 1 for attempts 1-50, 2 for 51-100, 3 for 101-150 (item 21.1). Stops,
    printing no index, count, path or loop, if ``a`` is not a whole number in 1-150."""
    if not (_number(a) and float(a).is_integer() and 1 <= a <= MAX_ATTEMPTS):
        raise SystemExit(f"{run}: an attempt index is missing or outside 1-{MAX_ATTEMPTS} (no index, count, path or "
                         "loop is printed)")
    return (int(a) - 1) // THIRD + 1


def occam_sessions(raw: Path) -> list[tuple[datetime, datetime | None]]:
    """(start, end) of each Occam session; one with no finished_utc (a hard kill) ends at the next session's start."""
    m = json.loads((raw / "gates" / "m2-occam" / "meta.json").read_text(encoding="utf-8"))
    starts = [ts(s["started_utc"]) for s in m["sessions"]]
    return [(t0, ts(s.get("finished_utc")) or (starts[i + 1] if i + 1 < len(starts) else None))
            for i, (t0, s) in enumerate(zip(starts, m["sessions"]))]


def loop_sessions(repo: Path, run: str) -> list[tuple[datetime, datetime | None]]:
    """(start, end) of each session in a loop run's sessions.jsonl. As in ``compute_measured.loop_sessions``, an exit
    belongs to a start only if it comes before the next start, and a start with no exit (a hard kill) ends at the next
    start."""
    lines = [json.loads(x) for x in open(repo / "results" / "loops" / run / "sessions.jsonl", encoding="utf-8")
             if x.strip()]
    starts = [ts(x["utc"]) for x in lines if x.get("type") == "start"]
    exits = [ts(x["utc"]) for x in lines if x.get("type") == "exit"]
    out = []
    for i, t0 in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        out.append((t0, next((e for e in exits if e > t0 and (nxt is None or e <= nxt)), nxt)))
    return out


def occam_units(raw: Path) -> list[dict]:
    """Each reproduction unit's time, source loop (from its edit path), attempt third (the source edit's), cell, fit
    and predict seconds and failure kind."""
    out = []
    for line in open(raw / "gates" / "m2-occam" / "units.jsonl", encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") != "reproduce":
            continue
        m = EDIT_PATH.match(str(r.get("edit") or ""))
        if not m:
            raise SystemExit(f"m2-occam: a reproduction unit's edit path doesn't parse as {EDIT_PATH.pattern} "
                             "(no path or count is printed)")
        th = third("m2-occam", int(m.group(4)))
        if not ts(r.get("utc")):
            continue
        sec = r.get("seconds") or {}
        kind = r.get("failure_kind") if r.get("status") == "failed" else None
        out.append({"t": ts(r["utc"]), "loop": m.group(1), "third": th,
                    "cell": (m.group(2), m.group(3), r.get("stage")), "ok": r.get("status") != "failed",
                    "seconds": {"fit": sec.get("fit"), "predict": sec.get("predict")},
                    "timeout": kind in ("train_timeout", "predict_timeout"),
                    "headroom": kind == rules.ACCEPT_BLOCKED_HEADROOM, "pf": r.get("predict_fraction")})
    return out


def f0f3_attempts(raw: Path) -> list[dict]:
    """Each attempt's train seconds, whether its training finished (``ok``: status valid, or a failure at a stage in
    ``TRAINED_STAGES``; item 20) and whether it failed with ``train_timeout``; its predict fields are not read (12(a)).
    Each loop's index-0 starter record is skipped (``a`` 0, or a kind in ``records.INDEX0_KINDS``)."""
    out = []
    for p in sorted(glob.glob(str(raw / "loops" / "m2-f0f3" / "loops" / "*" / "proposals.jsonl"))):
        loop = Path(p).parent.name
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (_number(r.get("a")) and r["a"] == 0) or r.get("proposer_kind") in records.INDEX0_KINDS:
                continue
            th = third("m2-f0f3", r.get("a"))
            if not ts(r.get("committed_utc")):
                continue
            kind = r.get("failure_kind") if r.get("status") != "valid" else None
            trained = r.get("status") == "valid" or (r.get("status") == "failed"
                                                      and r.get("failure_stage") in TRAINED_STAGES)
            out.append({"t": ts(r["committed_utc"]), "loop": loop, "third": th,
                        "cell": (r.get("instance_id"), r.get("n_val"), r.get("arm")),
                        "ok": trained, "seconds": {"train": r.get("train_seconds")},
                        "timeout": kind == "train_timeout", "headroom": None, "pf": None})
    return out


def _sha_of(items: list[str]) -> str:
    """One SHA256 over a list of strings (file hashes), in order."""
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def check_seconds(run: str, rows: list[dict], stages: tuple[str, ...]) -> None:
    """Stop, printing no count, if a stage's seconds are missing from most of the run's rows that should have them
    whole (``ok``: Occam's units that didn't fail, F0/F3's attempts whose training finished)."""
    ok = [r for r in rows if r["ok"]]
    for st in stages:
        if not ok or 2 * sum(not _number(r["seconds"][st]) for r in ok) > len(ok):
            raise SystemExit(f"{run}: {st} seconds are missing from most of its {what(run)} that should have them "
                             "(no count is printed)")


def what(run: str) -> str:
    return "reproduction units" if run == "m2-occam" else "attempts"


def check_read(run: str, rows: list[dict]) -> None:
    """Stop, printing no count, if nothing was read for the run (a wrong path, or a renamed kind or time field)."""
    if not rows:
        raise SystemExit(f"{run}: no {what(run)} were read (check the path and the kind and time fields)")


def check_sessions(run: str, rows: list[dict], sessions) -> list[int]:
    """The run's sessions with no rows. Occam's are skipped (11(a)) unless most of its sessions have none, since a
    wrong time or session field would empty most of them; an F0/F3 session with none is a stop (item 19: each ran all
    its loops). A stop names no session and prints no count."""
    empty = sorted(set(range(1, len(sessions) + 1)) - {r["session"] for r in rows})
    if run == "m2-occam":
        if 2 * len(empty) > len(sessions):
            raise SystemExit(f"{run}: most of its sessions have no {what(run)} (none is named, and no count is "
                             "printed)")
    elif empty:
        raise SystemExit(f"{run}: a session has no {what(run)} (none is named, and no count is printed)")
    return empty


def check_overlap(run: str, rows: list[dict]) -> None:
    """Stop, printing no count, if no row of the run falls at a time with a leftover (13(a)): both runs had some
    (#153's ``summary.md``), so that would mean a wrong ``--transcript`` or inputs file."""
    if not any(r["n"] > 0 for r in rows):
        raise SystemExit(f"{run}: none of its {what(run)} falls at a time with a leftover (check --transcript and "
                         "--inputs; no count is printed)")


def check_resets(ends: list[datetime]) -> None:
    """Stop, printing no count, time or path, unless both ``RESETS`` times are among the inputs' end events, compared
    at whole seconds (an end event recorded with a fraction, such as 23:23:27.412, still matches): with one missing,
    every leftover's span runs on to a later end, so the overlap stop still passes on a stale inputs file (the N100's
    review of #154)."""
    if not {lm.ts(x).replace(microsecond=0) for x in RESETS.values()} <= {x.replace(microsecond=0) for x in ends}:
        raise SystemExit("the inputs' end events don't hold both reset times (check --inputs; no count, time or path "
                         "is printed)")


def place(rows: list[dict], sessions, n_at) -> list[dict]:
    """Each row's session (1-based), 2-hour bin since its start and leftover count; rows outside sessions dropped."""
    out = []
    for r in rows:
        k = next((i + 1 for i, (a, b) in enumerate(sessions) if r["t"] >= a and (b is None or r["t"] <= b)), None)
        if k is None:
            continue
        r["session"], r["bin"] = k, int((r["t"] - sessions[k - 1][0]).total_seconds() // 7200) * 2
        r["n"] = n_at(r["t"])
        out.append(r)
    return out


def _whole(r: dict):
    """(stage, seconds) for each stage of a row whose stage seconds are whole (``ok``) and positive."""
    if r["ok"]:
        for st, s in r["seconds"].items():
            if _number(s) and s > 0:
                yield st, float(s)


def ratios(rows: list[dict]) -> None:
    """Each row's stage seconds over the median of its cell (cell, attempt third, stage), from whole rows only (a
    failed row gets no ratio and adds nothing to its cell's median), for cells of at least ``MIN_GROUP`` whole rows
    whose median is over 5 s (item 21.1: no ratio comes from a reference cell under 20 rows)."""
    cells = defaultdict(list)
    for r in rows:
        for st, s in _whole(r):
            cells[(r["cell"], r["third"], st)].append(s)
    med = {c: stt.median(v) for c, v in cells.items() if len(v) >= MIN_GROUP}
    for r in rows:
        r["ratio"] = {}
        for st, s in _whole(r):
            m = med.get((r["cell"], r["third"], st), 0)
            if m > 5:
                r["ratio"][st] = s / m


def update_gap(run: str) -> tuple[datetime, datetime] | None:
    """What the marked bin holds (item 21.2): Claude's update, its restart and the 10 minutes after, 23:19 to 23:33:27
    UTC on 2026-10-31, for F0/F3 only (a mark in Occam's table would add a time to Occam's sessions)."""
    return (lm.ts(UPDATE_START), lm.ts(RESETS[run]) + SETTLE) if run == "m2-f0f3" else None


def reset_windows(run: str, sessions) -> dict[str, tuple[datetime, datetime]]:
    """The 3-hour windows before and after the run's reset (item 21.2), each [start, end). F0/F3's (Claude's restart,
    within its session 4): "before" to the update's start, "after" from 10 minutes after the restart; fixed times, not
    clipped to the session, but it stops unless one session runs from the update's start or earlier to the end of the
    10 minutes or later (or has no end), since the windows assume one does. Occam's (the 285H's restart, between
    sessions): "before" to the end of the last session that started before the restart (at most the restart), "after"
    from the start of the first session that started at or after it, so a session hard-killed by the restart, taken to
    end at the next start, doesn't start "after" at the restart (the N100's review). Stops, naming no time, if no
    session gives an edge."""
    gap = update_gap(run)
    if gap:
        if not any(s[0] <= gap[0] and (s[1] is None or s[1] >= gap[1]) for s in sessions):
            raise SystemExit(f"{run}: no session runs through Claude's update and restart (check its sessions.jsonl; "
                             "no count, time or path is printed)")
        b_end, a_start = gap
    else:
        reset = lm.ts(RESETS[run])
        before = [s for s in sessions if s[0] < reset]
        after = [s for s in sessions if s[0] >= reset]
        if not before or not after:
            raise SystemExit(f"{run}: no session starts before its reset, or none at or after it (no count, time or "
                             "path is printed)")
        last = max(before, key=lambda s: s[0])
        b_end = min(reset, last[1]) if last[1] else reset
        a_start = min(s[0] for s in after)
    return {"before": (b_end - WINDOW, b_end), "after": (a_start, a_start + WINDOW)}


def within(rows: list[dict], win: dict, stages: tuple[str, ...]) -> str:
    """The comparison within loop and attempt third at a reset (item 21.1). A comparison cell is (loop, cell, third,
    stage); its ratio is the median of its whole rows in the "after" window over the median of those in the "before"
    window (its reference cell), and a cell with fewer than ``MIN_GROUP`` whole rows on either side, or a median
    before of 5 s or less, is "few" and gives none. Summarised per stage as the median/p90 of the cells' ratios (each
    cell weighs the same), or "few" when fewer than ``MIN_GROUP`` cells have one: no cell is written by itself, and no
    loop id or count."""
    (b0, b1), (a0, a1) = win["before"], win["after"]
    side = {"before": defaultdict(list), "after": defaultdict(list)}
    for r in rows:
        at = "before" if b0 <= r["t"] < b1 else "after" if a0 <= r["t"] < a1 else None
        if at:
            for st, s in _whole(r):
                side[at][(r["loop"], r["cell"], r["third"], st)].append(s)
    got = defaultdict(list)
    for k, ref in side["before"].items():
        aft = side["after"].get(k, [])
        if len(ref) >= MIN_GROUP and len(aft) >= MIN_GROUP and stt.median(ref) > 5:
            got[k[3]].append(stt.median(aft) / stt.median(ref))
    return "; ".join(f"{st} {stt.median(got[st]):.2f}/{_p90(got[st]):.2f}" if len(got[st]) >= MIN_GROUP
                     else f"{st} few" for st in stages)


def _p90(v: list[float]) -> float:
    v = sorted(v)
    return v[int(0.9 * (len(v) - 1))]


def _share(x: float) -> str:
    """A share as a band, never a value (each band holds its lower bound)."""
    if x == 0:
        return "0"
    return next((label for hi, label in SHARE_BANDS if x < hi), "10% or more")


def measures(rows: list[dict], stages: tuple[str, ...], occam: bool) -> str:
    if len(rows) < MIN_GROUP:
        return "few"
    bits = []
    for st in stages:
        v = [r["ratio"][st] for r in rows if st in r["ratio"]]
        bits.append(f"{st} {stt.median(v):.2f}/{_p90(v):.2f}" if len(v) >= MIN_GROUP else f"{st} few")
    bits.append(f"{'time-outs' if occam else 'train time-outs'} {_share(sum(r['timeout'] for r in rows) / len(rows))}")
    if occam:
        bits.append(f"headroom {_share(sum(bool(r['headroom']) for r in rows) / len(rows))}")
        pf = [float(r["pf"]) for r in rows if isinstance(r["pf"], (int, float))]
        bits.append(f"predict share of limit {stt.median(pf):.2f}/{_p90(pf):.2f}" if len(pf) >= MIN_GROUP
                    else "predict share of limit few")
    return "; ".join(bits)


def report(run: str, rows: list[dict], sessions, stages: tuple[str, ...], n_range, skipped: list[int]) -> list[str]:
    occam = run == "m2-occam"
    out = [f"== {run}: ratio median/p90 per stage (time over its cell's median, a cell within one attempt third), "
           + ("time-out share (a band); headroom-rule share (a band); predict share of its limit, median/p90" if occam
              else "train_timeout share (a band)")]
    if skipped:
        out.append(f"-- sessions with no {what(run)}, skipped: {', '.join(map(str, skipped))}")
    win, gap = reset_windows(run, sessions), update_gap(run)
    out.append(f"-- per session and 2-hour bin since the session's start (the leftover count's range at the "
               f"{what(run)}' times in the bin)"
               + (f"; * marks a bin holding {gap[0]:%Y-%m-%d %H:%M}-{gap[1]:%H:%M} UTC, Claude's update, its restart "
                  "and the 10 minutes after, whose attempts are in neither reset window but are in the bands below"
                  if gap else ""))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["session"], r["bin"])].append(r)
    for (k, b), g in sorted(groups.items()):
        ns = [r["n"] for r in g]
        start = sessions[k - 1][0] + timedelta(hours=b)
        mark = " *" if gap and start < gap[1] and gap[0] < start + timedelta(hours=2) else ""
        out.append(f"  session {k:>2} h{b:>2}-{b + 2:<2} leftovers {min(ns)}-{max(ns)}{mark}: "
                   f"{measures(g, stages, occam)}")
    out.append("-- by leftover count, all sessions")
    for lo, hi in BANDS:
        g = [r for r in rows if lo <= r["n"] <= hi]
        if g:
            out.append(f"  {lo}-{hi if hi < 10 ** 6 else 'more'}: {measures(g, stages, occam)}")
    who, to_, from_ = RESET_TEXT[run]
    b_end, a_start = win["before"][1], win["after"][0]
    if b_end == lm.ts(RESETS[run]):  # Occam's last session before the restart has no recorded end before it
        to_ = AT_RESET
    out.append(f"-- the reset at {RESETS[run]} ({who}): the 3 hours of {what(run)} before it (to "
               f"{b_end:%Y-%m-%d %H:%M}, {to_}) and after it (from {a_start:%Y-%m-%d %H:%M}, {from_}); the leftover "
               f"range is over the window's time, {what(run)} or not")
    for side, (t0, t1) in win.items():
        g = [r for r in rows if t0 <= r["t"] < t1]
        lo, hi = n_range(t0, t1)
        out.append(f"  {side} (leftovers {lo}-{hi}): {measures(g, stages, occam)}")
    out.append(f"  after over before, median over median within each loop and attempt third (median/p90 over those "
               f"cells): {within(rows, win, stages)}")
    return out


def check(repo: Path, strays: list[dict], ends: list[datetime]) -> list[str]:
    """The output's lines for both runs under ``repo``, from the leftovers (``leftover_monitors.leftovers``) and the
    end events; every stop is raised here."""
    check_resets(ends)
    raw = repo / "results" / "raw"
    for s in strays:
        s["until"] = next((x for x in ends if x > s["kill"]), None)

    def n_at(t: datetime) -> int:
        return sum(1 for s in strays if s["kill"] <= t and (s["until"] is None or t < s["until"]))

    marks = sorted({x for s in strays for x in (s["kill"], s["until"]) if x})

    def n_range(t0: datetime, t1: datetime) -> tuple[int, int]:
        """The fewest and most leftovers at any time in [t0, t1): the count changes only at a kill or an end."""
        ns = [n_at(p) for p in [t0] + [x for x in marks if t0 < x < t1]]
        return min(ns), max(ns)

    lines = []
    for run, rows, sessions in (("m2-occam", occam_units(raw), occam_sessions(raw)),
                                ("m2-f0f3", f0f3_attempts(raw), loop_sessions(repo, "m2-f0f3"))):
        check_read(run, rows)
        check_seconds(run, rows, STAGES[run])
        rows = place(rows, sessions, n_at)
        skipped = check_sessions(run, rows, sessions)
        check_overlap(run, rows)
        ratios(rows)
        lines += report(run, rows, sessions, STAGES[run], n_range, skipped) + [""]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--inputs", required=True, help="leftover_monitors' local inputs file (its end events are used)")
    ap.add_argument("--out", required=True, help="the output file, in a gitignored folder")
    ap.add_argument("--repo", default=".", help="the checkout whose results/ to read (default: the current folder)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    # A ':' past the drive names a Windows file stream (<ignored file>:x). The path as given is checked too: resolve()
    # turns a part such as "s:t" into a drive of its own (Python 3.12 on Windows), so the resolved path can lose it.
    if any(":" in str(p)[len(p.drive):] for p in (Path(a.out), out)):
        raise SystemExit("the output's name holds ':' (a Windows file stream); nothing ran")
    if out.exists():  # never replaces a file: an inputs file, a gate record, private/master_seed or an earlier report
        raise SystemExit(f"{lm.scrub(str(out))} exists already; the output never replaces a file")
    base = next(p for p in out.parents if p.is_dir())  # checked before any folder is made; git's own text not shown
    # The folder itself (not a file pattern such as *.npy in a tracked folder), and the file too (a negation such as
    # !X/*.txt beside X/* leaves the folder "ignored" but the file not).
    for p in (str(out.parent) + os.sep, str(out)):
        if subprocess.run(["git", "-C", str(base), "check-ignore", "-q", p], capture_output=True).returncode != 0:
            raise SystemExit(f"{lm.scrub(str(out))} is not in a gitignored folder; the output stays local until B6")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        out.open("x").close()  # made now, so that a file appearing there while the run reads is never replaced
    except OSError:
        raise SystemExit(f"{lm.scrub(str(out))} exists already; the output never replaces a file") from None
    try:
        return _run(a, out)
    except BaseException:
        if out.is_file() and out.stat().st_size == 0:  # the empty file made above, on a stop
            out.unlink()
        raise


def _run(a, out: Path) -> int:
    repo = Path(a.repo)
    ends = sorted(lm.ts(e["utc"]) for e in json.loads(Path(a.inputs).read_text(encoding="utf-8"))["ends"])
    strays, read, _, _ = lm.leftovers(a.transcript, lm.recorded_reads()[0])
    raw = repo / "results" / "raw"
    occam_dir, f0f3_dir = raw / "gates" / "m2-occam", raw / "loops" / "m2-f0f3" / "loops"
    proposals = sorted(f0f3_dir.glob("*/proposals.jsonl"))
    lines = [f"# analysis/leftover_contention.py: LOCAL and unread until B6; {lm.git_info()}; "
             f"run {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC",
             "# read (SHA256 only, no sizes): transcripts " + _sha_of([x["sha256"] for x in read])
             + f"; inputs file {lm.sha256(Path(a.inputs))}; m2-occam meta.json {lm.sha256(occam_dir / 'meta.json')}, "
             f"units.jsonl {lm.sha256(occam_dir / 'units.jsonl')}; m2-f0f3 sessions.jsonl "
             f"{lm.sha256(repo / 'results' / 'loops' / 'm2-f0f3' / 'sessions.jsonl')}, proposals files "
             + _sha_of([f"{p.relative_to(f0f3_dir).as_posix()} {lm.sha256(p)}" for p in proposals])
             + f"; --repo {lm.scrub(str(repo.resolve()))}"]
    lm.write(out, "\n".join(lines + check(repo, strays, ends)))
    print(f"wrote {lm.scrub(str(out))}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    """``main``, with any exception other than the script's own stops turned into a message naming only its type:
    a traceback or an exception's text could quote an edit path, a loop id or a value (item 9)."""
    try:
        return main(argv)
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        raise SystemExit(f"stopped on an unexpected {type(e).__name__} (its message is not printed)") from None


if __name__ == "__main__":
    raise SystemExit(cli())
