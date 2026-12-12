"""The 285H's load trial and its rule (issue #67; the researcher's decision of 2026-10-16, "option (a) for the factor";
approved with #89 as recommended on 2026-10-16, with the review's changes 1-10 and the Flex safeguards 11-12).

    uv run python -m analysis.h285_load_trial --preflight            # before the start: 6 slots, or exit 1
    uv run python -m analysis.h285_load_trial --progress             # during the run (prints no rate)
    uv run python -m analysis.h285_load_trial --memlog trial --run-id h285-load-rule-<date>   # the one reading

**Why this trial.** The 12-loop luna trial's factor rule fired below (results/h285-trials/h285-factor-rule-20261015:
50 predict time-outs in 1,280 attempts, 95% interval 0.010450 to 0.075941, against 0.077945), but that trial kept only
about 4.2 of the 285H's 6 slots busy, held there by the OpenAI provider's limit of 4 requests at once, and a post hoc
what-if projected the opposite direction at 6 (h285-factor-whatif-20261015). The researcher chose a short luna trial
at the grid's load, with its rule written and approved before it runs. **Disclosure:** the trial responds to a rule
that fired after the researcher had seen the 12-loop rates (the 285H session showed them at 2026-10-15 11:41 UTC).
This rule is written before any of this trial's rows exist. Nobody looks at its rates until the one reading: this
script, ``analysis/h285_trials.py``, ``analysis/h285_whatif.py`` and ``analysis/h285_rule_verify.py`` refuse to
report the run until all 24 loops have ended, and the progress command (``--progress``) prints only loop states,
attempts, spend, slot use and the last session start or exit line's type, time and exit reason.

**The researcher's decisions (#89, 2026-10-16, "Approve #89 as recommended"):** the OpenAI request limit goes from 4
to 24, permanently (it also sets M2's load on the 285H); the factor mapping is 0.303 x R as coded; the order is this
trial, then sol's second loop, then GLM-5.3 as far as M1's cap allows; the load threshold stays at 5.5 of 6; and in
each "stop and ask" branch the proposal is stated now (the researcher still decides): interval entirely above and R
not entirely above 1 (its interval spans 1 or lies below 1, or R is not computable), Claude proposes 0.318; entirely
below and R not entirely below 1, Claude proposes 0.292; a failed load check (or any other gate below), nothing is
chosen in advance and the N100 session brings the researcher the gate figures only.

**The trial.** ``harness/configs/h285-trial-luna-load.json``: the pilot's luna settings, machine h285 (factor 0.303,
6 slots), 24 loops all in flight, on the pilot cells with N100 quiet counterparts (``LOAD_CELLS``: pool-000, pool-003,
pool-007 and pool-029, each at n = 200, 2,000 and 20,000, draws 0 and 1), run id ``LOAD_RUN``, alone on the 285H.
**How it runs (stated in advance):** before the pre-flight, every finished detached launch record under
``results/raw/runs/`` whose name starts with neither ``loops-`` nor ``memlog-`` (the timing-h285-* and other finished
runs) is renamed from ``launch.json`` to ``launch.json.done``, once ``uv run python -m bottomless.detach status``
shows it not alive: ``harness.slots`` counts such a record as a live worker when it cannot read the process's
creation time (a reused PID), and the slot pool re-reads them every 10 minutes. Then one session starts, once
``--preflight`` prints ``"eligible": 6`` and exits 0; any other output is a hard stop (stop and ask, and do not
start). The start, detached, with no time limit:
``uv run python -m bottomless.detach start --name loops-trial-luna24 -- uv run python -m harness.runner run --config
harness/configs/h285-trial-luna-load.json --run-id h285-trial-luna24-20261016``; the memory logger keeps running
(``uv run python -m bottomless.detach start --name memlog-trial -- uv run python -m analysis.memlog run --name trial``
if it is not). A resume follows only a soft stop or a crash, exactly: a session exit of ``api errors``, ``network
unavailable``, ``docker unavailable`` or ``error``, or a crash with no exit line (``RESUMABLE_EXITS``). It is resumed
once, at once, with the same command and run id, all paused loops together, after ``--preflight`` prints 6 again
(else stop and ask without resuming); never one loop alone after the others have ended. After any other exit (``api
config``, ``model mismatch``, ``budget``, ``paused``, ``time limit``, ``stopped by request``) stop and ask without
resuming: a stop by request is not a soft stop. A second stop means stop and ask, without reading. ``--progress``
prints the last session start or exit line's type, time and exit reason, so no other file need be opened. During the
run only ``--progress`` is read: ``status.json`` is never printed or opened whole (its per-loop failure counts were
seen during the 12-loop run), ``harness.runner status`` is not used for this run, and the committed ``meta.json``'s
final block is not read before the one reading. Flex only: no fallback to the standard tier (#89, 2026-10-16); 429s
are unbilled, retried (5 s base, x2, 120 s cap, 6 tries) and never counted toward the API-error guard. If slots in
use stay below 6 for 30 minutes while loops wait for a slot, the 285H stops the run gracefully (``runner stop``) and
asks; this reads no rate. If not every loop is done by ``DEADLINE_UTC`` (2026-10-18 12:00 UTC), stop and ask.

**The rule.**
1. **Gates, read before the rate (none reads a rate):**
   - the run is exactly the 24 cells, every spec at machine h285 and factor 0.303, no attempt recorded twice;
   - at most ``MAX_SESSIONS`` = 2 sessions (one resume), each started on all 24 loops with all 6 slots eligible; a
     resume only after a soft stop or a crash (``RESUMABLE_EXITS``, or no exit of its own), and no later session in
     which one loop alone committed attempts; a session's own exit is the one whose ``spend_usd_before`` matches its
     start, so a refused restart's exit line closes nothing;
   - every attempt committed by ``DEADLINE_UTC``;
   - **the load check:** the slots the run kept busy while every loop ran must be at least ``MIN_SLOTS_BUSY`` = 5.5
     of 6: container slot-seconds (``cpu_seconds``) of the attempts committed in the window, over the **live** time
     of the window, which runs from the first container phase to the earliest of the loops' last commits of an
     attempt that ran a container (a reply failure has no container phase); time when no runner session was live
     (between an exit or a crash and the next start) is left out;
   - **the Flex check:** reply failures whose final error kind is ``rate_limited`` must be at most ``FLEX_MAX_SHARE``
     = 5% of the committed attempts. (In this harness a call whose retries all end in 429 pauses the loop for 10
     minutes and repeats the same attempt, so it never commits as a reply failure: this count reads 0 by
     construction. The ledger's rate-limited tries and the loops' API pauses are reported beside it.)

   If any gate fails: **stop and ask**, and the outputs hold only the gate figures (load, sessions, failure counts),
   never the rate, its interval, R or anything computed from the predict time-outs.
2. **The statistic,** as the confirmed rule's (``analysis/h285_trials.py``): every committed attempt (a >= 1) of
   ``LOAD_RUN`` counts, reply failures included, whatever state each loop ended in; a predict time-out is
   ``failure_kind == "predict_timeout"``; the estimate is total time-outs over total attempts; its interval is the
   two-sided 95% percentile bootstrap resampling loops with replacement within each n (8 per n), ``REPS`` = 10,000
   replicates, seed ``LOAD_SEED``; it is set against 270/3,464 = 0.077945, a fixed constant, in both directions.
3. **What each outcome means** (every gate passed):
   - **the interval contains 0.077945:** the grid uses **0.303**, whatever R says;
   - **it lies entirely above:** the grid uses **0.303 x R**, rounded half to even to 3 decimals, if R's 95% interval
     lies entirely above 1; otherwise (R's interval spans 1, lies below 1, or R is not computable) stop and ask, and
     Claude proposes 0.318;
   - **it lies entirely below:** **0.303 x R** if R's interval lies entirely below 1; otherwise stop and ask, and
     Claude proposes 0.292. Which of the three cases it was is reported beside the outcome (``r_case``).

   R is the ratio of median predict shares (each valid attempt's ``predict_seconds / predict_timeout_s``, and each
   predict time-out's, censored at its limit so at least 1), this trial's over the N100 quiet attempts' on the same
   24 cells; not computable (so stop and ask) if half or more of either side's shares are censored. R's interval:
   cells (a trial loop with the N100 loop of the same id) resampled with replacement within each n, ``REPS``
   replicates, seed ``SHARE_SEED``. R scales the limits so the median share of its limit an attempt uses matches the
   N100's; at 6 busy slots no slowdown correction is needed. **R's bias:** a loop adapts when its limits are too
   tight (it sees time-outs and the 0.8 headroom block, and backs off), which pulls its shares down; so in the
   "above" branch R is pulled toward 1 and 0.303 x R is a lower bound on the factor needed. An R outcome triggers a
   follow-up PR (the h285 profile and specs) for the researcher.
4. **Read once,** after every one of the 24 loops has ended (``loop.json`` says ``done``: exit done or truncated; any
   other exit is a pause). Until then this script refuses to run on the trial at all, and never writes over an
   output; ``--load-run`` cannot name another run under the default raw root.

**Reported beside it (none decides; only when every gate passed):** the Wilson 95% interval on attempts; the failure
rate against 412/3,464; row 19's by-cell differences against the N100's quiet attempts on the same 24 cells, with the
per-cell table; the rate per n; the predict time-out rate among attempts that reached a container phase, with the
same loop bootstrap (seed ``CONTAINER_SEED``), for both sides; R with its interval, R per n, the train-share ratio
and the train time-out rates on both sides. **Always reported:** the load seen by every attempt (each committed
attempt's time-averaged containers running during its own container window, averaged over attempts) and the share of
attempts committed after the load window ended; the reply failures by final error kind, as counts and shares of
committed attempts, for this trial and the N100's quiet attempts on the same 24 cells; the ledger's failed tries by
error kind and the loops' API pauses; the WSL memory at the memory log's samples with 6 containers running, against
the 20 GB setting (row 20); and the 12-loop trial's figures, recomputed from its records by the same code (no new
reading).

**Limits, stated and not corrected:** full-stream F1 only (M2's F1 is prefix-scored), so the verdict covers the
full-stream predict and no stage-A or completion containers; 24 loops, so the intervals are probably too narrow; R
matches the centre of the share distribution, not its tail, and is biased toward 1 as above; the threshold is the
N100's quiet rate over all 32 pilot loops (7.72% on these 24 cells). An attempt's container window starts at created
+ API + slot wait, and the API seconds are the successful try's only, so under API retries a window sits earlier than
it ran (the load every attempt saw and the memory alignment drift; the load gate's slot-seconds do not). A crashed
session's idle tail, from its last commit to the crash, is left out of live time; a resume's ramp-up and a stop's
drain lower the measured load slightly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import numpy as np

from analysis import h285_trials as ht
from analysis import memlog as ml

LOAD_RUN = "h285-trial-luna24-20261016"
LOAD_CELLS = frozenset((i, n, d) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for n in (200, 2000, 20000)
                       for d in (0, 1))  # (instance_id, n_val, draw): h285-trial-luna-load.json's cells
MACHINE = "h285"
THRESHOLD = ht.RULE_THRESHOLD  # 270/3,464, fixed
REPS = 10_000
LOAD_SEED, SHARE_SEED, CONTAINER_SEED = 2026101624, 2026101625, 2026101626
MIN_SLOTS_BUSY = 5.5
SLOTS = 6
MAX_SESSIONS = 2  # the first and at most one resume
DEADLINE_UTC = "2026-10-18T12:00:00+00:00"
FLEX_MAX_SHARE = 0.05
FACTOR = ht.FACTOR  # 0.303, the factor the trial runs at
# In a "stop and ask" branch with R not entirely on the rate's side of 1 (it spans 1, lies on the other side, or is
# not computable), by the interval's side (#89, 2026-10-16).
PROPOSED = {"above": 0.318, "below": 0.292}
COMMITTED_ROOT = ht.REPO_ROOT / "results" / "loops"
LF = "\n"


def refuse_before_the_end(run: str, loops: dict, ends: dict) -> None:
    """Read once, after every loop has ended: until then the run is not reported at all."""
    open_ = sorted(f for f in loops if not (ends.get(f) or {}).get("done"))
    if open_ or len(loops) < len(LOAD_CELLS):
        raise SystemExit(f"{run}: {len(open_)} of its {len(loops)} loops have not ended ({len(LOAD_CELLS)} expected). "
                         "The load trial's rule is read once, after all of them end, with no interim look at the rate, "
                         "so this script does not report the run before then.")


def round3(x: float) -> float:
    return float(Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN))


def slots_text(x: float | None) -> str:
    """Slots busy, rounded down to 3 decimals, so a failed check never prints as the threshold."""
    return "—" if x is None else f"{math.floor(x * 1000) / 1000:.3f}"


# the gates: none reads a rate -----------------------------------------------------------------------------------------
def read_sessions(committed_root: Path, run: str, files: dict) -> list[dict]:
    p = Path(committed_root) / run / "sessions.jsonl"
    if not p.is_file():
        return []
    b = p.read_bytes()
    files[f"committed:loops/{run}/sessions.jsonl"] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    out = []
    for line in b.decode("utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _session_spans(sessions: list[dict]) -> list[dict]:
    """Each session: its start line and its own exit line (the exit whose ``spend_usd_before`` is the start's; a
    refused or early-error session writes an exit with no start, and that exit closes nothing), or None (a crash)."""
    marks = [(ht.pc.parse_ts(s.get("utc")), s) for s in sessions if s.get("type") in ("start", "exit")]
    marks = [(t, s) for t, s in marks if t is not None]
    out = []
    for t, s in marks:
        if s["type"] == "start":
            out.append({"start": t, "line": s, "exit": None, "exit_line": None})
        elif out and out[-1]["exit"] is None and s.get("spend_usd_before") == out[-1]["line"].get("spend_usd_before"):
            out[-1].update(exit=t, exit_line=s)
    return out


def live_intervals(sessions: list[dict], rows: list[dict]) -> list[tuple[float, float]]:
    """When a runner session was live: each start to its own exit; a session with no exit of its own (a crash) to its
    last commit before the next start (or its start, if it committed nothing)."""
    spans = _session_spans(sessions)
    commits = sorted(t for t in (ht.pc.parse_ts(r.get("committed_utc")) for r in rows) if t is not None)
    out = []
    for i, sp in enumerate(spans):
        if sp["exit"] is not None:
            out.append((sp["start"], sp["exit"]))
        else:
            nxt = spans[i + 1]["start"] if i + 1 < len(spans) else math.inf
            last = [c for c in commits if sp["start"] <= c < nxt]
            out.append((sp["start"], last[-1] if last else sp["start"]))
    return out


def container_windows(rows: list[dict]) -> list[tuple[float, float]]:
    """Each attempt's container window: from its slot start (created + API + slot wait) for its ``cpu_seconds``."""
    out = []
    for r in rows:
        p = ht._phase(r)
        c = ht._f(r.get("cpu_seconds"))
        if p and c and c > 0:
            out.append((p[0], p[0] + c))
    return out


def attempt_load(rows: list[dict]) -> float | None:
    """The load every attempt saw: for each committed attempt with a container window, the time-averaged number of
    container windows open during its own (itself included), averaged over those attempts."""
    win = container_windows(rows)
    if not win:
        return None
    ev = sorted([(a, 1) for a, _ in win] + [(b, -1) for _, b in win])
    ts, cs, cur = [ev[0][0]], [], 0
    for t, d in ev:
        if t > ts[-1]:
            cs.append(cur)
            ts.append(t)
        cur += d
    t_arr, c_arr = np.asarray(ts), np.asarray(cs, dtype=float)
    area = np.concatenate([[0.0], np.cumsum(c_arr * np.diff(t_arr))])
    seen = [(np.interp(b, t_arr, area) - np.interp(a, t_arr, area)) / (b - a) for a, b in win]
    return float(np.mean(seen))


def load_check(rows: list[dict], live: list[tuple[float, float]]) -> dict:
    """Slots busy while every loop ran, over the live time of the window (module docstring, gate 1)."""
    ph = [(r, ht._phase(r)) for r in rows]
    ph = [(r, p) for r, p in ph if p]
    out = {"slots_busy_full": None, "window_utc": None, "window_hours": None, "live_hours": None,
           "not_live_hours": None, "attempt_load": attempt_load(rows), "share_after_window": None}
    if not ph:
        return out
    t0 = min(p[0] for _, p in ph)
    last: dict[str, float] = {}
    for r, p in ph:
        last[r["_folder"]] = max(last.get(r["_folder"], p[1]), p[1])
    tf = min(last.values())
    live_s = sum(max(0.0, min(b, tf) - max(a, t0)) for a, b in live)
    cpu = sum(ht._f(r.get("cpu_seconds")) or 0.0 for r, p in ph if p[1] <= tf)
    commits = [ht.pc.parse_ts(r.get("committed_utc")) for r in rows]
    commits = [c for c in commits if c is not None]
    out.update(slots_busy_full=cpu / live_s if live_s > 0 else None, window_utc=[ht._iso(t0), ht._iso(tf)],
               window_hours=(tf - t0) / 3600.0, live_hours=live_s / 3600.0, not_live_hours=(tf - t0 - live_s) / 3600.0,
               share_after_window=sum(c > tf for c in commits) / len(commits) if commits else None)
    return out


# A resume follows only a soft stop or a crash (module docstring): the session exits a resume may follow, exactly the
# list of #89 (2026-10-16). A crash leaves no exit of its own; any other exit means stop and ask without resuming.
RESUMABLE_EXITS = ("api errors", "network unavailable", "docker unavailable", "error")


def session_check(sessions: list[dict], loops: dict, rows: list[dict]) -> dict:
    """The sessions gate's figures: how many sessions; any not started on every loop (``--only``) or with fewer than
    6 eligible slots; any resume after an exit that is not a soft stop or a crash; and any later session in which one
    loop alone committed attempts (a loop resumed alone after the others had ended)."""
    spans = _session_spans(sessions)
    ids = set(loops)
    partial = [i for i, sp in enumerate(spans) if not ids <= set(sp["line"].get("loops") or [])]
    few_slots = [i for i, sp in enumerate(spans) if len(sp["line"].get("slots_eligible") or []) < SLOTS]
    after = [{"session": i, "after": spans[i - 1]["exit_line"].get("exit_reason")} for i in range(1, len(spans))
             if spans[i - 1]["exit_line"] is not None
             and spans[i - 1]["exit_line"].get("exit_reason") not in RESUMABLE_EXITS]
    alone = []
    for i in range(1, len(spans)):
        nxt = spans[i + 1]["start"] if i + 1 < len(spans) else math.inf
        who = {r["_folder"] for r in rows
               if spans[i]["start"] <= (ht.pc.parse_ts(r.get("committed_utc")) or -math.inf) < nxt}
        if len(who) == 1:
            alone.append({"session": i, "loop": next(iter(who))})
    return {"sessions": len(spans), "exits": [(sp["exit_line"] or {}).get("exit_reason", "crash") for sp in spans],
            "sessions_without_every_loop": partial, "sessions_with_fewer_slots": few_slots,
            "resumed_after": after, "resumed_alone": alone,
            "slots_eligible": [len(sp["line"].get("slots_eligible") or []) for sp in spans]}


def reply_failures(kinds: list[tuple[str, str]], attempts: int) -> dict:
    """Reply-stage failures by final error kind: counts and shares of committed attempts."""
    c = Counter(k for stage, k in kinds if stage == "reply")
    return {"attempts": attempts, "by_kind": {k: {"count": n, "share": n / attempts if attempts else None}
                                              for k, n in sorted(c.items())},
            "rate_limited": c.get("rate_limited", 0),
            "rate_limited_share": c.get("rate_limited", 0) / attempts if attempts else None}


FINAL_KINDS = ("rate_limited", "server", "transport", "bad_response", "network_down", "config")  # #89, change 11


def _final_kind(rec: dict) -> str:
    """A failed try's error kind: ``call_failed`` records it; ``call_unknown`` (possibly billed) leads its reason with
    it ("transport: ...")."""
    if rec.get("type") == "call_failed":
        return rec.get("error_kind") or "unknown"
    reason = str(rec.get("reason") or "")
    head = reason.split(":", 1)[0].strip()
    return "bad_response" if head.startswith("bad response") else (head or "unknown")


def ledger_failures(raw_root: Path, run: str, files: dict, rows: list[dict]) -> dict:
    """The API failures, by final error kind (#89, change 11). In this harness none commits: an exhausted try raises
    ``ProposerPaused`` and the loop waits (10 minutes for "api", 60 s for "network") and repeats the same attempt, and
    a config error stops the loop. So the episodes are read from the loops' API pauses (events.jsonl ``api_pause``),
    each with the final kind of its attempt's last failed try before it in the ledger; reported as counts and as
    shares of committed attempts. Also every failed try by kind (``call_failed``: unbilled, 429 among them;
    ``call_unknown``: possibly billed; a ``call`` with a ``problem``: a 200 that was a bad response or a model
    mismatch) and the completed calls; and, from the committed rows, the reply-stage failures of the six kinds."""
    attempts = len(rows)
    base = Path(raw_root) / "loops" / run
    ledger, events = [], []
    for name, sink in (("ledger.jsonl", ledger), ("events.jsonl", events)):
        p = base / name
        if not p.is_file():
            continue
        b = p.read_bytes()
        files[f"raw:loops/{run}/{name}"] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        for line in b.decode("utf-8").splitlines():
            try:
                sink.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    tries: dict[str, int] = {}
    calls = 0
    by_attempt: dict[tuple, list[tuple[float, str]]] = {}
    for x in ledger:
        t = x.get("type")
        if t == "call" and not x.get("problem"):
            calls += 1
        elif t in ("call_failed", "call_unknown", "call"):
            k = x["problem"] if t == "call" else _final_kind(x)
            tries[k] = tries.get(k, 0) + 1
            ts = ht.pc.parse_ts(x.get("utc"))
            by_attempt.setdefault((x.get("loop_id"), x.get("a")), []).append((ts if ts is not None else -math.inf, k))
    episodes: dict[str, dict[str, int]] = {}
    paused = set()
    for e in events:
        if e.get("event") != "api_pause":
            continue
        te = ht.pc.parse_ts(e.get("utc"))
        before = [k for ts, k in by_attempt.get((e.get("loop_id"), e.get("a")), []) if te is None or ts <= te]
        k = before[-1] if before else "unknown"
        d = episodes.setdefault(str(e.get("reason")), {})
        d[k] = d.get(k, 0) + 1
        paused.add((e.get("loop_id"), e.get("a")))
    share = (lambda n: n / attempts if attempts else None)
    committed = Counter(r.get("failure_kind") for r in rows
                        if r.get("status") != "valid" and r.get("failure_stage") == "reply")
    return {"committed_by_kind": {k: {"count": committed.get(k, 0), "share": share(committed.get(k, 0))}
                                  for k in FINAL_KINDS}, "attempts": attempts,
            "exhausted": {r: {k: {"count": n, "share": share(n)} for k, n in sorted(d.items())}
                          for r, d in sorted(episodes.items())},
            "attempts_paused": len(paused), "attempts_paused_share": share(len(paused)),
            "failed_tries_by_kind": dict(sorted(tries.items())), "calls": calls}


def gates(cells_ok: bool, dupes: int, sess: dict, last_commit: float | None, load: dict, flex: dict) -> list[dict]:
    deadline = ht.pc.parse_ts(DEADLINE_UTC)
    g = [{"gate": "cells", "ok": cells_ok and not dupes,
          "why": "the run is exactly the 24 cells at h285 and 0.303, no attempt recorded twice" if cells_ok and not dupes
          else ("the run is not exactly the 24 cells at h285 and 0.303" if not cells_ok else
                f"{dupes} attempts have more than one record")},
         {"gate": "sessions", "ok": 1 <= sess["sessions"] <= MAX_SESSIONS and not sess["sessions_without_every_loop"]
          and not sess["sessions_with_fewer_slots"] and not sess["resumed_after"] and not sess["resumed_alone"],
          "why": f"{sess['sessions']} sessions (at most {MAX_SESSIONS}), their exits {sess['exits']}; sessions not "
                 f"started on every loop: {sess['sessions_without_every_loop'] or 'none'}; slots eligible at each start: "
                 f"{sess['slots_eligible']}; resumes after an exit that is not a soft stop or a crash: "
                 f"{sess['resumed_after'] or 'none'}; a loop resumed alone: {sess['resumed_alone'] or 'none'}"},
         {"gate": "deadline", "ok": last_commit is not None and last_commit <= deadline,
          "why": f"the last commit {ht._iso(last_commit)}, against {DEADLINE_UTC}"},
         {"gate": "load", "ok": load["slots_busy_full"] is not None and load["slots_busy_full"] >= MIN_SLOTS_BUSY,
          "why": f"slots busy while every loop ran {slots_text(load['slots_busy_full'])} of {SLOTS} over its live time, "
                 f"against at least {MIN_SLOTS_BUSY}"},
         {"gate": "flex", "ok": flex["rate_limited_share"] is not None and flex["rate_limited_share"] <= FLEX_MAX_SHARE,
          "why": f"reply failures with final kind rate_limited {flex['rate_limited']} of {flex['attempts']} committed "
                 f"attempts, against at most {FLEX_MAX_SHARE:.0%}"}]
    return g


# the rule ---------------------------------------------------------------------------------------------------------------
def _shares(rows: list[dict], kind, num: str, den) -> np.ndarray:
    """Shares of a limit: each valid attempt's ``num`` over its limit, and each time-out of that stage censored at its
    limit (at least 1)."""
    out = []
    for r in rows:
        x, lim = ht._f(r.get(num)), den(r)
        k = kind(r)
        if r.get("status") == "valid":
            if x is not None and lim:
                out.append(x / lim)
        elif k == ("predict_timeout" if num == "predict_seconds" else "train_timeout"):
            out.append(max(1.0, x / lim) if x is not None and lim else 1.0)
    return np.asarray(out, dtype=float)


def _pred_limit(r: dict) -> float | None:
    return ht._f(r.get("predict_timeout_s"))


def share_ratio(loops: dict[str, list[dict]], specs: dict[str, dict], n100_rows: list[dict], reps: int = REPS,
                seed: int = SHARE_SEED) -> dict:
    """R = the median predict share on the trial over the N100 quiet attempts' on the same cells, and its 95%
    percentile bootstrap: cells (a trial loop with the N100 loop of the same id) resampled with replacement within
    each n, in loop-id order per n in increasing order. A share is ``predict_seconds / predict_timeout_s`` of a valid
    attempt; a predict time-out counts too, censored at its limit, so at least 1. R is not computable (``ratio``
    None, with ``reason``) when half or more of either side's shares are censored, since its median would then be, or
    when no cell has shares on both sides. Beside it: R per n (no interval)."""
    cells = []
    for folder in sorted(loops):
        t = _shares([r for r in loops[folder] if ht._is_attempt(r)], ht.trial_kind, "predict_seconds", _pred_limit)
        q = _shares([r for r in n100_rows if r["loop_id"] == folder], ht.n100_kind, "predict_seconds", _pred_limit)
        if t.size and q.size:
            cells.append(((specs.get(folder) or {}).get("n_val"), t, q))
    if not cells:
        return {"ratio": None, "lo": None, "hi": None, "reason": "no cell has shares on both sides", "cells": 0}
    t_all, q_all = np.concatenate([c[1] for c in cells]), np.concatenate([c[2] for c in cells])
    groups: dict = {}
    for c in cells:
        groups.setdefault(c[0], []).append(c)
    order = sorted(groups, key=ht._n_order)
    per_n = {str(n): float(np.median(np.concatenate([c[1] for c in groups[n]])) /
                           np.median(np.concatenate([c[2] for c in groups[n]]))) for n in order}
    base = {"cells": len(cells), "trial_shares": int(t_all.size), "trial_censored": int((t_all >= 1).sum()),
            "n100_shares": int(q_all.size), "n100_censored": int((q_all >= 1).sum()), "reps": reps, "seed": seed,
            "trial_median": float(np.median(t_all)), "n100_median": float(np.median(q_all)), "per_n": per_n}
    if (t_all >= 1).mean() >= 0.5 or (q_all >= 1).mean() >= 0.5 or np.median(q_all) <= 0:
        return {**base, "ratio": None, "lo": None, "hi": None,
                "reason": f"{base['trial_censored']} of {base['trial_shares']} trial shares and {base['n100_censored']} "
                          f"of {base['n100_shares']} N100 shares are censored (half or more on one side)"}
    rng = np.random.default_rng(seed)
    idx = {n: rng.integers(0, len(groups[n]), size=(reps, len(groups[n]))) for n in order}
    out = np.empty(reps)
    for k in range(reps):
        pick = [groups[n][j] for n in order for j in idx[n][k]]
        out[k] = np.median(np.concatenate([c[1] for c in pick])) / np.median(np.concatenate([c[2] for c in pick]))
    lo, hi = (float(x) for x in np.quantile(out, [0.025, 0.975]))
    return {**base, "ratio": float(np.median(t_all) / np.median(q_all)), "lo": lo, "hi": hi, "reason": None}


def train_beside(loops: dict[str, list[dict]], specs: dict[str, dict], n100_rows: list[dict]) -> dict:
    """Beside R (deciding nothing): the train time-out rates on both sides and the train-share ratio (median share of
    the train limit, time-outs censored at at least 1; the N100's limit is 300 s)."""
    t_rows = [{**r, "_folder": f} for f in sorted(loops) for r in loops[f] if ht._is_attempt(r)]
    q_rows = [r for r in n100_rows if r["loop_id"] in loops]

    def tl(r):
        return ht._f(((specs.get(r["_folder"]) or {}).get("limits") or {}).get("train_seconds"))
    t = _shares(t_rows, ht.trial_kind, "train_seconds", tl)
    q = _shares(q_rows, ht.n100_kind, "train_seconds", lambda r: ht.N100_TRAIN_LIMIT_S)
    tt = sum(ht.trial_kind(r) == "train_timeout" for r in t_rows)
    qt = sum(ht.n100_kind(r) == "train_timeout" for r in q_rows)
    return {"trial_train_timeouts": tt, "trial_attempts": len(t_rows),
            "trial_rate": tt / len(t_rows) if t_rows else None, "n100_train_timeouts": qt,
            "n100_attempts": len(q_rows), "n100_rate": qt / len(q_rows) if q_rows else None,
            "train_share_ratio": float(np.median(t) / np.median(q)) if t.size and q.size and np.median(q) > 0
            else None}


def container_rate(counts_t: list[dict], counts_q: list[dict]) -> dict:
    """Beside the rule: the predict time-out rate among attempts that reached a container phase, total over total
    with the loop bootstrap within n (seed ``CONTAINER_SEED``), for both sides."""
    return {"trial": ht.cluster_rate(counts_t, "predict_timeout", reps=REPS, seed=CONTAINER_SEED),
            "n100": ht.cluster_rate(counts_q, "predict_timeout", reps=REPS, seed=CONTAINER_SEED)}


def _container_counts(loops: dict[str, list[dict]], specs: dict[str, dict], n100_rows: list[dict]) -> tuple:
    t, q = [], []
    for folder in sorted(loops):
        recs = [r for r in loops[folder] if ht._is_attempt(r) and ht._f(r.get("train_seconds")) is not None]
        n = (specs.get(folder) or {}).get("n_val")
        t.append({"loop": folder, "n_val": n, "attempts": len(recs),
                  "predict_timeout": sum(r.get("failure_kind") == "predict_timeout" for r in recs)})
        rows = [r for r in n100_rows if r["loop_id"] == folder and r.get("train_seconds") is not None]
        q.append({"loop": folder, "n_val": n, "attempts": len(rows),
                  "predict_timeout": sum(ht.n100_kind(r) == "predict_timeout" for r in rows)})
    return [p for p in t if p["attempts"]], [p for p in q if p["attempts"]]


def outcome(verdict: str, slots_full: float | None, r: dict | None) -> dict:
    """The rule's outcome after the gates (module docstring, item 3): the factor the grid uses, or stop and ask, and
    why, with the proposal stated in advance."""
    if slots_full is None or slots_full < MIN_SLOTS_BUSY:
        return {"factor": None, "action": "stop and ask",
                "why": f"the load check failed: slots busy while every loop ran {slots_text(slots_full)} < "
                       f"{MIN_SLOTS_BUSY}, so the trial did not test the grid's load; nothing is chosen in advance"}
    if verdict == "stands":
        return {"factor": FACTOR, "action": "the grid uses 0.303", "why": "the interval contains 0.077945"}
    side = "above" if verdict == "fires (above)" else "below"
    tail = f"; Claude proposes {PROPOSED[side]:.3f} (stated in advance, #89)"
    if r is None or r.get("ratio") is None:
        return {"factor": None, "action": "stop and ask", "r_case": "not computable",
                "why": f"the interval lies entirely {side}, but R is not computable"
                       + (f" ({r['reason']})" if r and r.get("reason") else "") + tail}
    if not ((r["lo"] > 1) if side == "above" else (r["hi"] < 1)):  # R not entirely on the rate's side of 1
        case = "lies on the other side of 1" if ((r["hi"] < 1) if side == "above" else (r["lo"] > 1)) else "spans 1"
        return {"factor": None, "action": "stop and ask", "r_case": case,
                "why": f"the interval lies entirely {side}, but R's interval ({r['lo']:.4f}-{r['hi']:.4f}) {case}"
                       + tail}
    f = round3(FACTOR * r["ratio"])
    return {"factor": f, "action": f"the grid uses {f:.3f}",
            "why": f"the interval lies entirely {side}, and R = {r['ratio']:.4f} (95% {r['lo']:.4f}-{r['hi']:.4f}) "
                   f"lies entirely {side} 1: 0.303 x R = {FACTOR * r['ratio']:.5f}, rounded half to even; a follow-up "
                   "PR sets the h285 profile and specs, for the researcher"}


def per_n(counts: list[dict]) -> dict:
    out: dict = {}
    for p in counts:
        d = out.setdefault(str(p["n_val"]), {"loops": 0, "attempts": 0, "predict_timeout": 0, "failed": 0})
        for k in ("attempts", "predict_timeout", "failed"):
            d[k] += p[k]
        d["loops"] += 1
    for d in out.values():
        d["rate"] = d["predict_timeout"] / d["attempts"] if d["attempts"] else None
        d["wilson"] = ht.wilson(d["predict_timeout"], d["attempts"])
    return out


def twelve_loop(raw_root: Path, files: dict) -> dict | None:
    """The 12-loop trial's figures for comparison, recomputed from its records by the confirmed rule's code (its
    statistic, seed and records unchanged, so the numbers are the one reading's)."""
    try:
        loops, specs, ends = ht.read_run(raw_root, ht.RULE_RUN, files)
    except SystemExit:
        return None
    rows = ht.attempts_of(loops)
    counts = ht.per_loop_counts(loops, specs)
    c = ht.cluster_rate(counts, "predict_timeout")
    busy = ht.slots_busy(rows)
    return {"run_id": ht.RULE_RUN, **(c or {}), "verdict": ht.rule_verdict(c["lo"], c["hi"]) if c else None,
            "slots_busy_full": busy["slots_busy_full"], "slots_busy_run": busy["slots_busy_run"],
            "failed": sum(p["failed"] for p in counts)}


def analyse(run: str = LOAD_RUN, raw_root: Path = ht.RAW_ROOT, contention: Path = ht.CONTENTION,
            memlog: list[dict] | None = None, memlog_bad: int = 0, committed_root: Path = COMMITTED_ROOT) -> dict:
    files: dict = {}
    loops, specs, ends = ht.read_run(raw_root, run, files)
    refuse_before_the_end(run, loops, ends)
    torn = files["_torn"][run]
    rows = ht.attempts_of(loops)
    n100_rows, n100_meta = ht.n100_quiet(contention)
    same = [r for r in n100_rows if r["loop_id"] in loops]
    # the gates, before any rate
    cells = [((specs.get(f) or {}).get("instance_id"), (specs.get(f) or {}).get("n_val"), (specs.get(f) or {}).get("draw"))
             for f in sorted(loops)]
    cells_ok = (len(cells) == len(LOAD_CELLS) and set(cells) == LOAD_CELLS
                and all((s or {}).get("machine") == MACHINE and (s or {}).get("machine_time_factor") == FACTOR
                        for s in specs.values()))
    sessions = read_sessions(committed_root, run, files)
    sess = session_check(sessions, loops, rows)
    load = load_check(rows, live_intervals(sessions, rows))
    commits = [t for t in (ht.pc.parse_ts(r.get("committed_utc")) for r in rows) if t is not None]
    flex = reply_failures([(r.get("failure_stage"), r.get("failure_kind")) for r in rows if r.get("status") != "valid"],
                          len(rows))
    flex_n100 = reply_failures([(r.get("failure_stage"), r["outcome"]) for r in same if r["status"] != "valid"],
                               len(same))
    g = gates(cells_ok, ht.duplicates(rows), sess, max(commits) if commits else None, load, flex)
    rule = {"run_id": run, "threshold": THRESHOLD, "reps": REPS, "seed": LOAD_SEED, "min_slots_busy": MIN_SLOTS_BUSY,
            "loops": len(loops), "per_n_loops": dict(Counter(str(c[1]) for c in cells)), "cells_ok": cells_ok,
            "exit_reasons": dict(Counter(str((ends.get(f) or {}).get("exit_reason")) for f in loops)),
            "duplicates": ht.duplicates(rows), "torn_lines": torn, "sessions": sess, "load": load, "gates": g,
            "withheld": not all(x["ok"] for x in g)}
    always = {"flex": flex, "flex_n100": flex_n100, "ledger": ledger_failures(raw_root, run, files, rows),
              "memory": ht.memory_in_run(memlog, rows) if memlog is not None else None}
    out = {"rule": rule, "always": always, "beside": None, "n100": n100_meta, "twelve_loop": twelve_loop(raw_root, files),
           "memlog": ml.summarise_rows(memlog, memlog_bad, float(ht.WSL_MEMORY_GB)) if memlog is not None else None}
    if rule["withheld"]:
        failed = [x["gate"] for x in g if not x["ok"]]
        rule["verdict"] = "not read: " + ", ".join(failed) + " gate failed"
        rule["outcome"] = {"factor": None, "action": "stop and ask",
                           "why": "; ".join(x["why"] for x in g if not x["ok"]) + ". Only the gate figures are "
                                  "reported; nothing is chosen in advance"}
    else:
        counts = ht.per_loop_counts(loops, specs)
        c = ht.cluster_rate(counts, "predict_timeout", reps=REPS, seed=LOAD_SEED)
        r = share_ratio(loops, specs, n100_rows)
        rule.update(c)
        rule["verdict"] = ht.rule_verdict(c["lo"], c["hi"])
        rule["wilson"] = ht.wilson(c["events"], c["attempts"])
        rule["outcome"] = outcome(rule["verdict"], load["slots_busy_full"], r)
        rule["share_ratio"] = r
        lr = ht.rates(rows, ht.trial_kind)
        ct, cq = _container_counts(loops, specs, n100_rows)
        out["beside"] = {
            "failed": {"events": lr["failed"], "attempts": lr["attempts"], "rate": lr["failed_rate"],
                       "wilson": lr["failed_ci"], "n100": [ht.N100_QUIET["failed"], ht.N100_QUIET["attempts"]],
                       "diff": ht.newcombe(lr["failed"], lr["attempts"], ht.N100_QUIET["failed"],
                                           ht.N100_QUIET["attempts"])},
            "per_n": per_n(counts), "row19": ht.row19(counts, n100_rows), "rates": lr,
            "container_rate": container_rate(ct, cq), "train": train_beside(loops, specs, n100_rows),
            "blocked": ht.blocked(rows), "per_loop": ht.per_loop(loops)}
    all_n100 = ht.rates(n100_rows, ht.n100_kind)
    n100_meta["matches_rule_constants"] = all(all_n100[k] == v for k, v in ht.N100_QUIET.items())
    files.pop("_torn", None)
    out["files"] = files
    return out


# rendering ----------------------------------------------------------------------------------------------------------------
def render(s: dict, run_id: str, command: str) -> str:
    r, a, b = s["rule"], s["always"], s["beside"]
    ld = r["load"]
    w = [f"# The 285H's load trial and its rule ({run_id})", "",
         f"Generated by `analysis/h285_load_trial.py` ({command}); do not edit by hand. Issue #67; #89. The rule was "
         "committed and approved before the run (module docstring).", "",
         "## 1. The gates (read before the rate; none reads a rate)", "",
         f"- **Run:** `{r['run_id']}`: {r['loops']} loops, per n {r['per_n_loops']}; loop exits {r['exit_reasons']}; "
         f"torn last lines skipped: {r['torn_lines']}."]
    for x in r["gates"]:
        w.append(f"- **{x['gate']}: {'passed' if x['ok'] else 'FAILED'}** ({x['why']}).")
    w += [f"- **The load window:** {ld['window_utc'][0] if ld['window_utc'] else '—'} to "
          f"{ld['window_utc'][1] if ld['window_utc'] else '—'}, {ht.num(ld['window_hours'], 2)} h, of which "
          f"{ht.num(ld['live_hours'], 2)} h live ({ht.num(ld['not_live_hours'], 2)} h with no session left out). "
          f"Beside it (deciding nothing): the load every attempt saw {ht.num(ld['attempt_load'], 3)}; attempts "
          f"committed after the window {ht.pct(ld['share_after_window'])}. Limits, stated and not corrected: a crashed "
          "session's idle tail before the crash is left out of live time; a resume's ramp-up and a stop's drain lower "
          "the load slightly; under API retries an attempt's container window sits earlier than it ran, which moves "
          "the load every attempt saw and the memory alignment but not the gate's slot-seconds."]
    if r["withheld"]:
        w += ["", f"**Outcome: {r['outcome']['action']}** ({r['outcome']['why']}).", "",
              "The rate, its interval, R and every figure computed from the predict time-outs are withheld: a gate "
              "failed, so the next decision is not taken with the rate in view.", ""]
    else:
        w += ["", "## 2. The rule (this alone decides)", "",
              f"- **Predict time-outs:** {r['events']} of {r['attempts']:,} committed attempts = {r['rate']:.6f}.",
              f"- **95% interval** (loops resampled within each n, {r['reps']:,} replicates, seed {r['seed']}): "
              f"{r['lo']:.6f} to {r['hi']:.6f}, against {THRESHOLD:.6f}: {r['verdict']}."]
        sr = r.get("share_ratio") or {}
        if sr.get("ratio") is None:
            w.append(f"- **R:** not computable ({sr.get('reason', 'no shares')}).")
        else:
            w.append(f"- **R** (median predict share over {sr['cells']} cells: this trial {sr['trial_median']:.4f} over "
                     f"{sr['trial_shares']} attempts, {sr['trial_censored']} of them predict time-outs censored at "
                     f"their limit; the N100 quiet attempts {sr['n100_median']:.4f} over {sr['n100_shares']}, "
                     f"{sr['n100_censored']} censored): {sr['ratio']:.4f} (95% {sr['lo']:.4f}-{sr['hi']:.4f}). Per n "
                     "(no interval): " + ", ".join(f"{n}: {v:.4f}" for n, v in sr["per_n"].items()) + ".")
        o = r["outcome"]
        w += [f"- **Outcome: {o['action']}** ({o['why']}).", "",
              "**Limits, stated and not corrected.** Full-stream F1 only (M2's F1 is prefix-scored), so no stage-A or "
              "completion containers; 24 loops, so the intervals are probably too narrow; R matches the centre of the "
              "share distribution, not its tail, and is pulled toward 1 when limits are too tight (0.303 x R is then "
              "a lower bound); the threshold is the N100's quiet rate over all 32 pilot loops.", "",
              "## 3. Reported beside the rule (none of these decides)", ""]
        w.append(f"- **Wilson 95% on attempts:** {ht.pct(r['rate'], 2)} ({ht.ci(r['wilson'], 2)}).")
        f = b["failed"]
        w.append(f"- **Failure rate:** {f['events']}/{f['attempts']:,} = {ht.pct(f['rate'], 2)} (Wilson "
                 f"{ht.ci(f['wilson'], 2)}) against 412/3,464 = 11.89%; difference {ht.pp(f['diff'])} (Newcombe 95%).")
        cr = b["container_rate"]
        for side, name in (("trial", "this trial"), ("n100", "the N100's quiet attempts, same cells")):
            x = cr[side]
            w.append(f"- **Predict time-outs among attempts that reached a container, {name}:** " + (
                "—" if not x else f"{x['events']}/{x['attempts']:,} = {ht.pct(x['rate'], 2)} (loop bootstrap "
                                  f"{100 * x['lo']:.2f}-{100 * x['hi']:.2f}%, seed {x['seed']})."))
        tr = b["train"]
        w.append(f"- **Beside R:** train time-outs {tr['trial_train_timeouts']}/{tr['trial_attempts']} "
                 f"({ht.pct(tr['trial_rate'], 2)}) here and {tr['n100_train_timeouts']}/{tr['n100_attempts']} "
                 f"({ht.pct(tr['n100_rate'], 2)}) on the N100; the train-share ratio "
                 f"{ht.num(tr['train_share_ratio'], 4)}.")
        w += ["", "| n | loops | attempts | predict time-outs | rate (Wilson 95%) |", "|---:|---:|---:|---:|---|"]
        for n, d in sorted(b["per_n"].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
            w.append(f"| {n} | {d['loops']} | {d['attempts']} | {d['predict_timeout']} | {ht.pct(d['rate'], 2)} "
                     f"({ht.ci(d['wilson'], 2)}) |")
        r19 = b["row19"]
        w += ["", f"**Row 19 (reported only):** by cell, this trial minus the N100's quiet attempts, mean over "
              f"{len(r19['cells'])} cells (cell pairs resampled within n, seed {r19['seed']}):"]
        for k, name in (("failed", "failures"), ("predict_timeout", "predict time-outs")):
            d = r19.get(k)
            w.append(f"- {name}: " + ("not computable." if d is None else
                                      f"{100 * d['mean']:+.2f} pp ({100 * d['lo']:+.2f} to {100 * d['hi']:+.2f}); "
                                      f"material at the {r19['margin']} margin: {'yes' if d['material'] else 'no'}."))
        w += ["", "| cell | n | 285H attempts | failed | predict time-outs | N100 quiet attempts | failed | predict "
              "time-outs | difference: failed | difference: predict time-outs |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in r19["cells"]:
            t, n = c["trial"], c["n100"]
            w.append(f"| {c['loop']} | {c['n_val']:,} | {t['attempts']} | {t['failed']} | {t['predict_timeout']} | "
                     f"{n['attempts']} | {n['failed']} | {n['predict_timeout']} | {100 * c['d_failed']:+.1f} pp | "
                     f"{100 * c['d_predict_timeout']:+.1f} pp |")
        if r19["missing"]:
            w.append(f"\nCells left out (no attempts on one side): {', '.join(r19['missing'])}.")
        w.append("")
    w += ["## 4. Always reported (no rate): failures by kind, the ledger, memory, the 12-loop trial", ""]
    for key, name in (("flex", "this trial"), ("flex_n100", "the N100's quiet attempts, same 24 cells")):
        x = a[key]
        kinds = ", ".join(f"{k} {v['count']} ({ht.pct(v['share'], 2)})" for k, v in x["by_kind"].items()) or "none"
        w.append(f"- **Reply failures by final error kind, {name}** (of {x['attempts']:,} committed attempts): {kinds}.")
    lg = a["ledger"]
    w.append("- **API failures by final error kind** (this trial; #89 change 11): committed as reply failures, "
             + ", ".join(f"{k} {v['count']} ({ht.pct(v['share'], 2)})" for k, v in lg["committed_by_kind"].items())
             + ("; zero, as expected by construction" if not any(v["count"] for v in lg["committed_by_kind"].values())
                else "; NOT zero, though zero is expected by construction (the Flex gate reads rate_limited)")
             + ": an exhausted try pauses the loop and "
             "repeats the attempt (\"api\": after 10 minutes; \"network\": after 60 s while the gate probes), and a "
             "config error stops the loop. The exhausted episodes (API pauses), by the final kind of the attempt's "
             "last failed try: " + ("; ".join(f"{r}: " + ", ".join(f"{k} {v['count']} ({ht.pct(v['share'], 2)})"
                                                                for k, v in d.items())
                                         for r, d in lg["exhausted"].items()) or "none")
             + f"; attempts paused {lg['attempts_paused']} ({ht.pct(lg['attempts_paused_share'], 2)} of "
             f"{lg['attempts']:,}). Every failed try by kind: {lg['failed_tries_by_kind'] or 'none'}; completed calls "
             f"{lg['calls']}. The N100 side: its committed records hold no per-kind API failures.")
    mem = a.get("memory")
    w.append(f"- **Memory at 6 containers (row 20),** against the {ht.WSL_MEMORY_GB} GB WSL setting: " + (
        "no memory log was given." if not mem else
        f"{mem['samples']} samples in the window; containers running {mem['running_counts']}; with 6 or more "
        f"({mem['full_load_samples']} samples) WSL peak "
        + (f"{mem['full_load_vmmem_peak']['value']:.2f} GiB" if mem["full_load_vmmem_peak"] else "not read")
        + ", commit charge peak "
        + (f"{mem['full_load_commit_peak']['value']:.1f} %" if mem["full_load_commit_peak"] else "not read") + "."))
    t = s.get("twelve_loop")
    w.append("- **The 12-loop trial, for comparison** (its one reading, recomputed by the same code): " + (
        f"`{t['run_id']}`: {t['events']} of {t['attempts']:,} = {t['rate']:.6f} ({t['lo']:.6f} to {t['hi']:.6f}): "
        f"{t['verdict']}; slots busy while every loop ran {ht.num(t['slots_busy_full'], 2)}."
        if t and t.get("rate") is not None else "its records were not found."))
    return LF.join(w) + LF


# the operational commands: no rate --------------------------------------------------------------------------------------
def progress(raw_root: Path, run: str, committed_root: Path = COMMITTED_ROOT) -> dict:
    """Only per-loop state and attempt, the spend and the slot use from status.json, never the whole file (its
    per-loop failure counts are not printed); and the last session start or exit line's type, time and exit reason
    (the other session lines, such as budget lines, are skipped)."""
    last = None
    sp = Path(committed_root) / run / "sessions.jsonl"
    if sp.is_file():
        for line in sp.read_text(encoding="utf-8").splitlines():
            try:
                x = json.loads(line)
            except json.JSONDecodeError:
                continue
            if x.get("type") in ("start", "exit"):
                last = {"type": x.get("type"), "utc": x.get("utc"), "exit_reason": x.get("exit_reason")}
    st = json.loads((Path(raw_root) / "loops" / run / "status.json").read_text(encoding="utf-8"))
    loops = {k: {"state": v.get("state"), "attempt": v.get("attempt")} for k, v in (st.get("loops") or {}).items()}
    rn = st.get("runner") or {}
    return {"written_utc": st.get("written_utc"), "last_start_or_exit": last, "loops": loops,
            "states": dict(Counter(v["state"] for v in loops.values())),
            "spent_usd": rn.get("spent_usd"), "slots_in_use": rn.get("slots_in_use"),
            "slot_utilisation": rn.get("slot_utilisation")}


def preflight() -> dict:
    """The slot pool's eligible slots, and the launch records it counts as live workers outside the loop harness
    (so a stop shows its cause)."""
    from harness import slots

    counted = []
    for f in sorted(Path(slots.RUNS).glob("*/launch.json")) if Path(slots.RUNS).exists() else []:
        try:  # as slots.live_refhpo_workers reads them
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            counted.append(f"{f.parent.name} (unreadable)")
            continue
        name, pid = str(d.get("name", f.parent.name)), d.get("pid")
        if (not name.startswith(slots.NOT_REFHPO_PREFIXES) and isinstance(pid, int)
                and slots._launch_alive(pid, d.get("created"))):
            counted.append(name)
    live = slots.live_refhpo_workers()
    return {"slots": slots.N_SLOTS, "live_other_workers": live, "counted_records": counted,
            "eligible": slots.N_SLOTS - live}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-id", help="the one reading's output folder under results/h285-trials/")
    mode.add_argument("--progress", action="store_true",
                      help="loop states, attempts, spend, slot use and the last start or exit line only")
    mode.add_argument("--preflight", action="store_true", help="exit 1 unless the slot pool offers 6 slots")
    ap.add_argument("--memlog", default=None, help="a memory log's name (results/raw/memlog/<name>.csv)")
    ap.add_argument("--load-run", default=LOAD_RUN, help=argparse.SUPPRESS)  # tests only: refused under the raw root
    ap.add_argument("--raw-root", type=Path, default=ht.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=COMMITTED_ROOT)
    ap.add_argument("--contention", type=Path, default=ht.CONTENTION)
    ap.add_argument("--out-root", type=Path, default=ht.OUT_ROOT)
    ap.add_argument("--memlog-root", type=Path, default=ht.MEMLOG_ROOT)
    a = ap.parse_args(argv)
    if a.load_run != LOAD_RUN and Path(a.raw_root).resolve() == Path(ht.RAW_ROOT).resolve():
        raise SystemExit(f"--load-run {a.load_run!r}: under the default raw root only {LOAD_RUN!r}")
    if a.preflight:
        pf = preflight()
        print(json.dumps(pf))
        return 0 if pf["eligible"] == SLOTS else 1
    if a.progress:
        print(json.dumps(progress(a.raw_root, a.load_run, a.committed_root)))
        return 0
    if not ht.RUN_ID_RE.match(a.run_id):
        raise SystemExit(f"--run-id {a.run_id!r}: letters, digits, '.', '_' and '-' only")
    out = Path(a.out_root) / a.run_id
    if out.exists():
        raise SystemExit(f"{out} exists; this script never overwrites an output")
    samples, memlog_file, bad = None, None, 0
    if a.memlog:
        mp = Path(a.memlog_root) / f"{a.memlog}.csv"
        data = mp.read_bytes()
        samples, bad = ml.read_rows(data.decode("utf-8"))
        memlog_file = {"path": str(mp), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                       "unreadable_rows": bad}
    s = analyse(a.load_run, a.raw_root, a.contention, samples, bad, a.committed_root)
    command = "uv run python -m analysis.h285_load_trial" + (f" --memlog {a.memlog}" if a.memlog else "") + \
        f" --run-id {a.run_id}"
    out.mkdir(parents=True)
    meta = {"run_id": a.run_id, "generated_utc": datetime.now(timezone.utc).isoformat(), "command": command,
            **ht.git_info(), "load_run": a.load_run, "inputs": s["files"], "memlog": memlog_file,
            "rule": {"threshold": THRESHOLD, "reps": REPS, "seed": LOAD_SEED, "share_seed": SHARE_SEED,
                     "container_seed": CONTAINER_SEED, "min_slots_busy": MIN_SLOTS_BUSY, "max_sessions": MAX_SESSIONS,
                     "deadline_utc": DEADLINE_UTC, "flex_max_share": FLEX_MAX_SHARE, "proposed": PROPOSED,
                     "cells": sorted(LOAD_CELLS), "factor": FACTOR},
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
            "scripts": {f: hashlib.sha256((ht.REPO_ROOT / f).read_bytes()).hexdigest()
                        for f in ("analysis/h285_load_trial.py", "analysis/h285_trials.py")}}
    (out / "summary.json").write_text(json.dumps({k: v for k, v in s.items() if k != "files"}, indent=1,
                                                 sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, a.run_id, command), encoding="utf-8", newline=LF)
    print(json.dumps({"out": str(out), "outcome": s["rule"]["outcome"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
