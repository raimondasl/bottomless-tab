r"""The operational report of an M2 pilot run (#67, the N100 session's request: "cost per loop, attempts, failures and
failure kinds, cut replies, timing, and any logging problem"), read under #67's no-outcome rule (the hand-off of
2026-10-21).

    uv run python -m analysis.m2_pilot_ops --run m2-pilots --run-id m2-pilot-ops-<date>

It writes ``results/m2-pilot-ops/<run-id>/summary.md``, ``summary.json`` and ``meta.json`` with LF line endings, and
never overwrites them. ``--raw-root``, ``--committed-root``, ``--costs-csv`` and ``--out-root`` are for tests.

**What it reads, operational fields only.** Each file is cut to a fixed list of fields the moment it is parsed
(the ``*_FIELDS`` constants below), and only a few counts are derived from the raw line besides (a ledger batch's
row and call counts, a session start's loop count, an error's exception type name):
- the raw run folder ``<raw-root>/loops/<run>/``: each loop's ``spec.json`` (``SPEC_FIELDS``, ``PROPOSER_FIELDS``),
  ``proposals.jsonl`` (``RECORD_FIELDS``) and ``loop.json`` (``LOOP_FIELDS``); ``events.jsonl`` (``EVENT_FIELDS``);
  ``ledger.jsonl`` (``LEDGER_FIELDS``); ``errors.jsonl`` (``ERROR_FIELDS`` and the exception's type name, never its
  message or traceback); ``status.json`` (``STATUS_FIELDS``);
- the committed run folder ``<committed-root>/<run>/``: ``meta.json`` (the start block's ``META_START_FIELDS``, the
  final block's ``META_FINAL_FIELDS``, its sessions' ``META_SESSION_FIELDS`` and its token totals; never the final
  block's per-loop entries, which hold starter figures), ``sessions.jsonl`` (``SESSION_FIELDS``) and
  ``partition.json`` (its loop ids);
- ``results/costs.csv``: the rows of this run (``COSTS_FIELDS``: the committed spend record, every column).

**What it never reads.** V, V2, V', T, TR, any ``*_ll`` or ``*_err`` score, CV scores, dV or dT, labels, accept or
would-accept decisions, incumbents, feedback and shown text, gate scores, estimands; a loop.json's starter figures
(T_0, sigma0) and its acceptance counts; an event's starter-pair figures. It never opens ``arrays.npz``,
``pred.npy``, an ``incumbent-*.npz``, a proposal's code, a request or a response. Left out as well, because they can
betray an outcome (harness/diag.py's note on ``OPERATIONAL_EXEC``): ``host_score_seconds``, ``host_fit_seconds``,
``untrusted_fit_seconds``, the purity fields, the headroom fractions and ``failed_at``. ``cpu_seconds`` (container wall
time plus host scoring, which a purity check of a would-accept proposal lengthens) is reported only as sums per loop
and as medians and 95th percentiles over an arm and n, never per attempt. A test plants marker values in every field
outside the lists and checks that none reaches an output.

**What it reports** (per loop, and totals by arm and n):
- *identifiers and progress:* loop id, arm, instance, n, draw; loop.json's exit reason and ``K_reached``; attempts
  (records with a >= 1), valid and failed, failed by ``failure_kind`` and by ``failure_stage``; tries (API calls per
  attempt, from the record's ``tries``);
- *cut replies:* records whose reply ended at the output limit (``finish_reason`` "length"), split into those whose
  code was still extracted (failure stage other than "reply") and those that failed at the reply stage, whatever the
  kind (``truncated``, ``syntax_error``, ``empty_reply``, ...). ``truncated_reply`` is not used: the harness sets it on
  every cut reply, failed or not (harness/extract.py);
- *cost:* costs.csv's rows of the run (rows, batches, calls, list, billed estimate, rows booked at the worst case for
  calls of unknown cost, from their notes' "worst-case" marker), mapped to loops by the ledger's batch records (else
  by the call ids in the notes); the committed meta.json final block's cost, ledger cost, tier mismatches and models
  returned; the records' own ``llm_cost_usd``;
- *tokens:* input, cached input, output and reasoning, from the costs rows;
- *timing:* per arm and n, the median and 95th percentile (linear interpolation between order statistics, numpy's
  default) of each timing field the records carry (``TIMING_FIELDS``) and of each attempt's wall time
  (``committed_utc`` less ``created_utc``); each session's wall time from sessions.jsonl;
- *the API:* events.jsonl's ``api_pause`` events by reason and by hour; the ledger's failed tries by ``error_kind``
  and by hour, completed calls, calls of unknown cost, served tiers, tier mismatches and call seconds;
- *logging integrity:* torn last lines and damaged lines of every JSONL file read, duplicate and missing attempt
  indices, records whose ``loop_id`` (or ``run_id``) differs from their folder, a loop folder without loop.json, a done
  loop whose loop.json counts differ from its records, costs batches split into rows (and why: the rows' tiers, and
  their notes), costs batches the ledger does not know or lacks, ledger calls in no batch, errors.jsonl entries
  (count and exception types only), and sessions without an exit line. A split costs batch and a tier mismatch are
  listed as notes (the harness working as designed: ``budget.batch_rows`` writes one row per priced tier, and a call
  of unknown cost is priced at the dearest), everything else as problems.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bottomless.seeds import REPO_ROOT
from harness import llm, records
from harness.runner import RUN_ID_RE

LF = "\n"
SCRIPT = "analysis/m2_pilot_ops.py"
EXPERIMENT = "m2-pilot-ops"
DEFAULT_RAW = REPO_ROOT / "results" / "raw"
DEFAULT_COMMITTED = REPO_ROOT / "results" / "loops"
DEFAULT_OUT = REPO_ROOT / "results" / EXPERIMENT

# ------------------------------------------------------------------------------- the operational fields it keeps
SPEC_FIELDS = ("experiment", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K", "max_attempts",
               "machine")
PROPOSER_FIELDS = ("label", "kind", "provider", "model", "tier", "reasoning_effort", "max_tokens")
RECORD_FIELDS = ("run_id", "loop_id", "a", "status", "failure_stage", "failure_kind", "finish_reason",
                 "truncated_reply", "tries", "model_returned", "service_tier", "input_tokens", "cached_input_tokens",
                 "output_tokens", "reasoning_tokens", "llm_cost_usd", "api_seconds", "slot_wait_seconds",
                 "train_seconds", "predict_seconds", "cv_seconds_used", "cpu_seconds", "launch_retries", "oom_killed",
                 "created_utc", "committed_utc")
LOOP_FIELDS = ("loop_id", "exit_reason", "done", "truncated", "K_reached", "attempts", "valid", "failures",
               "cpu_seconds", "llm_cost_usd", "tier_mismatches", "updated_utc")
EVENT_FIELDS = ("utc", "event", "loop_id", "a", "reason", "wait_s", "rows", "loops")
LEDGER_FIELDS = ("type", "utc", "run_id", "milestone", "call_id", "loop_id", "a", "try", "source", "provider",
                 "model_requested", "model_returned", "tier_requested", "service_tier", "served_tier",
                 "reasoning_effort", "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens",
                 "cost_usd", "cost_usd_list", "finish_reason", "seconds", "problem", "error_kind", "status",
                 "tier_mismatch", "batch_id", "call_ids")
ERROR_FIELDS = ("utc", "where")  # and the exception's type name, from the traceback's last line
STATUS_FIELDS = ("written_utc", "pid", "created")
SESSION_FIELDS = ("type", "utc", "run_id", "exit_reason", "loops_done", "loops_pending", "loops_failed",
                  "cpu_core_hours", "cpu_core_hours_session", "spend_usd_before", "spend_usd_after", "calls_added",
                  "worst_cases_added", "pending_committed", "rows_appended", "where", "error", "git_commit",
                  "git_dirty_tracked", "git_untracked_code")
META_START_FIELDS = ("run_id", "experiment", "created_utc", "git_commit", "git_dirty_tracked", "prereg_version")
META_FINAL_FIELDS = ("exit_reason", "first_utc", "last_utc", "loops_done", "loops_pending", "loops_truncated",
                     "cost_usd", "ledger_cost_usd", "cpu_core_hours", "models_returned", "tier_mismatches",
                     "sandbox_checks_pending")
META_SESSION_FIELDS = ("started_utc", "ended_utc", "exit_reason", "git_commit", "git_dirty_tracked",
                       "git_untracked_code")
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
COSTS_FIELDS = tuple(llm.COLUMNS)  # costs.csv is the committed spend record: every column is operational
TIMING_FIELDS = ("api_seconds", "slot_wait_seconds", "train_seconds", "predict_seconds", "cv_seconds_used",
                 "cpu_seconds")
ATTEMPT_WALL = "attempt_wall_seconds"  # committed_utc less created_utc, derived from two whitelisted fields

BATCH_RE = re.compile(r"^batch (\S+) row (\d+)/(\d+);")
CALLS_RE = re.compile(r"calls (\S+) \.\. (\S+) \((\d+)\)")
WORST_RE = re.compile(r"(\d+) worst-case")
NOTES_HEAD_RE = re.compile(r"^batch \S+ row \d+/\d+;\s*(calls \S+ \.\. \S+ \(\d+\);?\s*)?")
EXC_RE = re.compile(r"^[A-Za-z_][\w.]*$")
SPLIT_KEYS = ("provider", "model_requested", "service_tier", "reasoning_effort")  # budget.batch_rows' row key
BILLED_TYPES, CALL_TYPES = ("call", "call_unknown"), ("call", "call_unknown", "call_failed")
LLM_ERROR_KINDS = ("rate_limited", "server", "config", "network_down", "transport", "bad_response")  # harness.llm


def keep(d: dict, names) -> dict:
    return {k: d[k] for k in names if k in d}


class Refused(SystemExit):
    """The inputs do not make a report (no such run, an output folder that exists)."""


# ------------------------------------------------------------------------------------------------------- reading
class Inputs:
    """Reads files and records each one's sha256 and size for meta.json (every file read is small enough)."""

    def __init__(self):
        self.files: dict[str, dict] = {}

    def read(self, path: Path) -> bytes | None:
        p = Path(path)
        if not p.is_file():
            return None
        b = p.read_bytes()
        self.files[rel(p)] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        return b

    def jsonl(self, path: Path, names, derive=None) -> tuple[list[dict], dict]:
        """Committed lines cut to ``names`` (plus ``derive(raw)``'s operational counts), and the file's integrity:
        a torn last line (bytes after the last newline) and damaged lines (a newline-terminated line that is not a
        JSON object) are counted, never raised and never printed."""
        b = self.read(path)
        if b is None:
            return [], {"present": False, "lines": 0, "torn_last_line": 0, "damaged_lines": 0, "damaged_at": []}
        end = b.rfind(b"\n") + 1
        rows, damaged = [], []
        for i, line in enumerate(b[:end].split(b"\n")[:-1]):
            try:  # a blank line fails here and counts as damaged, as harness.records.read_jsonl refuses it
                rec = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                damaged.append(i + 1)
                continue
            if not isinstance(rec, dict):
                damaged.append(i + 1)
                continue
            cut = keep(rec, names)
            if derive is not None:
                cut.update(derive(rec))
            rows.append(cut)
        return rows, {"present": True, "lines": len(rows), "torn_last_line": int(end < len(b)),
                      "damaged_lines": len(damaged), "damaged_at": damaged[:20]}

    def json(self, path: Path) -> dict | None:
        """A JSON object (the caller cuts it at once), or None if absent or not an object."""
        b = self.read(path)
        if b is None:
            return None
        try:
            d = json.loads(b.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None
        return d if isinstance(d, dict) else None


def ledger_counts(raw: dict) -> dict:
    """A batch record's row count (its rows go to costs.csv, read there); a call of unknown cost's error kind, from
    the prefix of its reason (``budget.py``: f"{err.kind}: {err}"), kept only if it is one of ``LLM_ERROR_KINDS``
    (else "other"); the message itself is never kept."""
    out = {"n_rows": len(raw["rows"])} if isinstance(raw.get("rows"), list) else {}
    if raw.get("type") == "call_unknown":
        m = re.match(r"^([a-z_]+):", str(raw.get("reason") or ""))
        out["unknown_kind"] = m.group(1) if m and m.group(1) in LLM_ERROR_KINDS else "other"
    return out


def session_counts(raw: dict) -> dict:
    return {"n_loops": len(raw["loops"])} if isinstance(raw.get("loops"), list) else {}


def error_kind(raw: dict) -> dict:
    """The exception's type name: the first unindented line after the traceback's last ``  File`` frame, before its
    colon (a message spanning lines cannot pass for it); never the message. Anything else is "unparsed"."""
    lines = str(raw.get("traceback") or "").splitlines()
    last = max((i for i, x in enumerate(lines) if x.startswith("  File ")), default=-1)
    name = next((x.split(":", 1)[0].strip() for x in lines[last + 1:] if x and not x[0].isspace()), "")
    return {"kind": name.rsplit(".", 1)[-1] if last >= 0 and EXC_RE.match(name) else "unparsed"}


def read_spec(inp: Inputs, path: Path) -> dict | None:
    d = inp.json(path)
    if d is None:
        return None
    spec = keep(d, SPEC_FIELDS)
    spec["proposer"] = keep(d.get("proposer") or {}, PROPOSER_FIELDS) if isinstance(d.get("proposer"), dict) else {}
    return spec


def read_meta(inp: Inputs, path: Path) -> dict | None:
    d = inp.json(path)
    if d is None:
        return None
    start = d.get("start") if isinstance(d.get("start"), dict) else {}
    final = d.get("final") if isinstance(d.get("final"), dict) else {}
    machine = start.get("machine")
    out = {"start": {**keep(start, META_START_FIELDS),
                     "machine_profile": machine.get("profile") if isinstance(machine, dict) else machine},
           "final": keep(final, META_FINAL_FIELDS)}
    out["final"]["sessions"] = [keep(s, META_SESSION_FIELDS) for s in final.get("sessions") or []
                                if isinstance(s, dict)]
    out["final"]["tokens"] = keep(final.get("tokens") or {}, TOKEN_FIELDS) if isinstance(final.get("tokens"),
                                                                                          dict) else {}
    return out


def read_costs(inp: Inputs, path: Path, run: str) -> tuple[list[dict], dict]:
    """costs.csv's complete rows of the run (a torn last line is not a row, as ``llm.csv_rows``)."""
    b = inp.read(path)
    if b is None:
        return [], {"present": False, "torn_last_line": 0, "rows_of_run": 0}
    end = b.rfind(b"\n") + 1
    rows = [keep(r, COSTS_FIELDS) for r in csv.DictReader(io.StringIO(b[:end].decode("utf-8"), newline=""))
            if r.get("run_id") == run]
    return rows, {"present": True, "torn_last_line": int(end < len(b)), "rows_of_run": len(rows)}


def read_run(raw_root: Path, committed_root: Path, costs_csv: Path, run: str) -> dict:
    inp = Inputs()
    raw = Path(raw_root) / "loops" / run
    com = Path(committed_root) / run
    if not (raw / "loops").is_dir():
        raise Refused(f"run {run}: no loop folders under {raw / 'loops'}")
    loops, no_spec = [], []
    for d in sorted(p for p in (raw / "loops").iterdir() if p.is_dir()):
        spec = read_spec(inp, d / "spec.json")
        if spec is None:
            no_spec.append(d.name)
            continue
        recs, integ = inp.jsonl(d / "proposals.jsonl", RECORD_FIELDS)
        info = inp.json(d / "loop.json")
        loops.append({"loop_id": d.name, "spec": spec, "records": recs, "integrity": integ,
                      "info": keep(info, LOOP_FIELDS) if info is not None else None})
    events, ev_i = inp.jsonl(raw / "events.jsonl", EVENT_FIELDS)
    ledger, led_i = inp.jsonl(raw / "ledger.jsonl", LEDGER_FIELDS, ledger_counts)
    errors, err_i = inp.jsonl(raw / "errors.jsonl", ERROR_FIELDS, error_kind)
    status = inp.json(raw / "status.json")
    sessions, ses_i = inp.jsonl(com / "sessions.jsonl", SESSION_FIELDS, session_counts)
    meta = read_meta(inp, com / "meta.json")
    part = inp.json(com / "partition.json")
    part_loops = [str(x) for x in part.get("loops") or []] if part and isinstance(part.get("loops"), list) else None
    costs, costs_i = read_costs(inp, costs_csv, run)
    return {"run": run, "loops": loops, "no_spec": no_spec, "events": events, "ledger": ledger, "errors": errors,
            "status": keep(status, STATUS_FIELDS) if status is not None else None, "sessions": sessions,
            "meta": meta, "partition_loops": part_loops, "costs": costs, "inputs": inp,
            "integrity": {"events.jsonl": ev_i, "ledger.jsonl": led_i, "errors.jsonl": err_i,
                          "sessions.jsonl": ses_i, "costs.csv": costs_i}}


# ------------------------------------------------------------------------------------------------------ helpers
def utc(text) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        t = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def hour(text) -> str:
    t = utc(text)
    return t.strftime("%Y-%m-%d %H:00Z") if t else "unknown"


def num(x) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if math.isfinite(x) else None


def stats(xs) -> dict:
    v = [y for y in (num(x) for x in xs) if y is not None]
    if not v:
        return {"n": 0, "median": None, "p95": None, "sum": 0.0}
    a = np.asarray(v, dtype=float)
    return {"n": len(v), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "sum": float(a.sum())}


def fl(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def it(x) -> int:
    try:
        return int(float(x or 0))
    except (TypeError, ValueError):
        return 0


def wall_seconds(r: dict) -> float | None:
    a, b = utc(r.get("created_utc")), utc(r.get("committed_utc"))
    return (b - a).total_seconds() if a and b else None


def group_key(spec: dict) -> str:
    n = spec.get("n_val")
    return f"{spec.get('arm')} n={int(n):,}" if isinstance(n, int) else f"{spec.get('arm')} n={n}"


# ------------------------------------------------------------------------------------------------------- costs
def row_loop(row: dict, batch_loop: dict[str, str]) -> tuple[str | None, str]:
    """The loop of a costs row: by its batch id in the ledger, else by the call ids in its notes."""
    notes = row.get("notes") or ""
    m = BATCH_RE.match(notes)
    if m and m.group(1) in batch_loop:
        return batch_loop[m.group(1)], "ledger batch"
    c = CALLS_RE.search(notes)
    if c and c.group(1).count("/") >= 2:
        return c.group(1).rsplit("/", 2)[0], "call ids in notes"
    return None, "unmapped"


def costs_block(rows: list[dict]) -> dict:
    out = {"rows": len(rows), "calls": sum(it(r.get("n_calls")) for r in rows),
           "cost_usd_list": sum(fl(r.get("cost_usd_list")) for r in rows),
           "cost_usd_billed_est": sum(fl(r.get("cost_usd_billed_est")) for r in rows),
           "spend_usd": sum(max(fl(r.get("cost_usd_list")), fl(r.get("cost_usd_billed_est"))) for r in rows),
           "worst_case_rows": sum("worst-case" in (r.get("notes") or "") for r in rows),
           "worst_case_calls": sum(int(m.group(1)) for r in rows for m in WORST_RE.finditer(r.get("notes") or "")),
           "cpu_core_hours": sum(fl(r.get("cpu_core_hours")) for r in rows),
           "service_tiers": dict(sorted(Counter(r.get("service_tier") or "" for r in rows).items())),
           "models_returned": sorted({m for r in rows for m in (r.get("model_returned") or "").split(";") if m})}
    out.update({k: sum(it(r.get(k)) for r in rows) for k in TOKEN_FIELDS})
    out["batches"] = len({BATCH_RE.match(r.get("notes") or "").group(1) for r in rows
                          if BATCH_RE.match(r.get("notes") or "")})
    return out


def batches(rows: list[dict], ledger: list[dict]) -> dict:
    """costs.csv's batches of the run against the ledger's: split batches (and why), incomplete or unknown ones,
    committed batches without rows, pending batches, and billed calls in no batch."""
    by: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    no_token = 0
    for r in rows:
        m = BATCH_RE.match(r.get("notes") or "")
        if not m:
            no_token += 1
            continue
        by[m.group(1)].append((int(m.group(2)), int(m.group(3)), r))
    pending = {x["batch_id"]: x for x in ledger if x.get("type") == "batch_pending" and x.get("batch_id")}
    committed = {x["batch_id"] for x in ledger if x.get("type") == "batch_committed" and x.get("batch_id")}
    split, incomplete = [], []
    for bid, parts in sorted(by.items()):
        n_decl = {n for _, n, _ in parts}
        js = sorted(j for j, _, _ in parts)
        if len(n_decl) != 1 or js != list(range(1, max(n_decl) + 1)):
            incomplete.append({"batch_id": bid, "rows_present": js, "rows_declared": sorted(n_decl)})
        if max(n_decl) > 1 or len(parts) > 1:
            rs = [r for _, _, r in sorted(parts, key=lambda x: x[0])]
            differ = [k for k in SPLIT_KEYS if len({r.get(k) for r in rs}) > 1]
            split.append({"batch_id": bid, "loop_id": (pending.get(bid) or {}).get("loop_id"), "rows": len(rs),
                          "differ_by": differ,
                          "rows_detail": [{"service_tier": r.get("service_tier"), "n_calls": it(r.get("n_calls")),
                                           "cost_usd_billed_est": fl(r.get("cost_usd_billed_est")),
                                           "why": NOTES_HEAD_RE.sub("", r.get("notes") or "")} for r in rs]})
    in_batches = {c for x in pending.values() for c in (x.get("call_ids") or [])}
    seen, billed_unbatched = set(), []
    for x in ledger:
        if x.get("type") in BILLED_TYPES and x.get("call_id") not in seen:
            seen.add(x.get("call_id"))
            if x.get("call_id") not in in_batches:
                billed_unbatched.append(x)
    return {"split": split, "incomplete": incomplete, "rows_without_batch_token": no_token,
            "unknown_to_ledger": sorted(set(by) - set(pending)),
            "committed_without_rows": sorted(b for b in committed if b in pending and b not in by),
            "pending_not_committed": sorted(set(pending) - committed),
            "ledger_batches": len(pending), "ledger_rows_declared": sum(it(x.get("n_rows")) for x in pending.values()),
            "billed_calls_in_no_batch": len(billed_unbatched),
            "billed_calls_in_no_batch_usd": sum(fl(x.get("cost_usd")) for x in billed_unbatched)}


# ----------------------------------------------------------------------------------------------------- the ledger
def ledger_block(ledger: list[dict]) -> dict:
    first: dict[str, dict] = {}
    dup = 0
    for x in ledger:
        if x.get("type") in CALL_TYPES:
            if x.get("call_id") in first:
                dup += 1
            else:
                first[x.get("call_id")] = x
    calls = list(first.values())
    done = [x for x in calls if x.get("type") == "call"]
    unknown = [x for x in calls if x.get("type") == "call_unknown"]
    failed = [x for x in calls if x.get("type") == "call_failed"]
    by_hour: dict[str, Counter] = defaultdict(Counter)
    for x in failed:
        by_hour[hour(x.get("utc"))][x.get("error_kind") or "unknown"] += 1
    calls_hour = Counter(hour(x.get("utc")) for x in done)
    header = next((x for x in ledger if x.get("type") == "run"), None)
    per_loop: dict[str, Counter] = defaultdict(Counter)
    for x in calls:
        per_loop[x.get("loop_id")][x.get("type")] += 1
    return {"header_milestone": (header or {}).get("milestone"), "call_lines_duplicated": dup,
            "completed_calls": len(done), "unknown_cost_calls": len(unknown), "failed_tries": len(failed),
            "failed_by_error_kind": dict(sorted(Counter(x.get("error_kind") or "unknown" for x in failed).items())),
            "failed_by_http_status": dict(sorted(Counter(str(x.get("status")) for x in failed).items())),
            "failed_by_hour": {h: dict(sorted(c.items())) for h, c in sorted(by_hour.items())},
            "completed_by_hour": dict(sorted(calls_hour.items())),
            "completed_by_service_tier": dict(sorted(Counter(str(x.get("service_tier")) for x in done).items())),
            "unknown_by_service_tier": dict(sorted(Counter(str(x.get("service_tier")) for x in unknown).items())),
            "unknown_by_kind": dict(sorted(Counter(str(x.get("unknown_kind")) for x in unknown).items())),
            "tier_mismatches": sum(bool(x.get("tier_mismatch")) for x in done),
            "problems": dict(sorted(Counter(x.get("problem") for x in done if x.get("problem")).items())),
            "finish_reasons": dict(sorted(Counter(str(x.get("finish_reason")) for x in done).items())),
            "sources": dict(sorted(Counter(str(x.get("source")) for x in calls).items())),
            "models_returned": sorted({x.get("model_returned") for x in done if x.get("model_returned")}),
            "call_seconds": stats(x.get("seconds") for x in done),
            "cost_usd": sum(fl(x.get("cost_usd")) for x in calls),
            **{k: sum(it(x.get(k)) for x in done) for k in TOKEN_FIELDS},
            "per_loop": {k: dict(sorted(v.items())) for k, v in sorted(per_loop.items(), key=lambda kv: str(kv[0]))}}


def api_block(events: list[dict]) -> dict:
    pauses = [e for e in events if e.get("event") == "api_pause"]
    by_hour: dict[str, Counter] = defaultdict(Counter)
    for e in pauses:
        by_hour[hour(e.get("utc"))][e.get("reason") or "unknown"] += 1
    return {"events_by_name": dict(sorted(Counter(str(e.get("event")) for e in events).items())),
            "api_pauses": len(pauses),
            "api_pauses_by_reason": dict(sorted(Counter(e.get("reason") or "unknown" for e in pauses).items())),
            "api_pauses_by_hour": {h: dict(sorted(c.items())) for h, c in sorted(by_hour.items())},
            "api_pause_wait_seconds": sum(fl(e.get("wait_s")) for e in pauses),
            "api_pauses_by_loop": dict(sorted(Counter(str(e.get("loop_id")) for e in pauses).items())),
            "costs_rows_events": sum(it(e.get("rows")) for e in events if e.get("event") == "costs_rows")}


# ------------------------------------------------------------------------------------------------------ sessions
def sessions_block(rows: list[dict], meta: dict | None) -> dict:
    out, open_, stray = [], None, 0
    for r in rows:
        t = r.get("type")
        if t == "start":
            if open_ is not None:
                out.append(open_)
            open_ = {"start_utc": r.get("utc"), "loops": r.get("n_loops"), "exit_utc": None, "exit_reason": None,
                     "errors": 0}
        elif t == "exit":
            if open_ is None:
                stray += 1
                continue
            open_.update(exit_utc=r.get("utc"), exit_reason=r.get("exit_reason"), loops_done=r.get("loops_done"),
                         loops_pending=r.get("loops_pending"), loops_failed=r.get("loops_failed"),
                         cpu_core_hours_session=r.get("cpu_core_hours_session"))
            out.append(open_)
            open_ = None
        elif t == "error" and open_ is not None:
            open_["errors"] += 1
    if open_ is not None:
        out.append(open_)
    for s in out:
        a, b = utc(s["start_utc"]), utc(s["exit_utc"])
        s["wall_hours"] = (b - a).total_seconds() / 3600 if a and b else None
    final = (meta or {}).get("final") or {}
    msess = []
    for s in final.get("sessions") or []:
        a, b = utc(s.get("started_utc")), utc(s.get("ended_utc"))
        msess.append({**s, "wall_hours": (b - a).total_seconds() / 3600 if a and b else None})
    return {"sessions": out, "starts": sum(r.get("type") == "start" for r in rows),
            "exits": sum(r.get("type") == "exit" for r in rows),
            "without_exit_line": sum(s["exit_utc"] is None for s in out), "exit_without_start": stray,
            "error_lines": sum(r.get("type") == "error" for r in rows),
            "error_types": dict(sorted(Counter(str(r.get("error")) for r in rows if r.get("type") == "error").items())),
            "wall_hours": sum(s["wall_hours"] or 0.0 for s in out), "meta_final_sessions": msess}


# --------------------------------------------------------------------------------------------------------- loops
def loop_row(lp: dict, costs_by_loop: dict[str, list[dict]]) -> dict:
    spec, info, recs = lp["spec"], lp["info"], lp["records"]
    att = [r for r in recs if isinstance(r.get("a"), int) and not isinstance(r.get("a"), bool) and r["a"] >= 1]
    failed = [r for r in att if r.get("status") == "failed"]
    valid = [r for r in att if r.get("status") == "valid"]
    a_vals = [r.get("a") for r in recs if isinstance(r.get("a"), int) and not isinstance(r.get("a"), bool)]
    dup = {a: c for a, c in Counter(a_vals).items() if c > 1}
    top = max(a_vals, default=-1)
    missing = sorted(set(range(top + 1)) - set(a_vals))
    cut = [r for r in att if r.get("finish_reason") == "length"]
    length = len(cut)
    cut_ok = sum(r.get("failure_stage") != "reply" for r in cut)  # the code was still extracted
    cut_failed = sum(r.get("failure_stage") == "reply" for r in cut)  # any reply-stage kind
    crow = costs_block(costs_by_loop.get(lp["loop_id"], []))
    row = {"loop_id": lp["loop_id"], "group": group_key(spec), "arm": spec.get("arm"),
           "instance_id": spec.get("instance_id"), "n_val": spec.get("n_val"), "draw": spec.get("draw"),
           "namespace": spec.get("namespace"), "disclosure": spec.get("disclosure"), "K": spec.get("K"),
           "max_attempts": spec.get("max_attempts"), "proposer": spec.get("proposer"),
           "loop_json": info is not None,
           "exit_reason": (info or {}).get("exit_reason"), "done": (info or {}).get("done"),
           "truncated": (info or {}).get("truncated"), "K_reached": (info or {}).get("K_reached"),
           "tier_mismatches": (info or {}).get("tier_mismatches"),
           "attempts": len(att), "valid": len(valid), "failed": len(failed),
           "failed_by_kind": dict(sorted(Counter(str(r.get("failure_kind")) for r in failed).items())),
           "failed_by_stage": dict(sorted(Counter(str(r.get("failure_stage")) for r in failed).items())),
           "failed_by_stage_kind": dict(sorted(Counter(f"{r.get('failure_stage')}/{r.get('failure_kind')}"
                                                       for r in failed).items())),
           "cut_replies": length, "cut_replies_code_complete": cut_ok, "cut_replies_failed": cut_failed,
           "tries": sum(it(r.get("tries")) for r in att),
           "attempts_retried": sum(it(r.get("tries")) > 1 for r in att),
           "launch_retries": sum(it(r.get("launch_retries")) for r in att),
           "oom_killed": sum(r.get("oom_killed") is True for r in att),
           "records_llm_cost_usd": sum(fl(r.get("llm_cost_usd")) for r in att),
           "cpu_hours": sum(fl(r.get("cpu_seconds")) for r in recs) / 3600,
           "first_created_utc": min((r["created_utc"] for r in att if isinstance(r.get("created_utc"), str)),
                                    default=None),
           "last_committed_utc": max((r["committed_utc"] for r in att if isinstance(r.get("committed_utc"), str)),
                                     default=None),
           "costs": crow,
           "models_returned": sorted({r["model_returned"] for r in att if r.get("model_returned")}),
           "service_tiers": dict(sorted(Counter(str(r.get("service_tier")) for r in att).items())),
           "integrity": {**lp["integrity"], "duplicate_a": {str(k): v for k, v in sorted(dup.items())},
                         "missing_a": missing[:20], "missing_a_count": len(missing),
                         "records_other_loop_id": sum(r.get("loop_id") not in (None, lp["loop_id"]) for r in recs),
                         "records_other_run_id": sum(r.get("run_id") not in (None, lp["run"]) for r in recs),
                         "loop_json_other_loop_id": bool(info and info.get("loop_id") not in (None, lp["loop_id"]))}}
    a0, b0 = utc(row["first_created_utc"]), utc(row["last_committed_utc"])
    row["span_hours"] = (b0 - a0).total_seconds() / 3600 if a0 and b0 else None
    if info is not None and info.get("done"):
        diff = {k: (info.get(k), v) for k, v in (("attempts", top), ("valid", len(valid)),
                                                  ("failures", len(failed))) if info.get(k) != v}
        row["integrity"]["loop_json_counts_differ"] = {k: {"loop_json": a, "records": b} for k, (a, b) in diff.items()}
    else:
        row["integrity"]["loop_json_counts_differ"] = {}
    return row


def group_rows(rows: list[dict], loops: list[dict]) -> list[dict]:
    recs_by: dict[str, list[dict]] = defaultdict(list)
    for lp in loops:
        recs_by[group_key(lp["spec"])] += [r for r in lp["records"] if isinstance(r.get("a"), int)
                                           and not isinstance(r.get("a"), bool) and r["a"] >= 1]
    out = []
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        att = recs_by[g]
        fk, fs = Counter(), Counter()
        for r in rs:
            fk.update(r["failed_by_kind"])
            fs.update(r["failed_by_stage"])
        billed = sum(r["costs"]["cost_usd_billed_est"] for r in rs)
        n_att = sum(r["attempts"] for r in rs)
        out.append({"group": g, "loops": len(rs), "disclosures": sorted({str(r["disclosure"]) for r in rs}),
                    "done": sum(bool(r["done"]) for r in rs), "truncated": sum(bool(r["truncated"]) for r in rs),
                    "exit_reasons": dict(sorted(Counter(str(r["exit_reason"]) for r in rs).items())),
                    "K_reached": [r["K_reached"] for r in rs],
                    "attempts": n_att, "valid": sum(r["valid"] for r in rs), "failed": sum(r["failed"] for r in rs),
                    "failed_by_kind": dict(sorted(fk.items())), "failed_by_stage": dict(sorted(fs.items())),
                    "cut_replies": sum(r["cut_replies"] for r in rs),
                    "cut_replies_code_complete": sum(r["cut_replies_code_complete"] for r in rs),
                    "cut_replies_failed": sum(r["cut_replies_failed"] for r in rs),
                    "tries": sum(r["tries"] for r in rs), "attempts_retried": sum(r["attempts_retried"] for r in rs),
                    "costs_rows": sum(r["costs"]["rows"] for r in rs),
                    "calls": sum(r["costs"]["calls"] for r in rs),
                    "cost_usd_billed_est": billed, "cost_usd_list": sum(r["costs"]["cost_usd_list"] for r in rs),
                    "cost_per_loop_usd": billed / len(rs) if rs else None,
                    "cost_per_attempt_usd": billed / n_att if n_att else None,
                    "worst_case_rows": sum(r["costs"]["worst_case_rows"] for r in rs),
                    **{k: sum(r["costs"][k] for r in rs) for k in TOKEN_FIELDS},
                    "cpu_hours": sum(r["cpu_hours"] for r in rs),
                    "timing": {**{f: stats(x.get(f) for x in att) for f in TIMING_FIELDS},
                               ATTEMPT_WALL: stats(wall_seconds(x) for x in att)},
                    "loop_span_hours": stats(r["span_hours"] for r in rs)})
    return out


# ---------------------------------------------------------------------------------------------------- the report
def analyse(x: dict) -> dict:
    run = x["run"]
    for lp in x["loops"]:
        lp["run"] = run
    led = x["ledger"]
    batch_loop = {b["batch_id"]: b.get("loop_id") for b in led if b.get("type") == "batch_pending"
                  and b.get("batch_id")}
    costs_by_loop: dict[str, list[dict]] = defaultdict(list)
    mapped_via = Counter()
    for r in x["costs"]:
        lid, via = row_loop(r, batch_loop)
        mapped_via[via] += 1
        costs_by_loop[lid or "(unmapped)"].append(r)
    rows = [loop_row(lp, costs_by_loop) for lp in x["loops"]]
    known = {lp["loop_id"] for lp in x["loops"]}
    groups = group_rows(rows, x["loops"])
    led_b = ledger_block(led)
    bat = batches(x["costs"], led)
    api = api_block(x["events"])
    ses = sessions_block(x["sessions"], x["meta"])
    costs = costs_block(x["costs"])
    final = (x["meta"] or {}).get("final") or {}
    errs = x["errors"]
    status = x["status"]
    live = None
    if status and isinstance(status.get("pid"), int):
        live = records.process_alive(status["pid"], status.get("created"))
    files = {**{f"loops/{lp['loop_id']}/proposals.jsonl": lp["integrity"] for lp in x["loops"]},
             **x["integrity"]}
    integ = {
        "files": {k: {kk: v.get(kk) for kk in ("present", "lines", "torn_last_line", "damaged_lines", "damaged_at",
                                              "rows_of_run")
                      if kk in v} for k, v in files.items()},
        "torn_last_lines": sum(int(v.get("torn_last_line") or 0) for v in files.values()),
        "damaged_lines": sum(int(v.get("damaged_lines") or 0) for v in files.values()),
        "duplicate_a": {r["loop_id"]: r["integrity"]["duplicate_a"] for r in rows if r["integrity"]["duplicate_a"]},
        "missing_a": {r["loop_id"]: r["integrity"]["missing_a_count"] for r in rows
                      if r["integrity"]["missing_a_count"]},
        "records_other_loop_id": {r["loop_id"]: r["integrity"]["records_other_loop_id"] for r in rows
                                  if r["integrity"]["records_other_loop_id"]},
        "records_other_run_id": {r["loop_id"]: r["integrity"]["records_other_run_id"] for r in rows
                                 if r["integrity"]["records_other_run_id"]},
        "loop_json_other_loop_id": [r["loop_id"] for r in rows if r["integrity"]["loop_json_other_loop_id"]],
        "loops_without_loop_json": [r["loop_id"] for r in rows if not r["loop_json"]],
        "loop_json_counts_differ": {r["loop_id"]: r["integrity"]["loop_json_counts_differ"] for r in rows
                                    if r["integrity"]["loop_json_counts_differ"]},
        "loop_folders_without_spec": list(x["no_spec"]),
        "partition_loops_without_folder": sorted(set(x["partition_loops"] or []) - known - set(x["no_spec"])),
        "loop_folders_not_in_partition": sorted(known - set(x["partition_loops"])) if x["partition_loops"] is not None
        else None,
        "costs_batches_split": bat["split"], "costs_batches_incomplete": bat["incomplete"],
        "costs_rows_without_batch_token": bat["rows_without_batch_token"],
        "costs_batches_unknown_to_ledger": bat["unknown_to_ledger"],
        "ledger_batches_committed_without_rows": bat["committed_without_rows"],
        "ledger_batches_pending": bat["pending_not_committed"],
        "ledger_billed_calls_in_no_batch": bat["billed_calls_in_no_batch"],
        "ledger_billed_calls_in_no_batch_usd": bat["billed_calls_in_no_batch_usd"],
        "ledger_call_lines_duplicated": led_b["call_lines_duplicated"],
        "costs_rows_mapped_via": dict(sorted(mapped_via.items())),
        "costs_rows_unmapped_or_other_loop": sorted(k for k in costs_by_loop if k not in known),
        "costs_calls_vs_ledger_billed_in_batches": {
            "costs_csv": costs["calls"],
            "ledger": led_b["completed_calls"] + led_b["unknown_cost_calls"] - bat["billed_calls_in_no_batch"]},
        "costs_tokens_vs_ledger": {k: {"costs_csv": costs[k], "ledger": led_b[k]} for k in TOKEN_FIELDS},
        "costs_rows_events_vs_rows": {"events": api["costs_rows_events"], "costs_csv": costs["rows"]},
        "records_tries_vs_ledger_calls": {
            "records": sum(r["tries"] for r in rows),
            "ledger": led_b["completed_calls"] + led_b["unknown_cost_calls"] + led_b["failed_tries"]},
        "errors_jsonl": {"entries": len(errs),
                         "kinds": dict(sorted(Counter(e.get("kind") for e in errs).items())),
                         "first": [{k: e.get(k) for k in ("utc", "where", "kind")} for e in errs[:5]]},
        "sessions_without_exit_line": ses["without_exit_line"], "exit_lines_without_start": ses["exit_without_start"],
        "session_error_lines": ses["error_lines"],
        "status_json": {"written_utc": (status or {}).get("written_utc"), "runner_alive_or_unknown": live},
    }
    integ["problems"], integ["notes"] = problems(integ), notes(integ, final)
    att_total = sum(r["attempts"] for r in rows)
    headline = {
        "loops": len(rows), "loops_done": sum(bool(r["done"]) for r in rows),
        "loops_truncated": sum(bool(r["truncated"]) for r in rows),
        "loops_without_loop_json": len(integ["loops_without_loop_json"]),
        "exit_reasons": dict(sorted(Counter(str(r["exit_reason"]) for r in rows).items())),
        "attempts": att_total, "valid": sum(r["valid"] for r in rows), "failed": sum(r["failed"] for r in rows),
        "failed_by_kind": dict(sorted(sum((Counter(r["failed_by_kind"]) for r in rows), Counter()).items())),
        "failed_by_stage": dict(sorted(sum((Counter(r["failed_by_stage"]) for r in rows), Counter()).items())),
        "cut_replies": sum(r["cut_replies"] for r in rows),
        "cut_replies_code_complete": sum(r["cut_replies_code_complete"] for r in rows),
        "cut_replies_failed": sum(r["cut_replies_failed"] for r in rows),
        "tries": sum(r["tries"] for r in rows), "attempts_retried": sum(r["attempts_retried"] for r in rows),
        "costs": costs,
        "cost_per_loop_usd": costs["cost_usd_billed_est"] / len(rows) if rows else None,
        "cost_per_attempt_usd": costs["cost_usd_billed_est"] / att_total if att_total else None,
        "records_llm_cost_usd": sum(r["records_llm_cost_usd"] for r in rows),
        "cpu_hours": sum(r["cpu_hours"] for r in rows),
        "meta_final": {k: final.get(k) for k in ("exit_reason", "cost_usd", "ledger_cost_usd", "tier_mismatches",
                                                 "models_returned", "cpu_core_hours", "loops_done", "loops_pending",
                                                 "loops_truncated", "sandbox_checks_pending", "tokens")},
        "api_pauses": api["api_pauses"], "api_pauses_by_reason": api["api_pauses_by_reason"],
        "failed_tries": led_b["failed_tries"], "failed_by_error_kind": led_b["failed_by_error_kind"],
        "completed_calls": led_b["completed_calls"], "unknown_cost_calls": led_b["unknown_cost_calls"],
        "sessions": len(ses["sessions"]), "sessions_with_exit_line": len(ses["sessions"]) - ses["without_exit_line"],
        "session_wall_hours": ses["wall_hours"], "logging_problems": len(integ["problems"]),
        "logging_notes": len(integ["notes"])}
    return {"run": run, "headline": headline, "loops": rows, "groups": groups, "ledger": led_b, "api": api,
            "sessions": ses, "integrity": integ,
            "meta_start": (x["meta"] or {}).get("start"), "fields": whitelists()}


def notes(i: dict, final: dict) -> list[str]:
    """What is worth knowing but is the harness working as designed: a costs batch split into rows (one row per
    provider, model, priced tier and effort, ``budget.batch_rows``: a call of unknown cost is priced at the dearest
    tier) and tier mismatches (counted, never a stop, B1)."""
    out = []
    for b in i["costs_batches_split"]:
        out.append(f"costs batch {b['batch_id']} ({b['loop_id']}) is split into {b['rows']} rows, differing by "
                   f"{', '.join(b['differ_by']) or 'nothing in the row key'}: "
                   + "; ".join(f"row {j} {r['service_tier']} {r['n_calls']} call(s)"
                               + (f" [{r['why']}]" if r['why'] else "") for j, r in enumerate(b["rows_detail"], 1)))
    if final and final.get("tier_mismatches"):
        out.append(f"meta.json final block: {final['tier_mismatches']} tier mismatch(es)")
    return out


def problems(i: dict) -> list[str]:
    """The logging problems, in words (an empty list: none found)."""
    out = []
    for name, f in i["files"].items():
        if f.get("torn_last_line"):
            out.append(f"{name}: a torn last line (bytes after the last newline; a write in progress or a crash)")
        if f.get("damaged_lines"):
            out.append(f"{name}: {f['damaged_lines']} damaged line(s) (not a JSON object), at lines {f['damaged_at']}")
    for lid, d in i["duplicate_a"].items():
        out.append(f"{lid}: attempt indices recorded more than once: {d}")
    for lid, n in i["missing_a"].items():
        out.append(f"{lid}: {n} attempt index(es) missing below the highest")
    for lid, n in i["records_other_loop_id"].items():
        out.append(f"{lid}: {n} record(s) name another loop_id")
    for lid, n in i["records_other_run_id"].items():
        out.append(f"{lid}: {n} record(s) name another run_id")
    for lid in i["loop_json_other_loop_id"]:
        out.append(f"{lid}: loop.json names another loop_id")
    for lid in i["loops_without_loop_json"]:
        out.append(f"{lid}: no loop.json (a loop running or killed before its first exit)")
    for lid, d in i["loop_json_counts_differ"].items():
        out.append(f"{lid}: a done loop's loop.json counts differ from its records: {d}")
    if i["loop_folders_without_spec"]:
        out.append(f"loop folders without spec.json: {i['loop_folders_without_spec']}")
    if i["partition_loops_without_folder"]:
        out.append(f"loops in partition.json with no folder (not started): {i['partition_loops_without_folder']}")
    if i["loop_folders_not_in_partition"]:
        out.append(f"loop folders not in partition.json: {i['loop_folders_not_in_partition']}")
    for b in i["costs_batches_incomplete"]:
        out.append(f"costs batch {b['batch_id']}: rows {b['rows_present']} of {b['rows_declared']}")
    if i["costs_rows_without_batch_token"]:
        out.append(f"{i['costs_rows_without_batch_token']} costs row(s) of the run without a batch token")
    if i["costs_batches_unknown_to_ledger"]:
        out.append(f"costs batches the ledger does not record: {i['costs_batches_unknown_to_ledger']}")
    if i["ledger_batches_committed_without_rows"]:
        out.append(f"ledger batches committed with no costs.csv row: {i['ledger_batches_committed_without_rows']}")
    if i["ledger_batches_pending"]:
        out.append(f"ledger batches pending, not committed: {i['ledger_batches_pending']}")
    if i["ledger_billed_calls_in_no_batch"]:
        out.append(f"{i['ledger_billed_calls_in_no_batch']} billed ledger call(s) in no batch "
                   f"(${i['ledger_billed_calls_in_no_batch_usd']:.6f} not yet in costs.csv)")
    if i["ledger_call_lines_duplicated"]:
        out.append(f"{i['ledger_call_lines_duplicated']} ledger call line(s) repeat a call id")
    if i["costs_rows_unmapped_or_other_loop"]:
        out.append(f"costs rows of the run mapped to no loop of it: {i['costs_rows_unmapped_or_other_loop']}")
    c = i["costs_calls_vs_ledger_billed_in_batches"]
    if c["costs_csv"] != c["ledger"]:
        out.append(f"costs.csv's calls ({c['costs_csv']}) differ from the ledger's billed calls in batches "
                   f"({c['ledger']})")
    if i["errors_jsonl"]["entries"]:
        out.append(f"errors.jsonl: {i['errors_jsonl']['entries']} entr(ies), kinds {i['errors_jsonl']['kinds']}")
    if i["sessions_without_exit_line"]:
        out.append(f"{i['sessions_without_exit_line']} session(s) with no exit line (running, or ended without one)")
    if i["exit_lines_without_start"]:
        out.append(f"{i['exit_lines_without_start']} exit line(s) with no start line before them")
    if i["session_error_lines"]:
        out.append(f"sessions.jsonl: {i['session_error_lines']} error line(s)")
    return out


def whitelists() -> dict:
    return {"spec": list(SPEC_FIELDS), "proposer": list(PROPOSER_FIELDS), "record": list(RECORD_FIELDS),
            "loop_json": list(LOOP_FIELDS), "event": list(EVENT_FIELDS), "ledger": list(LEDGER_FIELDS),
            "error": [*ERROR_FIELDS, "kind (exception type name)"], "status": list(STATUS_FIELDS),
            "session": list(SESSION_FIELDS), "meta_start": list(META_START_FIELDS),
            "meta_final": list(META_FINAL_FIELDS), "meta_session": list(META_SESSION_FIELDS),
            "tokens": list(TOKEN_FIELDS), "costs_csv": list(COSTS_FIELDS), "timing": [*TIMING_FIELDS, ATTEMPT_WALL]}


# ------------------------------------------------------------------------------------------------------- outputs
def f_usd(x) -> str:
    return "—" if x is None else f"${x:.4f}"


def f_num(x, d=1) -> str:
    if x is None:
        return "—"
    return f"{x:,.{d}f}" if isinstance(x, float) else f"{x:,}"


def f_counts(d: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items()) or "none"


def render(s: dict, command: str) -> str:
    h, i = s["headline"], s["integrity"]
    c, mf = h["costs"], h["meta_final"]
    w = [f"# M2 pilot operations: {s['run']}", "",
         f"Generated by `{SCRIPT}` (`{command}`); do not edit by hand. It reads operational fields only (#67's "
         "no-outcome rule): identifiers, exits, attempts, failures, cut replies, costs, tokens, timing, API pauses, "
         "ledger tries and logging integrity. No V, T, gate score, label, acceptance or estimand is read or shown.", "",
         "## Headline", "",
         f"- Loops: {h['loops']} (done {h['loops_done']}, of which truncated {h['loops_truncated']}; without "
         f"loop.json {h['loops_without_loop_json']}); exit reasons: {f_counts(h['exit_reasons'])}.",
         f"- Attempts (a >= 1): {h['attempts']:,}; valid {h['valid']:,}; failed {h['failed']:,}"
         + (f" ({h['failed'] / h['attempts']:.1%})" if h["attempts"] else "") + ".",
         f"- Failed by kind: {f_counts(h['failed_by_kind'])}. By stage: {f_counts(h['failed_by_stage'])}.",
         f"- Cut replies (finish_reason \"length\"): {h['cut_replies']} (code still extracted "
         f"{h['cut_replies_code_complete']}; failed at the reply stage {h['cut_replies_failed']}).",
         f"- API tries in the records: {h['tries']:,} over {h['attempts']:,} attempts ({h['attempts_retried']} "
         "attempts needed more than one try).",
         f"- Cost (costs.csv, this run): {c['rows']} rows in {c['batches']} batches, {c['calls']:,} calls, billed "
         f"estimate {f_usd(c['cost_usd_billed_est'])} (list {f_usd(c['cost_usd_list'])}); per loop "
         f"{f_usd(h['cost_per_loop_usd'])}, per attempt {f_usd(h['cost_per_attempt_usd'])}; rows booked at the worst "
         f"case {c['worst_case_rows']} ({c['worst_case_calls']} call(s) of unknown cost); tiers "
         f"{f_counts(c['service_tiers'])}.",
         f"- meta.json final block: exit {mf.get('exit_reason')}; cost {f_usd(mf.get('cost_usd'))}, ledger cost "
         f"{f_usd(mf.get('ledger_cost_usd'))}; tier mismatches {mf.get('tier_mismatches')}; models returned "
         f"{', '.join(mf.get('models_returned') or []) or '—'}; CPU {f_num(mf.get('cpu_core_hours'), 2)} core-hours.",
         f"- Tokens (costs.csv): input {c['input_tokens']:,}, cached input {c['cached_input_tokens']:,}, output "
         f"{c['output_tokens']:,}, reasoning {c['reasoning_tokens']:,}.",
         f"- The API: {h['api_pauses']} pauses ({f_counts(h['api_pauses_by_reason'])}); the ledger's failed tries "
         f"{h['failed_tries']:,} ({f_counts(h['failed_by_error_kind'])}) against {h['completed_calls']:,} completed "
         f"calls and {h['unknown_cost_calls']} of unknown cost.",
         f"- Sessions: {h['sessions']} ({h['sessions_with_exit_line']} with an exit line), "
         f"{h['session_wall_hours']:.2f} wall hours; records' CPU {h['cpu_hours']:.2f} core-hours.",
         f"- Logging problems: {h['logging_problems']}; notes (the harness as designed, e.g. a split costs batch): "
         f"{h['logging_notes']}" + (" (listed below)." if h["logging_problems"] or h["logging_notes"] else "."), "",
         "## Per loop", "",
         "| loop | arm | instance | n | draw | exit | K reached | attempts | valid | failed | cut | tries | "
         "costs rows | calls | billed | records' cost | CPU h | span h |",
         "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in s["loops"]:
        w.append(f"| {r['loop_id']} | {r['arm']} | {r['instance_id']} | {f_num(r['n_val'])} | {r['draw']} | "
                 f"{r['exit_reason'] or '—'} | {f_num(r['K_reached'])} | {r['attempts']} | {r['valid']} | "
                 f"{r['failed']} | {r['cut_replies']} | {r['tries']} | {r['costs']['rows']} | {r['costs']['calls']} | "
                 f"{f_usd(r['costs']['cost_usd_billed_est'])} | {f_usd(r['records_llm_cost_usd'])} | "
                 f"{r['cpu_hours']:.2f} | {f_num(r['span_hours'], 2)} |")
    w += ["", "Failures per loop (stage/kind):", ""]
    for r in s["loops"]:
        w.append(f"- {r['loop_id']}: {f_counts(r['failed_by_stage_kind'])}")
    w += ["", "## Totals by arm and n", "",
          "| arm, n | loops | done | attempts | valid | failed | cut (complete / failed) | tries | calls | billed | "
          "per loop | per attempt | worst-case rows | input tok | cached tok | output tok | reasoning tok | CPU h |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in s["groups"]:
        w.append(f"| {g['group']} ({', '.join(g['disclosures'])}) | {g['loops']} | {g['done']} | {g['attempts']} | "
                 f"{g['valid']} | {g['failed']} | {g['cut_replies']} ({g['cut_replies_code_complete']} / "
                 f"{g['cut_replies_failed']}) | {g['tries']} | {g['calls']} | {f_usd(g['cost_usd_billed_est'])} | "
                 f"{f_usd(g['cost_per_loop_usd'])} | {f_usd(g['cost_per_attempt_usd'])} | {g['worst_case_rows']} | "
                 f"{g['input_tokens']:,} | {g['cached_input_tokens']:,} | {g['output_tokens']:,} | "
                 f"{g['reasoning_tokens']:,} | {g['cpu_hours']:.2f} |")
    w += [""]
    for g in s["groups"]:
        w.append(f"- {g['group']}: failed by kind {f_counts(g['failed_by_kind'])}; by stage "
                 f"{f_counts(g['failed_by_stage'])}; exits {f_counts(g['exit_reasons'])}.")
    w += ["", "## Timing per arm and n (seconds; median / 95th percentile over attempts, n values)", "",
          "| arm, n | " + " | ".join(f"`{f}`" for f in (*TIMING_FIELDS, ATTEMPT_WALL)) + " | loop span (h) |",
          "|---|" + "---|" * (len(TIMING_FIELDS) + 2)]
    for g in s["groups"]:
        cells = [f"{f_num(t['median'], 1)} / {f_num(t['p95'], 1)} ({t['n']})"
                 for t in (g["timing"][f] for f in (*TIMING_FIELDS, ATTEMPT_WALL))]
        ls = g["loop_span_hours"]
        w.append(f"| {g['group']} | " + " | ".join(cells) + f" | {f_num(ls['median'], 2)} / {f_num(ls['p95'], 2)} |")
    ld = s["ledger"]
    cs = ld["call_seconds"]
    w += ["", f"API call seconds (the ledger's completed calls): median {f_num(cs['median'], 1)}, 95th percentile "
          f"{f_num(cs['p95'], 1)} ({cs['n']} calls).", "",
          "## Sessions", "", "| start (UTC) | exit (UTC) | exit reason | wall h | loops done | loops pending |",
          "|---|---|---|---:|---:|---:|"]
    for x in s["sessions"]["sessions"]:
        w.append(f"| {x['start_utc']} | {x['exit_utc'] or '— (no exit line)'} | {x['exit_reason'] or '—'} | "
                 f"{f_num(x['wall_hours'], 2)} | {f_num(x.get('loops_done'))} | {f_num(x.get('loops_pending'))} |")
    w += ["", "## The API", "",
          f"- events.jsonl events: {f_counts(s['api']['events_by_name'])}.",
          f"- api_pause by reason: {f_counts(s['api']['api_pauses_by_reason'])}; waits announced "
          f"{s['api']['api_pause_wait_seconds']:,.0f} s in all.",
          f"- The ledger: completed calls {ld['completed_calls']:,} (served tiers "
          f"{f_counts(ld['completed_by_service_tier'])}; tier mismatches {ld['tier_mismatches']}; problems "
          f"{f_counts(ld['problems'])}; finish reasons {f_counts(ld['finish_reasons'])}); unknown cost "
          f"{ld['unknown_cost_calls']} (by kind {f_counts(ld['unknown_by_kind'])}; tiers "
          f"{f_counts(ld['unknown_by_service_tier'])}); failed tries "
          f"{ld['failed_tries']:,} by kind {f_counts(ld['failed_by_error_kind'])}, by HTTP status "
          f"{f_counts(ld['failed_by_http_status'])}; sources {f_counts(ld['sources'])}.", "",
          "| hour (UTC) | api pauses | failed tries (by kind) | completed calls |", "|---|---|---|---:|"]
    hours = sorted(set(s["api"]["api_pauses_by_hour"]) | set(ld["failed_by_hour"]) | set(ld["completed_by_hour"]))
    for hh in hours:
        w.append(f"| {hh} | {f_counts(s['api']['api_pauses_by_hour'].get(hh, {}))} | "
                 f"{f_counts(ld['failed_by_hour'].get(hh, {}))} | {ld['completed_by_hour'].get(hh, 0)} |")
    w += ["", "## Logging integrity", "", "Problems:", ""]
    w += [f"- {p}" for p in i["problems"]] or ["- None found."]
    w += ["", "Notes (the harness working as designed):", ""]
    w += [f"- {p}" for p in i["notes"]] or ["- None."]
    w += ["", f"- JSONL and CSV files checked line by line: {len(i['files'])}; torn last lines "
          f"{i['torn_last_lines']}; damaged lines {i['damaged_lines']}.",
          f"- costs.csv rows mapped to loops: {f_counts(i['costs_rows_mapped_via'])}; calls costs.csv "
          f"{i['costs_calls_vs_ledger_billed_in_batches']['costs_csv']:,} against the ledger's billed calls in "
          f"batches {i['costs_calls_vs_ledger_billed_in_batches']['ledger']:,}.",
          f"- Tries in the records {i['records_tries_vs_ledger_calls']['records']:,} against the ledger's call lines "
          f"{i['records_tries_vs_ledger_calls']['ledger']:,} (an attempt left pending holds ledger calls with no "
          "record).",
          f"- errors.jsonl: {i['errors_jsonl']['entries']} entries.",
          f"- status.json written {i['status_json']['written_utc']}; runner process alive (or cannot tell): "
          f"{i['status_json']['runner_alive_or_unknown']}.", "",
          "## What this does not show", "",
          "- Nothing about whether any proposal improved anything: no score, acceptance or gate figure is read.",
          "- Costs are the run's own costs.csv rows (list price; the billed estimate equals list where the provider "
          "reports no cost); calls of unknown cost are booked at their worst case until reconciled with the "
          "provider's usage page.",
          "- Timing pools every attempt of an arm and n; a pilot's few loops say little about the tails of a sweep.",
          ""]
    return LF.join(w)


def finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def dumps(x) -> str:
    return json.dumps(finite(x), indent=1, sort_keys=True, default=str, allow_nan=False)


def rel(p: Path) -> str:
    """A path relative to the repository when it is inside it (meta.json records no home folder)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).as_posix()


def sha256_file(p: Path) -> str | None:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "error": str(e)}
    return {k: g.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}


def write(s: dict, inputs: Inputs, out_root: Path, run_id: str, command: str, a) -> Path:
    out = Path(out_root) / run_id
    if out.exists():
        raise Refused(f"{out} exists; this script never overwrites a report")
    now = datetime.now(timezone.utc).isoformat()
    s = {"run_id": run_id, "experiment": EXPERIMENT, "generated_utc": now, **s}
    meta = {"run_id": run_id, "experiment": EXPERIMENT, "run": s["run"], "generated_utc": now, "command": command,
            **git_info(),
            "inputs": {"raw_root": rel(a.raw_root), "committed_root": rel(a.committed_root),
                       "costs_csv": rel(a.costs_csv), "files": dict(sorted(inputs.files.items()))},
            "scripts": {SCRIPT: sha256_file(REPO_ROOT / SCRIPT)}, "fields": whitelists(),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__}, "paid_calls": 0,
            "cost_usd": 0.0, "outputs": ["summary.md", "summary.json", "meta.json"], "exit_reason": "written"}
    out.mkdir(parents=True)
    (out / "summary.json").write_text(dumps(s) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, command), encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(dumps(meta) + LF, encoding="utf-8", newline=LF)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the loop run's id (results/raw/loops/<run>/)")
    ap.add_argument("--run-id", required=True, help="the report's folder under --out-root")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--committed-root", type=Path, default=DEFAULT_COMMITTED)
    ap.add_argument("--costs-csv", type=Path, default=llm.COSTS_CSV)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    for flag, v in (("--run", a.run), ("--run-id", a.run_id)):
        if not RUN_ID_RE.match(v):
            raise Refused(f"{flag} {v!r}: letters, digits, '.', '_' and '-' only")
    if (Path(a.out_root) / a.run_id).exists():
        raise Refused(f"{Path(a.out_root) / a.run_id} exists; this script never overwrites a report")
    x = read_run(a.raw_root, a.committed_root, a.costs_csv, a.run)
    s = analyse(x)
    command = "uv run python -m analysis.m2_pilot_ops " + " ".join(argv if argv is not None else sys.argv[1:])
    out = write(s, x["inputs"], a.out_root, a.run_id, command, a)
    h = s["headline"]
    print(dumps({"out": str(out), "loops": h["loops"], "attempts": h["attempts"], "failed": h["failed"],
                 "cut_replies": h["cut_replies"], "cost_usd_billed_est": h["costs"]["cost_usd_billed_est"],
                 "logging_problems": h["logging_problems"], "logging_notes": h["logging_notes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
