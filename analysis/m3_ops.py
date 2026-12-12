r"""The operational reading of a paid M3 block's first loops, under the no-outcome rule. From 2026-11-08 an M3 block
starts for real and, after a few hours, its first loops' compute, cost, failures and logging are read against the pass
bars in the M3 runbook (CLAUDE.md); nothing about outcomes may be read. analysis/m2_progress.py refuses M3 run ids, and
analysis/m2_pilot_ops.py prints valid counts and K_reached and writes a committed report, so M3 has this reader.

    uv run --no-sync python -B -m analysis.m3_ops read --run <run id> [--run ...] [--raw <loops raw root>] [--loops]
        [--abandoned <run id>/<loop id> ...]
    uv run --no-sync python -B -m analysis.m3_ops check --run <run id> --bars <bars.json> [--raw ...] [--loops]
        [--abandoned ...]

Run it from a checkout whose .venv is already synced (``--no-sync`` keeps ``uv run`` from installing anything during a
timed block, and ``-B`` keeps Python from writing bytecode). Each prints one JSON object to stdout and writes nothing.
``check`` adds one entry per bar (``{"bar", "value", "limit", "pass"}``) and ``all_pass``; it exits 0 if every bar
passes, 3 if any misses, and 2 on a refusal (a run id that is not one, a run with no loop folders, a run with no loop
whose spec.json was read, so that no bar could be evaluated, a bars file outside the schema below, an ``--abandoned``
loop not read).
``--raw`` defaults to the runner's raw root, ``harness.runner.Roots().raw`` (results/raw/loops; a run's loops are in
``<raw>/<run>/loops/``). ``--abandoned`` marks a loop that a decisions entry abandoned (no file says so). ``--loops``
adds one row per loop.

**What it reads.** Each line or file is cut to a fixed list of fields the moment it is parsed:
- ``<run>/loops/<loop>/spec.json``: ``SPEC_FIELDS``, and ``PROPOSER_FIELDS`` of its proposer;
- ``proposals.jsonl``: ``RECORD_FIELDS``;
- ``loop.json``: ``LOOP_FIELDS``, read after the records, so a loop that has just ended is seen with its loop.json;
- ``<run>/ledger.jsonl`` (``harness.budget``): ``LEDGER_FIELDS``, plus three labels derived from a call line and then
  dropped with it: an unknown-cost call's kind (from the start of its reason, kept only if it is a known kind),
  whether a reply reported no usage (``llm.USAGE_MISSING`` among its flags), and a priced call's ``problem``
  (``PRICED_PROBLEMS``, "other" for any other value; its ``detail`` is never read);
- ``<run>/errors.jsonl``: how many entries, and each one's exception type name (never its message or traceback);
- a gated arm's ``gate-units/*.json`` (``harness.gated``): whether each parses as a JSON object, and nothing else.
  Not even their number is reported, since it follows greedy's acceptances.

**What it never reads.** V, V2, V', T, TR, any score, CV, dV, dT, delta, labels; ``would_accept``, ``accepted``,
``accept_blocked``, ``incumbent_after``, feedback values and texts, shown text; the records' ``k`` and ``t``; the gate
fields of a gated arm's records (``records.GATE_FIELDS``) and the gate units' contents; loop.json's ``K_reached``,
``valid``, acceptance counts, ``final_incumbent``, T_0 and sigma0; events.jsonl (an infra event carries a discarded
V); any ``arrays.npz``, ``incumbent-*.npz``, gate-unit ``.npz``, ``pred.npy``, code, request or response. A test plants
markers in every field outside the lists and checks that none reaches either command's output.

**Timing carries a would-accept signal, so it is reported coarsely.** Some containers run only for a proposal F1's
rule would accept: its purity check, its stage-B completion (prefix scoring), and in a gated arm the gate's units
(a fresh-seed gate fits the child three more times), all counted in the attempt's ``cpu_seconds`` and its wall time;
the near-delta rescore (stage B again) follows dV. CPU per attempt in a small group therefore grows with greedy's
acceptance count. So CPU is reported per run and per proposer label only (the level the
``max_cpu_core_hours_per_attempt`` bar reads), never per (arm, n), per loop or per attempt, and wall time only as the
run's median over loops. Two residual signals stay and are the researcher's decision (keep, coarsen further, or drop):
CPU per attempt at run and label level still carries a weak would-accept signal; and the failed-by-stage/kind counts
include ``predict/impure`` and the completion failures (``predict/predict_timeout`` and ``predict/predict_error``
raised only when a would-accept proposal's completion fails, not told apart here from stage A's), which arise mostly
from would-accept proposals.

**The numbers**, per run, per proposer label, and per (arm, n) with each label within it (CPU and wall time
excepted, above):
- loops started (a folder with spec.json), done (loop.json's ``done``), abandoned (``--abandoned``) and running (the
  rest, paused ones among them; the last loop.json exit reasons are counted);
- attempts (records with a >= 1); failed ones by "stage/kind"; the failure share f = failed / attempts; cut replies
  (``finish_reason`` "length", which every provider's parser normalises to) and their share of attempts, and how many
  of them failed at the reply stage;
- the API: tries (the records' ``tries``), the ledger's priced calls, unbilled failed tries by error kind, priced but
  unusable tries by problem (``bad_response`` with usage, ``model_mismatch``; the harness counts them toward its "api
  errors" and "model mismatch" stops), unknown-cost calls (``call_unknown`` by kind, and replies without usage) and
  calls the ledger marks as a tier mismatch;
- models and tiers returned (records and the ledger's priced calls), and those other than the pinned ones: the spec's
  ``expected_returned_model`` (else its model) and its tier ("default" when it has none);
- cost: the records' ``llm_cost_usd`` in total and per attempt; the ledger's (every call, those of an attempt in
  flight too); and the projected cost per K = 100 loop, by the precedent of the GLM-5.3 pilot's rule D5
  (results/decisions.md, 2026-10-22), at the loops' own K and max_attempts (100 and 150 in M3):
      projected cost per loop = mean cost per attempt x min(max_attempts, K / (1 - f))
  (max_attempts when f = 1; none when the group's loops differ in K or max_attempts, or have no attempt yet);
- tokens; CPU core-hours (``cpu_seconds``: container wall time plus host scoring, one core per slot) in total and per
  attempt (run and label only); wall hours per loop so far (its first ``created_utc`` to its last ``committed_utc``),
  as the run's median over loops (run only).

**Logging checks** (``PROBLEM_KINDS``, and ``EXPECTED_KINDS`` for what a loop shows while it runs): a torn last line of
proposals.jsonl is expected while its loop runs, and a problem in a done or abandoned loop, as is a torn last line of
ledger.jsonl or errors.jsonl (after the second read); a damaged line anywhere is a problem; so are duplicate or missing
attempt indices, a record whose run id or loop id is not its folder's, a folder whose spec does not name it, a done
loop (by loop.json, or by its records reaching K valid proposals or max_attempts) without loop.json, a loop.json that
disagrees with the records on done or attempts, a record missing a required operational field (``REQUIRED``), a model
or tier other than the pinned one, any errors.jsonl entry, a gate-unit file that does not parse, a ledger call of a
loop with no folder, and an unreadable or damaged spec.json or loop.json. A running loop without loop.json or records
yet, or a folder without spec.json yet (a loop starting), is expected. A loop commits its last record before it
writes loop.json, so a disagreement on done or attempts (or a done loop without loop.json) is read once more, after
``LOOP_JSON_WAIT_S`` (one wait per run), before it counts.

**Safe beside a live run.** Files are opened read-only, one at a time, and closed at once; nothing is locked or
written. Only newline-terminated lines are parsed, so a file that grows mid-read gives its committed lines; a torn
tail is read once more after a short wait (an append in progress) before it counts. A file being replaced at that
instant (a sharing violation on Windows) is retried briefly; the harness retries its own replaces and removals the same
way. The module imports the standard library only (no numpy, no harness module: a test checks), so it is light beside
a timed block; ``python -B`` also keeps the interpreter from writing its bytecode cache.

**The bars file** (``check``; tests/fixtures/m3_ops_bars_example.json is an example for tests only, since the real
values are the researcher's decision)::

    {"run": "<run id>",                               optional: the file is for this block (another run is refused)
     "default": {"<bar>": <limit>, ...},              the bars of every proposer label of the run
     "by_label": {"<label>": {"<bar>": <limit>, ...}}, a label's own bars, over "default" key by key
     "logging": "all" | ["<problem kind>", ...],      optional: problem kinds that must not occur (``PROBLEM_KINDS``)
     "comment": "..."}                                optional

Each ``<bar>`` is one of ``NUMERIC_BARS``, a maximum read on the label's figures over the whole run; a limit is a
number >= 0. Every proposer label of the run needs at least one bar; a label in ``by_label`` that the run lacks is
ignored and listed; a run with no proposer label yet (no spec.json read) is refused, so a check never passes with
nothing evaluated. A figure that cannot be computed yet (no attempts) is a miss. Each logging kind is a bar whose
value is the run's count of that problem kind and whose limit is 0.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCRIPT = "analysis/m3_ops.py"
DEFAULT_RAW = Path(__file__).resolve().parents[1] / "results" / "raw" / "loops"  # harness.runner.Roots().raw
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE
EXIT_PASS, EXIT_REFUSED, EXIT_MISS = 0, 2, 3
TORN_WAIT_S = 0.25  # a torn tail is read once more after this wait (an append in progress)
LOOP_JSON_WAIT_S = 2.0  # a done disagreement is read once more after this wait (a loop between its commit and exit)
READ_TRIES, READ_WAIT_S = 5, 0.1  # a file being replaced is briefly unopenable on Windows

# ------------------------------------------------------------------------------- the operational fields it keeps
SPEC_FIELDS = ("namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K", "max_attempts",
               "failures_count_toward_K", "machine")
PROPOSER_FIELDS = ("label", "kind", "provider", "model", "expected_returned_model", "tier", "reasoning_effort")
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
RECORD_FIELDS = ("run_id", "loop_id", "a", "status", "failure_stage", "failure_kind", "finish_reason", "model_returned",
                 "service_tier", "tries", "llm_cost_usd", *TOKEN_FIELDS, "cpu_seconds", "created_utc", "committed_utc")
LOOP_FIELDS = ("done", "exit_reason", "attempts")
LEDGER_FIELDS = ("type", "loop_id", "model_returned", "service_tier", "tier_mismatch", "error_kind", "cost_usd")
CALL_TYPES = ("call", "call_unknown", "call_failed")  # harness.budget's call lines (the others are run and batch lines)
LLM_ERROR_KINDS = ("rate_limited", "server", "config", "network_down", "transport", "bad_response")  # llm.ERROR_KINDS
UNKNOWN_REASONS = (("bad response without usage", "bad_response"), ("request persisted", "crash"),
                   ("stored response unreadable", "stored_unreadable"))  # budget.py's other call_unknown reasons
USAGE_MISSING_PREFIX = "usage missing"  # llm.USAGE_MISSING starts so
PRICED_PROBLEMS = ("bad_response", "model_mismatch")  # llm.CallResult.problem of an unusable priced reply
CUT = "length"  # the finish_reason of a reply cut at max_tokens (harness/extract.py, llm_wire)
EXC_RE = re.compile(r"^[A-Za-z_][\w.]*$")
GATE_UNITS = "gate-units"  # harness.gated.UNITS_DIR

# every record; then a >= 1; a failed one; an llm loop's attempt
REQUIRED = {"record": ("run_id", "loop_id", "a", "status", "created_utc", "committed_utc"),
            "attempt": ("tries", "llm_cost_usd", "cpu_seconds"), "failed": ("failure_stage", "failure_kind"),
            "llm": ("model_returned", "service_tier", "finish_reason", *TOKEN_FIELDS)}
PROBLEM_KINDS = ("damaged_line", "torn_line", "unreadable_file", "attempt_index", "id_mismatch", "no_loop_json",
                 "loop_json_disagrees", "missing_field", "model_mismatch", "tier_mismatch", "errors_jsonl",
                 "gate_unit_unparsed", "ledger_unknown_loop")
RECHECK_KINDS = ("no_loop_json", "loop_json_disagrees")  # read once more after LOOP_JSON_WAIT_S before they count
EXPECTED_KINDS = ("torn_last_line_running", "no_loop_json_running", "no_records_yet", "no_spec_yet")
NUMERIC_BARS = {"max_projected_cost_per_loop_usd": ("cost", "projected_cost_per_loop_usd"),
                "max_failure_share": ("failure_share",), "max_cut_reply_share": ("cut_reply_share",),
                "max_cpu_core_hours_per_attempt": ("cpu", "core_hours_per_attempt"),
                "max_unknown_cost_calls": ("api", "unknown_cost_calls")}
BARS_KEYS = ("run", "default", "by_label", "logging", "comment")
FILE_PROBLEM = {"damaged": "damaged_line", "unreadable": "unreadable_file"}  # a spec.json or loop.json that fails


class Refused(Exception):
    """The inputs do not make a reading (exit 2)."""


def keep(d: dict, names) -> dict:
    return {k: d[k] for k in names if k in d}


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def num(x) -> float:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else 0.0


def utc(text) -> datetime | None:
    try:
        t = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        return None
    return None if t is None else (t if t.tzinfo else t.replace(tzinfo=timezone.utc))


# ------------------------------------------------------------------------------------------------------- reading
def read_bytes(path: Path) -> bytes | None:
    """The file's bytes, or None if it is absent; read-only, never locked. A sharing violation (a writer replacing the
    file at that instant) is retried briefly, then raised (an OSError)."""
    for i in range(READ_TRIES):
        try:
            with open(path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None
        except PermissionError:
            if i == READ_TRIES - 1:
                raise
            time.sleep(READ_WAIT_S)
    return None


def jsonl(path: Path, names, derive: Callable[[dict], dict] | None = None) -> tuple[list[dict], dict]:
    """The committed (newline-terminated) lines, each cut to ``names`` (plus ``derive(line)``'s labels) as it is
    parsed, and the file's state: present, a torn last line (bytes after the last newline, still there on a second
    read after ``TORN_WAIT_S``), damaged lines (a committed line that is not a JSON object), unreadable."""
    info = {"present": False, "torn_last_line": False, "damaged_lines": 0, "unreadable": False}
    try:
        b = read_bytes(path)
        if b and not b.endswith(b"\n"):
            time.sleep(TORN_WAIT_S)
            b = read_bytes(path) or b
    except OSError:
        info["unreadable"] = True
        return [], info
    if b is None:
        return [], info
    end = b.rfind(b"\n") + 1
    rows = []
    for line in b[:end].split(b"\n")[:-1]:
        try:
            rec = json.loads(line)
        except ValueError:  # UnicodeDecodeError included; a blank line too, as harness.records.read_jsonl refuses it
            rec = None
        if not isinstance(rec, dict):
            info["damaged_lines"] += 1
            continue
        cut = keep(rec, names)
        if derive is not None:
            cut.update(derive(rec))
        rows.append(cut)
    info.update(present=True, torn_last_line=end < len(b))
    return rows, info


def json_obj(path: Path) -> tuple[dict | None, str]:
    """(the object, "ok"), or (None, "absent" | "damaged" | "unreadable"). The caller cuts it at once."""
    try:
        b = read_bytes(path)
    except OSError:
        return None, "unreadable"
    if b is None:
        return None, "absent"
    try:
        d = json.loads(b)
    except ValueError:
        return None, "damaged"
    return (d, "ok") if isinstance(d, dict) else (None, "damaged")


def ledger_labels(line: dict) -> dict:
    """An unknown-cost call's kind, from the start of its reason (``budget.Budget.record_error``: "<kind>: ...", or one
    of ``UNKNOWN_REASONS``; else "other"), whether a reply reported no usage, and a priced call's problem (one of
    ``PRICED_PROBLEMS``, else "other"; None for a usable reply); the reason, detail and flags are not kept."""
    out = {"usage_missing": any(isinstance(f, str) and f.startswith(USAGE_MISSING_PREFIX)
                                for f in line.get("flags") or [])}
    if line.get("type") == "call" and line.get("problem") is not None:
        out["problem"] = line["problem"] if line["problem"] in PRICED_PROBLEMS else "other"
    if line.get("type") == "call_unknown":
        reason = str(line.get("reason") or "")
        m = re.match(r"^([a-z_]+):", reason)
        kind = m.group(1) if m and m.group(1) in LLM_ERROR_KINDS else None
        out["unknown_kind"] = kind or next((k for start, k in UNKNOWN_REASONS if reason.startswith(start)), "other")
    return out


def error_kind(line: dict) -> dict:
    """An errors.jsonl entry's exception type name: the first unindented line after the traceback's last ``  File``
    frame, before its colon; anything else is "unparsed". The message is never kept."""
    lines = str(line.get("traceback") or "").splitlines()
    last = max((i for i, x in enumerate(lines) if x.startswith("  File ")), default=-1)
    name = next((x.split(":", 1)[0].strip() for x in lines[last + 1:] if x and not x[0].isspace()), "")
    return {"kind": name.rsplit(".", 1)[-1] if last >= 0 and EXC_RE.match(name) else "unparsed"}


def gate_units_unparsed(folder: Path) -> int:
    """A gated loop's gate-unit files (written atomically, so never torn when the harness works) that do not parse as a
    JSON object, and damaged or torn lines of any JSONL file there. Nothing in them is kept; ``.npz`` files are never
    opened."""
    if not folder.is_dir():
        return 0
    bad = 0
    for p in sorted(folder.iterdir()):
        if p.suffix == ".json":
            bad += json_obj(p)[1] in ("damaged", "unreadable")
        elif p.suffix == ".jsonl":
            info = jsonl(p, ())[1]
            bad += info["damaged_lines"] + info["torn_last_line"] + info["unreadable"]
    return bad


def read_loop(d: Path) -> dict:
    spec_raw, spec_state = json_obj(d / "spec.json")
    spec = keep(spec_raw, SPEC_FIELDS) if spec_raw is not None else None
    if spec is not None:
        p = spec_raw.get("proposer")
        spec["proposer"] = keep(p, PROPOSER_FIELDS) if isinstance(p, dict) else {}
    del spec_raw
    recs, integ = jsonl(d / "proposals.jsonl", RECORD_FIELDS)
    info_raw, info_state = json_obj(d / "loop.json")  # after the records: a loop that just ended has its loop.json
    info = keep(info_raw, LOOP_FIELDS) if info_raw is not None else None
    del info_raw
    return {"loop_id": d.name, "spec": spec, "spec_state": spec_state, "records": recs, "integrity": integ,
            "info": info, "info_state": info_state, "gate_units_unparsed": gate_units_unparsed(d / GATE_UNITS)}


# ------------------------------------------------------------------------------------------------------ one loop
def spec_loop_id(spec: dict) -> str:
    """``harness.config.LoopSpec.loop_id`` from the spec's fields."""
    return (f"{spec.get('namespace')}-{spec.get('instance_id')}-d{spec.get('draw')}-n{spec.get('n_val')}-"
            f"{spec.get('arm')}-{spec.get('disclosure')}-K{spec.get('K')}-{spec['proposer'].get('label')}")


def loop_facts(lp: dict, run: str, calls: list[dict], abandoned: bool) -> tuple[dict, list[dict], list[dict]]:
    """One loop's figures, and its problems and expected-while-running entries ({"kind", "loop", "detail"})."""
    lid, spec, recs, info, integ = lp["loop_id"], lp["spec"], lp["records"], lp["info"], lp["integrity"]
    prop = spec["proposer"]
    problems, expected = [], []

    def flag(kind: str, detail: str, into: list | None = None) -> None:
        (problems if into is None else into).append({"kind": kind, "loop": lid, "detail": detail})

    att = [r for r in recs if is_int(r.get("a")) and r["a"] >= 1]
    failed = [r for r in att if r.get("status") == "failed"]
    n_valid = sum(r.get("status") == "valid" for r in att)
    a_max = max((r["a"] for r in recs if is_int(r.get("a"))), default=-1)
    K, cap = spec.get("K"), spec.get("max_attempts")
    counts_a = spec.get("failures_count_toward_K") is True
    records_done = is_int(K) and is_int(cap) and (a_max >= cap or n_valid >= K or (counts_a and a_max >= K))
    done = bool(info and info.get("done") is True)
    state = "abandoned" if abandoned else "done" if done or records_done else "running"
    pinned = prop.get("expected_returned_model") or ([prop["model"]] if prop.get("model") else [])
    tier = prop.get("tier") or "default"
    priced = [c for c in calls if c.get("type") == "call"]
    models = {r["model_returned"] for r in att if r.get("model_returned")} | \
        {c["model_returned"] for c in priced if c.get("model_returned")}
    tiers = {r["service_tier"] for r in att if r.get("service_tier")} | \
        {c["service_tier"] for c in priced if c.get("service_tier")}
    first = min((t for t in (utc(r.get("created_utc")) for r in recs) if t), default=None)
    last = max((t for t in (utc(r.get("committed_utc")) for r in recs) if t), default=None)
    cut = [r for r in att if r.get("finish_reason") == CUT]
    f = {"run": run, "loop_id": lid, "namespace": spec.get("namespace"), "instance_id": spec.get("instance_id"),
         "draw": spec.get("draw"), "n_val": spec.get("n_val"), "arm": spec.get("arm"), "label": prop.get("label"),
         "machine": spec.get("machine"),
         "K": K, "max_attempts": cap, "state": state, "exit_reason": (info or {}).get("exit_reason"),
         "attempts": len(att), "failed": len(failed),
         "failed_by": Counter(f"{r.get('failure_stage')}/{r.get('failure_kind')}" for r in failed),
         "cut_replies": len(cut), "cut_failed_at_reply": sum(r.get("failure_stage") == "reply" for r in cut),
         "tries": sum(int(num(r.get("tries"))) for r in att), "calls": len(priced),
         "failed_tries_by_kind": Counter(str(c.get("error_kind")) for c in calls if c.get("type") == "call_failed"),
         "priced_failed_by_problem": Counter(str(c["problem"]) for c in priced if c.get("problem") is not None),
         "unknown_by_kind": Counter(str(c.get("unknown_kind")) for c in calls if c.get("type") == "call_unknown"),
         "usage_missing": sum(c.get("usage_missing") is True for c in priced),
         "tier_mismatch_calls": sum(c.get("tier_mismatch") is True for c in priced),
         "records_cost": sum(num(r.get("llm_cost_usd")) for r in att), "ledger_cost": sum(num(c.get("cost_usd"))
                                                                                          for c in calls),
         "tokens": {k: sum(int(num(r.get(k))) for r in att) for k in TOKEN_FIELDS},
         "cpu_s": sum(num(r.get("cpu_seconds")) for r in att),
         "wall_hours": (last - first).total_seconds() / 3600 if first and last else None,
         "models": models, "models_unexpected": {m for m in models if m not in pinned} if prop.get("kind") == "llm"
         else set(), "tiers": tiers, "tiers_unexpected": {t for t in tiers if t != tier},
         "torn_last_line": integ["torn_last_line"]}

    if integ["unreadable"]:
        flag("unreadable_file", "proposals.jsonl could not be opened")
    if integ["damaged_lines"]:
        flag("damaged_line", f"proposals.jsonl: {integ['damaged_lines']} damaged line(s)")
    if integ["torn_last_line"]:
        if state == "running":
            flag("torn_last_line_running", "proposals.jsonl: a torn last line (an append in progress)", expected)
        else:
            flag("torn_line", f"proposals.jsonl: a torn last line in a {state} loop")
    if not integ["present"] and not integ["unreadable"] and state == "running":
        flag("no_records_yet", "no proposals.jsonl yet", expected)  # a done loop without records disagrees, below
    a_vals = [r.get("a") for r in recs]
    dup = sorted({a for a, c in Counter(a for a in a_vals if is_int(a)).items() if c > 1})
    missing = sorted(set(range(a_max + 1)) - {a for a in a_vals if is_int(a)})
    if dup or missing or any(not is_int(a) for a in a_vals):
        flag("attempt_index", f"duplicate a {dup[:10]}, missing a {missing[:10]} ({len(missing)} missing), "
                              f"{sum(not is_int(a) for a in a_vals)} not an integer")
    other_run = sum(r.get("run_id") not in (None, run) for r in recs)
    other_loop = sum(r.get("loop_id") not in (None, lid) for r in recs)
    if other_run or other_loop:
        flag("id_mismatch", f"{other_run} record(s) name another run id, {other_loop} another loop id")
    if spec_loop_id(spec) != lid:
        flag("id_mismatch", "spec.json's fields name another loop id than its folder")
    if lp["info_state"] in ("damaged", "unreadable"):
        flag(FILE_PROBLEM[lp["info_state"]], f"loop.json is {lp['info_state']}")
    elif info is None:
        if state == "running":
            flag("no_loop_json_running", "no loop.json yet (it is written when the loop exits)", expected)
        elif records_done:
            flag("no_loop_json", "the records reach K valid proposals or max_attempts, and there is no loop.json")
    else:
        if done != records_done:
            flag("loop_json_disagrees", f"loop.json says done {done}; the records say {records_done}")
        if done and info.get("attempts") != a_max:
            flag("loop_json_disagrees", f"loop.json's attempts {info.get('attempts')} differ from the records' "
                                        f"last index {a_max}")
    missing_f = Counter()
    for r in recs:
        need = list(REQUIRED["record"])
        if is_int(r.get("a")) and r["a"] >= 1:
            need += REQUIRED["attempt"] + (REQUIRED["failed"] if r.get("status") == "failed" else ()) + \
                (REQUIRED["llm"] if prop.get("kind") == "llm" else ())
        missing_f.update(k for k in need if r.get(k) is None)
        if r.get("status") not in ("valid", "failed"):
            missing_f["status (valid or failed)"] += 1
    if missing_f:
        flag("missing_field", f"records missing fields: {dict(sorted(missing_f.items()))}")
    if f["models_unexpected"]:
        flag("model_mismatch", f"model(s) returned {sorted(f['models_unexpected'])}, pinned {sorted(pinned)}")
    if f["tiers_unexpected"] or f["tier_mismatch_calls"]:
        flag("tier_mismatch", f"tier(s) {sorted(f['tiers_unexpected'])} other than the requested {tier!r}; "
                              f"{f['tier_mismatch_calls']} ledger call(s) marked tier_mismatch")
    if lp["gate_units_unparsed"]:
        flag("gate_unit_unparsed", f"{lp['gate_units_unparsed']} gate-unit file(s) or line(s) do not parse")
    return f, problems, expected


# ------------------------------------------------------------------------------------------------------- groups
def projected_cost(per_attempt: float | None, f: float | None, K, max_attempts) -> float | None:
    """D5's projection (results/decisions.md, 2026-10-22): mean cost per attempt x min(max_attempts, K / (1 - f))."""
    if per_attempt is None or f is None or not is_int(K) or not is_int(max_attempts):
        return None
    return per_attempt * (max_attempts if f >= 1 else min(max_attempts, K / (1 - f)))


def summarize(fs: list[dict], cpu: bool = False, wall: bool = False) -> dict:
    """A group's figures. ``cpu`` adds the CPU block (run and label levels only) and ``wall`` the median wall hours
    per loop (run level only): both follow greedy's acceptances (module docstring)."""
    att, failed = sum(f["attempts"] for f in fs), sum(f["failed"] for f in fs)
    share = (lambda x: x / att) if att else (lambda x: None)
    fail_share = share(failed)
    cost = sum(f["records_cost"] for f in fs)
    per = cost / att if att else None
    shapes = {(f["K"], f["max_attempts"]) for f in fs}
    K, cap = next(iter(shapes)) if len(shapes) == 1 else (None, None)
    walls = [f["wall_hours"] for f in fs if f["wall_hours"] is not None]
    states = Counter(f["state"] for f in fs)
    cut = sum(f["cut_replies"] for f in fs)

    def summed(key: str) -> dict:
        return dict(sorted(sum((f[key] for f in fs), Counter()).items()))

    out = {
        "loops": {"started": len(fs), "done": states["done"], "running": states["running"],
                  "abandoned": states["abandoned"],
                  "last_exit_reasons_not_done": dict(sorted(Counter(str(f["exit_reason"]) for f in fs
                                                                    if f["state"] != "done" and f["exit_reason"])
                                                            .items()))},
        "attempts": att, "failed": failed, "failure_share": fail_share, "failed_by_stage_kind": summed("failed_by"),
        "cut_replies": cut, "cut_reply_share": share(cut),
        "cut_replies_failed_at_reply": sum(f["cut_failed_at_reply"] for f in fs),
        "api": {"tries": sum(f["tries"] for f in fs), "ledger_priced_calls": sum(f["calls"] for f in fs),
                "failed_tries_unbilled_by_kind": summed("failed_tries_by_kind"),
                "failed_tries_priced_by_problem": summed("priced_failed_by_problem"),
                "unknown_cost_calls": sum(sum(f["unknown_by_kind"].values()) + f["usage_missing"] for f in fs),
                "unknown_cost_by_kind": summed("unknown_by_kind"),
                "usage_missing_calls": sum(f["usage_missing"] for f in fs),
                "tier_mismatch_calls": sum(f["tier_mismatch_calls"] for f in fs)},
        "models_returned": sorted(set().union(*(f["models"] for f in fs))),
        "models_unexpected": sorted(set().union(*(f["models_unexpected"] for f in fs))),
        "tiers_returned": sorted(set().union(*(f["tiers"] for f in fs))),
        "tiers_unexpected": sorted(set().union(*(f["tiers_unexpected"] for f in fs))),
        "cost": {"records_llm_cost_usd": cost, "per_attempt_usd": per,
                 "projected_cost_per_loop_usd": projected_cost(per, fail_share, K, cap),
                 "projection_K": K, "projection_max_attempts": cap,
                 "ledger_cost_usd": sum(f["ledger_cost"] for f in fs)},
        "tokens": {k: sum(f["tokens"][k] for f in fs) for k in TOKEN_FIELDS}}
    if cpu:
        out["cpu"] = {"core_hours": sum(f["cpu_s"] for f in fs) / 3600,
                      "core_hours_per_attempt": sum(f["cpu_s"] for f in fs) / 3600 / att if att else None}
    if wall:
        out["wall_hours_per_loop"] = {"median": statistics.median(walls) if walls else None}
    return out


def proposer_identity(spec: dict) -> dict:
    p = spec["proposer"]
    return {"kind": p.get("kind"), "provider": p.get("provider"), "model": p.get("model"),
            "pinned_models": p.get("expected_returned_model"), "tier": p.get("tier") or "default",
            "reasoning_effort": p.get("reasoning_effort")}


def by_label(fs: list[dict], cpu: bool) -> dict:
    out = defaultdict(list)
    for f in fs:
        out[str(f["label"])].append(f)
    return {k: summarize(v, cpu=cpu) for k, v in sorted(out.items())}


def read_run(raw: Path, run: str, abandoned: set[str], with_loops: bool) -> dict:
    base = Path(raw) / run
    if not (base / "loops").is_dir():
        raise Refused(f"run {run}: no loop folders under {base / 'loops'}")
    dirs = sorted(p for p in (base / "loops").iterdir() if p.is_dir())
    lps = [read_loop(d) for d in dirs]
    ledger, led_i = jsonl(base / "ledger.jsonl", LEDGER_FIELDS, ledger_labels)
    errors, err_i = jsonl(base / "errors.jsonl", (), error_kind)
    calls = defaultdict(list)
    for c in ledger:
        if c.get("type") in CALL_TYPES:
            calls[c.get("loop_id")].append(c)

    def facts_of(lp: dict) -> tuple[dict, list[dict], list[dict]]:
        return loop_facts(lp, run, calls.get(lp["loop_id"], []), f"{run}/{lp['loop_id']}" in abandoned)

    found = {i: facts_of(lp) for i, lp in enumerate(lps) if lp["spec"] is not None}
    again = [i for i, (_, p, _) in found.items() if any(x["kind"] in RECHECK_KINDS for x in p)]
    if again:  # a loop between its last commit and its loop.json: one wait for the run, then those loops once more
        time.sleep(LOOP_JSON_WAIT_S)
        for i in again:
            lp = read_loop(dirs[i])
            if lp["spec"] is not None:
                lps[i], found[i] = lp, facts_of(lp)
    facts, problems, expected, specs = [], [], [], {}
    for i, lp in enumerate(lps):
        if lp["spec"] is None:
            if lp["spec_state"] == "absent":
                expected.append({"kind": "no_spec_yet", "loop": lp["loop_id"], "detail": "a loop folder without "
                                                                                         "spec.json (a loop starting)"})
            else:
                problems.append({"kind": FILE_PROBLEM[lp["spec_state"]], "loop": lp["loop_id"],
                                 "detail": f"spec.json is {lp['spec_state']}"})
            continue
        f, p, e = found[i]
        facts.append(f)
        problems += p
        expected += e
        specs.setdefault(str(f["label"]), proposer_identity(lp["spec"]))
    known = {lp["loop_id"] for lp in lps}
    for lid, n in sorted(Counter(c.get("loop_id") for c in ledger if c.get("type") in CALL_TYPES
                                 and c.get("loop_id") not in known).items(), key=lambda kv: str(kv[0])):
        problems.append({"kind": "ledger_unknown_loop", "loop": None, "detail": f"{n} ledger call(s) of loop {lid!r}, "
                                                                                f"which has no folder"})
    for name, i in (("ledger.jsonl", led_i), ("errors.jsonl", err_i)):
        if i["unreadable"]:
            problems.append({"kind": "unreadable_file", "loop": None, "detail": f"{name} could not be opened"})
        if i["damaged_lines"]:
            problems.append({"kind": "damaged_line", "loop": None, "detail": f"{name}: {i['damaged_lines']} damaged "
                                                                             f"line(s)"})
        if i["torn_last_line"]:
            problems.append({"kind": "torn_line", "loop": None, "detail": f"{name}: a torn last line"})
    err_kinds = dict(sorted(Counter(e["kind"] for e in errors).items()))
    if errors:
        problems.append({"kind": "errors_jsonl", "loop": None, "detail": f"{len(errors)} entr(ies), kinds {err_kinds}"})
    groups = defaultdict(list)
    for f in facts:
        groups[(str(f["arm"]), f["n_val"] if is_int(f["n_val"]) else -1)].append(f)
    out = {"totals": {**summarize(facts, cpu=True, wall=True),
                      "namespaces": sorted({str(f["namespace"]) for f in facts}),
                      "machines": sorted({str(f["machine"]) for f in facts}), "proposers": specs},
           "by_label": by_label(facts, cpu=True),
           "by_arm_n": {f"{arm} n={n}": {"arm": arm, "n_val": n, "totals": summarize(fs),
                                         "by_label": by_label(fs, cpu=False)}  # no CPU or wall time per (arm, n)
                        for (arm, n), fs in sorted(groups.items())},
           "logging": {"problem_count": len(problems),
                       "problem_counts": {k: c for k in PROBLEM_KINDS if (c := sum(p["kind"] == k for p in problems))},
                       "problems": problems,
                       "expected_while_running": expected,
                       "expected_counts": {k: c for k in EXPECTED_KINDS
                                           if (c := sum(e["kind"] == k for e in expected))},
                       "errors_jsonl": {"entries": len(errors), "kinds": err_kinds},
                       "ledger_present": led_i["present"]},
           "_facts": facts}  # for the --abandoned check; removed before printing
    if with_loops:
        out["loops"] = [{k: f[k] for k in ("loop_id", "namespace", "instance_id", "draw", "n_val", "arm", "label",
                                           "state", "exit_reason", "attempts", "failed", "cut_replies", "tries",
                                           "torn_last_line")}  # no CPU or wall time per loop
                        | {"records_llm_cost_usd": f["records_cost"], "ledger_cost_usd": f["ledger_cost"],
                           "models_returned": sorted(f["models"]), "tiers_returned": sorted(f["tiers"])}
                        for f in facts]
    return out


def reading(runs: list[str], raw: Path, abandoned: list[str], with_loops: bool, command: str) -> dict:
    for r in runs:
        if not RUN_ID_RE.match(r):
            raise Refused(f"{r!r} is not a run id")
    if len(set(runs)) != len(runs):
        raise Refused("a run is named twice")
    res = {r: read_run(raw, r, set(abandoned), with_loops) for r in runs}
    unknown = sorted(set(abandoned) - {f"{r}/{f['loop_id']}" for r in runs for f in res[r]["_facts"]})
    if unknown:
        raise Refused(f"--abandoned names loops that were not read: {unknown}")
    for r in runs:
        del res[r]["_facts"]
    return {"tool": SCRIPT, "command": command, "read_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "raw": str(raw), "runs": res,
            "fields_read": {"spec": list(SPEC_FIELDS), "proposer": list(PROPOSER_FIELDS),
                            "record": list(RECORD_FIELDS), "loop_json": list(LOOP_FIELDS),
                            "ledger": [*LEDGER_FIELDS, "unknown_kind (derived)", "usage_missing (derived)",
                                       "problem (derived: bad_response, model_mismatch or other)"],
                            "errors_jsonl": ["kind (exception type name, derived)"],
                            "gate_units": ["parses or not"]}}


# --------------------------------------------------------------------------------------------------------- bars
def load_bars(path: Path, run: str) -> dict:
    d, state = json_obj(Path(path))
    if d is None:
        raise Refused(f"bars file {path}: {state}")
    bad = sorted(set(d) - set(BARS_KEYS))
    if bad:
        raise Refused(f"bars file: unknown keys {bad} (allowed: {list(BARS_KEYS)})")
    if "run" in d and d["run"] != run:
        raise Refused(f"bars file is for run {d['run']!r}, not {run!r}")

    def bar_set(x, where: str) -> dict:
        if not isinstance(x, dict):
            raise Refused(f"bars file: {where} is not an object")
        wrong = sorted(set(x) - set(NUMERIC_BARS))
        if wrong:
            raise Refused(f"bars file: {where}: unknown bars {wrong} (allowed: {list(NUMERIC_BARS)})")
        for k, v in x.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v >= 0:
                raise Refused(f"bars file: {where}.{k} must be a number >= 0, not {v!r}")
        return dict(x)

    labels = d.get("by_label", {})
    if not isinstance(labels, dict):
        raise Refused("bars file: by_label is not an object")
    logging = d.get("logging", [])
    if logging == "all":
        logging = list(PROBLEM_KINDS)
    if not isinstance(logging, list) or any(k not in PROBLEM_KINDS for k in logging):
        raise Refused(f"bars file: logging is \"all\" or a list of {list(PROBLEM_KINDS)}")
    return {"default": bar_set(d.get("default", {}), "default"),
            "by_label": {str(k): bar_set(v, f"by_label.{k}") for k, v in labels.items()}, "logging": logging}


def check(run_out: dict, bars: dict) -> tuple[list[dict], list[str]]:
    """One entry per bar, and the bars file's labels the run lacks. A run with no proposer label (no loop whose
    spec.json was read: an empty loops folder, or loops all starting) is refused: no bar could be evaluated."""
    if not run_out["by_label"]:
        raise Refused("no loop with a spec.json was read, so no bar can be evaluated; nothing to check")
    out = []
    for label, stats in run_out["by_label"].items():
        mine = {**bars["default"], **bars["by_label"].get(label, {})}
        if not mine:
            raise Refused(f"bars file: no bars for proposer label {label!r} (give \"default\" or by_label)")
        for name, limit in mine.items():
            v: Any = stats
            for k in NUMERIC_BARS[name]:
                v = v.get(k) if isinstance(v, dict) else None
            out.append({"bar": f"{label} {name}", "value": v, "limit": limit,
                        "pass": v is not None and v <= limit})
    counts = run_out["logging"]["problem_counts"]
    for kind in bars["logging"]:
        out.append({"bar": f"logging no {kind}", "value": counts.get(kind, 0), "limit": 0,
                    "pass": counts.get(kind, 0) == 0})
    return out, sorted(set(bars["by_label"]) - set(run_out["by_label"]))


# ---------------------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.m3_ops", description="M3's operational reader (no outcomes); see "
                                                                     "the module docstring")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("read", "check"):
        p = sub.add_parser(name)
        p.add_argument("--run", action="append", required=True, help="a run id (read: repeatable)")
        p.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="the loops raw root (runner.Roots().raw)")
        p.add_argument("--loops", action="store_true", help="one row per loop as well")
        p.add_argument("--abandoned", action="append", default=[], help="<run id>/<loop id> a decisions entry "
                                                                         "abandoned (repeatable)")
        if name == "check":
            p.add_argument("--bars", type=Path, required=True, help="the bars file (schema in the module docstring)")
    a = ap.parse_args(argv)
    try:
        if a.command == "check" and len(a.run) != 1:
            raise Refused("check reads one run (one block) at a time")
        bars = load_bars(a.bars, a.run[0]) if a.command == "check" else None
        out = reading(a.run, a.raw, a.abandoned, a.loops, a.command)
        code = EXIT_PASS
        if bars is not None:
            entries, unused = check(out["runs"][a.run[0]], bars)
            out.update(bars=entries, bars_labels_not_in_run=unused,
                       all_pass=bool(entries) and all(e["pass"] for e in entries))  # never a vacuous pass
            code = EXIT_PASS if out["all_pass"] else EXIT_MISS
    except Refused as e:
        print(json.dumps({"tool": SCRIPT, "command": a.command, "refused": str(e)}))
        return EXIT_REFUSED
    print(json.dumps(out, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
