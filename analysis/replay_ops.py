r"""The N100's two replay gate runs, fresh-seed replay and training CV, as a committed operational record (PREREG §7.4;
the researcher's approval of 2026-10-23, approval page item R7).

    uv run python -m analysis.replay_ops            # the confirmatory runs (m2-fresh-seed, m2-train-cv): interim
    uv run python -m analysis.replay_ops --full     # the same, with the run totals: at G2 and the final reading only
    uv run python -m analysis.replay_ops --pilot    # the pilot runs (not confirmatory; no projection)

**Interim and full readings** (the researcher's answer of 2026-10-23 to PR #135's question 1). A reading of the
confirmatory runs is interim unless ``--full`` is given: its ``meta.json`` and ``summary.md`` hold only the N100's
projection multiple, at two decimals, the projected finish date (UTC, to the day), the stop-and-ask items, the
problems and notes, the inputs' sha256 and the script's identity. No queued units, slot-hours or unit totals, since
differences between committed readings in git history would give back per-batch unit counts. Fuller run totals are
committed only at the two approved points, G2 and the final reading after the last replay session (decisions
2026-10-23, R3 and R7), with ``--full``. The residual, that the multiple at two decimals still moves when a batch is
planned, is disclosed in the summary. The pilot runs' record is always full (a fixed timing sample, not confirmatory).

The gate runner (``gates/replay.py``) writes ``results/raw/gates/<run_id>/``, which is gitignored, and its meta.json
holds fields that follow the accepted edits, so it is never committed as it is. This script writes, for each of the
two runs that has a folder, ``results/gates/<run_id>/meta.json`` and ``summary.md`` (LF line endings), and nothing
else. Each reading replaces the last; git keeps the earlier ones. It runs on the N100 between replay sessions, in
seconds, and reads nothing but the files below. ``--raw-root``, ``--out-root`` and ``--now`` are for tests.

**What it reads, on a whitelist.** Every record is cut to fixed fields the moment it is parsed, and a test plants
marker values in every other field and checks that none reaches an output:
- the gate run's ``meta.json``: ``gate``, ``run_id``, ``params.source_root`` (written with the home folder removed) and
  ``params.machine``'s profile; each session's ``SESSION_FIELDS``, its red-team run id, its machine check's profile and
  its loop-sample status's sampled, done, not-done and not-started totals (the lists' lengths only). Never a session's
  ``edits``, ``units`` or ``source_machines``;
- ``units.jsonl`` cut to ``UNIT_FIELDS`` (status, failure stage and kind, seconds, the source and the replay machine,
  and the unit id only to count each unit once), as ``analysis/m2_progress.py`` cuts unit records. Never
  ``first_edit``, ``first_side``, ``failure_detail``, an array, a loss or a score;
- ``status.json``: its state and update time;
- the transfer folders ``results/raw/transfer/m2-f1-grid-<batch>/`` (``BATCHES``): ``receipt.json`` (``RECEIPT_KEYS``,
  all required; a missing or unknown key is refused, by name), the optional ``released.json`` (``RELEASED_KEYS``,
  likewise) and the row count of ``m2-f1-grid-<batch>.manifest.csv`` (nothing else of it);
- for the projection only (confirmatory runs), the frozen descoping script's own reader, ``m2_progress.read_gate_runs``,
  on its own whitelist: the run's machine, source runs and loop sample, the latest session's planned-unit total and
  loop-sample counts, and the units' status and slot-seconds. The planned total enters the queued units and nothing
  else, and no output carries a per-session count (the researcher's decision of 2026-10-23).

**What it writes.** Run totals only: sessions, units finished and failed by kind, slot-seconds and wall time, and
failure shares by (source machine, replay machine). Never a count of units per batch, per stratum (n) or per session,
because those follow the accepted edits. The transfer's placed, held and released loop ids and their counts by n are
design facts (the researcher, 2026-10-23) and are reported with each batch's hashes and check; its entries and bytes
only as totals over the batches.

**The N100's projection** (confirmatory runs only), by the frozen descoping script's own definition
(``analysis/m2_progress.py``, its docstring's *The N100* and ``project``'s N100 part): ``gate_work`` and ``project`` are
imported, not re-implemented. Needed is the runs' queued units that hold a slot times the mean slot-seconds of their
finished units; capacity is the N100's 3 slots over the hours to 2026-11-02 00:00 UTC at utilisation 0.952; the
multiple is needed over capacity. Above 1, or incomplete, the script says stop and ask (``m2_progress.flags_for``'s
two N100 items): no item in PREREG §9.7's drop order is N100 work. ``m2_progress`` takes a gate plan as stale when more
of its sampled loops are done than when it was made; here "done" is "placed on the N100" by the receipts (the replay's
source runs hold only placed loops), and with no readable receipt the plans' freshness cannot be told: stop and ask
(Claude's addition to the frozen script's two items, for the researcher's approval). A confirmatory run that is a
timing sample is refused (m2_progress leaves timing samples out of M2's runs).

**The separate line** (decides nothing): sampled loops that no plan holds because they are held back (the n = 20,000
loops, held until the ranked strata finish) or not yet copied (still on the 285H), at the committed per-loop rates
(``RATE_PER_LOOP``): compute_g1's slot-seconds per replayed edit for each gate times m2-scope's replayed edits per
sampled loop. Its sources are cited at the constants. With no readable receipt it is not computed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analysis import m2_progress as mp
from bottomless.seeds import REPO_ROOT
from harness import machines
from harness.runner import RUN_ID_RE

LF = "\n"
SCRIPT = "analysis/replay_ops.py"
EXPERIMENT = "gates"
DEFAULT_RAW = REPO_ROOT / "results" / "raw"
DEFAULT_OUT = REPO_ROOT / "results" / EXPERIMENT
GATE_LABEL = {"fresh-seed": "fresh-seed replay", "train-cv": "training CV"}
RUNS = {"confirmatory": {"fresh-seed": "m2-fresh-seed", "train-cv": "m2-train-cv"},
        "pilot": {"fresh-seed": "m2-replay-pilot-fresh-seed", "train-cv": "m2-replay-pilot-train-cv"}}

# ------------------------------------------------------------------------------- the operational fields it keeps
META_FIELDS = ("gate", "run_id")
SESSION_FIELDS = ("exit_reason", "started_utc", "finished_utc", "workers", "streams_released", "git_commit",
                  "git_dirty_tracked", "git_untracked_code", "prereg_sha256", "code_sha256", "settings_sha256",
                  "approved_image")
UNIT_FIELDS = ("unit", "status", "failure_stage", "failure_kind", "cpu_seconds", "seconds", "source_machine", "machine")
SECONDS_OPS = ("fit", "predict", "cv")  # the keys of a unit's ``seconds`` (gates/common.py, ``_once``)
STATUS_FIELDS = ("state", "updated_utc")
TRANSFER_RUN = "m2-f1-grid"
BATCHES = ("d01", "d23", "d45", "d67", "d89")  # one per 285H session list of the grid
RECEIPT_KEYS = ("batch", "tar_sha256", "manifest_sha256", "entries", "bytes", "placed", "held", "check", "ref", "utc")
RELEASED_KEYS = ("released", "utc")

# ----------------------------------------------------------------- the committed per-loop rates (the separate line)
# compute_g1's gate-design costing per replayed edit: its N100 slot-hours for every accepted F1 edit and starter over
# their count (results/compute-g1/g1-compute-20261014/summary.md section 11, "The replaced items": 224.0 and 250.6 N100
# seconds per edit; the unrounded values from its meta.json, gate_design.m2["nbal | full | N100"] and counts["nbal"]),
# times m2-scope's replayed edits per sampled loop (results/m2-scope/m2-scope-20261015/summary.md section 1a, the 50%
# loops rows: 6,158 replay units, 6,157.5 in its options.csv, over the 180 loops of the shared sample; a replay unit
# there is one replayed edit, a k = 3 fresh-seed set or one CV container, not one of the gate runner's units;
# results/loop-sample/m2-f1-grid-20261023). The 180 loops at both rates are m2-scope's N100 share, 811.7 slot-hours,
# 0.846 of the M2 window at compute_g1's measured utilisation.
G1_EDITS = 12225.0  # A = 12,105 accepted F1 edits plus the 120 starters
G1_SLOT_HOURS = {"fresh-seed": 760.56727090118, "train-cv": 851.0098229657057}
SCOPE_UNITS, SCOPE_LOOPS = 6157.5, 180
RATE_PER_LOOP = {g: h / G1_EDITS * SCOPE_UNITS / SCOPE_LOOPS for g, h in G1_SLOT_HOURS.items()}  # N100 slot-hours

# ------------------------------------------------------------------------------- what a written value may look like
HEX_RE = re.compile(r"^[0-9A-Fa-f]{7,64}$")
SHA256_RE = re.compile(r"^[0-9A-Fa-f]{64}$")
TEXT_RE = re.compile(r"^[A-Za-z0-9 ._:/,;=+()@-]{1,200}$")
CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
LOOP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
N_RE = re.compile(r"-n(\d+)-")
CHECK_RE = re.compile(r"^missing (\d+), mismatched (\d+), extra (\d+)$")
HOME_RE = re.compile(r"^(?:[A-Za-z]:[\\/]+(?:Users|Documents and Settings)[\\/]+[^\\/]+|/mnt/[A-Za-z]/Users/[^/]+"
                     r"|/(?:var/)?home/[^/]+|/Users/[^/]+|/root)(?=[\\/]|$)", re.IGNORECASE)
UNC_RE = re.compile(r"^(\\\\|//)[^\\/]+")  # \\host\share: the host's name can carry the user's
PATH_RE = re.compile(r"^[A-Za-z0-9 ._:/\\~()-]{1,300}$")
EXIT_RE = re.compile(r"^(?:completed|stopped by request|time limit|error|stopped|(?:paused|stopped): [a-z_]{1,40})$")
IMAGE_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
UNRECOGNISED = "unrecognised"


class Refused(SystemExit):
    """The inputs do not make a record (no run folder, a receipt that does not fit its format)."""


def keep(d: dict, names) -> dict:
    return {k: d[k] for k in names if k in d}


def token(value, pattern: re.Pattern) -> str | None:
    """A whitelisted string as written: itself when it has the expected form, ``UNRECOGNISED`` otherwise, None if
    absent."""
    if value is None:
        return None
    return value if isinstance(value, str) and pattern.match(value) else UNRECOGNISED


def count(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def length(value) -> int | None:
    return len(value) if isinstance(value, list) else None


def num(value) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else 0.0


def flag(value) -> bool | None:
    return value if isinstance(value, bool) else None


def profile(value) -> str | None:
    if value is None:
        return None
    return value if value in machines.PROFILES else UNRECOGNISED


def time_token(value) -> str | None:
    """A whitelisted time as written: itself when it parses as an ISO 8601 time, ``UNRECOGNISED`` otherwise."""
    if value is None:
        return None
    return value if utc(value) is not None and TEXT_RE.match(value) else UNRECOGNISED


def utc(text) -> datetime | None:
    if not isinstance(text, str):
        return None
    try:
        return mp.utc(text)
    except ValueError:
        return None


def strip_home(path) -> str | None:
    """``params.source_root`` without the user's home folder: repository-relative when inside this checkout, else
    with the home folder (this host's, or any Windows, Linux or macOS user folder) written as ``~``."""
    if not isinstance(path, str):
        return None
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except (ValueError, OSError):
            pass
    home = str(Path.home()).rstrip("/\\")
    if len(home) > 1 and (path == home or path.startswith(home + os.sep)):
        out = "~" + path[len(home):]
    else:
        out = UNC_RE.sub(r"\1(host)", HOME_RE.sub("~", path))
    return out if PATH_RE.match(out) else UNRECOGNISED


def sha256_file(p: Path) -> str | None:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else None


def rel_raw(p: Path, raw_root: Path) -> str:
    return Path(p).relative_to(raw_root).as_posix()


# ------------------------------------------------------------------------------------------------------ the gate run
def session_row(s: dict) -> dict:
    """One session of a gate run's meta.json cut to its operational fields (gates/common.py, ``GateRun.start`` and
    ``finish``; gates/replay.py, ``run``)."""
    row = keep(s, SESSION_FIELDS)
    rt, mc, st = s.get("redteam"), s.get("machine_check"), s.get("loop_sample_status")
    sample = None
    if isinstance(st, dict):
        sample = {"sampled": count(st.get("sampled")), "done": count(st.get("done")),
                  "not_done": length(st.get("not_done")), "not_started": length(st.get("not_started"))}
    return {"exit_reason": token(row.get("exit_reason"), EXIT_RE), "started_utc": time_token(row.get("started_utc")),
            "finished_utc": time_token(row.get("finished_utc")), "workers": count(row.get("workers")),
            "streams_released": count(row.get("streams_released")), "git_commit": token(row.get("git_commit"), HEX_RE),
            "git_dirty_tracked": flag(row.get("git_dirty_tracked")),
            "git_untracked_code": flag(row.get("git_untracked_code")),
            "prereg_sha256": token(row.get("prereg_sha256"), SHA256_RE),
            "code_sha256": token(row.get("code_sha256"), SHA256_RE),
            "settings_sha256": token(row.get("settings_sha256"), SHA256_RE),
            "approved_image": token(row.get("approved_image"), IMAGE_RE),
            "redteam_run_id": token(rt.get("redteam_run_id"), RUN_ID_RE) if isinstance(rt, dict) else None,
            "machine_profile": profile(mc.get("profile")) if isinstance(mc, dict) else None,
            "loop_sample": sample}


def read_run(raw_root: Path, run_id: str, gate: str) -> dict:
    d = Path(raw_root) / "gates" / run_id
    raw = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise Refused(f"{run_id}: meta.json is not a JSON object")
    meta = keep(raw, META_FIELDS)
    if meta.get("gate") != gate or meta.get("run_id") != run_id:
        raise Refused(f"{run_id}: meta.json names gate {meta.get('gate')!r} and run {meta.get('run_id')!r}, not "
                      f"{gate!r} and {run_id!r}")
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    machine = params.get("machine") if isinstance(params.get("machine"), dict) else {}
    sessions = [session_row(s) for s in (raw.get("sessions") or []) if isinstance(s, dict)]
    rows, torn = mp.read_jsonl(d / "units.jsonl", True, UNIT_FIELDS)
    units: dict = {}
    for r in rows:  # the first record of a unit id counts (gates/common.py, ``read_units``)
        units.setdefault(r.get("unit"), r)
    status = mp.read_json(d / "status.json", STATUS_FIELDS) or {}
    files = [d / f for f in ("meta.json", "units.jsonl", "status.json") if (d / f).is_file()]
    return {"run_id": run_id, "gate": gate, "dir": d, "source_root": strip_home(params.get("source_root")),
            "machine": profile(machine.get("profile")), "timing_sample": params.get("timing_sample") is not None,
            "sessions": sessions, "units": list(units.values()),
            "torn_last_line": torn, "status": {"state": token(status.get("state"), CODE_RE),
                                               "updated_utc": time_token(status.get("updated_utc"))},
            "files": files}


def session_hours(s: dict) -> float | None:
    a, b = utc(s["started_utc"]), utc(s["finished_utc"])
    return (b - a).total_seconds() / 3600 if a and b else None


def run_totals(run: dict) -> dict:
    """Run totals of the units and sessions: no count per batch, stratum or session."""
    units, sessions = run["units"], run["sessions"]
    failed = [u for u in units if u.get("status") == "failed"]
    ok = sum(u.get("status") == "ok" for u in units)
    kinds = Counter(f"{token(u.get('failure_stage'), CODE_RE)}/{token(u.get('failure_kind'), CODE_RE)}"
                    for u in failed)
    by_op = {op: sum(num(u["seconds"].get(op)) for u in units if isinstance(u.get("seconds"), dict)) / 3600
             for op in SECONDS_OPS}
    pairs: dict[tuple, list[int]] = {}
    for u in units:
        k = (profile(u.get("source_machine")), profile(u.get("machine")))
        pairs.setdefault(k, [0, 0])
        pairs[k][0] += 1
        pairs[k][1] += u.get("status") == "failed"
    cpu = sum(num(u.get("cpu_seconds")) for u in units)
    hours = [session_hours(s) for s in sessions]
    starts = [t for t in (utc(s["started_utc"]) for s in sessions) if t]
    ends = [t for t in (utc(s["finished_utc"]) for s in sessions) if t]
    return {"sessions": len(sessions), "sessions_finished": sum(h is not None for h in hours),
            "exit_reasons": dict(sorted(Counter(s["exit_reason"] or "none" for s in sessions).items())),
            "wall_hours": sum(h for h in hours if h is not None),
            "first_start_utc": min(starts).isoformat() if starts else None,
            "last_finish_utc": max(ends).isoformat() if ends else None,
            "units_finished": len(units), "units_ok": ok, "units_failed": len(failed),
            "units_other_status": len(units) - ok - len(failed),
            "failed_share": len(failed) / len(units) if units else None,
            "failure_kinds": dict(sorted(kinds.items())), "slot_hours": cpu / 3600,
            "slot_seconds_per_unit": cpu / len(units) if units else None, "op_hours": by_op,
            "by_machines": [{"source_machine": s, "replay_machine": m, "units": n, "failed": f,
                             "failed_share": f / n if n else None}
                            for (s, m), (n, f) in sorted(pairs.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))]}


# ---------------------------------------------------------------------------------------------------- the transfer
def loop_ids(value, where: str) -> list[str]:
    """Loop ids as Windows PowerShell 5.1's ConvertTo-Json writes them: a list, a bare string for one, and an empty
    list or null for none. Each id must name its n (``-n<n>-``)."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise Refused(f"{where}: not a loop id, a list of them, an empty list or null")
    bad = [x for x in items if not (LOOP_ID_RE.match(x) and N_RE.search(x))]
    if bad:
        raise Refused(f"{where}: {len(bad)} value(s) are not loop ids naming their n (-n<n>-)")
    return list(items)


def read_object(path: Path, keys: tuple[str, ...]) -> dict:
    """A transfer file with exactly ``keys`` (UTF-8; a byte-order mark is tolerated), refused by name otherwise."""
    try:
        d = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise Refused(f"{path.parent.name}/{path.name}: not JSON ({type(e).__name__})") from None
    if not isinstance(d, dict):
        raise Refused(f"{path.parent.name}/{path.name}: not a JSON object")
    missing, unknown = [k for k in keys if k not in d], sorted(set(d) - set(keys))
    if missing or unknown:
        raise Refused(f"{path.parent.name}/{path.name}: " + "; ".join(
            x for x in (f"missing key(s) {missing}" if missing else "",
                        f"unknown key(s) {unknown}" if unknown else "") if x))
    if not isinstance(d["utc"], str) or utc(d["utc"]) is None:
        raise Refused(f"{path.parent.name}/{path.name}: utc is not an ISO 8601 time")
    return d


def read_receipt(path: Path, batch: str) -> dict:
    d = read_object(path, RECEIPT_KEYS)
    where = f"{path.parent.name}/receipt.json"
    if d["batch"] not in (batch, f"{TRANSFER_RUN}-{batch}"):
        raise Refused(f"{where}: batch {d['batch']!r} is not this folder's ({batch})")
    for k in ("tar_sha256", "manifest_sha256"):
        if not (isinstance(d[k], str) and SHA256_RE.match(d[k])):
            raise Refused(f"{where}: {k} is not a sha256 in hex")
    for k in ("entries", "bytes"):
        if count(d[k]) is None:
            raise Refused(f"{where}: {k} is not a whole number")
    for k in ("check", "ref"):
        if not isinstance(d[k], str):
            raise Refused(f"{where}: {k} is not a string")
    return {"batch": batch, "tar_sha256": d["tar_sha256"], "manifest_sha256": d["manifest_sha256"],
            "entries": d["entries"], "bytes": d["bytes"], "placed": loop_ids(d["placed"], f"{where}: placed"),
            "held": loop_ids(d["held"], f"{where}: held"), "check": token(d["check"], TEXT_RE),
            "check_clean": bool((m := CHECK_RE.match(d["check"])) and all(int(x) == 0 for x in m.groups())),
            "ref": token(d["ref"], TEXT_RE), "utc": d["utc"]}


def manifest_rows(path: Path) -> int | None:
    """The manifest's row count (non-empty lines); nothing of its content is kept."""
    return sum(1 for line in path.read_bytes().splitlines() if line.strip()) if path.is_file() else None


def by_n(ids) -> dict[str, int]:
    c = Counter(int(N_RE.search(i).group(1)) for i in ids)
    return {str(n): c[n] for n in sorted(c)}


def read_transfer(raw_root: Path) -> dict:
    """The receipts of the grid's transfer batches: what is placed on the N100, what is held, and each batch's check.
    A held loop that a released.json lists is placed."""
    base = Path(raw_root) / "transfer"
    batches, pending, files = [], [], []
    for b in BATCHES:
        d = base / f"{TRANSFER_RUN}-{b}"
        if not d.is_dir():
            continue
        if not (d / "receipt.json").is_file():
            pending.append(b)
            continue
        r = read_receipt(d / "receipt.json", b)
        files.append(d / "receipt.json")
        rel = None
        if (d / "released.json").is_file():
            x = read_object(d / "released.json", RELEASED_KEYS)
            rel = {"released": loop_ids(x["released"], f"{d.name}/released.json: released"), "utc": x["utc"]}
            files.append(d / "released.json")
        man = d / f"{TRANSFER_RUN}-{b}.manifest.csv"
        if man.is_file():
            files.append(man)
        batches.append({**r, "released": rel, "manifest_rows": manifest_rows(man)})
    released = {i for x in batches if x["released"] for i in x["released"]["released"]}
    placed = {i for x in batches for i in x["placed"]} | released
    held = {i for x in batches for i in x["held"]} - placed
    totals = {k: sum(x[k] or 0 for x in batches) for k in ("entries", "bytes", "manifest_rows")}
    for x in batches:  # a batch's entries, bytes and rows are written only as totals over the batches
        rows, entries = x.pop("manifest_rows"), x.pop("entries")
        x.pop("bytes")
        x["manifest_matches_entries"] = None if rows is None else rows == entries
    return {"batches": batches, "folders_without_receipt": pending, "placed": sorted(placed), "held_now": sorted(held),
            "released": sorted(released), "files": files, **totals}


# -------------------------------------------------------------------------------------------- the N100's projection
def projection(raw_root: Path, run_ids: list[str], transfer: dict, now: datetime) -> tuple[dict, set[str]]:
    """The N100's multiple by ``m2_progress``'s own code (``read_gate_runs``, ``gate_work``, ``project``), with the
    receipts' placed loops as the done loops of the stale check, and the separate line at the committed rates; and
    the runs' loop sample (the shared sample's loop ids)."""
    runs = mp.read_gate_runs(raw_root, run_ids)
    for g in runs:  # gate_work takes these as whole numbers
        if any(x is not None and count(x) is None for x in (g.sampled, g.covered)):
            raise Refused(f"{g.run_id}: the latest session's loop-sample counts are not whole numbers")
    placed, held = set(transfer["placed"]), set(transfer["held_now"])
    gates = mp.gate_work(runs, {(src, lid) for g in runs for src in g.source_runs for lid in placed})
    n1 = mp.project(mp.inventory([]), {}, gates, now, frozenset()).n100
    outside, samples = [], set()
    for g in runs:
        sample = set(g.sample_loops)
        if any(not (LOOP_ID_RE.match(i) and N_RE.search(i)) for i in sample):
            raise Refused(f"{g.run_id}: its loop sample holds values that are not loop ids naming their n (-n<n>-)")
        samples.add(tuple(sorted(sample)))
        h, c = sample & held, sample - placed - held
        outside.append({"run_id": g.run_id, "gate": g.gate, "held_back": len(h), "held_back_by_n": by_n(h),
                        "not_yet_copied": len(c), "not_yet_copied_by_n": by_n(c),
                        "slot_hours_per_loop": RATE_PER_LOOP[g.gate], "slot_hours": (len(h) + len(c)) * RATE_PER_LOOP[g.gate]})
    if not transfer["batches"]:  # with no receipt, which sampled loops are in no plan cannot be told
        outside = []
    extra = sum(x["slot_hours"] for x in outside)
    need = n1["need_slot_hours"]
    odd = [f"gate run {g['run_id']}'s plan covers {g['covered_loops']} sampled loops, more than the {g['sampled_loops_done_now']} "
           "the receipts place: a receipt may be missing" for g in gates
           if g["sampled_loops_done_now"] is not None and (g["covered_loops"] or 0) > g["sampled_loops_done_now"]]
    stop = []
    if n1["multiple"] is not None and n1["multiple"] > mp.EXCEEDED_ABOVE:  # m2_progress.flags_for's N100 items
        stop.append(f"the N100's multiple is {n1['multiple']:.2f}: no item the rule drops is N100 work, so stop and ask")
    if n1["incomplete"]:
        stop.append("the N100's projection is incomplete (" + "; ".join(n1["incomplete"]) + "): stop and ask")
    if runs and not transfer["batches"]:
        stop.append("no transfer receipt was read, so whether each gate plan covers every loop placed on the N100 "
                    "cannot be told (m2_progress's stale check): stop and ask")
    keys = ("run_id", "gate", "queued_holding_a_slot", "finished", "failed", "slot_seconds_per_unit", "rate_from",
            "slot_hours", "stale", "sampled_loops", "covered_loops", "sampled_loops_done_now")
    rows = [{**{k: g[k] for k in keys}, **{k: count(g[k]) for k in ("sampled_loops", "covered_loops")}}
            for g in gates]
    return {"runs": rows, "need_slot_hours": need,
            "capacity_slot_hours": n1["capacity_slot_hours"], "multiple": n1["multiple"],
            "incomplete": n1["incomplete"], "hours_left": mp.hours_left(now), "slots": mp.SLOTS[mp.N100],
            "utilisation": mp.UTILISATION, "window_end_utc": mp.WINDOW_END.isoformat(),
            "outside_read": bool(transfer["batches"]), "outside_plans": outside, "outside_slot_hours": extra,
            "multiple_with_outside": None if need is None or not transfer["batches"] else
            mp.machine_multiple(need + extra, n1["capacity_slot_hours"]),
            "samples_agree": len(samples) <= 1, "problems": odd, "stop_and_ask": stop}, {i for s in samples for i in s}


# ------------------------------------------------------------------------------------------------------- checks
def problems(run: dict, totals: dict, transfer: dict, role: str) -> list[str]:
    """What in the records needs the researcher's eye (the frozen rule's stop-and-ask items are apart)."""
    out, ss = [], run["sessions"]
    for i, s in enumerate(ss, 1):
        if s["git_dirty_tracked"] is not False or s["git_untracked_code"] is not False:
            out.append(f"session {i} ran on a tree that was not clean, or did not record its state")
        if role == "confirmatory" and s["prereg_sha256"] != mp.PREREG_VERSION:
            out.append(f"session {i} does not record the frozen PREREG version ({mp.PREREG_VERSION[:12]}…)")
        if s["machine_profile"] != mp.N100:
            out.append(f"session {i} ran on machine {s['machine_profile']!r}, not the N100 (the split, §7.4)")
        if s["exit_reason"] == "error":
            out.append(f"session {i} ended on an error")
        if s["finished_utc"] is None and (i < len(ss) or run["status"]["state"] != "running"):
            out.append(f"session {i} has no finish time (killed without cleanup?)")
    for k in ("code_sha256", "settings_sha256", "approved_image", "redteam_run_id"):
        vals = {s[k] for s in ss}
        if len(vals) > 1:
            out.append(f"the sessions differ in {k}: {len(vals)} values")
    if any(v == UNRECOGNISED for s in ss for v in s.values()):
        out.append("a session field does not have its expected form, so it is written as 'unrecognised'")
    if run["machine"] != mp.N100:
        out.append(f"the run's params name machine {run['machine']!r}, not the N100")
    if totals["units_other_status"]:
        out.append(f"{totals['units_other_status']} unit record(s) are neither ok nor failed")
    for x in transfer["batches"]:
        if not x["check_clean"]:
            out.append(f"batch {x['batch']}'s transfer check is not clean, or not in the form 'missing 0, mismatched "
                       f"0, extra 0': {x['check']}")
        if x["manifest_matches_entries"] is None:
            out.append(f"batch {x['batch']} has no manifest")
        elif not x["manifest_matches_entries"]:
            out.append(f"batch {x['batch']}'s manifest rows differ from its receipt's entries")
    return out


def notes(run: dict, transfer: dict, missing: list[str]) -> list[str]:
    out = []
    if run["torn_last_line"]:
        out.append("units.jsonl's last line was torn (a write in progress) and is not counted")
    if run["status"]["state"] == "running":
        out.append("status.json says running: a session may be live, or was killed without cleanup")
    if transfer["folders_without_receipt"]:
        out.append("transfer folders without a receipt yet (not counted): "
                   + ", ".join(transfer["folders_without_receipt"]))
    out += [f"{r} has no folder under the raw root, so its work is in neither the projection nor the separate line"
            for r in missing]
    return out


# ------------------------------------------------------------------------------------------------------- rendering
def fmt(x, d: int = 3) -> str:
    return mp.fmt(x, d)


def short(x, n: int = 12) -> str:
    return "—" if x is None else (x[:n] if x != UNRECOGNISED else x)


def yes(x) -> str:
    return "—" if x is None else ("yes" if x else "no")


def render(r: dict) -> str:
    t, run = r["totals"], r["run"]
    p = r["projection"]
    L = [f"# Replay gate run: {r['run_id']} ({GATE_LABEL[r['gate']]})", "",
         f"Generated by `{SCRIPT}`; do not edit by hand. The operational record of "
         + ("a confirmatory replay gate run on the N100 (PREREG §7.4)" if r["role"] == "confirmatory" else
            "a **pilot** replay gate run on the N100: not confirmatory, and not in the projection")
         + ". **Operational fields only:** no loss, score, acceptance or gate decision is read, and no count of units "
         "per batch, per stratum or per session is written.", "",
         f"Read at {r['generated_utc']}. Raw log (gitignored): `{r['raw_log']}`. Source root: "
         f"`{run['source_root'] or '—'}`.", "", "## In short", ""]
    L.append(f"- **Sessions:** {t['sessions']} ({t['sessions_finished']} with a finish time), "
             f"{fmt(t['wall_hours'], 2)} wall hours in all. Exit reasons: "
             + (", ".join(f"{k} {v}" for k, v in t["exit_reasons"].items()) or "none") + ".")
    L.append(f"- **Units finished:** {t['units_finished']:,}, of which {t['units_failed']:,} failed "
             f"(share {fmt(t['failed_share'])}). **Slot-hours:** {fmt(t['slot_hours'], 2)}, "
             f"{fmt(t['slot_seconds_per_unit'], 1)} slot-seconds per unit.")
    if p is not None:
        verdict = ("incomplete, so stop and ask" if p["multiple"] is None else
                   "above 1, so stop and ask" if p["multiple"] > mp.EXCEEDED_ABOVE else "at most 1")
        L.append(f"- **The N100's projection** (both confirmatory runs' queued units, the frozen definition): "
                 f"multiple **{fmt(p['multiple'])}**, {verdict}.")
    else:
        L.append("- No projection: a pilot run is not M2 work.")
    tr = r["transfer"]
    L.append(f"- **Transfer:** {len(tr['batches'])} of {len(BATCHES)} batches have a receipt; "
             f"{len(tr['placed'])} loops placed on the N100, {len(tr['held_now'])} held back.")
    L += ["", "## Stop and ask", ""]
    L += [f"- {x}" for x in r["stop_and_ask"]] or ["- None."]
    L += ["", "## Problems in the records", ""]
    L += [f"- {x}" for x in r["problems"]] or ["- None."]
    if r["notes"]:
        L += ["", "Notes:", ""] + [f"- {x}" for x in r["notes"]]
    L += ["", "## Sessions", "",
          "| # | started (UTC) | finished (UTC) | wall h | exit | workers | streams released | git | tree clean | PREREG "
          "| machine | loop sample: sampled / done / not done / not started |",
          "|---:|---|---|---:|---|---:|---:|---|---|---|---|---|"]
    for i, s in enumerate(run["sessions"], 1):
        ls = s["loop_sample"] or {}
        clean = (None if s["git_dirty_tracked"] is None or s["git_untracked_code"] is None
                 else not (s["git_dirty_tracked"] or s["git_untracked_code"]))
        L.append(f"| {i} | {s['started_utc'] or '—'} | {s['finished_utc'] or '—'} | {fmt(session_hours(s), 2)} | "
                 f"{s['exit_reason'] or '—'} | {s['workers'] if s['workers'] is not None else '—'} | "
                 f"{s['streams_released'] if s['streams_released'] is not None else '—'} | {short(s['git_commit'])} | "
                 f"{yes(clean)} | {short(s['prereg_sha256'])} | {s['machine_profile'] or '—'} | "
                 + " / ".join("—" if ls.get(k) is None else str(ls[k])
                              for k in ("sampled", "done", "not_done", "not_started")) + " |")
    if not run["sessions"]:
        L.append("| none | | | | | | | | | | | |")
    for k, label in (("code_sha256", "gate code"), ("settings_sha256", "settings"), ("approved_image", "approved image"),
                     ("redteam_run_id", "red-team run")):
        vals = sorted({str(s[k]) for s in run["sessions"]})
        L.append(f"- {label}: " + (", ".join(f"`{v}`" for v in vals) or "—"))
    L.append(f"- status.json: {run['status']['state'] or '—'}, updated {run['status']['updated_utc'] or '—'}.")
    L += ["", "## Units (run totals)", "",
          "| finished | ok | failed | failed share | slot-hours | slot-s per unit | fit h | predict h | CV h |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
          f"| {t['units_finished']:,} | {t['units_ok']:,} | {t['units_failed']:,} | {fmt(t['failed_share'])} | "
          f"{fmt(t['slot_hours'], 2)} | {fmt(t['slot_seconds_per_unit'], 1)} | {fmt(t['op_hours']['fit'], 2)} | "
          f"{fmt(t['op_hours']['predict'], 2)} | {fmt(t['op_hours']['cv'], 2)} |", "",
          "| failed: stage/kind | units |", "|---|---:|"]
    L += [f"| {k} | {v:,} |" for k, v in t["failure_kinds"].items()] or ["| none | 0 |"]
    L += ["", "| source machine | replay machine | units | failed | failed share |", "|---|---|---:|---:|---:|"]
    L += [f"| {x['source_machine']} | {x['replay_machine']} | {x['units']:,} | {x['failed']:,} | "
          f"{fmt(x['failed_share'])} |" for x in t["by_machines"]] or ["| none | | 0 | 0 | — |"]
    L += ["", "## Transfer (`results/raw/transfer/m2-f1-grid-<batch>/`)", "",
          "| batch | receipt (UTC) | ref | check | clean | tar sha256 | manifest sha256 | released (UTC) |",
          "|---|---|---|---|---|---|---|---|"]
    for x in tr["batches"]:
        L.append(f"| {x['batch']} | {x['utc']} | {x['ref']} | {x['check']} | {yes(x['check_clean'])} | "
                 f"`{x['tar_sha256'][:12]}…` | `{x['manifest_sha256'][:12]}…` | "
                 f"{x['released']['utc'] if x['released'] else '—'} |")
    if not tr["batches"]:
        L.append("| none | | | | | | | |")
    rows = [("placed", "placed on the N100"), ("held_now", "held back"), ("released", "released (placed later)")]
    if tr["not_yet_copied"] is not None:
        rows.append(("not_yet_copied", "sampled, not yet copied"))
    ns = sorted({k for d, _ in rows for k in tr[f"{d}_by_n"]}, key=int)
    L += ["", "| loops | " + " | ".join(f"n = {int(n):,}" for n in ns) + " | all |",
          "|---|" + "---:|" * (len(ns) + 1)]
    for d, label in rows:
        L.append(f"| {label} | " + " | ".join(str(tr[f'{d}_by_n'].get(n, 0)) for n in ns) + f" | {len(tr[d])} |")
    L.append(f"- Over the batches: {tr['entries']:,} entries, {tr['bytes']:,} bytes, {tr['manifest_rows']:,} manifest "
             "rows.")
    if p is not None:
        L += ["", "## The N100's projection (the frozen descoping script's definition)", "",
              "| gate run | gate | queued units holding a slot | finished | failed | slot-s per unit | rate from | "
              "slot-hours | sampled loops planned / placed now | plan stale |",
              "|---|---|---:|---:|---:|---:|---|---:|---|---|"]
        for g in p["runs"]:
            L.append(f"| {g['run_id']} | {g['gate']} | {g['queued_holding_a_slot']:,} | {g['finished']:,} | "
                     f"{g['failed']:,} | {fmt(g['slot_seconds_per_unit'], 1)} | {g['rate_from'] or '—'} | "
                     f"{fmt(g['slot_hours'], 2)} | {g['covered_loops'] if g['covered_loops'] is not None else '—'} / "
                     f"{g['sampled_loops_done_now'] if g['sampled_loops_done_now'] is not None else '—'} | "
                     f"{yes(g['stale'])} |")
        L += ["", f"- **Needed:** {fmt(p['need_slot_hours'], 1)} slot-hours of queued units, against "
              f"{fmt(p['capacity_slot_hours'], 1)} usable ({p['slots']} slots over {fmt(p['hours_left'], 1)} h to "
              f"{p['window_end_utc'][:16].replace('T', ' ')} UTC, at utilisation {p['utilisation']}). "
              f"**Multiple: {fmt(p['multiple'])}.** Above 1, or incomplete, stop and ask (no item in PREREG §9.7's drop "
              "order is N100 work)."]
        if p["incomplete"]:
            L.append("- Incomplete: " + "; ".join(p["incomplete"]) + ".")
        per = "; ".join(f"{x['run_id']}: {x['held_back']} held back and {x['not_yet_copied']} not yet copied, at "
                        f"{x['slot_hours_per_loop']:.3f} slot-hours per loop ({GATE_LABEL[x['gate']]})"
                        for x in p["outside_plans"])
        if p["outside_read"]:
            L += [f"- **Separate line, decides nothing: sampled loops that no plan holds yet,** held back (the n = "
                  f"20,000 loops, held until the ranked strata finish) or not yet copied (still on the 285H), at the "
                  f"committed per-loop rates. {per}. They need {fmt(p['outside_slot_hours'], 1)} slot-hours; with them "
                  f"the N100's multiple would be {fmt(p['multiple_with_outside'])}."]
        else:
            L.append("- **Separate line, decides nothing:** not computed, because no transfer receipt was read, so "
                     "which sampled loops are held back or not yet copied cannot be told.")
        if not p["samples_agree"]:
            L.append("- The two runs' loop samples differ (they should be the one shared sample).")
    L += ["", "## How it is made", "",
          "- Each record is cut to fixed operational fields as it is parsed (the script's `SESSION_FIELDS`, "
          "`UNIT_FIELDS`, `STATUS_FIELDS`, `RECEIPT_KEYS`, `RELEASED_KEYS`); a receipt with a missing or unknown key "
          "is refused. A unit counts once (its first record). Slot-seconds are the units' `cpu_seconds` (container "
          "seconds), wall time each session's finish less its start.",
          "- The projection is `analysis/m2_progress.py`'s, imported: its `read_gate_runs`, `gate_work` and `project` "
          "(the N100 part). Queued units are the latest session's planned units less the finished units (read through "
          "m2_progress's reader, for this only), costed at the run's mean slot-seconds per finished unit. A plan made "
          "when fewer sampled loops were placed on the N100 than are placed now is stale, and the projection is then "
          "incomplete until a session of that run plans them.",
          "- The separate line's rates: compute_g1's N100 seconds per replayed edit "
          "(`results/compute-g1/g1-compute-20261014/summary.md` section 11: fresh-seed 224.0, training CV 250.6) "
          "times m2-scope's replayed edits per sampled loop (`results/m2-scope/m2-scope-20261015/summary.md` section "
          "1a, the 50% loops rows: 6,158 replay units over the 180 sampled loops, where a replay unit is one replayed "
          "edit, a set of k = 3 fresh-seed replays or one CV container, not one of the runner's units).",
          "", "## What this does not show", "",
          "- Nothing about any result: no loss, score, label, acceptance or gate decision is read.",
          "- Not a forecast beyond the window's capacity arithmetic: pauses, stops and the N100's other work lower the "
          "realised share below the plan's utilisation.",
          "- *Disclosed:* the runs' unit totals follow the accepted edits faintly (a parent's units are shared, and an "
          "edit's units exist only if it was accepted), as PREREG §9.7 counts them as compute; so no count of units per "
          "batch, stratum or session is written. Successive committed readings differ by what ran between them.", ""]
    return LF.join(L)


INCOMPLETE_PREFIX = "the N100's projection is incomplete"
SAMPLES_DIFFER = "the two runs' loop samples differ (they should be the one shared sample)"


def finish_date(p: dict | None, now: datetime) -> str | None:
    """The projected finish date (UTC, to the day): the reading's time plus the needed slot-hours over the N100's slots
    at the utilisation, the multiple's own figures. None when there is no projection or it is incomplete."""
    if p is None or p["need_slot_hours"] is None or p["incomplete"]:
        return None
    return (now + timedelta(hours=p["need_slot_hours"] / (p["slots"] * p["utilisation"]))).date().isoformat()


def interim(r: dict) -> dict:
    """The interim reading of a confirmatory record (module docstring, *Interim and full readings*): the multiple at two
    decimals, the projected finish date, the stop-and-ask items (an incomplete projection without its details, which
    can name a queued-unit count), the problems and notes, and the inputs' sha256. Nothing else of the record."""
    p = r["projection"]
    m = None if p is None else p["multiple"]
    samples = [] if p is None or p["samples_agree"] else [SAMPLES_DIFFER]
    return {"run_id": r["run_id"], "gate": r["gate"], "role": r["role"], "reading": "interim",
            "generated_utc": r["generated_utc"], "raw_log": r["raw_log"],
            # the verdict from the unrounded multiple, as the stop-and-ask item is: 1.004 rounds to 1.00 but is above 1
            "projection": {"multiple": None if m is None else round(m, 2),
                           "above_1": None if m is None else m > mp.EXCEEDED_ABOVE,
                           "finish_date": r["finish_date"], "incomplete": bool(p and p["incomplete"]),
                           "window_end_utc": p["window_end_utc"] if p else None},
            "stop_and_ask": [f"{INCOMPLETE_PREFIX} (the details are in the next full reading): stop and ask"
                             if x.startswith(INCOMPLETE_PREFIX) else x for x in r["stop_and_ask"]],
            "problems": r["problems"] + samples, "notes": r["notes"], "inputs_sha256": r["inputs_sha256"]}


def render_interim(r: dict) -> str:
    p = r["projection"]
    m = p["multiple"]
    verdict = ("incomplete, so stop and ask" if m is None else
               "above 1, so stop and ask" if p["above_1"] else "at most 1")
    L = [f"# Replay gate run: {r['run_id']} ({GATE_LABEL[r['gate']]}), interim reading", "",
         f"Generated by `{SCRIPT}`; do not edit by hand. An **interim** reading of a confirmatory replay gate run on the "
         "N100 (PREREG §7.4): only the N100's projection multiple, at two decimals, and the projected finish date. No "
         "queued units, slot-hours or unit totals, since differences between committed readings would give back "
         "per-batch unit counts (the researcher's answer of 2026-10-23 to PR #135's question 1). Fuller run totals are "
         "committed only at G2 and at the final reading after the last replay session (`--full`; decisions "
         "2026-10-23, R3 and R7).", "",
         f"Read at {r['generated_utc']}. Raw log (gitignored): `{r['raw_log']}`.", "", "## In short", "",
         f"- **The N100's projection** (both confirmatory runs, the frozen definition, to "
         f"{(p['window_end_utc'] or '—')[:16].replace('T', ' ')} UTC): multiple **{fmt(m, 2)}**, {verdict}.",
         f"- **Projected finish** of the queued work (UTC, to the day): {p['finish_date'] or '—'}.", "",
         "## Stop and ask", ""]
    L += [f"- {x}" for x in r["stop_and_ask"]] or ["- None."]
    L += ["", "## Problems in the records", ""]
    L += [f"- {x}" for x in r["problems"]] or ["- None."]
    if r["notes"]:
        L += ["", "Notes:", ""] + [f"- {x}" for x in r["notes"]]
    L += ["", "## What this does not show", "",
          "- Nothing about any result: no loss, score, label, acceptance or gate decision is read.",
          "- Not a forecast beyond the window's capacity arithmetic: pauses, stops and the N100's other work lower the "
          "realised share below the plan's utilisation.",
          "- *Disclosed:* the multiple at two decimals still moves when a batch is planned, so successive interim "
          "readings differ by about that batch's share of the work.", ""]
    return LF.join(L)


# ------------------------------------------------------------------------------------------------------ the reading
def git_info() -> dict:
    return mp.git_info()


def reading(raw_root: Path, role: str, now: datetime) -> list[dict]:
    """The record of each run of ``role`` that has a folder under the raw root."""
    ids = RUNS[role]
    present = {g: rid for g, rid in ids.items() if (Path(raw_root) / "gates" / rid / "meta.json").is_file()}
    if not present:
        raise Refused(f"no {role} replay run under {Path(raw_root) / 'gates'} ({', '.join(ids.values())})")
    missing = [rid for g, rid in ids.items() if g not in present]
    runs = {g: read_run(raw_root, rid, g) for g, rid in present.items()}
    timing = [r["run_id"] for r in runs.values() if r["timing_sample"]]
    if role == "confirmatory" and timing:  # m2_progress leaves timing samples out of M2's runs
        raise Refused(f"{', '.join(timing)}: a timing-sample run, not the confirmatory run")
    transfer = read_transfer(raw_root)
    proj, sample = None, set()
    if role == "confirmatory":
        proj, sample = projection(raw_root, list(present.values()), transfer, now)
    known = proj is not None and bool(transfer["batches"])  # with no receipt, what is not yet copied is unknown
    later = sorted(sample - set(transfer["placed"]) - set(transfer["held_now"]))
    tr = {**{k: v for k, v in transfer.items() if k != "files"},
          **{f"{d}_by_n": by_n(transfer[d]) for d in ("placed", "held_now", "released")},
          "not_yet_copied": later if known else None, "not_yet_copied_by_n": by_n(later) if known else None}
    inputs = {rel_raw(f, raw_root): sha256_file(f) for r in runs.values() for f in r["files"]}
    inputs.update({rel_raw(f, raw_root): sha256_file(f) for f in transfer["files"]})
    out = []
    for g, run in runs.items():
        totals = run_totals(run)
        out.append({"run_id": run["run_id"], "gate": g, "role": role, "generated_utc": now.isoformat(),
                    "raw_log": strip_home(str(run["dir"])), "run": {k: v for k, v in run.items()
                                                                            if k not in ("units", "files", "dir")},
                    "totals": totals, "transfer": tr, "projection": proj, "finish_date": finish_date(proj, now),
                    "stop_and_ask": list(proj["stop_and_ask"]) if proj else [],
                    "problems": problems(run, totals, transfer, role) + (proj["problems"] if proj else []),
                    "notes": notes(run, transfer, missing),
                    "inputs_sha256": dict(sorted(inputs.items()))})
    return out


def write(recs: list[dict], out_root: Path, command: str, full: bool = True) -> list[Path]:
    """``<out_root>/<run_id>/meta.json`` and ``summary.md`` for each record, replacing the last reading's. A
    confirmatory record is written as its interim reading (``interim``) unless ``full``."""
    git = git_info()
    scripts = {f: mp.sha256_file(REPO_ROOT / f) for f in (SCRIPT, mp.SCRIPT, "analysis/compute_g1.py")}
    out = []
    for r in recs:
        brief = not full and r["role"] == "confirmatory"
        r, show = (interim(r), render_interim) if brief else ({**r, "reading": "full"}, render)
        d = Path(out_root) / r["run_id"]
        d.mkdir(parents=True, exist_ok=True)
        meta = {"experiment": EXPERIMENT, "what": "the operational record of an N100 replay gate run (PREREG §7.4; "
                "approval page item R7, 2026-10-23): operational fields only, "
                + ("an interim reading: the multiple at two decimals and the projected finish date only" if brief
                   else "run totals only"),
                "command": command, "script": SCRIPT,
                **{k: git.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")},
                "scripts_sha256": scripts, "prereg_frozen_version": mp.PREREG_VERSION,
                "rates": {"slot_hours_per_loop": RATE_PER_LOOP, "g1_slot_hours": G1_SLOT_HOURS, "g1_edits": G1_EDITS,
                          "scope_units": SCOPE_UNITS, "scope_loops": SCOPE_LOOPS,
                          "sources": ["results/compute-g1/g1-compute-20261014", "results/m2-scope/m2-scope-20261015"]},
                "versions": {"python": sys.version.split()[0]}, "paid_calls": 0, "cost_usd": 0.0,
                "outputs": ["meta.json", "summary.md"], "exit_reason": "written", **r}
        (d / "meta.json").write_text(mp.dumps(meta) + LF, encoding="utf-8", newline=LF)
        (d / "summary.md").write_text(show(r), encoding="utf-8", newline=LF)
        out.append(d)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="the pilot runs (not confirmatory; no projection)")
    ap.add_argument("--full", action="store_true",
                    help="the run totals as well: only at G2 and the final reading after the last replay session")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--now", help=argparse.SUPPRESS)  # tests only: refused under the default raw or output root
    a = ap.parse_args(argv)
    defaults = Path(a.raw_root).resolve() == DEFAULT_RAW.resolve() or Path(a.out_root).resolve() == DEFAULT_OUT.resolve()
    if a.now is not None and defaults:
        raise Refused("--now is for tests only and is refused under the default raw root or output root")
    if a.now is None and Path(a.out_root).resolve() != DEFAULT_OUT.resolve():
        raise Refused(f"the record is written to {mp.rel(DEFAULT_OUT)} only (another --out-root is for tests, with --now)")
    now = datetime.fromisoformat(a.now) if a.now else datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise Refused("--now needs a UTC offset")
    recs = reading(Path(a.raw_root), "pilot" if a.pilot else "confirmatory", now)
    args = argv if argv is not None else sys.argv[1:]
    command = " ".join(["uv run python -m analysis.replay_ops",
                        *(strip_home(x) if x.startswith(("/", "\\")) or HOME_RE.match(x) else x for x in args)])
    paths = write(recs, Path(a.out_root), command, full=a.full)
    full = a.full or a.pilot
    shown = recs if full else [interim(r) for r in recs]
    p = shown[0]["projection"]
    print(json.dumps(mp.finite({"out": [str(x) for x in paths], "reading": "full" if full else "interim",
                                "n100_multiple": p["multiple"] if p else None,
                                "finish_date": recs[0]["finish_date"] if full else p["finish_date"],
                                "stop_and_ask": shown[0]["stop_and_ask"],
                                "problems": {r["run_id"]: len(r["problems"]) for r in shown}})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
