"""Record schema, array files and durable I/O for the loop harness (design §2.1, §5.7, §5.8, §8.2, §8.3).

- ``append_jsonl`` writes one JSON line through an unbuffered handle kept open per path, then fsyncs, under one
  ``threading.Lock`` per path from a process-wide registry. It never truncates: a file whose last byte is not a
  newline (a torn line from a crash or another writer) is refused. After a failed append the handle is dropped, so
  nothing half-written is ever flushed later.
- ``open_jsonl`` is the owning process's open of a log (under its run lock): it cuts a torn tail (the bytes after
  the last newline, left by a crash mid-append) once, then keeps the handle. Only the owner calls it; any other
  appender is refused on a torn tail until the owner has opened the log.
- ``read_jsonl`` returns the committed records. A line is committed only if it ends in a newline, so a torn tail is
  skipped; any newline-terminated line that is not a JSON object is damage and raises ``RecordsDamaged``.
- ``write_atomic`` writes a unique temporary file in a folder the caller names (never a mounted folder), fsyncs
  it, then ``os.replace``s it, retrying on PermissionError (Windows readers and scanners hold files briefly).
- ``take_lock`` / ``release_lock``: O_EXCL lock files holding pid and process creation time. Liveness fails closed:
  a holder is dead only if there is no such process or its creation time differs; an unreadable lock is held. A dead
  holder's lock is replaced under a second O_EXCL file, so one of several racing takers wins. Removing a lock file
  that readers hold open is retried for up to ``UNLINK_BUDGET_S``; it never raises for a sharing violation.
- ``process_alive`` / ``process_created`` use ctypes (``OpenProcess``, ``GetProcessTimes``), never a subprocess.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Callable

import numpy as np


class RecordsDamaged(ValueError):
    """A committed (newline-terminated) line of a JSONL file does not parse: stop and investigate."""


class LockError(RuntimeError):
    """A lock cannot be taken safely (for example, this process's creation time is unreadable)."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (Path, os.PathLike)):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def dumps(obj, **kw) -> str:
    return json.dumps(obj, default=_json_default, **kw)


# process liveness (fail closed) ---------------------------------------------------------------------------------
_DEAD, _ALIVE, _UNKNOWN = "dead", "alive", "unknown"

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _k32.GetProcessTimes.restype = wintypes.BOOL
    _k32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _k32.GetExitCodeProcess.restype = wintypes.BOOL
    _k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _QUERY_LIMITED, _INVALID_PARAMETER, _STILL_ACTIVE = 0x1000, 87, 259

    def _probe(pid: int) -> tuple[str, int | None]:
        h = _k32.OpenProcess(_QUERY_LIMITED, False, pid)
        if not h:  # 87: no such process; anything else (5, access denied) says nothing about liveness
            return (_DEAD if ctypes.get_last_error() == _INVALID_PARAMETER else _UNKNOWN), None
        try:
            ft = [wintypes.FILETIME() for _ in range(4)]
            code = wintypes.DWORD()
            if not _k32.GetProcessTimes(h, *(ctypes.byref(x) for x in ft)):
                return _UNKNOWN, None
            if not _k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return _UNKNOWN, None
            if code.value != _STILL_ACTIVE:  # exited; the object lives on while someone holds a handle
                return _DEAD, None
            return _ALIVE, (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime
        finally:
            _k32.CloseHandle(h)
else:
    def _probe(pid: int) -> tuple[str, int | None]:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return _DEAD, None
        except OSError:
            return _UNKNOWN, None
        try:  # /proc/<pid>/stat: state is field 3, start time field 22, both after the ")" ending the name
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            return (_DEAD, None) if fields[0] == "Z" else (_ALIVE, int(fields[19]))
        except (OSError, IndexError, ValueError):
            return _ALIVE, None


def process_created(pid: int) -> int | None:
    """The creation time of a running process (an opaque integer), or None if it cannot be read."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    state, created = _probe(pid)
    return created if state == _ALIVE else None


def process_alive(pid: int, created: int | None = None) -> bool:
    """False only if there is no such process, it has exited, or its creation time differs from ``created``.

    Any failure to tell counts as alive (fail closed), as does a ``created`` that cannot be compared (None, or a
    value written by another tool)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return True
    try:
        state, now = _probe(pid)
    except Exception:
        return True
    if state == _DEAD:
        return False
    if state == _UNKNOWN or now is None or not isinstance(created, int) or isinstance(created, bool):
        return True
    return now == created


_CREATED: dict[int, int | None] = {}


def self_identity() -> dict:
    """This process's pid and creation time (read once per pid, so a forked child gets its own)."""
    pid = os.getpid()
    if pid not in _CREATED:
        _CREATED[pid] = process_created(pid)
    if _CREATED[pid] is None:
        raise LockError("cannot read this process's creation time; refusing (locks and leases rely on it)")
    return {"pid": pid, "created": _CREATED[pid]}


SELF_CREATED = process_created(os.getpid())  # the importing process's creation time (None if unreadable)


# atomic writes ------------------------------------------------------------------------------------------------
# Folder names that are container mount sources (§5.2 stage folders, §5.8 artifact and work folders): a temporary
# left there by a hard kill would make the pre-launch content check refuse the folder, or be seen by a container.
_MOUNT_DIR = re.compile(r"^(full|model|work|data|out|[AB]-m\d+)$")


def write_atomic(path: Path, data: bytes | str | Callable[[BinaryIO], None], tmp_dir: Path,
                 retries: int = 5) -> None:
    """Write ``data`` (bytes, UTF-8 text, or a function that writes to a binary file) to ``path`` atomically.

    The temporary file has a unique name in ``tmp_dir``, which every caller names: it must be on the target's
    volume and never a mounted folder (a folder named like a mount source is refused)."""
    path, tmp_dir = Path(path), Path(tmp_dir)
    if _MOUNT_DIR.match(tmp_dir.name):
        raise ValueError(f"{tmp_dir} looks like a mount folder; temporaries never go there")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f".{path.name}.{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "wb") as f:
            if callable(data):
                data(f)
            else:
                f.write(data.encode("utf-8") if isinstance(data, str) else data)
            f.flush()
            os.fsync(f.fileno())
        for i in range(retries + 1):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if i == retries:
                    raise
                time.sleep(0.2 * 2 ** i)
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def write_json(path: Path, obj, tmp_dir: Path) -> None:
    write_atomic(path, dumps(obj, indent=1), tmp_dir)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# JSONL logs ---------------------------------------------------------------------------------------------------
@dataclass
class _Log:
    lock: threading.Lock
    f: BinaryIO | None = None


_LOGS: dict[str, _Log] = {}
_LOGS_LOCK = threading.Lock()


def _log(path: Path) -> _Log:
    k = os.path.normcase(os.path.abspath(path))
    with _LOGS_LOCK:
        return _LOGS.setdefault(k, _Log(threading.Lock()))


def _last_newline_end(f: BinaryIO, size: int, block: int = 1 << 16) -> int:
    """Offset just past the last newline in an open file of ``size`` bytes (0 if there is none)."""
    pos = size
    while pos > 0:
        start = max(0, pos - block)
        f.seek(start)
        i = f.read(pos - start).rfind(b"\n")
        if i >= 0:
            return start + i + 1
        pos = start
    return 0


def _open_locked(entry: _Log, path: Path, repair: bool) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    cut = 0
    if repair and path.exists():
        with open(path, "r+b") as f:
            size = f.seek(0, os.SEEK_END)
            keep = _last_newline_end(f, size)
            if keep < size:
                f.truncate(keep)
                f.flush()
                os.fsync(f.fileno())
                cut = size - keep
    entry.f = open(path, "a+b", buffering=0)  # unbuffered: a failed write leaves nothing to flush later
    return cut


def open_jsonl(path: Path) -> int:
    """The owner's open of a log (it holds the run lock): cut a torn tail, then keep the handle for appends.
    Returns the number of bytes cut (0 if the file was already open here, or intact)."""
    path = Path(path)
    entry = _log(path)
    with entry.lock:
        return 0 if entry.f is not None else _open_locked(entry, path, repair=True)


def append_jsonl(path: Path, rec: dict) -> None:
    """Append one record durably. Thread-safe within the process; one process writes a given log.

    Never truncates: on a torn tail it raises RecordsDamaged until the owner's ``open_jsonl`` has cut it. After any
    failure the handle is closed, so the next append (or the owner's ``open_jsonl``) starts from the file on disk."""
    path = Path(path)
    line = (dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")
    if line.count(b"\n") != 1:
        raise ValueError("a record must serialise to one line")
    entry = _log(path)
    with entry.lock:
        if entry.f is None:
            _open_locked(entry, path, repair=False)
        f = entry.f
        try:
            size = f.seek(0, os.SEEK_END)
            if size:
                f.seek(size - 1)
                if f.read(1) != b"\n":
                    raise RecordsDamaged(f"{path} does not end in a newline (a torn line); the owner's open_jsonl "
                                         f"repairs it")
            view = memoryview(line)
            while view:
                view = view[f.write(view):]
            os.fsync(f.fileno())
        except BaseException:
            entry.f = None
            try:
                f.close()
            except OSError:
                pass
            raise


def close_jsonl(path: Path | None = None) -> None:
    """Close one log's handle (or all of them); a later append reopens it (without repairing a torn tail)."""
    with _LOGS_LOCK:
        keys = [os.path.normcase(os.path.abspath(path))] if path is not None else list(_LOGS)
        entries = [_LOGS[k] for k in keys if k in _LOGS]
    for e in entries:
        with e.lock:
            if e.f is not None:
                e.f.close()
                e.f = None


atexit.register(close_jsonl)


def read_jsonl(path: Path) -> list[dict]:
    """Committed records in order. A torn last line is skipped; a damaged committed line raises RecordsDamaged."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    out = []
    for i, line in enumerate(data[:data.rfind(b"\n") + 1].split(b"\n")[:-1]):
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise RecordsDamaged(f"{path}: line {i + 1} is damaged ({type(e).__name__})") from None
        if not isinstance(rec, dict):
            raise RecordsDamaged(f"{path}: line {i + 1} is not a JSON object")
        out.append(rec)
    return out


# locks --------------------------------------------------------------------------------------------------------
_MISSING = object()


def _read_lock(path: Path):
    """The holder record, None if unreadable or damaged, or _MISSING if the file is gone."""
    try:
        rec = json.loads(Path(path).read_bytes().decode("utf-8"))
    except FileNotFoundError:
        return _MISSING
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return rec if isinstance(rec, dict) and isinstance(rec.get("pid"), int) else None


def holder_alive(rec: dict) -> bool:
    return process_alive(rec["pid"], rec.get("created"))


def lock_holder(path: Path) -> dict | None:
    rec = _read_lock(path)
    return rec if isinstance(rec, dict) else None


UNLINK_BUDGET_S = 30.0  # how long a removal waits out readers that hold the file open (Windows sharing violations)


def unlink_retry(path: Path, budget_s: float | None = None) -> bool:
    """Remove a small file other threads or processes may be reading (Windows refuses that while they read).

    PermissionError is retried with capped backoff for ``budget_s`` (default ``UNLINK_BUDGET_S``). True if removed;
    False if it was already gone or is still held after the budget (the file is then still there). Never raises for
    a sharing violation, so it is safe in a ``finally``."""
    deadline = time.monotonic() + (UNLINK_BUDGET_S if budget_s is None else budget_s)
    wait = 0.005
    while True:
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return False
        except PermissionError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(wait)
            wait = min(2 * wait, 0.5)


def _create(path: Path, rec: dict) -> bool:
    """Create ``path`` holding ``rec`` if it does not exist (O_EXCL); False if it exists."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    except FileExistsError:
        return False
    with os.fdopen(fd, "wb") as f:
        f.write(dumps(rec).encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    return True


def take_lock(path: Path, **info) -> bool:
    """Create ``path`` as this process's lock, or take it over from a dead holder.

    False if a live process (this one included) holds it, or if the lock cannot be read (fail closed: it may be
    mid-write, or damaged, which needs a person). A takeover runs under a second O_EXCL file, ``<lock>.takeover``,
    so one of several racing takers wins; it replaces the dead holder's record atomically."""
    path = Path(path)
    me = {**self_identity(), **info, "taken_utc": utc_now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = path.with_name(path.name + ".takeover")
    for _ in range(5):
        if _create(path, me):
            return True
        holder = _read_lock(path)
        if holder is _MISSING:
            continue
        if holder is None or holder_alive(holder):
            return False
        if not _create(guard, me):
            g = _read_lock(guard)
            if g is None or (g is not _MISSING and holder_alive(g)):
                return False  # another taker is at work (or its guard is unreadable)
            if g is not _MISSING:
                unlink_retry(guard)  # a taker died mid-takeover
            continue
        try:
            if _read_lock(path) == holder:
                write_atomic(path, dumps(me).encode("utf-8"), path.parent)  # lock folders are never mounted
                return True
        finally:
            unlink_retry(guard)
    return False


def release_lock(path: Path) -> bool:
    """Remove ``path`` if this process holds it; True if removed. False if it is not ours, or if readers held it
    open past ``UNLINK_BUDGET_S`` (it then stays held; the caller logs it). Never raises for a sharing violation."""
    rec = _read_lock(path)
    me = self_identity()
    if not isinstance(rec, dict) or rec.get("pid") != me["pid"] or rec.get("created") != me["created"]:
        return False
    return unlink_retry(path)


def wait_lock(path: Path, timeout_s: float = 1800.0, poll_s: float = 0.2, **info) -> None:
    """Block until ``take_lock`` succeeds; raise TimeoutError after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not take_lock(path, **info):
        if time.monotonic() > deadline:
            raise TimeoutError(f"{path} is held by {lock_holder(path)}")
        time.sleep(poll_s)


# the per-proposal record (§5.7) -------------------------------------------------------------------------------
FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "identity": ("run_id", "loop_id", "namespace", "instance_id", "card_hash", "draw", "n_val", "arm", "disclosure",
                 "K", "proposer_label", "proposer_kind", "eval_mode", "a", "t", "k", "parent_attempt",
                 "incumbent_after", "created_utc", "committed_utc"),
    "code": ("proposal_sha256", "executed_sha256", "code_bytes", "code_path", "diff_path", "diff_added",
             "diff_removed", "summary", "summary_source", "static_flags", "fit_seed", "seed_policy"),
    "llm": ("call_ids", "tries", "provider", "upstream_provider", "model_requested", "model_returned",
            "tier_requested", "service_tier", "reasoning_effort", "max_tokens", "input_tokens", "cached_input_tokens",
            "output_tokens", "reasoning_tokens", "finish_reason", "truncated_reply", "api_seconds", "cost_usd_list",
            "cost_usd_provider", "flags", "prompt_sha256", "prompt_bytes", "window_valid_shown",
            "window_failed_shown"),
    "outcome": ("status", "failure_stage", "failure_kind", "failed_at", "failure_detail", "shown_text", "redactions"),
    "execution": ("train_seconds", "predict_seconds", "predict_timeout_s", "predict_headroom_used",
                  "stage_b_headroom_used", "cv_seconds_used",
                  "train_rc", "predict_rc", "oom_killed", "launch_retries", "output_bytes", "slot_wait_seconds",
                  "host_score_seconds", "host_fit_seconds", "host_predict_us_per_row", "untrusted_fit_seconds",
                  "purity_checked", "purity_sampled", "purity_ok", "purity_max_diff", "evaluations_discarded",
                  "stage_reached"),
    "scores": ("V_ll", "V_err", "V2_ll", "V2_err", "TR_ll", "TR_err", "T_ll", "T_ll_se", "T_err", "T_err_se",
               "T_rows", "T_ll_prefix", "T_err_prefix", "cv_ll", "cv_fold_ll", "shadow_ll", "shadow_err",
               "oracle_max_err"),
    "paired": ("dV", "sd_dV", "corr_v_parent", "dV2", "dT_ll", "se_dT_ll", "dT_err", "se_dT_err", "dT_ll_prefix",
               "se_dT_ll_prefix", "dT_full", "delta_headroom", "delta_se", "delta", "delta_binding", "near_delta",
               "label", "label_rows", "label_status"),
    "decision": ("rule", "feedback_value", "feedback_text", "eta", "would_accept", "accepted", "accept_blocked"),
    "costs": ("cpu_seconds", "llm_cost_usd"),
    "files": ("arrays_path", "pred_path", "artifact_path", "artifact_sha256"),
}
FIELDS: tuple[str, ...] = tuple(f for group in FIELD_GROUPS.values() for f in group)
assert len(set(FIELDS)) == len(FIELDS)
# M3's online gated arms (PREREG §7.5; harness/gated.py): every record of a gated arm's loop (``rules.GATED_ARMS``)
# carries these too, and no other record does, so the records of every other arm keep exactly ``FIELDS``.
# ``gate_accept``: the gate's verdict at its frozen rule (null where it did not run: greedy rejected the proposal, the
# headroom rule blocked it, it failed, or index 0); ``gate_blocked``: the gate kept a proposal greedy would accept from
# acceptance (valid, counted toward K, not accepted); ``gate_score``: its lower bound (null without one);
# ``gate_decision``: the frozen decision function's output (its inputs: the ΔV of each seed pair or the CV gain, the
# failed pairs); ``gate_units``: one entry per sandbox unit the decision read (side, op, seed, status, failure,
# container seconds, the attempt that first ran it, whether this evaluation read it from the cache);
# ``gate_failures``: failed units per side; ``gate_cpu_seconds`` and ``gate_fits``: the container seconds and model fits
# of the units this attempt first ran, in any of its evaluations or sessions (``first_attempt`` = a). ``cpu_seconds``
# is the loop's own measured CPU (the gate containers of every evaluation it committed or discarded included) and
# never adds ``gate_cpu_seconds``.
GATE_FIELDS: tuple[str, ...] = ("gate_accept", "gate_blocked", "gate_score", "gate_decision", "gate_units",
                                "gate_failures", "gate_cpu_seconds", "gate_fits")
assert not set(GATE_FIELDS) & set(FIELDS)

# §3.4: proposal failures by stage. Near-δ rescore failures (full_timeout, full_error) are not failures: the
# proposal stays valid with label_status "unresolved". API, Docker and host conditions never reach a record.
FAILURES: dict[str, frozenset[str]] = {
    "reply": frozenset({"truncated", "empty_reply", "no_code", "syntax_error", "missing_fit",
                        "missing_predict_proba", "code_too_large"}),
    "train": frozenset({"train_error", "train_timeout", "output_flood"}),
    "predict": frozenset({"predict_error", "invalid_output", "invalid_proba", "impure", "predict_timeout",
                          "output_flood"}),
    "completion": frozenset({"predict_error", "predict_timeout"}),
    "cv": frozenset({"cv_error", "cv_timeout", "cv_invalid", "output_flood"}),
}
PROPOSER_KINDS = ("starter", "c2-base", "llm", "scripted", "c2", "c3-random", "c3-tpe", "c5")
INDEX0_KINDS = ("starter", "c2-base")  # §5.7: the starting incumbent's record
# §4.6: why a valid proposal was kept from acceptance besides the arm's rule (``rules.ACCEPT_BLOCKED_HEADROOM``)
ACCEPT_BLOCKED = ("predict_headroom",)


def gate_counts(recs: list[dict]) -> dict:
    """A gated loop's gate counts from its records (``GATE_FIELDS``): greedy's would-be acceptances the headroom rule
    let through (``greedy_accepted``: the proposals the gate judged), those the gate accepted and stopped, those with a
    failed unit, and the gate's container seconds and fits."""
    judged = [r for r in recs if r.get("gate_accept") is not None]
    return {"greedy_accepted": len(judged), "gate_accepted": sum(r["gate_accept"] is True for r in judged),
            "gate_blocked": sum(r.get("gate_blocked") is True for r in recs),
            "with_failed_units": sum(any((r.get("gate_failures") or {}).values()) for r in judged),
            "gate_cpu_seconds": float(sum(float(r.get("gate_cpu_seconds") or 0.0) for r in recs)),
            "gate_fits": int(sum(int(r.get("gate_fits") or 0) for r in recs))}


def record_fields(arm: str | None = None) -> tuple[str, ...]:
    """The fields of a record of a loop of ``arm``: ``FIELDS``, and ``GATE_FIELDS`` too for a gated arm."""
    from .rules import is_gated

    return FIELDS + GATE_FIELDS if arm is not None and is_gated(arm) else FIELDS


def new_record(**fields) -> dict:
    """A record with every §5.7 field (None where not set), and the gate's fields for a gated arm's loop
    (``GATE_FIELDS``, by the ``arm`` given); unknown fields are refused."""
    names = record_fields(fields.get("arm"))
    unknown = sorted(set(fields) - set(names))
    if unknown:
        raise KeyError(f"not record fields: {unknown}")
    return {f: fields.get(f) for f in names}


def check_record(rec: dict) -> dict:
    """Raise ValueError unless ``rec`` has exactly the §5.7 fields (and, for a gated arm's loop, ``GATE_FIELDS``) and a
    consistent outcome:
    - index 0 is the starting incumbent (starter or c2-base, no parent, valid, accepted), and only index 0 is;
    - a failed attempt has a §3.4 stage and kind, ``failed_at`` null or "completion" (then stage "predict" and a
      completion kind), no valid-proposal index t, and is never accepted;
    - a valid attempt has no failure stage, kind or failed_at;
    - a gate verdict only on a valid proposal greedy would accept that the headroom rule did not block, accepted
      exactly when the gate accepted it, and ``gate_blocked`` exactly when the gate rejected it."""
    names = record_fields(rec.get("arm"))
    missing, extra = sorted(set(names) - set(rec)), sorted(set(rec) - set(names))
    if missing or extra:
        raise ValueError(f"record fields: missing {missing}, unknown {extra}")
    if rec["status"] not in ("valid", "failed"):
        raise ValueError(f"status must be valid or failed, not {rec['status']!r}")
    if rec["proposer_kind"] not in PROPOSER_KINDS:
        raise ValueError(f"unknown proposer_kind {rec['proposer_kind']!r}")
    a = rec["a"]
    if not isinstance(a, int) or isinstance(a, bool) or a < 0:
        raise ValueError(f"attempt index a must be an integer >= 0, not {a!r}")
    if a == 0:
        if rec["proposer_kind"] not in INDEX0_KINDS or rec["parent_attempt"] is not None or \
                rec["status"] != "valid" or rec["accepted"] is not True:
            raise ValueError("index 0 is the starting incumbent: starter or c2-base, no parent, valid, accepted")
    elif rec["proposer_kind"] in INDEX0_KINDS:
        raise ValueError(f"{rec['proposer_kind']!r} is the index-0 kind only")
    if rec["status"] == "failed":
        if rec["failed_at"] not in (None, "completion"):
            raise ValueError(f"failed_at must be null or 'completion', not {rec['failed_at']!r}")
        if rec["failed_at"] == "completion" and rec["failure_stage"] != "predict":
            raise ValueError("a completion failure is recorded with failure_stage 'predict'")
        stage = "completion" if rec["failed_at"] == "completion" else rec["failure_stage"]
        if rec["failure_kind"] not in FAILURES.get(stage, ()):
            raise ValueError(f"failure {rec['failure_stage']}/{rec['failure_kind']} is not in the §3.4 table")
        if rec["accepted"]:
            raise ValueError("a failed attempt cannot be accepted")
        if rec["t"] is not None:
            raise ValueError("a failed attempt has no valid-proposal index t")
    elif any(rec[k] is not None for k in ("failure_stage", "failure_kind", "failed_at")):
        raise ValueError("a valid attempt has no failure stage, kind or failed_at")
    if rec["accept_blocked"] is not None:  # §4.6: the predict headroom rule keeps a valid proposal from acceptance
        if rec["accept_blocked"] not in ACCEPT_BLOCKED or rec["status"] != "valid" or rec["accepted"] or a == 0:
            raise ValueError(f"accept_blocked is null or one of {ACCEPT_BLOCKED}, on a valid, not accepted attempt "
                             f"after index 0")
    if "gate_accept" in rec:  # a gated arm's loop (PREREG §7.5): the gate runs after F1's whole chain
        ga, gb = rec["gate_accept"], rec["gate_blocked"]
        if not isinstance(gb, bool) or (ga is not None and not isinstance(ga, bool)):
            raise ValueError("gate_blocked is true or false, and gate_accept null, true or false")
        if ga is not None and (a == 0 or rec["status"] != "valid" or rec["would_accept"] is not True or
                               rec["accept_blocked"] is not None or rec["accepted"] is not ga):
            raise ValueError("a gate verdict is on a valid proposal greedy would accept and the headroom rule did not "
                             "block, accepted exactly when the gate accepted it")
        if gb is not (ga is False):
            raise ValueError("gate_blocked is true exactly when the gate rejected the proposal")
        if ga is None and a > 0 and rec["status"] == "valid" and rec["would_accept"] is True and \
                rec["accept_blocked"] is None:
            raise ValueError("a valid proposal greedy would accept and the headroom rule did not block has a gate "
                             "verdict")
    return rec


# array files (§5.8) -------------------------------------------------------------------------------------------
ARRAY_DTYPES: dict[str, np.dtype] = {
    "v_ll": np.dtype("f8"), "v_err": np.dtype("f8"), "v2_ll": np.dtype("f8"), "v2_err": np.dtype("f8"),
    "tr_ll": np.dtype("f8"), "tr_err": np.dtype("f8"), "t_ll": np.dtype("f4"), "sh_ll": np.dtype("f4"),
    "sh_err": np.dtype("u1"), "cv_oof_ll": np.dtype("f8"),
}
INCUMBENT_KEYS = ("v_ll", "v_err", "v2_ll", "v2_err", "tr_ll", "tr_err", "t_ll", "t_err", "sh_ll", "sh_err")
INCUMBENT_OPTIONAL = frozenset({"sh_ll", "sh_err"})  # absent without shadow sets (real data)


def _savez(path: Path, arrays: dict[str, np.ndarray], tmp_dir: Path) -> None:
    write_atomic(path, lambda f: np.savez(f, **arrays), tmp_dir)


def write_arrays(path: Path, rows: dict[str, np.ndarray], tmp_dir: Path) -> dict[str, np.ndarray]:
    """A proposal's ``arrays.npz`` (uncompressed) in the §5.8 dtypes. Keys outside the table (``t_err``) are not
    stored per proposal. 0/1 error rows must survive the uint8 cast exactly."""
    out = {}
    for key, dtype in ARRAY_DTYPES.items():
        if key in rows and rows[key] is not None:
            a = np.asarray(rows[key])
            cast = np.ascontiguousarray(a, dtype=dtype)
            if dtype.kind == "u" and not np.array_equal(cast, a):
                raise ValueError(f"{key} is not 0/1 and cannot be stored as {dtype}")
            out[key] = cast
    _savez(path, out, tmp_dir)
    return out


def write_incumbent(path: Path, rows: dict[str, np.ndarray], tmp_dir: Path) -> None:
    """``incumbent-a{a}.npz``: every per-row array of the incumbent in float64 (the online rules use these)."""
    missing = [k for k in INCUMBENT_KEYS if k not in INCUMBENT_OPTIONAL and rows.get(k) is None]
    if missing:
        raise ValueError(f"incumbent arrays missing {missing}")
    _savez(path, {k: np.ascontiguousarray(rows[k], dtype=np.float64) for k in INCUMBENT_KEYS
                  if rows.get(k) is not None}, tmp_dir)


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}
