r"""Machine calibration: the Core Ultra 9 285H against the N100 (docs/second-machine.md §4.5).

Two steps, so that no number depends on where the script runs.

``record`` runs once on the 285H, after its runs. It is the only step that looks at the machine or at raw files.
With a machine.json already in the calibration folder it refuses (remove machine.json to record again). Into the
calibration folder (--calib-dir) it writes:
- byte-for-byte copies, SHA256-checked after the copy, of the old checkout's (2614af9) recheck records
  ``recheck-{10,9.5,9}.jsonl`` and ``recheck-{10,9.5,9}-meta.json``, and of each red-team record named by its run id
  (``<run>/meta.json``, ``<run>/report.json``). An existing file that differs is never overwritten, and two sources
  for one copy are refused: the step refuses before it writes anything. A missing source is skipped and reported;
- ``machine.json``: the machine as measured (platform, Python with its full base prefix, uv, ``docker info``, the sandbox image ID, ``.wslconfig``, ``wsl --version``, the power plan,
  the power mode as the researcher reports it, both checkouts' HEAD, the run ids and raw-log paths, each logical
  processor's EfficiencyClass from GetSystemCpuSetInformation, and the --note pairs). Every command has a hard
  timeout (its whole process tree is killed), and a failure is recorded as text;
- ``events-{10,9.5,9}.jsonl`` and ``events-n100-2.jsonl``: the recheck_start, stream, recheck_not_reached, stop,
  infra_wait and ``*_failed`` events of each recheck's raw events.jsonl, without the stream's opaque folder name
  (the ``stream`` field is dropped; in the other fields a 16-hex-digit name is written ``<16-hex>`` and a home or
  Windows user folder ``~``);
- ``typeperf-<name>.json`` per --typeperf NAME=PATH: per logical processor and counter n, mean and max, and each
  processor's mean busy %, highest clock and mean clock.

``summarise`` reads only committed files: the calibration folder, the N100's records in results/diag/diag-20261007/
(recheck-2.jsonl, recheck-2-meta.json, units.jsonl), the timing runs under results/timing/, and an N100 repeat of R3
in results/machine-calibration/calib-*-n100/ if one is there (decision 4b). It never queries the machine: it makes no
platform call and starts no process except git, which reads the commit and harness/gitstate.py's two flags (tracked
changes, untracked code: the runners' rule). It writes summary.md (byte-identical on a rerun of the same inputs) and
meta.json (commit, both git flags, each input's path and SHA256, the time it ran). An absent optional input gives a "not run" / "not available" line.
In the strings it prints from machine.json (base prefix, notes, paths) a Windows user folder is written ``~`` (the
pattern ``record`` uses); typeperf's sample times are shown in UTC, by the bias in the CSV header; the summary prints
neither the host name nor the time-zone name (both stay in the calibration folder's JSON files).

    uv run python analysis/machine_calibration.py record --calib-dir results/machine-calibration/calib-20261010-h285 \
        --old-checkout C:\Users\USER\bll-recheck-2614af9 \
        --n100-events C:\Users\USER\bll-transfer\n100-recheck-2-events.jsonl \
        --typeperf r1=results/raw/typeperf/r1.csv --typeperf r3=results/raw/typeperf/r3.csv \
        --redteam-run redteam-20261010-h285 --power-mode "Best performance" [--note KEY=VALUE ...]
    uv run python analysis/machine_calibration.py summarise --calib-dir results/machine-calibration/calib-20261010-h285

Quantiles are numpy's ``quantile(method="linear")`` (Hyndman-Fan type 7). Exploratory: no hypothesis is tested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import signal
import struct
import subprocess
import sys
import tempfile
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from harness import gitstate

REPO_ROOT = Path(__file__).resolve().parents[1]
LF = "\n"  # outputs are written with LF line endings on every OS (.gitattributes: eol=lf)
DIAG_DIR = "results/diag/diag-20261007"
TIMING_DIR = "results/timing"
N100_CALIB_GLOB = "calib-*-n100"  # under results/machine-calibration/: the N100's repeat of R3 (decision 4b)
OLD_COMMIT = "2614af9"
IMAGE = "bottomless-sandbox:dev"
H285_TIMING_PREFIX = "timing-20261010-h285"
CMD_TIMEOUT_S = 60

Run = namedtuple("Run", "label tag factor workers variants run_id")
RUNS = (Run("R1", "10", 10.0, 3, "v4,v5,v7,v8,v4s,v5s,v7s,v8s", "loops-recheck-r1"),
        Run("R2", "9.5", 9.5, 1, "v4,v8,v8s", "loops-recheck-r2"),
        Run("R3", "9", 9.0, 3, "v4,v8,v8s", "loops-recheck-r3"))
N100_TAG = "2"  # the N100's 2x recheck (results/diag/diag-20261007/recheck-2.jsonl)
KEEP_EVENTS = ("recheck_start", "stream", "recheck_not_reached", "stop", "infra_wait")
EXACT_FIELDS = ("V_ll", "T_ll", "dV", "dT_ll", "would_accept")
CLONE_LOGS = ("loops-redteam", "loops-slowtest")
REDTEAM_ID_RE = re.compile(r"redteam-[A-Za-z0-9_.-]*[A-Za-z0-9]")  # a run id, never a path
TYPEPERF_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")

TGroup = namedtuple("TGroup", "key machine kind workers runs note")
# both machines' 3-process host runs split the 4 cards the same way (their sessions.jsonl)
HOST3_NOTE = "host steps, 4 cards in 3 processes (pool-029 / pool-007 / pool-000+pool-003)"
# the core types named in the summary: (EfficiencyClass, SchedulingClass, processors, name), as GetSystemCpuSetInformation
# and typeperf show them on the 285H; a machine whose classes differ gets no names
CORE_TYPES = ((1, 2, 6, "performance"), (0, 1, 8, "efficient"), (0, 0, 2, "low-power"))
TYPEPERF_BIAS_RE = re.compile(r"\((-?\d+)\)\s*$")  # PDH-CSV header: "(PDH-CSV 4.0) (<zone>)(<bias, minutes>)"


def timing_groups(prefix: str = H285_TIMING_PREFIX) -> list[TGroup]:
    """The timing runs compared, by machine, kind (host steps or sandbox containers) and processes at once."""
    return [
        TGroup("h285-host-1", "285H", "host", 1, (f"{prefix}-solo",), "host steps, pool-000"),
        TGroup("h285-host-3", "285H", "host", 3, (prefix,), HOST3_NOTE),
        TGroup("h285-sbx-1", "285H", "sandbox", 1, (f"{prefix}-sbx1",), "sandbox"),
        TGroup("h285-sbx-3", "285H", "sandbox", 3, tuple(f"{prefix}-sbx3-{c}" for c in "abc"), "sandbox"),
        TGroup("h285-sbx-8", "285H", "sandbox", 8, tuple(f"{prefix}-sbx8-{c}" for c in "abcdefgh"),
               "sandbox (optional, decision 3)"),
        TGroup("n100-host-1", "N100", "host", 1, ("timing-20261004-solo",), "host steps, pool-000"),
        TGroup("n100-host-3", "N100", "host", 3, ("timing-20261003",), HOST3_NOTE),
        TGroup("n100-sbx-1-old", "N100", "sandbox", 1, ("timing-20261003",), "sandbox, old image cd990bf7 and launch code"),
        TGroup("n100-sbx-3-old", "N100", "sandbox", 3, tuple(f"timing-20261004-sbx3-{c}" for c in "abc"),
               "sandbox, old image cd990bf7 and launch code"),
        TGroup("n100-sbx-3-bytecode", "N100", "sandbox", 3, tuple(f"timing-20261004-bytecode3-{c}" for c in "abc"),
               "sandbox, bytecode test image 36b40f8d"),
        TGroup("n100-sbx-3-current", "N100", "sandbox", 3, tuple(f"timing-20261009-n100-sbx3-{c}" for c in "abc"),
               "sandbox, current image e18dbe7d and launch code (337a920)"),
    ]


# ---------------------------------------------------------------------------------------------------- small helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc(s: str) -> datetime:
    t = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def parse_jsonl(text: str) -> list[dict]:
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def write_text(path: Path, text: str) -> None:
    Path(path).write_text(text, encoding="utf-8", newline=LF)


def write_json(path: Path, obj) -> None:
    write_text(path, json.dumps(obj, indent=1, ensure_ascii=False) + LF)


def f(x, d: int = 3) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def fs(x, d: int = 3) -> str:
    return "-" if x is None else f"{x:+.{d}f}"


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _pos(x) -> bool:
    return _num(x) and x > 0


def hhmm(t: datetime | None) -> str:
    return "-" if t is None else t.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def scrub_home(s: str) -> str:
    """A Windows user folder written ``~`` (WIN_USER_RE, the pattern ``record`` uses on the event extracts). It does
    not look at this machine's home folder, so the summary's text does not depend on where it runs."""
    return WIN_USER_RE.sub("~", s)


def typeperf_utc(sample: str | None, header: str | None) -> str | None:
    """A typeperf sample time (local, MM/DD/YYYY HH:MM:SS.fff) in UTC, by the PDH-CSV header's bias in minutes
    (UTC = local + bias); None where either cannot be read."""
    m = TYPEPERF_BIAS_RE.search(str(header or ""))
    if not sample or not m:
        return None
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S"):
        try:
            t = datetime.strptime(str(sample).strip(), fmt)
        except ValueError:
            continue
        return (t + timedelta(minutes=int(m.group(1)))).strftime("%Y-%m-%d %H:%M:%S")
    return None


def _ranges(xs) -> str:
    """Sorted integers as text, a run of three or more written a-b: 0, 1, 10-13."""
    v, out, i = sorted(xs), [], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[j + 1] == v[j] + 1:
            j += 1
        out += [f"{v[i]}-{v[j]}"] if j - i >= 2 else [str(x) for x in v[i:j + 1]]
        i = j + 1
    return ", ".join(out)


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


# ------------------------------------------------------------------------------------------------------- statistics
STAT_HEAD = "n | median | Q1 | Q3 | min | max"
LOG_HEAD = "n | median log | Q1 | Q3 | min | max"
STAT_RULE = "---:|---:|---:|---:|---:|---:"


def stats(xs) -> dict | None:
    """n, median, quartiles (numpy linear, type 7), min and max; None for no value."""
    a = np.asarray([float(x) for x in xs], dtype=float)
    if a.size == 0:
        return None
    q1, med, q3 = (float(v) for v in np.quantile(a, [0.25, 0.5, 0.75], method="linear"))
    return {"n": int(a.size), "median": med, "q1": q1, "q3": q3, "min": float(a.min()), "max": float(a.max())}


def stat_cells(s: dict | None, d: int = 3, signed: bool = False) -> str:
    if s is None:
        return "0 | - | - | - | - | -"
    g = fs if signed else f
    return f"{s['n']} | {g(s['median'], d)} | {g(s['q1'], d)} | {g(s['q3'], d)} | {g(s['min'], d)} | {g(s['max'], d)}"


def gap_report(values, k: int = 3) -> tuple[list[float], list[dict], float | None]:
    """The values sorted, the k largest gaps between consecutive values (with the counts on either side), and the
    median gap (the scale to read them against)."""
    v = sorted(float(x) for x in values)
    g = [(v[i + 1] - v[i], i) for i in range(len(v) - 1)]
    top = sorted(g, key=lambda x: (-x[0], x[1]))[:k]
    med = float(np.median([x[0] for x in g])) if g else None
    return v, [{"gap": gap, "below": v[i], "above": v[i + 1], "n_below": i + 1, "n_above": len(v) - i - 1}
               for gap, i in top], med


# ---------------------------------------------------------------------------------------------- recheck records
def by_unit(recs: list[dict] | None) -> tuple[dict, int]:
    """Records keyed by unit (the last line wins) and the number of repeated units."""
    out, dups = {}, 0
    for r in recs or []:
        u = r.get("unit")
        if u in out:
            dups += 1
        out[u] = r
    return out, dups


def finished(r: dict | None) -> bool:
    """The predict container finished (an exact predict time)."""
    return bool(r) and r.get("predict") == "finished" and _pos(r.get("predict_seconds"))


def censored(r: dict | None) -> bool:
    """The predict container timed out at the run's scaled limit (it needed more)."""
    return bool(r) and r.get("predict") == "timed_out"


def trained(r: dict | None) -> bool:
    """Training finished (an exact train time); works on a record and on its ``orig``."""
    return bool(r) and _pos(r.get("train_seconds")) and r.get("failure_stage") not in ("reply", "train")


def valid(r: dict | None) -> bool:
    return bool(r) and r.get("status") == "valid"


def predict_s(r: dict) -> float:
    return r["predict_seconds"]


def train_s(r: dict) -> float:
    return r["train_seconds"]


def score_s(r: dict) -> float | None:
    return r.get("host_score_seconds")


def ratio_pairs(num: dict, den: dict, ok, value) -> list[tuple[str, float]]:
    """Per unit on both sides (sorted), value(num) / value(den) where ok holds on both and both values are positive."""
    out = []
    for u in sorted(set(num) & set(den)):
        a, b = num[u], den[u]
        if ok(a) and ok(b):
            x, y = value(a), value(b)
            if _pos(x) and _pos(y):
                out.append((u, x / y))
    return out


def orig_of(recs: dict) -> dict:
    """Each record's ``orig`` (the run's own first-time outcome and times), keyed by unit."""
    return {u: (r.get("orig") or {}) for u, r in recs.items()}


def sessions_of(meta: dict | None) -> list[dict]:
    return sorted((meta or {}).get("sessions") or [], key=lambda s: utc(s["started_utc"]))


def session_index(t: str, sessions: list[dict]) -> int | None:
    """The session an item was committed in: the last one started at or before its committed_utc (sessions sorted
    by start); None before the first."""
    tt, idx = utc(t), None
    for i, s in enumerate(sessions):
        if utc(s["started_utc"]) <= tt:
            idx = i
    return idx


def rate(items: list[dict], t0: datetime, t1: datetime | None) -> dict:
    """Items per wall-clock hour and container-seconds (train + predict) per wall-clock second over [t0, t1]."""
    cs = sum((r.get("train_seconds") or 0.0) + (r.get("predict_seconds") or 0.0) for r in items)
    wall = (t1 - t0).total_seconds() if t1 is not None else None
    ok = wall is not None and wall > 0
    return {"items": len(items), "wall_s": wall, "items_per_h": len(items) / wall * 3600 if ok else None,
            "container_s": cs, "container_per_wall": cs / wall if ok else None}


def throughput(recs: list[dict], sessions: list[dict], events: list[dict] | None) -> list[dict]:
    """Per session: its items (by committed_utc), wall time from started_utc to ended_utc, and, where a stream event
    with rebuilt true falls in the session, the same from the last such event, counting only the items after it."""
    out = []
    for i, s in enumerate(sessions):
        t0 = utc(s["started_utc"])
        nxt = utc(sessions[i + 1]["started_utc"]) if i + 1 < len(sessions) else None
        mine = sorted((r for r in recs if r.get("committed_utc") and session_index(r["committed_utc"], sessions) == i),
                      key=lambda r: utc(r["committed_utc"]))
        if s.get("ended_utc"):
            t1, note = utc(s["ended_utc"]), None
        elif mine:
            t1, note = utc(mine[-1]["committed_utc"]), "no ended_utc: wall time to its last item"
        else:
            t1, note = None, "no ended_utc and no item"
        row = {"session": i + 1, "workers": s.get("workers"), "started": t0, "ended": t1, "note": note,
               "exit": s.get("exit_reason"), "todo": s.get("todo"), **rate(mine, t0, t1)}
        if events is None:
            row["after"] = "events not available"
        else:
            reb = [utc(e["utc"]) for e in events if e.get("event") == "stream" and e.get("rebuilt") is True
                   and t0 <= utc(e["utc"]) and (nxt is None or utc(e["utc"]) < nxt)]
            if not reb:
                row["after"] = "no stream rebuilt in this session"
            else:
                tb = max(reb)
                late = [r for r in mine if utc(r["committed_utc"]) > tb]
                row["after"] = {"from": tb, **rate(late, tb, t1)}
        out.append(row)
    return out


def outcome(r: dict) -> tuple:
    return r.get("status"), r.get("failure_stage"), r.get("failure_kind")


def limit_only(r: dict) -> bool:
    """Valid, or timed out at prediction: outcomes that differ only through the predict limit."""
    return r.get("status") == "valid" or r.get("failure_kind") == "predict_timeout"


def differing(a: dict, b: dict) -> list[tuple[str, tuple, tuple]]:
    """Units on both sides whose (status, failure_stage, failure_kind) differ by more than the predict limit."""
    return [(u, outcome(a[u]), outcome(b[u])) for u in sorted(set(a) & set(b))
            if outcome(a[u]) != outcome(b[u]) and not (limit_only(a[u]) and limit_only(b[u]))]


def _real(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def same_value(x, y) -> bool:
    """The same value on both sides: equal numbers (two NaNs count as the same value, as do equal infinities), equal
    booleans, or both null."""
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, bool) or isinstance(y, bool):
        return isinstance(x, bool) and isinstance(y, bool) and x == y
    if not (_real(x) and _real(y)):
        return False
    return x == y or (math.isnan(x) and math.isnan(y))


def exactness(a: dict, b: dict, fields=EXACT_FIELDS) -> tuple[int, list[dict]]:
    """For units valid on both sides: per field, how many values are identical and how many differ, and the largest
    absolute difference among the numeric ones."""
    us = sorted(u for u in set(a) & set(b) if valid(a[u]) and valid(b[u]))
    rows = []
    for fld in fields:
        same, units, big = 0, [], None
        for u in us:
            x, y = a[u].get(fld), b[u].get(fld)
            if same_value(x, y):
                same += 1
                continue
            units.append(u)
            if _num(x) and _num(y):
                big = abs(x - y) if big is None else max(big, abs(x - y))
        rows.append({"field": fld, "n": len(us), "identical": same, "different": len(units), "max_abs_diff": big,
                     "units": units})
    return len(us), rows


# ------------------------------------------------------------------------------------------------------- timing.py
def load_timing_run(read, root: Path, run_id: str, kind: str) -> dict:
    """One timing run's records of a kind (host: units-pool-*.jsonl; sandbox: units-sandbox.jsonl), keyed by
    (instance, model, step) as analysis/timing.py's load_units reads them (the last line per unit wins), and its
    start sessions of that kind."""
    d = Path(root) / run_id
    files = sorted(d.glob("units-pool-*.jsonl")) if kind == "host" else [d / "units-sandbox.jsonl"]
    units = {}
    for p in files:
        for u in read.jsonl(p) or []:
            units[u["unit"]] = u["records"]
    recs = {(r["instance"], r["model"], r["step"]): r for rs in units.values() for r in rs}
    sess = (read.jsonl(d / "sessions.jsonl") or []) if recs else []
    starts = [s for s in sess if s.get("event") == "start" and bool(s.get("sandbox")) == (kind == "sandbox")
              and not s.get("images") and not s.get("tpe")]
    return {"run_id": run_id, "present": bool(recs), "records": recs, "sessions": starts}


def finite(x) -> float | None:
    return float(x) if _num(x) else None


def combine_group(runs: list[dict]) -> dict:
    """Per (instance, model, step): the median over the group's runs of each run's median seconds, inner seconds,
    overhead and docker seconds (separate processes at once: one value per process)."""
    keys = sorted({k for r in runs if r["present"] for k in r["records"]})
    out = {}
    for k in keys:
        rs = [r["records"][k] for r in runs if r["present"] and k in r["records"]]
        med = lambda fld: (lambda v: float(np.median(v)) if v else None)([x for x in (finite(r.get(fld)) for r in rs)
                                                                            if x is not None])
        out[k] = {"n": len(rs), "seconds": med("seconds"), "inner": med("inner_seconds"),
                  "overhead": med("overhead_seconds"), "docker": med("docker_seconds")}
    return out


def repeat_spreads(runs: list[dict], min_seconds: float = 0.0) -> list[float]:
    """max / min of each record's back-to-back repeats (all_seconds), over the group's runs."""
    out = []
    for r in runs:
        if not r["present"]:
            continue
        for k in sorted(r["records"]):
            rec = r["records"][k]
            a = [x for x in (rec.get("all_seconds") or []) if _pos(x)]
            if len(a) >= 2 and (rec.get("seconds") or 0) >= min_seconds:
                out.append(max(a) / min(a))
    return out


def ratio(a, b) -> float | None:
    return a / b if _pos(a) and _pos(b) else None


# ---------------------------------------------------------------------------------------------- the input reader
class Reader:
    """Reads the summary's inputs and remembers each one read (path, SHA256, size) and each one absent."""

    def __init__(self, repo_root: Path, calib: Path):
        self.repo = Path(repo_root).resolve()
        self.calib = Path(calib).resolve()
        self.inputs: dict[str, dict] = {}
        self.absent: list[str] = []

    def label(self, p: Path) -> str:
        p = Path(p).resolve()
        try:
            return p.relative_to(self.repo).as_posix()
        except ValueError:
            pass
        try:
            return "<calib>/" + p.relative_to(self.calib).as_posix()
        except ValueError:
            return p.name

    def calib_label(self) -> str:
        try:
            return self.calib.relative_to(self.repo).as_posix()
        except ValueError:
            return f"<outside the repository>/{self.calib.name}"

    def raw(self, p: Path) -> bytes | None:
        p = Path(p)
        if not p.is_file():
            self.absent.append(self.label(p))
            return None
        b = p.read_bytes()
        self.inputs[self.label(p)] = {"sha256": sha256_bytes(b), "bytes": len(b)}
        return b

    def json(self, p: Path):
        b = self.raw(p)
        return None if b is None else json.loads(b.decode("utf-8"))

    def jsonl(self, p: Path) -> list[dict] | None:
        b = self.raw(p)
        return None if b is None else parse_jsonl(b.decode("utf-8"))


def load(calib: Path, repo_root: Path = REPO_ROOT, timing_prefix: str = H285_TIMING_PREFIX) -> dict:
    """Every input of the summary; absent ones are None."""
    calib, repo_root = Path(calib), Path(repo_root)
    rd = Reader(repo_root, calib)
    diag = repo_root / DIAG_DIR
    n100_list, units_list = rd.jsonl(diag / f"recheck-{N100_TAG}.jsonl"), rd.jsonl(diag / "units.jsonl")
    n100, n100_dups = by_unit(n100_list)
    d = {"reader": rd, "calib_label": rd.calib_label(), "timing_prefix": timing_prefix,
         "n100": {"recs": n100 if n100_list is not None else None, "dups": n100_dups,
                  "meta": rd.json(diag / f"recheck-{N100_TAG}-meta.json"),
                  "units": by_unit(units_list)[0] if units_list is not None else None,
                  "events": rd.jsonl(calib / "events-n100-2.jsonl")},
         "runs": {}, "machine": rd.json(calib / "machine.json"), "typeperf": {}, "redteam": {}, "n100_r3": None}
    for r in RUNS:
        p = calib / f"recheck-{r.tag}.jsonl"
        recs = rd.jsonl(p)
        meta = rd.json(calib / f"recheck-{r.tag}-meta.json")
        events = rd.jsonl(calib / f"events-{r.tag}.jsonl")
        if recs is None and meta is None:
            d["runs"][r.label] = None
            continue
        bu, dups = by_unit(recs)
        d["runs"][r.label] = {"run": r, "recs": bu, "list": recs or [], "has_recs": recs is not None, "dups": dups,
                              "meta": meta, "events": events}
    for p in sorted(calib.glob("typeperf-*.json")):
        d["typeperf"][p.stem[len("typeperf-"):]] = rd.json(p)
    for p in sorted(x for x in calib.glob("redteam-*") if x.is_dir()):
        d["redteam"][p.name] = {"meta": rd.json(p / "meta.json"), "report": rd.json(p / "report.json")}
    mc = repo_root / "results" / "machine-calibration"
    n100_dirs = sorted(x for x in mc.glob(N100_CALIB_GLOB) if (x / "recheck-9.jsonl").is_file()) if mc.is_dir() else []
    if n100_dirs:
        x = n100_dirs[-1]
        d["n100_r3"] = {"dir": rd.label(x), "recs": by_unit(rd.jsonl(x / "recheck-9.jsonl"))[0],
                        "meta": rd.json(x / "recheck-9-meta.json")}
    troot = repo_root / TIMING_DIR
    d["timing"] = {}
    for g in timing_groups(timing_prefix):
        runs = [load_timing_run(rd, troot, rid, g.kind) for rid in g.runs]
        d["timing"][g.key] = {"group": g, "runs": runs, "combined": combine_group(runs)}
    return d


# ---------------------------------------------------------------------------------------------------- the summary
def _cmd_text(c) -> str:
    if not isinstance(c, dict):
        return "not recorded"
    if c.get("error"):
        return f"failed: {c['error']}"
    if c.get("rc") not in (0, None):
        return f"exit {c.get('rc')}: {(c.get('out') or '').strip()} {(c.get('err') or '').strip()}".strip()
    return (c.get("out") or "").strip()


def _fence(text: str) -> list[str]:
    return ["```", *(text or "").strip().splitlines(), "```"]


def s_inputs(d: dict) -> list[str]:
    rd = d["reader"]
    L = ["## Inputs", "", f"Calibration folder: `{d['calib_label']}`. Every file read, with the first 12 hex digits "
         "of its SHA256 (the full digests are in meta.json):", "", "| input | SHA256 | bytes |", "|---|---|---:|"]
    L += [f"| `{k}` | {v['sha256'][:12]} | {v['bytes']} |" for k, v in sorted(rd.inputs.items())]
    calib_absent = sorted({a for a in rd.absent if a.startswith("<calib>/") or a.startswith(d["calib_label"] + "/")})
    diag_absent = sorted({a for a in rd.absent if a.startswith(DIAG_DIR)})
    L += ["", "Not present in the calibration folder: " + (", ".join(f"`{a.split('/')[-1]}`" for a in calib_absent)
                                                         or "none") + "."]
    L += ["", "The event extracts (`events-*.jsonl`, written by `record`) keep the named events without their `stream` "
          "field; inside the other fields, every 16-hex-digit name (the form of a stream's opaque folder name) is "
          "written `<16-hex>`, and a Windows user folder or the home folder is written `~`. This summary also writes a "
          "Windows user folder as `~` in the strings it prints from machine.json (the base prefix, the notes, the "
          "paths); machine.json itself is unchanged."]
    if diag_absent:
        L += ["N100 records not present: " + ", ".join(f"`{a}`" for a in diag_absent) + "."]
    return L + [""]


def s_machine(d: dict) -> list[str]:
    m = d["machine"]
    L = ["## The machine (machine.json)", ""]
    if not m:
        return L + ["Not available: `record` has not run (no machine.json in the calibration folder).", ""]
    p, py, dk = m.get("platform") or {}, m.get("python") or {}, m.get("docker") or {}
    mem = _cmd_text(dk.get("MemTotal"))
    mem_g = f" ({int(mem) / 2**30:.1f} GiB)" if mem.isdigit() else ""
    notes = m.get("notes") or {}
    overlay = any("ActiveOverlayAcPowerScheme" in str(v) for v in notes.values())
    L += [f"- Recorded: {m.get('recorded_utc', '-')}.",
          f"- Processor: {p.get('processor', '-')}; platform: {p.get('platform', '-')}.",
          f"- Python: {(py.get('version') or '-').splitlines()[0] if py.get('version') else '-'}; base prefix "
          f"`{py.get('base_prefix', '-')}` (why this interpreter: the notes below).",
          f"- uv: {_cmd_text(m.get('uv_version'))}.",
          f"- Docker: server {_cmd_text(dk.get('ServerVersion'))}; NCPU {_cmd_text(dk.get('NCPU'))}; MemTotal "
          f"{mem}{mem_g}; DriverStatus {_cmd_text(dk.get('DriverStatus'))}.",
          f"- Image `{(m.get('image') or {}).get('name', IMAGE)}`: {_cmd_text((m.get('image') or {}).get('id'))}.",
          f"- Power mode (as the researcher reports it): {m.get('power_mode') or 'not given'}.",
          f"- Power plan (`powercfg /getactivescheme`): {_cmd_text(m.get('power_plan'))}. The power mode is a separate "
          "overlay on the plan" + (" (`ActiveOverlayAcPowerScheme` in the notes)" if overlay else "") + "."]
    wc = m.get("wslconfig") or {}
    L += ["- `.wslconfig`" + (":" if wc.get("text") is not None else f": not read ({wc.get('error', 'absent')})")]
    if wc.get("text") is not None:
        L += _fence(wc["text"])
    L += ["- `wsl --version`:"] + _fence(_cmd_text(m.get("wsl_version")))
    cs = m.get("cpu_sets")
    if cs:
        groups: dict = {}
        for c in cs:
            groups.setdefault((c.get("efficiency_class"), c.get("scheduling_class")), []).append(
                c.get("logical_processor_index"))
        L += ["- Logical processors by EfficiencyClass (and SchedulingClass), from GetSystemCpuSetInformation: " +
              "; ".join(f"class {e} (scheduling {s}): {', '.join(str(i) for i in sorted(v))}"
                        for (e, s), v in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1])))) + "."]
    else:
        L += [f"- EfficiencyClass per logical processor: not read ({m.get('cpu_sets_error') or 'absent'})."]
    if notes:
        L += ["- Notes: " + "; ".join(f"{k} = {v}" for k, v in sorted(notes.items())) + "."]
    return [scrub_home(x) for x in L] + [""]


def s_commits(d: dict) -> list[str]:
    m, L = d["machine"] or {}, ["## Commits", ""]
    g = m.get("git") or {}
    L += [f"- The clone (where `record` ran): {_cmd_text((g.get('clone') or {}).get('head')) if g else 'not recorded'}.",
          f"- The old checkout (`{(g.get('old_checkout') or {}).get('path', '-')}`, expected {OLD_COMMIT}): "
          f"{_cmd_text((g.get('old_checkout') or {}).get('head')) if g else 'not recorded'}."]
    for r in RUNS:
        run = d["runs"].get(r.label)
        if run and run["meta"]:
            ss = sessions_of(run["meta"])
            commits = sorted({str(s.get("git_commit")) for s in ss})
            sci = sorted({json.dumps(s.get("science_hash"), sort_keys=True) for s in ss})
            L += [f"- {r.label} (recheck-{r.tag}) sessions: commit {', '.join(commits) or '-'}; science hash "
                  f"{', '.join(sci) or '-'}; red-team gate {', '.join(sorted({str(s.get('redteam_run_id')) for s in ss}))}."]
    nm = d["n100"]["meta"]
    if nm:
        ss = sessions_of(nm)
        L += [f"- N100 recheck-2 sessions: commit {', '.join(sorted({str(s.get('git_commit')) for s in ss}))}."]
    return [scrub_home(x) for x in L] + [""]


def s_redteam(d: dict) -> list[str]:
    L = ["## Red-team copy", ""]
    if not d["redteam"]:
        return L + ["Not available: no `redteam-*` folder in the calibration folder.", ""]
    for name, rt in sorted(d["redteam"].items()):
        m = rt["meta"] or {}
        if not m:
            L += [f"- `{name}`: meta.json not available."]
            continue
        L += [f"- `{name}`: passed {m.get('passed')}; real_engine {m.get('real_engine')}; redteam_hash "
              f"{m.get('redteam_hash')}; image {m.get('image_id')}; commit {m.get('git_commit')}; exit "
              f"{m.get('exit_reason')}; {m.get('n_attacks')} attacks, {m.get('n_checks')} checks; "
              f"{m.get('started_utc')} to {m.get('finished_utc')}; report.json "
              f"{'present' if rt['report'] is not None else 'not available'}."]
    return L + ["", "The record does not name the machine it ran on; inside this folder it is no gate record.", ""]


def s_present(d: dict) -> list[str]:
    L = ["## Runs present", "",
         "| run | factor | records | sessions (workers) | last exit | not reached at a session's end | events |",
         "|---|---:|---:|---|---|---|---|"]
    for r in RUNS:
        run = d["runs"].get(r.label)
        if not run:
            L.append(f"| {r.label} (recheck-{r.tag}) | {r.factor:g} | not run | | | | |")
            continue
        ss = sessions_of(run["meta"])
        nr = sorted({u for s in ss for u in (s.get("not_reached") or {})})
        dup = f" ({run['dups']} repeated)" if run["dups"] else ""
        recs = f"{len(run['recs'])}{dup}" if run["has_recs"] else f"not available (no recheck-{r.tag}.jsonl)"
        sess =(f"{len(ss)} ({', '.join(str(s.get('workers')) for s in ss)})" if run["meta"]
                else f"not available (no recheck-{r.tag}-meta.json)")
        L.append(f"| {r.label} (recheck-{r.tag}) | {r.factor:g} | {recs} | {sess} | "
                 f"{(run['meta'] or {}).get('exit_reason', '-')} | {len(nr) if run['meta'] else '-'} | "
                 f"{'present' if run['events'] is not None else 'not available'} |")
    n = d["n100"]
    L.append(f"| N100 recheck-2 | 2 | {len(n['recs']) if n['recs'] is not None else 'not available'} | "
             f"{len(sessions_of(n['meta']))} ({', '.join(str(s.get('workers')) for s in sessions_of(n['meta']))}) | "
             f"{(n['meta'] or {}).get('exit_reason', '-')} | - | "
             f"{'present' if n['events'] is not None else 'not available'} |")
    L += ["", "`-` (not reached at a session's end): no count for the N100 recheck-2: "
          + _n100_not_reached_note(n["meta"]) + "."]
    L += ["", "| timing group | machine | runs present | image (sessions) | commit (sessions) |", "|---|---|---|---|---|"]
    for key, t in d["timing"].items():
        g = t["group"]
        pres = [r for r in t["runs"] if r["present"]]
        imgs = sorted({str(s.get("image_id"))[:15] for r in pres for s in r["sessions"] if g.kind == "sandbox"})
        commits = sorted({str(s.get("git_commit"))[:7] for r in pres for s in r["sessions"]})
        L.append(f"| {key}: {g.note}, {g.workers} at once | {g.machine} | "
                 f"{len(pres)} of {len(g.runs)}" + (f" ({', '.join(r['run_id'] for r in pres)})" if pres else " (not run)")
                 + f" | {', '.join(imgs) or '-'} | {', '.join(commits) or '-'} |")
    L += ["", "typeperf summaries: " + (", ".join(f"`{k}`" for k in sorted(d["typeperf"])) or "not available") + ".",
          "N100 repeat of R3 (decision 4b): " + (f"`{d['n100_r3']['dir']}`" if d["n100_r3"] else "not available") + ".",
          ""]
    return L


def _n100_not_reached_note(meta: dict | None) -> str:
    """Why the N100 recheck-2 has no 'not reached at a session's end' count."""
    if not meta:
        return "its meta.json is not available"
    missing = [str(i + 1) for i, s in enumerate(sessions_of(meta)) if "not_reached" not in s]
    if missing:
        return (f"its {_plural(len(missing), 'session', 'sessions')} {', '.join(missing)} "
                f"{_plural(len(missing), 'carries', 'carry')} no `not_reached` field")
    return "it is not counted here"


def _session_label(i: int | None, sessions: list[dict]) -> str:
    if i is None:
        return "before the first session"
    return f"N100 session {i + 1} ({sessions[i].get('workers')} workers)"


def _ratio_rows(label: str, pairs: list[tuple[str, float]], n100_sessions: list[dict] | None, n100: dict | None,
                d_: int = 3) -> list[str]:
    """A ratio's pooled row, and one row per N100 session the paired N100 records were committed in."""
    rows = [f"| {label} | all | {stat_cells(stats(x for _, x in pairs), d_)} |"]
    if n100_sessions and n100:
        by = {}
        for u, x in pairs:
            t = n100[u].get("committed_utc")
            by.setdefault(session_index(t, n100_sessions) if t else None, []).append(x)
        for i in sorted(by, key=lambda v: -1 if v is None else v):
            rows.append(f"| {label} | {_session_label(i, n100_sessions)} | {stat_cells(stats(by[i]), d_)} |")
    return rows


def predict_bounds(R1: dict, N: dict) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """Replies finished on the 285H whose N100 predict time is censored, each with R1's time over the N100 limit it
    timed out at (an upper bound on its ratio): timed out at 2x in recheck-2 (over the 2x limit), and in R1 but not
    in recheck-2 (the run's own time-out, over the 1x limit)."""
    up2 = [(u, predict_s(R1[u]) / N[u]["predict_limit_scaled_s"]) for u in sorted(R1)
           if finished(R1[u]) and censored(N.get(u)) and _pos((N.get(u) or {}).get("predict_limit_scaled_s"))]
    up1 = [(u, predict_s(R1[u]) / R1[u]["predict_limit_s"]) for u in sorted(set(R1) - set(N))
           if finished(R1[u]) and _pos(R1[u].get("predict_limit_s"))]
    return up2, up1


def s_item1(d: dict) -> list[str]:
    L = ["## 1. Per-reply time ratio, 285H over N100", "",
         "Train and predict times are the container run as the harness times it, from `docker start -a` to its return "
         "(container start included); item 3's `inner_seconds` is the compute inside the container alone.", ""]
    n100, nm = d["n100"]["recs"], d["n100"]["meta"]
    ns = sessions_of(nm)
    r1 = d["runs"].get("R1")
    if n100 is None:
        L += ["The N100's recheck-2.jsonl is not available: no per-reply ratio.", ""]
    if r1 is None:
        L += ["R1 (recheck-10) not run: no per-reply ratio. The N100-only numbers follow.", ""]
    R1 = r1["recs"] if r1 else {}
    N = n100 or {}
    if r1 and n100 is not None:
        both = set(R1) & set(N)
        L += [f"Paired by unit: R1 {len(R1)} records, recheck-2 {len(N)}, on both {len(both)}, R1 only {len(set(R1) - both)} "
              f"(for these the N100 has only its run's time-out at 1x), recheck-2 only {len(set(N) - both)}.", ""]
        L += ["### Prediction: R1 (10x) against recheck-2 (2x), replies finished on both", "",
              f"| ratio | set | {STAT_HEAD} |", f"|---|---|{STAT_RULE}|"]
        L += _ratio_rows("predict", ratio_pairs(R1, N, finished, predict_s), ns, N)
        L += ["", "These rows cover only the replies with an exact predict time on both machines. For the replies the "
              "N100 cut off (below) only an upper bound per reply is known; item 5 says what that leaves out."]
        cens = [u for u in sorted(R1) if censored(R1[u])]
        L += ["", f"Censored on the 285H (timed out at 10x; no ratio, a lower bound only): {len(cens)}."]
        for u in cens:
            r = R1[u]
            lim = r.get("predict_limit_scaled_s")
            nb = N.get(u)
            bound = f"; ratio > {lim / predict_s(nb):.3f} (the N100 finished in {predict_s(nb):.1f} s)" \
                if finished(nb) and _pos(lim) else "; the N100 is censored too" if nb else ""
            L.append(f"- `{u}`: needs > {f(lim, 1)} s (> {r.get('factor', 10):g}x the 1x limit){bound}.")
        errs = [u for u in sorted(R1) if R1[u].get("predict") not in ("finished", "timed_out")]
        if errs:
            L.append(f"- Predict ended otherwise (no time) on the 285H: {len(errs)}: " + ", ".join(f"`{u}`" for u in errs) + ".")
        up2, up1 = predict_bounds(R1, N)
        for label, lim, up in (("timed out at 2x in recheck-2", "2x", up2),
                               ("timed out at 1x in the run, not in recheck-2", "1x", up1)):
            s = stats(x for _, x in up)
            L.append(f"- Finished on the 285H, N100 censored ({label}): {len(up)}; each reply's ratio lies below R1 "
                     f"time / the N100's {lim} limit, an upper bound per reply; the bounds range "
                     f"{f(s['min']) if s else '-'} to {f(s['max']) if s else '-'}.")
        L += ["", "### Training and host-side scoring", "", f"| ratio | set | {STAT_HEAD} |", f"|---|---|{STAT_RULE}|"]
        L += _ratio_rows("train R1 / recheck-2", ratio_pairs(R1, N, trained, train_s), ns, N)
        L += _ratio_rows("train R1 / run's own (orig)", ratio_pairs(R1, orig_of(R1), trained, train_s), None, None)
        L += _ratio_rows("host scoring R1 / recheck-2 (valid on both)", ratio_pairs(R1, N, valid, score_s), ns, N)
        L.append("")
    if n100 is not None:
        ws = sorted({str(s.get("workers")) for s in ns})
        at = f"at {' or '.join(ws)} workers" if ws else "at its sessions' worker counts"
        L += ["### The N100's own repeat difference (training; load not matched)", "",
              f"`orig` times come from the run under its own load, recheck-2's {at}, so this mixes repeat noise with "
              "load.", "",
              f"| ratio | set | {STAT_HEAD} |", f"|---|---|{STAT_RULE}|"]
        L += _ratio_rows("train recheck-2 / run's own (orig)", ratio_pairs(N, orig_of(N), trained, train_s), ns, N)
        within = sorted(u for u, r in N.items() if _num(r.get("time_needed_x")) and r["time_needed_x"] <= 1
                        and (r.get("orig") or {}).get("failure_kind") == "predict_timeout")
        byv = {}
        for u in within:
            byv[N[u].get("variant")] = byv.get(N[u].get("variant"), 0) + 1
        L += ["", "For prediction the N100 has no second exact time: every run's own (`orig`) predict time is cut off at "
              "the 1x limit. Replies that finished within 1x at the 2x recheck after timing out at 1x in the run: "
              f"{len(within)}" + (f" ({', '.join(f'{v} {n}' for v, n in sorted(byv.items()))})" if within else "") +
              ". They are censored evidence of N100 noise or load at prediction, not a measure of its spread.", ""]
    L += s_n100_r3(d)
    return L


def s_n100_r3(d: dict) -> list[str]:
    x = d["n100_r3"]
    L = ["### N100 repeat of R3 at 9x (decision 4b)", ""]
    if not x:
        return L + ["Not available: no N100 recheck-9 copy under results/machine-calibration/.", ""]
    N, M = d["n100"]["recs"] or {}, x["recs"]
    R3 = (d["runs"].get("R3") or {}).get("recs") or {}
    L += [f"From `{x['dir']}`.", "", f"| ratio | {STAT_HEAD} |", f"|---|{STAT_RULE}|"]
    for label, pairs in (("N100 predict: R3 there / recheck-2 (finished on both)", ratio_pairs(M, N, finished, predict_s)),
                         ("N100 train: R3 there / recheck-2", ratio_pairs(M, N, trained, train_s)),
                         ("predict: 285H R3 / N100 R3", ratio_pairs(R3, M, finished, predict_s)),
                         ("train: 285H R3 / N100 R3", ratio_pairs(R3, M, trained, train_s))):
        L.append(f"| {label} | {stat_cells(stats(v for _, v in pairs))} |")
    return L + [""]


def _log_row(label: str, pairs: list[tuple[str, float]]) -> str:
    s = stats(math.log(x) for _, x in pairs)
    return f"| {label} | {stat_cells(s, signed=True)} | {f(math.exp(s['median'])) if s else '-'} |"


def s_item2(d: dict) -> list[str]:
    L = ["## 2. Repeat noise and load on the 285H", ""]
    R1 = (d["runs"].get("R1") or {}).get("recs")
    R2 = (d["runs"].get("R2") or {}).get("recs")
    R3 = (d["runs"].get("R3") or {}).get("recs")
    L += ["### Repeat noise at equal worker count (3): R3 / R1, per reply", ""]
    if R1 is None or R3 is None:
        L += ["Not available: " + ", ".join(n for n, x in (("R1", R1), ("R3", R3)) if x is None) + " not run.", ""]
        noise = {}
    else:
        noise = {"predict": ratio_pairs(R3, R1, finished, predict_s), "train": ratio_pairs(R3, R1, trained, train_s)}
        L += [f"Replies on both: {len(set(R1) & set(R3))}. The replies running beside each differ (R1 ran {len(R1)} "
              f"items, R3 {len(R3)}). Log ratios pooled over the replies.", "",
              f"| field | {LOG_HEAD} | ratio at the median |", f"|---|{STAT_RULE}|---:|"]
        L += [_log_row(k, v) for k, v in noise.items()] + [""]
    L += ["### Alone against shared: R2 (1 worker) / the mean of R1's and R3's seconds (3 workers each), per reply", ""]
    if R1 is None or R2 is None or R3 is None:
        L += ["Not available: " + ", ".join(n for n, x in (("R1", R1), ("R2", R2), ("R3", R3)) if x is None)
              + " not run.", ""]
    else:
        def load_pairs(ok, value):
            out = []
            for u in sorted(set(R1) & set(R2) & set(R3)):
                if ok(R1[u]) and ok(R2[u]) and ok(R3[u]):
                    out.append((u, value(R2[u]) / ((value(R1[u]) + value(R3[u])) / 2)))
            return out
        L += ["A ratio below 1 means the reply ran faster alone.", "",
              f"| field | {LOG_HEAD} | ratio at the median |", f"|---|{STAT_RULE}|---:|",
              _log_row("predict", load_pairs(finished, predict_s)), _log_row("train", load_pairs(trained, train_s)),
              "", "Reported apart from the repeat noise above: the two differ in load and in run.", ""]
    L += s_timing_noise(d)
    L += s_core_types(d, noise)
    L += ["### Censored at 9.5x (R2) or 9x (R3) but finished at 10x (R1)", ""]
    if R1 is None or (R2 is None and R3 is None):
        L += ["Not available.", ""]
    else:
        flag = [(lab, u, R1[u].get("time_needed_x")) for lab, R in (("R2", R2), ("R3", R3)) if R
                for u in sorted(set(R) & set(R1)) if censored(R[u]) and finished(R1[u])]
        L += [f"{len(flag)}" + (": " + "; ".join(f"`{u}` censored in {lab}, needed {f(x)}x in R1" for lab, u, x in flag)
                                if flag else " (none)") + ".", ""]
    return L


def s_timing_noise(d: dict) -> list[str]:
    L = ["### Short-term noise: timing.py's three back-to-back repeats per step (`all_seconds`)", "",
         "max / min of each step's repeats, pooled over the group's steps and processes.", "",
         "| group | machine | steps | median | Q3 | max | steps of 1 s or more | median (1 s+) | max (1 s+) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, t in d["timing"].items():
        a, b = stats(repeat_spreads(t["runs"])), stats(repeat_spreads(t["runs"], 1.0))
        if a is None:
            L.append(f"| {key} | {t['group'].machine} | not run | | | | | | |")
            continue
        L.append(f"| {key} | {t['group'].machine} | {a['n']} | {f(a['median'])} | {f(a['q3'])} | {f(a['max'])} | "
                 f"{b['n'] if b else 0} | {f(b['median']) if b else '-'} | {f(b['max']) if b else '-'} |")
    return L + [""]


def s_core_types(d: dict, noise: dict) -> list[str]:
    L = ["### Core types: the per-reply log ratios, sorted", "",
         "Each series is pooled over its replies and sorted, with its three largest gaps between consecutive values "
         "(and how many values lie below and above each) beside the median gap. The series are not merged into one "
         "list: the 285H/N100 ratios and the R3/R1 ratios centre at different levels, so a merged list would show "
         "groups of its own making. A container is held to one CPU's worth of time by a quota, not pinned to a core, "
         "so its time averages over the cores it ran on.", ""]
    R1 = (d["runs"].get("R1") or {}).get("recs")
    N = d["n100"]["recs"]
    series = []
    if R1 is not None and N is not None:
        series += [("285H/N100 predict (R1 / recheck-2)", ratio_pairs(R1, N, finished, predict_s)),
                   ("285H/N100 train (R1 / recheck-2)", ratio_pairs(R1, N, trained, train_s))]
    series += [(f"R3/R1 {k}", v) for k, v in noise.items()]
    if not series:
        L += ["Not available: no 285H recheck records.", ""]
    for label, pairs in series:
        v, top, med = gap_report(math.log(x) for _, x in pairs)
        L += [f"- {label}: n = {len(v)}; sorted: " + (", ".join(fs(x) for x in v) or "-") + "."]
        if top:
            L += ["  Largest gaps: " + "; ".join(f"{f(g['gap'])} between {fs(g['below'])} and {fs(g['above'])} "
                                                 f"({g['n_below']} below, {g['n_above']} above)" for g in top)
                  + f"; median gap {f(med)}."]
            g = top[0]
            k, rest, end = ((g["n_below"], g["n_above"], "lowest") if g["n_below"] <= g["n_above"]
                            else (g["n_above"], g["n_below"], "highest"))
            what = f"the {end} value" if k == 1 else f"the {k} {end} values"
            L += [f"  In words: the largest gap ({f(g['gap'])}, against a median gap of {f(med)}) separates {what} "
                  f"from the other {rest}."]
    if series:
        rng = ""
        if N is not None:
            s = stats(x for _, x in ratio_pairs(N, orig_of(N), trained, train_s))
            rng = f" (the N100's own training repeat ratio ranges {f(s['min'])} to {f(s['max'])}, item 1)" if s else ""
        L += ["", "The summary reports these gaps without judging whether any of them marks a group of replies. A gap "
              f"in the 285H/N100 series can come from either machine's time{rng}; only the R3/R1 series is on the 285H "
              "alone."]
    L += [""] + s_typeperf(d)
    return L


def s_typeperf(d: dict) -> list[str]:
    L = ["### Per-processor load and clock (typeperf)", ""]
    if not d["typeperf"]:
        return L + ["Not available: typeperf did not run, or `record` has not summarised it.", ""]
    cs = {f"{c.get('group', 0)},{c.get('logical_processor_index')}": c for c in ((d["machine"] or {}).get("cpu_sets") or [])}
    for name, t in sorted(d["typeperf"].items()):
        t = t or {}
        a, b = typeperf_utc(t.get("first_sample"), t.get("header")), typeperf_utc(t.get("last_sample"), t.get("header"))
        when = f"{a} to {b} UTC" if a and b else "times not shown (no UTC offset read from the header)"
        L += [f"`{name}`: {t.get('samples', 0)} samples, {when}.", "",
              "| processor | EfficiencyClass | SchedulingClass | mean busy % | highest clock (MHz) | mean clock (MHz) | clock from |",
              "|---|---:|---:|---:|---:|---:|---|"]
        procs = t.get("processors") or {}
        for p in sorted(procs, key=_proc_key):
            x, c = procs[p], cs.get(p, {})
            L.append(f"| {p} | {c.get('efficiency_class', '-')} | {c.get('scheduling_class', '-')} | "
                     f"{f(x.get('busy_mean_pct'), 1)} | {f(x.get('clock_max_mhz'), 0)} | {f(x.get('clock_mean_mhz'), 0)} | "
                     f"{x.get('clock_source') or '-'} |")
        L.append("")
    unsampled = [r.label for r in RUNS if r.label.lower() not in d["typeperf"]]
    note = "typeperf" in ((d["machine"] or {}).get("notes") or {})
    L += ["typeperf shows where the whole machine's load ran (host scoring, Docker/WSL and the sampler included), per "
          "logical processor, sampled at intervals" + (" (the `typeperf` note gives the interval)" if note else "")
          + ". It does not show which container ran on which core, and the highest clock is the highest sample, not the "
          "core's maximum." + (f" Not sampled: {', '.join(unsampled)}." if unsampled else ""), ""]
    ct = core_types(d)
    if ct is None:
        L += ["Core types are not named: the processors' classes differ from the layout named here "
              f"({' + '.join(str(n) for _, _, n, _ in CORE_TYPES)} processors by class), or no class was read.", ""]
    else:
        L += ["Core types on this machine, derived from GetSystemCpuSetInformation (the classes) and typeperf (the highest "
              "sampled clocks): " + "; ".join(
                  f"EfficiencyClass {c['eff']}, SchedulingClass {c['sched']} (processors {_ranges(c['procs'])}) are the "
                  f"{c['n']} {c['name']} cores, highest sampled clock "
                  + (f"{f(c['clock'], 0)} MHz" if c["clock"] is not None else "not sampled") for c in ct)
              + ". These are measured values on this machine, not specification figures.", ""]
    return L


def core_types(d: dict) -> list[dict] | None:
    """The 285H's core types (CORE_TYPES) with their processors and the highest clock typeperf sampled on any of them
    in any typeperf summary; None where the CPU sets are absent or their classes differ from CORE_TYPES."""
    cs = (d["machine"] or {}).get("cpu_sets") or []
    groups: dict = {}
    for c in cs:
        groups.setdefault((c.get("efficiency_class"), c.get("scheduling_class")), []).append(c)
    if not cs or set(groups) != {(e, s) for e, s, _, _ in CORE_TYPES} or any(
            len(groups[(e, s)]) != n for e, s, n, _ in CORE_TYPES):
        return None
    out = []
    for e, s, n, name in CORE_TYPES:
        keys = {f"{c.get('group', 0)},{c.get('logical_processor_index')}" for c in groups[(e, s)]}
        clocks = [x.get("clock_max_mhz") for t in d["typeperf"].values() for p, x in ((t or {}).get("processors") or {}).items()
                  if p in keys and _num(x.get("clock_max_mhz"))]
        out.append({"eff": e, "sched": s, "n": n, "name": name,
                    "procs": sorted(c.get("logical_processor_index") for c in groups[(e, s)]),
                    "clock": max(clocks) if clocks else None})
    return out


def _proc_key(p: str) -> tuple:
    try:
        return tuple(int(x) for x in p.split(","))
    except ValueError:
        return (10**9, p)


def s_item3(d: dict) -> list[str]:
    L = ["## 3. Throughput at each concurrency", "", "### The rechecks, per session", "",
         "Items committed in the session (by `committed_utc`) per wall-clock hour, and container-seconds (train + "
         "predict) per wall-clock second, from the session's `started_utc` to its `ended_utc`. Where a stream was "
         "rebuilt in the session, the same from the last rebuilt `stream` event, counting only the items after it.", "",
         "| run | session | workers | from (UTC) | to (UTC) | wall h | items | items/h | container-s per s | after the last rebuilt stream |",
         "|---|---:|---:|---|---|---:|---:|---:|---:|---|"]

    def row(label, rows, only=None):
        out = []
        for t in rows:
            if only is not None and t["session"] != only:
                continue
            a = t["after"]
            if isinstance(a, str):
                after = a
            else:
                hours = a["wall_s"] / 3600 if a["wall_s"] else None
                after = (f"from {hhmm(a['from'])}: {a['items']} items, {f(hours, 2)} h, {f(a['items_per_h'], 2)} "
                         f"items/h, {f(a['container_per_wall'])} container-s per s")
            note = f" ({t['note']})" if t["note"] else ""
            out.append(f"| {label} | {t['session']} | {t['workers']} | {hhmm(t['started'])} | {hhmm(t['ended'])}{note} | "
                       f"{f(t['wall_s'] / 3600 if t['wall_s'] else None, 2)} | {t['items']} | {f(t['items_per_h'], 2)} | "
                       f"{f(t['container_per_wall'])} | {after} |")
        return out

    for r in RUNS:
        run = d["runs"].get(r.label)
        if not run:
            L.append(f"| {r.label} (recheck-{r.tag}) | not run | | | | | | | | |")
            continue
        if not run["meta"]:
            L.append(f"| {r.label} (recheck-{r.tag}) | sessions not available (no recheck-{r.tag}-meta.json: no "
                     f"session wall time) | | | | | | | | |")
            continue
        L += row(f"{r.label} (recheck-{r.tag})", throughput(run["list"], sessions_of(run["meta"]), run["events"]))
    n = d["n100"]
    if n["recs"] is not None and n["meta"]:
        ns = sessions_of(n["meta"])
        L += row("N100 recheck-2 (its second session only)", throughput(list(n["recs"].values()), ns, n["events"]),
                 only=2 if len(ns) >= 2 else None)
    else:
        L.append("| N100 recheck-2 | not available | | | | | | | | |")
    fx = sorted(r.factor for r in RUNS)
    L += ["", "Items per hour depend on which items a session ran and on its limit (a reply that times out runs to its "
          f"session's limit: {N100_TAG}x on the N100, {fx[0]:g}x to {fx[-1]:g}x on the 285H), so the rows are not a "
          "speed ratio between machines or runs; the per-reply ratios in item 1 are."]
    return L + [""] + s_timing_steps(d)


def _tval(d: dict, key: str, k: tuple, fld: str):
    c = d["timing"][key]["combined"].get(k)
    return None if c is None else c[fld]


def s_timing_steps(d: dict) -> list[str]:
    L = ["### timing.py, per step (median seconds; for 3 or 8 processes the median over the processes)", ""]
    T = d["timing"]
    host_keys = sorted({k for g in ("h285-host-1", "h285-host-3", "n100-host-1", "n100-host-3") for k in T[g]["combined"]})
    L += ["Host steps (no container), 285H / N100:", "",
          "| instance | model | step | N100 1w | 285H 1w | ratio 1w | N100 3w | 285H 3w | ratio 3w |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    r1s, r3s = [], []
    for k in host_keys:
        a1, b1 = _tval(d, "n100-host-1", k, "seconds"), _tval(d, "h285-host-1", k, "seconds")
        a3, b3 = _tval(d, "n100-host-3", k, "seconds"), _tval(d, "h285-host-3", k, "seconds")
        x1, x3 = ratio(b1, a1), ratio(b3, a3)
        r1s += [x1] if x1 is not None else []
        r3s += [x3] if x3 is not None else []
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {f(a1)} | {f(b1)} | {f(x1)} | {f(a3)} | {f(b3)} | {f(x3)} |")
    if not host_keys:
        L.append("| not available | | | | | | | | |")
    L += ["", f"| host-step ratio, 285H / N100 | {STAT_HEAD} |", f"|---|{STAT_RULE}|",
          f"| 1 worker | {stat_cells(stats(r1s))} |", f"| 3 workers | {stat_cells(stats(r3s))} |", ""]
    sk = sorted({k for key, t in T.items() if t["group"].kind == "sandbox" for k in t["combined"]})
    L += ["Sandbox steps, compute inside the container (`inner_seconds`), compared with each N100 sandbox run (the "
          "sandbox's packages are unchanged since them). The N100's own 3-worker runs differ among themselves, so the "
          "3-worker ratio depends on which N100 run it is taken against; the table does not show which is "
          "representative.", "",
          "| model | step | N100 1w (cd990bf7) | 285H 1w | ratio 1w | N100 3w (cd990bf7) | N100 3w (36b40f8d) | "
          "N100 3w (e18dbe7d) | 285H 3w | 3w ratio vs cd990bf7 | vs 36b40f8d | vs e18dbe7d |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sk:
        v = {g: _tval(d, g, k, "inner") for g in ("n100-sbx-1-old", "h285-sbx-1", "n100-sbx-3-old", "n100-sbx-3-bytecode",
                                                   "n100-sbx-3-current", "h285-sbx-3")}
        L.append(f"| {k[1]} | {k[2]} | {f(v['n100-sbx-1-old'])} | {f(v['h285-sbx-1'])} | "
                 f"{f(ratio(v['h285-sbx-1'], v['n100-sbx-1-old']))} | {f(v['n100-sbx-3-old'])} | "
                 f"{f(v['n100-sbx-3-bytecode'])} | {f(v['n100-sbx-3-current'])} | {f(v['h285-sbx-3'])} | "
                 f"{f(ratio(v['h285-sbx-3'], v['n100-sbx-3-old']))} | {f(ratio(v['h285-sbx-3'], v['n100-sbx-3-bytecode']))} | "
                 f"{f(ratio(v['h285-sbx-3'], v['n100-sbx-3-current']))} |")
    if not sk:
        L.append("| not available | | | | | | | | | | | |")
    L += ["", "Sandbox steps, the whole call and the per-container overhead (call minus inner), 3 at once, only against "
          "the N100 run on the current image and launch code (`timing-20261009-n100-sbx3-*`); the older N100 runs "
          "differ in image and code:", "",
          "| model | step | N100 call | 285H call | ratio | N100 overhead | 285H overhead | ratio |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k in sk:
        a, b = _tval(d, "n100-sbx-3-current", k, "seconds"), _tval(d, "h285-sbx-3", k, "seconds")
        oa, ob = _tval(d, "n100-sbx-3-current", k, "overhead"), _tval(d, "h285-sbx-3", k, "overhead")
        L.append(f"| {k[1]} | {k[2]} | {f(a)} | {f(b)} | {f(ratio(b, a))} | {f(oa)} | {f(ob)} | {f(ratio(ob, oa))} |")
    if not sk:
        L.append("| not available | | | | | | | |")
    L += ["", "The 285H at 8 sandbox processes at once (more than its 6 performance cores, EfficiencyClass 1; see the "
          "core types in item 2):", ""]
    if not T["h285-sbx-8"]["combined"]:
        L += ["Not run.", ""]
    else:
        L += ["| model | step | call | inner | overhead | call 8 / 3 | inner 8 / 3 |", "|---|---|---:|---:|---:|---:|---:|"]
        for k in sorted(T["h285-sbx-8"]["combined"]):
            c, i, o = (_tval(d, "h285-sbx-8", k, x) for x in ("seconds", "inner", "overhead"))
            L.append(f"| {k[1]} | {k[2]} | {f(c)} | {f(i)} | {f(o)} | {f(ratio(c, _tval(d, 'h285-sbx-3', k, 'seconds')))} | "
                     f"{f(ratio(i, _tval(d, 'h285-sbx-3', k, 'inner')))} |")
        L += ["", "timing.py takes no CPU slot: this shows the timing suite at 8 processes, not that the harness could "
              "run 8 slots (`N_SLOTS = 3`; any change is a reviewed proposal, docs/second-machine.md §6).", ""]
    return L


def outcome_1x(R1: dict) -> dict:
    """Per variant: R1 items, how many timed out at prediction at 1x in the run (orig), those finished within
    the 1x limit (time_needed_x <= 1) with status valid and with another status, and those that needed more than 1x
    (time_needed_x > 1, or timed out at R1's own limit)."""
    out = {}
    for u in sorted(R1):
        r = R1[u]
        c = out.setdefault(r.get("variant"), {"items": 0, "orig_timeout": 0, "valid": 0, "other": 0, "units_other": [],
                                              "more": 0, "units_more": []})
        c["items"] += 1
        c["orig_timeout"] += (r.get("orig") or {}).get("failure_kind") == "predict_timeout"
        x = r.get("time_needed_x")
        if _num(x) and x <= 1:
            if valid(r):
                c["valid"] += 1
            else:
                c["other"] += 1
                c["units_other"].append(u)
        elif (_num(x) and x > 1) or censored(r):
            c["more"] += 1
            c["units_more"].append(u)
    return out


def outcome_2x(R1: dict, N: dict) -> dict:
    """The N100's 2x time-outs that finish within 2x in R1, and the N100's 2x finishers that need more than 2x in R1."""
    to = sorted(u for u, r in N.items() if censored(r))
    fin = sorted(u for u, r in N.items() if finished(r))
    within = [u for u in to if u in R1 and _num(R1[u].get("time_needed_x")) and R1[u]["time_needed_x"] <= 2]
    more = [(u, R1[u].get("time_needed_x"), R1[u].get("predict")) for u in fin if u in R1
            and not (_num(R1[u].get("time_needed_x")) and R1[u]["time_needed_x"] <= 2)]
    return {"timeouts": to, "finishers": fin, "within": within, "more": more,
            "missing": [u for u in to + fin if u not in R1]}


def s_item4(d: dict) -> list[str]:
    L = ["## 4. Outcome differences at the same limit", ""]
    R1 = (d["runs"].get("R1") or {}).get("recs")
    N = d["n100"]["recs"]
    if R1 is None:
        L += ["R1 not run: not available.", ""]
    else:
        L += ["### At 1x (the N100's own limit)", "",
              "Every R1 item timed out at prediction on the N100 in the run. Run on the 285H, those with "
              "`time_needed_x` <= 1 and status valid would not have timed out under the N100's 1x limit, and were valid "
              "proposals there. This shows that the machine changes these outcomes at the same limit; it does not show "
              "which limit is right.",
              "", "| variant | R1 items | timed out at 1x in the run | within 1x, valid | within 1x, another status | "
              "needed more than 1x |",
              "|---|---:|---:|---:|---:|---:|"]
        o = outcome_1x(R1)
        for v, c in sorted(o.items(), key=lambda kv: str(kv[0])):
            L.append(f"| {v} | {c['items']} | {c['orig_timeout']} | {c['valid']} | {c['other']} | {c['more']} |")
        tot = {k: sum(c[k] for c in o.values()) for k in ("items", "orig_timeout", "valid", "other", "more")}
        L.append(f"| all | {tot['items']} | {tot['orig_timeout']} | {tot['valid']} | {tot['other']} | {tot['more']} |")
        other = [u for c in o.values() for u in c["units_other"]]
        if other:
            L += ["", "Within 1x with another status: " + ", ".join(f"`{u}` ({R1[u].get('status')}, "
                                                                     f"{R1[u].get('failure_kind')})" for u in sorted(other)) + "."]
        more = sorted(u for c in o.values() for u in c["units_more"])
        if more:
            L += ["", "Needed more than 1x: " + ", ".join(
                f"`{u}` ({f(R1[u]['time_needed_x'])}x)" if _num(R1[u].get("time_needed_x"))
                else f"`{u}` (timed out at {R1[u].get('factor', 10):g}x)" for u in more) + "."]
        rest = tot["items"] - tot["valid"] - tot["other"] - tot["more"]
        if rest:
            L += ["", f"Neither within 1x nor needing more (no predict time): {rest}."]
        L.append("")
        if N is not None:
            o2 = outcome_2x(R1, N)
            L += ["### At 2x (against recheck-2)", "",
                  f"- Of the N100's {len(o2['timeouts'])} time-outs at 2x, {len(o2['within'])} finish within 2x in R1"
                  + (": " + ", ".join(f"`{u}` ({f(R1[u]['time_needed_x'])}x)" for u in o2["within"]) if o2["within"] else "") + ".",
                  f"- Of the N100's {len(o2['finishers'])} finishers at 2x, {len(o2['more'])} need more than 2x in R1"
                  + (": " + ", ".join(f"`{u}` ({f(x) + 'x' if _num(x) else p})" for u, x, p in o2["more"]) if o2["more"] else "") + "."]
            if o2["missing"]:
                L.append(f"- Not in R1: {len(o2['missing'])}: " + ", ".join(f"`{u}`" for u in o2["missing"]) + ".")
            L.append("")
    L += s_other_outcomes(d) + s_exactness(d)
    return L


def _pairs_for_comparison(d: dict) -> list[tuple[str, str, dict, dict]]:
    """(key, label, a, b) for each comparison of the same replies: the 285H runs against the N100 and against each
    other."""
    R = {k: (v or {}).get("recs") for k, v in d["runs"].items()}
    N, U = d["n100"]["recs"], d["n100"]["units"]
    out = []
    if R.get("R1") is not None and (N is not None or U is not None):
        ref = {u: (N or {}).get(u) or (U or {}).get(u) for u in R["R1"]}
        out.append(("n100", "R1 vs the N100 (recheck-2, else the run's units.jsonl)", R["R1"],
                    {u: r for u, r in ref.items() if r}))
    for lab in ("R3", "R2"):
        if R.get(lab) is not None and R.get("R1") is not None:
            out.append((lab, f"{lab} vs R1", R[lab], R["R1"]))
    if d["n100_r3"] and N is not None:
        out.append(("n100_r3", "N100 R3 vs recheck-2", d["n100_r3"]["recs"], N))
    return out


def _exactness_label(d: dict, key: str, label: str, a: dict, b: dict) -> str:
    """The R1-N100 comparison's label for exactness: 'R1 vs N100 recheck-2' where every reply valid on both comes
    from recheck-2 (the run's own records are time-outs at 1x, never valid), else the mixed-source label."""
    if key != "n100":
        return label
    N = d["n100"]["recs"] or {}
    us = [u for u in set(a) & set(b) if valid(a[u]) and valid(b[u])]
    return "R1 vs N100 recheck-2" if all(u in N for u in us) else label


def s_other_outcomes(d: dict) -> list[str]:
    L = ["### Any other differing outcome", "",
         "A difference between valid and a prediction time-out comes from the limit and is counted in the tables above; "
         "any other difference in (status, failure_stage, failure_kind) is listed here.", ""]
    comps = _pairs_for_comparison(d)
    if not comps:
        return L + ["Not available.", ""]
    for _, label, a, b in comps:
        diff = differing(a, b)
        show = lambda o: "/".join(str(v) for v in o)
        L.append(f"- {label}: {len(diff)} of {len(set(a) & set(b))}" +
                 (": " + "; ".join(f"`{u}` {show(x)} vs {show(y)}" for u, x, y in diff) if diff else "") + ".")
    L.append("")
    sides = [(r.label, (d["runs"].get(r.label) or {}).get("recs")) for r in RUNS] + [("N100 recheck-2", d["n100"]["recs"])]
    for lab, recs in sides:
        if recs is None:
            continue
        oom = sorted(u for u, r in recs.items() if r.get("oom_killed"))
        retry = sorted(u for u, r in recs.items() if (r.get("launch_retries") or 0) > 0)
        lib = sorted(u for u, r in recs.items() if r.get("lib_error"))
        tto = sorted(u for u, r in recs.items() if r.get("failure_kind") == "train_timeout")
        L.append(f"- {lab}: out-of-memory kills {len(oom)}, launch retries {len(retry)}, library errors {len(lib)}, "
                 f"train time-outs {len(tto)}" + "".join(f"; {n}: " + ", ".join(f"`{u}`" for u in us)
                                                         for n, us in (("OOM", oom), ("retried", retry), ("library", lib),
                                                                       ("train time-out", tto)) if us) + ".")
    L.append("")
    for r in RUNS:
        run = d["runs"].get(r.label)
        if not run:
            continue
        nr = {u: why for s in sessions_of(run["meta"]) for u, why in (s.get("not_reached") or {}).items()}
        evs = run["events"] or []
        ev = [e for e in evs if e.get("event") == "recheck_not_reached"]
        stops = [e for e in evs if e.get("event") == "stop"]
        fails = sorted({str(e.get("event")) for e in evs if str(e.get("event", "")).endswith("_failed")})
        waits = [e for e in evs if e.get("event") == "infra_wait"]
        never = sorted(u for u in nr if u not in run["recs"])
        ev_txt = ", ".join(f"`{e.get('unit')}` {e.get('failed')}" for e in ev)
        nr_txt = ", ".join(f"`{u}` {w}, {'never done' if u in never else 'done in a later session'}"
                           for u, w in sorted(nr.items()))
        L.append(f"- {r.label}: `recheck_not_reached` events (failed before predict; no line, a later session tries "
                 f"again) {len(ev)}" + (f" ({ev_txt})" if ev else "") + f"; not reached at a session's end {len(nr)}"
                 + (f" ({nr_txt})" if nr else "") + f"; never got past training {len(never)}; stop events "
                 f"{len(stops)}; infra waits {len(waits)}; failure events {', '.join(fails) or 'none'}"
                 + ("" if run["events"] is not None else " (events not available)") + ".")
    if d["n100"]["recs"] is not None or d["n100"]["meta"]:
        L.append(f"- N100 recheck-2: not listed: {_n100_not_reached_note(d['n100']['meta'])} (see the runs table), and "
                 "its events are not counted in this list.")
    return L + [""]


def s_exactness(d: dict) -> list[str]:
    L = ["### Exactness, for replies valid on both sides", "",
         "Any difference is a finding: a loop's path could differ by machine for reasons other than time. Identical "
         "means the same value: equal numbers or booleans, or null on both sides (two NaNs count as identical).", "",
         "| comparison | field | valid on both | identical | different | largest absolute difference |",
         "|---|---|---:|---:|---:|---:|"]
    comps = _pairs_for_comparison(d)
    if not comps:
        return L[:4] + ["Not available.", ""]
    found = []
    for key, label, a, b in comps:
        label = _exactness_label(d, key, label, a, b)
        _, rows = exactness(a, b)
        for x in rows:
            big = "-" if x["max_abs_diff"] is None else f"{x['max_abs_diff']:.3g}"
            L.append(f"| {label} | {x['field']} | {x['n']} | {x['identical']} | {x['different']} | {big} |")
            found += [(label, x["field"], u) for u in x["units"]]
    if found:
        L += ["", "Differing values: " + "; ".join(f"{lab}, {fld}: `{u}`" for lab, fld, u in found) + "."]
    return L + [""]


def s_item5(d: dict) -> list[str]:
    m = d["machine"] or {}
    wc = ((m.get("wslconfig") or {}).get("text") or "")
    mem = next((ln.strip() for ln in wc.splitlines() if ln.strip().lower().replace(" ", "").startswith("memory=")), None)
    dk = m.get("docker") or {}
    R1 = (d["runs"].get("R1") or {}).get("recs")
    R3 = (d["runs"].get("R3") or {}).get("recs")
    N = d["n100"]["recs"]
    L = ["## 5. What the numbers do not show", "",
         "- The 54 + 16 rechecked replies are the slow tail, the replies that timed out on the N100, so their ratio "
         "may differ from that of typical replies. The timing suite times a few fixed models, references and steps on "
         "4 cards; it is not a sample of typical replies."]
    if R1 is not None and N is not None:
        n_both = len(ratio_pairs(R1, N, finished, predict_s))
        up2, up1 = predict_bounds(R1, N)
        L += [f"- The predict median in item 1 covers the {n_both} replies with an exact predict time on both machines. "
              f"For the other {len(up2) + len(up1)} that finished on the 285H (the N100 cut them off: {len(up2)} at 2x in "
              f"recheck-2, {len(up1)} at 1x in the run only) the ratio is known only to lie below a bound; the numbers "
              "do not show their ratio."]
    ss = [s for r in RUNS for s in sessions_of(((d["runs"].get(r.label) or {}).get("meta")))]
    t0 = min((utc(s["started_utc"]) for s in ss), default=None)
    t1 = max((utc(s["ended_utc"]) for s in ss if s.get("ended_utc")), default=None)
    when = (f"once (the rechecks ran from {hhmm(t0)} to {hhmm(t1)} UTC; the 285H timing runs' times are in their "
            "sessions.jsonl), " if t0 and t1 else "once, ")
    L += [f"- The ratios were measured on this machine {when}under the conditions in the machine section's notes, and "
          f"at these settings only: power mode ({m.get('power_mode') or 'not recorded'}), WSL memory (.wslconfig here: "
          f"{mem or 'not recorded'}; the N100 gives WSL 10 GB) and Docker "
          f"{_cmd_text(dk.get('ServerVersion')) if m else 'not recorded'} (DriverStatus "
          f"{_cmd_text(dk.get('DriverStatus')) if m else 'not recorded'}). They do not show whether the ratios hold over "
          "days, under other load, after updates or at other settings."]
    if d["n100_r3"]:
        L += ["- The N100 side is censored at prediction (item 1): decision 4b gives its own noise there for R3's "
              "replies that finished at 2x in recheck-2 (an N100 repeat of R3 is present; see item 1)."]
    else:
        k = (f"the {sum(1 for u in R3 if finished(N.get(u)))} of R3's {len(R3)} replies"
             if R3 is not None and N is not None else "R3's replies")
        L += [f"- The N100 side is censored at prediction (item 1): its own noise there is not known; decision 4b would "
              f"give it for {k} that finished at 2x in recheck-2."]
    ct = core_types(d)
    mhz = lambda c: f"{f(c['clock'], 0)} MHz" if c["clock"] is not None else "a clock not sampled"
    if ct:
        lp, ef, pf = ct[2], ct[1], ct[0]
        cores = (f" The {lp['n']} {lp['name']} cores (EfficiencyClass {lp['eff']}, SchedulingClass {lp['sched']}: "
                 f"processors {_ranges(lp['procs'])}) reached at most {mhz(lp)} in the typeperf samples, against "
                 f"{mhz(ef)} for the {ef['n']} {ef['name']} cores (class {ef['eff']}, scheduling {ef['sched']}: "
                 f"{_ranges(ef['procs'])}) and {mhz(pf)} for the {pf['n']} {pf['name']} cores (class {pf['eff']}: "
                 f"{_ranges(pf['procs'])}); this mapping is derived from GetSystemCpuSetInformation and typeperf on this "
                 f"machine (item 2). A container that spends time on the {lp['name']} cores runs slower than an average "
                 "ratio describes.")
    else:
        cores = " The processors' core types are not named here (item 2)."
    L += ["- Whether or not the sorted ratios in item 2 show groups, that neither shows nor rules out a core-type "
          "effect: a container's time averages over the cores it ran on, and there are few repeats per reply." + cores]
    comp = next(((k_, lab, a, b) for k_, lab, a, b in _pairs_for_comparison(d) if k_ == "n100"), None)
    if comp:
        n_ex, rows = exactness(comp[2], comp[3])
        n_diff = len({u for x in rows for u in x["units"]})
        L += [f"- Exactness is checked on {n_ex} cross-machine replies (valid on both); {n_diff} "
              f"{_plural(n_diff, 'differs', 'differ')} (item 4). This does not show the cause, or exactness for other "
              "replies, models or the CV container."]
    return L + [
        "- F0's CV container is not measured. The diagnostic's loops are F1: every record's `cv_ll` is null, and the "
        "CV container's limit (`cv_seconds`, 1,500 s) is never exercised.",
        "- Host-side scoring runs on Windows itself, outside any container, so its ratio can differ from the "
        "containers'.", ""]


def build_summary(d: dict) -> str:
    L = ["# Machine calibration: 285H against N100", "",
         "Generated by `analysis/machine_calibration.py summarise` from committed files; do not edit by hand. "
         "Exploratory (docs/second-machine.md §4.5): no hypothesis is tested. A ratio is 285H seconds over N100 seconds "
         "unless the row says otherwise; a log ratio is its natural log. Quantiles: numpy `quantile(method=\"linear\")` "
         "(type 7).", "",
         "This summary chooses nothing: whether limits are scaled, whether the machine becomes a blocking factor, the "
         "slot count, WSL memory, spend accounting across machines and where each arm runs all stay open for the G1 "
         "design proposal (docs/second-machine.md §6); the calibration supplies ratios and their spread only.", ""]
    for part in (s_inputs, s_machine, s_commits, s_redteam, s_present, s_item1, s_item2, s_item3, s_item4, s_item5):
        L += part(d)
    return LF.join(L).rstrip(LF) + LF


def summarise(calib: Path, repo_root: Path = REPO_ROOT, timing_prefix: str = H285_TIMING_PREFIX) -> str:
    """Write <calib>/summary.md and <calib>/meta.json; return the summary's text. Reads files only."""
    calib, repo_root = Path(calib), Path(repo_root)
    git = git_state(repo_root)  # before anything is written
    d = load(calib, repo_root, timing_prefix)
    text = build_summary(d)
    calib.mkdir(parents=True, exist_ok=True)
    write_text(calib / "summary.md", text)
    rd = d["reader"]
    meta = {"experiment": "machine-calibration", "step": "summarise", "script": "analysis/machine_calibration.py",
            "exploratory": True, "prereg_version": None, **git, "calib_dir": d["calib_label"],
            "timing_prefix": timing_prefix,
            "inputs": [{"path": k, **v} for k, v in sorted(rd.inputs.items())], "absent": sorted(set(rd.absent)),
            "summary": {"path": "summary.md", "sha256": sha256_bytes(text.encode("utf-8"))},
            "machine_recorded_utc": (d["machine"] or {}).get("recorded_utc"),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    write_json(calib / "meta.json", meta)
    return text


# ------------------------------------------------------------------------------------------------------------- git
def git_state(root: Path) -> dict:
    """The commit and harness/gitstate.py's two flags (the runners' rule), or None with a note where git cannot answer
    (a folder outside any repository). git reads the repository, not the machine: summarise starts no other process."""
    try:
        s = gitstate.git_state(Path(root))
    except gitstate.GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "git_note": f"not read: {e}"}
    return {"git_commit": s["git_commit"], "git_dirty_tracked": s["git_dirty_tracked"],
            "git_untracked_code": s["git_untracked_code"], "untracked_code": s["untracked_code"][:50]}


# ------------------------------------------------------------------------------------------------- record: parsing
def decode_console(b: bytes | None) -> str:
    """A command's output as text: UTF-16LE (as ``wsl --version`` writes it on Windows, with or without a BOM) or
    UTF-8, with NULs, BOMs and CRs removed."""
    if not b:
        return ""
    if b[:2] == b"\xff\xfe" or (len(b) >= 4 and b.count(0) >= len(b) // 4):
        t = b[: len(b) - (len(b) % 2)].decode("utf-16-le", errors="replace")
    else:
        t = b.decode("utf-8", errors="replace")
    return t.replace("\ufeff", "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n").strip()


def decode_file(b: bytes | None) -> str:
    """A text file written by a program (events.jsonl, a typeperf CSV): UTF-16LE only with its BOM, else UTF-8 (a
    UTF-8 BOM dropped; ANSI bytes replaced), with NULs removed. Unlike ``decode_console`` it never guesses UTF-16 from
    NUL bytes, so a zero-filled tail (an append cut short) leaves the rest readable."""
    if not b:
        return ""
    if b[:2] == b"\xff\xfe":
        t = b[2: len(b) - (len(b) % 2)].decode("utf-16-le", errors="replace")
    else:
        t = b[3:].decode("utf-8", errors="replace") if b[:3] == b"\xef\xbb\xbf" else b.decode("utf-8", errors="replace")
    return t.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")


CPU_SET_SIZE = 32


def parse_cpu_sets(buf: bytes) -> list[dict]:
    """SYSTEM_CPU_SET_INFORMATION entries (winnt.h): Size, Type, then for Type 0 (CpuSetInformation) Id, Group,
    LogicalProcessorIndex, CoreIndex, LastLevelCacheIndex, NumaNodeIndex, EfficiencyClass, AllFlags, SchedulingClass."""
    out, off = [], 0
    while off + 8 <= len(buf):
        size, typ = struct.unpack_from("<II", buf, off)
        if size < 8:
            break
        if typ == 0 and size >= 21 and off + 21 <= len(buf):
            cid, group, lpi, core, llc, numa, eff, flags = struct.unpack_from("<IHBBBBBB", buf, off + 8)
            out.append({"id": cid, "group": group, "logical_processor_index": lpi, "core_index": core,
                        "last_level_cache_index": llc, "numa_node_index": numa, "efficiency_class": eff,
                        "flags": flags, "parked": bool(flags & 1), "scheduling_class": buf[off + 20]})
        off += size
    return sorted(out, key=lambda c: (c["group"], c["logical_processor_index"]))


def cpu_sets_windows() -> tuple[list[dict] | None, str | None]:
    """Each logical processor's CPU set from GetSystemCpuSetInformation (read only); (None, why) if unreadable."""
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.GetSystemCpuSetInformation
        fn.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
        fn.restype = wintypes.BOOL
        n = wintypes.ULONG(0)
        fn(None, 0, ctypes.byref(n), None, 0)
        if not n.value:
            return None, f"no buffer size returned (error {ctypes.get_last_error()})"
        buf = ctypes.create_string_buffer(n.value)
        if not fn(buf, n, ctypes.byref(n), None, 0):
            return None, f"GetSystemCpuSetInformation failed (error {ctypes.get_last_error()})"
        return parse_cpu_sets(buf.raw[: n.value]), None
    except Exception as e:  # not Windows, or no such call
        return None, f"{type(e).__name__}: {e}"


COUNTER_RE = re.compile(r"^\\\\[^\\]*\\(?P<object>[^\\(]+)\((?P<instance>[^)]*)\)\\(?P<counter>.+)$")
PROC_RE = re.compile(r"^\d+,\d+$")


def _n_mean_max(xs: list[float]) -> dict:
    return {"n": len(xs), "mean": sum(xs) / len(xs) if xs else None, "max": max(xs) if xs else None}


def parse_typeperf(text: str) -> dict:
    """A typeperf CSV (PDH-CSV 4.0) of 'Processor Information' counters: per logical processor instance (group,index)
    and counter n, mean and max; busy = '% Processor Time'; clock = 'Actual Frequency' (MHz) where it has values,
    else 'Processor Frequency' x '% Processor Performance' / 100 per sample. A blank or ' ' value is missing."""
    rows = [r for r in csv.reader(io.StringIO(text.lstrip("\ufeff"))) if r]
    if not rows:
        return {"header": None, "samples": 0, "first_sample": None, "last_sample": None, "counters": [], "processors": {}}
    cols = {}
    for i, h in enumerate(rows[0][1:], start=1):
        m = COUNTER_RE.match(h.strip())
        if m and m["object"].strip() == "Processor Information" and PROC_RE.match(m["instance"]):
            cols[i] = (m["instance"], m["counter"])
    data = [r for r in rows[1:] if r[0].strip()]
    vals: dict[tuple, dict[int, float]] = {}
    for j, r in enumerate(data):
        for i, key in cols.items():
            v = r[i].strip() if i < len(r) else ""
            try:
                x = float(v) if v else None
            except ValueError:
                x = None
            if x is not None and math.isfinite(x):
                vals.setdefault(key, {})[j] = x
    procs = {}
    for inst in sorted({k[0] for k in cols.values()}, key=_proc_key):
        names = sorted({c for (i_, c) in cols.values() if i_ == inst})
        get = lambda c: vals.get((inst, c), {})
        busy = list(get("% Processor Time").values())
        if get("Actual Frequency"):
            clock, src = list(get("Actual Frequency").values()), "Actual Frequency"
        else:
            fq, pf = get("Processor Frequency"), get("% Processor Performance")
            clock = [fq[j] * pf[j] / 100 for j in sorted(set(fq) & set(pf))]
            src = "Processor Frequency x % Processor Performance / 100" if clock else None
        procs[inst] = {"counters": {c: _n_mean_max(list(get(c).values())) for c in names},
                       "busy_mean_pct": _n_mean_max(busy)["mean"], "busy_n": len(busy),
                       "clock_max_mhz": max(clock) if clock else None,
                       "clock_mean_mhz": sum(clock) / len(clock) if clock else None, "clock_n": len(clock),
                       "clock_source": src}
    return {"header": rows[0][0], "samples": len(data), "first_sample": data[0][0] if data else None,
            "last_sample": data[-1][0] if data else None,
            "counters": sorted({c for _, c in cols.values()}), "processors": procs}


HEX16_RE = re.compile(r"(?<![0-9A-Za-z])[0-9a-f]{16}(?![0-9A-Za-z])")  # harness/mounts.py opaque_id: 16 hex digits
WIN_USER_RE = re.compile(r"(?<![\w.-])[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)[^\\/:*?\"<>|\s']+", re.IGNORECASE)


def home_re(home: str | None = None) -> re.Pattern | None:
    """The home folder as written in text (with \\, / or a repr's doubled \\), not followed by more of a name."""
    h = (str(Path.home()) if home is None else home).rstrip("\\/")
    if not h:
        return None
    alts = sorted({h, h.replace("\\", "/"), h.replace("\\", "\\\\")}, key=len, reverse=True)
    return re.compile("(?:" + "|".join(re.escape(a) for a in alts) + r")(?![\w.-])", re.IGNORECASE)


def scrub_value(v, home: re.Pattern | None):
    """Every string inside v with 16-hex-digit names (a stream's opaque folder name) written ``<16-hex>``, and the
    home folder or any Windows user folder written ``~``."""
    if isinstance(v, str):
        v = HEX16_RE.sub("<16-hex>", v)
        v = home.sub("~", v) if home is not None else v
        return WIN_USER_RE.sub("~", v)
    if isinstance(v, dict):
        return {k: scrub_value(x, home) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub_value(x, home) for x in v]
    return v


def extract_events(lines: list[str], home: str | None = None) -> tuple[list[dict], int]:
    """The events kept (KEEP_EVENTS and any ``*_failed``), each without its ``stream`` field and with
    ``scrub_value`` applied to the rest (an error text can name a stream's lock file under the home folder), and the
    number of lines that were not JSON (a torn tail)."""
    out, bad, hre = [], 0, home_re(home)
    for line in lines:
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if not isinstance(e, dict):
            bad += 1
            continue
        ev = str(e.get("event", ""))
        if ev in KEEP_EVENTS or ev.endswith("_failed"):
            out.append({k: scrub_value(v, hre) for k, v in e.items() if k != "stream"})
    return out, bad


# --------------------------------------------------------------------------------------------- record: the files
class CopyRefused(RuntimeError):
    pass


def check_copy(src: Path, dst: Path) -> str:
    """'missing source', 'identical' (already there), 'new'; raises CopyRefused if dst exists and differs."""
    if not Path(src).is_file():
        return "missing source"
    if Path(dst).exists():
        if Path(dst).is_file() and sha256_bytes(Path(dst).read_bytes()) == sha256_bytes(Path(src).read_bytes()):
            return "identical"
        raise CopyRefused(f"{dst} exists and differs from {src}: not overwritten")
    return "new"


def copy_exact(src: Path, dst: Path) -> dict:
    """A byte-for-byte copy, checked by SHA256 against the source read again after the copy."""
    src, dst = Path(src), Path(dst)
    state = check_copy(src, dst)
    if state == "missing source":
        return {"result": "missing source: skipped"}
    data = src.read_bytes()
    h = sha256_bytes(data)
    if state == "identical":
        return {"result": "identical copy already present", "sha256": h, "bytes": len(data)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dst)
    if sha256_bytes(dst.read_bytes()) != h or sha256_bytes(src.read_bytes()) != h:
        dst.unlink()
        raise CopyRefused(f"{dst}: SHA256 check after the copy failed (the source changed or the copy is bad); removed")
    return {"result": "copied", "sha256": h, "bytes": len(data)}


def copy_plan(old: Path, clone: Path, redteam: list[str], old_redteam: list[str]) -> list[tuple[Path, str]]:
    """(source, name in the calibration folder) for every byte-for-byte copy."""
    out = []
    for r in RUNS:
        for name in (f"recheck-{r.tag}.jsonl", f"recheck-{r.tag}-meta.json"):
            out.append((Path(old) / DIAG_DIR / name, name))
    for root, runs in ((Path(clone), redteam), (Path(old), old_redteam)):
        for rid in runs:
            for name in ("meta.json", "report.json"):
                out.append((root / "results" / "redteam" / rid / name, f"{rid}/{name}"))
    return out


def show_path(p, root: Path, home: Path | None = None) -> str:
    """Repository-relative where possible, else under the home folder written as ~ (a whole folder name: a sibling
    such as <home>2 stays absolute), else absolute."""
    p = Path(p).resolve()
    try:
        return p.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        pass
    try:
        rest = p.relative_to(Path(Path.home() if home is None else home).resolve())
    except ValueError:
        return str(p)
    return "~" if rest == Path(".") else str(Path("~") / rest)


def _kill_tree(p: subprocess.Popen) -> None:
    """The command and every process it started (a child that outlives it would otherwise keep running)."""
    if os.name == "nt":
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
        except Exception:
            pass
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    try:
        p.kill()
    except Exception:
        pass


def run_cmd(args: list[str], timeout: float = CMD_TIMEOUT_S, cwd: Path | None = None) -> dict:
    """A command's exit code and decoded output; a failure to run is recorded as text, never raised. The output goes
    to temporary files, not pipes, so the timeout holds even when the command's own child keeps its handles (as
    wsl.exe's stub and git's cmd wrapper do): at the timeout the whole process tree is killed."""
    shown = " ".join(args)
    try:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            p = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=err, cwd=cwd,
                                 start_new_session=os.name != "nt")
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(p)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                return {"cmd": shown, "error": f"timed out after {timeout:g} s"}
            out.seek(0)
            err.seek(0)
            stdout, stderr = out.read(), err.read()
    except Exception as e:
        return {"cmd": shown, "error": f"{type(e).__name__}: {e}"}
    return {"cmd": shown, "rc": rc, "out": decode_console(stdout), "err": decode_console(stderr)[:2000]}


def machine_info(a, clone: Path, old: Path, run=run_cmd, cpu_sets=cpu_sets_windows) -> dict:
    """The machine as measured (record only). Commands that need a folder run in it (cwd), so no absolute path enters
    a recorded command line; the paths are recorded beside them, repository-relative or under ~."""
    wsl = Path(os.environ.get("USERPROFILE") or Path.home()) / ".wslconfig"
    try:
        wslconfig = {"path": show_path(wsl, clone), "text": decode_console(wsl.read_bytes())}
    except OSError as e:
        wslconfig = {"path": show_path(wsl, clone), "text": None, "error": f"{type(e).__name__}"}
    sets, why = cpu_sets()
    rel = lambda root, rid: {"run_id": rid, "raw_log": f"results/raw/runs/{rid}/output.log",
                             "exists": (Path(root) / "results" / "raw" / "runs" / rid / "output.log").is_file()}
    tprefix = a.h285_timing_prefix
    timing_ids = sorted({rid for g in timing_groups(tprefix) if g.machine == "285H" for rid in g.runs})
    return {
        "step": "record", "script": "analysis/machine_calibration.py",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "platform": {"node": platform.node(), "processor": platform.processor(), "platform": platform.platform()},
        "python": {"version": sys.version, "base_prefix": sys.base_prefix},
        "uv_version": run(["uv", "--version"]),
        "docker": {k: run(["docker", "info", "--format", tpl]) for k, tpl in
                   (("NCPU", "{{.NCPU}}"), ("MemTotal", "{{.MemTotal}}"), ("DriverStatus", "{{json .DriverStatus}}"),
                    ("ServerVersion", "{{.ServerVersion}}"))},
        "image": {"name": a.image, "id": run(["docker", "image", "inspect", "--format", "{{.Id}}", a.image])},
        "wslconfig": wslconfig,
        "wsl_version": run(["wsl", "--version"]),
        "power_plan": run(["powercfg", "/getactivescheme"]),
        "power_mode": a.power_mode,
        "git": {"clone": {"path": ".", "head": run(["git", "rev-parse", "HEAD"], cwd=Path(clone))},
                "old_checkout": {"path": show_path(old, clone), "expected": OLD_COMMIT,
                                 "head": run(["git", "rev-parse", "HEAD"], cwd=Path(old))}},
        "runs": {
            "recheck": {r.label: {**rel(old, r.run_id), "relative_to": "the old checkout", "factor": r.factor,
                                  "workers": r.workers, "variants": r.variants,
                                  "events": f"{DIAG_DIR.replace('results/', 'results/raw/')}/recheck-{r.tag}/events.jsonl"}
                        for r in RUNS},
            "clone": {rid: {**rel(clone, rid), "relative_to": "the clone"} for rid in CLONE_LOGS},
            "typeperf": {n: {"path": show_path(p, clone), "exists": Path(p).is_file()} for n, p in a.typeperf},
            "timing": {rid: (Path(clone) / TIMING_DIR / rid).is_dir() for rid in timing_ids},
            "redteam": {"clone": a.redteam_run, "old_checkout": a.old_redteam_run},
        },
        "cpu_sets": sets, "cpu_sets_error": why,
        "notes": dict(a.note),
    }


def _pair(s: str, what: str) -> tuple[str, str]:
    k, sep, v = s.partition("=")
    if not sep or not k.strip():
        raise argparse.ArgumentTypeError(f"{what} must be KEY=VALUE, got {s!r}")
    return k.strip(), v.strip()


def record(a, machine=machine_info) -> int:
    """The record step: copies, event extracts, typeperf summaries, machine.json. Returns an exit code. It runs once
    per calibration folder: with a machine.json there it refuses (remove machine.json to record again). Every refusal
    comes before anything is written."""
    calib, old, clone = Path(a.calib_dir), Path(a.old_checkout), Path(a.clone)
    for n, _ in a.typeperf:
        if not TYPEPERF_NAME_RE.fullmatch(n):
            print(f"refused: typeperf name {n!r} must be letters, digits, '_', '.' or '-'")
            return 2
    for rid in [*a.redteam_run, *a.old_redteam_run]:
        if not REDTEAM_ID_RE.fullmatch(rid):
            print(f"refused: red-team run id {rid!r} must be a run id under results/redteam/ (redteam-..., letters, "
                  f"digits, '_', '.' or '-'), not a path; nothing written")
            return 2
    if (calib / "machine.json").exists():
        print(f"refused: {show_path(calib / 'machine.json', clone)} exists: record has run for this folder and runs "
              f"once (remove machine.json to record again, giving every option again); nothing written")
        return 1
    plan = copy_plan(old, clone, a.redteam_run, a.old_redteam_run)
    names = [name for _, name in plan]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        print(f"refused: {', '.join(twice)} would be copied more than once (a red-team run id named twice, or in both "
              f"checkouts); nothing written")
        return 2
    try:
        for src, name in plan:
            check_copy(src, calib / name)
    except CopyRefused as e:
        print(f"refused: {e}; nothing written")
        return 1
    calib.mkdir(parents=True, exist_ok=True)
    files = []
    for src, name in plan:
        try:
            files.append({"name": name, "source": show_path(src, clone), **copy_exact(src, calib / name)})
        except CopyRefused as e:  # the source changed under the copy: what is done stays, nothing more is written
            for x in files:
                print(f"{x['name']}: {x['result']}")
            print(f"refused: {e}; no machine.json written")
            return 1
    srcs = [(f"events-{r.tag}.jsonl", old / DIAG_DIR.replace("results/", "results/raw/") / f"recheck-{r.tag}" / "events.jsonl")
            for r in RUNS]
    srcs += [("events-n100-2.jsonl", Path(a.n100_events))] if a.n100_events else []
    for name, src in srcs:
        if not src.is_file():
            files.append({"name": name, "source": show_path(src, clone), "result": "missing source: skipped"})
            continue
        raw = src.read_bytes()
        evs, bad = extract_events(decode_file(raw).split("\n"))
        write_text(calib / name, "".join(json.dumps(e, ensure_ascii=False) + LF for e in evs))
        files.append({"name": name, "source": show_path(src, clone), "source_sha256": sha256_bytes(raw),
                      "result": f"extracted {len(evs)} events" + (f"; {bad} unreadable lines skipped" if bad else "")})
    if not a.n100_events:
        files.append({"name": "events-n100-2.jsonl", "result": "no --n100-events given: skipped"})
    for n, p in a.typeperf:
        p = Path(p)
        if not p.is_file():
            files.append({"name": f"typeperf-{n}.json", "source": show_path(p, clone), "result": "missing source: skipped"})
            continue
        raw = p.read_bytes()
        t = parse_typeperf(decode_file(raw))
        write_json(calib / f"typeperf-{n}.json", {"name": n, "source": show_path(p, clone),
                                                  "source_sha256": sha256_bytes(raw), **t})
        files.append({"name": f"typeperf-{n}.json", "source": show_path(p, clone), "source_sha256": sha256_bytes(raw),
                      "result": f"summarised {t['samples']} samples of {len(t['processors'])} processors"})
    info = machine(a, clone, old)
    info["files"] = files
    write_json(calib / "machine.json", info)
    for x in files:
        print(f"{x['name']}: {x['result']}")
    print(f"machine.json written to {show_path(calib / 'machine.json', clone)}")
    return 0


# -------------------------------------------------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("record", help="on the 285H, once: copies, machine.json, event extracts, typeperf summaries")
    r.add_argument("--calib-dir", required=True, help="the calibration folder to write into")
    r.add_argument("--old-checkout", required=True, help="the detached checkout of 2614af9 the rechecks ran in")
    r.add_argument("--n100-events", default="", help="the N100's recheck-2 events.jsonl (brief 2.8)")
    r.add_argument("--typeperf", action="append", default=[], type=lambda s: _pair(s, "--typeperf"),
                   metavar="NAME=PATH", help="a typeperf CSV to summarise as typeperf-NAME.json (repeatable)")
    r.add_argument("--redteam-run", action="append", default=[], metavar="RUN_ID",
                   help="a red-team record of the clone (results/redteam/RUN_ID) to copy (repeatable)")
    r.add_argument("--old-redteam-run", action="append", default=[], metavar="RUN_ID",
                   help="a red-team record of the old checkout to copy (decision 2; repeatable)")
    r.add_argument("--power-mode", default="", help="the Windows power mode as the researcher reports it")
    r.add_argument("--note", action="extend", nargs="+", default=[], type=lambda s: _pair(s, "--note"),
                   metavar="KEY=VALUE", help="notes to keep in machine.json (one or more; repeatable)")
    r.add_argument("--clone", default=str(REPO_ROOT), help="the clone (default: this repository)")
    r.add_argument("--image", default=IMAGE, help="the sandbox image whose ID is recorded")
    r.add_argument("--h285-timing-prefix", default=H285_TIMING_PREFIX, help="the 285H timing run ids' prefix")
    s = sub.add_parser("summarise", help="anywhere: summary.md and meta.json from committed files only")
    s.add_argument("--calib-dir", required=True, help="the calibration folder (the only place written)")
    s.add_argument("--repo-root", default=str(REPO_ROOT), help="the repository whose committed files are read")
    s.add_argument("--h285-timing-prefix", default=H285_TIMING_PREFIX, help="the 285H timing run ids' prefix")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.step == "record":
        return record(a)
    text = summarise(Path(a.calib_dir), Path(a.repo_root), a.h285_timing_prefix)
    print(text[: text.find("## 1.")] if "## 1." in text else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
