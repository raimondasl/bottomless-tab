"""A memory log for the 285H's trial loops (docs/h285-support-design.md §8): every 5 minutes, WSL's memory (the
private bytes of the ``vmmemWSL`` process, by Get-Process) and Windows' commit charge (``\\Memory\\Committed Bytes``,
``Commit Limit`` and ``% Committed Bytes In Use``, by one typeperf sample), appended to
``results/raw/memlog/<name>.csv``; then a summary of the file.

    uv run python -m bottomless.detach start --name memlog-<name> -- uv run python -m analysis.memlog run --name <name>
        [--interval 300] [--hours 72]
    uv run python -m analysis.memlog stop --name <name>       # the sampler exits within 5 s, after its current sample
    uv run python -m analysis.memlog summarise --name <name> [--wsl-memory-gib 20]

**Run.** One sample at the start, then one every ``--interval`` seconds (300), until ``--hours`` have passed (72) or
``results/raw/memlog/<name>.STOP`` appears (``stop``; a STOP file left from before is removed at the start, and
recorded). Each sample is one CSV line, appended and flushed, so a restart under the same name appends to the same
file; a failed query is recorded in the line's ``error`` column and the run goes on. One sampler per name (a lock
file, ``harness.records.take_lock``: a dead holder's lock is taken over). Read-only queries only: no Docker call, no
container, no key, no master seed. Detached under a name starting ``memlog-``, the sampler takes no CPU slot
(``harness.slots``: such launch records are not counted as ref-hpo workers); each sample costs two short processes.

**Summarise.** Reads the CSV only and writes ``results/memlog/<name>/summary.md``, ``summary.json`` and ``meta.json``
(the CSV's SHA256, the commit). Per measure: samples, peak (and when), median, the first and last hour's medians and
their difference, and the least-squares slope per hour over the whole log (descriptive: no interval, no test);
gaps longer than twice the interval; failed samples; with ``--wsl-memory-gib``, the peak's share of WSL's memory
setting. It says what it does not show: memory between samples, inside the WSL VM (which containers held it), and
anything after the last sample.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analysis import soak
from bottomless.seeds import REPO_ROOT

RAW_DIR = REPO_ROOT / "results" / "raw" / "memlog"
OUT_DIR = REPO_ROOT / "results" / "memlog"
INTERVAL_S, HOURS = 300, 72.0
STOP_POLL_S = 5.0
GIB = 2 ** 30
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
COLUMNS = ("utc", "interval_s", "vmmem_private_bytes", "vmmem_processes", "committed_bytes", "commit_limit_bytes",
           "commit_pct", "error")
# the queries behind Run B's memory readings (analysis/soak.py), so a log compares with its peaks
COMMIT_COUNTERS, PS, VMMEM_PS = soak.COMMIT_COUNTERS, soak.PS, soak.VMMEM_PS
COMMIT_KEYS = dict(zip((c.lower() for c in COMMIT_COUNTERS), ("committed_bytes", "commit_limit_bytes", "commit_pct")))
MEASURES = (("vmmem_gib", "WSL memory (vmmemWSL private bytes)", "GiB"),
            ("committed_gib", "Windows commit charge", "GiB"),
            ("commit_pct", "Windows commit charge, % of the commit limit", "%"))
HOUR = timedelta(hours=1)


def valid_name(s: str) -> bool:
    return bool(NAME_RE.fullmatch(str(s))) and ".." not in str(s)


def name_arg(s: str) -> str:
    if not valid_name(s):
        raise argparse.ArgumentTypeError(f"--name must be a file name ({NAME_RE.pattern}, no '..'), got {s!r}")
    return s


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


# one sample -------------------------------------------------------------------------------------------------------
def _num(x) -> float | None:
    try:
        v = float(str(x).strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_vmmem(text: str | None) -> tuple[int | None, int | None, str | None]:
    """Get-Process's JSON for vmmemWSL (one object, or a list of them): (the summed private bytes, the processes,
    None), or (None, None, why) when it cannot be read."""
    try:
        obj = json.loads(text) if text and text.strip() else None
    except ValueError:
        return None, None, "vmmem: not JSON"
    items = obj if isinstance(obj, list) else [obj] if isinstance(obj, dict) else []
    vals = [_num(x.get("PrivateMemorySize64")) for x in items if isinstance(x, dict)]
    if not vals or any(v is None for v in vals):
        return None, None, "vmmem: no PrivateMemorySize64"
    return int(sum(vals)), len(vals), None


def parse_commit(text: str | None) -> tuple[dict, str | None]:
    """A one-shot ``typeperf <COMMIT_COUNTERS> -sc 1`` (its CSV on stdout, read by ``soak.parse_typeperf_once``): the
    committed bytes, the commit limit and the % in use (any missing as None), and why something is missing."""
    got = soak.parse_typeperf_once(text)
    out = {k: got.get(c) for c, k in COMMIT_KEYS.items()}
    if not got:
        return out, "commit: no typeperf sample"
    missing = [k for k, v in out.items() if v is None]
    return out, f"commit: no {', '.join(missing)}" if missing else None


def run_cmd(args: list[str]) -> dict:
    return soak.mc.run_cmd(args)


def _text(c: dict) -> str | None:
    return soak._out(c)


def sample(query=run_cmd, interval_s: float = INTERVAL_S, clock=now_utc) -> dict:
    """One CSV row: the time, vmmemWSL's private bytes and process count, the commit charge, and what failed."""
    t = clock()
    vm_bytes, vm_n, e1 = parse_vmmem(_text(query([*PS, VMMEM_PS])))
    commit, e2 = parse_commit(_text(query(["typeperf", *COMMIT_COUNTERS, "-sc", "1"])))
    return {"utc": t.isoformat(), "interval_s": interval_s, "vmmem_private_bytes": vm_bytes, "vmmem_processes": vm_n,
            **commit, "error": "; ".join(e for e in (e1, e2) if e)}


def append_row(path: Path, row: dict) -> None:
    """One line, flushed (a new file gets the header first)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        if new:
            w.writerow(COLUMNS)
        w.writerow(["" if row.get(c) is None else row[c] for c in COLUMNS])
        fh.flush()


def run(name: str, interval_s: float = INTERVAL_S, hours: float = HOURS, raw: Path = RAW_DIR, query=run_cmd,
        wait=None, clock=now_utc) -> dict:
    """Sample until ``hours`` have passed or the STOP file appears; returns how it ended."""
    from harness import records

    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    path, stop, lock = raw / f"{name}.csv", raw / f"{name}.STOP", raw / f"{name}.lock"
    if not records.take_lock(lock, purpose="memlog", name=name):
        raise SystemExit(f"another memlog sampler holds {lock.name}: {records.lock_holder(lock)}")
    wait = wait or (lambda s: time.sleep(s))
    try:
        stale = stop.exists()
        if stale:
            stop.unlink()
        end = clock() + timedelta(hours=hours)
        n = 0
        while True:
            row = sample(query, interval_s, clock)
            if n == 0 and stale:
                row["error"] = "; ".join(x for x in (row["error"], "a STOP file from before was removed") if x)
            append_row(path, row)
            n += 1
            nxt = clock() + timedelta(seconds=interval_s)
            while True:
                if stop.exists():
                    return {"samples": n, "ended": "stop"}
                now = clock()
                if now >= end:
                    return {"samples": n, "ended": "hours"}
                if now >= nxt:
                    break
                wait(min(STOP_POLL_S, (min(nxt, end) - now).total_seconds()))
    finally:
        records.release_lock(lock)


# the summary ------------------------------------------------------------------------------------------------------
def read_rows(text: str) -> tuple[list[dict], int]:
    """The CSV's samples (time and the three measures, None where missing) and the count of unreadable rows."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    out, bad = [], 0
    for r in rows:
        try:
            t = datetime.fromisoformat(str(r.get("utc") or "").replace("Z", "+00:00"))
        except ValueError:
            bad += 1
            continue
        t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
        vm, cb, pct = _num(r.get("vmmem_private_bytes")), _num(r.get("committed_bytes")), _num(r.get("commit_pct"))
        lim = _num(r.get("commit_limit_bytes"))
        out.append({"t": t, "interval_s": _num(r.get("interval_s")), "error": (r.get("error") or "").strip(),
                    "vmmem_gib": vm / GIB if vm is not None else None,
                    "committed_gib": cb / GIB if cb is not None else None, "commit_pct": pct,
                    "commit_limit_gib": lim / GIB if lim is not None else None})
    return sorted(out, key=lambda s: s["t"]), bad


def slope_per_hour(points: list[tuple[datetime, float]]) -> float | None:
    """The least-squares slope of value on time, per hour (None below 3 points or with no spread in time)."""
    if len(points) < 3:
        return None
    t0 = points[0][0]
    xs = [(t - t0).total_seconds() / 3600.0 for t, _ in points]
    ys = [v for _, v in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return None if sxx == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def measure(samples: list[dict], key: str) -> dict | None:
    pts = [(s["t"], s[key]) for s in samples if s.get(key) is not None]
    if not pts:
        return None
    t0, t1 = pts[0][0], pts[-1][0]
    top = min(pts, key=lambda p: (-p[1], p[0]))  # the highest value, its earliest time
    first = [v for t, v in pts if t < t0 + HOUR]
    last = [v for t, v in pts if t > t1 - HOUR]
    out = {"n": len(pts), "peak": top[1], "peak_utc": top[0].isoformat(), "median": statistics.median(v for _, v in pts),
           "first": pts[0][1], "last": pts[-1][1],
           "first_hour_median": statistics.median(first), "last_hour_median": statistics.median(last),
           "first_hour_n": len(first), "last_hour_n": len(last), "slope_per_hour": slope_per_hour(pts)}
    out["last_minus_first_hour"] = out["last_hour_median"] - out["first_hour_median"]
    return out


def summarise_rows(samples: list[dict], bad_rows: int = 0, wsl_memory_gib: float | None = None) -> dict:
    if not samples:
        return {"samples": 0, "unreadable_rows": bad_rows}
    intervals = sorted({s["interval_s"] for s in samples if s["interval_s"]})
    interval = intervals[-1] if intervals else INTERVAL_S
    gaps = [{"from_utc": a["t"].isoformat(), "to_utc": b["t"].isoformat(),
             "minutes": round((b["t"] - a["t"]).total_seconds() / 60.0, 1)}
            for a, b in zip(samples, samples[1:]) if (b["t"] - a["t"]).total_seconds() > 2 * interval]
    out = {"samples": len(samples), "unreadable_rows": bad_rows, "first_utc": samples[0]["t"].isoformat(),
           "last_utc": samples[-1]["t"].isoformat(),
           "hours": (samples[-1]["t"] - samples[0]["t"]).total_seconds() / 3600.0, "interval_s": intervals,
           "gaps": gaps, "failed_samples": sum(bool(s["error"]) for s in samples),
           "errors": sorted({s["error"] for s in samples if s["error"]}),
           "commit_limit_gib": max((s["commit_limit_gib"] for s in samples if s["commit_limit_gib"]), default=None),
           "measures": {k: measure(samples, k) for k, _, _ in MEASURES}, "wsl_memory_gib": wsl_memory_gib}
    vm = out["measures"]["vmmem_gib"]
    out["vmmem_peak_share_of_wsl_memory"] = vm["peak"] / wsl_memory_gib if vm and wsl_memory_gib else None
    return out


def _f(x, d: int = 2, sign: bool = False) -> str:
    if x is None:
        return "-"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def render(name: str, s: dict, csv_rel: str, command: str) -> str:
    L = [f"# Memory log: {name}", "",
         "Generated by `analysis/memlog.py summarise` from the log's CSV; do not edit by hand. Descriptive: no "
         "hypothesis is tested, and no interval is computed.", "",
         f"- Command: `{command}`", f"- Source: `{csv_rel}` (gitignored; its SHA256 is in meta.json)."]
    if not s.get("samples"):
        return "\n".join(L + ["", f"No samples ({s.get('unreadable_rows', 0)} unreadable rows)."]) + "\n"
    L += [f"- {s['samples']} samples from {s['first_utc'][:19]} to {s['last_utc'][:19]} UTC ({s['hours']:.2f} h), "
          f"every {', '.join(f'{x:g}' for x in s['interval_s']) or '?'} s; {s['unreadable_rows']} unreadable row(s); "
          f"{s['failed_samples']} sample(s) with a failed query"
          + (f" ({'; '.join(s['errors'])})" if s["errors"] else "") + ".",
          f"- Gaps longer than twice the interval: "
          + ("; ".join(f"{g['from_utc'][:19]} to {g['to_utc'][:19]} ({g['minutes']} min)" for g in s["gaps"])
             or "none") + ".",
          f"- Commit limit: {_f(s['commit_limit_gib'])} GiB."
          + (f" WSL's memory setting (given): {s['wsl_memory_gib']:g} GiB; the WSL peak is "
             f"{100 * s['vmmem_peak_share_of_wsl_memory']:.1f}% of it." if s.get("vmmem_peak_share_of_wsl_memory")
             is not None else ""), "",
          "| measure | unit | samples | peak | peak at (UTC) | median | first hour median | last hour median | "
          "last - first hour | slope per hour |", "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for k, label, unit in MEASURES:
        m = s["measures"][k]
        if m is None:
            L.append(f"| {label} | {unit} | 0 | - | - | - | - | - | - | - |")
            continue
        L.append(f"| {label} | {unit} | {m['n']} | {_f(m['peak'])} | {m['peak_utc'][:19]} | {_f(m['median'])} | "
                 f"{_f(m['first_hour_median'])} | {_f(m['last_hour_median'])} | "
                 f"{_f(m['last_minus_first_hour'], 2, True)} | {_f(m['slope_per_hour'], 3, True)} |")
    L += ["", "The first and last hour are the samples within an hour of the first and of the last sample (they "
              "overlap in a log shorter than two hours). The slope is the least-squares line through every sample of "
              "the measure, per hour of the log.", "",
          "## What this does not show", "",
          "- Memory between samples: a peak shorter than the interval can be missed.",
          "- Which containers or processes inside WSL held the memory (vmmemWSL is the whole VM).",
          "- Anything after the last sample, or why memory moved (the loops' load is not joined here)."]
    return "\n".join(L) + "\n"


def git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "git_error": str(e)}
    return {k: g[k] for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}


def summarise(name: str, raw: Path = RAW_DIR, out_root: Path = OUT_DIR, wsl_memory_gib: float | None = None,
              command: str = "") -> dict:
    src = Path(raw) / f"{name}.csv"
    data = src.read_bytes()
    samples, bad = read_rows(data.decode("utf-8"))
    s = summarise_rows(samples, bad, wsl_memory_gib)
    try:
        rel = src.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = src.name
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    meta = {"experiment": "memlog", "name": name, "script": "analysis/memlog.py", "source": rel,
            "source_sha256": hashlib.sha256(data).hexdigest(), "source_bytes": len(data),
            "generated_utc": now_utc().isoformat(), "prereg_version": None, **git_info()}
    (out / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(render(name, s, rel, command), encoding="utf-8")
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--name", type=name_arg, required=True)
    p.add_argument("--interval", type=float, default=INTERVAL_S)
    p.add_argument("--hours", type=float, default=HOURS)
    sub.add_parser("stop").add_argument("--name", type=name_arg, required=True)
    p = sub.add_parser("summarise")
    p.add_argument("--name", type=name_arg, required=True)
    p.add_argument("--wsl-memory-gib", type=float, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not 10 <= a.interval <= 3600 or not 0 < a.hours <= 24 * 30:
            raise SystemExit("--interval is 10-3600 s and --hours at most 720")
        print(json.dumps(run(a.name, a.interval, a.hours)))
    elif a.cmd == "stop":
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        (RAW_DIR / f"{a.name}.STOP").write_text(now_utc().isoformat() + "\n", encoding="utf-8")
        print(f"wrote {a.name}.STOP; the sampler exits within {STOP_POLL_S:g} s")
    else:
        s = summarise(a.name, wsl_memory_gib=a.wsl_memory_gib,
                      command="uv run python -m analysis.memlog " + " ".join(argv if argv is not None else sys.argv[1:]))
        print(json.dumps({"samples": s.get("samples"), "out": f"results/memlog/{a.name}/"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
