r"""Run B of docs/h285-g1-runs.md §3: two hours under a heavy, fixed load on the 285H.

Each worker (a separate process) repeats one fixed unit back to back, on the data analysis/timing.py's
``time_sandbox`` builds (the first card, the public test key; no master seed): a train container fitting the prompt's
speed-line model, ``LGBMClassifier(n_estimators=1000, num_leaves=31, random_state=seed, n_jobs=1, verbose=-1)``, on
the 3,000 training rows, then a predict container on the card's 10^6-row sample. The seed is fixed, so every pass is
the same work and a slowdown over the run is the machine's.

- ``run``: the parent. It appends a start and an end record to results/raw/soak/<run_id>/sessions.jsonl, records the
  conditions at the session's start and end (``conditions-<session>-{start,end}.json``), starts typeperf every 60 s on
  each logical processor (``typeperf.csv``) and every 300 s on memory (``memory.csv``; a restart writes
  ``typeperf-<session>.csv`` and ``memory-<session>.csv``, so nothing is overwritten), starts the workers, waits for
  them and then stops the samplers. The deadline is the first session's start plus --minutes: a restart (same run id,
  workers, minutes and seed) continues to that deadline, and the summary reports the gap. It refuses while a session
  or worker of the run is live (each holds a lock file), while a sandbox container (``bl-*``) is still running (a
  session ended by an interrupt or ``detach stop`` leaves its last calls' containers running for a minute or two),
  once the deadline has passed, and while a STOP file exists. The run id is a folder name, never a path.
  A worker that dies is not restarted: the others go on, and the summary flags the bins with fewer workers. To restore
  the load (brief §3.2: restart with the same run id), create STOP, wait for the session to end, remove STOP and start
  ``run`` again with the same arguments; the summary reports the gap.
- ``worker``: one worker. It loops until the deadline or a ``STOP`` file in results/raw/soak/<run_id>/ (checked before
  each pass), appending one line per call to ``worker-<k>.jsonl``: UTC start and end, session, worker, pass, step,
  call seconds (around the sandbox call, host file I/O included), docker seconds and the compute seconds the entry
  point reports. A call that does not end ok is recorded as failed and the loop goes on after a 15 s pause.
- ``conditions``: one JSON: the power plan, the AC power-mode overlay (read-only registry query), .wslconfig,
  ``wsl --version``, battery, ``docker info``, the image ID, vmmemWSL's private bytes and the commit charge. Every
  command has a timeout, and a failure is recorded as text.
- ``summarise``: reads only results/raw/soak/<run_id>/ and the calibration's machine.json (core classes), and writes
  results/soak/<run_id>/summary.md (byte-identical on a rerun of the same inputs), bins.csv and meta.json. It starts
  no process except git (the commit and harness/gitstate.py's two flags). Bins flagged gap, in use or no calls are
  left out of the headline; the other flags (after the deadline, deadline inside, fewer workers) only inform. An
  exploratory section, outside the brief, sets the first session's first passes against the last hour. typeperf and
  memory samples are binned by their timestamps with the fractional seconds kept (a rate counter's value covers the
  interval before its timestamp; a memory sample is a reading at its timestamp).

    uv run python -m bottomless.detach start --name timing-heavy-h285 -- uv run python analysis/soak.py run --run-id heavy-YYYYMMDD-h285 --workers 6 --minutes 120
    uv run python analysis/soak.py conditions --out results/raw/soak/heavy-YYYYMMDD-h285/conditions-before.json
    uv run python analysis/soak.py summarise --run-id heavy-YYYYMMDD-h285 [--note in_use=HH:MM-HH:MM ...]

To stop early, create results/raw/soak/<run_id>/STOP: each worker ends after its current pass. The detach name starts
with ``timing-`` so the slot pool counts the job as a CPU user (harness/slots.py). Exploratory: no hypothesis is
tested. Quantiles are numpy's ``quantile(method="linear")``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analysis import machine_calibration as mc

REPO_ROOT = mc.REPO_ROOT
LF = mc.LF
RAW_DIR = "results/raw/soak"
OUT_DIR = "results/soak"
CALIB_DIR = "results/machine-calibration/calib-20261010-h285"

TYPEPERF_S, MEMORY_S = 60, 300
SAMPLER_MARGIN_S = 1800  # typeperf's own sample count runs this far past the deadline, so it ends even without the parent
STOP_GRACE_S = 30
WORKER_GRACE_S = 60
# the brief's counters and the calibration's (results/raw/typeperf/counters.txt), per logical processor
PROC_COUNTERS = ("% Processor Time", "% Processor Utility", "% Processor Performance", "Processor Frequency",
                 "Actual Frequency")
VMMEM_COUNTER = r"\Process(vmmemWSL)\Private Bytes"
COMMIT_COUNTERS = (r"\Memory\Committed Bytes", r"\Memory\Commit Limit", r"\Memory\% Committed Bytes In Use")
MEM_KEYS = {VMMEM_COUNTER.lower(): "vmmem", COMMIT_COUNTERS[0].lower(): "committed",
            COMMIT_COUNTERS[1].lower(): "limit", COMMIT_COUNTERS[2].lower(): "pct"}

N_PREDICT = 1_000_000  # time_sandbox's big sample: max(analysis.timing.ROWS)
TRAIN_SECONDS = 900.0  # generous limits: a cut-off call would spoil the measurement
PREDICT_TIMEOUT_S = 1800.0
FAIL_PAUSE_S = 15.0
MODEL = "LGBMClassifier(n_estimators=1000, num_leaves=31, random_state=seed, n_jobs=1, verbose=-1)"
TRAIN_PY = f"""
from lightgbm import LGBMClassifier


def fit(X, y, seed):
    return {MODEL}.fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
"""
STEPS = ("train", "predict")
INNER_KEY = {"train": "fit_seconds", "predict": "predict_seconds"}
# the bin flags that leave a bin out of the headline (brief §3.1: a gap, or the researcher's note); "after the
# deadline", "deadline inside" and "fewer workers" only inform (calls ending at or after the deadline are in neither
# window anyway)
EXCLUDE_FLAGS = ("gap", "in use", "no calls")
RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")  # a run id is a folder name, never a path
CONTAINER_PREFIX = "bl-"  # harness/sandbox.py's container names (name_prefix "bl")
BIN = timedelta(minutes=10)
FIRST_WINDOW, LAST_WINDOW = timedelta(minutes=10), timedelta(minutes=60)
N_BOOT, BOOT_SEED = 2000, 20261011
GIB = 2 ** 30
CLASS_NAMES = {(e, s): name for e, s, _, name in mc.CORE_TYPES}
CLASS_ORDER = tuple(name for *_, name in mc.CORE_TYPES)
GUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
PS = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
REG_OVERLAY = ["reg", "query", r"HKLM\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes", "/v",
               "ActiveOverlayAcPowerScheme"]
BATTERY_PS = ("Get-CimInstance Win32_Battery | Select-Object BatteryStatus,EstimatedChargeRemaining | "
              "ConvertTo-Json -Compress")
VMMEM_PS = ("Get-Process -Name vmmemWSL -ErrorAction Stop | Select-Object Id,PrivateMemorySize64 | "
            "ConvertTo-Json -Compress")


# ---------------------------------------------------------------------------------------------------- small helpers
def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def append_jsonl(path: Path, rec: dict) -> None:
    """One line, flushed and closed at once (a crash loses at most the line being written)."""
    with Path(path).open("a", encoding="utf-8", newline=LF) as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + LF)
        fh.flush()


def parse_lines(text: str) -> tuple[list[dict], int]:
    """The JSON objects of JSONL text and the number of unreadable lines (a torn last line)."""
    out, bad = [], 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            x = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(x, dict):
            out.append(x)
        else:
            bad += 1
    return out, bad


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    p = Path(path)
    return parse_lines(mc.decode_file(p.read_bytes())) if p.is_file() else ([], 0)


def rel(p: Path, root: Path = REPO_ROOT) -> str:
    """Repository-relative (for command lines run from the repository), else absolute."""
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(Path(p).resolve())


def try_lock(path: Path):
    """An exclusive lock held while the returned file stays open (the OS drops it when the process ends), or None if
    another process or handle holds it."""
    fh = open(path, "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def release(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    fh.close()


def held(path: Path) -> bool:
    fh = try_lock(path)
    if fh is None:
        return True
    release(fh)
    return False


# ------------------------------------------------------------------------------------------------------- conditions
def _out(c) -> str | None:
    """A run_cmd result's output, or None where the command failed."""
    if not isinstance(c, dict) or c.get("error") or c.get("rc") not in (0, None):
        return None
    return (c.get("out") or "").strip()


def _json_out(c):
    t = _out(c)
    if not t:
        return None
    try:
        return json.loads(t)
    except ValueError:
        return None


def _int(x) -> int | None:
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return None


def parse_typeperf_once(text: str | None) -> dict[str, float | None]:
    """A one-shot ``typeperf <counters> -sc 1`` on stdout: counter path (host removed, lower case) -> its last value."""
    rows = [r for r in csv.reader(io.StringIO(text or ""))
            if r and (r[0].startswith("(PDH-CSV") or re.match(r"\d\d/\d\d/\d{4} ", r[0]))]
    if len(rows) < 2 or not rows[0][0].startswith("(PDH-CSV"):
        return {}
    head, last = rows[0], rows[-1]
    out = {}
    for i, h in enumerate(head[1:], start=1):
        v = last[i].strip() if i < len(last) else ""
        try:
            x = float(v) if v else None
        except ValueError:
            x = None
        out[re.sub(r"^\\\\[^\\]*", "", h.strip()).lower()] = x if x is not None and math.isfinite(x) else None
    return out


def parse_conditions(raw: dict, wslconfig: dict) -> dict:
    """The values the summary prints, from the commands' outputs; None where a value cannot be read."""
    plan = re.search(r"GUID:\s*(" + GUID_RE.pattern + r")\s*\((.*)\)", _out(raw.get("power_plan")) or "")
    overlay = re.search(r"ActiveOverlayAcPowerScheme\s+REG_\w+\s+(\S+)", _out(raw.get("power_overlay_ac")) or "")
    bat = _json_out(raw.get("battery"))
    bats = bat if isinstance(bat, list) else [bat] if isinstance(bat, dict) else []
    vm = _json_out(raw.get("vmmem"))
    vms = vm if isinstance(vm, list) else [vm] if isinstance(vm, dict) else []
    vm_bytes = [_int(x.get("PrivateMemorySize64")) for x in vms]
    dk = raw.get("docker") or {}
    tp = parse_typeperf_once(_out(raw.get("commit")))
    mem_line = next((ln.strip() for ln in (wslconfig.get("text") or "").splitlines()
                     if ln.strip().lower().replace(" ", "").startswith("memory=")), None)
    wsl = _out(raw.get("wsl_version"))
    vm_total = sum(vm_bytes) if vm_bytes and all(b is not None for b in vm_bytes) else None
    return {"power_plan_guid": plan.group(1).lower() if plan else None, "power_plan_name": plan.group(2) if plan else None,
            "power_overlay_ac": overlay.group(1).lower() if overlay else None,
            "battery": [{"status": _int(b.get("BatteryStatus")), "charge_pct": _int(b.get("EstimatedChargeRemaining"))}
                        for b in bats if isinstance(b, dict)] if bat is not None else None,
            "docker_ncpu": _int(_out(dk.get("NCPU"))), "docker_memtotal_bytes": _int(_out(dk.get("MemTotal"))),
            "docker_server": _out(dk.get("ServerVersion")), "image_id": _out(raw.get("image")) or None,
            "wsl_version": wsl.splitlines()[0].strip() if wsl else None, "wslconfig_memory": mem_line,
            "vmmem_processes": len(vm_bytes) if vm is not None else None, "vmmem_private_bytes": vm_total,
            "vmmem_private_gib": vm_total / GIB if vm_total is not None else None,
            "committed_bytes": tp.get(COMMIT_COUNTERS[0].lower()), "commit_limit_bytes": tp.get(COMMIT_COUNTERS[1].lower()),
            "commit_pct": tp.get(COMMIT_COUNTERS[2].lower())}


HOST_RE = re.compile(r"\\\\[^\\\s\"]+\\")  # the machine name typeperf puts before each counter path: \\HOST\Memory\...


def scrub_host(x):
    r"""Every string in a JSON value with a counter path's machine name written ``\\<host>\`` (the raw typeperf output
    in a conditions record would otherwise put the machine's name into the committed meta.json)."""
    if isinstance(x, str):
        return HOST_RE.sub(lambda m: "\\\\<host>\\", x)
    if isinstance(x, dict):
        return {k: scrub_host(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub_host(v) for v in x]
    return x


def conditions(run=mc.run_cmd, wslconfig: Path | None = None) -> dict:
    """The machine's conditions now (read-only queries, each with run_cmd's timeout; failures recorded as text; the
    machine name scrubbed from typeperf's output)."""
    wsl = Path(wslconfig) if wslconfig else Path(os.environ.get("USERPROFILE") or Path.home()) / ".wslconfig"
    try:
        wc = {"path": mc.show_path(wsl, REPO_ROOT), "text": mc.decode_console(wsl.read_bytes())}
    except OSError as e:
        wc = {"path": mc.show_path(wsl, REPO_ROOT), "text": None, "error": type(e).__name__}
    raw = {"power_plan": run(["powercfg", "/getactivescheme"]), "power_overlay_ac": run(REG_OVERLAY),
           "wsl_version": run(["wsl", "--version"]), "battery": run([*PS, BATTERY_PS]),
           "docker": {k: run(["docker", "info", "--format", tpl]) for k, tpl in
                      (("NCPU", "{{.NCPU}}"), ("MemTotal", "{{.MemTotal}}"), ("ServerVersion", "{{.ServerVersion}}"))},
           "image": run(["docker", "image", "inspect", "--format", "{{.Id}}", mc.IMAGE]),
           "vmmem": run([*PS, VMMEM_PS]), "commit": run(["typeperf", *COMMIT_COUNTERS, "-sc", "1"])}
    return scrub_host({"utc": now_utc().isoformat(), "image_name": mc.IMAGE, "wslconfig": wc, **raw,
                       "parsed": parse_conditions(raw, wc)})


def live_containers(run=None) -> list[str] | None:
    """The running sandbox containers (names starting ``bl-``), or None where docker could not answer. A worker killed
    with its parent (an interrupt, an error, ``detach stop``) leaves its call's container running to its end, since
    the default launch has no deadline inside the container."""
    out = _out((run or mc.run_cmd)(["docker", "ps", "--format", "{{.Names}}"]))
    if out is None:
        return None
    return sorted(n.strip() for n in out.splitlines() if n.strip().startswith(CONTAINER_PREFIX))


def valid_run_id(s: str) -> bool:
    return bool(RUN_ID_RE.fullmatch(str(s))) and ".." not in str(s)


def run_id_arg(s: str) -> str:
    """--run-id: a folder name under results/raw/soak (and results/soak), never a path."""
    if not valid_run_id(s):
        raise argparse.ArgumentTypeError(f"--run-id must be a folder name ({RUN_ID_RE.pattern}, no '..'), got {s!r}")
    return s


def vmmem_counter_ok(run=mc.run_cmd) -> bool:
    """typeperf can read vmmemWSL's private bytes (else the parent samples it with Get-Process)."""
    return parse_typeperf_once(_out(run(["typeperf", VMMEM_COUNTER, "-sc", "1"]))).get(VMMEM_COUNTER.lower()) is not None


# ------------------------------------------------------------------------------------------------------------- run
class Refused(Exception):
    pass


def plan_session(records: list[dict], workers: int, minutes: int, seed: int, now: datetime, pid: int,
                 out: Path) -> dict:
    """The new session's id, its file names and (for a restart) the first session's deadline; Refused where the run
    must not start: a restart with other workers, minutes or seed, or after the deadline."""
    starts = sorted((r for r in records if r.get("event") == "start"), key=lambda r: mc.utc(r["utc"]))
    session = f"{now:%Y%m%dT%H%M%S}-{pid}"
    deadline = None
    if starts:
        first = starts[0]
        diff = [f"{k} {first.get(k)} (first session) vs {v}" for k, v in
                (("workers", workers), ("minutes", minutes), ("seed", seed)) if first.get(k) != v]
        if diff:
            raise Refused("a restart continues the same run: " + "; ".join(diff))
        deadline = mc.utc(first["deadline"])
        if now >= deadline:
            raise Refused(f"the run's deadline {deadline.isoformat()} (the first session's start + {minutes} min) "
                          "has passed; summarise it, or start a new run id")

    def fresh(stem: str) -> str:
        return f"{stem}.csv" if not starts and not (Path(out) / f"{stem}.csv").exists() else f"{stem}-{session}.csv"

    return {"session": session, "restart": bool(starts), "deadline": deadline, "typeperf_csv": fresh("typeperf"),
            "memory_csv": fresh("memory"), "vmmem_csv": fresh("vmmem")}


def proc_counter_paths(cpu_sets) -> tuple[list[str], str]:
    """typeperf counter paths, per logical processor of the calibration's machine.json (cpu_sets), each counter in
    PROC_COUNTERS; every processor instance by wildcard where cpu_sets are absent."""
    procs = sorted({(int(c.get("group", 0)), int(c["logical_processor_index"])) for c in (cpu_sets or [])
                    if isinstance(c, dict) and isinstance(c.get("logical_processor_index"), int)})
    insts, src = ([f"{g},{i}" for g, i in procs], "machine.json cpu_sets") if procs else (["*"], "wildcard")
    return [f"\\Processor Information({x})\\{c}" for x in insts for c in PROC_COUNTERS], src


def start_sampler(counters: list[str], csv_path: Path, interval: int, count: int) -> subprocess.Popen:
    """typeperf in its own process group (so Ctrl+Break reaches it alone), counters from a file it is given (-cf)."""
    cf = csv_path.with_suffix(".counters.txt")
    mc.write_text(cf, LF.join(counters) + LF)
    log = csv_path.with_suffix(".log")
    args = ["typeperf", "-cf", rel(cf), "-si", str(interval), "-sc", str(max(1, count)), "-y", "-o", rel(csv_path)]
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with log.open("ab") as fh:
        return subprocess.Popen(args, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                creationflags=flags, start_new_session=os.name != "nt")


def stop_sampler(p: subprocess.Popen | None) -> dict | None:
    """Ctrl+Break (typeperf then writes its last line and exits), else a kill after STOP_GRACE_S."""
    if p is None:
        return None
    if p.poll() is not None:
        return {"rc": p.returncode, "stopped": "ended by itself"}
    how = "ctrl-break" if os.name == "nt" else "sigint"
    try:
        if os.name == "nt":
            os.kill(p.pid, signal.CTRL_BREAK_EVENT)
        else:
            p.send_signal(signal.SIGINT)
        rc = p.wait(STOP_GRACE_S)
    except (OSError, subprocess.TimeoutExpired):
        p.kill()
        how = "killed"
        try:
            rc = p.wait(STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            rc = None
    return {"rc": rc, "stopped": how}


class VmmemSampler(threading.Thread):
    """The fallback where typeperf cannot read vmmemWSL: Get-Process every MEMORY_S seconds into a CSV."""

    def __init__(self, path: Path, interval: float = MEMORY_S, query=mc.run_cmd):
        super().__init__(daemon=True)
        self.path, self.interval, self.query, self.done = Path(path), interval, query, threading.Event()

    def sample(self) -> None:
        r = self.query([*PS, VMMEM_PS])
        vm = _json_out(r)
        vms = vm if isinstance(vm, list) else [vm] if isinstance(vm, dict) else []
        b = [_int(x.get("PrivateMemorySize64")) for x in vms]
        ok = bool(b) and all(x is not None for x in b)
        new = not self.path.exists()
        with self.path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator=LF)
            if new:
                w.writerow(["utc", "private_bytes", "error"])
            w.writerow([now_utc().isoformat(), sum(b) if ok else "", "" if ok else (mc._cmd_text(r) or "no value")[:200]])

    def run(self) -> None:
        while not self.done.is_set():
            self.sample()
            self.done.wait(self.interval)


def run(a) -> int:
    out = REPO_ROOT / RAW_DIR / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    lock = try_lock(out / "run.lock")
    if lock is None:
        print(f"refused: a session of {a.run_id} is live (run.lock is held)")
        return 1
    try:
        busy = [p.name for p in sorted(out.glob("worker-*.lock")) if held(p)]
        if busy:
            print(f"refused: workers of {a.run_id} are still running ({', '.join(busy)} held)")
            return 1
        if (out / "STOP").exists():
            print(f"refused: {rel(out / 'STOP')} exists; remove it to start or restart the run")
            return 1
        left = live_containers()
        if left:
            print(f"refused: sandbox containers are still running ({', '.join(left[:8])}{', ...' if len(left) > 8 else ''}"
                  "); wait until `docker ps` lists none (a session ended by an interrupt or `detach stop` leaves its "
                  "last calls' containers running for a minute or two)")
            return 1
        records, _ = read_jsonl(out / "sessions.jsonl")
        try:
            plan = plan_session(records, a.workers, a.minutes, a.seed, now_utc(), os.getpid(), out)
        except Refused as e:
            print(f"refused: {e}")
            return 1
        return run_session(a, out, plan)
    finally:
        release(lock)


def run_session(a, out: Path, plan: dict) -> int:
    from analysis.timing import N_TRAIN, load_card, pick_cards
    from bottomless.detach import ENV
    from harness import gitstate
    session = plan["session"]
    iid, climb, _ = pick_cards()[0]
    card = {"instance": iid, "climb": climb, "card_hash": load_card(iid).card_hash()}
    mpath = REPO_ROOT / a.calib_dir / "machine.json"
    machine = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else {}
    counters, procs_from = proc_counter_paths(machine.get("cpu_sets"))
    mc.write_json(out / f"conditions-{session}-start.json", conditions())
    vm_ok = vmmem_counter_ok()
    until = plan["deadline"] or now_utc() + timedelta(minutes=a.minutes)
    span = (until - now_utc()).total_seconds() + SAMPLER_MARGIN_S  # typeperf's own sample count covers this
    try:
        git = gitstate.git_state(REPO_ROOT)
    except gitstate.GitStateError as e:
        git = {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "git_note": f"not read: {e}"}
    image = mc.run_cmd(["docker", "image", "inspect", "--format", "{{.Id}}", mc.IMAGE])
    tp = mp = vt = None
    procs: dict[int, subprocess.Popen] = {}
    logs, reason, err = [], None, None
    try:
        tp = start_sampler(counters, out / plan["typeperf_csv"], TYPEPERF_S, math.ceil(span / TYPEPERF_S))
        mp = start_sampler(([VMMEM_COUNTER] if vm_ok else []) + list(COMMIT_COUNTERS), out / plan["memory_csv"],
                           MEMORY_S, math.ceil(span / MEMORY_S))
        if not vm_ok:
            vt = VmmemSampler(out / plan["vmmem_csv"])
            vt.start()
        t0 = now_utc()
        deadline = plan["deadline"] or t0 + timedelta(minutes=a.minutes)
        append_jsonl(out / "sessions.jsonl", {
            "event": "start", "session": session, "utc": t0.isoformat(), "pid": os.getpid(), "restart": plan["restart"],
            **{k: git.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")},
            "dirty_reasons": git.get("dirty_reasons"), "untracked_code": (git.get("untracked_code") or [])[:50],
            "workers": a.workers, "minutes": a.minutes, "seed": a.seed, "deadline": deadline.isoformat(), "card": card,
            "image": mc.IMAGE, "image_id": _out(image) or mc._cmd_text(image), "model": MODEL,
            "train_py_sha256": hashlib.sha256(TRAIN_PY.encode("utf-8")).hexdigest(), "n_train": N_TRAIN,
            "n_predict": N_PREDICT, "limits": {"cpus": 1.0, "memory": "3g", "train_seconds": TRAIN_SECONDS,
                                               "predict_timeout_s": PREDICT_TIMEOUT_S},
            "python": sys.version.split()[0], "env": ENV,
            "typeperf": {"csv": plan["typeperf_csv"], "interval_s": TYPEPERF_S, "counters": len(counters),
                         "processors_from": procs_from},
            "memory": {"csv": plan["memory_csv"], "interval_s": MEMORY_S,
                       "vmmem": "typeperf" if vm_ok else f"Get-Process into {plan['vmmem_csv']}"}})
        script = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
        for k in range(a.workers):
            logs.append((out / f"worker-{k}.log").open("ab"))
            procs[k] = subprocess.Popen([sys.executable, script, "worker", "--run-id", a.run_id, "--k", str(k),
                                         "--seed", str(a.seed), "--deadline", deadline.isoformat(), "--session", session],
                                        cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=logs[-1],
                                        stderr=subprocess.STDOUT, env={**os.environ, **ENV})
        print(json.dumps({"session": session, "deadline": deadline.isoformat(), "workers": a.workers}), flush=True)
        while any(p.poll() is None for p in procs.values()):
            time.sleep(5)
    except KeyboardInterrupt:
        reason = "interrupted"
    except Exception as e:  # recorded in the end record; the samplers are still stopped
        reason, err = "error", f"{type(e).__name__}: {e}"
    finally:
        for p in procs.values():
            if p.poll() is None:  # only after an interrupt or error: the whole tree (the venv launcher and its child)
                mc._kill_tree(p)
        codes = {}
        for k, p in procs.items():
            try:
                codes[str(k)] = p.wait(WORKER_GRACE_S)
            except subprocess.TimeoutExpired:
                p.kill()
                codes[str(k)] = None
        for fh in logs:
            fh.close()
        samplers = {"typeperf": stop_sampler(tp), "memory": stop_sampler(mp)}
        if vt is not None:
            vt.done.set()
            vt.join(STOP_GRACE_S)
        left = live_containers()  # after an interrupt or error, the killed workers' last containers run on
        mc.write_json(out / f"conditions-{session}-end.json", conditions())
        if reason is None:
            reason = ("worker_failed" if any(c != 0 for c in codes.values()) else "stop_file"
                      if (out / "STOP").exists() else "deadline")
        end = {"event": "end", "session": session, "utc": now_utc().isoformat(), "exit_reason": reason,
               "worker_exit_codes": codes, "samplers": samplers, "containers_at_end": left}
        if err:
            end["error"] = err
        append_jsonl(out / "sessions.jsonl", end)
    return 0 if reason in ("deadline", "stop_file") else 1


# ---------------------------------------------------------------------------------------------------------- worker
def build_data() -> SimpleNamespace:
    """The data analysis/timing.py's time_sandbox builds: the first card, 3,000 training rows and the 10^6-row sample."""
    from analysis.timing import N_TRAIN, load_card, pick_cards
    from bottomless.seeds import PUBLIC_TEST_KEY, rng
    iid, climb, _ = pick_cards()[0]
    inst = load_card(iid)
    train = inst.sample(N_TRAIN, rng(PUBLIC_TEST_KEY, "timing", iid, "train"))
    big = inst.sample(N_PREDICT, rng(PUBLIC_TEST_KEY, "timing", iid, "private"))
    return SimpleNamespace(iid=iid, climb=climb, n_classes=inst.n_classes, train_X=train.X, train_y=train.y, big_X=big.X)


def inner(stderr: str | None, key: str) -> float | None:
    """The compute seconds the entry point reports (as analysis/timing.py's inner() reads them); None if absent."""
    m = re.search(rf"\[harness\] {key}=([0-9.]+)", stderr or "")
    return float(m.group(1)) if m else None


def stop_reason(out: Path, deadline: datetime, now: datetime) -> str | None:
    if (Path(out) / "STOP").exists():
        return "stop_file"
    return "deadline" if now >= deadline else None


def timed_call(step: str, fn, base: dict, clock, perf) -> dict:
    """One sandbox call, timed; an exception is a failed call (exit_reason 'exception'), never raised."""
    u0, t = clock(), perf()
    res, error = None, None
    try:
        r = fn()
        res = r[0] if isinstance(r, tuple) else r  # predict returns (RunResult, predictions)
        del r
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:500]
    call = perf() - t
    u1 = clock()
    rec = {"utc_start": u0.isoformat(), "utc_end": u1.isoformat(), **base, "step": step, "call_seconds": call,
           "docker_seconds": getattr(res, "seconds", None), "inner_seconds": inner(getattr(res, "stderr_tail", ""),
                                                                                  INNER_KEY[step]),
           "exit_reason": getattr(res, "exit_reason", None) or "exception", "returncode": getattr(res, "returncode", None)}
    if error:
        rec["error"] = error
    elif rec["exit_reason"] != "ok":
        rec["stderr_tail"] = (getattr(res, "stderr_tail", "") or "")[-1000:]
    return rec


def worker_loop(out: Path, k: int, seed: int, deadline: datetime, session: str, sb, data, *,
                predict_timeout: float = PREDICT_TIMEOUT_S, fail_pause: float = FAIL_PAUSE_S,
                clock=now_utc, perf=time.perf_counter, wait=time.sleep) -> tuple[str, int]:
    """Passes (train, then predict with that model) until the deadline or a STOP file, both checked before each pass;
    returns the reason and the number of passes begun. A call that does not end ok is recorded and the loop goes on
    after ``fail_pause`` seconds (the deadline and STOP are checked every second of it)."""
    path = Path(out) / f"worker-{k}.jsonl"
    n = 0
    while (why := stop_reason(out, deadline, clock())) is None:
        base = {"session": session, "worker": k, "pass": n}
        n += 1
        try:
            wd = sb.new_workdir()
        except Exception as e:
            u = clock().isoformat()
            append_jsonl(path, {"utc_start": u, "utc_end": u, **base, "step": "workdir", "call_seconds": None,
                                "docker_seconds": None, "inner_seconds": None, "exit_reason": "exception",
                                "error": f"{type(e).__name__}: {e}"[:500]})
            ok = False
        else:
            try:
                rec = timed_call("train", lambda: sb.train(wd, TRAIN_PY, data.train_X, data.train_y, seed=seed), base,
                                 clock, perf)
                append_jsonl(path, rec)
                ok = rec["exit_reason"] == "ok"
                if ok:
                    rec = timed_call("predict", lambda: sb.predict(wd, data.big_X, data.n_classes,
                                                                    timeout=predict_timeout), base, clock, perf)
                    append_jsonl(path, rec)
                    ok = rec["exit_reason"] == "ok"
            finally:
                try:
                    sb.cleanup(wd)
                except Exception:
                    pass
        if not ok:
            for _ in range(int(math.ceil(fail_pause))):
                if stop_reason(out, deadline, clock()) is not None:
                    break
                wait(1.0)
    return why, n


def worker(a) -> int:
    out = REPO_ROOT / RAW_DIR / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    lock = try_lock(out / f"worker-{a.k}.lock")
    if lock is None:
        print(f"refused: worker {a.k} of {a.run_id} is already running")
        return 2
    try:
        from threadpoolctl import threadpool_limits

        from harness.sandbox import Limits, Sandbox
        session = a.session or f"manual-{os.getpid()}"
        with threadpool_limits(limits=1):
            data = build_data()
            sb = Sandbox(Limits(train_seconds=TRAIN_SECONDS))
            why, n = worker_loop(out, a.k, a.seed, mc.utc(a.deadline), session, sb, data)
        print(json.dumps({"worker": a.k, "session": session, "exit": why, "passes": n, "utc": now_utc().isoformat()}),
              flush=True)
        return 0
    finally:
        release(lock)


# -------------------------------------------------------------------------------------------------- summary: inputs
def read_tolerant(rd: mc.Reader, p: Path) -> tuple[list[dict] | None, int]:
    b = rd.raw(p)
    return (None, 0) if b is None else parse_lines(mc.decode_file(b))


def norm_call(r: dict) -> dict | None:
    """A worker record with its times parsed; None where it cannot be placed (no step or end time)."""
    try:
        t1 = mc.utc(r["utc_end"])
        t0 = mc.utc(r.get("utc_start") or r["utc_end"])
    except (KeyError, TypeError, ValueError):
        return None
    if r.get("step") is None:
        return None
    num = lambda x: float(x) if mc._num(x) else None
    return {"t_start": t0, "t_end": t1, "session": r.get("session"), "worker": r.get("worker"), "pass": r.get("pass"),
            "step": r.get("step"), "call": num(r.get("call_seconds")), "docker": num(r.get("docker_seconds")),
            "inner": num(r.get("inner_seconds")), "exit": r.get("exit_reason"), "ok": r.get("exit_reason") == "ok"}


def core_classes(machine: dict | None) -> dict[str, str]:
    """typeperf instance ("group,index") -> core class name (machine_calibration.CORE_TYPES; another class pair is
    named by its numbers)."""
    out = {}
    for c in (machine or {}).get("cpu_sets") or []:
        e, s = c.get("efficiency_class"), c.get("scheduling_class")
        out[f"{c.get('group', 0)},{c.get('logical_processor_index')}"] = CLASS_NAMES.get(
            (e, s), f"EfficiencyClass {e}, SchedulingClass {s}")
    return out


TP_TIME_FORMATS = ("%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S")


def _sample_time(sample: str, header: str) -> datetime | None:
    """A typeperf sample time (local, MM/DD/YYYY HH:MM:SS.fff) in UTC by the PDH-CSV header's bias in minutes (UTC =
    local + bias), with its fractional seconds kept; None where either cannot be read. (machine_calibration.typeperf_utc
    formats to the whole second, which would put a sample stamped just after a bin edge into the bin before, while the
    run's start and the call times keep their microseconds.)"""
    m = mc.TYPEPERF_BIAS_RE.search(str(header or ""))
    if not sample or not m:
        return None
    for fmt in TP_TIME_FORMATS:
        try:
            t = datetime.strptime(str(sample).strip(), fmt)
        except ValueError:
            continue
        return (t + timedelta(minutes=int(m.group(1)))).replace(tzinfo=timezone.utc)
    return None


def csv_rows(b: bytes) -> list[list[str]]:
    return [r for r in csv.reader(io.StringIO(mc.decode_file(b).lstrip("﻿"))) if r]


def typeperf_by_bin(files: dict[str, bytes], t0: datetime, n_bins: int, classes: dict[str, str]) -> dict:
    """Per bin and core class: mean busy % ('% Processor Time'), mean '% Processor Utility' and mean clock, over the
    class's processors and the bin's samples (machine_calibration.parse_typeperf on each bin's rows; its clock is
    'Actual Frequency' where present, else 'Processor Frequency' x '% Processor Performance' / 100)."""
    acc: dict[tuple[int, str], dict] = {}
    samples, bad, outside = {}, 0, 0
    for name in sorted(files):
        rows = csv_rows(files[name])
        if not rows:
            continue
        header, by_bin = rows[0], {}
        for r in rows[1:]:
            if not r[0].strip():
                continue
            t = _sample_time(r[0], header[0])
            if t is None:
                bad += 1
                continue
            b = (t - t0) // BIN
            if 0 <= b < n_bins:
                by_bin.setdefault(b, []).append(r)
            else:
                outside += 1
        for b, rs in sorted(by_bin.items()):
            samples[b] = samples.get(b, 0) + len(rs)
            buf = io.StringIO()
            csv.writer(buf, lineterminator=LF).writerows([header, *rs])
            for inst, x in mc.parse_typeperf(buf.getvalue())["processors"].items():
                a = acc.setdefault((b, classes.get(inst, "unclassified")),
                                   {"busy": [0.0, 0], "util": [0.0, 0], "clock": [0.0, 0], "procs": set(), "src": set()})
                a["procs"].add(inst)
                if x["busy_n"]:
                    a["busy"][0] += x["busy_mean_pct"] * x["busy_n"]
                    a["busy"][1] += x["busy_n"]
                u = x["counters"].get("% Processor Utility") or {}
                if u.get("n"):
                    a["util"][0] += u["mean"] * u["n"]
                    a["util"][1] += u["n"]
                if x["clock_n"]:
                    a["clock"][0] += x["clock_mean_mhz"] * x["clock_n"]
                    a["clock"][1] += x["clock_n"]
                    a["src"].add(x["clock_source"])
    mean = lambda s: s[0] / s[1] if s[1] else None
    cells = {k: {"busy": mean(v["busy"]), "util": mean(v["util"]), "clock": mean(v["clock"]), "procs": len(v["procs"]),
                 "src": sorted(v["src"])} for k, v in acc.items()}
    names = sorted({c for _, c in cells}, key=lambda c: (CLASS_ORDER.index(c) if c in CLASS_ORDER else len(CLASS_ORDER), c))
    return {"cells": cells, "classes": names, "samples": samples, "bad_times": bad, "outside": outside,
            "sources": sorted({s for v in cells.values() for s in v["src"]})}


def _finite(v) -> float | None:
    try:
        x = float(str(v).strip()) if v is not None and str(v).strip() else None
    except ValueError:
        return None
    return x if x is not None and math.isfinite(x) else None


def memory_samples(files: dict[str, bytes], vmmem_files: dict[str, bytes],
                   conditions: dict[str, dict] | None = None) -> tuple[list[dict], dict[str, int]]:
    """Memory samples, sorted by time: t, src (typeperf | get-process | conditions) and any of vmmem (bytes),
    committed, limit, pct. The sources: typeperf's memory CSVs, the Get-Process fallback's, and the readings in the
    conditions records at each session's start and end (vmmemWSL by Get-Process, the commit charge by a one-shot
    typeperf), which give every session a reading at both ends: typeperf writes its first row one interval after it
    starts and none for the part interval when it is stopped. Also the counts of rows whose time could not be read
    (bad_time) and of rows with a time but no value (no_value)."""
    out, n = [], {"bad_time": 0, "no_value": 0}
    for name in sorted(files):
        rows = csv_rows(files[name])
        if not rows:
            continue
        cols = {i: MEM_KEYS.get(re.sub(r"^\\\\[^\\]*", "", h.strip()).lower()) for i, h in enumerate(rows[0]) if i}
        for r in rows[1:]:
            if not r[0].strip():
                continue
            t = _sample_time(r[0], rows[0][0])
            if t is None:
                n["bad_time"] += 1
                continue
            s = {k: x for i, k in cols.items() if k and i < len(r) and (x := _finite(r[i])) is not None}
            if s:
                out.append({"t": t, "src": "typeperf", **s})
            else:
                n["no_value"] += 1
    for name in sorted(vmmem_files):
        for r in csv_rows(vmmem_files[name])[1:]:
            try:
                t = mc.utc(r[0])
            except (IndexError, TypeError, ValueError):
                n["bad_time"] += 1
                continue
            x = _finite(r[1]) if len(r) > 1 else None
            if x is None:
                n["no_value"] += 1
            else:
                out.append({"t": t, "src": "get-process", "vmmem": x})
    for name in sorted(conditions or {}):
        c = conditions[name] or {}
        p = c.get("parsed") or {}
        s = {k: x for k, f_ in (("vmmem", "vmmem_private_bytes"), ("committed", "committed_bytes"),
                                ("limit", "commit_limit_bytes"), ("pct", "commit_pct"))
             if (x := _finite(p.get(f_))) is not None}
        try:
            t = mc.utc(c["utc"])
        except (KeyError, TypeError, ValueError):
            n["bad_time"] += bool(s)
            continue
        if s:
            out.append({"t": t, "src": "conditions", **s})
    return sorted(out, key=lambda s: (s["t"], s["src"])), n


def peak(samples: list[dict], key: str) -> dict | None:
    """The highest value of a key and its (earliest) time, with the first and last values."""
    xs = [s for s in samples if key in s]
    if not xs:
        return None
    top = min(xs, key=lambda s: (-s[key], s["t"]))
    by_src: dict[str, int] = {}
    for s in xs:
        by_src[s.get("src", "?")] = by_src.get(s.get("src", "?"), 0) + 1
    return {"value": top[key], "t": top["t"], "n": len(xs), "first": xs[0][key], "last": xs[-1][key], "sample": top,
            "by_src": by_src}


def parse_in_use(value: str, t0: datetime, t1: datetime) -> list[tuple[datetime, datetime]]:
    """HH:MM-HH:MM (UTC) as the intervals that overlap [t0, t1] (an end before the start crosses midnight)."""
    m = re.fullmatch(r"\s*(\d{1,2}):(\d\d)\s*-\s*(\d{1,2}):(\d\d)\s*", value)
    if not m or int(m[1]) > 23 or int(m[3]) > 23 or int(m[2]) > 59 or int(m[4]) > 59:
        raise ValueError(f"in_use must be HH:MM-HH:MM (UTC), got {value!r}")
    out = []
    for day in (-1, 0, 1, 2):
        d0 = (t0 + timedelta(days=day)).replace(hour=0, minute=0, second=0, microsecond=0)
        a = d0 + timedelta(hours=int(m[1]), minutes=int(m[2]))
        b = d0 + timedelta(hours=int(m[3]), minutes=int(m[4]))
        if b <= a:
            b += timedelta(days=1)
        if a < t1 and b > t0 and (a, b) not in out:
            out.append((a, b))
    return out


# ------------------------------------------------------------------------------------------- summary: arithmetic
def median(xs) -> float | None:
    v = [x for x in xs if x is not None]
    return float(np.median(np.asarray(v, dtype=float))) if v else None


def bootstrap_ratio(last: list[float], first: list[float], seed) -> tuple[float, float] | None:
    """Percentile bootstrap 95% interval of median(last) / median(first): each window's calls resampled independently
    with replacement, N_BOOT resamples, numpy default_rng(seed)."""
    a, b = np.asarray(last, dtype=float), np.asarray(first, dtype=float)
    if a.size == 0 or b.size == 0:
        return None
    g = np.random.default_rng(seed)
    ra = np.median(a[g.integers(0, a.size, size=(N_BOOT, a.size))], axis=1)
    rb = np.median(b[g.integers(0, b.size, size=(N_BOOT, b.size))], axis=1)
    lo, hi = np.quantile(ra / rb, [0.025, 0.975], method="linear")
    return float(lo), float(hi)


def timeline(records: list[dict], calls: list[dict]) -> dict | None:
    """Sessions in start order (with their end and last call), the gaps between them, the first start (t0), the
    deadline and the run's end for the headline (the deadline, or the last call's end if earlier)."""
    starts = sorted((r for r in records if r.get("event") == "start" and r.get("utc")), key=lambda r: mc.utc(r["utc"]))
    if not starts:
        return None
    ends = {r.get("session"): r for r in records if r.get("event") == "end"}
    t0 = mc.utc(starts[0]["utc"])
    deadline = mc.utc(starts[0]["deadline"]) if starts[0].get("deadline") else t0 + timedelta(
        minutes=float(starts[0].get("minutes") or 0))
    sessions = []
    for s in starts:
        mine = [c for c in calls if c["session"] == s.get("session")]
        e = ends.get(s.get("session"))
        sessions.append({"rec": s, "end_rec": e, "start": mc.utc(s["utc"]), "end": mc.utc(e["utc"]) if e else None,
                         "last_call": max((c["t_end"] for c in mine), default=None), "calls": len(mine)})
    gaps = []
    for x, y in zip(sessions, sessions[1:]):
        a = x["last_call"] or x["start"]
        if y["start"] > a:
            gaps.append((a, y["start"]))
    last = max((c["t_end"] for c in calls), default=t0)
    return {"t0": t0, "deadline": deadline, "end": min(deadline, last), "sessions": sessions, "gaps": gaps,
            "first": starts[0]}


def overlaps(s: datetime, e: datetime, a: datetime, b: datetime) -> bool:
    return a < e and b > s


def bin_rows(calls: list[dict], tl: dict, in_use: list[tuple[datetime, datetime]]) -> list[dict]:
    """10-minute bins from the first session's start; a call belongs to the bin of its end. Flags (EXCLUDE_FLAGS leave
    a bin out of the headline; the others only inform): gap (overlaps a gap between sessions), in use (overlaps a
    researcher's note), no calls (none while the run was live), after the deadline (the bin starts at or after it, so
    its calls all ended past it), deadline inside (the deadline falls inside the bin: --minutes not a multiple of 10),
    fewer workers (a bin wholly inside the run, with no gap, where fewer workers had a call than the run's count)."""
    t0, deadline, end = tl["t0"], tl["deadline"], tl["end"]
    expected = tl["first"].get("workers")
    n = max([(c["t_end"] - t0) // BIN for c in calls if c["t_end"] >= t0] + [0]) + 1
    rows = []
    for b in range(n):
        s, e = t0 + b * BIN, t0 + (b + 1) * BIN
        mine = [c for c in calls if t0 <= c["t_end"] and (c["t_end"] - t0) // BIN == b]
        workers = len({c["worker"] for c in mine if c["step"] in STEPS})
        flags = []
        if any(overlaps(s, e, x, y) for x, y in tl["gaps"]):
            flags.append("gap")
        if any(overlaps(s, e, x, y) for x, y in in_use):
            flags.append("in use")
        if not mine and s < end:
            flags.append("no calls")
        if s >= deadline:
            flags.append("after the deadline")
        elif e > deadline:
            flags.append("deadline inside")
        if (isinstance(expected, int) and mine and e <= end and workers < expected
                and not {"gap", "no calls"} & set(flags)):
            flags.append("fewer workers")
        row = {"bin": b, "start": s, "end": e, "flags": flags, "workers": workers}
        for st in STEPS:
            ok = [c for c in mine if c["step"] == st and c["ok"]]
            row[st] = {"ok": len(ok), "failed": sum(1 for c in mine if c["step"] == st and not c["ok"]),
                       "inner": median(c["inner"] for c in ok), "call": median(c["call"] for c in ok)}
        rows.append(row)
    for st in STEPS:
        f0 = rows[0][st]
        for r in rows:
            r[st]["inner_ratio"] = mc.ratio(r[st]["inner"], f0["inner"])
            r[st]["call_ratio"] = mc.ratio(r[st]["call"], f0["call"])
    return rows


def headline(calls: list[dict], tl: dict, rows: list[dict]) -> dict:
    """Per step and measure: median over the ok calls ending in the last 60 minutes of the run (before the deadline)
    over the median of those ending in its first 10 minutes, calls in bins with an EXCLUDE_FLAGS flag left out, with
    the bootstrap interval; how many calls were left out; and the bins in the windows with fewer workers."""
    t0, deadline, end = tl["t0"], tl["deadline"], tl["end"]
    flagged = {r["bin"] for r in rows if set(r["flags"]) & set(EXCLUDE_FLAGS)}
    in_first = lambda c: t0 <= c["t_end"] < t0 + FIRST_WINDOW and c["t_end"] < deadline
    in_last = lambda c: end - LAST_WINDOW <= c["t_end"] < deadline
    key = lambda c: (c["t_end"], str(c["worker"]), str(c["pass"]), c["step"])
    in_windows = lambda r: (overlaps(r["start"], r["end"], t0, min(t0 + FIRST_WINDOW, deadline))
                            or overlaps(r["start"], r["end"], end - LAST_WINDOW, deadline))
    out = {"after_deadline": sum(1 for c in calls if c["step"] in STEPS and c["t_end"] >= deadline),
           "overlap": end - LAST_WINDOW < t0 + FIRST_WINDOW, "early_end": end < deadline,
           "fewer_workers": [r["bin"] for r in rows if "fewer workers" in r["flags"] and r["bin"] not in flagged
                             and in_windows(r)]}
    for i, st in enumerate(STEPS):
        mine = sorted((c for c in calls if c["step"] == st), key=key)
        res = {}
        for wname, pred in (("first", in_first), ("last", in_last)):
            w = [c for c in mine if pred(c)]
            keep = [c for c in w if c["ok"] and (c["t_end"] - t0) // BIN not in flagged]
            res[wname] = {"calls": keep, "excluded": sum(1 for c in w if c["ok"] and (c["t_end"] - t0) // BIN in flagged),
                          "failed": sum(1 for c in w if not c["ok"])}
        for j, m in enumerate(("inner", "call")):
            a = [c[m] for c in res["last"]["calls"] if c[m] is not None]
            b = [c[m] for c in res["first"]["calls"] if c[m] is not None]
            ma, mb = median(a), median(b)
            res[m] = {"n_last": len(a), "n_first": len(b), "last": ma, "first": mb, "ratio": mc.ratio(ma, mb),
                      "ci": bootstrap_ratio(a, b, [BOOT_SEED, i, j]) if a and b else None}
        out[st] = res
    return out


FIRST_PASSES = (("pass 0", (0,)), ("passes 0-1", (0, 1)))


def first_passes(calls: list[dict], tl: dict, rows: list[dict]) -> dict:
    """Exploratory (outside the brief): per step and FIRST_PASSES entry, the ok calls of the first session whose pass
    is in the entry (every worker's pass 0, or passes 0 and 1), ending before the deadline and not in a bin with an
    EXCLUDE_FLAGS flag (as in the headline): the end of the last of them, and per measure their count and median."""
    t0, deadline = tl["t0"], tl["deadline"]
    flagged = {r["bin"] for r in rows if set(r["flags"]) & set(EXCLUDE_FLAGS)}
    first = tl["sessions"][0]["rec"].get("session")
    out = {}
    for st in STEPS:
        for label, passes in FIRST_PASSES:
            cs = [c for c in calls if c["step"] == st and c["ok"] and c["session"] == first and c["pass"] in passes
                  and t0 <= c["t_end"] < deadline and (c["t_end"] - t0) // BIN not in flagged]
            res = {"last_end": max((c["t_end"] for c in cs), default=None)}
            for m in ("inner", "call"):
                v = [c[m] for c in cs if c[m] is not None]
                res[m] = {"n": len(v), "median": median(v)}
            out[(st, label)] = res
    return out


# ------------------------------------------------------------------------------------------------ summary: loading
def load(run_id: str, raw_root: Path, calib: Path, repo_root: Path, notes: list[tuple[str, str]]) -> dict:
    raw = Path(raw_root) / run_id
    rd = mc.Reader(repo_root, calib)
    records, bad_sessions = read_tolerant(rd, raw / "sessions.jsonl")
    calls, bad_calls, skipped = [], 0, 0
    for p in sorted(raw.glob("worker-*.jsonl")):
        recs, b = read_tolerant(rd, p)
        bad_calls += b
        for r in recs or []:
            c = norm_call(r)
            if c is None:
                skipped += 1
            else:
                calls.append(c)
    files = lambda pat: {p.name: b for p in sorted(raw.glob(pat)) if (b := rd.raw(p)) is not None}
    d = {"run_id": run_id, "reader": rd, "raw_label": rd.label(raw), "calib_label": rd.calib_label(),
         "machine": rd.json(Path(calib) / "machine.json"), "records": records or [], "calls": calls,
         "bad": {"sessions": bad_sessions, "calls": bad_calls, "skipped": skipped},
         "typeperf_files": files("typeperf*.csv"), "memory_files": files("memory*.csv"),
         "vmmem_files": files("vmmem*.csv"),
         "conditions": {p.name: rd.json(p) for p in sorted(raw.glob("conditions-*.json"))},
         "notes": list(notes)}
    d["classes"] = core_classes(d["machine"])
    d["tl"] = timeline(d["records"], calls)
    if d["tl"] is None:
        return d
    tl = d["tl"]
    d["in_use"] = []
    for k, v in notes:
        if k == "in_use":
            d["in_use"] += [(a, b, v) for a, b in parse_in_use(v, tl["t0"], max(tl["deadline"], tl["end"]) + BIN)]
    d["bins"] = bin_rows(calls, tl, [(a, b) for a, b, _ in d["in_use"]])
    d["headline"] = headline(calls, tl, d["bins"])
    d["first_passes"] = first_passes(calls, tl, d["bins"])
    d["typeperf"] = typeperf_by_bin(d["typeperf_files"], tl["t0"], len(d["bins"]), d["classes"])
    d["memory"], d["memory_bad"] = memory_samples(d["memory_files"], d["vmmem_files"], d["conditions"])
    return d


# ------------------------------------------------------------------------------------------------- summary: text
f = mc.f
hhmm = mc.hhmm


def minutes_of(t: datetime, t0: datetime) -> str:
    return f"{(t - t0).total_seconds() / 60:.1f}"


def _ci(ci) -> str:
    return "-" if ci is None else f"{ci[0]:.3f}-{ci[1]:.3f}"


def _span(ns) -> str:
    lo, hi = min(ns), max(ns)
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _upper_end(h: dict) -> str:
    """The sentence on what the interval's upper end mostly reflects: the first window's calls (their count over the
    steps and measures with an interval)."""
    ns = [h[st][m]["n_first"] for st in STEPS for m in ("inner", "call") if h[st][m]["ci"] is not None]
    return f" Its upper end mostly reflects the first window's {_span(ns)} calls." if ns else ""


def s_headline(d: dict) -> list[str]:
    tl, h = d["tl"], d["headline"]
    last = (f"[{hhmm(tl['end'] - LAST_WINDOW)}, {hhmm(tl['end'])}] UTC (the run's last call ended before its deadline, "
            "so the last hour is counted back from that call's end)" if h["early_end"]
            else f"[{hhmm(tl['deadline'] - LAST_WINDOW)}, {hhmm(tl['deadline'])}) UTC")
    L = ["## Headline: the last hour against the first 10 minutes", "",
         f"The run's first session started {hhmm(tl['t0'])} UTC; its deadline was {hhmm(tl['deadline'])} UTC. The first "
         f"window is the calls ending in [{hhmm(tl['t0'])}, {hhmm(tl['t0'] + FIRST_WINDOW)}) UTC; the last window is the "
         f"calls ending in {last}. Only calls that ended ok count; calls in bins flagged gap, in use or no calls (below) "
         "are left out.",
         "", "Inner is the compute the entry point reports inside the container; call is the whole sandbox call as the "
         "worker times it (container start and host file I/O included). A ratio above 1 means the later calls took "
         "longer (slower).", "",
         "| step | measure | first 10 min: calls | median (s) | last 60 min: calls | median (s) | last / first | "
         "bootstrap 2.5-97.5% |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for st in STEPS:
        for m in ("inner", "call"):
            x = h[st][m]
            L.append(f"| {st} | {m} | {x['n_first']} | {f(x['first'])} | {x['n_last']} | {f(x['last'])} | "
                     f"{f(x['ratio'])} | {_ci(x['ci'])} |")
    undefined = [f"{st} {m} (first window {h[st][m]['n_first']} usable calls, last window {h[st][m]['n_last']})"
                 for st in STEPS for m in ("inner", "call") if not h[st][m]["n_first"] or not h[st][m]["n_last"]]
    if undefined:
        L += ["", "Not defined, because a window holds no usable call (none ended there, or all were in flagged bins or "
              "failed): " + "; ".join(undefined) + "."]
    L += ["", "Left out of the windows: " + "; ".join(
        f"{st}: {h[st]['first']['excluded']} ok calls in flagged bins in the first window and {h[st]['last']['excluded']} "
        f"in the last, {h[st]['first']['failed'] + h[st]['last']['failed']} failed calls" for st in STEPS)
        + f"; {h['after_deadline']} calls ended at or after the deadline (in no window).",
        "", f"The bootstrap column is a percentile bootstrap over calls: each window's calls resampled independently "
        f"with replacement, {N_BOOT:,} resamples, numpy `default_rng([{BOOT_SEED}, step, measure])` (step 0 train, 1 "
        "predict; measure 0 inner, 1 call), quantiles 2.5% and 97.5%. The interval is how far the ratio of medians "
        "moves when each window's calls are resampled as if independent. Calls running at the same time share the "
        "machine, and the first window's workers ran in step, so it is likely too narrow. It is not a confidence "
        "interval or a guarantee." + _upper_end(h)]
    if h["fewer_workers"]:
        L += ["", f"Warning: in bin{'s' if len(h['fewer_workers']) > 1 else ''} "
              + ", ".join(str(b) for b in h["fewer_workers"]) + f" of the windows fewer workers had a call than the "
              f"run's {tl['first'].get('workers')} (flag `fewer workers` below; the sessions' worker exit codes say "
              "which ended). The load there was lighter than in the rest of the run, so a ratio across it understates "
              "a slowdown; those bins are kept in the headline, as the brief leaves out only gaps and in-use bins."]
    if h["overlap"]:
        L += ["", "The run is shorter than 70 minutes: the two windows overlap."]
    return L + [""]


def s_sessions(d: dict) -> list[str]:
    tl = d["tl"]
    L = ["## Sessions", "", "| session | start (UTC) | end (UTC) | last call (UTC) | exit | workers | worker exit codes | "
         "commit | tracked changes | untracked code | calls |", "|---|---|---|---|---|---:|---|---|---|---|---:|"]
    for s in tl["sessions"]:
        r, e = s["rec"], s["end_rec"] or {}
        codes = e.get("worker_exit_codes") or {}
        codes = ", ".join(f"{k}: {v}" for k, v in sorted(codes.items(), key=lambda kv: mc._proc_key(kv[0]))) or "-"
        L.append(f"| {r.get('session')} | {hhmm(s['start'])} | {hhmm(s['end']) if s['end'] else 'no end record'} | "
                 f"{hhmm(s['last_call'])} | {e.get('exit_reason', '-')} | {r.get('workers')} | {codes} | "
                 f"{str(r.get('git_commit'))[:7]} | {r.get('git_dirty_tracked')} | {r.get('git_untracked_code')} | "
                 f"{s['calls']} |")
    L += [""]
    if tl["gaps"]:
        L += ["Gaps between sessions (from a session's last call to the next session's start): " + "; ".join(
            f"{hhmm(a)} to {hhmm(b)} UTC ({(b - a).total_seconds() / 60:.1f} min)" for a, b in tl["gaps"]) + "."]
    else:
        L += ["Gaps between sessions: none."]
    first = tl["first"]
    card = first.get("card") or {}
    L += ["", f"The fixed unit: `{first.get('model', MODEL)}` on {first.get('n_train')} training rows of "
          f"{card.get('instance', '-')} (card hash {str(card.get('card_hash'))[:16]}), then predict on "
          f"{first.get('n_predict')} rows; seed {first.get('seed')}; {first.get('workers')} workers; image "
          f"{str(first.get('image_id'))[:19]}; limits {json.dumps(first.get('limits'), sort_keys=True)}."]
    if any(d["bad"].values()):
        L += ["", f"Unreadable lines: sessions.jsonl {d['bad']['sessions']}, worker files {d['bad']['calls']}; worker "
              f"records without a step or end time: {d['bad']['skipped']}."]
    other = sum(1 for c in d["calls"] if c["step"] not in STEPS)
    if other:
        L += ["", f"Records of other steps (a work folder that could not be made): {other}."]
    return L + [""]


def s_bins(d: dict) -> list[str]:
    tl = d["tl"]
    L = ["## Calls per 10-minute bin", "",
         "A call belongs to the bin its end falls in. Medians over the bin's ok calls; ratio = the bin's median over "
         "bin 0's. Workers = workers with a call ending in the bin. Flags that leave a bin out of the headline: gap "
         "(overlaps a gap between sessions), in use (overlaps a researcher's note), no calls (none while the run was "
         "live). Flags that only inform: after the deadline (the bin starts at or after it), deadline inside (the "
         "deadline falls inside the bin; its calls that ended before the deadline count in the headline), fewer "
         "workers (a bin wholly inside the run, with no gap, where fewer workers had a call than the run's count). "
         "Calls ending at or after the deadline are in neither headline window.", "",
         "| bin | minutes | from (UTC) | workers | train ok/failed | inner (s) | ratio | call (s) | ratio | "
         "predict ok/failed | inner (s) | ratio | call (s) | ratio | flags |",
         "|---:|---|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in d["bins"]:
        cells = []
        for st in STEPS:
            x = r[st]
            cells.append(f"{x['ok']}/{x['failed']} | {f(x['inner'])} | {f(x['inner_ratio'])} | {f(x['call'])} | "
                         f"{f(x['call_ratio'])}")
        L.append(f"| {r['bin']} | {minutes_of(r['start'], tl['t0'])}-{minutes_of(r['end'], tl['t0'])} | "
                 f"{hhmm(r['start'])} | {r['workers']} | {' | '.join(cells)} | {', '.join(r['flags']) or '-'} |")
    if d["in_use"]:
        L += ["", "In use (the researcher's notes, UTC): " + "; ".join(f"`{v}` = {hhmm(a)} to {hhmm(b)}"
                                                                        for a, b, v in d["in_use"]) + "."]
    unused = [v for k, v in d["notes"] if k == "in_use" and not any(v == x for _, _, x in d["in_use"])]
    if unused:
        L += ["", "Notes that overlap no part of the run: " + ", ".join(f"`{v}`" for v in unused) + "."]
    other = [(k, v) for k, v in d["notes"] if k != "in_use"]
    if other:
        L += ["", "Other notes: " + "; ".join(f"{k} = {v}" for k, v in other) + "."]
    return [mc.scrub_home(x) for x in L] + [""]


def s_first_passes(d: dict) -> list[str]:
    tl, h, fp = d["tl"], d["headline"], d["first_passes"]
    b1 = next((r["predict"] for r in d["bins"] if r["bin"] == 1), None)
    bin1 = (f" (bin 1's predict medians are already {f(b1['inner_ratio'])} (inner) and {f(b1['call_ratio'])} (call) "
            "times bin 0's)" if b1 and b1["inner_ratio"] is not None and b1["call_ratio"] is not None else "")
    first = tl["sessions"][0]["rec"].get("session")
    L = ["## Exploratory: the first passes", "",
         "Exploratory, outside the brief; the headline above stays the headline. The first 10-minute window mixes the "
         f"run's start with the settled state{bin1}; this section shows how much faster (or slower) the very first "
         "calls were. "
         f"Per step and measure: the median over the first session's ({first}) first pass of every worker (pass 0) and "
         "over its first two passes (passes 0-1), against the headline's last-60-minute median (last hour over first "
         "passes; above 1 means the last hour was slower). Only calls that ended ok count, and calls in bins flagged "
         "gap, in use or no calls are left out, as in the headline. No interval is computed.", "",
         "| step | measure | passes | calls | median (s) | last of these calls ended (UTC) | minutes from start | "
         "last 60 min: median (s) | last hour / first passes |",
         "|---|---|---|---:|---:|---|---:|---:|---:|"]
    for st in STEPS:
        for m in ("inner", "call"):
            for label, _ in FIRST_PASSES:
                x = fp[(st, label)]
                end = x["last_end"]
                L.append(f"| {st} | {m} | {label} | {x[m]['n']} | {f(x[m]['median'])} | {hhmm(end)} | "
                         f"{minutes_of(end, tl['t0']) if end else '-'} | {f(h[st][m]['last'])} | "
                         f"{f(mc.ratio(h[st][m]['last'], x[m]['median']))} |")
    return L + [""]


def s_typeperf(d: dict) -> list[str]:
    tp = d["typeperf"]
    L = ["## Processors per bin (typeperf)", ""]
    if not d["typeperf_files"]:
        return L + ["Not available: no typeperf CSV in the run folder.", ""]
    if not tp["cells"]:
        return L + ["No typeperf sample falls in a bin.", ""]
    classes = tp["classes"]
    L += ["Per bin and core class: mean busy % (`% Processor Time`), mean `% Processor Utility` and mean clock (MHz) "
          "over the class's logical processors and the bin's samples. Core classes from the calibration's machine.json "
          "(EfficiencyClass and SchedulingClass per logical processor; names as in analysis/machine_calibration.py). "
          "Clock from " + (" / ".join(f"`{s}`" for s in tp["sources"]) or "no counter") + ". `% Processor Utility` "
          "counts work relative to the nominal (base) clock, so it exceeds 100 when cores run above base.", "",
          "Sample times are converted to UTC by the bias in each CSV's header, keeping their fractional seconds, and "
          "each sample is placed in the bin its timestamp falls in. The rate counters (busy %, utility %, "
          "`% Processor Performance` and `Actual Frequency`, the ones typeperf leaves blank in its first row) are "
          "averages over the interval before the timestamp: a bin's first sample can cover up to a minute before the "
          "bin's start, and the part of the bin after its last sample is covered by the next bin's first sample.", "",
          "| bin | samples | " + " | ".join(f"{c} busy % | utility % | clock" for c in classes) + " |",
          "|---:|---:|" + "---:|---:|---:|" * len(classes)]
    for r in d["bins"]:
        b = r["bin"]
        cells = []
        for c in classes:
            x = tp["cells"].get((b, c)) or {}
            cells.append(f"{f(x.get('busy'), 1)} | {f(x.get('util'), 1)} | {f(x.get('clock'), 0)}")
        L.append(f"| {b} | {tp['samples'].get(b, 0)} | {' | '.join(cells)} |")
    procs = {c: max((v["procs"] for (_, cc), v in tp["cells"].items() if cc == c), default=0) for c in classes}
    L += ["", "Processors per class: " + ", ".join(f"{c} {n}" for c, n in procs.items()) + "."
          + (f" Samples whose time could not be read: {tp['bad_times']}." if tp["bad_times"] else "")
          + (f" Samples outside the bins: {tp['outside']}." if tp["outside"] else ""),
          "", "The samples column counts typeperf rows, each CSV's first row included. typeperf writes its first row "
          "one interval (1 minute) after it starts, with the rate counters blank, and no row for the part interval "
          "when it is stopped. So the bin holding a session's first row has one row without busy %, utility % or "
          "clock: there those values rest on the rows stamped from about 2 minutes after the session's start, and the "
          "session's first minute or so is not sampled.",
          "", "typeperf shows the whole machine (Docker, WSL, the workers' host side and the sampler included), not "
          "which container ran on which core."]
    return L + [""]


SRC_WORDS = (("typeperf", "typeperf's memory CSVs"), ("get-process", "the Get-Process fallback"),
             ("conditions", "the conditions records"))


def _n_samples(p: dict) -> str:
    parts = [f"{p['by_src'][k]} from {w}" for k, w in SRC_WORDS if p["by_src"].get(k)]
    return f"{p['n']} {mc._plural(p['n'], 'sample', 'samples')}: " + ", ".join(parts)


def s_memory(d: dict) -> list[str]:
    L = ["## Memory", "",
         f"Samples: typeperf every {MEMORY_S // 60} minutes (its first row comes one interval after it starts, and the "
         "part interval at its stop is not sampled), and the readings in the conditions records at each session's "
         "start and end (vmmemWSL by Get-Process, the commit charge by a one-shot typeperf). Each memory sample is a "
         "reading at its timestamp, not an average over the interval before it; its time keeps its fractional "
         "seconds, and bins.csv places it in the bin that time falls in.", ""]
    s = d["memory"]
    bad = d["memory_bad"]
    if not s:
        why = ("the memory CSVs hold no sample row (a session shorter than one interval has none)"
               if d["memory_files"] or d["vmmem_files"] else "no memory CSV in the run folder")
        return L + [f"Not available: {why}, and no conditions record holds a reading.", ""]
    vm, pct = peak(s, "vmmem"), peak(s, "pct")
    if vm:
        L += [f"- WSL (vmmemWSL private bytes): peak {vm['value'] / GIB:.2f} GiB at {hhmm(vm['t'])} UTC; first sample "
              f"{vm['first'] / GIB:.2f} GiB, last {vm['last'] / GIB:.2f} GiB ({_n_samples(vm)})."]
    else:
        L += ["- WSL (vmmemWSL private bytes): no sample."]
    if pct:
        lim = pct["sample"].get("limit")
        L += [f"- Commit charge (`% Committed Bytes In Use`): peak {pct['value']:.1f} % at {hhmm(pct['t'])} UTC"
              + (f" (commit limit then {lim / GIB:.1f} GiB)" if lim else "") + f"; first {pct['first']:.1f} %, last "
              f"{pct['last']:.1f} % ({_n_samples(pct)})."]
    else:
        L += ["- Commit charge: no sample."]
    if bad["bad_time"]:
        L += [f"- Samples whose time could not be read: {bad['bad_time']}."]
    if bad["no_value"]:
        L += [f"- Samples with a time but no value: {bad['no_value']}."]
    return L + [""]


T_MIN = datetime.min.replace(tzinfo=timezone.utc)


def _utc_or_none(c) -> datetime | None:
    try:
        return mc.utc(c["utc"])
    except (KeyError, TypeError, ValueError):
        return None


def s_conditions(d: dict) -> list[str]:
    L = ["## Conditions at each session's start and end", ""]
    if not d["conditions"]:
        return L + ["Not available: no conditions-*.json in the run folder.", ""]
    m = d["machine"] or {}
    cal = GUID_RE.search(str((m.get("notes") or {}).get("power_overlay_ac") or ""))
    L += ["| file | UTC | power plan | AC power-mode overlay | battery (status, %) | docker NCPU | docker MemTotal (GiB) | "
          "docker | image | WSL | .wslconfig | vmmemWSL (GiB) | commit % |",
          "|---|---|---|---|---|---:|---:|---|---|---|---|---:|---:|"]
    for name, c in sorted(d["conditions"].items(), key=lambda kv: (_utc_or_none(kv[1]) is None, _utc_or_none(kv[1])
                                                                   or T_MIN, kv[0])):
        p = (c or {}).get("parsed") or {}
        bat = "; ".join(f"{b.get('status')}, {b.get('charge_pct')}" for b in p.get("battery") or []) or "none read"
        mem = p.get("docker_memtotal_bytes")
        when = hhmm(_utc_or_none(c))
        L.append(f"| {name} | {when} | {p.get('power_plan_name') or '-'} | {p.get('power_overlay_ac') or '-'} | {bat} | "
                 f"{p.get('docker_ncpu') or '-'} | {f(mem / GIB, 2) if mem else '-'} | {p.get('docker_server') or '-'} | "
                 f"{str(p.get('image_id') or '-')[:19]} | {p.get('wsl_version') or '-'} | "
                 f"{p.get('wslconfig_memory') or '-'} | {f(p.get('vmmem_private_gib'), 2)} | {f(p.get('commit_pct'), 1)} |")
    # BatteryStatus 2: "The system has access to AC so no battery is being discharged" (Win32_Battery,
    # https://learn.microsoft.com/en-us/windows/win32/cimwin32prov/win32-battery)
    L += ["", "The calibration recorded the AC overlay " + (f"{cal.group(0).lower()}" if cal else "(not read)")
          + f" with the power mode reported as {m.get('power_mode') or 'not recorded'} (machine.json). The battery "
          "column is Win32_Battery's BatteryStatus and EstimatedChargeRemaining as read (BatteryStatus 2 means on AC "
          "power, as Windows reports it); the calibration's notes in machine.json give its own reading."]
    return [mc.scrub_home(x) for x in L] + [""]


def s_inputs(d: dict) -> list[str]:
    rd = d["reader"]
    L = ["## Inputs", "", f"Run folder `{d['raw_label']}`; calibration `{d['calib_label']}`. Every file read, with the "
         "first 12 hex digits of its SHA256 (the full digests are in meta.json):", "", "| input | SHA256 | bytes |",
         "|---|---|---:|"]
    L += [f"| `{k}` | {v['sha256'][:12]} | {v['bytes']} |" for k, v in sorted(rd.inputs.items())]
    if rd.absent:
        L += ["", "Not present: " + ", ".join(f"`{a}`" for a in sorted(set(rd.absent))) + "."]
    return L + [""]


def _wsl_memory(d: dict) -> str | None:
    """The .wslconfig memory line of the earliest conditions record that has one."""
    recs = sorted(d["conditions"].items(), key=lambda kv: (_utc_or_none(kv[1]) is None, _utc_or_none(kv[1]) or T_MIN,
                                                           kv[0]))
    return next((w for _, c in recs if (w := ((c or {}).get("parsed") or {}).get("wslconfig_memory"))), None)


def _fit_line(d: dict) -> str:
    """Whether the run's containers at their memory limit fit in WSL's memory: not shown (the model is small)."""
    first = d["tl"]["first"]
    w, lim = first.get("workers"), str((first.get("limits") or {}).get("memory") or "")
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*g[b]?\s*", lim, re.IGNORECASE)
    each = float(m[1]) if m else None
    limit = (f"{each:g} GB limit each" + (f" ({w * each:g} GB)" if isinstance(w, int) else "") if each is not None
             else f"memory limit ({lim or 'not recorded'}) each")
    wsl = _wsl_memory(d)
    vm = peak(d.get("memory") or [], "vmmem")
    who = f"{w} containers" if w is not None else "the run's containers"
    return (f"- Whether {who} at their {limit} fit in WSL's memory ("
            + (f"`{wsl}` in .wslconfig, the conditions above" if wsl else "not recorded in the conditions") + ")."
            + (f" This run's model peaked WSL at {vm['value'] / GIB:.2f} GiB." if vm else ""))


def s_not_shown(d: dict) -> list[str]:
    tl = d["tl"]
    noted = any(k == "in_use" for k, _ in d["notes"])
    return ["## What this run does not show", "",
            "- One fixed model (LightGBM, 1,000 trees of 31 leaves) on one card, in containers of 1 CPU and 3 GB. A real "
            "proposal's model, steps and memory differ, and a real proposal can use up to its 3 GB.",
            _fit_line(d),
            f"- {(tl['end'] - tl['t0']).total_seconds() / 3600:.1f} hours of load. Hours 3-336 of the grid are not "
            "measured: Windows' nightly maintenance and Defender scans, memory creep, Docker and WSL state after "
            "thousands of container starts, and Windows updates once the pause ends.",
            "- Not real proposals at 6 at once: the harness runs at most 3 (`N_SLOTS = 3`), and measuring real "
            "proposals at 6 needs a change to N_SLOTS, a reviewed proposal for the researcher after G1 "
            "(docs/h285-g1-runs.md §5).",
            "- Not why the speed changed, if it did: heat, power limits and other load are not told apart. typeperf "
            "shows the whole machine, not which container ran on which core.",
            "- The workers start together, so their first calls run in step; later they drift apart, so the first "
            "window differs from the last in more than temperature.",
            "- Whether the machine was cool at the start is not recorded here (idle time before the run is not "
            "measured). " + ("Bins are flagged in use only where the researcher's notes say so; idleness was not "
                             "checked otherwise." if noted else
                             "No bin is flagged in use because no note was given, not because idleness was checked."),
            "- These conditions only (the table above). The run chooses nothing: the slot count, scaling the time limits "
            "and the prompt's figures, spend accounting on the 285H and running the grid on the 285H alone stay with "
            "the researcher at G1.", ""]


def build_summary(d: dict) -> str:
    L = [f"# Heavy fixed load on the 285H: {d['run_id']}", "",
         "Generated by `analysis/soak.py summarise` from the run's raw files; do not edit by hand. Exploratory "
         "(docs/h285-g1-runs.md §3): no hypothesis is tested. Quantiles: numpy `quantile(method=\"linear\")`.", ""]
    if d["tl"] is None:
        L += ["No session start record in `sessions.jsonl`: nothing to summarise.", ""] + s_inputs(d)
        return LF.join(L).rstrip(LF) + LF
    for part in (s_headline, s_sessions, s_bins, s_first_passes, s_typeperf, s_memory, s_conditions, s_inputs,
                 s_not_shown):
        L += part(d)
    return LF.join(L).rstrip(LF) + LF


def bins_csv(d: dict) -> str:
    classes = d["typeperf"]["classes"] if d.get("typeperf") else []
    slug = lambda c: re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
    cols = ["bin", "from_min", "to_min", "from_utc", "to_utc", "flags", "workers"]
    for st in STEPS:
        cols += [f"{st}_ok", f"{st}_failed", f"{st}_median_inner_s", f"{st}_inner_ratio", f"{st}_median_call_s",
                 f"{st}_call_ratio"]
    cols += ["typeperf_samples"] + [f"{slug(c)}_{x}" for c in classes for x in ("busy_pct", "utility_pct", "clock_mhz")]
    cols += ["vmmem_gib_max", "commit_pct_max"]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=LF)
    w.writerow(cols)
    num = lambda x, n: "" if x is None else f"{x:.{n}f}"
    tl = d["tl"]
    for r in d["bins"]:
        row = [r["bin"], minutes_of(r["start"], tl["t0"]), minutes_of(r["end"], tl["t0"]), hhmm(r["start"]),
               hhmm(r["end"]), ";".join(r["flags"]), r["workers"]]
        for st in STEPS:
            x = r[st]
            row += [x["ok"], x["failed"], num(x["inner"], 3), num(x["inner_ratio"], 3), num(x["call"], 3),
                    num(x["call_ratio"], 3)]
        row.append(d["typeperf"]["samples"].get(r["bin"], 0))
        for c in classes:
            x = d["typeperf"]["cells"].get((r["bin"], c)) or {}
            row += [num(x.get("busy"), 1), num(x.get("util"), 1), num(x.get("clock"), 0)]
        mem = [s for s in d["memory"] if r["start"] <= s["t"] < r["end"]]
        vm = [s["vmmem"] for s in mem if "vmmem" in s]
        pc = [s["pct"] for s in mem if "pct" in s]
        row += [num(max(vm) / GIB if vm else None, 2), num(max(pc) if pc else None, 1)]
        w.writerow(row)
    return buf.getvalue()


def summarise(run_id: str, notes: list[tuple[str, str]] = (), calib: Path | None = None,
              repo_root: Path = REPO_ROOT, raw_root: Path | None = None, out_root: Path | None = None) -> str:
    """Write <out_root>/<run_id>/summary.md, bins.csv and meta.json; return the summary's text. Reads files only."""
    if not valid_run_id(run_id):
        raise ValueError(f"the run id must be a folder name, never a path: {run_id!r}")
    repo_root = Path(repo_root)
    calib = Path(calib) if calib else repo_root / CALIB_DIR
    raw_root = Path(raw_root) if raw_root else repo_root / RAW_DIR
    out = (Path(out_root) if out_root else repo_root / OUT_DIR) / run_id
    git = mc.git_state(repo_root)  # harness/gitstate.py's commit and two flags, before anything is written
    d = load(run_id, raw_root, calib, repo_root, list(notes))
    text = build_summary(d)
    out.mkdir(parents=True, exist_ok=True)
    mc.write_text(out / "summary.md", text)
    files = {"summary.md": text}
    if d["tl"] is not None:
        files["bins.csv"] = bins_csv(d)
        mc.write_text(out / "bins.csv", files["bins.csv"])
    rd, tl = d["reader"], d["tl"]
    last_end = max(s["end"] or s["last_call"] or s["start"] for s in tl["sessions"]) if tl else None
    meta = {"experiment": "soak", "run_id": run_id, "step": "summarise", "script": "analysis/soak.py",
            "exploratory": True, "prereg_version": None, **git, "raw_dir": d["raw_label"], "calib_dir": d["calib_label"],
            "inputs": [{"path": k, **v} for k, v in sorted(rd.inputs.items())], "absent": sorted(set(rd.absent)),
            "outputs": {k: {"sha256": mc.sha256_bytes(v.encode("utf-8"))} for k, v in files.items()},
            "notes": [{"key": k, "value": v} for k, v in d["notes"]],
            "params": {"bin_minutes": BIN.total_seconds() / 60, "first_window_minutes": FIRST_WINDOW.total_seconds() / 60,
                       "last_window_minutes": LAST_WINDOW.total_seconds() / 60, "n_boot": N_BOOT, "boot_seed": BOOT_SEED},
            "conditions": scrub_host(d["conditions"]), "sessions": d["records"],
            "first_start_utc": tl["t0"].isoformat() if tl else None,
            "deadline_utc": tl["deadline"].isoformat() if tl else None,
            "last_end_utc": last_end.isoformat() if last_end else None,
            "created_utc": now_utc().isoformat()}
    mc.write_json(out / "meta.json", meta)
    return text


# -------------------------------------------------------------------------------------------------------------- CLI
def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    r = sub.add_parser("run", help="the parent: samplers, workers, session records")
    r.add_argument("--run-id", required=True, type=run_id_arg)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--minutes", type=int, default=120)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--calib-dir", default=CALIB_DIR, help="the calibration folder whose machine.json lists the processors")
    w = sub.add_parser("worker", help="one worker (started by run)")
    w.add_argument("--run-id", required=True, type=run_id_arg)
    w.add_argument("--k", type=int, required=True)
    w.add_argument("--seed", type=int, required=True)
    w.add_argument("--deadline", required=True, help="ISO UTC time; no pass starts at or after it")
    w.add_argument("--session", default="", help="the parent's session id, written into every record")
    c = sub.add_parser("conditions", help="one JSON of the machine's conditions now")
    c.add_argument("--out", required=True)
    s = sub.add_parser("summarise", help="summary.md, bins.csv and meta.json from the raw files")
    s.add_argument("--run-id", required=True, type=run_id_arg)
    s.add_argument("--note", action="append", default=[], type=lambda x: mc._pair(x, "--note"), metavar="KEY=VALUE",
                   help="in_use=HH:MM-HH:MM (UTC) marks minutes the researcher used the machine (repeatable)")
    s.add_argument("--calib-dir", default=CALIB_DIR)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.step == "run":
        if a.workers < 1 or a.minutes < 1:
            raise SystemExit("--workers and --minutes must be at least 1")
        return run(a)
    if a.step == "worker":
        return worker(a)
    if a.step == "conditions":
        out = Path(a.out)
        if out.exists():
            print(f"refused: {a.out} exists")
            return 1
        out.parent.mkdir(parents=True, exist_ok=True)
        mc.write_json(out, conditions())
        print(json.dumps(json.loads(out.read_text(encoding="utf-8"))["parsed"]))
        return 0
    try:
        text = summarise(a.run_id, a.note, REPO_ROOT / a.calib_dir)
    except ValueError as e:
        raise SystemExit(str(e))
    print(text[: text.find("## Calls per")] if "## Calls per" in text else text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
