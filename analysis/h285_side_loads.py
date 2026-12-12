r"""Loads Claude ran beside timed runs on the 285H, for PREREG §11 (exploratory; operational fields only): the two
TaskStop carry-overs (the researcher on #67, 2026-11-01, item 3) and the CPU of the watchers (item 10). No unit, score,
outcome or gate log is read.

    uv run python analysis/h285_side_loads.py stops --transcript <main session .jsonl> --tasks <its tasks folder>
    uv run python analysis/h285_side_loads.py watcher-cpu [--calls 12] [--repo .]

**stops** reads the main transcript only up to the size #153's record holds (``leftover_monitors.recorded_reads``;
the researcher's rule of 2026-11-01), and from it only each TaskStop's input and time, each Bash, PowerShell or Monitor
call's input and time, the task id a call's result names (a regex, nothing else of the result) and the lines' Claude
Code version. For each stop in ``CARRY_OVERS`` it writes the stopped call's tool, whether the call was backgrounded
explicitly (``run_in_background``) or moved to the background, its command, the Claude Code version, and its task
output file's creation and last-write times and size, and whether that file holds only Claude Code's ``[killed]``
marker (nothing else of it is read). From that it says whether the file shows the job ended at its stop: it does only
if a job that outlived the stop would have written to the file later. For the loop of 2026-10-15 that depends on
whether the file it waited on ever held what it waited for, which is read as a yes or no. For the loop of 2026-10-28,
whose condition called ``detach status`` on every job record, it also gives how many job records there were at the
stop (by their ``started_utc``, as watcher-cpu counts them) and, from watcher-cpu's figures in ``meta.json``, how long
and how much CPU such a call takes.

**watcher-cpu** measures, in a pause (nothing timed live), the CPU of what the watchers ran beside timed runs: a
``detach status`` call (``uv run python -m bottomless.detach status``, as each watcher ran it, from ``--repo``) and
the memory reading (``GlobalMemoryStatusEx``, in the watcher's own process). A ``detach status`` call starts a
PowerShell for each job record it reports on (``bottomless.detach.alive``), so it is measured for no record, one and
eight, on probe records made for the purpose (``results/raw/runs/cpu-probe-w*``, removed afterwards). The timed calls
never run on a real job's record, and no real job's log is read: the real records are read only to check that no job
is alive and for their start times. CPU is counted two ways: the processes the call starts, from a Windows job
object holding this process and everything it starts (checked first on a child that burns a known CPU time), and the
whole machine's
busy CPU over the calls less its rate in idle stretches before and after (this also catches the WMI service's work for
the PowerShell queries, and any scanning of new processes). Each watcher's calls per hour follow from its code
(``WATCHERS``: its sleep, plus the call's own time); the watchers are scripts in my scratchpad, not in the repository.
A watcher that asked about every job (no ``--name``) reported on every record in ``results/raw/runs``; how many there
were at its start and end is counted from the records' ``started_utc`` (a name started again rewrites its record, so
a record counts from its last start). Not measured: reading each record's whole log, which ``detach status`` does to
take its last line (the probe records' logs are one line); each watcher's own reads of the run's files every loop; the
load trial watcher's ``--progress`` call; the Monitor pipes on the watchers' output (the leftovers are #153's); and
checks by hand.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    import leftover_monitors as lm  # run as a script: its own folder comes first on sys.path
except ImportError:
    from analysis import leftover_monitors as lm

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD = REPO_ROOT / "results" / "contention" / "side-loads-20261101"
KILLED = b"\n[killed]\n"  # what Claude Code writes to a stopped job's output file
JUDGE_S1 = "https://github.com/raimondasl/bottomless/issues/67#issuecomment-6461925595"
CARRY_OVERS = {  # task id: what it ran beside, and what a job that outlived its stop would have written, and when
    "bip4gopsq": {"beside": "the GLM trial's session 2 (2026-10-15)",
                  "waits_on": ("bvs0hbczo.output", (b"STARTED", b"EXIT")),
                  "shape": "a plain loop: no Monitor, pipe or subshell",
                  "would_write": "a `cat` of the file it waited on, once that file held STARTED or EXIT",
                  "next_end": ("2026-10-18T02:10:47Z", "Claude's restart (#153's end events)")},
    "bry3jw8qe": {"beside": "judge session 1 (2026-10-28, 05:27:01-05:55:36 UTC, " + JUDGE_S1 + ")",
                  "until": "2026-10-28T05:55:36Z", "status_call": True,
                  "shape": "its loop condition is a pipe, run once per pass, so it is not the plain loop item 3 names "
                           "(it is not a Monitor or a following `tail`)",
                  "would_write": "the date (`date -u`) within one poll after judge session 1's job ended (a 30 s "
                                 "sleep and a `detach status` call on every job record; that call's time is in "
                                 "`watcher-cpu.md`)",
                  "next_end": ("2026-10-30T13:35:18Z", "the 285H's restart (#153's end events)")},
}
# script, what it watched beside timed runs, its detach status call ("all" jobs or "name"), its sleep between checks
# of the job (s; monitor_full.py's 120 is the least gap between checks, the others a loop's sleep), its sleep between
# memory readings (s, None: none), first and last launch (UTC, from the transcript's tool inputs)
WATCHERS = [
    ("monitor_luna24.py", "the 285H load trial", "all", 60, None, "2026-10-16T16:04", "2026-10-17T02:48"),
    ("monitor_run.py", "the trial loops, M2's pilots and controls session 1", "all", 60, None,
     "2026-10-17T02:48", "2026-10-21T21:09"),
    ("monitor_grid.py", "the F1 grid's sessions, F0/F3 session 1 and the start of session 2", "all", 60, None,
     "2026-10-22T02:43", "2026-10-27T13:48"),
    ("monitor_gate.py", "the Occam pilot", "all", 30, None, "2026-10-27T06:21", "2026-10-27T06:52"),
    ("monitor_grid_rearm.py", "the rest of F0/F3 session 2", "all", 60, None, "2026-10-27T14:18", "2026-10-28T01:37"),
    # a --name watcher's launches feed only the date column, so they are given as dates
    ("monitor_full.py", "judge sessions 1-7 and Occam sessions 1-16", "name", 120, 30, "2026-10-28", "2026-10-30"),
    ("monitor_f0f3.py", "F0/F3 sessions 3-4", "name", 60, 60, "2026-10-30", "2026-10-31"),
]
PROBE = "cpu-probe-w"


# -------------------------------------------------------------------------------------------------------------- stops
def stops(transcript: str, tasks: Path, repo: Path) -> None:
    reads, upto = lm.recorded_reads()
    started = [json.loads(p.read_text(encoding="utf-8")).get("started_utc", "")
               for p in (repo / "results" / "raw" / "runs").glob("*/launch.json")
               if not p.parent.name.startswith(PROBE)]
    wc = (json.loads((RECORD / "meta.json").read_text(encoding="utf-8")).get("watcher_cpu")
          if (RECORD / "meta.json").exists() else None)
    rows = lm.capped(transcript, reads)
    if rows is None:
        raise SystemExit("the transcript is not one that #153's record lists")
    launch, task, stop_at, versions = {}, {}, {}, []
    for _, d in rows:
        t, m = d.get("timestamp"), d.get("message")
        if t and d.get("version"):
            versions.append((lm.ts(t), d["version"]))
        if not t or not isinstance(m, dict) or not isinstance(m.get("content"), list):
            continue
        for c in m["content"]:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use":
                inp = c.get("input") or {}
                if c.get("name") in ("Bash", "PowerShell", "Monitor"):
                    launch[c["id"]] = (lm.ts(t), c["name"], bool(inp.get("run_in_background")),
                                       inp.get("command") or "")
                if c.get("name") == "TaskStop" and (inp.get("task_id") or inp.get("shell_id")) in CARRY_OVERS:
                    stop_at[inp.get("task_id") or inp.get("shell_id")] = lm.ts(t)
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in launch:
                mm = re.search(r"(?:with ID:? |\(ID: |Monitor started \(task |task_id\W+)(\w+)",
                               json.dumps(c.get("content")))
                if mm and mm.group(1) in CARRY_OVERS:
                    task[mm.group(1)] = launch[c["tool_use_id"]]
    if set(stop_at) != set(CARRY_OVERS) or set(task) != set(CARRY_OVERS):
        raise SystemExit("a carry-over's stop or launch is not in the transcript's recorded part")
    out = ["# The two TaskStop carry-overs beside timed runs on the 285H (`analysis/h285_side_loads.py stops`)", "",
           f"Read from the main transcript up to its size at {lm.ts(upto):%Y-%m-%d %H:%M} UTC (#153's `meta.json`): "
           "tool inputs, the task id each launch's result names, and the lines' Claude Code version. Each stopped "
           "job's task output file is read only to check whether it holds Claude Code's stop marker "
           "(`\\n[killed]\\n`) and nothing else. For the Oct 15 loop, the task output file it waited on is read only "
           "to check whether it holds STARTED or EXIT, and its last-write time is given. Times are UTC.", ""]
    facts = {}
    for tid, co in CARRY_OVERS.items():
        st = stop_at[tid]
        lt, tool, bg, cmd = task[tid]
        ver = max((v for v in versions if v[0] <= st), default=(None, "unknown"))[1]
        f = tasks / f"{tid}.output"
        if not f.is_file():
            raise SystemExit(f"{tid}: its task output file is missing")
        stt = f.stat()
        created = datetime.fromtimestamp(getattr(stt, "st_birthtime", stt.st_ctime), timezone.utc)
        written = datetime.fromtimestamp(stt.st_mtime, timezone.utc)
        only_marker = f.read_bytes() == KILLED
        ends_at_stop = only_marker and timedelta(0) <= written - st <= timedelta(seconds=1)
        lines = [f"## {tid}, stopped {st:%Y-%m-%d %H:%M:%S.%f}"[:-3] + f" UTC, beside {co['beside']}", "",
                 f"- **Tool and shape:** {tool}, launched {lt:%Y-%m-%d %H:%M:%S}, "
                 + ("explicitly backgrounded (`run_in_background`)" if bg else "moved to the background")
                 + f"; Claude Code {ver}; {co['shape']}. Command:", "", "  ```",
                 "  " + lm.scrub(cmd).replace("\n", "\n  "), "  ```",
                 f"- **Task output file:** created {created:%Y-%m-%d %H:%M:%S.%f}"[:-3]
                 + f", last written {written:%Y-%m-%d %H:%M:%S.%f}"[:-3] + f" ({(written - st).total_seconds():+.3f} s "
                 f"from the stop), {stt.st_size} bytes; it holds "
                 + ("only Claude Code's stop marker." if only_marker else "more than the stop marker."),
                 f"- **A job that outlived the stop would have written** {co['would_write']}."]
        if "waits_on" in co:
            name, marks = co["waits_on"]
            w = tasks / name
            held = w.is_file() and any(x in w.read_bytes() for x in marks)
            last = (f", last written {datetime.fromtimestamp(w.stat().st_mtime, timezone.utc):%Y-%m-%d %H:%M:%S}"
                    if w.is_file() else ", which is missing")
            lines.append(f"- **The file it waited on** (`{name}`) {'held' if held else 'never held'} "
                         f"{' or '.join(x.decode() for x in marks)}{last}.")
            shown = ends_at_stop and held
            why = ("so a job that outlived the stop would also have written nothing, and the output file can't show "
                   "that it ended" if not held else "and nothing was written after the stop")
        else:
            shown = ends_at_stop
            why = (f"and nothing was written after the stop, so it had ended before {lm.ts(co['until']):%H:%M:%S} "
                   "plus one poll; only the stop could have ended it before then" if ends_at_stop
                   else "but the file was written after the stop")
        facts_extra = {}
        if co.get("status_call"):
            n = sum(1 for x in started if x and lm.ts(x) <= st)
            est = ""
            if wc:
                b, per = wc["detach_status"]["0 records"], wc["per_record"]
                est = (f" By watcher-cpu's figures (measured {wc['utc'][:16].replace('T', ' ')} UTC, on probe records "
                       f"with one-line logs, in a pause), a call reporting on {n} records takes about "
                       f"{b['wall_s'] + n * per['wall_s']:.0f} s and {b['tree_cpu_s'] + n * per['tree_cpu_s']:.0f} "
                       "CPU-s; reading the real records' whole logs, and the load beside the timed run, are not in "
                       "that.")
            lines.append(f"- **The `detach status` call running at the stop** went on by itself, a job's running "
                         "programs carrying on after a stop (decisions 2026-11-01). It reported on every job record: "
                         f"{n} by their start times (a name started again counts from its last start).{est}")
            facts_extra = {"job_records_at_stop": n}
        end_t, end_what = co["next_end"]
        lines.append(f"- **The loop shown to have ended at its stop: {'yes' if shown else 'no'}** ({why})."
                     + ("" if shown else f" If it outlived the stop, it could have run until {end_what} at "
                                         f"{lm.ts(end_t):%Y-%m-%d %H:%M:%S} UTC."))
        out += lines + [""]
        facts[tid] = {"stopped_utc": st.isoformat(), "tool": tool, "run_in_background": bg,
                      "launched_utc": lt.isoformat(), "claude_code": ver, "output_created_utc": created.isoformat(),
                      "output_last_write_utc": written.isoformat(), "output_bytes": stt.st_size,
                      "output_only_stop_marker": only_marker, "loop_shown_ended_at_stop": shown, **facts_extra}
    RECORD.mkdir(parents=True, exist_ok=True)
    lm.write(RECORD / "stops.md", "\n".join(out))
    update_meta("stops", {"transcript": reads[lm.read_key(transcript)], "transcripts_upto_utc": upto,
                          "tasks_folder": lm.scrub(str(tasks)), "carry_overs": facts})
    print(f"wrote {(RECORD / 'stops.md').relative_to(REPO_ROOT)}")


# -------------------------------------------------------------------------------------------------------- watcher-cpu
class _Acct(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


class _Mem(ctypes.Structure):  # MEMORYSTATUSEX, as the watchers' mem_pct reads it
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
               [(n, ctypes.c_ulonglong) for n in ("t", "a", "tp", "ap", "tv", "av", "ae")]


K32 = ctypes.WinDLL("kernel32", use_last_error=True) if sys.platform == "win32" else None
if K32:
    K32.GetCurrentProcess.restype = wintypes.HANDLE
    K32.CreateJobObjectW.restype = wintypes.HANDLE
    K32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    K32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.c_void_p]
    K32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    K32.GetPriorityClass.restype = wintypes.DWORD


def _job():
    job = K32.CreateJobObjectW(None, None)
    if not job or not K32.AssignProcessToJobObject(job, K32.GetCurrentProcess()):
        raise SystemExit(f"no job object (error {ctypes.get_last_error()})")
    return job


def _tree_cpu(job) -> tuple[float, int]:
    """CPU seconds of everything in the job except this process, and how many processes the job has held."""
    a = _Acct()
    if not K32.QueryInformationJobObject(job, 1, ctypes.byref(a), ctypes.sizeof(a), None):
        raise SystemExit(f"job accounting unreadable (error {ctypes.get_last_error()})")
    return (a.TotalUserTime + a.TotalKernelTime) / 1e7 - time.process_time(), a.TotalProcesses


def _busy() -> float:
    """The machine's busy CPU seconds so far, summed over its cores (GetSystemTimes: kernel includes idle)."""
    idle, kern, user = (wintypes.FILETIME() for _ in range(3))
    K32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))

    def s(ft):
        return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
    return s(kern) - s(idle) + s(user)


def _idle_rate(seconds: float) -> float:
    b0 = _busy()
    time.sleep(seconds)
    return (_busy() - b0) / seconds


def _batch(job, cmd: list[str], n: int, cwd: Path) -> dict:
    """n runs of cmd: per run, the started processes' CPU, the machine's extra busy CPU (against idle stretches of the
    same length before and after) and the wall time. Output is discarded."""
    c0, p0 = _tree_cpu(job)
    b0, w0 = _busy(), time.perf_counter()
    for _ in range(n):
        subprocess.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=600)
    wall = time.perf_counter() - w0
    busy = _busy() - b0
    c1, p1 = _tree_cpu(job)
    return {"n": n, "tree_cpu_s": (c1 - c0) / n, "processes": (p1 - p0) / n, "wall_s": wall / n, "busy_s": busy / n}


def _probes(runs: Path, k: int) -> None:
    """k probe records for this process (alive), each with a one-line log of its own."""
    from bottomless import detach
    created = detach._creation(os.getpid())
    for i in range(1, k + 1):
        d = runs / f"{PROBE}{i:02d}"
        d.mkdir(parents=True, exist_ok=False)
        (d / "output.log").write_text("probe record for analysis/h285_side_loads.py watcher-cpu\n", encoding="utf-8")
        (d / "launch.json").write_text(json.dumps({
            "name": d.name, "pid": os.getpid(), "created": created, "cmd": ["probe"],
            "log": (d / "output.log").relative_to(runs.parents[2]).as_posix(),
            "started_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")


def watcher_cpu(calls: int, repo: Path) -> None:
    if sys.platform != "win32":
        raise SystemExit("watcher-cpu measures the 285H (Windows)")
    repo = repo.resolve()
    runs = repo / "results" / "raw" / "runs"
    sys.path.insert(0, str(REPO_ROOT))
    from bottomless import detach
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in runs.glob("*/launch.json")
            if not p.parent.name.startswith(PROBE)]
    if any(detach.alive(r) for r in recs):  # launch.json only; no job's log is read
        raise SystemExit("a detached job is alive: measure in a pause")
    st = [r.get("started_utc", "") for r in recs]
    job = _job()
    uv = ["uv", "run", "python"]
    burn = _batch(job, uv + ["-c", "import time\nwhile time.process_time() < 2.0: pass"], 1, repo)
    if burn["tree_cpu_s"] < 2.0:
        raise SystemExit("the job object missed a child's CPU: the counts would be too low")
    status = uv + ["-m", "bottomless.detach", "status", "--name"]
    if list(runs.glob(f"{PROBE}*")):
        raise SystemExit("probe records from an earlier run are still there")
    res = {}
    try:
        _probes(runs, 8)
        for key, name, n in (("0 records", f"{PROBE}none", calls), ("1 record", f"{PROBE}01", calls),
                             ("8 records", f"{PROBE}*", max(2, calls // 2))):
            before = _idle_rate(20)
            r = _batch(job, status + [name], n, repo)
            after = _idle_rate(20)
            r["busy_extra_s"] = r["busy_s"] - r["wall_s"] * (before + after) / 2
            res[key] = r
    finally:
        for d in runs.glob(f"{PROBE}*"):
            shutil.rmtree(d)
    m = _Mem()
    m.dwLength = ctypes.sizeof(_Mem)
    n_mem = 200000
    c0 = time.process_time()
    for _ in range(n_mem):
        K32.GlobalMemoryStatusEx(ctypes.byref(m))
    mem_s = (time.process_time() - c0) / n_mem
    base, one, eight = res["0 records"], res["1 record"], res["8 records"]
    per = {k: (eight[k] - base[k]) / 8 for k in ("tree_cpu_s", "busy_extra_s", "wall_s")}
    lines = ["# CPU of the watchers' `detach status` calls and memory reading on the 285H "
             "(`analysis/h285_side_loads.py watcher-cpu`)", "",
             f"Measured {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC in a pause (no detached job alive), at "
             f"{'Idle' if _idle_priority() else 'normal'} priority, {os.cpu_count()} logical CPUs; {calls} calls per "
             "case (half for 8 records), probe records only. CPU seconds are summed over cores.", "",
             f"Check: a child that burns 2.0 CPU-s counted {burn['tree_cpu_s']:.2f} CPU-s in the job object.", "",
             "| `detach status --name` reporting on | processes started | their CPU-s | machine's extra busy CPU-s "
             "| wall s |", "|---|---|---|---|---|"]
    for k, r in res.items():
        lines.append(f"| {k} | {r['processes']:.1f} | {r['tree_cpu_s']:.2f} | {r['busy_extra_s']:.2f} | "
                     f"{r['wall_s']:.2f} |")
    lines += [f"| each record more (8 records less 0, over 8) | | {per['tree_cpu_s']:.2f} | "
              f"{per['busy_extra_s']:.2f} | {per['wall_s']:.2f} |", "",
              f"Memory reading (`GlobalMemoryStatusEx`, in the watcher's process): {mem_s * 1e6:.1f} CPU-microseconds "
              "each.", "",
              "## Per hour, by watcher (calls per hour at most: each loop's sleep plus its calls' wall time, the "
              "loop's other work left out)", "",
              "| watcher | beside | call | job records at its first / last launch | CPU-s per hour (its processes) "
              "| machine's extra busy CPU-s per hour |", "|---|---|---|---|---|---|"]
    est = {}
    for script, what, kind, sleep, mem_every, t0, t1 in WATCHERS:
        ns = [sum(s[:16] <= t for s in st) for t in (t0, t1)] if kind == "all" else [1, 1]
        cells = []
        for col in ("tree_cpu_s", "busy_extra_s"):
            v = []
            for n in ns:
                call = {k: base[k] + n * per[k] if kind == "all" else one[k]
                        for k in ("tree_cpu_s", "busy_extra_s", "wall_s")}
                per_h = 3600 / sleep if script == "monitor_full.py" else 3600 / (sleep + call["wall_s"])
                v.append(per_h * call[col] + (3600 / mem_every * mem_s if mem_every and col == "tree_cpu_s" else 0))
            cells.append(f"{min(v):.0f}" if round(min(v)) == round(max(v)) else f"{min(v):.0f}-{max(v):.0f}")
        est[script] = {"records": ns, "cpu_s_per_hour": cells[0], "busy_extra_s_per_hour": cells[1]}
        lines.append(f"| `{script}` | {what} ({t0[:10]} to {t1[:10]}) | "
                     + ("all jobs" if kind == "all" else "`--name` (one job)")
                     + f", every {sleep} s | " + (f"{ns[0]} / {ns[1]}" if kind == "all" else "1")
                     + f" | {cells[0]} | {cells[1]} |")
    lines += ["", "One core-hour is 3600 CPU-s. The memory reading is in the CPU-s column (it is under 0.01 CPU-s per "
              "hour). The job records at a launch are those whose `started_utc` is earlier; a name started again "
              "rewrites its record, so a record counts from its last start. Not measured: reading each record's "
              "whole log, which `detach status` does to take its last line (the probe records' logs are one line); "
              "each watcher's own reads of the run's files every loop; the load trial watcher's `--progress` call; "
              "the Monitor pipes on the watchers' output (the leftovers are #153's); and checks by hand. The watchers "
              "are scripts in my scratchpad, not in the repository; their cadence is read from their code."]
    RECORD.mkdir(parents=True, exist_ok=True)
    lm.write(RECORD / "watcher-cpu.md", "\n".join(lines))
    update_meta("watcher_cpu", {"calls": calls, "repo": lm.scrub(str(repo)), "check_burn_cpu_s": burn["tree_cpu_s"],
                                "detach_status": res, "per_record": per, "memory_reading_cpu_s": mem_s,
                                "watchers": est, "logical_cpus": os.cpu_count()})
    print(f"wrote {(RECORD / 'watcher-cpu.md').relative_to(REPO_ROOT)}")


def _idle_priority() -> bool:
    return K32.GetPriorityClass(K32.GetCurrentProcess()) == 0x40  # IDLE_PRIORITY_CLASS


# ------------------------------------------------------------------------------------------------------------ helpers
def update_meta(step: str, info: dict) -> None:
    RECORD.mkdir(parents=True, exist_ok=True)
    p = RECORD / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {
        "experiment": "contention", "run_id": RECORD.name, "script": "analysis/h285_side_loads.py",
        "exploratory": True}
    meta[step] = {**git_info(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **info}
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")


def git_info() -> dict:
    """The commit and whether any tracked file outside this record folder differs from it."""
    def git(*x: str) -> str:
        return subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".",
                                  f":!{RECORD.relative_to(REPO_ROOT).as_posix()}"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="step", required=True)
    s = sp.add_parser("stops")
    s.add_argument("--transcript", required=True)
    s.add_argument("--tasks", required=True, type=Path, help="the session's tasks folder (task output files)")
    s.add_argument("--repo", type=Path, default=Path("."), help="the checkout whose job records to count")
    w = sp.add_parser("watcher-cpu")
    w.add_argument("--calls", type=int, default=12)
    w.add_argument("--repo", type=Path, default=Path("."), help="the checkout whose venv and job records to use")
    a = ap.parse_args()
    if a.step == "stops":
        stops(a.transcript, a.tasks, a.repo.resolve())
    else:
        watcher_cpu(a.calls, a.repo)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
