"""Run a command inside a fresh Windows Job Object and report its peak memory.

    uv run python <this file> --out DIR [--priority below_normal|idle] [--interval 0.5] [--cwd DIR] -- <command...>

The child is created suspended, assigned to a new job (nested under any job this process is in), then resumed, so
every process it starts belongs to the job from its first instruction. After the whole tree has exited it reads the
job's JOBOBJECT_EXTENDED_LIMIT_INFORMATION: PeakJobMemoryUsed (peak commit charge of all the job's processes
together) and PeakProcessMemoryUsed (peak commit of the largest single process). While the tree runs it samples, every
``--interval`` seconds, each job process's working set and private bytes (GetProcessMemoryInfo) and keeps the peak of
their sums; it also keeps each process's own PeakWorkingSetSize (read from a handle held open, so the value after the
process exits is the kernel's, not a sample).

The job carries JOB_OBJECT_LIMIT_PRIORITY_CLASS (BelowNormal or Idle for every process in it) and
KILL_ON_JOB_CLOSE (if this wrapper dies, the tree dies with it). No memory limit is set.

Writes DIR/stdout.txt, DIR/stderr.txt (the child's), DIR/samples.csv and DIR/result.json; prints result.json.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
PRIORITY = {"below_normal": 0x00004000, "idle": 0x00000040, "normal": 0x00000020}
JobObjectBasicAccountingInformation = 1
JobObjectBasicProcessIdList = 3
JobObjectExtendedLimitInformation = 9
TH32CS_SNAPTHREAD = 0x00000004
THREAD_SUSPEND_RESUME = 0x0002
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010
SYNCHRONIZE = 0x00100000
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
MiB = 1024 * 1024


class BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", BASIC_LIMIT), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


class BASIC_ACCOUNTING(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


class THREADENTRY32(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD), ("tpBasePri", wintypes.LONG), ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD)]


class PMC_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


class MEMSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64), ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]


k32.CreateJobObjectW.restype = wintypes.HANDLE
k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
k32.SetInformationJobObject.restype = wintypes.BOOL
k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
k32.QueryInformationJobObject.restype = wintypes.BOOL
k32.QueryInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                          ctypes.POINTER(wintypes.DWORD))
k32.AssignProcessToJobObject.restype = wintypes.BOOL
k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
k32.Thread32First.restype = wintypes.BOOL
k32.Thread32First.argtypes = (wintypes.HANDLE, ctypes.POINTER(THREADENTRY32))
k32.Thread32Next.restype = wintypes.BOOL
k32.Thread32Next.argtypes = (wintypes.HANDLE, ctypes.POINTER(THREADENTRY32))
k32.OpenThread.restype = wintypes.HANDLE
k32.OpenThread.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.ResumeThread.restype = wintypes.DWORD
k32.ResumeThread.argtypes = (wintypes.HANDLE,)
k32.OpenProcess.restype = wintypes.HANDLE
k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
k32.CloseHandle.argtypes = (wintypes.HANDLE,)
k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(PMC_EX), wintypes.DWORD)
k32.K32GetProcessImageFileNameW.restype = wintypes.DWORD
k32.K32GetProcessImageFileNameW.argtypes = (wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD)
k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
k32.GetCurrentProcess.restype = wintypes.HANDLE
k32.GlobalMemoryStatusEx.argtypes = (ctypes.POINTER(MEMSTATUSEX),)


def _check(ok, what):
    if not ok:
        raise OSError(ctypes.get_last_error(), f"{what} failed: {ctypes.WinError(ctypes.get_last_error())}")
    return ok


def memstatus() -> dict:
    m = MEMSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    _check(k32.GlobalMemoryStatusEx(ctypes.byref(m)), "GlobalMemoryStatusEx")
    return {"load_pct": m.dwMemoryLoad, "total_phys_mib": m.ullTotalPhys / MiB, "avail_phys_mib": m.ullAvailPhys / MiB,
            "commit_limit_mib": m.ullTotalPageFile / MiB, "commit_avail_mib": m.ullAvailPageFile / MiB}


def make_job(priority: str):
    job = _check(k32.CreateJobObjectW(None, None), "CreateJobObjectW")
    info = EXTENDED_LIMIT()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PRIORITY_CLASS
    info.BasicLimitInformation.PriorityClass = PRIORITY[priority]
    _check(k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                       ctypes.sizeof(info)), "SetInformationJobObject")
    return job


def resume_process(pid: int) -> int:
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0)
    if snap in (None, INVALID_HANDLE_VALUE):
        raise OSError("CreateToolhelp32Snapshot failed")
    n = 0
    try:
        te = THREADENTRY32()
        te.dwSize = ctypes.sizeof(te)
        ok = k32.Thread32First(snap, ctypes.byref(te))
        while ok:
            if te.th32OwnerProcessID == pid:
                h = _check(k32.OpenThread(THREAD_SUSPEND_RESUME, False, te.th32ThreadID), "OpenThread")
                try:
                    if k32.ResumeThread(h) == 0xFFFFFFFF:
                        raise OSError("ResumeThread failed")
                    n += 1
                finally:
                    k32.CloseHandle(h)
            te.dwSize = ctypes.sizeof(te)
            ok = k32.Thread32Next(snap, ctypes.byref(te))
    finally:
        k32.CloseHandle(snap)
    return n


def job_pids(job) -> list[int]:
    cap = 256

    class PIDLIST(ctypes.Structure):
        _fields_ = [("NumberOfAssignedProcesses", wintypes.DWORD), ("NumberOfProcessIdsInList", wintypes.DWORD),
                    ("ProcessIdList", ctypes.c_size_t * cap)]

    pl = PIDLIST()
    if not k32.QueryInformationJobObject(job, JobObjectBasicProcessIdList, ctypes.byref(pl), ctypes.sizeof(pl), None):
        return []
    return [int(pl.ProcessIdList[i]) for i in range(pl.NumberOfProcessIdsInList)]


def accounting(job) -> dict:
    a = BASIC_ACCOUNTING()
    _check(k32.QueryInformationJobObject(job, JobObjectBasicAccountingInformation, ctypes.byref(a),
                                         ctypes.sizeof(a), None), "QueryInformationJobObject(accounting)")
    return {"total_user_s": a.TotalUserTime / 1e7, "total_kernel_s": a.TotalKernelTime / 1e7,
            "total_processes": a.TotalProcesses, "active_processes": a.ActiveProcesses,
            "total_page_faults": a.TotalPageFaultCount}


def extended(job) -> dict:
    e = EXTENDED_LIMIT()
    _check(k32.QueryInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(e), ctypes.sizeof(e),
                                         None), "QueryInformationJobObject(extended)")
    return {"peak_job_commit_bytes": int(e.PeakJobMemoryUsed), "peak_process_commit_bytes": int(e.PeakProcessMemoryUsed),
            "limit_flags": int(e.BasicLimitInformation.LimitFlags),
            "priority_class": int(e.BasicLimitInformation.PriorityClass)}


def pmc(h) -> PMC_EX | None:
    c = PMC_EX()
    c.cb = ctypes.sizeof(c)
    return c if k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb) else None


def image_name(h) -> str:
    buf = ctypes.create_unicode_buffer(1024)
    n = k32.K32GetProcessImageFileNameW(h, buf, 1024)
    return buf.value[:n].rsplit("\\", 1)[-1] if n else "?"


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: jobrun.py --out DIR [--priority ...] [--interval S] [--cwd DIR] -- command...")
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--priority", default="below_normal", choices=sorted(PRIORITY))
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--cwd", type=Path, default=None)
    a = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    k32.SetPriorityClass(k32.GetCurrentProcess(), PRIORITY[a.priority])
    job = make_job(a.priority)
    mem0 = memstatus()
    fo, fe = open(out / "stdout.txt", "wb"), open(out / "stderr.txt", "wb")
    t0 = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    p = subprocess.Popen(cmd, cwd=a.cwd, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                         creationflags=CREATE_SUSPENDED)
    try:
        _check(k32.AssignProcessToJobObject(job, int(p._handle)), "AssignProcessToJobObject")
    except Exception:
        p.kill()
        raise
    resumed = resume_process(p.pid)
    handles: dict[int, int] = {}
    names: dict[int, str] = {}
    peak_ws_sum = peak_priv_sum = 0
    t_peak_ws = t_peak_priv = 0.0
    samples = []
    mem_min_avail = mem0["avail_phys_mib"]
    while True:
        done = p.poll() is not None
        pids = job_pids(job)
        ws = priv = 0
        for pid in pids:
            if pid not in handles:
                h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ | SYNCHRONIZE, False, pid)
                if not h:
                    h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, False, pid)
                if not h:
                    continue
                handles[pid] = h
                names[pid] = image_name(h)
            c = pmc(handles[pid])
            if c is not None:
                ws += c.WorkingSetSize
                priv += c.PrivateUsage
        t = time.perf_counter() - t0
        if ws > peak_ws_sum:
            peak_ws_sum, t_peak_ws = ws, t
        if priv > peak_priv_sum:
            peak_priv_sum, t_peak_priv = priv, t
        samples.append((round(t, 2), len(pids), ws, priv))
        if len(samples) % 20 == 1:
            try:
                mem_min_avail = min(mem_min_avail, memstatus()["avail_phys_mib"])
            except OSError:
                pass
        if done and not pids:
            break
        if done:  # the direct child is gone but grandchildren remain: keep sampling until the job is empty
            pass
        time.sleep(a.interval)
    wall = time.perf_counter() - t0
    rc = p.wait()
    fo.close()
    fe.close()
    per_proc = []
    for pid, h in handles.items():
        c = pmc(h)
        per_proc.append({"pid": pid, "image": names.get(pid), "peak_ws_mib": (c.PeakWorkingSetSize / MiB) if c else None,
                         "peak_pagefile_mib": (c.PeakPagefileUsage / MiB) if c else None})
        k32.CloseHandle(h)
    ext = extended(job)
    acc = accounting(job)
    res = {"command": cmd, "cwd": str(a.cwd) if a.cwd else os.getcwd(), "started_utc": started,
           "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_code": rc, "wall_s": round(wall, 3),
           "resumed_threads": resumed, "priority": a.priority, "interval_s": a.interval, "n_samples": len(samples),
           "peak_job_commit_mib": ext["peak_job_commit_bytes"] / MiB,
           "peak_process_commit_mib": ext["peak_process_commit_bytes"] / MiB,
           "sampled_peak_ws_sum_mib": peak_ws_sum / MiB, "sampled_peak_ws_t_s": t_peak_ws,
           "sampled_peak_private_sum_mib": peak_priv_sum / MiB, "sampled_peak_private_t_s": t_peak_priv,
           "per_process": per_proc, "job_extended": ext, "job_accounting": acc,
           "stderr_bytes": (out / "stderr.txt").stat().st_size, "stdout_bytes": (out / "stdout.txt").stat().st_size,
           "memory_at_start": mem0, "min_avail_phys_mib_sampled": mem_min_avail}
    with open(out / "samples.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("t_s,n_procs,ws_sum_bytes,private_sum_bytes\n")
        f.writelines(f"{t},{n},{w},{q}\n" for t, n, w, q in samples)
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: res[k] for k in ("exit_code", "wall_s", "peak_job_commit_mib", "peak_process_commit_mib",
                                          "sampled_peak_ws_sum_mib", "sampled_peak_private_sum_mib",
                                          "stderr_bytes")}))
    for pp in per_proc:
        print(json.dumps(pp))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
