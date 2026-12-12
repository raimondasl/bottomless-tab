"""Second, independent derivation of the tooling processes left running beside timed N100 runs (Claude Code records from 2026-10-04 onward).

A check on the first derivation behind the decisions entry of 2026-11-01: written separately from it, from Claude
Code's own transcripts and the run files, with its own parser and its own exit models for each watcher loop.
Standard library only. Run from a
checkout or worktree, pointing ``--repo`` at the checkout that holds ``results/raw`` (the N100's main checkout):

    PYTHONDONTWRITEBYTECODE=1 uv run --no-project python -I analysis/n100_carryovers_check.py --repo ~/bottomless

Cut-off. The transcripts keep growing, so every input is read as it stood at ``--until`` (default
2026-11-01T14:00:00Z): a transcript file created after it is skipped, and each transcript is read only up to its
first record stamped after it (later lines were written after the cut-off); task output files written after it,
memlog rows after it and run sessions that start after it are ignored; a run session still open at the cut-off ends
at the cut-off. A re-run with the same cut-off therefore prints the same numbers.

Reads (read-only):
  * every transcript under ``--projects`` (main sessions, subagents, workflows), line by line; only tool_use,
    tool_result, task-notification and compaction records are parsed;
  * task output files under ``--temp`` (size, mtime, the fixed "[killed]" marker and the watchers' own exit lines;
    no other text is kept);
  * run files under ``--repo``: results/raw/gates/*/meta.json sessions (start, finish, exit reason only); committed
    sessions.jsonl start and exit records; results/raw/runs/*/launch.json starts; output.log mtimes (metadata only,
    never content); real-ref sessions-w*.jsonl times; the memlog's timestamps and commit_pct (machine telemetry);
  * for wait loops that grep a file named in their own command, that file (pattern present or not), unless it is an
    outcome file or lies under a results folder, which is never opened;
  * results/decisions.md is NOT parsed: the three machine-restart times are written below with their source lines.

No outcome data is opened: no units.jsonl, results.jsonl, decisions.jsonl, events.jsonl, output.log content,
status.json counts or scores. Watcher event text is never stored (only the fixed expiry notice form).

Writes only ``report.txt`` and ``result.json`` into ``--out`` (default results/raw/contention/
n100-carryovers-20261101-check under the current folder), and refuses to write unless git ignores that folder:
both hold machine-local detail (command text, task ids, file paths). Prints only the per-window peaks (S1, S2, S3)
and the carry-over list (start, stop, bound, and the round limit as an outer bound where a loop's own exit test
gives the bound), with no home path. The main session's transcript is found at run time (the largest top-level
transcript), and the orphan notices are checked in every top-level transcript that holds one.
"""
import argparse
import bisect
import collections
import csv
import datetime as dt
import glob
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

UTC = dt.timezone.utc
EDT = dt.timezone(dt.timedelta(hours=-4))
DEFAULT_UNTIL = "2026-11-01T14:00:00Z"
OUT_NAME = os.path.join("results", "raw", "contention", "n100-carryovers-20261101-check")
ROUND_COST = 10                # allowance (s) for one round's own work in a bounded loop, on top of its sleep

REPO = PROJ = TMP = OUT = None
UNTIL = None
HORIZON = None                 # stands in for "no end" (any time after the cut-off gives the same peaks)


def P(s):
    if s is None:
        return None
    if isinstance(s, dt.datetime):
        return s
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def F(t):
    return t.strftime("%m-%d %H:%M:%S") if t else "-"


REPORT = []


def say(*a):
    """Report only (gitignored)."""
    REPORT.append(" ".join(str(x) for x in a))


def show(*a):
    """Report and stdout: per-window peaks and the carry-over list only."""
    s = " ".join(str(x) for x in a)
    REPORT.append(s)
    print(s)


def after_cut(t):
    return t is not None and t > UNTIL


# ----------------------------------------------------------------------------------------------------------------
# 1. Transcripts
# ----------------------------------------------------------------------------------------------------------------
NOTIF = re.compile(r"<task-notification>(.*?)</task-notification>", re.S)
TID = re.compile(r"<task-id>(.*?)</task-id>")
STATUS = re.compile(r"<status>(.*?)</status>")
SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.S)
EVENT = re.compile(r"<event>(.*?)</event>", re.S)
EXPIRY = re.compile(r"^\[Monitor expired after (\d+)m with (no|\d+) events? delivered")
BGID = re.compile(r"(?:running in background with ID: (\w+)|moved to the background \(ID: (\w+)\))")
MONID = re.compile(r"Monitor started \(task (\w+)")
ORPH_N = re.compile(r"(\d+) background shell command tasks? didn't finish")
LINE_TS = re.compile(r'"timestamp":"([^"]+)"')


def transcript_files():
    out = []
    for proj in sorted(glob.glob(os.path.join(PROJ, "*"))):
        if not os.path.isdir(proj):
            continue
        for main in sorted(glob.glob(os.path.join(proj, "*.jsonl"))):
            out.append(("main", main))
        for f in sorted(glob.glob(os.path.join(proj, "*", "subagents", "**", "*.jsonl"), recursive=True)):
            out.append(("sub", f))
    kept = []
    for role, f in out:
        st = os.stat(f)
        born = dt.datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime), UTC)
        if born <= UNTIL:
            kept.append((role, f))
    return kept


def text_of(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join((b.get("text") or "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return ""


def parse_notifs(text):
    res = []
    for blk in NOTIF.findall(text):
        sm = (SUMMARY.findall(blk) or [""])[0]
        ev = EVENT.findall(blk)
        if "didn't finish before the previous session ended" in sm:
            kind = "orphan"
        elif sm.startswith("Monitor event"):
            kind = "expired" if (ev and EXPIRY.match(ev[0].strip())) else "event"
        elif sm.startswith("Monitor") and ("stream ended" in sm or "ended without producing output" in sm):
            kind = "mon_ended"
        elif sm.startswith("Background command") and "completed" in sm:
            kind = "bg_completed"
        elif sm.startswith("Background command") and "failed" in sm:
            kind = "bg_failed"
        else:
            kind = "other"
        m = ORPH_N.search(sm)
        res.append({"tids": TID.findall(blk), "kind": kind, "n_orphan": int(m.group(1)) if m else None,
                    "status": (STATUS.findall(blk) or [None])[0]})
    return res


def read_transcripts():
    files = transcript_files()
    jobs = {}
    stops = []
    notifs = []
    versions = {}
    compactions = []
    kills = []          # Stop-Process sweeps of watcher bash processes
    pid_kills = []      # (file, ts, pids) of other Stop-Process calls on literal process ids (watcher children?)
    ps_calls = []       # (file, ts, command, output) of PowerShell process listings (Win32_Process, Get-Process)
    proc_lists = []     # (ts, command, output) of Win32_Process listings naming bash.exe
    msys_ps = []        # (ts, command, output) of Git Bash `ps -ef | grep bash` listings
    last_ts = {}
    first_ts = {}       # file -> timestamp of its first record (transcripts are appended in time order)
    fbytes = collections.Counter()   # file -> bytes read up to the cut-off
    nlines = nbytes = 0
    for role, f in files:
        pend = {}
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                # cut-off: stop at the file's first record stamped after it (everything later was written later)
                mcut = LINE_TS.search(line)
                if mcut:
                    try:
                        if P(mcut.group(1)) > UNTIL:
                            break
                    except ValueError:
                        pass
                    if f not in first_ts:
                        try:
                            t_first = json.loads(line).get("timestamp")
                        except Exception:
                            t_first = None
                        if t_first:
                            first_ts[f] = t_first
                nlines += 1
                nbytes += len(line)
                fbytes[f] += len(line)
                if '"version"' in line and '"timestamp"' in line and ("tool_use" not in line and "task-notification" not in line
                                                                      and "compact_boundary" not in line):
                    # cheap version / last-activity tracking without full parse of big records
                    mv = re.search(r'"version":"([0-9.]+)"', line)
                    mt = re.search(r'"timestamp":"([^"]+)"', line)
                    if mv and mt:
                        v, ts = mv.group(1), mt.group(1)
                        if v not in versions or ts < versions[v][0]:
                            versions[v] = (ts, f)
                        if ts > last_ts.get(f, ""):
                            last_ts[f] = ts
                    continue
                if "tool_use" not in line and "task-notification" not in line and "compact_boundary" not in line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                ts = r.get("timestamp")
                if ts and ts > last_ts.get(f, ""):
                    last_ts[f] = ts
                v = r.get("version")
                if v and ts and (v not in versions or ts < versions[v][0]):
                    versions[v] = (ts, f)
                ty = r.get("type")
                if ty == "system" and r.get("subtype") == "compact_boundary":
                    compactions.append((ts, f))
                    continue
                if ty == "queue-operation":
                    c = r.get("content")
                    if isinstance(c, str) and "task-notification" in c:
                        for n in parse_notifs(c):
                            notifs.append((f, ts, n))
                    continue
                if ty == "attachment":
                    a = r.get("attachment")
                    if isinstance(a, dict):
                        for v in a.values():
                            if isinstance(v, str) and "task-notification" in v:
                                for n in parse_notifs(v):
                                    notifs.append((f, ts, n))
                    continue
                c = (r.get("message") or {}).get("content")
                if ty == "user":
                    t = text_of(c)
                    if "task-notification" in t:
                        for n in parse_notifs(t):
                            notifs.append((f, ts, n))
                if not isinstance(c, list):
                    continue
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use" and b.get("name") in ("Monitor", "Bash", "PowerShell", "TaskStop", "KillShell"):
                        if b.get("id") not in pend or ts:
                            pend[b.get("id")] = (b.get("name"), b.get("input") or {}, ts)
                    elif b.get("type") == "tool_result" and b.get("tool_use_id") in pend:
                        tuid = b.get("tool_use_id")
                        nm, inp, uts = pend.pop(tuid)
                        cc = b.get("content")
                        ctext = cc if isinstance(cc, str) else text_of(cc)
                        tur = r.get("toolUseResult") if isinstance(r.get("toolUseResult"), dict) else {}
                        if nm == "Monitor":
                            tid = tur.get("taskId")
                            if not tid:
                                m = MONID.search(ctext or "")
                                tid = m.group(1) if m else None
                            if tid and uts and (f, tuid) not in jobs:
                                jobs[(f, tuid)] = dict(kind="monitor", file=f, role=role, task_id=tid, start=uts or ts,
                                                       desc=inp.get("description"), cmd=inp.get("command") or "",
                                                       persistent=bool(inp.get("persistent")))
                        elif nm in ("Bash", "PowerShell"):
                            cmd = inp.get("command") or ""
                            if nm == "PowerShell" and "Stop-Process" in cmd and re.search(r"monitor-(cmd|r6)", cmd) and uts:
                                kills.append((uts, cmd, ctext or "", ts, f))
                            elif nm == "PowerShell" and uts and re.search(r"Stop-Process\s+-Id\s+\d", cmd):
                                pids = {int(x) for m in re.finditer(r"Stop-Process\s+-Id\s+([\d,\s]+)", cmd)
                                        for x in re.findall(r"\d+", m.group(1))}
                                pid_kills.append((f, uts, pids))
                            if nm == "PowerShell" and uts and re.search(r"Win32_Process|Get-Process", cmd):
                                ps_calls.append((f, uts, cmd, ctext or ""))
                            if nm == "PowerShell" and "Win32_Process" in cmd and "bash.exe" in cmd and uts:
                                proc_lists.append((uts, cmd, ctext or ""))
                            if nm == "Bash" and re.search(r"\bps -ef\b", cmd) and "bash" in cmd and uts:
                                msys_ps.append((uts, cmd, ctext or ""))
                            bgid = tur.get("backgroundTaskId")
                            head = (ctext or "").lstrip()[:300]
                            if not bgid and head.startswith("Command"):
                                m = BGID.search(head)
                                bgid = next((g for g in m.groups() if g), None) if m else None
                            if bgid and uts and (f, tuid) not in jobs:
                                # a foreground command the user moved to the background by hand is not auto-backgrounded
                                by_user = bool(tur.get("backgroundedByUser"))
                                jobs[(f, tuid)] = dict(kind="bg", file=f, role=role, task_id=bgid, start=uts or ts,
                                                       desc=inp.get("description"), cmd=cmd,
                                                       auto=not inp.get("run_in_background") and not by_user,
                                                       by_user=by_user, timeout_ms=inp.get("timeout"))
                        elif nm in ("TaskStop", "KillShell"):
                            target = inp.get("task_id") or inp.get("shell_id")
                            stops.append(dict(file=f, ts=ts or uts, target=target,
                                              ok="Successfully" in (ctext or "")))
    # attach
    idx = collections.defaultdict(list)
    for k, j in jobs.items():
        idx[j["task_id"]].append(k)
    restarts = []
    for f, ts, n in notifs:
        if n["kind"] == "orphan":
            restarts.append(dict(ts=ts, file=f, n=n["n_orphan"] or len([t for t in n["tids"] if not t.startswith("__")]),
                                 tids=[t for t in n["tids"] if not t.startswith("__")]))
            continue
        if n["kind"] in ("event", "other"):
            continue
        for t in n["tids"]:
            for k in idx.get(t, []):
                # a job's notice is in its own transcript, or (for a job a workflow sub-agent started) in the main
                # session's transcript, where Claude Code queues the sub-agents' task notifications
                if k[0] != f and session_main(k[0]) != os.path.normcase(os.path.normpath(f)):
                    continue
                j = jobs[k]
                cur = j.get(n["kind"])
                if ts and (cur is None or ts < cur):
                    j[n["kind"]] = ts
    for s in stops:
        if not s["ok"] or not s["ts"]:
            continue
        for k in idx.get(s["target"], []):
            if k[0] != s["file"]:
                continue
            j = jobs[k]
            if j.get("stopped") is None or s["ts"] < j["stopped"]:
                j["stopped"] = s["ts"]
    # top-level (main-session) transcripts; the project's main session is the largest of them (bytes up to the cut-off)
    mains = {f for role, f in files if role == "main"}
    main_session = max(mains, key=lambda f: (fbytes[f], f)) if mains else None
    since = min((P(t) for t in first_ts.values()), default=None)
    return dict(jobs=list(jobs.values()), restarts=restarts, versions=versions, compactions=compactions,
                kills=kills, pid_kills=pid_kills, ps_calls=ps_calls, proc_lists=proc_lists, msys_ps=msys_ps,
                last_ts=last_ts, nfiles=len(files), nlines=nlines, nbytes=nbytes,
                mains=mains, main_session=main_session, since=since)


def session_main(f):
    """The main-session transcript of a sub-agent transcript (<project>/<session>/subagents/... -> <project>/<session>.jsonl)."""
    parts = Path(f).parts
    if "subagents" not in parts:
        return None
    return os.path.normcase(os.path.normpath(str(Path(*parts[:parts.index("subagents")])) + ".jsonl"))


PS_ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\S+?\.exe)\b", re.M)


def kill_events(T):
    """Hand kills of watchers: each Stop-Process sweep on monitor-cmd/monitor-r6 processes, extended to the last
    Stop-Process call by process id, in the same transcript and within 10 minutes of the sweep's previous call, whose
    every target was a watcher child: a process a listing showed as the child of a swept watcher (or of such a child),
    or that a listing searching for a swept watcher's process id (its leftovers) turned up. A loop the sweep ended
    could still run until the sweep's last call (its processes were all stopped by then)."""
    evs = []
    for (uts, cmd, ctext, ts, f) in T["kills"]:
        t0 = P(uts)
        watch = {int(m.group(1)) for m in PS_ROW.finditer(ctext)}      # the watcher processes the sweep listed
        tree = set(watch)
        ev = dict(file=f, start=t0, end=t0, watch=watch, child_kills=[])
        items = [(P(u), "list", c, o) for (ff, u, c, o) in T["ps_calls"] if ff == f and P(u) > t0]
        items += [(P(u), "kill", pids, None) for (ff, u, pids) in T["pid_kills"] if ff == f and P(u) > t0]
        items.sort(key=lambda x: x[0])
        for t, what, a, b in items:
            if (t - ev["end"]).total_seconds() > 600:
                break
            if what == "list":
                names_watcher = any(re.search(r"(?<!\d)%d(?!\d)" % w, a) for w in watch)
                for m in PS_ROW.finditer(b):
                    pid, ppid = int(m.group(1)), int(m.group(2))
                    if pid in watch:
                        continue
                    if ppid in tree or names_watcher:
                        tree.add(pid)
            elif a and a <= (tree - watch):
                ev["end"] = t
                ev["child_kills"].append(t)
        evs.append(ev)
    evs.sort(key=lambda e: e["start"])
    return evs


# ----------------------------------------------------------------------------------------------------------------
# 2. Task output files (metadata + fixed markers only)
# ----------------------------------------------------------------------------------------------------------------
def outfile_meta():
    res = {}
    late = 0
    for f in glob.glob(os.path.join(TMP, "*", "*", "tasks", "*.output")):
        t = os.path.splitext(os.path.basename(f))[0]
        st = os.stat(f)
        mtime = dt.datetime.fromtimestamp(st.st_mtime, UTC)
        if mtime > UNTIL:
            late += 1      # written after the cut-off: its state at the cut-off is unknown, so it is not used
            continue
        data = open(f, "rb").read()
        lines = data.rstrip().split(b"\n") if data.strip() else []
        km = [i for i, l in enumerate(lines) if l.strip() == b"[killed]"]
        res[t] = dict(mtime=mtime, size=st.st_size,
                      killed_marker=bool(km), lines_after_killed=(len(lines) - 1 - km[-1]) if km else None,
                      exit_line=bool(re.search(rb"(BOTH COUNTED RUN PROCESSES EXITED|FRESH-SEED PROCESS EXITED|ALL R6 WORKERS EXITED)", data)))
    return res, late


# ----------------------------------------------------------------------------------------------------------------
# 3. Timed-run windows (files only)
# ----------------------------------------------------------------------------------------------------------------
def mtime_cut(path):
    """A file's mtime, or the cut-off when it was written after it."""
    t = dt.datetime.fromtimestamp(os.stat(path).st_mtime, UTC)
    return min(t, UNTIL)


def load_windows():
    W = []   # dict(name, start, end, note)
    R = os.path.join(REPO, "results")
    RAW = os.path.join(R, "raw")

    def sess(path):
        st = None
        out = []
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("utc") and after_cut(P(r["utc"])):
                continue
            if r.get("type") == "start":
                if st is not None:
                    out.append((st, None, "no exit record"))
                st = P(r["utc"])
            elif r.get("type") == "exit" and st is not None:
                out.append((st, P(r["utc"]), r.get("exit_reason")))
                st = None
        if st is not None:
            out.append((st, None, "no exit record"))
        return out

    # N100 loops runs (committed sessions.jsonl).  pilot-controls and pilot-luna carry no machine field; both were
    # launched on the N100 (results/raw/runs/loops-controls, loops-pilot launch.json on this machine).
    # The pilot-luna session that started 10-12 03:14 has no exit: the N100 rebooted (decisions.md:1979, ~22:55 UTC).
    REBOOT_1013 = P("2026-10-13T22:55:00Z")
    for rid, label, path in [
            ("pilot-controls-20261010", "controls pilot", os.path.join(R, "loops", "pilot-controls-20261010", "sessions.jsonl")),
            ("pilot-luna-20261010", "luna pilot", os.path.join(R, "loops", "pilot-luna-20261010", "sessions.jsonl")),
            ("pilot-c2-20261014", "C2 pilot", os.path.join(R, "loops", "pilot-c2-20261014", "sessions.jsonl")),
            ("c5cal-20261015", "C5 calibration", os.path.join(R, "c5-calibration", "loops", "c5cal-20261015", "sessions.jsonl")),
            ("pilot-glmlow-20261022", "GLM-low pilot", os.path.join(R, "loops", "pilot-glmlow-20261022", "sessions.jsonl"))]:
        for s, e, why in sess(path):
            if e is None:
                e, why = REBOOT_1013, "runner died in the 10-13 reboot (decisions.md:1979)"
            if e < P("2026-10-10T00:00:00Z"):
                continue
            W.append(dict(name=f"{label} {rid} {F(s)[:11]}", run=rid, start=s, end=e, note=why, kind="loops"))
    # diag runs: launch.json start, output.log mtime as end proxy (metadata only)
    for name in ["loops-diag-20261020-probe", "loops-diag-20261021-probe", "loops-diag-20261021b-probe",
                 "loops-diag-20261021b-probe2", "loops-diag-20261021b-main", "loops-diag-20261021b-main2"]:
        lj = json.load(open(os.path.join(RAW, "runs", name, "launch.json"), encoding="utf-8"))
        s = P(lj["started_utc"])
        if after_cut(s):
            continue
        e = mtime_cut(os.path.join(RAW, "runs", name, "output.log"))
        W.append(dict(name=f"diag {name[6:]}", run=name, start=s, end=e, note="end = output.log mtime", kind="diag"))
    # paid smoke checks 10-20/21 (llm-smoke meta started/finished)
    for f in sorted(glob.glob(os.path.join(R, "llm-smoke", "*-2026102*", "meta.json"))):
        m = json.load(open(f, encoding="utf-8"))
        if m.get("started_utc") and m.get("finished_utc"):
            if after_cut(P(m["started_utc"])) or after_cut(P(m["finished_utc"])):
                continue
            W.append(dict(name=f"smoke {os.path.basename(os.path.dirname(f))}", run=os.path.basename(os.path.dirname(f)),
                          start=P(m["started_utc"]), end=P(m["finished_utc"]), note=m.get("exit_reason"), kind="smoke"))
    # replay pilot + counted replay sessions
    G = {}
    for g in ["m2-replay-pilot-fresh-seed", "m2-replay-pilot-train-cv", "m2-fresh-seed", "m2-train-cv"]:
        m = json.load(open(os.path.join(RAW, "gates", g, "meta.json"), encoding="utf-8"))
        ss = []
        for s in m["sessions"]:
            st = P(s["started_utc"])
            if after_cut(st):
                continue
            en = P(s.get("finished_utc"))
            if en is None or after_cut(en):
                ss.append((st, UNTIL, "open at the cut-off"))
            else:
                ss.append((st, en, s.get("exit_reason")))
        G[g] = ss
    pf, pt = G["m2-replay-pilot-fresh-seed"], G["m2-replay-pilot-train-cv"]
    W.append(dict(name="replay pilot (both runs)", run="m2-replay-pilot", start=min(pf[0][0], pt[0][0]),
                  end=max(pf[0][1], pt[0][1]), note=f"fs {pf[0][2]}, tc {pt[0][2]}", kind="replay-pilot"))
    W.append(dict(name="replay pilot fresh-seed resumed", run="m2-replay-pilot-fresh-seed", start=pf[1][0], end=pf[1][1],
                  note=pf[1][2], kind="replay-pilot"))
    fs, tc = G["m2-fresh-seed"], G["m2-train-cv"]
    for i in range(min(len(fs), len(tc))):
        W.append(dict(name=f"replay session {i + 1} (meta index {i})", run="m2-fresh-seed+m2-train-cv",
                      start=min(fs[i][0], tc[i][0]), end=max(fs[i][1], tc[i][1]),
                      note=f"fs {fs[i][2]} {F(fs[i][1])}, tc {tc[i][2]} {F(tc[i][1])}", kind="replay", idx=i))
    # R6
    ws = []
    for k in range(3):
        st = en = None
        for line in open(os.path.join(R, "real-ref", "real-ref-20261029", f"sessions-w{k}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r.get("started_utc") and not after_cut(P(r["started_utc"])):
                st = P(r["started_utc"])
            if r.get("finished_utc") and not after_cut(P(r["finished_utc"])):
                en = P(r["finished_utc"])
        ws.append((st, en))
    W.append(dict(name="R6 real-ref-20261029", run="real-ref-20261029", start=min(s for s, _ in ws),
                  end=max(e for _, e in ws), note="workers " + ", ".join(f"w{k} {F(s)[6:]}-{F(e)[6:]}" for k, (s, e) in enumerate(ws)),
                  kind="r6"))
    W = [w for w in W if w["end"] >= P("2026-10-11T00:00:00Z")]
    W.sort(key=lambda w: w["start"])
    return W, G, ws


# ----------------------------------------------------------------------------------------------------------------
# 4. Restarts, kills
# ----------------------------------------------------------------------------------------------------------------
# Machine restarts (results/decisions.md): 10-13 ~22:55 (line 1979), 10-29 ~14:00 (line 3715; boot-time processes at
# 10:01 EDT in the 10-31 process list), 10-31 up at 23:19 (line 3858; shutdown time not recorded, after 19:41).
MACHINE_RESTARTS_ALL = [P("2026-10-13T22:55:00Z"), P("2026-10-29T14:00:00Z"), P("2026-10-31T23:19:00Z")]
MACHINE_RESTARTS = []


def app_restarts(T):
    """Claude Code (app) restarts: first record of each new version, and each orphan-summary notice."""
    pts = []
    vs = sorted((P(ts), v) for v, (ts, f) in T["versions"].items())
    for t, v in vs[1:]:
        pts.append((t, f"version {v} first seen"))
    for r in T["restarts"]:
        pts.append((P(r["ts"]), f"orphan notice ({r['n']} tasks) in {os.path.basename(r['file'])[:8]}"))
    pts.sort()
    merged = []
    for t, why in pts:
        if merged and (t - merged[-1][0]).total_seconds() < 900:
            merged[-1] = (min(merged[-1][0], t), merged[-1][1] + "; " + why)
        else:
            merged.append((t, why))
    return merged


# ----------------------------------------------------------------------------------------------------------------
# 5. Loop exit models
# ----------------------------------------------------------------------------------------------------------------
V2_STRICT = P("2026-10-29T18:41:31Z")    # sed: tasklist match restricted to ^(uv|python).exe, then ^(cmd|uv|python).exe at 18:42:00
V3_SELFEXIT = P("2026-10-31T13:38:32Z")  # Edit: t0 + exit before the 30-minute kill

# a wait loop's file is never opened when it is an outcome file or lies under a results folder
NEVER_OPEN = {"results.jsonl", "decisions.jsonl", "events.jsonl", "output.log", "units.jsonl", "status.json"}
OPENED = []      # (path, outcome) of wait-loop files, for the gitignored report


def never_open(path):
    p = path.replace("\\", "/").lower()
    base = p.rsplit("/", 1)[-1]
    return base in NEVER_OPEN or "decision" in base or "/results/" in p


def sleep_of(cmd):
    s = re.findall(r"\bsleep (\d+)", cmd)
    return int(s[-1]) if s else None


def classify(j, scripts_at):
    c = j["cmd"]
    t0 = P(j["start"])
    if "monitor-r6.sh" in c:
        return dict(rule="r6", sleep=120, strict=t0 >= V2_STRICT)
    if "monitor-cmd.sh" in c:
        return dict(rule="replay2", sleep=300, strict=t0 >= V2_STRICT, selfexit=t0 >= V3_SELFEXIT, script=True)
    if "loops-gates-pilot-" in c:
        return dict(rule="pilot2" if "pt=" in c else "pilot_fs", sleep=sleep_of(c) or 60, strict=False)
    if "loops-gates-" in c:
        two = "pt=" in c
        return dict(rule="replay2" if two else "replay_fs", sleep=sleep_of(c) or 300, strict=False, selfexit=False)
    if re.search(r"tail (-n \+?\d+ )?-f", c):
        return dict(rule="forever", why="tail -f never ends")
    if "git ls-remote" in c:
        if '"state": "done"' in c and "exit 0" in c:
            return dict(rule="c5done", sleep=sleep_of(c) or 120)
        return dict(rule="forever", why="git ls-remote every %ss, no exit" % (sleep_of(c) or "?"))
    m = re.search(r"grep -q '?(ALL-DONE|C5-DONE|TWO-DONE|INF-DONE)'?", c)
    if m:
        return dict(rule="marker", marker=m.group(1), sleep=sleep_of(c) or 20)
    if "detach status" in c and "loops-diag-haiku" in c:
        return dict(rule="diag_haiku", sleep=60)
    m = re.search(r"tasks/(\w+)\.output", c)
    if m and ("until" in c):
        return dict(rule="wait_task", task=m.group(1), sleep=sleep_of(c) or 5)
    if re.search(r"\buntil\b|&& break|break; fi|&& exit 0|; then [^;]*;? *break", c):
        var = dict(re.findall(r"""\b(\w+)=["']([^"';]+)["']""", c))
        m = re.search(r"""grep -qE? (["'])(.+?)\1 (["']?)(\S+?)\3(?=[\s;)])""", c)
        if m:
            pth = m.group(4)
            for k, v in var.items():
                pth = pth.replace("${%s}" % k, v).replace("$" + k, v)
            return dict(rule="wait_file", pattern=m.group(2), path=pth, sleep=sleep_of(c) or 10)
    m = re.match(r"\s*sleep (\d+);", c)
    if m:
        return dict(rule="bounded", seconds=int(m.group(1)) + 5)
    if "while true" in c and not re.search(r"\bexit\b|\bbreak\b", c):
        return dict(rule="forever", why="while-true loop with no exit")
    return dict(rule="unknown")


def first_check_after(t0, death, S, delta):
    """Loop checks at t0, t0+(S+delta), ...; return the first check time >= death."""
    if death <= t0:
        return t0
    k = math.ceil((death - t0).total_seconds() / (S + delta))
    return t0 + dt.timedelta(seconds=k * (S + delta))


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
def main():
    T = read_transcripts()
    O, _late = outfile_meta()
    W, G, R6W = load_windows()
    AR = app_restarts(T)
    jobs = T["jobs"]
    mons = [j for j in jobs if j["kind"] == "monitor"]
    bgs = [j for j in jobs if j["kind"] == "bg"]

    since = T["since"]
    say("=" * 110)
    say("INDEPENDENT RECONSTRUCTION (check): tooling loops/jobs beside timed N100 runs, Claude Code records from "
        f"{since.date() if since else '-'} to the cut-off")
    say("=" * 110)
    say(f"first transcript record: {since.isoformat().replace('+00:00', 'Z') if since else '-'}; "
        f"cut-off: {UNTIL.isoformat().replace('+00:00', 'Z')}; timed windows listed: those ending on or after 2026-10-11")
    say(f"transcripts read: {T['nfiles']} files, {T['nlines']} lines, {T['nbytes'] / 1e6:.0f} MB")
    say(f"task output files used: {len(O)} (those written after the cut-off are left out)")
    say(f"Monitors: {len(mons)}; background shell jobs (explicit + auto-backgrounded + backgrounded by the user): "
        f"{len(bgs)} (auto-backgrounded after a foreground time-out: {sum(1 for j in bgs if j.get('auto'))}; "
        f"backgrounded by the user: {sum(1 for j in bgs if j.get('by_user'))})")

    def tracked_end(j):
        cands = []
        for k in ("expired", "stopped", "mon_ended", "bg_completed", "bg_failed"):
            if j.get(k):
                cands.append((P(j[k]), k))
        if not cands:
            return None, "no record"
        cands.sort()
        return cands[0]

    endc = collections.Counter()
    for j in mons:
        t, k = tracked_end(j)
        j["tend"], j["tkind"] = t, k
        endc[k] += 1
    say("Monitor tracked ends:", dict(endc))
    bendc = collections.Counter()
    for j in bgs:
        t, k = tracked_end(j)
        j["tend"], j["tkind"] = t, k
        bendc[k] += 1
    say("Background-job tracked ends:", dict(bendc))

    # output-file evidence about expired monitors
    ex_with_file = [j for j in mons if j["tkind"] == "expired" and j["task_id"] in O]
    say(f"Expired monitors with a surviving output file: {len(ex_with_file)}; ending in the '[killed]' marker: "
        f"{sum(1 for j in ex_with_file if O[j['task_id']]['killed_marker'])}; with any line after it: "
        f"{sum(1 for j in ex_with_file if (O[j['task_id']]['lines_after_killed'] or 0) > 0)} "
        "(so a loop's output after expiry never reaches the file: it went to a pipe Claude Code no longer read)")

    # restarts
    say("")
    say("Machine restarts used (decisions.md): " + ", ".join(F(t) for t in MACHINE_RESTARTS))
    say("Claude Code restarts (S2 only): " + "; ".join(f"{F(t)} [{w}]" for t, w in AR))
    comp = sorted(set(ts for ts, f in T["compactions"] if f == T["main_session"]))
    say("Main-session compactions (the largest top-level transcript): " + ", ".join(F(P(t)) for t in comp))
    say("Orphan-notice check (every top-level transcript that holds such a notice: "
        f"{len({r['file'] for r in T['restarts'] if r['file'] in T['mains']})}): each notice lists the expired Monitors "
        "since the session's last compaction, so it records lost tracking, not live processes:")
    for r in T["restarts"]:
        if r["file"] not in T["mains"]:
            continue
        t = P(r["ts"])
        prior = [P(c) for c, f in T["compactions"] if f == r["file"] and P(c) < t]
        lastc = max(prior) if prior else None
        exp_since = [j for j in mons if j["file"] == r["file"] and j["tkind"] == "expired" and j["tend"] < t
                     and (lastc is None or j["tend"] > lastc)]
        listed = set(r["tids"])
        say(f"   {F(t)} notice n={r['n']}; expired since compaction {F(lastc)}: {len(exp_since)}; "
            f"listed ids (max 20 shown) all among them: {listed <= set(j['task_id'] for j in exp_since) | set(b['task_id'] for b in bgs)}")

    KE = kill_events(T)
    say("Hand kills of watchers (a Stop-Process sweep on monitor-cmd/monitor-r6, then any Stop-Process on that "
        "watcher's leftover children): " + ", ".join(
            F(e["start"]) + (f" (children stopped by hand to {F(e['end'])})" if e["child_kills"] else "") for e in KE))

    def hand_kill_after(t):
        """(end, start) of the first hand kill that starts after t: a loop it ended could run until its last call."""
        for e in KE:
            if e["start"] > t:
                return e["end"], e["start"]
        return None, None

    # ---------------------------------------------------------------- calibrate the loop check period
    deltas = []
    fsd, tcd = G["m2-fresh-seed"], G["m2-train-cv"]

    def replay_session_at(t, which):
        ss = G[which]
        cand = [i for i, (s, e, x) in enumerate(ss) if s - dt.timedelta(seconds=120) <= t]
        return cand[-1] if cand else None

    for j in mons:
        if j["tkind"] != "mon_ended" or j["task_id"] not in O or not O[j["task_id"]]["exit_line"]:
            continue
        c = classify(j, None)
        if c["rule"] not in ("replay2", "replay_fs"):
            continue
        t0 = P(j["start"])
        i = replay_session_at(t0, "m2-fresh-seed")
        death = max(fsd[i][1], tcd[replay_session_at(t0, "m2-train-cv")][1]) if c["rule"] == "replay2" else fsd[i][1]
        end = P(j["mon_ended"])
        S = c["sleep"]
        k = math.floor((end - t0).total_seconds() / S)
        if k >= 1:
            deltas.append((end - t0).total_seconds() / k - S)
    DELTA = statistics.median(deltas) if deltas else 5.0
    DELTA = min(max(DELTA, 0.0), 30.0)
    say(f"Check-period calibration from {len(deltas)} watcher loops that exited at a pause while tracked: "
        f"per-iteration overhead median {DELTA:.1f} s (range {min(deltas):.1f}-{max(deltas):.1f})" if deltas else "no calibration")

    # ---------------------------------------------------------------- memlog for S3 (first write after the Monitor ended)
    ML = []
    for r in csv.DictReader(open(os.path.join(REPO, "results", "raw", "memlog", "n100-gates.csv"), encoding="utf-8")):
        try:
            t_ml = P(r["utc"])
            if after_cut(t_ml):
                continue
            ML.append((t_ml, float(r["commit_pct"])))
        except Exception:
            pass
    MLT = [t for t, _ in ML]

    def mem_at(t):
        i = bisect.bisect_right(MLT, t) - 1
        return (ML[i], ML[i - 1] if i > 0 else None) if i >= 0 else (None, None)

    # ---------------------------------------------------------------- per-loop own exit
    marker_time = {}
    for j in mons:
        c = classify(j, None)
        if c["rule"] == "marker" and j["tkind"] == "mon_ended":
            t = P(j["mon_ended"])
            if c["marker"] not in marker_time or t < marker_time[c["marker"]]:
                marker_time[c["marker"]] = t
    c5_end = [w for w in W if w["run"] == "c5cal-20261015"][0]["end"]
    haiku_end = mtime_cut(os.path.join(REPO, "results", "raw", "runs", "loops-diag-haiku", "output.log"))
    bg_end = {b["task_id"]: b["tend"] for b in bgs if b["tkind"] in ("bg_completed", "bg_failed")}
    r6_deaths = [e for _, e in R6W]
    sub_last = {f: P(t) for f, t in T["last_ts"].items()}

    def own_exit(j, c):
        """Return (time or None for never, label, loose_pid_test)."""
        t0 = P(j["start"])
        r = c["rule"]
        if r in ("replay2", "replay_fs"):
            i = replay_session_at(t0, "m2-fresh-seed")
            if i is None:
                return None, "no session", False
            d_fs = fsd[i][1]
            it = replay_session_at(t0, "m2-train-cv")
            d_tc = tcd[it][1]
            death = max(d_fs, d_tc) if r == "replay2" else d_fs
            ex = first_check_after(t0, death, c["sleep"], DELTA)
            lab = f"both launchers of session {i + 1} gone" if r == "replay2" else f"fresh-seed launcher of session {i + 1} gone"
            if c.get("selfexit"):
                cap = t0 + dt.timedelta(seconds=5 * (300 + DELTA))
                if cap < ex:
                    ex, lab = cap, "self-exit before 30 min"
            return ex, lab, not c.get("strict")
        if r in ("pilot2", "pilot_fs"):
            pf0, pt0 = G["m2-replay-pilot-fresh-seed"][0], G["m2-replay-pilot-train-cv"][0]
            death = max(pf0[1], pt0[1]) if r == "pilot2" else pf0[1]
            if t0 > P("2026-10-24T02:00:00Z"):
                death = G["m2-replay-pilot-fresh-seed"][1][1]
            return first_check_after(t0, death, c["sleep"], DELTA), "pilot launchers gone", True
        if r == "r6":
            ex = first_check_after(t0, max(r6_deaths), 120, DELTA)
            return ex, "all three R6 launchers gone", not c.get("strict")
        if r == "c5done":
            return first_check_after(t0, c5_end, c["sleep"], DELTA), "C5 status reached 40 done", False
        if r == "marker":
            mt = marker_time.get(c["marker"])
            if mt is None:
                return None, f"{c['marker']} never seen by a tracked watcher", False
            return max(mt, P(j["start"])), f"{c['marker']} marker (first tracked sighting {F(mt)})", False
        if r == "diag_haiku":
            return first_check_after(t0, haiku_end, 60, DELTA), "diag-haiku job end (output.log mtime)", False
        if r == "wait_task":
            e = bg_end.get(c["task"])
            return (max(e, t0) if e else None), f"waits on task {c['task']}", False
        if r == "wait_file":
            pth = c["path"].replace("C:/", "/c/")
            pth = re.sub(r"^/c/", "C:/", pth)
            if never_open(pth):
                OPENED.append((pth, "not opened (outcome or results file)"))
                return None, "file not opened (outcome or results file)", False
            if os.path.exists(pth):
                mt = dt.datetime.fromtimestamp(os.stat(pth).st_mtime, UTC)
                if mt > UNTIL:
                    OPENED.append((pth, "not opened (written after the cut-off)"))
                    return None, "file written after the cut-off (unknown)", False
                try:
                    txt = open(pth, encoding="utf-8", errors="replace").read()
                    hit = re.search(c["pattern"].replace(r"\|", "|"), txt, re.M) is not None
                except Exception:
                    hit = False
                OPENED.append((pth, "pattern present" if hit else "pattern absent"))
                if hit:
                    return max(mt, t0) + dt.timedelta(seconds=c["sleep"]), "pattern present in file (<= mtime)", False
                return None, "pattern absent from file", False
            OPENED.append((pth, "file gone"))
            return None, "file gone (unknown)", False
        if r == "bounded":
            return t0 + dt.timedelta(seconds=c["seconds"]), "bounded sleep", False
        if r == "forever":
            return None, c["why"], False
        return None, "unclassified", False

    def first_write_after(j, c, after, until):
        """S3: earliest time >= after when the loop would print (state change, alert); replay/R6 loops only."""
        r = c["rule"]
        if r not in ("replay2", "replay_fs", "r6", "pilot2", "pilot_fs") or until is None:
            return None
        t0 = P(j["start"])
        S = c.get("sleep") or 300
        fam_two_in_row = ("monitor-cmd.sh" in j["cmd"] or "monitor-r6.sh" in j["cmd"] or "two=" in j["cmd"])
        fam_three = ("hi=$((hi+1))" in j["cmd"]) and not fam_two_in_row
        mstale = "mage" in j["cmd"]
        # alive flags change times
        if r in ("replay2", "replay_fs"):
            i = replay_session_at(t0, "m2-fresh-seed")
            deaths = [fsd[i][1]] + ([tcd[replay_session_at(t0, "m2-train-cv")][1]] if r == "replay2" else [])
        elif r == "r6":
            deaths = list(r6_deaths)
        else:
            deaths = [G["m2-replay-pilot-fresh-seed"][0][1], G["m2-replay-pilot-train-cv"][0][1]]
        hi = 0
        lastst = None
        mw = False
        t = t0
        k = 0
        while t <= until:
            ndead = sum(1 for d in deaths if d <= t)
            write = False
            if t > t0 and ndead != sum(1 for d in deaths if d <= t - dt.timedelta(seconds=S + DELTA)):
                write = True
            cur, prev = mem_at(t)
            if cur:
                if fam_two_in_row and prev and cur[1] > 85 and prev[1] > 85 and cur[0] != lastst:
                    write = True
                    lastst = cur[0]
                if fam_three:
                    hi = hi + 1 if cur[1] > 85 else 0
                    if hi == 3:
                        write = True
                if mstale and not mw and (t - cur[0]).total_seconds() > 900:
                    write = True
                    mw = True
            if write and t >= after:
                return t
            k += 1
            t = t0 + dt.timedelta(seconds=k * (S + DELTA))
        return None

    # ---------------------------------------------------------------- lifetimes under S1 / S2 / S3
    def next_after(t, pts):
        c = [p for p in pts if p > t]
        return min(c) if c else None

    app_pts = [t for t, _ in AR]
    loops = []
    for j in mons:
        if j["tkind"] == "mon_ended":
            j["c"] = classify(j, None)
            loops.append(dict(j=j, tracked=(P(j["start"]), j["tend"]), stray=None))
            continue
        c = classify(j, None)
        j["c"] = c
        if j["tkind"] == "no record":
            s0 = sub_last.get(j["file"]) or P(j["start"])
            how = "no end record (torn down with its agent?)"
        else:
            s0 = j["tend"]
            how = j["tkind"]
        ex, lab, loose = own_exit(j, c)
        res = {}
        for scen in ("S1", "S2", "S3"):
            ends = []
            if ex is not None:
                ends.append((ex, "own test: " + lab))
            mr = next_after(s0, MACHINE_RESTARTS)
            if mr:
                ends.append((mr, "machine restart"))
            # hand kills of watcher scripts
            if "monitor-cmd.sh" in j["cmd"] or "monitor-r6.sh" in j["cmd"]:
                kt, _ = hand_kill_after(s0)
                if kt is not None:
                    ends.append((kt, "hand kill"))
            if scen in ("S2", "S3"):
                ar = next_after(s0, app_pts)
                if ar and scen == "S2":
                    ends.append((ar, "Claude Code restart"))
            if scen == "S3":
                lim = min(e for e, _ in ends) if ends else s0 + dt.timedelta(days=3)
                fw = first_write_after(j, c, s0, lim)
                if fw:
                    ends.append((fw, "first write after the Monitor ended"))
            end, why = min(ends) if ends else (None, "unbounded")
            if end is not None and end < s0:
                end, why = s0, why
            res[scen] = (end, why)
        loops.append(dict(j=j, tracked=(P(j["start"]), s0), stray=res, how=how, loose=loose, own=(ex, lab)))

    # ---------------------------------------------------------------- bounds from Git Bash process lists (ps -ef)
    # A Git Bash `ps -ef` shows every MSYS process of the user (all share msys-2.0.dll), so a loop that S1-S3 keep
    # alive at the listing but that has no bash process started near its arming time had ended before the listing.
    say("")
    say("Process-list bounds (Git Bash `ps -ef | grep bash` listings Claude ran):")
    for (lts, lcmd, ltxt) in T["msys_ps"]:
        L_t = P(lts)
        if not re.search(r"ps -ef\s*\|\s*grep (-E )?[\"']?bash", lcmd):
            continue   # filtered listings (e.g. grep pytest) are not complete for bash
        starts = []
        dated = 0
        for line in ltxt.splitlines():
            m = re.match(r"\s*\S+\s+\d+\s+\d+\s+\S+\s+(\d\d):(\d\d):(\d\d)\s+(\S*bash\S*)", line)
            if m:
                loc = L_t.astimezone(EDT)
                st = loc.replace(hour=int(m.group(1)), minute=int(m.group(2)), second=int(m.group(3))).astimezone(UTC)
                if st > L_t + dt.timedelta(minutes=1):
                    st -= dt.timedelta(days=1)
                starts.append(st)
            elif re.match(r"\s*\S+\s+\d+\s+\d+\s+\S+\s+[A-Z][a-z]{2}\s+\d+\s+\S*bash", line):
                dated += 1
        if not starts and not dated:
            continue
        cut = collections.Counter()
        for Lp in loops:
            if not Lp["stray"]:
                continue
            t0 = P(Lp["j"]["start"])
            if t0 > L_t - dt.timedelta(minutes=10) or dated:
                continue
            if any(-120 <= (s - t0).total_seconds() <= 300 for s in starts):
                continue
            for scen in ("S1", "S2", "S3"):
                e, why = Lp["stray"][scen]
                if (e is None or e > L_t) and Lp["tracked"][1] < L_t:
                    Lp["stray"][scen] = (L_t, f"absent from the ps -ef listing at {F(L_t)} (ended earlier, time unknown)")
                    cut[scen] += 1
        say(f"   listing at {F(L_t)}: {len(starts)} bash processes (earliest {F(min(starts)) if starts else '-'}), "
            f"{dated} from earlier days; loops cut to the listing time: {dict(cut)}")

    # ---------------------------------------------------------------- peaks per window
    def intervals(scen):
        iv = []
        for L in loops:
            a, b = L["tracked"]
            if b is None:
                continue
            iv.append((a, b, "active", L))
            if L["stray"]:
                e, why = L["stray"][scen]
                iv.append((L["tracked"][1], e or HORIZON, "stray", L))
        return iv

    def peak(iv, ws, we, only=None):
        ev = []
        for a, b, k, L in iv:
            if only and k != only:
                continue
            a2, b2 = max(a, ws), min(b, we)
            if a2 < b2 or (a2 == b2 and a <= ws <= b):
                ev.append((a2, 1))
                ev.append((b2, -1))
        ev.sort(key=lambda x: (x[0], x[1]))
        cur = best = 0
        bt = None
        for t, d in ev:
            cur += d
            if cur > best:
                best, bt = cur, t
        return best, bt

    IV = {s: intervals(s) for s in ("S1", "S2", "S3")}
    show("")
    show("-" * 110)
    show(f"(1) MOST LOOPS ALIVE AT ONCE PER TIMED WINDOW (cut-off {UNTIL.isoformat().replace('+00:00', 'Z')})  "
         "[total = stray + the Monitor being tracked; stray = left running]")
    show("    S1: only own exit test, machine restarts and hand kills end a loop (the instruction). S2: also Claude Code "
         "restarts. S3: S1 plus death at the loop's first write after its Monitor ended (SIGPIPE hypothesis).")
    show("-" * 110)
    window_rows = []
    for w in W:
        row = dict(window=w["name"], start=w["start"], end=w["end"], note=w["note"])
        for s in ("S1", "S2", "S3"):
            tot, tt = peak(IV[s], w["start"], w["end"])
            st, stt = peak(IV[s], w["start"], w["end"], only="stray")
            row[s] = (tot, tt, st, stt)
        window_rows.append(row)
        if row["S1"][0] == 0 and row["S2"][0] == 0:
            show(f"  {w['name']:<52} {F(w['start'])} -> {F(w['end'])}: 0 loops")
            continue
        show(f"  {w['name']:<52} {F(w['start'])} -> {F(w['end'])}")
        for s in ("S1", "S2", "S3"):
            tot, tt, st, stt = row[s]
            show(f"       {s}: max total {tot:>2} at {F(tt)} | max stray {st:>2} at {F(stt)}")

    # which stray loops are in the non-replay windows
    say("")
    say("Stray loops alive in non-replay windows (S1):")
    for w in W:
        if w["kind"] in ("replay",):
            continue
        hits = []
        for L in loops:
            if not L["stray"]:
                continue
            a = L["tracked"][1]
            e, why = L["stray"]["S1"]
            e = e or HORIZON
            if a < w["end"] and e > w["start"]:
                hits.append(L)
        if hits:
            say(f"  {w['name']} ({F(w['start'])} -> {F(w['end'])}):")
            for L in hits:
                j = L["j"]
                e1 = L["stray"]["S1"]
                e2 = L["stray"]["S2"]
                say(f"     {j['task_id']} {j['role']:<4} armed {F(P(j['start']))} {L['how']} {F(L['tracked'][1])}; "
                    f"S1 end {F(e1[0])} ({e1[1]}); S2 end {F(e2[0])} ({e2[1]}); rule {j['c']['rule']}; {(j['desc'] or '')[:60]}")

    # ---------------------------------------------------------------- check against the 10-31 13:36 process list
    say("")
    say("-" * 110)
    say("RECONSTRUCTION CHECK against the process list Claude ran on 10-31 (Win32_Process, minute-resolution EDT)")
    say("-" * 110)
    pl = [p for p in T["proc_lists"] if "2026-10-31T13:3" in (p[0] or "")]
    check = {}
    if pl:
        ts, cmd, txt = sorted(pl)[0]
        tlist = P(ts)
        rows = []
        for line in txt.splitlines():
            m = re.match(r"\s*(\d+)\s+(\d+)\s+bash\.exe\s+(\d\d)-(\d\d) (\d\d):(\d\d)\s+(.*)", line)
            if m:
                pid, ppid = int(m.group(1)), int(m.group(2))
                st = dt.datetime(2026, int(m.group(3)), int(m.group(4)), int(m.group(5)), int(m.group(6)), tzinfo=EDT).astimezone(UTC)
                rows.append(dict(pid=pid, ppid=ppid, start=st, cmd=m.group(7)))
        pids = {r["pid"] for r in rows}
        snap = [r for r in rows if "shell-snapshots" in r["cmd"] or "snapshot-bash" in r["cmd"]]
        script_rows = [r for r in rows if r not in snap]
        top = [r for r in script_rows if r["ppid"] not in pids]
        sub = [r for r in script_rows if r["ppid"] in pids]
        say(f"listing at {F(tlist)}: bash.exe {len(rows)} = {len(top)} top-level script loops + {len(sub)} bash children "
            f"of listed bash + {len(snap)} Claude tool shells (snapshot)")
        say(f"  top-level + children = {len(top) + len(sub)}  (decisions.md 2026-10-31: '49 loops and 29 child processes'; "
            f"the kill sweep printed 'found: N' for bash.exe matching the scripts)")
        for k in T["kills"]:
            m = re.search(r"found: (\d+)", k[2])
            m2 = re.search(r"children: (\d+)", k[2])
            if m:
                say(f"  kill sweep at {F(P(k[0]))}: found {m.group(1)} bash.exe, children {m2.group(1) if m2 else '?'}")
        alive = []
        for L in loops:
            if not L["stray"] and not (L["tracked"][0] <= tlist <= L["tracked"][1]):
                continue
            a = L["tracked"][0]
            if L["stray"]:
                e = L["stray"]["S1"][0] or HORIZON
                if L["stray"]["S1"][1] == "hand kill":
                    e = e + dt.timedelta(seconds=1)
            else:
                e = L["tracked"][1]
            if a <= tlist < e:
                alive.append(L)
        # tracked at the listing: its Monitor was still live (it may be stopped later); stray: left running by then
        n_tracked = sum(1 for L in alive if L["tracked"][1] is not None and L["tracked"][0] <= tlist < L["tracked"][1])
        n_stray = len(alive) - n_tracked
        say(f"  reconstructed loops alive at {F(tlist)} (S1): {len(alive)} ({n_stray} stray, {n_tracked} tracked)")
        used = set()
        pairs = []
        for L in sorted(alive, key=lambda L: L["tracked"][0]):
            t0 = P(L["j"]["start"])
            best = None
            for r in top:
                if r["pid"] in used:
                    continue
                d = (r["start"] - t0).total_seconds()
                if -60 <= d <= 120 and (best is None or abs(d) < abs(best[1])):
                    best = (r, d)
            if best:
                used.add(best[0]["pid"])
                pairs.append((L, best[0]))
        unl = [L for L in alive if L not in [p[0] for p in pairs]]
        unp = [r for r in top if r["pid"] not in used]
        say(f"  paired one-to-one by start minute: {len(pairs)}; reconstructed without a process: {len(unl)}; "
            f"listed loops without a reconstructed Monitor: {len(unp)}")
        for L in unl:
            say(f"     unpaired reconstructed: {L['j']['task_id']} armed {F(P(L['j']['start']))}")
        for r in unp:
            say(f"     unpaired listed: pid {r['pid']} start {F(r['start'])}")
        older = [L for L in loops if L["stray"] and L["tracked"][0] < P("2026-10-30T19:38:00Z")
                 and (L["stray"]["S1"][0] or HORIZON) > tlist]
        say(f"  loops armed before session 8 that S1 keeps alive at the listing: {len(older)} (the listing has none older "
            f"than {F(min(r['start'] for r in top)) if top else '-'})")
        check = dict(listing=F(tlist), bash=len(rows), top=len(top), children=len(sub), snapshot=len(snap),
                     recon_alive=len(alive), recon_stray=n_stray, recon_tracked=n_tracked, paired=len(pairs),
                     unpaired_recon=len(unl), unpaired_listed=len(unp))

    # ---------------------------------------------------------------- (2) carry-overs (shape B / C)
    say("")
    say("-" * 110)
    say("(2) SHAPE B/C CARRY-OVERS: stopped / lost background jobs and stopped Monitors whose programs could outlive "
        "the stop beside a timed window")
    say("-" * 110)

    def overlap_windows(a, b):
        return [w for w in W if a < w["end"] and b > w["start"]]

    carry = []
    for j in bgs:
        if j["tkind"] in ("bg_completed", "bg_failed"):
            continue
        a = j["tend"] if j["tkind"] == "stopped" else None
        if a is None:
            # lost: no record or orphan at a restart
            orp = [P(r["ts"]) for r in T["restarts"] if j["task_id"] in r["tids"] and r["file"] == j["file"]]
            a = min(orp) if orp else sub_last.get(j["file"])
            shape = "C (job lost at a Claude Code restart)" if orp else "C? (no end record; agent ended)"
        else:
            shape = "B (TaskStop" + (", auto-backgrounded command)" if j.get("auto") else
                                     ", command backgrounded by the user)" if j.get("by_user") else ")")
        if a is None:
            continue
        c = j["cmd"]
        bound = outer = None
        why = "unknown (runs until its programs finish)"
        m = re.search(r"seq 1 (\d+)\).*?sleep (\d+)", c, re.S)
        if m:
            rounds, S = int(m.group(1)), int(m.group(2))
            t0 = P(j["start"])
            outer = t0 + dt.timedelta(seconds=rounds * (S + ROUND_COST))
            bound = outer
            why = f"bounded loop: {rounds} rounds of sleep {S} plus {ROUND_COST} s of work each"
            # its own exit test: every gate it names has N sessions in its meta.json and its status says running.
            # The session starts come from the gates' meta.json; status.json is never opened (taken to say running).
            mg = re.search(r'"(\d+) running"', c)
            gl = re.search(r"\bfor g in ([\w\- ]+);", c)
            if mg and gl and "gates/m2-$g/meta.json" in c:
                n = int(mg.group(1))
                ss = [G.get("m2-" + g) or [] for g in gl.group(1).split()]
                if all(len(s) >= n for s in ss):
                    t_ok = max(s[n - 1][0] for s in ss)
                    # a check under way at t_ok may have read a gate before the session's start: the next round starts
                    # within that check's cost plus one sleep, and its own check ends one round's cost later
                    own = t0 + dt.timedelta(seconds=ROUND_COST) if t_ok <= t0 else \
                        t_ok + dt.timedelta(seconds=S + 2 * ROUND_COST)
                    if own < outer:
                        bound = own
                        why = (f"bounded wait loop, own test: both gates' meta.json list {n} sessions and status.json says "
                               f"running (status.json not opened: taken to say running once the session started). "
                               f"Session {n} of both gates started by {F(t_ok)} (gates' meta.json); the first round that "
                               f"starts after that ends by {F(own)} (at most one {S} s sleep plus two rounds' checks, "
                               f"allowing {ROUND_COST} s a round for its two uv runs). Outer bound only: {rounds} rounds "
                               f"of sleep {S} plus {ROUND_COST} s of work each, {F(outer)}")
        if "watch_pilot.sh" in c:
            bound = P(j["start"]) + dt.timedelta(seconds=12 * 125 + 60)
            outer = None
            why = "watch_pilot.sh: 12 x sleep 120 then a short uv tally (the script as another top-level session wrote it)"
        cl = classify(j, None)
        if bound is None and cl["rule"] != "unknown" and re.search(r"\b(until|while)\b", c):
            ex, lab, _ = own_exit(j, cl)
            mr = next_after(a, MACHINE_RESTARTS)
            ar = next_after(a, app_pts)
            s1 = min([t for t in (ex, mr) if t is not None]) if (ex or mr) else None
            s2 = min([t for t in (ex, mr, ar) if t is not None]) if (ex or mr or ar) else None
            if ex is not None and ex <= a:
                continue   # its own test had already ended it
            bound = s1
            why = (f"wait loop ({lab}); S1 runs to {F(s1)} ({'own test' if ex is not None and ex == s1 else 'machine restart'}); "
                   f"S2 to {F(s2)}" + (" (Claude Code restart)" if s2 == ar else ""))
            shape = shape + ", loop with no exit of its own" if ex is None else shape
        o = O.get(j["task_id"])
        ev = ""
        if o:
            if o["mtime"] > a + dt.timedelta(seconds=2):
                ev = f"output file written {F(o['mtime'])}, after the stop: ran at least {int((o['mtime'] - a).total_seconds())} s more"
                if bound is None or bound < o["mtime"]:
                    bound = o["mtime"]
                    why = "at least until the output file's last write (true end unknown)"
            elif o["killed_marker"] and (o["lines_after_killed"] or 0) == 0:
                ev = "output file ends with [killed] and no later write"
        hi = bound or (a + dt.timedelta(hours=1))
        ov = overlap_windows(a, hi)
        if not ov:
            continue
        carry.append(dict(start=P(j["start"]), stop=a, shape=shape, what=(j["desc"] or "")[:90], cmd=c[:160].replace("\n", " "),
                          beside=", ".join(w["name"] for w in ov), bound=bound, why=why, evidence=ev,
                          transcript=j["file"], task=j["task_id"],
                          outer=outer if (outer is not None and bound is not None and outer > bound) else None))
    for L in loops:
        j = L["j"]
        if not L["stray"] or j["tkind"] != "stopped":
            continue
        a = L["tracked"][1]
        e1 = L["stray"]["S1"]
        ov = overlap_windows(a, e1[0] or HORIZON)
        if not ov:
            continue
        carry.append(dict(start=P(j["start"]), stop=a, shape="A+B (Monitor stopped by TaskStop)", what=(j["desc"] or "")[:90],
                          cmd=j["cmd"][:160].replace("\n", " "), beside=", ".join(w["name"] for w in ov), bound=e1[0],
                          why=f"S1: {e1[1]}; S2: {F(L['stray']['S2'][0])} ({L['stray']['S2'][1]}); "
                              f"S3: {F(L['stray']['S3'][0])} ({L['stray']['S3'][1]})" + ("; loose PID test" if L["loose"] else ""),
                          evidence="", transcript=j["file"], task=j["task_id"]))
    # NOEND monitors (speculative)
    for L in loops:
        j = L["j"]
        if not L["stray"] or j["tkind"] != "no record":
            continue
        a = L["tracked"][1]
        e1 = L["stray"]["S1"]
        ov = overlap_windows(a, e1[0] or HORIZON)
        if ov:
            carry.append(dict(start=P(j["start"]), stop=a, shape="A, speculative (Monitor with no end record)",
                              what=(j["desc"] or "")[:90], cmd=j["cmd"][:160], beside=", ".join(w["name"] for w in ov),
                              bound=e1[0], why=f"S1: {e1[1]}; S2: {F(L['stray']['S2'][0])} ({L['stray']['S2'][1]})",
                              evidence="", transcript=j["file"], task=j["task_id"]))
    carry.sort(key=lambda x: x["stop"])
    for cv in carry:
        dur = int((cv["bound"] - cv["stop"]).total_seconds()) if cv["bound"] else None
        say(f"  [{cv['task']}] stop {F(cv['stop'])} | {cv['shape']} | armed {F(cv['start'])}")
        say(f"      what: {cv['what']}  ::  {cv['cmd'][:120]}")
        say(f"      beside: {cv['beside']}")
        say(f"      could run to {F(cv['bound'])} ({dur} s after the stop) - {cv['why']}" if dur is not None
            else f"      could run: {cv['why']}")
        if cv.get("outer"):
            say(f"      outer bound only (its round limit): {F(cv['outer'])}")
        if cv["evidence"]:
            say(f"      evidence: {cv['evidence']}")
        say(f"      transcript: {cv['transcript']}")

    # the stdout copy of the carry-over list: start, stop, bound only
    show("")
    show(f"(2) CARRY-OVERS ({len(carry)}): start | stop | bound (the latest time it could still run; unknown = runs until "
         "its programs finish)")
    for cv in carry:
        show(f"  start {F(cv['start'])} | stop {F(cv['stop'])} | bound {F(cv['bound']) if cv['bound'] else 'unknown'}"
             + (f" (own exit test; outer bound only {F(cv['outer'])})" if cv.get("outer") else ""))

    # the 11-01 04:48 hand kill: the loop's sleep child
    say("")
    for L in loops:
        j = L["j"]
        if j["tkind"] == "stopped" and P(j["start"]) > P("2026-11-01T00:00:00Z"):
            t0 = P(j["start"])
            # sleep 300 begins after the first check
            k = math.floor(((L["tracked"][1]) - t0).total_seconds() / (300 + DELTA))
            sl_start = t0 + dt.timedelta(seconds=k * (300 + DELTA) + DELTA)
            k_end, k_start = hand_kill_after(L["tracked"][1])
            say(f"11-01 stopped loop {j['task_id']} armed {F(t0)} stopped {F(L['tracked'][1])}: its current 'sleep 300' "
                f"(started ~{F(sl_start)}) would run to ~{F(sl_start + dt.timedelta(seconds=300))} after the hand kill "
                f"at {F(k_start)}; the watcher's last leftover child was stopped by hand at {F(k_end)}")

    # ---------------------------------------------------------------- unclassified / unknown loops for review
    say("")
    say("Loops left running whose own exit could not be modelled (they run to the next end event under S1):")
    for L in loops:
        if L["stray"] and L["own"][0] is None and L["tracked"][1] > P("2026-10-04T00:00:00Z"):
            j = L["j"]
            e1 = L["stray"]["S1"]
            say(f"   {j['task_id']} {j['role']:<4} armed {F(P(j['start']))} {L['how']} {F(L['tracked'][1])}: "
                f"{L['own'][1]}; S1 end {F(e1[0])} ({e1[1]}); S2 end {F(L['stray']['S2'][0])}; {(j['desc'] or '')[:50]}")

    say("")
    say("Wait-loop files (opened only to test the loop's own grep pattern; outcome and results files never opened):")
    for pth, what in sorted(set(OPENED)):
        say(f"   {what}: {pth}")

    json.dump(dict(since_utc=since.isoformat().replace("+00:00", "Z") if since else None,
                   until=UNTIL.isoformat().replace("+00:00", "Z"),
                   windows=[dict(window=r["window"], start=F(r["start"]), end=F(r["end"]),
                                 **{s: dict(max_total=r[s][0], at=F(r[s][1]), max_stray=r[s][2], stray_at=F(r[s][3]))
                                    for s in ("S1", "S2", "S3")}) for r in window_rows],
                   check=check, delta_s=DELTA,
                   carryovers=[dict(task=c["task"], start=F(c["start"]), stop=F(c["stop"]), shape=c["shape"], what=c["what"],
                                    beside=c["beside"], bound=F(c["bound"]),
                                    outer_bound=F(c["outer"]) if c.get("outer") else None, why=c["why"],
                                    evidence=c["evidence"],
                                    transcript=c["transcript"]) for c in carry]),
              open(os.path.join(OUT, "result.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8").write("\n".join(REPORT) + "\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--until", default=DEFAULT_UNTIL, help="cut-off (UTC ISO time); later records and file events are ignored")
    ap.add_argument("--projects", default=str(Path.home() / ".claude" / "projects"), help="Claude Code transcripts folder")
    ap.add_argument("--temp", default=str(Path(tempfile.gettempdir()) / "claude"), help="Claude Code task-output folder")
    ap.add_argument("--repo", default=str(Path.cwd()), help="checkout that holds results/ and results/raw/")
    ap.add_argument("--out", default=str(Path.cwd() / OUT_NAME), help="gitignored folder for report.txt and result.json")
    return ap.parse_args(argv)


def setup(a):
    global REPO, PROJ, TMP, OUT, UNTIL, HORIZON, MACHINE_RESTARTS
    REPO, PROJ, TMP, OUT = (os.path.abspath(os.path.expanduser(p)) for p in (a.repo, a.projects, a.temp, a.out))
    u = dt.datetime.fromisoformat(a.until.replace("Z", "+00:00"))
    if u.tzinfo is None:
        sys.exit("--until needs a time zone (for example 2026-11-01T14:00:00Z)")
    UNTIL = u.astimezone(UTC)
    HORIZON = UNTIL + dt.timedelta(days=1)
    MACHINE_RESTARTS = [t for t in MACHINE_RESTARTS_ALL if t <= UNTIL]
    if not os.path.isdir(os.path.join(REPO, "results", "raw", "gates")):
        sys.exit("--repo must be the checkout that holds results/raw (the gates' meta.json files)")
    base = OUT
    while not os.path.isdir(base) and os.path.dirname(base) != base:
        base = os.path.dirname(base)
    try:
        ignored = subprocess.run(["git", "check-ignore", "-q", os.path.join(OUT, "report.txt")], cwd=base,
                                 capture_output=True).returncode == 0
    except OSError:
        ignored = False
    if not ignored:
        sys.exit("--out must be a folder that git ignores (for example results/raw/...): nothing written")
    os.makedirs(OUT, exist_ok=True)


if __name__ == "__main__":
    setup(parse_args())
    main()
