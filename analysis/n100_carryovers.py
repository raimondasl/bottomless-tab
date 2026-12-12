r"""Tooling carry-overs beside timed N100 runs (exploratory; not pre-registered).

Reconstructs the processes that Claude Code's own tooling (Monitor watcher loops, background Bash/PowerShell jobs,
jobs stopped with TaskStop) could have left running beside TIMED runs on the N100 (the run windows that ended on or
after 2026-10-11), from all of Claude Code's transcripts on this machine (the first record read is the earliest
date covered; it is the title's start date and since_utc in meta.json). Ported from the scratch script of 2026-11-01; this version adds the path
arguments, the cut-off, the split between committed and machine-local outputs, and the fixes from the cross-check
against the independent script (analysis/n100_carryovers_check.py): a wait loop's own exit test is checked against
the file it polls, background wait jobs with no end record are followed, Claude Code version changes count as
restarts under S2, and hand kills of a watcher's child processes are dated.

Reads tooling records only:
  * transcripts (every *.jsonl under --projects, main sessions and sub-agents): Monitor / background Bash /
    TaskStop calls, their task ids, task-notification end events (kind and timestamp, never the event text), Claude
    Code restart notices, the Claude Code version field of each record, and a few process listings (process ids,
    parents, start times, command lines of watcher shells);
  * task output files under --temp: size, mtime and the trailing "[killed]" / "[exited ...]" marker only;
  * scratchpad test-suite logs that a wait loop polls, only to test the loop's own grep pattern (never an outcome
    file and never a file under a results/ folder: see never_open());
  * run windows under --repo: session start / finish times, exit reasons and run ids from meta.json,
    sessions*.jsonl, worker-*.json and launch.json. results/raw/ is gitignored, so --repo must be the checkout that
    holds the raw run files (the main checkout), even when the script runs from a worktree.
It never opens outcome data (results.jsonl, decisions.jsonl, events.jsonl, output.log, units.jsonl, status counts,
scores ...) and never prints a count of units or edits of a run.

Cut-off (--until, default 2026-11-01T14:00:00Z). The transcripts keep growing, so that a re-run reproduces the same
numbers every source is cut at --until:
  * each transcript is read only up to its first record stamped after the cut-off (complete lines only; lines with no
    timestamp before that record are kept, as before); a transcript with no stamped record before the cut-off is
    skipped. meta.json records the count read and a SHA256 over the sorted (relative path, bytes read) list;
  * a task output file or scratchpad progress file last written after the cut-off is ignored (its state at the
    cut-off is unknown), and so is a launch.json written after it;
  * run sessions starting after the cut-off are dropped; one that ends after it (or has no end record and no machine
    restart before the cut-off) ends at the cut-off; machine restarts after it are dropped.

Writes
  --out      summary.md and meta.json (committed: no home path, user name, task id or command text);
  --raw-out  report.txt (the full report), n100_carryovers.json and n100_jobs.csv (machine-local detail; must be
             gitignored, which the script checks with git check-ignore before writing anything).

Run (from the checkout that will hold the outputs):
  PYTHONDONTWRITEBYTECODE=1 uv run --no-project python -I analysis/n100_carryovers.py --repo <main checkout>
"""
import argparse
import contextlib
import csv
import getpass
import glob
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

RUN_ID = "n100-carryovers-20261101"
DEFAULT_UNTIL = "2026-11-01T14:00:00Z"

# Set from the arguments in configure().
REPO = PROJECTS = TEMP_CLAUDE = None
UNTIL = None
WINDOWS_FROM = datetime(2026, 10, 11, tzinfo=timezone.utc)  # timed-run windows that ended before this are not checked
ROUND_CHECK_S = 10  # allowance for one round's uv/python checks in a bounded wait loop on the gates' session lists
INF = datetime(2100, 1, 1, tzinfo=timezone.utc)
MATCH_S = 180  # a reconstructed loop matches a listed process when their start times differ by less than this

# What the cut-off removed (reported in report.txt, summary.md and meta.json).
CUT = dict(outputs_ignored=set(), progress_ignored=set(), launch_ignored=set(), sessions_dropped=0, sessions_open=0,
           transcripts_skipped=0, skipped_unstamped=0, skipped_after=0, transcripts=[])
KNOWN_IDS = set()  # Claude Code task ids seen in the transcripts: machine-local, never in a committed file

# Machine restarts of the N100 (decisions.md; corroborated below from transcript process listings).
RESTARTS = [
    (datetime(2026, 10, 13, 22, 55, tzinfo=timezone.utc), "reboot during the luna pilot (decisions 2026-10-14: runner died ~22:55 UTC)"),
    (datetime(2026, 10, 29, 14, 0, tzinfo=timezone.utc), "restart ~14:00 UTC (decisions 2026-10-29)"),
    (datetime(2026, 10, 31, 23, 19, 18, tzinfo=timezone.utc), "restart; up at 23:19 UTC (decisions 2026-10-31); shutdown time not recorded, boot time used"),
]


def ts(s):
    if s is None:
        return None
    s = s.strip().replace("Z", "+00:00")
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc)


def fmt(d):
    if d is None:
        return "?"
    if d >= INF:
        return "never"
    return d.strftime("%m-%d %H:%M:%S")


def hrs(a, b):
    return (b - a).total_seconds() / 3600.0


def mtime(p):
    return datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc)


def load_json(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def local_to_utc(month_day_hm, year=2026, seconds=0):
    """US Eastern local wall time (the N100's zone) -> UTC. DST ends 2026-11-01 06:00 UTC."""
    m = re.match(r"(\d\d)-(\d\d) (\d\d):(\d\d)", month_day_hm)
    mo, dd, hh, mi = map(int, m.groups())
    naive = datetime(year, mo, dd, hh, mi, seconds, tzinfo=timezone.utc)
    edt = naive + timedelta(hours=4)
    return edt if edt < datetime(2026, 11, 1, 6, tzinfo=timezone.utc) else naive + timedelta(hours=5)


def cut_session(start, end):
    """Apply the cut-off to a run session: None when it starts after the cut-off, else (start, end, note)."""
    if start is None:
        return None
    if start > UNTIL:
        CUT["sessions_dropped"] += 1
        return None
    if end is not None and end > UNTIL:
        CUT["sessions_open"] += 1
        return start, UNTIL, "running at the cut-off"
    return start, end, ""


def launch_ok(lp):
    if not os.path.exists(lp):
        return False
    if mtime(lp) > UNTIL:
        CUT["launch_ignored"].add(os.path.basename(os.path.dirname(lp)))
        return False
    return True


# --------------------------------------------------------------------------------------------
# 1. Timed-run windows (start/finish/exit/run id only)
# --------------------------------------------------------------------------------------------
def load_windows():
    W = []  # dict(group, run, label, start, end, exit, pid)

    def add(group, run, label, start, end, exit_reason, pid=None, note=""):
        if start is None:
            return
        W.append(dict(group=group, run=run, label=label, start=start, end=end, exit=exit_reason, pid=pid, note=note))

    gates = {}
    for run in ("m2-fresh-seed", "m2-train-cv", "m2-replay-pilot-fresh-seed", "m2-replay-pilot-train-cv"):
        p = os.path.join(REPO, "results", "raw", "gates", run, "meta.json")
        if not os.path.exists(p):
            sys.exit("run files not found under --repo (%s is missing); pass --repo <the checkout holding results/raw>" % scrub(p))
        m = load_json(p)
        ss = []
        for i, s in enumerate(m.get("sessions", [])):
            c = cut_session(ts(s.get("started_utc")), ts(s.get("finished_utc")))
            if c is None:
                continue
            ss.append(dict(idx=i, start=c[0], end=c[1], exit=s.get("exit_reason"), pid=s.get("pid")))
            grp = "replay-pilot" if "pilot" in run else "replay"
            add(grp, run, f"{run} s{i}", c[0], c[1], s.get("exit_reason"), s.get("pid"), c[2])
        gates[run] = ss

    # R6: committed per-worker session lines, falling back to the raw worker heartbeat files.
    r6 = {}
    for k in range(3):
        p = os.path.join(REPO, "results", "real-ref", "real-ref-20261029", f"sessions-w{k}.jsonl")
        rows = []
        if os.path.exists(p):
            byp = {}
            with open(p, encoding="utf-8") as fh:
                for line in fh:  # a start line and an end line per session, joined by pid
                    d = json.loads(line)
                    r = byp.setdefault(d.get("pid"), dict(start=None, end=None, exit=None, pid=d.get("pid")))
                    r["start"] = r["start"] or ts(d.get("started_utc"))
                    r["end"] = r["end"] or ts(d.get("finished_utc"))
                    r["exit"] = r["exit"] or d.get("exit_reason")
            for r in byp.values():
                c = cut_session(r["start"], r["end"])
                if c is not None:
                    r["start"], r["end"], r["note"] = c
                    rows.append(r)
        if not rows:
            d = load_json(os.path.join(REPO, "results", "raw", "real-ref", "real-ref-20261029", f"worker-{k}.json"))
            c = cut_session(ts(d.get("started_utc")), ts(d.get("updated_utc")))
            if c is not None:
                rows.append(dict(start=c[0], end=c[1], exit=d.get("exit_reason"), pid=d.get("pid"), note=c[2]))
        r6[k] = rows
        for r in rows:  # the window is the session's own start and finish (not the launcher's start)
            add("R6", "real-ref-20261029", f"R6 worker {k}", r["start"], r["end"], r["exit"], r["pid"], r.get("note", ""))

    # Loop runs (paid pilots, C2, C5) on the N100: sessions.jsonl start/exit lines (read up to the cut-off).
    paths = glob.glob(os.path.join(REPO, "results", "loops", "*", "sessions.jsonl"))
    paths += glob.glob(os.path.join(REPO, "results", "c5-calibration", "loops", "*", "sessions.jsonl"))
    for p in sorted(paths):
        run = os.path.basename(os.path.dirname(p))
        cur = None
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                t = d.get("type")
                u = ts(d.get("utc"))
                if u is not None and u > UNTIL:
                    if t == "start":
                        CUT["sessions_dropped"] += 1
                    elif t == "exit" and cur is not None:
                        CUT["sessions_open"] += 1
                        cur["end"], cur["exit"], cur["note"] = UNTIL, None, "running at the cut-off"
                        W.append(cur)
                        cur = None
                    continue
                if t == "start":
                    if cur is not None:  # a start without an exit: ended by a reboot
                        W.append(cur)
                    mach = d.get("machine")
                    prof = mach.get("profile") if isinstance(mach, dict) else None
                    cur = dict(group="loops", run=run, label=f"{run} session@{fmt(u)}", start=u,
                               end=None, exit=None, pid=d.get("pid"), note="", machine=prof or "n100 (no machine field)")
                elif t == "exit" and cur is not None:
                    cur["end"] = u
                    cur["exit"] = d.get("exit_reason")
                    W.append(cur)
                    cur = None
        if cur is not None:
            W.append(cur)
    # Diagnostic runs and paid smoke checks.
    for p in sorted(glob.glob(os.path.join(REPO, "results", "diag", "*", "meta.json"))):
        m = load_json(p)
        for i, s in enumerate(m.get("sessions") or []):
            c = cut_session(ts(s.get("started_utc")), ts(s.get("ended_utc")))
            if c is not None:
                add("diag", m.get("run_id"), f"{m.get('run_id')} s{i}", c[0], c[1], s.get("exit_reason"), note=c[2])
    for p in sorted(glob.glob(os.path.join(REPO, "results", "llm-smoke", "*", "meta.json"))):
        m = load_json(p)
        rid = os.path.basename(os.path.dirname(p))
        c = cut_session(ts(m.get("started_utc")), ts(m.get("finished_utc")))
        if c is not None:
            add("llm-smoke", rid, rid, c[0], c[1], m.get("exit_reason"), note=c[2])

    full = list(W)
    out = []
    for w in W:
        if w.get("machine") and not str(w["machine"]).startswith("n100"):
            continue  # 285H runs
        if w["end"] is None:  # no exit record: ended by the next machine restart (only for sessions since WINDOWS_FROM)
            if w["start"] < WINDOWS_FROM:
                continue
            nxt = [r for r, _ in RESTARTS if r > w["start"]]
            if nxt:
                w["end"] = nxt[0]
                w["note"] = "no exit record; ended by the reboot at " + fmt(nxt[0])
            else:  # no restart before the cut-off: still running then
                w["end"] = UNTIL
                w["note"] = "no exit record by the cut-off; taken as running then"
        if w["end"] and w["end"] < WINDOWS_FROM:
            continue
        out.append(w)
    out.sort(key=lambda w: w["start"])
    return out, gates, r6, full


# --------------------------------------------------------------------------------------------
# 2. Transcripts: tooling records only
# --------------------------------------------------------------------------------------------
NOTE_RE = re.compile(r"<task-notification>(.*?)</task-notification>", re.S)
TID_RE = re.compile(r"<task-id>(.*?)</task-id>")
ST_RE = re.compile(r"<status>(.*?)</status>")
SUM_RE = re.compile(r"<summary>(.*?)</summary>", re.S)
EXP_RE = re.compile(r"<event>\[Monitor expired after (\d+)m")
STARTED_RE = re.compile(r"\s*Monitor started \(task (\w+)")
BG_RE = re.compile(r"\s*Command running in background with ID: (\w+)")
MOVED_RE = re.compile(r"moved to the background \(ID: (\w+)\)")
ORPH_IDS_RE = re.compile(r"[Tt]ask ids: ([^<]*)")
STOP_OK_RE = re.compile(r"Successfully stopped task: (\w+)")


def transcript_files():
    files = []
    for proj in sorted(glob.glob(os.path.join(PROJECTS, "*"))):
        if not os.path.isdir(proj):
            continue
        for fp in sorted(glob.glob(os.path.join(proj, "*.jsonl"))):
            files.append((os.path.splitext(os.path.basename(fp))[0], "main", fp))
        for sess in sorted(glob.glob(os.path.join(proj, "*"))):
            sub = os.path.join(sess, "subagents")
            if os.path.isdir(sub):
                for fp in sorted(glob.glob(os.path.join(sub, "**", "*.jsonl"), recursive=True)):
                    files.append((os.path.basename(sess), "sub", fp))
    return files


def prefix_lines(fp, st):
    """Yield (line, parsed record or None) for a transcript's complete lines before its first record stamped after
    the cut-off. Lines before the file's first stamped record are held back until one is seen, so a transcript with
    no stamped record before the cut-off yields nothing. Sets st['nbytes'] (bytes yielded) and st['read']."""
    st.update(nbytes=0, read=False, after=False)
    pending = []
    with open(fp, "rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # a last line still being written
            line = raw.decode("utf-8", errors="replace")
            try:
                d = json.loads(line)
            except Exception:
                d = None
            t = ts(d.get("timestamp")) if isinstance(d, dict) and isinstance(d.get("timestamp"), str) else None
            if t is not None and t > UNTIL:
                st["after"] = True
                break
            if not st["read"]:
                pending.append((len(raw), line, d))
                if t is None:
                    continue
                st["read"] = True
                for n, ln, dd in pending:
                    st["nbytes"] += n
                    yield ln, dd
                pending = []
                continue
            st["nbytes"] += len(raw)
            yield line, d


def note_kind(body):
    st = (ST_RE.search(body) or [None, ""])[1] if ST_RE.search(body) else ""
    sm = SUM_RE.search(body)
    sm = sm.group(1) if sm else ""
    if EXP_RE.search(body):
        return "expired"
    if "didn't finish before the previous session ended" in body:
        return "orphan"
    if "stream ended" in sm or "ended without producing output" in sm:
        return "stream_ended"
    if sm.startswith("Background command") and "completed" in sm:
        return "bg_completed"
    if sm.startswith("Background command") and "failed" in sm:
        return "bg_failed"
    if sm.startswith("Monitor event"):
        return "event"
    return "status:" + st if st else "other"


def result_text(b):
    cc = b.get("content")
    if isinstance(cc, list):
        cc = " ".join(x.get("text", "") for x in cc if isinstance(x, dict))
    return str(cc or "")


# Process listings / kill sweeps / boot-time checks that matter, matched by tool description.
LISTING_DESCS = {
    "list_1031": re.compile(r"^List the console and terminal processes on the N100$"),
    "sweep_1031": re.compile(r"^Stop every leftover watcher script and its children$"),
    "kill_1101": re.compile(r"^Stop any leftover watcher processes after stopping the monitor$"),
    "child_1101": re.compile(r"^Look for the stopped watcher's leftover child processes$"),
    "list_1101": re.compile(r"^List the watcher processes with their start times$"),
    "boot_1031": re.compile(r"^Check the restart, Docker, the image, the checkout and stray watchers$"),
}
PS_EF_RE = re.compile(r"ps -ef \| grep -E \"bash\|xargs\"")


def scan_transcripts():
    uses, results, notes, scripts, sedits, notices_cc = {}, {}, [], [], [], defaultdict(list)
    listings = {}
    pending_listing = {}
    last_ts = {}  # transcript file -> its last stamped record before the cut-off
    versions = defaultdict(list)  # session -> [(record time, Claude Code version)] over its main and sub-agent transcripts
    first_t = None
    files = transcript_files()
    n_read = 0
    for sess, kind, fp in files:
        st = {}
        for line, d in prefix_lines(fp, st):
            if isinstance(d, dict) and isinstance(d.get("timestamp"), str):
                t0 = ts(d["timestamp"])
                if t0 is not None:
                    if fp not in last_ts or t0 > last_ts[fp]:
                        last_ts[fp] = t0
                    if first_t is None or t0 < first_t:
                        first_t = t0
                    if isinstance(d.get("version"), str) and d["version"]:
                        versions[sess].append((t0, d["version"]))
            if not ('"tool_use"' in line or "tool_result" in line or "task-notification" in line):
                continue
            if d is None:
                continue
            t = ts(d.get("timestamp"))
            msg = d.get("message") or {}
            c = msg.get("content")
            if isinstance(c, list):
                for b in c:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_use":
                        name, inp = b.get("name"), b.get("input") or {}
                        if b["id"] in uses:
                            continue
                        if name in ("Monitor", "Bash", "PowerShell", "TaskStop", "KillShell"):
                            rec = dict(id=b["id"], name=name, t=t, file=fp, session=sess, kind=kind,
                                       desc=inp.get("description") or "", command=inp.get("command") or "",
                                       timeout_ms=inp.get("timeout_ms"), bg=bool(inp.get("run_in_background")),
                                       task_id=inp.get("task_id") or inp.get("shell_id"))
                            uses[b["id"]] = rec
                            for key, rx in LISTING_DESCS.items():
                                if rx.search(rec["desc"]):
                                    pending_listing[b["id"]] = key
                            if name == "Bash" and PS_EF_RE.search(rec["command"]):
                                pending_listing[b["id"]] = "ps_ef"
                            if name == "Bash" and "sed -i" in rec["command"] and re.search(r"monitor-(cmd|r6)\.sh", rec["command"]):
                                sedits.append(dict(t=t, command=rec["command"]))
                        if name in ("Write", "Edit"):
                            p = inp.get("file_path") or ""
                            if re.search(r"scratchpad[\\/]monitor-(cmd|r6)\.sh$", p):
                                scripts.append(dict(t=t, path=os.path.basename(p), op=name,
                                                    text=(inp.get("content") or "") + (inp.get("new_string") or "")))
                    elif b.get("type") == "tool_result":
                        tid = b.get("tool_use_id")
                        if tid in results:
                            continue
                        txt = result_text(b)
                        r = dict(t=t, is_error=bool(b.get("is_error")))
                        m = STARTED_RE.match(txt)
                        if m:
                            r.update(task=m.group(1), what="monitor")
                        m = BG_RE.match(txt) or MOVED_RE.search(txt[:300])
                        if m:
                            r.update(task=m.group(1), what="bg", autobg=bool(MOVED_RE.search(txt[:300])))
                        tur = d.get("toolUseResult")
                        if isinstance(tur, dict) and tur.get("backgroundTaskId") and "task" not in r:
                            r.update(task=tur["backgroundTaskId"], what="bg")
                        m = STOP_OK_RE.search(txt[:200])
                        if m:
                            r["stopped"] = m.group(1)
                        if tid in pending_listing:
                            listings.setdefault(pending_listing[tid], (uses[tid]["t"] if tid in uses else t, txt, fp, t))
                        results[tid] = r
            if t is None:
                continue  # api-request blobs repeat notifications without timestamps
            texts = []
            if d.get("type") == "queue-operation" and isinstance(d.get("content"), str):
                texts.append(d["content"])
            if isinstance(c, str):
                texts.append(c)
            elif isinstance(c, list):
                texts += [b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text"]
            if "attachment" in d:
                texts.append(json.dumps(d["attachment"]))
            for tx in texts:
                if "task-notification" not in tx:
                    continue
                for m in NOTE_RE.finditer(tx.replace('\\"', '"').replace("\\n", "\n")):
                    body = m.group(1)
                    k = note_kind(body)
                    ids = [x for x in TID_RE.findall(body) if not x.startswith("__")]
                    if k == "orphan":
                        om = ORPH_IDS_RE.search(body)
                        if om:
                            ids += [x.strip(" .") for x in om.group(1).split(",")]
                        notices_cc[sess].append((t, frozenset(x for x in ids if x)))
                    for x in set(ids):
                        if x:
                            notes.append(dict(task=x, kind=k, t=t))
        if st["read"]:
            n_read += 1
            CUT["transcripts"].append((os.path.relpath(fp, PROJECTS).replace("\\", "/"), st["nbytes"]))
        else:
            CUT["transcripts_skipped"] += 1  # begun after the cut-off, or a file with no timestamps (workflow journals)
            CUT["skipped_after" if st["after"] else "skipped_unstamped"] += 1
    # Claude Code restarts from their notices, dated to the second of the notice record. Claude Code queues a notice and
    # then delivers it, so one restart leaves two notice records; a notice that lists the same task ids as the
    # session's previous one, within 15 minutes of it, repeats that restart and is counted once (dated at the first).
    restarts_cc, notice_counts = {}, {}
    for sess, nn in notices_cc.items():
        keep = []
        for t, ids in sorted(nn, key=lambda x: x[0]):
            if keep and ids == keep[-1][1] and t - keep[-1][0] < timedelta(minutes=15):
                keep[-1][2] += 1
                continue
            keep.append([t, ids, 1])
        restarts_cc[sess] = [k[0] for k in keep]
        notice_counts[sess] = [k[2] for k in keep]
    # Claude Code version changes: a session whose record carries a different version from its previous record was
    # restarted in between; the restart is dated at the first record with the new version (the latest it can be).
    ver_changes = defaultdict(list)
    for sess, vv in versions.items():
        vv.sort()
        for (ta, va), (tb, vb) in zip(vv, vv[1:]):
            if va != vb:
                ver_changes[sess].append(dict(t=tb, before=ta, old=va, new=vb))
    restarts_s2 = {s: sorted(set(restarts_cc.get(s, set())) | {c["t"] for c in ver_changes.get(s, [])})
                   for s in set(restarts_cc) | set(ver_changes)}
    # Stop-Process calls naming process ids (hand kills of single processes, e.g. a watcher's child)
    stop_pids = []
    for u in uses.values():
        if u["name"] == "PowerShell" and u["t"] and "Stop-Process" in u["command"]:
            pids = {int(x) for grp in re.findall(r"Stop-Process\b[^;\n|]*?-Id\s+(\d+(?:\s*,\s*\d+)*)", u["command"])
                    for x in re.split(r"\s*,\s*", grp)}
            if pids:
                stop_pids.append((u["t"], pids))
    return dict(uses=uses, results=results, notes=notes, scripts=scripts, sedits=sedits,
                restarts_cc=restarts_cc, notice_counts=notice_counts, ver_changes=ver_changes, restarts_s2=restarts_s2, stop_pids=sorted(stop_pids, key=lambda x: x[0]),
                last_ts=last_ts, first_t=first_t, listings=listings, n_files=n_read, n_found=len(files))


# --------------------------------------------------------------------------------------------
# 3. Task output files: size / mtime / end marker only
# --------------------------------------------------------------------------------------------
def output_file(tid):
    for p in glob.glob(os.path.join(TEMP_CLAUDE, "*", "*", "tasks", tid + ".output")):
        size = os.path.getsize(p)
        mt = mtime(p)
        if mt > UNTIL:  # written after the cut-off: its state at the cut-off is unknown
            CUT["outputs_ignored"].add(tid)
            return None
        with open(p, "rb") as f:
            f.seek(max(0, size - 48))
            tail = f.read()
        m = re.search(rb"\[(killed|exited with code (-?\d+))\]\s*$", tail)
        marker = None if not m else ("killed" if m.group(1) == b"killed" else "exit " + m.group(2).decode())
        return dict(size=size, mtime=mt, marker=marker)
    return None


# --------------------------------------------------------------------------------------------
# 4. Classify commands and emulate when each loop / program ends by itself
# --------------------------------------------------------------------------------------------
def script_features(scan):
    """Times at which monitor-cmd.sh / monitor-r6.sh gained the self-exit and the robust PID test."""
    self_exit = [s["t"] for s in scan["scripts"] if s["t"] and s["path"] == "monitor-cmd.sh" and "-gt 1740" in s["text"]]
    robust = [e["t"] for e in scan["sedits"] if e["t"] and ("(uv|python)" in e["command"] or "cmd|uv|python" in e["command"])]
    return dict(self_exit=min(self_exit) if self_exit else INF, robust=min(robust) if robust else INF)


def current_session(sessions, t0):
    cur = None
    for s in sessions:
        if s["start"] and s["start"] - timedelta(seconds=120) <= t0:
            cur = s
    return cur


def pid_watch_end(t0, watched, period):
    """First check (every `period` s from t0) at which every watched launcher process is gone."""
    dead = t0
    for sessions in watched:
        cur = current_session(sessions, t0)
        if cur and cur["end"] and cur["end"] > dead:
            dead = cur["end"]
    k = math.ceil(max(0.0, (dead - t0).total_seconds()) / period)
    return t0 + timedelta(seconds=k * period)


def norm_path(p):
    p = p.replace("\\", "/").strip("'\"")
    p = re.sub(r"^([A-Za-z]):/", lambda m: "/" + m.group(1).lower() + "/", p)
    return p.lower()


PATH_RE = re.compile(r"""(?:[A-Za-z]:[\\/]|/c/)[^\s'"<>|;&$]*?\.(?:log|txt|output|json)""")

# Files the script never opens: outcome files of a run, gate decision / result files, and anything under a results/
# folder (run data). A wait loop polling one of them keeps an untested end.
OUTCOME_NAMES = {"results.jsonl", "decisions.jsonl", "events.jsonl", "output.log", "units.jsonl", "status.json"}


def never_open(path):
    p = path.replace("\\", "/").lower()
    base = p.rsplit("/", 1)[-1]
    return (base in OUTCOME_NAMES or any(w in base for w in ("decision", "result", "outcome", "score", "label"))
            or re.search(r"(^|/)results/", p) is not None)


def readable_tool_file(path):
    """An absolute path the script may open (Git Bash /c/ form accepted), or None."""
    fp = re.sub(r"^/([A-Za-z])/", lambda m: m.group(1).upper() + ":/", path.replace("\\", "/"))
    if not re.match(r"^[A-Za-z]:/", fp) or never_open(fp):
        return None
    return fp


GREP_RE = re.compile(r"""^\s*grep\s+-(?:qE|Eq|q)\s+(?:"(?P<dq>(?:[^"\\]|\\.)*)"|'(?P<sq>[^']*)')\s+"""
                     r"""(?:"(?P<pd>[^"]+)"|'(?P<ps>[^']+)'|(?P<pb>[^\s"'<>|;&()]+))\s*(?:2>\s*/dev/null)?\s*$""")


def bre_to_py(p):
    """A grep basic regular expression (GNU) as a Python one: \\| \\( \\) \\{ \\} \\+ \\? are operators, | ( ) { } + ?
    are literals."""
    out, i = [], 0
    while i < len(p):
        c = p[i]
        if c == "\\" and i + 1 < len(p):
            out.append(p[i + 1] if p[i + 1] in "|(){}+?" else c + p[i + 1])
            i += 2
            continue
        out.append("\\" + c if c in "|(){}+?" else c)
        i += 1
    return "".join(out)


def until_test(cmd):
    """The exit test of an `until grep -q[E] PAT FILE [&& grep -q[E] PAT FILE ...]; do` wait loop as a list of
    (compiled pattern, file path), with the command's own variables expanded in the path; None for any other shape."""
    m = re.search(r"\buntil\s+(.+?);\s*do\b", cmd, re.S)
    if not m or "||" in m.group(1):
        return None
    var = {}
    for v in re.finditer(r"""(?:^|[;&\s])(\w+)=(?:"([^"]*)"|'([^']*)'|([^\s;&|"']+))""", cmd[:m.start()]):
        var[v.group(1)] = next(g for g in v.groups()[1:] if g is not None)
    tests = []
    for part in m.group(1).split("&&"):
        g = GREP_RE.match(part)
        if not g:
            return None
        ere = bool(re.match(r"\s*grep\s+-(qE|Eq)", part))
        if g.group("dq") is not None:
            pat = re.sub(r'\\([\\"$`])', r"\1", g.group("dq"))  # the shell's double-quote escapes
            if re.search(r"\$[\w{]", pat):
                return None
        else:
            pat = g.group("sq")
        path = g.group("pd") or g.group("ps") or g.group("pb")
        if g.group("ps") is None:
            path = re.sub(r"\$\{(\w+)\}|\$(\w+)", lambda x: var.get(x.group(1) or x.group(2), x.group(0)), path)
        if "$" in path:
            return None
        try:
            tests.append((re.compile(pat if ere else bre_to_py(pat), re.M), path))
        except re.error:
            return None
    return tests


def file_test(tests):
    """Whether a wait loop's exit test passes on the files as they stood at the cut-off: ('present' or 'absent',
    basename of the deciding file, its last write), or None when a file cannot be read (missing, written after the
    cut-off, relative, or never to be opened)."""
    state, name, last = "present", None, None
    for rx, path in tests:
        fp = readable_tool_file(path)
        if fp is None or not os.path.isfile(fp):
            return None
        mt = mtime(fp)
        if mt > UNTIL:  # written after the cut-off: its content at the cut-off is unknown
            CUT["progress_ignored"].add(os.path.basename(fp))
            return None
        with open(fp, encoding="utf-8", errors="replace") as fh:
            hit = rx.search(fh.read()) is not None
        if not hit and state == "present":
            state, name, last = "absent", os.path.basename(fp), mt
        elif state == "present" and (last is None or mt > last):
            name, last = os.path.basename(fp), mt
    return state, name, last


def classify(job, ctx):
    """Returns (kind, natural_end (INF = never, None = unknown), note, flags)."""
    cmd, t0 = job["command"], job["t"]
    feats, gates, r6 = ctx["feats"], ctx["gates"], ctx["r6"]
    flags = set()
    for pat, fl in (("docker ps", "calls docker ps each round"), ("uv run", "starts uv/python each round"),
                    ("git ls-remote", "git ls-remote (network) each round"), ("gh api", "gh api (network) each round"),
                    ("tasklist", "tasklist each round (opened a console window when orphaned)")):
        if pat in cmd and ("while" in cmd or "until" in cmd or "for " in cmd):
            flags.add(fl)
    script = re.search(r"bash \S*scratchpad/(monitor-(?:cmd|r6)\.sh)", cmd)
    sleeps = [int(x) for x in re.findall(r"sleep (\d+)", cmd)]
    period = sleeps[-1] if sleeps else 60
    if (script and script.group(1) == "monitor-cmd.sh") or ("loops-gates-" in cmd and "tasklist" in cmd):
        if script:
            period, pilot, both = 300, False, True
            self_exit = t0 >= feats["self_exit"]
            robust = t0 >= feats["robust"]
            flags.add("tasklist each round (opened a console window when orphaned)")
        else:
            pilot = "loops-gates-pilot-" in cmd
            both = "pt=" in cmd
            self_exit = "-gt 1740" in cmd
            robust = "(cmd|uv|python)" in cmd
        runs = ["m2-replay-pilot-fresh-seed", "m2-replay-pilot-train-cv"] if pilot else ["m2-fresh-seed", "m2-train-cv"]
        if not both:
            runs = runs[:1]
        end = pid_watch_end(t0, [gates[r] for r in runs], period)
        note = "exits when the %s launcher(s) it watches are gone" % "+".join(r.replace("m2-", "") for r in runs)
        if self_exit:
            end = min(end, t0 + timedelta(seconds=1500))
            note += ", or by itself after 25 min"
        if not robust:
            flags.add("loose PID test (a recycled PID could have kept it alive)")
        return "replay-watch", end, note, flags
    if (script and script.group(1) == "monitor-r6.sh") or "real-ref-w" in cmd:
        end = pid_watch_end(t0, [r6[k] for k in range(3)], 120)
        if t0 < feats["robust"]:
            flags.add("loose PID test (worker 2's old PID was held by a sleep.exe at 18:41)")
        flags.add("tasklist each round (opened a console window when orphaned)")
        return "r6-watch", end, "exits when all three R6 launchers are gone", flags
    m = re.search(r'"name": "([\w\-]+)".*"alive": true', cmd)
    if "bottomless.detach status" in cmd and m:
        name = m.group(1)
        lp = os.path.join(REPO, "results", "raw", "runs", name, "launch.json")
        rid = None
        if launch_ok(lp):
            rm = re.search(r"--run-id (\S+)", " ".join(load_json(lp).get("cmd", [])))
            rid = rm.group(1) if rm else None
        ws = [w for w in ctx["allwin_full"] if w["run"] == rid and w["start"] <= t0 + timedelta(minutes=5)]
        end = max([w["end"] for w in ws if w["end"]], default=None)
        return "detach-watch", (end + timedelta(seconds=period)) if end else None, f"exits when detached job {name} ({rid}) ends", flags
    m = re.search(r"tasks/(\w+)\.output", cmd)
    if m and ("until" in cmd or "while" in cmd):
        ref = m.group(1)
        done = ctx["selfend"].get(ref)
        return "wait-on-task", (done + timedelta(seconds=period)) if done else None, f"exits when task {ref} finishes", flags
    if "c5cal-20261015/status.json" in cmd:
        if re.search(r"-ge 40 \]; then echo[^;]*; exit 0", cmd):
            c5 = [w for w in ctx["allwin_full"] if w["run"] == "c5cal-20261015"]
            end = c5[-1]["end"] + timedelta(seconds=period) if c5 else None
            return "c5-watch", end, "exits when C5 reaches 40 of 40", flags
        return "forever", INF, "no exit (git ls-remote and C5 status every %ds)" % period, flags
    if re.search(r"\btail\b[^|;]*-f", cmd):
        return "forever", INF, "tail -f never ends by itself", flags
    looping = "while true" in cmd or re.match(r"\s*(\S+=\S+;\s*)*until\b", cmd) or "; until " in cmd
    if looping:
        # The loop's own exit test, checked against the file it polls (not for a job that ended by itself, whose
        # end is known): when the test does not pass on the file as it stood at the cut-off, the loop never exits
        # by itself, whatever other jobs on the same file did (e.g. a writer killed by its time-out before it
        # printed the line the loop waits for).
        tests = None if job.get("ended_self") else until_test(cmd)
        ft = file_test(tests) if tests else None
        if ft and ft[0] == "absent":
            return "forever", INF, "its exit test never passes: what it waits for is not in %s (last written %s)" % (ft[1], fmt(ft[2])), flags
        paths = {norm_path(p) for p in PATH_RE.findall(cmd)}
        mk = re.search(r"grep -qE? ['\"]?([A-Za-z][\w\-]*-DONE|ALL DONE)", cmd)
        cands = []
        for j in ctx["jobs"]:
            se = ctx["selfend"].get(j["task"])
            if j["task"] == job["task"] or not se or se <= t0:
                continue
            jp = {norm_path(p) for p in PATH_RE.findall(j["command"])}
            if paths & jp and (not mk or mk.group(1) in j["command"] or j["tool"] != "Monitor"):
                cands.append(se)
        if cands:
            return "wait-on-file", min(cands) + timedelta(seconds=period), "exits when the file it polls is complete (a job on the same file ended then%s)" % (
                "; its exit test passes on the file" if ft else ""), flags
        if ft:  # the test passes on the file: it passed by the file's last write at the latest
            return "wait-on-file", ft[2] + timedelta(seconds=period), "exits when its exit test passes (at the latest one check after %s's last write)" % ft[1], flags
        if mk:  # a DONE marker in a scratchpad progress file (test-suite tooling, not run data): present or not at the cut-off?
            for p in PATH_RE.findall(cmd) + [x + "/" + y for x, y in re.findall(r"S='([^']+)'.*?\$S/([\w.\-]+\.txt)", cmd)]:
                fp = readable_tool_file(p)
                if fp is not None and os.path.isfile(fp):
                    mt = mtime(fp)
                    if mt > UNTIL:  # written after the cut-off: its content at the cut-off is unknown
                        CUT["progress_ignored"].add(os.path.basename(fp))
                        continue
                    with open(fp, encoding="utf-8", errors="replace") as fh:
                        present = mk.group(1) in fh.read()
                    if not present:
                        return "forever", INF, "waits for '%s', which never appeared in %s" % (mk.group(1), os.path.basename(fp)), flags
                    return "wait-on-file", mt + timedelta(seconds=period), "exits when '%s' appears (at the latest by the file's last write)" % mk.group(1), flags
        if "while true" in cmd and not re.search(r"\b(exit|break)\b", cmd):
            return "forever", INF, "while-true loop with no exit", flags
        return "conditional-loop", None, "loop with an exit condition that could not be dated", flags
    m = re.search(r"for \w+ in \$\(seq (\d+) (\d+)\)", cmd)
    gm = re.search(r"for g in ([\w\- ]+?);\s*do\b.*?results/raw/gates/m2-\$g/meta\.json.*?len\(m\['sessions'\]\).*?"
                   r"case \"\$n\" in \"(\d+) running\"\*\).*?if \[ \$ok = (\d+) \]; then[^;]*; exit 0", cmd, re.S)
    if m and gm:
        # A bounded wait loop whose own test is the gates' session lists: each round checks every gate (one uv/python
        # run each), exits when all of them list K sessions and their status says running, else sleeps. The session
        # starts are read from the gates' meta.json (their status files are never opened: taken to say running then).
        n = int(m.group(2)) - int(m.group(1)) + 1
        runs, k = ["m2-" + g for g in gm.group(1).split()], int(gm.group(2))
        outer = t0 + timedelta(seconds=n * (period + ROUND_CHECK_S))
        starts = [next((s["start"] for s in gates.get(r, []) if s["idx"] == k - 1), None) for r in runs]
        if int(gm.group(3)) == len(runs) and all(starts):
            ready = max(max(starts), t0)
            # the round under way when the last of them started ends within ROUND_CHECK_S, then one sleep, then the
            # first round begun after it, whose checks pass
            end = min(outer, ready + timedelta(seconds=period + 2 * ROUND_CHECK_S))
            return "bounded-loop", end, (
                "exits by its own test at the end of the first round begun after %s meta.json listed %d sessions (the "
                "last of those sessions started %s; their status, which is not read here, is taken to say running "
                "then), allowing %d s for a round's uv/python checks; %d rounds of sleep %d, to %s, is the outer bound only"
                % ("both runs'" if len(runs) == 2 else "every run's", k, fmt(max(starts)), ROUND_CHECK_S, n, period, fmt(outer))), flags
        return "bounded-loop", outer, "its own test (%d sessions listed in each run's meta.json) never passed: at most %d rounds of sleep %d, allowing %d s for a round's uv/python checks" % (
            k, n, period, ROUND_CHECK_S), flags
    if m:
        n = int(m.group(2)) - int(m.group(1)) + 1
        return "bounded-loop", t0 + timedelta(seconds=n * (period + 5)), f"at most {n} rounds of sleep {period}", flags
    m = re.search(r"\((\d+) min(?: max)?\)", job["desc"])
    if m:
        return "self-limited", t0 + timedelta(minutes=int(m.group(1)) + 1), f"stops itself after {m.group(1)} min", flags
    m = re.match(r"\s*sleep (\d+)\s*[;&]", cmd)
    if m:
        return "sleep-then", t0 + timedelta(seconds=int(m.group(1)) + 10), f"sleeps {m.group(1)} s, then one read", flags
    if "pytest" in cmd:
        return "pytest", t0 + timedelta(minutes=70), "a pytest run (estimate: the full suite took up to ~64 min on the N100)", flags
    return "one-shot", None, "ends when its command finishes (duration unknown)", flags


LOOP_KINDS = {"replay-watch", "r6-watch", "detach-watch", "wait-on-task", "wait-on-file", "c5-watch", "forever",
              "conditional-loop", "bounded-loop", "self-limited"}


def wlabel(w):
    return w["label"].split(" session@")[0] if w["group"] == "loops" else w["label"]


def child_note(c):
    """A watcher's child process left after its loop was killed: (created, end, end of its sleep, hand-stop time)."""
    if c[3] and c[3] < c[2]:
        return "its sleep.exe child stopped by hand at %s (else to %s)" % (fmt(c[3]), fmt(c[2]))
    return "sleep.exe child to %s" % fmt(c[1])


# --------------------------------------------------------------------------------------------
# 5. Scrubbing for the committed outputs
# --------------------------------------------------------------------------------------------
def home_forms():
    h = str(Path.home())
    forms = {h, h.replace("\\", "/"), h.replace("\\", "\\\\")}
    if re.match(r"^[A-Za-z]:[\\/]", h):
        rest = h[2:].replace("\\", "/")
        forms.add("/" + h[0].lower() + rest)  # Git Bash form
        forms.add("/" + h[0].upper() + rest)
        forms.add(h[0] + "-" + rest.replace("/", "-"))  # Claude Code's project-folder form
    return sorted(forms, key=len, reverse=True)


def scrub(s):
    """The home folder written as ~ (every form it takes in paths)."""
    s = str(s)
    for f in home_forms():
        s = re.sub(re.escape(f), "~", s, flags=re.I)
    return s


def safe(s):
    """Text for the committed summary: home folder as ~, and no unit counts of a run ('40 of 40' and the like)."""
    s = scrub(s)
    s = re.sub(r"\btask (\w+) finishes", lambda m: "the task it waits on finishes" if m.group(1) in KNOWN_IDS else m.group(0), s)
    s = re.sub(r"\b\w+\b", lambda m: "another task" if m.group(0) in KNOWN_IDS else m.group(0), s)
    s = re.sub(r"\breaches (\d+) of \1\b", "finishes", s)
    s = re.sub(r"\breaching (\d+) of \1\b", "finishing", s)
    s = re.sub(r"\b(\d+) of \1\b", "all", s)
    return s


def check_clean(name, text):
    """Refuse to write a committed file that holds the home path, the user name or something shaped like a key."""
    low = text.lower()
    bad = [f for f in home_forms() if f.lower() in low]
    if set(re.findall(r"\b\w+\b", text)) & KNOWN_IDS:
        bad.append("a task id")
    for u in {Path.home().name, getpass.getuser()}:
        if u and len(u) >= 3 and u.lower() in low:
            bad.append("the user name")
    for rx in (r"\bsk-[A-Za-z0-9_\-]{16,}", r"\bhf_[A-Za-z0-9]{16,}", r"\bAKIA[0-9A-Z]{16}\b", r"\bgh[pousr]_[A-Za-z0-9]{20,}"):
        if re.search(rx, text):
            bad.append("a key-shaped string")
    if bad:
        sys.exit("refusing to write %s: it would contain %s" % (name, ", ".join(sorted(set(bad)))))


def cell(s):
    return safe(s).replace("|", "\\|").replace("\n", " ")


def git(dirpath, *args):
    try:
        r = subprocess.run(["git", "-C", str(dirpath), *args], capture_output=True, text=True)
    except OSError:
        return None, None
    return r.returncode, r.stdout.strip()


def ranges(nums):
    """[1, 2, 3, 4, 6] -> '1-4 and 6'."""
    nums = sorted(nums)
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        parts.append(str(nums[i]) if i == j else "%d-%d" % (nums[i], nums[j]))
        i = j + 1
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


# --------------------------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------------------------
def configure():
    global REPO, PROJECTS, TEMP_CLAUDE, UNTIL, RESTARTS
    import tempfile
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--projects", default=str(Path.home() / ".claude" / "projects"), help="Claude Code transcripts")
    ap.add_argument("--temp", default=str(Path(tempfile.gettempdir()) / "claude"), help="Claude Code's temp folder (task output files)")
    ap.add_argument("--repo", default=str(Path.cwd()), help="checkout holding the run files, results/raw included")
    ap.add_argument("--until", default=DEFAULT_UNTIL, help="cut-off (ISO UTC); records and file events after it are ignored")
    ap.add_argument("--out", default=str(Path.cwd() / "results" / "contention" / RUN_ID), help="committed outputs")
    ap.add_argument("--raw-out", default=str(Path.cwd() / "results" / "raw" / "contention" / RUN_ID), help="machine-local outputs (gitignored)")
    a = ap.parse_args()
    REPO, PROJECTS, TEMP_CLAUDE = os.path.abspath(a.repo), os.path.abspath(a.projects), os.path.abspath(a.temp)
    UNTIL = ts(a.until)
    if UNTIL is None:
        sys.exit("--until is not an ISO time: %s" % a.until)
    RESTARTS = [r for r in RESTARTS if r[0] <= UNTIL]
    return a


def main():
    t_run = datetime.now(timezone.utc)
    a = configure()
    out_dir, raw_dir = Path(a.out).resolve(), Path(a.raw_out).resolve()
    rc, _ = git(Path.cwd(), "check-ignore", "-q", str(raw_dir))
    if rc != 0:
        sys.exit("refusing to run: --raw-out %s is not gitignored in the current checkout" % scrub(raw_dir))
    rc, _ = git(Path.cwd(), "check-ignore", "-q", str(out_dir / "summary.md"))
    if rc == 0:
        sys.exit("refusing to run: --out %s is gitignored, so the summary could not be committed" % scrub(out_dir))
    here = Path(__file__).resolve().parent
    _, commit = git(here, "rev-parse", "HEAD")
    _, porcelain = git(here, "status", "--porcelain")
    dirty = None if porcelain is None else bool(porcelain)
    _, repo_commit = git(REPO, "rev-parse", "HEAD")

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        S = report()
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "report.txt").write_text(buf.getvalue(), encoding="utf-8")

    t_end = datetime.now(timezone.utc)
    summary = build_summary(S)
    check_clean("summary.md", summary)
    lst = sorted(CUT["transcripts"])
    list_text = "".join("%s\t%d\n" % (p, n) for p, n in lst)
    script_bytes = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    meta = dict(
        experiment="contention", run_id=RUN_ID, exploratory=True, prereg="not pre-registered (exploratory)",
        script="analysis/n100_carryovers.py", script_sha256=hashlib.sha256(script_bytes).hexdigest(),
        script_sha256_basis="the script's bytes with LF line endings (as git stores it)",
        git_commit=commit, git_dirty=dirty, repo_git_commit=repo_commit,
        until_utc=UNTIL.isoformat(),
        since_utc=S["scan"]["first_t"].replace(microsecond=0).isoformat() if S["scan"]["first_t"] else None,
        since_basis="the first transcript record read (the earliest date covered)",
        windows_from_utc=WINDOWS_FROM.isoformat(),
        windows_from_basis="timed-run windows that ended before this are not checked",
        run_started_utc=t_run.isoformat(timespec="seconds"), run_finished_utc=t_end.isoformat(timespec="seconds"),
        run_seconds=round((t_end - t_run).total_seconds(), 1),
        inputs=dict(projects=scrub(PROJECTS), temp=scrub(TEMP_CLAUDE), repo=scrub(REPO)),
        # Only what the cut-off fixes: the counts of transcripts found, begun after the cut-off or without timestamps
        # change as new transcripts and workflow journals appear, so they are in report.txt, not here.
        transcripts=dict(
            read=len(lst),
            bytes_read=sum(n for _, n in lst),
            list_sha256=hashlib.sha256(list_text.encode("utf-8")).hexdigest(),
            list_basis="sha256 over UTF-8 lines '<path relative to --projects, forward slashes>\\t<bytes read up to the "
                       "first record stamped after the cut-off>\\n', sorted by path; no file contents"),
        cutoff_effects=dict(task_output_files_ignored=len(CUT["outputs_ignored"]),
                            progress_files_ignored=len(CUT["progress_ignored"]),
                            launch_files_ignored=len(CUT["launch_ignored"]),
                            run_sessions_dropped=CUT["sessions_dropped"], run_sessions_open_at_cutoff=CUT["sessions_open"]),
        outputs=dict(committed=["summary.md", "meta.json"],
                     machine_local="results/raw/contention/%s/ (gitignored): report.txt, n100_carryovers.json, n100_jobs.csv" % RUN_ID),
        python=sys.version.split()[0],
    )
    meta_text = json.dumps(meta, indent=1) + "\n"
    check_clean("meta.json", meta_text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    (out_dir / "meta.json").write_text(meta_text, encoding="utf-8", newline="\n")
    print(summary)
    print("wrote %s and meta.json; machine-local detail in %s" % (scrub(out_dir / "summary.md"), scrub(raw_dir)))
    S["write_raw"](raw_dir)


def report():
    allwin, gates, r6, allwin_full = load_windows()
    scan = scan_transcripts()
    uses, results, notes = scan["uses"], scan["results"], scan["notes"]

    by_task = defaultdict(lambda: defaultdict(list))
    for n in notes:
        by_task[n["task"]][n["kind"]].append(n["t"])
    stops = defaultdict(list)
    for u in uses.values():
        if u["name"] in ("TaskStop", "KillShell") and results.get(u["id"], {}).get("stopped"):
            stops[results[u["id"]]["stopped"]].append(u["t"])

    jobs = []
    for u in uses.values():
        r = results.get(u["id"], {})
        if not r.get("task") or r.get("is_error") or u["name"] not in ("Monitor", "Bash", "PowerShell"):
            continue
        if (u["name"] == "Monitor") != (r.get("what") == "monitor"):
            continue
        tid = r["task"]
        k = by_task.get(tid, {})
        first = lambda key: min(k[key]) if k.get(key) else None
        jobs.append(dict(task=tid, tool=u["name"], t=u["t"], desc=u["desc"], command=u["command"], session=u["session"], file=u["file"],
                         agent="main" if u["kind"] == "main" else os.path.basename(u["file"])[:23], autobg=r.get("autobg", False),
                         timeout_ms=u.get("timeout_ms"),
                         self_end=min([x for x in (first("stream_ended"), first("bg_completed"), first("bg_failed")) if x], default=None),
                         expired=first("expired"), orphan=first("orphan"),
                         stopped=min([s for s in stops.get(tid, []) if s and s >= u["t"]], default=None),
                         out=output_file(tid)))
    jobs.sort(key=lambda j: j["t"])
    KNOWN_IDS.update(x for x in [j["task"] for j in jobs] + [n["task"] for n in notes] + [u["task_id"] for u in uses.values() if u["task_id"]]
                     if isinstance(x, str) and len(x) >= 6 and re.search(r"\d", x) and re.search(r"[A-Za-z]", x))
    selfend ={j["task"]: j["self_end"] for j in jobs if j["self_end"]}
    ctx = dict(feats=script_features(scan), gates=gates, r6=r6, allwin=allwin, allwin_full=allwin_full, selfend=selfend, jobs=jobs)

    # ---------------------------------------------------------------- end events from the transcripts
    L = scan["listings"]
    sweep_t, sweep_txt = (L["sweep_1031"][0], L["sweep_1031"][1]) if "sweep_1031" in L else (None, "")
    kill_1101_t = L["kill_1101"][0] if "kill_1101" in L else None
    sleep_child = None  # (created, end, end of its sleep, hand-stop time or None)
    if "child_1101" in L:
        m = re.search(r"(\d+)\s+(\d+)\s+sleep\.exe\s+\"[^\"]*sleep\.exe\" (\d+) (\d+)/(\d+)/(\d{4}) (\d+):(\d+):(\d+) (AM|PM)", L["child_1101"][1])
        if m:
            pid, ppid, secs, mo, dd, yy, hh, mi, ss, ap = m.groups()
            created = local_to_utc("%02d-%02d %02d:%02d" % (int(mo), int(dd), int(hh) % 12 + (12 if ap == "PM" else 0), int(mi)), seconds=int(ss))
            nat_end = created + timedelta(seconds=int(secs))
            # a later Stop-Process naming the child's process id ends it then (or it had ended already)
            hand = min([k for k, pids in scan["stop_pids"] if int(pid) in pids and L["child_1101"][0] <= k], default=None)
            sleep_child = (created, min(nat_end, hand) if hand else nat_end, nat_end, hand)
    absent_after = []  # (observation time, oldest start among the bash processes then alive, text)
    if "ps_ef" in L:
        t, txt = L["ps_ef"][0], L["ps_ef"][1]
        starts = re.findall(r"\S+\s+\d+\s+\d+\s+\?\s+(\d\d):(\d\d):(\d\d) /usr/bin/bash", txt)
        if starts:
            hh, mi, ss = map(int, min(starts))
            oldest = local_to_utc("%02d-%02d %02d:%02d" % (t.month, t.day, hh, mi), seconds=ss)
            absent_after.append((t, oldest, "MSYS ps -ef at %s listed %d bash processes, the oldest started %s" % (fmt(t), len(starts), fmt(oldest))))
    if "list_1101" in L:
        t, txt = L["list_1101"][0], L["list_1101"][1]
        cds = re.findall(r"bash\.exe (\d+)/(\d+)/(\d{4}) (\d+):(\d+):(\d+) (AM|PM)", txt)
        if cds:
            ut = [local_to_utc("%02d-%02d %02d:%02d" % (int(a), int(b), int(h) % 12 + (12 if ap == "PM" else 0), int(mi)), seconds=int(s))
                  for a, b, _, h, mi, s, ap in cds]
            absent_after.append((t, min(ut), "process list at %s: %d bash processes, the oldest started %s" % (fmt(t), len(cds), fmt(min(ut)))))
    roots_1031, kids_1031, t_list = [], [], None
    bash_1031 = shells_1031 = 0  # every bash.exe in the list; those that are Claude Code's own tool shells
    if "list_1031" in L:
        t_list, txt = L["list_1031"][0], L["list_1031"][1]
        procs = {}
        for line in txt.splitlines():
            m = re.match(r"\s*(\d+)\s+(\d+)\s+bash\.exe\s+(\d\d-\d\d \d\d:\d\d)\s+(.*)$", line)
            if m:
                bash_1031 += 1
            if m and "/AppData/Local/Temp/claude/" in m.group(4) and "Git\\usr\\bin\\bash.exe" in m.group(4):
                procs[int(m.group(1))] = dict(pid=int(m.group(1)), ppid=int(m.group(2)), start=local_to_utc(m.group(3)))
            elif m and re.search(r"shell-snapshots|snapshot-bash", m.group(4)):
                shells_1031 += 1
        for p in procs.values():
            (kids_1031 if p["ppid"] in procs else roots_1031).append(p)

    # ---------------------------------------------------------------- per-job survival
    rows = []
    for j in jobs:
        tool_events = sorted((t, h) for t, h in ((j["expired"], "expired"), (j["stopped"], "stopped by TaskStop"),
                                                  (j["orphan"], "lost at a Claude Code restart")) if t)
        j["ended_self"] = bool(j["self_end"] and (not tool_events or j["self_end"] <= tool_events[0][0]))
        kind, nat, note, flags = classify(j, ctx)
        j.update(kindc=kind, natural=nat, natnote=note, flags=flags, carry=None, unknown_end=False, wrote_after=False, child=None)
        if j["ended_self"]:
            j.update(how="ended by itself", tool_end=j["self_end"])
            continue
        o = j["out"]
        if tool_events:
            te, how = tool_events[0]
        elif o and o["marker"] == "killed":
            te, how = o["mtime"], "killed by the tool, no stop or notice recorded (time limit?)"
        elif o and o["marker"] and o["marker"].startswith("exit"):
            j.update(how="ended by itself (output file)", tool_end=o["mtime"])
            continue
        elif j["tool"] == "Monitor" and (scan["last_ts"].get(j["file"]) or j["timeout_ms"]):
            # a Monitor that no notice ever ended: tracked until the last record of the transcript that started it (its
            # agent's end), or until its own time limit if that came first
            lim = j["t"] + timedelta(milliseconds=j["timeout_ms"]) if j["timeout_ms"] else INF
            last = scan["last_ts"].get(j["file"]) or INF
            te, how = min(lim, last), ("no end record (torn down with its agent?); tracking taken to end at its transcript's last record"
                                       if last <= lim else "no end record (torn down with its agent?); presumed expiry at its time limit")
        elif j["tool"] != "Monitor" and (kind in LOOP_KINDS or nat is not None) and scan["last_ts"].get(j["file"]):
            # a background loop (or a job with a datable end) that no notice ever ended: followed from the last record
            # of the transcript that started it (its agent's end)
            te, how = scan["last_ts"][j["file"]], "no end record; tracking taken to end at its transcript's last record"
        else:
            te, how = None, "no end record"
        j.update(how=how, tool_end=te)
        if te is None:
            continue
        wrote_after = bool(o and j["tool"] != "Monitor" and o["mtime"] > te + timedelta(seconds=2))
        j["wrote_after"] = wrote_after
        if kind in LOOP_KINDS or nat is not None:
            end = nat if nat is not None else INF
            why = note if nat is not None else "end not datable"
            j["unknown_end"] = nat is None
        else:  # one-shot program: evidence only
            end = o["mtime"] if wrote_after else te
            why = "its output file was last written then" if wrote_after else "no evidence it outlived the stop"
        if wrote_after and o["mtime"] > end:
            end, why = o["mtime"], "its output file was last written then"
        if end < te:
            end, why = te, "had already ended by itself"
        uses_script = bool(re.search(r"monitor-(cmd|r6)\.sh", j["command"]))
        caps = []
        if sweep_t and uses_script and j["t"] < sweep_t:
            caps.append((sweep_t, "killed in the 2026-10-31 sweep"))
        if kill_1101_t and j["stopped"] and j["stopped"] <= kill_1101_t <= j["stopped"] + timedelta(minutes=2):
            caps.append((kill_1101_t, "loop killed by hand"))
        caps += [(r, "machine restart") for r, _ in RESTARTS if r > te]
        for t_obs, oldest, desc in absent_after:
            if j["t"] < oldest - timedelta(minutes=1) and t_obs > te:
                caps.append((t_obs, "seen gone: " + desc))
        if roots_1031 and j["t"] < t_list - timedelta(minutes=10) and te < t_list and uses_script:
            if not any(abs((r["start"] - j["t"]).total_seconds()) < MATCH_S for r in roots_1031):
                caps.append((t_list, "seen gone: not in the 2026-10-31 13:36 process list"))
        cap = min([c for c in caps if c[0] > te], default=None)
        if cap and cap[0] < end:
            end, why = cap[0], cap[1] + ("" if nat is None or nat >= INF else "; else would have run to " + fmt(nat))
        if sleep_child and j["stopped"] and sleep_child[0] - timedelta(minutes=5) <= j["stopped"] <= sleep_child[0] + timedelta(minutes=5):
            j["child"] = sleep_child
        # restart notices and version changes; a restart at the end of tracking itself (a job lost at that restart)
        # is its S2 end
        cc = [t for t in scan["restarts_s2"].get(j["session"], []) if t >= te]
        j.update(carry=(te, end), why=why, s2_cap=cc[0] if cc else None, s2_end=min(end, cc[0]) if cc else end)
        rows.append(j)

    # ---------------------------------------------------------------- report header
    print("=" * 110)
    print("TOOLING CARRY-OVERS BESIDE TIMED N100 RUNS, transcripts from %s (first record), run windows that ended on or after %s, cut-off %s (all times UTC, mm-dd hh:mm:ss)" % (
        scan["first_t"].date(), WINDOWS_FROM.date(), UNTIL.isoformat()))
    print("transcript files read up to the cut-off: %d (of %d found; skipped: %d begun after the cut-off, %d with no timestamped record, i.e. workflow journals); Monitor calls with a task id: %d; background Bash/PowerShell jobs: %d (auto-backgrounded after a timeout: %d)" % (
        scan["n_files"], scan["n_found"], CUT["skipped_after"], CUT["skipped_unstamped"], sum(j["tool"] == "Monitor" for j in jobs), sum(j["tool"] != "Monitor" for j in jobs), sum(1 for j in jobs if j["autobg"])))
    print("cut-off effects: task output files ignored (written after it): %d; progress files ignored: %d; launch files ignored: %d; run sessions dropped: %d; run sessions open at the cut-off: %d" % (
        len(CUT["outputs_ignored"]), len(CUT["progress_ignored"]), len(CUT["launch_ignored"]), CUT["sessions_dropped"], CUT["sessions_open"]))
    hows = defaultdict(int)
    for j in jobs:
        hows[("Monitor" if j["tool"] == "Monitor" else "bg job") + ": " + j["how"].split(",")[0].split(";")[0]] += 1
    print("how they ended (tool view, all dates):", dict(sorted(hows.items())))
    print("monitor-cmd.sh: robust PID test from %s, self-exit from %s" % (fmt(ctx["feats"]["robust"]), fmt(ctx["feats"]["self_exit"])))
    print("Claude Code restarts from their notices (dated at the first notice record; notice records per restart):",
          {s[:8]: ["%s (%d)" % (fmt(t), n) for t, n in zip(v, scan["notice_counts"][s])] for s, v in scan["restarts_cc"].items()})
    print("Claude Code version changes (S2 restarts, dated at the first record with the new version):",
          {s[:8]: ["%s %s -> %s %s" % (fmt(c["before"]), c["old"], fmt(c["t"]), c["new"]) for c in v] for s, v in scan["ver_changes"].items()})
    print("machine restarts:", "; ".join(fmt(r) + " " + d for r, d in RESTARTS))
    if "boot_1031" in L:
        m = re.search(r"(\w+day, \w+ \d+, \d{4} \d+:\d+:\d+ [AP]M)", L["boot_1031"][1])
        print("  corroboration: boot time read at the 2026-10-31 23:25 check: %s local (EDT)" % (m.group(1) if m else "?"))
    sweep_counts = None
    if sweep_t:
        m = re.search(r"found: (\d+).*?children: (\d+).*?left: (\d+)", sweep_txt, re.S)
        sweep_counts = tuple(int(x) for x in m.groups()) if m else None
        print("2026-10-31 sweep started %s: found %s watcher-script bash processes, %s children, %s left" % ((fmt(sweep_t),) + (m.groups() if m else ("?",) * 3)))
    if kill_1101_t:
        print("2026-11-01 hand kill of a stopped watcher's loop at %s; its sleep.exe child %s" % (
            fmt(kill_1101_t), ("created %s, its sleep would have ended %s; %s" % (
                fmt(sleep_child[0]), fmt(sleep_child[2]), ("stopped by hand (Stop-Process on its process id) at %s" % fmt(sleep_child[3]))
                if sleep_child[3] else "no Stop-Process on its process id")) if sleep_child else "?"))
    print("Stop-Process calls naming process ids:", ", ".join("%s %s" % (fmt(k), sorted(p)) for k, p in scan["stop_pids"]) or "none")
    for t_obs, oldest, desc in absent_after:
        print("absence evidence:", desc)

    print("\nTIMED RUN WINDOWS (N100; start/finish/exit from the run files)")
    for w in allwin:
        print("  %-12s %-44s %s -> %s  exit=%s %s" % (w["group"], w["label"][:44], fmt(w["start"]), fmt(w["end"]), w["exit"], w.get("note") or ""))

    # ---------------------------------------------------------------- (1) loops alive at once
    def alive_at(win_s, win_e, scen):
        ev = []
        for j in jobs:
            if j["tool"] != "Monitor" or j["kindc"] not in LOOP_KINDS:
                continue
            s = j["t"]
            e = (j["carry"][1] if scen == "S1" else j["s2_end"]) if j["carry"] else (j.get("tool_end") or s)
            sf = j["carry"][0] if j["carry"] else INF
            if e > win_s and s < win_e:
                ev.append((s, e, sf, j))
        pts = sorted({max(s, win_s) for s, _, _, _ in ev} | {sf for _, _, sf, _ in ev if win_s <= sf < win_e} | {win_s})
        best = (0, 0, 0, win_s)  # (most loops at once, stray ones at that moment, undatable, the moment)
        most_stray = (0, win_s)  # the most stray loops at any moment
        for p in pts:
            live = [x for x in ev if x[0] <= p < x[1]]
            known = [x for x in live if not x[3]["unknown_end"]]
            stray = [x for x in known if x[2] <= p]
            if (len(known), len(stray)) > best[:2]:
                best = (len(known), len(stray), len(live) - len(known), p)
            if len(stray) > most_stray[0]:
                most_stray = (len(stray), p)
        started = sum(1 for s, _, _, _ in ev if win_s <= s < win_e)
        docker = sum(1 for s, e, sf, j in ev if "calls docker ps each round" in j["flags"] and sf < win_e)
        return best, started, docker, most_stray

    print("\n(1) SHAPE A: watcher loops alive at once in each timed window")
    print("    S1 = a loop ends only at its own exit condition, the 2026-10-31 sweep, a machine restart or a process list that shows it gone;")
    print("    S2 = a Claude Code restart (a restart notice, or a change of Claude Code version between a session's records) also ends it.")
    print("    'stray' = still running after its Monitor expired or was stopped, counted at the moment the total peaks; 'most stray' = the most stray")
    print("    loops at any moment, when higher; '+u' = loops with an undatable end. Background-job loops are not counted (they are in (2) and (3)).")
    win_list = []
    nses = max(len(gates["m2-fresh-seed"]), len(gates["m2-train-cv"]))
    for i in range(nses):
        a = [s for r in ("m2-fresh-seed", "m2-train-cv") for s in gates[r] if s["idx"] == i]
        win_list.append(("replay session %d (meta index %d)" % (i + 1, i), min(s["start"] for s in a), max(s["end"] for s in a)))
    pilot_runs = ("m2-replay-pilot-fresh-seed", "m2-replay-pilot-train-cv")
    for i in sorted({s["idx"] for r in pilot_runs for s in gates[r]}):  # one window per session index: no pilot ran between them
        a = [(r, s) for r in pilot_runs for s in gates[r] if s["idx"] == i]
        who = "both runs" if len(a) == len(pilot_runs) else ", ".join(r.replace("m2-replay-pilot-", "") for r, _ in a) + " only"
        win_list.append(("replay pilot session %d (%s)" % (i + 1, who), min(s["start"] for _, s in a), max(s["end"] for _, s in a)))
    r6s = [r for k in range(3) for r in r6[k]]
    win_list.append(("R6 real-ref-20261029", min(r["start"] for r in r6s), max(r["end"] for r in r6s)))
    for w in allwin:
        if w["group"] in ("loops", "diag"):
            win_list.append((w["label"], w["start"], w["end"]))
    smoke = [w for w in allwin if w["group"] == "llm-smoke"]
    if smoke:
        win_list.append(("paid smoke/speed checks (%d runs)" % len(smoke), min(w["start"] for w in smoke), max(w["end"] for w in smoke)))
    summary_rows = []
    for label, ws, we in sorted(win_list, key=lambda x: x[1]):
        (k1, s1, u1, p1), started, docker, (m1, q1) = alive_at(ws, we, "S1")
        (k2, s2, u2, p2), _, _, (m2, q2) = alive_at(ws, we, "S2")
        print("  %-44s %s -> %s | Monitors started %3d | S1 max %3d (stray %3d)%s at %s%s | S2 max %3d (stray %3d)%s at %s%s%s" % (
            label[:44], fmt(ws), fmt(we), started, k1, s1, (" +u%d" % u1) if u1 else "", fmt(p1),
            (", most stray %d at %s" % (m1, fmt(q1))) if m1 > s1 else "", k2, s2, (" +u%d" % u2) if u2 else "", fmt(p2),
            (", most stray %d at %s" % (m2, fmt(q2))) if m2 > s2 else "", ("  [%d of them also ran docker ps]" % docker) if docker else ""))
        summary_rows.append(dict(window=label, start=fmt(ws), end=fmt(we), monitors_started=started, s1_max=k1, s1_stray=s1, s1_unknown=u1,
                                 s1_at=fmt(p1), s1_most_stray=m1, s1_most_stray_at=fmt(q1), s2_max=k2, s2_stray=s2, s2_unknown=u2,
                                 s2_at=fmt(p2), s2_most_stray=m2, s2_most_stray_at=fmt(q2), docker_ps_loops=docker))

    recon_row = None
    if t_list:
        recon = [j for j in jobs if j["tool"] == "Monitor" and j["t"] <= t_list and j["kindc"] in LOOP_KINDS
                 and ((j["carry"] and j["carry"][1] > t_list) or (not j["carry"] and (j.get("tool_end") or j["t"]) > t_list))]
        matched = sum(1 for j in recon if any(abs((r["start"] - j["t"]).total_seconds()) < MATCH_S for r in roots_1031))
        unl = [r for r in roots_1031 if not any(abs((r["start"] - j["t"]).total_seconds()) < MATCH_S for j in recon)]
        n_stray = sum(1 for j in recon if j["carry"] and j["carry"][0] <= t_list)
        print("\n  Reconstruction check, process list taken %s:" % fmt(t_list))
        print("    reconstructed watcher loops alive then: %d (%d stray + %d active)" % (len(recon), n_stray, len(recon) - n_stray))
        print("    listed: %d top-level watcher-script bash loops (started %s .. %s) + %d bash subshells of those loops = %d watcher-script bash processes"
              % (len(roots_1031), fmt(min(r["start"] for r in roots_1031)), fmt(max(r["start"] for r in roots_1031)), len(kids_1031), len(roots_1031) + len(kids_1031)))
        print("    bash.exe in the list: %d (%d of the others are Claude Code's own tool shells)" % (bash_1031, shells_1031))
        print("    reconstructed loops matched to a listed loop by start time (+-%d min): %d of %d; listed loops unmatched: %d" % (MATCH_S // 60, matched, len(recon), len(unl)))
        recon_row = dict(at=fmt(t_list), reconstructed=len(recon), stray=n_stray, listed_roots=len(roots_1031), listed_subshells=len(kids_1031), matched=matched,
                         listed_unmatched=len(unl), roots_first=fmt(min(r["start"] for r in roots_1031)), roots_last=fmt(max(r["start"] for r in roots_1031)),
                         listed_bash=bash_1031, listed_tool_shells=shells_1031)

    # ---------------------------------------------------------------- (2) individual carry-overs
    print("\n(2) INDIVIDUAL CARRY-OVERS THAT OVERLAPPED A TIMED WINDOW (expired replay/R6 watchers are only counted in (1))")
    carry_rows, agg, quiet, carry_js = [], defaultdict(int), [], []
    for j in rows:
        te, end = j["carry"]
        latest = max(end, j["child"][1]) if j["child"] else end
        # the programs' S2 end (a hand-killed child included, as in the S1 bound); s2_end stays the loop's own, for (1)
        j["s2_latest"] = min(latest, j["s2_cap"]) if j["s2_cap"] else latest
        ov =[w for w in allwin if w["end"] and w["start"] <= latest and w["end"] > te]
        if not ov:
            continue
        if j["tool"] == "Monitor" and j["kindc"] in ("replay-watch", "r6-watch") and not j["stopped"]:
            agg[j["kindc"] + " " + j["how"]] += 1
            continue
        if j["tool"] == "Monitor":
            shape = "A+B" if j["stopped"] else "A"
        else:
            shape = "B" if j["how"].startswith("stopped") else "C"
        if j["kindc"] == "one-shot" and not j["wrote_after"]:
            quiet.append((shape, j, ov))
            continue
        wl = sorted(set(wlabel(w) for w in ov))
        o = j["out"]
        ev = ("output file %d B, last write %s, end marker %s" % (o["size"], fmt(o["mtime"]), o["marker"] or "none (overwritten by later output)")) if o else "no output file"
        dur = ("%.2f h" % hrs(te, latest)) if latest < INF else "open-ended"
        print("  [%s] %s task %s (%s, %s) started %s; %s at %s" % (shape, j["tool"], j["task"], j["session"][:8], j["agent"], fmt(j["t"]), j["how"], fmt(te)))
        print("        cmd : %s" % re.sub(r"\s+", " ", j["command"])[:240])
        print("        what: %s | kind %s: %s%s" % (j["desc"][:90], j["kindc"], j["natnote"], ("; " + "; ".join(sorted(j["flags"]))) if j["flags"] else ""))
        print("        programs could run to %s (%s after the tool end; why: %s)%s; S2 end %s" % (
            fmt(latest), dur, j["why"], ("; " + child_note(j["child"])) if j["child"] else "", fmt(j["s2_latest"])))
        print("        %s%s" % (ev, ("; still writing %.1f min after the stop" % ((o["mtime"] - te).total_seconds() / 60)) if j["wrote_after"] else ""))
        print("        beside: %s" % ", ".join(wl))
        carry_rows.append(dict(shape=shape, tool=j["tool"], task=j["task"], start=fmt(j["t"]), tool_end=fmt(te), how=j["how"], kind=j["kindc"],
                               latest_end=fmt(latest), hours=dur, s2_end=fmt(j["s2_latest"]), why=j["why"], cmd=re.sub(r"\s+", " ", j["command"])[:200],
                               desc=j["desc"], flags=sorted(j["flags"]), evidence=ev, beside=wl))
        carry_js.append(dict(shape=shape, j=j, latest=latest, dur=dur, beside=wl))
    print("\n  expired replay/R6 watcher Monitors whose loops overlapped a timed window (counted in (1)):", dict(agg))
    print("\n  stopped one-shot commands whose stop fell inside a timed window, with no evidence they outlived the stop (%d):" % len(quiet))
    for shape, j, ov in quiet:
        o = j["out"]
        print("    [%s] %s %s stopped %s | %s | %s | beside %s" % (
            shape, j["task"], j["agent"], fmt(j["carry"][0]), j["desc"][:70],
            ("output %d B, last write %s, marker %s" % (o["size"], fmt(o["mtime"]), o["marker"])) if o else "no output file",
            ", ".join(sorted(set(wlabel(w) for w in ov)))))
        print("        cmd : %s" % re.sub(r"\s+", " ", j["command"])[:200])

    print("\n(3) BACKGROUND JOBS WITH NO END RECORD OR LOST AT A CLAUDE CODE RESTART, all dates (first transcript record %s; shape C candidates)" % fmt(scan["first_t"]))
    c_rows = []
    for j in jobs:
        if j["tool"] == "Monitor":
            continue
        if j["how"].startswith(("no end record", "lost at", "killed by the tool")):
            c_rows.append(j)
            print("  %s %s (%s) %s | %s | %s | carry to %s" % (fmt(j["t"]), j["task"], j["session"][:8], j["how"], j["desc"][:70],
                                                             ("output %d B last write %s marker %s" % (j["out"]["size"], fmt(j["out"]["mtime"]), j["out"]["marker"])) if j["out"] else "no output file",
                                                             fmt(j["carry"][1]) if j["carry"] else "?"))

    print("\n(4) EVIDENCE ON SHAPE B: every background job stopped by TaskStop (all dates), and whether its output file was written after the stop")
    tally = defaultdict(int)
    for j in jobs:
        if j["tool"] == "Monitor" or not j["how"].startswith("stopped"):
            continue
        o = j["out"]
        state = "no output file" if not o else ("written %.1f min after the stop" % ((o["mtime"] - j["tool_end"]).total_seconds() / 60)
                                                 if j["wrote_after"] else "not written after the stop (marker %s)" % o["marker"])
        tally[(("auto-backgrounded" if j["autobg"] else "run_in_background"), state.split(" (")[0].split(" 0")[0].split(" 1")[0].split(" 2")[0].split(" 3")[0].split(" 4")[0].split(" 5")[0].split(" 6")[0].split(" 7")[0].split(" 8")[0].split(" 9")[0])] += 1
        print("  %s %s %-17s %s | %s" % (fmt(j["t"]), j["task"], "auto-backgrounded" if j["autobg"] else "run_in_background", state, j["desc"][:60]))
    print("  tally:", dict(tally))

    # jobs started by sub-agents: does any have an end record later than its agent's last record? (if none does, the
    # records cannot tell whether an agent's end killed the jobs it left running)
    sub_jobs = [j for j in jobs if j["agent"] != "main"]
    sub_after = [j for j in sub_jobs if scan["last_ts"].get(j["file"]) and any(
        x and x > scan["last_ts"][j["file"]] for x in (j["self_end"], j["expired"], j["stopped"], j["orphan"]))]
    print("\n(5) jobs started by sub-agents: %d; with an end record later than their agent's last record: %d" % (len(sub_jobs), len(sub_after)))

    def write_raw(raw_dir):
        with open(raw_dir / "n100_jobs.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["start_utc", "tool", "task", "session", "agent", "kind", "how_tool_saw_it_end", "tool_end_utc",
                         "natural_end_utc", "s1_end_utc", "s2_end_utc", "why", "flags", "description", "command"])
            for j in jobs:
                if j["t"] < WINDOWS_FROM - timedelta(days=7):
                    continue
                wr.writerow([fmt(j["t"]), j["tool"], j["task"], j["session"][:8], j["agent"], j["kindc"], j["how"], fmt(j.get("tool_end")),
                             fmt(j["natural"]) if j["natural"] else "", fmt(j["carry"][1]) if j["carry"] else "", fmt(j.get("s2_end")) if j["carry"] else "",
                             j.get("why", ""), "; ".join(sorted(j["flags"])), j["desc"], re.sub(r"\s+", " ", j["command"])[:300]])
        with open(raw_dir / "n100_carryovers.json", "w", encoding="utf-8") as fh:
            json.dump(dict(windows=summary_rows, reconstruction=recon_row, carryovers=carry_rows,
                           quiet_stops=[dict(task=j["task"], stopped=fmt(j["carry"][0]), desc=j["desc"]) for _, j, _ in quiet]),
                      fh, indent=1, default=str)

    return dict(scan=scan, jobs=jobs, hows=hows, feats=ctx["feats"], allwin=allwin, summary_rows=summary_rows, recon_row=recon_row,
                sweep_t=sweep_t, sweep_counts=sweep_counts, kill_1101_t=kill_1101_t, sleep_child=sleep_child, absent_after=absent_after,
                carry_js=carry_js, agg=dict(agg), quiet=quiet, c_rows=c_rows, tally=dict(tally), n_found=scan["n_found"],
                n_sub_jobs=len(sub_jobs), n_sub_after=len(sub_after),
                write_raw=write_raw)


# --------------------------------------------------------------------------------------------
# 7. The committed summary (every number below comes from the variables computed above)
# --------------------------------------------------------------------------------------------
def build_summary(S):
    scan, jobs, rows, rr = S["scan"], S["jobs"], S["summary_rows"], S["recon_row"]
    n_mon = sum(j["tool"] == "Monitor" for j in jobs)
    n_bg = len(jobs) - n_mon
    n_auto = sum(1 for j in jobs if j["autobg"])
    o = []
    w = o.append

    def peak(r, sc):
        u = r[sc + "_unknown"]
        ms = r[sc + "_most_stray"]
        return "%d (stray %d%s)%s" % (r[sc + "_max"], r[sc + "_stray"], ("; most stray %d" % ms) if ms > r[sc + "_stray"] else "",
                                      (" +u%d" % u) if u else "")

    w("# Tooling carry-overs beside timed N100 runs, %s to the cut-off" % scan["first_t"].date())
    w("")
    w("*Exploratory, not pre-registered. Written by `analysis/n100_carryovers.py` with the cut-off %s UTC; `meta.json` "
      "beside this file has the commit, the script's SHA256 and a hash of the transcripts read. Times are UTC, written "
      "mm-dd hh:mm:ss, in %d. The full report, with task ids and command text, is machine-local (gitignored).*"
      % (UNTIL.strftime("%Y-%m-%d %H:%M:%S"), UNTIL.year))
    w("")
    w("## In plain language")
    w("")
    rep = [r for r in rows if r["window"].startswith("replay session ")]
    by_peak = defaultdict(list)
    for r in rep:
        by_peak[r["s1_max"]].append(int(r["window"].split()[2]))
    parts = ["%d (session%s %s)" % (k, "s" if len(v) > 1 else "", ranges(v)) for k, v in sorted(by_peak.items(), key=lambda x: min(x[1]))]
    parts = ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else "".join(parts)
    other = []
    for key, name in (("R6 ", "R6"), ("c5cal-", "the C5 calibration"), ("replay pilot", "the replay pilot")):
        ks = [r["s1_max"] for r in rows if r["window"].startswith(key)]  # the most over the run's windows
        if ks:
            other.append("%d beside %s" % (max(ks), name))
    w("Claude Code's own tooling on the N100 (Monitor watcher loops, background shell jobs, and jobs stopped with "
      "TaskStop) could leave processes running after Claude Code had stopped tracking them. This file reconstructs, "
      "from Claude Code's transcripts, which of those processes could have been running beside timed runs, and for how "
      "long. The big one is shape A: when a Monitor expired, its watcher loop went on until its own exit condition, so "
      "every re-armed Monitor added a loop. Under S1, the most watcher loops alive at once in the counted replay "
      "sessions were %s; there were %s." % (parts, ", ".join(other[:-1]) + " and " + other[-1] if len(other) > 1 else "".join(other)))
    w("")
    w("The shapes: **A**, a watcher loop still running after its Monitor expired or was stopped; **B**, a background "
      "job whose programs ran on after TaskStop; **C**, a background job lost at a Claude Code restart or with no end "
      "record; **A+B**, a Monitor stopped with TaskStop whose loop ran on.")
    w("")
    w("## What was scanned")
    w("")
    w("- %d transcript files under `~/.claude/projects` (main sessions and sub-agents, all projects), each read up to "
      "its first record stamped after the cut-off. Transcripts begun after the cut-off, and workflow journal files "
      "(which have no timestamps), are not counted." % scan["n_files"])
    w("- From them, tooling records only: %d Monitor calls that got a task id and %d background Bash/PowerShell jobs "
      "(%d of them moved to the background after a foreground time-out), the TaskStop calls on them, task notifications "
      "(kind and time, never the text), Claude Code restart notices, the Claude Code version each record carries, and "
      "the process listings and kill calls Claude ran." % (n_mon, n_bg, n_auto))
    w("- Task output files in Claude Code's temp folder: size, last write and end marker only. %d were written after "
      "the cut-off and were ignored." % len(CUT["outputs_ignored"]))
    w("- Scratchpad test-suite logs that a wait loop polled, opened only to test the loop's own exit pattern; such a "
      "file is never opened when it is an outcome file or lies under a results folder.")
    w("- %d timed-run windows on the N100 from the run files, those that ended on or after %s (session start and "
      "finish only; earlier windows, and the 285H's runs, are left out). The transcripts are read from their first "
      "record, %s. No outcome file was opened: no results, decisions, events, output logs, unit outcomes, scores or "
      "labels." % (len(S["allwin"]), WINDOWS_FROM.date(), fmt(scan["first_t"])))
    w("")
    w("## How the tracked jobs ended (Claude Code's view, all dates)")
    w("")
    w("| Job | How Claude Code saw it end | Count |")
    w("|---|---|---:|")
    for k, v in sorted(S["hows"].items()):
        tool, how = k.split(": ", 1)
        w("| %s | %s | %d |" % (tool, cell(how), v))
    w("")
    w("Watcher script changes read from the transcripts: the watcher scripts got the robust PID test at %s, and "
      "`monitor-cmd.sh` its own exit at %s. Claude Code restarts from their notices (each dated to the second of its "
      "first notice record; Claude Code queues a notice and then delivers it, so a restart is shown once even when two "
      "notice records follow it): %s. Claude Code version "
      "changes, also taken as restarts (each dated at a session's first record with the new version): %s. Machine "
      "restarts used: %s."
      % (fmt(S["feats"]["robust"]), fmt(S["feats"]["self_exit"]),
         ", ".join(fmt(t) for t in sorted({t for v in scan["restarts_cc"].values() for t in v})),
         ", ".join(fmt(t) for t in sorted({c["t"] for v in scan["ver_changes"].values() for c in v})),
         "; ".join("%s (%s)" % (fmt(r), cell(d)) for r, d in RESTARTS)))
    w("")
    w("## Watcher loops alive at once in each timed window (shape A)")
    w("")
    w("- **S1**: a loop ends only at its own exit condition, the 2026-10-31 sweep, a machine restart, or a process "
      "list that shows it gone (%s)." % "; ".join(cell(d) for _, _, d in S["absent_after"]))
    w("- **S2**: a Claude Code restart in the loop's session (a restart notice, or a change of Claude Code version "
      "between the session's records) also ends it.")
    w("- *Most at once* counts the Monitors' watcher loops alive together, at the moment their number peaks. *Stray* "
      "counts those of them still running then after their Monitor had expired or been stopped; the rest are Monitors "
      "being tracked then. When more loops were stray at some other moment in the window, *most stray* gives that "
      "number. *+u* would mark loops whose end could not be dated (not in the peak).")
    w("- Background jobs' wait loops are not counted here; those that could have run beside a window are listed with "
      "the carry-overs below.")
    w("")
    w("| Timed window | Start | End | Monitors started | S1 most at once | S2 most at once | Loops also running docker ps |")
    w("|---|---|---|---:|---:|---:|---:|")
    for r in rows:
        w("| %s | %s | %s | %d | %s | %s | %d |" % (cell(r["window"]), r["start"], r["end"], r["monitors_started"],
                                                    peak(r, "s1"), peak(r, "s2"), r["docker_ps_loops"]))
    w("")
    if rr:
        sc = S["sweep_counts"]
        tot = rr["listed_roots"] + rr["listed_subshells"]
        w("## The 2026-10-31 process list, and a correction")
        w("")
        others = rr["listed_bash"] - tot
        rest = ("; the list's other %d bash.exe processes were Claude Code's own tool shells" % others
                if others == rr["listed_tool_shells"] else
                "; the list holds %d bash.exe processes in all, %d of them Claude Code's own tool shells" % (rr["listed_bash"], rr["listed_tool_shells"]))
        w("A process list Claude took at %s is the one direct check. The reconstruction has %d watcher loops alive then "
          "(%d stray and %d still tracked). The list shows %d top-level watcher-script bash loops (started %s to %s) and "
          "%d bash subshells of those loops, %d watcher-script bash processes in all%s. Matching start times within %d "
          "minutes, %d of the %d reconstructed loops have a listed loop, and %d listed loops have no reconstructed one."
          % (rr["at"], rr["reconstructed"], rr["stray"], rr["reconstructed"] - rr["stray"], rr["listed_roots"],
             rr["roots_first"], rr["roots_last"], rr["listed_subshells"], tot, rest, MATCH_S // 60, rr["matched"],
             rr["reconstructed"], rr["listed_unmatched"]))
        w("")
        if sc:
            if sc[0] == tot:
                w("**Correction to the 2026-10-31 decisions entry.** Its \"%d\" was not %d loops. It is the kill sweep's "
                  "count (at %s the sweep found %d watcher-script bash processes and %d children, and left %d), and the "
                  "sweep counted bash processes: the process list just before it shows the same %d as %d loops plus %d "
                  "bash subshells of those loops. The watcher loops alive then were %d."
                  % (sc[0], sc[0], fmt(S["sweep_t"]), sc[0], sc[1], sc[2], tot, rr["listed_roots"], rr["listed_subshells"],
                     rr["listed_roots"]))
            else:
                w("**The 2026-10-31 sweep's count** (at %s: found %d watcher-script bash processes, %d children, %d "
                  "left) differs from the list's %d bash processes (%d loops plus %d bash subshells); check by hand."
                  % (fmt(S["sweep_t"]), sc[0], sc[1], sc[2], tot, rr["listed_roots"], rr["listed_subshells"]))
            w("")
    w("## Individual carry-overs beside timed windows")
    w("")
    w("Each row is a job whose programs could have run on after Claude Code stopped tracking it, overlapping a timed "
      "window. *Tracking ended* is the expiry, TaskStop or restart time (for a job with no end record, the last record "
      "of the transcript that started it); *could run to* is the latest end the evidence "
      "allows under S1 (*why* says what sets it), and *at most* is that bound measured from the end of tracking. "
      "Expired replay and R6 watchers are not listed one by one: they are in the peaks above.")
    w("")
    w("| Shape | Tool | What it did | Started | Tracking ended | Could run to | At most | S2 end | Why | Beside |")
    w("|---|---|---|---|---|---|---:|---|---|---|")
    for c in S["carry_js"]:
        j = c["j"]
        what = j["desc"][:90]
        sname = re.search(r"(monitor-(?:cmd|r6)\.sh|watch_pilot\.sh)", j["command"])
        if sname:
            what += " (`%s`)" % sname.group(1)
        notes = "; ".join(sorted(j["flags"]))
        w("| %s | %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s |" % (
            c["shape"], j["tool"], cell(what), fmt(j["t"]), fmt(j["carry"][0]), cell(j["how"].split(";")[0]),
            fmt(c["latest"]), c["dur"], fmt(j["s2_latest"]),
            cell(j["why"] + ("; " + child_note(j["child"]) if j["child"] else "") + ("; " + notes if notes else "")),
            cell(", ".join(c["beside"]))))
    w("")
    w("- Expired watcher Monitors whose loops overlapped a timed window, counted in the peaks above: %s."
      % ", ".join("%s %d" % (cell(k), v) for k, v in sorted(S["agg"].items())))
    w("- Stopped one-shot commands whose stop fell inside a timed window, with no evidence they outlived the stop: %d (%s)."
      % (len(S["quiet"]), "; ".join("%s stopped %s, beside %s" % (cell(j["desc"][:70]), fmt(j["carry"][0]), cell(", ".join(sorted(set(wlabel(x) for x in ov)))))
                                    for _, j, ov in S["quiet"])))
    w("- Background jobs with no end record or lost at a Claude Code restart, all dates from the first transcript record "
      "(%s; shape C candidates): %d (%s)."
      % (fmt(scan["first_t"]), len(S["c_rows"]), "; ".join("%s started %s, %s, could run to %s" % (cell(j["desc"][:70]), fmt(j["t"]), cell(j["how"]), fmt(j["carry"][1]) if j["carry"] else "?")
                                                   for j in S["c_rows"])))
    w("- Shape B evidence, every background job stopped by TaskStop (all dates), by whether its output file was written "
      "after the stop: %s." % "; ".join("%s, %s: %d" % (k[0], "written after the stop" if k[1] == "written" else k[1], v)
                                        for k, v in sorted(S["tally"].items())))
    w("")
    w("## Caveats")
    w("")
    w("- These are reconstructions, not observations. A loop's end is emulated from its exit condition (for a watcher, "
      "the watched launchers' session ends in the run files and the loop's check period), capped by the sweep, machine "
      "restarts and process lists that show it gone. The process list above is the one direct check, at one moment.")
    w("- Whether a Claude Code restart killed the loops is not known, so S1 and S2 are both shown.")
    w("- Before %s the watchers' PID test was loose: a recycled process id could have kept a loop alive past its "
      "emulated end, so S1 can understate how long those loops ran." % fmt(S["feats"]["robust"]))
    w("- A stopped one-shot command is counted only when its output file was written after the stop; when it was not, "
      "its programs may still have run on, for an unknown time. A Monitor or background loop with no end record is "
      "followed from the last record of the transcript that started it (its agent's end; for a Monitor, its own time "
      "limit if that came first).")
    agent_end = [c["j"] for c in S["carry_js"] if c["j"]["agent"] != "main" and c["j"]["how"].startswith("no end record")]
    if agent_end:
        grp = defaultdict(int)
        for j in agent_end:
            grp[(j["t"].strftime("%m-%d"), "Monitor" if j["tool"] == "Monitor" else "background job")] += 1
        parts = ["%s %s%s of %s" % ("the" if v == 1 else "the %d" % v, k[1], "" if v == 1 else "s", k[0])
                 for k, v in sorted(grp.items(), key=lambda x: (-x[1], x[0]))]
        w("- Both scripts assume that a job a sub-agent left running when it ended (a background job or a Monitor with "
          "no end record) kept running after that. %s If an agent's end killed the jobs it left running, %d rows of "
          "the table above drop out: %s."
          % (("The records cannot settle it: none of the %d jobs that sub-agents started has an end record later than "
              "its agent's last record." % S["n_sub_jobs"]) if S["n_sub_after"] == 0 else
             ("Of the %d jobs that sub-agents started, %d have an end record later than their agent's last record."
              % (S["n_sub_jobs"], S["n_sub_after"])),
             len(agent_end), " and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]))
    w("- A wait loop that polls a file ends when its own exit test passes. When that test is a grep of the file, the "
      "script tests the loop's pattern against the file as it stood at the cut-off (except for an outcome file or a "
      "file under a results folder, which it never opens). When the pattern is there, the loop is taken to exit one check after "
      "another job on the same file ended, or else one check after the file's last write. When it is not there, the "
      "loop never exits by itself and runs to the next end event. That is the case for the 2026-10-08 waits on two "
      "test-suite logs: both writers were killed by their own time-outs, one before it printed its summary line and "
      "the other with its end marker appended mid-line, where the loops' pattern does not match.")
    w("- An independent second reconstruction (`analysis/n100_carryovers_check.py`) gives the same S1 and S2 peaks, "
      "both the total and the most stray, in every window that both scripts cover.")
    w("- Machine restart times come from the decisions entries; the 2026-10-31 shutdown time was not recorded, so the "
      "boot time is used, which can only lengthen a loop's life. Process start times in the listings are local times "
      "converted to UTC.")
    w("- The cut-off: jobs whose end came after it show as having no end record, and output files written after it are "
      "ignored, so the tallies of how jobs ended for the last hours before it are incomplete. Claude Code's temp "
      "clean-up can delete old task output files; a re-run after that loses their evidence.")
    w("")
    w("## What this does not show")
    w("")
    w("- How much CPU or memory the carry-overs took, or whether any timed run's measurements changed because of them.")
    w("- Processes that Claude Code's tools did not start, and timed runs on the 285H.")
    w("")
    return "\n".join(o)


if __name__ == "__main__":
    main()
