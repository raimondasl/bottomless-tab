r"""Leftover Claude Code monitor processes on the 285H, beside timed runs (exploratory; operational fields only), for
the decisions entry of 2026-11-01. The researcher's answer 1(a) on #67 records them on PREREG §11's list of deviations
as a breach of the no-load protocol (PREREG.md §9.3 and §9.5), with their effect unmeasured. No unit, score or outcome
is read here.

On the 285H, a Claude Code Monitor whose command pipes a following ``tail`` (``tail -f`` or ``-F`` ... | ...) leaves
that pipeline running after the Monitor expires or is stopped with TaskStop. It ends only at a restart of Claude or of
the machine, or when it is killed. Probes on 2026-11-01 (03:34-04:25 UTC, Claude Code 2.1.309, nothing paid running)
found that a single command, a bash loop, a loop piped into grep and a stopped background shell loop are cleaned up.
Older Claude Code versions can't be tested now, so only the ``tail`` pipes are counted.

    uv run python analysis/leftover_monitors.py extract --transcript <main session .jsonl>
    uv run python analysis/leftover_monitors.py ram
    uv run python analysis/leftover_monitors.py cpu-memory [--scale 27]
    uv run python analysis/leftover_monitors.py count --transcript <main session .jsonl> --inputs <inputs.json>

A step's refusals print only public values and scrubbed paths; any other error prints only ``<step>: failed (<its
type>)`` and exits 2 (``main``), since its text could carry an inputs time, a count or a raw path.

**extract** copies three process listings recorded in the session's transcript on 2026-11-01 (each a PowerShell call's
output, found by its tool-use id) into the record folder, each with its command and times, the user folder written as
~. They are the listing of 03:31 UTC (which ``tail`` and ``grep`` processes ran, and when each started), the CPU
reading of 03:32 UTC (each one's CPU seconds and age, just before they were killed) and the memory reading of a probe
pipe at 04:24 UTC.

**ram** records the machine's installed memory (Win32_ComputerSystem), at Idle priority.

**cpu-memory** reads only those saved files and prints the CPU and memory figures.

**count** rebuilds the leftovers from the main transcript and every transcript under its ``subagents`` folder (agents'
and workflows'). From 2026-11-01, under the researcher's item 1 (ii) on #67 ("From now on, scripts and agents that
read the 285H's transcripts read tool inputs only, or stop at the sizes #153 recorded, so the count isn't read
again."), each is read only up to the size ``meta.json`` recorded for it at 15:53 UTC that day, and the step stops
unless those bytes have the recorded SHA256; a transcript ``meta.json`` doesn't list is not read. ``extract`` reads the
main transcript the same way. Other Claude Code sessions on the machine are not counted; instead, count lists Claude
Code's records of every session in the config folder that holds the transcript (``sessions_on_machine``) and reports
any other one in ``summary.md`` by kind only, with its names and times in the local report. No set-aside copy, other
session's file or ``history.jsonl`` is opened: other sessions' files and ``history.jsonl`` give only their file times
(``stat()``), and the folders ``history.jsonl`` names are not checked. It stops if the transcript isn't in a
Claude Code config folder that lists its project. Sessions with another config folder, sessions that save no
transcript, transcripts deleted by hand and anything outside Claude Code's config folder are not covered (summary.md
says so). A leftover is a Monitor whose command has a
following ``tail`` in a pipe and that was killed and never ended by itself (no stream-ended, exited or completed
notice). It is killed when it expired or was stopped with TaskStop. An agent's monitor with neither notice is taken as
killed at the earlier of its time limit (at most an hour) and the agent's last record. Each leftover found is counted
from its kill until the next end event (a restart of the machine or of Claude, or a kill of the processes), so the
counts may overstate how long each ran. A Monitor whose notices are missing from the transcript would be missed; the
full report lists, for checking, every Monitor command that mentions ``tail`` but is not a following ``tail`` pipe,
every ``tail`` pipe left out because it ended by itself, and every main-session ``tail`` pipe with neither notice.

The inputs file gives the end events, the windows and the points in time (format below). It stays local until B6,
because it holds Occam session 16's times, and so does the full report written beside it (every leftover, the overall
count, every window and the lists above); both must be in a gitignored folder. Only the end events, windows and points
marked public go to the record folder's ``summary.md``. Before any transcript is read, count stops unless the file has
the form below, naming the list and field but no value or label (``check_inputs``).

    {"ends": [{"utc": "...", "what": "...", "public": true}],
     "windows": [{"label": "...", "start": "...", "end": "...", "public": true, "at_least": [26]}],
     "points": [{"label": "...", "utc": "...", "public": true}]}

For each window, the summary gives the most leftovers at once and, for each n in ``at_least``, the first time the
count reached n within the window. For each point, it gives the count then.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORD = REPO_ROOT / "results" / "contention" / "leftover-monitors-20261101"
HOME = str(Path.home())

LISTINGS = {  # saved file: (tool-use id in the transcript, what it is)
    "ps-list-0331Z.txt": ("toolu_01UkNi31euHjgG1LRNYTfYD9",
                          "the tail and grep processes running at 03:31 UTC on 2026-11-01, with their start times"),
    "ps-cpu-0332Z.txt": ("toolu_01DBGnMziFTpBuMfwGByQ7J2",
                         "each one's CPU seconds and age at 03:32 UTC, just before they were killed"),
    "ps-mem-0424Z.txt": ("toolu_01GjBxUr6zQ61S3kv2qiRJyC",
                         "the memory of a probe pipe (timeout tail | grep) and of the other probes at 04:24 UTC"),
}
CLAUDE_RESTART = "2026-10-31T23:23:27Z"  # Claude Code back up after its update (23:19-23:23 UTC)
RETENTION_DOCS = "https://code.claude.com/docs/en/claude-directory"  # cleanupPeriodDays: "The default is 30 days"
RETENTION_DEFAULT_DAYS = 30
# a following tail piped onward; not --tail (docker logs), and 2>&1 allowed
FOLLOW_TAIL = re.compile(r"(?<![-\w])tail\b[^|;]*?\s(?:-[A-Za-z0-9+]*[fF]\b|--follow)[^|;]*\|")
MAX_MONITOR_MS = 3600000  # the Monitor tool's longest time limit


# ------------------------------------------------------------------------------------------------------------ helpers
def _home_forms(home: str) -> list[str]:
    """The user folder as it can appear in a path (as in analysis/pilot_contention.py): both slash styles, the Git
    Bash form and Claude Code's project-folder form; longest first."""
    forms = {home, home.replace("\\", "/"), home.replace("/", "\\")}
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", home)
    if m:
        msys = "/" + m.group(1) + "/" + m.group(2).replace("\\", "/")
        forms |= {msys, msys.replace("/", "\\")}
    forms.add(re.sub(r"[^A-Za-z0-9]", "-", home))
    return sorted((f for f in forms if len(re.sub(r"[^A-Za-z0-9]", "", f)) >= 3), key=lambda f: (-len(f), f))


def scrub(s: str) -> str:
    """The user folder as ~, except where the name goes on with a letter or digit (C:\\Users\\USERx is not
    USER's; C:\\Users\\USER-old is scrubbed too, which hides rather than leaks)."""
    for h in _home_forms(HOME):
        s = re.sub(re.escape(h) + r"(?![A-Za-z0-9])", "~", s, flags=re.I)
    return s


def ts(s: str) -> datetime:
    """An ISO timestamp as aware UTC (naive ones read as UTC)."""
    t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def hm(t: datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S UTC")


def git_info() -> dict:
    """The commit and whether any tracked file outside the record folder differs from it (the record's own files
    are rewritten by each step, so they don't count)."""
    def git(*x: str) -> str:
        try:
            return subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", ".",
                                  f":!{RECORD.relative_to(REPO_ROOT).as_posix()}"))}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def update_meta(step: str, info: dict) -> None:
    RECORD.mkdir(parents=True, exist_ok=True)
    p = RECORD / "meta.json"
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {
        "experiment": "contention", "run_id": RECORD.name,
        "script": "analysis/leftover_monitors.py", "exploratory": True}
    meta[step] = {**git_info(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **info}
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")


def write(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text if text.endswith("\n") else text + "\n")


def read_key(path) -> str:
    """A transcript's key in ``recorded_reads``: its scrubbed path with forward slashes, in lower case (Windows paths
    ignore case), so every spelling of one file has one key."""
    return scrub(str(path)).replace("\\", "/").lower()


def recorded_reads() -> tuple[dict[str, dict], str]:
    """The transcripts ``count`` recorded in meta.json, by ``read_key`` (each with its scrubbed path, bytes, SHA256
    and lines), and when. From 2026-11-01, under item 1 (ii) on #67 ("scripts and agents that read the 285H's
    transcripts read tool inputs only, or stop at the sizes #153 recorded"), this script reads a transcript only up to
    the size listed there, so every later run reads the same bytes; a transcript not listed there is not read, and no
    set-aside copy, other session's file or ``history.jsonl`` is opened (``sessions_on_machine``)."""
    p = RECORD / "meta.json"
    c = (json.loads(p.read_text(encoding="utf-8")).get("count") or {}) if p.exists() else {}
    if not c.get("transcripts"):
        raise SystemExit("meta.json records no transcript sizes to read up to")
    return ({r["path"].replace("\\", "/").lower(): r for r in c["transcripts"]},
            c.get("transcripts_upto_utc") or c["utc"])


def capped(path: str, reads: dict):
    """(raw line, parsed dict) for each line that parses in the recorded prefix of ``path``, or None if it isn't
    listed. The file is opened unbuffered and read in a loop until the recorded size or its end, so the process asks
    the system for no byte past the cap (a buffered read would fill its last block, up to 8 KiB further; the system's
    own file cache may still read ahead, below this process). The prefix is split at LF only (a JSON string holds no
    raw line end, and a CRLF's CR is whitespace to the parser); a lone CR, at which a text-mode read would also split,
    changes the number of lines that parse, so the check below stops on it. Stops if the prefix isn't the recorded one
    (size, SHA256 or number of lines that parse)."""
    r = reads.get(read_key(path))
    if r is None:
        return None
    buf = bytearray()
    with open(path, "rb", buffering=0) as f:
        while len(buf) < r["bytes"]:
            b = f.read(r["bytes"] - len(buf))
            if not b:
                break
            buf += b
    buf = bytes(buf)
    if len(buf) != r["bytes"] or hashlib.sha256(buf).hexdigest() != r["sha256"]:
        raise SystemExit(f"{scrub(path)}: its first {r['bytes']} bytes differ from the recorded ones")
    rows = []
    for b in buf.split(b"\n"):
        line = b.decode("utf-8", errors="replace")
        try:
            rows.append((line, json.loads(line)))
        except json.JSONDecodeError:
            continue
    if len(rows) != r["lines"]:
        raise SystemExit(f"{scrub(path)}: {len(rows)} lines parse in the recorded prefix, not {r['lines']}")
    return iter(rows)


def _text(content) -> str:
    if isinstance(content, list):
        return "\n".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content if isinstance(content, str) else json.dumps(content)


# ------------------------------------------------------------------------------------------------------------ extract
def extract(transcript: str) -> None:
    want = {tid: name for name, (tid, _) in LISTINGS.items()}
    calls, got = {}, {}
    reads = recorded_reads()[0]
    rows = capped(transcript, reads)
    if rows is None:
        raise SystemExit("the transcript is not one that count recorded")
    for _, d in rows:
        m = d.get("message")
        if not isinstance(m, dict) or not isinstance(m.get("content"), list):
            continue
        for c in m["content"]:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use" and c.get("id") in want:
                calls[c["id"]] = (d.get("timestamp"), c.get("name"), (c.get("input") or {}).get("command") or "")
            if c.get("type") == "tool_result" and c.get("tool_use_id") in want:
                got[c["tool_use_id"]] = (d.get("timestamp"), _text(c.get("content")))
    if set(calls) != set(want) or set(got) != set(want):
        raise SystemExit(f"listings not found in the transcript: {sorted(set(want) - (set(calls) & set(got)))}")
    RECORD.mkdir(parents=True, exist_ok=True)
    saved = {}
    for tid, name in want.items():
        sent, tool, cmd = calls[tid]
        done, out = got[tid]
        write(RECORD / name, "\n".join([
            f"# Saved by analysis/leftover_monitors.py extract from Claude Code's session transcript "
            f"{Path(transcript).name}.",
            f"# What: {LISTINGS[name][1]}.",
            f"# Tool call: {tool} {tid}, sent {sent}, result recorded {done}.",
            "# Command:", "# " + scrub(cmd),
            "# Output, as recorded (the user folder written as ~, line ends as LF):",
            scrub(out).replace("\r\n", "\n").rstrip("\n")]))
        saved[name] = {"tool_use_id": tid, "sent_utc": sent, "result_utc": done}
    r = reads[read_key(transcript)]
    update_meta("extract", {"transcript": scrub(transcript), "read_up_to_bytes": r["bytes"],
                            "transcript_sha256": r["sha256"], "listings": saved})
    print(f"saved {len(saved)} listings to {RECORD.relative_to(REPO_ROOT)}")


# ------------------------------------------------------------------------------------------------------------ ram
def ram() -> None:
    cmd = ("[System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'Idle'; "
           "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                         timeout=60).stdout.strip()
    b = int(out)
    write(RECORD / "ram.txt", "\n".join([
        "# Saved by analysis/leftover_monitors.py ram.", f"# Command: powershell -NoProfile -Command \"{cmd}\"",
        f"# Read at {datetime.now(timezone.utc).isoformat(timespec='seconds')}.", f"TotalPhysicalMemory {b}"]))
    update_meta("ram", {"total_physical_memory_bytes": b})
    print(f"installed memory: {b} bytes ({b / 2 ** 30:.1f} GiB)")


# ----------------------------------------------------------------------------------------------------------- cpu-memory
def _body(name: str) -> list[str]:
    return [ln for ln in (RECORD / name).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]


def cpu_memory(scale: int | None) -> None:
    lines = []

    def say(s: str = "") -> None:
        lines.append(s)
        print(s)

    # 03:31: which processes, started when
    rows = [re.match(r"^\s*(\d+)\s+(\d+)\s+(\w+\.exe)\s+(\d\d-\d\d \d\d:\d\d:\d\d)\s+(.*)$", ln) for ln in _body(
        "ps-list-0331Z.txt")]
    rows = [r for r in rows if r]
    started = [datetime.strptime("2026-" + r.group(4), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
               for r in rows]
    names = [r.group(3) for r in rows]
    # each monitor's pipe is a tail and a grep -E; a grep with another command is a second grep in some pipe
    extra = {r.group(1) for r in rows if r.group(3) == "grep.exe" and " -E " not in r.group(5)}
    say(f"03:31 listing: {names.count('tail.exe')} tail and {names.count('grep.exe')} grep processes, started "
        f"{hm(min(started))} to {hm(max(started))}; all after Claude's restart ({CLAUDE_RESTART}): "
        f"{all(t > ts(CLAUDE_RESTART) for t in started)}; second greps in a pipe: {sorted(extra)}")

    # 03:32: CPU seconds and age of each
    cpu = [re.match(r"^\s*(\d+)\s+(\w+\.exe)\s+age\s+([\d.]+)\s+h\s+cpu\s+([\d.]+)\s+s", ln)
           for ln in _body("ps-cpu-0332Z.txt")]
    cpu = [(m.group(1), m.group(2), float(m.group(3)), float(m.group(4))) for m in cpu if m]
    tot_line = next(ln for ln in _body("ps-cpu-0332Z.txt") if ln.startswith("total cpu seconds"))
    total = sum(c[3] for c in cpu)
    tails = [c for c in cpu if c[1] == "tail.exe"]
    greps = sorted((c for c in cpu if c[1] == "grep.exe"), key=lambda c: c[2])
    mon_h = sum(c[2] for c in tails)  # one monitor per tail; ages are rounded to 0.01 h
    per = total / mon_h
    pair = total - sum(c[3] for c in greps if c[0] in extra)
    say(f"03:32 CPU: {len(tails)} tail and {len(greps)} grep processes, {total:.3f} CPU-seconds in all "
        f"(the listing's own total: '{tot_line}'), over {mon_h:.2f} monitor-hours (the tails' ages): "
        f"{per:.2f} CPU-seconds per monitor-hour, {100 * per / 3600:.2f}% of one core per monitor")
    say(f"  without the second greps: {pair:.3f} CPU-seconds, {pair / mon_h:.2f} per pair-hour (a tail and its "
        f"grep -E), {100 * pair / mon_h / 3600:.2f}% of one core per pair")
    main_greps = [g for g in greps if g[0] not in extra]
    for g in (main_greps[0], main_greps[-1]):
        say(f"  grep {g[0]}: age {g[2]:.2f} h, {g[3]:.3f} CPU-seconds, {g[3] / g[2]:.1f} CPU-seconds per hour")

    # 04:24: the probe pipe's memory
    mem = {}
    for ln in _body("ps-mem-0424Z.txt"):
        m = re.match(r"^\s*(\d+)\s+(tail|grep|timeout)\.exe\s+([\d.]+)\s+([\d.]+)\s*$", ln)
        if m:
            mem[m.group(2)] = (float(m.group(3)), float(m.group(4)))
    ws = mem["tail"][0] + mem["grep"][0]
    priv = mem["tail"][1] + mem["grep"][1]
    say(f"04:24 probe pair (tail + grep, without its timeout): working set {ws:.1f} MiB, private {priv:.1f} MiB "
        f"(timeout: {mem['timeout'][0]:.1f} MiB working set)")

    b = int(next(ln for ln in _body("ram.txt") if ln.startswith("TotalPhysicalMemory")).split()[1])
    say(f"installed memory: {b / 2 ** 30:.1f} GiB")
    if scale:
        gib = scale * ws / 1024
        say(f"{scale} pairs at the probe pair's working set: {gib:.2f} GiB, {100 * gib / (b / 2 ** 30):.2f}% of "
            f"installed memory")
    write(RECORD / "cpu-memory.txt", "\n".join(["# analysis/leftover_monitors.py cpu-memory"
                                                + (f" --scale {scale}" if scale else ""), *lines]))
    update_meta("cpu_memory", {"scale": scale, "inputs": {n: sha256(RECORD / n) for n in (*LISTINGS, "ram.txt")}})


# ------------------------------------------------------------------------------------------------------------ count
def leftovers(main: str, reads: dict) -> tuple[list[dict], list[dict], list[str], int]:
    """Every leftover (start, kill, source, command), every transcript read (for meta.json), the lists for checking
    (Monitor commands that mention tail but are not a following tail pipe, tail pipes left out because they ended by
    themselves, main-session tail pipes with neither notice), and how many transcripts were not read because meta.json
    doesn't list them. Each transcript is read only up to its recorded size (``capped``)."""
    sub = os.path.join(os.path.splitext(main)[0], "subagents")
    files = [main] + sorted(glob.glob(os.path.join(sub, "**", "*.jsonl"), recursive=True))
    missing = set(reads) - {read_key(f) for f in files}
    if missing:
        raise SystemExit(f"{len(missing)} transcript(s) recorded in meta.json are missing")
    uses, task_of, kills, ended, last, read, unread = {}, {}, {}, set(), {}, [], 0
    for f in files:
        rows = capped(f, reads)
        if rows is None:
            unread += 1
            continue
        n = 0
        for line, d in rows:
            n += 1
            t = d.get("timestamp")
            if t:
                last[f] = max(last.get(f, ts(t)), ts(t))
            m = d.get("message")
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    if c.get("type") == "tool_use" and c.get("name") == "Monitor" and t:
                        inp = c.get("input") or {}
                        uses.setdefault(c["id"], (ts(t), inp.get("command") or "", f, inp.get("timeout_ms") or 300000))
                    if c.get("type") == "tool_use" and c.get("name") == "TaskStop" and t:
                        tid = (c.get("input") or {}).get("task_id") or (c.get("input") or {}).get("shell_id")
                        if tid:
                            kills.setdefault(tid, ts(t))
                    if c.get("type") == "tool_result":
                        mm = re.search(r"Monitor started \(task (\w+)", json.dumps(c.get("content")))
                        if mm:
                            task_of.setdefault(c.get("tool_use_id"), mm.group(1))
            if not t:
                continue
            # task notifications, in any record type, one block at a time (a "stopped" notice is not a kill)
            for block in re.findall(r"<task-notification>(.*?)</task-notification>", line):
                for tid in re.findall(r"<task-id>(\w+)</task-id>", block):
                    if "Monitor expired" in block:
                        kills.setdefault(tid, ts(t))
                    if "stream ended" in block or "exited with code" in block or "<status>completed</status>" in block:
                        ended.add(tid)
        r = reads[read_key(f)]
        read.append({"path": r["path"], "source": "main" if f == main else "subagents folder",
                     "bytes": r["bytes"], "sha256": r["sha256"], "lines": n})
    out, check = [], []
    for uid, (start, cmd, src, timeout_ms) in sorted(uses.items(), key=lambda kv: kv[1][0]):
        tid = task_of.get(uid)
        who = "main" if src == main else "agent"
        flat = re.sub(r"\s+", " ", scrub(cmd))
        short = f"{start:%Y-%m-%d %H:%M:%S} | {who} | {flat[:100]}"
        if not FOLLOW_TAIL.search(cmd):
            if re.search(r"\btail\b", cmd):
                check.append("not a following tail pipe: " + short)
            continue
        if not tid:
            check.append("tail pipe with no task id: " + short)
            continue
        if tid in ended:
            check.append("tail pipe that ended by itself: " + short)
            continue
        if tid in kills:
            k = kills[tid]
        elif src != main:  # an agent's monitor with no notice: killed at its time limit or the agent's end
            k = min(start + timedelta(milliseconds=min(timeout_ms, MAX_MONITOR_MS)), last[src])
        else:
            check.append("main-session tail pipe with neither notice: " + short)
            continue
        out.append({"start": start, "kill": k, "source": who, "command": flat[:60]})
    return out, read, check, unread


def _when(x) -> datetime | None:
    """A record's time: an ISO string, or epoch milliseconds (as ``history.jsonl`` writes it); None otherwise."""
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        try:
            return datetime.fromtimestamp(x / 1000, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(x, str) and x:
        try:
            return ts(x)
        except ValueError:
            return None
    return None


def _same(a, b) -> bool:
    """Whether two paths name the same folder (Windows: case and slash style don't matter)."""
    return os.path.normcase(os.path.normpath(str(a))) == os.path.normcase(os.path.normpath(str(b)))


def _days(v, least: int = 1) -> bool:
    """A valid retention: a whole number of days, ``least`` or more (JSON 7.0 is 7 to Claude Code)."""
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and v >= least
            and float(v).is_integer())


RETENTION_KEYS = ("cleanupPeriodDays", "desktopSessionCleanupPeriodDays")
RETENTION_LEAST = {"cleanupPeriodDays": 1, "desktopSessionCleanupPeriodDays": 0}  # settings-reference: 0 = no limit


def _valid(key: str, v) -> bool:
    return _days(v, RETENTION_LEAST[key])


SESSION_FILE = re.compile(r"^([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(.*)$", re.I)


def _file_times(p: Path) -> tuple[datetime, datetime]:
    """A file's first and last times from ``stat()`` alone, without opening it: when it was made (``st_birthtime``;
    ``st_ctime`` where there is none, which outside Windows is the last change of its metadata) and when it was last
    written (``st_mtime``). A copy, a move or a touch can reset either, so they say when the file was written only as
    far as nothing else touched it."""
    st = p.stat()
    return (datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime), timezone.utc),
            datetime.fromtimestamp(st.st_mtime, timezone.utc))


def sessions_on_machine(main: str, reads: dict) -> dict:
    """Claude Code's records of every session on this machine, to show whether any ran besides the one read here (the
    N100's question on #153, 2026-11-01), all in the config folder that holds ``main``: every file in a project folder
    whose name starts with a session id, that is each session's transcript and any set-aside copy of one (a
    ``<session>.orphaned-...`` or ``<session>.jsonl.superseded-...`` file, or any other form), with the first and last
    times of other sessions' files; session folders with no transcript, and project folders other than this one,
    whatever they hold; the folders ``.claude.json`` lists; the sessions under ``session-env`` and ``file-history``;
    whether there is a ``history.jsonl``, with its first and last times; and the retention settings of every settings
    file read. Under item 1 (ii) on #67 (``recorded_reads``), the one transcript opened is this session's, and only up
    to its recorded size (``capped``); its first and last times are those of the records in that prefix. Its
    set-aside copies, other sessions' files (their set-aside copies too) and ``history.jsonl`` are never opened or
    parsed: the first and last times given for other sessions' files and for ``history.jsonl`` are file times
    (``_file_times``: made and last written, from ``stat()``), not record times, and the folders ``history.jsonl``
    names are not checked. A file in a project folder that no session id names is listed with its file times and not
    opened either (it could be an agent's transcript of this session in an older layout). This
    session's working folder is the ``cwd`` its transcript records, and folders are compared as paths, not by Claude
    Code's lossy folder-name encoding. It stops if ``main`` is not in a Claude Code config folder whose
    ``.claude.json`` lists that working folder (a copied transcript, say). Paths and names are raw here;
    ``sessions_text`` decides what goes public."""
    m = Path(main).resolve()
    projects = m.parent.parent
    config = projects.parent
    rows = capped(main, reads)
    if rows is None:
        raise SystemExit("the transcript is not one that count recorded")
    cwd = next((d["cwd"] for _, d in rows if isinstance(d, dict) and isinstance(d.get("cwd"), str)), None)
    if cwd is None:
        raise SystemExit("the transcript records no working folder (cwd)")
    cj = Path.home() / ".claude.json" if config == Path.home() / ".claude" else config / ".claude.json"
    try:
        keys = sorted(json.loads(cj.read_text(encoding="utf-8-sig")).get("projects") or {})
    except (OSError, ValueError, AttributeError):
        raise SystemExit(f"no readable .claude.json for {scrub(str(config))}: is --transcript inside Claude Code's "
                         "projects folder?") from None
    if not any(_same(k, cwd) for k in keys):
        raise SystemExit(".claude.json doesn't list this transcript's working folder: is --transcript a copy?")
    transcripts, unnamed = [], []
    for f in sorted(p for p in projects.glob("*/*") if p.is_file()):
        mm = SESSION_FILE.match(f.name)
        if not mm:  # not opened: it could be an agent's transcript of this session in an older layout
            first, last = _file_times(f)
            unnamed.append({"file": f.name, "folder": f.parent.name, "this_folder": f.parent == m.parent,
                            "first": first, "last": last})
            continue
        sid, this = mm.group(1), mm.group(1).lower() == m.stem.lower()
        if f == m:  # this session's transcript: the records of its recorded prefix
            t = [x for x in (_when(d.get("timestamp")) for _, d in capped(main, reads) if isinstance(d, dict)) if x]
            first, last = (min(t), max(t)) if t else (None, None)
        elif this:  # a set-aside copy of this session's transcript: counted, not opened
            first = last = None
        else:  # another session's file or a set-aside copy of one: its file times, not opened (item 1 (ii))
            first, last = _file_times(f)
        transcripts.append({"session": sid, "file": f.name, "this": this, "set_aside": this and f != m,
                            "copy": mm.group(2) != ".jsonl", "this_folder": f.parent == m.parent,
                            "folder": f.parent.name, "first": first, "last": last})
    orphans = sorted(f"{p.parent.name}/{p.name}" for p in projects.glob("*/*")
                     if p.is_dir() and p.name != "memory" and not (p.parent / f"{p.name}.jsonl").exists())
    other_projects = sorted(p.name for p in projects.iterdir() if p.is_dir() and p != m.parent)
    ids = {d: sorted(p.name for p in (config / d).iterdir() if p.is_dir()) if (config / d).is_dir() else None
           for d in ("session-env", "file-history")}
    history = None
    if (config / "history.jsonl").exists():  # its file times only: not opened (item 1 (ii))
        first, last = _file_times(config / "history.jsonl")
        history = {"first": first, "last": last}
    pf = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ClaudeCode"
    files = ([(config / "settings.json", "user", None), (config / "remote-settings.json", "managed", None),
              (pf / "managed-settings.json", "managed", None)]
             + [(p, "managed", None) for p in sorted(pf.glob("managed-settings.d/*.json"))]
             + [(Path(k) / ".claude" / n, "project", k) for k in keys
                for n in ("settings.local.json", "settings.json")])  # in precedence order within a folder
    settings = []
    for p, kind, folder in files:
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8-sig"))
            ok = isinstance(d, dict)
        except (OSError, ValueError):
            d, ok = {}, False
        settings.append({"file": p, "kind": kind, "folder": folder, "ok": ok,
                         **{k: d.get(k) if ok else None for k in RETENTION_KEYS}})
    return {"me": m.stem, "cwd": cwd, "this_folder": m.parent.name, "transcripts": transcripts,
            "unnamed_files": unnamed, "orphan_session_folders": orphans, "other_project_folders": other_projects,
            "keys": keys, "session_ids": ids, "history": history, "settings_dirs": (config, pf), "settings": settings}


def _sweep_days(s: dict) -> int:
    """The shortest retention any session's automatic sweep could have used, in days, as the settings files read stand
    now: the shortest of every managed file's valid cleanupPeriodDays and, for each listed folder, the first valid value
    set (project local, project, user) or the default. A managed value is a candidate, not the answer, since Claude
    Code may take another managed source first (``managedSourcesBehavior``) and registry policies are not read. A file
    that doesn't parse, or an invalid value, pauses the sweep, but a pause is not relied on: today's files say nothing
    about earlier in the period, so such a file is passed over. desktopSessionCleanupPeriodDays only lengthens the time
    a desktop session's transcript is kept, so it can't shorten this bound."""
    st = s["settings"]
    managed = [int(x["cleanupPeriodDays"]) for x in st
               if x["kind"] == "managed" and x["ok"] and _days(x["cleanupPeriodDays"])]
    runs = []
    for k in s["keys"]:
        chain = ([x for x in st if x["kind"] == "project" and _same(x["folder"], k)]
                 + [x for x in st if x["kind"] == "user"])
        runs.append(next((int(x["cleanupPeriodDays"]) for x in chain if x["ok"] and _days(x["cleanupPeriodDays"])),
                         RETENTION_DEFAULT_DAYS))
    return min(managed + runs)


def sessions_text(s: dict, since: datetime, as_of: datetime) -> tuple[list[str], list[str], dict]:
    """From ``sessions_on_machine``: summary.md's paragraph, the local report's lines and meta.json's entry. Other
    sessions' and folders' names, IDs and times go only to the local report (local until B6); the public text and
    meta.json give only what kind of record each is and whether it falls in the period counted."""
    me = s["me"]
    this = next((t for t in s["transcripts"] if t["this"] and not t["set_aside"]), None)
    copies = [t for t in s["transcripts"] if t["set_aside"]]
    others = [t for t in s["transcripts"] if not t["this"]]
    other_keys = [k for k in s["keys"] if not _same(k, s["cwd"])]
    other_ids = {d: [i for i in v if i != me] for d, v in s["session_ids"].items() if v is not None}
    hist = s["history"]
    config, pf = s["settings_dirs"]

    def active(a, b) -> str:
        return "unknown (no record times)" if not (a and b) else "yes" if b >= since and a <= as_of else "no"

    def label(p: Path) -> str:  # a settings file, named publicly only if it is this machine's or this folder's
        mine = p.parent in (config, pf, pf / "managed-settings.d") or _same(p.parent.parent, s["cwd"])
        return f"`{scrub(str(p))}`" if mine else "a settings file of another project folder"

    pub, loc = [], []
    for t in others:  # their times are file times (sessions_on_machine): none of these files is opened
        where = "this folder" if t["this_folder"] else "another project folder"
        what = "a set-aside copy of another session's transcript" if t["copy"] else "a transcript of another session"
        pub.append(f"- {what} in {where}, not opened (active in the period counted, by its file times: "
                   f"{active(t['first'], t['last'])})")
        loc.append(f"other session {t['file']} in {scrub(t['folder'])}, not opened: {hm(t['first'])} to "
                   f"{hm(t['last'])} (file times)")
    for u in s["unnamed_files"]:
        where = "this folder" if u["this_folder"] else "another project folder"
        pub.append(f"- a file in {where} that no session id names, not read (active in the period counted, by its "
                   f"file times: {active(u['first'], u['last'])})")
        loc.append(f"file no session id names: {u['file']} in {scrub(u['folder'])}: {hm(u['first'])} to "
                   f"{hm(u['last'])}")
    pub += ["- a session folder with no transcript" for _ in s["orphan_session_folders"]]
    loc += [f"session folder with no transcript: {scrub(x)}" for x in s["orphan_session_folders"]]
    pub += ["- another project folder under `projects`" for _ in s["other_project_folders"]]
    loc += [f"other project folder: {scrub(x)}" for x in s["other_project_folders"]]
    pub += ["- another folder that `.claude.json` lists" for _ in other_keys]
    loc += [f".claude.json folder: {scrub(k)}" for k in other_keys]
    for d, v in other_ids.items():
        pub += [f"- another session under `{d}`" for _ in v]
        loc += [f"{d}: {i}" for i in v]
    if hist:  # not opened, so it can't show another folder's session: kept out of the list above
        loc.append(f"history.jsonl, not opened: {hm(hist['first'])} to {hm(hist['last'])} (file times)")

    days = _sweep_days(s)
    read_note = ("(read: the user's settings, the cached server-managed settings, the managed files under "
                 "`%ProgramFiles%\\ClaudeCode` and each listed folder's project settings; not read: Windows registry "
                 "policies, settings the desktop app passes in as host, and `--settings`)")
    desktop = (f"transcripts of sessions started or continued in the desktop app, like this one, are kept at any age "
               f"unless `desktopSessionCleanupPeriodDays` is set (then until older than both limits) or managed "
               f"settings set `cleanupPeriodDays` ({RETENTION_DOCS})")
    set_ = [x for x in s["settings"] if not x["ok"] or any(x[r] is not None for r in RETENTION_KEYS)]

    def ignored(x: dict, r: str) -> bool:  # desktopSessionCleanupPeriodDays is read from user or managed files only
        return r == "desktopSessionCleanupPeriodDays" and x["kind"] == "project"
    if not set_:
        kept = (f"No settings file read sets `cleanupPeriodDays` or `desktopSessionCleanupPeriodDays` {read_note}, so "
                f"the automatic sweep removes transcripts after its default {RETENTION_DEFAULT_DAYS} days, and "
                f"{desktop}")
    else:
        bits = []
        for x in set_:
            if not x["ok"]:
                bits.append(f"{label(x['file'])} doesn't parse")
            bits += [f"{label(x['file'])} sets `{r}` to {json.dumps(x[r])}"
                     + (" (ignored in project settings)" if ignored(x, r) else "" if _valid(r, x[r])
                        else " (not a valid value)")
                     for r in RETENTION_KEYS if x["ok"] and x[r] is not None]
        paused = ("; a file that doesn't parse or an invalid value pauses the sweep, but that is not relied on here, "
                  "since today's files say nothing about earlier in the period"
                  if any(not x["ok"] or any(x[r] is not None and not ignored(x, r) and not _valid(r, x[r])
                                            for r in RETENTION_KEYS) for x in set_) else "")
        kept = ("; ".join(bits) + f" {read_note}. The shortest retention any session's automatic sweep could use, as "
                f"these files stand, is then {days} days{paused}; and {desktop}")
    if as_of - since.replace(hour=0, minute=0, second=0, microsecond=0) <= timedelta(days=days):  # the date printed
        kept += (f". As the settings files read stand now, the sweep could not have removed the transcript of any "
                 f"session active since {since:%Y-%m-%d}.")
    else:
        kept += (f". As the settings files read stand now, the sweep could have removed the transcripts of sessions "
                 f"last active before {as_of - timedelta(days=days):%Y-%m-%d %H:%M} UTC.")
    when = (f" (first record {hm(this['first'])}, last record read {hm(this['last'])})"
            if this and this["first"] else "")
    held = []
    for d in ("session-env", "file-history"):
        v = s["session_ids"][d]
        held.append(f"`{d}` is absent" if v is None else f"`{d}` holds only this session" if v == [me]
                    else f"`{d}` holds no session" if not v else f"`{d}` holds other sessions")
    hist_text = ("there is no `history.jsonl`" if hist is None else
                 "`history.jsonl` is not opened (item 1 (ii) on #67), so the folders it names are not checked")
    limits = ("Not covered: a shorter retention set earlier in the period, or one set by a source not read (registry "
              "policies, settings the desktop app passes in as host, `--settings`); sessions with another config "
              "folder (`CLAUDE_CONFIG_DIR`, WSL or another Windows account), sessions that save no transcript "
              "(`--no-session-persistence`, `CLAUDE_CODE_SKIP_PROMPT_HISTORY`), transcripts deleted by hand "
              "(`claude purge`), Claude Code's other per-session folders (`debug`, "
              "`tasks`, `uploads`, `image-cache`, `jobs` and the like), the earlier copies of `.claude.json` in "
              "`backups`, and anything outside Claude Code's config folder, such as the desktop app's chat or what the "
              "app keeps in its own data folder (Cowork, say), which this session can't see.")
    head = "**Other Claude Code sessions in the records checked on the 285H"
    copy_text = ("" if not copies else " (and a set-aside copy of its transcript)" if len(copies) == 1
                 else " (and set-aside copies of its transcript)")
    if not pub:
        para = [f"{head}: none** (the N100's question of 2026-11-01). They show only this session, "
                f"`{me[:8]}…`{when}{copy_text}: its projects folder holds no other session's transcript, no file "
                "that no session id names, no session folder without a transcript and no other project's folder; "
                "`.claude.json` lists only this folder; "
                + "; ".join(held) + (f"; and {hist_text}" if hist_text else "") + f". {kept} {limits}"]
    else:
        para = [f"{head}: some, not counted here** (the N100's question of 2026-11-01). This session is "
                f"`{me[:8]}…`{when}{copy_text}. Other records, by kind (no other session's file is opened: only file "
                "times and folders are used; their names and times are in the local report):", "", *pub, "",
                (f"{hist_text}. " if hist else "") + f"{kept} {limits}"]
    meta = {"this_session": {"session": me, "first": hm(this["first"]) if this and this["first"] else None,
                             "last": hm(this["last"]) if this and this["last"] else None,
                             "set_aside_copies": len(copies)},
            "other_records": [x[2:] for x in pub], "session_env_and_file_history": held,
            "history_jsonl": None if hist is None else "not opened",
            "retention_settings": [{"file": label(x["file"]).strip("`"), "parses": x["ok"],
                                    **{r: x[r] for r in RETENTION_KEYS if x[r] is not None}} for x in set_],
            "shortest_sweep_days": days, "period_counted_from": f"{since:%Y-%m-%d}"}
    return para, ["Other Claude Code sessions (local until B6):", *(loc or ["none"])], meta


def extract_note() -> list[str]:
    """summary.md's line on meta.json's ``extract`` entry, if ``extract`` as it stood before item 1 (ii) wrote it (no
    ``read_up_to_bytes``; every version up to ``9609bab``, from ``72bf7ce`` on): that version read the whole main
    transcript and recorded the whole file's SHA256 as ``transcript_sha256``, while ``count`` records each
    transcript's recorded prefix (``bytes`` and ``sha256`` in its ``transcripts``) and ``extract`` as it now stands
    writes the prefix's SHA256 under that same name, beside ``read_up_to_bytes``. Empty otherwise."""
    p = RECORD / "meta.json"
    e = (json.loads(p.read_text(encoding="utf-8")).get("extract") or {}) if p.exists() else {}
    if not e or "read_up_to_bytes" in e:
        return []
    c = (e.get("git_commit") or "")[:7]
    at = f"at `{c}`" if c else "at a commit it doesn't record"
    at += ", with tracked changes" if e.get("git_dirty") else ""
    return [f"`meta.json`'s `extract` entry was written by `extract` as it stood {at}, before item 1 (ii) on #67: "
            "that version read the whole main transcript, and the entry's `transcript_sha256` is the SHA256 of the "
            "whole file as it was then. `count` records the SHA256 of each transcript's recorded prefix only "
            "(`sha256`, beside `bytes`, in its `transcripts` list), and `extract` as it now stands would write the "
            "prefix's SHA256 under that same name, `transcript_sha256`, beside `read_up_to_bytes`.", ""]


def check_inputs(spec) -> None:
    """Stops unless the inputs file has the form above: lists ``ends`` and ``windows`` (and ``points``, if given) of
    objects, each end event with a ``what`` and an ISO ``utc``, each window with a ``label`` and ISO ``start`` and
    ``end``, each point with a ``label`` and an ISO ``utc``, and at least one public window (the period counted starts
    at the earliest). Run before any transcript is read. The refusals name the list and the field only, never a value
    or a label, since the windows that aren't public hold Occam session 16's times."""
    if not (isinstance(spec, dict) and isinstance(spec.get("ends"), list) and isinstance(spec.get("windows"), list)
            and isinstance(spec.get("points", []), list)):
        raise SystemExit('the inputs file needs lists "ends" and "windows" (and "points", if any)')
    for part, text, times in (("ends", "what", ("utc",)), ("windows", "label", ("start", "end")),
                              ("points", "label", ("utc",))):
        for x in spec.get(part, []):
            if not (isinstance(x, dict) and isinstance(x.get(text), str)):
                raise SystemExit(f'an entry of the inputs file\'s "{part}" has no "{text}" (no value is printed)')
            for k in times:
                try:
                    ts(x[k])
                except (KeyError, TypeError, AttributeError, ValueError):
                    raise SystemExit(f'an entry of the inputs file\'s "{part}" lacks an ISO time in "{k}" (no value '
                                     "or label is printed)") from None
    if not any(w.get("public") for w in spec["windows"]):
        raise SystemExit("the inputs file marks no window public (the period counted starts at the earliest public "
                         "one)")


def count(main: str, inputs: str) -> None:
    local = Path(inputs).resolve().parent / "report.txt"
    for p in (Path(inputs).resolve(), local):  # both stay out of the repository until B6
        # git's own output is captured: a missing folder makes it print "fatal: cannot change to '<raw path>'"
        if subprocess.run(["git", "-C", str(p.parent), "check-ignore", "-q", str(p)],
                          capture_output=True).returncode != 0:
            raise SystemExit(f"{scrub(str(p))} is not in a gitignored folder; put the inputs file under results/raw/ "
                             "or private/")
    spec = json.loads(Path(inputs).read_text(encoding="utf-8"))
    check_inputs(spec)
    ends = sorted(ts(e["utc"]) for e in spec["ends"])
    as_of = datetime.now(timezone.utc)
    reads, upto = recorded_reads()
    upto = ts(upto)
    strays, read, check, unread = leftovers(main, reads)
    since = min(ts(w["start"]) for w in spec["windows"] if w.get("public"))  # its date is printed publicly
    sess_pub, sess_local, sess_meta = sessions_text(sessions_on_machine(main, reads), since, as_of)
    for s in strays:
        s["until"] = next((x for x in ends if x > s["kill"]), None)

    def n_at(t: datetime) -> int:
        return sum(1 for s in strays if s["kill"] <= t and (s["until"] is None or t < s["until"]))

    def window(w: dict) -> dict:
        t0, t1 = ts(w["start"]), ts(w["end"])
        pts = sorted({t0, t1} | {x for s in strays for x in (s["kill"], s["until"]) if x and t0 < x < t1})
        mx, area, first = 0, 0.0, {}
        for p, q in zip(pts, pts[1:]):
            n = n_at(p + (q - p) / 2)
            mx, area = max(mx, n), area + n * (q - p).total_seconds()
            for k in w.get("at_least", []):
                if n >= k and k not in first:
                    first[k] = p
        span = (t1 - t0).total_seconds()
        return {"max": mx, "mean": area / span if span > 0 else float(n_at(t0)), "first": first}

    rep = [f"# analysis/leftover_monitors.py count: LOCAL until B6 (inputs {scrub(inputs)}, "
           f"sha256 {sha256(Path(inputs))}; transcripts read up to their sizes at {upto:%Y-%m-%d %H:%M:%S} UTC; "
           f"session records listed at {as_of:%Y-%m-%d %H:%M:%S} UTC)",
           f"leftovers: {len(strays)}", f"transcripts not read (not listed in meta.json): {unread}"]
    rep += [f"{s['start']:%Y-%m-%d %H:%M:%S} killed {s['kill']:%Y-%m-%d %H:%M:%S} until "
            + (f"{s['until']:%Y-%m-%d %H:%M:%S}" if s["until"] else "(no end event after it)")
            + f" | {s['source']} | {s['command']}" for s in strays]
    rep += ["", "For checking:", *check, "", *sess_local, ""]
    pub = []
    for w in sorted(spec["windows"], key=lambda w: (ts(w["start"]), ts(w["end"]))):
        r = window(w)
        firsts = "; ".join(f"first at {k} or more: {hm(t)}" for k, t in sorted(r["first"].items()))
        rep.append(f"{w['label']}: max {r['max']}, mean {r['mean']:.2f}" + (f"; {firsts}" if firsts else ""))
        if w.get("public"):
            pub.append(f"| {w['label']} | {r['max']} | {firsts} |")
    pts = []
    for p in spec.get("points", []):
        n = n_at(ts(p["utc"]))
        rep.append(f"{p['label']} ({p['utc']}): {n}")
        if p.get("public"):
            pts.append(f"- {p['label']} ({hm(ts(p['utc']))}): {n} leftovers running.")
    write(local, "\n".join(rep))
    ends_pub = [f"- {hm(ts(e['utc']))}: {e['what']}" for e in sorted(spec["ends"], key=lambda e: ts(e["utc"]))
                if e.get("public")]
    write(RECORD / "summary.md", "\n".join([
        "# Leftover monitor processes on the 285H (`leftover-monitors-20261101`)", "",
        "Exploratory, operational fields only. Every count here comes from `analysis/leftover_monitors.py count`, run "
        "on Claude Code's transcripts of the 285H session and its agents, each read only up to its size at "
        f"{upto:%Y-%m-%d %H:%M} UTC (listed with SHA256 in `meta.json`), so every run reads the same bytes; Claude "
        f"Code's records of sessions (below) were listed at {as_of:%Y-%m-%d %H:%M} UTC. The end events and the "
        "point's time are inputs, taken from the transcripts and the 285H's restart records. The inputs file (the "
        "session windows, and the end events) and the full report (every leftover, the overall count "
        "and every window) stay local until B6, because they hold Occam session 16's times. Only the end events, "
        "windows and points below are public; there is no count here for the window from the 285H's restart on "
        "2026-10-30 to Claude's on 2026-10-31.", "",
        *extract_note(),
        "**What is counted.** A leftover is a Monitor whose command pipes a following `tail` and that was killed "
        "(expired, or stopped with TaskStop) and never ended by itself. Each one found is counted from its kill to the "
        "next end event below, so the counts may overstate how long each ran. They matched the processes found and "
        "stopped on 2026-10-13 (3) and 2026-11-01 (9). Only this session's transcripts and its agents' are "
        "counted.", "",
        *sess_pub, "",
        "**What is not counted.** Monitors of other shapes (a single command, a bash loop). On Claude Code 2.1.309 "
        "they are cleaned up, but older versions can't be tested now, so before 2026-10-31 it can't be ruled out that "
        "such a monitor outlived its time limit (the N100's bash loops did, on its own machine).", "",
        "**End events** (each ends every leftover running then):", *ends_pub, "",
        "| window | most at once | when the count first reached |", "|---|---|---|", *pub, "",
        *(["**Points in time:**", *pts, ""] if pts else []),
        "The CPU and memory of the leftovers found on 2026-11-01 are in `cpu-memory.txt` "
        "(`analysis/leftover_monitors.py cpu-memory`)."]))
    update_meta("count", {"transcripts_upto_utc": upto.isoformat(timespec="seconds"), "transcripts": read,
                          "sessions_on_machine": sess_meta,
                          "inputs": "local until B6", "report": "local until B6",
                          "public_windows": [w["label"] for w in spec["windows"] if w.get("public")],
                          "public_points": [p["label"] for p in spec.get("points", []) if p.get("public")]})
    print(f"wrote {RECORD.relative_to(REPO_ROOT) / 'summary.md'} and the local report {scrub(str(local))}")


def main(argv: list[str] | None = None) -> int:
    """Runs one step. Its refusals (``SystemExit``) are worded to print only public values and scrubbed paths; any
    other error prints only ``<step>: failed (<its type>)`` on stderr and exits 2, since its text or traceback could
    carry a time from the inputs file, a count or a raw path (no traceback is kept)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="step", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--transcript", required=True)
    sp.add_parser("ram")
    c = sp.add_parser("cpu-memory")
    c.add_argument("--scale", type=int, help="also give the memory of this many pairs at the probe pair's size")
    n = sp.add_parser("count")
    n.add_argument("--transcript", required=True)
    n.add_argument("--inputs", required=True, help="the local inputs file (kept out of the repository until B6)")
    a = ap.parse_args(argv)
    try:
        if a.step == "extract":
            extract(a.transcript)
        elif a.step == "ram":
            ram()
        elif a.step == "cpu-memory":
            cpu_memory(a.scale)
        else:
            count(a.transcript, a.inputs)
    except SystemExit:
        raise
    except BaseException as e:  # its text is never printed
        print(f"{a.step}: failed ({type(e).__name__})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
