r"""Claude's own load on the N100 while the restarted luna pilot ran, set against the pilot's time-outs (exploratory:
not pre-registered; the researcher approved a committed analysis on 2026-10-12).

While ``pilot-luna-20261010`` ran, Claude's own work on the same machine (the main session and its helper agents running
pytest, Python scripts and ``uv run``) used CPU beside the pilot's containers. A first look found predict time-outs in
about half of the attempts made while that work ran and in about a tenth of the rest, but loops get heavier as they go
(loop phase), so that comparison is confounded. This script measures each attempt's overlap with Claude's commands and
compares busy and quiet attempts within the same loop and the same third of its attempts.

    uv run python analysis/pilot_contention.py record --run-id <run_id> [--transcript <main session .jsonl>]
        [--since <ISO UTC>] [--force]
    uv run python analysis/pilot_contention.py summarise --run-id <run_id> --raw-root <main checkout>\results\raw
        [--pilot-run pilot-luna-20261010]

**record** (run once; it refuses to overwrite its intervals without ``--force``) streams the Claude Code transcripts
line by line, keeping only small per-call tuples in memory: the main session's JSONL (default
``~/.claude/projects/C--Users-USER-bottomless/<session>.jsonl``) and every ``agent-*.jsonl`` under
``<that file without .jsonl>/subagents``, recursively (together about 270 MB). Each line is a dict with a ``timestamp``
(ISO UTC) and a ``message`` whose ``content`` holds ``tool_use`` and ``tool_result`` items.

- An *interval* is a Bash or PowerShell tool call whose command runs local compute: some simple command in it (split
  at ``;``, ``&&``, ``||``, ``|``, ``&`` and new lines outside quotes, heredoc bodies dropped, command substitutions
  ``$(...)`` read as commands of their own; wrappers such as ``timeout``, ``nice``, ``env``, ``bash -c``,
  ``powershell -Command`` and shell variables set earlier in the same command are followed) runs pytest, a Python
  interpreter, ``uv run`` or ``uvx``, or a docker subcommand other than ps, stats and inspect (build, run, exec, ...).
  Anything else is not compute: gh, git, ``docker ps``/``stats``/``inspect``, ls, cat, grep, sed, tail, head, wc,
  echo, find, sleep, ``uv sync``/``lock``/``venv``, a shell script file, PowerShell cmdlets.
- Excluded although they start Python, when the command has no other compute: launches of a detached job
  (``bottomless.detach start``; the pilot itself runs that way) and the pilot's own ``harness.runner`` run and budget
  calls. Calls whose result says permission was denied never ran and are dropped.
- Status polls count, as the approved rule says, but carry ``kind`` poll so a reading without them can be made: a
  command whose only compute is ``bottomless.detach`` status/stop (any subcommand but start), ``harness.runner``
  status/stop (any subcommand but run and budget) or ``<module> status``. Leaving them out is not in the approved
  design; summarise shows it only as a sensitivity reading for the researcher's decision.
- Start: the tool_use line's timestamp. End: the timestamp of the line holding the matching tool_result (by tool_use
  id). A background run (its result reads "Command running in background with ID: <id>", or "Command did not complete
  within its <N>s timeout and was moved to the background (ID: <id>)" for a foreground call that ran past its limit,
  or the line's ``toolUseResult`` names a ``backgroundTaskId``, or a ``run_in_background`` call has no logged result)
  ends at the earliest later line holding its ``<task-notification>`` (matched by tool-use id or task id) with status
  completed, failed or killed, or at a ``TaskStop``/``KillShell`` call on its task id, whichever comes first. With
  neither (or with only a "stopped" notice, which Claude Code writes when the session ended first) it is capped at 30
  minutes (at the notice, if that is earlier) and marked capped. A foreground call with no logged result is capped at
  its own time limit (``timeout``, default 120 s) and marked capped.
- A tool_use id seen twice (a forked agent's copy of earlier history) counts once, in the first file read (the main
  session first, then the agents by path). A last line still being written is skipped and counted.
- ``--since``: calls of every kind that ended before it are left out of the intervals and of the counts by rule (they
  are counted as ``ended_before_since``); the per-file counts (lines, shell calls, duplicates) cover whole files.

Writes ``results/contention/<run_id>/intervals.jsonl`` (one line per interval: ``start_utc``, ``end_utc``, ``source``
main|subagent, ``kind`` pytest|script|docker|poll, ``capped``, ``background``, ``end_basis`` result|notification|
task_stop|cap|no_result, ``command_sha256``: the SHA256 of the command text, never the text) and meta.json's
``record`` block (each transcript's path with the user folder written as ~, also in Claude Code's project-folder form
and the /c/Users form, its size and SHA256, the coverage window: the first and last timestamps read, or ``--since``
when later, counts by rule).

**summarise** reads only the committed intervals.jsonl (its SHA256 checked against meta.json) and the pilot's raw
records, ``<raw-root>/loops/<pilot-run>/loops/*/proposals.jsonl`` (live: a torn last line is skipped). For every attempt
with a >= 1 committed by the transcripts' end it reads loop_id, a, k, created_utc, committed_utc, api_seconds,
slot_wait_seconds, train_seconds, predict_seconds, status, failure_kind, predict_timeout_s, stage_reached and tries.

- **Container phase** (an approximation): [created_utc + api_seconds + slot_wait_seconds, committed_utc]. It assumes
  the API call and the slot wait came first and back to back, and includes host scoring and bookkeeping. api_seconds
  is the usable reply's own send time only, so for an attempt with tries > 1, or with HTTP retries or backoff, the
  phase starts too early and includes API waiting (the count with tries > 1 is reported). Attempts that never reached
  a container (train_seconds null: the reply failed), whose phase is empty, or whose phase starts before the
  transcripts' coverage are left out of the analysis and listed with the reason in attempts.csv.
- **Overlap**: seconds of the phase covered by the union of the intervals, and that over the phase length (share).
  *Busy*: share >= 0.5. Sensitivity readings: any overlap (> 0); and busy with the poll intervals left out (not in
  the approved design: shown for the researcher's decision).
- **Strata**: loop x attempt-index tercile (each loop's analysed attempts in order of a, cut into thirds by rank), so
  loops growing heavier as they go compare like with like.
- For predict time-outs, train time-outs and any failure (each over all analysed attempts): the raw rates busy against
  quiet; the Mantel-Haenszel common odds ratio (Robins-Breslow-Greenland variance of its log) and risk difference
  (Sato's variance); the excess events among busy attempts (observed busy events minus those expected at the
  stratum's quiet rate, over strata that have quiet attempts; a Wald interval from the binomial variances within
  stratum, which plugs in each stratum's own busy rate: a stratum whose busy rate is 0 or 1 adds no busy variance, so
  with sparse strata this interval is too narrow, and the summary says so and counts those strata). A second interval
  for each is a bootstrap over loops (loops resampled with replacement within each n_val, 2,000 replicates, seed
  20261012, percentile; replicates where an estimate is undefined, 0/0, are counted and left out; an infinite odds
  ratio is kept, ranked above every finite one, and counted).
- Secondary: the predict time of valid proposals, the ratio of the busy median to the quiet median within each stratum
  that has both, summarised by the median ratio over strata (with its IQR and the same bootstrap).
- Per loop: attempts, busy share, time-outs busy and quiet, and on its K = 100 path (attempts with k <= K) the busy
  attempts and the busy valid proposals among its first K valid ones. By hour (UTC, of the phase start): attempts,
  time-outs and the minutes Claude's commands ran.

Writes ``results/contention/<run_id>/summary.md``, ``attempts.csv`` (one row per attempt: loop, a, overlap seconds and
share, busy flags, outcome, exclusion reason; no paths) and meta.json (the ``record`` block kept, a ``summarise`` block
added). Units: seconds, shares in [0, 1], rates as events over attempts, times UTC. Outputs use LF line endings;
summary.md and attempts.csv are byte-identical on a rerun with the same inputs, and attempts committed after the
transcripts' end are left out of both, so a pilot still running does not change them. stdlib and numpy only; no Docker,
no key, no master seed, no paid call.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import io
import json
import math
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "results" / "contention"
LF = "\n"  # outputs are written with LF line endings on every OS
HOME = str(Path.home())
SESSION = "a61408b2-d83d-4aac-a13d-613ce987759c"
DEFAULT_TRANSCRIPT = Path.home() / ".claude" / "projects" / "C--Users-USER-bottomless" / f"{SESSION}.jsonl"
PILOT_RUN = "pilot-luna-20261010"

SHELL_TOOLS = {"Bash": "bash", "PowerShell": "powershell"}
STOP_TOOLS = ("TaskStop", "KillShell")
FINAL_STATUSES = ("completed", "failed", "killed")
BG_CAP_S = 30 * 60.0  # a background run with no completion notice: capped at 30 minutes
FG_DEFAULT_S = 120.0  # the Bash/PowerShell tool's default time limit
MAX_DEPTH = 4  # nested shells and variables followed

BUSY_SHARE = 0.5
TERCILES = 3
K_PATH = 100  # the loops' K (each record's own K is used when present)
BOOT_REPS, BOOT_SEED = 2000, 20261012
Z95 = 1.959963984540054

OUTCOMES = (("predict_timeout", "predict time-out"), ("train_timeout", "train time-out"),
            ("any_failure", "any failure"))
EXPOSURES = (("busy", "busy (overlap >= 50%)"), ("any_overlap", "any overlap (> 0 s)"),
             ("busy_no_polls", "busy, polls left out (not approved)"))
EXCLUDED = ("detached_launch", "pilot")  # priority when a command has no compute segment
KIND_ORDER = ("pytest", "script", "docker", "poll")  # a call's kind: the first of these that any segment runs


# ------------------------------------------------------------------------------------------------------------ helpers
def _home_forms(home: str) -> list[str]:
    """The user folder as it can appear in a path: both slash styles, the Git Bash form (/c/Users/x, also with
    backslashes) and Claude Code's project-folder form (C--Users-x); longest first. Forms without three letters or
    digits are left out (a bare / would match everything)."""
    forms = {home, home.replace("\\", "/"), home.replace("/", "\\")}
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", home)
    if m:
        msys = "/" + m.group(1) + "/" + m.group(2).replace("\\", "/")
        forms |= {msys, msys.replace("/", "\\")}
    forms.add(re.sub(r"[^A-Za-z0-9]", "-", home))
    return sorted((f for f in forms if len(re.sub(r"[^A-Za-z0-9]", "", f)) >= 3), key=lambda f: (-len(f), f))


def scrub(s: str) -> str:
    """The user folder written as ~ in every form of _home_forms (case ignored, as Windows paths are)."""
    for h in _home_forms(HOME):
        s = re.sub(re.escape(h), "~", s, flags=re.I)
    return s


def parse_ts(s) -> float | None:
    """POSIX seconds of an ISO timestamp (naive ones read as UTC); None when absent or unreadable."""
    if not isinstance(s, str) or not s:
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.timestamp()


def iso(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).isoformat(timespec="milliseconds")


def _f(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def git_info() -> dict:
    def git(*x: str) -> str:
        try:
            return subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    return {"git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _jsonable(o):
    """meta.json values: non-finite floats as strings (JSON has no infinity), tuples as lists."""
    if isinstance(o, float) and not math.isfinite(o):
        return "inf" if o > 0 else ("-inf" if o < 0 else "nan")
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return _jsonable(o.item())
    return o


# ------------------------------------------------------------------------------------------- command classification
PYTHON_RE = re.compile(r"^(?:python|pythonw|py)(?:\d+(?:\.\d+)*)?$")
PYTESTS = frozenset({"pytest", "py.test"})
SKIP_WORDS = frozenset({"if", "then", "else", "elif", "do", "while", "until", "!", "time", "exec", "command", "builtin",
                        "nohup", "setsid", "{", "((", "export", "local", "declare", "readonly", "sudo", "call"})
ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
HEREDOC_RE = re.compile(r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_.-]*)\1")
UV_VALUE_OPTS = frozenset({"--directory", "--project", "--with", "--with-requirements", "--with-editable", "--python",
                           "-p", "--env-file", "--group", "--extra", "--package", "--index", "--index-url",
                           "--cache-dir", "--config-file", "--only-group", "--no-group", "--exclude-newer", "--color"})
TIMEOUT_VALUE_OPTS = frozenset({"-k", "-s", "--kill-after", "--signal"})
XARGS_VALUE_OPTS = frozenset({"-I", "-n", "-P", "-L", "-d", "-s", "-E", "-a"})
DETACH_MODULE, RUNNER_MODULE = "bottomless.detach", "harness.runner"


def _close_single(s: str, i: int, ps: bool) -> int:
    """Index of the quote closing the single-quoted string opened at i (len(s) when unclosed); PowerShell's '' is an
    escaped quote."""
    j = i + 1
    while True:
        k = s.find("'", j)
        if k < 0:
            return len(s)
        if ps and s.startswith("''", k):
            j = k + 2
            continue
        return k


def _match_paren(s: str, k: int, ps: bool) -> int:
    """Index of the ')' closing the '(' at k (len(s) when unclosed), skipping quoted text."""
    esc = "`" if ps else "\\"
    depth, j, n = 0, k, len(s)
    while j < n:
        c = s[j]
        if c == esc:
            j += 2
            continue
        if c in "'\"":
            e = s.find(c, j + 1)
            j = n if e < 0 else e + 1
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return n


def _close_double(s: str, i: int, ps: bool, subs: list[str]) -> int:
    """Index of the quote closing the double-quoted string opened at i (len(s) when unclosed); command substitutions
    inside it are appended to subs."""
    esc = "`" if ps else "\\"
    j, n = i + 1, len(s)
    while j < n:
        c = s[j]
        if c == esc:
            j += 2
        elif c == '"':
            if ps and s.startswith('""', j):
                j += 2
            else:
                return j
        elif c == "$" and s.startswith("$(", j):
            k = _match_paren(s, j + 1, ps)
            subs.append(s[j + 2:k])
            j = k + 1
        elif c == "`" and not ps:
            k = s.find("`", j + 1)
            k = n if k < 0 else k
            subs.append(s[j + 1:k])
            j = k + 1
        else:
            j += 1
    return n


def split_segments(command: str, shell: str) -> list[str]:
    """The simple commands of a command line: split at ; && || | & and new lines outside quotes (and at { } in
    PowerShell), comments and heredoc bodies dropped; the bodies of $(...) and `...` follow as commands of their own."""
    ps = shell == "powershell"
    esc = "`" if ps else "\\"
    segs: list[str] = []
    subs: list[str] = []
    cur: list[str] = []
    heredocs: list[str] = []
    s, i, n = command, 0, len(command)

    def flush() -> None:
        t = "".join(cur).strip()
        if t:
            segs.append(t)
        cur.clear()

    while i < n:
        c = s[i]
        if c in "\r\n":
            flush()
            i += 1
            if c == "\r" and i < n and s[i] == "\n":
                i += 1
            for delim in heredocs:  # the bodies of the heredocs opened on the line that just ended
                while i < n:
                    j = s.find("\n", i)
                    line, i = (s[i:], n) if j < 0 else (s[i:j], j + 1)
                    if line.strip() == delim:
                        break
            heredocs.clear()
            continue
        if c == "#" and (not cur or cur[-1].isspace()):  # a comment, to the end of the line
            j = s.find("\n", i)
            i = n if j < 0 else j
            continue
        if ps and c == "@" and s[i + 1:i + 2] in ("'", '"') and i + 1 < n:  # a PowerShell here-string
            e = s.find("\n" + s[i + 1] + "@", i + 2)
            j = n if e < 0 else e + 3
            cur.append(s[i:j])
            i = j
            continue
        if c == "'":
            j = _close_single(s, i, ps)
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == '"':
            j = _close_double(s, i, ps, subs)
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == esc:
            cur.append(s[i:i + 2])
            i += 2
            continue
        if c == "$" and s.startswith("$(", i):
            j = _match_paren(s, i + 1, ps)
            subs.append(s[i + 2:j])
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if c == "`" and not ps:
            j = s.find("`", i + 1)
            j = n if j < 0 else j
            subs.append(s[i + 1:j])
            cur.append(s[i:j + 1])
            i = j + 1
            continue
        if not ps and s.startswith("<<", i) and not s.startswith("<<<", i):
            m = HEREDOC_RE.match(s, i)
            if m:
                heredocs.append(m.group(2))
                cur.append(m.group(0))
                i = m.end()
                continue
        if c in ";|&" or (ps and c in "{}"):
            if c == "&" and ((cur and cur[-1] in ("<", ">")) or s.startswith("&>", i)):  # 2>&1, &>file
                cur.append(c)
                i += 1
                continue
            flush()
            i += 2 if s[i:i + 2] in ("&&", "||", ";;", "|&") else 1
            continue
        cur.append(c)
        i += 1
    flush()
    for sub in subs:
        segs += split_segments(sub, shell)
    return segs


def _words(seg: str, shell: str) -> list[str]:
    """Whitespace-separated words of a simple command, quotes removed (bash: backslash escapes outside quotes;
    PowerShell: backtick escapes, backslashes literal)."""
    ps = shell == "powershell"
    esc = "`" if ps else "\\"
    out: list[str] = []
    cur: list[str] = []
    has, i, n = False, 0, len(seg)
    while i < n:
        c = seg[i]
        if c.isspace():
            if has:
                out.append("".join(cur))
                cur, has = [], False
            i += 1
            continue
        has = True
        if c == "'":
            j = _close_single(seg, i, ps)
            cur.append(seg[i + 1:j])
            i = j + 1
        elif c == '"':
            j = _close_double(seg, i, ps, [])
            cur.append(seg[i + 1:j])
            i = j + 1
        elif c == esc and i + 1 < n:
            cur.append(seg[i + 1])
            i += 2
        else:
            cur.append(c)
            i += 1
    if has:
        out.append("".join(cur))
    return out


def _name(word: str) -> str:
    """A program, module or subcommand name with the ``)`` and ``;`` that close a subshell around it removed:
    ``(uv run pytest)`` splits into the words ``(uv``, ``run`` and ``pytest)``."""
    return word.rstrip(");")


def _base(prog: str) -> str:
    b = re.split(r"[\\/]", _name(prog))[-1].lower()
    return b[:-4] if b.endswith(".exe") else b


def _module(module: str, rest: list[str]) -> tuple[str | None, str | None]:
    """A ``python -m <module> ...`` call. Polls (kind poll) still count as compute: bottomless.detach with any
    subcommand but start, harness.runner with any subcommand but run and budget, and any ``<module> status``."""
    module = _name(module)
    if module in PYTESTS:
        return "compute", "pytest"
    pos = [_name(t) for t in rest if not t.startswith("-")]
    sub = pos[0] if pos else None
    if module == DETACH_MODULE:
        return ("detached_launch", None) if sub == "start" else ("compute", "poll")
    if module == RUNNER_MODULE:
        return ("pilot", None) if sub in ("run", "budget") else ("compute", "poll")
    if sub == "status":
        return "compute", "poll"
    return "compute", "script"


DOCKER_VALUE_OPTS = frozenset({"-H", "--host", "-c", "--context", "--config", "-l", "--log-level", "--tlscacert",
                               "--tlscert", "--tlskey"})
DOCKER_QUIET = frozenset({"ps", "stats", "inspect"})  # the approved rule's docker reads; any other subcommand counts


def _classify_docker(rest: list[str]) -> tuple[str | None, str | None]:
    """``docker <rest>``: ps, stats and inspect (also as ``docker container ps|ls|stats|inspect`` or
    ``docker image inspect``) are not compute; any other subcommand (build, run, exec, compose, ...) is."""
    j, n = 0, len(rest)
    while j < n and rest[j].startswith("-"):
        j += 2 if rest[j] in DOCKER_VALUE_OPTS else 1
    if j >= n:
        return None, None
    sub = _name(rest[j]).lower()
    if sub in ("container", "image") and j + 1 < n:
        verb = _name(rest[j + 1]).lower()
        sub = "ps" if sub == "container" and verb in ("ls", "list") else verb
    return (None, None) if sub in DOCKER_QUIET else ("compute", "docker")


def _classify_python(args: list[str]) -> tuple[str | None, str | None]:
    """A Python interpreter called with these arguments."""
    j = 0
    while j < len(args):
        t = args[j]
        if t == "-m":
            return _module(args[j + 1] if j + 1 < len(args) else "", args[j + 2:])
        if t.startswith("-m") and not t.startswith("--"):
            return _module(t[2:], args[j + 1:])
        if t in ("-X", "-W"):
            j += 2
            continue
        if t.startswith("-") and t not in ("-", "-c"):
            j += 1
            continue
        break
    return "compute", "script"


def _classify_uv(rest: list[str]) -> tuple[str | None, str | None]:
    """``uv <rest>``: only ``uv run`` and ``uv tool run`` count (uv sync, lock, pip, venv do not)."""
    j, n = 0, len(rest)
    while j < n and rest[j].startswith("-"):
        j += 2 if rest[j] in UV_VALUE_OPTS else 1
    if j >= n:
        return None, None
    sub = rest[j]
    j += 1
    if sub == "tool":
        return ("compute", "script") if j < n and rest[j] == "run" else (None, None)
    if sub != "run":
        return None, None
    while j < n and rest[j].startswith("-"):
        if rest[j] in ("-m", "--module"):
            return _module(rest[j + 1] if j + 1 < n else "", rest[j + 2:])
        j += 2 if rest[j] in UV_VALUE_OPTS else 1
    if j >= n:
        return "compute", "script"
    base = _base(rest[j])
    if base in PYTESTS:
        return "compute", "pytest"
    if PYTHON_RE.match(base):
        return _classify_python(rest[j + 1:])
    return "compute", "script"  # any other program under uv run


def _classify_words(words: list[str], shell: str, env: dict[str, str], depth: int) -> tuple[str | None, str | None]:
    """(category, kind) of one simple command; shell variables it sets are kept in env for the later ones."""
    if depth > MAX_DEPTH:
        return None, None
    words = list(words)
    i, n = 0, len(words)
    while i < n:
        w = words[i].lstrip("(")
        if not w:
            i += 1
            continue
        words[i] = w
        if shell == "bash" and ASSIGN_RE.match(w):
            name, _, val = w.partition("=")
            env[name] = val
            i += 1
            continue
        lw = w.lower()
        if lw in SKIP_WORDS:
            i += 1
        elif lw == "env":
            i += 1
            while i < n and (words[i].startswith("-") or ASSIGN_RE.match(words[i])):
                i += 1
        elif lw == "timeout":
            i += 1
            while i < n and words[i].startswith("-"):
                i += 2 if words[i] in TIMEOUT_VALUE_OPTS else 1
            i += 1  # the duration
        elif lw == "nice":
            i += 1
            if i < n and words[i] == "-n":
                i += 2
            elif i < n and words[i].startswith("-"):
                i += 1
        elif lw == "xargs":
            i += 1
            while i < n and words[i].startswith("-"):
                i += 2 if words[i] in XARGS_VALUE_OPTS else 1
        else:
            break
    if i >= n:
        return None, None
    prog, rest = _name(words[i]), words[i + 1:]
    if prog.startswith("$"):
        name = prog[1:].strip("{}")
        # PowerShell assignment, spaced or not: $py = "...\python.exe", $py="...", $py= "...", $py ="..."
        if "=" in name:
            name, _, val = name.partition("=")
            env[name.lower()] = " ".join(([val] if val else []) + rest)
            return None, None
        if rest and rest[0].startswith("=") and not rest[0].startswith("=="):
            env[name.lower()] = " ".join(([rest[0][1:]] if rest[0][1:] else []) + rest[1:])
            return None, None
        val = env.get(name, env.get(name.lower()))
        if val is None:
            return None, None
        return _classify_words(_words(val, shell) + rest, shell, env, depth + 1)
    base = _base(prog)
    if base in ("bash", "sh", "zsh"):
        for j, t in enumerate(rest):
            if not t.startswith("-"):
                break
            if not t.startswith("--") and "c" in t[1:]:
                return classify_command(rest[j + 1], "bash", depth + 1) if j + 1 < len(rest) else (None, None)
        return None, None  # a script file is not followed
    if base in ("powershell", "pwsh"):
        for j, t in enumerate(rest):
            if t.lower() in ("-command", "-c"):
                return classify_command(" ".join(rest[j + 1:]), "powershell", depth + 1)
        return None, None
    if base == "cmd":
        for j, t in enumerate(rest):
            if t.lower() in ("/c", "/k", "//c"):
                return classify_command(" ".join(rest[j + 1:]), "bash", depth + 1)
        return None, None
    if base == "uv":
        return _classify_uv(rest)
    if base == "uvx":
        return "compute", "script"
    if base == "docker":
        return _classify_docker(rest)
    if base in PYTESTS:
        return "compute", "pytest"
    if PYTHON_RE.match(base):
        return _classify_python(rest)
    return None, None


def classify_command(command: str, shell: str, depth: int = 0) -> tuple[str | None, str | None]:
    """(category, kind) of one tool call's command: ("compute", kind) when any simple command in it runs pytest, a
    Python interpreter, ``uv run``, ``uvx`` or a counted docker subcommand, the kind being the first of pytest, script,
    docker and poll that any of them is (poll: its only compute is status polls); else (reason, None) with reason
    detached_launch or pilot when its only Python is one of those; else (None, None)."""
    if depth > MAX_DEPTH:
        return None, None
    env: dict[str, str] = {}
    found = [_classify_words(_words(seg, shell), shell, env, depth) for seg in split_segments(command, shell)]
    kinds = {k for c, k in found if c == "compute"}
    if kinds:
        return "compute", next(k for k in KIND_ORDER if k in kinds)
    for reason in EXCLUDED:
        if any(c == reason for c, _ in found):
            return reason, None
    return None, None


# --------------------------------------------------------------------------------------------- transcript scanning
# a run_in_background call's result, or a foreground call's result after it ran past its own time limit and Claude
# Code moved it to the background (agent transcripts carry no toolUseResult, so the text is all there is)
BG_RE = re.compile(r"Command (?:running in background with ID: |did not complete within [^\n()]*? and was moved to the "
                   r"background \(ID: )([A-Za-z0-9_-]+)")
NOTE_RE = re.compile(r"<task-notification>(.*?)</task-notification>", re.S)
TASK_ID_RE = re.compile(r"<task-id>([^<\s\\]+)</task-id>")
TOOL_ID_RE = re.compile(r"<tool-use-id>([^<\s\\]+)</tool-use-id>")
STATUS_RE = re.compile(r"<status>([a-z_]+)</status>")
DENIED_RE = re.compile(r"permission (?:for this action |to use \w+ )?(?:was|has been) denied|doesn't want to proceed|"
                       r"tool use was rejected", re.I)


@dataclass
class Call:
    ts: float
    sha: str
    category: str | None
    kind: str | None
    background: bool
    timeout_s: float
    source: str


@dataclass
class Scan:
    calls: dict[str, Call] = field(default_factory=dict)  # tool_use id -> the shell call
    results: dict[str, tuple[float, str | None, bool]] = field(default_factory=dict)  # id -> (ts, task id, denied)
    notes_by_tool: dict[str, list[tuple[float, str]]] = field(default_factory=lambda: defaultdict(list))
    notes_by_task: dict[str, list[tuple[float, str]]] = field(default_factory=lambda: defaultdict(list))
    stops: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))  # task id -> TaskStop times
    duplicates: int = 0
    files: list[dict] = field(default_factory=list)
    first: float | None = None
    last: float | None = None


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(x["text"] for x in content if isinstance(x, dict) and isinstance(x.get("text"), str))
    return ""


def _tool_use(sc: Scan, item: dict, ts: float, source: str) -> int:
    name, tid = item.get("name"), item.get("id")
    inp = item.get("input") if isinstance(item.get("input"), dict) else {}
    if name in STOP_TOOLS:
        task = inp.get("task_id") or inp.get("shell_id")
        if isinstance(task, str):
            sc.stops[task].append(ts)
        return 0
    cmd = inp.get("command")
    if name not in SHELL_TOOLS or not isinstance(cmd, str) or not isinstance(tid, str):
        return 0
    if tid in sc.calls:
        sc.duplicates += 1
        return 1
    cat, kind = classify_command(cmd, SHELL_TOOLS[name])
    t = _f(inp.get("timeout"))
    sc.calls[tid] = Call(ts, hashlib.sha256(cmd.encode("utf-8")).hexdigest(), cat, kind,
                         inp.get("run_in_background") is True, t / 1000.0 if t and t > 0 else FG_DEFAULT_S, source)
    return 1


def _tool_result(sc: Scan, item: dict, tur, ts: float) -> None:
    tid = item.get("tool_use_id")
    if not isinstance(tid, str) or tid not in sc.calls:
        return
    prev = sc.results.get(tid)
    if prev is not None and prev[0] <= ts:
        return
    text = _result_text(item.get("content"))
    m = BG_RE.match(text.lstrip())
    task = m.group(1) if m else None
    if isinstance(tur, dict) and isinstance(tur.get("backgroundTaskId"), str):
        task = tur["backgroundTaskId"]
    denied = bool(item.get("is_error")) and bool(DENIED_RE.search(text[:1000]))
    sc.results[tid] = (ts, task, denied)


def _notes(sc: Scan, text: str, ts: float) -> None:
    for m in NOTE_RE.finditer(text):
        block = m.group(1)
        st = STATUS_RE.search(block)
        if not st:
            continue
        t, u = TASK_ID_RE.search(block), TOOL_ID_RE.search(block)
        if u:
            sc.notes_by_tool[u.group(1)].append((ts, st.group(1)))
        if t:
            sc.notes_by_task[t.group(1)].append((ts, st.group(1)))


def scan_transcripts(paths: list[tuple[Path, str]]) -> Scan:
    """One streaming pass over the transcripts (binary, line by line), hashing each file as it is read."""
    sc = Scan()
    for path, source in paths:
        h, size, lines, bad, shell_calls = hashlib.sha256(), 0, 0, 0, 0
        first = last = None
        with open(path, "rb") as f:
            for raw in f:
                h.update(raw)
                size += len(raw)
                line = raw.strip()
                if not line:
                    continue
                lines += 1
                try:
                    obj = json.loads(line)
                except ValueError:  # a line still being written (or not JSON): counted
                    bad += 1
                    continue
                if not isinstance(obj, dict):
                    continue
                ts = parse_ts(obj.get("timestamp"))
                if ts is None:
                    continue
                first = ts if first is None else min(first, ts)
                last = ts if last is None else max(last, ts)
                if b"<task-notification>" in line:
                    _notes(sc, line.decode("utf-8", "replace"), ts)
                msg = obj.get("message")
                content = msg.get("content") if isinstance(msg, dict) else None
                if not isinstance(content, list):
                    continue
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "tool_use":
                        shell_calls += _tool_use(sc, item, ts, source)
                    elif item.get("type") == "tool_result":
                        _tool_result(sc, item, obj.get("toolUseResult"), ts)
        sc.files.append({"path": scrub(str(path)), "source": source, "bytes": size, "sha256": h.hexdigest(),
                         "lines": lines, "unparsed_lines": bad, "shell_calls": shell_calls,
                         "first_utc": iso(first) if first is not None else None,
                         "last_utc": iso(last) if last is not None else None})
        if first is not None:
            sc.first = first if sc.first is None else min(sc.first, first)
            sc.last = last if sc.last is None else max(sc.last, last)
    return sc


def _background_end(sc: Scan, tid: str, task: str | None, start: float) -> tuple[float, str, bool]:
    """(end, basis, capped) of a background run: the earliest completion notice or TaskStop at or after its start."""
    cap = start + BG_CAP_S
    marks = [(t, "notification", st in FINAL_STATUSES) for t, st in sc.notes_by_tool.get(tid, [])]
    if task:
        marks += [(t, "notification", st in FINAL_STATUSES) for t, st in sc.notes_by_task.get(task, [])]
        marks += [(t, "task_stop", True) for t in sc.stops.get(task, [])]
    marks = sorted(m for m in marks if m[0] >= start)
    if not marks:
        return cap, "cap", True
    t, basis, final = marks[0]
    if final:
        return t, basis, False
    return min(t, cap), "cap", True  # e.g. "stopped": the session ended before the run's end was recorded


def resolve(sc: Scan, since: float | None = None) -> tuple[list[dict], Counter]:
    """The intervals (sorted) and the count of shell calls by rule. With since, a call of any kind that ended before
    it is counted only as ended_before_since, so every other count covers the same window as the intervals."""
    counts: Counter = Counter()
    out = []
    for tid, c in sc.calls.items():
        res = sc.results.get(tid)
        task = res[1] if res is not None else None
        # a background run: its result names a task (or no result was logged for a run_in_background call); a
        # run_in_background call whose result names no task never went to the background and ends at its result
        background = bool(task) or (c.background and res is None)
        if background:
            end, basis, capped = _background_end(sc, tid, task, c.ts)
        elif res is not None:
            end, basis, capped = res[0], "result", False
        else:
            end, basis, capped = c.ts + c.timeout_s, "no_result", True
        end = max(end, c.ts)
        if since is not None and end < since:
            counts["ended_before_since"] += 1
            continue
        if c.category is None:
            counts["not_compute"] += 1
            continue
        if c.category != "compute":
            counts[c.category] += 1
            continue
        if res is not None and res[2]:
            counts["denied"] += 1
            continue
        counts["intervals"] += 1
        out.append({"start_utc": iso(c.ts), "end_utc": iso(end), "source": c.source, "kind": c.kind,
                    "capped": capped, "background": background, "end_basis": basis, "command_sha256": c.sha})
    out.sort(key=lambda r: (r["start_utc"], r["end_utc"], r["source"], r["command_sha256"]))
    return out, counts


RULES = {
    "interval": "a Bash or PowerShell tool call whose command runs pytest, a Python interpreter, uv run, uvx or a "
                "docker subcommand other than ps/stats/inspect in some simple command (split outside quotes at ; && "
                "|| | & and new lines; heredoc bodies dropped; $(...) read as its own command; timeout, nice, env, "
                "bash -c, powershell -Command and variables followed)",
    "not_compute": "gh, git, docker ps/stats/inspect, ls, cat, grep, sed, tail, head, wc, echo, find, sleep, uv "
                   "sync/lock/venv, shell script files, PowerShell cmdlets, and anything else without the programs "
                   "above",
    "excluded": "bottomless.detach start (a detached launch) and harness.runner run/budget (the pilot's own "
                "commands), when the command has no other compute; calls whose result says permission was denied",
    "poll": "intervals of kind poll (only compute: bottomless.detach other than start, harness.runner other than "
            "run/budget, '<module> status') count as the approved rule says; leaving them out is a sensitivity "
            "reading that is not in the approved design",
    "since": "with --since, calls of any kind that ended before it are counted only as ended_before_since",
    "start": "the tool_use line's timestamp",
    "end": "the timestamp of the line holding the matching tool_result; a background run (its result names a "
           "background task, including a foreground call moved to the background after its time limit, or a "
           "run_in_background call has no logged result): the earliest later task-notification with status "
           "completed/failed/killed, or a TaskStop/KillShell on its task id",
    "cap": "a background run with no such end: 30 minutes after its start (or at a 'stopped' notice, if earlier), "
           "marked capped; a foreground call with no logged result: its own time limit (default 120 s), marked capped",
    "duplicates": "a tool_use id seen again (a forked agent's copy of earlier history) counts once, in the first file "
                  "read (main first, then the agents by path)",
}


def record(main_path: Path, sub_dir: Path | None, out: Path, *, since: float | None = None, force: bool = False,
           git: dict | None = None) -> dict:
    """Extract the intervals once into out/intervals.jsonl and meta.json's record block; returns meta."""
    started = datetime.now(timezone.utc)
    ivf = out / "intervals.jsonl"
    if ivf.exists() and not force:
        raise SystemExit(f"{scrub(str(ivf))} exists: record runs once (--force to overwrite)")
    if not Path(main_path).is_file():
        raise SystemExit(f"no transcript at {scrub(str(main_path))}")
    paths = [(Path(main_path), "main")]
    if sub_dir is not None and Path(sub_dir).is_dir():
        sub_dir = Path(sub_dir)
        paths += [(p, "subagent") for p in sorted(sub_dir.rglob("agent-*.jsonl"),
                                                  key=lambda p: p.relative_to(sub_dir).as_posix())]
    sc = scan_transcripts(paths)
    if sc.first is None:
        raise SystemExit("no timestamped line in the transcripts")
    rows, counts = resolve(sc, since)
    data = "".join(json.dumps(r) + LF for r in rows).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    ivf.write_bytes(data)
    by = Counter(f"{r['source']}/{r['kind']}" for r in rows)
    rec = {"script": "analysis/pilot_contention.py record", **(git or {}),
           "transcripts": sc.files, "transcripts_count": len(sc.files),
           "transcripts_bytes": sum(f["bytes"] for f in sc.files),
           "since_utc": iso(since) if since is not None else None,
           "coverage_start_utc": iso(max(sc.first, since) if since is not None else sc.first),
           "coverage_end_utc": iso(sc.last),
           "intervals": len(rows), "intervals_sha256": hashlib.sha256(data).hexdigest(), "intervals_bytes": len(data),
           "by_source_kind": dict(sorted(by.items())), "capped": sum(r["capped"] for r in rows),
           "poll_intervals": sum(r["kind"] == "poll" for r in rows),
           "end_basis": dict(sorted(Counter(r["end_basis"] for r in rows).items())),
           "excluded": {k: counts.get(k, 0) for k in (*EXCLUDED, "denied")},
           "not_compute": counts.get("not_compute", 0), "ended_before_since": counts.get("ended_before_since", 0),
           "duplicate_calls": sc.duplicates, "rules": RULES,
           "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
           "exit_reason": "completed"}
    meta = {"experiment": "contention", "run_id": out.name, "record": rec}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    return meta


# ------------------------------------------------------------------------------------------------------- overlap
def union(intervals) -> list[tuple[float, float]]:
    """Disjoint, sorted union of (start, end) pairs; touching pairs merge, empty ones are dropped."""
    out: list[tuple[float, float]] = []
    for s, e in sorted(intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1] = (out[-1][0], e)
        else:
            out.append((s, e))
    return out


def overlap(merged: list[tuple[float, float]], s: float, e: float) -> float:
    """Seconds of [s, e] covered by the merged intervals."""
    if e <= s or not merged:
        return 0.0
    ends = [b for _, b in merged]
    j = bisect.bisect_right(ends, s)
    tot = 0.0
    while j < len(merged) and merged[j][0] < e:
        tot += max(0.0, min(e, merged[j][1]) - max(s, merged[j][0]))
        j += 1
    return tot


# ---------------------------------------------------------------------------------------------------- statistics
def _terms(tables) -> dict[str, np.ndarray]:
    """Per-stratum terms of 2x2 tables (a, b, c, d) = (busy events, busy non-events, quiet events, quiet
    non-events); empty strata dropped."""
    T = np.asarray(tables, dtype=float).reshape(-1, 4)
    T = T[T.sum(axis=1) > 0]
    a, b, c, d = T[:, 0], T[:, 1], T[:, 2], T[:, 3]
    n = a + b + c + d
    n1, n0 = a + b, c + d
    ref = n0 > 0
    n0r = np.where(ref, n0, 1.0)
    return {"a": a, "b": b, "c": c, "d": d, "n": n, "n1": n1, "n0": n0, "ref": ref,
            "R": a * d / n, "S": b * c / n, "RDnum": (a * n0 - c * n1) / n, "W": n1 * n0 / n,
            "obs": np.where(ref, a, 0.0), "exp": np.where(ref, n1 * c / n0r, 0.0)}


def mh_estimates(tables) -> dict:
    """Mantel-Haenszel odds ratio (Robins-Breslow-Greenland variance of its log) and risk difference (Sato's
    variance), and the excess events among busy attempts (observed minus expected at the stratum's quiet rate, over
    strata with quiet attempts; Wald interval from the binomial variances within stratum). The Wald variance plugs in
    each stratum's own busy rate, so a stratum whose busy rate is 0 or 1 adds no busy variance and with sparse strata
    the interval is too narrow; those strata are counted (excess_busy_rate_0_or_1 of excess_busy_strata)."""
    t = _terms(tables)
    a, b, c, d, n, n1, n0, R, S, ref = (t[k] for k in ("a", "b", "c", "d", "n", "n1", "n0", "R", "S", "ref"))
    Rs, Ss = float(R.sum()), float(S.sum())
    out = {"strata": int(len(n)), "informative": int(((n1 > 0) & (n0 > 0)).sum()),
           "busy_n": int(n1.sum()), "busy_events": int(a.sum()), "quiet_n": int(n0.sum()), "quiet_events": int(c.sum()),
           "odds_ratio": None, "or_lo": None, "or_hi": None, "log_or_var": None,
           "rd": None, "rd_lo": None, "rd_hi": None, "rd_var": None}
    if Rs > 0 and Ss > 0:
        P, Q = (a + d) / n, (b + c) / n
        var = float((P * R).sum() / (2 * Rs ** 2) + (P * S + Q * R).sum() / (2 * Rs * Ss)
                    + (Q * S).sum() / (2 * Ss ** 2))
        lor, se = math.log(Rs / Ss), math.sqrt(var)
        out.update({"odds_ratio": Rs / Ss, "or_lo": math.exp(lor - Z95 * se), "or_hi": math.exp(lor + Z95 * se),
                    "log_or_var": var})
    elif Rs > 0:
        out["odds_ratio"] = math.inf
    elif Ss > 0:
        out["odds_ratio"] = 0.0
    Ws = float(t["W"].sum())
    if Ws > 0:
        rd = float(t["RDnum"].sum()) / Ws
        Pk = (n1 ** 2 * c - n0 ** 2 * a + n1 * n0 * (n0 - n1) / 2) / n ** 2
        Qk = (a * (n0 - c) + c * (n1 - a)) / (2 * n)
        var = max(float((rd * Pk.sum() + Qk.sum()) / Ws ** 2), 0.0)
        out.update({"rd": rd, "rd_lo": rd - Z95 * math.sqrt(var), "rd_hi": rd + Z95 * math.sqrt(var), "rd_var": var})
    obs, expd = float(t["obs"].sum()), float(t["exp"].sum())
    w1 = ref & (n1 > 0)
    n1r, n0r = np.where(n1 > 0, n1, 1.0), np.where(ref, n0, 1.0)
    p1, p0 = np.where(w1, a / n1r, 0.0), np.where(ref, c / n0r, 0.0)
    ev = float(np.where(w1, n1 * p1 * (1 - p1) + n1 ** 2 * p0 * (1 - p0) / n0r, 0.0).sum())
    ex = obs - expd
    out.update({"observed": obs, "expected": expd, "excess": ex, "excess_var": ev,
                "excess_lo": ex - Z95 * math.sqrt(ev), "excess_hi": ex + Z95 * math.sqrt(ev),
                "excess_busy_strata": int(w1.sum()),
                "excess_busy_rate_0_or_1": int((w1 & ((a == 0) | (a == n1))).sum()),
                "no_ref_busy": int(n1[~ref].sum()), "no_ref_events": int(a[~ref].sum())})
    return out


def loop_vectors(per_loop: list) -> np.ndarray:
    """L x 6 additive sums per loop (R, S, RD numerator, RD weight, observed, expected) for the bootstrap."""
    M = np.zeros((len(per_loop), 6))
    for i, T in enumerate(per_loop):
        t = _terms(T)
        M[i] = [t["R"].sum(), t["S"].sum(), t["RDnum"].sum(), t["W"].sum(), t["obs"].sum(), t["exp"].sum()]
    return M


def boot_weights(loop_groups: list, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> np.ndarray:
    """reps x L counts: each replicate resamples the loops with replacement within each group (n_val)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(loop_groups):
        groups[str(g)].append(i)
    rng = np.random.default_rng(seed)
    W = np.zeros((reps, len(loop_groups)))
    keys = sorted(groups)
    for b in range(reps):
        for k in keys:
            g = np.asarray(groups[k])
            np.add.at(W[b], g[rng.integers(0, len(g), size=len(g))], 1.0)
    return W


def _pctl(v: np.ndarray, q: float) -> float:
    """The q-th percentile of sorted values that may hold +-inf, by numpy's default (linear) rule; between a finite
    value and an infinite one the infinite one is the limit (an infinite odds ratio ranks above every finite one)."""
    h = (q / 100.0) * (len(v) - 1)
    lo = int(math.floor(h))
    hi = min(lo + 1, len(v) - 1)
    f, a, b = h - lo, float(v[lo]), float(v[hi])
    if f == 0 or a == b:
        return a
    if math.isinf(a):
        return a
    if math.isinf(b):
        return b
    d = b - a
    return a + d * f if f < 0.5 else b - d * (1 - f)


def pct_ci(vals) -> tuple[float | None, float | None, int, int]:
    """2.5th and 97.5th percentiles of the replicates, the number left out as undefined (NaN, from 0/0) and the
    number that are infinite (kept in the ranking, so an interval end can be inf)."""
    v = np.asarray(vals, dtype=float)
    keep = np.sort(v[~np.isnan(v)])
    n_undef, n_inf = int(len(v) - len(keep)), int(np.isinf(keep).sum())
    if not len(keep):
        return None, None, n_undef, n_inf
    return _pctl(keep, 2.5), _pctl(keep, 97.5), n_undef, n_inf


def boot_estimates(M: np.ndarray, W: np.ndarray) -> dict:
    s = W @ M
    with np.errstate(divide="ignore", invalid="ignore"):
        orr = s[:, 0] / s[:, 1]
        rd = s[:, 2] / s[:, 3]
    return {"odds_ratio": pct_ci(orr), "rd": pct_ci(rd), "excess": pct_ci(s[:, 4] - s[:, 5])}


# ------------------------------------------------------------------------------------------------- pilot records
def parse_jsonl(text: str, live: bool = False, label: str = "") -> tuple[list[dict], int]:
    """Records of a JSONL text and how many lines were skipped: in a file another process may be appending to
    (``live``), a last line that does not parse is a write in progress and is skipped; any other bad line stops."""
    lines = text.splitlines()
    out, skipped = [], 0
    for i, x in enumerate(lines):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if live and i == len(lines) - 1:
                skipped += 1
                continue
            raise SystemExit(f"{label}: line {i + 1} is not JSON")
    return out, skipped


def read_pilot(raw_root: Path, run: str, files: dict) -> tuple[dict[str, list[dict]], int]:
    """{loop folder: records} of the run, and the torn last lines skipped; each file's SHA256 and size into files."""
    rd = Path(raw_root) / "loops" / run / "loops"
    if not rd.is_dir():
        raise SystemExit(f"no records under {scrub(str(rd))}")
    recs, torn = {}, 0
    for d in sorted(p for p in rd.iterdir() if p.is_dir()):
        pf = d / "proposals.jsonl"
        if not pf.is_file():
            continue
        b = pf.read_bytes()
        label = f"raw:loops/{run}/loops/{d.name}/proposals.jsonl"
        files[label] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        rows, sk = parse_jsonl(b.decode("utf-8"), live=True, label=label)
        recs[d.name] = rows
        torn += sk
    return recs, torn


def _outcome(x: dict) -> str:
    return "valid" if x["status"] == "valid" else (x["failure_kind"] or "failed")


OUTCOME_FN = {"predict_timeout": lambda x: x["failure_kind"] == "predict_timeout",
              "train_timeout": lambda x: x["failure_kind"] == "train_timeout",
              "any_failure": lambda x: x["status"] != "valid"}
EXPOSURE_FN = {"busy": lambda x: x["busy"], "any_overlap": lambda x: x["any_overlap"],
               "busy_no_polls": lambda x: x["busy_no_polls"]}


def build_attempts(loops_raw: dict[str, list[dict]], cov: tuple[float, float]) -> tuple[list[dict], int]:
    """Every attempt with a >= 1 committed by the coverage end (sorted by loop and a), its container phase and its
    exclusion reason (None when analysed); and how many were committed after the coverage end."""
    out, after = [], 0
    for folder in sorted(loops_raw):
        for r in sorted(loops_raw[folder], key=lambda r: r.get("a") if isinstance(r.get("a"), int) else -1):
            a = r.get("a")
            if not isinstance(a, int) or isinstance(a, bool) or a < 1:
                continue
            created, committed = parse_ts(r.get("created_utc")), parse_ts(r.get("committed_utc"))
            if committed is not None and committed > cov[1]:
                after += 1
                continue
            api, slot = _f(r.get("api_seconds")) or 0.0, _f(r.get("slot_wait_seconds")) or 0.0
            x = {"loop_id": str(r.get("loop_id") or folder), "n_val": r.get("n_val"), "a": a, "k": r.get("k"),
                 "K": r.get("K") if isinstance(r.get("K"), int) else K_PATH, "status": r.get("status"),
                 "failure_kind": r.get("failure_kind"), "failure_stage": r.get("failure_stage"),
                 "stage_reached": r.get("stage_reached"), "predict_timeout_s": _f(r.get("predict_timeout_s")),
                 "train_seconds": _f(r.get("train_seconds")), "predict_seconds": _f(r.get("predict_seconds")),
                 "tries": r.get("tries") if isinstance(r.get("tries"), int) else None,
                 "committed": committed, "phase_start": None, "excluded": None, "overlap_s": None, "share": None,
                 "overlap_uncapped_s": None, "overlap_nopoll_s": None, "busy": False, "any_overlap": False,
                 "busy_no_polls": False, "tercile": None}
            if created is None or committed is None:
                x["excluded"] = "no timestamps"
            else:
                x["phase_start"] = created + api + slot
                if x["train_seconds"] is None:
                    x["excluded"] = "no container (the reply failed before training)"
                elif committed <= x["phase_start"]:
                    x["excluded"] = "empty container phase"
                elif x["phase_start"] < cov[0]:
                    x["excluded"] = "container phase starts before the transcripts' coverage"
            out.append(x)
    return out, after


@dataclass
class Analysis:
    attempts: list[dict]
    included: list[dict]
    after_end: int
    cov: tuple[float, float]
    intervals: list[dict]
    merged: list[tuple[float, float]]
    loops: list[str]
    estimates: dict = field(default_factory=dict)  # (outcome, exposure) -> mh_estimates + bootstrap
    ptime: dict = field(default_factory=dict)  # exposure -> predict-time summary
    per_loop: list[dict] = field(default_factory=list)
    hours: list[dict] = field(default_factory=list)
    span: tuple[float, float] | None = None
    ivstats: dict = field(default_factory=dict)


def analyse(intervals: list[dict], loops_raw: dict[str, list[dict]], cov: tuple[float, float]) -> Analysis:
    pairs = [(parse_ts(r["start_utc"]), parse_ts(r["end_utc"]), bool(r["capped"])) for r in intervals]
    merged = union((s, e) for s, e, _ in pairs)
    merged_unc = union((s, e) for s, e, c in pairs if not c)
    merged_np = union((s, e) for (s, e, _), r in zip(pairs, intervals) if r.get("kind") != "poll")
    attempts, after = build_attempts(loops_raw, cov)
    included = [x for x in attempts if x["excluded"] is None]
    for x in included:
        s, e = x["phase_start"], x["committed"]
        x["overlap_s"] = overlap(merged, s, e)
        x["overlap_uncapped_s"] = overlap(merged_unc, s, e)
        x["overlap_nopoll_s"] = overlap(merged_np, s, e)
        x["share"] = x["overlap_s"] / (e - s)
        x["busy"] = x["share"] >= BUSY_SHARE
        x["any_overlap"] = x["overlap_s"] > 0
        x["busy_no_polls"] = x["overlap_nopoll_s"] / (e - s) >= BUSY_SHARE
    by_loop: dict[str, list[dict]] = defaultdict(list)
    for x in included:
        by_loop[x["loop_id"]].append(x)
    for xs in by_loop.values():
        xs.sort(key=lambda x: x["a"])
        for r, x in enumerate(xs):
            x["tercile"] = 1 + (TERCILES * r) // len(xs)
    loops = sorted(by_loop)
    A = Analysis(attempts, included, after, cov, intervals, merged, loops)
    if not included:
        return A
    W = boot_weights([str(by_loop[l][0]["n_val"]) for l in loops])
    for o, _ in OUTCOMES:
        for e, _ in EXPOSURES:
            per_loop = []
            for l in loops:
                cells: dict[int, list[int]] = {}
                for x in by_loop[l]:
                    y, z = OUTCOME_FN[o](x), EXPOSURE_FN[e](x)
                    cell = cells.setdefault(x["tercile"], [0, 0, 0, 0])
                    cell[(0 if y else 1) if z else (2 if y else 3)] += 1
                per_loop.append([cells[t] for t in sorted(cells)])
            flat = [c for T in per_loop for c in T]
            est = mh_estimates(flat)
            est["boot"] = boot_estimates(loop_vectors(per_loop), W)
            A.estimates[(o, e)] = est
    for e, _ in EXPOSURES:
        A.ptime[e] = predict_time(by_loop, loops, e, W)
    A.per_loop = per_loop_rows(attempts, by_loop)
    A.span = (min(x["phase_start"] for x in included), max(x["committed"] for x in included))
    A.hours = hour_rows(included, merged, cov)
    A.ivstats = interval_stats(intervals, pairs, merged, A.span)
    return A


def predict_time(by_loop: dict[str, list[dict]], loops: list[str], e: str, W: np.ndarray) -> dict:
    """Ratio of the busy median to the quiet median predict time of valid proposals within each stratum with both."""
    ratios: list[list[float]] = []
    nb = nq = 0
    busy_all, quiet_all = [], []
    for l in loops:
        cells: dict[int, tuple[list[float], list[float]]] = {}
        for x in by_loop[l]:
            if x["status"] != "valid" or x["predict_seconds"] is None:
                continue
            busy = EXPOSURE_FN[e](x)
            cells.setdefault(x["tercile"], ([], []))[0 if busy else 1].append(x["predict_seconds"])
            (busy_all if busy else quiet_all).append(x["predict_seconds"])
        rr = []
        for t in sorted(cells):
            b, q = cells[t]
            nb, nq = nb + len(b), nq + len(q)
            if b and q and statistics.median(q) > 0:
                rr.append(statistics.median(b) / statistics.median(q))
        ratios.append(rr)
    flat = [r for rr in ratios for r in rr]
    out = {"strata": len(flat), "busy_valid": nb, "quiet_valid": nq,
           "busy_median_s": statistics.median(busy_all) if busy_all else None,
           "quiet_median_s": statistics.median(quiet_all) if quiet_all else None,
           "median_ratio": None, "q1": None, "q3": None, "boot": (None, None, 0, 0)}
    if flat:
        q1, q3 = np.percentile(flat, [25, 75])
        out.update({"median_ratio": statistics.median(flat), "q1": float(q1), "q3": float(q3)})
        reps = []
        for w in W:
            v = [r for i, rr in enumerate(ratios) for r in rr for _ in range(int(w[i]))]
            reps.append(statistics.median(v) if v else math.nan)
        out["boot"] = pct_ci(reps)
    return out


def per_loop_rows(attempts: list[dict], by_loop: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for l in sorted({x["loop_id"] for x in attempts}):
        xs, inc = [x for x in attempts if x["loop_id"] == l], by_loop.get(l, [])
        K = xs[0]["K"]
        busy = [x for x in inc if x["busy"]]
        quiet = [x for x in inc if not x["busy"]]
        path = [x for x in xs if isinstance(x["k"], int) and x["k"] <= K]
        path_inc = [x for x in path if x["excluded"] is None]
        rows.append({"loop_id": l, "n_val": xs[0]["n_val"], "K": K,
                     "state": "done" if any(isinstance(x["k"], int) and x["k"] >= K for x in xs) else "running",
                     "attempts": len(xs), "analysed": len(inc), "busy": len(busy),
                     "busy_share": len(busy) / len(inc) if inc else None,
                     "pto_busy": sum(OUTCOME_FN["predict_timeout"](x) for x in busy),
                     "pto_quiet": sum(OUTCOME_FN["predict_timeout"](x) for x in quiet),
                     "tto_busy": sum(OUTCOME_FN["train_timeout"](x) for x in busy),
                     "tto_quiet": sum(OUTCOME_FN["train_timeout"](x) for x in quiet),
                     "n_busy": len(busy), "n_quiet": len(quiet),
                     "path": len(path), "path_analysed": len(path_inc),
                     "path_busy": sum(x["busy"] for x in path_inc),
                     "path_valid": sum(x["status"] == "valid" for x in path),
                     "path_busy_valid": sum(x["busy"] and x["status"] == "valid" for x in path_inc)})
    return rows


def hour_rows(included: list[dict], merged: list[tuple[float, float]], cov: tuple[float, float]) -> list[dict]:
    by: dict[int, list[dict]] = defaultdict(list)
    for x in included:
        by[int(x["phase_start"] // 3600) * 3600].append(x)
    rows = []
    for h in sorted(by):
        xs = by[h]
        lo, hi = max(h, cov[0]), min(h + 3600, cov[1])
        rows.append({"hour": h, "attempts": len(xs), "busy": sum(x["busy"] for x in xs),
                     "pto": sum(OUTCOME_FN["predict_timeout"](x) for x in xs),
                     "tto": sum(OUTCOME_FN["train_timeout"](x) for x in xs),
                     "busy_min": overlap(merged, lo, hi) / 60.0})
    return rows


def interval_stats(intervals: list[dict], pairs, merged, span: tuple[float, float]) -> dict:
    inside = [r for r, (s, e, _) in zip(intervals, pairs) if e > span[0] and s < span[1]]
    return {"total": len(intervals), "in_span": len(inside),
            "by_source_kind": dict(sorted(Counter(f"{r['source']}/{r['kind']}" for r in inside).items())),
            "capped_in_span": sum(bool(r["capped"]) for r in inside),
            "background_in_span": sum(bool(r["background"]) for r in inside),
            "busy_hours_in_span": overlap(merged, span[0], span[1]) / 3600.0,
            "span_hours": (span[1] - span[0]) / 3600.0}


# ------------------------------------------------------------------------------------------------------- rendering
def _rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else f"{k}/0 (n/a)"


def _num(v, d: int = 2) -> str:
    if v is None:
        return "n/a"
    if math.isinf(v):
        return "inf"
    return f"{v:.{d}f}"


def _ci(lo, hi, d: int = 2) -> str:
    return "n/a" if lo is None or hi is None else f"{lo:.{d}f} to {hi:.{d}f}"


def _pp(v) -> str:
    return "n/a" if v is None else f"{100 * v:+.1f} pp"


def _pp_ci(lo, hi) -> str:
    return "n/a" if lo is None or hi is None else f"{100 * lo:+.1f} to {100 * hi:+.1f} pp"


def _boot_note(b) -> str:
    """' (n undefined; m infinite)' for a pct_ci result: undefined replicates left out, infinite ones kept."""
    parts = ([f"{b[2]} undefined"] if b[2] else []) + ([f"{b[3]} infinite"] if b[3] else [])
    return f" ({'; '.join(parts)})" if parts else ""


def _short(loop_id: str) -> str:
    m = re.search(r"(pool-\d+-d\d+-n\d+)", loop_id)
    return m.group(1) if m else loop_id


def render(A: Analysis, run_id: str, pilot_run: str, rec: dict) -> str:
    L: list[str] = []
    w = L.append
    w(f"# Claude's own load during {pilot_run}: overlap with the attempts and their time-outs (`{run_id}`)")
    w("")
    w("Exploratory: not pre-registered, written after a first look at the same records. While the restarted luna "
      "pilot ran, Claude's own commands (the main session and its helper agents running pytest, Python scripts and "
      "`uv run`) used the same 4-core N100. This compares the pilot's attempts whose container phase overlapped those "
      "commands for at least half its length (*busy*) with the rest (*quiet*), within the same loop and the same third "
      "of the loop's attempts, so that loops growing heavier as they go do not drive the comparison. Every number here "
      "comes from `analysis/pilot_contention.py` run on the committed `intervals.jsonl` and the pilot's raw records.")
    w("")
    inc = A.included
    if not inc:
        w("No attempt could be analysed (none committed inside the transcripts' coverage with a container phase).")
        w("")
        _limits(w, rec, A)
        return LF.join(L) + LF
    E = A.estimates[("predict_timeout", "busy")]
    bo = E["boot"]
    w(f"**Predict time-outs.** {_rate(E['busy_events'], E['busy_n'])} of busy attempts against "
      f"{_rate(E['quiet_events'], E['quiet_n'])} of quiet ones (raw, confounded by loop phase). Within loop and loop "
      f"third (Mantel-Haenszel), the odds ratio is {_num(E['odds_ratio'])} (95% interval "
      f"{_ci(E['or_lo'], E['or_hi'])}, Robins-Breslow-Greenland; {_ci(bo['odds_ratio'][0], bo['odds_ratio'][1])}, "
      f"bootstrap over loops) and the risk difference {_pp(E['rd'])} ({_pp_ci(E['rd_lo'], E['rd_hi'])}, Sato; "
      f"{_pp_ci(bo['rd'][0], bo['rd'][1])}, bootstrap). Among busy attempts whose stratum has quiet attempts, "
      f"{_num(E['excess'], 1)} of the {int(E['observed'])} time-outs are in excess of the stratum's quiet rate "
      f"(95% interval {_ci(E['excess_lo'], E['excess_hi'], 1)}, Wald, too narrow when strata are sparse: see "
      f"section 4; {_ci(bo['excess'][0], bo['excess'][1], 1)}, bootstrap).")
    w("")

    # 1 ------------------------------------------------------------------------------------------------------
    s = A.ivstats
    exc = Counter(x["excluded"] for x in A.attempts if x["excluded"])
    w("## 1. Inputs and definitions")
    w("")
    w(f"- **Transcripts**: {rec['transcripts_count']} files ({rec['transcripts_bytes']:,} bytes; the main session and "
      f"its agents, listed with SHA256 in meta.json), covering {rec['coverage_start_utc']} to "
      f"{rec['coverage_end_utc']}.")
    w(f"- **Intervals**: {s['total']} (`intervals.jsonl`, SHA256 `{rec['intervals_sha256'][:16]}`), {s['in_span']} of "
      f"them within the analysed attempts' span ({s['span_hours']:.1f} h): "
      + ", ".join(f"{k} {v}" for k, v in s["by_source_kind"].items())
      + f"; {s['background_in_span']} background runs, {s['capped_in_span']} with a capped end. Claude's commands ran "
      f"for {s['busy_hours_in_span']:.1f} h of that span (union of the intervals). Excluded calls: "
      + ", ".join(f"{k.replace('_', ' ')} {rec['excluded'].get(k, 0)}" for k in (*EXCLUDED, "denied"))
      + (f" (counting only calls that ended at or after --since {rec['since_utc']}; "
         f"{rec.get('ended_before_since', 0)} calls of any kind ended before it)" if rec.get("since_utc") else "")
      + ".")
    w("- **Polls** (intervals of kind poll: the command's only compute is `bottomless.detach` other than start, "
      "`harness.runner` other than run and budget, or `<module> status`) count, as the approved rule says. The reading "
      "*busy, polls left out* is not in the approved design: it is shown for the researcher's decision only. Busy "
      f"attempts that are busy only because of polls: {sum(x['busy'] and not x['busy_no_polls'] for x in inc)} of "
      f"{sum(x['busy'] for x in inc)}.")
    n_tries = sum(isinstance(x["tries"], int) and x["tries"] > 1 for x in inc)
    w(f"- **Attempts**: {len(A.attempts)} with a >= 1 committed by the transcripts' end; {len(inc)} analysed in "
      f"{len(A.loops)} loops" + ("; left out: " + "; ".join(f"{k} {v}" for k, v in sorted(exc.items())) if exc else "")
      + ".")
    w("- **Container phase** (approximate): [created_utc + api_seconds + slot_wait_seconds, committed_utc]; it assumes "
      "the API call and the slot wait came first, back to back, and it includes host scoring and bookkeeping. "
      "api_seconds is the usable reply's own send time only, so for an attempt with more than one try, or with HTTP "
      "retries or backoff, the phase starts too early and includes API waiting (analysed attempts with tries > 1: "
      f"{n_tries}; HTTP retries and backoff within a try are not counted here).")
    w(f"- **Busy**: Claude's commands covered >= {BUSY_SHARE:.0%} of the container phase; *any overlap* (> 0 s) is "
      "a sensitivity reading. **Strata**: loop x attempt-index tercile (each loop's analysed attempts cut into "
      "thirds by order of a). Each outcome is over all analysed attempts.")
    nb_unc = sum(1 for x in inc
                 if x["busy"] and x["overlap_uncapped_s"] / (x["committed"] - x["phase_start"]) < BUSY_SHARE)
    w(f"- Busy attempts that would be quiet without the capped intervals: {nb_unc} of "
      f"{sum(x['busy'] for x in inc)}.")
    w(f"- **Confidence intervals**: 95%; the bootstrap resamples loops with replacement within each n_val "
      f"({BOOT_REPS:,} replicates, seed {BOOT_SEED}; percentile intervals; replicates where an estimate is undefined, "
      "0/0, are counted and left out; an infinite odds ratio is kept, ranked above every finite one, and counted).")
    w("")

    # 2 ------------------------------------------------------------------------------------------------------
    w("## 2. Busy against quiet: raw rates")
    w("")
    w("| outcome | exposure | busy | quiet |")
    w("|---|---|---|---|")
    for o, ol in OUTCOMES:
        for e, el in EXPOSURES:
            x = A.estimates[(o, e)]
            w(f"| {ol} | {el} | {_rate(x['busy_events'], x['busy_n'])} | {_rate(x['quiet_events'], x['quiet_n'])} |")
    w("")

    # 3 ------------------------------------------------------------------------------------------------------
    w("## 3. Within loop and loop third (Mantel-Haenszel)")
    w("")
    w("| outcome | exposure | strata (with both) | odds ratio (95%, RBG) | bootstrap 95% | risk difference (95%, Sato) "
      "| bootstrap 95% |")
    w("|---|---|---|---|---|---|---|")
    for o, ol in OUTCOMES:
        for e, el in EXPOSURES:
            x = A.estimates[(o, e)]
            b = x["boot"]
            w(f"| {ol} | {el} | {x['strata']} ({x['informative']}) | {_num(x['odds_ratio'])} "
              f"({_ci(x['or_lo'], x['or_hi'])}) | {_ci(b['odds_ratio'][0], b['odds_ratio'][1])}"
              f"{_boot_note(b['odds_ratio'])} | {_pp(x['rd'])} ({_pp_ci(x['rd_lo'], x['rd_hi'])}) | "
              f"{_pp_ci(b['rd'][0], b['rd'][1])}{_boot_note(b['rd'])} |")
    w("")
    w("An odds ratio is n/a when no stratum has both a busy event with a quiet non-event and the reverse, and inf when "
      "only the first occurs.")
    w("")

    # 4 ------------------------------------------------------------------------------------------------------
    w("## 4. Excess events among busy attempts")
    w("")
    w("Observed events among busy attempts minus those expected at their stratum's quiet rate, over strata with quiet "
      "attempts; busy attempts in strata without quiet ones have no reference and are left out (second-last column).")
    w("")
    w("| outcome | exposure | busy events | expected at the quiet rate | excess (95%, Wald) | bootstrap 95% | "
      "busy attempts without a reference (events) | strata with a busy rate of 0 or 1 |")
    w("|---|---|---|---|---|---|---|---|")
    for o, ol in OUTCOMES:
        for e, el in EXPOSURES:
            x = A.estimates[(o, e)]
            b = x["boot"]["excess"]
            w(f"| {ol} | {el} | {int(x['observed'])} | {x['expected']:.1f} | {x['excess']:.1f} "
              f"({_ci(x['excess_lo'], x['excess_hi'], 1)}) | {_ci(b[0], b[1], 1)}{_boot_note(b)} | "
              f"{x['no_ref_busy']} ({x['no_ref_events']}) | {x['excess_busy_rate_0_or_1']} of "
              f"{x['excess_busy_strata']} |")
    w("")
    w("**With sparse strata the Wald interval is too narrow (anti-conservative): read the bootstrap interval.** Its "
      "variance plugs in each stratum's own busy rate, and with few busy attempts per stratum that rate is often "
      "exactly 0 or 1, so the "
      "stratum adds no busy variance (last column: such strata, of those with busy attempts and a reference); the "
      "quiet rate's term vanishes the same way when it is 0 or 1. The bootstrap over loops does not plug in these "
      "rates, but with few loops per n_val it is coarse too.")
    w("")

    # 5 ------------------------------------------------------------------------------------------------------
    w("## 5. Predict time of valid proposals (secondary)")
    w("")
    w("Within each stratum with busy and quiet valid proposals, the busy median predict time over the quiet median; "
      "the raw medians are confounded by loop phase.")
    w("")
    w("| exposure | strata compared | median ratio | IQR | bootstrap 95% | valid busy / quiet | raw medians busy / "
      "quiet (s) |")
    w("|---|---|---|---|---|---|---|")
    for e, el in EXPOSURES:
        p = A.ptime[e]
        w(f"| {el} | {p['strata']} | {_num(p['median_ratio'])} | {_ci(p['q1'], p['q3'])} | "
          f"{_ci(p['boot'][0], p['boot'][1])}{_boot_note(p['boot'])} | {p['busy_valid']} / {p['quiet_valid']} | "
          f"{_num(p['busy_median_s'], 1)} / {_num(p['quiet_median_s'], 1)} |")
    w("")

    # 6 ------------------------------------------------------------------------------------------------------
    w("## 6. Per loop")
    w("")
    w("Time-outs as events over attempts. The K path is the loop's attempts with k <= K (its first K valid proposals "
      "and the failures among them); *analysed* leaves out the attempts listed in section 1.")
    w("")
    w("| loop | n | state | attempts (analysed) | busy | busy share | predict t/o busy | predict t/o quiet | "
      "train t/o busy | train t/o quiet | K path (analysed) | busy on the K path | busy valid of the K path's valid |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in A.per_loop:
        share = "n/a" if r["busy_share"] is None else f"{r['busy_share']:.2f}"
        w(f"| {_short(r['loop_id'])} | {r['n_val']} | {r['state']} | {r['attempts']} ({r['analysed']}) | {r['busy']} | "
          f"{share} | {r['pto_busy']}/{r['n_busy']} | {r['pto_quiet']}/{r['n_quiet']} | "
          f"{r['tto_busy']}/{r['n_busy']} | {r['tto_quiet']}/{r['n_quiet']} | {r['path']} ({r['path_analysed']}) | "
          f"{r['path_busy']} | {r['path_busy_valid']}/{r['path_valid']} |")
    w("")

    # 7 ------------------------------------------------------------------------------------------------------
    w("## 7. By hour (UTC, of the container phase's start)")
    w("")
    w("Hours with no analysed attempt are left out. Busy minutes: minutes of the hour (within the transcripts' "
      "coverage) when at least one of Claude's commands ran.")
    w("")
    w("| hour (UTC) | attempts | busy | predict t/o | train t/o | busy minutes |")
    w("|---|---|---|---|---|---|")
    for h in A.hours:
        hh = datetime.fromtimestamp(h["hour"], timezone.utc).strftime("%Y-%m-%d %H:00")
        w(f"| {hh} | {h['attempts']} | {h['busy']} | {h['pto']} | {h['tto']} | {h['busy_min']:.1f} |")
    w("")
    _limits(w, rec, A)
    return LF.join(L) + LF


def _limits(w, rec: dict, A: Analysis) -> None:
    capped = sum(bool(r["capped"]) for r in A.intervals)
    w("## 8. What this does not show")
    w("")
    w("- **CPU use itself.** The intervals mark when Claude's commands ran, not how much CPU they used: one test file "
      "and a full suite count alike per second, and a command's load is not constant over its interval.")
    w(f"- **Exact ends of background runs.** {capped} of the {len(A.intervals)} intervals end at a cap (30 minutes "
      "after the start of a background run with no completion notice, or a foreground call's own time limit when no "
      "result was logged), so their true length may be shorter or longer. Starts and ends are when the call and its "
      "result were logged, so the permission check and queueing are inside an interval.")
    w("- **Load outside the intervals.** Detached jobs (`bottomless.detach start`, which also ran other measured "
      "runs), Monitor watchers, other programs on the machine and the researcher's own use are not counted; the "
      "pilot's own other containers running at the same time are not separated either. Polling loops are counted "
      "for their whole length although they mostly sleep (see the polls-left-out reading).")
    w("- **The container phase is approximate**: it assumes the API call and the slot wait came first, back to back, "
      "and includes host scoring and bookkeeping. For attempts with more than one try, or with HTTP retries or "
      "backoff, it starts too early and includes API waiting.")
    w("- **The exposure window depends on the outcome.** A predict time-out runs to its limit and then skips the "
      "purity check and stage B, so a time-out's container phase differs in length and content from a valid "
      "attempt's, and busy and any overlap are measured over that same phase. The exposure is therefore not fixed "
      "before the outcome; the any-overlap reading is the most affected, since a longer phase is more likely to touch "
      "some interval, which biases it toward an association.")
    w("- **Memory pressure.** There is no committed memory log for the pilot, so memory pressure from the same "
      "commands is not separated from CPU contention.")
    w("- **Loop phase is controlled coarsely** (thirds of each loop's attempts): drift within a third and conditions "
      "shared across loops at the same time (hour of day, API latency) are not controlled, so the estimates are "
      "associations, not a measured causal effect.")
    w("- **Strata with only busy or only quiet attempts carry no weight**; their busy attempts have no quiet reference "
      "and are left out of the excess.")
    w("- **The Wald interval of the excess is anti-conservative** with sparse strata (see section 4).")


# ---------------------------------------------------------------------------------------------------------- output
CSV_FIELDS = ["loop_id", "n_val", "a", "k", "tercile", "status", "outcome", "failure_stage", "stage_reached",
              "predict_timeout_s", "tries", "phase_start_utc", "phase_end_utc", "phase_seconds", "overlap_seconds",
              "overlap_share", "overlap_uncapped_seconds", "overlap_nopoll_seconds", "busy", "any_overlap",
              "busy_no_polls", "train_seconds", "predict_seconds", "excluded"]


def _fmt(v, d: int) -> str:
    return "" if v is None else f"{v:.{d}f}"


def csv_text(A: Analysis) -> str:
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator=LF)
    wr.writeheader()
    for x in A.attempts:
        ok = x["excluded"] is None
        wr.writerow({"loop_id": x["loop_id"], "n_val": x["n_val"], "a": x["a"], "k": x["k"],
                     "tercile": x["tercile"] if ok else "", "status": x["status"], "outcome": _outcome(x),
                     "failure_stage": x["failure_stage"] or "", "stage_reached": x["stage_reached"] or "",
                     "predict_timeout_s": _fmt(x["predict_timeout_s"], 2),
                     "tries": x["tries"] if x["tries"] is not None else "",
                     "phase_start_utc": iso(x["phase_start"]) if x["phase_start"] is not None else "",
                     "phase_end_utc": iso(x["committed"]) if x["committed"] is not None else "",
                     "phase_seconds": _fmt(x["committed"] - x["phase_start"], 3)
                     if x["phase_start"] is not None and x["committed"] is not None else "",
                     "overlap_seconds": _fmt(x["overlap_s"], 3), "overlap_share": _fmt(x["share"], 4),
                     "overlap_uncapped_seconds": _fmt(x["overlap_uncapped_s"], 3),
                     "overlap_nopoll_seconds": _fmt(x["overlap_nopoll_s"], 3),
                     "busy": int(x["busy"]) if ok else "", "any_overlap": int(x["any_overlap"]) if ok else "",
                     "busy_no_polls": int(x["busy_no_polls"]) if ok else "",
                     "train_seconds": _fmt(x["train_seconds"], 3), "predict_seconds": _fmt(x["predict_seconds"], 3),
                     "excluded": x["excluded"] or ""})
    return buf.getvalue()


def summarise(out: Path, raw_root: Path, pilot_run: str = PILOT_RUN, *, git: dict | None = None) -> str:
    """Write summary.md, attempts.csv and meta.json's summarise block into out; returns the summary text."""
    started = datetime.now(timezone.utc)
    meta_p, ivf = out / "meta.json", out / "intervals.jsonl"
    if not (meta_p.is_file() and ivf.is_file()):
        raise SystemExit(f"no intervals in {scrub(str(out))}: run the record subcommand first")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    rec = meta.get("record")
    if not isinstance(rec, dict):
        raise SystemExit(f"{scrub(str(meta_p))} has no record block")
    data = ivf.read_bytes()
    if hashlib.sha256(data).hexdigest() != rec.get("intervals_sha256"):
        raise SystemExit("intervals.jsonl does not match the SHA256 its record wrote in meta.json")
    intervals = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
    cov = (parse_ts(rec["coverage_start_utc"]), parse_ts(rec["coverage_end_utc"]))
    files: dict = {}
    loops_raw, torn = read_pilot(raw_root, pilot_run, files)
    A = analyse(intervals, loops_raw, cov)
    text = render(A, out.name, pilot_run, rec)
    table = csv_text(A)
    (out / "summary.md").write_bytes(text.encode("utf-8"))
    (out / "attempts.csv").write_bytes(table.encode("utf-8"))
    meta["summarise"] = _jsonable({
        "script": "analysis/pilot_contention.py summarise", **(git or {}), "pilot_run": pilot_run,
        "raw_root": scrub(str(raw_root)), "inputs": files, "intervals_sha256": rec.get("intervals_sha256"),
        "torn_lines_skipped": torn, "attempts_after_coverage_end": A.after_end, "attempts_rows": len(A.attempts),
        "analysed": len(A.included), "loops": len(A.loops),
        "left_out": dict(sorted(Counter(x["excluded"] for x in A.attempts if x["excluded"]).items())),
        "busy_share_threshold": BUSY_SHARE, "strata": "loop x attempt-index tercile (thirds by rank of a in the loop)",
        "container_phase": "[created_utc + api_seconds + slot_wait_seconds, committed_utc] (approximate; starts too "
                           "early for attempts with tries > 1 or HTTP retries or backoff)",
        "analysed_tries_gt_1": sum(isinstance(x["tries"], int) and x["tries"] > 1 for x in A.included),
        "exposures": {"busy": "approved", "any_overlap": "sensitivity",
                      "busy_no_polls": "sensitivity, not in the approved design (poll intervals left out)"},
        "busy_only_because_of_polls": sum(x["busy"] and not x["busy_no_polls"] for x in A.included),
        "bootstrap": {"reps": BOOT_REPS, "seed": BOOT_SEED,
                      "method": "loops resampled with replacement within each n_val; percentile intervals; NaN "
                                "replicates left out and counted, infinite ones kept (ranked last) and counted"},
        "estimates": {f"{o}|{e}": v for (o, e), v in A.estimates.items()}, "predict_time": A.ptime,
        "intervals_in_span": A.ivstats,
        "summary_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "attempts_csv_sha256": hashlib.sha256(table.encode("utf-8")).hexdigest(),
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "exit_reason": "completed"})
    meta_p.write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="extract the host-load intervals from the transcripts (once)")
    r.add_argument("--run-id", required=True)
    r.add_argument("--transcript", default=str(DEFAULT_TRANSCRIPT),
                   help="the main session's JSONL; its agents are read from <it without .jsonl>/subagents")
    r.add_argument("--since", default=None, help="drop intervals that ended before this ISO UTC time")
    r.add_argument("--force", action="store_true", help="overwrite an existing intervals.jsonl")
    s = sub.add_parser("summarise", help="overlap, Mantel-Haenszel estimates and tables from the committed intervals")
    s.add_argument("--run-id", required=True)
    s.add_argument("--raw-root", required=True, help="the main checkout's results/raw (read only)")
    s.add_argument("--pilot-run", default=PILOT_RUN)
    a = ap.parse_args(argv)
    out = OUT_ROOT / a.run_id
    if a.cmd == "record":
        since = parse_ts(a.since) if a.since else None
        if a.since and since is None:
            raise SystemExit(f"--since {a.since!r} is not an ISO time")
        main_path = Path(a.transcript)
        meta = record(main_path, main_path.with_suffix("") / "subagents", out, since=since, force=a.force,
                      git=git_info())
        rec = meta["record"]
        print(f"{rec['intervals']} intervals from {rec['transcripts_count']} transcripts "
              f"({rec['coverage_start_utc']} to {rec['coverage_end_utc']}); capped {rec['capped']}; "
              f"excluded {rec['excluded']}")
    else:
        text = summarise(out, Path(a.raw_root), a.pilot_run, git=git_info())
        print(text[: text.find("## 1.")] if "## 1." in text else text)


if __name__ == "__main__":
    main()
