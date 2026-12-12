"""Start a long command detached from the Claude Code shell, with a launch record (docs/handoff.md §7).

Claude Code background jobs can be killed after about 30 minutes without cleanup, and processes started from its
shell sit in the app's job object, so they may die with the session. On Windows this module therefore asks WMI
(Win32_Process.Create) to start the command: the process belongs to no job of ours, has a hidden window, and
survives the session and app restarts. It runs ``cmd /c`` with single-threaded BLAS settings, from the repository
folder, appending output to a log file. Elsewhere it starts a new session.

A launch record goes to results/raw/runs/<name>/launch.json (gitignored), with the PID and its creation time, so a
reused PID is never mistaken for the worker. The runner itself must still be resumable and write its own status.

    uv run python -m bottomless.detach start --name ref-hpo-w0 -- uv run python -m bottomless.refhpo run ...
    uv run python -m bottomless.detach status [--name ref-hpo-w0]
    uv run python -m bottomless.detach stop --name ref-hpo-w0        # kills the process tree
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .seeds import REPO_ROOT

RUNS = REPO_ROOT / "results" / "raw" / "runs"
ENV = {"PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def _ps(script: str) -> str:
    return subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                          capture_output=True, text=True, timeout=120).stdout.strip()


def _creation(pid: int) -> str | None:
    """A process's creation time as text, or None if there is no such process."""
    if sys.platform == "win32":
        out = _ps(f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CreationDate.ToString('o')")
        return out or None
    try:
        return str(os.stat(f"/proc/{int(pid)}").st_ctime)
    except OSError:
        return None


def alive(rec: dict) -> bool:
    """True if the recorded process still runs. A record without a creation time (written by an older version)
    counts as alive while its PID exists, so a possibly live worker is never started twice."""
    created = _creation(rec["pid"])
    if created is None:
        return False
    return created == rec["created"] if rec.get("created") else True


def _ps_str(text: str) -> str:
    """A PowerShell single-quoted literal (no escapes inside except a doubled single quote)."""
    return "'" + text.replace("'", "''") + "'"


def _quote(arg: str) -> str:
    return subprocess.list2cmdline([arg])


def start(name: str, cmd: list[str], runs: Path = RUNS) -> dict:
    bad = [a for a in cmd if any(c in a for c in '"&|<>^%')]
    if bad:
        raise SystemExit(f"refusing arguments with shell metacharacters (cmd.exe would reinterpret them): {bad}")
    d = runs / name
    if (d / "launch.json").exists():
        old = json.loads((d / "launch.json").read_text(encoding="utf-8"))
        if alive(old):
            raise SystemExit(f"{name} is already running as pid {old['pid']}")
    d.mkdir(parents=True, exist_ok=True)
    log = d / "output.log"
    if sys.platform == "win32":
        sets = "&& ".join(f"set {k}={v}" for k, v in ENV.items())
        line = (f'cmd.exe /c "cd /d {_quote(str(REPO_ROOT))} && {sets}&& '
                f'{subprocess.list2cmdline(cmd)} >> {_quote(str(log))} 2>&1"')
        script = ("$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
                  f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
                  f"@{{CommandLine={_ps_str(line)}; CurrentDirectory={_ps_str(str(REPO_ROOT))}; "
                  f"ProcessStartupInformation=$si}}; \"$($r.ReturnValue) $($r.ProcessId)\"")
        rv, _, pid = _ps(script).partition(" ")
        if rv != "0" or not pid.isdigit():
            raise SystemExit(f"WMI could not start {name} (return value {rv!r})")
        pid = int(pid)
    else:
        with log.open("ab") as f:
            pid = subprocess.Popen(cmd, cwd=REPO_ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                   env={**os.environ, **ENV}, start_new_session=True, close_fds=True).pid
    rec = {"name": name, "pid": pid, "created": _creation(pid), "cmd": cmd, "log": str(log.relative_to(REPO_ROOT)),
           "started_utc": datetime.now(timezone.utc).isoformat()}
    (d / "launch.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def stop(name: str, runs: Path = RUNS) -> dict:
    rec = json.loads((runs / name / "launch.json").read_text(encoding="utf-8"))
    if not alive(rec):
        return {**rec, "stopped": False, "reason": "not running"}
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(rec["pid"]), "/T", "/F"], capture_output=True, timeout=120)
    else:
        os.killpg(rec["pid"], 15)
    return {**rec, "stopped": True}


def status(name: str | None = None, runs: Path = RUNS) -> list[dict]:
    out = []
    for f in sorted(runs.glob(f"{name or '*'}/launch.json")) if runs.exists() else []:
        rec = json.loads(f.read_text(encoding="utf-8"))
        log = REPO_ROOT / rec["log"]
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-1:] if log.exists() else []
        out.append({**rec, "alive": alive(rec), "log_tail": tail[0][-200:] if tail else ""})
    return out


def main() -> None:
    argv = sys.argv[1:]
    cmd = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["start", "status", "stop"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    if a.command == "start":
        if not a.name or not cmd:
            raise SystemExit("start needs --name and a command after --")
        print(json.dumps(start(a.name, cmd)))
    elif a.command == "stop":
        if not a.name:
            raise SystemExit("stop needs --name")
        print(json.dumps(stop(a.name)))
    else:
        for rec in status(a.name):
            print(json.dumps(rec))


if __name__ == "__main__":
    main()
