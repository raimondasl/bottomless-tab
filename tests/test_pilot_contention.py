"""analysis/pilot_contention.py on synthetic inputs, with the expected values worked out by hand: command
classification, interval extraction from a synthetic transcript (foreground, background with a completion notice,
background without one, a "stopped" notice, a TaskStop, a call with no result, an agent's foreground call moved to the
background after its time limit, a poll, excluded commands, detached launches, a denied call, a forked agent's
duplicate, a torn last line, --since on every count), the user folder scrubbed from paths, overlap arithmetic, the
Mantel-Haenszel estimates and the excess on a two-stratum example, bootstrap percentiles with infinite and undefined
replicates, the reading without polls, and a summary on synthetic records. No real transcript, raw record or
committed result is read, and nothing is written outside tmp_path.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from analysis import pilot_contention as pc

T0 = datetime(2026, 10, 10, 0, 0, tzinfo=timezone.utc)
GIT = {"git_commit": "test", "git_dirty": False}


def ts(s: float) -> str:
    """A transcript timestamp T0 + s seconds, as Claude Code writes it (milliseconds, Z)."""
    return (T0 + timedelta(seconds=s)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def at(s: float) -> str:
    """T0 + s seconds as the module writes it."""
    return pc.iso((T0 + timedelta(seconds=s)).timestamp())


# ---------------------------------------------------------------------------------------------- transcript lines
def use(t, tid, cmd, name="Bash", bg=False, timeout=None):
    inp = {"command": cmd, "description": "test"}
    if bg:
        inp["run_in_background"] = True
    if timeout is not None:
        inp["timeout"] = timeout
    return {"type": "assistant", "timestamp": ts(t),
            "message": {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp}]}}


def result(t, tid, text, is_error=False, task=None):
    d = {"type": "user", "timestamp": ts(t),
         "message": {"role": "user", "content": [{"tool_use_id": tid, "type": "tool_result", "content": text,
                                                  "is_error": is_error}]}}
    if task:
        d["toolUseResult"] = {"stdout": "", "stderr": "", "backgroundTaskId": task}
    return d


def started(task):
    return (f"Command running in background with ID: {task}. Output is being written to: "
            f"C:\\Users\\someone\\AppData\\Local\\Temp\\tasks\\{task}.output. You will be notified when it completes.")


def moved(task, limit=120):
    """A foreground call's result after it ran past its own time limit and was moved to the background."""
    return (f"Command did not complete within its {limit}s timeout and was moved to the background (ID: {task}). "
            f"Output is being written to: C:\\Users\\someone\\AppData\\Local\\Temp\\tasks\\{task}.output.")


def notice(task, tid, status):
    return (f"<task-notification>\n<task-id>{task}</task-id>\n<tool-use-id>{tid}</tool-use-id>\n"
            f"<output-file>C:\\x\\{task}.output</output-file>\n<status>{status}</status>\n"
            f"<summary>Background command \"x\" {status}</summary>\n</task-notification>")


def queued(t, text):
    return {"type": "queue-operation", "operation": "enqueue", "timestamp": ts(t), "content": text}


def user_text(t, text):
    return {"type": "user", "timestamp": ts(t), "message": {"role": "user", "content": text}}


def stop(t, task):
    return {"type": "assistant", "timestamp": ts(t), "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": f"toolu_stop_{task}", "name": "TaskStop", "input": {"task_id": task}}]}}


def write_jsonl(path, lines, torn=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("".join(json.dumps(x) + "\n" for x in lines) + torn).encode("utf-8"))


def strings(o):
    """Every string value in a parsed JSON object."""
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


# ------------------------------------------------------------------------------------------------ classification
@pytest.mark.parametrize("command, shell, expected", [
    ("cd /c/x && timeout 600 uv run pytest -q tests/a.py 2>&1 | tail -3", "bash", ("compute", "pytest")),
    ("uv run --no-sync python -m pytest -q", "bash", ("compute", "pytest")),
    ("PYTHONIOENCODING=utf-8 uv run python analysis/x.py --run-id r", "bash", ("compute", "script")),
    ("uv run python - <<'EOF'\nimport subprocess\nsubprocess.run(['pytest'])\nEOF", "bash", ("compute", "script")),
    ("cat > f.py <<'EOF'\nuv run pytest\nEOF\ngit status", "bash", (None, None)),
    ("git status && ls -la && grep -n 'uv run pytest' x.md", "bash", (None, None)),
    ('echo "run uv run pytest; later"', "bash", (None, None)),
    ("docker ps --format x; docker stats --no-stream", "bash", (None, None)),
    ("docker container inspect abc; docker image inspect def; docker container ls -a", "bash", (None, None)),
    ("docker build -t x . && docker run --rm x", "bash", ("compute", "docker")),  # only ps/stats/inspect are reads
    ("docker --context n exec c python -c 1", "bash", ("compute", "docker")),
    ("uv run python -m bottomless.detach start --name loops-pilot -- uv run python -m harness.runner run --config c",
     "bash", ("detached_launch", None)),
    ("uv run python -m harness.runner budget --run-id r", "bash", ("pilot", None)),
    ("timeout 900 uv run python -m harness.runner run --config x", "bash", ("pilot", None)),
    # polls count, as the approved rule says, and carry kind poll for the reading without them
    ("until ! uv run python -m bottomless.detach status 2>/dev/null | grep -q alive; do sleep 20; done; tail -1 f",
     "bash", ("compute", "poll")),
    ("uv run python -m bottomless.refhpo status --run-id r", "bash", ("compute", "poll")),
    ("uv run python -m bottomless.detach stop --name x", "bash", ("compute", "poll")),
    ("uv run python -m harness.runner status --run-id r", "bash", ("compute", "poll")),
    ("uv run python -m harness.runner stop --run-id r", "bash", ("compute", "poll")),
    ("uv run python -m bottomless.detach start --name x -- uv run x && uv run python -m bottomless.detach status",
     "bash", ("compute", "poll")),
    ("uv run python -m bottomless.refhpo status && uv run pytest -q", "bash", ("compute", "pytest")),
    ("uv run python -m bottomless.detach start --name x -- uv run pytest && uv run pytest -q tests/b.py", "bash",
     ("compute", "pytest")),
    ("(Get-Process -Id $PID).PriorityClass = 'Idle'; Set-Location C:\\Users\\x; uv run pytest -q tests/b.py 2>&1 | "
     "Select-Object -Last 15", "powershell", ("compute", "pytest")),
    (r'$py = "C:\x\.venv\Scripts\python.exe"; & $py analysis\y.py', "powershell", ("compute", "script")),
    (r'$py="C:\x\.venv\Scripts\python.exe"; & $py analysis\y.py', "powershell", ("compute", "script")),
    (r'$py ="C:\x\python.exe"; & $py -m pytest -q', "powershell", ("compute", "pytest")),
    ("(uv run pytest)", "bash", ("compute", "pytest")),  # a subshell's ) is not part of the program name
    ("(cd x && uv run python -m pytest)", "bash", ("compute", "pytest")),
    ("(uv run python -m bottomless.refhpo status)", "bash", ("compute", "poll")),
    ("Get-Process | Where-Object { $_.ProcessName -match 'python|pytest' } | Format-Table", "powershell",
     (None, None)),
    ("N=$(uv run python -c 'print(1)'); echo $N", "bash", ("compute", "script")),
    ("bash -c 'uv run pytest -q'", "bash", ("compute", "pytest")),
    ("powershell -NoProfile -ExecutionPolicy Bypass -File C:/x/memwatch.ps1", "bash", (None, None)),
    ("for f in a b; do uv run python $f.py; done", "bash", ("compute", "script")),
    ("uvx ruff check analysis", "bash", ("compute", "script")),
    ("uv sync && uv lock", "bash", (None, None)),
    ("# uv run pytest; later\ngit log", "bash", (None, None)),
    ('PY=.venv/Scripts/python.exe; "$PY" -m pytest -q', "bash", ("compute", "pytest")),
    ("cd /c/x && uv run python -m py_compile analysis/pilot_contention.py", "bash", ("compute", "script")),
])
def test_commands_are_classified_by_the_programs_they_run(command, shell, expected):
    assert pc.classify_command(command, shell) == expected


def test_segments_split_outside_quotes_and_substitutions_follow():
    assert pc.split_segments("a && b | c; d & e 2>&1", "bash") == ["a", "b", "c", "d", "e 2>&1"]
    assert pc.split_segments("echo $(uv run pytest) `python x.py`", "bash") == [
        "echo $(uv run pytest) `python x.py`", "uv run pytest", "python x.py"]
    assert pc.split_segments("echo 'a; b' \"c | d\"", "bash") == ["echo 'a; b' \"c | d\""]


# ------------------------------------------------------------------------------------------ interval extraction
CMD_A = "cd /x && uv run pytest -q tests/a.py"
CMD_B = "uv run python analysis/foo.py --run-id r"
CMD_C = "uv run pytest -q tests/c.py"
CMD_E = "uv run python -m bottomless.detach start --name loops-pilot -- uv run python -m harness.runner run --config c"
CMD_G = "until ! uv run python -m bottomless.detach status 2>/dev/null | grep -q alive; do sleep 20; done"
CMD_H = ("(Get-Process -Id $PID).PriorityClass = 'Idle'; Set-Location C:\\work; uv run pytest -q tests/h.py 2>&1 | "
         "Select-Object -Last 15")

MAIN = [
    use(0, "toolu_A", CMD_A), result(60, "toolu_A", "3 passed"),  # foreground pytest
    use(100, "toolu_B", CMD_B, bg=True), result(101, "toolu_B", started("bk1"), task="bk1"),  # background script
    queued(400, notice("bk1", "toolu_B", "completed")), user_text(401, notice("bk1", "toolu_B", "completed")),
    use(500, "toolu_C", CMD_C, bg=True), result(501, "toolu_C", started("bk2")),  # background, no notice: capped
    use(600, "toolu_D", "git status && ls"), result(601, "toolu_D", "clean"),  # not compute
    use(700, "toolu_E", CMD_E), result(702, "toolu_E", "started"),  # a detached launch
    use(800, "toolu_F", "uv run python -m harness.runner budget --run-id r"), result(805, "toolu_F", "ok"),  # pilot
    use(900, "toolu_G", CMD_G, bg=True), result(901, "toolu_G", started("bk9"), task="bk9"),  # a poll: kind poll
    use(1000, "toolu_H", CMD_H, name="PowerShell"), result(1090, "toolu_H", "1 passed"),
    use(1100, "toolu_I", "uv run python analysis/denied.py"),
    result(1101, "toolu_I", "Error: Permission for this action was denied by the Claude Code auto mode classifier.",
           is_error=True),
    use(1200, "toolu_J", "uv run python analysis/j.py", bg=True), result(1201, "toolu_J", started("bk3"), task="bk3"),
    use(1300, "toolu_K", "uv run python analysis/k.py", bg=True), result(1301, "toolu_K", started("bk4"), task="bk4"),
    stop(1400, "bk4"),
    use(1500, "toolu_L", "uv run python analysis/l.py", timeout=300000),  # no result logged
    use(4000, "toolu_M", "grep -n task-id notes.txt"),
    result(4001, "toolu_M", "quoted: " + notice("bk1", "toolu_B", "stopped")),  # a later quote: not the end
    user_text(5000, notice("bk3", "toolu_J", "stopped")),  # the session ended first: capped at 30 minutes
]
TORN = '{"type": "assistant", "timest'
AGENT = [
    use(0, "toolu_A", CMD_A), result(60, "toolu_A", "3 passed"),  # a forked agent's copy of the main session's call
    use(200, "toolu_S", "timeout 600 uv run pytest -q tests/x.py"), result(260, "toolu_S", "1 passed"),
    # a foreground call past its 120 s limit, moved to the background (an agent's line has no toolUseResult): it ends
    # at its completion notice, not at the result
    use(300, "toolu_T", "uv run pytest -q tests/t.py"), result(420, "toolu_T", moved("bk7")),
    user_text(700, notice("bk7", "toolu_T", "completed")),
]
EXPECTED = [  # start, end, source, kind, capped, background, end basis
    (0, 60, "main", "pytest", False, False, "result"),
    (100, 400, "main", "script", False, True, "notification"),
    (200, 260, "subagent", "pytest", False, False, "result"),
    (300, 700, "subagent", "pytest", False, True, "notification"),
    (500, 2300, "main", "pytest", True, True, "cap"),  # 500 + 30 min
    (900, 2700, "main", "poll", True, True, "cap"),  # a poll with no notice: 900 + 30 min
    (1000, 1090, "main", "pytest", False, False, "result"),
    (1200, 3000, "main", "script", True, True, "cap"),  # min(the "stopped" notice at 5000, 1200 + 30 min)
    (1300, 1400, "main", "script", False, True, "task_stop"),
    (1500, 1800, "main", "script", True, False, "no_result"),  # its own 300 s limit
]


@pytest.fixture
def transcripts(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "HOME", str(tmp_path))
    main = tmp_path / "projects" / "sess.jsonl"
    sub = tmp_path / "projects" / "sess" / "subagents"
    write_jsonl(main, MAIN, TORN)
    write_jsonl(sub / "workflows" / "wf_1" / "agent-a1.jsonl", AGENT)
    (sub / "workflows" / "wf_1" / "agent-a1.meta.json").write_text("{}", encoding="utf-8")
    return main, sub


def rows_of(out):
    return [json.loads(x) for x in (out / "intervals.jsonl").read_text(encoding="utf-8").splitlines()]


def test_intervals_from_a_synthetic_transcript(tmp_path, transcripts):
    main, sub = transcripts
    out = tmp_path / "out" / "contention-test"
    meta = pc.record(main, sub, out, git=GIT)
    rows = rows_of(out)
    got = [(r["start_utc"], r["end_utc"], r["source"], r["kind"], r["capped"], r["background"], r["end_basis"])
           for r in rows]
    assert got == [(at(s), at(e), src, k, c, b, basis) for s, e, src, k, c, b, basis in EXPECTED]
    assert rows[0]["command_sha256"] == hashlib.sha256(CMD_A.encode("utf-8")).hexdigest()
    text = (out / "intervals.jsonl").read_text(encoding="utf-8")
    assert "tests/a.py" not in text and "analysis/foo.py" not in text  # hashes, never the command text
    rec = meta["record"]
    assert rec["intervals"] == 10
    assert rec["excluded"] == {"detached_launch": 1, "pilot": 1, "denied": 1}
    assert rec["not_compute"] == 2  # git status && ls, grep
    assert rec["duplicate_calls"] == 1
    assert rec["capped"] == 4
    assert rec["poll_intervals"] == 1
    assert rec["by_source_kind"] == {"main/poll": 1, "main/pytest": 3, "main/script": 4, "subagent/pytest": 2}
    assert rec["end_basis"] == {"cap": 3, "no_result": 1, "notification": 2, "result": 3, "task_stop": 1}
    assert rec["coverage_start_utc"] == at(0) and rec["coverage_end_utc"] == at(5000)
    assert rec["intervals_sha256"] == hashlib.sha256((out / "intervals.jsonl").read_bytes()).hexdigest()
    files = rec["transcripts"]
    assert [f["source"] for f in files] == ["main", "subagent"]  # the agent's meta.json is not a transcript
    assert files[0]["unparsed_lines"] == 1 and files[0]["shell_calls"] == 13 and files[1]["shell_calls"] == 3
    assert files[0]["sha256"] == hashlib.sha256(main.read_bytes()).hexdigest()
    assert files[0]["bytes"] == len(main.read_bytes())
    assert all(f["path"].startswith("~") for f in files)
    meta_read = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert not any(str(tmp_path) in s for s in strings(meta_read))  # the user folder is written as ~


def test_since_drops_calls_that_ended_before_it(tmp_path, transcripts):
    main, sub = transcripts
    out = tmp_path / "out" / "contention-since"
    meta = pc.record(main, sub, out, since=(T0 + timedelta(seconds=1000)).timestamp(), git=GIT)
    assert [r["start_utc"] for r in rows_of(out)] == [at(s) for s in (500, 900, 1000, 1200, 1300, 1500)]
    rec = meta["record"]
    # every count covers the same window as the intervals: A, B, D (git), E (launch), F (pilot), S and T ended before
    assert rec["ended_before_since"] == 7
    assert rec["excluded"] == {"detached_launch": 0, "pilot": 0, "denied": 1}  # the denied call ended at 1101
    assert rec["not_compute"] == 1  # the grep, at 4001
    assert rec["coverage_start_utc"] == at(1000)


def test_background_results_are_recognised():
    assert pc.BG_RE.match(started("bk1")).group(1) == "bk1"
    assert pc.BG_RE.match(moved("bk7", 600)).group(1) == "bk7"
    assert pc.BG_RE.match("3 passed") is None
    assert pc.BG_RE.match("grep: " + started("bk1")) is None  # only at the start of a result


def test_the_user_folder_is_scrubbed_in_every_form(monkeypatch):
    monkeypatch.setattr(pc, "HOME", r"C:\Users\someone")
    assert pc.scrub(r"C:\Users\someone\.claude\projects\C--Users-someone-bottomless\s.jsonl") == \
        r"~\.claude\projects\~-bottomless\s.jsonl"  # also Claude Code's project-folder form of the path
    assert pc.scrub("/c/Users/someone/bottomless/results/raw") == "~/bottomless/results/raw"  # Git Bash form
    assert pc.scrub(r"\c\Users\someone\bottomless") == r"~\bottomless"  # that form as Path() prints it on Windows
    assert pc.scrub("c:/users/SOMEONE/x") == "~/x"  # case ignored
    assert pc.scrub("D:/other/place-C") == "D:/other/place-C"
    monkeypatch.setattr(pc, "HOME", "/")
    assert pc.scrub("a-b/c") == "a-b/c"  # a home without letters is not replaced


def test_record_runs_once(tmp_path, transcripts):
    main, sub = transcripts
    out = tmp_path / "out" / "contention-once"
    pc.record(main, sub, out, git=GIT)
    with pytest.raises(SystemExit):
        pc.record(main, sub, out, git=GIT)
    pc.record(main, sub, out, force=True, git=GIT)


# ------------------------------------------------------------------------------------------------------- overlap
def test_union_and_overlap():
    m = pc.union([(0, 10), (5, 15), (20, 30), (30, 35), (40, 40)])
    assert m == [(0, 15), (20, 35)]  # overlapping and touching pairs merge; an empty one is dropped
    assert pc.overlap(m, 10, 25) == pytest.approx(10.0)  # 5 + 5
    assert pc.overlap(m, 15, 20) == 0.0
    assert pc.overlap(m, 36, 50) == 0.0
    assert pc.overlap(m, -5, 100) == pytest.approx(30.0)
    assert pc.overlap(m, 10, 10) == 0.0
    assert pc.overlap([], 0, 10) == 0.0


def test_timestamps_round_trip():
    assert pc.parse_ts("2026-10-10T00:01:00.000Z") == (T0 + timedelta(minutes=1)).timestamp()
    assert pc.parse_ts("2026-10-10T00:01:00") == (T0 + timedelta(minutes=1)).timestamp()  # naive read as UTC
    assert pc.parse_ts(None) is None and pc.parse_ts("not a time") is None
    assert at(60) == "2026-10-10T00:01:00.000+00:00"


# ------------------------------------------------------------------------------------------------ Mantel-Haenszel
# stratum 1: busy 2 of 4 time out, quiet 1 of 6; stratum 2: busy 3 of 4, quiet 2 of 6 (a, b, c, d)
TWO = [[2, 2, 1, 5], [3, 1, 2, 4]]


def test_mh_odds_ratio_and_rbg_variance_by_hand():
    est = pc.mh_estimates(TWO)
    # R_i = a d / n = 1.0, 1.2; S_i = b c / n = 0.2, 0.2: OR = 2.2 / 0.4
    assert est["odds_ratio"] == pytest.approx(5.5)
    # P_i = 0.7, Q_i = 0.3 in both: 1.54 / (2 x 2.2^2) + 0.94 / (2 x 2.2 x 0.4) + 0.12 / (2 x 0.4^2)
    #  = 7/44 + 47/88 + 3/8 = 47/44
    assert est["log_or_var"] == pytest.approx(47 / 44)
    se = math.sqrt(47 / 44)
    assert est["or_lo"] == pytest.approx(5.5 * math.exp(-pc.Z95 * se))
    assert est["or_hi"] == pytest.approx(5.5 * math.exp(pc.Z95 * se))
    assert (est["strata"], est["informative"]) == (2, 2)
    assert (est["busy_events"], est["busy_n"], est["quiet_events"], est["quiet_n"]) == (5, 8, 3, 12)


def test_mh_risk_difference_and_sato_variance_by_hand():
    est = pc.mh_estimates(TWO)
    # weights n1 n0 / n = 2.4 each; numerator (2 x 6 - 1 x 4)/10 + (3 x 6 - 2 x 4)/10 = 1.8: RD = 1.8 / 4.8
    assert est["rd"] == pytest.approx(0.375)
    # Sato: P_k = (16 c - 36 a + 24)/100 = -0.32, -0.52; Q_k = (a (6 - c) + c (4 - a))/20 = 0.6, 0.7;
    # var = (0.375 x -0.84 + 1.3) / 4.8^2 = 0.985 / 23.04
    assert est["rd_var"] == pytest.approx(0.985 / 23.04)
    assert est["rd_lo"] == pytest.approx(0.375 - pc.Z95 * math.sqrt(0.985 / 23.04))
    # one stratum (busy 1 of 2, quiet 1 of 4): Sato's variance is the Wald one, 0.5 x 0.5 / 2 + 0.25 x 0.75 / 4
    one = pc.mh_estimates([[1, 1, 1, 3]])
    assert one["rd"] == pytest.approx(0.25)
    assert one["rd_var"] == pytest.approx(11 / 64)


def test_excess_events_by_hand():
    est = pc.mh_estimates(TWO)
    # expected at the quiet rate: 4 x 1/6 + 4 x 2/6 = 2; observed 2 + 3 = 5
    assert est["observed"] == pytest.approx(5.0) and est["expected"] == pytest.approx(2.0)
    assert est["excess"] == pytest.approx(3.0)
    # n1 p1 (1 - p1) + n1^2 p0 (1 - p0) / n0: (1 + 10/27) + (3/4 + 16/27)
    assert est["excess_var"] == pytest.approx(1.75 + 26 / 27)
    assert est["excess_lo"] == pytest.approx(3.0 - pc.Z95 * math.sqrt(1.75 + 26 / 27))
    assert (est["no_ref_busy"], est["no_ref_events"]) == (0, 0)


def test_strata_without_both_groups_change_nothing_but_the_counts():
    base = pc.mh_estimates(TWO)
    est = pc.mh_estimates(TWO + [[0, 0, 0, 0], [1, 2, 0, 0], [0, 0, 1, 3]])  # empty, busy only, quiet only
    for k in ("odds_ratio", "log_or_var", "rd", "rd_var", "observed", "expected", "excess", "excess_var"):
        assert est[k] == pytest.approx(base[k]), k
    assert (est["strata"], est["informative"]) == (4, 2)
    assert (est["no_ref_busy"], est["no_ref_events"]) == (3, 1)  # the busy-only stratum has no quiet reference
    assert (est["busy_n"], est["busy_events"]) == (11, 6)


def test_degenerate_tables():
    assert pc.mh_estimates([[1, 0, 0, 1]])["odds_ratio"] == math.inf
    assert pc.mh_estimates([[1, 0, 0, 1]])["or_lo"] is None
    assert pc.mh_estimates([[0, 1, 1, 0]])["odds_ratio"] == 0.0
    e = pc.mh_estimates([])
    assert e["odds_ratio"] is None and e["rd"] is None and e["excess"] == 0.0


def test_bootstrap_pieces():
    W = pc.boot_weights(["a", "a", "b"], reps=50, seed=1)
    assert (W[:, :2].sum(axis=1) == 2).all() and (W[:, 2] == 1).all()  # resampled within each group
    assert (W == pc.boot_weights(["a", "a", "b"], reps=50, seed=1)).all()
    M = pc.loop_vectors([[TWO[0]], [TWO[1]]])
    b = pc.boot_estimates(M, np.ones((1, 2)))  # one replicate holding each loop once: the point estimates
    assert b["odds_ratio"][:2] == pytest.approx((5.5, 5.5))
    assert b["rd"][:2] == pytest.approx((0.375, 0.375))
    assert b["excess"][:2] == pytest.approx((3.0, 3.0))
    # NaN (0/0) is left out and counted; +inf (S = 0: no busy non-event with a quiet event) is kept and ranked last
    assert pc.pct_ci([1.0, 2.0, math.inf, math.nan]) == (pytest.approx(1.05), math.inf, 1, 1)
    assert pc.pct_ci([math.inf] * 3) == (math.inf, math.inf, 0, 3)
    assert pc.pct_ci([math.nan, math.nan]) == (None, None, 2, 0)
    vals = [3.0, 1.0, 2.0, 5.0, 4.0, 0.5]  # finite values: numpy's default (linear) percentiles
    lo, hi, undef, inf = pc.pct_ci(vals)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(vals, [2.5, 97.5]))) and (undef, inf) == (0, 0)
    W2 = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])  # S > 0 in every replicate: nothing infinite or undefined
    assert pc.boot_estimates(M, W2)["odds_ratio"][2:] == (0, 0)
    M_inf = pc.loop_vectors([[[1, 0, 0, 1]], [[2, 2, 1, 5]]])  # loop 0 alone has R > 0 and S = 0: an infinite OR
    b = pc.boot_estimates(M_inf, np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 2.0]]))["odds_ratio"]
    assert (b[1], b[2], b[3]) == (math.inf, 0, 1)  # the infinite replicate sets the upper end, not left out


# ------------------------------------------------------------------------------------------------------- summary
RUN = "pilot-test"
L1, L2 = "pilot-pool-001-d0-n200-F1-D1-K100-luna-flex", "pilot-pool-002-d0-n2000-F1-D1-K100-luna-flex"


def prop(loop, n, a, k, created, committed, status="valid", kind=None, train=50.0, predict=100.0, api=100.0,
         tries=1):
    stage = None if status == "valid" else ("reply" if kind == "syntax_error" else
                                            "train" if kind.startswith("train") else "predict")
    return {"run_id": RUN, "loop_id": loop, "n_val": n, "K": 100, "a": a, "t": None, "k": k,
            "created_utc": (T0 + timedelta(seconds=created)).isoformat(),
            "committed_utc": (T0 + timedelta(seconds=committed)).isoformat(),
            "api_seconds": api, "slot_wait_seconds": 0.0 if train is not None else None,
            "train_seconds": train, "predict_seconds": predict, "status": status, "failure_kind": kind,
            "failure_stage": stage, "predict_timeout_s": 300.0 if predict is not None else None, "stage_reached": None,
            "tries": tries}


L1_RECS = [  # one interval, [1000, 3000]; phase = [created + 100, committed]
    prop(L1, 200, 0, 0, 0, 0, api=0.0),  # the starter: not an attempt
    prop(L1, 200, 1, 1, 0, 400),  # [100, 400]: quiet
    prop(L1, 200, 2, 1, 900, 1500, "failed", "predict_timeout", predict=300.5, tries=2),  # [1000, 1500]: busy
    prop(L1, 200, 3, 1, 1500, 2100, "failed", "predict_timeout", predict=300.5),  # [1600, 2100]: busy
    prop(L1, 200, 4, 2, 2900, 3500),  # [3000, 3500]: touches the interval's end, quiet
    prop(L1, 200, 5, 2, 2600, 3300, "failed", "train_timeout", predict=None),  # [2700, 3300]: share 0.5, busy
    prop(L1, 200, 6, 2, 4000, 4100, "failed", "syntax_error", train=None, predict=None),  # no container
    prop(L1, 200, 7, 3, 19000, 21000),  # committed after the transcripts' end (20001)
]
L2_RECS = [
    prop(L2, 2000, 0, 0, 0, 0, api=0.0),
    prop(L2, 2000, 1, 1, 1000, 1600),  # [1100, 1600]: busy
    prop(L2, 2000, 2, 1, 5000, 5600, "failed", "predict_timeout", predict=300.5),  # quiet
    prop(L2, 2000, 3, 2, 6000, 6600),  # quiet
]
SUM_LINES = [
    use(0, "toolu_ls", "ls"), result(1, "toolu_ls", "x"),
    use(1000, "toolu_P", "uv run pytest -q tests/p.py"), result(3000, "toolu_P", "ok"),
    use(20000, "toolu_Q", "git status"), result(20001, "toolu_Q", "clean"),
]


@pytest.fixture
def summarised(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "HOME", str(tmp_path))
    main = tmp_path / "projects" / "s.jsonl"
    write_jsonl(main, SUM_LINES)
    out = tmp_path / "results" / "contention" / "contention-test"
    pc.record(main, None, out, git=GIT)
    raw = tmp_path / "raw"
    write_jsonl(raw / "loops" / RUN / "loops" / L1 / "proposals.jsonl", L1_RECS)
    write_jsonl(raw / "loops" / RUN / "loops" / L2 / "proposals.jsonl", L2_RECS)
    text = pc.summarise(out, raw, RUN, git=GIT)
    return out, raw, text


def test_attempts_csv_rows(summarised):
    out, _, _ = summarised
    rows = {(r["loop_id"], r["a"]): r for r in csv.DictReader(io.StringIO((out / "attempts.csv").read_text("utf-8")))}
    assert len(rows) == 9  # a >= 1, the attempt committed after the transcripts' end left out
    assert (L1, "7") not in rows
    r = rows[(L1, "5")]
    assert (r["overlap_seconds"], r["overlap_share"], r["busy"], r["any_overlap"], r["outcome"], r["tercile"]) == \
        ("300.000", "0.5000", "1", "1", "train_timeout", "3")
    r = rows[(L1, "4")]
    assert (r["overlap_seconds"], r["busy"], r["any_overlap"], r["tercile"]) == ("0.000", "0", "0", "2")
    r = rows[(L1, "6")]
    assert (r["excluded"], r["busy"], r["overlap_seconds"], r["outcome"]) == \
        ("no container (the reply failed before training)", "", "", "syntax_error")
    r = rows[(L2, "1")]
    assert (r["overlap_seconds"], r["overlap_share"], r["busy"], r["tercile"]) == ("500.000", "1.0000", "1", "1")
    r = rows[(L1, "1")]
    assert (r["phase_start_utc"], r["phase_seconds"], r["busy"], r["tercile"]) == (at(100), "300.000", "0", "1")
    r = rows[(L1, "2")]  # no poll intervals here: the reading without polls is the same
    assert (r["tries"], r["busy"], r["busy_no_polls"], r["overlap_nopoll_seconds"]) == ("2", "1", "1", "500.000")


def test_summary_numbers(summarised, tmp_path):
    out, _, text = summarised
    # busy: L1 a2, a3, a5 and L2 a1; predict time-outs among them a2, a3. quiet: L1 a1, a4, L2 a2, a3; L2 a2 timed out
    assert "2/4 (50.0%) of busy attempts against 1/4 (25.0%) of quiet ones" in text
    assert "| predict time-out | busy (overlap >= 50%) | 2/4 (50.0%) | 1/4 (25.0%) |" in text
    assert "| train time-out | busy (overlap >= 50%) | 1/4 (25.0%) | 0/4 (0.0%) |" in text
    assert "| any failure | busy (overlap >= 50%) | 3/4 (75.0%) | 1/4 (25.0%) |" in text
    # strata: L1 {a1 q, a2 B+} {a3 B+, a4 q} {a5 B}; L2 {a1 B} {a2 q+} {a3 q}: only the first two have both, and in
    # them every busy attempt timed out and no quiet one did, so the odds ratio is inf and the risk difference +100 pp
    # one loop per n, so every bootstrap replicate is the point estimate: all 2,000 odds ratios are inf, kept
    assert "| predict time-out | busy (overlap >= 50%) | 6 (2) | inf (n/a) | inf to inf (2000 infinite) | " \
           "+100.0 pp (+100.0 to +100.0 pp) |" in text
    # excess: 2 observed, 0 expected (the quiet rate is 0 in both strata with a reference); 2 busy attempts (L1 a5,
    # L2 a1) have no quiet reference; both strata with a reference have a busy rate of 1, so the Wald interval has
    # zero width
    assert "| predict time-out | busy (overlap >= 50%) | 2 | 0.0 | 2.0 (2.0 to 2.0) | 2.0 to 2.0 | 2 (0) | 2 of 2 |" \
        in text
    assert "With sparse strata the Wald interval is too narrow (anti-conservative)" in text
    # no poll intervals: the reading without polls equals the approved one
    assert "| predict time-out | busy, polls left out (not approved) | 2/4 (50.0%) | 1/4 (25.0%) |" in text
    assert "Busy attempts that are busy only because of polls: 0 of 4." in text
    assert "analysed attempts with tries > 1: 1;" in text
    assert "The exposure window depends on the outcome." in text
    assert "8 analysed in 2 loops" in text
    assert "| pool-001-d0-n200 | 200 | running | 6 (5) | 3 | 0.60 | 2/3 | 0/2 | 1/3 | 0/2 | 6 (5) | 3 | 0/2 |" in text
    assert "| pool-002-d0-n2000 | 2000 | running | 3 (3) | 1 | 0.33 | 0/1 | 1/2 | 0/1 | 0/2 | 3 (3) | 1 | 1/2 |" in text
    assert "| 2026-10-10 00:00 | 6 | 4 | 2 | 1 | 33.3 |" in text  # 2,000 s of the interval in the first hour
    assert "| 2026-10-10 01:00 | 2 | 0 | 1 | 0 | 0.0 |" in text
    assert "Claude's commands ran for 0.6 h of that span" in text
    assert "## 8. What this does not show" in text
    assert str(tmp_path) not in text
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    s = meta["summarise"]
    assert (s["analysed"], s["attempts_rows"], s["attempts_after_coverage_end"]) == (8, 9, 1)
    assert s["left_out"] == {"no container (the reply failed before training)": 1}
    assert meta["record"]["intervals"] == 1  # the record block is kept
    assert s["estimates"]["predict_timeout|busy"]["odds_ratio"] == "inf"


def test_a_rerun_is_byte_identical_while_the_pilot_appends(summarised):
    out, raw, _ = summarised
    first = {f: (out / f).read_bytes() for f in ("summary.md", "attempts.csv")}
    pf = raw / "loops" / RUN / "loops" / L1 / "proposals.jsonl"
    extra = json.dumps(prop(L1, 200, 8, 4, 25000, 30000)) + "\n" + '{"a": 9, "creat'  # a later record, a torn line
    pf.write_bytes(pf.read_bytes() + extra.encode("utf-8"))
    pc.summarise(out, raw, RUN, git=GIT)
    assert {f: (out / f).read_bytes() for f in first} == first
    assert b"\r\n" not in first["summary.md"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["summarise"]["attempts_after_coverage_end"] == 2 and meta["summarise"]["torn_lines_skipped"] == 1


def test_polls_count_and_only_the_sensitivity_reading_leaves_them_out():
    # the summary's interval [1000, 3000] again, but a poll: the approved reading counts it, busy_no_polls does not
    iv = [{"start_utc": at(1000), "end_utc": at(3000), "source": "main", "kind": "poll", "capped": False,
           "background": True, "end_basis": "notification", "command_sha256": "0" * 64}]
    cov = (T0.timestamp(), (T0 + timedelta(seconds=20001)).timestamp())
    A = pc.analyse(iv, {L1: L1_RECS, L2: L2_RECS}, cov)
    x = {(r["loop_id"], r["a"]): r for r in A.included}
    assert x[(L1, 2)]["busy"] and not x[(L1, 2)]["busy_no_polls"]
    assert x[(L1, 2)]["overlap_s"] == pytest.approx(500.0) and x[(L1, 2)]["overlap_nopoll_s"] == 0.0
    assert sum(r["busy"] for r in A.included) == 4 and not any(r["busy_no_polls"] for r in A.included)
    assert A.estimates[("predict_timeout", "busy")]["busy_events"] == 2
    E = A.estimates[("predict_timeout", "busy_no_polls")]
    assert (E["busy_n"], E["quiet_n"], E["quiet_events"], E["odds_ratio"]) == (0, 8, 3, None)
    assert E["boot"]["odds_ratio"] == (None, None, pc.BOOT_REPS, 0)  # every replicate 0/0: undefined


def test_changed_intervals_are_refused(summarised):
    out, raw, _ = summarised
    ivf = out / "intervals.jsonl"
    ivf.write_bytes(ivf.read_bytes() + b'{"start_utc": "x"}\n')
    with pytest.raises(SystemExit):
        pc.summarise(out, raw, RUN, git=GIT)
