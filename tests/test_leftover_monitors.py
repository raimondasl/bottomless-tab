"""analysis/leftover_monitors.py on synthetic transcripts and a synthetic Claude Code config folder, all under
tmp_path (the N100's review of #153, 2026-11-01, point 2, and item 1 (ii) on #67: "From now on, scripts and agents
that read the 285H's transcripts read tool inputs only, or stop at the sizes #153 recorded, so the count isn't read
again."). Pinned: only a transcript's recorded prefix is read (lines planted after the cap are never seen by
``capped``, ``leftovers``, ``extract`` or ``sessions_on_machine``, every open of it hands out exactly the recorded
bytes, in binary mode, and the system's file position under each open ends at the cap, so the process asked for no
byte past it, where a buffered read of the same size goes further); a changed, shorter or missing prefix, or a wrong
count of lines that parse, stops the run, and ``count`` then writes no summary, no local report and no meta.json
change; a transcript meta.json doesn't list is never opened, and ``extract`` and ``sessions_on_machine`` refuse it
unopened; slash, backslash, Git Bash and case spellings of one path give one key, end to end; set-aside copies of this
session's transcript are counted and not opened; files no session id names, other sessions' files (and their
set-aside copies) and ``history.jsonl`` are not opened, and the times given for them are their file times (each holds
records whose times would say the opposite); the retention sentence on both sides of midnight, for the period's start
and for the time of listing; ``count``'s refused and printed paths go through ``scrub``, and git's own output from
its check-ignore call is captured; a malformed or missing inputs time, in a window that isn't public among others, is
refused before any transcript is read, naming no value or label; any other error prints only ``<step>: failed
(<its type>)`` and exits 2; and summary.md's line on meta.json's ``extract`` entry appears only for an entry from
before item 1 (ii).

Every test first points the module's folders (``REPO_ROOT``, ``RECORD``, ``HOME``), ``Path.home``, %ProgramFiles%,
``git_info`` and ``subprocess`` at tmp_path or stand-ins (a subprocess call fails the test), and an autouse spy fails
any call it wraps on the real Claude Code config folder, ``~/.claude.json``, this checkout's results folder or the
machine's managed-settings folder, with the path given by position or by keyword, before the call is made. It wraps
``builtins.open``, ``io.open``, ``io.FileIO``, ``os.open``, ``os.stat``, ``os.lstat``, ``os.scandir`` and
``os.listdir``, and ``os.path.exists``, ``isfile``, ``isdir``, ``islink``, ``lexists``, ``isjunction`` and
``isdevdrive``, each patched on its module (on Windows ``exists``, ``isfile``, ``isdir``, ``islink`` and ``isdevdrive``
are C-level and don't go through ``os.stat``). pathlib's opens, stats, listings and globs and ``glob.glob`` go through
these in Python 3.12. Nothing else is caught, for example: ``DirEntry.stat()``, which isn't wrapped: a DirEntry for
something under a real folder comes only from ``os.scandir`` on that folder, which fails first, but the real folders'
own entries come from listing their parents, which isn't guarded, and their ``stat()`` uses that listing's cached data
and makes no further call; ``os.access``, ``os.readlink`` (and ``Path.readlink``), ``os.path.ismount`` (and
``Path.is_mount``, through ``nt._getvolumepathname``) and ``io.open_code``, which opens the file through ``_io``;
``os.path.realpath``, which asks the system through ``nt._getfinalpathname`` and ``nt.readlink``, so that
``Path.resolve`` (which the module calls) reaches the system through it, and only its closing ``stat`` fails the spy;
``os.mkdir``, ``os.unlink`` or other calls that change files or folders without opening them; ``shutil.copy2`` (through
``_winapi.CopyFile2``), ``sqlite3`` and ``ctypes``, which reach the system without the wrapped calls (the module uses
none of the three); and a function reached through ``nt`` or ``_io`` directly or through a name bound before the patch.
The spy knows the real folders by their usual spelling, after ``abspath`` and ``normcase``: a long-path or device-path
prefix (two backslashes then ``?`` or ``.``, ``GLOBALROOT`` included), the drive's administrative share on ``localhost``
(``C$``), an NTFS stream suffix (``::$DATA``), an 8.3 short name or a link to one of them is not recognised. That is why
the folders are redirected as well. No real transcript, record or setting is read, and nothing is written outside
tmp_path.
"""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import leftover_monitors as lm

# the real folders no test may reach, taken before any test redirects anything
_REAL = [os.path.normcase(os.path.abspath(p)) for p in (
    Path.home() / ".claude", Path.home() / ".claude.json", lm.REPO_ROOT / "results",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "ClaudeCode")]

SID = "0f0f0f0f-1111-2222-3333-444444444444"
OTHER = "abcdefab-5555-6666-7777-888888888888"
OTHER2 = "12345678-9abc-def0-1234-56789abcdef0"
T0 = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)


# ------------------------------------------------------------------------------------------------------------ the spy
def _os_pos(f) -> int:
    """The system's file position under ``f`` (through a text wrapper's buffer and a buffered reader's raw file): as
    nothing here seeks, how many bytes the process has asked the system for, read-ahead included."""
    for name in ("buffer", "raw"):
        f = getattr(f, name, f)
    return f.tell()


class _Counted:
    """A file opened for reading that counts what it hands out (bytes, or characters in text mode) and the furthest
    system file position under it after each read."""

    def __init__(self, f, tally: list, pos: list, i: int):
        self._f, self._tally, self._pos, self._i = f, tally, pos, i

    def _n(self, x):
        self._tally[self._i] += len(x)
        self._pos[self._i] = max(self._pos[self._i], _os_pos(self._f))
        return x

    def read(self, *a):
        return self._n(self._f.read(*a))

    def readline(self, *a):
        return self._n(self._f.readline(*a))

    def readlines(self, *a):
        rows = self._f.readlines(*a)
        self._tally[self._i] += sum(map(len, rows))
        self._pos[self._i] = max(self._pos[self._i], _os_pos(self._f))
        return rows

    def __iter__(self):
        return self

    def __next__(self):
        return self._n(next(self._f))

    def __enter__(self):
        self._f.__enter__()
        return self

    def __exit__(self, *a):
        return self._f.__exit__(*a)

    def __getattr__(self, name):
        return getattr(self._f, name)


class _Spy:
    """Every path opened in a test (with its mode), what each read-mode open handed out and how far the system file
    position under it went, and any attempt on a real folder, which fails at once, before the call it guards."""

    def __init__(self):
        self.opened, self.got, self.pos, self.reached = [], {}, {}, []

    def reset(self) -> None:
        self.opened.clear()
        self.got.clear()
        self.pos.clear()

    def key(self, p) -> str | None:
        if p is None or isinstance(p, int):
            return None
        q = os.path.normcase(os.path.abspath(os.fsdecode(p)))
        if any(q == r or q.startswith(r + os.sep) for r in _REAL):
            self.reached.append(q)
            raise AssertionError(f"a test reached a real folder: {q}")
        return q

    def modes(self, p) -> set[str]:
        k = os.path.normcase(os.path.abspath(p))
        return {m for q, m in self.opened if q == k}


def _refuse(*a, **k):
    raise AssertionError("no subprocess runs in these tests")


# opens the system is asked for under a folder in _WATCHED (set only by the test of the wrappers), from the
# interpreter's audit event, which comes before the open is made; the hook, installed once, otherwise does nothing
_WATCHED: list[str] = []
_AUDITED: list[str] = []


def _audit(event: str, args: tuple) -> None:
    if _WATCHED and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        q = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
        if any(q == w or q.startswith(w + os.sep) for w in _WATCHED):
            _AUDITED.append(q)


sys.addaudithook(_audit)


@contextmanager
def _guarded(f, calls: list):
    """While open, the call the spy's wrapper ``f`` guards (its closure's ``fn``, or ``real_open`` for open) records
    its arguments in ``calls`` instead of being made. ``io.FileIO``'s wrapper, a subclass, holds none and is left."""
    if isinstance(f, type):
        yield
        return
    names = f.__code__.co_freevars
    cell = f.__closure__[names.index("real_open" if "real_open" in names else "fn")]
    was, cell.cell_contents = cell.cell_contents, lambda *a, **k: calls.append((a, k))
    try:
        yield
    finally:
        cell.cell_contents = was


@pytest.fixture(autouse=True)
def spy(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    monkeypatch.setattr(lm, "REPO_ROOT", repo)
    monkeypatch.setattr(lm, "RECORD", repo / "results" / "contention" / "leftover-monitors-20261101")
    monkeypatch.setattr(lm, "HOME", str(tmp_path))
    monkeypatch.setattr(lm, "git_info", lambda: {"git_commit": "test", "git_dirty": False})
    monkeypatch.setattr(lm, "subprocess", SimpleNamespace(run=_refuse))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
    s = _Spy()
    real_open = builtins.open

    def spy_open(file, mode="r", *a, **k):
        q = s.key(file)
        f = real_open(file, mode, *a, **k)
        if q is None:
            return f
        s.opened.append((q, mode))
        if "r" in mode and "+" not in mode:
            tally, pos = s.got.setdefault(q, []), s.pos.setdefault(q, [])
            tally.append(0)
            pos.append(0)
            return _Counted(f, tally, pos, len(tally) - 1)
        return f

    def checked(fn):
        def run(*a, **k):
            for x in (*a, *k.values()):  # the path, by position or by keyword
                if isinstance(x, (str, bytes, os.PathLike)):
                    s.key(x)
            return fn(*a, **k)
        run.spied = True
        return run

    class SpiedFileIO(io.FileIO):
        """``io.FileIO`` whose construction checks the path before the file is opened (``__new__`` opens nothing); a
        subclass, so what it makes is still a FileIO."""
        spied = True

        def __init__(self, file, *a, **k):
            s.key(file)
            super().__init__(file, *a, **k)

    spy_open.spied = True
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(io, "open", spy_open)
    monkeypatch.setattr(io, "FileIO", SpiedFileIO)
    for name in ("stat", "lstat", "scandir", "listdir", "open"):
        monkeypatch.setattr(os, name, checked(getattr(os, name)))
    for name in ("exists", "isfile", "isdir", "islink", "lexists", "isjunction", "isdevdrive"):  # os.path is ntpath
        if hasattr(os.path, name):
            monkeypatch.setattr(os.path, name, checked(getattr(os.path, name)))
    yield s
    assert not s.reached


# ------------------------------------------------------------------------------------------------------------ fixtures
def stamp(s: float) -> str:
    """T0 + s seconds as Claude Code writes a record's time."""
    return (T0 + timedelta(seconds=s)).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def jsonl(rows) -> bytes:
    return b"".join((json.dumps(d) + "\n").encode() for d in rows)


def monitor(t, uid, cmd, timeout_ms=600000):
    return {"type": "assistant", "timestamp": stamp(t), "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": uid, "name": "Monitor", "input": {"command": cmd, "timeout_ms": timeout_ms}}]}}


def started(t, uid, task):
    return {"type": "user", "timestamp": stamp(t), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": uid, "content": f"Monitor started (task {task}). Events stream in."}]}}


def expired(t, task):
    return {"type": "user", "timestamp": stamp(t), "message": {"role": "user", "content": (
        f"<task-notification>\n<task-id>{task}</task-id>\n<summary>Monitor expired</summary>\n</task-notification>")}}


def call(t, tid, cmd):
    return {"type": "assistant", "timestamp": stamp(t), "message": {"role": "assistant", "content": [
        {"type": "tool_use", "id": tid, "name": "PowerShell", "input": {"command": cmd}}]}}


def result(t, tid, text):
    return {"type": "user", "timestamp": stamp(t), "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": tid, "content": [{"type": "text", "text": text}]}]}}


def session_rows(cwd: str) -> list[dict]:
    """The main transcript: its working folder, one leftover (a following tail pipe, expired at 400 s) and the three
    listings ``extract`` saves; the last record is at 521 s."""
    rows = [{"type": "user", "timestamp": stamp(0), "cwd": cwd, "sessionId": SID,
             "message": {"role": "user", "content": "start"}},
            monitor(10, "u1", "tail -f run.log | grep -E 'done|fail'"), started(11, "u1", "b1"), expired(400, "b1")]
    for i, (name, (tid, _)) in enumerate(lm.LISTINGS.items()):
        rows += [call(500 + 10 * i, tid, f"Get-Process # {name}"), result(501 + 10 * i, tid, f"listing {name}")]
    return rows


LAST = T0 + timedelta(seconds=521)
FIRST_LISTING = next(iter(lm.LISTINGS))
# after the cap: a second leftover, later records and a changed copy of the first listing
PLANTED = [monitor(5000, "u9", "tail -F late.log | grep x"), started(5001, "u9", "b9"), expired(6000, "b9"),
           result(6001, lm.LISTINGS[FIRST_LISTING][0], "PLANTED after the cap")]


def agent_rows(uid: str, task: str, log: str) -> list[dict]:
    """An agent's transcript: a following tail pipe with neither notice, so it is taken as killed at the agent's
    last record (300 s), before its 600 s limit."""
    return [{"type": "user", "timestamp": stamp(90), "isSidechain": True, "message": {"role": "user", "content": "go"}},
            monitor(100, uid, f"tail -F {log} | grep ok"), started(101, uid, task),
            {"type": "assistant", "timestamp": stamp(300),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "done"}]}}]


def layout(tmp_path: Path) -> tuple[Path, str]:
    """A Claude Code config folder at tmp_path/home/.claude (Path.home is tmp_path/home here), whose .claude.json
    lists the session's working folder and whose project folder holds the main transcript."""
    home = tmp_path / "home"
    cwd = str(tmp_path / "work" / "proj")
    proj = home / ".claude" / "projects" / "C--work-proj"
    proj.mkdir(parents=True)
    (home / ".claude.json").write_text(json.dumps({"projects": {cwd: {}}}), encoding="utf-8")
    main = proj / f"{SID}.jsonl"
    main.write_bytes(jsonl(session_rows(cwd)))
    return main, cwd


def subagent(main: Path, name: str, rows) -> Path:
    p = main.with_suffix("") / "subagents" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(jsonl(rows))
    return p


def _parses(b: bytes) -> bool:
    try:
        json.loads(b.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return False
    return True


def record(*paths: Path, extract: dict | None = None) -> list[dict]:
    """meta.json's count entry as count writes it: each transcript's scrubbed path, its size now, its SHA256 and the
    number of its lines that parse (and an extract entry, if given)."""
    rows = []
    for p in paths:
        b = p.read_bytes()
        rows.append({"path": lm.scrub(str(p)), "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                     "lines": sum(1 for x in b.split(b"\n") if _parses(x))})
    meta = {"count": {"utc": "2026-11-01T15:53:00+00:00", "transcripts_upto_utc": "2026-11-01T15:53:00+00:00",
                      "transcripts": rows}}
    if extract is not None:
        meta["extract"] = extract
    lm.RECORD.mkdir(parents=True, exist_ok=True)
    (lm.RECORD / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return rows


def key(p) -> str:
    return os.path.normcase(os.path.abspath(p))


# ------------------------------------------------------------------------------------------------------------ tests
def test_the_module_is_this_checkouts():
    """The shared venv's editable install points at the main checkout; these tests must exercise this one."""
    assert Path(lm.__file__).resolve().parents[1] == Path(__file__).resolve().parents[1]


def test_the_spy_refuses_the_real_folders_by_name(spy, tmp_path):
    """String checks only: nothing under the real folders is touched to show it."""
    for p in (os.path.join(_REAL[0], "projects", "x", f"{SID}.jsonl"), _REAL[0], _REAL[1],
              os.path.join(_REAL[2], "contention", "x", "meta.json")):
        with pytest.raises(AssertionError):
            spy.key(p)
    spy.reached.clear()
    assert spy.key(_REAL[0] + "-other") and spy.key(tmp_path / "home" / ".claude" / "x")


def test_each_wrapped_name_fails_the_spy_before_its_call(spy, tmp_path, monkeypatch):
    """Every name the docstring says the spy wraps, called on a file under a real folder with the path by position and
    by keyword, fails the spy before the call it guards. The real folder here is a stand-in under tmp_path added to
    ``_REAL``, and during each call the call the wrapper guards records being called instead (for ``io.FileIO``, whose
    wrapper is a subclass, the audit event of an open on the stand-in is watched instead), so a wrapper that made its
    call first fails the test and touches only tmp_path. Each name is first seen to be the spy's wrapper, so one left
    unwrapped fails the test without being called. Outside the stand-in, ``exists``, ``isfile``, ``isdir``, ``islink``,
    ``lexists``, ``os.open``, ``io.FileIO``, ``listdir`` and ``stat`` still work, and ``exists``, ``isdir``,
    ``os.open``, ``io.FileIO``, ``listdir`` and ``stat`` by keyword too."""
    real = tmp_path / "real"
    real.mkdir()
    p = str(real / f"{SID}.jsonl")
    Path(p).write_bytes(b"x\n")  # it exists, so a call made before the check would succeed
    monkeypatch.setitem(globals(), "_REAL", [*_REAL, key(real)])
    monkeypatch.setitem(globals(), "_WATCHED", [key(real)])
    monkeypatch.setitem(globals(), "_AUDITED", [])
    names = [(builtins, "open", "file"), (io, "open", "file"), (io, "FileIO", "file"), (os, "open", "path"),
             (os, "stat", "path"), (os, "lstat", "path"), (os, "scandir", "path"), (os, "listdir", "path")] + [
        (os.path, n, kw) for n, kw in (("exists", "path"), ("isfile", "path"), ("isdir", "s"), ("islink", "path"),
                                       ("lexists", "path"), ("isjunction", "path"), ("isdevdrive", "path"))
        if hasattr(os.path, n)]
    for mod, name, kw in names:
        f = getattr(mod, name)
        assert getattr(f, "spied", False), f"{mod.__name__}.{name} is not wrapped"
        flags = {"flags": os.O_RDONLY} if (mod, name) == (os, "open") else {}
        for a, k in (((p,), flags), ((), {kw: p, **flags})):
            called = []
            with _guarded(f, called), pytest.raises(AssertionError, match="a test reached a real folder"):
                f(*a, **k)
            assert not called and not _AUDITED and spy.reached == [key(p)], f"{mod.__name__}.{name}, {sorted(k)}"
            spy.reached.clear()
    ok = tmp_path / "ok"
    ok.mkdir()
    x = ok / "x.bin"
    x.write_bytes(b"x")
    checks = [os.path.exists(x), os.path.isfile(x), os.path.isdir(x), os.path.islink(x), os.path.lexists(x),
              os.path.isdir(ok), os.path.exists(path=x), os.path.isdir(s=ok)]
    assert checks == [True, True, False, False, True, True, True, True]
    os.close(os.open(x, os.O_RDONLY))
    os.close(os.open(path=x, flags=os.O_RDONLY))
    with io.FileIO(x) as g, io.FileIO(file=x) as h:
        assert isinstance(g, io.FileIO) and g.read() == h.read() == b"x"
    assert os.listdir(ok) == os.listdir(path=ok) == ["x.bin"] and os.stat(path=x).st_size == 1
    assert not spy.reached and not _AUDITED


def test_only_the_recorded_prefix_is_read(tmp_path, spy, capsys):
    main, cwd = layout(tmp_path)
    cap = record(main)[0]["bytes"]
    with open(main, "ab") as f:
        f.write(jsonl(PLANTED))
    spy.reset()
    reads = lm.recorded_reads()[0]
    rows = list(lm.capped(str(main), reads))
    assert len(rows) == len(session_rows(cwd)) and not any("PLANTED" in r or "late.log" in r for r, _ in rows)
    out, read, check, unread = lm.leftovers(str(main), reads)
    assert [(x["start"], x["kill"], x["source"]) for x in out] == [
        (T0 + timedelta(seconds=10), T0 + timedelta(seconds=400), "main")]
    assert [(r["bytes"], r["lines"]) for r in read] == [(cap, len(session_rows(cwd)))] and unread == 0
    this = next(t for t in lm.sessions_on_machine(str(main), reads)["transcripts"] if t["this"])
    assert (this["first"], this["last"]) == (T0, LAST)
    lm.extract(str(main))
    assert spy.modes(main) == {"rb"}  # never as text, so never line by line past the cap
    assert set(spy.got[key(main)]) == {cap}  # each of its opens handed out exactly the prefix
    assert set(spy.pos[key(main)]) == {cap}  # and asked the system for no byte past it (no read-ahead)
    saved = (lm.RECORD / FIRST_LISTING).read_text(encoding="utf-8")
    assert f"listing {FIRST_LISTING}" in saved and "PLANTED" not in saved
    assert json.loads((lm.RECORD / "meta.json").read_text(encoding="utf-8"))["extract"]["read_up_to_bytes"] == cap
    assert "saved 3 listings" in capsys.readouterr().out
    # the spy sees read-ahead: a buffered read of the same size hands out the prefix but asks for more
    spy.reset()
    with open(main, "rb") as f:
        assert len(f.read(cap)) == cap
    assert spy.got[key(main)] == [cap] and spy.pos[key(main)][0] > cap


@pytest.mark.parametrize("how", ["changed", "shorter", "lines", "missing"])
def test_a_changed_or_shorter_prefix_stops_the_run(monkeypatch, tmp_path, spy, how):
    main, cwd = layout(tmp_path)
    agent = subagent(main, "agent-a1.jsonl", agent_rows("ua1", "a1", "agent.log"))
    record(main, agent)
    inputs = inputs_file(tmp_path)
    monkeypatch.setattr(lm, "subprocess", git(0))  # count's check-ignore: both files in an ignored folder
    b = main.read_bytes()
    if how == "changed":  # the same size, one word changed inside the prefix
        i = b.index(b"run.log")
        main.write_bytes(b[:i] + b"RUN" + b[i + 3:])
    elif how == "shorter":
        main.write_bytes(b[:-10])
    elif how == "lines":
        meta = json.loads((lm.RECORD / "meta.json").read_text(encoding="utf-8"))
        meta["count"]["transcripts"][0]["lines"] += 1
        (lm.RECORD / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        agent.unlink()
    want = {"changed": "bytes differ from the recorded ones", "shorter": "bytes differ from the recorded ones",
            "lines": "lines parse in the recorded prefix", "missing": "recorded in meta.json are missing"}[how]
    meta = (lm.RECORD / "meta.json").read_bytes()
    steps = [lambda: lm.leftovers(str(main), lm.recorded_reads()[0]), lambda: lm.count(str(main), str(inputs))]
    if how != "missing":
        steps += [lambda: lm.extract(str(main)), lambda: lm.sessions_on_machine(str(main), lm.recorded_reads()[0])]
    for step in steps:
        with pytest.raises(SystemExit) as e:
            step()
        assert want in str(e.value) and str(tmp_path).lower() not in str(e.value).lower()
    assert not any(lm.RECORD.glob("ps-*.txt"))  # extract saved nothing
    # count wrote nothing: no summary, no local report, and meta.json as it was (no new count or extract entry)
    assert not (lm.RECORD / "summary.md").exists() and not (tmp_path / "raw" / "report.txt").exists()
    assert (lm.RECORD / "meta.json").read_bytes() == meta


def test_a_transcript_meta_json_does_not_list_is_never_opened(tmp_path, spy):
    main, cwd = layout(tmp_path)
    listed = subagent(main, "agent-a1.jsonl", agent_rows("ua1", "a1", "agent.log"))
    unlisted = subagent(main, "workflows/agent-w2.jsonl", agent_rows("uw2", "w2", "other.log"))
    record(main, listed)
    spy.reset()
    out, read, check, unread = lm.leftovers(str(main), lm.recorded_reads()[0])
    assert unread == 1 and [r["path"] for r in read] == [lm.scrub(str(main)), lm.scrub(str(listed))]
    assert [(x["source"], x["kill"]) for x in out] == [("main", T0 + timedelta(seconds=400)),
                                                       ("agent", T0 + timedelta(seconds=300))]
    assert spy.modes(listed) == {"rb"} and not spy.modes(unlisted)
    # a main transcript that isn't listed: extract and sessions_on_machine refuse it without opening it
    record(listed)
    spy.reset()
    for step in (lambda: lm.extract(str(main)), lambda: lm.sessions_on_machine(str(main), lm.recorded_reads()[0])):
        with pytest.raises(SystemExit, match="not one that count recorded"):
            step()
    out, read, check, unread = lm.leftovers(str(main), lm.recorded_reads()[0])
    assert unread == 2 and [x["source"] for x in out] == ["agent"]
    assert not spy.modes(main) and not spy.modes(unlisted)


def test_slash_backslash_and_case_spellings_give_one_key(monkeypatch, tmp_path, spy):
    monkeypatch.setattr(lm, "HOME", r"C:\Users\someone")
    forms = [r"C:\Users\someone\.claude\projects\C--work\S.jsonl", "C:/Users/someone/.claude/projects/C--work/S.jsonl",
             "/c/Users/someone/.claude/projects/C--work/S.jsonl", r"c:\USERS\Someone\.Claude\Projects\c--WORK\s.JSONL"]
    assert {lm.read_key(f) for f in forms} == {"~/.claude/projects/c--work/s.jsonl"}
    assert lm.read_key(r"C:\Users\someone2\x.jsonl") == "c:/users/someone2/x.jsonl"  # another user's: not ~
    # end to end: meta.json spells the path with backslashes in upper case, the run with forward slashes
    monkeypatch.setattr(lm, "HOME", str(tmp_path))
    main, cwd = layout(tmp_path)
    record(main)
    meta = json.loads((lm.RECORD / "meta.json").read_text(encoding="utf-8"))
    meta["count"]["transcripts"][0]["path"] = lm.scrub(str(main)).replace("/", "\\").upper()
    (lm.RECORD / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    reads = lm.recorded_reads()[0]
    out, read, check, unread = lm.leftovers(main.as_posix(), reads)
    assert unread == 0 and len(out) == 1
    assert lm.sessions_on_machine(main.as_posix(), reads)["me"] == SID


def test_set_aside_copies_are_counted_and_not_opened(tmp_path, spy):
    main, cwd = layout(tmp_path)
    copies = [main.parent / f"{SID}.jsonl.superseded-20261031T231900Z",
              main.parent / f"{SID}.orphaned-1761953007.jsonl"]
    for c in copies:  # later records, which would move this session's last time if they were read
        c.write_bytes(jsonl(session_rows(cwd) + PLANTED))
    record(main)
    spy.reset()
    s = lm.sessions_on_machine(str(main), lm.recorded_reads()[0])
    assert sorted(t["file"] for t in s["transcripts"] if t["set_aside"]) == sorted(c.name for c in copies)
    assert not any(spy.modes(c) for c in copies)
    para, loc, meta = lm.sessions_text(s, T0 - timedelta(days=1), T0 + timedelta(days=2))
    assert meta["this_session"] == {"session": SID, "first": lm.hm(T0), "last": lm.hm(LAST), "set_aside_copies": 2}
    assert meta["other_records"] == [] and loc == ["Other Claude Code sessions (local until B6):", "none"]
    assert ": none**" in para[0] and "(and set-aside copies of its transcript)" in para[0]


def test_unnamed_files_other_sessions_files_and_history_are_not_opened(tmp_path, spy):
    main, cwd = layout(tmp_path)
    proj, config = main.parent, tmp_path / "home" / ".claude"
    (proj.parent / "C--elsewhere").mkdir()
    inside, before = (T0 + timedelta(hours=1)).timestamp(), (T0 - timedelta(days=5)).timestamp()
    since = T0 - timedelta(days=1)

    def other(t):  # a record whose time says the opposite of the file's time
        return [{"type": "user", "timestamp": stamp(t), "cwd": "C:/elsewhere", "message": {"content": "x"}}]

    files = {proj / "agent-old.jsonl": (inside, other(-30 * 86400)),
             proj / f"{OTHER}.jsonl": (inside, other(-30 * 86400)),
             proj / f"{OTHER}.jsonl.superseded-20261020": (inside, other(-30 * 86400)),
             proj.parent / "C--elsewhere" / f"{OTHER2}.jsonl": (before, other(3600)),
             config / "history.jsonl": (inside, [{"display": "x", "timestamp": int(before * 1000),
                                                  "project": "C:/elsewhere"}])}
    for p, (mtime, rows) in files.items():
        p.write_bytes(jsonl(rows))
        os.utime(p, (mtime, mtime))
    record(main)
    spy.reset()
    s = lm.sessions_on_machine(str(main), lm.recorded_reads()[0])
    as_of = datetime.now(timezone.utc)  # after the files were made, so their first times fall before it
    assert not any(spy.modes(p) for p in files)
    assert spy.modes(main) == {"rb"}

    def file_times(p):
        st = os.stat(p)
        return (datetime.fromtimestamp(getattr(st, "st_birthtime", st.st_ctime), timezone.utc),
                datetime.fromtimestamp(st.st_mtime, timezone.utc))

    got = {t["file"]: (t["first"], t["last"]) for t in s["transcripts"] if not t["this"]}
    assert got == {p.name: file_times(p) for p in files if p.name.startswith(("abcdefab", "12345678"))}
    assert got[f"{OTHER2}.jsonl"][1] == datetime.fromtimestamp(before, timezone.utc)
    assert [(u["file"], u["first"], u["last"]) for u in s["unnamed_files"]] == [
        ("agent-old.jsonl", *file_times(proj / "agent-old.jsonl"))]
    assert s["history"] == dict(zip(("first", "last"), file_times(config / "history.jsonl")))
    para, loc, meta = lm.sessions_text(s, since, as_of)
    text = "\n".join(para)
    assert ": some, not counted here**" in para[0] and "no other session's file is opened" in para[0]
    assert meta["other_records"] == [
        "a transcript of another session in another project folder, not opened (active in the period counted, by "
        "its file times: no)",
        "a transcript of another session in this folder, not opened (active in the period counted, by its file "
        "times: yes)",
        "a set-aside copy of another session's transcript in this folder, not opened (active in the period counted, "
        "by its file times: yes)",
        "a file in this folder that no session id names, not read (active in the period counted, by its file times: "
        "yes)",
        "another project folder under `projects`"]
    assert meta["history_jsonl"] == "not opened" and "elsewhere" not in text
    assert "`history.jsonl` is not opened (item 1 (ii) on #67), so the folders it names are not checked. " in text
    assert sum(ln.endswith("(file times)") and ", not opened: " in ln for ln in loc) == 4  # 3 other files, history


def bare(days_set: int | None = None) -> dict:
    """sessions_on_machine's result for a machine with this session only and no settings file."""
    cwd = "C:/work/proj"
    return {"me": SID, "cwd": cwd, "this_folder": "C--work-proj",
            "transcripts": [{"session": SID, "file": f"{SID}.jsonl", "this": True, "set_aside": False, "copy": False,
                             "this_folder": True, "folder": "C--work-proj", "first": T0, "last": T0}],
            "unnamed_files": [], "orphan_session_folders": [], "other_project_folders": [], "keys": [cwd],
            "session_ids": {"session-env": None, "file-history": None}, "history": None,
            "settings_dirs": (Path("C:/cfg"), Path("C:/pf/ClaudeCode")), "settings": []}


NOT_REMOVED = "the sweep could not have removed the transcript of any session active since 2026-10-03."
REMOVED = "the sweep could have removed the transcripts of sessions last active before 2026-10-03 00:00 UTC."


@pytest.mark.parametrize("since, as_of, want", [
    ("2026-10-03T00:00:01", "2026-11-02T00:00:00", NOT_REMOVED),  # 30 days from the start of the date printed
    ("2026-10-03T23:59:59", "2026-11-02T00:00:00", NOT_REMOVED),  # late in the day: counted from its start too
    ("2026-10-02T23:59:59", "2026-11-02T00:00:00", REMOVED),  # just before midnight: a day earlier, 31 days
    ("2026-10-03T00:00:01", "2026-11-02T00:00:01", REMOVED),  # listed a second after midnight: past 30 days
])
def test_the_retention_sentence_on_both_sides_of_midnight(spy, since, as_of, want):
    s, a = (datetime.fromisoformat(x).replace(tzinfo=timezone.utc) for x in (since, as_of))
    para, loc, meta = lm.sessions_text(bare(), s, a)
    assert meta["shortest_sweep_days"] == lm.RETENTION_DEFAULT_DAYS == 30
    assert f"As the settings files read stand now, {want}" in para[0]
    assert (NOT_REMOVED if want == REMOVED else REMOVED) not in para[0]


def inputs_file(tmp_path: Path) -> Path:
    p = tmp_path / "raw" / "inputs.json"
    p.parent.mkdir()
    p.write_text(json.dumps({
        "ends": [{"utc": stamp(3000), "what": "a restart of Claude", "public": True}],
        "windows": [{"label": "w", "start": stamp(0), "end": stamp(2000), "public": True, "at_least": [1]}],
        "points": [{"label": "p", "utc": stamp(200), "public": True}]}), encoding="utf-8")
    return p


def git(code: int) -> SimpleNamespace:
    """A stand-in for subprocess whose git check-ignore exits with ``code``. It fails the test unless git's own output
    is captured, since a missing folder makes git print "fatal: cannot change to '<raw path>'"."""
    def run(cmd, *a, **k):
        assert cmd[:2] == ["git", "-C"] and "check-ignore" in cmd and k.get("capture_output") is True
        return SimpleNamespace(returncode=code, stdout=b"", stderr=b"")
    return SimpleNamespace(run=run)


OLD_EXTRACT = {"git_commit": "72bf7ce" + "0" * 33, "git_dirty": False, "utc": "2026-11-01T06:45:00+00:00",
               "transcript": "~/x.jsonl", "transcript_sha256": "a" * 64, "listings": {}}
NOTE = ("`meta.json`'s `extract` entry was written by `extract` as it stood at `72bf7ce`, before item 1 (ii) on #67: "
        "that version read the whole main transcript, and the entry's `transcript_sha256` is the SHA256 of the whole "
        "file as it was then. `count` records the SHA256 of each transcript's recorded prefix only (`sha256`, beside "
        "`bytes`, in its `transcripts` list), and `extract` as it now stands would write the prefix's SHA256 under "
        "that same name, `transcript_sha256`, beside `read_up_to_bytes`.")


@pytest.mark.parametrize("extract, noted", [(OLD_EXTRACT, True), ({**OLD_EXTRACT, "read_up_to_bytes": 1}, False),
                                            (None, False)])
def test_count_scrubs_its_paths_and_notes_an_extract_entry_from_before_item_1(monkeypatch, tmp_path, spy, capsys,
                                                                             extract, noted):
    main, cwd = layout(tmp_path)
    record(main, extract=extract)
    inputs = inputs_file(tmp_path)
    monkeypatch.setattr(lm, "subprocess", git(1))
    with pytest.raises(SystemExit) as e:
        lm.count(str(main), str(inputs))
    assert str(e.value).startswith("~") and str(tmp_path).lower() not in str(e.value).lower()
    monkeypatch.setattr(lm, "subprocess", git(0))
    lm.count(str(main), str(inputs))
    out = capsys.readouterr().out
    assert "the local report ~" in out and str(tmp_path).lower() not in out.lower()
    summary = (lm.RECORD / "summary.md").read_text(encoding="utf-8")
    assert (NOTE in summary) is noted and ("`extract` entry" in summary) is noted
    assert (tmp_path / "raw" / "report.txt").is_file()


PRIVATE_TIME = "2026-10-31T05:12:3Z"  # a typo in a time that isn't public
PRIVATE = {"windows": {"label": "Occam session 16", "start": stamp(0), "end": stamp(100), "public": False},
           "ends": {"utc": stamp(10), "what": "Occam session 16 ends", "public": False},
           "points": {"label": "Occam session 16", "utc": stamp(5), "public": False}}


def add(part: str, **k):
    """A change to the inputs file's spec: a private entry appended to ``part``, with the fields ``k`` set (None
    drops one)."""
    def f(spec: dict) -> None:
        spec[part].append({x: v for x, v in {**PRIVATE[part], **k}.items() if v is not None})
    return f


@pytest.mark.parametrize("change, want", [
    (add("windows", start=PRIVATE_TIME), '"windows" lacks an ISO time in "start"'),
    (add("windows", end=PRIVATE_TIME), '"windows" lacks an ISO time in "end"'),
    (add("ends", utc=PRIVATE_TIME), '"ends" lacks an ISO time in "utc"'),
    (add("points", utc=PRIVATE_TIME), '"points" lacks an ISO time in "utc"'),
    (add("windows", end=None), '"windows" lacks an ISO time in "end"'),  # missing
    (add("windows", start=1761887550), '"windows" lacks an ISO time in "start"'),  # epoch seconds, not ISO
    (add("points", label=None), '"points" has no "label"'),
    (lambda s: s.pop("windows"), 'needs lists "ends" and "windows"'),
    (lambda s: s["windows"][0].update(public=False), "marks no window public"),
], ids=["window-start", "window-end", "end-utc", "point-utc", "window-no-end", "window-epoch", "point-no-label",
        "no-windows", "no-public-window"])
def test_a_malformed_inputs_file_is_refused_naming_no_value_or_label(monkeypatch, tmp_path, spy, capsys, change,
                                                                     want):
    main, cwd = layout(tmp_path)
    record(main)
    meta = (lm.RECORD / "meta.json").read_bytes()
    inputs = inputs_file(tmp_path)
    spec = json.loads(inputs.read_text(encoding="utf-8"))
    change(spec)
    inputs.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(lm, "subprocess", git(0))
    spy.reset()
    with pytest.raises(SystemExit) as e:  # through main, which passes refusals on unchanged
        lm.main(["count", "--transcript", str(main), "--inputs", str(inputs)])
    msg = str(e.value)
    assert want in msg and not any(x in msg for x in ("05:12", "2026", "17618", "Occam", "session"))
    assert not spy.modes(main)  # stopped before any transcript was opened
    assert not (lm.RECORD / "summary.md").exists() and not (tmp_path / "raw" / "report.txt").exists()
    assert (lm.RECORD / "meta.json").read_bytes() == meta
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("how", ["missing inputs", "error text"])
def test_any_other_error_prints_only_its_type(monkeypatch, tmp_path, spy, capsys, how):
    main, cwd = layout(tmp_path)
    record(main)
    inputs = inputs_file(tmp_path)
    monkeypatch.setattr(lm, "subprocess", git(0))
    if how == "missing inputs":  # in a folder git calls ignored: the error's text holds the raw path
        inputs.unlink()
        want = "FileNotFoundError"
    else:  # an error whose text holds a private time, a count and a raw path, raised after transcripts are read
        def boom(*a, **k):
            raise ValueError(f"{PRIVATE_TIME}: 7 units in {tmp_path}")
        monkeypatch.setattr(lm, "sessions_on_machine", boom)
        want = "ValueError"
    assert lm.main(["count", "--transcript", str(main), "--inputs", str(inputs)]) == 2
    assert capsys.readouterr() == ("", f"count: failed ({want})\n")
    assert not (lm.RECORD / "summary.md").exists() and not (tmp_path / "raw" / "report.txt").exists()
