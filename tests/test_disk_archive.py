"""analysis/disk_archive.py, the prediction-file mover (results/decisions.md, 2026-11-09 (afternoon), items 1(a), 2).

Every test builds its own raw root and destination under tmp_path, both on this machine's C:, so the volume check is
replaced through the module-level hook (``check_volumes``) except where a test checks the real one refuses. The CPU
slot folder and the spot-check keep set are replaced the same way. Junctions are made with ``_winapi.CreateJunction``
and removed with ``os.rmdir``.
"""

from __future__ import annotations

import ast
import contextlib
import gc
import hashlib
import json
import os
import re
import string
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

_winapi = pytest.importorskip("_winapi")  # Windows only: off Windows the whole module is skipped at collection

from analysis import disk_archive as da  # noqa: E402
from bottomless.seeds import REPO_ROOT  # noqa: E402
from harness import records  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="the mover runs on Windows (the 285H)")

REAL_CHECK_VOLUMES = da.check_volumes
KEEP_RUN, KEEP_LOOP = "m2-f1-grid", "main-pool-000-d0-n2000-F1-D1-K100-luna-flex"
FAIL_RE = re.compile(r"^FAIL: (" + "|".join(re.escape(r) for r in da.FAIL_RULES)
                     + r"|error [A-Za-z_][A-Za-z0-9_]*)$")
SIZE = 6_001  # not a multiple of any sector size


class Crash(Exception):
    """A stand-in for a crash at a step (the mover catches it as an unexpected exception)."""


def check_contract(code: int, out: str, err: str) -> list[str]:
    """The output contract: exactly one line, from the fixed set (no free-space figure), nothing on stderr, exit 0
    exactly for ok."""
    assert err == ""
    lines = out.splitlines()
    assert out.endswith("\n") and len(lines) == 1, out
    assert lines[0] in da.OK_LINES or FAIL_RE.match(lines[0]), lines[0]
    assert code == (0 if lines[0].startswith("ok: ") else 1)
    return lines


def last_log(kit) -> str:
    """The newest entry of <raw>/archive/disk_archive.log, without its header line."""
    text = (kit.raw / "archive/disk_archive.log").read_text(encoding="utf-8")
    return text.rsplit("\n--- ", 1)[-1].split("\n", 1)[1].rstrip("\n")


def tree(root: Path) -> dict[str, tuple]:
    """Every entry under ``root`` (never following a junction or link): folders, links and files with their sha256."""
    out = {}

    def walk(d: Path, rel: str) -> None:
        with os.scandir(d) as it:
            for e in it:
                r = f"{rel}/{e.name}" if rel else e.name
                st = e.stat(follow_symlinks=False)
                if e.is_symlink() or e.is_junction() or st.st_file_attributes & 0x400:
                    out[r] = ("link",)
                elif e.is_dir(follow_symlinks=False):
                    out[r] = ("dir",)
                    walk(Path(e.path), r)
                else:
                    out[r] = ("file", hashlib.sha256(Path(e.path).read_bytes()).hexdigest())

    walk(Path(root), "")
    return out


def iso_created(pid: int) -> str:
    """A detach-style ``created`` (ISO time) for a running process."""
    ft = records.process_created(pid)
    assert ft is not None
    return datetime.fromtimestamp(ft / 1e7 - 11_644_473_600, tz=timezone.utc).isoformat()


class Kit:
    def __init__(self, tmp_path: Path, monkeypatch, capsys):
        self.root, self.capsys = tmp_path, capsys
        self.raw = tmp_path / "raw"
        (self.raw / "loops").mkdir(parents=True)
        self.dest = tmp_path / "dest"
        self.victim = tmp_path / "victim"
        self.slots = tmp_path / "slots"
        self.junctions: list[Path] = []
        self.children: list[subprocess.Popen] = []
        monkeypatch.setattr(da, "check_volumes", lambda dest, raw: None)
        monkeypatch.setattr(da, "SLOTS_ROOT", self.slots)
        monkeypatch.setattr(da, "keep_loops", lambda: frozenset({(KEEP_RUN, KEEP_LOOP)}))
        monkeypatch.setattr(da, "DEFAULT_RAW", self.raw)
        assert self.cli("init", "--dest", str(self.dest))[0] == da.OK_INIT

    def cli(self, *argv: str) -> list[str]:
        code = da.main(list(argv))
        got = self.capsys.readouterr()
        return check_contract(code, got.out, got.err)

    def preds(self, *extra: str) -> list[str]:
        return self.cli("preds", "--dest", str(self.dest), "--raw", str(self.raw), *extra)

    def loop(self, run: str, loop: str, done=True, attempts=(1,), size: int = SIZE, base: Path | None = None,
             loop_json: str | None = None) -> list[str]:
        """A loop folder with loop.json and attempts/a####/{pred.npy, arrays.npz}; the pred.npy paths (relative to
        the raw root, or to ``base``)."""
        base = self.raw if base is None else base
        d = base / "loops" / run / "loops" / loop
        (d / "attempts").mkdir(parents=True, exist_ok=True)
        text = loop_json if loop_json is not None else json.dumps({"loop_id": loop, "done": done})
        (d / "loop.json").write_text(text, encoding="utf-8")
        (d / "proposals.jsonl").write_text("{}\n", encoding="utf-8")
        rels = []
        for a in attempts:
            ad = d / "attempts" / f"a{a:04d}"
            ad.mkdir(parents=True, exist_ok=True)
            (ad / "pred.npy").write_bytes(os.urandom(size + a))
            (ad / "arrays.npz").write_bytes(b"arrays")
            rels.append(f"loops/{run}/loops/{loop}/attempts/a{a:04d}/pred.npy")
        return rels

    def junction(self, link: Path, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        link.parent.mkdir(parents=True, exist_ok=True)
        _winapi.CreateJunction(str(target), str(link))
        self.junctions.append(link)
        assert os.path.isjunction(link)

    def child(self) -> subprocess.Popen:
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.children.append(p)
        return p

    def cleanup(self) -> None:
        for p in self.children:
            p.kill()
            p.wait()
        for j in reversed(self.junctions):
            if os.path.lexists(j):
                os.rmdir(j)  # removes the junction only, never its target's contents

    def manifest(self, where: str) -> list[dict]:
        path = self.dest / "preds" / "manifest.jsonl" if where == "dest" else self.raw / "archive" / \
            "preds-manifest.jsonl"
        return records.read_jsonl(path)

    def assert_moved(self, rels: list[str], data: dict[str, bytes]) -> None:
        for rel in rels:
            assert not os.path.lexists(self.raw / rel), rel
            assert (self.dest / "preds" / rel).read_bytes() == data[rel], rel
        for where in ("dest", "local"):
            m = self.manifest(where)
            assert sorted(e["rel"] for e in m) == sorted(set(e["rel"] for e in m))  # no duplicates
            by = {e["rel"]: e for e in m}
            for rel in rels:
                assert by[rel]["size"] == len(data[rel])
                assert by[rel]["sha256"] == hashlib.sha256(data[rel]).hexdigest()
                assert set(by[rel]) == {"rel", "size", "sha256", "verified_utc"}

    def data(self, rels: list[str]) -> dict[str, bytes]:
        return {rel: (self.raw / rel).read_bytes() for rel in rels}


@pytest.fixture
def kit(tmp_path, monkeypatch, capsys):
    k = Kit(tmp_path, monkeypatch, capsys)
    try:
        yield k
    finally:
        k.cleanup()


# what moves ------------------------------------------------------------------------------------------------------
def test_eligibility_done_loops_only_draws_and_keep_set_untouched_wrong_names_skipped(kit):
    move = kit.loop("r1", "done-a", attempts=(1, 2, 3)) + kit.loop(KEEP_RUN, "main-other", attempts=(4,))
    stay = (kit.loop("r1", "not-done", done=False, attempts=(1,))
            + kit.loop("r1", "no-json", attempts=(1,), loop_json="")
            + kit.loop("r1", "bad-json", attempts=(1,), loop_json="{not json")
            + kit.loop("r1", "list-json", attempts=(1,), loop_json="[1, 2]")
            + kit.loop("r1", "done-zero", attempts=(1,), loop_json=json.dumps({"done": 0}))
            + kit.loop(KEEP_RUN, KEEP_LOOP, attempts=(1, 2))  # the spot check's loop: every pred.npy stays
            + kit.loop("draws", "x", attempts=(1,)))  # draws/ is never a run
    os.remove(kit.raw / "loops/r1/loops/no-json/loop.json")
    (kit.raw / "loops/draws/cache-1").mkdir(parents=True)
    (kit.raw / "loops/draws/cache-1/pred.npy").write_bytes(b"starter cache")
    stay.append("loops/draws/cache-1/pred.npy")
    lp = kit.raw / "loops/r1/loops/done-b"
    kit.loop("r1", "done-b", attempts=())
    for rel in ("attempts/a001/pred.npy", "attempts/a00001/pred.npy", "attempts/b0001/pred.npy",
                "attempts/a0001/pred.npy.bak", "attempts/a0002/Pred.npy", "attempts/a0004/sub/pred.npy",
                "pred.npy", "attempts/pred.npy"):
        (lp / rel).parent.mkdir(parents=True, exist_ok=True)
        (lp / rel).write_bytes(b"wrong name")
        stay.append(f"loops/r1/loops/done-b/{rel}")
    (lp / "attempts/a0003/pred.npy").mkdir(parents=True)  # a folder named pred.npy
    (kit.raw / "loops/r1/loops/file-loop").write_bytes(b"not a folder")
    data = kit.data(move)
    kept = kit.data(stay)

    got = da.eligible(kit.raw, frozenset({(KEEP_RUN, KEEP_LOOP)}))
    assert [rel for rel, _, _ in got] == sorted(move)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(move, data)
    assert kit.data(stay) == kept
    assert not list((kit.dest / "preds").glob("**/*.part"))
    st = json.loads((kit.raw / "archive/status.json").read_text(encoding="utf-8"))
    assert set(st) == {"state", "updated_utc", "pid", "created"} and st["state"] == "finished"
    assert {"pid": st["pid"], "created": st["created"]} == records.self_identity()  # the runner's identity rule
    assert records.process_alive(st["pid"], st["created"])
    assert not records.process_alive(st["pid"], st["created"] + 1)  # a reused pid is told apart
    assert kit.preds()[0] == da.OK_NOTHING  # a second run finds nothing left


def test_name_patterns_are_exact():
    assert da.ATTEMPT_RE.fullmatch("a0001") and da.ATTEMPT_RE.fullmatch("a9999")
    for bad in ("a0001\n", "a001", "a00001", "A0001", "b0001", "a0x01", "a١٢٣٤"):
        assert not da.ATTEMPT_RE.fullmatch(bad), bad
    assert da._rel_ok("loops/r/loops/l/attempts/a0001/pred.npy")
    for bad in ("loops/r/loops/l/attempts/a0001/pred.npy\n", "loops/draws/loops/l/attempts/a0001/pred.npy",
                "loops/../loops/l/attempts/a0001/pred.npy", "loops/r\\x/loops/l/attempts/a0001/pred.npy",
                "loops/r/loops/l/attempts/a0001/Pred.npy", "x/loops/r/loops/l/attempts/a0001/pred.npy", None):
        assert not da._rel_ok(bad), bad


def test_nothing_to_move(kit):
    kit.loop("r1", "open", done=False)
    assert kit.preds()[0] == da.OK_NOTHING
    assert not (kit.dest / "preds").exists()


def test_junctions_inside_the_raw_tree_are_never_followed(kit):
    v = kit.victim
    kit.loop("run", "vloop", attempts=(1, 2), base=v / "l")  # a done loop at eligible-looking paths
    kit.junction(kit.raw / "loops/r1/loops/j-loop", v / "l/loops/run/loops/vloop")
    move = kit.loop("r1", "real", attempts=(1,))
    kit.loop("r1", "j-attempts", attempts=())  # its attempts folder is a junction
    os.rmdir(kit.raw / "loops/r1/loops/j-attempts/attempts")
    kit.loop("v2", "x", attempts=(1, 2), base=v / "att")
    kit.junction(kit.raw / "loops/r1/loops/j-attempts/attempts", v / "att/loops/v2/loops/x/attempts")
    move += kit.loop("r1", "j-a", attempts=(1,))  # a0001 real, a0002 a junction
    (v / "a").mkdir(parents=True)
    (v / "a/pred.npy").write_bytes(b"victim a")
    kit.junction(kit.raw / "loops/r1/loops/j-a/attempts/a0002", v / "a")
    kit.loop("v3", "y", attempts=(1,), base=v / "inner")  # a run whose inner loops folder is a junction
    (kit.raw / "loops/r2").mkdir()
    kit.junction(kit.raw / "loops/r2/loops", v / "inner/loops/v3/loops")
    data = kit.data(move)
    before_victim = tree(v)
    assert len([k for k, x in before_victim.items() if k.endswith("pred.npy") and x[0] == "file"]) == 6

    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(move, data)
    assert tree(v) == before_victim
    assert sorted(e["rel"] for e in kit.manifest("dest")) == sorted(move)
    for j in kit.junctions:
        assert os.path.isjunction(j)


def test_a_run_folder_junction_is_not_followed_and_refuses(kit):
    kit.loop("vr", "l", attempts=(1,), base=kit.victim)
    kit.junction(kit.raw / "loops/j-run", kit.victim / "loops/vr")
    kit.loop("r1", "real", attempts=(1,))
    before = tree(kit.root)
    assert kit.preds()[0] == "FAIL: live runner"  # its run.lock cannot be read without following it
    after = tree(kit.root)
    assert {k: x for k, x in after.items() if not k.startswith("raw/archive")} == before


def test_a_symlinked_prediction_file_is_skipped(kit):
    kit.loop("r1", "l", attempts=())
    ad = kit.raw / "loops/r1/loops/l/attempts/a0001"
    ad.mkdir(parents=True)
    target = kit.victim / "target.npy"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"victim")
    try:
        os.symlink(target, ad / "pred.npy")
    except OSError:
        pytest.skip("this account cannot make symlinks")
    assert kit.preds()[0] == da.OK_NOTHING
    assert target.read_bytes() == b"victim" and os.path.islink(ad / "pred.npy")


def test_the_destination_tree_must_hold_no_junction(kit):
    stay = kit.loop("r1", "l", attempts=(1,))
    (kit.dest / "preds").mkdir()
    kit.junction(kit.dest / "preds/loops", kit.victim / "d")
    before = tree(kit.victim)
    assert kit.preds()[0] == "FAIL: dest tree"
    assert tree(kit.victim) == before
    assert (kit.raw / stay[0]).exists()


# copy, verify, delete ---------------------------------------------------------------------------------------------
def test_a_verify_mismatch_keeps_the_source_removes_the_bad_copy_and_stops(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1, 2))
    data = kit.data(rels)

    def corrupt(point, path):
        if point == "after_replace":
            with open(path, "r+b") as f:
                b = f.read(1)
                f.seek(0)
                f.write(bytes([b[0] ^ 0xFF]))
                f.flush()
                os.fsync(f.fileno())

    monkeypatch.setattr(da, "_fault", corrupt)
    assert kit.preds()[0] == "FAIL: verify"
    assert kit.data(rels) == data  # both sources kept: it stopped at the first file
    assert not (kit.dest / "preds" / rels[0]).exists() and not (kit.dest / "preds" / rels[1]).exists()
    assert kit.manifest("dest") == [] and kit.manifest("local") == []
    assert last_log(kit) == f"FAIL: verify\nverify mismatch at step (c): {rels[0]}: device sha256 vs source sha256"
    st = json.loads((kit.raw / "archive/status.json").read_text(encoding="utf-8"))
    assert st["state"] == "failed"
    monkeypatch.setattr(da, "_fault", lambda point, path: None)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)


def test_a_verified_copy_that_no_longer_matches_keeps_both_files(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1,))
    data = kit.data(rels)

    def crash(point, path):
        if point == "after_manifest":
            raise Crash()

    monkeypatch.setattr(da, "_fault", crash)
    assert kit.preds()[0] == "FAIL: error Crash"
    monkeypatch.setattr(da, "_fault", lambda point, path: None)
    dst, src = kit.dest / "preds" / rels[0], kit.raw / rels[0]
    good = dst.read_bytes()
    assert good == data[rels[0]]

    # the source changed since its copy was verified (a rerun under the same loop id: same size, other bytes)
    other = bytearray(good)
    other[0] ^= 0x01
    src.write_bytes(bytes(other))
    assert kit.preds()[0] == "FAIL: verify"
    assert src.read_bytes() == bytes(other) and dst.read_bytes() == good  # nothing deleted: a person looks
    assert last_log(kit) == (f"FAIL: verify\nverify mismatch at step (a): {rels[0]}: manifest sha256 vs source "
                             f"sha256; device read not made")

    # the verified destination copy changed (same size, other bytes)
    src.write_bytes(good)
    bad = bytearray(good)
    bad[-1] ^= 0x01
    dst.write_bytes(bytes(bad))
    assert kit.preds()[0] == "FAIL: verify"
    assert kit.data(rels) == data and dst.read_bytes() == bytes(bad)  # nothing deleted: a person looks
    assert last_log(kit) == f"FAIL: verify\nverify mismatch at step (a): {rels[0]}: device sha256 vs source sha256"

    dst.write_bytes(good)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)


@pytest.mark.parametrize("point", ["after_part", "after_replace", "after_dest_manifest", "after_manifest"])
def test_a_crash_at_each_step_resumes_with_no_duplicates(kit, monkeypatch, point):
    rels = kit.loop("r1", "l", attempts=(1, 2, 3))
    data = kit.data(rels)
    hit = []

    def crash(p, path):
        if p == point and not hit:
            hit.append(path)
            raise Crash()

    monkeypatch.setattr(da, "_fault", crash)
    assert kit.preds()[0] == "FAIL: error Crash"
    first = kit.dest / "preds" / rels[0]
    assert kit.data(rels) == data  # every source still there
    assert (first.with_name("pred.npy.part").exists(), first.exists()) == (
        (True, False) if point == "after_part" else (False, True))
    assert len(kit.manifest("dest")) == (1 if point in ("after_dest_manifest", "after_manifest") else 0)
    assert len(kit.manifest("local")) == (1 if point == "after_manifest" else 0)
    log = (kit.raw / "archive/disk_archive.log").read_text(encoding="utf-8")
    assert "Crash" in log and "Traceback" in log
    monkeypatch.setattr(da, "_fault", lambda p, path: None)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)
    assert len(kit.manifest("dest")) == len(kit.manifest("local")) == 3
    assert not [k for k in tree(kit.dest) if k.endswith(".part")]


def test_a_stale_part_hard_linked_to_another_file_leaves_that_file_untouched(kit):
    rels = kit.loop("r1", "l", attempts=(1,))
    data = kit.data(rels)
    part = kit.dest / "preds" / (rels[0] + ".part")
    part.parent.mkdir(parents=True)
    victim = kit.victim / "victim.bin"
    victim.parent.mkdir(parents=True)
    victim.write_bytes(b"victim bytes")
    os.link(victim, part)  # a hard link is not a reparse point: only removing the name first keeps the victim safe
    assert os.stat(victim).st_nlink == 2
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)
    assert victim.read_bytes() == b"victim bytes" and os.stat(victim).st_nlink == 1
    assert not os.path.lexists(part)


# refusals ---------------------------------------------------------------------------------------------------------
LIVE_KINDS = ["run.lock", "loop lock", "paid.lock", "status.json", "launch", "slot", "unreadable lock",
              "unreadable status", "unreadable launch"]


def _plant(kit: Kit, kind: str, pid: int | None = None) -> list[Path]:
    """A liveness record of ``kind``; with ``pid``, it names that (exited) process instead of a live one."""
    run = kit.raw / "loops/r1"
    paths = {"run.lock": run / "run.lock", "loop lock": run / "loops/l/lock.json",
             "paid.lock": kit.raw / "loops/paid.lock", "slot": kit.slots / "slot-0.json",
             "unreadable lock": run / "run.lock"}
    if kind in paths:
        p = paths[kind]
        p.parent.mkdir(parents=True, exist_ok=True)
        if kind == "unreadable lock":
            p.write_text("{torn", encoding="utf-8")
        elif pid is None:
            assert records.take_lock(p, purpose="test")
        else:
            p.write_text(json.dumps({"pid": pid, "created": 1}), encoding="utf-8")
        return [p]
    if kind in ("status.json", "unreadable status"):
        p = run / "status.json"
        me = records.self_identity() if pid is None else {"pid": pid, "created": 1}
        p.write_text("not json" if kind == "unreadable status" else json.dumps({**me, "runner": {}}),
                     encoding="utf-8")
        return [p]
    p = kit.raw / "runs/job/launch.json"
    p.parent.mkdir(parents=True)
    if kind == "unreadable launch":
        p.write_text("{", encoding="utf-8")
    else:
        if pid is None:
            child = kit.child()
            pid, created = child.pid, iso_created(child.pid)
        else:
            created = "2001-01-01T00:00:00+00:00"
        p.write_text(json.dumps({"name": "job", "pid": pid, "created": created}), encoding="utf-8")
    return [p]


@pytest.mark.parametrize("kind", LIVE_KINDS)
def test_a_live_or_unreadable_runner_record_refuses(kit, kind):
    rels = kit.loop("r1", "l", attempts=(1, 2))
    data = kit.data(rels)
    planted = _plant(kit, kind)
    try:
        assert kit.preds()[0] == "FAIL: live runner"
        assert kit.data(rels) == data and not (kit.dest / "preds").exists()
        log = (kit.raw / "archive/disk_archive.log").read_text(encoding="utf-8")
        assert "live runner" in log and str(kit.root) not in log  # which check, never a path
    finally:
        for p in planted:
            if p.suffix == ".lock" or p.name in ("lock.json", "slot-0.json"):
                records.release_lock(p)


@pytest.mark.parametrize("kind", ["run.lock", "loop lock", "paid.lock", "status.json", "launch", "slot"])
def test_dead_holders_do_not_refuse(kit, kind):
    rels = kit.loop("r1", "l", attempts=(1,))
    data = kit.data(rels)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    _plant(kit, kind, pid=child.pid)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)


def test_the_movers_own_launcher_is_not_a_runner(kit):
    parent = os.getppid()
    assert parent in da._ancestors()
    rels = kit.loop("r1", "l", attempts=(1,))
    p = kit.raw / "runs/disk-archive/launch.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"name": "disk-archive", "pid": parent, "created": iso_created(parent)}),
                 encoding="utf-8")
    assert kit.preds()[0] == da.OK_ALL
    assert not (kit.raw / rels[0]).exists()


# another account's pid (the svchost pid-reuse refusals, approved 2026-11-10) ---------------------------------------
SYSTEM_NAMES = ("system", "svchost.exe", "lsass.exe", "csrss.exe", "wininit.exe", "services.exe", "smss.exe")
FOREIGN_KINDS = {"run.lock": "run.lock", "loop lock": "a loop lock", "paid.lock": "paid.lock", "slot": "a CPU slot",
                 "status.json": "status.json", "launch": "a launch record"}
OLD_TEXT = "2001-01-01T00:00:00+00:00"


def _k32():
    """The test's own kernel32 (independent of the module's), for OpenProcess and the Toolhelp32 snapshot."""
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k.OpenProcess.restype = wintypes.HANDLE
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    k.CloseHandle.restype = wintypes.BOOL
    k.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    entry = ctypes.POINTER(da._PROCESSENTRY32W)
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = (wintypes.HANDLE, entry)
    k.Process32FirstW.restype = k.Process32NextW.restype = wintypes.BOOL
    return k


def _open_error(pid: int) -> int:
    """0 if this account opens ``pid`` with PROCESS_QUERY_LIMITED_INFORMATION (the handle is closed), else the
    Windows error (5: access denied, 87: no such process)."""
    import ctypes

    k = _k32()
    h = k.OpenProcess(0x1000, False, pid)
    if h:
        k.CloseHandle(h)
        return 0
    return ctypes.get_last_error()


def _processes() -> dict[int, str]:
    """pid -> image name of every running process (a Toolhelp32 snapshot)."""
    import ctypes

    k = _k32()
    snap = k.CreateToolhelp32Snapshot(0x2, 0)
    assert snap and snap != da._INVALID_HANDLE
    out = {}
    try:
        e = da._PROCESSENTRY32W()
        e.dwSize = ctypes.sizeof(e)
        ok = k.Process32FirstW(snap, ctypes.byref(e))
        while ok:
            out[int(e.th32ProcessID)] = e.szExeFile
            ok = k.Process32NextW(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    return out


def _system_pid() -> int | None:
    """A running system process this account cannot open (OpenProcess(LIMITED) fails with exactly 5): pid 4 or the
    first svchost, lsass, csrss, wininit, services or smss that refuses; None when none is found."""
    procs = _processes()
    for pid in [4] + sorted(p for p, name in procs.items() if name.casefold() in SYSTEM_NAMES):
        if pid in procs and _open_error(pid) == 5:
            return pid
    return None


@pytest.fixture
def foreign_pid() -> int:
    """``_system_pid()``; skips when none is found."""
    pid = _system_pid()
    if pid is None:
        pytest.skip("no running process this account cannot open")
    return pid


def test_this_process_and_its_children_are_not_foreign(kit):
    assert da._full_token() is True  # the test runs with the account's full token
    assert _open_error(os.getpid()) == 0 and da._foreign(os.getpid()) is False
    child = kit.child()
    assert _open_error(child.pid) == 0 and da._foreign(child.pid) is False


def test_a_pid_with_no_process_is_not_foreign():
    used = set(_processes())
    absent = next(p for p in (0x7FFFFFFC, 0xFFFFFFFC, 4_000_000, 4_000_004) if p not in used and _open_error(p) == 87)
    assert da._foreign(absent) is False
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    exited = child.pid
    del child  # drops the Popen's process handle: the exited process's object goes, and OpenProcess gives 87
    gc.collect()
    err = _open_error(exited)
    assert da._foreign(exited) is False
    assert err == 87 or exited in _processes(), err  # 87, unless Windows has already given the pid to a new process
    for bad in (0, -4, 2 ** 32, 2 ** 40, True, None, "4", 4.0):  # not a pid: never foreign
        assert da._foreign(bad) is False, bad


def test_a_system_process_this_account_cannot_open_is_foreign(foreign_pid):
    assert da._foreign(foreign_pid) is True
    # the repo's own rules alone fail closed for it (access denied says nothing there): the refusals this fixes
    from harness.slots import _launch_alive

    assert records.process_alive(foreign_pid, 1) and records.process_alive(foreign_pid, None)
    assert _launch_alive(foreign_pid, OLD_TEXT) and _launch_alive(foreign_pid, 1)


def test_only_access_denied_counts_as_foreign(monkeypatch):
    """OpenProcess replaced, under a full token: True for exactly ERROR_ACCESS_DENIED; any other error, an exception,
    or an opened handle (closed again) is False."""
    import ctypes

    monkeypatch.setattr(da, "_full_token", lambda: True)
    closed = []

    def fake(code: int | None, handle: int | None = None, exc: Exception | None = None):
        def open_process(access, inherit, pid):
            assert (access, inherit, pid) == (0x1000, False, 1234)
            if exc is not None:
                raise exc
            if code is not None:
                ctypes.set_last_error(code)
            return handle
        return open_process

    monkeypatch.setattr(da._k32, "CloseHandle", lambda h: closed.append(h) or 1)
    for code, want in ((5, True), (87, False), (6, False), (1, False), (31, False), (0, False), (299, False)):
        monkeypatch.setattr(da._k32, "OpenProcess", fake(code))
        assert da._foreign(1234) is want, code
    monkeypatch.setattr(da._k32, "OpenProcess", fake(5, handle=777))  # opened: ours, whatever the last error
    assert da._foreign(1234) is False and closed == [777]
    monkeypatch.setattr(da._k32, "OpenProcess", fake(5, exc=OSError("boom")))
    assert da._foreign(1234) is False


def test_without_a_full_token_nothing_is_foreign_and_openprocess_is_not_asked(monkeypatch):
    import ctypes

    asked = []

    def open_process(access, inherit, pid):
        asked.append(pid)
        ctypes.set_last_error(5)

    monkeypatch.setattr(da._k32, "OpenProcess", open_process)
    monkeypatch.setattr(da, "_full_token", lambda: False)
    assert da._foreign(1234) is False and asked == []
    monkeypatch.setattr(da, "_full_token", lambda: True)
    assert da._foreign(1234) is True and asked == [1234]


def test_the_token_check_fails_closed(monkeypatch):
    """``_full_token`` with advapi32 replaced: a token or token field that cannot be read, an AppContainer token or a
    restricted one is False; only a readable full token is True. The thread's token is asked first (TOKEN_QUERY,
    OpenAsSelf), the process token only on ERROR_NO_TOKEN, and every token handle opened is closed."""
    import ctypes

    calls, closed = [], []

    class Adv:
        def __init__(self, thread=1008, process=True, info=True, box=0, restricted=0, restricted_err=0, exc=None):
            self.thread, self.process, self.info, self.box = thread, process, info, box
            self.restricted, self.restricted_err, self.exc = restricted, restricted_err, exc

        def OpenThreadToken(self, thread, access, as_self, out):
            calls.append(("thread", access, as_self))
            if self.exc is not None:
                raise self.exc
            if self.thread is None:  # impersonating: the thread has a token
                out._obj.value = 41
                return 1
            ctypes.set_last_error(self.thread)
            return 0

        def OpenProcessToken(self, process, access, out):
            calls.append(("process", access))
            if not self.process:
                ctypes.set_last_error(5)
                return 0
            out._obj.value = 42
            return 1

        def GetTokenInformation(self, tok, cls, buf, size, ret):
            assert (cls, size) == (29, 4)  # TokenIsAppContainer, a DWORD
            if not self.info:
                ctypes.set_last_error(87)
                return 0
            buf._obj.value = self.box
            return 1

        def IsTokenRestricted(self, tok):
            ctypes.set_last_error(self.restricted_err)
            return self.restricted

    monkeypatch.setattr(da._k32, "CloseHandle", lambda h: closed.append(h.value) or 1)
    cases = [  # (advapi32, the answer, calls, handles closed)
        (Adv(), True, [("thread", 8, True), ("process", 8)], [42]),
        (Adv(thread=None), True, [("thread", 8, True)], [41]),
        (Adv(thread=5), False, [("thread", 8, True)], []),
        (Adv(process=False), False, [("thread", 8, True), ("process", 8)], []),
        (Adv(info=False), False, [("thread", 8, True), ("process", 8)], [42]),
        (Adv(box=1), False, [("thread", 8, True), ("process", 8)], [42]),
        (Adv(thread=None, box=1), False, [("thread", 8, True)], [41]),
        (Adv(restricted=1), False, [("thread", 8, True), ("process", 8)], [42]),
        (Adv(restricted_err=6), False, [("thread", 8, True), ("process", 8)], [42]),  # zero, but a failure
        (Adv(exc=OSError("boom")), False, [("thread", 8, True)], []),
    ]
    for i, (adv, want, want_calls, want_closed) in enumerate(cases):
        calls.clear()
        closed.clear()
        monkeypatch.setattr(da, "_adv", adv)
        assert da._full_token() is want, i
        assert calls == want_calls and closed == want_closed, i
        monkeypatch.setattr(da._k32, "OpenProcess", lambda *a: ctypes.set_last_error(5))
        assert da._foreign(1234) is want, i  # a pid this token cannot open is foreign only under a full token


def _record(kit: Kit, kind: str, pid: int, created) -> Path:
    """A lock, status or launch record of ``kind`` naming ``pid`` with ``created`` (written as a plain file); its
    path."""
    run = kit.raw / "loops/r1"
    p = {"run.lock": run / "run.lock", "loop lock": run / "loops/l/lock.json", "paid.lock": kit.raw / "loops/paid.lock",
         "slot": kit.slots / "slot-0.json", "status.json": run / "status.json",
         "launch": kit.raw / "runs/job/launch.json"}[kind]
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"pid": pid, "created": created}
    if kind == "status.json":
        rec["runner"] = {}
    elif kind == "launch":
        rec["name"] = "job"
    p.write_text(json.dumps(rec), encoding="utf-8")
    return p


@pytest.mark.parametrize("kind", list(FOREIGN_KINDS))
def test_a_record_naming_another_accounts_process_is_not_live(kit, foreign_pid, kind):
    own = os.getpid()
    own_created = iso_created(own) if kind == "launch" else records.self_identity()["created"]
    for created in (1, OLD_TEXT):  # neither can be compared with a process this account cannot open
        _record(kit, kind, foreign_pid, created)
        assert da.live_reason(kit.raw) is None, created
    _record(kit, kind, own, own_created)  # the same record naming this (live) process still refuses
    assert da.live_reason(kit.raw) == FOREIGN_KINDS[kind]
    _record(kit, kind, foreign_pid, 1)
    assert da.live_reason(kit.raw) is None


def test_old_records_of_reused_system_pids_let_the_mover_run(kit, foreign_pid):
    rels = kit.loop("r1", "l", attempts=(1, 2))
    data = kit.data(rels)
    for i, kind in enumerate(FOREIGN_KINDS):
        _record(kit, kind, foreign_pid, OLD_TEXT if i % 2 else 1)
    assert da.live_reason(kit.raw) is None
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)
    _record(kit, "status.json", "not a pid", 1)  # an unreadable state still refuses (fail closed)
    assert da.live_reason(kit.raw) == "status.json"


# a sandboxed caller (the review of 2026-11-10): the rule is off unless the effective token is a full token ---------
SANDBOXES = ("lowbox", "lowbox with a capability", "restricted")
PACKAGE_SID = "S-1-15-2-1111111111-2222222222-3333333333-444444444-555555555-666666666-777777777"
CAPABILITY_SID = ("S-1-15-3-1024-1111111111-2222222222-3333333333-4444444444-555555555-666666666-777777777"
                  "-888888888")
RESTRICTING_SIDS = ("S-1-1-0", "S-1-5-32-545", "S-1-5-12")  # Everyone, Users, RESTRICTED


def _win() -> SimpleNamespace:
    """The test's own advapi32, ntdll and kernel32 (independent of the module's), for weaker copies of this process's
    own token, impersonation on this thread, and the test folder's DACL."""
    import ctypes
    from ctypes import wintypes as wt

    class SidAndAttributes(ctypes.Structure):
        _fields_ = [("Sid", wt.LPVOID), ("Attributes", wt.DWORD)]

    adv, nt, k = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("ntdll"), _k32()
    k.GetCurrentProcess.argtypes, k.GetCurrentProcess.restype = (), wt.HANDLE
    k.LocalFree.argtypes, k.LocalFree.restype = (wt.HANDLE,), wt.HANDLE
    pp = ctypes.POINTER
    for name, args, res in (
            ("OpenProcessToken", (wt.HANDLE, wt.DWORD, pp(wt.HANDLE)), wt.BOOL),
            ("ConvertStringSidToSidW", (wt.LPCWSTR, pp(wt.LPVOID)), wt.BOOL),
            ("CreateRestrictedToken", (wt.HANDLE, wt.DWORD, wt.DWORD, wt.LPVOID, wt.DWORD, wt.LPVOID, wt.DWORD,
                                       wt.LPVOID, pp(wt.HANDLE)), wt.BOOL),
            ("ImpersonateLoggedOnUser", (wt.HANDLE,), wt.BOOL),
            ("RevertToSelf", (), wt.BOOL),
            ("ConvertStringSecurityDescriptorToSecurityDescriptorW", (wt.LPCWSTR, wt.DWORD, pp(wt.LPVOID),
                                                                      wt.LPVOID), wt.BOOL),
            ("GetSecurityDescriptorDacl", (wt.LPVOID, pp(wt.BOOL), pp(wt.LPVOID), pp(wt.BOOL)), wt.BOOL),
            ("SetNamedSecurityInfoW", (wt.LPWSTR, ctypes.c_int, wt.DWORD, wt.LPVOID, wt.LPVOID, wt.LPVOID,
                                       wt.LPVOID), wt.DWORD)):
        f = getattr(adv, name)
        f.argtypes, f.restype = args, res
    nt.NtCreateLowBoxToken.argtypes = (pp(wt.HANDLE), wt.HANDLE, wt.DWORD, wt.LPVOID, wt.LPVOID, wt.ULONG, wt.LPVOID,
                                       wt.ULONG, wt.LPVOID)
    nt.NtCreateLowBoxToken.restype = ctypes.c_long
    return SimpleNamespace(c=ctypes, wt=wt, adv=adv, nt=nt, k=k, SA=SidAndAttributes)


def _sandbox_token(w: SimpleNamespace, kind: str):
    """A weaker copy of this process's own token, made as a normal user (no privilege): a lowbox (AppContainer)
    token, with or without an S-1-15-3 capability, or a restricted token whose restricting SIDs are Everyone, Users and
    RESTRICTED. The test skips, with the reason, only when this account cannot make it."""
    c, wt = w.c, w.wt
    base = wt.HANDLE()
    if not w.adv.OpenProcessToken(w.k.GetCurrentProcess(), 0x0002 | 0x0008, c.byref(base)):  # DUPLICATE | QUERY
        pytest.skip(f"this account cannot open its own process token (error {c.get_last_error()})")
    sids = []

    def sid(text: str):
        p = wt.LPVOID()
        assert w.adv.ConvertStringSidToSidW(text, c.byref(p)), (text, c.get_last_error())
        sids.append(p)
        return p

    try:
        new = wt.HANDLE()
        if kind == "restricted":
            arr = (w.SA * len(RESTRICTING_SIDS))(*[w.SA(sid(s), 0) for s in RESTRICTING_SIDS])
            if not w.adv.CreateRestrictedToken(base, 0, 0, None, 0, None, len(RESTRICTING_SIDS), arr, c.byref(new)):
                pytest.skip(f"this account cannot make a restricted token (error {c.get_last_error()})")
        else:
            caps = [CAPABILITY_SID] if kind == "lowbox with a capability" else []
            arr = (w.SA * 1)(*[w.SA(sid(s), 0x4) for s in caps])  # SE_GROUP_ENABLED
            status = w.nt.NtCreateLowBoxToken(c.byref(new), base, 0xF01FF, None, sid(PACKAGE_SID), len(caps),
                                              arr if caps else None, 0, None)
            if status != 0:
                pytest.skip(f"this account cannot make a lowbox token (NtCreateLowBoxToken {status & 0xFFFFFFFF:#x})")
        return new
    finally:
        w.k.CloseHandle(base)
        for p in sids:
            w.k.LocalFree(p)


@contextlib.contextmanager
def _impersonating(w: SimpleNamespace, token):
    """This thread, and only this thread, runs under ``token`` for the block; RevertToSelf always runs after it."""
    assert w.adv.ImpersonateLoggedOnUser(token), w.c.get_last_error()
    try:
        yield
    finally:
        if not w.adv.RevertToSelf():
            raise OSError(f"RevertToSelf failed (error {w.c.get_last_error()})")


def _readable_by_sandboxes(w: SimpleNamespace, folder: Path) -> None:
    """Adds inheritable read ACEs for Everyone and ALL APPLICATION PACKAGES to this test's own folder (its inherited
    ACEs kept; existing children get them too), so a restricted or lowbox copy of this token can read the records
    under it. What refuses under such a token is then the liveness rule, not an unreadable file."""
    c, wt = w.c, w.wt
    psd = wt.LPVOID()
    assert w.adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(
        "D:(A;OICI;0x1200a9;;;WD)(A;OICI;0x1200a9;;;AC)", 1, c.byref(psd), None), c.get_last_error()
    try:
        present, dacl, defaulted = wt.BOOL(), wt.LPVOID(), wt.BOOL()
        assert w.adv.GetSecurityDescriptorDacl(psd, c.byref(present), c.byref(dacl), c.byref(defaulted))
        # SE_FILE_OBJECT; DACL_SECURITY_INFORMATION | UNPROTECTED_DACL_SECURITY_INFORMATION
        err = w.adv.SetNamedSecurityInfoW(str(folder), 1, 0x4 | 0x20000000, None, None, dacl, None)
        assert err == 0, err
    finally:
        w.k.LocalFree(psd)


@pytest.mark.parametrize("sandbox", SANDBOXES)
def test_under_a_sandboxed_token_nothing_is_foreign_and_a_live_runner_still_refuses(kit, monkeypatch, sandbox):
    """The mover run from a sandboxed token (a lowbox/AppContainer or restricted copy of the account's own token,
    impersonated on this thread). Such a token cannot open the account's own processes (OpenProcess gives 5), so
    ``_foreign`` must be off: a live child of this test and a system pid are both not foreign, and a run.lock,
    status.json, loop lock.json, launch.json, paid.lock or CPU slot naming the live child still refuses. Under the same
    token with the token check removed (``_full_token`` replaced by True: the rule as first committed, 101f863),
    each of those records would let the mover run."""
    from harness.slots import _launch_alive  # noqa: F401  (imported now: no module is read under the sandbox)

    w = _win()
    token = _sandbox_token(w, sandbox)
    try:
        child = kit.child()
        created = records.process_created(child.pid)
        system = sorted({4, _system_pid() or 4})
        _readable_by_sandboxes(w, kit.root)
        assert da._full_token() is True
        for kind, reason in FOREIGN_KINDS.items():
            p = _record(kit, kind, child.pid, iso_created(child.pid) if kind == "launch" else created)
            assert da.live_reason(kit.raw) == reason, kind  # under this test's own token
            with _impersonating(w, token):
                full = da._full_token()
                err = _open_error(child.pid)
                foreign = [da._foreign(child.pid)] + [da._foreign(pid) for pid in system]
                boxed = da.live_reason(kit.raw)
                with monkeypatch.context() as m:
                    m.setattr(da, "_full_token", lambda: True)
                    unguarded = (da._foreign(child.pid), da.live_reason(kit.raw))
            assert full is False, kind
            assert err == 5, kind  # the sandboxed token cannot open the account's own live process
            assert foreign == [False] * (1 + len(system)), kind
            assert boxed == reason, kind  # still refuses, with this record's reason
            assert unguarded == (True, None), kind  # the records were readable: without the guard the mover would run
            p.unlink()
        assert da.live_reason(kit.raw) is None
    finally:
        w.k.CloseHandle(token)


def test_a_runner_starting_mid_move_stops_the_mover(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1, 2, 3))
    ticks = iter(range(0, 10 ** 6, 100))
    monkeypatch.setattr(da, "_clock", lambda: next(ticks))
    real = da.live_reason
    calls = []

    def live(raw):
        calls.append(1)
        return None if len(calls) <= 2 else "run.lock"  # the checks before and after the scan pass

    monkeypatch.setattr(da, "live_reason", live)
    assert kit.preds()[0] == "FAIL: live runner"
    assert len(calls) == 3
    assert not (kit.raw / rels[0]).exists() and (kit.raw / rels[1]).exists() and (kit.raw / rels[2]).exists()
    monkeypatch.setattr(da, "live_reason", real)
    assert kit.preds()[0] == da.OK_ALL


def test_a_runner_appearing_during_the_scan_is_caught_before_any_file_moves(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1, 2))
    data = kit.data(rels)
    real_eligible = da.eligible
    planted: list[Path] = []

    def scan(raw, keep):
        out = real_eligible(raw, keep)
        planted.extend(_plant(kit, "run.lock"))  # a runner starts while the mover scans (a real, live run.lock)
        return out

    monkeypatch.setattr(da, "eligible", scan)
    try:
        assert kit.preds()[0] == "FAIL: live runner"
        assert kit.data(rels) == data and not (kit.dest / "preds").exists()  # nothing moved, nothing on the drive
        assert last_log(kit) == "FAIL: live runner\nrun.lock"
    finally:
        for p in planted:
            records.release_lock(p)
    monkeypatch.setattr(da, "eligible", real_eligible)
    assert kit.preds()[0] == da.OK_ALL
    kit.assert_moved(rels, data)


@pytest.mark.parametrize("content", [None, "not json", "[]", json.dumps({"purpose": "other"}),
                                     json.dumps({"volume_uuid": "x", "created_utc": "t",
                                                 "purpose": da.PURPOSE}),
                                     json.dumps({"volume_uuid": str(uuid.uuid4()), "purpose": da.PURPOSE}),
                                     "folder"])
def test_a_missing_or_malformed_marker_refuses(kit, content):
    rels = kit.loop("r1", "l", attempts=(1,))
    marker = kit.dest / da.MARKER
    os.remove(marker)
    if content == "folder":
        marker.mkdir()
    elif content is not None:
        marker.write_text(content, encoding="utf-8")
    assert kit.preds()[0] == "FAIL: marker"
    assert (kit.raw / rels[0]).exists() and not (kit.dest / "preds").exists()
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == "FAIL: marker"


def test_the_real_volume_check_refuses_the_raw_volume(kit, monkeypatch):
    monkeypatch.setattr(da, "check_volumes", REAL_CHECK_VOLUMES)
    rels = kit.loop("r1", "l", attempts=(1,))
    assert kit.preds()[0] == "FAIL: same volume"
    assert (kit.raw / rels[0]).exists() and not (kit.dest / "preds").exists()
    other = kit.root / "other-dest"
    assert kit.cli("init", "--dest", str(other))[0] == "FAIL: same volume"
    assert not (other / da.MARKER).exists()
    assert REAL_CHECK_VOLUMES(kit.dest, kit.raw) == "same volume"
    assert da._fs_name(da._volume_root(kit.raw)) == "NTFS"
    missing = next(f"{c}:\\" for c in reversed(string.ascii_uppercase) if not os.path.exists(f"{c}:\\"))
    assert REAL_CHECK_VOLUMES(Path(missing) / "archive", kit.raw) == "volume"


def test_every_branch_of_the_volume_checks_decision(monkeypatch):
    """check_volumes with its helpers replaced (no second volume is attached here): pass, same GUID, another GUID
    but the same st_dev, not NTFS, and each helper unreadable."""
    dest, raw = Path("Y:/archive"), Path("C:/raw")
    real_stat = os.stat
    guid_c, guid_y = "\\\\?\\Volume{cccc}\\", "\\\\?\\Volume{yyyy}\\"

    def run(fail: str | None = None, exc: type[Exception] = OSError, fs: str = "NTFS",
            guids: dict | None = None, devs: tuple[int, int] = (2, 1)) -> str | None:
        guids = guids if guids is not None else {"Y:\\": guid_y, "C:\\": guid_c}
        dev = {str(dest): devs[0], str(raw): devs[1]}

        def helper(name, f):
            def g(*args):
                if fail == name:
                    raise exc(name)
                return f(*args)
            return g

        def fake_stat(p, *args, **kwargs):
            if isinstance(p, str) and p in dev:
                if fail == "stat":
                    raise exc("stat")
                return SimpleNamespace(st_dev=dev[p])
            return real_stat(p, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(da, "_real_path", helper("real path", lambda p: str(p)))
            m.setattr(da, "_volume_root", helper("root", lambda p: {dest: "Y:\\", raw: "C:\\"}[p]))
            m.setattr(da, "_volume_guid", helper("guid", lambda r: guids[r]))
            m.setattr(da, "_fs_name", helper("fs", lambda r: fs))
            m.setattr(da.os, "stat", fake_stat)  # only while check_volumes runs; other paths reach the real stat
            return da.check_volumes(dest, raw)

    assert run() is None  # pass: another GUID, another st_dev, NTFS
    assert run(guids={"Y:\\": guid_c.upper(), "C:\\": guid_c}) == "same volume"  # same GUID (compared casefolded)
    assert run(devs=(1, 1)) == "same volume"  # another GUID but the same st_dev
    for fs in ("exFAT", "FAT32", "ReFS", ""):
        assert run(fs=fs) == "not NTFS", fs
    assert run(guids={"Y:\\": guid_c, "C:\\": guid_c}, fs="exFAT") == "same volume"  # same volume is told first
    for fail in ("real path", "root", "guid", "fs", "stat"):  # unreadable
        assert run(fail=fail) == "volume", fail
        assert run(fail=fail, exc=FileNotFoundError) == "volume", fail
        assert run(fail=fail, exc=ValueError) == "volume", fail
    for empty in ({"Y:\\": "", "C:\\": guid_c}, {"Y:\\": guid_y, "C:\\": ""}):  # a GUID read as empty
        assert run(guids=empty) == "volume"


def test_too_little_destination_space_refuses(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1, 2, 3))
    total = sum(len(b) for b in kit.data(rels).values())
    monkeypatch.setattr(da, "_free_bytes", lambda p: da.MARGIN_BYTES + total - 1)
    lines = kit.preds()
    assert lines == ["FAIL: dest space"]  # no free-space figure, printed or logged
    assert all((kit.raw / r).exists() for r in rels) and not (kit.dest / "preds").exists()
    assert not (kit.raw / "archive/disk_archive.log").exists()
    # a size limit needs only min(sum, limit) + 5 GB
    assert kit.preds("--limit-gb", f"{(total // 3) / 1e9:.9f}")[0] == da.OK_SIZE
    assert not (kit.raw / "archive/disk_archive.log").exists()


def test_another_mover_holding_the_lock_refuses(kit):
    rels = kit.loop("r1", "l", attempts=(1,))
    lock = kit.raw / "archive/mover.lock"
    lock.parent.mkdir(parents=True)
    assert records.take_lock(lock, purpose="test")
    try:
        assert kit.preds()[0] == "FAIL: busy"
        assert (kit.raw / rels[0]).exists()
    finally:
        records.release_lock(lock)


def test_an_unloadable_or_empty_keep_set_refuses(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1,))

    def broken():
        raise RuntimeError("config")

    monkeypatch.setattr(da, "keep_loops", broken)
    assert kit.preds()[0] == "FAIL: keep set"
    monkeypatch.setattr(da, "keep_loops", lambda: frozenset())
    assert kit.preds()[0] == "FAIL: keep set"
    assert (kit.raw / rels[0]).exists()


def test_a_missing_raw_root_refuses_and_creates_nothing(kit):
    missing = kit.root / "no-raw"
    assert kit.cli("preds", "--dest", str(kit.dest), "--raw", str(missing))[0] == "FAIL: raw tree"
    assert not missing.exists()


# limits -----------------------------------------------------------------------------------------------------------
def test_limit_gb_stops_cleanly_and_resumes(kit):
    rels = kit.loop("r1", "l", attempts=(1, 2, 3))
    data = kit.data(rels)
    limit = f"{SIZE / 1e9:.9f}"  # about one file
    assert kit.preds("--limit-gb", limit)[0] == da.OK_SIZE
    assert [os.path.exists(kit.raw / r) for r in rels] == [False, True, True]
    assert kit.preds("--limit-gb", limit)[0] == da.OK_SIZE
    assert kit.preds("--limit-gb", limit)[0] == da.OK_ALL
    kit.assert_moved(rels, data)


def test_max_minutes_stops_after_the_current_file_and_resumes(kit, monkeypatch):
    rels = kit.loop("r1", "l", attempts=(1, 2, 3))
    data = kit.data(rels)
    ticks = iter(range(0, 10 ** 6, 100))  # 100 s pass between readings
    monkeypatch.setattr(da, "_clock", lambda: next(ticks))
    assert kit.preds("--max-minutes", "1")[0] == da.OK_TIME
    assert [os.path.exists(kit.raw / r) for r in rels] == [False, True, True]
    monkeypatch.setattr(da, "_clock", lambda: 0.0)
    assert kit.preds("--max-minutes", "1")[0] == da.OK_ALL
    kit.assert_moved(rels, data)


# the output contract and the whole tree ---------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [[], ["--help"], ["-h"], ["preds"], ["preds", "--dest"], ["nope", "--dest", "x"],
                                  ["preds", "--dest", "x", "--max-minutes", "0"],
                                  ["preds", "--dest", "x", "--limit-gb", "-1"],
                                  ["preds", "--dest", "x", "--limit-gb", "nan"],
                                  ["preds", "--dest", "x", "--max-min", "5"],
                                  ["init", "--dest", "x", "--raw", "y"], ["verify"],
                                  ["preds", "--dest", "x", "--raw", ""]])
def test_argument_errors_print_one_fixed_line(kit, argv):
    assert kit.cli(*argv) == ["FAIL: arguments"]
    assert not (kit.raw / "archive").exists()


def test_the_whole_tree_changes_only_by_the_moved_files_and_the_archive_records(kit):
    move = kit.loop("r1", "a", attempts=(1, 2)) + kit.loop("r2", "b", attempts=(7,))
    kit.loop("r1", "open", done=False, attempts=(1,))
    kit.loop(KEEP_RUN, KEEP_LOOP, attempts=(1,))
    kit.loop("draws", "x", attempts=(1,))
    kit.loop("run", "v", attempts=(1,), base=kit.victim)
    kit.junction(kit.raw / "loops/r2/loops/j", kit.victim / "loops/run/loops/v")
    before = tree(kit.root)
    lines = kit.preds()
    assert lines == [da.OK_ALL]
    after = tree(kit.root)
    gone = set(before) - set(after)
    added = set(after) - set(before)
    assert gone == {f"raw/{r}" for r in move}
    assert {k: v for k, v in before.items() if k in after} == {k: after[k] for k in before if k in after}
    dest_files = {f"dest/preds/{r}" for r in move}
    folders = {k for k in added if after[k] == ("dir",)}
    assert {k for k in added if after[k][0] == "file"} == dest_files | {
        "dest/preds/manifest.jsonl", "raw/archive/preds-manifest.jsonl", "raw/archive/status.json"}
    assert all(f.startswith("dest/preds") for f in folders - {"raw/archive"})
    assert not any(after[k][0] == "link" for k in added)


def test_the_cli_in_its_own_process_prints_only_the_contract(tmp_path):
    raw, dest = tmp_path / "raw", tmp_path / "dest"
    (raw / "loops").mkdir(parents=True)
    dest.mkdir()

    def run(*argv: str) -> list[str]:
        p = subprocess.run([sys.executable, "-m", "analysis.disk_archive", *argv], cwd=REPO_ROOT,
                           capture_output=True, text=True, timeout=300)
        return check_contract(p.returncode, p.stdout, p.stderr)

    assert run() == ["FAIL: arguments"]
    assert run("preds", "--dest", str(dest), "--raw", str(raw), "--max-minutes", "-1") == ["FAIL: arguments"]
    lines = run("preds", "--dest", str(dest), "--raw", str(raw))
    assert lines == ["FAIL: marker"]
    (dest / da.MARKER).write_text(json.dumps({"volume_uuid": str(uuid.uuid4()), "created_utc": "t",
                                              "purpose": da.PURPOSE}), encoding="utf-8")
    lines = run("preds", "--dest", str(dest), "--raw", str(raw))
    assert lines == ["FAIL: same volume"]


# init and verify --------------------------------------------------------------------------------------------------
def test_init_writes_a_marker_once_and_never_overwrites_it(kit):
    marker = kit.dest / da.MARKER
    rec = json.loads(marker.read_text(encoding="utf-8"))
    assert set(rec) == {"volume_uuid", "created_utc", "purpose"} and rec["purpose"] == "bottomless archive"
    assert str(uuid.UUID(rec["volume_uuid"])) == rec["volume_uuid"]
    before = marker.read_bytes()
    lines = kit.cli("init", "--dest", str(kit.dest))
    assert lines == ["FAIL: marker exists"]
    assert marker.read_bytes() == before
    nested = kit.root / "a" / "b"
    assert kit.cli("init", "--dest", str(nested))[0] == da.OK_INIT and (nested / da.MARKER).is_file()


def test_verify_rereads_every_entry_and_detects_damage(kit):
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == da.OK_VERIFIED  # nothing archived yet
    rels = kit.loop("r1", "l", attempts=(1, 2))
    assert kit.preds()[0] == da.OK_ALL
    before = tree(kit.root)
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == da.OK_VERIFIED
    assert tree(kit.root) == before  # read only
    dst = kit.dest / "preds" / rels[1]
    good = dst.read_bytes()
    dst.write_bytes(good[:-1] + bytes([good[-1] ^ 0x80]))
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == "FAIL: verify"
    dst.write_bytes(good + b"x")
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == "FAIL: verify"
    os.remove(dst)
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == "FAIL: verify"
    dst.write_bytes(good)
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == da.OK_VERIFIED
    m = kit.dest / "preds/manifest.jsonl"
    m.write_bytes(m.read_bytes() + b"not json\n")
    assert kit.cli("verify", "--dest", str(kit.dest))[0] == "FAIL: manifest"


def test_unbuffered_device_read_on_this_machine(tmp_path):
    assert da.DEVICE_READ_FLAGS & 0x20000000  # FILE_FLAG_NO_BUFFERING
    assert da._sector_size(tmp_path) in (512, 4096)
    for n in (0, 1, 4095, 4096, 4097, 16_688_128):
        p = tmp_path / f"f{n}.bin"
        b = os.urandom(n)
        p.write_bytes(b)
        assert da.read_device(p) == (n, hashlib.sha256(b).hexdigest()), n


# the keep set and the module's own rules ----------------------------------------------------------------------------
def test_the_keep_set_is_spotchecks_own_selection():
    keep = da.keep_loops()
    assert len(keep) == 12 and {r for r, _ in keep} == {"m2-f1-grid"}
    assert all(re.fullmatch(r"main-.+-d0-n2000-F1-D1-K100-luna-flex", lp) for _, lp in keep)
    assert len({lp.split("-d0-")[0] for _, lp in keep}) == 12


def test_the_module_never_walks_links_shells_out_or_removes_trees():
    """No tree walk that follows junctions, no tree removal, no subprocess or shell, no code execution."""
    tree_ = ast.parse((REPO_ROOT / "analysis" / "disk_archive.py").read_text(encoding="utf-8"))
    names, calls, mods = set(), set(), set()
    for node in ast.walk(tree_):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            calls.add((node.value.id, node.attr))
        elif isinstance(node, ast.Attribute):
            calls.add(("", node.attr))
        elif isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    assert mods & {"subprocess", "importlib", "runpy", "glob"} == set()
    # no free-space figure anywhere (blinding): no "free:" text, and disk_usage only in the dest space check
    assert not [n for n in ast.walk(tree_) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                and "free:" in n.value]
    users = {f.name for f in ast.walk(tree_) if isinstance(f, ast.FunctionDef)
             for n in ast.walk(f) if isinstance(n, ast.Attribute) and n.attr == "disk_usage"}
    assert users == {"_free_bytes"}
    assert {f.name for f in ast.walk(tree_) if isinstance(f, ast.FunctionDef)
            for n in ast.walk(f) if isinstance(n, ast.Name) and n.id == "_free_bytes"} == {"_move_all"}
    assert names & {"eval", "exec", "compile", "__import__", "rmtree"} == set()
    assert {a for _, a in calls} & {"rmtree", "walk", "rglob", "glob", "removedirs", "rmdir", "copytree",
                                    "system", "popen", "startfile"} == set()
    assert {c for c in calls if c[0] in ("os", "shutil")} <= {
        ("os", "getpid"), ("os", "lstat"), ("os", "stat"), ("os", "fstat"), ("os", "fsync"), ("os", "replace"),
        ("os", "remove"), ("os", "mkdir"), ("os", "open"), ("os", "fdopen"), ("os", "scandir"), ("os", "path"),
        ("os", "O_CREAT"), ("os", "O_EXCL"), ("os", "O_WRONLY"), ("os", "DirEntry"), ("os", "stat_result"),
        ("shutil", "disk_usage")}
