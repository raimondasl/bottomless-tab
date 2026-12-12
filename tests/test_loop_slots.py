"""The machine-wide CPU slot pool (harness/slots.py; design §8.1, §11)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import pytest

from harness import records, slots
from harness.slots import NoSlot, SlotPool


def _iso(pid) -> str | None:
    """A live process's creation time as detach writes it (local time, 7 fractional digits, offset)."""
    ft = records.process_created(pid)
    if ft is None or sys.platform != "win32":
        return "2026-10-04T10:07:52.7949900-04:00"
    t = datetime.fromtimestamp(ft / 1e7 - slots._FILETIME_UNIX_OFFSET_S, timezone.utc).astimezone()
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "0" + t.strftime("%z")[:3] + ":" + t.strftime("%z")[3:]


def _launch(runs, name, pid, created="from-pid"):
    d = runs / name
    d.mkdir(parents=True)
    created = _iso(pid) if created == "from-pid" else created
    (d / "launch.json").write_text(json.dumps({"name": name, "pid": pid, "created": created}), encoding="utf-8")


def _pool(tmp_path, token="r1", removed=None, **kw) -> SlotPool:
    runs = tmp_path / "runs"
    runs.mkdir(exist_ok=True)
    rm = (lambda name: removed.append(name)) if removed is not None else (lambda name: None)
    return SlotPool(tmp_path / "slots", token=token, runs_dirs=(runs,), remove_container=rm, poll_s=0.05, **kw)


@pytest.fixture
def dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_eligible_indices_count_live_refhpo_workers(tmp_path, dead_pid):
    runs = tmp_path / "runs"
    runs.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        _launch(runs, "refhpo-main-w0", proc.pid)  # live (creation time is another tool's text: pid existence)
        _launch(runs, "refhpo-main-w1", dead_pid)  # finished
        _launch(runs, "loops-pilot", os.getpid())  # a harness runner: not ref-hpo
        assert slots.live_refhpo_workers([runs]) == 1
        pool = _pool(tmp_path)
        assert pool.eligible() == [0, 1]
        _launch(runs, "refhpo-main-w2", os.getpid())
        assert pool.eligible() == [0, 1]  # cached for REFRESH_S
        pool._r = None
        assert pool.eligible() == [0]
        a = pool.acquire("loop-a")
        assert a.index == 0
        with pytest.raises(NoSlot):
            pool.acquire("loop-b", wait=False)  # slots 1 and 2 are not eligible while ref-hpo runs
        a.release()
    finally:
        proc.kill()
        proc.wait()


@pytest.mark.skipif(sys.platform != "win32", reason="detach's creation times are compared on Windows")
def test_a_reused_refhpo_pid_does_not_count(tmp_path):
    """BRK-07: a finished launch record whose pid now belongs to an unrelated process takes no slot."""
    runs = tmp_path / "runs"
    runs.mkdir()
    _launch(runs, "refhpo-old-w0", os.getpid(), created="2020-01-01T00:00:00.0000000-04:00")
    assert slots.live_refhpo_workers([runs]) == 0
    _launch(runs, "refhpo-new-w0", os.getpid())  # this process's own creation time: live
    _launch(runs, "refhpo-notime-w0", os.getpid(), created=None)  # no time to compare: counts while the pid exists
    _launch(runs, "refhpo-badtime-w0", os.getpid(), created="yesterday")  # unparseable: counts
    assert slots.live_refhpo_workers([runs]) == 3


def test_two_runners_share_the_machine_wide_slots(tmp_path):
    p1, p2 = _pool(tmp_path, "r1"), _pool(tmp_path, "r2")
    a, b = p1.acquire("x"), p1.acquire("y")
    c = p2.acquire("z")
    assert {a.index, b.index, c.index} == {0, 1, 2}
    with pytest.raises(NoSlot):
        p2.acquire("w", wait=False)
    with pytest.raises(NoSlot):
        p2.acquire("w", timeout_s=0.2)
    held = records.lock_holder(c.path)
    assert held["token"] == "r2" and held["holder"] == "z" and held["pid"] == os.getpid()
    b.release()
    d = p2.acquire("w", timeout_s=5)
    assert d.index == b.index
    for s in (a, c, d):
        s.release()
    assert not any((tmp_path / "slots" / f"slot-{i}.json").exists() for i in range(3))


def test_threads_of_one_runner_never_share_a_slot(tmp_path):
    pool = _pool(tmp_path)
    held, lock, clash, done = set(), threading.Lock(), [], []

    def worker(name):
        for _ in range(15):
            with pool.acquire(name) as s:
                with lock:
                    if s.index in held:
                        clash.append(s.index)
                    held.add(s.index)
                time.sleep(0.002)
                with lock:
                    held.discard(s.index)
        done.append(name)

    threads = [threading.Thread(target=worker, args=(f"loop-{i}",)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert not clash and len(done) == 6 and pool.in_use() == 0
    assert 0.0 <= pool.utilisation() <= 1.0


def test_a_stale_slot_s_container_is_removed_before_reuse(tmp_path, dead_pid):
    order = []
    (tmp_path / "slots").mkdir()
    stale = tmp_path / "slots" / "slot-0.json"
    stale.write_text(json.dumps({"pid": dead_pid, "created": 1, "container": "bll-dead-a0003-train-1"}),
                     encoding="utf-8")

    def rm(name):
        order.append((name, records.lock_holder(stale)["pid"]))  # removed while the dead record is still there

    pool = SlotPool(tmp_path / "slots", token="r1", runs_dirs=(), remove_container=rm, poll_s=0.05)
    s = pool.acquire("loop-a")
    assert s.index == 0 and order == [("bll-dead-a0003-train-1", dead_pid)]
    assert records.lock_holder(stale)["pid"] == os.getpid()
    s.set_container("bll-r1-loop-a0001-train-1")
    assert records.lock_holder(stale)["container"] == "bll-r1-loop-a0001-train-1"
    s.release()


def test_a_stale_slot_s_host_worker_is_stopped_before_reuse(tmp_path, dead_pid):
    """F13: a dead runner's host-evaluator worker named in its slot is stopped before the slot is reused; a pid whose
    creation time differs (reused) is never touched; an unreadable creation time keeps the slot held."""
    (tmp_path / "slots").mkdir()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        created = records.process_created(proc.pid)
        assert created is not None
        events, removed = [], []
        for i, name in enumerate((slots.worker_name(proc.pid, created),
                                  slots.worker_name(other.pid, created + 1),  # a reused pid: not the recorded worker
                                  slots.worker_name(other.pid, None))):
            (tmp_path / "slots" / f"slot-{i}.json").write_text(
                json.dumps({"pid": dead_pid, "created": 1, "container": name}), encoding="utf-8")
        pool = SlotPool(tmp_path / "slots", token="r1", runs_dirs=(), remove_container=removed.append, poll_s=0.05,
                        on_event=events.append)
        a, b = pool.acquire("loop-a"), pool.acquire("loop-b")
        assert (a.index, b.index) == (0, 1) and removed == []  # never passed to the container remover
        assert proc.wait(30) is not None  # the orphan was stopped before slot 0 was reused
        assert other.poll() is None  # the reused pid was left alone
        with pytest.raises(NoSlot):
            pool.acquire("loop-c", wait=False)  # slot 2: the worker's creation time is unknown, so it stays held
        assert [e["event"] for e in events] == ["orphan_removed", "orphan_removed", "orphan_not_removed"]
        a.release()
        b.release()
    finally:
        for p in (proc, other):
            p.kill()
            p.wait()


def test_an_orphan_that_cannot_be_removed_keeps_its_slot(tmp_path, dead_pid):
    (tmp_path / "slots").mkdir()
    (tmp_path / "slots" / "slot-0.json").write_text(json.dumps({"pid": dead_pid, "created": 1, "container": "c"}),
                                                    encoding="utf-8")
    events = []

    def rm(name):
        raise RuntimeError("docker did not answer")

    pool = SlotPool(tmp_path / "slots", token="r1", runs_dirs=(), remove_container=rm, poll_s=0.05,
                    on_event=events.append)
    s = pool.acquire("loop-a")
    assert s.index == 1 and events[0]["event"] == "orphan_not_removed"
    s.release()


def test_liveness_fails_closed(tmp_path, monkeypatch):
    (tmp_path / "slots").mkdir()
    for i in range(3):
        (tmp_path / "slots" / f"slot-{i}.json").write_text(json.dumps({"pid": 4242, "created": 1, "container": "c"}),
                                                           encoding="utf-8")
    removed = []
    pool = _pool(tmp_path, removed=removed)
    monkeypatch.setattr(records, "_probe", lambda pid: (records._UNKNOWN, None))  # e.g. access denied
    with pytest.raises(NoSlot):
        pool.acquire("loop-a", wait=False)
    assert removed == []
    monkeypatch.undo()
    for i in range(3):
        (tmp_path / "slots" / f"slot-{i}.json").write_bytes(b"{")  # damaged or mid-write: a person decides
    with pytest.raises(NoSlot):
        pool.acquire("loop-a", wait=False)
    assert removed == []


def test_release_failures_are_logged(tmp_path, monkeypatch):
    events = []
    pool = _pool(tmp_path, on_event=events.append)
    s = pool.acquire("loop-a")
    monkeypatch.setattr(records, "release_lock", lambda path: False)
    s.release()
    assert events and events[-1]["event"] == "release_lock_failed" and pool.in_use() == 0
