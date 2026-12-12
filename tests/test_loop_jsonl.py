"""Durable JSONL appends of the loop harness (harness/records.py; design §2.1, review OPS-08)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from harness import records


def test_eight_threads_append_every_line_intact_and_present(tmp_path):
    path = tmp_path / "ledger.jsonl"
    assert records.open_jsonl(path) == 0
    errors: list[BaseException] = []

    def writer(w: int) -> None:
        try:
            for i in range(1000):
                records.append_jsonl(path, {"w": w, "i": i, "pad": "x" * (i % 97), "text": "café → ok"})
        except BaseException as e:  # surfaced below
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(w,)) for w in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    records.close_jsonl(path)
    assert not errors
    data = path.read_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == 8000
    recs = records.read_jsonl(path)
    assert sorted((r["w"], r["i"]) for r in recs) == [(w, i) for w in range(8) for i in range(1000)]
    for w in range(8):  # each writer's lines in its own order, none torn or merged
        mine = [r for r in recs if r["w"] == w]
        assert [r["i"] for r in mine] == list(range(1000))
        assert all(r["pad"] == "x" * (r["i"] % 97) and r["text"] == "café → ok" for r in mine)


def test_torn_tail_repair_runs_only_at_open(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_bytes(b'{"a":1}\n{"a":2}\n{"a":')
    assert records.read_jsonl(path) == [{"a": 1}, {"a": 2}]  # readers skip the torn tail ...
    assert path.read_bytes().endswith(b'{"a":')  # ... and never repair it
    assert records.open_jsonl(path) == 5  # the owner's open cuts it
    assert records.open_jsonl(path) == 0  # once per process
    records.append_jsonl(path, {"a": 3})
    with open(path, "ab") as f:  # a second writer tears the tail after the open
        f.write(b'{"torn":')
    with pytest.raises(records.RecordsDamaged):
        records.append_jsonl(path, {"a": 4})
    assert path.read_bytes().endswith(b'{"torn":')  # an append never truncates
    records.close_jsonl(path)
    assert records.open_jsonl(path) == len(b'{"torn":')  # the next open repairs it
    records.append_jsonl(path, {"a": 4})
    records.close_jsonl(path)
    assert [r["a"] for r in records.read_jsonl(path)] == [1, 2, 3, 4]


def test_an_append_never_repairs_only_the_owners_open_does(tmp_path):
    path = tmp_path / "sub" / "log.jsonl"
    path.parent.mkdir()
    path.write_bytes(b'{"a":1}\n{"a"')
    with pytest.raises(records.RecordsDamaged):  # e.g. a reconcile path appending before the owner opened the log
        records.append_jsonl(path, {"a": 2})
    assert path.read_bytes() == b'{"a":1}\n{"a"'  # untouched: a live writer's line in flight is never cut
    assert records.open_jsonl(path) == 4  # the owner (holding the run lock) repairs at open
    records.append_jsonl(path, {"a": 2, "x": np.float64(0.5), "v": np.arange(3), "p": tmp_path})
    records.close_jsonl(path)
    recs = records.read_jsonl(path)
    assert recs[0] == {"a": 1} and recs[1]["x"] == 0.5 and recs[1]["v"] == [0, 1, 2] and recs[1]["p"] == str(tmp_path)
    records.append_jsonl(tmp_path / "new.jsonl", {"a": 1})  # a new or intact log needs no open first
    records.close_jsonl()
    assert records.read_jsonl(tmp_path / "new.jsonl") == [{"a": 1}]


class _FailingWrite:
    """A log handle whose next write stores half the line, then fails (a full disk)."""

    def __init__(self, f):
        self.f, self.closed = f, False

    def __getattr__(self, name):
        return getattr(self.f, name)

    def write(self, data):
        half = bytes(data)[:len(data) // 2]
        self.f.write(half)
        raise OSError(28, "No space left on device")

    def close(self):
        self.closed = True
        self.f.close()


def test_a_failed_append_leaves_nothing_to_flush_later(tmp_path):
    path = tmp_path / "ledger.jsonl"
    records.open_jsonl(path)
    records.append_jsonl(path, {"call": 1})
    entry = records._log(path)
    bad = _FailingWrite(entry.f)
    entry.f = bad
    with pytest.raises(OSError):
        records.append_jsonl(path, {"call": 2})
    assert bad.closed and entry.f is None  # the handle is dropped, so no later flush can complete the torn line
    with pytest.raises(records.RecordsDamaged):  # a retry is refused until the owner repairs the tail
        records.append_jsonl(path, {"call": 2})
    records.close_jsonl()  # what atexit runs: nothing is flushed
    assert not path.read_bytes().endswith(b"\n")
    assert records.open_jsonl(path) > 0
    records.append_jsonl(path, {"call": 2})
    records.close_jsonl(path)
    assert records.read_jsonl(path) == [{"call": 1}, {"call": 2}]  # one line per call, none duplicated


def test_a_record_must_be_one_line_and_json(tmp_path):
    path = tmp_path / "log.jsonl"
    with pytest.raises(TypeError):
        records.append_jsonl(path, {"bad": object()})
    records.close_jsonl(path)
    assert records.read_jsonl(path) == []
