"""Resume of the loop harness (design §8.3, §8.4, §11).

The records and locks parts (torn JSONL tails, mid-file damage, locks taken over only from a dead holder, failing
closed; the record schema and array files that resume rebuilds from), and the loop-level crash injection: a crash at
every commit-protocol point (after the request is persisted, during the call, after the response, after extraction,
mid-train, after the arrays, after the commit) resumes to records equal to an uninterrupted run, with the scripted
proposer called once per attempt (twice only for a crash during the call); the soft stop (STOP written during a
session); index 0 scored inside a CPU slot; the starter cache tied to the stream permutation and compared with a
ref-hpo pair; host-evaluated control proposals (parameters that do not survive JSON are refused; a crash after the
response resumes to the same records). The process-level kill is in test_loop_e2e.py.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

import numpy as np
import pytest

from harness import records


def test_torn_tail_is_skipped(tmp_path):
    path = tmp_path / "proposals.jsonl"
    path.write_bytes(b'{"a":0}\n{"a":1}\n{"a":2}')  # the last line was never committed (no newline)
    assert [r["a"] for r in records.read_jsonl(path)] == [0, 1]
    path.write_bytes(b'{"a":0}\n{"a":1}\n')
    assert [r["a"] for r in records.read_jsonl(path)] == [0, 1]
    assert records.read_jsonl(tmp_path / "missing.jsonl") == []


@pytest.mark.parametrize("damage", [b'{"a":\n', b"[1, 2]\n", b"\n", b'{"a":"\xff"}\n', b'\x00\x00\x00\n'])
def test_mid_file_damage_raises(tmp_path, damage):
    path = tmp_path / "proposals.jsonl"
    path.write_bytes(b'{"a":0}\n' + damage + b'{"a":2}\n')
    with pytest.raises(records.RecordsDamaged):
        records.read_jsonl(path)


def _write_lock(path, rec) -> None:
    path.write_text(json.dumps(rec), encoding="utf-8")


def test_lock_is_exclusive_and_released_only_by_its_holder(tmp_path):
    lock = tmp_path / "run.lock"
    assert records.take_lock(lock, purpose="test")
    held = records.lock_holder(lock)
    assert held["pid"] == os.getpid() and held["created"] == records.SELF_CREATED and held["purpose"] == "test"
    assert not records.take_lock(lock)  # held by this live process
    _write_lock(lock, {"pid": os.getpid(), "created": records.SELF_CREATED + 1})
    assert not records.release_lock(lock) and lock.exists()  # not ours: left alone
    lock.unlink()
    assert records.take_lock(lock) and records.release_lock(lock) and not lock.exists()


def test_stale_lock_is_taken_over_only_when_the_holder_is_dead(tmp_path):
    lock = tmp_path / "run.lock"
    _write_lock(lock, {"pid": os.getpid(), "created": records.SELF_CREATED + 1})  # a reused pid: dead holder
    assert records.take_lock(lock) and records.lock_holder(lock)["created"] == records.SELF_CREATED
    records.release_lock(lock)

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        created = records.process_created(proc.pid)
        assert created is not None and records.process_alive(proc.pid, created)
        _write_lock(lock, {"pid": proc.pid, "created": created})
        assert not records.take_lock(lock)  # live holder in another process
        _write_lock(lock, {"pid": proc.pid})  # no creation time to compare: alive while the pid runs
        assert not records.take_lock(lock)
        _write_lock(lock, {"pid": proc.pid, "created": "2026-10-04T00:00:00"})  # another tool's format
        assert not records.take_lock(lock)
    finally:
        proc.kill()
        proc.wait()
    assert not records.process_alive(proc.pid, created)  # exited (our handle keeps the process object)
    _write_lock(lock, {"pid": proc.pid, "created": created})
    assert records.take_lock(lock)
    records.release_lock(lock)


def test_liveness_fails_closed(tmp_path, monkeypatch):
    lock = tmp_path / "run.lock"
    _write_lock(lock, {"pid": 4242, "created": 1})
    monkeypatch.setattr(records, "_probe", lambda pid: (records._UNKNOWN, None))  # e.g. access denied
    assert records.process_alive(4242, 1) and not records.take_lock(lock)

    def broken(pid):
        raise OSError("ctypes failed")

    monkeypatch.setattr(records, "_probe", broken)
    assert records.process_alive(4242, 1) and not records.take_lock(lock)
    monkeypatch.undo()
    for content in (b"", b"{", b'{"pid": "4242"}', b"[]"):  # mid-write or damaged: a person decides
        lock.write_bytes(content)
        assert not records.take_lock(lock)
        assert lock.read_bytes() == content


def test_racing_takers_of_a_stale_lock_produce_one_holder(tmp_path):
    lock = tmp_path / "slot.lock"
    for _ in range(20):
        _write_lock(lock, {"pid": os.getpid(), "created": records.SELF_CREATED + 7})
        barrier, wins = threading.Barrier(8), []

        def taker(barrier=barrier, wins=wins) -> None:
            barrier.wait()
            if records.take_lock(lock, purpose="race"):
                wins.append(1)

        threads = [threading.Thread(target=taker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(wins) == 1 and records.lock_holder(lock)["created"] == records.SELF_CREATED
        assert not (tmp_path / "slot.lock.takeover").exists()
        records.release_lock(lock)


def test_wait_lock_times_out_on_a_live_holder(tmp_path):
    lock = tmp_path / "draw.lock"
    assert records.take_lock(lock)
    with pytest.raises(TimeoutError):
        records.wait_lock(lock, timeout_s=0.3, poll_s=0.05)
    records.release_lock(lock)
    records.wait_lock(lock, timeout_s=1.0)
    assert records.release_lock(lock)


def test_release_waits_out_readers_and_never_raises(tmp_path, monkeypatch):
    """Readers holding a lock file open (a sharing violation on Windows) for seconds delay a release; they never
    make it raise inside a ``finally``."""
    lock = tmp_path / "draw.lock"
    real_unlink, refusals = os.unlink, {"left": 40}  # the old code gave up (and raised) after 10 refusals

    def busy(path, *a, **kw):
        if os.fspath(path) == os.fspath(lock) and refusals["left"] > 0:
            refusals["left"] -= 1
            raise PermissionError(13, "The process cannot access the file because it is being used")
        return real_unlink(path, *a, **kw)

    monkeypatch.setattr(os, "unlink", busy)
    monkeypatch.setattr(records, "UNLINK_BUDGET_S", 60.0)
    monkeypatch.setattr(records.time, "sleep", lambda s: None)
    assert records.take_lock(lock) and records.release_lock(lock) and not lock.exists()
    assert refusals["left"] == 0
    refusals["left"] = 10 ** 9  # readers that never let go: False after the budget, the lock still there
    monkeypatch.setattr(records, "UNLINK_BUDGET_S", 0.05)
    assert records.take_lock(lock) and records.release_lock(lock) is False and lock.exists()
    refusals["left"] = 0
    assert records.release_lock(lock) and not lock.exists()


# the record schema and array files (§5.7, §5.8) -------------------------------------------------------------------
# §5.7's table, copied from the design text (``attempt a`` is the field ``a``; arrays are named without their size)
DESIGN_FIELDS = """
run_id loop_id namespace instance_id card_hash draw n_val arm disclosure K proposer_label proposer_kind eval_mode a t k
parent_attempt incumbent_after created_utc committed_utc
proposal_sha256 executed_sha256 code_bytes code_path diff_path diff_added diff_removed summary summary_source
static_flags fit_seed seed_policy
call_ids tries provider upstream_provider model_requested model_returned tier_requested service_tier reasoning_effort
max_tokens input_tokens cached_input_tokens output_tokens reasoning_tokens finish_reason truncated_reply api_seconds
cost_usd_list cost_usd_provider flags prompt_sha256 prompt_bytes window_valid_shown window_failed_shown
status failure_stage failure_kind failed_at failure_detail shown_text redactions
train_seconds predict_seconds predict_timeout_s predict_headroom_used stage_b_headroom_used cv_seconds_used train_rc
predict_rc oom_killed
launch_retries
output_bytes slot_wait_seconds host_score_seconds host_fit_seconds host_predict_us_per_row untrusted_fit_seconds
purity_checked purity_sampled purity_ok purity_max_diff evaluations_discarded stage_reached
V_ll V_err V2_ll V2_err TR_ll TR_err T_ll T_ll_se T_err T_err_se T_rows T_ll_prefix T_err_prefix cv_ll cv_fold_ll
shadow_ll shadow_err oracle_max_err
dV sd_dV corr_v_parent dV2 dT_ll se_dT_ll dT_err se_dT_err dT_ll_prefix se_dT_ll_prefix dT_full delta_headroom
delta_se delta delta_binding near_delta label label_rows label_status
rule feedback_value feedback_text eta would_accept accepted accept_blocked
cpu_seconds llm_cost_usd
arrays_path pred_path artifact_path artifact_sha256
""".split()


def test_the_record_fields_are_the_design_table():
    assert len(DESIGN_FIELDS) == len(set(DESIGN_FIELDS)) and set(records.FIELDS) == set(DESIGN_FIELDS)
    rec = records.new_record(a=3)
    assert list(rec) == list(records.FIELDS) and rec["a"] == 3 and rec["status"] is None
    with pytest.raises(KeyError):
        records.new_record(attempt=3)


def _rec(**kw):
    base = dict(a=5, t=4, proposer_kind="llm", status="valid", accepted=False, parent_attempt=2)
    return records.new_record(**{**base, **kw})


@pytest.mark.parametrize("ok", [
    dict(),
    dict(a=0, t=0, proposer_kind="starter", parent_attempt=None, accepted=True),
    dict(a=0, t=0, proposer_kind="c2-base", parent_attempt=None, accepted=True),
    dict(status="failed", t=None, failure_stage="reply", failure_kind="truncated"),
    dict(status="failed", t=None, failure_stage="predict", failure_kind="impure"),
    dict(status="failed", t=None, failure_stage="predict", failure_kind="predict_timeout", failed_at="completion"),
    dict(status="failed", t=None, failure_stage="cv", failure_kind="cv_invalid"),
    dict(accept_blocked="predict_headroom", would_accept=True, predict_headroom_used=0.9),  # §4.6: valid, not accepted
    dict(status="failed", t=None, failure_stage="predict", failure_kind="impure", predict_headroom_used=0.95),
])
def test_check_record_accepts_consistent_records(ok):
    records.check_record(_rec(**ok))


@pytest.mark.parametrize("bad", [
    dict(status="done"),
    dict(proposer_kind="gpt"),
    dict(a=None), dict(a=-1), dict(a=True),
    dict(a=0, t=0, proposer_kind="llm", parent_attempt=None, accepted=True),  # index 0 is the starter
    dict(a=0, t=0, proposer_kind="starter", parent_attempt=None, accepted=False),
    dict(a=0, t=0, proposer_kind="starter", parent_attempt=3, accepted=True),
    dict(proposer_kind="starter"),  # the starter only at index 0
    dict(failure_kind="train_error"),  # a valid attempt has no failure fields
    dict(failure_stage="predict"),
    dict(failed_at="completion"),
    dict(status="failed", t=None, failure_stage="reply", failure_kind="train_error"),  # kind of another stage
    dict(status="failed", t=None, failure_stage="api", failure_kind="model_mismatch"),  # infrastructure, no record
    dict(status="failed", t=None, failure_stage="predict", failure_kind="full_timeout"),  # not a failure (§3.4)
    dict(status="failed", t=None, failure_stage="predict", failure_kind="invalid_proba", failed_at="completion"),
    dict(status="failed", t=None, failure_stage="train", failure_kind="predict_error", failed_at="completion"),
    dict(status="failed", t=None, failure_stage="predict", failure_kind="predict_error", failed_at="train"),
    dict(status="failed", t=None, failure_stage="train", failure_kind="train_error", accepted=True),
    dict(status="failed", t=4, failure_stage="train", failure_kind="train_error"),  # no t for a failed attempt
    dict(accept_blocked="predict_headroom", accepted=True),  # §4.6: a blocked proposal is never accepted
    dict(accept_blocked="slow"),  # an unknown reason
    dict(status="failed", t=None, failure_stage="predict", failure_kind="impure", accept_blocked="predict_headroom"),
    dict(a=0, t=0, proposer_kind="starter", parent_attempt=None, accepted=True, accept_blocked="predict_headroom"),
])
def test_check_record_refuses_inconsistent_records(bad):
    with pytest.raises(ValueError):
        records.check_record(_rec(**bad))
    rec = _rec()
    rec["extra"] = 1
    with pytest.raises(ValueError):
        records.check_record(rec)


def test_array_files_use_the_storage_dtypes(tmp_path):
    g = np.random.default_rng(1)
    n, R, T = 200, 3, 5000
    rows = {"v_ll": g.random(n), "v_err": (g.random(n) > 0.5).astype(float), "v2_ll": g.random(n),
            "v2_err": np.zeros(n), "tr_ll": g.random(300), "tr_err": np.ones(300), "t_ll": g.random(T),
            "t_err": g.random(T), "sh_ll": g.random((R, n)), "sh_err": (g.random((R, n)) > 0.5).astype(float),
            "cv_oof_ll": g.random(300)}
    out = records.write_arrays(tmp_path / "a0001" / "arrays.npz", rows, tmp_path / "tmp")
    back = records.read_arrays(tmp_path / "a0001" / "arrays.npz")
    want = {"v_ll": "f8", "v_err": "f8", "v2_ll": "f8", "v2_err": "f8", "tr_ll": "f8", "tr_err": "f8", "t_ll": "f4",
            "sh_ll": "f4", "sh_err": "u1", "cv_oof_ll": "f8"}
    assert {k: v.dtype.str[1:] for k, v in back.items()} == want and set(out) == set(want)  # t_err not stored
    assert np.array_equal(back["v_ll"], rows["v_ll"]) and np.array_equal(back["sh_err"], rows["sh_err"])
    assert np.allclose(back["t_ll"], rows["t_ll"], rtol=1e-7) and back["sh_ll"].shape == (R, n)
    assert os.listdir(tmp_path / "a0001") == ["arrays.npz"] and os.listdir(tmp_path / "tmp") == []
    with pytest.raises(ValueError):  # error rows must be 0/1 to survive uint8
        records.write_arrays(tmp_path / "x.npz", {"sh_err": np.full((R, n), 0.5)}, tmp_path / "tmp")
    inc = {k: v for k, v in rows.items() if k in records.INCUMBENT_KEYS}
    records.write_incumbent(tmp_path / "incumbent-a0001.npz", inc, tmp_path / "tmp")
    back = records.read_arrays(tmp_path / "incumbent-a0001.npz")
    assert set(back) == set(records.INCUMBENT_KEYS) and all(v.dtype == np.float64 for v in back.values())
    assert np.array_equal(back["t_ll"], rows["t_ll"])  # float64: the online rules read these
    records.write_incumbent(tmp_path / "real.npz", {k: v for k, v in inc.items() if not k.startswith("sh_")},
                            tmp_path / "tmp")  # no shadow sets on real data
    with pytest.raises(ValueError):
        records.write_incumbent(tmp_path / "y.npz", {k: v for k, v in inc.items() if k != "t_err"}, tmp_path / "tmp")


def test_write_atomic_needs_a_temporary_folder_outside_the_mounts(tmp_path):
    with pytest.raises(TypeError):
        records.write_atomic(tmp_path / "x.txt", b"x")  # no default: every caller names it
    for mount in ("full", "A-m200000", "B-m600000", "model", "work", "data", "out"):
        folder = tmp_path / "attempt" / mount
        with pytest.raises(ValueError):
            records.write_atomic(folder / "train.py", "print(1)\n", folder)
        assert not folder.exists() or os.listdir(folder) == []
    work = tmp_path / "attempt" / "work"
    records.write_atomic(work / "train.py", "print(1)\n", tmp_path / "tmp")
    assert os.listdir(work) == ["train.py"] and os.listdir(tmp_path / "tmp") == []


# loop-level crash injection (§8.3) --------------------------------------------------------------------------------
from loop_fakes import Crash, LoopKit, crash_at, science  # noqa: E402

from harness import config  # noqa: E402
from harness.loop import FAULT_POINTS, LoopBusy  # noqa: E402
from harness.proposer import ScriptedProposer  # noqa: E402

K4 = {"K": 4}  # the e2e script: a1-a2 valid, a3 syntax error, a4 valid, a5 train error, a6 valid
ALL_CALLS = [1, 2, 3, 4, 5, 6]


@pytest.fixture(scope="module")
def reference(loop_data, tmp_path_factory):
    kit = LoopKit(tmp_path_factory.mktemp("ref"), loop_data, K4)
    proposer = ScriptedProposer({"script": "e2e"})
    info = kit.loop(proposer).run()
    assert info["exit_reason"] == "done" and info["attempts"] == 6 and proposer.calls == ALL_CALLS
    return science(kit.records())


@pytest.mark.parametrize("point", FAULT_POINTS)
def test_a_crash_at_every_point_resumes_to_the_uninterrupted_records(loop_data, tmp_path, reference, point):
    kit = LoopKit(tmp_path, loop_data, K4)
    p1 = ScriptedProposer({"script": "e2e"})
    with pytest.raises(Crash):
        kit.loop(p1, fault=crash_at(point, 4)).run()
    kit.kill()
    p2 = ScriptedProposer({"script": "e2e"})
    assert kit.loop(p2).run()["exit_reason"] == "done"
    assert science(kit.records()) == reference
    assert sorted(p1.calls + p2.calls) == sorted(ALL_CALLS + ([4] if point == "during_call" else []))
    a4 = kit.loop_dir() / "attempts" / "a0004"
    tries = sorted(f.name for f in a4.glob("response-*.json"))
    if point in ("after_request", "during_call"):  # the first try may have been sent: never reused as an index
        assert tries == ["response-1.json"] and kit.records()[4]["tries"] == 2
    else:
        assert tries == ["response-0.json"]
    assert len(list(kit.loop_dir().glob("incumbent-a*.npz"))) == 1  # superseded incumbents cleaned up


def test_an_unusable_stored_response_is_not_reused(loop_data, tmp_path, reference):
    kit = LoopKit(tmp_path, loop_data, K4)
    with pytest.raises(Crash):
        kit.loop(ScriptedProposer({"script": "e2e"}), fault=crash_at("after_request", 2)).run()
    kit.kill()
    bad = {"type": "reply", "content": "SUMMARY: UNUSABLE\n```python\ndef fit(X, y, seed): pass\n"
                                       "def predict_proba(m, X): pass\n```\n", "finish_reason": "stop",
           "usable": False, "meta": {}, "try": 0}
    records.write_json(kit.loop_dir() / "attempts" / "a0002" / "response-0.json", bad, tmp_path / "tmp")
    p2 = ScriptedProposer({"script": "e2e"})
    kit.loop(p2).run()
    assert p2.calls[0] == 2 and science(kit.records()) == reference
    assert "UNUSABLE" not in json.dumps(kit.records())


def test_a_changed_spec_or_a_live_lock_refuses_to_resume(loop_data, tmp_path):
    kit = LoopKit(tmp_path, loop_data, K4)
    with pytest.raises(Crash):
        kit.loop(fault=crash_at("after_commit", 2)).run()
    kit.kill()
    changed = config.pin(kit.spec, delta_headroom=0.002)
    with pytest.raises(config.SpecMismatch, match="delta_headroom"):
        kit.loop(spec=changed).run()
    moved = config.pin(kit.spec, host_packages={**kit.spec.host_packages, "numpy": "0.0.1"})  # a uv.lock change
    with pytest.raises(config.SpecMismatch, match="host_packages"):
        kit.loop(spec=moved).run()
    lock = kit.loop_dir() / "lock.json"
    assert records.take_lock(lock)  # a live holder (this process)
    with pytest.raises(LoopBusy):
        kit.loop().run()
    records.release_lock(lock)
    assert kit.loop().run()["exit_reason"] == "done"


def test_a_torn_tail_is_repaired_and_mid_file_damage_raises(loop_data, tmp_path, reference):
    kit = LoopKit(tmp_path, loop_data, K4)
    with pytest.raises(Crash):
        kit.loop(fault=crash_at("after_arrays", 4)).run()
    kit.kill()
    log = kit.loop_dir() / "proposals.jsonl"
    with open(log, "ab") as f:
        f.write(b'{"a": 4, "status": "va')  # a commit line the crash cut short
    assert kit.loop().run()["exit_reason"] == "done" and science(kit.records()) == reference
    kit.kill()
    lines = log.read_bytes().split(b"\n")
    lines[2] = b'{"a": 2, broken'
    log.write_bytes(b"\n".join(lines))
    with pytest.raises(records.RecordsDamaged):
        kit.loop().run()


def test_stop_is_removed_at_session_start(loop_data, tmp_path):
    from loop_fakes import config_dict, roots

    from harness import runner

    rts = roots(tmp_path)
    cfg = config.parse_config(config_dict(K=2))
    runner.stop("s1", rts)
    out = runner.Session(cfg, "s1", runner.Options(fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done" and not (rts.raw / "s1" / "STOP").exists()
    start = [r for r in records.read_jsonl(rts.committed / "s1" / "sessions.jsonl") if r["type"] == "start"]
    assert start[0]["stop_removed"] is not None
    cfg4 = config.parse_config(config_dict(K=4, experiment="m1-test4"))
    with pytest.raises(runner.RunRefused):  # another config under the same run id
        runner.Session(cfg4, "s1", runner.Options(fake_sandbox=True), rts, loop_data).run()
    out = runner.Session(cfg4, "s2", runner.Options(fake_sandbox=True, max_minutes=0.0), rts, loop_data).run()
    assert out["exit_reason"] == "time limit"


def test_a_stop_during_a_session_ends_it_after_the_attempt_in_progress(loop_data, tmp_path, reference):
    """F11 (§8.4): STOP written mid-session lets the attempt in progress commit, starts no new one, exits 'stopped by
    request' and keeps the stream; the next session removes STOP and resumes to the uninterrupted records."""
    from loop_fakes import config_dict, roots

    from harness import runner, streams

    rts = roots(tmp_path)
    cfg = config.parse_config(config_dict(**K4))

    def stop_after(point: str, a: int) -> None:
        if point == "mid_train" and a == 2:  # STOP arrives while attempt 2 trains
            runner.stop("soft", rts)

    out = runner.Session(cfg, "soft", runner.Options(fake_sandbox=True), rts, loop_data, fault=stop_after).run()
    loop_dir = rts.raw / "soft" / "loops" / cfg.loops[0].loop_id
    assert out["exit_reason"] == "stopped by request" and (rts.raw / "soft" / "STOP").exists()
    recs = records.read_jsonl(loop_dir / "proposals.jsonl")
    assert [r["a"] for r in recs] == [0, 1, 2]  # attempt 2 was committed ...
    assert sorted(p.name for p in (loop_dir / "attempts").iterdir()) == ["a0000", "a0001", "a0002"]  # ... no a3
    assert records.read_json(loop_dir / "loop.json")["exit_reason"] == "stopped by request"
    assert len([p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()]) == 1  # kept: run not done
    out = runner.Session(cfg, "soft", runner.Options(fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done" and not (rts.raw / "soft" / "STOP").exists()
    assert science(records.read_jsonl(loop_dir / "proposals.jsonl")) == reference
    starts = [r for r in records.read_jsonl(rts.committed / "soft" / "sessions.jsonl") if r["type"] == "start"]
    assert starts[0]["stop_removed"] is None and starts[1]["stop_removed"] is not None
    assert [p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()] == []  # the run is complete


def test_index0_is_scored_inside_a_cpu_slot(loop_data, tmp_path, monkeypatch):
    """F2 / BRK-06 (§8.1): host scoring and array persistence hold a slot, index 0 included."""
    from harness.loop import Loop

    kit = LoopKit(tmp_path, loop_data, {"K": 1})
    held, real = [], Loop._score

    def spy(self, pred, m, parent):
        held.append((parent is None, kit.slots.in_use()))
        return real(self, pred, m, parent)

    monkeypatch.setattr(Loop, "_score", spy)
    kit.loop().run()
    assert held[0] == (True, 1) and all(n == 1 for _, n in held)


def test_the_starter_cache_is_tied_to_the_stream_permutation(loop_data, tmp_path):
    """SI-01: the cached predictions are in stream order, so the cache's identity holds the permutation (and the
    host packages and image); index 0 refuses a cache built on another permutation."""
    from harness import starter
    from harness.loop import HarnessError

    kit = LoopKit(tmp_path, loop_data, {"K": 1})
    ident = starter._identity(kit.dd, kit.stream, loop_data.key, kit.evaluator)
    assert starter._load(kit.starter.path, ident) is not None
    for k, v in (("perm_sha256", "0" * 64), ("host_packages", {**ident["host_packages"], "numpy": "0.0.1"}),
                 ("image_id", "sha256:" + "0" * 64), ("eval_mode", "host")):
        assert starter._load(kit.starter.path, {**ident, k: v}) is None, k  # rebuilt, never reused
    kit.starter.meta["perm_sha256"] = "0" * 64
    with pytest.raises(HarnessError, match="permutation"):
        kit.loop().run()


def test_the_starter_is_compared_with_a_ref_hpo_pair_where_one_exists(loop_data, tmp_path):
    """F8 (§5.3): T_0 against the pair's T_start (same draw and card), logged; otherwise 'no pair'."""
    from harness import starter

    kit = LoopKit(tmp_path, loop_data, {"K": 1})
    assert starter.compare_ref_pair(kit.dd, kit.starter.meta, tmp_path / "none")["result"] == "no pair"
    run = tmp_path / "ref-hpo" / "refhpo-x"
    run.mkdir(parents=True)
    pair = {"pair": kit.dd.name, "card_hash": kit.dd.card_hash, "T_start": 0.25, "n_private": 6000}
    other = {**pair, "card_hash": "0" * 64, "T_start": 9.0}  # another card: never compared
    (run / "pairs-pilot-w0.jsonl").write_text(json.dumps(other) + "\n" + json.dumps(pair) + "\n", encoding="utf-8")
    got = starter.compare_ref_pair(kit.dd, kit.starter.meta, tmp_path / "ref-hpo")
    assert got["pair"] == "refhpo-x/pairs-pilot-w0.jsonl" and got["T_start"] == 0.25
    assert got["diff"] == pytest.approx(kit.starter.meta["T_ll"] - 0.25)


# host-evaluated control proposals (BRK-04) ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def host_ev():
    from loop_fakes import logistic_factory

    from harness import evaluator

    if "test-logistic" not in evaluator.FACTORIES:
        evaluator.register_factory("test-logistic", logistic_factory)
    ev = evaluator.HostEvaluator()
    yield ev
    ev.close()


CONTROL = {"K": 2, "proposer": {"label": "c3r", "kind": "c3-random"}}
STEPS = [{"factory": "test-logistic", "params": {"C": 0.3}}, {"factory": "test-logistic", "params": {"C": 3.0}}]


def test_a_control_crash_after_its_response_resumes_to_the_same_records(loop_data, tmp_path, host_ev):
    """BRK-04: a resumed control attempt evaluates the persisted proposal, as the first run does."""
    from loop_fakes import ControlScript

    ref = LoopKit(tmp_path / "ref", loop_data, CONTROL)
    ref.env.evaluator = host_ev
    assert ref.loop(ControlScript(STEPS)).run()["exit_reason"] == "done"
    # m_n = 30 x 200 covers all 6,000 private rows: stage B is empty and a completion predicts nothing (no 0-s limit)
    assert ref.records()[1]["accepted"] and ref.records()[1]["dT_full"] is not None
    kit = LoopKit(tmp_path / "crash", loop_data, CONTROL)
    kit.env.evaluator = host_ev
    p1 = ControlScript(STEPS)
    with pytest.raises(Crash):
        kit.loop(p1, fault=crash_at("after_response", 1)).run()
    kit.kill()
    p2 = ControlScript(STEPS)
    assert kit.loop(p2).run()["exit_reason"] == "done"
    assert science(kit.records()) == science(ref.records()) and p1.calls + p2.calls == [1, 2]


@pytest.mark.parametrize("params", [{"class_weight": {0: 1.0, 1: 3.0}}, {"C": 0.3, "bounds": (1, 2)}])
def test_control_parameters_that_do_not_survive_json_are_refused(loop_data, tmp_path, host_ev, params):
    """BRK-04: an int-keyed dict or a tuple would come back changed from response.json, so the fit would differ
    from the record (and a resume from the first run): refused before anything is persisted."""
    from loop_fakes import ControlScript

    from harness.loop import HarnessError

    kit = LoopKit(tmp_path, loop_data, CONTROL)
    kit.env.evaluator = host_ev
    with pytest.raises(HarnessError, match="do not survive JSON"):
        kit.loop(ControlScript([{"factory": "test-logistic", "params": params}])).run()
    assert list((kit.loop_dir() / "attempts" / "a0001").glob("response-*.json")) == []
