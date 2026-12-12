"""End to end on the fake sandbox (design §3.1, §8, §10.1's checks without Docker or a key).

A K = 12 scripted F1 loop run by the runner: everything a run writes (records, arrays, predictions, the incumbent and
its artifact, meta.json, sessions.jsonl, status.json, partition.json, the starter cache), every stored prompt
rebuilt byte-identically from the commit log, and the stream deleted when no lease remains. Then the same run
killed hard mid-run in its own process (``proc.kill``: no ``finally`` runs) and resumed: the records equal the
uninterrupted run's, with one record per attempt and no repeated call except, at most, the one in flight. Then four
loops on one draw in a staged run on four loop threads (each equal to the same loop run alone), and the session's own
duties: the heartbeat during preparation, scrubbed committed files, owner-repaired logs, the fake sandbox's limits
and the disk projection.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from harness import config, prompt, records, runner, streams
from harness.config import LoopSpec
from harness.evaluator import EvalResult
from harness.starter import SCMDataSource
from loop_fakes import KEY, config_dict, roots, science

TESTS = Path(__file__).resolve().parent
CFG = config_dict()  # K = 12, max_attempts 24, the e2e script, F1, n = 200, R = 30


@pytest.fixture(scope="module")
def reference(loop_data, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ref")
    rts = roots(tmp)
    cfg = config.parse_config(CFG)
    out = runner.Session(cfg, "ref", runner.Options(fake_sandbox=True), rts, loop_data).run()
    loop_id = cfg.loops[0].loop_id
    loop_dir = rts.raw / "ref" / "loops" / loop_id
    return {"tmp": tmp, "roots": rts, "out": out, "loop_id": loop_id, "dir": loop_dir,
            "records": records.read_jsonl(loop_dir / "proposals.jsonl")}


def test_the_run_writes_every_file(reference, loop_data):
    ref, rts = reference, reference["roots"]
    recs, d = ref["records"], ref["dir"]
    assert ref["out"]["exit_reason"] == "done" and ref["out"]["loops"][ref["loop_id"]]["K_reached"] == 12
    assert [r["a"] for r in recs] == list(range(len(recs))) and recs[-1]["t"] == 12 and recs[-1]["k"] == 12
    kinds = {(r["failure_stage"], r["failure_kind"]) for r in recs if r["status"] == "failed"}
    assert {("reply", "syntax_error"), ("train", "train_error")} <= kinds
    assert any(r["truncated_reply"] for r in recs) and all(records.check_record(r) for r in recs)
    for r in recs:
        if r["V_ll"] is None:
            continue
        arr = records.read_arrays(d / r["arrays_path"])
        assert arr["v_ll"].shape == (200,) and arr["sh_ll"].shape == (30, 200) and arr["t_ll"].size == r["T_rows"]
        assert len(r["shadow_ll"]) == 30 and r["oracle_max_err"] <= 1e-8
        if r["status"] == "valid" and r["a"] > 0:
            pred = np.load(d / r["pred_path"], allow_pickle=False)  # store_predictions "llm": reply proposals
            assert pred.shape == (loop_data.layout.n_rows, 2)
    inc = [r for r in recs if r["accepted"]][-1]
    assert [p.name for p in d.glob("incumbent-a*.npz")] == [f"incumbent-a{inc['a']:04d}.npz"]
    arts = config.mount_root(local=rts.local) / "a" / config.opaque_id("ref", ref["loop_id"])  # B2: opaque names
    if inc["a"] > 0:
        assert sorted(p.name for p in arts.iterdir()) == sorted([config.opaque_id("ref", ref["loop_id"],
                                                                                  f"a{inc['a']:04d}"), "identity.json"])
        assert records.read_json(arts / "identity.json")["loop_id"] == ref["loop_id"]
        assert inc["artifact_sha256"] and (Path(inc["artifact_path"]) / "model" / "model.pkl").is_file()
    meta = records.read_json(rts.committed / "ref" / "meta.json")
    assert meta["start"]["evaluator"] == "fake-sandbox" and meta["final"]["loops_done"] == 1
    assert meta["start"]["template_version"] == prompt.TEMPLATE_VERSION and meta["start"]["prereg_version"] is None
    assert [s["type"] for s in records.read_jsonl(rts.committed / "ref" / "sessions.jsonl")] == ["start", "exit"]
    assert records.read_json(rts.committed / "ref" / "partition.json")["evaluator"] == "fake-sandbox"
    st = runner.status("ref", rts)
    assert st["loops"][ref["loop_id"]]["state"] == "done" and st["age_seconds"] >= 0
    assert [p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()] == []  # no live lease: deleted
    assert list((rts.raw / "draws").glob("pilot-test-binary-d0-*-fake-sandbox"))
    info = records.read_json(d / "loop.json")
    assert info["sigma0_ll"] > 0 and info["T_0"] == recs[0]["T_ll"]


def test_every_prompt_rebuilds_from_the_commit_log(reference, loop_data):
    recs, d = reference["records"], reference["dir"]
    spec = LoopSpec.from_json(records.read_json(d / "spec.json"))
    inst = loop_data.instance(spec.instance_id)
    X, P, err = loop_data.private(inst)
    tr = SCMDataSource(inst, KEY, spec.namespace, spec.draw, X, P, err, loop_data.layout).train()
    s = prompt.settings_from_spec(spec)
    system = prompt.render_system(s, tr.X.shape[1], 2, prompt.data_summary(tr.X, tr.y, 2))
    for r in recs[1:]:
        a = r["a"]
        before = recs[:a]
        inc = [x for x in before if x["accepted"]][-1]
        code = (d / "attempts" / f"a{inc['a']:04d}" / "train.py").read_text(encoding="utf-8")
        p = prompt.build(s, system, json.loads(json.dumps(before)), inc, code, before[-1]["k"])
        req = records.read_json(d / "attempts" / f"a{a:04d}" / "request.json")
        assert p.sha256 == req["prompt_sha256"] == r["prompt_sha256"] and p.messages == req["messages"], a
        assert (p.n_bytes, p.window_valid_shown, p.window_failed_shown) == (r["prompt_bytes"], r["window_valid_shown"],
                                                                            r["window_failed_shown"])


def test_a_hard_kill_and_resume_give_the_uninterrupted_records(reference, loop_data, tmp_path, monkeypatch):
    cfg_path = tmp_path / "m1-test.json"
    cfg_path.write_text(json.dumps(CFG), encoding="utf-8")
    cmd = [sys.executable, str(TESTS / "loop_fakes.py"), "--data", str(loop_data.folder), "--root", str(tmp_path),
           "run", "--config", str(cfg_path), "--run-id", "kill1", "--fake-sandbox"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    log = tmp_path / "proposals.jsonl"
    loop_dir = tmp_path / "raw" / "kill1" / "loops" / reference["loop_id"]
    with open(tmp_path / "first.log", "wb") as out:
        proc = subprocess.Popen(cmd, cwd=str(TESTS.parent), env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline and proc.poll() is None:
                if (loop_dir / "proposals.jsonl").exists() and \
                        len(records.read_jsonl(loop_dir / "proposals.jsonl")) >= 7:
                    break
                time.sleep(0.2)
            assert proc.poll() is None, (tmp_path / "first.log").read_text(encoding="utf-8", errors="replace")
        finally:
            proc.kill()  # a hard kill: no finally block of the runner runs
            proc.wait(60)
    killed_at = len(records.read_jsonl(loop_dir / "proposals.jsonl"))
    assert killed_at < len(reference["records"])
    assert (tmp_path / "raw" / "kill1" / "run.lock").exists()  # left behind by the dead runner
    second = subprocess.run(cmd, cwd=str(TESTS.parent), env=env, capture_output=True, timeout=900)
    assert second.returncode == 0, second.stdout.decode(errors="replace") + second.stderr.decode(errors="replace")
    recs = records.read_jsonl(loop_dir / "proposals.jsonl")
    assert science(recs) == science(reference["records"])
    tries = {int(p.name[1:]): len(list(p.glob("response-*.json"))) for p in (loop_dir / "attempts").iterdir()}
    repeated = [a for a, n in tries.items() if n > 1]
    assert all(n <= 2 for n in tries.values()) and len(repeated) <= 1 and set(repeated) <= {killed_at}
    sessions = records.read_jsonl(tmp_path / "committed" / "kill1" / "sessions.jsonl")
    assert [s["type"] for s in sessions] == ["start", "start", "exit"]  # the killed session wrote no exit
    rts = roots(tmp_path)
    assert [p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()] == []  # the dead lease is not live
    runner.main(["stop", "--run-id", "kill1"], roots=rts)
    assert (rts.raw / "kill1" / "STOP").exists()
    assert runner.main(["budget", "--config", str(cfg_path)], roots=rts) == 0  # scripted loops reserve nothing
    llm = dict(CFG, proposer={"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m", "tier": "default",
                              "max_tokens": 100}, max_usd=1.0)
    llm_path = tmp_path / "llm.json"
    llm_path.write_text(json.dumps(llm), encoding="utf-8")
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "t", "git_dirty_tracked": False,
                                                               "git_untracked_code": False})
    with pytest.raises(runner.RunRefused, match="paid-run gate"):  # llm loops need a passing red-team (§9.1 item 8)
        runner.main(["run", "--config", str(llm_path), "--run-id", "x"], roots=replace(rts, redteam=tmp_path / "rt"),
                    data=loop_data)

    def no_image():
        raise runner.RunRefused("image check reached")

    monkeypatch.setattr(runner, "check_image", no_image)  # without --fake-sandbox the run goes to the real sandbox
    with pytest.raises(runner.RunRefused, match="image check reached"):
        runner.main(["run", "--config", str(cfg_path), "--run-id", "y"], roots=rts, data=loop_data)
    flag = dict(CFG, code_size_policy="flag")
    flag_path = tmp_path / "flag.json"
    flag_path.write_text(json.dumps(flag), encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="code_size_policy"):
        runner.main(["run", "--config", str(flag_path), "--run-id", "z", "--fake-sandbox"], roots=rts,
                    data=loop_data)


def test_prepare_builds_streams_and_starter_caches_and_keeps_them(loop_data, tmp_path, capsys):
    rts = roots(tmp_path)
    cfg_path = tmp_path / "m1-test.json"
    cfg_path.write_text(json.dumps(dict(CFG, n_val=[200, 2000], shadow_R=3)), encoding="utf-8")
    assert runner.main(["prepare", "--config", str(cfg_path), "--fake-sandbox"], roots=rts, data=loop_data) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["draws"] == ["pilot-test-binary-d0"]
    assert out["starters"]["pilot-test-binary-d0"].endswith("-fake-sandbox")
    kept = [p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()]
    assert len(kept) == 1 and list((kept[0] / "leases").glob("*.json")) == []  # kept for the runs, no lease left
    assert [p.name for p in rts.raw.iterdir()] == ["draws"]  # no run folder
    cache = next((rts.raw / "draws").glob("pilot-test-binary-d0-*-fake-sandbox"))
    meta = records.read_json(cache / "starter.json")
    assert meta["starter_host_diff"] <= 1e-6 and meta["sigma0_ll"] > 0 and len(meta["cv_fold_ll"]) == 5
    assert runner.main(["prepare", "--config", str(cfg_path), "--fake-sandbox"], roots=rts, data=loop_data) == 0
    assert records.read_json(cache / "starter.json")["built_utc"] == meta["built_utc"]  # reused, not rebuilt


# several loops, stages and the session's own duties ------------------------------------------------------------------
GRID = config_dict(K=4, n_val=[200, 2000], arms=["F1", "F3"], shadow_R=2, loops_in_flight=4)  # F3: prefix-scored


class _Tracking(runner.SlotPool):
    """A slot pool that records clashes and the peak number of slots this process holds at once."""
    lock, held, clash, peak = threading.Lock(), set(), [], [0]

    def acquire(self, holder, **kw):
        s = super().acquire(holder, **kw)
        with _Tracking.lock:
            if s.index in _Tracking.held:
                _Tracking.clash.append(s.index)
            _Tracking.held.add(s.index)
            _Tracking.peak[0] = max(_Tracking.peak[0], len(_Tracking.held))
        return s

    def release(self, slot):
        with _Tracking.lock:
            _Tracking.held.discard(slot.index)
        super().release(slot)


def test_concurrent_loops_on_one_draw_equal_their_single_loop_runs(loop_data, tmp_path, monkeypatch):
    """F10, F3, F5/SI-08, BRK-03: a staged run of 4 loops (2 n x 2 arms, one draw; F3 prefix-scored, so stage pairs
    for two m are written while loops run) on 4 loop threads: every loop's records equal the same loop run alone;
    the stream is opened once per session and kept until the run is complete; no slot is shared; the meta start
    block covers every loop from the first stage; evaluators are closed before the streams are released."""
    cfg = config.parse_config(GRID)
    ids = cfg.loop_ids()
    assert len(ids) == 4 and {s.full_scoring for s in cfg.loops} == {"all", "near_delta"}
    order, real_release = [], streams.release
    monkeypatch.setattr(runner.FakeSandboxEvaluator, "close", lambda self: order.append("close"))
    monkeypatch.setattr(streams, "release", lambda *a, **k: order.append("release") or real_release(*a, **k))
    monkeypatch.setattr(runner, "SlotPool", _Tracking)
    rts = roots(tmp_path / "run")
    out = runner.Session(cfg, "conc", runner.Options(only=ids[:1], fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done" and order == ["close", "release"]
    assert len([p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()]) == 1  # staged: kept
    meta = records.read_json(rts.committed / "conc" / "meta.json")
    assert sorted(meta["start"]["loops"]) == sorted(ids) and set(meta["start"]["card_hashes"]) == {"test-binary"}
    assert all(meta["start"]["loops"][i]["experiment_key_id"] for i in ids)
    out = runner.Session(cfg, "conc", runner.Options(loops_in_flight=4, fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done" and not _Tracking.clash and _Tracking.peak[0] >= 2
    assert [p for p in streams.streams_root(rts.local).iterdir() if p.is_dir()] == []  # complete: deleted
    events = records.read_jsonl(rts.raw / "conc" / "events.jsonl")
    assert len([e for e in events if e["event"] == "stream"]) == 2  # one open per session (one draw)
    final = records.read_json(rts.committed / "conc" / "meta.json")["final"]
    assert final["loops_done"] == 4 and len(final["sessions"]) == 2 and final["cpu_core_hours"] > 0
    assert len(final["streams_released"]) == 1 and "git_dirty_tracked" in final["sessions"][0]
    exits = [s for s in records.read_jsonl(rts.committed / "conc" / "sessions.jsonl") if s["type"] == "exit"]
    assert exits[-1]["loops_failed"] == 0 and exits[-1]["cpu_core_hours_session"] > 0
    assert exits[-1]["spend_usd_before"] == exits[-1]["spend_usd_after"] == 0.0
    for i, loop_id in enumerate(ids):
        solo = roots(tmp_path / f"solo{i}")
        runner.Session(cfg, "solo", runner.Options(only=[loop_id], fake_sandbox=True), solo, loop_data).run()
        got = records.read_jsonl(rts.raw / "conc" / "loops" / loop_id / "proposals.jsonl")
        want = records.read_jsonl(solo.raw / "solo" / "loops" / loop_id / "proposals.jsonl")
        assert science(got) == science(want), loop_id


def test_the_heartbeat_runs_while_draws_are_prepared(loop_data, tmp_path, monkeypatch):
    """F17: status.json is rewritten during draw preparation, with the loops shown as 'preparing'."""
    monkeypatch.setattr(runner, "HEARTBEAT_S", 0.05)
    seen, real = [], runner.Session._prepare

    def slow_prepare(self, *a, **k):
        path, deadline = self.raw / "status.json", time.monotonic() + 30
        while time.monotonic() < deadline and not seen:
            try:
                st = records.read_json(path)
            except (OSError, ValueError):
                st = None
            if st and [v["state"] for v in st["loops"].values()] == ["preparing"]:
                seen.append(st["written_utc"])
            time.sleep(0.02)
        return real(self, *a, **k)

    monkeypatch.setattr(runner.Session, "_prepare", slow_prepare)
    out = runner.Session(config.parse_config(config_dict(K=1)), "hb", runner.Options(fake_sandbox=True),
                         roots(tmp_path), loop_data).run()
    assert out["exit_reason"] == "done" and seen


def test_committed_meta_is_scrubbed_and_paused_loops_keep_a_fixed_reason(loop_data, tmp_path, monkeypatch):
    """SI-06: loop.json keeps a fixed exit code ('paused: infrastructure'); the host-side detail (local paths) stays
    in raw files and never reaches the committed meta.json."""
    home = str(Path.home())

    class HomeInfra(runner.FakeSandboxEvaluator):
        def fit(self, h):
            if h.job.a >= 1:
                return EvalResult("fit", "infra", "launch_failed", f"mount source {home}\\AppData\\x is missing")
            return super().fit(h)

    monkeypatch.setattr(runner, "FakeSandboxEvaluator", HomeInfra)
    rts = roots(tmp_path)
    cfg = config.parse_config(config_dict(K=2))
    out = runner.Session(cfg, "sc", runner.Options(fake_sandbox=True), rts, loop_data).run()
    info = records.read_json(rts.raw / "sc" / "loops" / cfg.loops[0].loop_id / "loop.json")
    assert out["exit_reason"] == "paused" and info["exit_reason"] == "paused: infrastructure"
    assert home in info["exit_detail"]  # raw (gitignored)
    for f in ("meta.json", "sessions.jsonl", "partition.json"):
        text = (rts.committed / "sc" / f).read_text(encoding="utf-8")
        assert home not in text and json.dumps(home)[1:-1] not in text, f
    meta = records.read_json(rts.committed / "sc" / "meta.json")
    assert meta["final"]["loops"][cfg.loops[0].loop_id]["exit_reason"] == "paused: infrastructure"


def test_runner_logs_are_repaired_and_events_never_raise(loop_data, tmp_path, monkeypatch, capsys):
    """F7 / SI-07: after a failed append the owner repairs its log (a torn tail) and appends again; an event that
    still cannot be written goes to stderr and never raises into a loop thread."""
    s = runner.Session(config.parse_config(config_dict(K=1)), "logs", runner.Options(fake_sandbox=True),
                       roots(tmp_path), loop_data)
    s.raw.mkdir(parents=True)
    (s.raw / "events.jsonl").write_bytes(b'{"event": "a"}\n{"event": "tor')  # a torn tail, the handle not open
    s.event({"event": "b"})
    assert [e["event"] for e in records.read_jsonl(s.raw / "events.jsonl")] == ["a", "b"]
    assert (s.raw / "events.jsonl").read_bytes().endswith(b"\n")

    def broken(path, rec):
        raise OSError("disk full")

    monkeypatch.setattr(records, "append_jsonl", broken)
    s.event({"event": "c"})  # no exception
    s.error("somewhere", ValueError("x"))  # no exception either
    assert "event not logged" in capsys.readouterr().err
    records.close_jsonl()


def test_the_fake_sandbox_is_refused_for_llm_and_never_stands_in_for_the_sandbox(loop_data, tmp_path):
    """F14 / F15 / SI-05: --fake-sandbox with an LLM proposer is refused permanently; a session without
    --fake-sandbox never evaluates (or builds a starter cache) with the fake: it builds the real SandboxEvaluator."""
    llm = config.parse_config(dict(CFG, proposer={"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "m",
                                                  "tier": "default", "max_tokens": 100}, max_usd=1.0))
    with pytest.raises(runner.RunRefused, match="scripted replies only"):
        runner.refuse_unsupported(list(llm.loops), fake_sandbox=True)
    s = runner.Session(config.parse_config(CFG), "nofake", runner.Options(), roots(tmp_path), loop_data)
    ev = s._evaluator("sandbox")  # built without any Docker call; never the fake
    assert isinstance(ev, runner.SandboxEvaluator) and not isinstance(ev, runner.FakeSandboxEvaluator)
    assert ev.work_root == (s.mount / "w").resolve() and ev.token == s.token
    assert s.mount == (s.local / "mnt").resolve()  # a LOCAL override (tests) puts MOUNT under it
    assert isinstance(s._evaluator("host"), runner.HostEvaluator)
    s._close_evaluators()


def test_the_disk_projection_counts_predictions_only_where_they_are_kept():
    """F1 / BRK-01: under store_predictions "llm" controls keep no pred.npy, so they project none; predictions are
    projected for the valid proposals left (at most K - t) with the instance's number of classes."""
    lay = streams.FULL_LAYOUT
    base = {"experiment": "x", "namespace": "pilot", "draws": [0], "instances": ["pool-000"], "n_val": [200],
            "arms": ["F1"], "K": 100}
    ctrl = config.parse_config({**base, "proposer": {"label": "c3r", "kind": "c3-random"}}).loops[0]
    fake = config.parse_config({**base, "proposer": {"label": "fake", "kind": "scripted"}}).loops[0]
    arrays_only = runner.projected_bytes(ctrl, 151, 100, lay, 2)
    assert runner.projected_bytes(ctrl, 151, 100, lay, 3) == arrays_only  # no predictions for a control
    pred = 8 * lay.n_rows * 2
    full = runner.projected_bytes(fake, 151, 100, lay, 2)
    assert full - runner.projected_bytes(replace(fake, store_predictions="none"), 151, 100, lay, 2) == 100 * pred
    assert runner.projected_bytes(fake, 151, 100, lay, 3) - full == 100 * 8 * lay.n_rows
    assert runner.projected_bytes(replace(ctrl, store_predictions="all"), 151, 100, lay, 2) == arrays_only + 100 * pred
    controls = config.parse_config({**base, "instances": ["pool-000", "pool-003", "pool-007", "pool-029"],
                                    "n_val": [200, 2000, 20000], "draws": [0, 1],
                                    "proposers": [{"label": "c2", "kind": "c2"}, {"label": "c3r", "kind": "c3-random"},
                                                  {"label": "c3t", "kind": "c3-tpe"}, {"label": "c5", "kind": "c5"}]})
    gb = sum(runner.projected_bytes(s, s.max_attempts + 1, s.K, lay, 2) for s in controls.loops) / 1e9
    assert len(controls.loops) == 96 and gb < 60  # §5.8 estimates about 32 GB; the old projection was about 400 GB
