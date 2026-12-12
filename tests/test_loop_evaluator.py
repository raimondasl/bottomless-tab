"""Evaluators (harness/evaluator.py; design §3.1, §5.4, §6, §9.3): the host worker under the time rule, tested with
test factories; the fake sandbox's results for every scripted fixture."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from bottomless import risk
from bottomless.seeds import PUBLIC_TEST_KEY
from harness import evaluator, extract, records, slots, streams
from harness.evaluator import FakeSandboxEvaluator, HostEvaluator, Job
from harness.proposer import FIXTURES
from harness.starter import TrainRows, cv_folds
from harness.streams import StreamLayout
from loop_fakes import broken_factory, logistic_factory, sleeper_factory

LAY = StreamLayout(val=200, val2=200, train=300, priv=1000)
PT = {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}


@pytest.fixture(scope="module")
def kit(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ev")
    g = np.random.default_rng(0)
    X_all = g.normal(size=(LAY.n_rows, 4))
    X_tr = X_all[LAY.train_offset:LAY.priv_offset]
    tr = TrainRows(X_tr, (X_tr[:, 0] + 0.5 * g.normal(size=LAY.train) > 0).astype(np.int64))
    stream, _ = streams.open_stream(PUBLIC_TEST_KEY, "pilot", "test-ev", 0, "c" * 64, streams.inputs_hash(X_all),
                                    lambda: X_all, "ev", LAY, tmp / "streams")
    m = 500
    streams.ensure_stage(stream, m)
    for name, fn in (("test-logistic", logistic_factory), ("test-sleep", sleeper_factory),
                     ("test-broken", broken_factory)):
        if name not in evaluator.FACTORIES:
            evaluator.register_factory(name, fn)
    yield {"tmp": tmp, "X_all": X_all, "train": tr, "stream": stream, "m": m}
    streams.release(stream, "ev")


def job(kit, **kw) -> Job:
    base = dict(label="loop-x", a=1, seed=11, train=kit["train"], n_classes=2, stream=kit["stream"],
                limits={"train_seconds": 60.0}, predict_time=PT, cv_seconds=60.0,
                artifact_dir=kit["tmp"] / "art" / f"a{kw.get('a', 1):04d}")
    base.update(kw)
    return Job(**base)


class Slot:
    def __init__(self, index=0):
        self.index, self.containers = index, []

    def set_container(self, name):
        self.containers.append(name)


@pytest.fixture(scope="module")
def host():
    ev = HostEvaluator()
    yield ev
    ev.close()


def test_host_fit_and_predict_equal_an_in_process_fit(kit, host):
    tr, X_stream = kit["train"], kit["X_all"][kit["stream"].perm]
    want = logistic_factory({"C": 0.5}, 11).fit(tr.X, tr.y).predict_proba(X_stream)
    h = host.begin(job(kit, factory="test-logistic", params={"C": 0.5}), Slot())
    fit = host.fit(h)
    assert fit.status == "ok" and fit.seconds is not None and fit.timeout_s == 60.0
    full = host.predict(h, "full", None)
    assert full.status == "ok" and full.pred.shape == (LAY.n_rows, 2)
    np.testing.assert_allclose(full.pred, want, rtol=0, atol=1e-12)
    pos_a, pos_b = kit["stream"].positions(kit["m"])
    a, b = host.predict(h, "A", kit["m"]), host.predict(h, "B", kit["m"])
    np.testing.assert_allclose(a.pred, want[pos_a], atol=1e-12)
    np.testing.assert_allclose(streams.merge_stages(a.pred, pos_a, b.pred, pos_b), want, atol=1e-12)
    assert a.timeout_s == pytest.approx(270e-6 * pos_a.size)  # the per-row rate, no container overhead
    folds = cv_folds(PUBLIC_TEST_KEY, "pilot", "test-ev", 0, tr.y)
    cv = host.cv(h, folds)
    manual = np.empty((LAY.train, 2))
    for f in range(5):
        manual[folds == f] = logistic_factory({"C": 0.5}, 11).fit(tr.X[folds != f], tr.y[folds != f]) \
            .predict_proba(tr.X[folds == f])
    np.testing.assert_allclose(cv.pred, manual, atol=1e-12)
    host.end(h, keep_artifact=False)


def test_host_artifacts_and_the_worker_recorded_in_the_slot(kit, host):
    """F13: the worker pickles each fit into the attempt's artifact folder (kept for an accepted incumbent, removed
    otherwise; the host never unpickles it), and names itself in the slot record so a reclaimer can stop it."""
    slot = Slot(0)
    j = job(kit, factory="test-logistic", params={"C": 0.5}, a=7)
    h = host.begin(j, slot)
    r = host.fit(h)
    model = j.artifact_dir / "model" / "model.pkl"
    assert r.status == "ok" and r.artifact_path == str(j.artifact_dir) and model.is_file()
    assert r.artifact_sha256 == evaluator._sha256(model)
    assert json.loads((j.artifact_dir / "work" / "control.json").read_text(encoding="utf-8")) == \
        {"factory": "test-logistic", "params": {"C": 0.5}, "seed": 11}
    name = slot.containers[-1]
    assert name.startswith(slots.WORKER_PREFIX) and len(set(slot.containers)) == 1
    pid, created = (int(x) for x in name[len(slots.WORKER_PREFIX):].split(":"))
    assert records.process_alive(pid, created) and records.process_created(pid) == created
    host.end(h, keep_artifact=True)
    assert model.is_file()
    h = host.begin(j, slot)  # the same attempt again (a re-run after a crash) starts clean, then is not kept
    assert host.fit(h).status == "ok"
    host.end(h, keep_artifact=False)
    assert not j.artifact_dir.exists()


def test_an_idle_host_worker_holds_no_stream_file(tmp_path, kit, host):
    """BRK-03: after a predict the worker keeps no mapping of the stream file, so the stream can be deleted while
    the worker lives (Windows refuses to delete a mapped file)."""
    X_all = kit["X_all"]
    stream, _ = streams.open_stream(PUBLIC_TEST_KEY, "pilot", "test-ev2", 0, "c" * 64, streams.inputs_hash(X_all),
                                    lambda: X_all, "ev2", LAY, tmp_path / "streams")
    h = host.begin(job(kit, factory="test-logistic", params={}, stream=stream, a=8), Slot(0))
    assert host.fit(h).status == "ok" and host.predict(h, "A", kit["m"]).status == "ok"
    assert host.predict(h, "full", None).status == "ok"
    host.end(h, keep_artifact=False)
    res = streams.release(stream, "ev2", delete=True)
    assert res["deleted"] and res["error"] is None and not stream.path.exists(), res


def test_host_fit_limit_kills_the_worker(kit, host):
    slot = Slot(1)
    h = host.begin(job(kit, factory="test-sleep", params={"fit_s": 60}, limits={"train_seconds": 1.0}), slot)
    t0 = time.perf_counter()
    r = host.fit(h)
    assert r.status == "failed" and r.kind == "train_timeout" and time.perf_counter() - t0 < 30
    h = host.begin(job(kit, factory="test-logistic", params={}, a=2), slot)  # a fresh worker takes over
    assert host.fit(h).status == "ok"
    host.end(h, keep_artifact=False)


def test_host_predict_limit_is_the_per_row_rate(kit, host):
    slot = Slot(2)
    h = host.begin(job(kit, factory="test-sleep", params={"predict_s": 30}), slot)
    assert host.fit(h).status == "ok"
    r = host.predict(h, "A", kit["m"])  # 1,400 rows at 270 µs: 0.38 s
    assert r.status == "failed" and r.kind == "predict_timeout" and r.timeout_s < 1.0
    h = host.begin(job(kit, factory="test-broken"), slot)
    r = host.fit(h)
    assert r.status == "failed" and r.kind == "train_error" and "this factory always fails" in r.stderr


# the fake sandbox -----------------------------------------------------------------------------------------------
def reply_code(name: str, epilogue: bool = True) -> str:
    ex = extract.extract((FIXTURES / name).read_text(encoding="utf-8"), "stop")
    return extract.executed_text(ex.code, epilogue)


@pytest.mark.parametrize("name,kind,rc", [("exit_125.md", "train_error", 125), ("slow.md", "train_timeout", None),
                                          ("output_flood.md", "output_flood", None),
                                          ("train_error.md", "train_error", 1)])
def test_fake_train_failures(kit, name, kind, rc):
    ev, slot = FakeSandboxEvaluator("tok"), Slot()
    h = ev.begin(job(kit, code=reply_code(name)), slot)
    r = ev.fit(h)
    assert (r.status, r.kind, r.rc) == ("failed", kind, rc)
    if name == "train_error.md":
        assert "ValueError: degree must be" in r.stderr
    assert slot.containers and slot.containers[0].startswith("fake-bll-tok-")
    ev.end(h, keep_artifact=False)


def test_fake_valid_model_artifact_and_scores(kit):
    ev = FakeSandboxEvaluator()
    j = job(kit, code=reply_code("valid_lgbm.md"))
    h = ev.begin(j, Slot())
    r = ev.fit(h)
    model = j.artifact_dir / "model" / "model.pkl"
    assert r.status == "ok" and model.is_file() and r.artifact_sha256 == evaluator._sha256(model)
    assert (j.artifact_dir / "work" / "train.py").read_text(encoding="utf-8") == j.code
    assert "[harness] fit_seconds=" in r.stderr and r.untrusted_fit_seconds is not None
    p = ev.predict(h, "full", None)
    assert p.status == "ok" and p.timeout_s == max(60.0, 30 + 270 * LAY.n_rows / 1e6)  # the 60 s floor
    pos = np.arange(0, LAY.n_rows, 7)[:500]
    pur = ev.purity(h, "full", None, pos, p.pred[pos], chunk_rows=137, tol=1e-5)
    assert pur.status == "ok" and pur.max_diff <= 1e-12 and pur.timeout_s == 60.0
    ev.end(h, keep_artifact=True)
    assert model.is_file()
    ev.end(ev.begin(j, Slot()), keep_artifact=False)
    assert not j.artifact_dir.exists()


def test_fake_custom_class_needs_the_epilogue(kit):
    ev = FakeSandboxEvaluator()
    h = ev.begin(job(kit, code=reply_code("custom_class.md", epilogue=False)), Slot())
    r = ev.fit(h)
    assert r.kind == "train_error" and "PicklingError" in r.stderr
    h = ev.begin(job(kit, code=reply_code("custom_class.md"), a=2), Slot())
    assert ev.fit(h).status == "ok" and ev.predict(h, "full", None).status == "ok"


def test_fake_predict_failures_and_purity(kit):
    ev = FakeSandboxEvaluator()
    h = ev.begin(job(kit, code=reply_code("slow_predict.md")), Slot())
    assert ev.fit(h).status == "ok" and ev.predict(h, "full", None).kind == "predict_timeout"
    h = ev.begin(job(kit, code=reply_code("invalid_proba.md"), a=2), Slot())
    ev.fit(h)
    p = ev.predict(h, "full", None)
    with pytest.raises(risk.InvalidPrediction):  # shape is fine; the host's check_proba rejects the values
        risk.check_proba(p.pred, LAY.n_rows, 2)
    h = ev.begin(job(kit, code=reply_code("batch_dependent.md"), a=3), Slot())
    ev.fit(h)
    p = ev.predict(h, "full", None)
    pos = np.sort(np.random.default_rng(1).choice(LAY.n_rows, 500, replace=False))
    r = ev.purity(h, "full", None, pos, p.pred[pos], chunk_rows=137, tol=1e-5)
    assert r.status == "failed" and r.kind == "impure" and r.max_diff > 1e-5


def test_fake_directives_pass_only_whitelisted_numbers(kit):
    """F15: a directive cannot pass arbitrary keyword arguments into the fake's host models."""
    for params in ('{"n_jobs": -1}', '{"objective": "custom"}', '{"n_estimators": "60"}', '{"n_estimators": true}',
                   '[1]'):
        code = f'# fake-sandbox: {{"model": "lgbm", "params": {params}}}\nx = 1\n'
        with pytest.raises(evaluator.FakeSandboxError):
            FakeSandboxEvaluator().begin(job(kit, code=code), Slot())
    ok = '# fake-sandbox: {"model": "lgbm", "params": {"n_estimators": 20, "learning_rate": 0.1}}\nx = 1\n'
    assert FakeSandboxEvaluator().begin(job(kit, code=ok), Slot()).directive["model"] == "lgbm"


def test_fake_launch_failures_are_infrastructure_then_retried(kit):
    ev = FakeSandboxEvaluator()
    code = '# fake-sandbox: {"model": "logistic", "train": "launch_failed", "launch_failures": 1}\nx = 1\n'
    j = job(kit, code=code)
    assert ev.fit(ev.begin(j, Slot())).status == "infra"
    assert ev.fit(ev.begin(j, Slot())).status == "ok"  # the second try of the same attempt starts


def test_fake_cv_mode_and_stream_checks(kit):
    ev = FakeSandboxEvaluator()
    tr = kit["train"]
    folds = cv_folds(PUBLIC_TEST_KEY, "pilot", "test-ev", 0, tr.y)
    sizes = np.bincount(folds)
    assert sizes.sum() == LAY.train and sizes.max() - sizes.min() <= 2 and folds.dtype == np.int8
    for c in (0, 1):
        counts = np.bincount(folds[tr.y == c], minlength=5)
        assert counts.max() - counts.min() <= 1  # stratified
    h = ev.begin(job(kit, code=reply_code("valid_logistic_c.md")), Slot())
    ev.fit(h)
    cv = ev.cv(h, folds)
    assert cv.status == "ok" and cv.pred.shape == (LAY.train, 2)
    code = '# fake-sandbox: {"model": "logistic", "cv": "timeout"}\nx = 1\n'
    h2 = ev.begin(job(kit, code=code, a=2), Slot())
    ev.fit(h2)
    assert ev.cv(h2, folds).kind == "cv_timeout"
    stage = kit["stream"].stage_dir("A", kit["m"]) / streams.STAGE_FILE
    before = stage.stat().st_mtime_ns
    stage.touch()
    try:
        if stage.stat().st_mtime_ns != before:
            r = ev.predict(h, "A", kit["m"])
            assert r.status == "infra" and r.kind == "stream_invalid"  # a changed stream is never the proposal's
    finally:
        import os

        os.utime(stage, ns=(before, before))
    assert ev.predict(h, "A", kit["m"]).status == "ok"
