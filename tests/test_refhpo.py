"""Reference HPO runner (bottomless/refhpo.py) on a small public-key instance."""

from __future__ import annotations

import base64
import json
import pickle
import shutil
import subprocess

import numpy as np
import optuna
import pytest

from bottomless import draws, pcache, refhpo
from bottomless.generator import GeneratorConfig, generate
from bottomless.oracle import checked_class_probs
from bottomless.seeds import PUBLIC_TEST_KEY

KEY = PUBLIC_TEST_KEY
ENTRIES = ["tpe:logistic", "tpe:lightgbm", "grid:starter_logistic", "grid:hgb_lr0.1_l15_it100"]


@pytest.fixture(scope="module")
def inst():
    return generate(KEY, "refhpo-test-0", GeneratorConfig(n_classes=2))


@pytest.fixture(scope="module")
def private(inst):
    X = draws.private_inputs(inst, KEY, "private", rows=2000)
    P, err = checked_class_probs(inst, X)
    return X, P, err


def test_library_is_the_approved_one_and_every_entry_pickles():
    lib = refhpo.library()
    assert sum(k == "tpe" for k, _ in lib.values()) == 9 and sum(k == "fixed" for k, _ in lib.values()) == 24
    assert "grid:combo_stack_hgb_spline_poly2" in lib and "tpe:stack" not in lib  # the stack once, as a grid member
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for name, (kind, maker) in lib.items():
        est = maker(study.ask(), 3) if kind == "tpe" else maker(3)
        pickle.dumps(est)


def test_train_template_reproduces_the_host_model(inst):
    dr = draws.draw(inst, KEY, "pilot", 0)
    est = refhpo.build("tpe:lightgbm", {"num_leaves": 8, "learning_rate": 0.1, "n_estimators": 60,
                                        "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.8,
                                        "reg_lambda": 1.0}, 11)
    code = refhpo.TRAIN_TEMPLATE.format(blob=base64.b64encode(pickle.dumps(est)).decode())
    ns: dict = {}
    exec(compile(code, "train.py", "exec"), ns)  # our own generated code, not an agent's
    model = ns["fit"](dr.train.X, dr.train.y, 11)
    host = refhpo.build("tpe:lightgbm", est.get_params() and {k: est.get_params()[k] for k in
                        ("num_leaves", "learning_rate", "n_estimators", "min_child_samples", "subsample",
                         "colsample_bytree", "reg_lambda")}, 11).fit(dr.train.X, dr.train.y)
    X = dr.val.X[:500]
    assert np.array_equal(ns["predict_proba"](model, X), host.predict_proba(X))


def test_run_pair_refits_exactly_and_picks_the_lowest_true_risk(inst, private, tmp_path):
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=3, private_loader=lambda i: private,
                          eval_rows=400, entries=ENTRIES, image=None)
    ok = [e for e in rec["entries"] if e["ok"]]
    assert {e["entry"] for e in rec["entries"]} == set(ENTRIES) and len(ok) == len(ENTRIES)
    assert all(e["refit_diff"] == 0.0 for e in ok)  # the refit reproduces the logged trial exactly
    best = min(ok, key=lambda e: e["risk"])
    assert rec["ref_entry"] == best["entry"] and rec["R_ref"] == best["risk"]
    assert rec["headroom"] == pytest.approx(rec["T_start"] - rec["R_ref"], abs=1e-12)
    assert rec["n_private"] == 2000 and rec["R_ref_se"] > 0 and rec["headroom_paired_se"] >= 0
    units = refhpo._jsonl(tmp_path / refhpo.pair_id("pilot", inst.instance_id, 1) / "units.jsonl")
    tpe = next(u for u in units if u["entry"] == "tpe:lightgbm")
    assert tpe["n_trials"] == 3 and tpe["best_params"] and tpe["first100_risk"] == tpe["best_risk"]
    again = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=3, private_loader=lambda i: private,
                            eval_rows=400, entries=ENTRIES, image=None)
    assert again == rec  # finished pairs are read back, not rerun


def test_run_pair_resumes_after_a_deadline_and_waits_for_the_cache(inst, private, tmp_path):
    stopped = refhpo.run_pair(inst, KEY, "pilot", 0, tmp_path, trials=2, private_loader=lambda i: private,
                              eval_rows=300, entries=ENTRIES, image=None, deadline=0.0)
    assert stopped is None
    raw = tmp_path / refhpo.pair_id("pilot", inst.instance_id, 0)
    assert (raw / "eval_P.npy").exists() and not (raw / "pair.json").exists()

    def no_cache(i):
        raise pcache.CacheMissing("not built yet")

    pending = refhpo.run_pair(inst, KEY, "pilot", 0, tmp_path, trials=2, private_loader=no_cache,
                              eval_rows=300, entries=ENTRIES, image=None)
    assert "pending" in pending and len(refhpo._jsonl(raw / "units.jsonl")) == len(ENTRIES)
    done = refhpo.run_pair(inst, KEY, "pilot", 0, tmp_path, trials=2, private_loader=lambda i: private,
                           eval_rows=300, entries=ENTRIES, image=None)
    assert done["ref_entry"] in ENTRIES and json.loads((raw / "pair.json").read_text())["pair"] == done["pair"]


def _docker_ready() -> bool:
    if not shutil.which("docker"):
        return False
    from harness.sandbox import IMAGE
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(not _docker_ready(), reason="needs Docker and the sandbox image")
def test_sandbox_replay_matches_the_host(inst, private, tmp_path):
    X, P, err = private
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=3, private_loader=lambda i: private,
                          eval_rows=400, entries=ENTRIES, image=refhpo.image_id())
    assert rec["status"] == "ok" and rec["replays"] and rec["replays"][-1]["passes"]
    assert rec["replays"][-1]["matches_host"] and rec["replays"][-1]["max_abs_diff"] <= refhpo.REPLAY_TOL
    assert rec["replays"][-1]["risk_sandbox"] == pytest.approx(rec["R_ref"], abs=1e-9)


def test_resume_under_other_settings_is_refused(inst, private, tmp_path):
    refhpo.run_pair(inst, KEY, "pilot", 0, tmp_path, trials=2, private_loader=lambda i: private, eval_rows=300,
                    entries=ENTRIES, image=None, deadline=0.0)
    with pytest.raises(refhpo.SpecMismatch):
        refhpo.run_pair(inst, KEY, "pilot", 0, tmp_path, trials=3, private_loader=lambda i: private, eval_rows=300,
                        entries=ENTRIES, image=None)


def _fake_replay(outcomes):
    calls = []

    def replay(entry, params, fit_seed, train, X_priv, host_F, P, image):
        calls.append((entry, params))
        out = outcomes(len(calls), entry)
        if out == "infra":
            raise refhpo.InfraError("engine down")
        if out == "breach":
            return {"entry": entry, "passes": False, "breach": "predict timeout"}
        return {"entry": entry, "passes": True, "max_abs_diff": 1e-3 if out == "mismatch" else 0.0,
                "matches_host": out != "mismatch", "risk_sandbox": 0.0}
    return replay, calls


def test_a_limit_breach_brings_in_the_next_trial(inst, private, tmp_path, monkeypatch):
    replay, calls = _fake_replay(lambda i, entry: "breach" if i == 1 else "pass")
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay)
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=4, private_loader=lambda i: private, eval_rows=400,
                          entries=ENTRIES, image="sha256:test")
    first = rec["replays"][0]
    assert not first["passes"] and rec["status"] == "ok" and rec["ref_entry"] is not None
    ranked = sorted((e for e in rec["entries"] if e["ok"]), key=lambda e: e["risk"])
    assert first["entry"] == ranked[0]["entry"]  # the lowest-risk best is tried first
    assert (rec["ref_entry"], rec["ref_rank_in_entry"]) != (first["entry"], 0)  # and is not the one kept


def test_docker_failure_leaves_the_pair_pending(inst, private, tmp_path, monkeypatch):
    replay, _ = _fake_replay(lambda i, entry: "infra")
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay)
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=2, private_loader=lambda i: private, eval_rows=300,
                          entries=ENTRIES, image="sha256:test")
    assert "pending" in rec and "docker" in rec["pending"]
    assert not (tmp_path / refhpo.pair_id("pilot", inst.instance_id, 1) / "pair.json").exists()


def test_a_numerical_mismatch_is_recorded_not_a_fallback(inst, private, tmp_path, monkeypatch):
    replay, calls = _fake_replay(lambda i, entry: "mismatch")
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay)
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=2, private_loader=lambda i: private, eval_rows=300,
                          entries=ENTRIES, image="sha256:test")
    assert len(calls) == 1 and rec["replays"][0]["matches_host"] is False and rec["ref_rank_in_entry"] == 0


def test_a_torn_last_line_is_skipped(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"b": 2}\n{"c": ', encoding="utf-8")
    assert refhpo._jsonl(p) == [{"a": 1}, {"b": 2}]
    p.write_text('{"a": 1}\n{"b": \n{"c": 3}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        refhpo._jsonl(p)  # damage in the middle is not silently skipped


def test_append_cuts_a_torn_tail_first(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\n{"b": ')
    refhpo._append(p, {"c": 3})
    refhpo._append(p, {"d": 4})
    assert refhpo._jsonl(p) == [{"a": 1}, {"c": 3}, {"d": 4}]


def test_known_oversized_trials_are_skipped_and_another_entry_wins(inst, private, tmp_path, monkeypatch):
    import harness.sandbox as hs
    first = {}

    def outcomes(i, entry):
        first.setdefault("entry", entry)
        return "breach" if entry == first["entry"] else "pass"

    replay, calls = _fake_replay(outcomes)
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay)
    monkeypatch.setattr(hs, "MAX_MODEL_BYTES", 1)  # every logged trial is over the size limit
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=4, private_loader=lambda i: private, eval_rows=400,
                          entries=ENTRIES, image="sha256:test")
    assert rec["status"] == "ok" and rec["ref_entry"] != first["entry"]
    assert rec["skipped_known_breaches"] and all(s["breach"] == "model size (host check)"
                                                 for s in rec["skipped_known_breaches"])


def test_the_safety_cap_leaves_the_pair_pending(inst, private, tmp_path, monkeypatch):
    replay, _ = _fake_replay(lambda i, entry: "breach")
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay)
    monkeypatch.setattr(refhpo, "SAFETY_CAP", 2)
    rec = refhpo.run_pair(inst, KEY, "pilot", 1, tmp_path, trials=2, private_loader=lambda i: private, eval_rows=300,
                          entries=ENTRIES, image="sha256:test")
    assert "pending" in rec and "safety cap" in rec["pending"]
    assert not (tmp_path / refhpo.pair_id("pilot", inst.instance_id, 1) / "pair.json").exists()


def test_an_unreadable_lock_is_stale(tmp_path):
    raw = tmp_path / "pair"
    raw.mkdir()
    (raw / "lock.json").write_bytes(b"\x00" * 40)
    assert refhpo._lock(raw, {"pid": 1, "created": "x", "worker": 0})
    assert json.loads((raw / "lock.json").read_text(encoding="utf-8"))["pid"] == 1


def test_detach_refuses_shell_metacharacters(tmp_path):
    from bottomless import detach
    with pytest.raises(SystemExit):
        detach.start("x", ["uv", "run", "python", "-c", "print(1) & del *"], runs=tmp_path)
