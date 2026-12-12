"""Bottomless-real's δ: the reference pairs (real/reference.py), δ_real (real/delta.py) and the freeze
(analysis/real_delta.py), on synthetic tables and the public test key.

The headroom and δ are checked against second implementations written here from PREREG §5.11's words (numpy and
the statistics module, not the code under test); ``finalize`` is checked against ``refhpo.finalize`` on the same
units. Tests that need the master seed or the cached datasets skip cleanly without them.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import real_delta
from bottomless import refhpo
from bottomless.seeds import MASTER_SEED_PATH, PUBLIC_TEST_KEY, REPO_ROOT, fingerprint, rng
from harness import config, loopscore, rules
from real import delta as rdelta
from real import reference as rr
from real.datasets import TargetRule
from real.download import Table
from real.draws import N_VAL, draw_indices, prepare, verify_draw

KEY = PUBLIC_TEST_KEY
ENTRIES = ["tpe:lightgbm", "grid:starter_logistic", "grid:hgb_lr0.1_l15_it100"]
SMALL = dict(n_train=600, min_test=1000)
N_ROWS = 8000
CLIP = 1e-6  # PREREG §4.2: risk.CLIP_EPS, frozen


def toy_prep(name="toyref", n=N_ROWS, seed=0, missing_rows=()):
    """A deduplicated binary task with an interaction the logistic starter cannot fit."""
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, 4))
    y = (g.uniform(size=n) < 1 / (1 + np.exp(-3.0 * X[:, 0] * X[:, 1]))).astype(int)
    X[list(missing_rows), 2] = np.nan
    t = Table(name, X, y.astype(str), tuple(f"f{i}" for i in range(4)), ("numeric",) * 4, (None,) * 4, "md5")
    return prepare(t, TargetRule("binary", positive="1"), "binary")


@pytest.fixture(scope="module")
def prep():
    return toy_prep()


@pytest.fixture(scope="module")
def pair(prep, tmp_path_factory):
    raw = tmp_path_factory.mktemp("real-ref")
    rec = rr.run_pair(prep, KEY, raw, trials=2, entries=ENTRIES, **SMALL)
    return rec, raw


# --- a second implementation of the rows, the starter and the losses ------------------------------------------
def rows_in_block(prep, block, n_train=SMALL["n_train"]):
    """The dataset row indices of one block of the reference draw, by hand."""
    perm = rng(KEY, "real-ref", prep.name, "draw", "0").permutation(prep.n_rows)
    return {"train": perm[:n_train], "eval": perm[n_train:n_train + 2 * N_VAL],
            "test": perm[n_train + 2 * N_VAL:]}[block].tolist()


def rows_by_hand(prep, n_train=SMALL["n_train"]):
    """The reference draw from PREREG §5.11's words: draw 0 of its own namespace, the 3,000 (here n_train) training
    rows, then the two 2,000-row validation blocks, then the test pool, from the documented seed label."""
    perm = rng(KEY, "real-ref", prep.name, "draw", "0").permutation(prep.n_rows)
    tr, ev, te = perm[:n_train], perm[n_train:n_train + 2 * N_VAL], perm[n_train + 2 * N_VAL:]
    return (prep.X[tr], prep.y[tr]), (prep.X[ev], prep.y[ev]), (prep.X[te], prep.y[te])


def log_loss_by_hand(y, F):
    Q = np.clip(np.asarray(F, dtype=float), CLIP, 1.0)
    Q = Q / Q.sum(axis=1, keepdims=True)
    return -np.log(Q[np.arange(len(y)), y])


def starter_by_hand():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([("s", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=5000))])


# --- the reference draw ---------------------------------------------------------------------------------------
def test_reference_draw_is_its_own_namespace(prep):
    dr, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    assert dr.namespace == "ref" and dr.draw == 0 and verify_draw(dr, KEY, **SMALL) == []
    (Xt, yt), (Xe, ye), (Xs, ys) = rows_by_hand(prep)
    assert np.array_equal(train.X, Xt) and np.array_equal(ev.X, Xe) and np.array_equal(test.X, Xs)
    assert np.array_equal(train.y, yt) and np.array_equal(ev.y, ye) and np.array_equal(test.y, ys)
    assert len(ev.y) == 4000 and len(test.y) == N_ROWS - SMALL["n_train"] - 4000
    for ns in ("main", "pilot"):  # independent of every loop draw
        other = draw_indices(KEY, prep.name, prep.n_rows, 0, namespace=ns, **SMALL)
        assert other.fingerprint() != dr.fingerprint() and not np.array_equal(other.train, dr.train)
    assert rr.seed(KEY, prep.name, "ref-tpe") == int(
        rng(KEY, "real-ref", prep.name, "draw", "0", "seed", "ref-tpe").integers(2**31 - 1))
    assert rr.seed(KEY, prep.name, "ref-tpe") != rr.seed(KEY, prep.name, "ref-fit")


def test_the_starter_is_scms_and_train_mean_changes_nothing_on_complete_rows(prep):
    _, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    a = rr.starter(7).fit(train.X, train.y).predict_proba(test.X)
    assert np.array_equal(a, starter_by_hand().fit(train.X, train.y).predict_proba(test.X))
    blocks, n = rr.fill_missing(train, ev, test)
    assert n == 0 and all(b is o for b, o in zip(blocks, (train, ev, test)))


def test_train_mean_fills_every_block_from_the_training_rows_only():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0]])
    tr, ev = rr.Rows(X, np.array([0, 1, 0])), rr.Rows(np.array([[np.nan, np.nan], [5.0, 6.0]]), np.array([1, 0]))
    (ftr, fev), n = rr.fill_missing(tr, ev)
    assert n == 4 and np.array_equal(ftr.X, [[1.0, 6.0], [3.0, 4.0], [2.0, 8.0]])
    assert np.array_equal(fev.X, [[2.0, 6.0], [5.0, 6.0]]) and np.array_equal(fev.y, ev.y)
    assert np.isnan(tr.X).sum() == 2  # the input rows are left as they were
    with pytest.raises(rr.MissingValues, match="no value in the training rows"):
        rr.fill_missing(rr.Rows(np.array([[1.0, np.nan], [2.0, np.nan]]), np.array([0, 1])))


# --- the pair -------------------------------------------------------------------------------------------------
def test_headroom_matches_a_second_implementation(prep, pair):
    rec, raw = pair
    (Xt, yt), (Xe, ye), (Xs, ys) = rows_by_hand(prep)
    fit_seed = int(rng(KEY, "real-ref", prep.name, "draw", "0", "seed", "ref-fit").integers(2**31 - 1))
    assert rec["fit_seed"] == fit_seed and rec["starter"] == "logistic" and rec["status"] == "ok"
    ll_start = log_loss_by_hand(ys, starter_by_hand().fit(Xt, yt).predict_proba(Xs))
    units = {u["entry"]: u for u in refhpo._jsonl(raw / rr.pair_id(prep.name) / "units.jsonl")}
    test_risk, eval_risk = {}, {}
    for name in ENTRIES:  # every entry's best, refitted by hand and scored on both row sets
        model = refhpo.build(name, units[name]["best_params"], fit_seed).fit(Xt, yt)
        test_risk[name] = log_loss_by_hand(ys, model.predict_proba(Xs))
        eval_risk[name] = log_loss_by_hand(ye, model.predict_proba(Xe)).mean()
        assert eval_risk[name] == pytest.approx(units[name]["best_risk"], abs=1e-12)  # TPE selected on the eval rows
    ref = min(ENTRIES, key=lambda n: test_risk[n].mean())  # no replay: the lowest test-pool risk wins
    d = ll_start - test_risk[ref]
    assert rec["ref_entry"] == ref and rec["ref_entry"] != "grid:starter_logistic"
    assert rec["T_start"] == pytest.approx(ll_start.mean(), abs=1e-12)
    assert rec["R_ref"] == pytest.approx(test_risk[ref].mean(), abs=1e-12)
    assert rec["headroom"] == pytest.approx(d.mean(), abs=1e-12) and rec["headroom"] > 0.05
    assert rec["headroom_paired_se"] == pytest.approx(statistics.stdev(d.tolist()) / math.sqrt(d.size), rel=1e-9)
    assert rec["T_start_se"] == pytest.approx(statistics.stdev(ll_start.tolist()) / math.sqrt(d.size), rel=1e-9)
    assert rec["eval_selected_entry"] == min(ENTRIES, key=lambda n: eval_risk[n])
    assert (rec["n_train"], rec["n_eval"], rec["n_test"]) == (len(yt), len(ye), len(ys))
    assert rec["data_hash"] == prep.data_hash and rec["missing_rows"] == {"train": 0, "eval": 0, "test": 0}
    assert rec["unit_seconds"] > 0 and rec["real_code_hash"] == rr.code_hash()


def test_finalize_matches_refhpo_finalize(prep, pair):
    rec, raw = pair
    _, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    units = {u["entry"]: u for u in refhpo._jsonl(raw / rr.pair_id(prep.name) / "units.jsonl")}
    k = len(prep.class_names)
    inst = SimpleNamespace(instance_id=prep.name, card_hash=lambda: "toy")
    scm = refhpo.finalize(inst, "pilot", 0, [units[n] for n in ENTRIES], raw / rr.pair_id(prep.name), train, ev.X,
                          rr.onehot(ev.y, k), test.X, rr.onehot(test.y, k), 0.0, rec["fit_seed"], None)
    for key in ("T_start", "T_start_se", "error_start", "R_ref", "R_ref_se", "R_ref_error", "ref_entry", "ref_params",
                "ref_rank_in_entry", "headroom", "headroom_paired_se", "status", "replays", "eval_selected_entry",
                "eval_selected_risk", "code_hashes", "fit_seed"):
        assert scm[key] == rec[key], key
    strip = lambda e: {k: v for k, v in e.items() if k not in ("predict_1e6_s", "predict_test_s")}
    assert [strip(e) for e in scm["entries"]] == [strip(e) for e in rec["entries"]]


def _fake_replay(outcomes):
    """A sandbox stand-in, as tests/test_refhpo.py's: "breach", "infra" or a pass, by call number. It takes the limits
    ``real.reference`` passes (refhpo's replay takes none) and records their predict limit, as the port does."""
    calls = []

    def replay(entry, params, fit_seed, train, X_priv, host_F, P, image, limits=None):
        calls.append((entry, json.dumps(params, sort_keys=True)))
        out = outcomes(len(calls))
        if out == "infra":
            raise refhpo.InfraError("engine down")
        lim = {} if limits is None else {"predict_limit_s": limits.predict_seconds}
        if out == "breach":
            return {"entry": entry, "passes": False, "breach": "predict timeout", **lim}
        return {"entry": entry, "passes": True, "max_abs_diff": 0.0, "matches_host": True,
                "risk_sandbox": float(np.mean(log_loss_by_hand(P.argmax(axis=1), host_F))), **lim}
    return replay, calls


def test_a_limit_breach_brings_in_the_next_trial_as_on_scm(prep, tmp_path, monkeypatch):
    import harness.sandbox

    monkeypatch.setattr(harness.sandbox, "docker_healthy", lambda *a, **k: True)
    replay, calls = _fake_replay(lambda i: "breach" if i == 1 else "pass")
    monkeypatch.setattr(rr, "replay_in_sandbox", replay)
    rec = rr.run_pair(prep, KEY, tmp_path, trials=4, entries=ENTRIES, image="sha256:test", **SMALL)
    first = rec["replays"][0]
    assert not first["passes"] and rec["status"] == "ok" and len(rec["replays"]) == 2
    assert first["entry"] == min((e for e in rec["entries"] if e["ok"]), key=lambda e: e["risk"])["entry"]
    assert (rec["ref_entry"], rec["ref_rank_in_entry"]) != (first["entry"], 0)
    assert rec["R_ref_sandbox"] == pytest.approx(rec["R_ref"], abs=1e-12)
    # the same units through refhpo.finalize, under the same stand-in, choose the same reference
    _, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    raw = tmp_path / rr.pair_id(prep.name)
    units = {u["entry"]: u for u in refhpo._jsonl(raw / "units.jsonl")}
    replay2, calls2 = _fake_replay(lambda i: "breach" if i == 1 else "pass")
    monkeypatch.setattr(refhpo, "replay_in_sandbox", replay2)
    k = len(prep.class_names)
    scm = refhpo.finalize(SimpleNamespace(instance_id=prep.name, card_hash=lambda: "toy"), "pilot", 0,
                          [units[n] for n in ENTRIES], raw, train, ev.X, rr.onehot(ev.y, k), test.X,
                          rr.onehot(test.y, k), 0.0, rec["fit_seed"], "sha256:test")
    assert calls2 == calls
    for key in ("ref_entry", "ref_rank_in_entry", "ref_params", "R_ref", "headroom", "skipped_known_breaches"):
        assert scm[key] == rec[key], key
    strip = lambda rs: [{k: v for k, v in r.items() if k != "predict_limit_s"} for r in rs]
    assert strip(scm["replays"]) == strip(rec["replays"])  # the same replays, the real-data ones under the N100 rule
    want = rr.replay_limits(rec["n_test"])
    assert rec["replay_limits"] == asdict(want) and want.predict_seconds == 60.0
    assert [r["predict_limit_s"] for r in rec["replays"]] == [60.0, 60.0]


def test_docker_trouble_leaves_the_pair_pending(prep, tmp_path, monkeypatch):
    import harness.sandbox

    monkeypatch.setattr(harness.sandbox, "docker_healthy", lambda *a, **k: True)
    monkeypatch.setattr(rr, "replay_in_sandbox", _fake_replay(lambda i: "infra")[0])
    rec = rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, image="sha256:test", **SMALL)
    assert "pending" in rec and not (tmp_path / rr.pair_id(prep.name) / "pair.json").exists()
    monkeypatch.setattr(rr, "replay_in_sandbox", _fake_replay(lambda i: "breach")[0])
    monkeypatch.setattr(refhpo, "SAFETY_CAP", 2)
    rec = rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, image="sha256:test", **SMALL)
    assert "safety cap" in rec["pending"]  # never finalised without a reference


def test_finished_pairs_are_read_back_and_resumes_keep_their_settings(prep, tmp_path):
    assert rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, deadline=0.0, **SMALL) is None
    raw = tmp_path / rr.pair_id(prep.name)
    assert (raw / "spec.json").exists() and not (raw / "pair.json").exists()
    with pytest.raises(refhpo.SpecMismatch):
        rr.run_pair(prep, KEY, tmp_path, trials=3, entries=ENTRIES, deadline=0.0, **SMALL)
    with pytest.raises(refhpo.SpecMismatch):
        rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, missing="train_mean", deadline=0.0, **SMALL)
    done = rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, **SMALL)
    assert done["status"] == "ok" and rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, **SMALL) == done


def test_missing_values_need_a_decision_before_any_unit(tmp_path):
    p = toy_prep("toymissing", missing_rows=range(0, N_ROWS, 50))  # 2% of rows: some in every block
    with pytest.raises(rr.MissingValues, match="researcher's decision"):
        rr.run_pair(p, KEY, tmp_path, trials=2, entries=ENTRIES, **SMALL)
    assert not (tmp_path / rr.pair_id(p.name) / "units.jsonl").exists()
    only_eval = toy_prep("toyevalnan", missing_rows=rows_in_block(toy_prep("toyevalnan"), "eval")[:1])
    with pytest.raises(rr.MissingValues):  # one incomplete validation row is enough: it would fail most entries
        rr.run_pair(only_eval, KEY, tmp_path, trials=2, entries=ENTRIES, **SMALL)
    rec = rr.run_pair(p, KEY, tmp_path / "fill", trials=2, entries=ENTRIES, missing="train_mean", **SMALL)
    assert all(e["ok"] for e in rec["entries"])  # the whole library runs, the starter recipe included
    assert rec["status"] == "ok" and rec["missing"] == "train_mean" and min(rec["missing_rows"].values()) > 0
    assert rec["filled_cells"] == len(range(0, N_ROWS, 50))
    (Xt, yt), _, (Xs, ys) = rows_by_hand(p)
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    # T_start under train_mean is the starter with mean imputation fitted on the training rows inside it
    by_hand = Pipeline([("i", SimpleImputer(strategy="mean")), *starter_by_hand().steps]).fit(Xt, yt)
    assert rec["T_start"] == pytest.approx(log_loss_by_hand(ys, by_hand.predict_proba(Xs)).mean(), abs=1e-12)


def test_other_data_than_the_g0_check_are_refused(prep, tmp_path):
    with pytest.raises(ValueError, match="G0 check"):
        rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, expected_data_hash="0" * 64, **SMALL)


def test_the_g0_record_names_the_six_datasets():
    g0 = rr.g0_data_hashes()
    assert set(rr.PRIMARY) <= set(g0) and len(rr.PRIMARY) == 6 and all(len(g0[d]) == 64 for d in rr.PRIMARY)


def test_cli_refuses_bad_arguments_before_reading_the_key(monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "load_master_key", lambda: pytest.fail("the key was read"))
    for argv in (["run", "--run-id", "x", "--workers", "4", "--worker", "0"], ["run", "--run-id", "x", "--datasets",
                                                                                 "covertype,nope"]):
        monkeypatch.setattr(sys, "argv", ["real.reference", *argv])
        with pytest.raises(SystemExit):
            rr.main()


def test_cli_refuses_to_replay_on_an_image_the_agents_do_not_use(monkeypatch, tmp_path):
    monkeypatch.setattr(rr, "load_master_key", lambda: KEY)
    monkeypatch.setattr(rr, "MASTER_KEY_FINGERPRINT", fingerprint(KEY))
    monkeypatch.setattr(rr, "_git_state", lambda: dict(CLEAN))
    monkeypatch.setattr(refhpo, "image_id", lambda: "sha256:" + "0" * 64)
    monkeypatch.setattr(rr, "OUT_ROOT", tmp_path / "real-ref")
    monkeypatch.setattr(sys, "argv", ["real.reference", "run", "--run-id", "x"])
    with pytest.raises(SystemExit, match="approved"):
        rr.main()
    assert not (tmp_path / "real-ref").exists()


FAKE_IMAGE = "sha256:" + "a" * 64
CLEAN = {"git_commit": "abc123", "git_dirty_tracked": False, "git_untracked_code": False, "dirty_reasons": [],
         "untracked_code": []}


def _cli(tmp_path, monkeypatch, names=("toyA", "toyB")):
    """The command line on toy files of 42,500 rows each (pools of 35,500), with a stand-in sandbox, a clean tree, the
    public key and a three-entry library. Returns the arguments of a two-worker run, its output and raw folders."""
    import harness.config
    import harness.sandbox
    from real.datasets import RealDataset
    from real.download import arff_path, load_table, md5_file

    registry, g0 = {}, {}
    for i, name in enumerate(names):
        g = np.random.default_rng(10 + i)
        X = g.normal(size=(42_500, 3))
        y = (g.uniform(size=len(X)) < 1 / (1 + np.exp(-3.0 * X[:, 0] * X[:, 1]))).astype(int)
        ds = RealDataset(name=name, openml_id=900_000 + i, version=1, file_id=1, target="class", n_classes_raw=2,
                         expected_rows=len(X), expected_majority=0, expected_minority=0, n_features=3, n_numeric=3,
                         n_nominal=0, expected_missing_cells=0, md5="", licence="test", upstream_licence="test",
                         target_options={"binary": TargetRule("binary", positive="1")}, default_target="binary")
        path = arff_path(ds, tmp_path / "cache")
        path.parent.mkdir(exist_ok=True)
        head = "@relation toy\n" + "".join(f"@attribute f{j} numeric\n" for j in range(3))
        path.write_text(head + "@attribute class {0,1}\n@data\n" + "".join(
            f"{a:.6f},{b:.6f},{c:.6f},{t}\n" for (a, b, c), t in zip(X, y)), encoding="utf-8")
        registry[name] = RealDataset(**{**ds.__dict__, "md5": md5_file(path)})
        g0[name] = prepare(load_table(registry[name], tmp_path / "cache", download=False),
                           registry[name].rule(), "binary").data_hash
    small_lib = {k: v for k, v in refhpo.library().items() if k in ENTRIES}
    monkeypatch.setattr(rr, "DATASETS", registry)
    monkeypatch.setattr(rr, "library", lambda: small_lib)
    monkeypatch.setattr(rr, "load_master_key", lambda: KEY)
    monkeypatch.setattr(rr, "MASTER_KEY_FINGERPRINT", fingerprint(KEY))
    monkeypatch.setattr(rr, "g0_data_hashes", lambda: g0)
    monkeypatch.setattr(rr, "OUT_ROOT", tmp_path / "real-ref")
    monkeypatch.setattr(rr, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(rr, "_git_state", lambda: dict(CLEAN))
    monkeypatch.setattr(refhpo, "_clean_stale_workdirs", lambda: 0)  # never touch a real machine's sandbox folders
    monkeypatch.setattr(refhpo, "image_id", lambda: FAKE_IMAGE)
    monkeypatch.setattr(harness.config, "APPROVED_IMAGE_ID", FAKE_IMAGE)
    monkeypatch.setattr(harness.sandbox, "docker_healthy", lambda *a, **k: True)
    monkeypatch.setattr(rr, "replay_in_sandbox", _fake_replay(lambda i: "pass")[0])
    args = ["run", "--run-id", "rr-test", "--datasets", ",".join(names), "--trials", "1", "--workers", "2",
            "--cache-dir", str(tmp_path / "cache")]
    return list(names), args, tmp_path / "real-ref" / "rr-test", tmp_path / "raw" / "rr-test"


def _run_cli(monkeypatch, args, worker=0, *extra):
    monkeypatch.setattr(sys, "argv", ["real.reference", *args, "--worker", str(worker), *extra])
    rr.main()


def _lines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_a_later_worker_at_another_commit_is_refused_at_its_start(tmp_path, monkeypatch):
    """The review of 2026-10-28: the one-commit rule held only at the freeze, so a worker restarted at another clean
    commit ran its pairs and the freeze refused them afterwards. A worker now refuses at its start, before its session
    line, when meta.json's commit differs from this checkout's."""
    names, args, out, raw = _cli(tmp_path, monkeypatch)
    _run_cli(monkeypatch, args, 0)
    before = (out / "sessions-w1.jsonl").exists()
    monkeypatch.setattr(rr, "_git_state", lambda: {**CLEAN, "git_commit": "def456"})
    with pytest.raises(SystemExit, match="another commit than this checkout's"):
        _run_cli(monkeypatch, args, 1)
    assert not before and not (out / "sessions-w1.jsonl").exists()  # refused before it wrote anything


def test_the_command_line_runs_shared_workers_and_the_freeze_end_to_end(tmp_path, monkeypatch, capsys):
    """The N100's procedure on two toy files, with a stand-in sandbox: worker 0 takes both pairs from the shared list
    but stops before recording the second (as a killed worker would), worker 1 records it, status reports both, and
    analysis/real_delta.py freezes both terms (the public key; the freeze's requirements set to the toy run's)."""
    names, args, out, raw = _cli(tmp_path, monkeypatch)
    _run_cli(monkeypatch, args, 0)
    w0 = _lines(out / "pairs-w0.jsonl")
    assert [p["dataset"] for p in w0] == names  # one worker took the whole shared list
    (out / "pairs-w0.jsonl").write_text(json.dumps(w0[0]) + "\n")  # as if killed before recording the second
    _run_cli(monkeypatch, args, 1)
    w1 = _lines(out / "pairs-w1.jsonl")
    assert w1 == [w0[1]]  # recorded by the next worker, and nothing rerun
    assert all(p["n_train"] == 3000 and p["n_eval"] == 4000 and p["n_test"] == 35_500 for p in w0)
    assert all(p["image_id"] == FAKE_IMAGE and p["replays"][0]["passes"] for p in w0)
    # the replay ran under the agents' N100 limits at 35,500 rows: the 60 s floor, not a flat 300 s
    assert all(p["replay_limits"] == asdict(rr.replay_limits(35_500)) for p in w0)
    assert w0[0]["replay_limits"]["predict_seconds"] == 60.0 and w0[0]["replay_limits"]["train_seconds"] == 300.0
    assert all(r["predict_limit_s"] == 60.0 for p in w0 for r in p["replays"])
    ends = _lines(out / "sessions-w1.jsonl")
    assert ends[-1]["exit_reason"] == "completed" and ends[-1]["failed"] == []
    assert all(s["git_dirty_tracked"] is False and s["git_untracked_code"] is False and s["git_commit"] == "abc123"
               for f in ("sessions-w0.jsonl", "sessions-w1.jsonl") for s in _lines(out / f) if "started_utc" in s)
    meta = json.loads((out / "meta.json").read_text())
    assert meta["namespace"] == "ref" and meta["starter"] == "logistic" and meta["library"] == sorted(ENTRIES)
    assert meta["missing"] == "none" and meta["git_dirty_tracked"] is False and meta["git_untracked_code"] is False
    assert meta["replay_limits"]["predict_time"] == config.DEFAULTS["predict_time"] == {
        "overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}
    assert meta["replay_limits"]["limits"]["train_seconds"] == 300.0 and meta["replay_limits"]["limits"]["memory"] == "3g"
    assert meta["g0_check"] == {"path": "results/real-check/real-check-20261004b/summary.json",
                                "sha256": hashlib.sha256(rr.G0_CHECK.read_bytes()).hexdigest()}
    assert meta["git_commit"] == "abc123"
    monkeypatch.setattr(sys, "argv", ["real.reference", "status", "--run-id", "rr-test"])
    capsys.readouterr()
    rr.main()
    assert json.loads(capsys.readouterr().out.splitlines()[0])["pairs_done"] == 2
    freeze_args = ["real_delta", "--run", "rr-test", "--run-id", "rd-test", "--root", str(tmp_path / "real-ref"),
                   "--out-root", str(tmp_path / "real-delta")]
    monkeypatch.setattr(sys, "argv", freeze_args)
    assert real_delta.main() == 1  # PREREG's requirements: not the six, not 200 trials, not the master key
    problems = " ".join(json.loads((tmp_path / "real-delta" / "rd-test" / "meta.json").read_text())["problems"])
    assert "not the master key's" in problems and "library is not" in problems
    monkeypatch.setattr(real_delta, "REQUIRED_DATASETS", frozenset(names))
    monkeypatch.setattr(real_delta, "REQUIRED_TRIALS", 1)
    monkeypatch.setattr(real_delta, "REQUIRED_IMAGE", FAKE_IMAGE)
    monkeypatch.setattr(real_delta, "REQUIRED_KEY_FINGERPRINT", fingerprint(KEY))
    monkeypatch.setattr(real_delta, "required_library", lambda: sorted(ENTRIES))
    toy_g0 = {n: meta["datasets"][n]["g0_data_hash"] for n in names}  # the committed G0 file, with the toys' hashes
    monkeypatch.setattr(real_delta, "g0_check", lambda: (real_delta.g0_sha256(rr.G0_CHECK), toy_g0))
    monkeypatch.setattr(sys, "argv", [*freeze_args[:4], "rd-test2", *freeze_args[5:]])
    assert real_delta.main() == 0
    for p in w0:
        assert rdelta.headroom_term(p["dataset"], p["data_hash"], "none", tmp_path / "real-delta" / "rd-test2" /
                                    "delta_real.csv") == pytest.approx(0.01 * p["headroom"], rel=1e-12)
    # the freeze's meta.json: its own times and exit, and the source run's span, exits and worker-hours
    fm = json.loads((tmp_path / "real-delta" / "rd-test2" / "meta.json").read_text())
    sessions = _lines(out / "sessions-w0.jsonl") + _lines(out / "sessions-w1.jsonl")
    assert fm["source_started_utc"] == min(s["started_utc"] for s in sessions if "started_utc" in s)
    assert fm["source_finished_utc"] == max(s["finished_utc"] for s in sessions if "finished_utc" in s)
    assert fm["source_started_utc"] < fm["source_finished_utc"] <= fm["started_utc"] <= fm["finished_utc"]
    assert fm["source_exit_reasons"] == {"0": "completed", "1": "completed"} and fm["exit_reason"] == "completed"
    secs = [p["unit_seconds"] + p["finalize_seconds"] for p in w0]
    assert fm["source_worker_hours"] == round(sum(secs) / 3600, 3) and fm["tokens"] == 0 and fm["cost_usd"] == 0.0
    assert fm["source_replay_limits"] == {p["dataset"]: p["replay_limits"] for p in w0}


# --- δ_real ---------------------------------------------------------------------------------------------------
def delta_by_hand(parent, child, h):
    """PREREG §5.11's δ_real from its words, with statistics.stdev for the paired SE."""
    diffs = [p - c for p, c in zip(parent, child)]
    dT = statistics.fmean(parent) - statistics.fmean(child)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs))
    d = 5 * se if h is None else max(h, 5 * se)
    binding = "se" if h is None or 5 * se > h else "headroom"
    return {"dT_ll": dT, "se_dT_ll": se, "delta": d, "delta_binding": binding, "label": dT > d,
            "near_delta": abs(dT - d) < 3 * se}


@pytest.mark.parametrize("h", [0.0005, 0.002, 0.02, None, -0.01])
@pytest.mark.parametrize("shift", [0.0, 0.003, 0.03])
def test_delta_real_matches_a_second_implementation(h, shift):
    g = np.random.default_rng(int(1e6 * (h or 0) + 1e3 * shift) % 2**32)
    parent = g.gamma(2.0, 0.3, size=5000)
    child = np.clip(parent - shift + g.normal(0.0, 0.05, size=5000), 0.0, None)
    got, want = rdelta.label_edit(parent, child, h), delta_by_hand(parent.tolist(), child.tolist(), h)
    for k in ("dT_ll", "se_dT_ll", "delta"):
        assert got[k] == pytest.approx(want[k], rel=1e-9, abs=1e-15), k
    for k in ("delta_binding", "label", "near_delta"):
        assert got[k] == want[k], k
    assert got["label_rows"] == 5000 and got["delta_rule"] == ("se_only_fallback" if h is None else "definition5")
    assert got["delta_se"] == pytest.approx(5 * want["se_dT_ll"], rel=1e-9) and got["delta_headroom"] == h


def test_delta_real_is_the_scm_rule_on_the_same_terms():
    for h, se in ((0.001, 0.0001), (0.001, 0.0002), (0.001, 0.0003), (0.0, 0.0)):
        got = rdelta.delta_real(h, se)
        assert {k: got[k] for k in ("delta_headroom", "delta_se", "delta", "delta_binding")} == rules.delta(h, se)
    assert rdelta.delta_real(0.001, 0.0002)["delta_binding"] == "headroom"  # a tie: the headroom term, as on SCM
    assert rdelta.SE_MULT == 5.0 and rdelta.HEADROOM_FRACTION == 0.01 and rdelta.NEAR_DELTA_SE_MULT == 3.0


def test_delta_real_refuses_what_it_cannot_score():
    for bad in ((0.001, float("nan")), (0.001, -1e-4), (float("inf"), 1e-4)):
        with pytest.raises(ValueError):
            rdelta.delta_real(*bad)
    for p, c in (([1.0], [0.5]), ([1.0, 2.0], [1.0]), ([1.0, float("nan")], [0.5, 0.5])):
        with pytest.raises(ValueError):
            rdelta.paired(p, c)


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rdelta.CSV_FIELDS), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def test_headroom_term_is_read_only_for_its_own_data(tmp_path, monkeypatch):
    row = dict.fromkeys(rdelta.CSV_FIELDS, "") | {"dataset": "adult", "data_hash": "ab" * 32, "missing": "train_mean",
                                                  "delta_headroom_term": "0.00123"}
    path = _csv(tmp_path / "delta_real.csv", [row])
    assert rdelta.headroom_term("adult", "ab" * 32, "train_mean", path) == 0.00123
    with pytest.raises(rdelta.DeltaRealMismatch, match="made for data"):
        rdelta.headroom_term("adult", "cd" * 32, "train_mean", path)
    with pytest.raises(rdelta.DeltaRealMismatch, match="0 rows"):
        rdelta.headroom_term("higgs", "ab" * 32, "train_mean", path)
    # without a path, the committed frozen file (DELTA_REAL_CSV, set since the freeze was committed), which refuses
    # data it was not made for; with DELTA_REAL_CSV unset, a load without a path refuses
    with pytest.raises(rdelta.DeltaRealMismatch, match="made for data"):
        rdelta.headroom_term("adult", "ab" * 32, "train_mean_mode")
    monkeypatch.setattr(rdelta, "DELTA_REAL_CSV", None)
    with pytest.raises(rdelta.DeltaRealMismatch, match="not frozen"):
        rdelta.headroom_term("adult", "ab" * 32, "train_mean")


@pytest.mark.parametrize("other", ["none", "train_mean_mode", ""])
def test_headroom_term_refuses_a_row_made_under_another_missing_value_rule(tmp_path, other):
    row = dict.fromkeys(rdelta.CSV_FIELDS, "") | {"dataset": "adult", "data_hash": "ab" * 32, "missing": "train_mean",
                                                  "delta_headroom_term": "0.00123"}
    path = _csv(tmp_path / "delta_real.csv", [row])
    with pytest.raises(rdelta.DeltaRealMismatch, match="missing-value rule 'train_mean', not"):
        rdelta.headroom_term("adult", "ab" * 32, other, path)
    assert set(rr.MISSING) == {"none", "train_mean", "train_mean_mode"}  # the rules a frozen row can carry


def test_label_edit_sets_label_status_and_scms_delta_keys():
    """A real edit's δ fields are the keys harness.loopscore's paired fields give an SCM edit, with the same values on
    the same rows (label_status "resolved" among them, which gates/evaluate.py reads), plus delta_rule."""
    g = np.random.default_rng(3)
    M, n, h = 5000, 5, 0.002
    parent_t = g.gamma(2.0, 0.3, size=M)
    child_t = np.clip(parent_t - 0.004 + g.normal(0.0, 0.05, size=M), 0.0, None)
    par = {"v_ll": np.ones(n), "v2_ll": np.ones(n), "t_ll": parent_t, "t_err": np.zeros(M)}
    r = {"v_ll": np.full(n, 0.9), "v2_ll": np.full(n, 0.9), "t_ll": child_t, "t_err": np.zeros(M)}
    scm = loopscore._paired_fields(r, par, n, M, None, h)
    no_delta = loopscore._paired_fields(r, par, n, M, None, None)
    keys = {k for k in scm if no_delta[k] is None and scm[k] is not None} | {"dT_ll", "se_dT_ll"}
    assert keys == {"dT_ll", "se_dT_ll", "delta_headroom", "delta_se", "delta", "delta_binding", "near_delta", "label",
                    "label_rows", "label_status"}
    got = rdelta.label_edit(parent_t, child_t, h)
    assert set(got) - keys == {"delta_rule"} and keys <= set(got)
    assert {k: got[k] for k in keys} == {k: scm[k] for k in keys}
    assert got["label_status"] == "resolved" and rdelta.label_edit(parent_t, child_t, None)["label_status"] == "resolved"


# --- the freeze -----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def run_dir(pair, tmp_path_factory):
    """A committed-looking run of two synthetic datasets (the toy pair, and a second toy). Its pairs ran without a
    replay; the partition and the records say replay on (one passing replay each, under the rule's limit), so that the
    freeze's other checks can be exercised (``toy_requirements``)."""
    rec, _ = pair
    second = rr.run_pair(toy_prep("toyref2", seed=1), KEY, tmp_path_factory.mktemp("second"), trials=2,
                         entries=ENTRIES, **SMALL)
    root = tmp_path_factory.mktemp("runs")
    d = root / "real-ref-test"
    d.mkdir()
    datasets = [rec["dataset"], second["dataset"]]
    # replayed, as far as the record goes: one passing replay under the agents' N100 limits at each pool's rows
    lim = lambda p: real_delta.expected_limits(p["n_test"])
    rec, second = ({**p, "replay_limits": lim(p), "replays": [{"entry": p["ref_entry"], "passes": True,
                                                                "predict_limit_s": lim(p)["predict_seconds"]}]}
                   for p in (rec, second))
    (d / "meta.json").write_text(json.dumps({
        "git_commit": "abc", "git_dirty_tracked": False, "git_untracked_code": False, "starter": "logistic",
        "missing": "none", "trials": 2, "image_id": None, "prereg_sha256": real_delta.prereg_sha256(),
        "key_fingerprint": fingerprint(KEY), "code_hash": rr.code_hash(), "refhpo_code_hash": refhpo.code_hash(),
        "n_train": SMALL["n_train"], "library": sorted(ENTRIES),
        "replay_limits": {"predict_time": config.DEFAULTS["predict_time"]}, "g0_check": {"sha256": "6" * 64},
        "datasets": {rec["dataset"]: {"g0_data_hash": rec["data_hash"]},
                     second["dataset"]: {"g0_data_hash": second["data_hash"]}}}))
    (d / "partition.json").write_text(json.dumps({"datasets": datasets, "missing": "none", "trials": 2,
                                                  "replay": True}))
    (d / "pairs-w0.jsonl").write_text(json.dumps(rec) + "\n")
    (d / "pairs-w1.jsonl").write_text(json.dumps(second) + "\n")
    start = {"git_commit": "abc", "git_dirty_tracked": False, "git_untracked_code": False, "code_hash": rr.code_hash(),
             "started_utc": "2026-11-01T10:00:00+00:00"}
    (d / "sessions-w0.jsonl").write_text(json.dumps({"worker": 0, **start}) + "\n" + json.dumps(
        {"worker": 0, "exit_reason": "completed", "finished_utc": "2026-11-01T12:00:00+00:00"}) + "\n")
    (d / "sessions-w1.jsonl").write_text(json.dumps({"worker": 1, **start}) + "\n")
    return root, d, [rec, second]


@pytest.fixture
def toy_requirements(run_dir, monkeypatch):
    """The freeze's requirements set to the toy run's: its two datasets, 2 trials, any image, the public key, its
    600 training rows, its three entries and its G0 check (a stand-in: the toys are not in the committed one)."""
    monkeypatch.setattr(real_delta, "REQUIRED_DATASETS", frozenset(p["dataset"] for p in run_dir[2]))
    monkeypatch.setattr(real_delta, "REQUIRED_TRIALS", 2)
    monkeypatch.setattr(real_delta, "REQUIRED_IMAGE", None)
    monkeypatch.setattr(real_delta, "REQUIRED_KEY_FINGERPRINT", fingerprint(KEY))
    monkeypatch.setattr(real_delta, "REQUIRED_N_TRAIN", SMALL["n_train"])
    monkeypatch.setattr(real_delta, "required_library", lambda: sorted(ENTRIES))
    monkeypatch.setattr(real_delta, "g0_check", lambda: ("6" * 64, {p["dataset"]: p["data_hash"] for p in run_dir[2]}))


def test_freeze_writes_one_percent_of_each_headroom(run_dir, toy_requirements, tmp_path, monkeypatch):
    root, d, recs = run_dir
    fr = real_delta.freeze(real_delta.load_run(d))
    assert fr["complete"] and fr["problems"] == [] and len(fr["rows"]) == 2
    monkeypatch.setattr(sys, "argv", ["real_delta", "--run", d.name, "--run-id", "real-delta-test", "--root",
                                      str(root), "--out-root", str(tmp_path)])
    assert real_delta.main() == 0
    out = tmp_path / "real-delta-test"
    for rec in recs:  # the term by hand from the pair record, and read back through real.delta
        assert rdelta.headroom_term(rec["dataset"], rec["data_hash"], "none", out / "delta_real.csv") == \
            pytest.approx(0.01 * (rec["T_start"] - rec["R_ref"]), rel=1e-9)
    with (out / "delta_real.csv").open(encoding="utf-8") as f:
        assert tuple(csv.DictReader(f).fieldnames) == rdelta.CSV_FIELDS
    meta = json.loads((out / "meta.json").read_text())
    assert meta["complete"] and meta["fraction"] == 0.01 and meta["se_mult"] == 5.0
    assert "complete: frozen" in (out / "summary.md").read_text(encoding="utf-8")


def test_freeze_refuses_an_incomplete_or_inconsistent_run(run_dir, toy_requirements, tmp_path, monkeypatch):
    root, d, recs = run_dir
    run = real_delta.load_run(d)
    problems = lambda r: " ".join(real_delta.freeze(r)["problems"])
    fr = real_delta.freeze({**run, "pairs": run["pairs"][:1]})
    assert not fr["complete"] and fr["problems"] == [f"{recs[1]['dataset']}: no finished pair"]
    other = {**run, "meta": {**run["meta"], "datasets": {**run["meta"]["datasets"],
                                                         recs[0]["dataset"]: {"g0_data_hash": "0" * 64}}}}
    assert "data_hash differs" in problems(other)
    changed = {**run, "pairs": run["pairs"] + [{**run["pairs"][0], "R_ref": 0.1, "_source": "pairs-w2.jsonl"}]}
    assert "ambiguous" in problems(changed)
    assert "not the partition's" in problems({**run, "partition": {**run["partition"], "missing": "train_mean"}})
    units = {**run, "pairs": [run["pairs"][0], {**run["pairs"][1], "code_hashes": ["0123456789abcdef"]}]}
    assert f"units' code hashes are not [meta.json's refhpo_code_hash {refhpo.code_hash()!r}] in the pairs of " \
           f"['{recs[1]['dataset']}']" in problems(units)
    (root / "short").mkdir()
    for f in ("meta.json", "partition.json", "pairs-w0.jsonl"):
        (root / "short" / f).write_bytes((d / f).read_bytes())
    monkeypatch.setattr(sys, "argv", ["real_delta", "--run", "short", "--run-id", "x", "--root", str(root),
                                      "--out-root", str(tmp_path)])
    assert real_delta.main() == 1 and not (tmp_path / "x" / "delta_real.csv").exists()
    assert "INCOMPLETE" in (tmp_path / "x" / "summary.md").read_text(encoding="utf-8")


def test_freeze_refuses_a_run_that_is_not_prereg_s(run_dir):
    """Under the real requirements, the toy run (two other datasets, 2 trials, no replay image) and a dirty or
    replay-less variant of it are refused, so no smoke run becomes a loadable delta_real.csv."""
    _, d, _ = run_dir
    run = real_delta.load_run(d)
    text = " ".join(real_delta.freeze(run)["problems"])
    assert "are not PREREG §5.11's" in text and "trial count 2 is not 200" in text
    assert "the pairs' image ['null'] is not the agents' approved" in text  # replayed on no image
    smoke = {**run, "partition": {**run["partition"], "replay": False},
             "meta": {**run["meta"], "git_dirty_tracked": True},
             "sessions": [{**run["sessions"][0], "worker": 1, "git_untracked_code": True}]}
    text = " ".join(real_delta.freeze(smoke)["problems"])
    assert "without the sandbox replay" in text and "meta.json does not record a clean tree" in text
    assert "the sessions of workers ['1'] do not record a clean tree" in text
    no_g0 = {**run, "meta": {**run["meta"], "datasets": {}}}
    assert "no G0 data hash" in " ".join(real_delta.freeze(no_g0)["problems"])
    assert real_delta.REQUIRED_DATASETS == frozenset(rr.PRIMARY) and real_delta.REQUIRED_TRIALS == 200
    assert real_delta.REQUIRED_IMAGE == config.APPROVED_IMAGE_ID


# --- the replay's limits: the agents' N100 rule (PREREG §5.4) -------------------------------------------------
def predict_limit_by_hand(rows):
    """PREREG §5.4's N100 predict rule from its table: 30 s per container + 270 s per 10^6 rows, never below 60 s."""
    return max(60.0, 30.0 + 270.0 * rows / 1e6)


def test_the_replay_limits_are_the_frozen_n100_rule_at_the_test_pools_rows():
    from harness.sandbox import Limits

    for rows in (0, 3_400, 35_500, 111_111, 574_012, 1_000_000, 1_043_000):
        lim = rr.replay_limits(rows)
        assert lim.predict_seconds == pytest.approx(predict_limit_by_hand(rows), abs=1e-9)
        assert lim == Limits(predict_seconds=lim.predict_seconds)  # fit 300 s, 3 GB and the rest unchanged
        assert (lim.train_seconds, lim.memory) == (300.0, "3g")
    assert rr.replay_limits(1_043_000).predict_seconds == pytest.approx(311.61)  # PREREG §5.4's full-stream figure
    assert rr.replay_limits(1_000_000).predict_seconds == Limits().predict_seconds == 300.0  # SCM's replays: the same
    # the six reference pools (the loops' block layout, so the G0 check's pools): the figures the docstring gives
    pools = {r["dataset"]: r["test_pool"] for r in json.loads(rr.G0_CHECK.read_text(encoding="utf-8"))["records"]}
    got = {d: round(rr.replay_limits(pools[d]).predict_seconds, 2) for d in rr.PRIMARY}
    assert got == {"covertype": 184.98, "MiniBooNE": 63.1, "higgs": 60.0, "jannis": 60.0, "adult": 60.0,
                   "electricity": 60.0}


class FakeSandbox:
    """``harness.sandbox.Sandbox`` as a replay uses it, recording the limits it is given: the train script runs here
    (it holds an estimator this test pickled) and the predict container "takes" ``PREDICT_S`` seconds, a timeout past
    its limit as in the real one."""
    PREDICT_S = 10.0
    made: list = []

    def __init__(self, limits=None, image=None, **_):
        from harness.sandbox import Limits

        self.limits, self.image = limits or Limits(), image
        FakeSandbox.made.append(self)

    def new_workdir(self):
        return "wd"

    def train(self, wd, train_py, X, y, seed):
        ns: dict = {}
        exec(train_py, ns)
        self.model = ns["fit"](X, y, seed)
        return SimpleNamespace(exit_reason="ok", seconds=1.0, stderr_tail="")

    def predict(self, wd, X, n_classes):
        if self.PREDICT_S > self.limits.predict_seconds:
            return SimpleNamespace(exit_reason="timeout", seconds=self.limits.predict_seconds, stderr_tail="",
                                   extra={}), None
        return SimpleNamespace(exit_reason="ok", seconds=self.PREDICT_S, stderr_tail="", extra={}), \
            self.model.predict_proba(X)

    def cleanup(self, wd):
        pass


@pytest.fixture
def fake_sandbox(monkeypatch):
    import harness.sandbox

    FakeSandbox.made = []
    monkeypatch.setattr(harness.sandbox, "Sandbox", FakeSandbox)
    monkeypatch.setattr(harness.sandbox, "docker_healthy", lambda *a, **k: True)
    return FakeSandbox


def test_the_ported_replay_is_refhpos_under_the_rules_limit(prep, fake_sandbox, monkeypatch):
    """The same replay as refhpo's (same inputs, same record) but for its limits: a model that takes 100 s to predict
    the toy pool passes ref-hpo's flat 300 s and breaks the agents' 60 s, the rule at 3,400 rows."""
    _, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    k = len(prep.class_names)
    model = refhpo.build("grid:starter_logistic", {}, 7).fit(train.X, train.y)
    args = ("grid:starter_logistic", {}, 7, train, test.X, refhpo.predict(model, test.X, k), rr.onehot(test.y, k),
            "sha256:test")
    lim = rr.replay_limits(len(test.y))
    assert lim.predict_seconds == 60.0 and rr.replay_in_sandbox is not refhpo.replay_in_sandbox
    ours, scm = rr.replay_in_sandbox(*args, lim), refhpo.replay_in_sandbox(*args)
    assert [s.limits.predict_seconds for s in fake_sandbox.made] == [60.0, 300.0]
    assert ours["passes"] and ours.pop("predict_limit_s") == 60.0 and ours == scm  # a fast model: the same record
    monkeypatch.setattr(FakeSandbox, "PREDICT_S", 100.0)
    slow, slow_scm = rr.replay_in_sandbox(*args, lim), refhpo.replay_in_sandbox(*args)
    assert slow_scm["passes"] and not slow["passes"] and slow["breach"] == "predict timeout"
    assert slow["predict_limit_s"] == 60.0


def test_a_pair_replays_under_the_rules_limit_and_records_it(prep, fake_sandbox, tmp_path, monkeypatch):
    rec = rr.run_pair(prep, KEY, tmp_path, trials=2, entries=ENTRIES, image="sha256:test", **SMALL)
    want = predict_limit_by_hand(rec["n_test"])
    assert want == 60.0 and [s.limits.predict_seconds for s in fake_sandbox.made] == [want]
    assert rec["replay_limits"]["predict_seconds"] == want and rec["replay_limits"]["train_seconds"] == 300.0
    assert rec["replays"][0]["predict_limit_s"] == want and rec["status"] == "ok"
    # every candidate too slow for the rule (ref-hpo's 300 s would pass them all): none passes, no reference is set
    monkeypatch.setattr(FakeSandbox, "PREDICT_S", 100.0)
    slow = rr.run_pair(prep, KEY, tmp_path / "slow", trials=2, entries=ENTRIES, image="sha256:test", **SMALL)
    assert slow["status"] == "no candidate passed the sandbox limits" and slow.get("R_ref") is None
    assert {r["breach"] for r in slow["replays"]} == {"predict timeout"}


def test_freeze_refuses_other_replay_limits(run_dir, toy_requirements):
    _, d, recs = run_dir
    run = real_delta.load_run(d)
    problems = lambda r: " ".join(real_delta.freeze(r)["problems"])
    flat = {**recs[0]["replay_limits"], "predict_seconds": 300.0}  # #131's Limits(): ref-hpo's flat 300 s
    pairs = [{**run["pairs"][0], "replay_limits": flat}, run["pairs"][1]]
    assert f"{recs[0]['dataset']}: the replay limits" in problems({**run, "pairs": pairs})
    pairs = [{**run["pairs"][0], "replays": [{"passes": True, "predict_limit_s": 300.0}]}, run["pairs"][1]]
    assert "a replay ran under another predict limit than 60.0 s" in problems({**run, "pairs": pairs})
    meta = {**run["meta"], "replay_limits": {"predict_time": {**config.DEFAULTS["predict_time"], "floor_s": 18.2}}}
    assert "is not the N100's" in problems({**run, "meta": meta})
    pairs = [{**run["pairs"][0], "replays": []}, run["pairs"][1]]  # the limit check would be empty
    assert f"{recs[0]['dataset']}: the pair records no replay" in problems({**run, "pairs": pairs})
    no_rows = {k: v for k, v in run["pairs"][0].items() if k != "n_test"}
    assert "the pair records no test-pool row count" in problems({**run, "pairs": [no_rows, run["pairs"][1]]})
    assert real_delta.REQUIRED_PREDICT_TIME == {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}


# --- a clean tree, refused at start ---------------------------------------------------------------------------
@pytest.mark.parametrize("state", [{"git_dirty_tracked": True, "dirty_reasons": ["changed: real/reference.py"]},
                                   {"git_untracked_code": True, "untracked_code": ["real/scratch.py"]}])
def test_cli_refuses_a_dirty_tree_before_writing_anything(monkeypatch, tmp_path, state):
    monkeypatch.setattr(rr, "_git_state", lambda: {**CLEAN, **state})
    monkeypatch.setattr(rr, "load_master_key", lambda: pytest.fail("the key was read"))
    monkeypatch.setattr(rr, "OUT_ROOT", tmp_path / "real-ref")
    monkeypatch.setattr(rr, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(sys, "argv", ["real.reference", "run", "--run-id", "x"])
    with pytest.raises(SystemExit, match="the tree is not clean"):
        rr.main()
    assert not (tmp_path / "real-ref").exists() and not (tmp_path / "raw").exists()  # no partition.json, no meta.json


def test_the_clean_tree_rule_is_harness_gitstates_on_the_repository(monkeypatch):
    import harness.gitstate

    seen = []
    monkeypatch.setattr(harness.gitstate, "git_state", lambda repo, *a, **k: seen.append((repo, a, k)) or "state")
    assert rr._git_state() == "state" and seen == [(REPO_ROOT, (), {"run_inputs": (rr.G0_CHECK,)})]
    assert rr.G0_CHECK == REPO_ROOT / "results" / "real-check" / "real-check-20261004b" / "summary.json"
    assert rr.GIT_FIELDS == ("git_commit", "git_dirty_tracked", "git_untracked_code")


def test_the_g0_check_is_a_run_input_of_the_clean_tree_rule(tmp_path):
    """harness.gitstate's run-input rule, which the start check relies on, on a throwaway repository: a committed G0
    file unchanged is clean, though results/ changes never count; edited or untracked, it is not."""
    from harness import gitstate

    repo = tmp_path / "repo"
    g0 = repo / "results" / "real-check" / "x" / "summary.json"
    floor = repo / gitstate.FROZEN_INPUTS[0]  # the runner's own frozen input, which every check requires
    for f in (g0, floor):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}\n")
    git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                                    check=True, capture_output=True)
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "x")
    (repo / "results" / "real-ref" / "run").mkdir(parents=True)
    (repo / "results" / "real-ref" / "run" / "meta.json").write_text("{}")  # a run's own output: never dirty
    state = gitstate.git_state(repo, run_inputs=(g0,))
    assert not state["git_dirty_tracked"] and not state["git_untracked_code"]
    g0.write_text('{"edited": true}\n')
    assert "run input changed: results/real-check/x/summary.json" in gitstate.git_state(repo, run_inputs=(g0,))[
        "dirty_reasons"]
    assert not gitstate.git_state(repo)["git_dirty_tracked"]  # without the run input, an edit under results/ passes
    untracked = repo / "results" / "real-check" / "y" / "summary.json"
    untracked.parent.mkdir()
    untracked.write_text("{}\n")
    assert gitstate.git_state(repo, run_inputs=(untracked,))["git_dirty_tracked"]


def test_freeze_checks_one_commit_and_the_g0_check(run_dir, toy_requirements, monkeypatch):
    _, d, recs = run_dir
    run = real_delta.load_run(d)
    problems = lambda r: " ".join(real_delta.freeze(r)["problems"])
    assert real_delta.freeze(run)["complete"]
    starts = [s for s in run["sessions"] if "started_utc" in s]
    later = [starts[0], {**starts[1], "git_commit": "def"}]  # worker 1 started at another (clean) commit
    assert "the sessions of workers ['1'] ran another commit than meta.json's 'abc'" in problems(
        {**run, "sessions": later})
    no_commit = {k: v for k, v in run["meta"].items() if k != "git_commit"}
    assert "ran another commit than meta.json's None" in problems({**run, "meta": no_commit})
    sha, hashes = real_delta.g0_check()
    monkeypatch.setattr(real_delta, "g0_check", lambda: ("0" * 64, hashes))  # the committed file has changed since
    assert "G0 check sha256" in problems(run)
    monkeypatch.setattr(real_delta, "g0_check", lambda: (sha, {**hashes, recs[0]["dataset"]: "1" * 64}))
    assert f"{recs[0]['dataset']}: meta.json's G0 data hash is not the committed G0 check's" in problems(run)


def test_freeze_reads_the_git_flags(run_dir, toy_requirements):
    _, d, _ = run_dir
    run = real_delta.load_run(d)
    problems = lambda r: " ".join(real_delta.freeze(r)["problems"])
    for meta in ({k: v for k, v in run["meta"].items() if k != "git_untracked_code"},
                 {**run["meta"], "git_dirty_tracked": None}, {**run["meta"], "git_dirty_tracked": True}):
        assert "meta.json does not record a clean tree" in problems({**run, "meta": meta})
    starts = [s for s in run["sessions"] if "started_utc" in s]
    old = {**starts[1], "git_dirty": False}  # #131's field alone is not enough
    del old["git_dirty_tracked"]
    assert "the sessions of workers ['1'] do not" in problems({**run, "sessions": [starts[0], old]})
    assert problems({**run, "sessions": [s for s in run["sessions"] if "started_utc" not in s]}).startswith(
        "no session start line")


# --- every pin at the freeze ----------------------------------------------------------------------------------
PIN_CASES = {
    "key": (lambda r: {**r, "meta": {**r["meta"], "key_fingerprint": "0" * 16}}, "not the master key's"),
    "prereg": (lambda r: {**r, "meta": {**r["meta"], "prereg_sha256": "0" * 64}}, "not the current PREREG.md's"),
    "meta code hash": (lambda r: {**r, "meta": {**r["meta"], "code_hash": "0" * 16}}, "the real code hash is not"),
    "session code hash": (lambda r: {**r, "sessions": [{**r["sessions"][0], "code_hash": "0" * 16},
                                                       *r["sessions"][1:]]}, "the real code hash is not"),
    "pair code hash": (lambda r: {**r, "pairs": [{**r["pairs"][0], "real_code_hash": "0" * 16}, r["pairs"][1]]},
                       "the real code hash is not"),
    "units' code hashes": (lambda r: {**r, "pairs": [{**r["pairs"][0], "code_hashes": [refhpo.code_hash(), "0" * 16]},
                                                     r["pairs"][1]]}, "the units' code hashes are not"),
    "meta refhpo hash": (lambda r: {**r, "meta": {**r["meta"], "refhpo_code_hash": "0" * 16}},
                         "the units' code hashes are not"),
    "meta n_train": (lambda r: {**r, "meta": {**r["meta"], "n_train": 3001}}, "n_train is not 600"),
    "pair n_train": (lambda r: {**r, "pairs": [{**r["pairs"][0], "n_train": 3001}, r["pairs"][1]]},
                     "n_train is not 600"),
    "meta library": (lambda r: {**r, "meta": {**r["meta"], "library": sorted(ENTRIES)[:2]}}, "the library is not"),
    "pair library": (lambda r: {**r, "pairs": [{**r["pairs"][0], "entries": r["pairs"][0]["entries"][:2]},
                                               r["pairs"][1]]}, "the library is not"),
}


@pytest.mark.parametrize("case", sorted(PIN_CASES))
def test_freeze_checks_every_pin(run_dir, toy_requirements, case):
    _, d, _ = run_dir
    run = real_delta.load_run(d)
    assert real_delta.freeze(run)["complete"]
    change, words = PIN_CASES[case]
    fr = real_delta.freeze(change(run))
    assert not fr["complete"] and words in " ".join(fr["problems"]), fr["problems"]


def test_the_freezes_pins_are_the_real_ones():
    from bottomless.seeds import MASTER_KEY_FINGERPRINT

    assert real_delta.REQUIRED_KEY_FINGERPRINT == MASTER_KEY_FINGERPRINT and real_delta.REQUIRED_N_TRAIN == 3000
    assert real_delta.required_library() == sorted(refhpo.library()) and len(real_delta.required_library()) == 33
    assert real_delta.prereg_sha256() == hashlib.sha256((REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()


# --- the pair locks -------------------------------------------------------------------------------------------
def _owner(pid=None, worker=0):
    from bottomless.detach import _creation

    pid = pid or os.getpid()
    return {"pid": pid, "created": _creation(pid), "worker": worker}


def test_the_lock_writes_its_owner_through_the_handle_that_creates_it(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "_write_json", lambda *a: pytest.fail("a fresh lock is written in two steps"))
    assert rr._lock(tmp_path / "p", _owner())
    assert json.loads((tmp_path / "p" / "lock.json").read_text()) == _owner()


@pytest.mark.parametrize("content", [b"", b'{"pid": 1', b"\xff\xfe"])
def test_a_young_empty_or_unreadable_lock_is_held_and_an_old_one_stale(tmp_path, content):
    path = tmp_path / "p" / "lock.json"
    path.parent.mkdir()
    path.write_bytes(content)  # what refhpo._lock leaves between creating the file and writing it
    assert refhpo._lock(tmp_path / "p", _owner(worker=1))  # ref-hpo's lock takes it: the race #131 had
    path.write_bytes(content)
    assert not rr._lock(tmp_path / "p", _owner(worker=2))  # this module's waits for the writer
    old = time.time() - rr.LOCK_GRACE_SECONDS - 5
    os.utime(path, (old, old))
    assert rr._lock(tmp_path / "p", _owner(worker=2)) and json.loads(path.read_text()) == _owner(worker=2)
    assert rr.LOCK_GRACE_SECONDS == 60


def test_a_lock_held_by_a_live_process_is_kept_and_a_dead_ones_taken(tmp_path):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert rr._lock(tmp_path / "p", _owner(sleeper.pid, worker=1))
        assert not rr._lock(tmp_path / "p", _owner(worker=2))
    finally:
        sleeper.kill()
        sleeper.wait()
    assert rr._lock(tmp_path / "p", _owner(worker=2)) and json.loads((tmp_path / "p" / "lock.json").read_text())[
        "worker"] == 2


LOCK_RACER = """
import json, os, sys, time
from pathlib import Path
from bottomless.detach import _creation
from real.reference import _lock
root, rounds, w = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
owner = {"pid": os.getpid(), "created": _creation(os.getpid()), "worker": int(w)}
(root / f"ready-{w}").write_text("")
for i in range(rounds):
    while not (root / f"go-{i}").exists():
        pass
    print(json.dumps([i, _lock(root / f"pair-{i}", owner)]), flush=True)
    (root / f"done-{i}-{w}").write_text("")
while not (root / "done").exists():
    time.sleep(0.01)
"""


def test_racing_workers_never_take_one_pair_twice(tmp_path):
    """Six processes take the same pair lock at once, round after round: a fresh lock, a lock whose process is gone,
    and an old empty lock (both stale, so every racer may try to take them over). Exactly one wins each round. (Nine
    rounds: on Windows each liveness check is a PowerShell call.)"""
    n, kinds = 6, ["fresh", "dead", "old-empty"] * 3
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    procs = [subprocess.Popen([sys.executable, "-c", LOCK_RACER, str(tmp_path), str(len(kinds)), str(w)],
                              cwd=REPO_ROOT, stdout=subprocess.PIPE, text=True) for w in range(n)]
    try:
        t0 = time.time()
        while len(list(tmp_path.glob("ready-*"))) < n:
            assert time.time() - t0 < 240 and all(p.poll() is None for p in procs), "a racer did not start"
            time.sleep(0.05)
        for i, kind in enumerate(kinds):
            lock = tmp_path / f"pair-{i}" / "lock.json"
            lock.parent.mkdir()
            if kind == "dead":
                lock.write_text(json.dumps({"pid": gone.pid, "created": "gone", "worker": 9}))
            elif kind == "old-empty":
                lock.write_bytes(b"")
                old = time.time() - rr.LOCK_GRACE_SECONDS - 60
                os.utime(lock, (old, old))
            (tmp_path / f"go-{i}").write_text("")  # every racer meets the round's lock together
            while len(list(tmp_path.glob(f"done-{i}-*"))) < n:
                assert time.time() - t0 < 600 and all(p.poll() is None for p in procs), f"round {i} did not end"
                time.sleep(0.02)
    finally:
        for i in range(len(kinds)):
            (tmp_path / f"go-{i}").write_text("")
        (tmp_path / "done").write_text("")
        outs = [p.communicate(timeout=120)[0] for p in procs]
    wins = [0] * len(kinds)
    for out in outs:
        for line in out.splitlines():
            i, won = json.loads(line)
            wins[i] += won
    assert wins == [1] * len(kinds), dict(zip(kinds, wins))


def test_a_taker_of_a_stale_lock_backs_off_when_another_overwrites_it(tmp_path, monkeypatch):
    """Two workers found the same stale lock: the one whose owner is overwritten while it settles does not take it."""
    path = tmp_path / "p" / "lock.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"pid": 2**22 + 7, "created": "gone", "worker": 9}))  # no such process
    other = {"pid": 2**22 + 8, "created": "x", "worker": 2}
    settled = []

    def sleep(seconds):  # the other taker's replace lands while this one waits
        settled.append(seconds)
        rr._replace_owner(path, other)

    monkeypatch.setattr(rr, "time", SimpleNamespace(time=time.time, sleep=sleep, perf_counter=time.perf_counter))
    assert not rr._lock(tmp_path / "p", _owner(worker=1)) and settled == [rr.TAKEOVER_SETTLE_SECONDS]
    assert json.loads(path.read_text()) == other and rr.TAKEOVER_SETTLE_SECONDS == 1.0
    assert not list(path.parent.glob("*.tmp"))  # each taker's temporary file is its own and is gone


def test_a_taker_backs_off_when_the_lock_changed_during_its_liveness_check(tmp_path, monkeypatch):
    """The review of 2026-10-28: on Windows alive() runs PowerShell and can take longer than TAKEOVER_SETTLE_SECONDS,
    so another taker can replace the stale lock and read itself back before this one decides. This one must then not
    replace it: it re-reads the lock and backs off when it is no longer the lock it judged stale."""
    path = tmp_path / "p" / "lock.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"pid": 2**22 + 7, "created": "gone", "worker": 9}))  # no such process
    other = {"pid": 2**22 + 8, "created": "x", "worker": 2}

    def slow_alive(held):  # the other taker's whole takeover lands while this liveness check runs
        rr._replace_owner(path, other)
        return False

    monkeypatch.setattr("bottomless.detach.alive", slow_alive)
    assert not rr._lock(tmp_path / "p", _owner(worker=1))
    assert json.loads(path.read_text()) == other  # the other taker's owner stands
    assert not list(path.parent.glob("*.tmp"))


# --- a run's end, its time cap and its resume, on the command line -------------------------------------------
def test_a_pair_another_worker_finished_counts_as_done(tmp_path, monkeypatch):
    """Worker 1 meets toyA held by a live worker, which finishes it while worker 1 runs toyB, and also finishes toyC
    before worker 1 reaches it (and still holds it: a worker keeps its locks until it exits). Worker 1 counts both as
    done and ends "completed", not "held by another worker"."""
    import bottomless.detach

    names, args, out, raw = _cli(tmp_path, monkeypatch, names=("toyA", "toyB", "toyC"))
    other = {"pid": 2**22 + 12345, "created": "other", "worker": 0}  # a live worker, as far as the locks can tell
    real_alive = bottomless.detach.alive
    monkeypatch.setattr(bottomless.detach, "alive", lambda rec: rec.get("pid") == other["pid"] or real_alive(rec))
    (raw / rr.pair_id("toyA")).mkdir(parents=True)
    (raw / rr.pair_id("toyA") / "lock.json").write_text(json.dumps(other))
    real_run_pair = rr.run_pair

    def run_pair(prep, key, raw_root, **kw):  # while worker 1 runs toyB, the other worker finishes toyA and toyC
        if prep.name == "toyB":
            for n in ("toyA", "toyC"):
                ds = rr.DATASETS[n]
                from real.download import load_table
                p = prepare(load_table(ds, tmp_path / "cache", download=False), ds.rule(), "binary")
                real_run_pair(p, key, raw_root, **{**kw, "heartbeat": None, "ds": ds, "expected_data_hash": None})
                (raw_root / rr.pair_id(n) / "lock.json").write_text(json.dumps(other))
        return real_run_pair(prep, key, raw_root, **kw)

    monkeypatch.setattr(rr, "run_pair", run_pair)
    tried, real_lock = [], rr._lock
    monkeypatch.setattr(rr, "_lock", lambda raw_dir, owner: tried.append(raw_dir.name) or real_lock(raw_dir, owner))
    _run_cli(monkeypatch, args, 1)
    end = _lines(out / "sessions-w1.jsonl")[-1]
    assert end["exit_reason"] == "completed" and end["skipped_locked"] == []
    assert tried == [rr.pair_id("toyA"), rr.pair_id("toyB")]  # toyC's pair.json was read before any lock
    assert [p["dataset"] for p in _lines(out / "pairs-w1.jsonl")] == ["toyB"]  # the other worker records its own
    assert all((raw / rr.pair_id(n) / "pair.json").exists() for n in names)


def test_the_runner_leaves_a_lock_being_written_to_its_writer(tmp_path, monkeypatch):
    """An empty lock a moment old (another worker between creating and writing it, under ref-hpo's lock) is held:
    the worker skips that pair and says so, and runs nothing of it."""
    names, args, out, raw = _cli(tmp_path, monkeypatch, names=("toyA",))
    (raw / rr.pair_id("toyA")).mkdir(parents=True)
    (raw / rr.pair_id("toyA") / "lock.json").write_bytes(b"")
    monkeypatch.setattr(rr, "run_pair", lambda *a, **k: pytest.fail("a held pair was run"))
    _run_cli(monkeypatch, args, 1)
    end = _lines(out / "sessions-w1.jsonl")[-1]
    assert end["exit_reason"].endswith("1 held by another worker") and end["skipped_locked"] == [rr.pair_id("toyA")]
    assert (raw / rr.pair_id("toyA") / "lock.json").read_bytes() == b""  # left to its writer


def test_max_minutes_stops_between_units_and_the_next_pause_resumes(tmp_path, monkeypatch):
    """--max-minutes 1.5 on a clock that moves a minute per unit: two units run, then "time limit"; the same command
    without the cap runs only the units left, and both pairs finish."""
    names, args, out, raw = _cli(tmp_path, monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(rr, "time", SimpleNamespace(perf_counter=lambda: clock[0], time=time.time, sleep=time.sleep))
    ran, real_unit = [], rr.run_unit

    def run_unit(name, *a, **k):
        ran.append(name)
        clock[0] += 60.0
        return real_unit(name, *a, **k)

    monkeypatch.setattr(rr, "run_unit", run_unit)
    _run_cli(monkeypatch, args, 0, "--max-minutes", "1.5")
    sessions = _lines(out / "sessions-w0.jsonl")
    assert sessions[0]["max_minutes"] == 1.5 and sessions[-1]["exit_reason"] == "time limit"
    assert len(ran) == 2 and len(_lines(raw / rr.pair_id("toyA") / "units.jsonl")) == 2
    assert not (out / "pairs-w0.jsonl").exists() and not (raw / rr.pair_id("toyA") / "pair.json").exists()
    first = list(ran)
    _run_cli(monkeypatch, args, 0)  # the next pause: the same command
    assert ran[2:] == [e for e in rr.library() if e not in first] + list(rr.library())  # nothing rerun
    assert _lines(out / "sessions-w0.jsonl")[-1]["exit_reason"] == "completed"
    assert [p["dataset"] for p in _lines(out / "pairs-w0.jsonl")] == names
    assert len(_lines(raw / rr.pair_id("toyA") / "units.jsonl")) == 3


# --- missing values: train_mean_mode ---------------------------------------------------------------------------
def test_train_mean_mode_takes_the_training_mode_on_nominal_columns_and_the_mean_on_numeric_ones():
    X = np.array([[1.0, 2.0, np.nan], [3.0, 2.0, 0.0], [np.nan, 1.0, 5.0], [5.0, np.nan, 7.0], [7.0, 1.0, 0.0],
                  [9.0, 0.0, np.nan]])
    tr, ev = rr.Rows(X, np.zeros(6, int)), rr.Rows(np.array([[np.nan, np.nan, np.nan]]), np.array([1]))
    kinds = ("nominal", "nominal", "numeric")
    (ftr, fev), n = rr.fill_missing(tr, ev, kinds=kinds)
    # column 0: codes 1,3,5,7,9 once each, a tie: the lowest code; column 1: 2 and 1 twice each, 0 once: the lowest of
    # the tie, 1; column 2 numeric: the mean of 0, 5, 7, 0
    assert n == 7 and fev.X.tolist() == [[1.0, 1.0, 3.0]]
    assert ftr.X[2, 0] == 1.0 and ftr.X[3, 1] == 1.0 and ftr.X[0, 2] == ftr.X[5, 2] == 3.0
    (mtr, mev), _ = rr.fill_missing(tr, ev)  # train_mean: the codes' means, between categories
    assert mev.X.tolist() == [[5.0, 1.2, 3.0]]
    from sklearn.impute import SimpleImputer  # a second implementation, column by column

    by_hand = np.column_stack([SimpleImputer(strategy="most_frequent" if k == "nominal" else "mean").fit(
        X[:, [j]]).transform(np.vstack([X, ev.X])[:, [j]])[:, 0] for j, k in enumerate(kinds)])
    assert np.array_equal(np.vstack([ftr.X, fev.X]), by_hand)
    with pytest.raises(ValueError, match="numeric or nominal"):
        rr.fill_missing(tr, kinds=("nominal", "numeric"))
    with pytest.raises(ValueError, match="numeric or nominal"):
        rr.fill_missing(tr, kinds=("nominal", "ordinal", "numeric"))


def test_train_mean_mode_changes_nothing_on_complete_rows_and_is_train_mean_on_numeric_ones(prep):
    _, train, ev, test = rr.reference_rows(KEY, prep, **SMALL)
    blocks, n = rr.fill_missing(train, ev, test, kinds=prep.feature_kinds)
    assert n == 0 and all(b is o for b, o in zip(blocks, (train, ev, test)))  # bit for bit: the very same rows
    p = toy_prep("toynumeric", missing_rows=range(0, N_ROWS, 50))  # all numeric, as higgs
    _, tr, e, te = rr.reference_rows(KEY, p, **SMALL)
    a, na = rr.fill_missing(tr, e, te)
    b, nb = rr.fill_missing(tr, e, te, kinds=p.feature_kinds)
    assert na == nb > 0 and all(np.array_equal(x.X, y.X) for x, y in zip(a, b))


def toy_nominal_prep(name="toynominal", n=N_ROWS, seed=4):
    """A binary task with a nominal column of skewed category codes (missing in 3% of rows) and a numeric one with
    missing cells, as adult has."""
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, 4))
    X[:, 2] = g.choice(4, size=n, p=[0.1, 0.6, 0.2, 0.1]).astype(float)
    y = (g.uniform(size=n) < 1 / (1 + np.exp(-3.0 * X[:, 0] * X[:, 1] - 0.5 * X[:, 2]))).astype(int)
    X[g.choice(n, size=n * 3 // 100, replace=False), 2] = np.nan
    X[g.choice(n, size=n // 100, replace=False), 3] = np.nan
    t = Table(name, X, y.astype(str), tuple(f"f{i}" for i in range(4)), ("numeric", "numeric", "nominal", "numeric"),
              (None, None, ("a", "b", "c", "d"), None), "md5")
    return prepare(t, TargetRule("binary", positive="1"), "binary")


def test_a_pair_under_train_mean_mode(tmp_path):
    p = toy_nominal_prep()
    rec = rr.run_pair(p, KEY, tmp_path, trials=2, entries=ENTRIES, missing="train_mean_mode", **SMALL)
    assert rec["status"] == "ok" and rec["missing"] == "train_mean_mode" and all(e["ok"] for e in rec["entries"])
    (Xt, yt), _, (Xs, ys) = rows_by_hand(p)
    assert rec["filled_cells"] == int(np.isnan(p.X).sum())
    codes, counts = np.unique(Xt[~np.isnan(Xt[:, 2]), 2], return_counts=True)
    mode, mean3 = codes[np.argmax(counts)], np.nanmean(Xt[:, 3])
    assert mode == 1.0 != np.nanmean(Xt[:, 2])  # the most frequent category, not the codes' mean

    def fill(X):
        X = X.copy()
        X[np.isnan(X[:, 2]), 2], X[np.isnan(X[:, 3]), 3] = mode, mean3
        return X

    by_hand = starter_by_hand().fit(fill(Xt), yt)
    assert rec["T_start"] == pytest.approx(log_loss_by_hand(ys, by_hand.predict_proba(fill(Xs))).mean(), abs=1e-12)
    with pytest.raises(refhpo.SpecMismatch):  # one rule per pair: a resume under the other is refused
        rr.run_pair(p, KEY, tmp_path, trials=2, entries=ENTRIES, missing="train_mean", **SMALL)
    mean_rec = rr.run_pair(p, KEY, tmp_path / "mean", trials=2, entries=ENTRIES, missing="train_mean", **SMALL)
    assert mean_rec["T_start"] != rec["T_start"]  # the two rules give different rows here


# --- what the change leaves alone -----------------------------------------------------------------------------
def test_no_harness_hash_reads_the_real_data_delta_code():
    touched = {"real/reference.py", "real/delta.py", "real/draws.py", "analysis/real_delta.py",
               "tests/test_real_reference.py"}
    hashed = set(config.SCIENCE_FILES) | set(config.INFRA_FILES) | set(config.REDTEAM_FILES)
    hashed |= {f for files in config.PROPOSER_FILES.values() for f in files}
    assert not touched & hashed
    assert not {f"bottomless/{n}" for n in ("tuning.py", "references.py", "refhpo.py", "draws.py", "risk.py")} & touched


def test_modules_import_without_the_seed_the_data_or_docker():
    code = ("import sys; import real.reference, real.delta, analysis.real_delta; "
            "assert 'harness.sandbox' not in sys.modules, 'imported the sandbox'")
    p = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]


# --- on the N100 only: the real reference draws -------------------------------------------------------------
def _cached(name: str) -> bool:
    from real.datasets import DATASETS
    from real.download import arff_path

    return MASTER_SEED_PATH.exists() and arff_path(DATASETS[name]).exists()


@pytest.mark.skipif(not _cached("electricity"), reason="needs the master seed and the cached electricity file")
def test_the_electricity_reference_draw_has_the_g0_pool():
    from bottomless.seeds import load_master_key
    from real.datasets import DATASETS
    from real.download import load_table

    ds = DATASETS["electricity"]
    p = prepare(load_table(ds, download=False), ds.rule(), ds.default_target)
    assert p.data_hash == rr.g0_data_hashes()["electricity"]
    dr, train, ev, test = rr.reference_rows(load_master_key(), p)
    assert (len(train.y), len(ev.y), len(test.y)) == (3000, 4000, 38_312)
