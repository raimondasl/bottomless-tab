"""The re-running gates without LLM calls (gates/replay.py, gates/common.py), on synthetic loop records only: two
scripted F1 loops run by the loop harness on the fake sandbox (``gate_fakes.source_run``). No real loop record is
read, and no gate performance (AUC, FPR, gain retained) is computed anywhere here.

- the lower confidence bounds and the decision rules, against hand computations;
- fresh-seed replay: k units per side and edit, the seeds from the per-draw named stream (not the loop's), the
  parents' replays shared with their own child replays and the starter's across loops, resumability after a crash
  (no finished unit evaluated twice; a torn units.jsonl tail and a dead holder's run lock repaired), the decisions
  recomputed by hand from the stored arrays;
- the training-CV gate: one CV container per distinct train.py and seed, the parent's reused, the folds the draw's;
- refusals: real data before a frozen PREREG, the fake sandbox for LLM code, a resumed run with other settings;
- the shared loop sample (half of each (instance, n) cell's draws of the design grid, from the run config, before
  any loop runs): reproducible, independent of every record, replays run loop by loop on it, sampled loops not done
  are reported, and a design grid that does not describe the source runs, or lacks some of a cell's draws, is
  refused; Occam's subsample hash;
- the loop filter (freeze-list row 47): every runner takes the luna F1 grid (D1, K = 100) by default, and D2,
  K = 300, GLM-5.3 and F0 loops in the same config or run are skipped, never refused;
- the structural dry run reports counts and writes nothing.
"""

from __future__ import annotations

import hashlib
import json
import math
import random

import numpy as np
import pytest
from scipy import stats

from types import SimpleNamespace

from bottomless.seeds import PUBLIC_TEST_KEY
from gate_fakes import (FIXTURE_SCOPE, SAMPLE_SEED, CountingEvaluator, Crash, design_config, h285_spec,
                        source_run)
from gates import common, judge, occam, replay
from harness import config, records
from harness.evaluator import FakeSandboxEvaluator

# the fixture's loops (scripted, K = 8; gate_fakes.FIXTURE_SCOPE), which are the loop sample under SAMPLE_SEED; the
# default seed samples one of them
SCRIPTED = dict(FIXTURE_SCOPE, loop_sample_seed=SAMPLE_SEED)


@pytest.fixture(scope="module")
def kit(loop_data, tmp_path_factory):
    return source_run(tmp_path_factory.mktemp("gsrc"), loop_data)


def edits_of(kit, **kw):
    return common.load_edits(kit.roots.raw, ["r1"], edit_set=kw.get("edit_set", "accepted"), kinds=("scripted",))


# the bounds and the rules ----------------------------------------------------------------------------------------
def test_lcb_forms_match_hand_computations():
    v = [0.01, 0.02, 0.015]
    t = stats.t.ppf(0.95, 2)
    assert common.lcb("replicates_t", 0.05, replicates=v) == pytest.approx(0.015 - t * 0.005 / math.sqrt(3))
    d = np.array([0.1, 0.2, 0.0, 0.3])
    assert common.lcb("rows_z", 0.05, rows=d) == pytest.approx(d.mean() - stats.norm.ppf(0.95) * d.std(ddof=1) / 2)
    assert common.lcb("folds_t", 0.1, folds=[1.0, 2.0]) == pytest.approx(1.5 - stats.t.ppf(0.9, 1) * math.sqrt(0.5)
                                                                         / math.sqrt(2))
    assert common.lcb("replicates_t", 0.05, replicates=[0.2, 0.2, 0.2]) == pytest.approx(0.2)  # no spread: the mean
    assert common.lcb("replicates_t", 0.05, replicates=[0.2]) == -math.inf  # one replicate: no bound
    with pytest.raises(ValueError):
        common.lcb("bootstrap", 0.05, replicates=v)
    with pytest.raises(ValueError):
        common.lcb("rows_z", 0.6, rows=d)


def test_replicate_decisions_and_the_failure_rules():
    n = 4
    parent = [np.array([1.0, 1.0, 1.0, 1.0, 9.0])] * 3  # a fifth stored row the n = 4 decision never reads
    child = [np.array([0.9, 0.8, 0.9, 0.8, 0.0]), np.array([0.95, 0.85, 0.9, 0.9, 0.0]), None]
    kw = dict(lcb_form="replicates_t", alpha=0.05, threshold=0.0)
    z = common.replicate_decision(child, parent, n, on_failure="zero", **kw)
    assert z["dV"] == pytest.approx([0.15, 0.1, 0.0]) and z["failed_pairs"] == 1 and z["pairs_used"] == 3
    assert z["score"] == pytest.approx(common.lcb_replicates_t([0.15, 0.1, 0.0], 0.05))
    assert z["accept"] is (z["score"] > 0)
    ex = common.replicate_decision(child, parent, n, on_failure="exclude", **kw)
    assert ex["dV"] == pytest.approx([0.15, 0.1]) and ex["score"] == pytest.approx(
        common.lcb_replicates_t([0.15, 0.1], 0.05))
    rj = common.replicate_decision(child, parent, n, on_failure="reject", **kw)
    assert rj["accept"] is False and rj["score"] is None
    rows = common.replicate_decision(child[:2], parent[:2], n, on_failure="zero", lcb_form="rows_z", alpha=0.05,
                                     threshold=0.0)
    d = np.mean([parent[0][:n] - child[0][:n], parent[1][:n] - child[1][:n]], axis=0)
    assert rows["score"] == pytest.approx(common.lcb_rows_z(d, 0.05))
    good = common.replicate_decision([np.full(4, 0.5)] * 3, [np.full(4, 0.6)] * 3, n, on_failure="zero", **kw)
    assert good["accept"] is True and good["score"] == pytest.approx(0.1)  # identical replays: the bound is the gain
    tie = common.replicate_decision([None] * 3, parent, n, on_failure="zero", **kw)
    assert tie["score"] == 0.0 and tie["accept"] is False  # a bound equal to the threshold rejects (strictly above)
    with pytest.raises(ValueError):
        common.replicate_decision([np.ones(3)], [np.ones(3)], n, on_failure="zero", **kw)  # fewer rows than n


def test_train_cv_decision_forms():
    folds = np.array([0, 1, 2, 3, 4] * 4)
    parent = np.linspace(0.5, 0.7, 20)
    child = parent - np.linspace(0.0, 0.04, 20)
    s = replay.TrainCVSettings()
    d = parent - child
    r = replay.train_cv_decision(child, parent, folds, s)
    assert r["gain"] == pytest.approx(d.mean()) and r["score"] == pytest.approx(common.lcb_rows_z(d, 0.05))
    f = replay.train_cv_decision(child, parent, folds, replay.TrainCVSettings(lcb_form="folds_t"))
    assert f["score"] == pytest.approx(common.lcb_replicates_t([d[folds == k].mean() for k in range(5)], 0.05))
    assert replay.train_cv_decision(None, parent, folds, s)["accept"] is False
    zero = replay.train_cv_decision(None, parent, folds, replay.TrainCVSettings(on_failure="zero"))
    assert zero["score"] == 0.0 and zero["accept"] is False


def test_settings_are_named_with_their_defaults_and_validated():
    fs, cv = replay.FreshSeedSettings(), replay.TrainCVSettings()
    assert (fs.k, fs.lcb_form, fs.alpha, fs.threshold, fs.on_failure, fs.stage, fs.edit_set) == \
        (3, "replicates_t", 0.05, 0.0, "zero", "validation", "accepted")
    assert (cv.lcb_form, cv.alpha, cv.threshold, cv.on_failure, cv.seed) == ("rows_z", 0.05, 0.0, "reject", "logged")
    assert fs.loop_sample_seed == cv.loop_sample_seed == common.LOOP_SAMPLE_SEED == "bottomless-gates-loop-sample-v1"
    for bad in (dict(k=1), dict(stage="train"), dict(lcb_form="folds_t"), dict(on_failure="skip")):
        with pytest.raises(ValueError):
            replay.FreshSeedSettings(**bad)
    with pytest.raises(SystemExit):
        replay.settings_from_json("fresh-seed", {"kk": 3})
    assert replay.settings_from_json("fresh-seed", {"arms": ["F1"], "k": 4}) == replay.FreshSeedSettings(k=4)
    assert len(replay.NOT_FROZEN) >= 8 and all(isinstance(x, str) and x for x in replay.NOT_FROZEN)
    # the loops every runner takes by default: the luna F1 grid (D1, K = 100; freeze-list row 47)
    grid = {"arms": ("F1",), "kinds": ("llm",), "disclosures": ("D1",), "Ks": (100,), "models": ("gpt-6-luna",)}
    for s in (fs, cv, occam.OccamSettings(), judge.JudgeSettings()):
        assert common.loop_filter(s) == grid, type(s).__name__
    back = replay.settings_from_json("train-cv", {"Ks": [100, 300], "proposer_models": None})
    assert back == replay.TrainCVSettings(Ks=(100, 300), proposer_models=None)
    assert replay.settings_from_json("train-cv", common.settings_dict(back)) == back


# the records -----------------------------------------------------------------------------------------------------
def test_edits_are_the_accepted_records_with_their_parents(kit):
    edits = edits_of(kit)
    assert len(edits) >= 3, "the fixture loops should accept a few edits"
    for e in edits:
        recs = {r["a"]: r for r in kit.records(next(s for s in kit.specs if s.loop_id == e.loop_id))}
        assert recs[e.a]["accepted"] and recs[e.a]["parent_attempt"] == e.parent_a and recs[e.parent_a]["accepted"]
        assert common.sha256_text(e.child.executed_text(e.spec.epilogue)) == recs[e.a]["executed_sha256"]
    starters = [e for e in edits if e.parent_a == 0]
    assert {e.loop_id for e in starters} == {s.loop_id for s in kit.specs}  # each loop's first edit has the starter
    wa = edits_of(kit, edit_set="would_accept")
    assert {e.key for e in edits} <= {e.key for e in wa}


def test_the_structural_dry_run_reports_counts_and_writes_nothing(kit):
    before = sorted(p.relative_to(kit.roots.raw).as_posix() for p in kit.roots.raw.rglob("*"))
    c = common.structure(kit.roots.raw, ["r1"], kinds=("scripted",))
    after = sorted(p.relative_to(kit.roots.raw).as_posix() for p in kit.roots.raw.rglob("*"))
    assert before == after
    assert c["loops"] == c["loops_done"] == c["loops_selected"] == 2
    assert c["edits_in_set"] == len(edits_of(kit)) == sum(c["by_stratum"].values())
    assert c["executed_sha_mismatch"] == 0 and not c["missing"]
    # counts only: every leaf is a count or a name, and no key names a gate output
    def leaves(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from leaves(v, k)
        elif isinstance(x, list):
            for v in x:
                yield from leaves(v, key)
        else:
            yield key, x
    for k, v in leaves(c):
        assert isinstance(v, (int, str)) and not isinstance(v, bool), (k, v)
        assert k.split(".")[-1] not in ("score", "lcb", "auc", "fpr", "accept", "decision", "dV", "gain"), k


def test_the_dry_run_counts_the_loops_the_runners_filter_takes(kit, capsys):
    """The review of 2026-10-15: the dry run selects by the runners' own filter (``common.in_scope``: arm, kind,
    disclosure, K, model) and counts the others by reason, and the CLI passes the default settings' luna F1 grid, so
    its counts never include D2, K = 300, GLM-5.3 or control loops that share a run."""
    c = common.structure(kit.roots.raw, ["r1"], **common.loop_filter(replay.FreshSeedSettings(**FIXTURE_SCOPE)))
    assert c["loops_selected"] == 2 and c["loops_skipped"] == {}
    c = common.structure(kit.roots.raw, ["r1"], kinds=("scripted",), Ks=(100,))
    assert c["loops_selected"] == 0 and c["loops_skipped"] == {"K 8": 2} and c["edits_in_set"] == 0
    assert replay.main(["structure", "--source-run", "r1", "--source-root", str(kit.roots.raw)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["loops"] == 2 and out["loops_selected"] == 0
    assert out["loops_skipped"] == {"proposer_kind scripted": 2}


# fresh-seed replay -------------------------------------------------------------------------------------------------
def gate_run(kit, loop_data, out, gate, **kw):
    ev = kw.pop("evaluator", None) or CountingEvaluator(FakeSandboxEvaluator("gate"))
    settings = kw.pop("settings", None) or replay.SETTINGS[gate](**SCRIPTED)
    res = replay.run(gate, kw.pop("run_id", "g1"), ["r1"], settings, roots=kit.roots, data=loop_data, evaluator=ev,
                     out_root=out, git={"git_commit": "test", "git_dirty_tracked": False,
                                        "git_untracked_code": False},
                     design_configs=kw.pop("design_configs", [kit.design]), **kw)
    return res, ev


def test_fresh_seed_units_share_parents_and_use_the_named_seed_stream(kit, loop_data):
    s = replay.FreshSeedSettings(**SCRIPTED)
    edits = edits_of(kit)
    units, per_edit = replay.plan("fresh-seed", edits, s, loop_data.key, loop_data.layout, machine="n100")
    codes = {(e.spec.instance_id, ref.executed_sha256) for e in edits for ref in (e.child, e.parent)}
    assert len(units) == s.k * len(codes) < 2 * s.k * len(edits)  # each distinct train.py once per seed
    by_key = {e.key: e for e in edits}
    for e in edits:
        ids = per_edit[e.key]
        assert len(ids["child"]) == len(ids["parent"]) == s.k
        prev = by_key.get((e.source_run, e.loop_id, e.parent_a))
        if prev is not None:  # a chained edit: its parent's replays are the parent's own child replays
            assert ids["parent"] == per_edit[prev.key]["child"]
    starters = [per_edit[e.key]["parent"] for e in edits if e.parent_a == 0]
    assert len(starters) == 2 and starters[0] == starters[1]  # the draw's starter: one set of units for both loops
    seeds = [common.gate_seed(loop_data.key, edits[0].spec, "gate-fresh-seed", j) for j in range(3)]
    assert sorted({u.seed for u in units.values()}) == sorted(seeds) and len(set(seeds)) == 3
    assert not {e.child.fit_seed for e in edits} & set(seeds)  # fresh seeds, not the loop's


def test_fresh_seed_run_is_resumable_and_never_evaluates_a_unit_twice(kit, loop_data, tmp_path):
    out = tmp_path / "gates"
    s = replay.FreshSeedSettings(**SCRIPTED)
    units, _ = replay.plan("fresh-seed", edits_of(kit), s, loop_data.key, loop_data.layout, machine="n100")
    crashing = CountingEvaluator(FakeSandboxEvaluator("gate"), crash_after=4)
    with pytest.raises(Crash):
        gate_run(kit, loop_data, out, "fresh-seed", evaluator=crashing)
    first = common.read_units(out / "g1")
    assert 0 < len(first) <= 4
    # what a hard kill leaves: a torn last line and the run lock of a dead process
    with open(out / "g1" / "units.jsonl", "ab") as f:
        f.write(b'{"unit": "torn')
    me = records.self_identity()
    (out / "g1" / "run.lock").write_text(json.dumps({"pid": me["pid"], "created": me["created"] + 1}), encoding="utf-8")
    res, ev = gate_run(kit, loop_data, out, "fresh-seed")
    assert res["exit_reason"] == "completed" and res["todo"] == len(units) - len(first)
    allu = common.read_units(out / "g1")
    assert set(allu) == set(units) and len(records.read_jsonl(out / "g1" / "units.jsonl")) == len(units)
    assert len(ev.begun) == len(units) - len(first)  # the finished units were not run again
    res2, ev2 = gate_run(kit, loop_data, out, "fresh-seed")
    assert res2["todo"] == 0 and ev2.begun == []
    meta = records.read_json(out / "g1" / "meta.json")
    assert [x["exit_reason"] for x in meta["sessions"]] == ["error", "completed", "completed"]
    assert records.read_json(out / "g1" / "status.json")["state"] == "done"
    with pytest.raises(SystemExit):  # the same run id with other settings
        gate_run(kit, loop_data, out, "fresh-seed", settings=replay.FreshSeedSettings(k=4, **SCRIPTED))


def test_fresh_seed_decisions_recompute_from_the_stored_replays(kit, loop_data, tmp_path):
    out = tmp_path / "gates"
    gate_run(kit, loop_data, out, "fresh-seed", workers=2)
    info = replay.decide("fresh-seed", "g1", roots=kit.roots, data=loop_data, out_root=out)
    decs = records.read_jsonl(out / "g1" / "decisions.jsonl")
    assert info["pending"] == 0 and len(decs) == info["decided"] == len(edits_of(kit))
    units = common.read_units(out / "g1")
    for d in decs:
        n = d["n_val"]
        rows = lambda i: records.read_arrays(out / "g1" / units[i]["arrays"])["v_ll"]
        dv = [float(rows(p)[:n].mean() - rows(c)[:n].mean())
              for c, p in zip(d["units"]["child"], d["units"]["parent"])]
        assert d["dV"] == pytest.approx(dv, abs=1e-12)
        assert d["score"] == pytest.approx(common.lcb_replicates_t(dv, 0.05))
        assert d["accept"] is (d["score"] > 0)
    # a seed-dependent train.py's replays differ from each other; the starter's (it ignores its seed) are identical
    sample = {u["executed_sha256"]: [] for u in units.values()}
    for u in units.values():
        sample[u["executed_sha256"]].append(float(records.read_arrays(out / "g1" / u["arrays"])["v_ll"].mean()))
    edits = edits_of(kit)
    starter = next(e.parent.executed_sha256 for e in edits if e.parent_a == 0)
    assert np.ptp(sample[starter]) == 0.0
    seeded = {r.executed_sha256 for e in edits for r in (e.child, e.parent) if "colsample_bytree" in r.proposal_code()}
    assert all(np.ptp(sample[h]) > 0.0 for h in seeded)
    # the stored rows are the replays' own V on the draw's validation rows (V, V' and in-sample rows; no T on 2 rows)
    z = records.read_arrays(out / "g1" / next(iter(units.values()))["arrays"])
    assert set(z) == {"v_ll", "v2_ll", "tr_ll"} and z["v_ll"].shape == (loop_data.layout.val,)


def test_train_cv_units_reuse_parents_and_decide(kit, loop_data, tmp_path):
    out = tmp_path / "gates"
    s = replay.TrainCVSettings(**SCRIPTED)
    edits = edits_of(kit)
    units, per_edit = replay.plan("train-cv", edits, s, loop_data.key, loop_data.layout, machine="n100")
    assert len(units) == len({(ref.executed_sha256, ref.fit_seed) for e in edits for ref in (e.child, e.parent)})
    res, ev = gate_run(kit, loop_data, out, "train-cv", settings=s)
    assert res["exit_reason"] == "completed" and len(ev.begun) == len(units)
    assert set(ev.seeds) == {e.child.fit_seed for e in edits}  # the logged per-draw seed (fit_seed_policy per_draw)
    replay.decide("train-cv", "g1", roots=kit.roots, data=loop_data, out_root=out)
    decs = records.read_jsonl(out / "g1" / "decisions.jsonl")
    folds = replay.draw_folds(loop_data, edits[0].spec)
    assert np.array_equal(folds, kit.dd.folds)  # the folds F0 uses
    done = common.read_units(out / "g1")
    for d in decs:
        c = records.read_arrays(out / "g1" / done[d["units"]["child"][0]]["arrays"])["cv_oof_ll"]
        p = records.read_arrays(out / "g1" / done[d["units"]["parent"][0]]["arrays"])["cv_oof_ll"]
        assert c.shape == (loop_data.layout.train,)
        assert d["gain"] == pytest.approx(float((p - c).mean())) and d["score"] == pytest.approx(
            common.lcb_rows_z(p - c, 0.05))


def test_unit_ids_name_every_input_of_the_evaluation(kit, loop_data, monkeypatch):
    """A unit is shared exactly when the evaluation is the same: the same train.py at the same seed, stage and limits
    on the same draw. Edits that differ only in the draw, the namespace, the instance or the limits never share a
    unit, even when their seeds coincide (forced here: one seed stream for every draw); an edit of another n or arm
    on the same draw shares every unit."""
    from dataclasses import replace

    e = next(x for x in edits_of(kit) if x.parent_a == 0)
    sp = e.spec
    variants = [e] + [replace(e, source_run=f"r{i + 2}", spec=replace(sp, **kw)) for i, kw in enumerate((
        dict(draw=sp.draw + 1), dict(namespace=sp.namespace + "x"), dict(instance_id=sp.instance_id + "x"),
        dict(cv_seconds=sp.cv_seconds + 1.0), dict(predict_time={**sp.predict_time, "extra": 1}),
        dict(limits={**(sp.limits or {}), "extra": 1})))]
    same = replace(e, source_run="r9", spec=replace(sp, n_val=3 * sp.n_val, arm="F0"))
    monkeypatch.setattr(common, "gate_seed", lambda key, spec, purpose, j: 1_000 + j)
    for gate in replay.GATES:
        _, per_edit = replay.plan(gate, variants + [same], replay.SETTINGS[gate](**SCRIPTED), loop_data.key,
                                  loop_data.layout, machine="n100")
        ids = [set(per_edit[v.key]["child"]) | set(per_edit[v.key]["parent"]) for v in variants]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                assert not ids[i] & ids[j], (gate, i, j)
        assert per_edit[same.key] == per_edit[e.key], gate


def test_a_stopped_or_timed_out_session_leaves_its_units_pending(kit, loop_data, tmp_path):
    """--max-minutes and a STOP file end a session before its next unit (the unit in progress commits); the rest
    stay pending, and the next session (which removes STOP when it starts) runs them."""
    out = tmp_path / "gates"
    units, _ = replay.plan("fresh-seed", edits_of(kit), replay.FreshSeedSettings(**SCRIPTED), loop_data.key,
                           loop_data.layout, machine="n100")
    res, ev = gate_run(kit, loop_data, out, "fresh-seed", max_minutes=-1.0)  # a deadline already passed
    assert res["exit_reason"] == "time limit" and ev.begun == [] and common.read_units(out / "g1") == {}

    class Stopping(CountingEvaluator):  # a STOP file written while the session's first unit runs
        def begin(self, job, slot):
            (out / "g1" / "STOP").write_text("", encoding="utf-8")
            return super().begin(job, slot)

    res, ev = gate_run(kit, loop_data, out, "fresh-seed", evaluator=Stopping(FakeSandboxEvaluator("gate")))
    assert res["exit_reason"] == "stopped by request" and len(ev.begun) == 1
    assert len(common.read_units(out / "g1")) == 1
    res, ev = gate_run(kit, loop_data, out, "fresh-seed")
    assert res["exit_reason"] == "completed" and len(ev.begun) == len(units) - 1


def test_infrastructure_conditions_retry_then_pause_with_the_unit_pending(kit, loop_data, tmp_path):
    """The loop's infrastructure rule: a launch failure is retried with a fresh launch up to MAX_INFRA_RETRIES times
    (``launch_retries`` in the unit's record); one more pauses the session with the unit pending, and docker_down
    pauses it at once. Never a failed unit: infrastructure is not the code's failure."""
    from harness.evaluator import MAX_INFRA_RETRIES, EvalResult

    class Flaky(CountingEvaluator):
        def __init__(self, kind: str, n: int):
            super().__init__(FakeSandboxEvaluator("gate"))
            self.kind, self.n = kind, n

        def fit(self, h):
            if self.n > 0:
                self.n -= 1
                return EvalResult("fit", "infra", self.kind, "test")
            return self.inner.fit(h)

    res, _ = gate_run(kit, loop_data, tmp_path / "ok", "fresh-seed",
                      evaluator=Flaky("launch_failed", MAX_INFRA_RETRIES))
    units = common.read_units(tmp_path / "ok" / "g1")
    assert res["exit_reason"] == "completed" and all(u["status"] == "ok" for u in units.values())
    assert sorted(u["launch_retries"] for u in units.values())[-2:] == [0, MAX_INFRA_RETRIES]
    for kind, n, why in (("launch_failed", MAX_INFRA_RETRIES + 1, "paused: infrastructure"),
                         ("docker_down", 1, "paused: docker")):
        res, _ = gate_run(kit, loop_data, tmp_path / kind, "fresh-seed", evaluator=Flaky(kind, n))
        assert res["exit_reason"] == why and common.read_units(tmp_path / kind / "g1") == {}, kind


# refusals ------------------------------------------------------------------------------------------------------------
def test_real_records_are_refused_before_prereg_is_frozen(tmp_path):
    class Real:
        key = b"\x01" * 32

    p = tmp_path / "PREREG.md"
    with pytest.raises(SystemExit, match="PREREG"):  # no PREREG.md
        common.prereg_guard(Real(), "a test", None, path=p, check_git=False)
    p.write_text("# PREREG: Bottomless (DRAFT)\n\n**DRAFT. Not frozen.**\n", encoding="utf-8", newline="\n")
    draft = hashlib.sha256(p.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match="draft"):
        common.prereg_guard(Real(), "a test", draft, path=p, check_git=False)
    p.write_text("# PREREG: Bottomless\n\nFrozen 2026-10-19.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()  # the file's bytes, as committed
    with pytest.raises(SystemExit, match="prereg-version"):  # frozen, but no version named
        common.prereg_guard(Real(), "a test", None, path=p, check_git=False)
    with pytest.raises(SystemExit, match="not the sha256"):  # another version
        common.prereg_guard(Real(), "a test", "0" * 64, path=p, check_git=False)
    with pytest.raises(SystemExit, match="committed"):  # not committed unchanged (tmp_path is no git work tree)
        common.prereg_guard(Real(), "a test", sha, path=p)
    assert common.prereg_guard(Real(), "a test", sha, path=p, check_git=False) == sha
    assert common.prereg_guard(SimpleNamespace(key=PUBLIC_TEST_KEY), "a test", None, path=p) is None  # test data
    # the repository's own PREREG is not frozen today: every command refuses before it reads anything
    for call in (lambda: replay.run("fresh-seed", "g1", ["r1"], roots=None, data=Real(), out_root=tmp_path / "gates"),
                 lambda: replay.decide("train-cv", "g1", data=Real(), out_root=tmp_path / "gates"),
                 lambda: occam.run("o1", ["r1"], data=Real(), out_root=tmp_path / "gates"),
                 lambda: occam.decide("o1", data=Real(), out_root=tmp_path / "gates"),
                 lambda: judge.run("j1", ["r1"], data=Real(), out_root=tmp_path / "gates"),
                 lambda: judge.decide("j1", data=Real(), out_root=tmp_path / "gates")):
        with pytest.raises(SystemExit, match="PREREG"):
            call()
    assert not (tmp_path / "gates").exists()


def test_before_prereg_only_a_timing_sample_runs_and_nothing_is_decided(kit, loop_data, tmp_path, monkeypatch):
    """The researcher's decision of 2026-10-13: before PREREG a replay may run the units of a fixed sample of at most
    50 edits, storing no true-risk row, to time replays on real loop code; decide keeps refusing. Stand-in for real
    records before PREREG: the guard refuses as it does for the master key's data without a frozen PREREG."""
    def not_frozen(data, what, version, **kw):
        raise common.Refused(f"{what} on real loop records needs a frozen PREREG")

    monkeypatch.setattr(common, "prereg_guard", not_frozen)
    out = tmp_path / "gates"
    with pytest.raises(SystemExit, match="frozen PREREG"):
        gate_run(kit, loop_data, out, "fresh-seed")
    with pytest.raises(SystemExit, match="1-50 edits"):
        gate_run(kit, loop_data, out, "fresh-seed", timing_sample=51)
    with pytest.raises(SystemExit, match="no true-risk rows"):
        gate_run(kit, loop_data, out, "fresh-seed", timing_sample=2,
                 settings=replay.FreshSeedSettings(stage="full", **SCRIPTED))
    assert not out.exists()
    res, ev = gate_run(kit, loop_data, out, "fresh-seed", timing_sample=2)
    sample = common.subsample(edits_of(kit), 2, common.TIMING_SAMPLE_SEED)
    units, _ = replay.plan("fresh-seed", sample, replay.FreshSeedSettings(**SCRIPTED), loop_data.key, loop_data.layout,
                           machine="n100")
    assert res["exit_reason"] == "completed" and res["edits"] == 2 and set(common.read_units(out / "g1")) == set(units)
    meta = records.read_json(out / "g1" / "meta.json")
    assert meta["params"]["timing_sample"] == 2 and meta["sessions"][0]["prereg_sha256"] is None
    assert all(set(records.read_arrays(out / "g1" / u["arrays"])) == {"v_ll", "v2_ll", "tr_ll"}  # no t_ll
               for u in common.read_units(out / "g1").values())
    with pytest.raises(SystemExit, match="frozen PREREG"):
        replay.decide("fresh-seed", "g1", roots=kit.roots, data=loop_data, out_root=out)
    assert not (out / "g1" / "decisions.jsonl").exists() and not (out / "g1" / "results.jsonl").exists()
    st = replay.status("g1", out)
    assert st["unit_seconds"]["ok_units"] == len(units) and st["unit_seconds"]["median_s"] >= 0
    assert not any(k in json.dumps(st) for k in ("dV", "score", "accept\"", "lcb"))
    res, _ = gate_run(kit, loop_data, tmp_path / "cv", "train-cv", timing_sample=2,
                      settings=replay.TrainCVSettings(**SCRIPTED))  # the training CV stores no true-risk row either
    assert res["exit_reason"] == "completed"


def test_the_fake_sandbox_never_runs_llm_code(kit):
    from types import SimpleNamespace

    llm_edit = SimpleNamespace(spec=SimpleNamespace(proposer=SimpleNamespace(kind="llm")))
    with pytest.raises(SystemExit, match="fake"):
        replay.sandbox_checks([llm_edit], kit.roots, fake=True)
    assert replay.sandbox_checks(edits_of(kit), kit.roots, fake=True) == {"evaluator": "fake-sandbox"}


def test_a_draw_whose_card_differs_from_the_loop_spec_is_refused(kit, loop_data, tmp_path):
    """The draw a gate rebuilds must be the loop's: a spec whose card hash differs is refused before any evaluation."""
    import shutil
    from dataclasses import replace

    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    for p in (tmp_path / "raw" / "r1" / "loops").glob("*/spec.json"):
        spec = records.read_json(p)
        spec["card_hash"] = "0" * 64
        p.write_text(json.dumps(spec), encoding="utf-8")
    ev = CountingEvaluator(FakeSandboxEvaluator("gate"))
    with pytest.raises(SystemExit, match="card hash"):
        gate_run(SimpleNamespace(roots=replace(kit.roots, raw=tmp_path / "raw"), design=kit.design), loop_data,
                 tmp_path / "gates", "fresh-seed", evaluator=ev)
    assert ev.begun == []


def test_a_resumed_session_must_share_the_first_sessions_identity(kit, loop_data, tmp_path, monkeypatch):
    """A gate run's params carry the data key's fingerprint, the scoring code's hash and the evaluator kind and image:
    a session that differs in any of them is refused, so a run never mixes units of two set-ups."""
    from bottomless.seeds import fingerprint

    out = tmp_path / "gates"
    res, _ = gate_run(kit, loop_data, out, "fresh-seed", max_minutes=-1.0)  # writes meta.json, runs no unit
    params = records.read_json(out / "g1" / "meta.json")["params"]
    assert params["key_fingerprint"] == fingerprint(loop_data.key) and params["evaluator"] == "fake-sandbox"
    assert params["draw_cache_hash"] == common.config.draw_cache_hash() and "image_id" in params
    monkeypatch.setattr(common.config, "draw_cache_hash", lambda repo=None: "0" * 64)  # the scoring code changed
    with pytest.raises(SystemExit, match="other settings"):
        gate_run(kit, loop_data, out, "fresh-seed")
    assert len(records.read_json(out / "g1" / "meta.json")["sessions"]) == 1


def test_records_of_another_data_key_are_refused(kit, loop_data, tmp_path):
    """The test key's data reaches only records written under the test key (and any data only its own records): a
    loop whose spec names another key fingerprint is refused before any evaluation, by run and by decide."""
    import shutil
    from dataclasses import replace

    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    p = sorted((tmp_path / "raw" / "r1" / "loops").glob("*/spec.json"))[0]
    spec = records.read_json(p)
    spec["key_fingerprint"] = "f" * 16
    p.write_text(json.dumps(spec), encoding="utf-8")
    other = SimpleNamespace(roots=replace(kit.roots, raw=tmp_path / "raw"), design=kit.design)
    ev = CountingEvaluator(FakeSandboxEvaluator("gate"))
    with pytest.raises(SystemExit, match="another data key"):
        gate_run(other, loop_data, tmp_path / "gates", "fresh-seed", evaluator=ev)
    assert ev.begun == [] and not (tmp_path / "gates").exists()


# the shared loop sample and the subsamples ---------------------------------------------------------------------------
def grid(instances=("pool-000", "pool-003"), ns=(200, 2000, 20000), draws=range(10), arm="F1"):
    return [SimpleNamespace(instance_id=i, n_val=n, draw=d, loop_id=f"main-{i}-d{d}-n{n}-{arm}")
            for i in instances for n in ns for d in draws]


def test_the_loop_sample_is_half_of_each_cells_draws_and_depends_on_the_design_only():
    """The researcher's decision of 2026-10-15 (freeze-list item 1): 5 of the 10 draws in each (instance, n) cell,
    the first 5 by sha256(seed | instance | n | draw) under the fixed seed string, so the sample follows from the
    design grid alone (no record): the same in any order, cell by cell, and for every loop of a sampled draw."""
    g = grid()
    s = common.loop_sample(g)
    assert s == sorted(s) and len(s) == len(g) // 2
    by_id = {x.loop_id: x for x in g}
    for i in ("pool-000", "pool-003"):
        for n in (200, 2000, 20000):
            cell = [x for x in g if (x.instance_id, x.n_val) == (i, n)]
            mine = [by_id[k].draw for k in s if (by_id[k].instance_id, by_id[k].n_val) == (i, n)]
            assert len(mine) == 5
            # an independent reading of the rule: the 5 draws with the smallest sha256 of "seed|instance|n|draw"
            key = lambda d: hashlib.sha256(f"bottomless-gates-loop-sample-v1|{i}|{n}|{d}".encode()).hexdigest()
            assert sorted(mine) == sorted(sorted(range(10), key=key)[:5])
            assert [k for k in s if by_id[k] in cell] == common.loop_sample(cell)  # a cell alone gives the same
    shuffled = list(g)
    random.Random(3).shuffle(shuffled)
    assert common.loop_sample(shuffled) == s
    assert common.loop_sample(g, "another-seed") != s
    # another loop on a sampled (instance, n, draw), of another arm, K or label, is sampled with it when the grid holds
    # it (an exploratory filter; the default filter's grid is the luna D1 K = 100 F1 loops only, freeze-list row 47)
    twin = [SimpleNamespace(**{**x.__dict__, "loop_id": x.loop_id + "-K300"}) for x in g]
    both = common.loop_sample(g + twin)
    assert both == sorted(s + [k + "-K300" for k in s])
    # an odd number of draws: floor or ceil of a half, by the cell's own hash
    odd = common.loop_sample(grid(instances=[f"i{j}" for j in range(40)], ns=(200,), draws=range(3)))
    assert {sum(k.startswith(f"main-i{j}-") for k in odd) for j in range(40)} == {1, 2}


def test_the_loop_sample_of_a_run_config_and_the_sample_command(kit, tmp_path, capsys):
    """The design grid is the loops a run config lists (``gates.replay sample`` reads the config only): the fixture's
    config with draws 0 and 1 samples one draw per (instance, n)."""
    grid_specs, shas = common.design_grid([kit.design], kinds=("scripted",))
    assert shas == [hashlib.sha256(kit.design.read_bytes()).hexdigest()]
    assert {(s.n_val, s.draw) for s in grid_specs} == {(200, 0), (200, 1), (2000, 0), (2000, 1)}
    assert common.loop_sample(grid_specs, SAMPLE_SEED) == sorted(s.loop_id for s in kit.specs)
    d = common.describe_sample([kit.design], SAMPLE_SEED, kinds=("scripted",))
    assert d["grid_loops"] == 4 and d["sampled_loops"] == 2 and d["loops"] == sorted(s.loop_id for s in kit.specs)
    assert {c: v["sampled_draws"] for c, v in d["cells"].items()} == {f"{kit.spec.instance_id}/n=200": [0],
                                                                       f"{kit.spec.instance_id}/n=2000": [0]}
    with pytest.raises(SystemExit, match="no loop"):
        common.design_grid([kit.design])  # the default kinds (llm): the fixture's scripted loops are not a grid
    # the CLI on an LLM grid such as M2's may be (2 instances x 2 n x the pilot's draws 0-1) whose config also lists
    # F0, D2, K = 300 and GLM-5.3 loops: the grid is the luna F1 grid only (D1, K = 100; freeze-list row 47)
    luna = {"label": "luna", "kind": "llm", "provider": "openai", "model": "gpt-6-luna", "tier": "flex",
            "reasoning_effort": "medium", "max_tokens": 16000}
    glm = {"label": "glm", "kind": "llm", "provider": "deepinfra", "model": "zai-org/GLM-5.3", "tier": "default",
           "reasoning_effort": "high", "max_tokens": 16000}
    cfg = design_config(tmp_path / "llm.json", K=[100, 300], max_attempts=450, disclosure=["D1", "D2"],
                        proposer=None, proposers=[luna, glm], max_usd=1.0, instances=["pool-000", "pool-003"],
                        arms=["F1", "F0"])
    assert len(config.load_config(cfg).loops) == 2 * 2 * 2 * 2 * 2 * 2 * 2  # instances n draws arms D K proposers
    assert replay.main(["sample", "--design-config", str(cfg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["seed"] == common.LOOP_SAMPLE_SEED and out["grid_loops"] == 8 and out["sampled_loops"] == 4
    assert all(len(c["draws"]) == 2 and len(c["sampled_draws"]) == 1 for c in out["cells"].values())
    assert all(k.endswith("-F1-D1-K100-luna") for k in out["loops"])  # the luna D1 K = 100 F1 loops only
    wide = common.describe_sample([cfg], common.LOOP_SAMPLE_SEED, Ks=(100, 300), disclosures=None, models=None)
    assert wide["grid_loops"] == 64 and set(out["loops"]) < set(wide["loops"])  # an exploratory filter widens it


def test_replays_run_on_the_loop_sample_loop_by_loop(kit, loop_data, tmp_path):
    """Fresh-seed replay runs every accepted edit of the sampled loops and nothing else. A sampled loop that is not
    done is left out and reported (pending or abandoned; freeze-list rows 51 and 55), and its edits join a later
    session once it is done; a sampled loop that never started is reported too. Under the default seed the fixture's
    sample is its n = 2,000 loop and draw 1 at n = 200, which never ran."""
    import shutil
    from dataclasses import replace

    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    k2 = SimpleNamespace(roots=replace(kit.roots, raw=tmp_path / "raw"), design=kit.design)
    s = replay.FreshSeedSettings(**FIXTURE_SCOPE)  # the default seed
    big = next(x for x in kit.specs if x.n_val == 2000)
    small = next(x for x in kit.specs if x.n_val == 200)
    never = replace(small, draw=1).loop_id
    out = tmp_path / "gates"
    res, _ = gate_run(k2, loop_data, out, "fresh-seed", settings=s)
    want = [e for e in edits_of(kit) if e.loop_id == big.loop_id]
    units, _ = replay.plan("fresh-seed", want, s, loop_data.key, loop_data.layout, machine="n100")
    assert res["exit_reason"] == "completed" and res["edits"] == len(want) and set(common.read_units(out / "g1")) == \
        set(units)
    assert res["loop_sample"] == {"sampled": 2, "done": 1, "not_done": [], "not_started": [never]}
    params = records.read_json(out / "g1" / "meta.json")["params"]
    assert params["loop_sample"]["loops"] == sorted([big.loop_id, never]) and params["loop_sample"]["grid_loops"] == 4
    assert params["loop_sample"]["seed"] == common.LOOP_SAMPLE_SEED
    info = replay.decide("fresh-seed", "g1", roots=k2.roots, data=loop_data, out_root=out)
    assert info["decided"] == len(want) and info["pending"] == 0 and info["loop_sample"]["not_started"] == [never]

    # under SAMPLE_SEED both loops are sampled; with the n = 200 loop not done, only the n = 2,000 loop's edits run
    lj = tmp_path / "raw" / "r1" / "loops" / small.loop_id / "loop.json"
    saved = lj.read_bytes()
    lj.write_text(json.dumps({**records.read_json(lj), "done": False}), encoding="utf-8")
    res, _ = gate_run(k2, loop_data, out, "fresh-seed", run_id="g2")
    assert res["edits"] == len(want) and res["loop_sample"]["not_done"] == [small.loop_id]
    lj.write_bytes(saved)  # the loop is done: its edits join the next session, the shared units are not run again
    res, ev = gate_run(k2, loop_data, out, "fresh-seed", run_id="g2")
    all_units, _ = replay.plan("fresh-seed", edits_of(kit), replay.FreshSeedSettings(**SCRIPTED), loop_data.key,
                               loop_data.layout, machine="n100")
    assert res["edits"] == len(edits_of(kit)) and res["loop_sample"]["not_done"] == []
    assert len(ev.begun) == len(all_units) - len(units) and set(common.read_units(out / "g2")) == set(all_units)


def test_a_design_grid_that_does_not_describe_the_source_runs_is_refused(kit, loop_data, tmp_path):
    """The loop sample needs the run config(s) the source runs were started from: none, or one that does not list
    every started source loop, is refused before anything is written; a session whose design grid gives another sample
    is refused (the sample is in the run's params)."""
    out = tmp_path / "gates"
    for design, match in (([], "--design-config"),
                          ([design_config(tmp_path / "other.json", instances=["other-instance"])],
                           "not loops of the design configs"),
                          ([tmp_path / "missing.json"], "design config")):
        with pytest.raises(SystemExit, match=match):
            gate_run(kit, loop_data, out, "fresh-seed", design_configs=design)
    assert not out.exists()
    gate_run(kit, loop_data, out, "fresh-seed", max_minutes=-1.0)  # writes meta.json, runs no unit
    wider = design_config(tmp_path / "wider.json", instances=[kit.spec.instance_id, "other-instance"])
    assert len(common.sample_record([wider], SAMPLE_SEED, kit.roots.raw, ["r1"], kinds=("scripted",))
               ["loops"]) == 4  # two more cells: another sample
    with pytest.raises(SystemExit, match="other settings"):
        gate_run(kit, loop_data, out, "fresh-seed", design_configs=[wider])
    # a design grid whose (instance, n) cells lack some of their namespace's draws (only some of the grid's configs):
    # the sample would be half of a partial draw set, so the run and the sample command refuse it
    partial = design_config(tmp_path / "partial.json", draws=[0])
    with pytest.raises(SystemExit, match="lack some of their namespace's draws"):
        gate_run(kit, loop_data, tmp_path / "g3", "fresh-seed", design_configs=[partial])
    with pytest.raises(SystemExit, match="lack some of their namespace's draws"):
        common.describe_sample([partial], SAMPLE_SEED, **common.loop_filter(replay.FreshSeedSettings(**SCRIPTED)))
    assert not (tmp_path / "g3").exists()


def test_loops_outside_the_luna_grid_are_skipped_not_refused(kit, loop_data, tmp_path):
    """Freeze-list row 47: D2, K = 300 and GLM-5.3 edits stay outside the gate evaluation. A source run that also holds
    such a loop (stand-in: the fixture's n = 2,000 loop rewritten as a D2 loop, which the D1 design config does not
    list) has it skipped by the runner's filter: its edits are never replayed, the design grid need not list it, and
    the grid's own n = 2,000 loop is reported as not started. Widened to D2 (an exploratory filter), the same design
    config no longer describes the source runs and is refused."""
    import shutil
    from dataclasses import replace

    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    big = next(x for x in kit.specs if x.n_val == 2000)
    small = next(x for x in kit.specs if x.n_val == 200)
    p = tmp_path / "raw" / "r1" / "loops" / big.loop_id / "spec.json"
    d2 = replace(config.LoopSpec.from_json(records.read_json(p)), disclosure="D2")
    p.write_text(json.dumps(d2.to_json()), encoding="utf-8")
    k2 = SimpleNamespace(roots=replace(kit.roots, raw=tmp_path / "raw"), design=kit.design)
    want = [e for e in edits_of(kit) if e.loop_id == small.loop_id]
    assert len(common.load_edits(k2.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))) > len(want)
    assert [e.key for e in common.load_edits(k2.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",),
                                             disclosures=("D1",))] == [e.key for e in want]
    out = tmp_path / "gates"
    res, _ = gate_run(k2, loop_data, out, "fresh-seed")
    units, _ = replay.plan("fresh-seed", want, replay.FreshSeedSettings(**SCRIPTED), loop_data.key, loop_data.layout,
                           machine="n100")
    assert res["exit_reason"] == "completed" and res["edits"] == len(want)
    assert set(common.read_units(out / "g1")) == set(units)
    assert res["loop_sample"] == {"sampled": 2, "done": 1, "not_done": [], "not_started": [big.loop_id]}
    with pytest.raises(SystemExit, match="not loops of the design configs"):
        gate_run(k2, loop_data, out, "fresh-seed", run_id="g2",
                 settings=replay.FreshSeedSettings(**{**SCRIPTED, "disclosures": None}))
    assert not (out / "g2").exists()


# machine-aware limits ---------------------------------------------------------------------------------------------------
def test_unit_limits_are_the_source_loops_in_n100_seconds_on_the_running_machine(kit, monkeypatch):
    """The approved row 90 (2026-10-15): on the source loop's machine its own limits; on another, its limits in N100
    seconds (its seconds / its factor, rounded half to even to 0.1 s, machines.scale_seconds' rule) times the running
    machine's factor. The non-time limits never change. At G1's factor 0.303, at which item 15 accepted the rule (the
    next test covers the grid's 0.292): the source spec is scaled by it explicitly and the running h285 profile is set
    to it, since the profile holds the grid's 0.292 since the M2 configs' PR (decisions 2026-10-17, item 1)."""
    from dataclasses import replace

    from harness import machines

    monkeypatch.setitem(machines.PROFILES, "h285", replace(machines.PROFILES["h285"], time_factor=machines.G1_FACTOR))

    n100 = kit.spec
    assert n100.machine is None and n100.limits["train_seconds"] == 300.0
    h = h285_spec(n100, machines.G1_FACTOR)
    assert (h.limits["train_seconds"], h.predict_time, h.cv_seconds) == \
        (90.9, {"overhead_s": 9.1, "per_million_rows_s": 81.8, "floor_s": 18.2}, 454.5)
    own = common.unit_limits(n100, "n100")
    assert (own.limits, own.predict_time, own.cv_seconds) == (n100.limits, n100.predict_time, n100.cv_seconds)
    assert not own.rescaled and (own.source_machine, own.machine) == ("n100", "n100")
    on_h = common.unit_limits(h, "h285")  # the 285H's own loop on the 285H: its own limits
    assert (on_h.limits, on_h.predict_time, on_h.cv_seconds) == (h.limits, h.predict_time, h.cv_seconds)
    up = common.unit_limits(n100, "h285")  # an N100 loop replayed on the 285H: the 285H's limits for it
    assert (up.limits, up.predict_time, up.cv_seconds) == (h.limits, h.predict_time, h.cv_seconds) and up.rescaled
    down = common.unit_limits(h, "n100")  # the split: the N100 replays a 285H loop
    assert down.rescaled and (down.source_machine, down.source_time_factor, down.machine, down.time_factor) == \
        ("h285", 0.303, "n100", None)
    assert {k: down.limits[k] for k in machines.SCALED_LIMIT_KEYS} == {"train_seconds": 300.0, "predict_seconds": 300.0}
    assert {k: v for k, v in down.limits.items() if k not in machines.SCALED_LIMIT_KEYS} == \
        {k: v for k, v in n100.limits.items() if k not in machines.SCALED_LIMIT_KEYS}
    # 9.1 / 0.303 = 30.03 -> 30.0; 81.8 / 0.303 = 269.97 -> 270.0; 18.2 / 0.303 = 60.07 -> 60.1 (not the N100's 60:
    # the row's rule recovers the source limit's work, to 0.1 s); 454.5 / 0.303 = 1500.0
    assert down.predict_time == {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.1}
    assert down.cv_seconds == 1500.0
    # scaling the recovered N100 limits back gives the source's own, to the rule's 0.1 s
    assert machines.scale_predict_time(down.predict_time, 0.303) == h.predict_time
    assert common.n100_seconds(18.2, 0.303) == 60.1 and common.n100_seconds(18.2, None) == 18.2
    assert down.id != own.id and up.id == on_h.id  # the limits are in the unit's identity
    rec = down.record()
    assert (rec["source_machine"], rec["machine"], rec["rescaled"]) == ("h285", "n100", True)
    assert rec["limits_used"]["predict_time"] == down.predict_time and rec["limits_used"]["id"] == down.id
    with pytest.raises(SystemExit, match="time factor"):
        common.unit_limits(replace(h, machine_time_factor=None), "n100")


def test_the_replay_round_trip_at_the_grids_factor_0292():
    """Row 90's rule at the grid's factor 0.292 (decisions 2026-10-17): an N100 limit scaled to the 285H and read back
    in N100 seconds. Fit, predict and CV come back exactly; the predict overhead, per-row rate and floor come back
    30.1 s, 269.9 s per 10^6 rows and 59.9 s (PREREG reads item 15's acceptance as covering this, Claude's reading).
    At 0.303 only the floor is off (60.1 s; the test above)."""
    from harness import machines

    f = 0.292
    back = {k: common.n100_seconds(machines.scale_seconds(v, f), f)
            for k, v in {"train": 300.0, "predict": 300.0, "cv": 1500.0, "overhead": 30.0, "rate": 270.0,
                         "floor": 60.0}.items()}
    assert back == {"train": 300.0, "predict": 300.0, "cv": 1500.0, "overhead": 30.1, "rate": 269.9, "floor": 59.9}
    assert {k: machines.scale_seconds(v, f) for k, v in {"overhead": 30.0, "rate": 270.0, "floor": 60.0}.items()} ==         {"overhead": 8.8, "rate": 78.8, "floor": 17.5}
    assert {k: common.n100_seconds(machines.scale_seconds(v, 0.303), 0.303)
            for k, v in {"overhead": 30.0, "rate": 270.0, "floor": 60.0}.items()} ==         {"overhead": 30.0, "rate": 270.0, "floor": 60.1}


def test_the_n100_replays_a_285h_loop_under_its_own_limits(kit, loop_data, tmp_path):
    """The split's case: the N100 (a stand-in host) replays a loop whose spec is the 285H's. Every container runs
    under the source's limits in N100 seconds; each unit records both machines and the limits used; the run's params
    hold the running machine, so a session on the 285H is refused; a host whose machine cannot be told is refused
    before anything is written."""
    import shutil
    from dataclasses import replace

    from loop_fakes import stand_in_host

    shutil.copytree(kit.roots.raw / "r1", tmp_path / "raw" / "r1")
    for p in (tmp_path / "raw" / "r1" / "loops").glob("*/spec.json"):  # the same loops, as the 285H pins them
        p.write_text(json.dumps(h285_spec(config.LoopSpec.from_json(records.read_json(p))).to_json()),
                     encoding="utf-8")
    k2 = SimpleNamespace(roots=replace(kit.roots, raw=tmp_path / "raw"), design=kit.design)
    jobs = []

    class Seeing(CountingEvaluator):
        def begin(self, job, slot):
            jobs.append((dict(job.limits), dict(job.predict_time), job.cv_seconds))
            return super().begin(job, slot)

    out = tmp_path / "gates"
    unknown = {"declared": None, "declared_from": None, "hardware": {"processor": "another CPU", "logical_cpus": 8}}
    with pytest.raises(SystemExit, match="machine"):
        gate_run(SimpleNamespace(roots=replace(k2.roots, host=unknown), design=kit.design), loop_data, out,
                 "fresh-seed")
    assert not out.exists()
    for gate in replay.GATES:
        res, _ = gate_run(k2, loop_data, out, gate, run_id=gate, evaluator=Seeing(FakeSandboxEvaluator("gate")))
        assert res["exit_reason"] == "completed"
        units = common.read_units(out / gate)
        assert units and all((u["source_machine"], u["source_time_factor"], u["machine"], u["rescaled"]) ==
                             ("h285", 0.303, "n100", True) for u in units.values())
        assert all(u["limits_used"]["limits"]["train_seconds"] == 300.0 and u["limits_used"]["cv_seconds"] == 1500.0
                   for u in units.values())
        meta = records.read_json(out / gate / "meta.json")
        assert meta["params"]["machine"] == {"profile": "n100", "time_factor": 1.0}
        assert meta["sessions"][0]["machine_check"]["profile"] == "n100"
        assert meta["sessions"][0]["source_machines"] == {"h285": len(edits_of(kit))}
        replay.decide(gate, gate, roots=k2.roots, data=loop_data, out_root=out)
        assert len(records.read_jsonl(out / gate / "decisions.jsonl")) == len(edits_of(kit))
    assert jobs and all(lim["train_seconds"] == 300.0 and lim["predict_seconds"] == 300.0 and cv == 1500.0 and
                        pt == {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.1}
                        for lim, pt, cv in jobs)
    # the same records replayed on the 285H run under their own (scaled) limits, as other units
    on_h = SimpleNamespace(roots=replace(k2.roots, host=stand_in_host("h285")), design=kit.design)
    with pytest.raises(SystemExit, match="other settings"):  # a run's sessions stay on one machine
        gate_run(on_h, loop_data, out, "fresh-seed", run_id="fresh-seed")
    jobs.clear()
    res, _ = gate_run(on_h, loop_data, out, "fresh-seed", run_id="h", evaluator=Seeing(FakeSandboxEvaluator("gate")))
    assert res["exit_reason"] == "completed" and not set(common.read_units(out / "h")) & \
        set(common.read_units(out / "fresh-seed"))
    assert all(lim["train_seconds"] == 90.9 and pt == {"overhead_s": 9.1, "per_million_rows_s": 81.8, "floor_s": 18.2}
               for lim, pt, cv in jobs)
    assert all(not u["rescaled"] and u["machine"] == "h285" for u in common.read_units(out / "h").values())


def test_occams_subsample_is_a_fixed_probability_hash_per_edit(kit):
    """Occam's exploratory subsample inside the loop sample: an edit is in it when sha256(seed | loop | attempt), read
    as a fraction, is below the fixed probability (expected about 500 of the G1 projection's 6,052.5 sampled edits)."""
    edits = edits_of(kit)
    for e in edits:
        frac = int(hashlib.sha256(f"sd|{e.loop_id}|{e.a}".encode()).hexdigest()[:16], 16) / 2 ** 64
        assert common.subsample_fraction(e, "sd") == pytest.approx(frac, abs=1e-15)
        assert common.in_subsample(e, "sd", frac + 1e-9) and not common.in_subsample(e, "sd", frac - 1e-9)
    assert not any(common.in_subsample(e, "sd", 0.0) for e in edits) and all(common.in_subsample(e, "sd", 1.0)
                                                                              for e in edits)
    assert common.SUBSAMPLE_PROBABILITY == 0.0826 and abs(common.SUBSAMPLE_PROBABILITY * 12_105 / 2 - 500) < 1
    # the replays' timing sample (2026-10-13) is unchanged: the smallest sha256 of seed | run | loop | attempt
    sub = common.subsample(edits, 2, "sub")
    assert len(sub) == 2 and [e.key for e in common.subsample(list(reversed(edits)), 2, "sub")] == [e.key for e in sub]
    assert len(common.subsample(edits, 10_000, "sub")) == len(edits)
