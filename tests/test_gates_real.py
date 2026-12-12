"""The gates' real-data path (PREREG §5.11 and the "before M3" class of section 1; ``gates/common.py``'s "real-data
path" section), and the check PREREG.md line 61 asks of a ``gates/`` change after the freeze.

1. **The SCM path is unchanged.** Every gate command's SCM outputs on the synthetic records
   (``tests/gates_scm_driver.py``: structure, sample, run, decide and status of both replays, Occam's select, run and
   decide, the judge's run and decide, the evaluator on generated edits with its replicates export and on the
   records with every gate joined, its structure count, ``gates.unfrozen``'s list and each command's settings) are
   the same, byte for byte after the fields that time a run, with the ``gates/`` tree before this change
   (``BASE_COMMIT``) and with this checkout's; and ``gates.unfrozen``'s list and each command's settings are the
   freeze record's.
2. **The real-data path**, on a small real-shaped table served under a pinned dataset's name
   (``tests/real_gate_fakes.py``; no download, no master seed): the loop sample under its own seed string (5 of the
   10 draws per dataset and n, re-derived here by a second implementation); the data source per namespace; the
   refusals (a mixed run, the wrong data, the SCM seed on a real grid and the real seed on an SCM grid, settings
   other than ``REAL_SETTINGS``, and a namespace the harness's named streams refuse); the task facts' check; δ's
   rule; and every gate run end to end on real loop records made by the loop harness, with the evaluator's δ rule.

The harness's named streams (``harness.seeds.draw_rng``) open to the real namespace with #181 (``real`` only, beside
the SCM ones), so the tests here run on the real ``draw_rng``; one test checks that a real-data gate run is still
refused when ``draw_rng`` refuses its namespace, and that ``draw_rng`` refuses the namespaces no real loop has.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import real_gate_fakes as rf
from gate_fakes import logistic
from gates import common, judge, occam, paid, prompts, replay, unfrozen
from gates import evaluate as ev
from harness import config, llm, realdata, records, seeds
from harness.evaluator import FakeSandboxEvaluator
from loop_fakes import DS_MODEL, FAKE_KEY, FakeAPI, chat_body

REPO = Path(__file__).resolve().parent.parent
DRIVER = Path(__file__).resolve().parent / "gates_scm_driver.py"
# the last commit before the real-data path: origin/main when the branch was cut, whose gates/ tree is BASE_TREE
BASE_COMMIT = "2f5df078ff895ff6d900996c17a95f5bb440572e"
BASE_TREE = "43d0e3613239aa3aa8ef27c6b864ef9fa43993b0"
FREEZE_RECORD = REPO / "results" / "prereg-freeze" / "prereg-freeze-record-20261018"
CLEAN = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
SCOPE = {"proposer_kinds": ("scripted",), "Ks": (8,), "proposer_models": None}  # the fixture's loops
MODEL = paid.ModelSetting(provider="deepinfra", model=DS_MODEL, reasoning_effort="medium", max_tokens=4000)
REAL_COSTS = REPO / "results" / "costs.csv"


def _have_base() -> bool:
    p = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{BASE_COMMIT}:gates"], capture_output=True, text=True)
    return p.returncode == 0 and p.stdout.strip() == BASE_TREE


needs_base = pytest.mark.skipif(not _have_base(), reason=f"{BASE_COMMIT[:12]} is not in this clone")


def diff(a, b, path="") -> list:
    """Where two canonical outputs differ (paths into them)."""
    if type(a) is not type(b):
        return [f"{path}: {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        out = [f"{path}/{k}: only in one" for k in sorted(set(a) ^ set(b))]
        for k in sorted(set(a) & set(b)):
            out += diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        out = [f"{path}: {len(a)} vs {len(b)} items"] if len(a) != len(b) else []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}"]


# 1. the SCM path is unchanged --------------------------------------------------------------------------------------
@needs_base
def test_every_gate_commands_scm_outputs_are_unchanged_on_a_synthetic_export(tmp_path):
    """The driver runs once on the gates/ tree before this change (extracted from BASE_COMMIT and put first on
    PYTHONPATH) and once on this checkout's; the canonical outputs are equal. The gate code's own hashes (the runs'
    ``code_sha256``) are left out of the comparison: they move, by design, and are returned beside it."""
    base = tmp_path / "base"
    tar = subprocess.run(["git", "-C", str(REPO), "archive", BASE_COMMIT, "gates"], capture_output=True,
                         check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(base, filter="data")
    outs = {}
    for name, pkg, path in (("base", base / "gates", str(base)), ("new", REPO / "gates", None)):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["BLL_MACHINE"] = "n100"
        if path is not None:
            env["PYTHONPATH"] = path
        p = subprocess.run([sys.executable, str(DRIVER), "--work", str(tmp_path / f"work-{name}"), "--out",
                            str(tmp_path / f"{name}.json"), "--expect-gates", str(pkg)], cwd=REPO, env=env,
                           capture_output=True, text=True, timeout=3600)
        assert p.returncode == 0, p.stderr[-4000:]
        outs[name] = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    code = {k: v.pop("_code_sha256") for k, v in outs.items()}
    want = {"replay structure (CLI, default settings)", "replay sample (fixture scope)", "replay run fresh-seed",
            "replay decide train-cv", "occam run", "occam decide", "judge run", "judge decide", "evaluate synthetic",
            "evaluate records", "evaluate matched_points", "gates.unfrozen render", "freeze-record gate_settings",
            "requests", "files"}
    assert want <= set(outs["new"])
    assert any(k.startswith("eval/syn-replicates/") for k in outs["new"]["files"])  # the synthetic export
    assert any(k.startswith("gates/oc1/") for k in outs["new"]["files"]) and outs["new"]["requests"]
    for name in ("fresh-seed", "train-cv"):  # the pinned limits are compared (only measured seconds are left out)
        for u in outs["new"]["files"][f"gates/{name}/units.jsonl"]:
            lim = u["limits_used"]
            assert lim["limits"]["train_seconds"] == 300.0 and lim["limits"]["predict_seconds"] == 300.0
            assert lim["cv_seconds"] == 1500.0 and "seconds" not in u and "cpu_seconds" not in u
    d = diff(outs["base"], outs["new"])
    assert not d, d[:20]
    # the gate code moved (this change), and nothing else did
    assert code["base"]["evaluate"] != code["new"]["evaluate"]
    moved = sorted(p for p in code["new"]["evaluate"] if code["base"]["evaluate"].get(p) != code["new"]["evaluate"][p])
    assert set(moved) == {"gates/common.py", "gates/evaluate.py", "gates/judge.py", "gates/occam.py",
                          "gates/replay.py"}, moved


def test_the_unfrozen_list_and_each_commands_settings_are_the_freeze_records():
    """``gates.unfrozen``'s printed list and every gate command's settings (``settings.json``, by the freeze record's
    own function) are unchanged by the real-data path: none of its settings is a field of a settings object."""
    from analysis import prereg_freeze_record as pfr

    rec = json.loads((FREEZE_RECORD / "record.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(unfrozen.render().encode("utf-8")).hexdigest() == rec["gates"]["unfrozen_list_sha256"]
    settings, round_trip = pfr.gate_settings()
    assert settings == rec["settings"] and all(round_trip.values())
    assert hashlib.sha256(pfr.canonical(settings)).hexdigest() == rec["settings_json_sha256"]
    assert (FREEZE_RECORD / "settings.json").read_bytes() == pfr.canonical(settings)
    for gate, want in common.REAL_SETTINGS.items():  # each real-data setting is a value of an existing field
        cls = {"fresh-seed": replay.FreshSeedSettings, "train-cv": replay.TrainCVSettings,
               "occam": occam.OccamSettings, "judge": judge.JudgeSettings}[gate]
        assert set(want) <= set(cls.__dataclass_fields__), gate
        common.real_defaults(cls(), gate)  # and valid


# 2. the real-data path ---------------------------------------------------------------------------------------------
def test_the_real_loop_sample_is_five_of_ten_draws_per_dataset_and_n_under_its_seed():
    """PREREG.md line 680 and decisions 2026-11-08 (night): the M2 rule under 'bottomless-gates-loop-sample-real-v1',
    re-derived here: per (dataset, n), the draws ordered by sha256('<seed>|<dataset>|<n>|<draw>'), the first 5."""
    assert common.REAL_LOOP_SAMPLE_SEED == "bottomless-gates-loop-sample-real-v1" != common.LOOP_SAMPLE_SEED
    cfg = config.parse_config(rf.real_cfg(n_val=(200, 2000), instances=["adult", "higgs", "covertype"]))
    grid = list(cfg.loops)
    assert len(grid) == 60 and {s.namespace for s in grid} == {"real"}
    common.check_cells(grid)  # 10 draws per cell: realdata.N_DRAWS
    got = common.loop_sample(grid, common.REAL_LOOP_SAMPLE_SEED)
    by_hand = set()
    for iid in ("adult", "higgs", "covertype"):
        for n in (200, 2000):
            rank = sorted(range(10), key=lambda d: hashlib.sha256(
                f"bottomless-gates-loop-sample-real-v1|{iid}|{n}|{d}".encode()).hexdigest())
            by_hand |= {s.loop_id for s in grid if (s.instance_id, int(s.n_val), int(s.draw)) in
                        {(iid, n, d) for d in rank[:5]}}
    assert set(got) == by_hand and len(got) == 30
    for iid in ("adult", "higgs", "covertype"):
        for n in (200, 2000):
            assert sum(1 for s in grid if s.loop_id in got and s.instance_id == iid and s.n_val == n) == 5
    assert got != common.loop_sample(grid, common.LOOP_SAMPLE_SEED)  # its own sample, not M2's string's
    assert common.namespace_draws("real") == realdata.N_DRAWS["real"] == 10
    assert common.namespace_draws("main") == 10


def test_a_grid_takes_only_its_kinds_seed_string():
    real = list(config.parse_config(rf.real_cfg()).loops)
    scm = [SimpleNamespace(namespace="main", instance_id="pool-000", n_val=200, draw=d, loop_id=f"m{d}")
           for d in range(10)]
    common.check_sample_seed(real, common.REAL_LOOP_SAMPLE_SEED)
    common.check_sample_seed(scm, common.LOOP_SAMPLE_SEED)
    common.check_sample_seed(scm, "bottomless-gates-test-loop-sample-1")  # SCM tests' own strings stay allowed
    with pytest.raises(common.Refused, match="real-data design grid"):
        common.check_sample_seed(real, common.LOOP_SAMPLE_SEED)
    with pytest.raises(common.Refused, match="an SCM grid does not take it"):
        common.check_sample_seed(scm, common.REAL_LOOP_SAMPLE_SEED)
    with pytest.raises(common.Refused, match="mixes"):
        common.check_sample_seed(real + scm, common.REAL_LOOP_SAMPLE_SEED)


def test_real_settings_are_required_on_real_edits_only():
    real = [SimpleNamespace(spec=SimpleNamespace(namespace="real"))]
    scm = [SimpleNamespace(spec=SimpleNamespace(namespace="main"))]
    for gate, cls in (("fresh-seed", replay.FreshSeedSettings), ("train-cv", replay.TrainCVSettings),
                      ("occam", occam.OccamSettings), ("judge", judge.JudgeSettings)):
        common.check_real_settings(gate, cls(), scm)  # SCM: the defaults, unchecked
        with pytest.raises(common.Refused, match="REAL_SETTINGS"):
            common.check_real_settings(gate, cls(), real)
        common.check_real_settings(gate, common.real_defaults(cls(), gate), real)
    occ = common.real_defaults(occam.OccamSettings(), "occam")
    assert (occ.main_B, occ.sub_B, occ.subsample_probability, occ.milestone) == ((0, 32), (), 0.0, "M3")
    with pytest.raises(common.Refused):  # the exploratory subsample is not run on real data
        common.check_real_settings("occam", replace(occ, sub_B=(16, 64)), real)
    with pytest.raises(common.Refused):
        common.check_real_settings("judge", judge.JudgeSettings(milestone="M2"), real)


# the real loops (module fixture) -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def prep():
    return rf.toy_prep()


@pytest.fixture(scope="module")
def real(tmp_path_factory, prep):
    """Real-data loops on the toy table: draws 0-9 at n = 200 in the design config; three run (two of them in the loop
    sample, one not), each a scripted F1 loop of K = 8 on the fake sandbox."""
    tmp = tmp_path_factory.mktemp("greal")
    data = rf.card_data(prep, tmp)
    grid = list(config.parse_config(rf.real_cfg()).loops)
    sampled = set(common.loop_sample(grid, common.REAL_LOOP_SAMPLE_SEED))
    in_draws = sorted(int(s.draw) for s in grid if s.loop_id in sampled)
    out_draws = sorted(int(s.draw) for s in grid if s.loop_id not in sampled)
    kit = rf.RealKit(tmp, data)
    kit.run([in_draws[0], in_draws[1], out_draws[0]])
    kit.design = rf.design_config(tmp / "design" / "config.json")
    kit.sampled_ids = {s.loop_id for s in kit.specs if s.loop_id in sampled}
    kit.other_ids = {s.loop_id for s in kit.specs if s.loop_id not in sampled}
    assert len(kit.sampled_ids) == 2 and len(kit.other_ids) == 1
    return kit


@pytest.fixture
def roots(real, tmp_path):
    """A per-test copy of the source run (its own ledgers and costs.csv)."""
    shutil.copytree(real.roots.raw / "real1", tmp_path / "raw" / "real1")
    (tmp_path / "runs").mkdir()
    return replace(real.roots, raw=tmp_path / "raw", local=tmp_path / "LOCAL", runs_dirs=(tmp_path / "runs",),
                   costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")


def real_edits(raw: Path):
    return common.load_edits(raw, ["real1"], edit_set="accepted", kinds=("scripted",), Ks=(8,), models=None)


def test_the_real_records_are_real_loops_with_edits(real):
    edits = real_edits(real.roots.raw)
    assert edits and {e.spec.namespace for e in edits} == {"real"}
    assert {e.loop_id for e in edits} & real.sampled_ids, "the sampled loops should accept an edit"
    assert common.source_kind(real.roots.raw, ["real1"]) == "real"
    spec = edits[0].spec
    assert common.layout_of(real.data, spec) == realdata.layout(rf.N_ROWS) == real.data.layout_for("adult")
    assert common.plan_layout(real.data)(spec) == common.layout_of(real.data, spec)


def test_the_data_source_follows_the_namespace(real, loop_data, tmp_path):
    """'real' builds a RealDataSource-backed context on the dataset's own layout; an SCM namespace builds what it
    built before (SCMDataSource on the run's one layout); the wrong kind of data is refused."""
    from harness.slots import SlotPool
    from harness.starter import SCMDataSource, draw_data

    slots = SlotPool(tmp_path / "slots", token="t", runs_dirs=(tmp_path,), remove_container=lambda n: None)
    e = real_edits(real.roots.raw)[0]
    draws = common.Draws(real.data, slots, "gate-t", tmp_path / "streams", "gate-t")
    ctx = draws.get(e.spec)
    src = realdata.RealDataSource(real.data.prepared("adult"), rf.KEY, "real", int(e.spec.draw), instance_id="adult",
                                  min_test=rf.MIN_TEST)
    dd, _ = draw_data(src, rf.KEY, 0)
    assert ctx.dd.layout == dd.layout == realdata.layout(rf.N_ROWS)
    assert ctx.dd.inputs_sha256 == dd.inputs_sha256 and ctx.dd.card_hash == real.data.instance("adult").data_hash
    assert np.array_equal(ctx.dd.train.X, src.train().X) and np.array_equal(ctx.dd.folds, dd.folds)
    assert draws.get(e.spec) is ctx  # built once
    draws.release_all(delete=True)
    with pytest.raises(common.Refused, match="real-data loops but the data are SCM"):
        common.Draws(loop_data, slots, "gate-t", tmp_path / "s2", "gate-t").get(e.spec)
    scm = SimpleNamespace(namespace="pilot", instance_id="test-binary", draw=0, loop_id="x", card_hash="y")
    with pytest.raises(common.Refused, match="SCM loops but the data are real"):
        common.Draws(real.data, slots, "gate-t", tmp_path / "s3", "gate-t").get(scm)
    # the SCM branch is the code it was: SCMDataSource on the run's one layout
    inst = loop_data.instance("test-binary")
    X, P, err = loop_data.private(inst)
    want, _ = draw_data(SCMDataSource(inst, loop_data.key, "pilot", 0, X, P, err, loop_data.layout), loop_data.key, 0)
    d2 = common.Draws(loop_data, slots, "gate-t", tmp_path / "s4", "gate-t")
    got = d2.get(SimpleNamespace(namespace="pilot", instance_id="test-binary", draw=0, loop_id="x",
                                 card_hash=want.card_hash))
    assert got.dd.inputs_sha256 == want.inputs_sha256 and got.dd.layout == loop_data.layout and d2.rows is None
    d2.release_all(delete=True)


def test_a_real_run_is_refused_when_the_harness_streams_refuse_its_namespace(real, roots, monkeypatch):
    """With #181 the harness's named streams take ``real`` and no other real-looking namespace: ``draw_rng`` refuses
    'real-pilot' (no real pilot loops, 2026-11-08), 'Real' (case) and 'real-ref' (the reference draw has no loop). And a
    real-data gate run is still refused, before it writes anything, when ``draw_rng`` refuses its namespace (here
    ``seeds.HARNESS_NAMESPACES``, the tuple ``draw_rng`` reads, without ``real``)."""
    assert seeds.HARNESS_NAMESPACES == tuple(seeds.NAMESPACES) + tuple(config.REAL_NAMESPACES) == \
        tuple(seeds.NAMESPACES) + ("real",)
    assert realdata.harness_streams_take(rf.KEY, "real")
    for bad in ("real-pilot", "Real", "real-ref"):
        with pytest.raises(ValueError, match="namespace must be one of"):
            seeds.draw_rng(rf.KEY, bad, rf.IID, 0, "stream-perm")
        assert not realdata.harness_streams_take(rf.KEY, bad)
    monkeypatch.setattr(seeds, "HARNESS_NAMESPACES", tuple(seeds.NAMESPACES))
    assert not realdata.harness_streams_take(rf.KEY, "real")
    with pytest.raises(ValueError, match="namespace must be one of"):
        seeds.draw_rng(rf.KEY, "real", rf.IID, 0, "stream-perm")
    out = roots.raw.parent / "gates"
    with pytest.raises(common.Refused, match=r"named streams \(harness.seeds.draw_rng\) do not take"):
        replay.run("fresh-seed", "rfs", ["real1"], replay_settings("fresh-seed"), roots=roots, data=real.data,
                   evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN, design_configs=[real.design])
    assert not (out / "rfs").exists()


def test_mixed_or_mismatched_runs_are_refused(real, roots, loop_data, tmp_path):
    out = tmp_path / "gates"
    with pytest.raises(common.Refused, match="real-data loops but the data are SCM"):
        replay.run("fresh-seed", "x1", ["real1"], replay_settings("fresh-seed"), roots=roots, data=loop_data,
                   evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN, design_configs=[real.design])
    with pytest.raises(common.Refused, match="REAL_SETTINGS"):  # the SCM seed string's settings on real loops
        replay.run("fresh-seed", "x2", ["real1"], replay.FreshSeedSettings(**SCOPE), roots=roots, data=real.data,
                   evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN, design_configs=[real.design])
    scm_raw = tmp_path / "scmraw" / "s1" / "loops" / "pilot-x"
    scm_raw.mkdir(parents=True)
    (scm_raw / "spec.json").write_text(json.dumps({"namespace": "pilot"}), encoding="utf-8")
    shutil.copytree(roots.raw / "real1", tmp_path / "scmraw" / "real1")
    with pytest.raises(common.Refused, match="mix SCM and real-data loops"):
        common.source_kind(tmp_path / "scmraw", ["s1", "real1"])
    assert common.source_kind(tmp_path / "scmraw", ["s1"]) == "scm"
    assert not out.exists()


# the task facts ----------------------------------------------------------------------------------------------------
def test_the_summary_and_the_facts_checks(real, prep):
    from harness import prompt as loop_prompt

    src = realdata.RealDataSource(prep, rf.KEY, "real", 0, instance_id="adult", min_test=rf.MIN_TEST)
    tr = src.train()
    summary = loop_prompt.data_summary(tr.X, tr.y, 2, 4)
    common.check_summary_shape(summary, 4, 2)
    words = common.real_identity_words(prep, "adult")
    assert words["names"] == ("adult", "OpenML") and words["openml_id"] == "1590"
    assert set(words["columns"]) == {*rf.COLUMNS, "class"} and set(words["classes"]) == set(rf.CLASSES)
    spec = real_edits(real.roots.raw)[0].spec
    system = prompts.reproducer_system(spec, 4, 2, summary)
    judge_system = prompts.judge_messages(200, summary, "x", "y", "z")[0]["content"]
    rec = common.check_real_facts([system], summary, 4, 2, words, "t")
    assert rec["names_scanned"] == 6 and rec["names_in_fixed_texts_or_numbers"] == 1  # "class" is a fixed word
    common.check_real_facts([judge_system, summary], summary, 4, 2, words, "t")
    for bad, msg in (("adult", "names the dataset"), ("ADULT", "names the dataset"), ("OpenML", "names the dataset"),
                     ("toycolumn_beta", "original column"), ("highclass", "original column or class"),
                     ("id 1590", "OpenML id")):
        with pytest.raises(common.Refused, match=msg):
            common.check_real_facts([system + f"\n{bad}"], summary, 4, 2, words, "t")
    common.check_real_facts([system + "\nadulthood 15901 x_toycolumn_beta"], summary, 4, 2, words, "t")  # not words
    for broken in (summary.replace("V2 ", "Age"), summary.replace("4 features", "5 features"),
                   summary + "\nV5      | 1", summary.replace("0: ", "lowclass: ", 1)):
        with pytest.raises(common.Refused, match="summary"):
            common.check_real_facts([system], broken, 4, 2, words, "t")


# δ's rule ----------------------------------------------------------------------------------------------------------
def test_the_delta_rule_of_real_records(real):
    """Every resolved real record's δ fields are real.delta's definition 5 for the loop's headroom term: the rule is
    'definition5'; a tampered field is refused; an unresolved label has none; no headroom term is the fallback."""
    n = 0
    for d in sorted((real.roots.raw / "real1" / "loops").iterdir()):
        spec = records.read_json(d / "spec.json")
        assert spec["delta_headroom"] == rf.DELTA and spec["full_scoring"] == "all" and spec["prefix_rows"] == rf.POOL
        recs = records.read_jsonl(d / "proposals.jsonl")
        assert recs[0]["T_rows"] == rf.POOL  # the starter: the whole pool
        for r in recs:
            if r.get("label_status") == "resolved":
                assert common.real_delta_rule(r, spec, rf.POOL) == "definition5"
                for f, v in (("delta", r["delta"] * 2), ("delta_binding", "x"), ("label", not r["label"]),
                             ("near_delta", not r["near_delta"]), ("label_rows", rf.POOL - 1)):
                    with pytest.raises(ValueError):
                        common.real_delta_rule({**r, f: v}, spec, rf.POOL)
                with pytest.raises(ValueError):  # a fully scored loop's labels are on the whole pool
                    common.real_delta_rule(r, spec, rf.POOL + 1)
                n += 1
            else:
                assert common.real_delta_rule(r, spec, rf.POOL) is None
    assert n >= 3
    from real import delta as rdelta

    fb = rdelta.delta_real(None, 0.001)
    r = {"label_status": "resolved", "se_dT_ll": 0.001, "dT_ll": 0.5, **{f: fb[f] for f in common.DELTA_FIELDS},
         "label": True, "near_delta": False, "label_rows": rf.POOL, "T_rows": rf.POOL}
    sp = {"delta_headroom": None, "n_val": 200, "prefix_rows": rf.POOL, "shadow_R": 0, "full_scoring": "all"}
    assert common.real_delta_rule(r, sp, rf.POOL) == "se_only_fallback"
    with pytest.raises(ValueError):  # a record made with the headroom term is not the fallback's
        common.real_delta_rule(r, {**sp, "delta_headroom": rf.DELTA}, rf.POOL)


def _near(dT: float, se: float, headroom: float) -> bool:
    from harness import rules

    return rules.near_delta(dT, rules.delta(headroom, se)["delta"], se)


def _borderline_headroom(recs: list[dict]) -> tuple[float, dict]:
    """A headroom term under which an accepted, relabelled edit is near δ on one set of rows and not on the other
    (stage A's prefix rows, the whole pool), and that record: searched over terms around each edit's two dTs."""
    for r in recs:
        dTp, sep, dTf, sef = r["dT_ll_prefix"], r["se_dT_ll_prefix"], r["dT_ll"], r["se_dT_ll"]
        for base, se in ((dTf, sef), (dTp, sep)):
            for k in np.arange(-4.0, 4.01, 0.05):
                h = float(base + k * se)
                if h > 0 and _near(dTp, sep, h) != _near(dTf, sef, h):
                    return h, r
    raise AssertionError("no accepted relabelled edit has a borderline headroom term")


def test_a_prefix_scored_real_edit_relabelled_on_the_whole_pool_keeps_stage_as_near_delta(prep, tmp_path, monkeypatch):
    """The covertype case (PREREG.md line 675: a pool above m_n, prefix-scored, F1 accepted_or_near_delta): an accepted
    edit is relabelled on the whole pool, and the harness keeps stage A's near_delta (harness/loop.py, ``near=``). Run
    once to find a headroom term under which some accepted edit is near δ on the prefix rows and not on the whole pool
    (or the reverse; acceptance does not depend on the term), then again under that term: the evaluator reads the
    record (δ's rule 'definition5'), with the near-δ flag checked against the prefix fields."""
    from harness import rules

    rf.small_prefix(monkeypatch)
    over = dict(prefix_rows=rf.SMALL_PREFIX, full_scoring=rf.PREFIX_SCORED)

    def run(tag: str, headroom: float):
        kit = rf.RealKit(tmp_path / tag, rf.card_data(prep, tmp_path / tag, headroom), run_id=tag)
        (spec,) = kit.run([0], **over)
        recs = records.read_jsonl(kit.roots.raw / tag / "loops" / spec.loop_id / "proposals.jsonl")
        return kit, spec, [r for r in recs if r["a"] > 0 and r.get("accepted") and r.get("label_status") == "resolved"]

    _, spec0, acc0 = run("pre1", rf.DELTA)
    assert spec0.full_scoring == "accepted_or_near_delta" and spec0.prefix_rows == rf.SMALL_PREFIX < rf.POOL
    assert acc0 and all(r["label_rows"] == r["T_rows"] == rf.POOL for r in acc0)  # relabelled on the whole pool
    h, r0 = _borderline_headroom(acc0)
    kit, spec, acc = run("pre2", h)
    r = next(x for x in acc if x["a"] == r0["a"])
    assert (r["dT_ll"], r["dT_ll_prefix"], r["se_dT_ll_prefix"]) == (r0["dT_ll"], r0["dT_ll_prefix"],
                                                                      r0["se_dT_ll_prefix"])
    assert spec.delta_headroom == h and r["delta"] == rules.delta(h, r["se_dT_ll"])["delta"]
    near_a = _near(r["dT_ll_prefix"], r["se_dT_ll_prefix"], h)
    assert r["near_delta"] is near_a != _near(r["dT_ll"], r["se_dT_ll"], h)  # stage A's flag, not the whole pool's
    p = tmp_path / "PREREG.md"
    p.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    rep: dict = {}
    loops = list(ev.load_loops(["pre2"], kit.roots.raw, prereg_version=sha, prereg_path=p, check_git=False, report=rep,
                               settings=ev.EvalSettings(bootstrap=20, seed_namespace="real", **SCOPE)))
    assert loops and loops[0].truth[r["a"]].delta_rule == "definition5"
    assert rep["delta_rules"]["definition5"] >= len(acc)
    sj = records.read_json(kit.roots.raw / "pre2" / "loops" / spec.loop_id / "spec.json")
    assert common.real_delta_rule(r, sj, rf.POOL) == "definition5"
    for bad in ({"near_delta": not near_a},  # the prefix fields decide it, both ways
                {"label_rows": rf.SMALL_PREFIX + 1, "T_rows": rf.SMALL_PREFIX + 1},  # neither the prefix nor the pool
                {"T_rows": rf.SMALL_PREFIX},  # the label's rows are the record's T rows
                {"dT_ll_prefix": None}):
        with pytest.raises(ValueError):
            common.real_delta_rule({**r, **bad}, sj, rf.POOL)
    with pytest.raises(ValueError):  # a prefix that is not PREREG §5.11's min(pool, m_n)
        common.real_delta_rule(r, {**sj, "prefix_rows": rf.SMALL_PREFIX + 1}, rf.POOL)
    # a record that kept its prefix label (a proposal neither accepted nor near δ at stage A): its own fields decide
    kept = [x for x in records.read_jsonl(kit.roots.raw / "pre2" / "loops" / spec.loop_id / "proposals.jsonl")
            if x["a"] > 0 and x.get("label_status") == "resolved" and x["label_rows"] == rf.SMALL_PREFIX]
    assert kept
    for x in kept:
        assert common.real_delta_rule(x, sj, rf.POOL) == "definition5" and x["T_rows"] == rf.SMALL_PREFIX


# every gate end to end on the real records -------------------------------------------------------------------------
def replay_settings(gate: str):
    return replay.SETTINGS[gate](**SCOPE, loop_sample_seed=common.REAL_LOOP_SAMPLE_SEED)


def act(req):
    msgs = json.loads(req.data)["messages"]
    system = msgs[0]["content"]
    if system.startswith(prompts.DESCRIBER_SYSTEM.split("\n")[0]):
        return ("body", chat_body(content="DESCRIPTION: use a weaker penalty"))
    if system.startswith(prompts.REPRODUCER_SYSTEM.split("\n")[0]):
        return ("body", chat_body(content=logistic(0.25 if "CHANGE TO MAKE" in msgs[1]["content"] else 0.5)))
    return ("body", chat_body(content="PROBABILITY: 0.7\nsmall"))


@pytest.fixture
def api(monkeypatch):
    def digest():
        return hashlib.sha256(REAL_COSTS.read_bytes()).hexdigest() if REAL_COSTS.exists() else None

    fake = FakeAPI(default=act)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    monkeypatch.setattr(common, "sandbox_checks", lambda llm_code, roots, fake_: {"evaluator": "fake-sandbox"})
    before = digest()
    yield fake
    assert digest() == before, "the repository's costs.csv changed"


def test_every_gate_runs_on_real_records_with_its_scope(real, roots, tmp_path, api):
    """Fresh-seed replay, training CV and Occam B ∈ {0, 32} score the edits of the sampled loops only; the judge and
    the score-only gates every edit; every prompt sent holds no dataset name, column, class or OpenML id; the
    evaluator (seed namespace 'real') joins every gate and gives each edit's δ rule."""
    from harness.starter import draw_data

    out = tmp_path / "gates"
    edits = real_edits(roots.raw)
    sampled = [e for e in edits if e.loop_id in real.sampled_ids]
    others = [e for e in edits if e.loop_id in real.other_ids]
    assert sampled and len(sampled) + len(others) == len(edits)
    for gate in replay.GATES:
        res = replay.run(gate, gate, ["real1"], replay_settings(gate), roots=roots, data=real.data,
                         evaluator=FakeSandboxEvaluator("gate"), out_root=out, git=CLEAN, design_configs=[real.design])
        assert res["exit_reason"] == "completed" and res["edits"] == len(sampled), res
        assert res["loop_sample"]["sampled"] == 5 and len(res["loop_sample"]["not_started"]) == 3
        info = replay.decide(gate, gate, roots=roots, data=real.data, out_root=out)
        assert info["decided"] == len(sampled) and info["pending"] == 0
        meta = records.read_json(out / gate / "meta.json")
        assert meta["params"]["real_data_hash"] == realdata.code_hash()
        assert meta["params"]["loop_sample"]["seed"] == common.REAL_LOOP_SAMPLE_SEED
        decs = records.read_jsonl(out / gate / "decisions.jsonl")
        assert {d["loop_id"] for d in decs} <= real.sampled_ids and {d["namespace"] for d in decs} == {"real"}
    units = list(common.read_units(out / "fresh-seed").values())
    assert units and all(u["namespace"] == "real" and u["status"] == "ok" for u in units)
    # the CV folds of decide are the draw's own (starter.draw_data's, from the RealDataSource's training labels)
    e = sampled[0]
    src = realdata.RealDataSource(real.data.prepared("adult"), rf.KEY, "real", int(e.spec.draw), instance_id="adult",
                                  min_test=rf.MIN_TEST)
    assert np.array_equal(replay.draw_folds(real.data, e.spec), draw_data(src, rf.KEY, 0)[0].folds)

    occ = common.real_defaults(occam.OccamSettings(describer=MODEL, reproducer=MODEL, **SCOPE), "occam")
    res = occam.run("oc1", ["real1"], occ, roots=roots, data=real.data, evaluator=FakeSandboxEvaluator("gate"),
                    out_root=out, allow_paid=True, git=CLEAN, sleep=lambda s: None, design_configs=[real.design])
    assert res["exit_reason"] == "completed" and res["sampled_edits"] == len(sampled) and res["subsample"] == 0
    info = occam.decide("oc1", data=real.data, out_root=out)
    decs = records.read_jsonl(out / "oc1" / "decisions.jsonl")
    assert {d["B"] for d in decs} == {0, 32} and {d["loop_id"] for d in decs} <= real.sampled_ids
    assert info["decided"] == 2 * len(sampled)
    js = judge.JudgeSettings(model=MODEL, milestone="M3", **SCOPE)
    res = judge.run("j1", ["real1"], js, roots=roots, data=real.data, out_root=out, allow_paid=True, git=CLEAN,
                    sleep=lambda s: None)
    assert res["exit_reason"] == "completed" and res["edits"] == len(edits)
    assert judge.decide("j1", data=real.data, out_root=out)["decided"] == len(edits)
    with open(roots.costs_csv, encoding="utf-8") as f:
        assert {row["milestone"] for row in csv.DictReader(f)} == {"M3"}

    # what was sent: the judge's and the reproducer's task facts, and nothing that names the toy dataset
    sent = [r["payload"]["messages"] for r in api.requests]
    systems = [m[0]["content"] for m in sent]
    assert any(s.startswith(prompts.REPRODUCER_SYSTEM.split("\n")[0]) for s in systems)
    assert any(s.startswith(prompts.JUDGE_SYSTEM.split("\n")[0]) for s in systems)
    text = "\n".join(m["content"] for msgs in sent for m in msgs).lower()
    for w in ("adult", "openml", *(c.lower() for c in rf.COLUMNS), *(c.lower() for c in rf.CLASSES)):
        assert w not in text, w
    assert not re.search(r"(?<![0-9.,])1590(?![0-9.,])", text)  # the OpenML id as a number (a statistic may hold it)
    assert "4 features named v1 to v4" in text

    # the evaluator on the real records, every gate joined, with each edit's δ rule
    p = tmp_path / "PREREG.md"
    p.write_text("# PREREG: Bottomless\n\nFrozen for this test.\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    es = ev.EvalSettings(bootstrap=20, seed_namespace="real", **SCOPE)
    results = [out / g / "results.jsonl" for g in ("fresh-seed", "train-cv", "oc1", "j1")]
    summary, meta = ev.run("rev", synthetic=False, input_runs=["real1"], raw_root=roots.raw, prereg_version=sha,
                           prereg_path=p, check_git=False, gate_results=results, settings=es)
    recs = {(d.name, r["a"]): r for d in (roots.raw / "real1" / "loops").iterdir()
            for r in records.read_jsonl(d / "proposals.jsonl")}
    resolved = sum(recs[(e.loop_id, e.a)].get("label_status") == "resolved" for e in edits)
    assert resolved and dict(meta["loops"]["delta_rules"]) == {"definition5": resolved}
    assert meta["bootstrap_seed"] == "20261016/bootstrap/real/joint"
    loops = list(ev.load_loops(["real1"], roots.raw, prereg_version=sha, prereg_path=p, check_git=False, settings=es))
    tab = ev.build_table(loops, external=ev.read_results(results))
    assert {"fresh_seed", "train_cv", "fresh_agent_recovery", "occam_B32", "llm_judge"} <= set(tab.gates)
    assert int(tab.has("llm_judge").sum()) == len(edits) and int(tab.has("fresh_seed").sum()) == len(sampled)
    pts = ev.matched_points(tab, np.ones(len(tab.loop), bool), "llm_judge", es)
    assert set(pts["delta_rule"].tolist()) == {"definition5"} and set(pts["namespace"].tolist()) == {"real"}
    with pytest.raises(ev.EvalRefused, match="seed namespace"):  # the SCM seed namespace refuses real loops
        list(ev.load_loops(["real1"], roots.raw, prereg_version=sha, prereg_path=p, check_git=False,
                           settings=ev.EvalSettings(bootstrap=20, **SCOPE)))


def test_the_count_only_commands_take_the_real_kind(real, roots):
    """``gates.replay sample`` draws a real design grid's sample under the real seed string by default, and
    ``gates.occam select`` counts with the real-data settings (no exploratory subsample)."""
    flt = common.loop_filter(replay.FreshSeedSettings(**SCOPE))
    assert common.grid_seed([real.design], **flt) == common.REAL_LOOP_SAMPLE_SEED
    got = common.describe_sample([real.design], common.grid_seed([real.design], **flt), **flt)
    assert got["seed"] == common.REAL_LOOP_SAMPLE_SEED and got["sampled_loops"] == 5
    with pytest.raises(common.Refused, match="real-data design grid"):
        common.describe_sample([real.design], common.LOOP_SAMPLE_SEED, **flt)
    s = common.real_defaults(occam.OccamSettings(**SCOPE), "occam")
    sample = common.sample_record([real.design], s.loop_sample_seed, roots.raw, ["real1"], **common.loop_filter(s))
    main, sub = occam.select(real_edits(roots.raw), sample["loops"], s)
    assert {e.loop_id for e in main} <= real.sampled_ids and sub == set()
