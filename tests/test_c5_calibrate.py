"""C5's one retune before PREREG (``controls.c5_calibrate``; decisions.md 2026-10-15 (later), item 7): on synthetic
logs, the public test key and the fake sandbox only (no real cell, no master seed, no Docker).

- The plan: the committed config is the pre-stated grid x the 8 pilot cells at n = 200, and equals m1-controls.json's
  C5 loops but for the experiment, the label and the scale; a config off the plan, a reference off the pre-stated
  one and a summary.json its raw records do not reproduce are each refused before the runner makes anything; the
  runner itself refuses the config under any roots but the calibration's.
- The targets pool as ``analysis/loop_summary.py`` pools them (null edits counted and excluded), and the references
  recomputed from raw records agree with the summary.json loop_summary writes.
- The guard: no key naming an estimand or a score is ever written; the outputs do not change when every score field
  of every record is poisoned and the decomposition code raises.
- The rule: the closest median sd_dV/σ0 in log ratio, ties (at most the smallest distance + ln 1.25) to
  corr_v_parent, then the larger scale; nothing chosen until every loop is done; a zero median is not eligible; the
  match criterion for the pick (a factor 2 on sd_dV/σ0, 4 on 1 − corr_v_parent).
- Labels: a real-sandbox run on a key that is not the public test key proposes the pick only if it matches, and
  otherwise says row 32's alternative applies.
- Resumable: a rerun appends only the units it lacks; a dry run through the runner on the fake sandbox and the test
  data writes units, summary.md and meta.json, says it is a dry run, keeps the draw's stream (or, asked, deletes it),
  and a second session adds nothing.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis import loop_replay as LR
from analysis import loop_summary as LS
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, fingerprint
from controls import c5
from controls import c5_calibrate as C
from harness import config, records, rules, runner
from loop_fakes import roots
from synthetic_logs import EDIT, Model, make_spec, simulate, write_run

SETTINGS = {"K": 12, "max_attempts": 24, "full_scoring": {"default": "near_delta"}}  # prefix_rows 2000, shadow_R 8
LUNA_LIKE = Model("replace", rho=0.02)  # small edits that keep most rows


def _c5(scale: float | None) -> dict:
    params = {"mix": "default", **({"scale": scale} if scale is not None else {})}
    return {"label": C.label(scale) if scale is not None else "c5", "kind": "c5", "params": params}


def _loops(proposer: dict, draws, model, rng, **over) -> list[tuple]:
    out = []
    for d in draws:
        spec = make_spec(proposer, draws=[d], **{**SETTINGS, **over})
        out.append((spec, *simulate(model, spec, rng)))
    return out


def _null(loop: tuple, a: int) -> None:
    """Make attempt ``a`` a null edit: its train.py's sha256 equals its parent's."""
    recs = loop[1]
    recs[a]["proposal_sha256"] = recs[recs[a]["parent_attempt"]]["proposal_sha256"]


def _references(root: Path, draws=(0, 1)) -> tuple[C.Reference, C.Reference]:
    """Synthetic luna-like and draft-like runs under ``root``, summarised by analysis/loop_summary.py itself; the
    references carry their summary.json's medians, as the module's constants carry the pilots'."""
    rng = np.random.default_rng(11)
    out = []
    for name, run_id, prop, model in (("luna", "syn-luna", {"label": "luna-flex", "kind": "scripted",
                                                              "params": {"script": "e2e"}}, LUNA_LIKE),
                                      ("draft", "syn-draft", _c5(None), EDIT)):
        loops = _loops(prop, draws, model, rng)
        if name == "draft":
            _null(loops[0], 3)
        write_run(root, run_id, loops, sessions_science=[{"science_hash": {prop["kind"]: "sci-test"}}])
        s = LS.summarise([run_id], raw_root=root / "raw", committed_root=root / "committed",
                         ref_root=root / "ref-hpo")
        LS.write(s, root / "committed" / run_id, root / "committed", "test")
        row = next(p for p in s["calibration"]["pooled"] if p["proposer_label"] == prop["label"] and
                   p["subset"] == "all")
        out.append(C.Reference(name, run_id, prop["label"], sd=row["sd_dV_over_sigma0"]["median"],
                               corr=row["corr_v_parent"]["median"]))
    return out[0], out[1]


def _config(path: Path, grid, draws, **over) -> Path:
    cfg = {"experiment": "m1-test", "namespace": "pilot", "draws": list(draws), "instances": ["test-binary"],
           "n_val": [200], "arms": ["F1"], "prefix_rows": 2000, "shadow_R": 8, **SETTINGS,
           "proposers": [_c5(s) for s in grid], **over}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


def _plan(tmp: Path, grid=(0.1, 0.01), draws=(0, 1), **over) -> C.Plan:
    luna, draft = _references(tmp / "ref", draws)
    rts = runner.Roots(raw=tmp / "cal" / "raw", committed=tmp / "cal" / "committed")
    return C.Plan(config=_config(tmp / "cal.json", grid, draws), base_config=None, grid=grid,
                  instances=("test-binary",), draws=draws, n_val=200, K=12, out=tmp / "out", roots=rts,
                  luna=luna, draft=draft, reference_raw=tmp / "ref" / "raw",
                  reference_committed=tmp / "ref" / "committed", **over)


def _calibration_run(tmp: Path, plan: C.Plan, run_id: str = "cal1", skip: tuple = ()) -> list[tuple]:
    """Synthetic C5 loops of every scale and cell of ``plan``, written as the runner leaves them (``skip``: loop ids
    left without loop.json, i.e. not done)."""
    rng = np.random.default_rng(3)
    loops = []
    for s in plan.grid:
        ls = _loops(_c5(s), plan.draws, EDIT, rng)
        _null(ls[0], 2)
        loops += ls
    write_run(tmp / "cal", run_id, loops, sessions_science=[{"science_hash": {"c5": "sci-test"}}])
    for spec, *_ in loops:
        lid = config.LoopSpec.from_json(spec).loop_id
        if lid in skip:
            (tmp / "cal" / "raw" / run_id / "loops" / lid / "loop.json").unlink()
    return loops


# the plan -----------------------------------------------------------------------------------------------------------
def test_the_committed_config_is_the_plan_and_the_references_are_the_pilots():
    cfg = config.load_config(C.CONFIG)
    C.check_config(cfg)  # m1-controls.json's C5 loops but for the experiment, the label and the scale
    assert len(cfg.loops) == C.PLAN.n_units() == 40 and cfg.loops_in_flight == 3
    assert set(C.GRID) < set(c5.SCALES) == set(config.C5_SCALES) and all(s < 1.0 for s in C.GRID)
    assert {s.proposer.label for s in cfg.loops} == {"c5-s0p3", "c5-s0p1", "c5-s0p03", "c5-s0p01", "c5-s0p003"}
    base = config.load_config(C.BASE_CONFIG)
    pilot = sorted({(s.instance_id, s.draw) for s in base.loops if s.proposer.label == "c5" and s.n_val == 200})
    assert pilot == sorted(C.PLAN.cells) and len(pilot) == 8
    # the freeze list's numbers (row 32), rounded as it rounds them
    luna, draft = (C.reference_targets(r) for r in (C.LUNA, C.DRAFT))
    assert (round(C.LUNA.sd, 4), round(C.LUNA.corr, 3), round(C.DRAFT.sd, 3), round(C.DRAFT.corr, 3)) == (
        0.0096, 1.0, 0.391, 0.935)
    assert luna["targets"]["all"]["edits"] == draft["targets"]["all"]["edits"] == 800


def test_a_config_off_the_plan_is_refused_before_the_runner_starts(tmp_path):
    raw = json.loads(C.CONFIG.read_text(encoding="utf-8"))
    for change in ({"prefix_rows": 100000}, {"K": 50}, {"groups": [{**raw["groups"][0],
                                                                    "proposers": raw["groups"][0]["proposers"][:4]}]},
                   {"groups": [{**raw["groups"][0], "draws": [0]}]}):
        p = tmp_path / "off.json"
        p.write_text(json.dumps({**raw, **change}), encoding="utf-8")
        with pytest.raises(C.CalibrationRefused):
            C.check_config(config.load_config(p))
        rts = runner.Roots(raw=tmp_path / "raw", committed=tmp_path / "committed")
        with pytest.raises(C.CalibrationRefused):
            C.run("x1", replace(C.PLAN, config=p, roots=rts))
        assert not (tmp_path / "raw").exists() and not (tmp_path / "committed").exists()
    with pytest.raises(C.CalibrationRefused):  # a reference that is not the pre-stated one
        C.reference_targets(replace(C.LUNA, sd=0.0096))


def test_run_refuses_a_reference_that_is_not_the_pre_stated_one_before_the_runner_makes_anything(tmp_path):
    """``run`` checks both references, recomputed from their raw records, before the runner starts: a reference median
    off the pre-stated one, or a summary.json its raw records do not reproduce, is refused before any root exists."""
    plan = _plan(tmp_path)
    with pytest.raises(C.CalibrationRefused, match="pre-stated"):
        C.run("x1", replace(plan, luna=replace(plan.luna, sd=plan.luna.sd * (1 + 1e-9))))
    assert not (tmp_path / "cal").exists() and not (tmp_path / "out").exists()
    path = tmp_path / "ref" / "committed" / "syn-draft" / "summary.json"
    s = records.read_json(path)
    for p in s["calibration"]["pooled"]:
        if p["proposer_label"] == "c5" and p["subset"] == "no_null":
            p["dT_common"]["mean"] += 1e-6
    path.write_text(json.dumps(s), encoding="utf-8")
    with pytest.raises(C.CalibrationRefused, match="recomputed from the raw records"):
        C.run("x1", plan)
    assert not (tmp_path / "cal").exists() and not (tmp_path / "out").exists()


def test_the_runner_runs_the_calibration_config_only_under_its_own_roots(tmp_path):
    """A plain ``harness.runner run`` of the calibration config (results/raw/loops, or any roots but the calibration's)
    is refused before the master key is read or any folder is made, so no loop analysis or gate runner finds the
    candidates' records by run id; other experiments run under any roots."""
    assert C.ROOTS == runner.Roots(raw=REPO_ROOT / "results" / "raw" / "c5-calibration", committed=C.OUT / "loops")
    cfg = config.load_config(C.CONFIG)
    assert {s.experiment for s in cfg.loops} == set(runner.SEPARATE_ROOTS) == {"m1-c5-calibration"}
    rts = roots(tmp_path)
    with pytest.raises(runner.RunRefused, match="its own roots"):  # no data given: the master key would be read next
        runner.main(["run", "--config", str(C.CONFIG), "--run-id", "x1", "--fake-sandbox"], roots=rts)
    with pytest.raises(runner.RunRefused, match="its own roots"):
        runner.Session(cfg, "x1", runner.Options(fake_sandbox=True), rts).run()
    assert not rts.raw.exists() and not rts.committed.exists()
    for other in (runner.Roots(), replace(C.ROOTS, raw=runner.RAW_ROOT),
                  replace(C.ROOTS, committed=runner.COMMITTED_ROOT)):
        with pytest.raises(runner.RunRefused):
            runner.refuse_shared_roots(list(cfg.loops), other)
    runner.refuse_shared_roots(list(cfg.loops), C.ROOTS)
    runner.refuse_shared_roots(list(config.load_config(C.BASE_CONFIG).loops), rts)


# the targets ----------------------------------------------------------------------------------------------------------
def test_the_targets_pool_as_loop_summary_pools_them(tmp_path):
    plan = _plan(tmp_path)
    loops = _calibration_run(tmp_path, plan)
    units = [C.unit_row(tmp_path / "cal" / "raw" / "cal1" / "loops" / config.LoopSpec.from_json(spec).loop_id)
             for spec, *_ in loops]
    assert sum(sum(u["edits"]["null"]) for u in units) == len(plan.grid)  # one null edit per scale
    s = LS.summarise(["cal1"], raw_root=tmp_path / "cal" / "raw", committed_root=tmp_path / "cal" / "committed",
                     ref_root=tmp_path / "ref-hpo")
    for row in C.per_scale(units, plan):
        for sub in C.SUBSETS:
            want = next(p for p in s["calibration"]["pooled"] if p["proposer_label"] == row["label"] and
                        p["subset"] == sub)
            assert {t: want[t] for t in C.TARGETS} == row[sub], (row["label"], sub)
        assert row["no_null"]["edits"] == row["all"]["edits"] - 1 and row["no_null"]["null_edits"] == 0
    for r in (plan.luna, plan.draft):  # recomputed from the raw records: equal to loop_summary's summary.json
        got = C.reference_targets(r, plan, recompute=True)["recomputed"]
        assert got["status"] == "matches summary.json" and got["loops"] == 2 and got["max_rel_diff"] == 0.0
    absent = C.reference_targets(plan.luna, replace(plan, reference_raw=tmp_path / "none"), recompute=True)
    assert absent["recomputed"]["status"] == "raw records absent"


def test_a_recomputed_reference_that_differs_is_refused(tmp_path):
    plan = _plan(tmp_path)
    path = tmp_path / "ref" / "committed" / "syn-luna" / "summary.json"
    s = records.read_json(path)
    for p in s["calibration"]["pooled"]:
        if p["proposer_label"] == "luna-flex" and p["subset"] == "no_null":
            p["dT_common"]["mean"] += 1e-6
    path.write_text(json.dumps(s), encoding="utf-8")
    C.reference_targets(plan.luna, plan)  # the pre-stated medians still match
    with pytest.raises(C.CalibrationRefused):
        C.reference_targets(plan.luna, plan, recompute=True)


# the guard ----------------------------------------------------------------------------------------------------------
def test_the_guard_refuses_every_estimand_and_score():
    for k in ("E1", "E1_SU", "E2_err_SU", "E6", "A_K", "S_K", "O_K", "AK", "V_ll", "V2_ll", "T_ll", "TR_ll", "T_0",
              "V_K", "T_K", "R_ref", "dV", "dV2", "dT_full", "vgain", "vgain_SU", "optimism", "adaptivity_SU",
              "tailoring", "selection", "shadow_ll", "feedback_value", "final_incumbent", "auc", "fpr"):
        assert C.forbidden(k), k
        with pytest.raises(C.ForbiddenQuantity):
            C.guard({"a": [{"b": {k: 1.0}}]})
    for k in (*C.RECORD_FIELDS, *C.LOOP_FIELDS, *C.SPEC_FIELDS, *C.TARGETS, "accepted_no_null", "m_rows", "scale",
              "log_distance_sd", "corr_distance", "chosen_scale", "tie_ratio", "shadow_R", "K"):
        assert not C.forbidden(k), k
    assert not {"V_ll", "V2_ll", "T_ll", "TR_ll", "dV", "dT_full", "label", "shadow_ll", "incumbent_after",
                "feedback_value"} & set(C.RECORD_FIELDS)
    rec = {"a": 3, "status": "valid", "V_ll": 0.5, "T_ll": 0.4, "dV": 0.01, "sd_dV": 0.1, "corr_v_parent": 0.9}
    assert set(C.project(rec, C.RECORD_FIELDS)) == set(C.RECORD_FIELDS) and "V_ll" not in C.project(rec,
                                                                                                  C.RECORD_FIELDS)


def _poison(raw: Path) -> int:
    """Every field of every record that the guard's projections drop becomes a string; loop.json likewise."""
    keep = set(C.RECORD_FIELDS) | {"run_id", "loop_id", "proposer_kind", "proposer_label", "eval_mode", "namespace",
                                   "instance_id", "card_hash", "draw", "n_val", "arm", "disclosure", "K", "rule"}
    n = 0
    for p in raw.rglob("proposals.jsonl"):
        recs = records.read_jsonl(p)
        for r in recs:
            for k in r:
                if k not in keep:
                    r[k] = "poison"
                    n += 1
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    for p in raw.rglob("loop.json"):
        info = records.read_json(p)
        p.write_text(json.dumps({k: (v if k in C.LOOP_FIELDS else "poison") for k, v in info.items()}),
                     encoding="utf-8")
    return n


def test_the_outputs_never_depend_on_a_score(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    _calibration_run(tmp_path, plan)
    first = C.summarize("cal1", plan)
    units = C.read_units("cal1", plan)
    md = (tmp_path / "out" / "cal1" / "summary.md").read_text(encoding="utf-8")
    for p in (tmp_path / "out" / "cal1").iterdir():
        p.unlink()
    assert _poison(tmp_path / "cal" / "raw") > 1000 and _poison(tmp_path / "ref" / "raw") > 1000

    def boom(*a, **k):
        raise AssertionError("the calibration called the decomposition code")

    for mod, names in ((LS, ("loop_row", "summarise", "estimand_groups", "calibration", "load_run")),
                       (LR, [n for n in dir(LR) if callable(getattr(LR, n)) and not n.startswith("_")
                             and getattr(getattr(LR, n), "__module__", None) == LR.__name__]),
                       (rules, ("read_at_K",))):
        for n in names:
            monkeypatch.setattr(mod, n, boom)
    again = C.summarize("cal1", plan)
    assert C.read_units("cal1", plan) == units
    for k in ("per_scale", "choice", "units", "references", "complete", "failed_attempts", "plan"):
        assert again[k] == first[k], k
    assert (tmp_path / "out" / "cal1" / "summary.md").read_text(encoding="utf-8") == md
    for path in (tmp_path / "out" / "cal1" / "meta.json", tmp_path / "out" / "cal1" / "units.jsonl"):
        objs = records.read_jsonl(path) if path.suffix == ".jsonl" else [records.read_json(path)]
        for o in objs:
            C.guard(o)
    assert first["choice"]["chosen_scale"] in plan.grid and first["dry_run"]


# the rule -------------------------------------------------------------------------------------------------------------
def _row(scale: float, sd: float | None, corr: float | None, done: int = 8) -> dict:
    t = {"edits": 800, "acceptance_rate": 0.4, "null_edits": 0,
         "corr_v_parent": {"n": 800, "mean": corr, "q25": corr, "median": corr, "q75": corr},
         "sd_dV_over_sigma0": {"n": 800, "mean": sd, "q25": sd, "median": sd, "q75": sd},
         "dT_common": {"n": 800, "mean": 0.0, "q25": 0.0, "median": 0.0, "q75": 0.0}}
    return {"scale": scale, "label": C.label(scale), "loops": 8, "loops_done": done, "all": t, "no_null": t}


def test_the_rule():
    luna = C.LUNA  # sd 0.009554, corr 0.99995
    rows = [_row(0.3, 0.2, 0.95), _row(0.1, 0.05, 0.99), _row(0.03, 0.012, 0.9999), _row(0.01, 0.0085, 0.999),
            _row(0.003, 0.003, 0.99999)]
    ch = C.choose(rows, luna)
    d = {c["scale"]: c for c in ch["candidates"]}
    assert d[0.01]["log_distance_sd"] == pytest.approx(abs(math.log(0.0085 / luna.sd)))
    # tied: 0.012 is off luna's by a factor 1.256, at most 1.25 times the best's 1.124 (its distance is at most the
    # smallest + ln 1.25), though its distance is more than 1.25 times the smallest: the rule is additive in log
    assert [s for s, c in d.items() if c["tied"]] == [0.03, 0.01]
    assert d[0.03]["log_distance_sd"] <= d[0.01]["log_distance_sd"] + math.log(C.TIE_RATIO)
    assert d[0.03]["log_distance_sd"] > C.TIE_RATIO * d[0.01]["log_distance_sd"]
    assert ch["chosen_scale"] == 0.03 and ch["closer_than_draft"]  # its corr_v_parent is closer to luna's
    # the match: 0.012 is off by 1.256 (at most 2), 1 − 0.9999 by 2.09 (at most 4)
    assert ch["match"] == {"sd_factor": pytest.approx(0.012 / luna.sd), "sd_factor_max": 2.0,
                           "one_minus_corr_factor": pytest.approx(1e-4 / (1 - luna.corr)),
                           "one_minus_corr_factor_max": 4.0, "matched": True}
    for sd, corr, ok in ((luna.sd * 1.99, luna.corr, True), (luna.sd / 2.01, luna.corr, False),
                         (luna.sd, 1 - (1 - luna.corr) * 3.99, True), (luna.sd, 1 - (1 - luna.corr) / 4.01, False),
                         (luna.sd, 0.999, False), (luna.sd, 1.0, False), (0.0, luna.corr, False)):
        assert C.match_to_luna(sd, corr, luna)["matched"] is ok, (sd, corr)
    assert C.choose([_row(0.3, 0.2, 0.95)], luna)["match"]["matched"] is False  # the closest is not a match
    rows[2] = _row(0.03, 0.012, 0.999)  # tied on corr too: the larger scale
    assert C.choose(rows, luna)["chosen_scale"] == 0.03
    rows[2] = _row(0.03, 0.02, 0.99995)  # outside the tie: the closest sd wins whatever its corr
    assert C.choose(rows, luna)["chosen_scale"] == 0.01
    rows[3] = _row(0.01, 0.0, 0.99995)  # a zero median is not eligible
    ch = C.choose(rows, luna)
    assert not {c["scale"]: c for c in ch["candidates"]}[0.01]["eligible"] and ch["chosen_scale"] == 0.03
    rows[0] = _row(0.3, 0.2, 0.95, done=7)  # a loop not done: nothing is chosen
    ch = C.choose(rows, luna)
    assert not ch["complete"] and ch["chosen_scale"] is None and ch["match"] is None
    C.guard(ch)


# resumability and the runner ------------------------------------------------------------------------------------------
def test_a_rerun_appends_only_the_units_it_lacks(tmp_path):
    plan = _plan(tmp_path)
    lid = f"pilot-test-binary-d1-n200-F1-D1-K12-{C.label(0.01)}"
    loops = _calibration_run(tmp_path, plan, skip=(lid,))
    m = C.summarize("cal1", plan)
    assert m["units"] == {"done": 3, "expected": 4} and not m["complete"] and m["choice"]["chosen_scale"] is None
    assert "No scale is chosen yet" in (tmp_path / "out" / "cal1" / "summary.md").read_text(encoding="utf-8")
    spec, recs, arrays, info = next(x for x in loops if config.LoopSpec.from_json(x[0]).loop_id == lid)
    (tmp_path / "cal" / "raw" / "cal1" / "loops" / lid / "loop.json").write_text(json.dumps(info), encoding="utf-8")
    assert C.collect("cal1", plan) == [lid] and C.collect("cal1", plan) == []
    m = C.summarize("cal1", plan, session={"started_utc": "s"})
    assert m["complete"] and m["choice"]["chosen_scale"] in plan.grid and len(m["sessions"]) == 1
    assert sorted(u["loop_id"] for u in C.read_units("cal1", plan)) == sorted(
        config.LoopSpec.from_json(x[0]).loop_id for x in loops)


def test_a_real_run_is_labelled_as_one_and_proposes_only_a_match(tmp_path):
    """A runner meta of the real sandbox with a key that is not the public test key is not a dry run: the summary
    proposes the pick only if it matches luna by the pre-stated criterion, and otherwise names it the closest scale
    and says row 32's alternative applies. The public test key is a dry run even on the real sandbox."""
    plan = _plan(tmp_path)
    _calibration_run(tmp_path, plan)
    path = tmp_path / "cal" / "committed" / "cal1" / "meta.json"
    rm = records.read_json(path)
    rm["start"].update(evaluator="sandbox", key_fingerprint="0" * 16)
    assert rm["start"]["key_fingerprint"] != fingerprint(PUBLIC_TEST_KEY)
    path.write_text(json.dumps(rm), encoding="utf-8")
    m = C.summarize("cal1", plan)
    md = (tmp_path / "out" / "cal1" / "summary.md").read_text(encoding="utf-8")
    assert not m["dry_run"] and m["choice"]["chosen_scale"] in plan.grid
    assert m["runner"]["start"]["evaluator"] == "sandbox" and "DRY RUN" not in md and "this dry run" not in md
    assert ("**Proposed scale: " in md) is m["choice"]["match"]["matched"]
    for matched in (True, False):
        text = C.render({**m, "choice": {**m["choice"], "match": {**m["choice"]["match"], "matched": matched}}})
        assert ("**Proposed scale: " in text) is matched and ("Closest scale, not a match" in text) is not matched
        assert ("Row 32's alternative then applies" in text) is not matched
    rm["start"]["key_fingerprint"] = fingerprint(PUBLIC_TEST_KEY)
    path.write_text(json.dumps(rm), encoding="utf-8")
    m = C.summarize("cal1", plan)
    md = (tmp_path / "out" / "cal1" / "summary.md").read_text(encoding="utf-8")
    assert m["dry_run"] and "DRY RUN" in md and "Proposed scale" not in md and "Row 32's alternative" not in md


def test_a_dry_run_through_the_runner_on_the_fake_sandbox(tmp_path, loop_data):
    """The runner on the test data (public test key, fake sandbox): two scales on one cell, K = 2. The session writes
    the units, summary.md and meta.json (labelled a dry run) and keeps the draw's stream (the runner's
    --keep-streams), and a second session adds nothing; with ``keep_streams`` False a finished run deletes it."""
    grid, draws = (0.1, 0.01), (0,)
    luna, draft = _references(tmp_path / "ref", draws)
    cfg = _config(tmp_path / "cal.json", grid, draws, K=2, max_attempts=4, shadow_R=10, loops_in_flight=1)
    plan = C.Plan(config=cfg, base_config=None, grid=grid, instances=("test-binary",), draws=draws, n_val=200, K=2,
                  out=tmp_path / "out", roots=roots(tmp_path / "rt"), luna=luna, draft=draft,
                  reference_raw=tmp_path / "ref" / "raw", reference_committed=tmp_path / "ref" / "committed")
    m = C.run("dry1", plan, data=loop_data, fake_sandbox=True)
    assert m["complete"] and m["units"] == {"done": 2, "expected": 2} and m["dry_run"]
    assert m["runner"]["start"]["evaluator"] == "fake-sandbox" and m["choice"]["chosen_scale"] in grid
    released = records.read_json(tmp_path / "rt" / "committed" / "dry1" / "meta.json")["final"]["streams_released"]
    assert released and not any(r["deleted"] for r in released) and m["sessions"][0]["keep_streams"] is True
    assert m["references"]["luna"]["recomputed"]["status"] == "matches summary.json"
    units = C.read_units("dry1", plan)
    assert {u["scale"] for u in units} == set(grid) and all(len(u["edits"]["null"]) == 2 for u in units)
    md = (tmp_path / "out" / "dry1" / "summary.md").read_text(encoding="utf-8")
    assert "DRY RUN" in md and "The rule's pick on this dry run" in md and "Proposed scale" not in md
    for o in [records.read_json(tmp_path / "out" / "dry1" / "meta.json"), *units]:
        C.guard(o)
    raw = tmp_path / "rt" / "raw" / "dry1" / "loops"
    assert sorted(p.name for p in raw.iterdir()) == sorted(f"pilot-test-binary-d0-n200-F1-D1-K2-{C.label(s)}"
                                                           for s in grid)
    for d in raw.iterdir():  # the loops ran at their scale
        recs = records.read_jsonl(d / "proposals.jsonl")
        assert all(f" scale {format(u['scale'], 'g')} " in r["summary"] for r in recs[1:]
                   for u in units if u["loop_id"] == d.name)
    m2 = C.run("dry1", plan, data=loop_data, fake_sandbox=True)
    assert C.read_units("dry1", plan) == units and len(m2["sessions"]) == 2 and m2["sessions"][1]["units_added"] == 0
    assert m2["per_scale"] == m["per_scale"] and m2["choice"] == m["choice"]
    m3 = C.run("dry2", plan, data=loop_data, fake_sandbox=True, keep_streams=False)
    released = records.read_json(tmp_path / "rt" / "committed" / "dry2" / "meta.json")["final"]["streams_released"]
    assert m3["complete"] and released and all(r["deleted"] for r in released)
    assert m3["sessions"][0]["keep_streams"] is False
    records.close_jsonl()
