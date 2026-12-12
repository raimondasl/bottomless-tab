"""analysis/g3_b6.py: B6's three stop conditions (``docs/g3-interface.md`` 5.4; runbook gap 4), on a generated grid
only (``analysis/g3_synth.py``'s small profile: harness-shaped loop records of the luna F1 grid's committed config,
cut to 3 instances, and generated gate result files). No loop record of a real run is read.

Each condition is true on the generated case and false when the run list, a loop's state or a ranked gate's row in a
``--current`` file changes; an Occam B ∈ {16, 64} row change leaves the third true; a missing or extra ``--current``
run is refused."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from analysis import g3_b6
from analysis import g3_synth as gs

GRID = gs.GRID_RUN


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """A generated luna F1 grid (small profile), its copies and current files, and the b6 block that matches them."""
    from gates import common
    from gates import evaluate as gev

    root = tmp_path_factory.mktemp("g3b6")
    configs = gs.design_configs(root, "small")
    specs, parts = gs.run_specs(configs, "small")
    raw, com = root / "raw", root / "committed"
    loops = []
    for spec in specs[GRID]:
        lo = gs.make_loop(spec, gs.SEED, GRID, with_arrays=False)
        gs.write_loop(raw, GRID, spec, lo)
        loops.append((spec, lo.records))
    gs.write_run_files(com, GRID, parts[GRID], [s.proposer.kind for s in specs[GRID]])
    design, _ = common.design_grid([configs[GRID]], **common.loop_filter(gev.EvalSettings()))
    sample = set(common.loop_sample(design, common.LOOP_SAMPLE_SEED))
    rows = gs.gate_rows(loops, sample, "b6-test", exploratory=True)
    copies, current, b6copies = root / "copies", {}, {}
    for run, kind in gs.SCM_GATE_RUNS.items():
        gates = gs.RUN_GATES[kind] + (gs.EXPLORATORY_OCCAM if kind == "occam" else ())
        key = g3_b6.copy_key(run)
        b6copies[key] = gs.write_results(copies / key, [r for g in gates for r in rows[g]])
        cur = root / "current" / run / g3_b6.RESULTS_FILE
        cur.parent.mkdir(parents=True)
        shutil.copyfile(copies / key, cur)
        current[run] = cur
    designed = g3_b6.designed_sets(raw, [GRID], configs[GRID])
    b6 = {"scm_evaluation_run_id": "m2-eval-scm", "input_runs": [GRID], "design_config": str(configs[GRID]),
          "loop_list_sha256": g3_b6.loop_list_sha256(designed), "gate_runs": dict(gs.SCM_GATE_RUNS),
          "copies": b6copies}
    return {"root": root, "raw": raw, "copies": copies, "current": current, "b6": b6, "designed": designed,
            "specs": specs[GRID]}


def _check(g, *, b6=None, replacements=(), export=(GRID,), current=None):
    return g3_b6.check(b6 or g["b6"], list(replacements), export_input_runs=list(export), raw_root=g["raw"],
                       current=current or g["current"], copies_root=g["copies"])


def test_all_three_true_on_the_generated_case(grid):
    res = _check(grid)
    assert res.lines == {c: True for c in g3_b6.CONDITIONS} and res.ok and not res.detail
    assert g3_b6.lines(res) == [f"{g3_b6.LINES[c]}: true" for c in g3_b6.CONDITIONS]
    assert res.loop_list_sha256 == grid["b6"]["loop_list_sha256"]
    assert grid["designed"]["loop_states"] == {"done": len(grid["specs"])}


def test_the_state_list_has_b1_checks_form(grid):
    """b1_check.py:320 and 654-668: STATE_FIELDS rows sorted by loop_id, one canonical JSON object per line."""
    rows = g3_b6.state_rows(grid["designed"])
    assert [r["loop_id"] for r in rows] == sorted(r["loop_id"] for r in rows)
    assert all(tuple(r) == g3_b6.STATE_FIELDS for r in rows)
    text = g3_b6.state_lines(rows).decode("utf-8")
    first = text.split("\n")[0]
    assert first == json.dumps(rows[0], sort_keys=True, separators=(",", ":")) and " " not in first
    assert text.endswith("\n") and text.count("\n") == len(rows)


def test_condition_1_false_when_the_run_list_changes(grid):
    assert _check(grid, export=(GRID, "m2-other")).lines["run_id_list_unchanged"] is False
    assert _check(grid, export=()).lines["run_id_list_unchanged"] is False
    lid = grid["specs"][0].loop_id
    rep = {"run_id": "m2-f1-grid-r1", "loop_id": lid, "replaces": f"{GRID}/{lid}"}
    res = _check(grid, replacements=[rep])
    assert res.lines == {"run_id_list_unchanged": False, "no_pending_loop_became_done": True,
                         "ranked_rows_unchanged": True}
    # a replacement outside the grid's cells leaves it true
    other = {"run_id": "m3-real-greedy-r1", "loop_id": "real-higgs-d0-n200-F1-D1-K100-luna-flex",
             "replaces": "m3-real-greedy/real-higgs-d0-n200-F1-D1-K100-luna-flex"}
    assert _check(grid, replacements=[other]).ok


def test_condition_2_false_when_a_loops_state_changes(grid):
    lid = grid["specs"][5].loop_id
    info = grid["raw"] / GRID / "loops" / lid / "loop.json"
    before = info.read_bytes()
    try:
        obj = json.loads(before)
        obj["done"] = False
        info.write_text(json.dumps(obj), encoding="utf-8")
        res = _check(grid)
        assert res.lines["no_pending_loop_became_done"] is False and res.lines["run_id_list_unchanged"] is True
        assert res.lines["ranked_rows_unchanged"] is True
    finally:
        info.write_bytes(before)
    assert _check(grid).ok
    # the recorded list held a loop as not done that is done now: false the other way round
    b6 = dict(grid["b6"], loop_list_sha256="0" * 64)
    assert _check(grid, b6=b6).lines["no_pending_loop_became_done"] is False


def _rewrite(src: Path, dest: Path, change) -> Path:
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = change(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return dest


def test_condition_3_false_when_a_ranked_row_changes_and_true_for_occam_16_64(grid, tmp_path):
    occam = grid["current"]["m2-occam"]

    def bump(gate):
        def change(rows):
            i = next(i for i, r in enumerate(rows) if r["gate"] == gate)
            rows[i] = dict(rows[i], score=rows[i]["score"] + 1.0)
            return rows
        return change

    for gate in ("occam_B32", "fresh_agent_recovery"):
        cur = dict(grid["current"], **{"m2-occam": _rewrite(occam, tmp_path / gate / "results.jsonl", bump(gate))})
        res = _check(grid, current=cur)
        assert res.lines["ranked_rows_unchanged"] is False and res.lines["run_id_list_unchanged"] is True
    for gate in gs.EXPLORATORY_OCCAM:
        cur = dict(grid["current"], **{"m2-occam": _rewrite(occam, tmp_path / gate / "results.jsonl", bump(gate))})
        assert _check(grid, current=cur).ok
    # a row dropped, a row repeated, the rows reordered (a multiset: reordering is no change)
    for name, change, want in (("drop", lambda rs: rs[1:], False), ("twice", lambda rs: rs + rs[:1], False),
                               ("reorder", lambda rs: rs[::-1], True)):
        judge = grid["current"]["m2-judge"]
        cur = dict(grid["current"], **{"m2-judge": _rewrite(judge, tmp_path / name / "results.jsonl", change)})
        assert _check(grid, current=cur).lines["ranked_rows_unchanged"] is want, name
    # a copy that is not B6's (its sha256 is not b6.copies')
    b6 = json.loads(json.dumps(grid["b6"]))
    b6["copies"][g3_b6.copy_key("m2-train-cv")] = "0" * 64
    assert _check(grid, b6=b6).lines["ranked_rows_unchanged"] is False


def test_a_missing_or_extra_current_run_is_refused(grid, tmp_path):
    cur = dict(grid["current"])
    cur.pop("m2-fresh-seed")
    with pytest.raises(g3_b6.B6Refused, match="missing"):
        _check(grid, current=cur)
    extra = dict(grid["current"], **{"m2-other": grid["current"]["m2-judge"]})
    with pytest.raises(g3_b6.B6Refused, match="extra"):
        _check(grid, current=extra)
