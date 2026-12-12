"""analysis/g1_budget.py: measured cost per loop, M1's remainder and the phase totals."""

from __future__ import annotations

import json

import pytest

from analysis import diag_proposers as dp
from analysis import g1_budget as gb
from analysis import m1_budget_order as mbo


def _loop(i, n, usd, done=True, model="gpt-6-luna", tier="flex"):
    return {"loop_id": f"l{i}", "n_val": n, "done": done, "model_requested": model, "tier": tier,
            "cost_usd_list": usd, "cost_usd_billed_est": usd * 0.9, "n_calls": 110}


COSTS = {dp.PRIMARY: {"usd_per_loop_list": "0.1", "usd_per_loop_billed_est": "0.1"},
         dp.SECOND: {"usd_per_loop_list": "3.0", "usd_per_loop_billed_est": "2.0"},
         dp.FRONTIER: {"usd_per_loop_list": "2.0", "usd_per_loop_billed_est": "2.0"}}


def test_primary_loops_filter():
    rows = [_loop(1, 200, 0.1), _loop(2, 200, 0.2, done=False), _loop(3, 200, 5.0, model="GLM"),
            _loop(4, 2000, 0.3, tier="default")]
    done, not_done = gb.primary_loops(rows)
    assert [r["loop_id"] for r in done] == ["l1"] and not_done == ["l2"]


def test_measured_by_n():
    m = gb.measured([_loop(1, 200, 0.1), _loop(2, 200, 0.3), _loop(3, 2000, 0.2)])
    assert m["pooled"]["list_mean"] == pytest.approx(0.2)
    assert m["by_n"][200]["list_mean"] == pytest.approx(0.2) and m["by_n"][2000]["loops"] == 1
    lo, hi = m["pooled"]["list_ci95"]
    assert 0.1 <= lo <= hi <= 0.3


def test_phases_use_measured_primary_and_m1_remainder():
    meas = gb.measured([_loop(1, 200, 0.2), _loop(2, 200, 0.2)])
    ph = gb.phases(COSTS, meas, recorded_m1=5.0, pilot_left=30, compute_zero=True)
    # M1: recorded 5 + 30 x 0.2 + 6 GLM x 3 + 2 sol x 2
    assert ph["M1"]["list"] == pytest.approx((5.0 + 6.0 + 18.0 + 4.0,) * 2)
    m2_grid = sum(n for ms, _, v, n in dp.GRID if ms == "M2" and v == dp.PRIMARY) * 0.2
    m2_other = sum(lo for k, (lo, _) in mbo.OTHER["M2"].items() if k != "compute")
    assert ph["M2"]["list"][0] == pytest.approx(m2_grid + m2_other)
    with_compute = gb.phases(COSTS, meas, 5.0, 30, compute_zero=False)
    assert with_compute["M2"]["list"][1] - ph["M2"]["list"][1] == pytest.approx(mbo.OTHER["M2"]["compute"][1])
    assert ph["MVP"]["list"][0] == pytest.approx(sum(ph[m]["list"][0] for m in ("M0", "M1", "M2", "M3", "M4")))


# quiet attempts only (--contention) -----------------------------------------------------------------------------------
def _call(loop, a, i, lst, typ="call"):
    return {"type": typ, "call_id": f"{loop}/a{a}/{i}", "loop_id": loop, "a": a, "try": i, "cost_usd_list": lst,
            "cost_usd": 0.8 * lst, "model_returned": "gpt-6-luna"}


def _write_ledger(root, run, calls):
    d = root / run
    d.mkdir(parents=True, exist_ok=True)
    (d / "ledger.jsonl").write_text("".join(json.dumps(c) + "\n" for c in calls), encoding="utf-8")


# (loop, a, n, outcome, share or exclusion, list $ or None for no ledger call); classes: quiet 6, low 1, busy 1, unknown 1
QUIET_ATTEMPTS = [("l1", 1, 200, "valid", 0.0, 0.010), ("l1", 2, 200, "predict_timeout", 0.7, 0.020),
                  ("l1", 3, 200, "valid", 0.3, 0.010), ("l1", 4, 200, "no_code", "no-container", 0.004),
                  ("l2", 1, 2000, "valid", 0.0, 0.030), ("l2", 2, 2000, "valid", 0.0, 0.030),
                  ("l2", 3, 2000, "valid", "before-coverage", 0.030), ("l2", 4, 2000, "valid", 0.0, None),
                  ("l2", 5, 2000, "valid", 0.0, 0.030), ("l9", 1, 200, "valid", 0.0, 1.0)]  # l9: not a finished loop


def _quiet_rows() -> list[dict]:
    from contention_fixtures import BEFORE_COVERAGE, NO_CONTAINER, att

    ex = {"no-container": NO_CONTAINER, "before-coverage": BEFORE_COVERAGE}
    return [att(lp, a, outcome=o, n=n, share=None if s in ex else s, excluded=ex.get(s))
            for lp, a, n, o, s, _ in QUIET_ATTEMPTS]


def _acost() -> dict:
    return {(lp, a): {"list": c, "billed": 0.8 * c, "calls": 1} for lp, a, _, _, _, c in QUIET_ATTEMPTS if c is not None}


def test_attempt_costs_sum_every_call_of_an_attempt_once(tmp_path):
    _write_ledger(tmp_path, "r1", [{"type": "run", "run_id": "r1"}, _call("L1", 1, 0, 0.01), _call("L1", 1, 0, 9.0),
                                   _call("L1", 2, 0, 0.0, "call_failed"), _call("L1", 2, 1, 0.02),
                                   _call("L2", 1, 0, 0.03, "call_unknown")])
    # another run with the same loop ids (as pilot-luna-20261009 and pilot-luna-20261010): never added in
    _write_ledger(tmp_path, "r0", [{"type": "run", "run_id": "r0"}, _call("L1", 1, 5, 7.0), _call("L1", 2, 5, 7.0)])
    acost = gb.attempt_costs(tmp_path, "r1")
    assert acost[("L1", 1)] == pytest.approx({"list": 0.01, "billed": 0.008, "calls": 1})  # a repeated call id: once
    assert acost[("L1", 2)] == pytest.approx({"list": 0.02, "billed": 0.016, "calls": 2})
    assert acost[("L2", 1)] == pytest.approx({"list": 0.03, "billed": 0.024, "calls": 1})
    assert set(acost) == {("L1", 1), ("L1", 2), ("L2", 1)}
    assert gb.attempt_costs(tmp_path, "r0")[("L1", 1)] == pytest.approx({"list": 7.0, "billed": 5.6, "calls": 1})


def test_the_record_must_be_of_the_finished_loops_run():
    """The record names its pilot run, and every finished primary loop read is of it; else refused."""
    from analysis import contention_rules as cr

    def rec(meta: dict) -> cr.Record:
        return cr.Record(cr.REPO_ROOT / "x" / "attempts.csv", "0" * 64, [], meta)
    done = [{**_loop(1, 200, 0.1), "run_id": "r1"}, {**_loop(2, 2000, 0.1), "run_id": "r1"}]
    assert gb.contention_run(rec({"pilot_run": "r1"}), done) == "r1"
    with pytest.raises(SystemExit, match="is a record of r0, but the finished primary loops read are of r1"):
        gb.contention_run(rec({"pilot_run": "r0"}), done)
    with pytest.raises(SystemExit, match="pass r1's loops.jsonl alone"):
        gb.contention_run(rec({"pilot_run": "r1"}), done + [{**_loop(1, 200, 0.1), "run_id": "r0"}])
    with pytest.raises(SystemExit, match="no meta.json naming its pilot run"):
        gb.contention_run(rec({}), done)
    with pytest.raises(SystemExit, match="of no run"):
        gb.contention_run(rec({"pilot_run": "r1"}), [])


def test_quiet_costs_by_hand():
    from analysis import contention_rules as cr
    from contention_fixtures import csv_text

    rows = cr.parse_rows(csv_text(_quiet_rows()))
    done = [_loop(1, 200, 0.1), _loop(2, 2000, 0.2), _loop(3, 200, 0.3)]
    q = gb.quiet_costs(rows, done, _acost())
    assert (q["loops"], q["rows"], q["rows_of_other_loops"], q["done_loops_not_in_record"]) == (3, 10, 1, ["l3"])
    assert q["classes"] == {"quiet": 6, "low": 1, "busy": 1, "unknown": 1}
    s = q["sets"]["quiet"]  # l1 a1, a4; l2 a1, a2, a4 (no ledger call), a5; one failure (l1 a4)
    assert (s["attempts"], s["loops"], s["failed"], s["unpriced"]) == (6, 2, 1, 1)
    assert s["attempts_per_loop"] == pytest.approx(120.0) and s["capped"] is False
    assert s["list_per_attempt"] == pytest.approx(0.104 / 5) and s["billed_per_attempt"] == pytest.approx(0.8 * 0.104 / 5)
    assert s["list_per_loop"] == pytest.approx(120.0 * 0.104 / 5) and s["billed_per_loop"] == pytest.approx(
        0.8 * 120.0 * 0.104 / 5)
    nb = q["sets"]["not_busy"]  # + l1 a3
    assert (nb["attempts"], nb["failed"]) == (7, 1) and nb["list_per_loop"] == pytest.approx(100 / (6 / 7) * 0.114 / 6)
    cov = q["sets"]["covered"]  # every attempt of l1 and l2, any exposure
    assert (cov["attempts"], cov["failed"]) == (9, 2) and cov["list_per_loop"] == pytest.approx(100 / (7 / 9) * 0.164 / 8)
    n200, n2000 = q["quiet_by_n"][200], q["quiet_by_n"][2000]
    assert n200["attempts_per_loop"] == 150 and n200["capped"] is True and n200["list_per_loop"] == pytest.approx(150 * 0.007)
    assert n2000["attempts_per_loop"] == pytest.approx(100.0) and n2000["list_per_loop"] == pytest.approx(3.0)
    assert gb.cost_stat([], {}) == {"attempts": 0, "loops": 0, "list_per_loop": None, "billed_per_loop": None}


def test_quiet_phases_put_each_reestimate_in_place_of_the_measured_cost():
    from analysis import contention_rules as cr
    from contention_fixtures import csv_text

    q = gb.quiet_costs(cr.parse_rows(csv_text(_quiet_rows())), [_loop(1, 200, 0.1), _loop(2, 2000, 0.2)], _acost())
    qph = gb.quiet_phases(COSTS, q, recorded_m1=5.0, pilot_left=0)
    assert set(qph) == {"covered", "quiet", "not_busy"}
    per = q["sets"]["quiet"]["list_per_loop"]
    m2_grid = sum(n for ms, _, v, n in dp.GRID if ms == "M2" and v == dp.PRIMARY) * per
    m2_other = sum(lo for k, (lo, _) in mbo.OTHER["M2"].items() if k != "compute")
    assert qph["quiet"]["zero"]["M2"]["list"][0] == pytest.approx(m2_grid + m2_other)
    assert qph["quiet"]["plan"]["M2"]["list"][1] - qph["quiet"]["zero"]["M2"]["list"][1] == pytest.approx(
        mbo.OTHER["M2"]["compute"][1])
    meas = {"pooled": {"list_mean": per, "billed_mean": q["sets"]["quiet"]["billed_per_loop"]}}
    assert qph["quiet"]["zero"] == gb.phases(COSTS, meas, 5.0, 0, compute_zero=True)


def test_the_quiet_section_renders_the_sets_and_the_phases():
    from analysis import contention_rules as cr
    from contention_fixtures import csv_text

    q = gb.quiet_costs(cr.parse_rows(csv_text(_quiet_rows())), [_loop(1, 200, 0.1), _loop(2, 2000, 0.2)], _acost())
    qph = gb.quiet_phases(COSTS, q, 5.0, 0)
    meas = gb.measured([_loop(1, 200, 0.1), _loop(2, 2000, 0.2)])
    ph_plan, ph_zero = (gb.phases(COSTS, meas, 5.0, 0, compute_zero=z) for z in (False, True))
    rec = {"path": "results/contention/c/attempts.csv", "sha256": "cd" * 32, "coverage_end_utc": "2026-10-12T18:08Z",
           "csv_matches_meta": True}
    t = "\n".join(gb.quiet_section(q, qph, meas, ph_plan, ph_zero, rec))
    assert t.startswith("## Quiet attempts only: the primary's cost per loop without Claude's load (sensitivity)")
    assert "(SHA256 cdcdcdcdcdcd, coverage to 2026-10-12T18:08Z)" in t and "differs" not in t
    assert "| quiet: no overlap | 6 | 2 | 1/6 = 0.167 | 120.0 | $0.02080 | $2.4960 | $1.9968 | 1 |" in t
    assert "| quiet, n = 200 | 2 | 1 | 1/2 = 0.500 | 150.0 (capped) |" in t
    assert ("| phase | measured | every attempt in the record (any exposure) | quiet: no overlap | not busy: share "
            "below 0.5 (sensitivity) | cap |") in t
    assert (f"| M2 | {gb.rng(ph_zero['M2']['list'])} | {gb.rng(qph['covered']['zero']['M2']['list'])} | "
            f"{gb.rng(qph['quiet']['zero']['M2']['list'])} | ") in t
    assert "quiet 6, some overlap below 0.5 1, busy 1, exposure unknown (in no reading) 1; rows of other loops 1." in t
    assert ("(a reply that failed before training: counting these as quiet is the researcher's decision "
            "(decisions.md, 2026-10-12 (night), decision 2));") in t  # the zero-exposure quiet class, decided
    assert "not yet decided" not in t and "Claude's proposal" not in t


def test_main_adds_the_section_only_with_the_option(tmp_path):
    """End to end on a synthetic ledger and record: without --contention nothing of it appears; with it, summary.md
    is the same text plus the section (before Inputs) and the record's row in Inputs."""
    from contention_fixtures import write_record
    from harness import llm

    rows = [{"run_id": "r1", "loop_id": lp, "n_val": n, "done": True, "model_requested": "gpt-6-luna", "tier": "flex",
             "cost_usd_list": 0.05, "cost_usd_billed_est": 0.04, "n_calls": 5} for lp, n in (("l1", 200), ("l2", 2000))]
    loops = tmp_path / "loops.jsonl"
    loops.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    raw = tmp_path / "raw"
    _write_ledger(raw, "r1", [_call(lp, a, 0, c) for lp, a, _, _, _, c in QUIET_ATTEMPTS if c is not None])
    costs = tmp_path / "costs.csv"
    costs.write_text(",".join(llm.COLUMNS) + "\n", encoding="utf-8")
    common = ["--run-id", "x", "--loops", str(loops), "--raw-root", str(raw), "--costs-csv", str(costs)]
    assert gb.main(common + ["--out", str(tmp_path / "base")]) == 0
    md = (tmp_path / "base" / "summary.md").read_text(encoding="utf-8")
    meta = json.loads((tmp_path / "base" / "meta.json").read_text(encoding="utf-8"))
    assert "Quiet attempts only" not in md and "contention" not in meta
    p = write_record(tmp_path / "rec", _quiet_rows(), run_id="contention-t", pilot_run="r1")
    assert gb.main(common + ["--out", str(tmp_path / "quiet"), "--contention", str(p)]) == 0
    md2 = (tmp_path / "quiet" / "summary.md").read_text(encoding="utf-8")
    meta2 = json.loads((tmp_path / "quiet" / "meta.json").read_text(encoding="utf-8"))
    start, end = md2.index("## Quiet attempts only"), md2.index("## Inputs")
    assert start < end
    rest = md2[:start] + md2[end:]
    assert "".join(x for x in rest.splitlines(keepends=True) if "attempts.csv" not in x) == md
    q = meta2["contention"]["costs"]["sets"]["quiet"]
    assert q["attempts"] == 6 and q["list_per_loop"] == pytest.approx(120.0 * 0.104 / 5)
    assert meta2["contention"]["record"]["run_id"] == "contention-t"
    assert [k for k in meta2["inputs"] if k.endswith("attempts.csv")] and meta2["phases"] == meta["phases"]
    with pytest.raises(SystemExit, match="--contention"):
        gb.main(common + ["--out", str(tmp_path / "bad"), "--contention", str(tmp_path / "missing.csv")])
    # a record of another pilot run, or finished loops of two runs (loop ids repeat across runs): refused
    other = write_record(tmp_path / "rec-other", _quiet_rows(), pilot_run="r0")
    with pytest.raises(SystemExit, match="is a record of r0"):
        gb.main(common + ["--out", str(tmp_path / "bad"), "--contention", str(other)])
    loops0 = tmp_path / "loops-r0.jsonl"
    loops0.write_text(json.dumps({**rows[0], "run_id": "r0"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="pass r1's loops.jsonl alone"):
        gb.main(common + ["--loops", str(loops0), "--out", str(tmp_path / "bad"), "--contention", str(p)])
    assert not (tmp_path / "bad").exists()  # refused before anything is written


def test_inputs_written_with_loops_left_out_are_disclosed_and_not_costed_twice(tmp_path):
    """loops.jsonl lines loop_summary wrote with loops left out: summary.md opens with which and why, meta.json
    records the tags, and a left-out primary loop that was done leaves the pilot loops not finished yet."""
    from harness import llm

    tag = {"what": "a sensitivity reading with loops left out (test)", "left_out": [
        {"run_id": "r1", "loop_id": "l3", "done": True, "model_requested": "gpt-6-luna", "tier": "flex",
         "why": "affected: a test reason"},
        {"run_id": "r1", "loop_id": "l4", "done": False, "model_requested": "gpt-6-luna", "tier": "flex",
         "why": "listed"},
        {"run_id": "c1", "loop_id": "k1", "done": True, "model_requested": None, "tier": None, "why": "listed"}]}
    rows = [{"run_id": "r1", "loop_id": lp, "n_val": n, "done": True, "model_requested": "gpt-6-luna", "tier": "flex",
             "cost_usd_list": 0.05, "cost_usd_billed_est": 0.04, "n_calls": 5} for lp, n in (("l1", 200), ("l2", 2000))]
    raw = tmp_path / "raw"
    _write_ledger(raw, "r1", [_call("l1", 1, 0, 0.01)])
    costs = tmp_path / "costs.csv"
    costs.write_text(",".join(llm.COLUMNS) + "\n", encoding="utf-8")
    full, sens = tmp_path / "full.jsonl", tmp_path / "sens.jsonl"
    full.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sens.write_text("".join(json.dumps({**r, "sensitivity": tag}) + "\n" for r in rows), encoding="utf-8")
    common = ["--run-id", "x", "--raw-root", str(raw), "--costs-csv", str(costs)]
    assert gb.main(common + ["--loops", str(full), "--out", str(tmp_path / "a")]) == 0
    assert gb.main(common + ["--loops", str(sens), "--out", str(tmp_path / "b")]) == 0
    md_a, md_b = ((tmp_path / k / "summary.md").read_text(encoding="utf-8") for k in "ab")
    meta_a, meta_b = (json.loads((tmp_path / k / "meta.json").read_text(encoding="utf-8")) for k in "ab")
    assert "Sensitivity reading" not in md_a and "inputs_sensitivity" not in meta_a
    assert "pilot loops not finished yet: 30 of 32" in md_a
    assert ("**Sensitivity reading: the --loops files were written by `analysis/loop_summary.py` with 3 loop(s) left "
            "out** (a sensitivity reading with loops left out (test)).") in md_b
    assert "1 of the left-out loops were finished primary loops" in md_b
    assert "- Left out: `r1/l3`: affected: a test reason." in md_b and "- Left out: `r1/l4` (not done): listed." in md_b
    assert md_b.index("**Sensitivity reading") < md_b.index("## Headline")
    assert "pilot loops not finished yet: 29 of 32" in md_b  # l3 is done: its spend is recorded, not costed again
    assert meta_b["inputs_sensitivity"] == [tag] and meta_b["pilot_loops_left_out_done"] == ["r1/l3"]
    assert meta_b["measured"] == meta_a["measured"]  # the loops kept are the same lines
    assert gb.upstream_section([], [], []) == []

