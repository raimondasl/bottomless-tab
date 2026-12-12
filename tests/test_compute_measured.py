"""analysis/compute_measured.py on synthetic records, with the expected numbers worked out by hand.

The one test that reads committed files checks that importing analysis/compute_projection.py leaves its outputs
unchanged: it rebuilds projection-20261004's items.csv from the committed timing runs and compares it byte for byte.
"""

from __future__ import annotations

import csv
import io
import json
import math
from datetime import datetime, timedelta, timezone

import pytest

from analysis import compute_measured as cm
from analysis import compute_projection as cp
from bottomless.seeds import REPO_ROOT

T0 = datetime(2026, 10, 7, 6, 0, tzinfo=timezone.utc)
N_FULL = 1_043_000


def iso(minutes: float) -> str:
    return datetime.fromtimestamp(T0.timestamp() + 60 * minutes, tz=timezone.utc).isoformat()


def ctx(F=8.0, r_to=None) -> cm.Ctx:
    return cm.Ctx(N_FULL, 200_000, 30, 30.0, 270.0, 60.0, F, 9.0, r_to or {"all": 500e-6})


def unit(status="valid", kind=None, train=50.0, predict=None, score=0.5, purity=0.0, would=None, near=None,
         proposer="v8s", api=60.0, n=200, limit=311.61):
    """A unit as cm.unit_view returns it."""
    stage = None if status == "valid" else ("reply" if kind in ("no_code",) else "train" if kind.startswith("train")
                                            else "predict")
    if stage == "reply":
        train, predict, score, purity = 0.0, None, 0.0, 0.0
    if stage == "train":
        predict, score, purity = None, 0.0, 0.0
    total = train + (predict or 0.0) + score + purity
    rec = {"status": status, "failure_kind": kind, "failure_stage": stage, "train_seconds": train or None,
           "predict_seconds": predict, "host_score_seconds": score or None, "cpu_seconds": total,
           "predict_timeout_s": limit if predict is not None else None, "would_accept": would, "near_delta": near,
           "purity_checked": purity > 0, "committed_utc": iso(0), "created_utc": iso(0), "api_seconds": api,
           "n_val": n, "a": 1, "loop_id": "L"}
    return cm.unit_view(rec, "diag-20261007", proposer)


# ------------------------------------------------------------------------------------------------- small pieces
def test_failure_rates_are_read_from_the_variant_rows_only():
    md = "\n".join([
        "# x", "## Failure rate by variant", "",
        "| variant | setting | units | API errors | evaluated | valid | failure rate [Wilson 95%] |",
        "|---|---|---:|---:|---:|---:|---|",
        "| v0 | ds default medium | 40 | 0 | 40 | 11 | 29/40 = 0.72 [0.57, 0.84] |",
        "| v8s | gpt-6-luna flex medium + speed line | 40 | 0 | 40 | 34 | 6/40 = 0.15 [0.07, 0.29] |",
        "| pilot | the sampled prompts' own outcomes | 40 |  | 40 | 11 | 29/40 = 0.72 [0.57, 0.84] |",
        "| v0 on v4's prompts | ds |  |  | 20 | 5 | 15/20 = 0.75 [0.53, 0.89] |",
        "", "## Next section", "| v9 | x | 1 | 0 | 1 | 1 | 0/1 = 0.00 [0, 1] |"])
    assert cm.parse_failure_rates(md) == {"v0": (29, 40), "v8s": (6, 40)}


def test_components_put_the_remainder_of_cpu_seconds_in_purity():
    c = cm.components({"train_seconds": 20.0, "predict_seconds": 60.0, "host_score_seconds": 1.0, "cpu_seconds": 90.0})
    assert c["purity"] == pytest.approx(9.0) and c["total"] == 90.0 and not c["rest_negative"]
    c = cm.components({"cpu_seconds": 0.0})  # a reply failure: no container ran
    assert c == {"train": 0.0, "predict": 0.0, "cv": 0.0, "score": 0.0, "purity": 0.0, "total": 0.0, "rest_negative": False}
    assert cm.components({"train_seconds": 5.0, "cpu_seconds": 4.0})["rest_negative"]


def test_attempts_per_loop_counts_failures_and_stops_at_one_and_a_half_K():
    a, v, capped = cm.attempts_per_loop(100, 0.15)
    assert a == pytest.approx(100 / 0.85) and v == 100 and not capped
    a, v, capped = cm.attempts_per_loop(100, 0.72)
    assert a == 150 and v == pytest.approx(42.0) and capped
    assert cm.attempts_per_loop(300, 0.5)[0] == 450


def test_predict_time_at_other_row_counts():
    c = ctx(F=8.0, r_to={"all": 500e-6, "v8": 400e-6})
    u = unit(predict=8.0 + 200e-6 * N_FULL)  # r = 200 µs per row
    assert c.rate(u) == pytest.approx(200e-6)
    assert c.predict_at(u, 250_000) == pytest.approx(8.0 + 50.0)
    assert c.predict_at(u, N_FULL) == pytest.approx(u["predict"])  # the full stream costs what it measured
    to = unit(status="failed", kind="predict_timeout", predict=313.61, limit=311.61)  # 2 s overshoot
    assert c.rate(to) == pytest.approx(400e-6)  # v8s -> its family's recheck rate
    assert c.predict_at(to, N_FULL) == pytest.approx(313.61)  # capped at the limit plus the overshoot
    assert c.predict_at(to, 243_000) == pytest.approx(min(8.0 + 400e-6 * 243_000, 30 + 270 * 0.243 + 2.0))
    assert c.predict_at(to, 10_000) == pytest.approx(8.0 + 4.0)  # few rows: it would finish
    assert c.predict_at(unit(status="failed", kind="train_error"), 1e6) == 0.0
    assert c.limit(500) == 60.0 and c.limit(N_FULL) == pytest.approx(311.61)
    assert c.rows_a(200) == c.rows_a(2000) == 243_000 and c.rows_a(20_000) == 643_000


def test_per_attempt_cost_under_full_and_prefix_scoring():
    c = ctx(F=8.0)
    units = [unit(train=40.0, predict=8.0 + 100e-6 * N_FULL, score=1.043, purity=10.0, would=True),
             unit(train=60.0, predict=8.0 + 300e-6 * N_FULL, score=1.043, would=False),
             unit(status="failed", kind="no_code"),
             unit(status="failed", kind="train_timeout", train=300.0)]
    totals = [u["total"] for u in units]
    assert cm.per_attempt(units, ("all",), c) == pytest.approx(sum(totals) / 4)
    # prefix at n = 200: 243,000 rows; scoring scales with rows (1.043 s -> 0.243 s)
    a = [40 + 8 + 100e-6 * 243_000 + 0.243 + 10.0, 60 + 8 + 300e-6 * 243_000 + 0.243, 0.0, 300.0]
    base = sum(a) / 4
    assert cm.per_attempt(units, ("prefix", 200), c) == pytest.approx(base)
    # completion for half the valid proposals: stage B = 800,000 rows + a full score, valid share 2/4
    comp = [8 + 100e-6 * 800_000 + 1.043, 8 + 300e-6 * 800_000 + 1.043]
    got = cm.per_attempt(units, ("prefix", 200), c, completion_share=0.5, rows_b=800_000)
    assert got == pytest.approx(base + 2 / 4 * 0.5 * sum(comp) / 2)
    # a CV container for every attempt that reached CV (the two valid ones)
    assert cm.per_attempt(units, ("prefix", 200), c, cv_seconds=40.0) == pytest.approx(base + 40.0 * 2 / 4)
    # rows rule without purity
    assert cm.per_attempt(units, ("rows", 1000, False), c) == pytest.approx(
        (40 + 8 + 0.1 + 1.043e-3 + 60 + 8 + 0.3 + 1.043e-3 + 0 + 300) / 4)


def test_loop_item_hours_keeps_the_loops_fixed_when_attempts_are_capped():
    c = ctx()
    units = [unit(predict=100.0)] * 1 + [unit(status="failed", kind="no_code")] * 3  # 75% failures
    m = cm.Model("x", units, 0.75, (3, 4), 0.1, 0.1, 0.0, 0.1)
    spec = {"arm": "F1", "n_mix": {"200": 1.0}, "K": 100}
    h, a, per = cm.loop_item_hours(m, c, 36_000, spec, 0, {}, 8.0)
    assert a == pytest.approx(360 * 150)  # 360 loops x the 150-attempt cap, not 36,000 / 0.25
    assert per == pytest.approx(units[0]["total"] / 4)
    assert h == pytest.approx(a * per / 3600)


def test_sessions_pair_starts_with_exits_and_a_hard_kill_ends_at_the_next_start():
    rows = [{"type": "start", "utc": iso(0), "slots_eligible": [0, 1], "loops": ["a", "b"]},
            {"type": "budget", "utc": iso(0.1)},
            {"type": "start", "utc": iso(10), "slots_eligible": [0, 1, 2], "loops": ["a", "b"]},
            {"type": "exit", "utc": iso(70), "exit_reason": "done", "cpu_core_hours_session": 1.5}]
    s = cm.loop_sessions(rows)
    assert len(s) == 2
    assert not s[0]["end_recorded"] and s[0]["end"] == datetime.fromisoformat(iso(10)) and s[0]["slots_eligible"] == 2
    assert s[1]["end_recorded"] and s[1]["exit_reason"] == "done" and s[1]["cpu_core_hours_session"] == 1.5


def test_eligible_slot_seconds_subtract_live_reference_workers():
    t0, t1 = datetime.fromisoformat(iso(0)), datetime.fromisoformat(iso(60))
    w = [(datetime.fromisoformat(iso(-30)), datetime.fromisoformat(iso(30)))]  # one worker for the first half hour
    assert cm.eligible_slot_seconds(t0, t1, w) == pytest.approx(3 * 3600 - 1800)
    assert cm.eligible_slot_seconds(t0, t1, []) == pytest.approx(3 * 3600)


def test_fixed_predict_part_is_the_overhead_lines_intercept():
    recs = [{"model": "sandbox:m", "step": "sandbox_train", "overhead_seconds": 9.0},
            {"model": "sandbox:m", "step": "sandbox_predict_100000", "overhead_seconds": 8.0},
            {"model": "sandbox:m", "step": "sandbox_predict_1000000", "overhead_seconds": 10.0}]
    fx = cm.fixed_predict({"r": recs})
    assert fx["io_per_row"] == pytest.approx(2.0 / 900_000)
    assert fx["F"] == pytest.approx(8.0 - 2.0 / 9)
    assert fx["F_train"] == 9.0 and fx["lines"] == 1


def test_descoping_steps_are_cumulative():
    assert cm.descope_scale("m2-k300", {}, 0) == 1.0 and cm.descope_scale("m2-k300", {}, 1) == 0.0
    assert cm.descope_scale("m1m2-new-arm-pilots", {"arm": "F1", "K": 300}, 1) == 0.0
    assert cm.descope_scale("m1m2-new-arm-pilots", {"arm": "F1", "K": 100}, 1) == 1.0
    assert cm.descope_scale("m1m2-new-arm-pilots", {"arm": "F1", "K": 100}, 2) == 0.0
    assert cm.descope_scale("m2-d2", {}, 2) == 0.0 and cm.descope_scale("m2-f0", {}, 2) == 1.0
    assert cm.descope_scale("m2-f3", {}, 3) == pytest.approx(0.8)
    assert cm.descope_scale("m3-online-confirmation", {}, 4) == 0.5
    assert cm.descope_scale("m3-second-proposer", {}, 5) == pytest.approx(40 / 60)
    assert cm.descope_scale("m2-f1-grid", {}, 5) == 1.0  # never cut
    # the loops the steps remove from the items that count every M2 LLM loop (analysis, the strategy-level audit)
    assert [cm.llm_loops_cut(i) for i in range(5)] == [0, 24, 64, pytest.approx(112), pytest.approx(112)]


def test_wilson_interval():
    lo, hi = cm.wilson(6, 40)
    assert lo == pytest.approx(0.0706, abs=5e-4) and hi == pytest.approx(0.2909, abs=5e-4)
    assert cm.wilson(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_control_grid_counts_the_approved_grid():
    cfg = json.loads((REPO_ROOT / "harness" / "configs" / "m1-controls.json").read_text(encoding="utf-8"))
    g = cm.control_grid(cfg)
    # 2 draws x 4 instances x 3 n = 24 loops per proposer, 12 for the sensitivity mixes (draw 0), x (K + 1) = 101
    assert g == {"c2": 2424, "c3r": 2424, "c3t": 2424, "c5": 2424, "c5-local": 1212, "c5-global": 1212}


def test_cv_is_costed_from_the_measured_fits_in_both_layouts():
    c = ctx(F=8.0)
    c.F_train = 9.0
    units = [unit(train=9.0 + 40.0, predict=8.0 + 100e-6 * N_FULL), unit(train=9.0 + 20.0, predict=8.0 + 300e-6 * N_FULL),
             unit(status="failed", kind="no_code")]
    m = cm.Model("x", units, 1 / 3, (1, 3), 0.1, 0.2, 0.0, 0.1)
    fit, rate = 30.0, 200e-6  # mean fit inside the container and mean per-row rate of the valid ones
    inner = 5 * 0.8 * fit + 3000 * rate
    assert cm.cv_measured_seconds(m, c, 0) == pytest.approx(inner + 9.0 + 8.0)  # one CV train + one predict container
    assert cm.cv_measured_seconds(m, c, 1) == pytest.approx(inner + 5 * (9.0 + 8.0))  # a train and a predict per fold


def test_m1_schedule_runs_the_sol_loops_last_beside_the_controls():
    c = ctx()
    sol_units = [unit(train=100.0, predict=8.0 + 100e-6 * N_FULL, api=40.0, proposer="v4s"),
                 unit(status="failed", kind="no_code", api=20.0, proposer="v4s")]
    sol = cm.Model("v4s", sol_units, 0.2, (1, 5), 0.1, 0.1, 0.0, 0.1)
    rows = [cm.Row("m1-luna-pilot", "M1-remaining", "M1", "", "", 0, 0, 200.0, 200.0),
            cm.Row("m1-sol-frontier", "M1-remaining", "M1", "", "", 0, 0, 20.0, 20.0),
            cm.Row("m1-pilot-c3", "M1-remaining", "M1", "", "", 0, 0, 10.0, 80.0),
            cm.Row("m2-f1-grid", "M2", "M2", "", "", 0, 0, 999.0, 999.0)]
    per = sum(u["total"] for u in sol_units) / 2
    tail = 2 * 125.0 * (30.0 + per) / 3600  # 2 loops x 100 / 0.8 attempts x (mean API + mean slot time)
    lo, hi = cm.m1_schedule(rows, sol, c, 0.8)
    assert lo["tail_h"] == pytest.approx(tail)
    beside = 2 * 0.8 * tail
    assert lo["wall_h"] == pytest.approx(200.0 / 2.4 + tail)  # 10 slot-h of controls fit beside the sol loops
    assert hi["wall_h"] == pytest.approx((200.0 + 80.0 - beside) / 2.4 + tail)  # the rest of 80 runs before them
    assert hi["finish"] == cm.M1_START + timedelta(hours=hi["wall_h"])


# ------------------------------------------------------------------------------------------------- end to end
def diag_rec(variant, i, kind=None, train=50.0, predict=150.0, would=None, minute=1.0):
    status = "valid" if kind is None else "failed"
    stage = None if kind is None else ("reply" if kind == "no_code" else "predict")
    if stage == "reply":
        train, predict = None, None
    cpu = (train or 0) + (predict or 0) + (0.5 if status == "valid" else 0) + (5.0 if status == "valid" else 0)
    return {"unit": f"{variant}/{i}", "variant": variant, "prompt": f"p{i}", "loop_id": f"L{i % 2}", "a": 5 + i, "n_val": 200,
            "status": status, "failure_stage": stage, "failure_kind": kind, "train_seconds": train,
            "predict_seconds": predict, "predict_timeout_s": 311.61 if predict is not None else None,
            "host_score_seconds": 0.5 if status == "valid" else None, "cpu_seconds": cpu, "would_accept": would,
            "purity_checked": status == "valid", "call": {"seconds": 60.0}, "committed_utc": iso(minute + i)}


def loop_rec(run, label, a, kind=None, train=40.0, predict=200.0, minute=1.0, would=None, near=None, host_rate=None):
    status = "valid" if kind is None else "failed"
    stage = None if kind is None else ("reply" if kind == "no_code" else "predict")
    if stage == "reply":
        train, predict = None, None
    cpu = (train or 0) + (predict or 0) + (0.5 if status == "valid" else 0)
    return {"run_id": run, "loop_id": f"{run}-{label}-L{a % 2}", "proposer_label": label, "proposer_kind": "llm", "a": a,
            "n_val": 200, "status": status, "failure_stage": stage, "failure_kind": kind, "train_seconds": train,
            "predict_seconds": predict, "predict_timeout_s": 311.61 if predict is not None else None,
            "host_score_seconds": 0.5 if status == "valid" else None, "cpu_seconds": cpu, "api_seconds": 100.0,
            "slot_wait_seconds": 0.0, "created_utc": iso(minute + a - 1), "committed_utc": iso(minute + a),
            "would_accept": would, "near_delta": near, "evaluations_discarded": 0, "host_predict_us_per_row": host_rate}


@pytest.fixture(scope="module")
def committed():
    """Committed inputs the projection reuses unchanged: compute_projection's timing runs and items, the M3 items and
    the pilot config."""
    meta = json.loads((REPO_ROOT / "results" / "compute-projection" / "projection-20261004" / "meta.json").read_text())
    runs = cp.load_runs(meta["timing_runs"])
    return {"c": cp.unit_costs(runs, meta["timing_runs"][0]),
            "items": json.loads((REPO_ROOT / "analysis" / "compute_items.json").read_text(encoding="utf-8"))["items"],
            "m3": json.loads((REPO_ROOT / "analysis" / "compute_items_m3.json").read_text(encoding="utf-8"))["items"],
            "cfg": json.loads((REPO_ROOT / "harness" / "configs" / "m1-pilot.json").read_text(encoding="utf-8")),
            "controls": json.loads((REPO_ROOT / "harness" / "configs" / "m1-controls.json").read_text(encoding="utf-8")),
            "timing_runs": meta["timing_runs"]}


def synthetic_inputs(committed) -> cm.Inputs:
    diag = []
    for v in ("v0", "v4s", "v7s", "v8s", "v6"):
        for i in range(10):
            kind = "no_code" if i == 0 else ("predict_timeout" if i == 1 else None)
            pred = 311.61 + 1.0 if kind == "predict_timeout" else 150.0 + 10 * i
            diag.append(diag_rec(v, i, kind, predict=pred, would=(i % 3 == 0) if kind is None else None))
    pilot = [loop_rec("pilot-f1-20261006", "ds", a, kind="no_code" if a % 3 == 0 else None, would=(a % 4 == 1), near=(a == 5),
                      minute=a) for a in range(1, 13)]
    pilot.append({**loop_rec("pilot-f1-20261006", "ds", 0), "a": 0, "cpu_seconds": 0.0})
    dry = [loop_rec("dryrun-20261006", lab, a, train=1.0, predict=10.0, host_rate=40.0, would=(a == 1)) for lab in ("c2", "c3r", "c3t", "c5")
           for a in range(1, 4)]
    sess_pilot = cm.loop_sessions([{"type": "start", "utc": iso(0), "slots_eligible": [0, 1, 2], "loops": ["a", "b"]},
                                   {"type": "exit", "utc": iso(6), "exit_reason": "stopped", "cpu_core_hours_session": 0.1},
                                   {"type": "start", "utc": iso(6.5), "slots_eligible": [0, 1, 2], "loops": ["a", "b"]},
                                   {"type": "exit", "utc": iso(30), "exit_reason": "stopped", "cpu_core_hours_session": 0.4}])
    sess_dry = cm.loop_sessions([{"type": "start", "utc": iso(0), "loops": ["a"] * 4},
                                 {"type": "exit", "utc": iso(30), "exit_reason": "done", "cpu_core_hours_session": 0.01}])
    bc = {"b": [{"model": "sandbox:m", "step": "sandbox_train", "overhead_seconds": 9.0},
                {"model": "sandbox:m", "step": "sandbox_predict_100000", "overhead_seconds": 8.0},
                {"model": "sandbox:m", "step": "sandbox_predict_1000000", "overhead_seconds": 10.0}]}
    real = {n: {"dataset": n, "rows_dedup": rows, "test_pool": rows - 7000, "n_features": 10}
            for n, rows in (("covertype", 581_012), ("MiniBooNE", 129_598), ("higgs", 98_025), ("jannis", 83_733),
                            ("adult", 48_790), ("electricity", 45_312))}
    return cm.Inputs(
        loop_records={"pilot-f1-20261006": pilot, "dryrun-20261006": dry},
        loop_sessions={"pilot-f1-20261006": sess_pilot, "dryrun-20261006": sess_dry},
        loop_configs={"pilot-f1-20261006": committed["cfg"], "dryrun-20261006": {"loops_in_flight": 6}},
        sandbox_checks=[{"sandbox_train_seconds": 5.0, "sandbox_predict_seconds": 30.0, "host_refit_fit_seconds": 1.0,
                         "host_refit_predict_us_per_row": 20.0}],
        diag_units=diag, diag_sessions=[{"started_utc": iso(0), "ended_utc": iso(60), "exit_reason": "completed"}],
        probe_units={}, probe_sessions={}, diag_variants={}, diag_sample_a=[(5, 2), (40, 12)],
        recheck=[{"variant": "v8", "predict_seconds": 8.0 + 450e-6 * N_FULL, "committed_utc": iso(5), "cpu_seconds": 500.0,
                  "time_needed_x": 1.5, "censored": False}],
        recheck_sessions=[{"started_utc": iso(0), "ended_utc": iso(20), "workers": 3}],
        failure_rates={v: (2, 10) for v in ("v0", "v4s", "v7s", "v8s", "v6")},
        bytecode_runs=bc, cp_costs=committed["c"], items=committed["items"], m3_items=committed["m3"],
        pilot_config=committed["cfg"], redteam={"started_utc": iso(0), "finished_utc": iso(11.25)}, refhpo=[], real=real,
        controls_config=committed["controls"])


def test_end_to_end_on_synthetic_records(committed):
    inp = synthetic_inputs(committed)
    rep = cm.analyse(inp)
    rows = {r.id: r for r in rep.rows}
    v8s = [cm.unit_view(u, "diag-20261007", "v8s") for u in inp.diag_units if u["variant"] == "v8s"]
    per = sum(u["total"] for u in v8s) / len(v8s)
    att = 100 / (1 - 0.2)
    # M1: 24 pilot loops, full stream, at the measured per-attempt mean
    assert rows["m1-luna-pilot"].hours_low == pytest.approx(24 * att * per / 3600)
    assert rows["m1-luna-probes"].hours_high == pytest.approx(8 * att * per / 3600)
    assert rows["m1-redteam-rerun"].hours_low == pytest.approx(11.25 / 60)
    assert rows["m1-controls-sandbox-checks"].hours_low == pytest.approx(360 * (36.0 + 20e-6 * N_FULL) / 3600)
    # the M1 control pilots are the approved grid at both readings; only the per-unit cost differs
    assert rows["m1-pilot-c3"].count_low == rows["m1-pilot-c3"].count_high == 4848
    assert rows["m1-pilot-c3"].hours_high == pytest.approx(cp_rows_bytecode(committed)["m1-pilot-c3"]["hours_high"])
    assert rows["m1-pilot-c2"].hours_low > cp_rows_bytecode(committed)["m1-pilot-c2"]["hours_low"]
    # M2: the F1 grid is 360 loops of measured attempts; failure replacement is subsumed
    assert rows["m2-f1-grid"].hours_low == pytest.approx(360 * att * per / 3600)
    assert rows["m2-f1-grid"].old_low == pytest.approx(cp_rows_bytecode(committed)["m2-f1-grid"]["hours_low"])
    assert rows["m1m2-failed-proposal-replacement"].hours_high == 0.0
    # the training-CV gate: the item's counts x one CV of luna's measured fits (one container pair low, per-fold high)
    m8 = rep.models["v8s"]
    cvit = next(i for i in committed["items"] if i["id"] == "m2-gate-train-cv")
    assert rows["m2-gate-train-cv"].hours_low == pytest.approx(cvit["count_low"] * cm.cv_measured_seconds(m8, rep.ctx, 0) / 3600)
    assert rows["m2-gate-train-cv"].hours_high == pytest.approx(cvit["count_high"] * cm.cv_measured_seconds(m8, rep.ctx, 1) / 3600)
    # near-delta rescoring: the LLM share is a stage-B predict container (no refit), F0's and F3's part of the pool only
    nd = next(i for i in committed["items"] if i["id"] == "m1m2-near-delta-rescore")
    vf = cm.valid_formula(m8, rep.ctx)
    c, bc = committed["c"], committed["c"]["container"] - committed["c"]["bytecode_saving_per_container"]
    R = nd["predict_rows_per_unit_high"]
    want = 0.0
    for frac, sub in cp.RULES["m1m2-near-delta-rescore"]["shares"][1]:
        if sub.get("model") == "llm":
            want += nd["count_high"] * frac * 24_000 / 35_200 * cm.rerun_seconds(vf, rep.ctx, 0, 0, 1, R)
        else:
            want += nd["count_high"] * frac * cp.unit_seconds(nd, sub, 1, c, "mixed", bc, R)
    assert rows["m1m2-near-delta-rescore"].hours_high == pytest.approx(want / 3600)
    # K = 300's n = 20k proposals leave the shadow item
    assert rows["m1m2-shadow-n20k-extra"].hours_high == pytest.approx(
        cp_rows_bytecode(committed)["m1m2-shadow-n20k-extra"]["hours_high"] * 51_700 / 58_900)
    # pre-M2 work still ahead is in G1-to-M2; done items are listed at 0
    assert rows["pre-m2-oracle-spotcheck-sets"].window == "G1-to-M2" and rows["pre-m2-ref-hpo-main"].hours_high == 0.0
    # A11's reading moves the F0/F3/D2 pilots from M2 into M1
    a11 = {r.id: r for r in rep.a11_rows}
    assert a11["m1-a11-arm-pilots"].window == "M1-remaining" and a11["m1-a11-arm-pilots"].hours_low > 0
    assert a11["m1m2-new-arm-pilots"].hours_high < rows["m1m2-new-arm-pilots"].hours_high
    assert rep.a11_tot["M1-remaining"][1] == pytest.approx(rep.tot["M1-remaining"][1] + a11["m1-a11-arm-pilots"].hours_high)
    # a non-LLM item keeps compute_projection's costing on the bytecode image
    assert rows["m2-c2"].hours_high == pytest.approx(cp_rows_bytecode(committed)["m2-c2"]["hours_high"])
    # M3: the second-proposer subset is 60 GLM loops on the full stream
    v7s = [cm.unit_view(u, "diag-20261007", "v7s") for u in inp.diag_units if u["variant"] == "v7s"]
    assert rows["m3-second-proposer"].hours_low == pytest.approx(60 * att * sum(u["total"] for u in v7s) / 10 / 3600)
    # totals add up by window, and the capacity multiples use 3 slots around the clock
    for w in ("M1-remaining", "G1-to-M2", "M2", "M3"):
        assert rep.tot[w][0] == pytest.approx(sum(r.hours_low for r in rep.rows if r.window == w))
    # each window ends at 00:00 on its gate day; Oct 16-18 is its own window
    assert cm.capacity("M2") == 14 * 24 * 3 and cm.capacity("M3") == 9 * 24 * 3 and cm.capacity("M1-remaining") == 7 * 24 * 3
    assert cm.capacity("G1-to-M2") == 3 * 24 * 3
    # every compute_items item appears once, or is replaced by a measured M1 row
    replaced = {"m1-pilot-f1-llm", "m1-criterion3-extra-pilot", "m1-second-proposer-smoke"}
    assert {i["id"] for i in committed["items"]} - replaced <= set(rows)
    # descoping only ever lowers the totals, step by step
    m2 = [t["M2"][1] for _, t in rep.descope]
    assert all(b <= a + 1e-9 for a, b in zip(m2, m2[1:])) and m2[-1] < m2[0]
    # sessions: utilisation = slot-seconds / (3 x wall)
    s2 = next(s for s in rep.sessions if s["run"] == "pilot-f1-20261006" and s["session"] == 2)
    in_s2 = [r for r in inp.loop_records["pilot-f1-20261006"]
             if datetime.fromisoformat(iso(6.5)) <= datetime.fromisoformat(r["committed_utc"]) <= datetime.fromisoformat(iso(30))]
    assert s2["util3"] == pytest.approx(sum(r["cpu_seconds"] for r in in_s2) / (3 * 23.5 * 60))
    md = cm.render(rep, inp, "synthetic")
    assert "## Headline" in md and "## 12. Inconsistencies" in md and "nan" not in md.split("## 1.")[0].lower().replace("—", "")
    out = cm.csv_rows(rep.rows)
    assert set(out[0]) == set(cm.CSV_FIELDS) and len(out) == len(rep.rows)


def cp_rows_bytecode(committed):
    c = committed["c"]
    return cm.cp_rows(c, committed["items"], c["container"] - c["bytecode_saving_per_container"])


def test_importing_compute_projection_leaves_its_outputs_unchanged(committed):
    """projection-20261004's items.csv, rebuilt from the committed timing runs through the import, byte for byte."""
    cp.ITEMS = committed["items"]
    base = cp.project(committed["c"])
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=list(base[0]))
    w.writeheader()
    w.writerows({**r, "hours_low": round(r["hours_low"], 2), "hours_high": round(r["hours_high"], 2)} for r in base)
    committed_csv = (REPO_ROOT / "results" / "compute-projection" / "projection-20261004" / "items.csv").read_bytes()
    assert buf.getvalue().replace("\r\n", "\n").encode() == committed_csv.replace(b"\r\n", b"\n")
    assert not math.isnan(base[0]["hours_low"])
