"""analysis/compute_g1.py's arithmetic on synthetic numbers, with the expected values worked out by hand: the conversion of
N100 seconds to 285H seconds by component, capacity and wall days, loops in flight, and a tiny projection. No raw record
or committed result is read.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from analysis import compute_g1 as g1
from analysis import compute_measured as cm
from analysis import compute_projection as cp
from analysis import machine_calibration as mc

N_FULL = 1_043_000
T0 = datetime(2026, 10, 10, 6, 0, tzinfo=timezone.utc).isoformat()
R = g1.Ratios(train=0.2, predict=0.25, score=0.5, startup=0.1, host=0.3, purity=0.4)


def ctx(F=8.0, F_train=9.0, r_to=None) -> cm.Ctx:
    return cm.Ctx(N_FULL, 200_000, 30, 30.0, 270.0, 60.0, F, F_train, r_to or {"all": 500e-6})


def unit(status="valid", kind=None, train=40.0, predict=200.0, score=0.8, purity=6.0, would=None, near=None,
         loop="L1", a=1, n=200, limit=311.61):
    """A unit as compute_measured.unit_view returns it."""
    stage = None if status == "valid" else ("reply" if kind == "no_code" else "train" if kind.startswith("train") else "predict")
    if stage == "reply":
        train, predict, score, purity = 0.0, None, 0.0, 0.0
    if stage == "predict":
        score, purity = 0.0, 0.0
    total = train + (predict or 0.0) + score + purity
    rec = {"status": status, "failure_kind": kind, "failure_stage": stage, "train_seconds": train or None,
           "predict_seconds": predict, "host_score_seconds": score or None, "cpu_seconds": total,
           "predict_timeout_s": limit if predict is not None else None, "would_accept": would, "near_delta": near,
           "purity_checked": purity > 0, "committed_utc": T0, "created_utc": T0, "api_seconds": 60.0, "n_val": n, "a": a,
           "loop_id": loop}
    return cm.unit_view(rec, "pilot", "luna")


# ------------------------------------------------------------------------------------------- conversion by component
def test_each_component_converts_by_its_own_ratio():
    u = unit()
    v = g1.scale_unit(u, R)
    assert v["train"] == pytest.approx(40 * 0.2)
    assert v["predict"] == pytest.approx(200 * 0.25)
    assert v["score"] == pytest.approx(0.8 * 0.5)
    assert v["purity"] == pytest.approx(6 * 0.4)
    assert v["cv"] == 0.0
    assert v["total"] == pytest.approx(8.0 + 50.0 + 0.4 + 2.4)  # 60.8
    assert v["predict_limit"] == pytest.approx(311.61 * 0.25)  # a time-out costs the scaled limit
    assert u["total"] == pytest.approx(246.8)  # the N100 unit is left as it was


def test_the_slowdown_multiplies_every_component():
    v = g1.scale_unit(unit(), R.times(1.5))
    assert v["total"] == pytest.approx(1.5 * 60.8)
    assert v["predict_limit"] == pytest.approx(1.5 * 311.61 * 0.25)


def test_ratio_one_changes_nothing():
    u, c = unit(), ctx()
    assert g1.scale_unit(u, g1.Ratios.uniform(1.0)) == u
    assert g1.scale_ctx(c, g1.Ratios.uniform(1.0)) == c


def test_the_time_rule_converts_with_the_predict_and_start_up_ratios():
    c = ctx()
    c2 = g1.scale_ctx(c, R)
    assert c2.F == pytest.approx(0.8) and c2.F_train == pytest.approx(0.9)
    assert c2.limit(N_FULL) == pytest.approx(0.25 * c.limit(N_FULL))  # 0.25 x 311.61
    assert c2.limit(1_000) == pytest.approx(0.25 * 60.0)  # the floor scales too
    v = g1.scale_unit(unit(predict=200.0), R)
    assert c2.predict_at(v, N_FULL) == pytest.approx(50.0)  # the full stream costs exactly what it measured, converted
    assert c2.rate(v) == pytest.approx((50.0 - 0.8) / N_FULL)
    # a timed-out model's rate: as if its recheck seconds (F + r x rows) had converted with the predict ratio
    to = g1.scale_unit(unit("failed", "predict_timeout", predict=315.0), R)
    assert c2.rate(to) == pytest.approx((0.25 * (8.0 + 500e-6 * N_FULL) - 0.1 * 8.0) / N_FULL)


def test_compute_projection_costs_convert_by_kind():
    c = {"mixes": {"mixed": {"fit": 2.0, "predict": {"at_lo": 1.0, "slope": 1e-5}}},
         "score": {"at_lo": 0.04, "slope": 3e-7}, "oracle_per_row": 1e-4, "oracle_per_row_by_card": {"pool-000": 1e-4},
         "tpe_trial": 5.0, "tpe_trial_by_recipe": {"x": 5.0}, "container": 10.0, "container_train": 11.0,
         "container_predict": 9.0, "bytecode_saving_per_container": 2.0, "container_io_per_row": 2e-6}
    c2 = g1.scale_cp(c, R)
    assert c2["mixes"]["mixed"]["fit"] == pytest.approx(0.6)  # host steps: 0.3
    assert c2["mixes"]["mixed"]["predict"] == pytest.approx({"at_lo": 0.3, "slope": 3e-6})
    assert c2["score"] == pytest.approx({"at_lo": 0.02, "slope": 1.5e-7})  # host scoring: 0.5
    assert c2["oracle_per_row"] == pytest.approx(3e-5) and c2["tpe_trial"] == pytest.approx(1.5)
    assert c2["container"] == pytest.approx(1.0) and c2["container_io_per_row"] == pytest.approx(2e-7)  # start-up: 0.1
    assert c["container"] == 10.0  # the N100 costs are left as they were
    item = {"fits_per_unit": 1}
    rule = {"model": "mixed", "containers": (2, 2)}
    u3 = g1.scale_cp(c, g1.Ratios.uniform(0.3))
    assert cp.unit_seconds(item, rule, 0, u3, "mixed", 0.3 * 8.0, 250_000) == pytest.approx(
        0.3 * cp.unit_seconds(item, rule, 0, c, "mixed", 8.0, 250_000))


def test_fixed_seconds_rules_scale_while_projecting_and_are_restored():
    before = cp.RULES
    with g1.scaled_rules(0.5):
        assert cp.RULES["m1m2-test-suite-runs"]["seconds"] == (0.5 * cp.TEST_SUITE_SECONDS,) * 2
        assert cp.RULES["m1m2-analysis"]["seconds"] == (30.0, 150.0)
        assert cp.RULES["m2-c2"] is before["m2-c2"]
    assert cp.RULES is before
    with pytest.raises(RuntimeError):
        with g1.scaled_rules(0.5):
            raise RuntimeError
    assert cp.RULES is before


def test_m3_fixed_seconds_scale():
    items = [{"id": "a", "costing": {"method": "seconds", "seconds": [60, 300]}}, {"id": "b", "costing": {"method": "llm_loops"}}]
    out = g1.scale_m3(items, 0.5)
    assert out[0]["costing"]["seconds"] == [30.0, 150.0]
    assert out[1] is items[1] and items[0]["costing"]["seconds"] == [60, 300]


# --------------------------------------------------------------------------------------------- a tiny projection
def model() -> cm.Model:
    us = [unit(train=40, predict=200, score=0.8, purity=6, would=True),
          unit(train=20, predict=100, score=0.5, purity=0, would=False),
          unit(train=30, predict=150, score=0.6, purity=0, would=False),
          unit("failed", "predict_timeout", train=60, predict=312)]
    return g1.loop_model("m", us)


def test_a_tiny_projection_converts_component_by_component():
    m, c = model(), ctx()
    spec = {"arm": "F1", "n_mix": {"200": 1.0}, "K": 100}
    h, a, per = cm.loop_item_hours(m, c, 100.0, spec, 0, {}, 0.0, f1_rule="all")
    assert m.fail == pytest.approx(0.25)
    assert a == pytest.approx(100 / 0.75)
    assert per == pytest.approx((246.8 + 120.5 + 180.6 + 372.0) / 4)
    assert h == pytest.approx(a * per / 3600)
    h2, a2, per2 = cm.loop_item_hours(g1.scale_model(m, R), g1.scale_ctx(c, R), 100.0, spec, 0, {}, 0.0, f1_rule="all")
    by_hand = [40 * .2 + 200 * .25 + .8 * .5 + 6 * .4, 20 * .2 + 100 * .25 + .5 * .5, 30 * .2 + 150 * .25 + .6 * .5,
               60 * .2 + 312 * .25]
    assert a2 == pytest.approx(a)  # outcomes are kept: limits scale with the work
    assert per2 == pytest.approx(sum(by_hand) / 4)
    assert h2 == pytest.approx(a * sum(by_hand) / 4 / 3600)


def test_a_uniform_ratio_scales_prefix_scoring_too():
    m, c = model(), ctx()
    spec = {"arm": "F1", "n_mix": {"200": 0.5, "20000": 0.5}, "K": 100}
    U = g1.Ratios.uniform(0.3)
    h, _, _ = cm.loop_item_hours(m, c, 100.0, spec, 1, {}, 0.0, f1_rule="accepted_or_near_delta")
    h2, _, _ = cm.loop_item_hours(g1.scale_model(m, U), g1.scale_ctx(c, U), 100.0, spec, 1, {}, 0.0,
                                  f1_rule="accepted_or_near_delta")
    assert h2 == pytest.approx(0.3 * h, rel=1e-12)


def test_the_loop_model_uses_its_own_in_loop_shares():
    m = model()
    assert m.fail_kn == (1, 4)
    assert m.accept_share_loop == pytest.approx(1 / 3) and m.accept_share_diag == pytest.approx(1 / 3)
    assert m.completion_share(0, True) == m.completion_share(1, True) == pytest.approx(1 / 3)


# -------------------------------------------------------------------------------------- capacity and loops in flight
def test_capacity_in_n100_equivalent_slot_hours():
    hours = 14 * 24
    assert g1.capacity_eq([(3, 1.0)], hours) == pytest.approx(1008)
    assert g1.capacity_eq([(3, 0.2)], hours) == pytest.approx(5040)  # 5x faster: 5x the N100's slot-hours
    assert g1.capacity_eq([(3, 0.2), (3, 1.0)], hours) == pytest.approx(6048)
    assert g1.capacity_eq([(8, 0.2 * 1.75)], hours) == pytest.approx(8 * hours / 0.35)
    assert g1.multiple(2016, 1008) == pytest.approx(2.0)
    assert math.isnan(g1.multiple(1, 0))


def test_wall_days():
    assert g1.wall_days(72, [(3, 1.0)]) == pytest.approx(1.0)  # 3 slots x 24 h
    assert g1.wall_days(72, [(3, 1.0)], 0.5) == pytest.approx(2.0)
    assert g1.wall_days(360, [(3, 0.2)]) == pytest.approx(1.0)  # 15 N100-equivalent slots x 24 h
    assert g1.wall_days(432, [(3, 0.2), (3, 1.0)]) == pytest.approx(1.0)


def test_loops_in_flight():
    assert g1.loops_in_flight(3, 60.0, 240.0) == pytest.approx(3.75)  # 3 x 300 / 240
    assert g1.loops_in_flight(3, 0.0, 100.0) == pytest.approx(3.0)
    assert g1.loops_in_flight(8, 73.0, 50.0) == pytest.approx(8 * 123 / 50)
    assert math.isnan(g1.loops_in_flight(3, 60.0, 0.0))


def test_measured_utilisation_pools_the_sessions_at_the_configs_loops_in_flight():
    rows = [{"in_flight": 4, "loops_cfg": 6, "wall_h": 10.0, "slot_h": 24.0, "other_slot_h": 0.0},
            {"in_flight": 6, "loops_cfg": 6, "wall_h": 5.0, "slot_h": 14.0, "other_slot_h": 0.5},
            {"in_flight": 6, "loops_cfg": 6, "wall_h": 10.0, "slot_h": 28.0, "other_slot_h": 0.0}]
    u, used = g1.measured_utilisation(rows)
    assert u == pytest.approx(42.5 / 45.0) and used == rows[1:]
    u2, _ = g1.measured_utilisation(rows[:1])  # none at the config's count: every session
    assert u2 == pytest.approx(24.0 / 30.0)


# ------------------------------------------------------------------------------------------------------ measuring
def test_cluster_interval_resamples_whole_loops():
    us = [unit(train=0, predict=t, score=0, purity=0, loop=f"L{i}", a=j + 1)
          for i, ts in enumerate(([100, 110], [200, 210, 220], [300])) for j, t in enumerate(ts)]
    lo, hi = g1.cluster_ci(us)
    assert 105 <= lo <= hi <= 300
    assert g1.cluster_ci(us) == (lo, hi)  # seeded
    assert all(math.isnan(x) for x in g1.cluster_ci([u for u in us if u["loop_id"] == "L0"]))


def test_thirds_cut_each_loop_by_attempt_index():
    us = [unit(loop="A", a=a) for a in (3, 1, 2, 6, 5, 4)] + [unit(loop="B", a=a) for a in (1, 2, 3)]
    t = g1.thirds(us)
    assert [[(u["loop_id"], u["a"]) for u in x] for x in t] == [[("A", 1), ("A", 2), ("B", 1)], [("A", 3), ("A", 4), ("B", 2)],
                                                                [("A", 5), ("A", 6), ("B", 3)]]


def test_a_partial_last_line_is_skipped_only_in_a_live_file():
    text = '{"a": 1}\n{"a": 2}\n{"a": 3, "b"'
    assert g1.parse_jsonl(text, live=True) == ([{"a": 1}, {"a": 2}], 1)
    with pytest.raises(SystemExit):
        g1.parse_jsonl(text)
    with pytest.raises(SystemExit):
        g1.parse_jsonl('{"a": 1\n{"a": 2}\n', live=True)


def test_memory_at_eight_slots_is_flagged():
    d = {"machine": {"docker": {"MemTotal": {"rc": 0, "out": str(20 * 2**30)}}, "wslconfig": {"text": "[wsl2]\nmemory=20GB"}}}
    m = g1.memory_flag(d, {"memory": "3g"})
    assert m == {"docker_memtotal_bytes": 20 * 2**30, "wslconfig_memory": "20GB", "container_memory": "3g", "container_gib": 3.0}
    assert "exceed" in g1.memory_short(m) and "more than" in g1.memory_text(m)
    small = {**m, "container_gib": 2.0, "container_memory": "2g"}
    assert "exceed" not in g1.memory_short(small) and "within" in g1.memory_text(small)


def test_memory_at_six_slots_is_compared_too():
    m = {"docker_memtotal_bytes": 20 * 2**30, "wslconfig_memory": "20GB", "container_memory": "3g", "container_gib": 3.0}
    assert g1.memory_need(m, 6) == (18.0, "within") and g1.memory_need(m, 8) == (24.0, "more than")
    short = g1.memory_short(m)
    assert "8 containers at the sandbox's 3g limit (24 GiB) exceed the 20.0 GiB" in short
    # no claim that 6 fit: what they would leave, and (without Run B's start reading) that WSL's own use is not read
    assert ("6 at that limit (18 GiB) would leave 2.0 GiB of it for WSL's own use (not read here); whether 6 fit is "
            "not measured (section 3).") in short
    assert "fit within" not in short and "to spare" not in short
    assert g1.memory_left6(m) == pytest.approx(2.0)
    started = {**m, "run_b_wsl_start_gib": 2.30}  # WSL at Run B's start: more than the 2.0 GiB 6 would leave
    assert ("6 at that limit (18 GiB) would leave 2.0 GiB of it, less than the 2.30 GiB WSL held at Run B's start, "
            "before its workers ran; whether 6 fit is not measured (section 3).") in g1.memory_short(started)
    assert "more than the 1.50 GiB WSL held" in g1.memory_short({**m, "run_b_wsl_start_gib": 1.5})
    text = g1.memory_text({**started, "run_b_wsl_peak_gib": 4.33})
    assert "6 at once may use 18 GiB, within Docker's MemTotal" in text and "8 at once 24 GiB, more than it" in text
    assert "peaked WSL's private bytes at 4.33 GiB" in text
    assert ("At Run B's start, before its workers ran, WSL's process already held 2.30 GiB (vmmemWSL private bytes, its "
            "conditions table), more than the 2.0 GiB 6 containers at the limit would leave.") in text
    assert "no more than the 2.0 GiB" in g1.memory_text({**m, "run_b_wsl_start_gib": 1.5})
    assert "peaked" not in g1.memory_text(m) and "Run B's start" not in g1.memory_text(m)  # no Run B figures: no text
    big = {**m, "container_gib": 3.5, "container_memory": "3.5g"}  # 6 x 3.5 = 21 GiB: over 20 too
    assert "6 at that limit (21 GiB) exceed it too" in g1.memory_short({**big, "run_b_wsl_start_gib": 2.30})
    assert "6 at once may use 21 GiB, more than Docker's" in g1.memory_text(big)
    assert g1.memory_left6(big) is None
    text_big = g1.memory_text({**big, "run_b_wsl_start_gib": 2.30})  # the start reading, with nothing to compare it to
    assert "WSL's process already held 2.30 GiB (vmmemWSL private bytes, its conditions table). The 6-" in text_big
    unread = {**m, "docker_memtotal_bytes": None}
    assert g1.memory_need(unread, 6) == (18.0, "not compared with") and "exceed" not in g1.memory_short(unread)
    assert g1.memory_left6(unread) is None


def test_memory_check_compares_run_bs_memtotal_with_the_calibrations():
    m = {"docker_memtotal_bytes": int(19.53 * 2**30)}
    ok, = g1.memory_checks(m, {"start": {"memtotal_gib": 19.53}})
    assert ok["identical"] and ok["diff"] is None
    bad, = g1.memory_checks(m, {"start": {"memtotal_gib": 19.60}})
    assert not bad["identical"] and bad["diff"] == "Run B 19.60 GiB, calibration 19.53 GiB"
    assert g1.memory_checks(m, {"start": None}) == [] and g1.memory_checks({"docker_memtotal_bytes": None},
                                                                             {"start": {"memtotal_gib": 19.53}}) == []


# ------------------------------------------------------------------------------------------ the gate-design scenario
def test_gate_counts_follow_the_scenario():
    assert g1.F1_GRID_LOOPS == 360
    c = g1.gate_counts(10_000.0)
    occ = c["m2-gate-occam-reproductions"]
    # main: (0.5 x A - 500 subsample edits) x 2 B x 3 at the low reading; the subsample's 500 x 4 B x 3 at the high
    assert [(n, end) for _, n, end in occ] == [(27_000.0, g1.LOW), (6_000, g1.HIGH)]
    assert sum(n for _, n, _ in occ) == pytest.approx(0.5 * 10_000 * 2 * 3 + 500 * 2 * 3)  # every reproduction once
    assert [(n, end) for _, n, end in c["m2-gate-fresh-seed"]] == [(10_120.0, g1.LOW)]  # A + 120 starters
    assert [(n, end) for _, n, end in c["m2-gate-train-cv"]] == [(10_120.0, g1.LOW)]
    assert c["m2-power-topup-draws"] == []
    assert set(c) == set(g1.GATE_ITEMS)
    # the subsample is part of the main set's edits: never more than half of A
    small = g1.gate_counts(600.0)["m2-gate-occam-reproductions"]
    assert [(n, end) for _, n, end in small] == [(0.0, g1.LOW), (300 * 4 * 3, g1.HIGH)]
    assert [n for _, n, _ in g1.gate_counts(0.0)["m2-gate-occam-reproductions"]] == [0.0, 0.0]


def acc_entry(n, k, blocked=0, would=0, f1=True, json_ok=True) -> dict:
    return {"n_val": n, "attempts": 110, "accepted": k, "blocked": blocked, "blocked_would_accept": would,
            "path_ok": True, "loop_json_ok": json_ok, "f1_k100": f1}


def test_accepted_summary_is_n_balanced_with_a_within_n_bootstrap():
    acc = {"L0": acc_entry(200, 20, 3, 1), "L1": acc_entry(2000, 30, 1, 0), "L2": acc_entry(2000, 40, json_ok=False),
           "L3": acc_entry(20000, 10, 2, 2)}
    acc["other"] = acc_entry(200, 99, 9, 9, f1=False)
    s = g1.accepted_summary(acc)
    # n-balanced: (20 + (30 + 40) / 2 + 10) / 3; pooled: (20 + 30 + 40 + 10) / 4
    assert s["loops"] == 4 and s["nbal"] == pytest.approx(65 / 3) and s["pooled"] == pytest.approx(25.0)
    assert (s["min"], s["max"]) == (10, 40)  # printed facts only
    # n = 200 and n = 20,000 have one loop each (no spread); n = 2,000's resampled mean is 30, 35 or 40 with
    # probabilities 1/4, 1/2, 1/4, so the 2.5% and 97.5% points are (20 + 30 + 10) / 3 and (20 + 40 + 10) / 3
    assert s["ci"] == pytest.approx((20.0, 70 / 3))
    assert s["A"] == pytest.approx({"nbal": 360 * 65 / 3, "lo": 360 * 20.0, "hi": 360 * 70 / 3, "pooled": 9_000.0})
    assert s["by_n"] == {200: (20.0, 1), 2000: (pytest.approx(35.0), 2), 20000: (10.0, 1)}
    assert (s["blocked"], s["blocked_would_accept"]) == (6, 3)  # the excluded loop's are not counted
    assert s["excluded"] == ["other"] and s["path_ok"] == 4 and s["loop_json_ok"] == 3
    assert g1.accepted_summary(acc)["ci"] == s["ci"]  # the seed is fixed
    with pytest.raises(SystemExit):
        g1.accepted_summary({"other": acc["other"]})
    with pytest.raises(SystemExit):  # an n with no done loop: the n-balanced mean is undefined
        g1.accepted_summary({k: v for k, v in acc.items() if k != "L3"})


def test_the_n_balanced_bootstrap_resamples_within_each_n():
    assert g1.nbal_mean([[1.0, 3.0], [10.0], [4.0, 4.0, 7.0]]) == pytest.approx((2.0 + 10.0 + 5.0) / 3)
    assert g1.nbal_boot_ci([[5.0], [7.0], [9.0]]) == pytest.approx((7.0, 7.0))  # one loop per n: no spread
    lo, hi = g1.nbal_boot_ci([[0.0, 30.0], [10.0, 20.0, 60.0], [5.0]], reps=4_000, seed=1)
    full = g1.nbal_mean([[0.0, 30.0], [10.0, 20.0, 60.0], [5.0]])
    assert (0.0 + 10.0 + 5.0) / 3 <= lo < full < hi <= (30.0 + 60.0 + 5.0) / 3
    assert g1.nbal_boot_ci([[0.0, 30.0], [10.0, 20.0, 60.0], [5.0]], reps=4_000, seed=1) == (lo, hi)


def run_with(records: list[dict], loops: dict) -> g1.LoopRun:
    return g1.LoopRun("pilot", records, loops, [], {}, {}, [], [], 0)


def test_accepted_edits_count_the_incumbent_path_of_done_loops():
    def rec(loop, a, acc, parent, after, K=100, blocked=None, would=None):
        return {"loop_id": loop, "a": a, "accepted": acc, "parent_attempt": parent, "incumbent_after": after, "arm": "F1",
                "K": K, "n_val": 200, "accept_blocked": blocked, "would_accept": would}
    good = [rec("A", 0, True, None, 0), rec("A", 1, True, 0, 1, would=True),
            rec("A", 2, False, 1, 1, blocked="predict_headroom", would=True), rec("A", 3, True, 1, 3, would=True),
            rec("A", 4, False, 3, 3, blocked="predict_headroom", would=False), rec("A", 5, False, 3, 3, would=True)]
    broken = [rec("B", 1, True, 0, 1), rec("B", 2, False, 0, 1)]  # attempt 2's parent should be 1
    running = [rec("C", 1, True, 0, 1)]
    k300 = [rec("D", 1, True, 0, 1, K=300)]
    loops = {"A": {"state": "done", "n_val": 2000, "loop_json": {"accepted": 2, "final_incumbent": 3}},
             "B": {"state": "done", "n_val": None, "loop_json": {"accepted": 2, "final_incumbent": 1}},
             "C": {"state": "in progress", "n_val": 200, "loop_json": None},
             "D": {"state": "done", "n_val": 200, "loop_json": {"accepted": 1, "final_incumbent": 1}}}
    acc = g1.accepted_edits(run_with(good[::-1] + broken + running + k300, loops))  # record order does not matter
    assert set(acc) == {"A", "B", "D"}  # done loops only
    assert acc["A"] == {"n_val": 2000, "attempts": 5, "accepted": 2, "blocked": 2, "blocked_would_accept": 1,
                        "path_ok": True, "loop_json_ok": True, "f1_k100": True}
    assert acc["B"]["accepted"] == 1 and acc["B"]["n_val"] == 200  # n from the records when the config has none
    assert acc["B"]["blocked"] == 0
    assert not acc["B"]["path_ok"] and not acc["B"]["loop_json_ok"]  # loop.json says 2 accepted
    assert not acc["D"]["f1_k100"]


def row(iid, window="M2", cl=100.0, ch=200.0, pl=10.0, ph=40.0) -> cm.Row:
    """A projection row whose hours are its counts x its per-unit seconds, as project_all writes the gate items."""
    return cm.Row(iid, window, "M2", "s", "m", cl, ch, cl * pl / 3600, ch * ph / 3600, per_unit_low=pl, per_unit_high=ph)


def gate_rows(pl=None) -> list[cm.Row]:
    pl = pl or {"m2-gate-occam-reproductions": 60.0, "m2-gate-fresh-seed": 180.0, "m2-gate-train-cv": 200.0}
    return [row("m2-gate-occam-reproductions", pl=pl["m2-gate-occam-reproductions"], ph=150.0),
            row("m2-gate-fresh-seed", pl=pl["m2-gate-fresh-seed"], ph=900.0),
            row("m2-gate-train-cv", pl=pl["m2-gate-train-cv"], ph=260.0),
            cm.Row("m2-power-topup-draws", "M2", "M2", "s", "m", 0, 18_000, 0.0, 1_500.0, per_unit_low=0.0,
                   per_unit_high=290.0),
            cm.Row("m2-f1-grid", "M2", "M2", "s", "m", 36_000, 36_000, 3_000.0, 3_000.0),
            cm.Row("m2-f0", "M2", "M2", "s", "m", 12_000, 12_000, 1_400.0, 1_700.0),
            cm.Row("m3-real-offline-gates-occam", "M3", "M3", "s", "m", 1, 1, 75.0, 1_460.0),
            cm.Row("pre-m2-draw-setup", "G1-to-M2", "M2", "s", "m", 120, 120, 5.0, 5.0)]


def test_the_scenario_replaces_only_its_items_at_the_rows_per_unit_seconds():
    rows = gate_rows()
    out = g1.gate_m2(rows, g1.gate_counts(10_000.0))
    it = out["items"]
    # Occam: the main set's 27,000 at the low per-unit, the subsample's 6,000 (every B) at the high
    assert it["m2-gate-occam-reproductions"] == pytest.approx((27_000 * 60.0 + 6_000 * 150.0) / 3600)
    assert it["m2-gate-fresh-seed"] == pytest.approx(10_120 * 180.0 / 3600)
    assert it["m2-gate-train-cv"] == pytest.approx(10_120 * 200.0 / 3600)
    assert it["m2-power-topup-draws"] == 0.0
    # every other M2 item at its own low and high; the M3 and G1-to-M2 rows stay out
    assert out["others"] == pytest.approx((4_400.0, 4_700.0))
    fixed = sum(it.values())
    assert out["total"] == pytest.approx((4_400.0 + fixed, 4_700.0 + fixed))
    assert g1.per_unit_check(rows) == pytest.approx(0.0)  # the top-up's hours are per attempt, not per count: not checked
    bad = rows[:1] + [replace(rows[1], hours_low=rows[1].hours_low * 1.01)] + rows[2:]
    assert g1.per_unit_check(bad) == pytest.approx(0.01 / 1.01)
    with pytest.raises(SystemExit):
        g1.gate_m2([r for r in rows if r.id != "m2-gate-train-cv"], g1.gate_counts(10_000.0))
    with pytest.raises(SystemExit):
        g1.gate_m2(rows + [rows[0]], g1.gate_counts(10_000.0))


@dataclass
class FakeInputs:
    items: list


def test_vmix_sensitivity_scales_only_the_two_items_low_rows_and_restores_cp_items(monkeypatch):
    items = [{"id": "m2-gate-occam-reproductions", "predict_rows_per_unit_low": 200, "predict_rows_per_unit_high": 240_000,
              "fits_per_unit": 1},
             {"id": "m2-gate-fresh-seed", "predict_rows_per_unit_low": 600, "predict_rows_per_unit_high": 720_000,
              "fits_per_unit": 3},
             {"id": "m2-gate-train-cv", "predict_rows_per_unit_low": 3_000, "predict_rows_per_unit_high": 3_000,
              "fits_per_unit": 5},
             {"id": "m2-f1-grid", "predict_rows_per_unit_low": 1_000_400, "predict_rows_per_unit_high": 1_000_400,
              "fits_per_unit": 1}]
    before = copy.deepcopy(items)
    sentinel = [{"id": "the module's own list"}]
    monkeypatch.setattr(cp, "ITEMS", sentinel)
    seen = []

    def per_unit(its):  # low per-unit seconds linear in the low rows (10 s + 0.01 s per row)
        b = {it["id"]: it for it in its}
        return {i: 10.0 + 0.01 * b[i]["predict_rows_per_unit_low"] for i in g1.SPLIT_N100 + g1.VMIX_ITEMS}

    def fake_project_all(inp, models, ctx_, primary, f1_rule):
        seen.append({"items": inp.items, "models": models, "ctx": ctx_, "primary": primary, "f1_rule": f1_rule})
        cp.ITEMS = inp.items  # as project_all does
        return gate_rows(per_unit(inp.items))

    monkeypatch.setattr(cm, "project_all", fake_project_all)
    counts = g1.gate_counts(10_000.0)
    gate = {"m2": {("nbal", "full", "N100"): g1.gate_m2(gate_rows(per_unit(items)), counts)}, "counts": {"nbal": counts}}
    out = g1.vmix_sensitivity(FakeInputs(items), "models", "ctx", gate)
    assert cp.ITEMS is sentinel  # compute_projection's module list is put back
    assert items == before  # the caller's items are not changed
    (call,) = seen
    assert (call["primary"], call["f1_rule"], call["models"], call["ctx"]) == (g1.LUNA, "all", "models", "ctx")
    v = (200 + 2_000 + 20_000) / 3
    assert out["v_rows"] == pytest.approx(v) == 7_400.0
    got = {it["id"]: it for it in call["items"]}
    assert got["m2-gate-occam-reproductions"]["predict_rows_per_unit_low"] == pytest.approx(200 * 37)
    assert got["m2-gate-fresh-seed"]["predict_rows_per_unit_low"] == pytest.approx(600 * 37)
    for it in before:  # nothing else changed: the high rows and every other item
        g_it = got[it["id"]]
        assert {k: x for k, x in g_it.items() if k != "predict_rows_per_unit_low"} == \
               {k: x for k, x in it.items() if k != "predict_rows_per_unit_low"}
        if it["id"] not in g1.VMIX_ITEMS:
            assert g_it == it
    d_occ = 27_000 * 0.01 * (200 * 37 - 200) / 3600  # only the main set's low part moves; the subsample is high
    d_fs = 10_120 * 0.01 * (600 * 37 - 600) / 3600
    assert out["items"] == pytest.approx({"m2-gate-occam-reproductions": d_occ, "m2-gate-fresh-seed": d_fs})
    assert out["delta"] == pytest.approx(d_occ + d_fs)
    base = gate["m2"][("nbal", "full", "N100")]["total"]
    assert out["total"] == pytest.approx((base[0] + d_occ + d_fs, base[1] + d_occ + d_fs))

    def failing(inp, *a, **k):
        cp.ITEMS = inp.items
        raise RuntimeError("project_all failed")
    monkeypatch.setattr(cm, "project_all", failing)
    with pytest.raises(RuntimeError):
        g1.vmix_sensitivity(FakeInputs(items), "models", "ctx", gate)
    assert cp.ITEMS is sentinel  # restored on failure too


def flat(x):
    """Every number of a nested result, in a fixed order."""
    if isinstance(x, dict):
        return [v for k in sorted(x) for v in flat(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in flat(y)]
    return [x]


def test_scenario_is_scenario_core_at_the_projections_rho():
    """scenario() (refactored onto scenario_core) gives what scenario_core gives with rho = the 285H's window time over
    the N100's at each end and reading, and the pre-refactor formula's values by hand."""
    rk, need = "full", (1_000.0, 2_000.0)
    rh = {"median": (0.2, 0.25), "q1": (0.18, 0.22), "q3": (0.22, 0.28)}  # (low end, high end)
    slow8 = {"median": 1.75, "q1": 1.7, "q3": 1.8}
    g = SimpleNamespace(N={(g1.LUNA, rk, 0): {"M2": need}},
                        H={(rk, rd, 0): {"M2": (r[0] * need[0], r[1] * need[1])} for rd, r in rh.items()},
                        cal={"slow8": slow8}, util=0.9)
    hrs = g1.window_hours("M2")
    for _, parts in g1.SCENARIOS:
        def sparts(rd, e, parts=parts):
            return [(s, 1.0 if m == "N100" else rh[rd][e] * (slow8[rd] if s == g1.SLOTS_8 else 1.0)) for m, s in parts]
        x, y = g1.scenario(g, parts, rk, "M2"), g1.scenario_core(need, sparts, hrs, 0.9)
        assert set(x) == set(y) and flat(x) == pytest.approx(flat(y))
    x = g1.scenario(g, g1.SCENARIOS[4][1], rk, "M2")  # 285H 8 slots + N100 3 slots, by hand
    cap = [8 * hrs / (rh["median"][e] * 1.75) + 3 * hrs for e in (0, 1)]
    assert x["capacity"] == pytest.approx(cap)
    assert x["multiple"] == pytest.approx((1_000 / cap[0], 2_000 / cap[1]))
    assert x["multiple_iqr"] == pytest.approx((1_000 / (8 * hrs / (0.18 * 1.7) + 3 * hrs),
                                               2_000 / (8 * hrs / (0.28 * 1.8) + 3 * hrs)))
    assert x["days_util"] == pytest.approx(tuple(need[e] / ((8 / (rh["median"][e] * 1.75) + 3) * 24 * 0.9) for e in (0, 1)))


RHO = {"median": (0.2, 0.25, 0.3), "q1": (0.18, 0.22, 0.27), "q3": (0.22, 0.28, 0.33)}  # (low end, high end, replays)


def fake_g(n100=(1_000.0, 2_000.0)) -> SimpleNamespace:
    """A G1 stand-in with the scenario's M2 on the N100 and at the 285H's three readings. The 285H's time over the
    N100's differs between the low and the high end (and for the replay items), so per-end indexing is exercised."""
    items_n = {"m2-gate-fresh-seed": 100.0, "m2-gate-train-cv": 150.0}
    m2 = {("nbal", "full", "N100"): {"total": n100, "items": items_n}}
    for rd, (lo, hi, it) in RHO.items():
        m2[("nbal", "full", rd)] = {"total": (lo * n100[0], hi * n100[1]), "items": {k: it * v for k, v in items_n.items()}}
    return SimpleNamespace(gate={"m2": m2}, cal={"slow8": {"median": 1.75, "q1": 1.7, "q3": 1.8}}, util=0.9)


def test_gate_scenarios_by_hand():
    g = fake_g()
    hrs = g1.window_hours("M2")
    assert hrs == pytest.approx(336.0)
    n3 = g1.gate_scenario(g, g1.SCENARIOS[0][1], "full")
    assert n3["multiple"] == pytest.approx((1_000 / 1_008, 2_000 / 1_008))
    h3 = g1.gate_scenario(g, g1.SCENARIOS[1][1], "full")
    assert h3["capacity"] == pytest.approx([3 * hrs / 0.2, 3 * hrs / 0.25])  # 5,040 and 4,032
    assert h3["multiple"] == pytest.approx((1_000 / (3 * hrs / 0.2), 2_000 / (3 * hrs / 0.25)))
    assert h3["capacity_iqr"] == pytest.approx((3 * hrs / 0.28, 3 * hrs / 0.18))
    assert h3["multiple_iqr"] == pytest.approx((1_000 / (3 * hrs / 0.18), 2_000 / (3 * hrs / 0.28)))
    assert h3["multiple_util"] == pytest.approx((1_000 / 5_040 / 0.9, 2_000 / 4_032 / 0.9))
    assert h3["days"] == pytest.approx((1_000 / (3 / 0.2 * 24), 2_000 / (3 / 0.25 * 24)))
    h8 = g1.gate_scenario(g, g1.SCENARIOS[2][1], "full")
    assert h8["capacity"] == pytest.approx([8 * hrs / (0.2 * 1.75), 8 * hrs / (0.25 * 1.75)])
    both = g1.gate_scenario(g, g1.SCENARIOS[3][1], "full")
    assert both["capacity"] == pytest.approx([5_040 + 1_008, 4_032 + 1_008])


def test_the_split_puts_fresh_seed_and_cv_on_the_n100_and_the_rest_on_the_285h():
    g = fake_g()
    hrs = 336.0
    s3 = g1.split_scenario(g, "full", 3)
    assert s3["n100_hours"] == pytest.approx(250.0) and s3["n100_multiple"] == pytest.approx(250 / 1_008)
    assert s3["n100_multiple_util"] == pytest.approx(250 / 1_008 / 0.9)
    assert s3["h285_needed"] == pytest.approx((750.0, 1_750.0))  # N100 slot-h of the 285H's share
    # its 285H slot-h at the median ratios: the total's low and high ends less the replays (0.3 x 250)
    assert s3["h285_hours"] == pytest.approx((0.2 * 1_000 - 75.0, 0.25 * 2_000 - 75.0))
    assert s3["h285"]["multiple"] == pytest.approx((125 / (3 * hrs), 425 / (3 * hrs)))  # its work over its own slot-h
    assert s3["h285"]["multiple_iqr"] == pytest.approx(((0.18 * 1_000 - 0.27 * 250) / (3 * hrs),
                                                        (0.28 * 2_000 - 0.33 * 250) / (3 * hrs)))
    s8 = g1.split_scenario(g, "full", g1.SLOTS_8)
    assert s8["h285_hours"] == pytest.approx((125 * 1.75, 425 * 1.75))
    assert s8["h285"]["multiple"] == pytest.approx((125 * 1.75 / (8 * hrs), 425 * 1.75 / (8 * hrs)))
    assert s8["n100_hours"] == s3["n100_hours"]


# ------------------------------------------------------------------------------------------- 6 slots: Run A and Run B
STEP_A = ("pool-000", "sandbox:lgbm_default", "sandbox_predict_1000000")  # the heaviest: the longest inner at 3
STEP_C = ("pool-000", "sandbox:lgbm_default", "sandbox_train")
STEP_B = ("pool-000", "sandbox:starter_logistic", "sandbox_train")


def tround(key: str, workers: int, vals: dict) -> dict:
    """A round as h285_g1_timing.load returns it: its group, whether a run is present, and the combined medians."""
    grp = mc.TGroup(key, "285H", "sandbox", workers, (f"timing-x-{key}",), f"round {key}")
    comb = {k: {"n": workers, "seconds": c, "inner": i, "overhead": c - i, "docker": c} for k, (c, i) in vals.items()}
    return {"group": grp, "runs": [{"present": bool(vals)}], "combined": comb}


def run_a(d6_vals=None) -> dict:
    """Synthetic Run A, (call, inner) seconds per step. 6 over 3 (call): A 13/10 = 1.3, C 5.6/4 = 1.4, B 3.2/2 = 1.6;
    inner: A 6.5/5 = 1.3, C 1.2/1 = 1.2, B 0.15/0.1 = 1.5; 8 over 3 (call): A 1.6, C 1.8, B 2.0."""
    d3 = {STEP_A: (10.0, 5.0), STEP_C: (4.0, 1.0), STEP_B: (2.0, 0.1)}
    d6 = {STEP_A: (13.0, 6.5), STEP_C: (5.6, 1.2), STEP_B: (3.2, 0.15)} if d6_vals is None else d6_vals
    d8 = {STEP_A: (16.0, 7.0), STEP_C: (7.2, 1.5), STEP_B: (4.0, 0.2)}
    T = {"d3": tround("d3", 3, d3), "d6": tround("d6", 6, d6), "d8": tround("d8", 8, d8),
         "n100": tround("n100", 3, {k: (20 * c, 20 * i) for k, (c, i) in d3.items()}),
         "cal3": tround("cal3", 3, d3), "cal8": tround("cal8", 8, d8)}
    return {"rounds": T}


def test_six_over_three_reads_run_a_through_h285_g1_timings_series():
    six = g1.six_over_three(run_a())
    s = six["steps"]
    # the steps in key order (A, C, B): 1.3, 1.4, 1.6; type-7 quartiles at positions 0.5 and 1.5
    assert s["values"] == pytest.approx([1.3, 1.4, 1.6])
    assert (s["n"], s["median"], s["q1"], s["q3"], s["min"], s["max"]) == pytest.approx((3, 1.4, 1.35, 1.5, 1.3, 1.6))
    h = six["heavy"]
    assert h["step"] == list(STEP_A)  # the longest compute inside the container at 3 at once
    assert (h["median"], h["q1"], h["q3"]) == pytest.approx((1.3, 1.3, 1.3))  # one value at every reading
    assert h["lowest"] and not h["highest"] and h["inner"] == pytest.approx(1.3)
    assert six["inner_steps"]["median"] == pytest.approx(1.3) and six["eight_same_day"]["median"] == pytest.approx(1.8)
    assert [(p["step"], p["call"], p["inner"]) for p in six["per_step"]] == [
        (list(STEP_A), pytest.approx(1.3), pytest.approx(1.3)), (list(STEP_C), pytest.approx(1.4), pytest.approx(1.2)),
        (list(STEP_B), pytest.approx(1.6), pytest.approx(1.5))]


def test_six_over_three_stops_without_a_6_round_or_a_heaviest_ratio():
    with pytest.raises(SystemExit):
        g1.six_over_three(run_a({}))  # the 6-container round did not run
    with pytest.raises(SystemExit):  # the heaviest step has no 6-container value
        g1.six_over_three(run_a({STEP_C: (5.6, 1.2), STEP_B: (3.2, 0.15)}))


RUN_A_CELLS = ["| call, 6 / 3, same day | 3 | 1.400 | 1.300 | 1.600 |",
               "sandbox:lgbm_default sandbox_predict_1000000, has 6 / 3: the whole call 1.300",
               "| sandbox:lgbm_default | sandbox_predict_1000000 | 1.300 | 1.300 | ",
               "| sandbox:lgbm_default | sandbox_train | 1.400 | 1.200 | ",
               "| sandbox:starter_logistic | sandbox_train | 1.600 | 1.500 | "]


def test_run_a_checks_regenerate_and_find_the_printed_cells(monkeypatch):
    d6 = run_a()
    six = g1.six_over_three(d6)
    committed = "\n".join(c + "x" for c in RUN_A_CELLS) + "\n"
    files = g1.Files()
    monkeypatch.setattr(files, "read", lambda label, path: committed.encode("utf-8"))
    monkeypatch.setattr(g1.ht, "build_summary", lambda d: committed)
    regen, cells = g1.run_a_checks(d6, six, files)
    assert regen["identical"] and cells["identical"] and cells["diff"] is None
    monkeypatch.setattr(g1.ht, "build_summary", lambda d: committed + "more\n")
    regen, _ = g1.run_a_checks(d6, six, files)
    assert not regen["identical"] and regen["diff"].startswith("line ")
    short = "\n".join(RUN_A_CELLS[:1] + RUN_A_CELLS[2:]) + "\n"  # the heaviest step's sentence missing
    monkeypatch.setattr(files, "read", lambda label, path: short.encode("utf-8"))
    _, cells = g1.run_a_checks(d6, six, files)
    assert not cells["identical"] and "has 6 / 3: the whole call 1.300" in cells["diff"]


SLOW6 = {"steps": {"median": 1.5, "q1": 1.4, "q3": 1.6}, "heavy": {"median": 1.35, "q1": 1.35, "q3": 1.35}}
SLOW8 = {"median": 1.75, "q1": 1.7, "q3": 1.8}


def test_the_scenario_lists_keep_the_3_and_8_slot_scenarios_and_add_four_6_slot_ones():
    names = [n for n, _ in g1.ALL_SCENARIOS]
    assert [n for n in names if n in dict(g1.SCENARIOS)] == [n for n, _ in g1.SCENARIOS]  # same order as before
    assert len(names) == 9 and set(names) == set(dict(g1.SCENARIOS)) | set(dict(g1.SCENARIOS_6))
    assert [p for _, ps in g1.SCENARIOS_6 for p in ps if p[0] == "285H"] == [("285H", 6, "steps"), ("285H", 6, "heavy")] * 2
    assert g1.MACHINE_CONFIGS_ALL == (("N100", 3), ("285H", 3), ("285H", 6, "steps"), ("285H", 6, "heavy"), ("285H", 8))


def test_slowdown_by_slot_count_and_the_run_b_factor():
    g = SimpleNamespace(cal={"slow8": SLOW8}, slow6=SLOW6)
    assert g1.slowdown(g, 3, "q1") == 1.0
    assert g1.slowdown(g, 8, "q3") == 1.8
    assert g1.slowdown(g, 6, "q1", "steps") == 1.4 and g1.slowdown(g, 6, "q3", "heavy") == 1.35
    assert g1.slowdown(g, 6, "median", "steps", 1.05) == pytest.approx(1.5 * 1.05)
    assert g1.part(("N100", 3)) == ("N100", 3, None, 1.0)
    assert g1.part(("285H", 6, "heavy", 1.2)) == ("285H", 6, "heavy", 1.2)
    both = (("285H", 6, "steps"), ("N100", 3))
    assert g1.with_soak(both, 1.05) == (("285H", 6, "steps", 1.05), ("N100", 3))
    assert g1.with_soak(g1.SCENARIOS[4][1], 1.05) == g1.SCENARIOS[4][1]  # 8 slots and the N100: unchanged


def proj_g(rk="full", need=(1_000.0, 2_000.0)) -> SimpleNamespace:
    rh = {"median": (0.2, 0.25), "q1": (0.18, 0.22), "q3": (0.22, 0.28)}  # (low end, high end)
    return SimpleNamespace(N={(g1.LUNA, rk, 0): {"M2": need}},
                           H={(rk, rd, 0): {"M2": (r[0] * need[0], r[1] * need[1])} for rd, r in rh.items()},
                           cal={"slow8": SLOW8}, slow6=SLOW6, util=0.9)


def test_six_slot_scenarios_by_hand():
    g, hrs = proj_g(), g1.window_hours("M2")
    assert g1.rho(g, "full", "median", 0, "M2", 0, 6, "steps") == pytest.approx(0.2 * 1.5)
    alone = dict(g1.SCENARIOS_6_ALONE)
    x = g1.scenario(g, alone["285H alone, 6 slots (6/3: median over the steps)"], "full", "M2")
    assert x["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.5), 6 * hrs / (0.25 * 1.5)])
    assert x["multiple"] == pytest.approx((1_000 * 0.2 * 1.5 / (6 * hrs), 2_000 * 0.25 * 1.5 / (6 * hrs)))
    # the IQR ends: the low reading at the Q1 ratios and Q1 6-over-3, the high at the Q3 ones
    assert x["multiple_iqr"] == pytest.approx((1_000 * 0.18 * 1.4 / (6 * hrs), 2_000 * 0.28 * 1.6 / (6 * hrs)))
    y = g1.scenario(g, alone["285H alone, 6 slots (6/3: heaviest step)"], "full", "M2")
    assert y["multiple_iqr"] == pytest.approx((1_000 * 0.18 * 1.35 / (6 * hrs), 2_000 * 0.28 * 1.35 / (6 * hrs)))
    both = dict(g1.SCENARIOS_6_N100)["285H 6 slots (6/3: heaviest step) + N100 3 slots"]
    z = g1.scenario(g, both, "full", "M2")
    assert z["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.35) + 3 * hrs, 6 * hrs / (0.25 * 1.35) + 3 * hrs])
    assert z["days"] == pytest.approx(tuple(n / ((6 / (r * 1.35) + 3) * 24) for n, r in ((1_000, 0.2), (2_000, 0.25))))
    # Run B's factor: exactly proportional on the 285H alone; with the N100 only the 285H's share moves
    xs = g1.scenario(g, g1.with_soak(alone["285H alone, 6 slots (6/3: median over the steps)"], 1.05), "full", "M2")
    assert xs["multiple"] == pytest.approx(tuple(1.05 * m for m in x["multiple"]))
    zs = g1.scenario(g, g1.with_soak(both, 1.05), "full", "M2")
    assert zs["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.35 * 1.05) + 3 * hrs, 6 * hrs / (0.25 * 1.35 * 1.05) + 3 * hrs])


def test_six_slot_gate_scenarios_and_split_by_hand():
    g = fake_g()
    g.slow6 = SLOW6
    hrs = 336.0
    alone = dict(g1.SCENARIOS_6_ALONE)
    x = g1.gate_scenario(g, alone["285H alone, 6 slots (6/3: median over the steps)"], "full")
    assert x["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.5), 6 * hrs / (0.25 * 1.5)])
    assert x["multiple_iqr"] == pytest.approx((1_000 / (6 * hrs / (0.18 * 1.4)), 2_000 / (6 * hrs / (0.28 * 1.6))))
    both = dict(g1.SCENARIOS_6_N100)["285H 6 slots (6/3: heaviest step) + N100 3 slots"]
    y = g1.gate_scenario(g, both, "full")
    assert y["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.35) + 1_008, 6 * hrs / (0.25 * 1.35) + 1_008])
    ys = g1.gate_scenario(g, g1.with_soak(both, 1.2), "full")
    assert ys["capacity"] == pytest.approx([6 * hrs / (0.2 * 1.35 * 1.2) + 1_008, 6 * hrs / (0.25 * 1.35 * 1.2) + 1_008])
    s6 = g1.split_scenario(g, "full", 6, s6="steps")
    assert s6["n100_hours"] == pytest.approx(250.0)  # the N100's share does not depend on the 285H's slots
    assert s6["h285_hours"] == pytest.approx((125 * 1.5, 425 * 1.5))
    assert s6["h285"]["multiple"] == pytest.approx((125 * 1.5 / (6 * hrs), 425 * 1.5 / (6 * hrs)))
    assert s6["h285"]["multiple_iqr"] == pytest.approx(((0.18 * 1_000 - 0.27 * 250) * 1.4 / (6 * hrs),
                                                        (0.28 * 2_000 - 0.33 * 250) * 1.6 / (6 * hrs)))
    h6 = g1.split_scenario(g, "full", 6, s6="heavy")
    assert h6["h285"]["multiple_iqr"] == pytest.approx(((0.18 * 1_000 - 0.27 * 250) * 1.35 / (6 * hrs),
                                                        (0.28 * 2_000 - 0.33 * 250) * 1.35 / (6 * hrs)))


def test_loops_in_flight_at_six_slots():
    g = SimpleNamespace(per_attempt={("N100", "full"): 270.0, ("median", "full"): 50.0, ("q1", "full"): 45.0,
                                     ("q3", "full"): 56.0},
                        latency={"mean": 70.0}, other=[4.0, 6.0], cal={"slow8": SLOW8}, slow6=SLOW6)
    assert g1.flight(g, "285H", 6, "full", "median", s6="steps") == pytest.approx((6 * (70 + 75) / 75, 75.0))
    assert g1.flight(g, "285H", 6, "full", "q1", s6="steps")[1] == pytest.approx(45 * 1.4)
    assert g1.flight(g, "285H", 6, "full", "median", with_other=True, s6="heavy") == pytest.approx(
        (6 * (75 + 67.5) / 67.5, 67.5))
    assert g1.flight(g, "285H", 8, "full", "median")[1] == pytest.approx(50 * 1.75)  # as before
    assert g1.flight(g, "N100", 3, "full", "median") == pytest.approx((3 * (70 + 270) / 270, 270.0))


SOAK_HEAD_ROWS = ["| train | inner | 50 | 1.000 | 250 | 1.010 | 1.010 | 0.990-1.030 |",
                  "| train | call | 50 | 4.000 | 250 | 3.800 | 0.950 | 0.930-0.970 |",
                  "| predict | inner | 48 | 60.000 | 260 | 63.600 | 1.060 | 1.040-1.100 |",
                  "| predict | call | 48 | 64.000 | 260 | 67.200 | 1.050 | 1.040-1.090 |"]
SOAK_FIRST_ROWS = ["| train | inner | pass 0 | 6 | 0.800 | 2026-10-11 22:50:37 | 0.1 | 1.010 | 1.263 |",
                   "| train | inner | passes 0-1 | 12 | 0.900 | 2026-10-11 22:51:45 | 1.3 | 1.010 | 1.122 |",
                   "| train | call | pass 0 | 6 | 5.000 | 2026-10-11 22:50:37 | 0.1 | 3.800 | 0.760 |",
                   "| train | call | passes 0-1 | 12 | 4.750 | 2026-10-11 22:51:45 | 1.3 | 3.800 | 0.800 |",
                   "| predict | inner | pass 0 | 6 | 50.000 | 2026-10-11 22:51:42 | 1.2 | 63.600 | 1.272 |",
                   "| predict | inner | passes 0-1 | 12 | 52.500 | 2026-10-11 22:52:50 | 2.3 | 63.600 | 1.211 |",
                   "| predict | call | pass 0 | 6 | 53.000 | 2026-10-11 22:51:42 | 1.2 | 67.200 | 1.268 |",
                   "| predict | call | passes 0-1 | 12 | 56.000 | 2026-10-11 22:52:50 | 2.3 | 67.200 | 1.200 |"]


SOAK_COND_HEAD = ("| file | UTC | power plan | AC power-mode overlay | battery (status, %) | docker NCPU | docker MemTotal "
                  "(GiB) | docker | image | WSL | .wslconfig | vmmemWSL (GiB) | commit % |")
SOAK_COND_ROWS = ["| conditions-x-end.json | 2026-10-12 00:51:48 | Balanced | ded5 | 2, 100 | 16 | 19.53 | 29.8.2 | sha256:e1 | "
                  "WSL version: 3.0.1.0 | memory=20GB | 3.95 | 59.6 |",  # an end row first: the start row is picked by name
                  "| conditions-x-start.json | 2026-10-11 22:50:28 | Balanced | ded5 | 2, 100 | 16 | 19.53 | 29.8.2 | "
                  "sha256:e1 | WSL version: 3.0.1.0 | memory=20GB | 2.30 | 54.8 |"]


def soak_text(head=None, first=None, memory=True, conditions=None) -> str:
    L = ["# Heavy fixed load on the 285H: heavy-x", "", "## Headline: the last hour against the first 10 minutes", "",
         "| step | measure | first 10 min: calls | median (s) | last 60 min: calls | median (s) | last / first | "
         "bootstrap 2.5-97.5% |", "|---|---|---:|---:|---:|---:|---:|---|"] + (SOAK_HEAD_ROWS if head is None else head)
    L += ["", "## Exploratory: the first passes", "",
          "| step | measure | passes | calls | median (s) | last of these calls ended (UTC) | minutes from start | "
          "last 60 min: median (s) | last hour / first passes |", "|---|---|---|---:|---:|---|---:|---:|---:|"]
    L += SOAK_FIRST_ROWS if first is None else first
    if memory:
        L += ["", "## Memory", "", "- WSL (vmmemWSL private bytes): peak 4.10 GiB at 2026-10-11 23:25:30 UTC; first 2.30"]
    cond = [SOAK_COND_HEAD, "|---|---|---|---|---|---:|---:|---|---|---|---|---:|---:|"] + SOAK_COND_ROWS \
        if conditions is None else conditions
    if cond:
        L += ["", "## Conditions at each session's start and end", ""] + cond + ["", "The calibration recorded ..."]
    return "\n".join(L) + "\n"


def write_soak(root, text: str, sha: str | None = None, workers=(6,), run=g1.SOAK_RUN) -> None:
    d = root / g1.SOAK_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.md").write_bytes(text.encode("utf-8"))
    meta = {"run_id": run, "script": "analysis/soak.py",
            "outputs": {"summary.md": {"sha256": sha or hashlib.sha256(text.encode("utf-8")).hexdigest()}},
            "sessions": [{"event": "start", "workers": w} for w in workers] + [{"event": "end"}]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_run_b_is_read_from_its_committed_summary_with_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(g1, "REPO_ROOT", tmp_path)
    write_soak(tmp_path, soak_text())
    files = g1.Files()
    s = g1.read_soak(files)
    R = s["readings"]
    # the predict step's whole call: the headline row and the first two passes' row; inside the container beside them
    assert (R["headline"]["factor"], R["headline"]["inner"]) == (1.05, 1.06)
    assert (R["first"]["factor"], R["first"]["inner"]) == (1.2, 1.211)
    assert R["first"]["row"]["calls"] == 12 and R["first"]["row"]["minutes"] == 2.3
    assert R["headline"]["row"]["boot"] == (1.04, 1.09)
    assert s["wsl_peak_gib"] == 4.10 and s["workers"] == [6]
    # the first session's start row (before its workers ran), not the end row printed above it
    assert s["start"] == {"file": "conditions-x-start.json", "utc": "2026-10-11 22:50:28", "wsl_gib": 2.30,
                          "memtotal_gib": 19.53}
    assert s["wsl_start_gib"] == 2.30
    assert all(c["identical"] for c in s["checks"]) and len(s["checks"]) == 3
    assert f"{g1.SOAK_DIR}/summary.md" in files.inputs and f"{g1.SOAK_DIR}/meta.json" in files.inputs
    assert files.inputs[f"{g1.SOAK_DIR}/summary.md"]["sha256"] == s["sha256"] == s["meta_sha256"]


def test_run_b_checks_fail_on_a_wrong_hash_run_workers_or_printed_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(g1, "REPO_ROOT", tmp_path)
    write_soak(tmp_path, soak_text(), sha="0" * 64, workers=(6, 3))
    sha, who, ratios = g1.read_soak(g1.Files())["checks"]
    assert not sha["identical"] and not who["identical"] and ratios["identical"]
    bad = [r.replace("| 1.050 |", "| 1.080 |") for r in SOAK_HEAD_ROWS]
    write_soak(tmp_path, soak_text(head=bad))
    s = g1.read_soak(g1.Files())
    assert s["readings"]["headline"]["factor"] == 1.08  # read as printed
    assert not s["checks"][2]["identical"] and s["checks"][2]["diff"] == "differ: predict call"


def test_run_b_stops_when_a_section_or_a_needed_row_is_missing():
    with pytest.raises(SystemExit):
        g1.soak_tables(soak_text().replace("## Exploratory: the first passes", "## Something else"))
    with pytest.raises(SystemExit):  # the first-pass row of the predict call
        g1.soak_tables(soak_text(first=[r for r in SOAK_FIRST_ROWS if not r.startswith("| predict | call | passes 0-1")]))
    with pytest.raises(SystemExit):  # the same row twice
        g1.soak_tables(soak_text(head=SOAK_HEAD_ROWS + SOAK_HEAD_ROWS[3:]))
    assert g1.soak_tables(soak_text(memory=False))["wsl_peak_gib"] is None


def test_run_bs_start_conditions_are_read_by_column_name_or_not_at_all():
    assert g1.soak_tables(soak_text(conditions=[]))["start"] is None  # no conditions section
    only_end = [SOAK_COND_HEAD, "|---|", SOAK_COND_ROWS[0]]
    assert g1.soak_tables(soak_text(conditions=only_end))["start"] is None  # no start row
    no_col = [SOAK_COND_HEAD.replace("vmmemWSL (GiB)", "WSL memory"), "|---|"] + SOAK_COND_ROWS
    assert g1.soak_tables(soak_text(conditions=no_col))["start"] is None  # the column renamed
    bad = [SOAK_COND_HEAD, "|---|", SOAK_COND_ROWS[1].replace("| 2.30 |", "| n/a |")]
    assert g1.soak_tables(soak_text(conditions=bad))["start"] is None  # not a number
    # columns found by name, wherever they are
    lines = [SOAK_COND_HEAD, "|---|", SOAK_COND_ROWS[1]]
    swap = [" | ".join(reversed(x.strip("| ").split(" | "))).join(("| ", " |")) for x in lines]
    st = g1.soak_tables(soak_text(conditions=swap))["start"]
    assert (st["wsl_gib"], st["memtotal_gib"]) == (2.30, 19.53)


def test_a_printed_ratio_is_checked_against_the_printed_medians_rounding():
    assert g1.printed_quotient_ok(74.936, 72.400, 1.035)
    assert g1.printed_quotient_ok(1.365, 1.357, 1.007)  # 1.0059 from the printed medians, 1.007 possible unrounded
    assert not g1.printed_quotient_ok(1.365, 1.357, 1.009)
    assert not g1.printed_quotient_ok(74.936, 72.400, 1.037)


# ------------------------------------------------------------------------------------- rendering the 6-slot parts
RENDER_D6 = {STEP_A: (13.0, 6.75), STEP_C: (5.6, 1.2), STEP_B: (3.2, 0.15)}  # A: call 1.3, inner 1.35, overhead 1.25
PROJ_RH = {"median": (0.19, 0.24), "q1": (0.17, 0.21), "q3": (0.21, 0.27)}  # the projection's 285H time over the N100's
PROJ_NEED = {"M2": (10_000.0, 20_000.0), "M3": (5_000.0, 9_000.0)}
GATE_A = {"nbal": 1.0, "lo": 0.9, "hi": 1.1, "pooled": 0.95}
SIX_ALONE = "285H alone, 6 slots (6/3: median over the steps)"
HEAVY_ALONE = "285H alone, 6 slots (6/3: heaviest step)"
HEAVY_N100 = "285H 6 slots (6/3: heaviest step) + N100 3 slots"


def cstats(med, q1, q3, n=6) -> dict:
    return {"n": n, "median": med, "q1": q1, "q3": q3, "min": q1 - 0.01, "max": q3 + 0.01}


def render_g(tmp_path, monkeypatch, soak=None) -> SimpleNamespace:
    """A G1 stand-in that the 6-slot rendering runs on: the projection's needed work at every descoping step (each step
    5% less) with the 285H's time at the three readings (PROJ_RH), Run A from synthetic rounds through six_over_three
    (steps 1.4 [1.35-1.5], heaviest 1.3), Run B read from a synthetic committed summary (factors 1.05 and 1.2), the
    gate-design scenario at every A reading (RHO), and the loops-in-flight inputs."""
    monkeypatch.setattr(g1, "REPO_ROOT", tmp_path)
    write_soak(tmp_path, soak or soak_text())
    sk = g1.read_soak(g1.Files())
    N, H = {}, {}
    for rk, f in (("full", 1.0), ("prefix", 0.8)):
        for step in range(len(cm.DESCOPE) + 1):
            d = f * (1 - 0.05 * step)
            N[(g1.LUNA, rk, step)] = {w: (v[0] * d, v[1] * d) for w, v in PROJ_NEED.items()}
            for rd, r in PROJ_RH.items():
                H[(rk, rd, step)] = {w: (r[0] * v[0] * d, r[1] * v[1] * d) for w, v in PROJ_NEED.items()}
    m2 = {}
    for ak, fa in GATE_A.items():
        for rk, fr in (("full", 1.0), ("prefix", 0.85)):
            n100 = (10_000.0 * fa * fr, 20_000.0 * fa * fr)
            items = {"m2-gate-fresh-seed": 1_000.0 * fa, "m2-gate-train-cv": 1_500.0 * fa}
            m2[(ak, rk, "N100")] = {"total": n100, "items": items}
            for rd, (lo, hi, it) in RHO.items():
                m2[(ak, rk, rd)] = {"total": (lo * n100[0], hi * n100[1]), "items": {k: it * v for k, v in items.items()}}
    summary = {"loops": 10, "nbal": 30.0, "ci": (24.0, 37.0), "pooled": 28.5,
               "A": {ak: 10_800.0 * fa for ak, fa in GATE_A.items()}}
    mem = {"docker_memtotal_bytes": int(19.53 * 2**30), "wslconfig_memory": "20GB", "container_memory": "3g",
           "container_gib": 3.0, "run_b_wsl_peak_gib": sk["wsl_peak_gib"], "run_b_wsl_start_gib": sk["wsl_start_gib"]}
    cal = {k: cstats(*v) for k, v in {"train": (0.18, 0.15, 0.19), "predict": (0.2, 0.18, 0.23), "score": (0.32, 0.3, 0.37),
                                      "startup": (0.12, 0.11, 0.14), "host": (0.3, 0.23, 0.34)}.items()}
    cal["slow8"] = cstats(1.75, 1.7, 1.8)
    per = {("N100", "full"): 270.0, ("N100", "prefix"): 190.0}
    for rd, (c_full, c_pre) in {"median": (50.0, 35.0), "q1": (44.0, 31.0), "q3": (56.0, 40.0)}.items():
        per[(rd, "full")], per[(rd, "prefix")] = c_full, c_pre
    return SimpleNamespace(N=N, H=H, cal=cal, slow6=g1.six_over_three(run_a(RENDER_D6)), soak=sk, util=0.9, memory=mem,
                           gate={"m2": m2, "summary": summary}, per_attempt=per,
                           latency={"mean": 70.0, "median": 65.0, "n": 1_570, "api_diff": 0, "failed_rows": 3},
                           other=[4.0, 6.0], lu=[{"predict": 200.0, "total": 270.0}, {"predict": 214.0, "total": 283.4}],
                           ctx=SimpleNamespace(F=7.58), pilot=SimpleNamespace(config={"loops_in_flight": 6}), sessions=[])


def text_of(lines: list[str]) -> str:
    return "\n".join(lines)


def m6(g, rk, w, s6, factor=None, step=0, n100=False) -> str:
    """A 6-slot scenario's multiple cell built from explicit parts (not the module's scenario lists)."""
    p = ("285H", 6, s6) if factor is None else ("285H", 6, s6, factor)
    return g1.rng2(*g1.scenario(g, (p,) + ((("N100", 3),) if n100 else ()), rk, w, step)["multiple"])


def test_section3_renders_run_as_two_readings_the_heavy_step_caveat_rho_and_memory(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    t = text_of(g1.section3(g))
    assert ("| 6 at once against 3 (every component): median over the steps | call 6 / 3, Run A's timing suite sandbox "
            "steps on the 285H, same day (`g1-timing-20261011-h285`) | 3 | 1.400 | 1.350 | 1.500 | 1.300-1.600 |") in t
    assert ("| 6 at once against 3 (every component): heaviest step | call 6 / 3 of the heaviest step, sandbox:lgbm_default "
            "sandbox_predict_1000000 (the longest compute inside the container at 3 at once) | 1 | 1.300 | — | — | — | the "
            "other reading of the 6-slot scenarios: one step, so the same value at every reading of the ratios; the lowest "
            "6 / 3 of the 3 steps |") in t
    assert ("6 at once over 3 at once, the whole call (inside the container in brackets): sandbox:lgbm_default "
            "sandbox_predict_1000000 1.300 (1.350); sandbox:lgbm_default sandbox_train 1.400 (1.200); "
            "sandbox:starter_logistic sandbox_train 1.600 (1.500). Inside the container the median over the steps is "
            "1.350 (1.200-1.500) and the heaviest step's 1.350; not applied, since the projection's slot time is the "
            "whole call. ") in t
    assert ("At the heaviest step the per-container overhead is 5.000 s of the 3-at-once call's 10.000 s (50%), and its "
            "6 / 3 is 1.250 against 1.350 inside the container, which pulls the step's whole-call 6 / 3 down to 1.300, "
            "the lowest of the 3 steps. luna's attempts spend 207.0 of their 276.7 slot-s per attempt on the N100 in the "
            "predict container (section 1; compute_measured's fixed part per predict container, F, is 7.6 s), so if "
            "their predict calls slowed at 6 as this step's compute did, their 6 / 3 would be nearer 1.350, 1.038x the "
            "heaviest-step reading, which would raise that reading's 285H-alone multiples by the same factor. The "
            "heaviest step is thus the more optimistic of the two readings (the smaller multiples), not a stand-in for "
            "heavy proposals. Applying another ratio would be a separate proposal. Run A's own 8 over 3 of the whole "
            "call, the same day, is 1.800 (1.600-2.000), beside the calibration's 1.750 that the 8-slot rows use.") in t
    assert ("| window | scoring | rho, median ratios (low-high reading) | Q1 ratios | Q3 ratios | 6 slots (6/3: median over "
            "the steps), median | 6 slots (6/3: heaviest step), median | 8 slots, median |") in t
    assert "| M2 | F1 full stream | 0.190-0.240 | 0.170-0.210 | 0.210-0.270 | 0.266-0.336 | 0.247-0.312 | " in t
    assert ("At Run B's start, before its workers ran, WSL's process already held 2.30 GiB (vmmemWSL private bytes, its "
            "conditions table), more than the 1.5 GiB 6 containers at the limit would leave.") in t
    assert "peaked WSL's private bytes at 4.10 GiB (its summary)" in t


def test_the_heavy_step_caveat_follows_run_as_values(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    g.slow6 = g1.six_over_three(run_a())  # the heaviest step's overhead and inner 6 / 3 both 1.3
    t = g1.heavy_caveat(g)
    assert ("and its 6 / 3 is 1.300 against 1.300 inside the container, so the step's whole-call 6 / 3 is 1.300, the "
            "lowest of the 3 steps.") in t and "pulls" not in t
    assert "nearer 1.300, 1.000x the heaviest-step reading" in t and "more optimistic" in t
    g.slow6 = g1.six_over_three(run_a({STEP_A: (17.0, 8.0), STEP_C: (5.6, 1.2), STEP_B: (3.2, 0.15)}))  # A the highest
    t = g1.heavy_caveat(g)
    assert "the lowest" not in t and "more optimistic" not in t and t.endswith("a separate proposal. ")
    hl = g1.h285_headline(g)
    assert "1.70x at its heaviest step), so 6 slots hold" in hl  # no 'lowest' clause without the condition
    g.slow6["heavy"]["overhead"] = None
    assert g1.heavy_caveat(g) == ""


def test_section2_gives_the_descoping_steps_at_6_slots_too(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    t = text_of(g1.descope_six(g))
    head = ("| cumulative step | M2: 285H 6 (6/3: median over the steps) | 285H 6 (6/3: heaviest step) | M3: 285H 6 "
            "(6/3: median over the steps) | 285H 6 (6/3: heaviest step) |")
    assert t.count(head) == 2 and "F1 full stream:" in t and "prefix scoring:" in t
    # by hand: M2 = 10,000 x 0.19 x 1.4 / (6 x 336) = 1.32 ... ; M3 over 6 x 216 slot-h
    assert "| 0. as projected | 1.32-3.33 | 1.23-3.10 | 1.03-2.33 | 0.95-2.17 |" in t
    for rk in ("full", "prefix"):
        for step in range(1, len(cm.DESCOPE) + 1):
            row = (f"| {step}. {cm.DESCOPE[step - 1]} | " + " | ".join(m6(g, rk, w, s6, step=step) for w in g1.WINDOWS
                                                                      for s6 in ("steps", "heavy")) + " |")
            assert row in t


def test_section4_shows_run_bs_readings_with_the_train_ratio_branches(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    t = text_of(g1.soak_section(g))
    assert "Run B (`heavy-20261011-h285`, docs/h285-g1-runs.md §3) ran 6 workers on the 285H for 2 hours" in t
    assert f"(SHA256 {g.soak['sha256'][:12]}…, the one its meta.json records: section 7)" in t
    assert ("Run B: last 60 min over the first 10 min: 1.050 (67.200 s over 64.000 s; inside the container 1.060); Run B, "
            "exploratory: last 60 min over the first two passes: 1.200 (67.200 s over 56.000 s, 12 calls ending within "
            "2.3 minutes of the start; inside the container 1.211). ") in t
    assert ("The train step's ratios are not applied (its calls are a few seconds, mostly container start-up): 0.950 for "
            "the whole call and 1.010 inside the container in the headline, 0.800 and 1.122 over the first two passes; "
            "the train step's whole-call ratios are below the predict step's, so applying the predict ratio to the train "
            "share too errs upward. ") in t
    assert ("| window | scenario | scoring | as measured | x 1.050 (Run B: last 60 min over the first 10 min) | x 1.200 (Run "
            "B, exploratory: last 60 min over the first two passes) |") in t
    # by hand: 1.32-3.33 times 1.05 and 1.2; the heaviest step's 1.23-3.10 likewise
    assert f"| M2 | {SIX_ALONE} | F1 full stream | 1.32-3.33 | 1.39-3.50 | 1.58-4.00 |" in t
    assert f"| M2 | {HEAVY_ALONE} | F1 full stream | 1.23-3.10 | 1.29-3.25 | 1.47-3.71 |" in t
    assert (f"| M3 | {HEAVY_N100} | prefix scoring | {m6(g, 'prefix', 'M3', 'heavy', n100=True)} | "
            f"{m6(g, 'prefix', 'M3', 'heavy', 1.05, n100=True)} | {m6(g, 'prefix', 'M3', 'heavy', 1.2, n100=True)} |") in t
    assert len([x for x in t.splitlines() if x.startswith("| M")]) == 16  # 2 windows x 4 scenarios x 2 rules
    # the train step's whole-call ratio above the predict step's: the train sentence without the 'errs upward' clause
    up = [SOAK_HEAD_ROWS[0], "| train | call | 50 | 4.000 | 250 | 4.400 | 1.100 | 1.080-1.120 |"] + SOAK_HEAD_ROWS[2:]
    t = text_of(g1.soak_section(render_g(tmp_path, monkeypatch, soak=soak_text(head=up))))
    assert ("1.100 for the whole call and 1.010 inside the container in the headline, 0.800 and 1.122 over the first two "
            "passes. Why the later calls") in t and "errs upward" not in t
    # no train rows: no train sentence
    t = text_of(g1.soak_section(render_g(tmp_path, monkeypatch, soak=soak_text(head=SOAK_HEAD_ROWS[2:],
                                                                               first=SOAK_FIRST_ROWS[4:]))))
    assert "train step" not in t and "(sensitivity)" in t


def test_the_headline_bullets_show_the_6_slot_figures(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    h = g1.h285_headline(g)
    assert ("- **The 285H** takes 0.190 of the N100's time for M2's work (full stream, median ratios, 3 at once; section "
            "3), so 3 of its slots hold 5,305 N100-equivalent slot-h in M2. At 6 at once (Run A) each container ran 1.40x "
            "slower than at 3 (the median over the timing suite's steps; 1.30x at its heaviest step, the lowest of the "
            "steps, as its container overhead slowed less than its compute: section 3), so 6 slots hold 7,579 (8,162 at "
            "the heaviest step's ratio; neither reading is chosen here). At 8 at once each container ran 1.75x slower "
            "than at 3, so 8 slots hold 8,084. But 8 containers at the sandbox's 3g limit (24 GiB) exceed the 19.5 GiB "
            "Docker has on the 285H; 6 at that limit (18 GiB) would leave 1.5 GiB of it, less than the 2.30 GiB WSL held "
            "at Run B's start, before its workers ran; whether 6 fit is not measured (section 3).") == h
    s = g1.soak_headline(g)
    assert ("its predict calls in the last hour took 1.050x as long as in the first 10 minutes (the whole call; 1.060 "
            "inside the container) and, exploratory, 1.200x as long as in the workers' first two passes (1.211). With "
            "every 6-slot component times these, M2's 285H-alone 6-slot multiple on the full stream goes from 1.32-3.33 "
            "to 1.39-3.50 or 1.58-4.00 (6/3 median over the steps), and from 1.23-3.10 to 1.29-3.25 or 1.47-3.71 "
            "(heaviest step).") in s
    gh = g1.gate_headline(g)
    # the gate scenario's own rho (RHO), not the projection's: 10,000 x 0.2 x 1.4 / 2,016 = 1.39 ...
    assert "on the 285H with 3 slots, 1.39-3.47 with 6 (6/3 median over the steps; 1.29-3.22 at the heaviest step) and " in gh
    # the split: the 285H's share (1,250 and 4,250 285H slot-h at 3) x 1.4 or 1.3 over 6 x 336
    assert "(3 slots), 0.87-2.95 or 0.81-2.74 (6 slots, 6/3 median over the steps or heaviest step) or " in gh


def test_section11_gives_the_6_slot_tables(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    t = text_of(g1.gate_six_table(g))
    assert ("the median over the timing suite's steps (1.400; its quartiles at the IQR ends) and the heaviest step's "
            "(1.300, at every reading).") in t
    assert ("| scenario | scoring | multiple at 100%, as measured | x 1.050 (Run B: last 60 min over the first 10 min) | "
            "x 1.200 (Run B, exploratory: last 60 min over the first two passes) |") in t
    assert f"| {SIX_ALONE} | F1 full stream | 1.39-3.47 | 1.46-3.65 | 1.67-4.17 |" in t
    # with the N100: 10,000 / (2,016 / (0.2 x 1.3) + 1,008) = 1.14, ...
    assert f"| {HEAVY_N100} | F1 full stream | 1.14-2.77 | 1.19-2.89 | 1.34-3.24 |" in t
    assert len([x for x in t.splitlines() if x.startswith("| 285H")]) == 8
    t = text_of(g1.gate_six_a_table(g))
    assert ("| scoring | A | M2 needed | 285H alone, 6 slots (6/3: median over the steps) | 285H alone, 6 slots (6/3: "
            "heaviest step) | 285H 6 slots (6/3: median over the steps) + N100 3 slots | 285H 6 slots (6/3: heaviest "
            "step) + N100 3 slots |") in t
    assert "| F1 full stream | n-balanced mean: 10,800 | 10,000-20,000 | 1.39-3.47 | 1.29-3.22 | " in t
    cells = [g1.rng2(*g1.gate_scenario(g, ps, "prefix", "lo")["multiple"])
             for ps in ((("285H", 6, "steps"),), (("285H", 6, "heavy"),), (("285H", 6, "steps"), ("N100", 3)),
                        (("285H", 6, "heavy"), ("N100", 3)))]
    assert "| prefix scoring | 95% interval, low end: 9,720 | 7,650-15,300 | " + " | ".join(cells) + " |" in t
    t = text_of(g1.split_six_table(g))
    assert ("| scoring | A | 285H 6 slots (6/3: median over the steps): its share, 285H slot-h at 6 at once (median "
            "ratios) | multiple at 100% [IQR ends] | at 90% | 285H 6 slots (6/3: heaviest step): its share, 285H slot-h at "
            "6 at once (median ratios) | multiple at 100% [IQR ends] | at 90% |") in t
    assert ("| F1 full stream | n-balanced mean: 10,800 | 1,750-5,950 | 0.87-2.95 [0.75-3.55] | 0.96-3.28 | 1,625-5,525 | "
            "0.81-2.74 [0.73-3.08] | 0.90-3.05 |") in t
    assert len(t.splitlines()) == 2 + 2 * len(g1.A_READINGS)


def test_section5_lists_both_6_slot_readings(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    t = text_of(g1.section5(g))
    # C = 50 x 1.4; its IQR ends 44 x 1.35 and 56 x 1.5; loops 6 x (70 + C) / C
    assert "| 285H | 6 (6/3: median over the steps) | F1 full stream | 70.0 | 70.0 | 59-84 | 12.0 | 11.0-13.1 | 12.4 |" in t
    assert "| 285H | 6 (6/3: heaviest step) | F1 full stream | 70.0 | 65.0 | 57-73 | 12.5 | 11.8-13.3 | 12.9 |" in t
    assert "| 285H | 8 | F1 full stream | 70.0 | 87.5 | 75-101 | 14.4 | 13.6-15.5 | 14.9 |" in t  # as before
    assert len([x for x in t.splitlines() if x.startswith("| N100 |") or x.startswith("| 285H |")]) == 10


def test_meta_json_and_gate_meta_record_the_6_slot_readings(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    run = g1.LoopRun("pilot", [], {"L1": {"state": "done", "configured": True}}, [], {"loops_in_flight": 6}, {}, [], [], 0)
    g.pilot, g.ctrl, g.cu, g.inp = run, run, [], SimpleNamespace(files={})
    g.ratios = {rd: g1.Ratios.uniform(0.2) for rd in g1.READINGS}
    g.ctrl_sessions, g.sens, g.checks = [], [], []
    g.gate.update(acc={}, counts={"nbal": {"m2-gate-fresh-seed": [("all", 10.0, 0)]}}, per_unit_dev=0.0, vmix={})
    meta = g1.meta_json(g, "x", tmp_path / "raw", g1.Files(), {"git_commit": "abc", "git_dirty": False},
                        datetime.now(timezone.utc))
    json.dumps(meta, indent=1, default=str)  # as main writes it
    six = meta["h285_6_slots"]
    assert six["run_a"]["readings"] == dict(g1.S6_READINGS) and six["run_a"]["dir"] == g1.G1_TIMING_DIR
    assert six["run_a"]["steps"]["median"] == pytest.approx(1.4)
    assert (six["run_a"]["heavy"]["median"], six["run_a"]["heavy"]["overhead"]) == pytest.approx((1.3, 1.25))
    assert six["run_b"]["readings"]["first"]["factor"] == 1.2 and "checks" not in six["run_b"]
    assert six["run_b"]["start"]["wsl_gib"] == 2.30 and six["run_b"]["wsl_start_gib"] == 2.30
    assert len(meta["scenarios"]) == 9 * 2 * 2
    assert meta["scenarios"][f"{HEAVY_ALONE} | full | M2"]["multiple"] == pytest.approx((2_470 / 2_016, 6_240 / 2_016))
    sr = six["scenarios_run_b"]
    assert len(sr) == 4 * 2 * 2 * 2
    assert sr[f"{SIX_ALONE} | prefix | M3 | x Run B first"]["multiple"] == pytest.approx(
        g1.scenario(g, (("285H", 6, "steps", 1.2),), "prefix", "M3")["multiple"])
    assert meta["loops_in_flight"]["285H 6 (heavy) | full"] == pytest.approx(6 * 135 / 65)
    gm = meta["gate_design"]
    assert len(gm["scenarios"]) == 9 * 2 * 4 and len(gm["scenarios_6_run_b"]) == 4 * 2 * 2
    assert gm["scenarios_6_run_b"][f"{SIX_ALONE} | full | A nbal | x Run B headline"]["multiple"] == pytest.approx(
        (2_800 * 1.05 / 2_016, 7_000 * 1.05 / 2_016))
    assert len(gm["split"]) == 2 * 2 * 4 + 2 * 2 * 4
    assert gm["split"]["N100 3 + 285H 6 (heavy) | full | A nbal"]["h285"]["multiple"] == pytest.approx(
        (1_250 * 1.3 / 2_016, 4_250 * 1.3 / 2_016))
    assert gm["h285_6_slots"].startswith("Run A's 6-over-3 in two readings")


# ------------------------------------------------------------------------------- quiet attempts only (section 12)
def quiet_units() -> list[dict]:
    """luna's attempts in two loops; their classes in ``quiet_rows``' record are in the comments."""
    return [unit(loop="L1", a=1, would=True),  # quiet, 246.8 s
            unit("failed", "predict_timeout", train=60, predict=312, loop="L1", a=2),  # busy, 372
            unit(loop="L1", a=3, train=20, predict=100, score=0.5, purity=0),  # some overlap below 0.5, 120.5
            unit("failed", "no_code", loop="L1", a=4),  # quiet: no container phase, 0
            unit(loop="L2", a=1, train=30, predict=150, score=0.6, purity=0, n=2000),  # quiet, 180.6
            unit("failed", "predict_timeout", train=60, predict=312, loop="L2", a=2, n=2000),  # exposure unknown, 372
            unit(loop="L2", a=3, n=2000),  # not in the record, 246.8
            unit(loop="L2", a=4, train=20, predict=100, score=0.5, purity=0, n=2000)]  # quiet, 120.5


def quiet_rows() -> list[dict]:
    from contention_fixtures import BEFORE_COVERAGE, NO_CONTAINER, att

    return [att("L1", 1, share=0.0), att("L1", 2, outcome="predict_timeout", share=0.7), att("L1", 3, share=0.3),
            att("L1", 4, outcome="no_code", excluded=NO_CONTAINER), att("L2", 1, share=0.0, n=2000),
            att("L2", 2, outcome="predict_timeout", excluded=BEFORE_COVERAGE, n=2000), att("L2", 4, share=0.0, n=2000),
            att("L9", 1)]  # a row of no committed attempt


def test_the_sets_follow_the_records_classes():
    from analysis import contention_rules as cr
    from contention_fixtures import csv_text

    us = quiet_units()
    cls = cr.classes(cr.parse_rows(csv_text(quiet_rows())))
    assert [g1.contention_class(u, cls) for u in us] == ["quiet", "busy", "low", "quiet", "quiet", "unknown",
                                                         "uncovered", "quiet"]
    sets = g1.contention_sets(us, cls)
    ids = {k: [(u["loop_id"], u["a"]) for u in v] for k, v in sets.items()}
    assert ids == {"covered": [("L1", 1), ("L1", 2), ("L1", 3), ("L1", 4), ("L2", 1), ("L2", 2), ("L2", 4)],
                   "quiet": [("L1", 1), ("L1", 4), ("L2", 1), ("L2", 4)],
                   "not_busy": [("L1", 1), ("L1", 3), ("L1", 4), ("L2", 1), ("L2", 4)]}


def test_set_metrics_by_hand():
    us = quiet_units()
    q = [us[i] for i in (0, 3, 4, 7)]
    m = g1.set_metrics(q)
    assert (m["attempts"], m["loops"], m["failed"], m["predict_timeouts"]) == (4, 2, 1, 0)
    assert m["fail"] == pytest.approx(0.25) and m["wilson"] == pytest.approx(cm.wilson(1, 4))
    assert m["attempts_per_loop"] == pytest.approx(100 / 0.75) and m["capped"] is False
    assert m["slot_s"] == pytest.approx((246.8 + 0.0 + 180.6 + 120.5) / 4)
    assert m["slot_h_per_loop"] == pytest.approx(100 / 0.75 * 547.9 / 4 / 3600)
    assert m["slot_s_ci"] == g1.cluster_ci(q)
    b = g1.set_metrics([us[1]])  # every attempt failed: the loop stops at 150 attempts
    assert b["attempts_per_loop"] == 150 and b["capped"] is True and b["predict_timeouts"] == 1
    assert g1.set_metrics([]) == {"attempts": 0, "loops": 0}


def test_the_projection_reruns_with_each_sets_own_model(monkeypatch):
    seen = {}

    class FakeProjector:
        def __init__(self, inp, models, ctx):
            seen["models"] = models

        def totals(self, m, rule, R=None):
            x = cm.mean(u["total"] for u in seen["models"][m].units) * (1.0 if R is None else R.train)
            return {"M2": (x, 2 * x), "M3": (x / 2, x)}

        def per_attempt_grid(self, m, rule, R=None):
            return 7.0 if rule == "all" else 5.0

    monkeypatch.setattr(g1, "Projector", FakeProjector)
    us = quiet_units()
    sets = {"covered": us[:6] + us[7:], "quiet": [us[i] for i in (0, 3, 4, 7)], "not_busy": []}
    ratios = {rd: g1.Ratios.uniform(r) for rd, r in zip(g1.READINGS, (0.2, 0.18, 0.22))}
    models, N, H, per = g1.contention_projection(None, {"base": "kept"}, None, ratios, sets)
    assert set(seen["models"]) == {"base", "luna-covered", "luna-quiet"} and seen["models"]["base"] == "kept"
    assert set(models) == {"covered", "quiet"}  # an empty set gets no model and no projection
    assert models["quiet"].fail_kn == (1, 4) and models["covered"].fail_kn == (3, 7)
    assert set(N) == {(k, rk) for k in ("covered", "quiet") for rk in ("full", "prefix")}
    assert len(H) == 2 * 2 * 3 and per[("quiet", "full")] == 7.0 and per[("quiet", "prefix")] == 5.0
    x = 547.9 / 4
    assert N[("quiet", "full")] == {"M2": pytest.approx((x, 2 * x)), "M3": pytest.approx((x / 2, x))}
    assert H[("quiet", "prefix", "q3")]["M2"] == pytest.approx((0.22 * x, 0.44 * x))


def test_contention_scenario_is_scenario_on_the_sets_own_projection():
    g = proj_g()
    g.contention = {"N": {("quiet", "full"): g.N[(g1.LUNA, "full", 0)]},
                    "H": {("quiet", "full", rd): g.H[("full", rd, 0)] for rd in g1.READINGS}}
    for _, parts in g1.ALL_SCENARIOS:
        x, y = g1.scenario(g, parts, "full", "M2"), g1.contention_scenario(g, "quiet", parts, "full", "M2")
        assert set(x) == set(y) and flat(x) == pytest.approx(flat(y))
    g.contention["H"] = {("quiet", "full", rd): {"M2": (500.0, 1_000.0)} for rd in g1.READINGS}  # rho 0.5 at both ends
    hrs = g1.window_hours("M2")
    z = g1.contention_scenario(g, "quiet", (("285H", 3),), "full", "M2")
    assert z["capacity"] == pytest.approx([3 * hrs / 0.5] * 2)
    z8 = g1.contention_scenario(g, "quiet", (("285H", g1.SLOTS_8), ("N100", 3)), "full", "M2")
    assert z8["capacity"] == pytest.approx([8 * hrs / (0.5 * 1.75) + 3 * hrs] * 2)
    assert z8["multiple_iqr"] == pytest.approx((1_000 / (8 * hrs / (0.5 * 1.7) + 3 * hrs),
                                                2_000 / (8 * hrs / (0.5 * 1.8) + 3 * hrs)))


def test_contention_analysis_reads_the_record_and_counts_every_class(tmp_path, monkeypatch):
    from contention_fixtures import att, write_record

    calls = {}

    def fake_projection(inp, models, ctx, ratios, sets):
        calls["sets"] = {k: [(u["loop_id"], u["a"]) for u in v] for k, v in sets.items()}
        return {}, {}, {}, {}

    monkeypatch.setattr(g1, "contention_projection", fake_projection)
    p = write_record(tmp_path / "rec", quiet_rows(), run_id="contention-t")
    g = SimpleNamespace(lu=quiet_units(), inp=None, models={}, ctx=None, ratios={})
    files = g1.Files()
    c = g1.contention_analysis(g, p, files)
    label = c["record"]["path"]
    assert files.inputs[label]["sha256"] == c["record"]["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert c["record"]["run_id"] == "contention-t" and c["record"]["csv_matches_meta"] is True
    assert c["classes"] == {"quiet": 4, "low": 1, "busy": 1, "unknown": 1, "uncovered": 1}
    assert c["zero_exposure"] == 1 and c["uncovered_loops"] == ["L2"]
    assert (c["record_rows"], c["record_rows_not_in_pilot"]) == (8, 1)
    assert calls["sets"]["quiet"] == [("L1", 1), ("L1", 4), ("L2", 1), ("L2", 4)]
    M = c["metrics"]
    assert (M["base"]["attempts"], M["covered"]["attempts"], M["quiet"]["attempts"], M["not_busy"]["attempts"],
            M["busy"]["attempts"]) == (8, 7, 4, 5, 1)
    assert (M["quiet n200"]["attempts"], M["quiet n2000"]["attempts"], M["quiet n20000"]["attempts"]) == (2, 2, 0)
    with pytest.raises(SystemExit, match="is a record of pilot-other"):
        g1.contention_analysis(g, write_record(tmp_path / "other", quiet_rows(), pilot_run="pilot-other"), g1.Files())
    with pytest.raises(SystemExit, match="no attempt of"):
        g1.contention_analysis(g, write_record(tmp_path / "none", [att("Z", 1)]), g1.Files())


def contention_block(g) -> dict:
    """A section-12 block for a render_g stand-in: the sets' needed work a share of the base's (covered 1.0, quiet
    0.8, not busy 0.85) with the base's 285H shares (PROJ_RH), and metrics from quiet_units."""
    us = quiet_units()
    sets = {"covered": us[:6] + us[7:], "quiet": [us[i] for i in (0, 3, 4, 7)],
            "not_busy": [us[i] for i in (0, 2, 3, 4, 7)]}
    N, H = {}, {}
    for k, f in (("covered", 1.0), ("quiet", 0.8), ("not_busy", 0.85)):
        for rk, fr in (("full", 1.0), ("prefix", 0.8)):
            N[(k, rk)] = {w: (v[0] * f * fr, v[1] * f * fr) for w, v in PROJ_NEED.items()}
            for rd, r in PROJ_RH.items():
                H[(k, rk, rd)] = {w: (r[0] * N[(k, rk)][w][0], r[1] * N[(k, rk)][w][1]) for w in PROJ_NEED}
    metrics = {"base": g1.set_metrics(us), **{k: g1.set_metrics(v) for k, v in sets.items()},
               "busy": g1.set_metrics([us[1]])}
    for n in g1.N_LEVELS:
        metrics[f"quiet n{n}"] = g1.set_metrics([u for u in sets["quiet"] if u["n_val"] == n])
    return {"record": {"path": "results/contention/contention-t/attempts.csv", "sha256": "ab" * 32,
                       "run_id": "contention-t", "pilot_run": g1.PILOT_RUN, "coverage_end_utc": "2026-10-12T18:08:34Z",
                       "csv_matches_meta": True},
            "classes": {"quiet": 4, "low": 1, "busy": 1, "unknown": 1, "uncovered": 1}, "zero_exposure": 1,
            "record_rows": 8, "record_rows_not_in_pilot": 1, "uncovered_loops": ["L2"], "metrics": metrics,
            "models": {k: g1.loop_model(g1.CONTENTION_MODELS[k], v) for k, v in sets.items()}, "N": N, "H": H,
            "per_attempt_grid": {(k, rk): (250.0 if rk == "full" else 180.0) for k in sets for rk in ("full", "prefix")}}


def test_section12_renders_only_with_the_option(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    assert g1.contention_section(g) == [] and g1.contention_section(SimpleNamespace(contention={})) == []
    g.contention = contention_block(g)
    t = text_of(g1.contention_section(g))
    assert t.startswith("## 12. Quiet attempts only: luna without Claude's load (sensitivity; contention record "
                        "`contention-t`)")
    assert "Exploratory, not pre-registered (decisions.md, 2026-10-12 (evening), item 2)." in t
    assert ("nothing to overlap; counting these as quiet is the researcher's decision (decisions.md, 2026-10-12 "
            "(night), decision 2));") in t  # the zero-exposure quiet class, decided
    assert "not yet decided" not in t and "Claude's proposal" not in t
    assert "(SHA256 abababababab, coverage to 2026-10-12T18:08:34Z)." in t and "differs" not in t
    assert "| in the record: quiet, no overlap | 4 |" in t and "| in the record: busy, share 0.5 or more | 1 |" in t
    assert "| not in the record (committed after its coverage ended): in no reading | 1 |" in t
    assert "1 loop(s) have attempts the record does not cover" in t and "1 of the record's 8 rows" in t
    assert "| quiet: no overlap | 4 | 2 | 1/4 = 0.250 |" in t and "| 0 | 133.3 | 137.0 |" in t
    assert "| 5.07 | 250 / 180 |" in t
    assert "| base: every committed attempt | 8 | 2 | 3/8 = 0.375 |" in t and "| 270 / 190 |" in t
    assert "| busy: share 0.5 or more (for reference; not projected) | 1 | 1 | 1/1 = 1.000 |" in t
    assert "150.0 (capped)" in t and "| quiet, n = 20,000 (not projected) | 0 |" in t
    assert f"| quiet: no overlap | {cm.lohi((8_000.0, 16_000.0))} | {cm.lohi((6_400.0, 12_800.0))} | " in t
    parts = dict(g1.ALL_SCENARIOS)["N100, 3 slots"]
    want = [g1.rng2(*g1.scenario(g, parts, "full", "M2")["multiple"])]
    want += [g1.rng2(*g1.contention_scenario(g, k, parts, "full", "M2")["multiple"])
             for k in ("covered", "quiet", "not_busy")]
    assert "| N100, 3 slots | F1 full stream | " + " | ".join(want) + " | " in t
    assert want[2] == g1.rng2(8_000 / 1_008, 16_000 / 1_008)  # quiet: 0.8 of the base's need on the N100's 1,008
    assert "### The same at the N100's measured utilisation (90%)" in t and "### What section 12 does not show" in t
    assert len([x for x in t.splitlines() if x.startswith("| N100, 3 slots |")]) == 4  # 2 rules x 2 tables
    g.contention["record"]["csv_matches_meta"] = False
    assert "**Its SHA256 differs from the one the record's meta.json holds.**" in text_of(g1.contention_section(g))


def test_render_ends_with_section11_unless_the_option_adds_section12(monkeypatch):
    """summary.md without --contention ends with section 11 exactly as before (render on a stand-in whose sections are
    stubs); with it, section 12 follows section 11 and nothing else changes."""
    for name in ("section1", "section2", "section3", "section4", "section5", "section6", "section11"):
        monkeypatch.setattr(g1, name, lambda g, name=name: [f"## {name}", ""])
    for name in ("inconsistencies", "assumptions", "limits"):
        monkeypatch.setattr(g1, name, lambda g: [])
    for name in ("h285_headline", "soak_headline", "gate_headline"):
        monkeypatch.setattr(g1, name, lambda g, name=name: f"- {name}")
    monkeypatch.setattr(g1, "scenario", lambda *a, **k: {"multiple": (1.0, 2.0), "multiple_util": (1.1, 2.2),
                                                         "days_util": (10.0, 20.0)})
    monkeypatch.setattr(g1, "flight", lambda *a, **k: (6.0,))
    monkeypatch.setattr(g1, "cluster_ci", lambda us: (250.0, 290.0))
    monkeypatch.setattr(g1.cm, "per_attempt", lambda *a, **k: 270.0)
    model = SimpleNamespace(units=[], fail=0.155, fail_kn=(155, 1_000))
    g = SimpleNamespace(models={g1.LUNA: model, g1.PRIMARY: model}, ctx=None, util=0.9, lu=[], checks=[],
                        pilot=SimpleNamespace(loops={}, skipped=0, config={"loops_in_flight": 6}),
                        latency={"mean": 70.0},
                        N={(g1.LUNA, rk, 0): {"M2": (1_000.0, 2_000.0), "M3": (500.0, 900.0)}
                           for rk in ("full", "prefix")})
    t = g1.render(g, "x")
    assert t.endswith("\n## section11\n") and "## 12." not in t
    g.contention = {}
    assert g1.render(g, "x") == t
    monkeypatch.setattr(g1, "contention_section", lambda g: ["## 12. stub", ""])
    assert g1.render(g, "x") == t + "\n## 12. stub\n"


def test_meta_json_records_section12_only_with_the_option(tmp_path, monkeypatch):
    g = render_g(tmp_path, monkeypatch)
    run = g1.LoopRun("pilot", [], {"L1": {"state": "done", "configured": True}}, [], {"loops_in_flight": 6}, {}, [], [], 0)
    g.pilot, g.ctrl, g.cu, g.inp = run, run, [], SimpleNamespace(files={})
    g.ratios = {rd: g1.Ratios.uniform(0.2) for rd in g1.READINGS}
    g.ctrl_sessions, g.sens, g.checks = [], [], []
    g.gate.update(acc={}, counts={"nbal": {"m2-gate-fresh-seed": [("all", 10.0, 0)]}}, per_unit_dev=0.0, vmix={})
    now = datetime.now(timezone.utc)
    git = {"git_commit": "abc", "git_dirty": False}
    assert "contention" not in g1.meta_json(g, "x", tmp_path / "raw", g1.Files(), git, now)
    g.contention = contention_block(g)
    meta = g1.meta_json(g, "x", tmp_path / "raw", g1.Files(), git, now)
    json.dumps(meta, indent=1, default=str)  # as main writes it
    c = meta["contention"]
    assert c["record"]["run_id"] == "contention-t" and c["classes"]["quiet"] == 4
    assert len(c["scenarios"]) == 9 * 2 * 2 * 3
    assert c["scenarios"]["N100, 3 slots | full | M2 | quiet"]["multiple"] == pytest.approx((8_000 / 1_008,
                                                                                            16_000 / 1_008))
    assert c["needed_n100"]["quiet | prefix"]["M3"] == pytest.approx((3_200.0, 5_760.0))
    assert c["models"]["quiet"]["fail_kn"] == (1, 4) and c["per_attempt_grid_s"]["not_busy | full"] == 250.0
