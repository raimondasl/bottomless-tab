"""analysis/m2_scope.py: the replay counts, the AUC standard error and the design effect (synthetic inputs only)."""

import math

import pytest

from analysis import compute_g1 as cg
from analysis import m2_scope as ms


def test_replay_units_at_full_share_is_compute_g1s_count():
    A = 12_105.0
    assert ms.replay_units(A, 1.0) == pytest.approx(A + cg.GATE_STARTERS)
    full = cg.gate_counts(A)["m2-gate-fresh-seed"][0][1]
    assert ms.replay_units(A, 1.0) == pytest.approx(full)


def test_replay_units_fall_with_the_share_but_count_parents_outside_the_sample():
    A = 12_105.0
    u = [ms.replay_units(A, s) for s in (1.0, 0.5, 0.25)]
    assert u[0] > u[1] > u[2]
    assert u[1] > 0.5 * A  # half the children plus the parents outside the half
    with pytest.raises(ValueError):
        ms.replay_units(A, 0.0)


def test_sampling_whole_loops_needs_no_extra_parents():
    A = 12_105.0
    for s in (0.5, 0.25):
        loops = ms.replay_units(A, s, "loops")
        assert loops == pytest.approx(s * A + cg.GATE_STARTERS * (1 - (1 - s) ** 3))
        assert loops < ms.replay_units(A, s, "edits")
    assert ms.replay_units(A, 1.0, "loops") == pytest.approx(ms.replay_units(A, 1.0, "edits"))
    with pytest.raises(ValueError):
        ms.replay_units(A, 0.5, "cells")


def test_near_delta_high_weights_each_arm_by_its_proposers_share():
    shares = {k: {"share": v} for k, v in
              {"luna-flex": 0.01, "c2": 0.1, "c3r": 0.02, "c3t": 0.04, "c5": 0.06}.items()}
    nd = ms.near_delta_high(shares)
    used = {arm: f for arm, _, f in nd["parts"]}
    assert used["F0"] == used["F3"] == used["D2"] == used["K = 300"] == pytest.approx(0.01)
    assert used["C3"] == pytest.approx(0.03)
    assert used["M1 control pilots"] == pytest.approx((0.1 + 0.03 + 0.06) / 3)
    total = sum(n for _, n, _ in nd["parts"])
    assert nd["weighted_share"] == pytest.approx(sum(n * f for _, n, f in nd["parts"]) / total)
    assert nd["count_high"] == pytest.approx(216_600 * nd["weighted_share"])
    all_plan = ms.near_delta_high({k: {"share": 0.40} for k in shares})
    assert all_plan["count_high"] == pytest.approx(86_640)  # the plan's 40% gives back its own 86,700 (to rounding)


def test_scope_counts_replace_only_the_two_replay_items():
    A = 10_000.0
    base, half = cg.gate_counts(A), ms.scope_counts(A, 0.5)
    assert set(half) == set(base)
    assert half["m2-gate-occam-reproductions"] == base["m2-gate-occam-reproductions"]
    for item in ("m2-gate-fresh-seed", "m2-gate-train-cv"):
        assert half[item][0][1] == pytest.approx(ms.replay_units(A, 0.5))
        assert half[item][0][2] == cg.LOW


def test_hanley_mcneil_matches_the_formula_and_shrinks_with_more_cases():
    a, n1, n0 = 0.75, 100, 300
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    want = math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0))
    assert ms.hanley_mcneil_se(a, n1, n0) == pytest.approx(want)
    assert ms.hanley_mcneil_se(a, 400, 1200) < ms.hanley_mcneil_se(a, 100, 300)
    assert ms.hanley_mcneil_se(a, 1, 10) == float("inf")


def test_dispersion_is_one_for_equal_shares_and_larger_for_spread_ones():
    assert ms.dispersion([(10, 100), (10, 100), (10, 100)]) == pytest.approx(1.0)
    assert ms.dispersion([(0, 100), (40, 100), (20, 100)]) > 5
    assert ms.dispersion([(5, 10)]) == 1.0


def test_design_effect_and_h3_overlap_by_sampling():
    assert ms.design_effect(3.0, 0.5, "loops") == 3.0
    assert ms.design_effect(3.0, 0.25, "edits") == pytest.approx(1.5)
    assert ms.design_effect(3.0, 1.0, "edits") == pytest.approx(3.0)
    assert ms.h3_share(1.0, "edits") == 0.5  # Occam's half caps it
    assert ms.h3_share(0.25, "edits") == 0.25  # nested inside Occam's half
    assert ms.h3_share(0.5, "loops") == 0.25  # whole loops against an edit-level half


def test_precision_pooled_row_uses_the_grids_share_and_edit_samples_are_tighter():
    labels = {200: {"share": 0.2, "deff": 3.0}, 2000: {"share": 0.3, "deff": 1.5}, 20000: {"share": 0.2, "deff": 1.5},
              "all": {"share": 0.25, "deff": 2.0}}
    by_n = {200: 5000.0, 2000: 3000.0, 20000: 4000.0}
    loops = ms.precision(labels, by_n, 0.5, "loops")
    edits = ms.precision(labels, by_n, 0.5, "edits")
    assert edits[200]["se"][0.75] < loops[200]["se"][0.75]
    grid = (5000 * 0.2 + 3000 * 0.3 + 4000 * 0.2) / 12000
    assert edits["all"]["n1_eff"] == pytest.approx(0.5 * 12000 * grid / (1 + 0.5 * (2.0 - 1)))
    assert loops["all"]["h3_edits"] == pytest.approx(0.25 * 12000)


def test_fits_reads_both_ends():
    assert ms.fits(0.8, 0.95) == "fits"
    assert ms.fits(0.8, 1.2) == "fits at the low reading only"
    assert ms.fits(1.1, 1.3) == "does not fit"
