"""Feedback and acceptance rules, δ and the predict time rule (harness/rules.py; design §4, §5.4, §5.5)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bottomless import risk
from bottomless.scm import Instance
from bottomless.seeds import REPO_ROOT
from harness import records, rules
from harness.rules import ScoreSummary
from helpers import make_rng


def _s(rows=None, V=None, cv=None) -> ScoreSummary:
    rows = None if rows is None else np.asarray(rows, dtype=np.float64)
    return ScoreSummary(V_ll=float(rows.mean()) if V is None and rows is not None else V, v_rows=rows, cv_ll=cv)


def _sig_digits(text: str) -> int:
    return len(text.replace("-", "").replace(".", "").lstrip("0"))


def test_four_significant_digits_with_trailing_zeros():
    assert [rules.fmt(x) for x in (0.44123, 0.45, 1.234567, 0.000123456, 0.69314718, 2.0)] == \
        ["0.4412", "0.4500", "1.235", "0.0001235", "0.6931", "2.000"]
    assert rules.fmt(0.123456, 3) == "0.123"
    # a rounding carry into a new leading digit keeps 4 digits (numpy's trim="k" printed "0.690" and "0.500")
    assert [rules.fmt(x) for x in (0.689995, 0.690004, 0.5, 0.25, 0.4, 0.99996, 9.99996, 1e-7, 0.0)] == \
        ["0.6900", "0.6900", "0.5000", "0.2500", "0.4000", "1.000", "10.00", "0.0000001000", "0.000"]
    g = make_rng("rules", "fmt")
    xs = np.concatenate([g.uniform(0.1, 0.7, 20_000), 10.0 ** g.uniform(-6, 1.2, 20_000),
                         np.round(g.uniform(0.1, 2.0, 5_000), 4) - 5e-9])  # values just below a 4-digit number
    for x in xs:
        s = rules.fmt(x)
        assert _sig_digits(s) == 4, (x, s)  # the shown text never tells on which side of it V lies
        assert abs(float(s) - x) <= 0.5 * 10.0 ** (math.floor(math.log10(abs(float(s)))) - 3) * (1 + 1e-9), (x, s)
    with pytest.raises(ValueError):
        rules.fmt(float("nan"))


def test_greedy_is_strict_at_full_and_at_display_precision():
    full = rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    shown = rules.rule_for("F1", accept_precision="display", f3_eta_mult=1.0, feedback_digits=4)
    parent = _s(V=0.44120)
    assert full.accept(_s(V=0.44119), parent) and not shown.accept(_s(V=0.44119), parent)  # below 4 digits: a tie
    for rule in (full, shown):
        assert not rule.accept(_s(V=0.44120), parent)  # equal: rejected
        assert not rule.accept(_s(V=0.45), parent)
        assert rule.accept(_s(V=0.44124), _s(V=0.44126))  # "0.4412" < "0.4413"
    fb = full.feedback(_s(V=0.44119), parent)
    assert (fb.accepted, fb.value, fb.text) == (True, 0.4412, "accepted, validation log-loss 0.4412")  # value as shown
    fb = full.feedback(_s(V=0.453), parent)
    assert (fb.value, fb.text) == (0.453, "rejected, validation log-loss 0.4530")
    assert full.feedback(_s(V=0.689995), _s(V=0.7)).value == float(rules.fmt(0.689995)) == 0.69
    assert full.incumbent_text(parent) == ", validation log-loss 0.4412" and full.name == "greedy"
    with pytest.raises(ValueError):
        rules.rule_for("F1", accept_precision="rounded", f3_eta_mult=1.0, feedback_digits=4)


def test_f3_ladder_hand_values():
    f3 = rules.rule_for("F3", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    parent = _s([1.0, 1.0, 1.0, 1.0])
    child = _s([0.7, 0.9, 0.7, 0.9])  # d = [.3, .1, .3, .1]: dV = 0.2, sd = sqrt(0.04 / 3), eta = sd / 2
    assert f3.eta(child, parent) == pytest.approx(math.sqrt(0.04 / 3) / 2, rel=1e-12)
    fb = f3.feedback(child, parent)
    assert fb.accepted and fb.value is True and fb.text == "accepted: improved by at least the threshold"
    assert fb.eta == pytest.approx(0.0577350269, rel=1e-9)
    strict = rules.Ladder(eta_mult=4.0)  # eta = 0.2309 > dV
    assert not strict.accept(child, parent)
    assert strict.feedback(child, parent).text == "rejected: did not improve by at least the threshold"
    assert f3.incumbent_text(parent) == "" and f3.name == "ladder"


def test_f3_reads_dv_and_eta_from_the_same_rows():
    """A replay that substitutes shadow rows but leaves the real V means decides on the shadow rows alone."""
    g = make_rng("rules", "f3rows")
    parent_rows, real_child = g.uniform(0.3, 0.9, 300), g.uniform(0.3, 0.9, 300)
    shadow_child = parent_rows - 0.05 + g.normal(0.0, 0.01, 300)  # clearly better on the shadow rows
    f3 = rules.Ladder()
    stale = ScoreSummary(V_ll=float(real_child.mean()) + 1.0, v_rows=shadow_child)  # a V mean that says "worse"
    assert f3.accept(stale, _s(parent_rows)) == f3.accept(_s(shadow_child), _s(parent_rows)) is True
    assert not f3.accept(_s(parent_rows), ScoreSummary(V_ll=0.0, v_rows=shadow_child))
    child, parent = _s(real_child), _s(parent_rows)  # with the logged rows, dV is the logged means' difference
    dV, eta = parent.V_ll - child.V_ll, (parent_rows - real_child).std(ddof=1) / math.sqrt(300)
    assert f3.accept(child, parent) == bool(dV > 0 and dV >= eta) and f3.eta(child, parent) == eta
    with pytest.raises(ValueError):
        f3.accept(_s(real_child[:-1]), _s(parent_rows))  # unpaired rows


def test_f3_sd_zero():
    f3 = rules.Ladder()
    rows = make_rng("rules", "sd0").integers(205, 1536, 200) / 1024  # on a 2^-10 grid: the shifts below are exact
    same = _s(rows)
    assert f3.eta(same, same) == 0.0 and not f3.accept(same, same)  # identical predictions: rejected
    shifted = _s(rows - 0.0625)  # an exact constant gain: sd = 0, eta = 0, dV > 0
    assert f3.eta(shifted, same) == 0.0 and f3.accept(shifted, same)
    worse = _s(rows + 0.0625)
    assert not f3.accept(worse, same)


def test_f3_on_three_classes_uses_per_row_losses_only():
    g = make_rng("rules", "k3")
    n = 400
    y = g.integers(0, 3, n)
    Fp = g.dirichlet([2, 2, 2], n)
    Fc = 0.8 * Fp + 0.2 * np.eye(3)[y]  # a better child
    parent, child = _s(risk.log_loss_rows(y, Fp)), _s(risk.log_loss_rows(y, Fc))
    d = parent.v_rows - child.v_rows
    f3 = rules.Ladder(1.0)
    assert f3.eta(child, parent) == pytest.approx(d.std(ddof=1) / math.sqrt(n), rel=1e-12)
    assert f3.accept(child, parent) == bool(parent.V_ll - child.V_ll >= d.std(ddof=1) / math.sqrt(n))
    assert f3.accept(child, parent) and not f3.accept(parent, child)


def test_f0_greedy_on_the_cv_score():
    f0 = rules.rule_for("F0", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    assert f0.name == "cv_greedy"
    assert f0.accept(_s(cv=0.4422), _s(cv=0.4423)) and not f0.accept(_s(cv=0.4423), _s(cv=0.4423))
    assert f0.feedback(_s(cv=0.44231), _s(cv=0.4501)).text == "accepted, CV log-loss 0.4423"
    assert f0.feedback(_s(cv=0.4501), _s(cv=0.44231)).text == "rejected, CV log-loss 0.4501"
    assert f0.incumbent_text(_s(cv=0.44231)) == ", training 5-fold CV log-loss 0.4423"
    shown = rules.rule_for("F0", accept_precision="display", f3_eta_mult=1.0, feedback_digits=4)
    assert not shown.accept(_s(cv=0.44229), _s(cv=0.44231))
    with pytest.raises(ValueError):
        f0.accept(_s(V=0.4), _s(V=0.5))  # F0 never reads V


def test_delta_near_delta_and_label_hand_values():
    d = rules.delta(0.00156053, 0.0002)
    assert d == {"delta_headroom": 0.00156053, "delta_se": pytest.approx(0.001), "delta": 0.00156053,
                 "delta_binding": "headroom"}
    d = rules.delta(0.00156053, 0.0005)
    assert d["delta"] == pytest.approx(0.0025) and d["delta_binding"] == "se"
    assert rules.near_delta(0.0030, 0.0025, 0.0005) and not rules.near_delta(0.0041, 0.0025, 0.0005)
    assert rules.near_delta(0.0011, 0.0025, 0.0005) and not rules.near_delta(0.0009, 0.0025, 0.0005)
    assert rules.label(0.0026, 0.0025) and not rules.label(0.0025, 0.0025) and not rules.label(-0.1, 0.0025)


def test_delta_floor_csv_matches_the_committed_cards():
    for card_path in sorted((REPO_ROOT / "instances").glob("pool-*.json")):
        inst = Instance.from_card(json.loads(card_path.read_text(encoding="utf-8")))
        headroom = rules.load_delta_headroom(inst.instance_id, inst.card_hash())
        assert 0 < headroom < 0.01
    inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / "pool-000.json").read_text(encoding="utf-8")))
    assert rules.load_delta_headroom("pool-000", inst.card_hash()) == 0.00156053
    with pytest.raises(rules.DeltaFloorMismatch):
        rules.load_delta_headroom("pool-000", "0" * 64)
    with pytest.raises(rules.DeltaFloorMismatch):
        rules.load_delta_headroom("pool-999", inst.card_hash())


def test_predict_time_rule():
    pt = {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}
    assert rules.predict_timeout_s(1_000_000, **pt) == pytest.approx(300.0)  # the reference's limit
    assert rules.predict_timeout_s(1_043_000, **pt) == pytest.approx(311.61)  # the full F1 stream
    assert rules.predict_timeout_s(243_000, **pt) == pytest.approx(95.61)  # stage A at n <= 2,000
    assert rules.predict_timeout_s(500, **pt) == 60.0  # the purity container: the floor
    assert rules.host_predict_limit_s(1_000_000, **pt) == pytest.approx(270.0)
    assert rules.pred_budget_s(**pt) == 5  # floor(5.4) seconds per 20,000 rows, in every arm's prompt


@pytest.mark.parametrize("arm,precision", [("F1", "full"), ("F1", "display"), ("F3", "full"), ("F0", "full"),
                                           ("F0", "display")])
def test_offline_replay_reproduces_the_online_accept_flags(tmp_path, arm, precision):
    rule = rules.rule_for(arm, accept_precision=precision, f3_eta_mult=1.0, feedback_digits=4)
    g = make_rng("rules", "replay", arm, precision)
    n, base = 200, g.uniform(0.2, 1.2, 200)
    log = tmp_path / "proposals.jsonl"
    inc = None
    for a in range(60):
        rows = base + g.normal(0.0, 0.05, n) - 0.0005 * a
        if a in (17, 33):
            rows = base + 0.0  # exact repeats of the starter's rows
        cv = float(np.round(rows.mean() + g.normal(0.0, 0.01), 5 if a % 3 else 9))
        s = ScoreSummary(V_ll=float(rows.mean()), v_rows=rows, cv_ll=cv)
        failed = a > 0 and a % 7 == 0
        if a == 0:
            accepted = True
        else:
            accepted = (not failed) and rule.feedback(s, inc).accepted
        if accepted:
            inc = s
        arrays = tmp_path / f"a{a:04d}.npz"
        records.write_arrays(arrays, {"v_ll": rows}, tmp_path / "tmp")
        records.append_jsonl(log, {"a": a, "status": "failed" if failed else "valid", "V_ll": s.V_ll, "cv_ll": cv,
                                   "accepted": accepted, "arrays_path": arrays.name})
    records.close_jsonl(log)
    recs = records.read_jsonl(log)
    cands = [None if r["status"] == "failed" else
             ScoreSummary(V_ll=r["V_ll"], v_rows=records.read_arrays(tmp_path / r["arrays_path"])["v_ll"],
                          cv_ll=r["cv_ll"]) for r in recs]
    flags = rules.replay_accepts(cands, rule)
    assert flags == [r["accepted"] for r in recs]
    assert 3 <= sum(flags) <= 55  # the loop accepted and rejected
