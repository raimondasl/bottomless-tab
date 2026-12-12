"""R31's selection-quality module (analysis/m4_selection.py) on synthetic loop records only: hand-built proposal
records with set dT_ll, labels and acceptance (``synthetic_logs.make_spec``, ``write_run``), and ``simulate``'s logs
for the headroom rule. No real record is read."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import m4_selection as M
from harness import config, records, rules
from synthetic_logs import TILT, make_spec, simulate, with_spec, write_run

DELTA = 0.002  # the hand-built labels' δ, in SU (the tests set σ0 = √n, so SU = nats)


# fixtures -------------------------------------------------------------------------------------------------------------
def spec_for(instance="test-binary", draw=0, n=200, arm="F1", K=None, props=0, **over):
    s = make_spec(None, arms=[arm], n_val=[n], K=K or max(props, 1), max_attempts=4 * max(props, 1) + 4, **over)
    return with_spec(s, instance_id=instance, draw=draw)


def build(spec: dict, props: list[dict]) -> list[dict]:
    """Hand-built records: index 0 the starter, then one record per entry of ``props``: ``dT`` (dT_ll), ``label``
    (default dT > DELTA), ``accepted``, ``would`` (default accepted or blocked), ``blocked`` (the headroom rule),
    ``status`` ("valid" or "failed"), ``label_status``, ``dT_prefix``, ``label_rows``. A gated arm's records carry the
    gate's fields, consistent with ``records.check_record``."""
    lid = config.LoopSpec.from_json(spec).loop_id
    ident = dict(run_id="syn", loop_id=lid, namespace=spec["namespace"], instance_id=spec["instance_id"],
                 card_hash=spec["card_hash"], draw=spec["draw"], n_val=spec["n_val"], arm=spec["arm"],
                 disclosure=spec["disclosure"], K=spec["K"], proposer_label=spec["proposer"]["label"],
                 eval_mode=spec["proposer"]["eval_mode"])
    gated = rules.is_gated(spec["arm"])
    none = {"gate_accept": None, "gate_blocked": False} if gated else {}
    out = [records.check_record(records.new_record(
        **ident, a=0, t=0, k=0, proposer_kind="starter", parent_attempt=None, incumbent_after=0, status="valid",
        accepted=True, V_ll=0.5, T_ll=0.5, T_rows=4000, **none))]
    inc = t = 0
    for a, p in enumerate(props, 1):
        if p.get("status") == "failed":
            k = rules.counting_index(a, t, spec["failures_count_toward_K"])
            out.append(records.check_record(records.new_record(
                **ident, a=a, t=None, k=k, proposer_kind="scripted", parent_attempt=inc, incumbent_after=inc,
                status="failed", failure_stage="reply", failure_kind="syntax_error", accepted=False, **none)))
            continue
        t += 1
        k = rules.counting_index(a, t, spec["failures_count_toward_K"])
        acc, blocked = bool(p.get("accepted", False)), bool(p.get("blocked", False))
        would = bool(p.get("would", acc or blocked))
        gate = {}
        if gated:
            judged = would and not blocked
            gate = {"gate_accept": acc if judged else None, "gate_blocked": judged and not acc}
        lab = p["label"] if "label" in p else (p["dT"] > DELTA)
        rec = records.new_record(
            **ident, a=a, t=t, k=k, proposer_kind="scripted", parent_attempt=inc, incumbent_after=a if acc else inc,
            status="valid", would_accept=would, accepted=acc, accept_blocked="predict_headroom" if blocked else None,
            V_ll=0.5, T_ll=0.5, T_rows=p.get("T_rows", 4000), dT_ll=p["dT"], label=lab,
            label_status=p.get("label_status", "resolved"), label_rows=p.get("label_rows", 4000),
            dT_ll_prefix=p.get("dT_prefix"), delta=DELTA, **gate)
        out.append(records.check_record(rec))
        if acc:
            inc = a
    return out


def info_for(spec: dict, recs: list[dict], *, sigma0: float | None = None, truncated=False, done=True,
             exit_reason=None) -> dict:
    return {"loop_id": config.LoopSpec.from_json(spec).loop_id, "done": done, "truncated": truncated,
            "exit_reason": exit_reason or ("truncated" if truncated else "K_reached"), "K_reached": recs[-1]["k"],
            "sigma0_ll": math.sqrt(spec["n_val"]) if sigma0 is None else sigma0}


def loop(props, sigma0=None, truncated=False, done=True, K=None, **spec_over):
    """One loop's (spec, records, arrays, loop.json); its K budget is its number of valid proposals unless given
    (``inference.arm_of`` keys on the K budget, so loops of one arm need one K)."""
    spec = spec_for(props=sum(p.get("status") != "failed" for p in props), K=K, **spec_over)
    recs = build(spec, props)
    return spec, recs, {}, info_for(spec, recs, sigma0=sigma0, truncated=truncated, done=done)


def run_of(tmp: Path, run_id: str, loops: list[tuple]) -> Path:
    write_run(tmp, run_id, loops)
    return tmp


def roots(tmp: Path) -> dict:
    return {"raw_root": tmp / "raw", "committed_root": tmp / "committed"}


def one_loop(tmp: Path, lp: tuple, run_id: str = "syn") -> ls.LoopLog:
    write_run(tmp, run_id, [lp])
    return ls.load_run(run_id, tmp / "raw", tmp / "committed").loops[0]


# the per-loop statistic -----------------------------------------------------------------------------------------------
MIXED = [{"dT": 0.010, "accepted": True}, {"dT": -0.004}, {"status": "failed"}, {"dT": 0.006},
         {"dT": -0.003, "accepted": True}, {"dT": 0.020, "label": None, "label_status": "unresolved"},
         {"dT": 0.005, "accepted": True, "label": None, "label_status": "unresolved"}, {"dT": 0.008, "accepted": True}]


def test_a_loops_counts_and_sums_follow_the_statistic(tmp_path):
    """P: valid, a ≥ 1, labelled, resolved; the unresolved are left out and counted; failures are not proposals;
    G_rule over accepted, G_oracle over label true, G_random = r · Σ_P dT_SU, in SU."""
    lg = one_loop(tmp_path, loop(MIXED, sigma0=2.0))
    row, why = M.loop_counts(lg, K=lg.spec["K"])
    assert why is None
    su = 2.0 / math.sqrt(200)
    P = [0.010, -0.004, 0.006, -0.003, 0.008]  # the resolved valid proposals
    acc = [0.010, -0.003, 0.008]
    true = [0.010, 0.006, 0.008]
    c, s = row["counts"], row["sums"]
    assert (c["valid"], c["proposals"], c["unresolved"], c["unresolved_selected"]) == (7, 5, 2, 1)
    assert c["label_status_unresolved"] == 2 and c["no_dT"] == 0
    assert (c["true"], c["selected"], c["selected_false"]) == (3, 3, 1)
    assert s["dT_SU"] == pytest.approx(sum(P) / su)
    assert s["G_rule"] == pytest.approx(sum(acc) / su)
    assert s["G_oracle"] == pytest.approx(sum(true) / su)
    assert row["r"] == pytest.approx(3 / 5)
    assert s["G_random"] == pytest.approx(row["r"] * s["dT_SU"])  # G_random = r · Σ_P dT_SU
    assert row["su"] == pytest.approx(su) and row["arm"] == "F1/D1/K7/fake" and not row["gated"]


def test_g_random_is_the_rate_times_the_total_on_every_loop(tmp_path):
    rng = np.random.default_rng(3)
    lps = []
    for i in range(6):
        props = [{"dT": float(x), "accepted": bool(rng.random() < 0.4)} for x in rng.normal(0.002, 0.01, 9)]
        lps.append(loop(props, instance=f"test-{i % 3}", draw=i // 3))
    write_run(tmp_path, "syn", lps)
    res = M.summarise(["syn"], **roots(tmp_path), K=9, B=20)
    for r in res["loops"]:
        assert r["sums"]["G_random"] == pytest.approx(r["counts"]["selected"] / r["counts"]["proposals"]
                                                      * r["sums"]["dT_SU"])


def test_the_oracle_beats_the_rule_and_every_other_selector_when_no_dt_is_near_delta(tmp_path):
    """With no dT in (0, δ], the oracle (accept iff ΔT > δ) captures the most gain of any subset of P, so it is at
    least the rule's and the random selector's; with an informative rule the chain oracle ≥ rule ≥ random holds."""
    dts = [0.012, -0.006, 0.009, -0.011, 0.004, -0.001, 0.015]
    assert not any(0 < x <= DELTA for x in dts)
    acc = [x > 0.005 or x == -0.001 for x in dts]  # an informative rule with one false promotion
    lg = one_loop(tmp_path, loop([{"dT": x, "accepted": a} for x, a in zip(dts, acc)]))
    row, _ = M.loop_counts(lg, K=lg.spec["K"])
    s = row["sums"]
    best = max(sum(c) for k in range(len(dts) + 1) for c in itertools.combinations(dts, k))
    assert s["G_oracle"] == pytest.approx(best)
    assert s["G_oracle"] >= s["G_rule"] >= s["G_random"]
    for k in range(len(dts) + 1):  # any selector: every subset of P
        for c in itertools.combinations(dts, k):
            assert s["G_oracle"] >= sum(c) - 1e-12


def test_a_selector_can_pass_the_oracle_only_on_gains_at_or_below_delta(tmp_path):
    """The oracle accepts iff ΔT > δ, so a rule that accepts a positive gain at or below δ can capture more; the
    module reports that as it is (SQ above 1), never clamped."""
    lg = one_loop(tmp_path, loop([{"dT": 0.001, "accepted": True}, {"dT": 0.010, "accepted": True}]))
    row, _ = M.loop_counts(lg, K=lg.spec["K"])
    assert row["sums"]["G_rule"] == pytest.approx(row["sums"]["G_oracle"] + 0.001)
    b = M.group_boots([row], row["arm"], 200, B=10)
    assert b["G_rule"].point > b["G_oracle"].point


def test_a_loop_accepting_exactly_the_true_proposals_gives_sq_one(tmp_path):
    lps = []
    rng = np.random.default_rng(8)
    for i in range(4):
        dts = [float(x) for x in rng.normal(0.003, 0.01, 8)] + [0.02, -0.02]
        lps.append(loop([{"dT": x, "accepted": x > DELTA} for x in dts], instance=f"test-{i % 2}", draw=i // 2))
    write_run(tmp_path, "syn", lps)
    res = M.summarise(["syn"], **roots(tmp_path), K=10, B=200)
    (row,) = [r for r in res["summary"]["rows"] if r["subset"] == "all"]
    sq = row["selection"]["SQ"]
    assert sq["point"] == pytest.approx(1.0)
    assert sq["ci95"] == pytest.approx([1.0, 1.0]) and sq["undefined"] == 0
    assert row["selection"]["fpr_rule"]["point"] == 0.0
    assert row["selection"]["G_rule"]["point"] == pytest.approx(row["selection"]["G_oracle"]["point"])


def test_sq_is_undefined_and_counted_where_its_denominator_is_not_positive(tmp_path):
    """Accepting every proposal when every one is true: G_oracle = G_random, so SQ's denominator is 0."""
    lg = one_loop(tmp_path, loop([{"dT": 0.01, "accepted": True}, {"dT": 0.02, "accepted": True}]))
    row, _ = M.loop_counts(lg, K=2)
    b = M.group_boots([row], row["arm"], 200, B=30)
    assert b["SQ"].point is None and b["SQ"].n_undefined == 30
    res = M.summarise(["syn"], **roots(tmp_path), K=2, B=30)
    assert res["summary"]["sq_undefined_rows"] == 2  # both subsets
    assert all(r["selection"]["SQ"]["point"] is None and r["selection"]["SQ"]["undefined_share"] == 1.0
               for r in res["summary"]["rows"])
    md = M.render(ls.committed(res["summary"]), "cmd")
    assert "SQ undefined" in md and "undefined" in md


def test_unresolved_labels_are_left_out_and_counted(tmp_path):
    props = [{"dT": 0.01, "accepted": True}, {"dT": 0.03, "label": None, "label_status": "unresolved"},
             {"dT": 0.04, "accepted": True, "label": None, "label_status": "unresolved"}, {"dT": -0.01},
             {"dT": 0.05, "label": None}]  # no label recorded, status resolved: left out too
    lg = one_loop(tmp_path, loop(props))
    row, _ = M.loop_counts(lg, K=5)
    c = row["counts"]
    assert (c["proposals"], c["unresolved"], c["label_status_unresolved"], c["unresolved_selected"]) == (2, 3, 2, 1)
    assert c["selected"] == 1 and row["r"] == 0.5  # the unresolved accepted edit is not in the rate
    assert row["sums"]["dT_SU"] == pytest.approx(0.0)
    res = M.summarise(["syn"], **roots(tmp_path), K=5, B=10)
    assert {r["unresolved"] for r in res["summary"]["rows"]} == {3}


def test_a_label_that_is_not_a_bool_is_refused(tmp_path):
    spec = spec_for(props=1)
    recs = build(spec, [{"dT": 0.01, "accepted": True}])
    recs[1]["label"] = 7
    write_run(tmp_path, "syn", [(spec, recs, {}, info_for(spec, recs))])
    with pytest.raises(M.SelectionRefused, match="a label is not a bool") as e:
        M.summarise(["syn"], **roots(tmp_path), K=1, B=5)
    assert "7" not in str(e.value).split(":", 1)[1]  # the refusal never shows the label's value


# the edit flag --------------------------------------------------------------------------------------------------------
def test_would_accept_differs_from_accepted_only_where_the_headroom_rule_blocked(tmp_path):
    """On simulated logs with slow proposals (harness rules applied), the would_accept selection is exactly each
    record's would_accept flag, and it differs from accepted only on the headroom-blocked proposals."""
    rng = np.random.default_rng(22)
    spec = make_spec(None, accept_predict_headroom=0.8)
    recs, arrays, info = simulate(replace(TILT, p_slow=0.4), spec, rng)
    blocked = [r for r in recs if r["accept_blocked"] and r["would_accept"]]
    assert blocked
    for r in recs[1:]:
        if r["status"] != "valid":
            continue
        assert M.selected(r, "would_accept") is bool(r["would_accept"])
        assert M.selected(r, "accepted") is bool(r["accepted"])
        if M.selected(r, "would_accept") != M.selected(r, "accepted"):
            assert r["accept_blocked"] == rules.ACCEPT_BLOCKED_HEADROOM
    lg = one_loop(tmp_path, (spec, recs, arrays, info))
    K = lg.spec["K"]
    a, _ = M.loop_counts(lg, K, "accepted")
    w, _ = M.loop_counts(lg, K, "would_accept")
    done = [r for r in ls.upto(lg.records, K) if r["a"] > 0 and r["status"] == "valid"
            and r.get("label") is not None and r.get("label_status") != "unresolved"]
    added = [r for r in done if r["accept_blocked"] and r["would_accept"]]
    assert added and w["counts"]["headroom_added"] == len(added) and a["counts"]["headroom_added"] == 0
    assert w["counts"]["selected"] - a["counts"]["selected"] == len(added)
    su = a["su"]
    assert w["sums"]["G_rule"] - a["sums"]["G_rule"] == pytest.approx(sum(r["dT_ll"] for r in added) / su)
    same = ("proposals", "true", "unresolved", "valid", "no_dT")
    assert {k: a["counts"][k] for k in same} == {k: w["counts"][k] for k in same}
    assert a["sums"]["G_oracle"] == w["sums"]["G_oracle"] and a["sums"]["dT_SU"] == w["sums"]["dT_SU"]
    assert w["counts"]["gated_unjudged"] == 0


def test_a_gated_loop_is_labelled_and_its_gate_stops_stay_unselected(tmp_path):
    spec = spec_for(arm="F1-fresh-seed", props=5, accept_predict_headroom=0.8)
    props = [{"dT": 0.01, "accepted": True}, {"dT": 0.006, "would": True, "accepted": False},  # the gate stopped it
             {"dT": 0.007, "blocked": True, "would": True}, {"dT": -0.004}, {"dT": 0.003, "accepted": True}]
    recs = build(spec, props)
    assert recs[2]["gate_blocked"] is True and recs[3]["gate_accept"] is None
    write_run(tmp_path, "syn", [(spec, recs, {}, info_for(spec, recs))])
    lg = ls.load_run("syn", tmp_path / "raw", tmp_path / "committed").loops[0]
    a, _ = M.loop_counts(lg, 5, "accepted")
    w, _ = M.loop_counts(lg, 5, "would_accept")
    assert a["gated"] and a["gate"] == "fresh-seed" and a["arm"] == "F1-fresh-seed/D1/K5/fake"
    assert a["counts"]["selected"] == 2 and w["counts"]["selected"] == 3  # the gate's stop stays out
    assert w["counts"]["gated_unjudged"] == 1 and w["counts"]["headroom_added"] == 1
    for r in lg.records[1:]:  # on a gated loop too, the two flags differ only where the headroom rule blocked
        if M.selected(r, "would_accept") != M.selected(r, "accepted"):
            assert r["accept_blocked"] == rules.ACCEPT_BLOCKED_HEADROOM
    assert lg.records[2]["would_accept"] is True and not M.selected(lg.records[2], "would_accept")
    res = M.summarise(["syn"], **roots(tmp_path), K=5, B=10)
    assert res["summary"]["gated_rows"] == 2 and all(r["gated"] and r["gate"] == "fresh-seed"
                                                     for r in res["summary"]["rows"])
    assert "gated arms" in M.render(ls.committed(res["summary"]), "cmd")


# loops, subsets and groups --------------------------------------------------------------------------------------------
def test_loops_left_out_are_counted_by_reason(tmp_path):
    good = loop([{"dT": 0.01, "accepted": True}, {"dT": -0.01}])
    not_done = loop([{"dT": 0.01, "accepted": True}, {"dT": -0.01}], done=False, draw=1)
    no_sigma = loop([{"dT": 0.01, "accepted": True}, {"dT": -0.01}], sigma0=0.0, instance="test-x")
    short = loop([{"dT": 0.01, "accepted": True}], instance="test-y")  # reaches k = 1 < K = 2, not truncated
    short = (with_spec(short[0], K=2), *short[1:])
    write_run(tmp_path, "syn", [good, not_done, no_sigma, short])
    res = M.summarise(["syn"], **roots(tmp_path), K=2, B=10)
    s = res["summary"]
    assert s["loop_counts"]["used"] == 1 and s["loop_counts"]["left_out"] == 3
    assert s["left_out_by_reason"] == {"no read at K = 2": 1, "no sigma0_ll": 1, "not done": 1}


def test_truncated_loops_are_reported_with_and_without(tmp_path):
    a = loop([{"dT": 0.01, "accepted": True}, {"dT": -0.01}])
    b = loop([{"dT": 0.02, "accepted": True}, {"dT": -0.02}], draw=1, truncated=True)
    write_run(tmp_path, "syn", [a, b])
    rows = M.summarise(["syn"], **roots(tmp_path), K=2, B=10)["summary"]["rows"]
    by = {r["subset"]: r for r in rows}
    assert set(by) == set(M.SUBSETS)
    assert (by["all"]["loops"], by["all"]["truncated_loops"]) == (2, 1)
    assert (by["no_truncated_loops"]["loops"], by["no_truncated_loops"]["truncated_loops"]) == (1, 0)
    assert by["all"]["selection"]["G_rule"]["point"] == pytest.approx(0.015)  # mean per loop
    assert by["no_truncated_loops"]["selection"]["G_rule"]["point"] == pytest.approx(0.01)


def test_rows_are_per_arm_and_n_with_ratios_of_sums(tmp_path):
    lps = [loop([{"dT": 0.01, "accepted": True}, {"dT": -0.01}, {"dT": 0.004}], K=3),
           loop([{"dT": 0.03, "accepted": True}, {"dT": -0.01, "accepted": True}], draw=1, K=3),
           loop([{"dT": 0.01, "accepted": True}], n=2000, K=3),
           loop([{"dT": 0.01}], arm="F0", K=3)]
    write_run(tmp_path, "syn", lps)
    rows = [r for r in M.summarise(["syn"], **roots(tmp_path), K=1, B=10)["summary"]["rows"] if r["subset"] == "all"]
    assert [(r["arm"], r["n_val"], r["loops"]) for r in rows] == [("F0/D1/K3/fake", 200, 1), ("F1/D1/K3/fake", 200, 2),
                                                                  ("F1/D1/K3/fake", 2000, 1)]
    # read at K = 1: each loop's first proposal only, pooled over the arm's two loops at n = 200
    f1 = rows[1]
    assert f1["proposals"] == 2
    assert f1["proposal_quality"]["mean_dT_SU"]["point"] == pytest.approx((0.01 + 0.03) / 2)
    rows3 = [r for r in M.summarise(["syn"], **roots(tmp_path), K=3, B=10)["summary"]["rows"]
             if r["subset"] == "all" and r["arm"].startswith("F1") and r["n_val"] == 200]
    q = rows3[0]
    # read at K = 3: the second loop reached k = 2 < 3 without truncation and is left out
    assert q["loops"] == 1 and q["proposals"] == 3
    assert q["proposal_quality"]["p_improve"]["point"] == pytest.approx(2 / 3)
    assert q["selection"]["fpr_random"]["point"] == pytest.approx(1 / 3)
    assert q["selection"]["accept_rate"]["point"] == pytest.approx(1 / 3)


def test_the_common_row_sensitivity_uses_one_row_set(tmp_path):
    """Under --dT-rows common, dT is loop_summary.dT_common on common_rows: a full-set record's prefix dT, a
    prefix-scored record's own dT on m_n rows, and a record with neither left out and counted."""
    spec = spec_for(props=3, full_scoring={"default": "near_delta"})
    m = ls.common_rows(spec, {"T_rows": 4000})
    assert m == 2000
    props = [{"dT": 0.010, "accepted": True, "dT_prefix": 0.008},  # full set, with its prefix dT
             {"dT": -0.004, "label_rows": m, "T_rows": m},  # prefix-scored, on m rows
             {"dT": 0.006, "label_rows": 3000, "T_rows": 3000}]  # neither: left out under common
    recs = build(spec, props)
    write_run(tmp_path, "syn", [(spec, recs, {}, info_for(spec, recs))])
    lg = ls.load_run("syn", tmp_path / "raw", tmp_path / "committed").loops[0]
    a, _ = M.loop_counts(lg, 3, dT_rows="as_logged")
    c, _ = M.loop_counts(lg, 3, dT_rows="common")
    assert a["sums"]["dT_SU"] == pytest.approx(0.012) and a["counts"]["proposals"] == 3
    assert c["sums"]["dT_SU"] == pytest.approx(0.004) and c["counts"]["proposals"] == 2
    assert c["counts"]["no_dT"] == 1 and c["common_rows"] == m and c["sums"]["G_rule"] == pytest.approx(0.008)
    with pytest.raises(M.SelectionRefused):
        M.loop_counts(lg, 3, dT_rows="full")


def test_pooled_namespaces_are_refused_unless_exploratory(tmp_path):
    a = loop([{"dT": 0.01, "accepted": True}])
    b = loop([{"dT": 0.01, "accepted": True}], namespace="main", draws=[0])
    write_run(tmp_path, "syn", [a, b])
    with pytest.raises(ls.SummaryRefused, match="namespaces"):
        M.summarise(["syn"], **roots(tmp_path), K=1, B=5)
    s = M.summarise(["syn"], **roots(tmp_path), K=1, B=5, exploratory=True)["summary"]
    assert s["exploratory"] and s["role"] == "exploratory" and s["pooled_namespaces"]
    assert {r["namespace"] for r in s["rows"]} == {"pilot", "main"}


def test_two_loops_of_one_arm_in_one_cell_are_flagged(tmp_path):
    a = loop([{"dT": 0.01, "accepted": True}])
    write_run(tmp_path, "r1", [a])
    write_run(tmp_path, "r2", [a])
    s = M.summarise(["r1", "r2", "r1"], **roots(tmp_path), K=1, B=5)["summary"]
    assert s["loop_runs"] == ["r1", "r2"] and len(s["duplicate_cells"]) == 1
    assert s["duplicate_cells"][0]["loops"] == sorted(f"{r}/{a[3]['loop_id']}" for r in ("r1", "r2"))


# the bootstrap --------------------------------------------------------------------------------------------------------
def _fixture_runs(tmp_path) -> None:
    rng = np.random.default_rng(11)
    lps = []
    for i in range(9):
        dts = [float(x) for x in rng.normal(0.002, 0.01, 6)]
        lps.append(loop([{"dT": x, "accepted": bool(x > 0 or rng.random() < 0.2)} for x in dts],
                        instance=f"test-{i % 3}", draw=i // 3 % 2 if i < 6 else 0, n=200 if i < 6 else 2000))
    write_run(tmp_path, "syn", lps)


def test_the_seed_strings_are_recorded_and_the_replicates_reproduce(tmp_path):
    _fixture_runs(tmp_path)
    res = M.summarise(["syn"], **roots(tmp_path), K=6, B=150)
    s = res["summary"]
    rows = [r for r in res["loops"] if r["n_val"] == 200]
    arm = rows[0]["arm"]
    assert M.seed_string(arm, 200, "SQ") == f"20261016/inference/m4-selection/{arm}/n200/SQ"
    assert M.seed_string(arm, 200, "SQ") in s["seed_strings"]
    assert len(s["seed_strings"]) == 2 * len(M.STATS)  # (arm, n) groups × statistics; shared by both subsets
    for r in s["rows"]:
        assert set(r["seed_strings"]) == set(M.STATS) and set(r["seed_strings"].values()) <= set(s["seed_strings"])
    # an independent recomputation from loop_summary's generator and draw order
    boots = M.group_boots(rows, arm, 200, B=150)
    inst = [r["instance_id"] for r in rows]
    u, inst_u = inf.units(rows, "loop")
    for stat, (num, den) in M.stat_parts(rows).items():
        idx = ls.cluster_indices(inst, ls._rng("inference", "m4-selection", arm, "n200", stat), 150)
        W = np.stack([np.bincount(i, minlength=len(rows)) for i in idx]).astype(float)
        # the same multiplicities as the module's stream, exactly
        np.testing.assert_array_equal(W, inf.weights(inst_u, 150, "m4-selection", arm, "n200", stat)[:, u])
        d = W @ den
        with np.errstate(divide="ignore", invalid="ignore"):
            want = np.where(d > 0, (W @ num) / np.where(d > 0, d, 1.0), np.nan)
        got = boots[stat].reps
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
        np.testing.assert_allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=1e-12, atol=1e-15)
        assert boots[stat].point == (pytest.approx(num.sum() / den.sum()) if den.sum() > 0 else None)
    again = M.summarise(["syn"], **roots(tmp_path), K=6, B=150)
    assert json.dumps(ls.committed(again["summary"]), sort_keys=True) == \
        json.dumps(ls.committed(s), sort_keys=True)
    assert again["loops"] == res["loops"]


def test_the_sq_replicates_share_one_draw_for_their_numerator_and_denominator(tmp_path):
    """SQ is one ratio of sums on one stream: every defined replicate equals Σ w (G_rule − G_random) /
    Σ w (G_oracle − G_random) for the replicate's loop multiplicities."""
    _fixture_runs(tmp_path)
    res = M.summarise(["syn"], **roots(tmp_path), K=6, B=80)
    rows = [r for r in res["loops"] if r["n_val"] == 200]
    arm = rows[0]["arm"]
    u, inst = inf.units(rows, "loop")
    W = inf.weights(inst, 80, "m4-selection", arm, "n200", "SQ")[:, u]
    gr, go, gx = (np.array([r["sums"][k] for r in rows]) for k in ("G_rule", "G_oracle", "G_random"))
    with np.errstate(divide="ignore", invalid="ignore"):
        want = (W @ (gr - gx)) / (W @ (go - gx))
    got = M.group_boots(rows, arm, 200, B=80)["SQ"].reps
    ok = (W @ (go - gx)) > 0
    assert ok.any()
    np.testing.assert_allclose(got[ok], want[ok])
    assert np.isnan(got[~ok]).all()


# the command line -----------------------------------------------------------------------------------------------------
ABS = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?<![A-Za-z0-9._~:-])/(home|Users|tmp|root|mnt)/")


def test_the_cli_writes_its_four_files_and_prints_fixed_lines_only(tmp_path, capsys):
    _fixture_runs(tmp_path)
    out = tmp_path / "out"
    argv = ["--run-id", "m4-selection-test", "--loops-run", "syn", "--raw-root", str(tmp_path / "raw"),
            "--committed-root", str(tmp_path / "committed"), "--K", "6", "--B", "40", "--out", str(out)]
    assert M.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    assert re.fullmatch(r"inputs: 1 loop runs, 9 loops started, 9 used, 0 left out, \d+ files", lines[0])
    assert len(lines) == 5
    for line, name in zip(lines[1:], ("loops.jsonl", "summary.json", "summary.md", "meta.json")):
        m = re.fullmatch(rf"wrote <out>/{re.escape(name)} sha256 ([0-9a-f]{{64}})", line)
        assert m and m.group(1) == hashlib.sha256((out / name).read_bytes()).hexdigest()
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["format"] == "bottomless-m4-selection-v1" and s["run_id"] == "m4-selection-test"
    assert s["statistic"] == M.STATISTIC and s["readings"] == list(M.READINGS)
    assert (s["K"], s["B"], s["edit_flag"], s["dT_rows"], s["exploratory"]) == (6, 40, "accepted", "as_logged", False)
    keys = {"arm", "namespace", "n_val", "subset", "loops", "instances", "proposals", "unresolved",
            "proposal_quality", "selection"}
    for r in s["rows"]:
        assert keys <= set(r) and set(r["proposal_quality"]) == {"mean_dT_SU", "p_improve"}
        assert {"G_rule", "G_oracle", "G_random", "SQ", "fpr_rule", "fpr_random"} <= set(r["selection"])
    loops = [json.loads(x) for x in (out / "loops.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(loops) == 9 and all({"counts", "sums", "r", "arm"} <= set(x) for x in loops)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["exit_reason"] == "ok" and set(meta["git"]) >= {"commit", "dirty_tracked"}
    assert meta["prereg_sha256"] == hashlib.sha256((M.REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()
    assert meta["seed_strings"] == s["seed_strings"] and meta["loop_runs"] == ["syn"]
    assert meta["outputs"] == {n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                               for n in ("loops.jsonl", "summary.json", "summary.md")}
    # partition, meta and sessions (no ledger here), then each loop's spec, loop.json and proposals
    assert len(meta["inputs"]) == 3 + 9 * 3
    for f in meta["inputs"]:
        assert f["path"].startswith(("<raw-root>/", "<committed-root>/"))
        p = (tmp_path / "raw" if f["path"].startswith("<raw-root>") else tmp_path / "committed") / \
            f["path"].split("/", 1)[1]
        assert f["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest()
    assert {"python", "numpy", "scipy"} <= set(meta["packages"]) and meta["command"].startswith("uv run python -m")
    for name in M.OUTPUTS:  # no absolute or home path in any output
        text = (out / name).read_text(encoding="utf-8")
        assert not ABS.search(text), name
        assert str(Path.home()) not in text and str(tmp_path) not in text, name
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "Exploratory" not in md and "Claude's proposal" in md and M.STATISTIC in md
    assert M.main(argv) == 2  # never overwritten
    assert "refused" in capsys.readouterr().err


def test_the_cli_labels_an_exploratory_or_sensitivity_reading(tmp_path, capsys):
    _fixture_runs(tmp_path)
    out = tmp_path / "out"
    argv = ["--run-id", "m4-selection-x", "--loops-run", "syn", "--raw-root", str(tmp_path / "raw"),
            "--committed-root", str(tmp_path / "committed"), "--K", "6", "--B", "20", "--out", str(out),
            "--exploratory", "--edit-flag", "would_accept"]
    assert M.main(argv) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["exploratory"] is True and s["role"] == "exploratory"
    assert s["edit_flag"] == "would_accept" and s["sensitivity"] == ["edit flag would_accept"]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert md.splitlines()[2].startswith("**Exploratory.**") and "exploratory" in md
    assert "--exploratory" in json.loads((out / "meta.json").read_text(encoding="utf-8"))["command"]
    capsys.readouterr()
    assert M.main(["--run-id", "../bad", "--loops-run", "syn", "--out", str(tmp_path / "o2")]) == 2
    assert M.main(["--run-id", "ok", "--loops-run", "missing", "--raw-root", str(tmp_path / "raw"),
                   "--committed-root", str(tmp_path / "committed"), "--out", str(tmp_path / "o3")]) == 2
    assert not (tmp_path / "o3").exists()
    err = capsys.readouterr().err  # loop_summary's refusal names its folder: shown without an absolute path
    assert "refused: no raw loop records for run 'missing' under <outside the repository>/raw" in err
    assert not ABS.search(err) and str(tmp_path) not in err and str(Path.home()) not in err


def test_meta_records_the_reasoning_effort(tmp_path):
    """CLAUDE.md "Results files": the reasoning effort beside the models requested (from each spec's proposer)."""
    _fixture_runs(tmp_path)
    res = M.summarise(["syn"], **roots(tmp_path), K=6, B=5)
    assert all("reasoning_effort" in r for r in res["loops"])
    a = M.argparse.Namespace(run_id="m4-selection-test", raw_root=tmp_path / "raw",
                             committed_root=tmp_path / "committed", out=tmp_path / "out")
    meta = M.meta_record(a, res, command="cmd", started="t", cpu0=0.0, wall0=0.0)
    assert meta["reasoning_efforts"] == []  # the scripted fixture proposer has none
    res["loops"][0]["reasoning_effort"], res["loops"][1]["reasoning_effort"] = "high", "low"
    meta = M.meta_record(a, res, command="cmd", started="t", cpu0=0.0, wall0=0.0)
    assert meta["reasoning_efforts"] == ["high", "low"]


def test_the_frozen_analysis_files_are_unchanged():
    """PREREG section 8's freeze record: this module only imports the four frozen files."""
    want = {"analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
            "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
            "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
            "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0"}
    for rel, sha in want.items():
        assert hashlib.sha256((M.REPO_ROOT / rel).read_bytes()).hexdigest() == sha, rel
