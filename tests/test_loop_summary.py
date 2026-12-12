"""The G1 loop summary (design §5.9, §10.4, §10.8, §11): E1-E6 on small hand-computed fixtures (full-scored, and
prefix-scored with incumbents accepted through ``dT_full``); K reads by both counting indices; truncated loops reported
with and without (every read of a truncated loop, §4.5; and the reads above K_reached); cost per loop from a fixture
ledger; timing (call latency, container, host and slot-wait seconds) per group; cut replies over all replies, δ's SE
term and the sampled impure rate; sandbox checks from their commit point; joins on the experiment key (cells,
variants, duplicate keys, agent cells without C5); mixed-hash flags in a run and across runs; namespace pooling
refused without --exploratory and the exploratory label; the criterion-3 interval (§10.4, provisional without a
design effect); the two-stage cluster bootstrap; K2's headroom closed and within-1% by hand, pending while a planned
n = 20k loop is not done; R_ref joins (pending, card mismatch) and T_0 from starter loops; scrubbed outputs that never
rewrite a run's loops.jsonl outside a default invocation; and both analysis scripts run end to end on a fake-sandbox
run's own output (as on the dry run's), the replay agreeing with the reference there.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import reference_replay as ref
from analysis import loop_replay as LR
from analysis import loop_summary as LS
from harness import config, records, runner
from loop_fakes import config_dict, roots
from synthetic_logs import EDIT, SEEDSWAP, make_spec, simulate, with_spec, write_run

SU = 0.5 / math.sqrt(200)  # σ0 = 0.5 at n = 200
SU_ERR = 0.45 / math.sqrt(200)
C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}


def _rec(spec: dict, a: int, *, k: int, t: int | None, parent: int | None, inc: int, V=None, T=None, V2=None,
         V_err=None, T_err=None, dV=None, dT=None, label=None, accepted=False, failed=False, sha=None, M=1000,
         fail=("reply", "no_code"), kind0="starter", **extra) -> dict:
    ident = dict(run_id="hand", loop_id=config.LoopSpec.from_json(spec).loop_id, namespace=spec["namespace"],
                 instance_id=spec["instance_id"], card_hash=spec["card_hash"], draw=spec["draw"], n_val=spec["n_val"],
                 arm=spec["arm"], disclosure=spec["disclosure"], K=spec["K"], proposer_label=spec["proposer"]["label"],
                 eval_mode=spec["proposer"]["eval_mode"])
    kind = kind0 if a == 0 else spec["proposer"]["kind"]
    if failed:
        r = records.new_record(**ident, a=a, t=None, k=k, parent_attempt=parent, incumbent_after=inc,
                               proposer_kind=kind, status="failed", failure_stage=fail[0], failure_kind=fail[1],
                               accepted=False, proposal_sha256=sha or f"s{a}", cpu_seconds=2.0, **extra)
        return records.check_record(r)
    scores = dict(V_ll=V, V2_ll=V2 if V2 is not None else V, V_err=V_err, T_ll=T, T_err=T_err, T_rows=M)
    paired = {} if a == 0 else dict(dV=dV, dT_ll=dT, se_dT_ll=0.0005, delta=0.005, delta_headroom=0.005,
                                    delta_se=0.0025, delta_binding="headroom", label=label, label_rows=M,
                                    label_status="resolved", near_delta=False, sd_dV=0.05, corr_v_parent=0.8,
                                    dT_ll_prefix=dT)
    for f in [f for f in extra if f in paired]:
        paired[f] = extra.pop(f)
    r = records.new_record(**ident, a=a, t=t, k=k, parent_attempt=parent, incumbent_after=inc, proposer_kind=kind,
                           status="valid", accepted=accepted, would_accept=accepted if a else None,
                           proposal_sha256=sha or f"s{a}", cpu_seconds=2.0, llm_cost_usd=0.0,
                           created_utc=f"2026-10-05T00:00:0{a}+00:00", committed_utc=f"2026-10-05T00:01:0{a}+00:00",
                           **scores, **paired, **extra)
    return records.check_record(r)


def _info(spec: dict, recs: list[dict], exit_reason: str = "done", sigma0: float = 0.5) -> dict:
    return {"exit_reason": exit_reason, "done": exit_reason in ("done", "truncated"),
            "truncated": exit_reason == "truncated", "K_reached": recs[-1]["k"], "attempts": recs[-1]["a"],
            "sigma0_ll": sigma0, "sigma0_err": 0.45, "T_0": recs[0]["T_ll"], "tier_mismatches": 0}


def hand_loops() -> list[tuple]:
    """Two K = 3 loops (draws 0 and 1) whose E1-E6 are worked out by hand in ``test_e1_to_e6_by_hand``."""
    sa = make_spec(None, K=3, max_attempts=6, draws=[0])
    a = [_rec(sa, 0, k=0, t=0, parent=None, inc=0, V=0.600, T=0.550, V2=0.605, V_err=0.30, T_err=0.28, accepted=True),
         _rec(sa, 1, k=1, t=1, parent=0, inc=1, V=0.580, T=0.540, V2=0.600, dV=0.020, dT=0.010, label=True,
              accepted=True),
         _rec(sa, 2, k=1, t=None, parent=1, inc=1, failed=True),
         _rec(sa, 3, k=2, t=2, parent=1, inc=1, V=0.590, T=0.535, V2=0.598, dV=-0.010, dT=0.005, label=False),
         _rec(sa, 4, k=3, t=3, parent=1, inc=4, V=0.570, T=0.545, V2=0.603, V_err=0.27, T_err=0.275, dV=0.010,
              dT=-0.005, label=False, accepted=True)]
    sb = make_spec(None, K=3, max_attempts=6, draws=[1])
    b = [_rec(sb, 0, k=0, t=0, parent=None, inc=0, V=0.620, T=0.560, V_err=0.31, T_err=0.29, accepted=True),
         _rec(sb, 1, k=1, t=1, parent=0, inc=1, V=0.610, T=0.550, dV=0.010, dT=0.010, label=True, accepted=True),
         _rec(sb, 2, k=2, t=2, parent=1, inc=2, V=0.600, T=0.550, V_err=0.30, T_err=0.29, dV=0.010, dT=0.000,
              label=False, accepted=True),
         _rec(sb, 3, k=3, t=3, parent=2, inc=2, V=0.615, T=0.552, dV=-0.015, dT=-0.002, label=False, sha="s2")]
    return [(sa, a, {}, _info(sa, a)), (sb, b, {}, _info(sb, b))]


def _pairs(root, rows: list[dict]) -> None:
    d = root / "ref-hpo" / "ref-hpo-test"
    d.mkdir(parents=True, exist_ok=True)
    (d / "pairs-pilot-w0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _summary(tmp_path, run_ids, **kw) -> dict:
    return LS.summarise(run_ids, raw_root=tmp_path / "raw", committed_root=tmp_path / "committed",
                        ref_root=tmp_path / "ref-hpo", **kw)


def test_e1_to_e6_by_hand(tmp_path):
    loops = hand_loops()
    write_run(tmp_path, "hand", loops)
    card = loops[0][0]["card_hash"]
    _pairs(tmp_path, [{"pair": "pilot-test-binary-d0", "namespace": "pilot", "instance_id": "test-binary", "draw": 0,
                       "card_hash": card, "status": "ok", "R_ref": 0.50, "R_ref_se": 0.001, "R_ref_sandbox": 0.5001,
                       "ref_matches_host": True, "T_start": 0.5501},
                      {"pair": "pilot-test-binary-d1", "namespace": "pilot", "instance_id": "test-binary", "draw": 1,
                       "card_hash": "other", "status": "ok", "R_ref": 0.51, "T_start": 0.56}])
    s = _summary(tmp_path, ["hand"])
    rows = {r["draw"]: r for r in s["loops"]}
    ea, eb = rows[0]["reads"][0], rows[1]["reads"][0]
    assert (ea["K"], ea["incumbent"], eb["incumbent"]) == (3, 4, 2)  # the only read at K = 3
    # loop A: E1 = (0.600 − 0.570) − (0.550 − 0.545) = 0.025; E2 = 0.005; loop B: E1 = 0.02 − 0.01 = 0.01, E2 = 0.01
    assert ea["E1"] == pytest.approx(0.025) and ea["E2"] == pytest.approx(0.005)
    assert ea["E1_SU"] == pytest.approx(0.025 / SU) and ea["E2_SU"] == pytest.approx(0.005 / SU)
    assert eb["E1"] == pytest.approx(0.010) and eb["E2"] == pytest.approx(0.010)
    # accuracy: (0.30 − 0.27) − (0.28 − 0.275) = 0.025 and (0.31 − 0.30) − (0.29 − 0.29) = 0.01, over σ0_err / sqrt(n)
    assert ea["E1_err_SU"] == pytest.approx(0.025 / SU_ERR) and eb["E1_err_SU"] == pytest.approx(0.010 / SU_ERR)
    # E3: draw 0 has a pair, (0.550 − 0.545) / (0.550 − 0.500) = 0.1; draw 1's pair is for another card
    assert ea["E3"] == pytest.approx(0.1) and "E3" not in eb
    assert rows[0]["ref"]["status"] == "ok" and rows[1]["ref"]["status"] == "card mismatch"
    assert rows[0]["T_0_minus_T_start"] == pytest.approx(-0.0001)
    g = next(x for x in s["estimands"] if x["K"] == 3)["all"]
    assert g["E1_SU"]["mean"] == pytest.approx((0.025 + 0.010) / 2 / SU)
    assert g["E1_SU"]["se"] == pytest.approx(0.015 / 2 / SU)  # two loops: SE = |difference| / 2
    assert g["E2_SU"]["mean"] == pytest.approx((0.005 + 0.010) / 2 / SU)
    assert g["E3"]["ratio"] == pytest.approx(0.1) and g["E3"]["bootstrap"] == "two-stage (instances, loops)"
    # a card mismatch is not "pending" (a pair to wait for) but a problem to fix: counted by its own status
    assert g["E3_pending"] == 0 and g["E3_reads_by_ref_status"] == {"ok": 1, "pending": 0, "card mismatch": 1,
                                                                     "no reference": 0, "ambiguous": 0}
    assert (g["E4_false"], g["E4_accepted"], g["E4_fpr"]) == (2, 4, 0.5)  # a1 and b1 improve; a4 and b2 do not
    # dV of positives {0.02, 0.01} against negatives {−0.01, 0.01, 0.01, −0.015}: (4 + 2 + 2 × 0.5) / 8
    assert g["E5_auc_dV"] == pytest.approx(7 / 8)
    assert g["E6"]["ratio"] == pytest.approx((0.005 + 0.010) / (0.030 + 0.020))
    q = s["quality"]["per_instance"][0]
    assert (q["improving"], q["labelled"], q["attempts"]) == (2, 6, 7)
    assert q["p_improve"] == pytest.approx(1 / 3) and q["p_improve_failures_as_no"] == pytest.approx(2 / 7)
    c3 = q["criterion3"]
    assert c3["status"] == "borderline" and c3["design_effect"] == 1.0 and c3["design_effect_estimate"] == 0.0
    assert c3["wilson_deff"] == pytest.approx(list(LS.wilson(2, 6)))
    k3 = next(k for k in s["k3"] if k["subset"] == "all")
    assert k3["mean"] == pytest.approx(0.0175 / SU) and k3["below_0_5_SU"] is True and k3["K"] == 3
    sd = next(d for d in s["sds"] if d["n_val"] == 200 and d["K"] == 3)
    assert sd["sd_within"] == pytest.approx(0.015 / SU / math.sqrt(2)) and sd["sd_between"] is None
    cal = next(c for c in s["calibration"]["pooled"] if c["subset"] == "all")
    assert (cal["edits"], cal["null_edits"]) == (6, 1) and cal["acceptance_rate"] == pytest.approx(4 / 6)
    assert next(c for c in s["calibration"]["pooled"] if c["subset"] == "no_null")["edits"] == 5
    k2 = s["k2"][0]
    assert k2["instances"][0]["within_1pct_rel"] == 0 and k2["instances"][0]["loops_with_ref"] == 1
    assert k2["headroom_status"] == "no n = 20k loops"
    LS.write(s, tmp_path / "out", tmp_path / "committed", "test")
    lines = (tmp_path / "committed" / "hand" / "loops.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    for f in ("instance_id", "card_hash", "n_val", "draw", "arm", "disclosure", "K", "model_requested",
              "models_returned", "reasoning_effort", "first_utc", "last_utc", "exit_reason", "K_reached",
              "input_tokens", "output_tokens", "cost_usd_list", "cost_usd_billed_est", "cpu_core_hours", "raw_path",
              "experiment_key_id", "E1_SU_final",
              # CLAUDE.md's meta fields: git commit and dirty flag, PREREG version, image digest and package versions,
              # the history-window and precision settings
              "git_commit", "git_dirty_tracked", "git_untracked_code", "sessions_git", "prereg_version", "image_id",
              "host_packages", "history_window", "accept_precision", "feedback_digits", "template_version"):
        assert f in first, f
    spec = loops[0][0]
    assert (first["history_window"], first["accept_precision"], first["feedback_digits"], first["image_id"],
            first["host_packages"], first["template_version"], first["git_commit"]) == (
        spec["history_window"], spec["accept_precision"], spec["feedback_digits"], spec["image_id"],
        spec["host_packages"], "tv-test", "abc")
    assert not any(k in first for k in ("timing", "call_seconds", "calibration"))  # per-attempt lists stay out
    md = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "do not edit by hand" in md and "| fake | F1 | test-binary | 2 |" in md
    assert json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))["command"] == "test"


def test_k_reads_follow_the_counting_index(tmp_path):
    """Odd attempts fail. Counting valid proposals (k = t), the read at 10 is the 10th valid proposal (a = 20); counting
    attempts (k = a), it is attempt 10."""
    out = []
    for counts in (False, True):
        spec = make_spec(None, K=12, max_attempts=30, failures_count_toward_K=counts, draws=[int(counts)])
        recs = [_rec(spec, 0, k=0, t=0, parent=None, inc=0, V=0.7, T=0.6, accepted=True)]
        t = 0
        for a in range(1, 25 if not counts else 13):
            inc = recs[-1]["incumbent_after"]
            if a % 2:
                recs.append(_rec(spec, a, k=a if counts else t, t=None, parent=inc, inc=inc, failed=True))
                continue
            t += 1
            recs.append(_rec(spec, a, k=a if counts else t, t=t, parent=inc, inc=a, V=0.7 - 0.001 * a,
                             T=0.6 - 0.0005 * a, dV=0.002, dT=0.001, label=False, accepted=True))
        out.append((spec, recs, {}, _info(spec, recs)))
    write_run(tmp_path, "count", out)
    s = _summary(tmp_path, ["count"])
    reads = {r["counting"]: {e["K"]: e["incumbent"] for e in r["reads"]} for r in s["loops"]}
    assert reads == {"t": {10: 20, 12: 24}, "a": {10: 10, 12: 12}}
    e = next(r for r in s["loops"] if r["counting"] == "t")["reads"][0]
    assert e["E1"] == pytest.approx((0.7 - (0.7 - 0.020)) - (0.6 - (0.6 - 0.010)))


@pytest.mark.parametrize("rule", ["carry_forward", "read_at_t_max", "exclude"])
def test_truncated_loops_are_reported_with_and_without(tmp_path, rule):
    spec = make_spec(None, max_attempts=14, truncated_K_rule=rule)
    recs, arrays, info = simulate(replace(SEEDSWAP, p_fail=0.5), spec, np.random.default_rng(10))
    ok_spec = make_spec(None, draws=[1], max_attempts=14, truncated_K_rule=rule)  # same setting, not truncated
    loops = [(spec, recs, arrays, info), (ok_spec, *simulate(SEEDSWAP, ok_spec, np.random.default_rng(3)))]
    assert info["truncated"] and info["K_reached"] < 12
    write_run(tmp_path, "trunc", loops)
    s = _summary(tmp_path, ["trunc"])
    g = next(x for x in s["estimands"] if x["K"] == 12)
    assert (g["loops"], g["truncated_loops"], g["truncated_reads"]) == (2, 1, 1)
    assert g["no_truncated_loops"]["n"] == g["no_truncated_reads"]["n"] == 1  # at the loop's K the readings agree
    tr = next(r for r in s["loops"] if r["truncated"])
    e12 = next(e for e in tr["reads"] if e["K"] == 12)
    if rule == "exclude":
        assert e12["incumbent"] is None and g["excluded_reads"] == 1 and g["all"]["n"] == 1
    else:
        assert e12["incumbent"] == recs[-1]["incumbent_after"] and g["all"]["n"] == 2
        assert e12["K_read"] == (12 if rule == "carry_forward" else info["K_reached"])
    o = next(x for x in s["ops"] if x["proposer_label"] == "fake")
    assert o["truncated_loops"] == 1 and o["failure_kinds"] == {"reply/syntax_error": sum(
        r["status"] == "failed" for r in recs)}


def test_cost_per_loop_from_a_fixture_ledger(tmp_path):
    loops = hand_loops()
    la, lb = (config.LoopSpec.from_json(sp).loop_id for sp, *_ in loops)

    def call(loop, a, i, typ="call", **kw):
        base = {"type": typ, "call_id": f"{loop}/a{a}/{i}", "loop_id": loop, "a": a, "try": i,
                "model_returned": "", "cost_usd_list": 0.0, "cost_usd": 0.0}
        return {**base, **kw}

    ledger = [{"type": "run", "run_id": "hand", "milestone": "M1"},
              call(la, 1, 0, input_tokens=1000, cached_input_tokens=200, output_tokens=300, reasoning_tokens=100,
                   cost_usd_list=0.001, cost_usd=0.0012, model_returned="m-1"),
              call(la, 1, 0, input_tokens=9999, cost_usd_list=9.0, cost_usd=9.0),  # a duplicate call id: ignored
              call(la, 2, 0, "call_unknown", cost_usd_list=0.005, cost_usd=0.005),
              call(la, 2, 1, "call_failed"),
              call(la, 2, 2, input_tokens=500, output_tokens=50, cost_usd_list=0.0004, cost_usd=0.0004,
                   model_returned="m-1", tier_mismatch=True),
              {"type": "batch_pending", "batch_id": "b1", "call_ids": [], "rows": []},
              call(lb, 1, 0, input_tokens=10, output_tokens=5, cost_usd_list=0.002, cost_usd=0.003,
                   model_returned="m-2"),
              {"type": "batch_committed", "batch_id": "b1"}]
    write_run(tmp_path, "hand", loops, ledger=ledger)
    s = _summary(tmp_path, ["hand"])
    rows = {r["loop_id"]: r for r in s["loops"]}
    a = rows[la]
    assert a["calls_by_type"] == {"call": 2, "call_unknown": 1, "call_failed": 1} and a["n_calls"] == 4
    assert (a["input_tokens"], a["cached_input_tokens"], a["output_tokens"], a["reasoning_tokens"]) == (
        1500, 200, 350, 100)
    assert a["cost_usd_list"] == pytest.approx(0.0064) and a["cost_usd_billed_est"] == pytest.approx(0.0066)
    assert a["models_returned"] == ["m-1"] and a["tier_mismatches"] == 1
    assert rows[lb]["cost_usd_billed_est"] == pytest.approx(0.003) and rows[lb]["n_calls"] == 1
    o = s["ops"][0]
    assert o["cost_total_billed"] == pytest.approx(0.0096) and o["cost_per_loop_billed"]["mean"] == pytest.approx(
        0.0048) and o["tier_mismatches"] == 1 and o["models_returned"] == ["m-1", "m-2"]


def test_joins_use_the_experiment_key_never_the_loop_id(tmp_path):
    rng = np.random.default_rng(5)
    s = make_spec(None)
    agent = [(s, *simulate(SEEDSWAP, s, rng))]
    ctrl = []
    for prop in (C5, {**C5, "label": "c5b"}):  # another label, the same variant: the same key
        s = make_spec(prop)
        ctrl.append((s, *simulate(EDIT, s, rng)))
    s = make_spec({**C5, "label": "c5x"}, max_attempts=30)  # another setting: another cell
    ctrl.append((s, *simulate(EDIT, s, rng)))
    write_run(tmp_path, "agent", agent)
    write_run(tmp_path, "ctrl", ctrl, sessions_science=[{"science_hash": {"c5": "sci-test"}}])
    s = _summary(tmp_path, ["agent", "ctrl"])
    rows = {r["proposer_label"]: r for r in s["loops"]}
    assert rows["fake"]["cell_id"] == rows["c5"]["cell_id"] == rows["c5b"]["cell_id"] != rows["c5x"]["cell_id"]
    assert rows["c5"]["variant_id"] == rows["c5b"]["variant_id"] == rows["c5x"]["variant_id"]
    assert rows["c5"]["experiment_key_id"] == rows["c5b"]["experiment_key_id"]
    assert s["duplicate_experiment_keys"] == [rows["c5"]["experiment_key_id"]]
    assert s["variants"][rows["c5"]["variant_id"]]["labels"] == ["c5", "c5b", "c5x"]
    cells = {c["cell_id"] for c in s["calibration"]["per_cell"] if c["proposer_label"] in ("fake", "c5")}
    assert cells == {rows["fake"]["cell_id"]}
    paired = [c for c in s["calibration"]["paired"] if c["subset"] == "all"]
    assert [(c["c5_label"], c["cells"]) for c in paired] == [("c5/c5b", 1)]  # one variant; c5x has no shared cell
    assert paired[0]["c5"]["edits"] == sum(len([r for r in recs if r["a"] > 0 and r["status"] == "valid"])
                                           for _, recs, _, _ in ctrl[:2])
    assert paired[0]["agent"]["edits"] == len([r for r in agent[0][1] if r["a"] > 0 and r["status"] == "valid"])
    assert s["exploratory"] is False and s["namespaces"] == ["pilot"]
    assert s["pairing"]["paired_cells"] == 1 and s["pairing"]["agent_cells_without_c5"] == []
    assert [x["proposer_label"] for x in s["pairing"]["c5_loops_without_agent"]] == ["c5x"]
    # one run alone (as §10.8 runs the summaries): no paired rows, and the summary says why
    alone = _summary(tmp_path, ["agent"])
    assert alone["calibration"]["paired"] == [] and alone["pairing"]["c5_loops"] == 0
    assert "1 done agent loop(s) and 0 done C5 loop(s)" in LS.render(LS.clean(alone), "test")


def test_mixed_science_hashes_are_flagged(tmp_path):
    rng = np.random.default_rng(6)
    a = make_spec(None)
    b = with_spec(make_spec(None, draws=[1]), science_hash="sci-other")
    write_run(tmp_path, "mixed", [(a, *simulate(SEEDSWAP, a, rng)), (b, *simulate(SEEDSWAP, b, rng))],
              sessions_science=[{"science_hash": {"scripted": "sci-test"}, "infra_hash": "i1"},
                                {"science_hash": {"scripted": "sci-test"}, "infra_hash": "i2"}])
    s = _summary(tmp_path, ["mixed"])
    r = s["runs"]["mixed"]
    assert r["mixed_science_hash"] == ["scripted"] and r["mixed_infra_hash"] is True
    assert r["science_hashes"] == {"scripted": ["sci-other", "sci-test"]}
    LS.write(s, tmp_path / "out", tmp_path / "committed", "test")
    assert "Mixed science hashes for scripted" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    # sessions alone can mix too
    c = make_spec(None)
    write_run(tmp_path, "sess", [(c, *simulate(SEEDSWAP, c, rng))],
              sessions_science=[{"science_hash": {"scripted": "sci-test"}}, {"science_hash": {"scripted": "x"}}])
    assert _summary(tmp_path, ["sess"])["runs"]["sess"]["mixed_science_hash"] == ["scripted"]


def test_namespace_pooling_is_refused_without_exploratory(tmp_path, capsys):
    rng = np.random.default_rng(7)
    loops = [(s, *simulate(SEEDSWAP, s, rng)) for s in (make_spec(None), make_spec(None, namespace="main"))]
    write_run(tmp_path, "ns", loops)
    with pytest.raises(LS.SummaryRefused, match="namespaces"):
        _summary(tmp_path, ["ns"])
    args = ["--run-id", "ns", "--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
            "--ref-root", str(tmp_path / "ref-hpo"), "--out", str(tmp_path / "out")]
    assert LS.main(args) == 2 and "LG-10" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert LS.main(args + ["--exploratory"]) == 0
    s = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert s["exploratory"] is True and s["namespaces"] == ["main", "pilot"]
    assert "EXPLORATORY" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")


# criterion 3 (§10.4) --------------------------------------------------------------------------------------------------
def test_the_criterion3_interval():
    lo, hi = LS.wilson(10, 100)
    assert (lo, hi) == pytest.approx((0.05523, 0.17437), abs=1e-5)
    wide = LS.wilson(10, 100, 4.0)  # a design effect of 4: the same rate on a quarter of the sample
    assert wide == pytest.approx(LS.wilson(2.5, 25)) and wide[0] < lo and wide[1] > hi
    # dispersion: instance A's loops at 10% and 30% (p = 0.2): chi2 = 100/16 + 100/16 on 1 df; B's are equal (0 on 1)
    d = LS.design_effect({"A": [(100, 10), (100, 30)], "B": [(50, 25), (50, 25)], "C": [(80, 8)]})
    assert d["estimate"] == pytest.approx(12.5 / 2) and d["df"] == 2 and d["applied"] == pytest.approx(6.25)
    assert LS.design_effect({"C": [(80, 8)]}) == {"estimate": None, "applied": 1.0, "df": 0, "estimable": False}
    assert LS.design_effect({"A": [(100, 20), (100, 20)]})["applied"] == 1.0  # never below 1
    even = [[2, 1]] * 50  # homogeneous segments: the bootstrap is narrower than Wilson
    assert LS.criterion3(50, 100, even, 1.0, ("x",))["interval_from"] == "wilson_deff"
    assert LS.criterion3(50, 100, even, 1.0, ("x",))["status"] == "pass"
    assert LS.criterion3(12, 100, [[2, 0]] * 44 + [[12, 12]], 1.0, ("x",))["status"] == "borderline"
    assert LS.criterion3(2, 100, [[1, 0]] * 98 + [[2, 2]], 1.0, ("x",))["status"] == "fail"
    lumpy = [[10, 10]] * 3 + [[10, 0]] * 7  # whole segments improve or not: the bootstrap is wider
    c = LS.criterion3(30, 100, lumpy, 1.0, ("y",))
    assert c["interval_from"] == "block_bootstrap" and c["interval"] == c["block_bootstrap"]
    assert c == LS.criterion3(30, 100, lumpy, 1.0, ("y",))  # seeded: reproducible
    assert LS.criterion3(0, 0, [], 1.0, ("z",))["status"] == "no labelled proposals"
    # no design effect yet (no instance with 2+ loops): 1 stands in and the status is provisional (§10.4)
    p = LS.criterion3(50, 100, even, 1.0, ("x",), deff_estimable=False)
    assert (p["status"], p["status_at_deff_1"]) == ("provisional", "pass")


def test_the_two_stage_cluster_bootstrap():
    """PLAN §10: instances, then loops within them. Two instances whose loops agree within but not between them: the
    cluster interval spans both instances' ratios (resamples A+A, A+B, B+B); the loop-level one is narrower."""
    num, den, cl = [0.1] * 5 + [0.9] * 5, [1.0] * 10, ["A"] * 5 + ["B"] * 5
    loops, clus = LS.ratio_ci(num, den, ("t",)), LS.ratio_ci(num, den, ("t",), cl)
    assert loops["ratio"] == clus["ratio"] == pytest.approx(0.5) and clus["instances"] == 2
    assert (clus["lo"], clus["hi"]) == (pytest.approx(0.1), pytest.approx(0.9))
    assert loops["hi"] - loops["lo"] < 0.7 * (clus["hi"] - clus["lo"])
    assert LS.mean_ci(num, cl, ("t",)) == [pytest.approx(0.1), pytest.approx(0.9)]
    rng = np.random.default_rng(0)
    for idx in LS.cluster_indices(["A", "A", "B"], rng, 50):  # whole instances drawn: 2 + 2, 2 + 1 or 1 + 1 items
        assert len(idx) in (2, 3, 4)


def test_ref_pairs_pending_ambiguous_and_none(tmp_path):
    pairs = {("pilot", "i", 0): [{"status": "ok", "card_hash": "h", "R_ref": 0.4, "T_start": 0.5, "source": "a"},
                                 {"status": "ok", "card_hash": "h", "R_ref": 0.41, "T_start": 0.5, "source": "b"}],
             ("pilot", "i", 1): [{"status": "no candidate passed the sandbox limits", "card_hash": "h", "R_ref": None,
                                  "source": "a"}]}
    assert LS.ref_for(pairs, "pilot", "i", 0, "h")["status"] == "ambiguous"
    assert LS.ref_for(pairs, "pilot", "i", 1, "h")["status"] == "no reference"
    assert LS.ref_for(pairs, "pilot", "i", 2, "h") == {"status": "pending"}
    assert LS.ref_for(pairs, "pilot", "i", 0, "other")["status"] == "card mismatch"


# review fixes: prefix-accepted incumbents, truncated loops, failures, timing, sandbox checks, K2, outputs -------------
def test_e1_e2_through_prefix_accepted_incumbents_by_hand(tmp_path):
    """A prefix-scored control: proposals are scored on the m_n prefix rows only, accepted ones also carry their
    full-set dT (``dT_full``, §5.4), so the incumbent's full-set T is its parent's minus dT_full along the path."""
    sp = make_spec(C5, K=3, max_attempts=6, draws=[0])
    mn = max(sp["prefix_rows"], sp["shadow_R"] * sp["n_val"])
    assert sp["full_scoring"] != "all" and mn < 4000
    recs = [_rec(sp, 0, k=0, t=0, parent=None, inc=0, V=0.600, T=0.550, V_err=0.30, T_err=0.28, accepted=True,
                 M=4000),
            _rec(sp, 1, k=1, t=1, parent=0, inc=1, V=0.580, T=0.548, dV=0.020, dT=0.004, label=False, accepted=True,
                 M=mn, dT_full=0.006),
            _rec(sp, 2, k=2, t=2, parent=1, inc=1, V=0.590, T=0.547, dV=-0.010, dT=0.001, label=False, M=mn),
            _rec(sp, 3, k=3, t=3, parent=1, inc=3, V=0.575, T=0.545, dV=0.005, dT=0.003, label=False, accepted=True,
                 M=mn, dT_full=-0.002)]
    write_run(tmp_path, "prefix", [(sp, recs, {}, _info(sp, recs))])
    s = _summary(tmp_path, ["prefix"])
    e = s["loops"][0]["reads"][0]
    # T_1 = 0.550 − 0.006 = 0.544, T_3 = 0.544 + 0.002 = 0.546 (never the prefix T_ll 0.545)
    assert e["incumbent"] == 3 and e["T_K"] == pytest.approx(0.546)
    assert e["E1"] == pytest.approx((0.600 - 0.575) - (0.550 - 0.546)) and e["E2"] == pytest.approx(0.004)
    assert e["E1_SU"] == pytest.approx(0.021 / SU) and "E1_err_SU" not in e  # no full-set error difference is logged
    g = s["estimands"][0]["all"]
    assert g["E6"]["ratio"] == pytest.approx(0.004 / 0.025)
    cal = next(c for c in s["calibration"]["pooled"] if c["subset"] == "all")
    assert cal["dT_common"]["mean"] == pytest.approx((0.004 + 0.001 + 0.003) / 3)  # on the m_n rows


def _chain(spec: dict, n_valid: int, fail_at=(), exit_reason="done", step=0.001) -> tuple:
    recs = [_rec(spec, 0, k=0, t=0, parent=None, inc=0, V=0.7, T=0.6, accepted=True)]
    t, a = 0, 0
    while t < n_valid:
        a += 1
        inc = recs[-1]["incumbent_after"]
        if a in fail_at:
            recs.append(_rec(spec, a, k=t, t=None, parent=inc, inc=inc, failed=True))
            continue
        t += 1
        recs.append(_rec(spec, a, k=t, t=t, parent=inc, inc=a, V=0.7 - 2 * step * t, T=0.6 - step * t,
                         dV=2 * step, dT=step, label=False, accepted=True))
    return spec, recs, {}, _info(spec, recs, exit_reason)


def test_without_truncated_loops_leaves_out_every_read_of_a_truncated_loop(tmp_path):
    """§4.5 and A13: "without truncated loops" drops a truncated loop at every K, also at the nested read K = 10 below
    its K_reached = 11 (a read that is not itself truncated); the reads-based subset keeps that read."""
    tr = _chain(make_spec(None, K=12, max_attempts=14, draws=[0]), 11, fail_at=(3, 7, 11), exit_reason="truncated")
    ok = _chain(make_spec(None, K=12, max_attempts=14, draws=[1]), 12)
    assert tr[3]["truncated"] and tr[3]["K_reached"] == 11 and tr[1][-1]["a"] == 14
    write_run(tmp_path, "trunc", [tr, ok])
    s = _summary(tmp_path, ["trunc"])
    g10 = next(x for x in s["estimands"] if x["K"] == 10)
    assert (g10["loops"], g10["truncated_loops"], g10["truncated_reads"]) == (2, 1, 0)
    assert (g10["all"]["n"], g10["no_truncated_reads"]["n"], g10["no_truncated_loops"]["n"]) == (2, 2, 1)
    assert g10["no_truncated_loops"]["E1"]["mean"] == pytest.approx(0.020 - 0.010)  # the complete loop only
    g12 = next(x for x in s["estimands"] if x["K"] == 12)
    assert (g12["all"]["n"], g12["no_truncated_reads"]["n"], g12["no_truncated_loops"]["n"]) == (2, 1, 1)
    k3 = {k["subset"]: k["n"] for k in s["k3"]}
    assert k3 == {"all": 2, "no_truncated_loops": 1, "no_truncated_reads": 1}
    md = LS.render(LS.clean(s), "test")
    assert "| m1-test | fake | 200 | 10 | 2 (1 / 0) |" in md


def test_cut_replies_delta_binding_and_the_sampled_impure_rate(tmp_path):
    """Cut replies over every attempt with a reply (a cut reply that failed as a syntax error or at train counts
    too); the valid cut ones separately (A15); δ's SE term; the impure rate in the V-independent purity sample."""
    sp = make_spec(None, K=4, max_attempts=10, draws=[0])

    def v(a, k, inc, parent, accepted=False, **x):
        return _rec(sp, a, k=k, t=k, parent=parent, inc=inc, V=0.7 - 0.01 * a, T=0.6 - 0.001 * a, dV=0.01,
                    dT=0.001, label=False, accepted=accepted, **x)

    def f(a, k, kind, **x):
        return _rec(sp, a, k=k, t=None, parent=1, inc=1, failed=True, fail=kind, **x)

    recs = [_rec(sp, 0, k=0, t=0, parent=None, inc=0, V=0.7, T=0.6, accepted=True),
            v(1, 1, 1, 0, True, truncated_reply=True, delta_binding="se", purity_sampled=True),
            f(2, 1, ("reply", "truncated"), truncated_reply=True),
            f(3, 1, ("reply", "syntax_error"), truncated_reply=True),
            f(4, 1, ("train", "train_error"), truncated_reply=True),
            v(5, 2, 1, 1, truncated_reply=False, purity_sampled=True),
            f(6, 2, ("predict", "impure"), truncated_reply=False, purity_sampled=True),
            v(7, 3, 1, 1, truncated_reply=False, delta_binding="se"),
            v(8, 4, 1, 1, truncated_reply=False)]
    write_run(tmp_path, "cut", [(sp, recs, {}, _info(sp, recs))])
    s = _summary(tmp_path, ["cut"])
    fc = s["loops"][0]["failures"]
    assert (fc["replies"], fc["cut_replies"], fc["cut_replies_valid"]) == (8, 4, 1)
    assert fc["cut_replies_failed_kinds"] == {"reply/syntax_error": 1, "reply/truncated": 1, "train/train_error": 1}
    assert (fc["delta_binding_se"], fc["delta_binding_of"]) == (2, 4)
    assert (fc["purity_sampled"], fc["purity_sampled_impure"]) == (3, 1)
    for o in s["ops"]:  # the group row and the variant row
        assert o["truncated_reply_rate"] == pytest.approx(0.5) and o["delta_binding_se_fraction"] == pytest.approx(0.5)
        assert o["impure_rate_sampled"] == pytest.approx(1 / 3) and o["failure_rate"] == pytest.approx(0.5)
    c3 = s["quality"]["per_instance"][0]["criterion3"]  # one loop per instance: no design effect yet
    assert c3["status"] == "provisional" and c3["status_at_deff_1"] in ("pass", "fail", "borderline")
    md = LS.render(LS.clean(s), "test")
    assert "0.500 (4/8)" in md and f"provisional ({c3['status_at_deff_1']} at design effect 1)" in md


def test_timing_and_cost_by_group(tmp_path):
    """§5.9's G1 timing (call latency from the ledger; container, host and slot-wait seconds from the records), per
    (experiment, setting, variant, n) and pooled per variant."""
    loops, ledger = [], [{"type": "run", "run_id": "time", "milestone": "M1"}]
    for n, base, secs in ((200, 10.0, (1.0, 3.0)), (2000, 30.0, (5.0,))):
        sp = make_spec(None, K=2, max_attempts=4, n_val=[n])
        recs = [_rec(sp, 0, k=0, t=0, parent=None, inc=0, V=0.7, T=0.6, accepted=True)]
        for a in (1, 2):
            recs.append(_rec(sp, a, k=a, t=a, parent=0 if a == 1 else 1, inc=1, V=0.69 + 0.001 * a, T=0.59, dV=0.01,
                             dT=0.01, label=False, accepted=a == 1, train_seconds=base * a,
                             predict_seconds=2 * base * a, slot_wait_seconds=base / 10 * a, api_seconds=float(a)))
        loops.append((sp, recs, {}, _info(sp, recs)))
        lid = config.LoopSpec.from_json(sp).loop_id
        ledger += [{"type": "call", "call_id": f"{lid}/{i}", "loop_id": lid, "seconds": x,
                    "input_tokens": 100 * (i + 1), "cost_usd_list": 0.001, "cost_usd": 0.001, "model_returned": "m"}
                   for i, x in enumerate(secs)]
    write_run(tmp_path, "time", loops, ledger=ledger)
    s = _summary(tmp_path, ["time"])
    o = {(x["scope"], x["n_val"]): x for x in s["ops"]}
    assert set(o) == {("group", 200), ("group", 2000), ("variant", "all")}
    g = o[("group", 200)]
    assert g["timing"]["train_seconds"] == {"n": 2, "mean": 15.0, "median": 15.0, "p95": pytest.approx(19.5),
                                           "max": 20.0}
    assert g["timing"]["slot_wait_seconds"]["median"] == pytest.approx(1.5)
    assert g["call_seconds"]["mean"] == 2.0 and g["call_seconds"]["p95"] == pytest.approx(2.9)
    assert g["call_input_tokens_mean"] == 150.0 and g["cost_total_billed"] == pytest.approx(0.002)
    assert o[("group", 2000)]["timing"]["predict_seconds"]["median"] == pytest.approx(90.0)
    pooled = o[("variant", "all")]
    assert pooled["call_seconds"]["n"] == 3 and pooled["call_seconds"]["median"] == 3.0 and pooled["loops"] == 2
    assert pooled["cost_total_billed"] == pytest.approx(0.003)
    assert s["loops"][0]["timing_median"]["train_seconds"] == 15.0 and s["loops"][0]["call_seconds_median"] == 2.0
    md = LS.render(LS.clean(s), "test")
    assert "## Timing" in md and "| m1-test | fake | 200 | 2.0 / 2.9 (2) | 150 | 15.0 / 19.5 (2) |" in md


def test_sandbox_checks_come_from_the_commit_point(tmp_path):
    """The status is the runner's (``controls.sandbox_check.pending`` on sandbox_check.json); a pending check is never
    a disagreement; agreement of the time rule is reported."""
    rng = np.random.default_rng(8)
    loops = []
    for d in range(5):
        sp = make_spec(C5, instances=[f"inst-{d}"])
        loops.append((sp, *simulate(EDIT, sp, rng)))
    sa = make_spec(None, instances=["inst-0"])
    loops.append((sa, *simulate(EDIT, sa, rng)))  # an agent loop: no check
    write_run(tmp_path, "ctrl", loops)
    dirs = [tmp_path / "raw" / "ctrl" / "loops" / config.LoopSpec.from_json(sp).loop_id for sp, *_ in loops]

    def put(d, copy, check):
        info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
        (d / "loop.json").write_text(json.dumps({**info, "sandbox_check": copy}), encoding="utf-8")
        if check is not None:
            (d / LS.SANDBOX_CHECK).write_text(json.dumps(check), encoding="utf-8")

    ok = {"status": "complete", "agree": True, "within_time_rule": True, "n_checked": 2}
    bad = {**ok, "agree": False, "within_time_rule": False}
    infra = {"status": "pending", "agree": False, "within_time_rule": True, "n_checked": 0}
    put(dirs[0], ok, None)  # a crash between the two writes: loop.json says complete, the commit point is missing
    put(dirs[1], ok, infra)  # a re-run that crashed between the writes: loop.json new, the check file old
    put(dirs[2], infra, infra)  # left pending by an infrastructure condition (check_loop writes agree False)
    put(dirs[3], bad, bad)
    put(dirs[4], ok, ok)
    s = _summary(tmp_path, ["ctrl"])
    st = {(r["proposer_kind"], r["instance_id"]): r["sandbox_check"] for r in s["loops"]}
    assert [st[("c5", f"inst-{d}")]["status"] for d in range(5)] == ["pending", "pending", "pending", "complete",
                                                                      "complete"]
    assert st[("c5", "inst-0")]["loop_json_status"] == "complete" and st[("c5", "inst-1")]["copies_differ"] is True
    assert st[("scripted", "inst-0")] is None
    o = next(x for x in s["ops"] if x["scope"] == "variant" and x["proposer_kind"] == "c5")
    assert o["sandbox_checks"] == {"complete": 2, "pending": 3}
    assert (o["sandbox_checks_disagree"], o["sandbox_checks_outside_time_rule"], o["sandbox_check_copies_differ"]) \
        == (1, 1, 1)
    md = LS.render(LS.clean(s), "test")
    assert "complete 2, pending 3 (1 disagree; 1 outside the time rule; 1 loop.json copy differs)" in md


def _one_step(sp: dict, T0: float, TK: float, label: bool, done: bool = True) -> tuple:
    recs = [_rec(sp, 0, k=0, t=0, parent=None, inc=0, V=0.70, T=T0, accepted=True),
            _rec(sp, 1, k=1, t=1, parent=0, inc=1, V=0.60, T=TK, dV=0.10, dT=T0 - TK, label=label, accepted=True)]
    return sp, recs, {}, (_info(sp, recs) if done else None)


def test_k2_headroom_closed_and_within_1pct_by_hand(tmp_path):
    """Headroom closed at n = 20k is the ratio of means per instance, then the median over instances; it stays
    pending while a planned n = 20k loop is not done or not started; P(dT > δ) is the F1 rate even when the variant
    also ran F0 on the instance."""
    def spec(inst, d, n=20_000, K=1, **kw):
        return make_spec(None, K=K, max_attempts=2 * K, instances=[inst], draws=[d], n_val=[n], **kw)

    loops = [_one_step(spec("pool-a", 0), 0.55, 0.53, True), _one_step(spec("pool-a", 1), 0.56, 0.55, False),
             _one_step(spec("pool-b", 0), 0.60, 0.50, True), _one_step(spec("pool-b", 0, 200), 0.60, 0.58, True),
             _one_step(spec("pool-a", 0, 200, arms=["F0"]), 0.55, 0.50, True)]
    card = loops[0][0]["card_hash"]
    refs = (("pool-a", 0, 0.45, 0.55), ("pool-a", 1, 0.46, 0.56), ("pool-b", 0, 0.50, 0.60))
    _pairs(tmp_path, [{"namespace": "pilot", "instance_id": i, "draw": d, "card_hash": card, "status": "ok",
                       "R_ref": r, "T_start": t} for i, d, r, t in refs])
    write_run(tmp_path, "k2", loops)
    s = _summary(tmp_path, ["k2"])
    (k2,) = s["k2"]
    per = {p["instance_id"]: p for p in k2["instances"]}
    assert per["pool-a"]["headroom_closed_n20k"] == pytest.approx((0.02 + 0.01) / (0.10 + 0.10))
    assert per["pool-b"]["headroom_closed_n20k"] == pytest.approx(1.0)
    assert k2["median_headroom_closed_n20k"] == pytest.approx((0.15 + 1.0) / 2) and k2["headroom_status"] == "complete"
    assert k2["instances_headroom_ge_20pct"] == 1
    # within 1%: pool-b's n = 20k loop reaches R_ref (0.50 ≤ 1.01 × 0.50; 0 ≤ 1% of the headroom); its n = 200 loop
    # (0.58) and pool-a's loops do not
    assert (per["pool-b"]["within_1pct_rel"], per["pool-b"]["within_1pct_headroom"], per["pool-b"]["loops_with_ref"]) \
        == (1, 1, 2)
    assert (per["pool-a"]["within_1pct_rel"], per["pool-a"]["within_1pct_headroom"]) == (0, 0)
    # pool-a: F1 labels True, False (0.5); the F0 loop's True is another arm's rate
    q = {x["arm"]: x["p_improve"] for x in s["quality"]["per_instance"] if x["instance_id"] == "pool-a"}
    assert q == {"F0": 1.0, "F1": 0.5} and per["pool-a"]["p_improve"] == 0.5
    # a not-done n = 20k loop on pool-a and a not-started one on pool-b (known from meta.json's start block)
    late, unstarted = spec("pool-a", 1, K=2), spec("pool-b", 1)  # K = 2: one more n = 20k loop on pool-a
    write_run(tmp_path, "k2p", loops[:4] + [_one_step(late, 0.55, 0.54, True, done=False)])
    com = tmp_path / "committed" / "k2p"
    uid = config.LoopSpec.from_json(unstarted).loop_id
    part = json.loads((com / "partition.json").read_text(encoding="utf-8"))
    (com / "partition.json").write_text(json.dumps({**part, "loops": part["loops"] + [uid]}), encoding="utf-8")
    meta = json.loads((com / "meta.json").read_text(encoding="utf-8"))
    meta["start"]["loops"] = {uid: {**unstarted, "experiment_key_id": "x"}}
    (com / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    s = _summary(tmp_path, ["k2p"])
    (k2,) = s["k2"]
    per = {p["instance_id"]: p for p in k2["instances"]}
    assert s["runs"]["k2p"]["not_started"] == [uid]
    assert per["pool-a"]["headroom_closed_n20k"] is None and per["pool-a"]["loops_n20k_not_done"] == 1
    assert per["pool-a"]["headroom_closed_n20k_partial"] == pytest.approx(0.15)
    assert per["pool-b"]["headroom_closed_n20k"] is None and per["pool-b"]["loops_n20k_planned"] == 2
    assert k2["headroom_status"] == "pending" and k2["median_headroom_closed_n20k"] is None


def test_the_reference_pairs_table_reads_t0_from_starter_loops(tmp_path):
    st = make_spec(None, K=1, max_attempts=2)
    c2 = make_spec({"label": "c2", "kind": "c2"}, K=1, max_attempts=2)
    a = _one_step(st, 0.550, 0.54, True)
    b = [_rec(c2, 0, k=0, t=0, parent=None, inc=0, V=0.70, T=0.530, accepted=True, kind0="c2-base"),
         _rec(c2, 1, k=1, t=1, parent=0, inc=1, V=0.60, T=0.52, dV=0.1, dT=0.01, label=True, accepted=True)]
    write_run(tmp_path, "pairs", [a, (c2, b, {}, _info(c2, b))])  # the C2 loop last: it never fills the row
    _pairs(tmp_path, [{"namespace": "pilot", "instance_id": "test-binary", "draw": 0, "card_hash": st["card_hash"],
                       "status": "ok", "R_ref": 0.50, "T_start": 0.549}])
    (p,) = _summary(tmp_path, ["pairs"])["ref_pairs"]
    assert p["T_0"] == 0.550 and p["T_0_minus_T_start"] == pytest.approx(0.001)
    assert p["starter_loops"] == 1 and p["starter_T_0_disagree"] is False


def test_outputs_label_scrub_and_never_rewrite_a_runs_loops_jsonl(tmp_path):
    write_run(tmp_path, "hand", hand_loops())
    common = ["--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
              "--ref-root", str(tmp_path / "ref-hpo")]
    own = tmp_path / "committed" / "hand" / "loops.jsonl"
    # --out (a run named twice counts once): loops.jsonl goes beside the scratch summary, the run's is not written
    assert LS.main(["--run-id", "hand", "--run-id", "hand", *common, "--out", str(tmp_path / "scratch")]) == 0
    assert not own.exists()
    assert len((tmp_path / "scratch" / "loops.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    sj = json.loads((tmp_path / "scratch" / "summary.json").read_text(encoding="utf-8"))
    assert sj["run_ids"] == ["hand"] and sj["duplicate_experiment_keys"] == [] and len(sj["loops"]) == 2
    home = str(Path.home())
    assert home in str(tmp_path)  # the raw root is outside the repository, under the home folder
    for f in ("summary.json", "summary.md", "loops.jsonl"):
        text = (tmp_path / "scratch" / f).read_text(encoding="utf-8")
        for h in (home, home.replace("\\", "/"), json.dumps(home)[1:-1]):
            assert h not in text, (f, h)
    assert sj["loops"][0]["raw_path"].startswith("~") and "~" in sj["command"]
    # --exploratory on one namespace: labelled, not "pooled"; the run's loops.jsonl is left alone
    assert LS.main(["--run-id", "hand", *common, "--exploratory"]) == 0
    md = (tmp_path / "committed" / "hand" / "summary.md").read_text(encoding="utf-8")
    assert "labelled exploratory (--exploratory); one namespace" in md and "are pooled (--exploratory)" not in md
    assert not own.exists()
    assert LS.main(["--run-id", "hand", *common]) == 0 and own.exists()  # the default invocation writes it


def test_mixed_science_hashes_across_runs_are_flagged(tmp_path):
    rng = np.random.default_rng(9)
    a = make_spec(None, draws=[0])
    b = with_spec(make_spec(None, draws=[1]), science_hash="sci-other")
    write_run(tmp_path, "ra", [(a, *simulate(SEEDSWAP, a, rng))])
    write_run(tmp_path, "rb", [(b, *simulate(SEEDSWAP, b, rng))],
              sessions_science=[{"science_hash": {"scripted": "sci-other"}, "infra_hash": "infra-1"}])
    s = _summary(tmp_path, ["ra", "rb"])
    assert s["runs"]["ra"]["mixed_science_hash"] == [] and s["runs"]["rb"]["mixed_science_hash"] == []
    assert s["joint_hashes"]["mixed_science_hash"] == ["scripted"]
    md = LS.render(LS.clean(s), "test")
    assert "Mixed science hashes across the selected runs for scripted" in md


# end to end on a fake-sandbox run (the dry run's shape: a scripted loop and a control in one cell) --------------------
def test_both_scripts_run_on_a_fake_sandbox_run(loop_data, tmp_path):
    base = {k: v for k, v in config_dict().items() if k != "proposer"}
    cfg = config.parse_config({**base, "proposers": [{"label": "fake", "kind": "scripted", "params": {"script": "e2e"}},
                                                     {"label": "c5", "kind": "c5", "params": {"mix": "global"}}]})
    rts = roots(tmp_path)
    out = runner.Session(cfg, "dry", runner.Options(fake_sandbox=True), rts, loop_data).run()
    records.close_jsonl()
    assert out["exit_reason"] == "done", out
    common = ["--raw-root", str(rts.raw), "--committed-root", str(rts.committed)]
    assert LS.main(["--run-id", "dry", "--ref-root", str(tmp_path / "none"), *common]) == 0
    assert LR.main(["--run-id", "dry", *common]) == 0
    folder = rts.committed / "dry"
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    r = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
    assert {x["proposer_label"] for x in s["loops"]} == {"fake", "c5"} and not r["real_path_not_reproduced"]
    assert len((folder / "loops.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    for row in s["loops"]:  # E1 at the loop's K from the records by hand
        recs = records.read_jsonl(rts.raw / "dry" / "loops" / row["loop_id"] / "proposals.jsonl")
        info = records.read_json(rts.raw / "dry" / "loops" / row["loop_id"] / "loop.json")
        e = next(x for x in row["reads"] if x["K"] == 12)
        inc = recs[e["incumbent"]]
        T_K = LS.full_T(recs)[inc["a"]][0]
        assert e["E1"] == pytest.approx((recs[0]["V_ll"] - inc["V_ll"]) - (recs[0]["T_ll"] - T_K), abs=1e-15)
        assert e["E1_SU"] == pytest.approx(e["E1"] / (info["sigma0_ll"] / math.sqrt(200)))
        want = ref.replay(rts.raw / "dry" / "loops" / row["loop_id"])
        got = next(x for x in r["loops"] if x["loop_id"] == row["loop_id"])
        for cset in LR.CANDIDATE_SETS:
            for g in got["reads"][cset]:
                if g["incumbent"] is not None:
                    for q in ("O_K", "O_K_common", "S_K", "A_K", "S_K_mixed", "A_K_mixed", "Op_K", "Ap_K"):
                        w = want[cset][g["K"]][q]
                        assert (g[q] is None and w is None) or g[q] == pytest.approx(w, abs=1e-9), (row["loop_id"], q)
    per = [c for c in r["agent_vs_c5"]["per_cell"] if c["candidates"] == "valid" and c["subset"] == "all"]
    assert {c["K"] for c in per} == {10, 12} and {c["c5_mix"] for c in per} == {"global"}
    assert "## Calibration targets" in (folder / "summary.md").read_text(encoding="utf-8")
    # the fake sandbox's end-of-loop check is "skipped" in the commit point; both scripts pair the calibration
    c5 = next(x for x in s["loops"] if x["proposer_kind"] == "c5")
    assert c5["sandbox_check"]["status"] == "skipped" and not c5["sandbox_check"]["copies_differ"]
    assert [c["cells"] for c in r["calibration_paired"]] == [c["cells"] for c in s["calibration"]["paired"]] == [1, 1]
    assert r["calibration_paired"][0]["agent"] == s["calibration"]["paired"][0]["agent"]
    fake = next(o for o in s["ops"] if o["scope"] == "group" and o["proposer_kind"] == "scripted")
    assert fake["timing"]["train_seconds"]["n"] > 0 and fake["replies"] == fake["attempts"]


# sensitivity readings with loops left out (decisions.md, 2026-10-12 (evening), item 2) ------------------------------
DEFAULT_KEYS = {"generated_by", "generated_utc", "git", "run_ids", "namespaces", "exploratory", "pooled_namespaces",
                "ref_runs", "joint_hashes", "headroom_mix", "machine_mix", "pairing", "runs", "duplicate_experiment_keys",
                "variants", "settings", "loops", "estimands", "quality", "k2", "k3", "sds", "calibration", "ops",
                "ref_pairs"}  # machine_mix: every summary since #50 (docs/h285-support-design.md section 3.7)


def _hand_ids() -> tuple[str, str]:
    la, lb = (config.LoopSpec.from_json(sp).loop_id for sp, *_ in hand_loops())
    return la, lb


def test_without_an_exclusion_nothing_about_one_appears(tmp_path):
    """No option: the summary's keys, summary.md and loops.jsonl are as before (no exclusion block, banner or field)."""
    write_run(tmp_path, "hand", hand_loops())
    s = _summary(tmp_path, ["hand"])
    assert set(s) == DEFAULT_KEYS
    common = ["--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
              "--ref-root", str(tmp_path / "ref-hpo")]
    assert LS.main(["--run-id", "hand", *common, "--out", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert "Sensitivity reading" not in md and "Left out:" not in md
    assert "exclusion" not in json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    for line in (tmp_path / "out" / "loops.jsonl").read_text(encoding="utf-8").splitlines():
        assert "sensitivity" not in json.loads(line)
    # summary.md without an exclusion is the one with an (empty) exclusion less exactly its banner's lines: the
    # banner adds nothing, not even a blank line, when there is none
    c = LS.clean(s)
    assert LS.exclusion_banner(c) == []
    x = {**c, "exclusion": {"what": "w", "sources": [], "left_out": [], "not_found": []}}
    banner, md0, md1 = LS.exclusion_banner(x), LS.render(c, "t").splitlines(), LS.render(x, "t").splitlines()
    assert banner and len(md1) == len(md0) + len(banner)
    i = next(j for j in range(len(md1)) if md1[j:j + len(banner)] == banner)
    assert md1[:i] + md1[i + len(banner):] == md0


def test_an_exclusion_leaves_loops_out_of_everything_and_says_so(tmp_path):
    write_run(tmp_path, "hand", hand_loops())
    la, lb = _hand_ids()
    ex = LS.cr.Exclusion({lb: "rerun planned", "pilot-ghost": "listed"}, [{"kind": "file", "path": "x.txt",
                                                                           "sha256": "a" * 64, "loops": [lb]}])
    s = _summary(tmp_path, ["hand"], exclude=ex)
    assert [r["loop_id"] for r in s["loops"]] == [la]
    assert s["exclusion"]["left_out"] == [{"run_id": "hand", "loop_id": lb, "started": True, "done": True,
                                           "model_requested": None, "tier": None, "why": "rerun planned"}]
    assert s["exclusion"]["not_found"] == ["pilot-ghost"]
    g = next(x for x in s["estimands"] if x["K"] == 3)
    assert g["loops"] == 1 and g["all"]["E1"]["mean"] == pytest.approx(0.025)  # loop A alone (by hand above)
    assert s["runs"]["hand"]["loops_started"] == 1 and s["quality"]["per_instance"][0]["loops"] == 1
    md = LS.render(LS.clean(s), "test")
    assert "**Sensitivity reading: 1 loop(s) left out of every table below**" in md
    assert f"- Left out: `hand/{lb}`: rerun planned." in md and "`pilot-ghost`" in md
    assert "Listed in `x.txt` (SHA256 aaaaaaaaaaaa): 1 loop(s), left out of every selected run." in md


def test_excluded_not_started_loops_leave_the_plan_too():
    run = LS.RunLog("r", None, None, None, None, [], [], [], not_started=["x", "y"])
    out = LS.apply_exclusion([run], LS.cr.Exclusion({"x": "why"}, []))
    assert run.not_started == ["y"]
    assert out == [{"run_id": "r", "loop_id": "x", "started": False, "done": False, "model_requested": None,
                    "tier": None, "why": "why"}]


def test_a_loop_the_rule_names_is_left_out_of_the_records_pilot_run_only():
    """Loop ids repeat across runs (pilot-luna-20261009 shares pilot-luna-20261010's): a loop the rule names is left
    out of the record's pilot run, never of another run with the same id; a listed loop is left out of every run."""
    ex = LS.cr.Exclusion({"x": "affected", "y": "listed"}, [], {"x": "pilot-b"})
    a = LS.RunLog("pilot-a", None, None, None, None, [], [], [], not_started=["x", "y"])
    b = LS.RunLog("pilot-b", None, None, None, None, [], [], [], not_started=["x", "y"])
    out = LS.apply_exclusion([a, b], ex)
    assert a.not_started == ["x"] and b.not_started == []
    assert [(y["run_id"], y["loop_id"], y["why"]) for y in out] == [("pilot-a", "y", "listed"),
                                                                   ("pilot-b", "x", "affected"),
                                                                   ("pilot-b", "y", "listed")]


def test_the_cli_writes_a_sensitivity_summary_only_to_a_folder_of_its_own(tmp_path, capsys):
    write_run(tmp_path, "hand", hand_loops())
    la, lb = _hand_ids()
    common = ["--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
              "--ref-root", str(tmp_path / "ref-hpo")]
    lst = tmp_path / "leave-out.txt"
    lst.write_text(f"{lb}  # a test reason\n", encoding="utf-8")
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(lst)]) == 2
    assert "needs its own --out folder" in capsys.readouterr().err
    own = tmp_path / "committed" / "hand"
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(lst), "--out", str(own)]) == 2
    assert "a run's own summary folder" in capsys.readouterr().err
    assert not (own / "summary.md").exists() and not (own / "loops.jsonl").exists()
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(tmp_path / "missing.txt"),
                    "--out", str(tmp_path / "sens")]) == 2
    out = tmp_path / "sens"
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(lst), "--out", str(out)]) == 0
    sj = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [y["loop_id"] for y in sj["exclusion"]["left_out"]] == [lb]
    assert sj["exclusion"]["left_out"][0]["why"] == "a test reason" and "--exclude-loops" in sj["command"]
    lines = [json.loads(x) for x in (out / "loops.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["loop_id"] for r in lines] == [la]
    assert lines[0]["sensitivity"]["left_out"] == [{"run_id": "hand", "loop_id": lb, "done": True,
                                                    "model_requested": None, "tier": None, "why": "a test reason"}]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "Sensitivity reading: 1 loop(s) left out" in md and "a test reason" in md
    assert not (own / "loops.jsonl").exists()  # the run's own loops.jsonl is never written by a sensitivity run
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(lst), "--out", str(out)]) == 0  # rerun: fine
    # a folder that already holds a full summary is never overwritten by a sensitivity one
    full = tmp_path / "full"
    assert LS.main(["--run-id", "hand", *common, "--out", str(full)]) == 0
    before = (full / "summary.md").read_bytes()
    assert LS.main(["--run-id", "hand", *common, "--exclude-loops", str(lst), "--out", str(full)]) == 2
    assert "holds a summary.json without loops left out" in capsys.readouterr().err
    assert (full / "summary.md").read_bytes() == before


def test_a_sensitivity_summary_never_takes_a_default_folder(tmp_path):
    """Refused: a selected run's folder, the selected runs' default joint folder in either order of the run ids, and
    any folder holding a summary.json without loops left out (or one that cannot be read); allowed: a new folder, a
    sensitivity folder, a joint folder of other runs that holds nothing yet."""
    root = tmp_path / "committed"
    ok = LS.check_sensitivity_out
    for bad in (root / "A", root / "B", root / "joint-A+B", root / "joint-B+A"):
        with pytest.raises(LS.SummaryRefused, match="a run's own summary folder"):
            ok(bad, ["A", "B"], root)
    with pytest.raises(LS.SummaryRefused, match="needs its own --out folder"):
        ok(None, ["A"], root)
    full = tmp_path / "earlier"
    full.mkdir()
    (full / "summary.json").write_text(json.dumps({"run_ids": ["A"]}), encoding="utf-8")
    with pytest.raises(LS.SummaryRefused, match="without loops left out"):
        ok(full, ["A", "B"], root)
    (full / "summary.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(LS.SummaryRefused, match="without loops left out"):
        ok(full, ["A", "B"], root)
    sens = tmp_path / "sens"
    sens.mkdir()
    (sens / "summary.json").write_text(json.dumps({"exclusion": {"left_out": []}}), encoding="utf-8")
    ok(sens, ["A", "B"], root)
    ok(tmp_path / "new", ["A", "B"], root)
    ok(root / "joint-A+C", ["A", "B"], root)


def test_the_affected_rule_resolves_through_a_contention_record(tmp_path):
    from contention_fixtures import att, write_record

    write_run(tmp_path, "hand", hand_loops())
    la, lb = _hand_ids()
    rows = [att(lb, a, outcome="predict_timeout", share=0.9) for a in range(1, 6)] + [att(la, 1, share=0.0)]
    p = write_record(tmp_path / "contention", rows, run_id="contention-t", pilot_run="hand")
    common = ["--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
              "--ref-root", str(tmp_path / "ref-hpo")]
    assert LS.main(["--run-id", "hand", *common, "--exclude-affected", str(p), "--out", str(tmp_path / "sens")]) == 0
    sj = json.loads((tmp_path / "sens" / "summary.json").read_text(encoding="utf-8"))
    (y,) = sj["exclusion"]["left_out"]
    assert y["loop_id"] == lb and y["why"].startswith("affected: 5 predict time-outs among its 5 busy attempts")
    assert sj["exclusion"]["sources"][0]["kind"] == "rule" and [r["loop_id"] for r in sj["loops"]] == [la]
    assert "loops of `hand` only" in (tmp_path / "sens" / "summary.md").read_text(encoding="utf-8")
    # a record of another pilot run whose loop ids match: nothing is left out of this run, and the output says so
    other = write_record(tmp_path / "contention-other", rows, run_id="contention-o", pilot_run="pilot-other")
    assert LS.main(["--run-id", "hand", *common, "--exclude-affected", str(other), "--out",
                    str(tmp_path / "sens-other")]) == 0
    so = json.loads((tmp_path / "sens-other" / "summary.json").read_text(encoding="utf-8"))
    assert so["exclusion"]["left_out"] == [] and so["exclusion"]["not_found"] == [lb]
    assert sorted(r["loop_id"] for r in so["loops"]) == sorted([la, lb])
    assert "Named but left out of no selected run" in (tmp_path / "sens-other" / "summary.md").read_text(
        encoding="utf-8")
