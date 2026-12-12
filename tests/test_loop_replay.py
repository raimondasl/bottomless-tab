"""The definition-8 logged replay (design §5.9, §11; PLAN §10): ``analysis/loop_replay.py`` against the independent
``tests/reference_replay.py`` on synthetic logs in the record format generated from ``decomposition_sim``'s proposer
models (seed swap, edit chain, known tilt), for full-scored and prefix-scored arms, the F3 ladder, display
precision, both counting indices and truncated loops; its means against ``run_cell``'s within Monte Carlo error;
exchangeable C2-like candidates (A ≈ 0 on the common T rows, a visible offset on mixed rows); the leave-set-out T;
the replay with and without impure candidates and completion failures, each alone and together; the subsets without
truncated loops and without truncated reads; the run-level checks (C2's A ≈ 0, the V' placebo, A_K(agent) − A_K(C5)
per cell joined on the experiment key), the paired calibration and the cells that never join, duplicate keys and
science hashes mixed across runs, the refusal to pool namespaces, the exploratory label and scrubbed outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import reference_replay as ref
from analysis import decomposition_sim as sim
from analysis import loop_replay as LR
from analysis import loop_summary as LS
from harness import config, records, rules
from synthetic_logs import EDIT, SEEDSWAP, TILT, make_spec, simulate, with_spec, write_run

QS = ("O_K", "O_K_common", "S_K", "A_K", "S_K_mixed", "A_K_mixed", "Op_K", "Ap_K", "N_acc_shadow")
C2 = {"label": "c2", "kind": "c2"}
C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}
F3 = {"arms": ["F3"], "full_scoring": {"F1": "all", "default": "near_delta"}}

# (name, proposer, spec settings, model, rng seed, M private rows)
SCENARIOS = [
    ("full-seedswap", None, {}, SEEDSWAP, 1, 4000),
    ("full-edit-failures", None, {}, replace(EDIT, p_fail=0.3, p_impure=0.3), 2, 4000),
    ("full-tilt", None, {}, TILT, 3, 4000),
    ("prefix-c2-like", C2, {}, replace(SEEDSWAP, prefix_offset=0.1, p_fail=0.2, p_impure=0.4, p_completion=0.4),
     8, 4000),
    ("prefix-c5-edit", C5, {}, replace(EDIT, p_fail=0.2, p_completion=0.3), 5, 4000),
    ("prefix-near-delta", C5, {"delta_headroom": 0.0}, replace(EDIT, prefix_offset=0.05), 6, 4000),
    ("f3-ladder", None, F3, replace(EDIT, p_fail=0.2), 7, 4000),
    ("display", None, {"accept_precision": "display", "feedback_digits": 2}, TILT, 8, 4000),
    ("count-attempts", None, {"failures_count_toward_K": True}, replace(EDIT, p_fail=0.3), 9, 4000),
    ("truncated-carry", None, {"max_attempts": 14}, replace(SEEDSWAP, p_fail=0.5), 10, 4000),
    ("truncated-t-max", C2, {"max_attempts": 14, "truncated_K_rule": "read_at_t_max"},
     replace(SEEDSWAP, p_fail=0.5), 11, 4000),
    ("truncated-exclude", None, {"max_attempts": 14, "truncated_K_rule": "exclude"}, replace(EDIT, p_fail=0.5), 12,
     4000),
    # §4.6, the predict headroom rule (2026-10-09): slow proposals stay valid and are never accepted, full-scored and
    # prefix-scored (with impure and completion failures among the scored candidates)
    ("full-headroom", None, {"accept_predict_headroom": 0.8}, replace(TILT, p_slow=0.4, p_impure=0.2), 13, 4000),
    ("prefix-headroom", None, {"accept_predict_headroom": 0.8, "full_scoring": {"default": "near_delta"}},
     replace(EDIT, p_slow=0.4, p_impure=0.2, p_completion=0.2, prefix_offset=0.05), 14, 4000),
    # stage B's logged share (the researcher's approval of 2026-10-12): every proposal rescored near δ, and seed 17
    # gives a rejected proposal whose slow rescore keeps a candidate-set replay from accepting it
    ("prefix-headroom-rescored", None, {"accept_predict_headroom": 0.8, "full_scoring": {"default": "near_delta"},
                                        "delta_headroom": 0.0},
     replace(EDIT, p_slow=0.5, p_impure=0.3, p_completion=0.3, prefix_offset=0.05), 17, 4000),
]


def _spec(proposer, settings: dict) -> dict:
    s = dict(settings)
    return make_spec(proposer, **s)


def _write(tmp_path, run_id: str, loops: list[tuple]) -> LS.RunLog:
    write_run(tmp_path, run_id, loops)
    return LS.load_run(run_id, tmp_path / "raw", tmp_path / "committed")


@pytest.fixture(scope="module")
def scenario_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("replay")
    out = {}
    for name, proposer, settings, model, seed, M in SCENARIOS:
        spec = _spec(proposer, settings)
        recs, arrays, info = simulate(model, spec, np.random.default_rng(seed), M=M)
        run = _write(tmp, name, [(spec, recs, arrays, info)])
        out[name] = run.loops[0]
    return out


def _close(a, b) -> bool:
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 1e-9)


@pytest.mark.parametrize("name", [s[0] for s in SCENARIOS])
def test_the_replay_agrees_with_the_independent_reference(scenario_runs, name):
    lg = scenario_runs[name]
    got = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    want = ref.replay(lg.dir)
    assert got["real_path_reproduced"]
    for cset in LR.CANDIDATE_SETS:
        reads = {e["K"]: e for e in got["reads"][cset] if e["incumbent"] is not None}
        assert set(reads) == set(want[cset]), (cset, set(reads), set(want[cset]))
        for K, e in reads.items():
            for q in QS:
                assert _close(e[q], want[cset][K][q]), (name, cset, K, q, e[q], want[cset][K][q])
                if q != "N_acc_shadow" and e[q] is not None:
                    assert e[f"{q}_SU"] == pytest.approx(e[q] / (lg.info["sigma0_ll"] / math.sqrt(lg.n)))


def test_a_rejected_proposals_logged_stage_b_share_decides_a_replay(scenario_runs, monkeypatch):
    """The researcher's approval of 2026-10-12: a replay holds a rejected proposal to its near-δ rescore's logged
    share, as the online rule would have held its completion. In this scenario the share decides at least one
    candidate-set replay: read without it, the replays differ (and the reference, which reads it, agrees with the
    replay that reads it: test_the_replay_agrees_with_the_independent_reference)."""
    lg = scenario_runs["prefix-headroom-rescored"]
    slow = [r for r in lg.records if not r["would_accept"] and (r.get("stage_b_headroom_used") or 0) > 0.8
            and (r.get("predict_headroom_used") or 0) <= 0.8]
    assert slow  # a rejected proposal whose stage A was within the rule and whose rescore was not
    got = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    real = rules.headroom_eligible
    monkeypatch.setattr(rules, "headroom_eligible",
                        lambda rec, h: real({k: v for k, v in rec.items() if k != "stage_b_headroom_used"}, h))
    blind = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    assert blind["reads"] != got["reads"] and got["real_path_reproduced"] and blind["real_path_reproduced"]


def test_the_scenarios_cover_what_they_should(scenario_runs):
    def tally(name):
        recs = scenario_runs[name].records
        return {"impure": sum(r["failure_kind"] == "impure" for r in recs),
                "completion": sum(r["failed_at"] == "completion" for r in recs),
                "full_rows": sum(r["T_rows"] == recs[0]["T_rows"] for r in recs[1:] if r["T_rows"]),
                "prefix_rows": sum(r["T_rows"] not in (None, recs[0]["T_rows"]) for r in recs[1:]),
                "accepted_prefix": sum(r["accepted"] and r["dT_full"] is not None and r["T_rows"] != recs[0]["T_rows"]
                                       for r in recs[1:]),
                "failed": sum(r["status"] == "failed" for r in recs)}

    c2 = tally("prefix-c2-like")
    assert c2["impure"] and c2["completion"] and c2["prefix_rows"] and c2["accepted_prefix"]
    assert tally("prefix-near-delta")["full_rows"]  # δ = max(0, 5 SE): near-δ rescoring on every private row
    assert tally("full-edit-failures")["impure"] and not tally("full-seedswap")["prefix_rows"]
    for name, rule in (("truncated-carry", "carry_forward"), ("truncated-t-max", "read_at_t_max"),
                       ("truncated-exclude", "exclude")):
        lg = scenario_runs[name]
        assert lg.info["truncated"] and lg.info["K_reached"] < lg.spec["K"] and lg.spec["truncated_K_rule"] == rule
    lg = scenario_runs["truncated-exclude"]
    ex = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    trunc = [e["incumbent"] for e in ex["reads"]["valid"] if e["truncated"]]
    assert trunc and set(trunc) == {None}
    lg = scenario_runs["truncated-t-max"]
    tm = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    assert {e["K_read"] for e in tm["reads"]["valid"] if e["truncated"]} == {lg.info["K_reached"]}
    ca = scenario_runs["count-attempts"]
    assert [r["k"] for r in ca.records] == [r["a"] for r in ca.records] and ca.records[-1]["a"] == ca.spec["K"]
    # §4.6: blocked would-be winners in both headroom scenarios; scored failures over the share in the prefix one
    for name in ("full-headroom", "prefix-headroom"):
        recs = scenario_runs[name].records
        assert any(r["accept_blocked"] and r["would_accept"] for r in recs), name
        assert not any(r["accepted"] and r["accept_blocked"] for r in recs), name
    assert any(r["status"] == "failed" and (r["predict_headroom_used"] or 0) > 0.8
               for r in scenario_runs["prefix-headroom"].records)


def test_impure_candidates_and_completion_failures_enter_only_their_candidate_sets(scenario_runs):
    """§9.3 (with and without impure candidates) and §5.4 (with and without completion failures), each on its own and
    together, so neither effect hides the other."""
    lg = scenario_runs["prefix-c2-like"]
    got = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    n_imp = sum(r["failure_kind"] == "impure" for r in lg.records)
    n_comp = sum(r["failed_at"] == "completion" for r in lg.records)
    last = {c: got["reads"][c][-1] for c in LR.CANDIDATE_SETS}
    v = last["valid"]
    assert (got["n_impure"], got["n_completion"]) == (n_imp, n_comp) and n_imp > 0 and n_comp > 0
    assert last["valid+impure"]["n_candidates"] - v["n_candidates"] == n_imp
    assert last["valid+completion"]["n_candidates"] - v["n_candidates"] == n_comp
    assert last["all_scored"]["n_candidates"] - v["n_candidates"] == n_imp + n_comp
    for c in LR.CANDIDATE_SETS:  # the real path is the same in every set
        assert last[c]["O_K_common"] == v["O_K_common"] and last[c]["Op_K"] == v["Op_K"]
    # an impure candidate (a completion failure) that wins every shadow set moves S_K only in the sets holding it
    for kind, sets in (("impure", ("valid+impure", "all_scored")), ("completion", ("valid+completion", "all_scored"))):
        recs = [dict(r) for r in lg.records]
        bad = next(r for r in recs if (r["failure_kind"] == "impure" if kind == "impure"
                                       else r["failed_at"] == "completion"))
        bad["shadow_ll"] = [x - 1.0 for x in bad["shadow_ll"]]
        got2 = LR.replay_loop(recs, lg.spec, lg.info, lg.arrays)
        for c in LR.CANDIDATE_SETS:
            moved = got2["reads"][c][-1]["S_K"] - last[c]["S_K"]
            assert (moved > 0.5) if c in sets else moved == 0, (kind, c, moved)


def test_a_path_the_rule_does_not_reproduce_is_reported(scenario_runs):
    lg = scenario_runs["full-tilt"]
    recs = [dict(r) for r in lg.records]
    rej = next(r for r in recs[1:] if r["status"] == "valid" and not r["accepted"])
    rej["V_ll"] = recs[rej["parent_attempt"]]["V_ll"] - 1.0  # the rule would have accepted it
    assert not LR.replay_loop(recs, lg.spec, lg.info, lg.arrays)["real_path_reproduced"]


# the leave-set-out T and the common row set -------------------------------------------------------------------------
def test_the_leave_set_out_t_removes_the_shadow_rows(scenario_runs):
    lg = scenario_runs["prefix-c2-like"]
    spec, recs = lg.spec, lg.records
    rule = LR.rules.rule_for(spec["arm"], accept_precision=spec["accept_precision"], f3_eta_mult=spec["f3_eta_mult"],
                             feedback_digits=spec["feedback_digits"])
    C = LR.candidates(recs, spec, lg.arrays, rule)
    n, R, M = spec["n_val"], spec["shadow_R"], LS.common_rows(spec, recs[0])
    assert M == max(spec["prefix_rows"], R * n) < recs[0]["T_rows"]  # prefix-scored: the m_n rows
    for a, c in C.items():
        t = lg.arrays(a)["t_ll"][:M].astype(np.float64)
        assert c.T == pytest.approx(t.mean(), abs=1e-15)
        for s in range(R):
            assert c.T_loo[s] == pytest.approx(np.delete(t, np.arange(s * n, (s + 1) * n)).mean(), abs=1e-14)
        full = LS.full_T(recs)[a][0]
        assert c.T_mixed == (full if full is not None else recs[a]["T_ll"])
        if recs[a]["T_rows"] != recs[0]["T_rows"] and recs[a]["accepted"]:  # accepted on the prefix: parent − dT_full
            assert full == LS.full_T(recs)[recs[a]["parent_attempt"]][0] - recs[a]["dT_full"]


def _seedswap_runs(spec: dict, model, B: int, M: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(B):
        recs, arrays, info = simulate(model, spec, rng, M=M)
        yield recs, arrays, info


def test_exchangeable_candidates_give_a_zero_on_common_rows_and_an_offset_on_mixed_rows():
    """C2-like candidates under prefix scoring, the first m_n private rows harder for every model (an instance-level
    offset): A ≈ 0 with the common T row set; T as logged (full for c_0 and accepted, prefix for the rest) shifts it."""
    spec = make_spec(C2)
    model = replace(SEEDSWAP, prefix_offset=0.2)
    A, mixed = [], []
    for recs, arrays, info in _seedswap_runs(spec, model, B=120, M=4000, seed=21):
        e = LR.replay_loop(recs, spec, info, arrays.__getitem__)["reads"]["valid"][-1]
        A.append(e["A_K_SU"])
        mixed.append(e["A_K_mixed_SU"])
    A, mixed = np.array(A), np.array(mixed)
    se = A.std(ddof=1) / math.sqrt(A.size)
    assert abs(A.mean()) < 3.5 * se, (A.mean(), se)
    d = mixed - A
    dse = d.std(ddof=1) / math.sqrt(d.size)
    # prefix rows are 0.2 harder, so a prefix-only shadow incumbent's T is 0.1 higher than its full-set T
    assert d.mean() < -8 * dse and d.mean() < -0.5, (d.mean(), dse)
    assert abs(mixed.mean()) > 4 * mixed.std(ddof=1) / math.sqrt(mixed.size)


def test_without_leave_set_out_the_shadow_rows_bias_s():
    """With the shadow rows half the common rows and no label noise (a shadow row's sampled loss is its exact loss), T
    without leave-set-out shares the selected rows and books part of S as A; T_{−s} does not."""
    spec = make_spec(C2, shadow_R=2, prefix_rows=200, K=12)
    model = replace(SEEDSWAP, label_share=0.0)
    A, A_plain = [], []
    for recs, arrays, info in _seedswap_runs(spec, model, B=150, M=400, seed=22):
        rule = LR.rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
        C = LR.candidates(recs, spec, arrays.__getitem__, rule)
        e = LR.replay_loop(recs, spec, info, arrays.__getitem__)["reads"]["valid"][-1]
        cs = [C[r["a"]] for r in recs if r["a"] > 0 and r["status"] == "valid"]
        plain = []
        for s in range(2):
            w, _ = LR._replay(cs, C[0], rule, "sh", s)
            plain.append((C[0].sh[s] - C[0].T) - (w.sh[s] - w.T))
        su = info["sigma0_ll"] / math.sqrt(spec["n_val"])
        A.append(e["A_K_SU"])
        A_plain.append((e["O_K_common"] - np.mean(plain)) / su)
    A, A_plain = np.array(A), np.array(A_plain)
    assert abs(A.mean()) < 3.5 * A.std(ddof=1) / math.sqrt(A.size)
    assert A_plain.mean() > 5 * A_plain.std(ddof=1) / math.sqrt(A_plain.size)


# against run_cell ----------------------------------------------------------------------------------------------------
SIM_ARGS = dict(checkpoints=[10, 30], R=8, rho=0.1, tau=0.35, sigma0=0.6, mu_T=0.002, s_T=0.008, seed_sd_a=0.3,
                seed_T_sd=0.002, edit_seed_sd=0.0)
PAIRS = {"O_K_common": "O", "S_K": "S_sh", "A_K": "A_sh", "Op_K": "Op_real", "Ap_K": "Ap_sh"}


@pytest.mark.parametrize("scoring", ["full", "prefix"])
@pytest.mark.parametrize("model,prop", [(SEEDSWAP, sim.Proposer("a", "seed swap", "seedswap")),
                                        (EDIT, sim.Proposer("b", "edit chain", "replace")),
                                        (TILT, sim.Proposer("c", "tilt", "replace", tilt=0.2))],
                         ids=["seedswap", "edit-chain", "tilt"])
def test_the_means_agree_with_run_cell(model, prop, scoring):
    """Full-scored (the agent, F1) and prefix-scored (a C5 control: rejected proposals on the m_n prefix rows only,
    which are harder for every model by ``prefix_offset``): the common T rows and the leave-set-out T give
    run_cell's means either way."""
    n, B = 200, 120
    if scoring == "prefix":
        spec, model = make_spec(C5, K=30, max_attempts=45, prefix_rows=200), replace(model, prefix_offset=0.1)
        assert spec["full_scoring"] != "all" and LS.common_rows(spec, {"T_rows": 2000}) == 1600
    else:
        spec = make_spec(None, K=30, max_attempts=45, prefix_rows=200)
    mine = {q: {10: [], 30: []} for q in PAIRS}
    rng = np.random.default_rng(31)
    prefix_scored = 0
    for _ in range(B):
        recs, arrays, info = simulate(model, spec, rng, M=2000)
        prefix_scored += sum(r["T_rows"] not in (None, 2000) for r in recs)
        res = LR.replay_loop(recs, spec, info, arrays.__getitem__, csets=("valid",))
        for e in res["reads"]["valid"]:
            for q in PAIRS:
                mine[q][e["K"]].append(e[f"{q}_SU"])
    cell = sim.run_cell(prop, n, argparse.Namespace(n_loops=3000, **SIM_ARGS), np.random.default_rng(32))
    for K in (10, 30):
        for q, key in PAIRS.items():
            a, b = np.array(mine[q][K]), cell[K][key]
            z = (a.mean() - b.mean()) / math.hypot(a.std(ddof=1) / math.sqrt(a.size), b.std(ddof=1) / math.sqrt(b.size))
            assert abs(z) < 4, (prop.key, K, q, a.mean(), b.mean(), z)
    assert (prefix_scored > 0) == (scoring == "prefix")


# runs: C2's A ≈ 0, the placebo, the agent − C5 contrast, pooling ------------------------------------------------------
def test_the_run_level_checks_join_cells_on_the_experiment_key(tmp_path):
    rng = np.random.default_rng(41)
    agent, ctrl = [], []
    for d in (0, 1):
        s = make_spec(None, draws=[d])
        agent.append((s, *simulate(TILT, s, rng)))
        local = {"label": "c5-local", "kind": "c5", "params": {"mix": "local"}}
        for prop, model in ((C2, SEEDSWAP), (C5, EDIT), (local, replace(EDIT, rho=0.3))):
            s = make_spec(prop, draws=[d])
            ctrl.append((s, *simulate(model, s, rng)))
    other = make_spec({**C5, "label": "c5-other"}, draws=[0], max_attempts=30)  # another setting: never joins
    ctrl.append((other, *simulate(EDIT, other, rng)))
    write_run(tmp_path, "agent", agent)
    write_run(tmp_path, "ctrl", ctrl, sessions_science=[{"science_hash": {"c2": "x", "c5": "y"}}])
    out = tmp_path / "out"
    rc = LR.main(["--run-id", "agent", "--run-id", "ctrl", "--raw-root", str(tmp_path / "raw"),
                  "--committed-root", str(tmp_path / "committed"), "--out", str(out)])
    assert rc == 0
    r = json.loads((out / "replay.json").read_text(encoding="utf-8"))
    assert len(r["loops"]) == 9 and not r["real_path_not_reproduced"]
    per = [c for c in r["agent_vs_c5"]["per_cell"]
           if c["candidates"] == "valid" and c["subset"] == "all" and c["K"] == 12]
    assert sorted((c["draw"], c["c5_mix"]) for c in per) == [(0, "default"), (0, "local"), (1, "default"),
                                                             (1, "local")]
    for c in per:
        a = next(x for x in r["loops"] if x["cell_id"] == c["cell_id"] and x["proposer_kind"] == "scripted")
        k = next(x for x in r["loops"] if x["cell_id"] == c["cell_id"] and x["variant_id"] == c["c5_variant"])
        fa, fk = (next(e for e in x["reads"]["valid"] if e["K"] == 12) for x in (a, k))
        assert c["diff_SU"] == pytest.approx(fa["A_K_SU"] - fk["A_K_SU"])
    other_cell = LS.loop_keys(other)["cell_id"]
    assert other_cell not in {x["cell_id"] for x in r["loops"] if x["proposer_kind"] == "scripted"}
    assert all(c["c5_label"] != "c5-other" for c in r["agent_vs_c5"]["per_cell"])
    pooled = [c for c in r["agent_vs_c5"]["pooled"] if c["n_val"] == "all" and c["K"] == 12
              and c["candidates"] == "valid" and c["subset"] == "all"]
    assert {(c["c5_mix"], c["cells"]) for c in pooled} == {("default", 2), ("local", 2)}
    c2 = [c for c in r["c2_check"] if c["candidates"] == "valid" and c["subset"] == "all"]
    assert len(c2) == 1 and c2[0]["loops"] == 2 and c2[0]["A_K"]["n"] == 2
    pl = [p for p in r["placebo"] if p["candidates"] == "valid" and p["subset"] == "all"]
    assert sorted(p["proposer_label"] for p in pl) == ["c2", "c5", "c5-local", "c5-other", "fake"]  # by setting
    assert {p["loops"] for p in pl if p["proposer_label"] != "c5-other"} == {2}
    md = (out / "replay.md").read_text(encoding="utf-8")
    assert "C2 seed swap" in md and "A_K(agent) − A_K(C5)" in md and "do not edit by hand" in md
    assert len((out / "replay_loops.jsonl").read_text(encoding="utf-8").splitlines()) == 9


def test_pooling_namespaces_is_refused_without_exploratory(tmp_path, capsys):
    rng = np.random.default_rng(51)
    loops = []
    for ns in ("pilot", "main"):
        s = make_spec(None, namespace=ns)
        loops.append((s, *simulate(SEEDSWAP, s, rng)))
    write_run(tmp_path, "mixed", loops)
    args = ["--run-id", "mixed", "--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed"),
            "--out", str(tmp_path / "out")]
    assert LR.main(args) == 2 and "refused" in capsys.readouterr().err
    assert LR.main(args + ["--exploratory"]) == 0
    r = json.loads((tmp_path / "out" / "replay.json").read_text(encoding="utf-8"))
    assert r["exploratory"] and r["namespaces"] == ["main", "pilot"]
    assert "EXPLORATORY" in (tmp_path / "out" / "replay.md").read_text(encoding="utf-8")


# review fixes: subsets, duplicates, hashes, pairing and the paired calibration, labels, scrubbing ---------------------
def test_without_truncated_loops_drops_every_read_of_the_loop(scenario_runs):
    lg = scenario_runs["truncated-carry"]
    res = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    lp = {"truncated": True, "reads": res["reads"]}
    full = LR._reads(lp, "valid", "all")
    assert full and LR._reads(lp, "valid", "no_truncated_loops") == {}
    assert set(LR._reads(lp, "valid", "no_truncated_reads")) == {K for K, e in full.items() if not e["truncated"]}
    lp["truncated"] = False
    assert LR._reads(lp, "valid", "no_truncated_loops") == full


def test_the_joint_replay_pairs_the_calibration_and_says_when_cells_never_join(tmp_path):
    """§10.8 runs the summary per run but the replay on both: the replay carries the paired calibration table. A cell
    that never joins (here the agent's template version differs from the controls') is listed with the differing
    key fields, never left as a silent empty table; a run named twice counts once; duplicate keys across runs and
    science hashes mixed across runs are flagged."""
    rng = np.random.default_rng(61)
    a0 = make_spec(None, draws=[0])
    a1 = with_spec(make_spec(None, draws=[1]), template_version="tv-other")  # pinned under another template
    c0, c1 = make_spec(C5, draws=[0]), make_spec(C5, draws=[1])
    write_run(tmp_path, "pilot", [(a0, *simulate(TILT, a0, rng)), (a1, *simulate(TILT, a1, rng))])
    write_run(tmp_path, "ctrl", [(c0, *simulate(EDIT, c0, rng)), (c1, *simulate(EDIT, c1, rng))],
              sessions_science=[{"science_hash": {"c5": "sci-test"}}])
    common = ["--raw-root", str(tmp_path / "raw"), "--committed-root", str(tmp_path / "committed")]
    out = tmp_path / "out"
    assert LR.main(["--run-id", "pilot", "--run-id", "ctrl", "--run-id", "pilot", *common, "--out", str(out)]) == 0
    r = json.loads((out / "replay.json").read_text(encoding="utf-8"))
    assert r["run_ids"] == ["pilot", "ctrl"] and len(r["loops"]) == 4 and r["duplicate_experiment_keys"] == []
    p = r["pairing"]
    assert (p["agent_loops"], p["c5_loops"], p["paired_cells"]) == (2, 2, 1)
    (u,) = p["agent_cells_without_c5"]
    assert u["draw"] == 1 and u["fields_differing_from_them"] == ["template_version"]
    assert [x["loop_id"] for x in p["c5_loops_without_agent"]] == [config.LoopSpec.from_json(c1).loop_id]
    paired = [c for c in r["calibration_paired"] if c["subset"] == "all"]
    assert [(c["cells"], c["c5_label"]) for c in paired] == [(1, "c5")]
    assert paired[0]["agent"]["edits"] == sum(1 for x in records.read_jsonl(
        tmp_path / "raw" / "pilot" / "loops" / config.LoopSpec.from_json(a0).loop_id / "proposals.jsonl")
        if x["a"] > 0 and x["status"] == "valid")
    md = (out / "replay.md").read_text(encoding="utf-8")
    assert "**No C5 loop in the cell of fake on test-binary d1 n = 200**" in md and "template_version" in md
    assert "## C5 calibration targets on the shared cells" in md
    # the summaries of one run each have no paired rows and say so (the replay's table is the G1 input)
    for rid in ("pilot", "ctrl"):
        s = LS.summarise([rid], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed",
                         ref_root=tmp_path / "none")
        assert s["calibration"]["paired"] == [] and "the paired rows need both" in LS.render(LS.clean(s), "t")
    # the same cell in two runs (a control re-run under a new run id) is flagged; hashes mixed across runs too
    c0b = with_spec(c0, science_hash="sci-new")
    write_run(tmp_path, "ctrl2", [(c0b, *simulate(EDIT, c0b, rng))], sessions_science=[{"science_hash": {"c5": "n"}}])
    r2 = LR.replay_runs(["ctrl", "ctrl2"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    assert r2["duplicate_experiment_keys"] == [LS.loop_keys(c0)["experiment_key_id"]]
    assert r2["joint_hashes"]["mixed_science_hash"] == ["c5"]
    md2 = LR.render(LS.committed(r2), "t")
    assert "appear in more than one replayed loop" in md2 and "Mixed science hashes across the selected runs" in md2


def test_replay_labels_and_scrubs_its_outputs(tmp_path):
    rng = np.random.default_rng(71)
    s = make_spec(None)
    write_run(tmp_path, "one", [(s, *simulate(SEEDSWAP, s, rng))])
    out = tmp_path / "out"
    assert LR.main(["--run-id", "one", "--raw-root", str(tmp_path / "raw"), "--committed-root",
                    str(tmp_path / "committed"), "--out", str(out), "--exploratory"]) == 0
    md = (out / "replay.md").read_text(encoding="utf-8")
    assert "labelled exploratory (--exploratory); one namespace" in md and "are pooled" not in md
    home = str(Path.home())
    assert home in str(tmp_path)
    for f in ("replay.json", "replay.md", "replay_loops.jsonl"):
        text = (out / f).read_text(encoding="utf-8")
        for h in (home, home.replace("\\", "/"), json.dumps(home)[1:-1]):
            assert h not in text, (f, h)
