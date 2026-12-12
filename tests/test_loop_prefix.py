"""Prefix-scored loops (design §5.4, §3.4, §6): stage A first; a near-δ proposal rescored on the full set at once,
its label unresolved if that rescore fails and it is not accepted; every would-be-accepted proposal completed to the
full set before acceptance, a failed completion being a failed proposal (``failed_at = "completion"``); the
incumbent's arrays always on the full set. On the fake sandbox (scripted replies) and on the host evaluator (a test
control with a registered factory). Also index 0, the shared starter, keeping the per-draw seed under any loop's
fit_seed_policy (§5.3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from harness import config, evaluator, records, rules, seeds
from harness.evaluator import HostEvaluator
from harness.proposer import CONTROL_VIEWS, FIXTURES, ScriptedProposer, incumbent_view, proposer_view
from loop_fakes import ControlScript, LoopKit, logistic_factory

PREFIX = {"full_scoring": {"default": "near_delta"}, "shadow_R": 10}  # m_n = max(2,000, 10 × 200) = 2,000 of 6,000
LOGISTIC = (FIXTURES / "valid_logistic_c.md").read_text(encoding="utf-8")  # C = 0.3: better than the starter on V
SPLINE = (FIXTURES / "valid_spline.md").read_text(encoding="utf-8")  # worse than the starter on V


def _fixtures(tmp, replies: dict[str, str]):
    d = tmp / "fixtures"
    d.mkdir()
    for name, text in replies.items():
        (d / name).write_text(text, encoding="utf-8")
    (d / "s.json").write_text(json.dumps({"replies": [{"file": n} for n in replies]}), encoding="utf-8")
    return ScriptedProposer({"script": "s"}, fixtures=d)


def _b_timeout(text: str) -> str:
    """The same model, with a stage-B predict container that runs out of time."""
    head, _, rest = text.partition('# fake-sandbox: {')
    return head + '# fake-sandbox: {"predict": {"B": "timeout"}, ' + rest


def test_completion_before_acceptance(tmp_path, loop_data):
    kit = LoopKit(tmp_path, loop_data, {"K": 2, **PREFIX})
    m = loop_data.layout.m_n(2000, 10, 200)
    proposer = _fixtures(tmp_path, {"a1.md": _b_timeout(LOGISTIC), "a2.md": LOGISTIC, "a3.md": SPLINE})
    info = kit.loop(proposer).run()
    r = kit.records()
    assert info["exit_reason"] == "done" and kit.spec.full_scoring == "near_delta"
    a1, a2, a3 = r[1], r[2], r[3]
    # a1 would be accepted, but its completion to the full set times out: a failed proposal, scores kept
    assert a1["would_accept"] and (a1["status"], a1["failure_stage"], a1["failure_kind"], a1["failed_at"]) == \
        ("failed", "predict", "predict_timeout", "completion") and not a1["accepted"]
    assert a1["T_rows"] == m and a1["V_ll"] is not None and "predict_proba ran out of time" in a1["shown_text"]["line"]
    # a2: the same model completes; accepted with its prefix label (near_delta mode) and the full-set dT logged
    assert a2["accepted"] and a2["T_rows"] == m and a2["label_rows"] == m and a2["dT_full"] is not None
    assert a2["V_ll"] == a1["V_ll"] and a2["dT_ll"] == a1["dT_ll"]  # same predictions on the same rows
    inc = records.read_arrays(kit.loop_dir() / "incumbent-a0002.npz")
    assert inc["t_ll"].size == loop_data.layout.priv  # the incumbent's rows cover the full set
    assert np.load(kit.loop_dir() / a2["pred_path"]).shape == (loop_data.layout.n_rows, 2)
    # a3 is rejected: scored on the prefix only, never completed
    assert a3["status"] == "valid" and not a3["accepted"] and a3["T_rows"] == m and a3["dT_full"] is None
    assert a3["pred_path"] is None
    assert records.read_arrays(kit.loop_dir() / a3["arrays_path"])["t_ll"].size == m


def test_near_delta_rescore_and_unresolved_labels(tmp_path, loop_data, monkeypatch):
    monkeypatch.setattr(rules, "near_delta", lambda *a, **k: True)  # every proposal is near δ
    kit = LoopKit(tmp_path, loop_data, {"K": 2, **PREFIX})
    proposer = _fixtures(tmp_path, {"a1.md": _b_timeout(SPLINE), "a2.md": LOGISTIC})
    kit.loop(proposer).run()
    a1, a2 = kit.records()[1:3]
    priv = loop_data.layout.priv
    # a1 is rejected and its rescore fails: still valid, with the prefix label left unresolved
    assert (a1["status"], a1["accepted"], a1["label_status"], a1["T_rows"]) == ("valid", False, "unresolved", 2000)
    assert "near-delta rescore" in a1["failure_detail"]
    # a2 is rescored at once: label and T on every private row, and it is accepted
    assert a2["accepted"] and a2["near_delta"] and (a2["T_rows"], a2["label_rows"]) == (priv, priv)
    assert a2["label_status"] == "resolved" and a2["dT_full"] == a2["dT_ll"] and a2["T_ll_prefix"] is not None


@pytest.fixture
def host():
    if "test-logistic" not in evaluator.FACTORIES:
        evaluator.register_factory("test-logistic", logistic_factory)
    ev = HostEvaluator()
    yield ev
    ev.close()


def test_a_host_control_loop_is_prefix_scored_and_matches_the_sandbox_model(tmp_path, loop_data, host):
    over = {"K": 2, **PREFIX, "proposer": {"label": "c3r", "kind": "c3-random"}}
    kit = LoopKit(tmp_path, loop_data, over)
    kit.env.evaluator = host  # the starter cache came from the (fake) sandbox
    assert kit.spec.proposer.eval_mode == "host" and kit.spec.full_scoring == "near_delta"
    proposer = ControlScript([{"factory": "test-logistic", "params": {"C": 0.3}},
                              {"factory": "test-logistic", "params": {"C": 3.0}}])
    info = kit.loop(proposer).run()
    r = kit.records()
    assert info["exit_reason"] == "done" and proposer.calls == [1, 2]
    a1 = r[1]
    assert a1["eval_mode"] == "host" and a1["proposer_kind"] == "c3-random" and a1["executed_sha256"] is None
    assert a1["accepted"] and a1["dT_full"] is not None and a1["host_predict_us_per_row"] > 0
    assert a1["purity_checked"] is None and r[0]["eval_mode"] == "sandbox"  # index 0: the starter cache's mode
    assert r[0]["seed_policy"] == "per_draw" and r[0]["fit_seed"] == kit.starter.fit_seed
    # F4: host controls read rows by index from full/ and never mount a stage: no stage file is written for them
    assert sorted(p.name for p in kit.stream.path.iterdir() if p.is_dir()) == ["full", "leases", "tmp"]
    # F13: the accepted host incumbent keeps its artifact (pickled by the worker; rejected ones are removed)
    inc = [x for x in r if x["accepted"]][-1]
    assert inc["a"] > 0 and inc["artifact_sha256"] and (Path(inc["artifact_path"]) / "model" / "model.pkl").is_file()
    # B2: the attempt's artifact folder has the opaque name, next to identity.json (the readable identity, never mounted)
    assert Path(inc["artifact_path"]).name == config.opaque_id(kit.run_id, kit.spec.loop_id, f"a{inc['a']:04d}")
    assert sorted(p.name for p in Path(inc["artifact_path"]).parent.iterdir()) == \
        sorted([Path(inc["artifact_path"]).name, "identity.json"])
    # SI-03: the proposer sees whitelisted views only; C3 is told the shown feedback value, never T, labels or V';
    # its requests name the incumbent by attempt index only
    allowed = set(CONTROL_VIEWS["c3-random"])
    assert proposer.seen and all(set(v) in (allowed, {"a"}) for v in proposer.seen)
    v1 = next(v for v in proposer.seen if v["a"] == 1)
    assert proposer.seen[0]["a"] == 0 and v1["feedback_value"] == float(rules.fmt(a1["V_ll"]))
    # the same model as the scripted C = 0.3 reply on the fake sandbox gives the same validation loss
    side = LoopKit(tmp_path / "side", loop_data, {"K": 1, **PREFIX})
    side.loop(_fixtures(tmp_path / "side", {"a1.md": LOGISTIC})).run()
    assert side.records()[1]["V_ll"] == pytest.approx(a1["V_ll"], abs=1e-12)
    inc = [x for x in r if x["accepted"]][-1]
    assert records.read_arrays(kit.loop_dir() / f"incumbent-a{inc['a']:04d}.npz")["t_ll"].size == \
        loop_data.layout.priv
    assert (kit.loop_dir() / "attempts" / "a0001" / "train.py").read_text(encoding="utf-8").startswith("# rendered")


@pytest.mark.parametrize("policy", ["per_t", "per_loop_t"])
def test_the_shared_starter_keeps_the_per_draw_seed_whatever_the_loop_policy(tmp_path, loop_data, policy):
    """B3 (§5.3), F10: the starter cache is fitted with the per-draw fit seed whatever a loop's fit_seed_policy;
    index 0 states that policy and that seed, and the loop's own attempts use their policy's seed."""
    kit = LoopKit(tmp_path, loop_data, {"K": 1, "fit_seed_policy": policy})
    s, key = kit.spec, loop_data.key
    per_draw = seeds.fit_seed(key, s.namespace, s.instance_id, s.draw, "per_draw")
    assert kit.starter.fit_seed == per_draw and kit.starter.meta["seed_policy"] == "per_draw"
    kit.loop().run()
    r = kit.records()
    assert (r[0]["seed_policy"], r[0]["fit_seed"]) == ("per_draw", per_draw)
    own = seeds.fit_seed(key, s.namespace, s.instance_id, s.draw, policy, t=1, loop_id=s.loop_id)
    assert (r[1]["seed_policy"], r[1]["fit_seed"]) == (policy, own) and own != per_draw


def test_proposer_views_carry_no_oracle_value():
    """SI-03: every kind's view is a whitelist; only kinds shown feedback get it; C2 and C5 get no score, no status
    and no accept flag (``incumbent_after``), and a control's request names the incumbent by its index only."""
    rec = records.new_record(a=3, t=2, k=2, status="valid", accepted=True, V_ll=0.41, V2_ll=0.42, T_ll=0.4, dT_ll=0.1,
                             label=True, delta=0.01, shadow_ll=[0.4] * 3, cv_ll=0.43, feedback_value=0.41,
                             feedback_text="accepted, validation log-loss 0.4100", incumbent_after=3,
                             would_accept=True, eta=0.1)
    oracle = {"V_ll", "V2_ll", "T_ll", "dT_ll", "label", "delta", "shadow_ll", "cv_ll", "accepted", "would_accept",
              "eta"}
    for kind in ("llm", "scripted", "c2", "c3-random", "c3-tpe", "c5"):
        view = proposer_view(rec, kind)
        assert not oracle & set(view) and view["a"] == 3, kind
        assert ("feedback_value" in view) == (kind not in ("c2", "c5")), kind
        assert ("feedback_text" in view) == (kind in ("llm", "scripted")), kind
        assert ("incumbent_after" in view) == (kind in ("llm", "scripted")), kind  # the accept flag in disguise
        assert incumbent_view(rec, kind) == ({"a": 3} if kind in config.CONTROL_KINDS else view), kind
    assert set(proposer_view(rec, "c2")) == {"a"}
    assert set(proposer_view(rec, "c5")) == {"a", "parent_attempt", "proposal_sha256"}  # §6.3
    assert set(proposer_view(rec, "c3-tpe")) == {"a", "status", "proposal_sha256", "feedback_value"}  # §6.2
