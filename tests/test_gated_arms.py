"""M3's online gated arms (PREREG §7.5; the researcher's answers of 2026-11-08 (night), Q1 and Q2; harness/gated.py).

A gated arm is F1 with one of G2's top 2 gates (fresh-seed replay, training CV) on top of greedy: F1's whole chain runs
unchanged, then the gate decides at its frozen rule. Covered here, on the fake sandbox and the public test key only:

- the arms, their rule and the config's validation (sandbox proposers only; full_scoring's fallback to F1's entry);
- the prompt is F1's word for word (the same settings, system message and template version);
- the gated rule accepts and rejects exactly as the frozen offline functions do on the same inputs: every online
  verdict recomputed from units evaluated independently through ``gates.common.evaluate`` and the frozen decision
  functions, and the offline runner (``gates.replay.run`` and ``decide`` on an F1 loop of the same replies) giving the
  same unit ids and decision on every edit both judged;
- a gate-rejected improving proposal is shown F1's "rejected" text with its validation score, never the headroom
  rule's blocked text and never the gate's score;
- gate failures (a seed replay or a CV that fails) are gate rejections, never proposal failures;
- an F1 loop's records keep exactly ``records.FIELDS`` and a gated loop's chain is F1's: with every proposal passing
  the gate, its records and prompts are the F1 loop's;
- K and the budget guard count a gate-rejected proposal as one valid attempt, and the gate's units make no attempt;
- the unit cache across a crash and an infrastructure condition (no finished unit is evaluated twice);
- ``rules.replay_accepts`` with the logged verdicts, ``records.check_record``'s gate rules, the summary's counts, the
  runner's science keys, and the replay skipping gated loops.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pytest

from analysis import gated_summary as GS
from analysis import loop_summary as LS
from gate_fakes import (FIXTURE_SCOPE, SAMPLE_SEED, CountingEvaluator, fixtures, logistic, source_run,
                        spec_over)
from gates import common, replay
from harness import budget, config, extract, gated, prompt, records, rules, runner
from harness.evaluator import EvalResult, FakeSandboxEvaluator
from harness.proposer import FIXTURES, ScriptedProposer
from loop_fakes import DS_PROPOSER, Crash, LoopKit, config_dict, crash_at, roots, science

FRESH, CV = "F1-fresh-seed", "F1-train-cv"
SPLINE = (FIXTURES / "valid_spline.md").read_text(encoding="utf-8")  # worse than the starter on V
REJECTED = "rejected, validation log-loss {v}"
BLOCKED_80 = "valid, not accepted: predict_proba used more than 80% of its time budget"
GATE_ONLY = {"loop_id", "arm", "rule", *records.GATE_FIELDS}


def _directive(text: str, extra: dict) -> str:
    """The same reply with keys added to its fake-sandbox directive (data the fake reads)."""
    head, sep, rest = text.partition("# fake-sandbox: {")
    assert sep
    return head + sep + json.dumps(extra)[1:-1] + ", " + rest


def _proposer(folder, replies: list[str]) -> ScriptedProposer:
    folder.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(replies, start=1):
        (folder / f"a{i}.md").write_text(text, encoding="utf-8", newline="\n")
    (folder / "s.json").write_text(json.dumps({"replies": [{"file": f"a{i}.md"} for i in range(1, len(replies) + 1)]}),
                                   encoding="utf-8")
    return ScriptedProposer({"script": "s"}, fixtures=folder)


def _request(kit, a: int, spec=None) -> dict:
    return records.read_json(kit.loop_dir(spec) / "attempts" / f"a{a:04d}" / "request.json")


def _executed(kit, spec, rec: dict) -> str:
    code = (kit.loop_dir(spec) / rec["code_path"]).read_text(encoding="utf-8")
    return code if rec["proposer_kind"] == "starter" else extract.executed_text(code, spec.epilogue)


# the arms, the rule and the config ---------------------------------------------------------------------------------
def test_the_gated_arms_their_rule_and_its_texts():
    assert rules.GATED_ARMS == {FRESH: "fresh-seed", CV: "train-cv"} and set(rules.GATED_ARMS.values()) == \
        set(replay.GATES)
    assert rules.ARMS == ("F1", "F3", "F0") and rules.ALL_ARMS == rules.ARMS + (FRESH, CV)
    assert [rules.base_arm(a) for a in rules.ALL_ARMS] == ["F1", "F3", "F0", "F1", "F1"]
    f1 = rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    S = lambda v: rules.ScoreSummary(V_ll=v)  # noqa: E731
    for arm in (FRESH, CV):
        g = rules.rule_for(arm, accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
        assert isinstance(g, rules.GatedGreedy) and g.name == f"greedy+{rules.GATED_ARMS[arm]}" and g.arm == arm
        for c, p in ((0.4, 0.5), (0.5, 0.4), (0.5, 0.5), (0.68999949, 0.7)):  # greedy's stage is F1's exactly
            assert g.accept(S(c), S(p)) is f1.accept(S(c), S(p))
            assert g.feedback(S(c), S(p)) == f1.feedback(S(c), S(p))
        assert g.incumbent_text(S(0.4412)) == f1.incumbent_text(S(0.4412))
        fb = g.feedback(S(0.4), S(0.5))
        assert fb.accepted and g.gate_feedback(S(0.4), fb, True) == fb
        # Q2: a proposal the gate stops reads exactly as F1's rejection of the same score (trailing zeros kept)
        stopped = g.gate_feedback(S(0.68999949), g.feedback(S(0.68999949), S(0.7)), False)
        assert stopped == f1.feedback(S(0.68999949), S(0.6)) and stopped.text == REJECTED.format(v="0.6900")
        assert not stopped.accepted and "gate" not in stopped.text
    with pytest.raises(ValueError, match="F1-fresh-seed"):
        rules.rule_for("F2", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    with pytest.raises(ValueError):
        rules.GatedGreedy("F1")


def test_the_config_takes_the_gated_arms_for_sandbox_proposers_only():
    cfg = config.parse_config(config_dict(arms=["F1", FRESH, CV]))
    f1, fs, cv = cfg.loops
    assert (fs.arm, cv.arm) == (FRESH, CV) and fs.loop_id == f1.loop_id.replace("-F1-", f"-{FRESH}-")
    assert f1.max_attempts == fs.max_attempts == cv.max_attempts and f1.K == fs.K
    assert fs.full_scoring == cv.full_scoring == f1.full_scoring == "all"  # F1's entry (the default {"F1": "all"})
    assert fs.not_implemented() == [] and config.LoopSpec.from_json(fs.to_json()) == fs
    assert {k for k in f1.to_json() if f1.to_json()[k] != fs.to_json()[k]} == {"arm"}  # the arm is the one difference
    prefix = {"F1": "accepted_or_near_delta", "default": "near_delta"}
    assert {s.arm: s.full_scoring for s in config.parse_config(config_dict(arms=["F1", FRESH, CV],
                                                                           full_scoring=prefix)).loops} == \
        {"F1": "accepted_or_near_delta", FRESH: "accepted_or_near_delta", CV: "accepted_or_near_delta"}
    own = {**prefix, FRESH: "all"}  # an entry of its own wins
    assert [s.full_scoring for s in config.parse_config(config_dict(arms=[FRESH], full_scoring=own)).loops] == ["all"]
    assert config.parse_config(config_dict(arms=[FRESH], full_scoring={"default": "near_delta"})).loops[0] \
        .full_scoring == "near_delta"
    for p in ({"label": "c5", "kind": "c5", "params": {"mix": "default"}}, {"label": "c2", "kind": "c2"}):
        with pytest.raises(config.ConfigError, match="gated arms"):
            config.parse_config(config_dict(arms=[CV], proposer=p))
    host = replace(fs, proposer=replace(fs.proposer, eval_mode="host"))
    assert any("refits in the sandbox" in x for x in host.not_implemented())
    with pytest.raises(config.ConfigError, match="arms must be in"):
        config.parse_config(config_dict(arms=["F1-judge"]))
    # the budget's planning guard reserves for a gated loop what it reserves for its greedy partner: the same attempts
    # (the gate's units are sandbox containers, never a call), before any attempt and after the same attempts done
    paid = config.parse_config(config_dict(arms=["F1", FRESH], proposer=DS_PROPOSER, max_usd=5.0)).loops
    spend = budget.Spend(costs_csv=0.0, costs_csv_milestone=0.0, unbatched=0.0, unbatched_milestone=0.0)
    for done in ({}, {s.loop_id: 5 for s in paid}):
        pl = budget.plan(paid, done, spend, 5.0, "M3")
        assert pl.per_loop[paid[0].loop_id] == pl.per_loop[paid[1].loop_id] > 0


def test_the_prompt_is_f1s_word_for_word(loop_data, tmp_path):
    kit = LoopKit(tmp_path, loop_data, {"arms": ["F1", FRESH, CV]})
    f1, fs, cv = kit.specs
    assert prompt.settings_from_spec(fs) == prompt.settings_from_spec(cv) == prompt.settings_from_spec(f1)
    assert prompt.settings_from_spec(fs).arm == "F1"
    assert f1.template_version == fs.template_version == cv.template_version == prompt.TEMPLATE_VERSION
    systems = {kit.loop(spec=s).system for s in (f1, fs, cv)}
    assert len(systems) == 1 and "gate" not in systems.pop().lower()


def test_the_science_hash_of_a_gated_arm_holds_the_gate_code(loop_data):
    for kind in ("llm", "scripted"):
        plain, gated = config.science_files(kind), config.science_files(kind, gated=True)
        assert gated == plain + config.GATED_SCIENCE_FILES
        assert config.science_hash(kind, gated=True) != config.science_hash(kind)
        assert config.science_hash(kind, namespace="real", gated=True) == config.files_hash(
            config.science_files(kind, namespace="real") + config.GATED_SCIENCE_FILES)
    assert set(config.GATED_SCIENCE_FILES) >= {"harness/gated.py", "gates/common.py", "gates/replay.py"}
    assert config.draw_cache_hash() == config.files_hash(config.SCIENCE_FILES)  # per-draw caches stay shared
    cfg = config.parse_config(config_dict(arms=["F1", FRESH, CV]))
    pinned, _ = runner.pin_specs(list(cfg.loops), loop_data)
    assert [s.science_hash for s in pinned] == [config.science_hash("scripted")] + \
        [config.science_hash("scripted", gated=True)] * 2
    assert [config.science_key(s.proposer.kind, s.arm) for s in pinned] == ["scripted", "scripted+gated",
                                                                            "scripted+gated"]
    assert config.key_science_hash("scripted+gated") == config.science_hash("scripted", gated=True)
    assert config.key_science_hash("c2") == config.science_hash("c2")
    with pytest.raises(config.ConfigError):
        config.key_science_hash("llm+judge")


# loops on the fake sandbox --------------------------------------------------------------------------------------------
CV_EPS = re.compile(r"^# cv-eps: ([0-9.]+)$", re.M)


def _cv_eps(text: str, eps: float) -> str:
    """A reply whose CV container (``_ScriptedCV``) returns out-of-fold probabilities eps away from the labels."""
    head, sep, rest = text.partition("# fake-sandbox: {")
    assert sep
    return head + f"# cv-eps: {eps}\n" + sep + rest


class _ScriptedCV(FakeSandboxEvaluator):
    """The fake sandbox, whose CV container of a train.py marked ``# cv-eps: x`` returns out-of-fold probabilities
    (1 − x) on the true class and x spread over the others: a CV gain the test sets (the fake's logistic variants differ
    too little in training CV for the CV gate's bound on this small instance)."""

    def cv(self, h, folds):
        m = CV_EPS.search(h.job.code)
        if m is None:
            return super().cv(h, folds)
        eps, k, y = float(m.group(1)), h.job.n_classes, np.asarray(h.job.train.y)
        oof = np.full((y.size, k), eps / (k - 1))
        oof[np.arange(y.size), y] = 1.0 - eps
        return EvalResult("cv", "ok", pred=oof, seconds=0.01, timeout_s=float(h.job.cv_seconds), rc=0)


@pytest.fixture(scope="module")
def failing(loop_data, tmp_path_factory):
    """One loop per gate (full scoring, n = 200, K = 4): a1 improves on the starter; a2 improves on a1 but every gate
    unit of its code fails (fresh-seed: the gate's stage-A predict, which the loop's own full-stream predict never
    uses; training CV: the CV container, which an F1-arm loop never runs); a3 improves on a1; a4 is worse. The
    logistic replays do not depend on the seed, so fresh-seed's bound is the loop's own dV; training CV's gains are
    set by ``_ScriptedCV``."""
    tmp = tmp_path_factory.mktemp("gated")
    out = {}
    for arm, fail in ((FRESH, {"predict": {"A": "error"}}), (CV, {"cv": "error"})):
        replies = [logistic(0.3), _directive(logistic(0.25), fail), logistic(0.25), SPLINE]
        if arm == CV:
            replies[0], replies[2] = _cv_eps(replies[0], 0.01), _cv_eps(replies[2], 0.005)
        kit = LoopKit(tmp / arm, loop_data, {"arms": [arm], "K": 4, "max_attempts": 8}, evaluator=_ScriptedCV("test"))
        ev = CountingEvaluator(kit.evaluator)
        kit.env.evaluator = ev
        info = kit.loop(_proposer(tmp / arm / "fx", replies)).run()
        out[arm] = {"kit": kit, "info": info, "recs": kit.records(), "ev": ev}
    return out


@pytest.mark.parametrize("arm", [FRESH, CV])
def test_gate_failures_are_gate_rejections_shown_as_f1s_rejection(failing, arm):
    kit, info, r = failing[arm]["kit"], failing[arm]["info"], failing[arm]["recs"]
    assert (info["exit_reason"], info["attempts"], info["valid"], info["K_reached"]) == ("done", 4, 4, 4)
    assert all(records.check_record(x) for x in r) and all(set(x) == set(records.FIELDS + records.GATE_FIELDS)
                                                          for x in r)
    a0, a1, a2, a3, a4 = r
    assert (a0["gate_accept"], a0["gate_blocked"]) == (None, False) and a0["rule"] == f"greedy+{rules.GATED_ARMS[arm]}"
    assert (a1["would_accept"], a1["gate_accept"], a1["accepted"], a1["incumbent_after"]) == (True, True, True, 1)
    # a2: greedy would accept it; every gate unit of its code failed; valid, counted toward K, not accepted
    assert (a2["status"], a2["would_accept"], a2["accepted"], a2["gate_accept"], a2["gate_blocked"]) == \
        ("valid", True, False, False, True)
    assert (a2["failure_stage"], a2["failure_kind"], a2["accept_blocked"]) == (None, None, None)
    assert (a2["t"], a2["k"], a2["incumbent_after"], a2["artifact_path"]) == (2, 2, 1, None)
    assert not (kit.loop_dir() / "incumbent-a0002.npz").exists()
    fails = [u for u in a2["gate_units"] if u["status"] != "ok"]
    assert {u["side"] for u in fails} == {"child"} and a2["gate_failures"] == {"child": len(fails), "parent": 0}
    if arm == FRESH:  # a failed pair counts as ΔV = 0: three zeros, a bound of 0, which is not above 0
        assert a2["gate_decision"]["dV"] == [0.0, 0.0, 0.0] and a2["gate_decision"]["failed_pairs"] == 3
        assert a2["gate_score"] == 0.0 and len(fails) == 3
    else:  # a failed CV rejects
        assert a2["gate_decision"]["gain"] is None and a2["gate_score"] is None and "CV failed" in \
            a2["gate_decision"]["why"] and len(fails) == 1
    # Q2: F1's "rejected" text with the validation score, in the record and in every later window
    text = REJECTED.format(v=rules.fmt(a2["V_ll"], 4))
    assert a2["feedback_text"] == text and a2["feedback_value"] == float(rules.fmt(a2["V_ll"], 4))
    assert a2["shown_text"] == {"line": f"#2 | {a2['summary']} | {text}", "details": None}
    for a in (3, 4):
        msgs = _request(kit, a)["messages"]
        assert f"#2 | {a2['summary']} | {text}" in msgs[1]["content"] and BLOCKED_80 not in msgs[1]["content"]
        assert not any(re.search(r"\bgate", m["content"], re.I) for m in msgs)  # the gate is never described
    # a3: improves on a1; the parent's units are a1's own (run once, as the child it was)
    assert (a3["gate_accept"], a3["accepted"], a3["incumbent_after"]) == (True, True, 3)
    par = [u for u in a3["gate_units"] if u["side"] == "parent"]
    assert par and all(u["cached"] and u["first_attempt"] == 1 for u in par)
    assert a3["gate_cpu_seconds"] > 0 and a3["gate_fits"] == len([u for u in a3["gate_units"]
                                                                   if u["first_attempt"] == 3]) * \
        (1 if arm == FRESH else int(np.unique(kit.dd.folds).size))
    assert a4["would_accept"] is False and (a4["gate_accept"], a4["gate_blocked"], a4["gate_units"]) == \
        (None, False, None)
    # the gate's CPU is in the attempt's CPU; loop.json counts the gate's verdicts
    assert a1["cpu_seconds"] >= a1["gate_cpu_seconds"] > 0
    g = records.read_json(kit.loop_dir() / "loop.json")["online_gate"]
    assert g == {"gate": rules.GATED_ARMS[arm], "greedy_accepted": 3, "gate_accepted": 2, "gate_blocked": 1,
                 "with_failed_units": 1, "gate_cpu_seconds": pytest.approx(sum(x["gate_cpu_seconds"] or 0 for x in r)),
                 "gate_fits": sum(x["gate_fits"] or 0 for x in r)}
    # each unit ran once: the starter's units at a1, then only new code's
    labels = [x for x in failing[arm]["ev"].begun if "/gate-" in x]
    assert len(labels) == len(set(labels)) == sum(not u["cached"] for x in r for u in (x["gate_units"] or []))


@pytest.mark.parametrize("arm", [FRESH, CV])
def test_the_replay_with_the_logged_verdicts_gives_the_logged_path(failing, arm):
    r = failing[arm]["recs"]
    rule = rules.rule_for(arm, accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    cands = [rules.ScoreSummary(V_ll=x["V_ll"]) if x["status"] == "valid" else None for x in r]
    verdicts = [rules.gate_verdict(x) for x in r]
    assert rules.replay_accepts(cands, rule, gate=verdicts) == [bool(x["accepted"]) for x in r]
    # greedy alone would have accepted a2 (the record the gate stopped)
    f1 = rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    assert rules.replay_accepts(cands, f1) != [bool(x["accepted"]) for x in r]
    with pytest.raises(ValueError, match="logged verdicts"):
        rules.replay_accepts(cands, rule)
    with pytest.raises(ValueError, match="logged verdicts"):
        rules.replay_accepts(cands, f1, gate=verdicts)
    # a path the loop never took needs a verdict nobody computed
    other = list(cands)
    other[1] = rules.ScoreSummary(V_ll=99.0)  # a1 no longer improves: a2 would be judged against #0
    with pytest.raises(rules.GateVerdictMissing):
        rules.replay_accepts(other, rule, gate=verdicts)


def test_the_gated_rule_matches_the_frozen_offline_functions(loop_data, tmp_path):
    """Every online verdict equals the frozen decision function on units evaluated independently (a fresh fake sandbox
    through ``common.evaluate`` with ``common.make_job``, the draw's seed stream and folds); and the offline runner on
    an F1 loop of the same replies gives the same unit ids and the same decision on every edit both judged."""
    src = source_run(tmp_path / "src", loop_data)  # two F1 loops (n = 200, 2,000; K = 8) of the gate fixture's replies
    out = tmp_path / "gates"
    offline = {}
    for gate in replay.GATES:
        settings = replay.SETTINGS[gate](**FIXTURE_SCOPE, loop_sample_seed=SAMPLE_SEED)
        res = replay.run(gate, gate, ["r1"], settings, roots=src.roots, data=loop_data,
                         evaluator=FakeSandboxEvaluator("off"), out_root=out, design_configs=[src.design],
                         git={"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False})
        assert res["exit_reason"] == "completed"
        replay.decide(gate, gate, roots=src.roots, data=loop_data, out_root=out)
        offline[gate] = records.read_jsonl(out / gate / "decisions.jsonl")
    kit = LoopKit(tmp_path / "online", loop_data, {**spec_over(8), "arms": [FRESH, CV]})
    folder = fixtures(tmp_path / "replies")
    for spec in kit.specs:
        assert kit.loop(ScriptedProposer({"script": "gates"}, fixtures=folder), spec=spec).run()["done"]
    src_recs = {s.n_val: {r["a"]: r for r in src.records(s)} for s in src.specs}
    src_spec = {s.n_val: s for s in src.specs}
    matched, checked = {g: 0 for g in replay.GATES}, 0
    check_ev = FakeSandboxEvaluator("check")
    for spec in kit.specs:
        gate = rules.GATED_ARMS[spec.arm]
        settings = replay.SETTINGS[gate]()
        g = kit.loop(spec=spec).online_gate
        recs = {r["a"]: r for r in kit.records(spec)}
        ctx = common.DrawCtx(kit.dd, kit.stream)
        lim = common.unit_limits(spec, "n100")
        for r in recs.values():
            if r["gate_accept"] is None:
                continue
            p = recs[r["parent_attempt"]]
            sides = {"child": (_executed(kit, spec, r), r["fit_seed"]), "parent": (_executed(kit, spec, p),
                                                                                  p["fit_seed"])}
            rows = {}
            for side, (code, fit_seed) in sides.items():
                plan = [(common.gate_seed(loop_data.key, spec, settings.seed_purpose, j), "predict")
                        for j in range(settings.k)] if gate == "fresh-seed" else [(fit_seed, "cv")]
                rows[side] = []
                for seed, op in plan:
                    job = common.make_job(f"check-{side}-{seed}", seed, code, ctx, lim, tmp_path / "art" / "x")
                    eo = common.evaluate(check_ev, job, None, ctx, op=op, stage="validation" if op == "predict"
                                         else "cv", m=common.stage_m("validation", spec, kit.dd.layout)
                                         if op == "predict" else None)
                    rows[side].append(None if eo.rows is None else eo.rows["v_ll" if op == "predict" else "cv_oof_ll"])
            dec = replay.fresh_seed_decision(rows["child"], rows["parent"], spec.n_val, settings) \
                if gate == "fresh-seed" else replay.train_cv_decision(rows["child"][0], rows["parent"][0],
                                                                      replay.draw_folds(loop_data, spec), settings)
            assert json.loads(json.dumps(dec)) == r["gate_decision"], (spec.loop_id, r["a"])
            assert (r["gate_accept"], r["gate_score"], r["accepted"]) == (dec["accept"], dec["score"], dec["accept"])
            checked += 1
            # the offline runner's decision on the same edit (the same child and parent code in the F1 loop of this n)
            for d in offline[gate]:
                if d["n_val"] != spec.n_val:
                    continue
                c, pa = src_recs[spec.n_val][d["a"]], src_recs[spec.n_val][d["parent_a"]]
                if (c["executed_sha256"], pa["executed_sha256"]) != (r["executed_sha256"], p["executed_sha256"]):
                    continue
                keys = ("dV", "dV_mean", "pairs_used", "failed_pairs") if gate == "fresh-seed" else ("gain",)
                assert {k: d[k] for k in (*keys, "score", "accept", "why")} == \
                    {k: r["gate_decision"][k] for k in (*keys, "score", "accept", "why")}, (spec.loop_id, r["a"])
                ids = {side: [u["unit"] for u in r["gate_units"] if u["side"] == side] for side in ("child", "parent")}
                assert ids == d["units"], (spec.loop_id, r["a"])  # the very units the offline gate planned
                op, seed = ("cv", c["fit_seed"]) if gate == "train-cv" else \
                    ("predict", common.gate_seed(loop_data.key, src_spec[spec.n_val], settings.seed_purpose, 0))
                assert g.unit_id(gated.Side("", c["executed_sha256"], c["fit_seed"]), op, seed) == \
                    d["units"]["child"][0]
                matched[gate] += 1
    assert checked >= 4 and all(v >= 2 for v in matched.values()), (checked, matched)
    # the online loops never read offline gate files, and the offline gate never read the gated loops (arm F1 only)
    assert not common.load_edits(kit.roots.raw, ["r1"], edit_set="accepted", kinds=("scripted",))


def test_with_every_proposal_passing_the_gate_the_records_and_prompts_are_f1s(loop_data, tmp_path):
    """F1's chain is unchanged: a gated loop whose gate accepts everything greedy accepts (logistic replies, whose
    replays do not depend on the seed) writes the F1 loop's records (but for its identity, its rule and the gate's own
    fields) and sends the same prompts, byte for byte. The F1 loop's records keep exactly ``records.FIELDS``."""
    replies = [logistic(0.3), logistic(0.25), SPLINE, logistic(0.2), logistic(0.4)]
    kits = {}
    for arm in ("F1", FRESH):
        kit = LoopKit(tmp_path / arm, loop_data, {"arms": [arm], "K": 5, "max_attempts": 8})
        assert kit.loop(_proposer(tmp_path / arm / "fx", replies)).run()["exit_reason"] == "done"
        kits[arm] = kit
    f1, gt = kits["F1"].records(), kits[FRESH].records()
    assert all(set(x) == set(records.FIELDS) for x in f1) and all(records.check_record(x) for x in f1)
    assert "online_gate" not in records.read_json(kits["F1"].loop_dir() / "loop.json")
    assert not (kits["F1"].loop_dir() / gated.UNITS_DIR).exists()
    assert [x["gate_accept"] for x in gt[:5]] == [None, True, True, None, True] and gt[5]["gate_accept"] in (None, True)
    assert all(x["gate_blocked"] is False for x in gt)
    drop = lambda recs: [{k: v for k, v in x.items() if k not in GATE_ONLY} for x in science(recs)]  # noqa: E731
    assert drop(gt) == drop(f1)
    assert {x["rule"] for x in f1} == {"greedy"} and {x["rule"] for x in gt} == {"greedy+fresh-seed"}
    for a in range(1, len(f1)):  # the same prompt, byte for byte (Q2)
        assert _request(kits[FRESH], a)["prompt_sha256"] == _request(kits["F1"], a)["prompt_sha256"]
        assert _request(kits[FRESH], a)["messages"] == _request(kits["F1"], a)["messages"]


@pytest.mark.parametrize("fails", [False, True], ids=["k=t", "k=a"])
def test_k_and_the_budget_count_a_gate_rejection_as_one_valid_attempt(loop_data, tmp_path, fails):
    stopped = _directive(logistic(0.3), {"predict": {"A": "error"}})  # greedy would accept; the gate stops it
    kit = LoopKit(tmp_path, loop_data, {"arms": [FRESH], "K": 3, "max_attempts": 6, "failures_count_toward_K": fails})
    info = kit.loop(_proposer(tmp_path / "fx", [stopped, stopped, stopped])).run()
    r = kit.records()
    assert (info["exit_reason"], info["attempts"], info["valid"], info["K_reached"], info["accepted"]) == \
        ("done", 3, 3, 3, 0)
    assert [(x["t"], x["k"], x["gate_blocked"]) for x in r[1:]] == [(1, 1, True), (2, 2, True), (3, 3, True)]
    # one request per attempt: the gate's units add no attempt and no proposal
    assert sorted(p.parent.name for p in kit.loop_dir().glob("attempts/*/request.json")) == \
        ["a0001", "a0002", "a0003"]
    assert "Budget: 2 of 3 proposals used." in _request(kit, 3)["messages"][1]["content"]
    assert info["online_gate"]["gate_blocked"] == 3 and info["final_incumbent"] == 0


def test_under_prefix_scoring_a_gate_blocked_proposal_is_completed_and_labelled_as_greedys(loop_data, tmp_path):
    """M2's and M3's F1 scoring (accepted_or_near_delta): a proposal greedy would accept is completed to the full set
    before the gate runs, and keeps its full-set label when the gate stops it, as its greedy partner's would."""
    prefix = {"full_scoring": {"F1": "accepted_or_near_delta", "default": "near_delta"}, "shadow_R": 10,
              "accept_predict_headroom": 0.8}
    replies = [_cv_eps(logistic(0.3), 0.01), _directive(logistic(0.25), {"cv": "error"}), SPLINE]
    kit = LoopKit(tmp_path, loop_data, {"arms": [CV], "K": 3, "max_attempts": 6, **prefix},
                  evaluator=_ScriptedCV("test"))
    assert kit.spec.full_scoring == "accepted_or_near_delta"
    assert kit.loop(_proposer(tmp_path / "fx", replies)).run()["done"]
    a1, a2, a3 = kit.records()[1:4]
    assert (a1["gate_accept"], a1["accepted"]) == (True, True)
    assert (a2["would_accept"], a2["gate_blocked"], a2["accepted"]) == (True, True, False)
    for x in (a1, a2):  # completed before the gate, labelled on every private row
        assert x["label_rows"] == loop_data.layout.priv and x["dT_full"] is not None
        assert x["stage_b_headroom_used"] is not None
    assert a3["would_accept"] is False and a3["label_rows"] < loop_data.layout.priv and a3["gate_accept"] is None


def test_the_headroom_rule_runs_first_and_never_counts_the_gates_containers(loop_data, tmp_path):
    """Under the predict headroom rule at 0.8: a1's own predict uses 50% and every gate replay 95% of its limit: the
    rule reads a1's own container only, so a1 is accepted (the gate accepts it); a2's own predict uses 85%: the rule
    blocks it first, so the gate never runs and a2 shows the rule's fixed text, as in F1."""
    replies = [_directive(logistic(0.3), {"predict_fraction": {"A": 0.95, "default": 0.5}}),
               _directive(logistic(0.25), {"predict_fraction": 0.85})]
    kit = LoopKit(tmp_path, loop_data, {"arms": [FRESH], "K": 2, "max_attempts": 4, "accept_predict_headroom": 0.8})
    assert kit.loop(_proposer(tmp_path / "fx", replies)).run()["done"]
    a1, a2 = kit.records()[1:3]
    assert (a1["accepted"], a1["accept_blocked"], a1["gate_accept"]) == (True, None, True)
    assert a1["predict_headroom_used"] == pytest.approx(0.5)
    units = [records.read_json(kit.loop_dir() / gated.UNITS_DIR / f"{u['unit']}.json") for u in a1["gate_units"]
             if u["side"] == "child"]
    assert [u["predict_fraction"] for u in units] == [0.95] * 3  # measured and kept, never counted by the rule
    assert (a2["accept_blocked"], a2["gate_accept"], a2["gate_blocked"], a2["gate_units"]) == \
        ("predict_headroom", None, False, None)
    assert a2["shown_text"]["line"].endswith(BLOCKED_80) and kit.spec.template_version == prompt.HEADROOM_TEMPLATE_VERSION


def test_a_crash_after_the_gate_ran_resumes_without_running_a_finished_unit_again(loop_data, tmp_path):
    replies = [logistic(0.3), logistic(0.25), SPLINE]
    over = {"arms": [CV], "K": 3, "max_attempts": 6}
    ref = LoopKit(tmp_path / "ref", loop_data, over)
    ref.loop(_proposer(tmp_path / "ref" / "fx", replies)).run()
    kit = LoopKit(tmp_path / "crash", loop_data, over)
    ev = CountingEvaluator(kit.evaluator)
    kit.env.evaluator = ev
    with pytest.raises(Crash):  # the gate's units for a2 are kept; its record is not committed
        kit.loop(_proposer(tmp_path / "crash" / "fx", replies), fault=crash_at("after_arrays", 2)).run()
    kit.kill()
    assert kit.loop(ScriptedProposer({"script": "s"}, fixtures=tmp_path / "crash" / "fx")).run()["done"]
    labels = [x for x in ev.begun if "/gate-" in x]
    assert len(labels) == len(set(labels))  # no unit ran twice
    soft = {"gate_units", "gate_cpu_seconds"}  # the cache flags and the units' measured seconds are the differences
    assert [{k: v for k, v in x.items() if k not in soft} for x in science(kit.records())] == \
        [{k: v for k, v in x.items() if k not in soft} for x in science(ref.records())]
    a2, r2 = kit.records()[2], ref.records()[2]
    assert a2["gate_accept"] is not None and all(u["cached"] for u in a2["gate_units"])
    strip = lambda us: [{k: u[k] for k in ("unit", "side", "op", "seed", "status", "first_attempt")}  # noqa: E731
                        for u in us]
    assert strip(a2["gate_units"]) == strip(r2["gate_units"])
    # the units a2 ran before the crash are still a2's: counted once, as in the uninterrupted run
    assert a2["gate_fits"] == r2["gate_fits"] == 5 and a2["gate_cpu_seconds"] > 0


class _GateInfra(FakeSandboxEvaluator):
    """The fake sandbox, whose predicts on the fresh-seed gate's stage (stage A of 2 private rows) after the first
    ``skip`` are, ``n`` times, an infrastructure condition (not one the loop waits out: it runs the evaluation again
    with a fresh launch)."""

    def __init__(self, skip: int, n: int):
        super().__init__("test")
        self.skip, self.left = skip, n

    def predict(self, h, stage, m):
        if stage == "A" and m == common.VALIDATION_PRIVATE_ROWS:
            if self.skip > 0:
                self.skip -= 1
            elif self.left > 0:
                self.left -= 1
                return EvalResult("predict", "infra", "launch_failed", "fake: a gate container did not start")
        return super().predict(h, stage, m)


def test_an_infrastructure_condition_in_a_gate_unit_reruns_the_evaluation(loop_data, tmp_path):
    """The starter's three replays finish, then the child's first meets the condition: the whole evaluation is
    discarded (counted in the record, as any container's) and run again, the starter's replays reused, and the
    verdict is the uninterrupted loop's."""
    replies = [logistic(0.3), SPLINE]
    over = {"arms": [FRESH], "K": 2, "max_attempts": 4}
    ref = LoopKit(tmp_path / "ref", loop_data, over)
    ref.loop(_proposer(tmp_path / "ref" / "fx", replies)).run()
    kit = LoopKit(tmp_path / "infra", loop_data, over, evaluator=_GateInfra(skip=3, n=1))
    assert kit.loop(_proposer(tmp_path / "infra" / "fx", replies)).run()["done"]
    a1, ra1 = kit.records()[1], ref.records()[1]
    assert (a1["evaluations_discarded"], a1["stage_reached"]) == (1, "scored")
    assert a1["gate_decision"] == ra1["gate_decision"] and a1["accepted"] is ra1["accepted"] is True
    assert [u["cached"] for u in a1["gate_units"]] == [True] * 3 + [False] * 3  # the parent's, kept before it
    assert a1["gate_fits"] == ra1["gate_fits"] == 6  # a1 ran all six (three before the condition), counted once
    assert a1["cpu_seconds"] > a1["gate_cpu_seconds"] > 0  # the discarded evaluation's seconds count too (B3)
    infra = [e for e in kit.events if e.get("event") == "infra"]
    assert len(infra) == 1 and infra[0]["stage_reached"] == "scored" and infra[0]["discarded_would_accept"] is True


# records, the summary, the runner and the replay ----------------------------------------------------------------------
def test_check_record_holds_the_gate_fields_to_the_arm_and_the_outcome(failing):
    r = failing[FRESH]["recs"]
    a1, a2 = r[1], r[2]
    with pytest.raises(ValueError, match="record fields"):  # an F1 record never carries gate fields
        records.check_record({**a1, "arm": "F1"})
    with pytest.raises(ValueError, match="record fields"):  # a gated record always does
        records.check_record({k: v for k, v in a1.items() if k not in records.GATE_FIELDS})
    with pytest.raises(KeyError):
        records.new_record(arm="F1", gate_accept=True)
    assert set(records.new_record(arm=FRESH)) == set(records.FIELDS + records.GATE_FIELDS)
    assert set(records.new_record(arm="F1")) == set(records.new_record()) == set(records.FIELDS)
    bad = [{**a2, "accepted": True}, {**a2, "gate_blocked": False}, {**a1, "gate_blocked": True},
           {**a2, "accept_blocked": "predict_headroom"}, {**a1, "gate_accept": None, "gate_blocked": False},
           {**r[4], "gate_accept": False, "gate_blocked": True}, {**r[0], "gate_accept": True}]
    for x in bad:
        with pytest.raises(ValueError):
            records.check_record(x)


def test_the_runner_names_a_gated_runs_science_hash_and_the_gated_summary_counts_it(loop_data, tmp_path):
    """A run of an F1 loop and a gated loop: meta.json and every session name the gated loop's science hash by
    "<kind>+gated" (``config.science_key``) and the F1 loop's by the plain kind. The frozen summary keys loop specs by
    the proposer kind alone, so it flags this mixed run (two hashes for "scripted"), and does not flag a gated-only run.
    ``analysis.gated_summary`` reports the gated loop's counts and outcome classes and skips the F1 loop."""
    rts = roots(tmp_path)
    replies = [logistic(0.3), _directive(logistic(0.25), {"predict": {"A": "error"}}), SPLINE]
    cfg = config.parse_config(config_dict(arms=["F1", FRESH], K=3, max_attempts=6))
    f1, gated = cfg.loops
    folders = {s.loop_id: tmp_path / f"fx-{s.arm}" for s in cfg.loops}
    for s in cfg.loops:
        _proposer(folders[s.loop_id], replies)
    out = runner.Session(cfg, "gated", runner.Options(fake_sandbox=True), rts, loop_data,
                         proposer_factory=lambda s: ScriptedProposer({"script": "s"}, fixtures=folders[s.loop_id])
                         ).run()
    assert out["exit_reason"] == "done"
    meta = records.read_json(rts.committed / "gated" / "meta.json")
    want = {"scripted": config.science_hash("scripted"), "scripted+gated": config.science_hash("scripted", gated=True)}
    assert meta["start"]["code_hashes"]["science"] == want
    sessions = records.read_jsonl(rts.committed / "gated" / "sessions.jsonl")
    assert [x["science_hash"] for x in sessions if x.get("type") == "start"] == [want]
    assert meta["final"]["sessions"][-1]["science_hash"] == want
    assert meta["start"]["loops"][gated.loop_id]["science_hash"] == want["scripted+gated"]
    s = LS.summarise(["gated"], raw_root=rts.raw, committed_root=rts.committed, ref_root=tmp_path / "none")
    assert {r["loop_id"] for r in s["loops"]} == {f1.loop_id, gated.loop_id}
    # the frozen summary keys loop specs by proposer kind, so a run with an F1 and a gated loop of one kind is flagged
    # (two science hashes for "scripted": true, and flagged, never refused); a gated-only run is not
    assert LS.hash_flags(LS.load_run("gated", rts.raw, rts.committed))["mixed_science_hash"] == ["scripted"]
    only = config.parse_config(config_dict(arms=[FRESH], K=1, max_attempts=2))
    _proposer(tmp_path / "fx-only", [SPLINE])
    assert runner.Session(only, "gonly", runner.Options(fake_sandbox=True), rts, loop_data,
                          proposer_factory=lambda s: ScriptedProposer({"script": "s"}, fixtures=tmp_path / "fx-only")
                          ).run()["exit_reason"] == "done"
    assert LS.hash_flags(LS.load_run("gonly", rts.raw, rts.committed))["mixed_science_hash"] == []
    rows = GS.gated_rows(["gated"], rts.raw, rts.committed)
    assert [r["loop_id"] for r in rows] == [gated.loop_id] and rows[0]["done"]
    r = rows[0]
    assert (r["gate"], r["greedy_accepted"], r["gate_accepted"], r["gate_blocked"], r["with_failed_units"]) == \
        ("fresh-seed", 2, 1, 1, 1)
    assert r["classes"] == {"index0": 1, "failed": 0, "greedy_rejected": 1, "headroom_blocked": 0, "gate_blocked": 1,
                            "accepted": 1}
    # nine seed replays ran (the starter's and a1's at a1, a2's at a2; a1's reused at a2), one fit each
    assert r["gate_cpu_seconds"] > 0 and r["gate_fits"] == 9
    assert GS.main(["--run-id", "gated", "--raw-root", str(rts.raw), "--committed-root", str(rts.committed)]) == 0
