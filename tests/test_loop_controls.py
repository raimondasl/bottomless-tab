"""The controls through the loop runner (design §6, §6.1-§6.3, §5.4's time rule for host controls, §9.3, §11).

- C2: the adapter reproduces ``controls.c2.run_c2_loop``'s V, V' and T exactly on public-test-key data (index 0 is
  C2's own base model; every proposal carries its seed); under prefix scoring V, V' and the accept flags still match;
  a crash before or after its index-0 commit resumes to the uninterrupted records.
- C3: deterministic given the sampler seed and the told values; told the shown V (what the LLM would see); failed and
  timed-out trials told ``TrialState.FAIL``; a resumed loop rebuilds the study by re-telling the committed trials.
- C5: the edit sequence never depends on any score (random V fed twice gives the same edits under the same accept
  flags) and is the named stream ``draw_rng(..., "c5-edits", mix)`` row by attempt; edits stay in the grammar and
  follow the approved mixes; null edits are marked; a resumed loop rebuilds its configs. The perturbation scale
  (decisions.md 2026-10-15 (later), item 7): unset or 1.0, the draft's edit chains come out exactly (digests made with
  the code before the scale existed); a smaller scale narrows each perturbation as stated, keeps every edit in range
  and changing, reads the same stream, and rebuilds its chain on resume.
- What each control receives (``proposer.CONTROL_VIEWS``), checked through a real loop: C5 no score, status or accept
  flag; C2 its attempt index only; C3 the shown value and the status.
- The host time limits (§12 A14): a trial over a limit fails as ``train_timeout`` / ``predict_timeout``; a fit past
  its limit is killed with its worker; a factory's module (and the model libraries) is imported before a trial's
  clock and deadline start (the worker's warm-up).
- Every rendered train.py, run as code in-process (tests only), gives the host factory's predictions exactly; every
  factory predicts row by row (chunks of 137 and 20,000, §9.3).
- The C2, C3 and C5 sandbox replays and the end-of-loop sandbox check, on a fake docker CLI whose "containers" run
  the mounted train.py in-process (no real container starts here): a perturbed "sandbox" is caught, also when it
  differs only on private rows a prefix record never stored; a replay on a dirty tree does not pass; a check left
  pending by infrastructure (or a crash between its two writes) is completed by a later call.
- The runner runs every control kind on the fake sandbox (the end-of-loop check recorded as skipped, and run again by
  a later session when it is missing); a session whose checks are pending ends ``checks pending`` and keeps the
  streams; concurrent loops share one host evaluator.
"""

from __future__ import annotations

import inspect
import io
import math
import pickle
import threading
import time
import traceback
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import optuna
import pytest

from bottomless import draws
from bottomless.references import starters
from controls import c2_proposer, c2_replay, c3, c3_replay, c5, c5_replay, replay_common, sandbox_check
from controls.c2 import C2_SOURCE, run_c2_loop
from controls.c2_proposer import SEED_POLICY, C2Proposer, c2_factory, c2_seed
from harness import config, evaluator, records, rules, runner, sandbox
from harness.evaluator import FakeSandboxEvaluator, HostEvaluator, Job, SandboxEvaluator, _predict_chunks
from harness.extract import sha256_text
from harness.proposer import CONTROL_VIEWS, ControlProposal, ProposeRequest, ReplayMismatch, proposer_view
from harness.seeds import draw_rng
from harness.slots import SlotPool
from harness.starter import STARTER, SCMDataSource, TrainRows
from loop_fakes import (KEY, ControlScript, Crash, LoopKit, config_dict, crash_at, roots, science,
                        sleeper_factory)
from test_loop_infra import IMG, FakeDocker

PREFIX = {"full_scoring": {"default": "near_delta"}, "shadow_R": 10}  # m_n = 2,000 of the 6,000 private rows
CLEAN = {"git_commit": "c", "git_dirty_tracked": False, "git_untracked_code": False}


@pytest.fixture(scope="module")
def host():
    ev = HostEvaluator()
    yield ev
    ev.close()


def _kit(tmp_path, loop_data, host, **over) -> LoopKit:
    kit = LoopKit(tmp_path, loop_data, over)
    kit.env.evaluator = host  # the draw's starter cache came from the (fake) sandbox, as in a real run
    return kit


def _small(n: int = 300, p: int = 4, seed: int = 0):
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, p))
    y = (X[:, 0] - 0.5 * X[:, 1] * X[:, 2] + 0.7 * g.normal(size=n) > 0).astype(np.int64)
    return X, y, g.normal(size=(200, p))


def _run_text(code: str, X, y, seed: int, X_test) -> np.ndarray:
    """A rendered train.py run as code, in-process: what a sandbox container does with it (tests only)."""
    mod = types.ModuleType("proposal")
    exec(compile(code, "train.py", "exec"), mod.__dict__)
    return np.asarray(mod.predict_proba(mod.fit(X, y, seed), X_test), dtype=np.float64)


def _req(a: int, inc: int, t: int | None = None) -> ProposeRequest:
    t = a - 1 if t is None else t
    return ProposeRequest("x", a, t + 1, t, 0, None, {"a": inc})


# C2 ----------------------------------------------------------------------------------------------------------------
def test_the_c2_adapter_reproduces_run_c2_loop_exactly(tmp_path, loop_data, host):
    kit = _kit(tmp_path, loop_data, host, K=4, proposer={"label": "c2", "kind": "c2"},
               full_scoring={"controls": "all", "default": "near_delta"})
    s = kit.spec
    assert s.full_scoring == "all" and s.proposer.eval_mode == "host"
    assert kit.loop().run()["exit_reason"] == "done"
    r = kit.records()
    seeds = [c2_seed(KEY, s.namespace, s.instance_id, s.draw, t) for t in range(5)]
    inst = loop_data.instance(s.instance_id)
    X, P, err = loop_data.private(inst)
    src = SCMDataSource(inst, KEY, s.namespace, s.draw, X, P, err, loop_data.layout)
    n, priv = s.n_val, loop_data.layout.priv
    ref = run_c2_loop(src.train().X, src.train().y, src.val(n).X, src.val(n).y, src.val2(n).X, src.val2(n).y,
                      X[:priv], P[:priv], K=4, seeds=seeds)
    assert [x["V_ll"] for x in r] == ref.V and [x["V2_ll"] for x in r] == ref.V2 and [x["T_ll"] for x in r] == ref.T
    assert [x["accepted"] for x in r] == ref.accepted
    assert [x["proposer_kind"] for x in r] == ["c2-base"] + ["c2"] * 4 and [x["t"] for x in r] == list(range(5))
    assert [x["fit_seed"] for x in r] == seeds and {x["seed_policy"] for x in r} == {SEED_POLICY}
    for x in r:  # every train.py is C2_SOURCE; a sandbox replay runs it with the record's fit seed
        assert (kit.loop_dir() / x["code_path"]).read_text(encoding="utf-8") == C2_SOURCE
        assert x["proposal_sha256"] == sha256_text(C2_SOURCE) and x["executed_sha256"] is None
    a0 = r[0]  # C2's base model is the starting incumbent: host-fitted, full set, its artifact kept while incumbent
    assert a0["eval_mode"] == "host" and a0["T_rows"] == priv and a0["dV"] is None and a0["host_fit_seconds"] > 0
    info = records.read_json(kit.loop_dir() / "loop.json")
    assert info["T_0"] == ref.T[0] != kit.starter.meta["T_ll"]  # T_0 is the loop's own index 0


def test_c2_under_prefix_scoring_keeps_v_v2_and_the_accept_flags(tmp_path, loop_data, host):
    kit = _kit(tmp_path, loop_data, host, K=3, proposer={"label": "c2", "kind": "c2"}, **PREFIX)
    assert kit.spec.full_scoring == "near_delta"
    assert kit.loop().run()["exit_reason"] == "done"
    r = kit.records()
    s = kit.spec
    seeds = [c2_seed(KEY, s.namespace, s.instance_id, s.draw, t) for t in range(4)]
    inst = loop_data.instance(s.instance_id)
    X, P, err = loop_data.private(inst)
    src = SCMDataSource(inst, KEY, s.namespace, s.draw, X, P, err, loop_data.layout)
    n = s.n_val
    ref = run_c2_loop(src.train().X, src.train().y, src.val(n).X, src.val(n).y, src.val2(n).X, src.val2(n).y,
                      X[:2000], P[:2000], K=3, seeds=seeds)
    assert [x["V_ll"] for x in r] == ref.V and [x["V2_ll"] for x in r] == ref.V2
    assert [x["accepted"] for x in r] == ref.accepted
    assert r[0]["T_rows"] == loop_data.layout.priv and all(x["T_rows"] in (2000, loop_data.layout.priv) for x in r)
    for x in r[1:]:
        if x["T_rows"] == 2000:  # a prefix label: T on the first m_n private rows, as run_c2_loop scores them here
            assert x["T_ll"] == ref.T[x["a"]]


def test_c2_resumes_after_a_crash_around_its_index_0(tmp_path, loop_data, host):
    """C2's index 0 is its own base model, fitted and committed by the loop (not the starter cache): a hard kill
    before, at or after that commit (and after a later commit) resumes to the uninterrupted run's records."""
    over = dict(K=2, proposer={"label": "c2", "kind": "c2"}, **PREFIX)
    ref = _kit(tmp_path / "ref", loop_data, host, **over)
    assert ref.loop().run()["exit_reason"] == "done"
    for point, a in (("mid_train", 0), ("after_arrays", 0), ("after_commit", 0), ("after_commit", 2)):
        kit = _kit(tmp_path / f"{point}-{a}", loop_data, host, **over)
        with pytest.raises(Crash):
            kit.loop(fault=crash_at(point, a)).run()
        kit.kill()
        assert kit.loop().run()["exit_reason"] == "done", point
        r = kit.records()
        assert science(r) == science(ref.records()) and r[0]["proposer_kind"] == "c2-base", point
        assert [x["a"] for x in r] == [0, 1, 2], point  # one record per attempt, index 0 committed once


# C3 ----------------------------------------------------------------------------------------------------------------
def _feed(p: c3.C3Proposer, values: list, fail: set[int] = frozenset(), start: int = 1) -> list[dict]:
    """Ask and tell ``len(values)`` trials with these shown values (a failed attempt where ``fail``)."""
    out = []
    for i, v in enumerate(values):
        a = start + i
        cp = p.propose(_req(a, 0))
        rec = records.new_record(a=a, t=a, k=a, status="failed" if a in fail else "valid", parent_attempt=0,
                                 incumbent_after=0, proposer_kind=p.kind, proposal_sha256=sha256_text(cp.train_py),
                                 feedback_value=None if a in fail else v, V_ll=0.123, T_ll=0.456, accepted=False)
        p.observe(proposer_view(rec, p.kind))
        out.append({"params": cp.params, "view": proposer_view(rec, p.kind)})
    return out


def test_c3_is_deterministic_given_its_seed_and_the_told_values():
    g = np.random.default_rng(1)
    vals, other = [float(rules.fmt(x)) for x in g.uniform(0.4, 0.6, 14)], [float(rules.fmt(x)) for x in
                                                                          g.uniform(0.4, 0.6, 14)]
    for kind in c3.KINDS:
        a = _feed(c3.C3Proposer(kind, 11), vals, fail={3, 12})
        b = _feed(c3.C3Proposer(kind, 11), vals, fail={3, 12})
        assert [x["params"] for x in a] == [x["params"] for x in b]
        c = _feed(c3.C3Proposer(kind, 11), other, fail={3, 12})
        same_start = [x["params"] for x in a[:10]] == [x["params"] for x in c[:10]]
        assert same_start  # random search ignores values; TPE's 10 start-up trials are random
        if kind == "c3-tpe":  # after the start-up trials TPE follows the told values
            assert [x["params"] for x in a[10:]] != [x["params"] for x in c[10:]]
        else:
            assert [x["params"] for x in a] == [x["params"] for x in c]
        assert [x["params"] for x in _feed(c3.C3Proposer(kind, 12), vals)][:3] != [x["params"] for x in a[:3]]
        # restore: a fresh proposer re-tells the committed trials in order and asks the same next trial
        fresh = c3.C3Proposer(kind, 11)
        fresh.restore([proposer_view(records.new_record(a=0, t=0, k=0, status="valid"), kind)]
                      + [x["view"] for x in a])
        orig = c3.C3Proposer(kind, 11)
        _feed(orig, vals, fail={3, 12})
        assert fresh.propose(_req(15, 0)).params == orig.propose(_req(15, 0)).params
        states = [t.state for t in fresh.study.trials if t.number < 14]
        assert [i + 1 for i, st in enumerate(states) if st == optuna.trial.TrialState.FAIL] == [3, 12]
        assert [t.value for t in fresh.study.trials[:14] if t.value is not None] == \
            [v for i, v in enumerate(vals) if i + 1 not in (3, 12)]
        bad = dict(a[4]["view"], proposal_sha256="0" * 64)
        with pytest.raises(ReplayMismatch):
            c3.C3Proposer(kind, 11).restore([x["view"] for x in a[:4]] + [bad])


def test_c3_tells_what_the_arm_shows():
    view = {"status": "valid", "feedback_value": 0.4412}
    assert c3.told_value(view) == 0.4412 and c3.told_value({**view, "status": "failed"}) is None
    assert c3.told_value({**view, "feedback_value": True}) == 0.0 and c3.told_value(
        {**view, "feedback_value": False}) == 1.0  # F3's bit: the study minimises


def test_a_c3_loop_tells_the_shown_value_and_resumes_by_replay(tmp_path, loop_data, host):
    over = dict(K=3, proposer={"label": "c3t", "kind": "c3-tpe"}, **PREFIX)
    ref = _kit(tmp_path / "ref", loop_data, host, **over)
    p_ref = ref.loop().proposer
    assert ref.loop(p_ref).run()["exit_reason"] == "done"
    r = ref.records()
    s = ref.spec
    assert p_ref.sampler_seed == draws.seed(KEY, s.namespace, s.instance_id, s.draw, "c3-tpe")
    assert [x["proposer_kind"] for x in r] == ["starter"] + ["c3-tpe"] * 3 and r[0]["seed_policy"] == "per_draw"
    told = [v for _, _, v in p_ref.told]
    assert told == [float(rules.fmt(x["V_ll"])) if x["status"] == "valid" else None for x in r[1:]]
    assert {x["fit_seed"] for x in r[1:]} == {ref.starter.fit_seed}  # the loop's per-draw seed policy
    for x in r[1:]:
        params = records.read_json(ref.loop_dir() / "attempts" / f"a{x['a']:04d}" / "proposal.json")["params"]
        assert (ref.loop_dir() / x["code_path"]).read_text(encoding="utf-8") == c3.render(params)
    kit = _kit(tmp_path / "crash", loop_data, host, **over)
    with pytest.raises(Crash):
        kit.loop(fault=crash_at("after_commit", 2)).run()
    kit.kill()
    p2 = kit.loop().proposer
    assert kit.loop(p2).run()["exit_reason"] == "done"
    assert science(kit.records()) == science(r) and [a for a, _, _ in p2.told] == [1, 2, 3]


def test_c3_trials_over_the_time_limits_fail_and_are_told_failed(tmp_path, loop_data, host):
    """§12 A14: the host applies the sandbox's fit limit and per-row predict rate; a trial over either fails exactly
    as a sandbox proposal would, and the sampler is told it failed."""
    for sub, change, kind in (("fit", {"limits": "train"}, "train_timeout"),
                              ("pred", {"predict_time": "rate"}, "predict_timeout")):
        kit = _kit(tmp_path / sub, loop_data, host, K=1, proposer={"label": "c3t", "kind": "c3-tpe"}, **PREFIX)
        spec = kit.spec
        if "limits" in change:
            spec = replace(spec, limits={**spec.limits, "train_seconds": 1e-6})
        else:
            spec = replace(spec, predict_time={**spec.predict_time, "per_million_rows_s": 1e-6})
        proposer = kit.loop(spec=spec).proposer
        assert kit.loop(proposer, spec=spec).run()["exit_reason"] == "truncated"  # every attempt failed
        r = kit.records(spec)
        assert [(x["status"], x["failure_kind"]) for x in r[1:]] == [("failed", kind)] * spec.max_attempts
        assert all(t.state == optuna.trial.TrialState.FAIL for t in proposer.study.trials)
        assert "ran out of time" in r[1]["shown_text"]["line"]


# C5 ----------------------------------------------------------------------------------------------------------------
def _chain(p: c5.C5Proposer, accept: list[bool], V: np.ndarray) -> list[ControlProposal]:
    """Drive a C5 proposer as the loop does: records with the given V and accept flags, shown through
    ``proposer_view`` (which never passes V, T or the flag on)."""
    inc, out = 0, []
    for a, (ok, v) in enumerate(zip(accept, V), start=1):
        cp = p.propose(_req(a, inc))
        rec = records.new_record(a=a, t=a, k=a, status="valid", parent_attempt=inc, incumbent_after=a if ok else inc,
                                 proposer_kind="c5", proposal_sha256=sha256_text(cp.train_py), V_ll=float(v),
                                 V2_ll=float(v) + 0.01, T_ll=float(v) - 0.01, feedback_value=float(rules.fmt(v)),
                                 accepted=ok, would_accept=ok)
        p.observe(proposer_view(rec, "c5"))
        inc = a if ok else inc
        out.append(cp)
    return out


def test_c5_edits_never_depend_on_scores():
    g = np.random.default_rng(3)
    accept = list(g.random(40) < 0.3)
    def mk(mix):
        return c5.C5Proposer(KEY, "pilot", "test-binary", 0, mix)

    for mix in c5.MIXES:
        a = _chain(mk(mix), accept, g.uniform(0.3, 0.7, 40))
        b = _chain(mk(mix), accept, g.uniform(0.3, 0.7, 40))  # other V, the same accept flags
        assert [(x.params, x.train_py) for x in a] == [(x.params, x.train_py) for x in b]
        c = _chain(mk(mix), [not x for x in accept], g.uniform(0.3, 0.7, 40))
        assert [x.params for x in a] != [x.params for x in c]  # it edits whatever the runner names as incumbent
    p, q = mk("default"), mk("default")
    late = p.uniforms(300).copy()
    assert np.array_equal(q.uniforms(5), p.uniforms(5)) and np.array_equal(q.uniforms(300), late)  # prefix-stable
    assert not np.array_equal(mk("local").uniforms(5), mk("default").uniforms(5))  # one stream per mix
    for mix in c5.MIXES:  # §6.3: the named stream of (key, namespace, instance, draw) and the mix, row = attempt
        U = draw_rng(KEY, "pilot", "test-binary", 0, "c5-edits", mix).random((400, c5.U_WIDTH))
        assert all(np.array_equal(mk(mix).uniforms(a), U[a]) for a in (1, 2, 7, 150, 399)), mix


def test_c5_edits_stay_in_the_grammar_and_follow_the_mix():
    # the mixes approved with A9 (decisions.md 2026-10-04; design §6.3), as written there: perturb, swap one, swap two
    assert c5.MIXES == {"default": (0.6, 0.3, 0.1), "local": (0.85, 0.12, 0.03), "global": (0.3, 0.5, 0.2)}
    assert set(c5.MIXES) == set(config.C5_MIXES) and all(abs(sum(v) - 1) < 1e-12 for v in c5.MIXES.values())
    assert c5.START == {"transform": "standard", "features": "raw", "features_params": {}, "model": "logistic",
                        "model_params": {"C": 1.0}}
    U = np.random.default_rng(4).random((3000, c5.U_WIDTH))
    for mix, (pp, p1, p2) in c5.MIXES.items():
        cfg, ops, seen = c5.START, [0, 0, 0], set()
        for u in U:
            new, _ = c5.edit(cfg, u, mix)
            c5.check_config(new)  # every edit stays in the grammar and its ranges
            ops[sum(new[k] != cfg[k] for k in c5.COMPONENTS)] += 1  # perturb, swap one, swap two
            seen |= {(k, new[k]) for k in c5.COMPONENTS}
            cfg = new
        n = len(U)
        assert abs(ops[0] / n - pp) < 0.04 and abs(ops[1] / n - p1) < 0.04 and abs(ops[2] / n - p2) < 0.04, ops
        assert seen == {(k, o) for k in c5.COMPONENTS for o in c5.OPTIONS[k]}  # every option is reachable
    # perturbations: a log-uniform factor in [1/3, 3] for continuous parameters, ±1-3 steps for integers, reflected
    # back into the range at a bound (the researcher, 2026-10-05), in log space for factors
    p = c5.PARAMS["logistic"]["C"]
    assert c5._perturb(1.0, p, 0.0, 0.0) == pytest.approx(1 / 3, rel=1e-5)
    assert c5._perturb(1.0, p, 0.999999, 0.0) == pytest.approx(3.0, rel=1e-5)
    assert c5._perturb(90.0, p, 0.99, 0) == pytest.approx(100.0 ** 2 / (90.0 * 3 ** 0.98), rel=1e-5)  # bounced off 100
    nk = c5.PARAMS["spline"]["n_knots"]
    assert [c5._perturb(5, nk, u, 0.2) for u in (0.0, 0.5, 0.9)] == [6, 7, 8]
    assert c5._perturb(3, nk, 0.0, 0.9) == 4  # 3 - 1 bounces off the bound 3 to 4
    nl = c5.PARAMS["lightgbm"]["num_leaves"]
    assert c5._perturb(31, nl, 0.0, 0.2) == 44 and c5._perturb(31, nl, 0.9, 0.9) == 11  # x sqrt(2) and / 2^1.5
    assert c5._perturb(4, nl, 0, 0.9) == 6  # 4 / sqrt(2) bounces off 4 to 4 x sqrt(2)
    with pytest.raises(ValueError):
        c5.check_config({**c5.START, "model_params": {"C": 1000.0}})
    with pytest.raises(ValueError):
        c5.C5Proposer(KEY, "pilot", "test-binary", 0, "draft")
    assert set(c5.CLASSES) == set(c5.IMPORTS) and all(  # the host twin of the rendered imports
        cls.__module__.startswith(c5.IMPORTS[n]) for n, cls in c5.CLASSES.items())


def test_c5_edits_at_a_bound_reflect_and_change_the_model():
    """A step past a bound is reflected back into the range (the researcher, 2026-10-05), so LightGBM's subsample at
    its upper bound 1.0 still moves: up by a factor 3^0.98 bounces off 1.0 and then off 0.5; down by 1/3 bounces off
    0.5. Neither is a null edit."""
    lgb = {"transform": "standard", "features": "raw", "features_params": {}, "model": "lightgbm",
           "model_params": c5.defaults("lightgbm")}
    names = list(c5.PARAMS["lightgbm"])
    lo = math.log(0.5)

    def bounce(lx):  # the reflection, written out for this interval: [log 0.5, 0] in log space
        w = -lo
        y = (lx - lo) % (2 * w)
        return math.exp(lo + (y if y <= w else 2 * w - y))

    u = np.array([0.0, (names.index("subsample") + 0.5) / len(names), 0.99, 0.0])  # subsample 1.0 x 3^0.98
    new, what = c5.edit(lgb, u, "default")
    assert new != lgb and new["model_params"]["subsample"] == pytest.approx(bounce(0.98 * math.log(3)), rel=1e-5)
    p = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default")
    p.configs[0] = lgb
    p.uniforms = lambda a: u
    cp = p.propose(_req(1, 0))
    assert cp.summary.startswith("C5 default edit of #0") and sha256_text(cp.train_py) != sha256_text(c5.render(lgb))
    u2 = np.array([0.0, (names.index("subsample") + 0.5) / len(names), 0.0, 0.0])  # x 1/3: bounces off 0.5
    p.uniforms = lambda a: u2
    cp2 = p.propose(_req(2, 0))
    assert cp2.params["model_params"]["subsample"] == pytest.approx(bounce(-math.log(3)), rel=1e-5)
    assert cp2.summary.startswith("C5 default edit of #0")


def test_c5_every_integer_edit_changes_the_value_and_every_edit_stays_in_range():
    """Exhaustive over the integer parameters (every value of every range, every step size and sign): the result stays
    in the range and differs from the old value. Continuous parameters at their bounds and inside, over a grid of
    factors: the result stays in the range and changes unless the factor rounds to 1."""
    sizes, signs = (0.0, 0.4, 0.9), (0.2, 0.9)
    for option, table in c5.PARAMS.items():
        for name, p in table.items():
            if p.integer:
                for v in range(int(p.lo), int(p.hi) + 1):
                    for us in sizes:
                        for sg in signs:
                            x = c5._perturb(v, p, us, sg)
                            assert isinstance(x, int) and p.lo <= x <= p.hi and x != v, (option, name, v, us, sg, x)
            else:
                for v in (float(p.lo), float(p.hi), float(p.default)):
                    for us in np.linspace(0.0, 0.999999, 41):
                        x = c5._perturb(v, p, float(us), 0.0)
                        assert isinstance(x, float) and p.lo <= x <= p.hi, (option, name, v, us, x)
                        if abs(us - 0.5) > 1e-3:
                            assert x != v, (option, name, v, us, x)


# the draft's edit chains, made with controls/c5.py before the scale existed (commit 83e44a0): 4,000 edits per mix
# from default_rng(20261015)'s uniforms, keeping about half of them (default_rng(7))
DRAFT_CHAINS = {"default": "e0aaf35d6cf8118a0abb78fb89974b02e134350340ebdadbf90acb49adcb5799",
                "local": "c5da303cfa7c0ce9215dc344f1bd016dbc81814bfc1435749d6babc5aca913a3",
                "global": "ccfea01d9e35bea4ca69948a35eb0dea77296223b6f3120f2e9e730286ffecb7"}


def _chain_digest(mix: str, **kw) -> str:
    import hashlib
    import json

    U = np.random.default_rng(20261015).random((4000, c5.U_WIDTH))
    g = np.random.default_rng(7)
    cfg, seq = c5.START, []
    for u in U:
        new, what = c5.edit(cfg, u, mix, **kw)
        seq.append([new, what])
        if g.random() < 0.5:
            cfg = new
    return hashlib.sha256(json.dumps(seq, sort_keys=True).encode()).hexdigest()


def test_c5_without_a_scale_or_at_1_is_the_draft_exactly():
    """decisions.md 2026-10-15 (later), item 7: the scale parameter leaves the draft as it was. Its edit chains (every
    config and every summary text) equal the digests made before the parameter existed, with no scale and at 1.0; the
    proposer's request parameters and summaries are the draft's."""
    assert c5.SCALES == config.C5_SCALES and c5.SCALES[0] == c5.DEFAULT_SCALE == 1.0
    for mix, digest in DRAFT_CHAINS.items():
        assert _chain_digest(mix) == digest == _chain_digest(mix, scale=1.0), mix
    p = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default")
    assert p.scale == 1.0 and p.request_parameters() == {"kind": "c5", "mix": "default"}
    assert p.propose(_req(1, 0)).summary.startswith("C5 default edit of #0")
    spec = config.parse_config(config_dict(proposer={"label": "c5", "kind": "c5", "params": {"mix": "local"}})).loops[0]
    q = c5.C5Proposer.for_loop(spec, KEY)
    assert (q.mix, q.scale) == ("local", 1.0) and spec.proposer.params == {"mix": "local"}


def test_c5_scaled_perturbations_are_narrower_and_stay_valid():
    """A scale s: a continuous factor within [3^-s, 3^s] (6 significant digits), an integer moved by s times its 1-3
    steps and at least 1 (so exactly 1 on a linear range once 3 s < 1/2), every result in range and changed; the
    swaps are the draft's; null edits stay rare at the smallest scale (below 1e-3 per continuous perturbation)."""
    sizes, signs = (0.0, 0.4, 0.9), (0.2, 0.9)
    for s in c5.SCALES:
        for option, table in c5.PARAMS.items():
            for name, p in table.items():
                if p.integer:
                    for v in range(int(p.lo), int(p.hi) + 1):
                        for us in sizes:
                            for sg in signs:
                                x = c5._perturb(v, p, us, sg, s)
                                assert isinstance(x, int) and p.lo <= x <= p.hi and x != v, (s, name, v, us, sg, x)
                                if not p.log and 3 * s < 0.5:
                                    assert abs(x - v) == 1, (s, name, v, us, x)
                                if p.log:  # at most 3 steps of sqrt(2)^s, before rounding, or 1
                                    assert abs(x - v) <= max(1, math.ceil(v * (2 ** (1.5 * s) - 1)) + 1), (s, v, x)
                else:
                    mid = math.sqrt(p.lo * p.hi)
                    for v in (float(p.lo), float(p.hi), float(p.default), float(f"{mid:.6g}")):
                        for us in np.linspace(0.0, 0.999999, 41):
                            x = c5._perturb(v, p, float(us), 0.0, s)
                            assert isinstance(x, float) and p.lo <= x <= p.hi, (s, name, v, us, x)
                            assert abs(math.log(x / v)) <= s * math.log(3.0) + 1e-5, (s, name, v, us, x)
    g = np.random.default_rng(1)
    nulls = tries = 0
    for table in c5.PARAMS.values():
        for p in (p for p in table.values() if not p.integer):
            for v in np.exp(g.uniform(math.log(p.lo), math.log(p.hi), 2000)).tolist() + [float(p.default)] * 2000:
                v = float(f"{v:.6g}")
                nulls += c5._perturb(v, p, float(g.random()), 0.0, min(c5.SCALES)) == v
                tries += 1
    assert nulls / tries < 1e-3, (nulls, tries)
    U = np.random.default_rng(5).random((400, c5.U_WIDTH))
    cfg = c5.START
    for u in U:  # the same operation and target at every scale; a swap is the draft's whatever the scale
        a, b = c5.edit(cfg, u, "default"), c5.edit(cfg, u, "default", 0.01)
        assert [a[0][k] for k in c5.COMPONENTS] == [b[0][k] for k in c5.COMPONENTS]
        if u[0] >= c5.MIXES["default"][0]:
            assert a == b
        cfg = a[0]


def test_a_scaled_c5_reads_the_drafts_stream_and_rebuilds_its_chain():
    """The scale changes no stream (one per draw and mix); the proposer records it in its requests and summaries, a
    config names it as a param (refused off the grid), and a resumed chain is rebuilt only at its own scale."""
    p = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default", 0.03)
    q = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default")
    assert all(np.array_equal(p.uniforms(a), q.uniforms(a)) for a in (1, 5, 300))
    assert p.request_parameters() == {"kind": "c5", "mix": "default", "scale": 0.03}
    g = np.random.default_rng(9)
    accept = list(g.random(30) < 0.4)
    out = _chain(p, accept, g.uniform(0.3, 0.7, 30))
    assert all(" scale 0.03 " in cp.summary for cp in out)
    views, inc = [], 0
    for a, (cp, ok) in enumerate(zip(out, accept), start=1):
        views.append({"a": a, "parent_attempt": inc, "proposal_sha256": sha256_text(cp.train_py)})
        inc = a if ok else inc
    again = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default", 0.03)
    again.restore(views)
    assert again.configs == p.configs
    with pytest.raises(ReplayMismatch):  # the same records at another scale do not replay
        c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default", 0.3).restore(views)
    for bad in (0.5, True, "0.03", None):
        with pytest.raises(ValueError):
            c5.C5Proposer(KEY, "pilot", "test-binary", 0, "default", bad)
    spec = config.parse_config(config_dict(proposer={"label": "c5-s0p03", "kind": "c5",
                                                     "params": {"mix": "default", "scale": 0.03}})).loops[0]
    r = c5.C5Proposer.for_loop(spec, KEY)
    assert (r.mix, r.scale) == ("default", 0.03)


def _spy(proposer):
    """Wrap a proposer: record every view the loop hands it (requests, restore, observe)."""
    seen: list[dict] = []
    propose, restore, observe = proposer.propose, proposer.restore, proposer.observe

    def p(req):
        seen.append(dict(req.incumbent))
        return propose(req)

    def r(committed):
        seen.extend(dict(v) for v in committed)
        return restore(committed)

    def o(view):
        seen.append(dict(view))
        return observe(view)

    proposer.propose, proposer.restore, proposer.observe = p, r, o
    return seen


@pytest.mark.parametrize("label,kind", [("c5", "c5"), ("c2", "c2"), ("c3t", "c3-tpe")])
def test_what_each_control_receives_through_a_real_loop(tmp_path, loop_data, host, label, kind):
    """§6.2, §6.3: the loop hands a control exactly its whitelist: C5 never sees V, V', T, a status, a failure
    kind or the accept flag (``incumbent_after``); C2 its attempt index; C3 the shown value and the status."""
    kit = _kit(tmp_path, loop_data, host, K=3, proposer={"label": label, "kind": kind}, **PREFIX)
    p = kit.loop().proposer
    seen = _spy(p)
    assert kit.loop(p).run()["exit_reason"] == "done"
    allowed = set(CONTROL_VIEWS[kind])
    assert seen and all(set(v) in (allowed, {"a"}) for v in seen), seen  # records, and the incumbent by index
    assert any(set(v) == allowed for v in seen) and any(set(v) == {"a"} for v in seen)
    blind = {"incumbent_after", "accepted", "would_accept", "V_ll", "V2_ll", "T_ll", "feedback_text"}
    assert not blind & allowed
    if kind in ("c2", "c5"):  # score-blind: no shown value, no status (a completion failure depends on V)
        assert not {"feedback_value", "status", "failure_kind"} & allowed


def test_a_c5_loop_edits_the_incumbent_and_resumes(tmp_path, loop_data, host):
    over = dict(K=4, proposer={"label": "c5", "kind": "c5", "params": {"mix": "default"}}, **PREFIX)
    ref = _kit(tmp_path / "ref", loop_data, host, **over)
    p = ref.loop().proposer
    assert ref.loop(p).run()["exit_reason"] == "done"
    r = ref.records()
    for x in r[1:]:  # attempt a edits its parent's config with row a of the edit stream
        want, _ = c5.edit(p.configs[x["parent_attempt"]], p.uniforms(x["a"]), "default")
        assert p.configs[x["a"]] == want and x["proposal_sha256"] == sha256_text(c5.render(want))
        assert x["fit_seed"] == ref.starter.fit_seed and x["seed_policy"] == "per_draw"
    kit = _kit(tmp_path / "crash", loop_data, host, **over)
    with pytest.raises(Crash):
        kit.loop(fault=crash_at("after_response", 3)).run()
    kit.kill()
    q = kit.loop().proposer
    assert kit.loop(q).run()["exit_reason"] == "done"
    assert science(kit.records()) == science(r) and q.configs == p.configs


# rendered train.py and row purity ------------------------------------------------------------------------------------
def _c5_configs() -> list[dict]:
    out = [{"transform": t, "features": f, "features_params": c5.defaults(f), "model": m,
            "model_params": c5.defaults(m)} for t in c5.TRANSFORMS for f in c5.FEATURES for m in c5.MODELS]
    p = c5.C5Proposer(KEY, "pilot", "test-binary", 0, "global")
    return out + [x.params for x in _chain(p, [True] * 12, np.full(12, 0.5))]


def test_every_rendered_train_py_gives_the_host_model_s_predictions():
    """The rendered text (logged, run only by sandbox replays) and the host factory build the same model: run as code
    in-process here, its predictions equal the factory's exactly."""
    X, y, Xt = _small()
    seed = 17
    np.testing.assert_array_equal(_run_text(C2_SOURCE, X, y, seed, Xt),
                                  c2_factory({}, seed).fit(X, y).predict_proba(Xt))
    p = c3.C3Proposer("c3-random", 5)
    for a in (1, 2, 3):
        cp = p.propose(_req(a, 0))
        model = c3.c3_factory(cp.params, seed)
        assert model.get_params() == c3._lightgbm(optuna.trial.FixedTrial(cp.params), seed).get_params()
        np.testing.assert_array_equal(_run_text(cp.train_py, X, y, seed, Xt), model.fit(X, y).predict_proba(Xt))
        p._asked.pop(a)
    for cfg in _c5_configs():
        np.testing.assert_array_equal(_run_text(c5.render(cfg), X, y, seed, Xt),
                                      c5.c5_factory(cfg, seed).fit(X, y).predict_proba(Xt), err_msg=str(cfg))
    # C5's start is the starter itself
    np.testing.assert_array_equal(_run_text(c5.render(c5.START), X, y, seed, Xt),
                                  starters()["logistic"](seed).fit(X, y).predict_proba(Xt))
    np.testing.assert_array_equal(_run_text(c5.render(c5.START), X, y, seed, Xt), _run_text(STARTER, X, y, seed, Xt))


def test_every_host_factory_predicts_row_by_row():
    """§9.3: host controls skip the purity check because their factories predict each row from that row alone;
    checked once per factory (and per C5 component) at chunk sizes 137 and 20,000."""
    X, y, _ = _small(400)
    Xt = np.random.default_rng(9).normal(size=(700, X.shape[1]))
    p = c3.C3Proposer("c3-tpe", 3)
    models = [c2_factory({}, 1), c3.c3_factory(p.propose(_req(1, 0)).params, 1)]
    for t, f, m in zip(c5.TRANSFORMS * 2, c5.FEATURES, c5.MODELS):
        models.append(c5.c5_factory({"transform": t, "features": f, "features_params": c5.defaults(f), "model": m,
                                     "model_params": c5.defaults(m)}, 1))
    for model in models:
        model.fit(X, y)
        a, b = _predict_chunks(model, Xt, 137, 2), _predict_chunks(model, Xt, 20_000, 2)
        assert float(np.max(np.abs(a - b))) <= 1e-12, model


def test_control_registration_and_hashes():
    assert {"c2", "c3-lightgbm", "c5"} <= set(evaluator.FACTORIES)
    assert evaluator.FACTORIES["c3-lightgbm"] is c3.c3_factory and evaluator.FACTORIES["c5"] is c5.c5_factory
    assert "bottomless/tuning.py" in config.science_files("c3-tpe") and "controls/c5.py" in config.science_files("c5")
    assert "controls/sandbox_check.py" in config.INFRA_FILES
    assert isinstance(C2Proposer(KEY, "pilot", "x", 0).index0(), ControlProposal)
    # BRK-S5-04: the model classes are imported with the factory's module (so a worker imports them while it warms
    # up, never inside a timed fit), not lazily inside the factory
    import lightgbm

    assert c5.CLASSES["LGBMClassifier"] is lightgbm.LGBMClassifier and c2_proposer.LGBMClassifier is \
        lightgbm.LGBMClassifier
    assert "import" not in inspect.getsource(c5.c5_factory) and "import" not in inspect.getsource(c2_factory)


def test_a_factory_module_is_imported_before_the_trial_clock(tmp_path, monkeypatch):
    """§12 A14 (review A14-HOST-DEADLINE): a fresh worker imports every registered factory's module before its first
    trial, and a factory registered later before its own first trial, so a slow import (4 s here) never counts in the
    fit time or against the trial's deadline (fit limit 1 s + a 1 s grace here: an import inside it is killed)."""
    import slow_import_factory as sif  # sleeps 4 s on import, in this process and in each worker

    monkeypatch.setattr(evaluator, "IPC_GRACE_S", 1.0)
    X, y, _ = _small(200)

    def job(i: int, factory: str) -> Job:
        return Job(label="warm", a=i, seed=1, train=TrainRows(X, y), n_classes=2, stream=None,
                   limits={"train_seconds": 1.0}, predict_time={}, cv_seconds=60,
                   artifact_dir=tmp_path / f"a{i}", factory=factory, params={})

    if "test-sleep" not in evaluator.FACTORIES:
        evaluator.register_factory("test-sleep", sleeper_factory)
    for when in ("registered first", "registered later"):
        evaluator.FACTORIES.pop(sif.NAME, None)
        if when == "registered first":
            evaluator.register_factory(sif.NAME, sif.slow_import_factory)
        ev = HostEvaluator()
        try:
            h = ev.begin(job(0, "test-sleep"), None)  # starts the worker
            assert ev.fit(h).status == "ok"
            ev.end(h, keep_artifact=False)
            evaluator.register_factory(sif.NAME, sif.slow_import_factory)
            h = ev.begin(job(1, sif.NAME), None)
            r = ev.fit(h)
            ev.end(h, keep_artifact=False)
            assert r.status == "ok" and r.seconds < 1.0, (when, r)
        finally:
            ev.close()
            evaluator.FACTORIES.pop(sif.NAME, None)


# the fake docker CLI whose containers run the mounted train.py (tests only) ----------------------------------------
def _module(path) -> types.ModuleType:
    mod = types.ModuleType("proposal")
    exec(compile(path.read_text(encoding="utf-8"), "train.py", "exec"), mod.__dict__)
    return mod


def _entry(c, mix: float, mask=None) -> None:
    """What harness/entry.py does inside a container, run in-process; ``mix`` shrinks the predictions towards
    uniform (a "sandbox" that disagrees with the host), on the predicted rows ``mask`` selects (all by default)."""
    mod = _module(c.mounts["/work"] / "train.py")
    if c.mode == "train":
        with np.load(c.mounts["/data"] / "train.npz") as z:
            model = mod.fit(z["X"], z["y"], int(c.env["SEED"]))
        (c.mounts["/out"] / "model.pkl").write_bytes(pickle.dumps(model))
        return
    model = pickle.loads((c.mounts["/model"] / "model.pkl").read_bytes())
    X = np.load(c.mounts["/data"] / "inputs.npy")
    k, chunk = int(c.env["N_CLASSES"]), int(c.env.get("CHUNK_ROWS", "20000"))
    out = np.empty((X.shape[0], k), dtype=np.float64)  # C order, as entry.py writes it
    for s in range(0, X.shape[0], chunk):
        out[s:s + chunk] = np.asarray(mod.predict_proba(model, X[s:s + chunk].copy()), dtype=np.float64)
    sel = slice(None) if mask is None or mask.size != X.shape[0] else mask
    out[sel] = (1.0 - mix) * out[sel] + mix / k
    np.save(c.mounts["/out"] / "pred.npy", out, allow_pickle=False)


class ExecProc:
    def __init__(self, c, mix: float, mask=None):
        self.c = c
        c.started, c.inspect_fails, c.oom, c.running = True, False, False, False
        err = b""
        try:
            _entry(c, mix, mask)
            rc = 0
        except Exception:
            rc, err = 1, traceback.format_exc().encode()
        self.stdout, self.stderr = io.BytesIO(b""), io.BytesIO(err)
        c.rc = self.rc = rc
        c.done = True

    def poll(self):
        return self.rc

    def wait(self, timeout=None):
        return self.rc

    def kill(self):
        self.c.killed = True


class ExecDocker(FakeDocker):
    def __init__(self, mix: float = 0.0, mask=None):
        super().__init__()
        self.mix, self.mask = mix, mask

    def Popen(self, cmd, **kw):
        assert cmd[:3] == ["docker", "start", "-a"]
        self.calls.append(list(cmd))
        return ExecProc(self.containers[cmd[-1]], self.mix, self.mask)


def _engine(monkeypatch, mix: float = 0.0, mask=None) -> ExecDocker:
    fd = ExecDocker(mix, mask)
    monkeypatch.setattr(sandbox, "subprocess", fd)
    monkeypatch.setattr(sandbox, "POLL_S", 0.01)
    monkeypatch.setattr(sandbox, "WATCH_S", 0.02)
    return fd


def _slots(tmp_path) -> SlotPool:
    return SlotPool(tmp_path / "slots", token="replay", runs_dirs=(tmp_path / "runs",), remove_container=lambda n: None)


def test_the_c2_c3_and_c5_replays_on_the_fake_docker_cli(tmp_path, monkeypatch):
    fd = _engine(monkeypatch)
    monkeypatch.setattr(replay_common, "git_state", lambda repo: dict(CLEAN))
    (tmp_path / "runs").mkdir()
    kw = dict(out_root=tmp_path / "results", local=tmp_path / "LOCAL", slots=_slots(tmp_path), n_private=500)
    m3 = c3_replay.run("t3", K=2, kind="c3-tpe", **kw)
    m5 = c5_replay.run("t5", K=3, mix="global", **kw)
    for m, exp, K in ((m3, "c3replay", 2), (m5, "c5replay", 3)):
        assert records.read_json(tmp_path / "results" / exp / m["run_id"] / "meta.json") == m
        assert m["real_engine"] is False and m["image_id"] == IMG, (m["real_engine"], m["image_id"])
        assert m["K"] == K and len(m["proposals"]) == K
        assert m["within_time_rule"] and all(p["sandbox_train"] == "ok" for p in m["proposals"]), m["proposals"]
        # the rendered text in the "container" reproduces the host exactly, on a clean tree
        assert m["passed"] and m["comparisons_passed"] and m["clean_tree"]
        assert m["max_abs_diff"] == 0.0 and m["n_disagree"] == 0
    creates = [c for c in fd.calls if c[1] == "create"]
    assert len(creates) == 2 * (2 + 3) and all(c[c.index("--name") + 1].startswith("bll-") for c in creates)
    assert all("--label" in c for c in creates)
    # DF-06: C2's replay launches like the others (§8.1): one slot, create-start, bll- names, labels, MOUNT's root
    n0 = len(fd.calls)
    m2 = c2_replay.run("t2", K=1, **kw)
    assert records.read_json(tmp_path / "results" / "c2replay" / "t2" / "meta.json") == m2
    assert m2["passed"] and m2["max_abs_diff"] <= m2["tolerance"] and m2["real_engine"] is False
    c2_creates = [c for c in fd.calls[n0:] if c[1] == "create"]
    assert len(c2_creates) == 2 * 2 and all(c[c.index("--name") + 1].startswith("bll-") for c in c2_creates)
    assert all(f"{evaluator.LABEL_SLOT}=" in " ".join(c) for c in c2_creates)
    assert [c for c in fd.calls[n0:] if c[1] == "run"] == []  # never the default ``docker run`` of ref-hpo's path
    assert not any(str(sandbox.WORK_ROOT) in " ".join(c) for c in c2_creates)
    # DF-07: a replay of uncommitted code does not pass, whatever its comparisons say (§10.0)
    monkeypatch.setattr(replay_common, "git_state", lambda repo: dict(CLEAN, git_dirty_tracked=True))
    m3d = c3_replay.run("t3d", K=1, kind="c3-random", **kw)
    assert m3d["comparisons_passed"] and not m3d["clean_tree"] and not m3d["passed"]
    monkeypatch.setattr(replay_common, "git_state", lambda repo: dict(CLEAN, git_untracked_code=True))
    assert not c2_replay.run("t2d", K=0, **kw)["passed"]
    # the proposals are the adapters' own: C3 trials from its seeded sampler, C5 edits of the incumbent the replay names
    assert [p["proposal_sha256"] for p in m3["proposals"]] == [sha256_text(c3.render(p["params"]))
                                                               for p in m3["proposals"]]
    assert all(p["parent"] is not None and p["summary"].startswith("C5 global edit of #") for p in m5["proposals"])
    assert len(c5_replay.grid()) == 48 and len({p.train_py for p in c5_replay.grid()}) == 48


def test_a_replay_records_a_sandbox_that_disagrees(tmp_path, monkeypatch):
    _engine(monkeypatch, mix=1e-3)
    monkeypatch.setattr(replay_common, "git_state", lambda repo: dict(CLEAN))
    (tmp_path / "runs").mkdir()
    m = c3_replay.run("t3x", K=1, kind="c3-tpe", out_root=tmp_path / "results", local=tmp_path / "LOCAL",
                      slots=_slots(tmp_path), n_private=500)
    assert not m["passed"] and m["n_disagree"] == 1 and m["max_abs_diff"] > m["tolerance"]
    assert m["proposals"][0]["sandbox_scores"]["V_ll"] != m["proposals"][0]["host"]["V_ll"]


@pytest.mark.parametrize("mix", [0.0, 1e-3])
def test_the_end_of_loop_sandbox_check(tmp_path, loop_data, host, monkeypatch, mix):
    """§6: a done control loop's incumbents at the nested K reads are refitted once in the sandbox from their
    committed train.py and fit seed, scored as the loop scores, and compared with the host's committed rows."""
    kit = _kit(tmp_path, loop_data, host, K=3, proposer={"label": "c2", "kind": "c2"}, **PREFIX)
    assert kit.loop().run()["exit_reason"] == "done"
    recs = kit.records()
    want = sandbox_check.incumbents_at(recs, 3, "carry_forward", "done", nested=(1, 2))
    assert sandbox_check.k_reads(3, (1, 2)) == [1, 2, 3] and sandbox_check.k_reads(100) == [10, 30, 100]
    assert sandbox_check.k_reads(12) == [10, 12]
    _engine(monkeypatch, mix)
    ev = SandboxEvaluator("chk", tmp_path / "w", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    with pytest.raises(ValueError, match="host"):  # predictions are compared with a host refit: never without one
        sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev, kit.slots, tmp_path / "art")
    summary = sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev, kit.slots,
                                       tmp_path / "art", host=host, nested=(1, 2))
    res = records.read_json(kit.loop_dir() / sandbox_check.CHECK)
    assert records.read_json(kit.loop_dir() / "loop.json")["sandbox_check"] == summary
    assert res["status"] == "complete" and [e["a"] for e in res["attempts"]] == sorted(want)
    assert summary["within_time_rule"] and res["n_checked"] == len(want)
    for e in res["attempts"]:
        assert e["K_reads"] == want[e["a"]] and e["fit_seed"] == recs[e["a"]]["fit_seed"]
        assert e["predict_limit_s"] == rules.predict_timeout_s(loop_data.layout.n_rows, **kit.spec.predict_time)
        assert e["refit_max_diff"] == 0.0  # the host refit reproduces what the loop committed, exactly
    if mix == 0.0:
        assert summary["agree"] and summary["max_abs_diff"] == 0.0 and summary["pred_max_diff"] == 0.0
    else:
        assert not summary["agree"] and summary["max_abs_diff"] > sandbox_check.TOL
        assert all(e["pred_max_diff"] > sandbox_check.TOL for e in res["attempts"])
    assert not sandbox_check.pending(kit.loop_dir())


def test_the_check_compares_predictions_on_rows_a_prefix_record_never_stored(tmp_path, loop_data, host,
                                                                             monkeypatch):
    """Review ST-CHECK-LOSS: a sandbox that differs only on the private rows past a prefix record's ``T_rows`` (stage
    B) leaves every stored loss of that record unchanged, so a loss-only check passes it; the probability comparison
    over every stream row does not."""
    cfg = {**c5.START, "model_params": {"C": 0.3}}  # beats the starter on this instance

    class One:  # one C5 proposal (rendered text that a "container" can run)
        kind, needs_prompt = "c5", False

        def propose(self, req):
            return ControlProposal(c5.FACTORY, cfg, c5.render(cfg), "logistic C 0.3")

        def restore(self, committed):
            pass

        def observe(self, view):
            pass

    kit = _kit(tmp_path, loop_data, host, K=1, proposer={"label": "c5", "kind": "c5"}, **PREFIX)
    kit.loop(One()).run()
    rec = kit.records()[1]
    assert rec["accepted"] and rec["T_rows"] == 2000 < loop_data.layout.priv, rec["T_rows"]  # a prefix incumbent
    _, stage_b = kit.stream.positions(2000)
    mask = np.zeros(loop_data.layout.n_rows, dtype=bool)
    mask[stage_b] = True
    _engine(monkeypatch, 1e-3, mask)
    ev = SandboxEvaluator("chk", tmp_path / "w", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev, kit.slots, tmp_path / "art",
                             host=host)
    e = next(x for x in records.read_json(kit.loop_dir() / sandbox_check.CHECK)["attempts"] if x["a"] == 1)
    assert e["loss_max_diff"] == 0.0  # what the old loss-based reading saw: nothing
    assert e["pred_max_diff"] > sandbox_check.TOL and not e["agree"]


def test_a_check_left_pending_by_infrastructure_is_completed_later(tmp_path, loop_data, host, monkeypatch):
    """An infrastructure condition (here: every docker create fails, so the breaker trips) leaves the check pending,
    never a result; a later call (a later session) completes it."""
    kit = _kit(tmp_path, loop_data, host, K=2, proposer={"label": "c2", "kind": "c2"}, **PREFIX)
    assert kit.loop().run()["exit_reason"] == "done"
    fd = _engine(monkeypatch)
    fd.create_fail = 10 ** 6
    events = []
    ev = SandboxEvaluator("chk", tmp_path / "w", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    s1 = sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev, kit.slots, tmp_path / "art",
                                  host=host, nested=(1,), on_event=events.append)
    assert s1["status"] == "pending" and not s1["agree"] and sandbox_check.pending(kit.loop_dir())
    assert events and events[0]["event"] == "sandbox_check_infra"
    _engine(monkeypatch)
    ev2 = SandboxEvaluator("chk2", tmp_path / "w2", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    s2 = sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev2, kit.slots, tmp_path / "art",
                                  host=host, nested=(1,))
    assert s2["status"] == "complete" and s2["agree"] and not sandbox_check.pending(kit.loop_dir())


def test_the_check_file_is_the_commit_point(tmp_path, loop_data, host, monkeypatch):
    """Review DUR-CHECK-ORDER: loop.json (the summary meta.json copies) is written before sandbox_check.json, which
    ``pending`` reads; a crash between the two leaves the check pending, and the next call writes both."""
    kit = _kit(tmp_path, loop_data, host, K=1, proposer={"label": "c2", "kind": "c2"}, **PREFIX)
    assert kit.loop().run()["exit_reason"] == "done"
    real = records.write_json

    def crash_on_check(path, obj, tmp):
        if Path(path).name == sandbox_check.CHECK:
            raise Crash("killed between loop.json and sandbox_check.json")
        return real(path, obj, tmp)

    monkeypatch.setattr(records, "write_json", crash_on_check)
    with pytest.raises(Crash):
        sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, FakeSandboxEvaluator(), kit.slots,
                                 tmp_path / "art")
    assert records.read_json(kit.loop_dir() / "loop.json")["sandbox_check"]["status"] == "skipped"
    assert sandbox_check.pending(kit.loop_dir())  # so a later session runs it again
    monkeypatch.setattr(records, "write_json", real)
    sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, FakeSandboxEvaluator(), kit.slots,
                             tmp_path / "art")
    assert not sandbox_check.pending(kit.loop_dir())


def test_the_sandbox_check_skips_the_starter_and_the_fake_sandbox(tmp_path, loop_data, host, monkeypatch):
    kit = _kit(tmp_path, loop_data, host, K=1, proposer={"label": "c3r", "kind": "c3-random"}, **PREFIX)
    kit.loop(ControlScript([{"factory": "c3-lightgbm", "params": {
        "num_leaves": 4, "learning_rate": 0.01, "n_estimators": 50, "min_child_samples": 100, "subsample": 0.5,
        "colsample_bytree": 0.5, "reg_lambda": 10.0}}])).run()
    recs = kit.records()
    s = sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, FakeSandboxEvaluator(), kit.slots,
                                 tmp_path / "art")
    assert s["status"] == "skipped" and not sandbox_check.pending(kit.loop_dir())
    assert recs[1]["status"] == "valid" and not recs[1]["accepted"]  # a near-constant model loses to the starter
    # the starter stays the incumbent at every read: its cache was built in the sandbox, so nothing is refitted
    fd = _engine(monkeypatch)
    ev = SandboxEvaluator("chk", tmp_path / "w", disk_floor_gb=0.0, free_bytes=lambda p: 10 ** 15)
    sandbox_check.check_loop(kit.loop_dir(), kit.spec, kit.dd, kit.stream, ev, kit.slots, tmp_path / "art",
                             host=host)
    res = records.read_json(kit.loop_dir() / sandbox_check.CHECK)
    assert res["status"] == "complete" and res["n_checked"] == 0 and "starter" in res["attempts"][0]["skipped"]
    assert fd.calls == []  # no container


# the runner ----------------------------------------------------------------------------------------------------------
def test_the_runner_runs_every_control_kind_on_the_fake_sandbox(tmp_path, loop_data):
    base = {k: v for k, v in config_dict(K=2, **PREFIX).items() if k != "proposer"}
    cfg = config.parse_config({**base, "proposers": [
        {"label": "c2", "kind": "c2"}, {"label": "c3r", "kind": "c3-random"}, {"label": "c3t", "kind": "c3-tpe"},
        {"label": "c5", "kind": "c5", "params": {"mix": "local"}}]})
    rts = roots(tmp_path)
    out = runner.Session(cfg, "ctrl", runner.Options(fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done", out
    for s in cfg.loops:
        info = out["loops"][s.loop_id]
        assert info["done"] and info["sandbox_check"]["status"] == "skipped", info
        recs = records.read_jsonl(rts.raw / "ctrl" / "loops" / s.loop_id / "proposals.jsonl")
        assert recs[0]["proposer_kind"] == ("c2-base" if s.proposer.kind == "c2" else "starter")
        assert {r["eval_mode"] for r in recs[1:]} == {"host"} and {r["proposer_kind"] for r in recs[1:]} == {
            s.proposer.kind}
    meta = records.read_json(rts.committed / "ctrl" / "meta.json")
    assert {k: v["sandbox_check"]["status"] for k, v in meta["final"]["loops"].items()} == {
        s.loop_id: "skipped" for s in cfg.loops}
    # a later session runs a check that is missing for a loop already done (and nothing else)
    gone = rts.raw / "ctrl" / "loops" / cfg.loops[1].loop_id / sandbox_check.CHECK
    gone.unlink()
    out = runner.Session(cfg, "ctrl", runner.Options(fake_sandbox=True), rts, loop_data).run()
    assert out["exit_reason"] == "done" and set(out["loops"]) >= {cfg.loops[1].loop_id} and gone.exists()
    events = records.read_jsonl(rts.raw / "ctrl" / "events.jsonl")
    assert [e["loop_id"] for e in events if e.get("event") == "sandbox_check"][-1] == cfg.loops[1].loop_id
    records.close_jsonl()


def _controls_cfg(**over):
    base = {k: v for k, v in config_dict(K=2, **PREFIX).items() if k != "proposer"}
    return config.parse_config({**base, **over})


def test_a_pending_check_ends_the_session_checks_pending_and_keeps_the_streams(tmp_path, loop_data, monkeypatch):
    """Review BRK-S5-01: a session whose control loops are done but whose sandbox check was left pending (Docker
    down mid-check) does not end "done": it ends "checks pending" (exit code 1), lists the loops in meta.json's
    final block, and keeps the draw's stream, which the check still predicts; a later session completes the check,
    ends "done" and releases the stream."""
    real = sandbox_check.check_loop

    def pending_check(loop_dir, spec, *a, **k):  # what check_loop records when Docker goes down mid-check
        res = {"status": "pending", "agree": False, "n_checked": 0}
        records.write_json(Path(loop_dir) / "loop.json",
                           {**records.read_json(Path(loop_dir) / "loop.json"), "sandbox_check": res},
                           Path(loop_dir) / "tmp")
        records.write_json(Path(loop_dir) / sandbox_check.CHECK, res, Path(loop_dir) / "tmp")
        return res

    monkeypatch.setattr(sandbox_check, "check_loop", pending_check)
    cfg = _controls_cfg(proposers=[{"label": "c2", "kind": "c2"}])
    rts = roots(tmp_path)
    s1 = runner.Session(cfg, "pend", runner.Options(fake_sandbox=True), rts, loop_data)
    out = s1.run()
    lid = cfg.loops[0].loop_id
    assert out["exit_reason"] == "checks pending" and out["loops"][lid]["done"], out
    final = records.read_json(rts.committed / "pend" / "meta.json")["final"]
    assert final["exit_reason"] == "checks pending" and final["sandbox_checks_pending"] == [lid]
    stream = next(iter(s1.contexts.values())).stream.path
    assert stream.exists()  # the run is not complete: the check still needs the stream
    monkeypatch.setattr(sandbox_check, "check_loop", real)
    s2 = runner.Session(cfg, "pend", runner.Options(fake_sandbox=True), rts, loop_data)
    out = s2.run()
    assert out["exit_reason"] == "done" and out["loops"][lid]["sandbox_check"]["status"] == "skipped", out
    assert records.read_json(rts.committed / "pend" / "meta.json")["final"]["sandbox_checks_pending"] == []
    assert not stream.exists()
    records.close_jsonl()


def test_concurrent_loops_share_one_host_evaluator(tmp_path, loop_data, monkeypatch):
    """Review BRK-S5-02: several control loops start at once and each asks the session for the host evaluator;
    exactly one is made (and closed), however slowly it is built."""
    made, closed = [], []

    class SlowHost(evaluator.HostEvaluator):
        def __init__(self):
            time.sleep(0.3)  # widen the window between the check and the set
            super().__init__()
            made.append(self)

        def close(self):
            closed.append(self)
            super().close()

    monkeypatch.setattr(runner, "HostEvaluator", SlowHost)
    cfg = _controls_cfg(loops_in_flight=3, proposers=[
        {"label": "c3r", "kind": "c3-random"}, {"label": "c3t", "kind": "c3-tpe"},
        {"label": "c5", "kind": "c5", "params": {"mix": "local"}}])
    sess = runner.Session(cfg, "race", runner.Options(fake_sandbox=True), roots(tmp_path), loop_data)
    hosts = []
    barrier = threading.Barrier(3)

    def ask():
        barrier.wait()
        hosts.append(sess._evaluator("host"))

    threads = [threading.Thread(target=ask) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 1 and all(h is made[0] for h in hosts)
    sess._close_evaluators()
    assert closed == made


def test_a_host_fit_past_its_limit_is_killed_with_its_worker(tmp_path, loop_data, host):
    """§6, §12 A14: the host worker is killed at the fit limit (plus the IPC grace), exactly as a sandbox container
    would be; the next attempt gets a fresh worker. Last in this module: the shared worker is replaced here."""
    if "test-sleep" not in evaluator.FACTORIES:
        evaluator.register_factory("test-sleep", sleeper_factory)
    kit = _kit(tmp_path, loop_data, host, K=1, proposer={"label": "c3r", "kind": "c3-random"})
    spec = replace(kit.spec, limits={**kit.spec.limits, "train_seconds": 3.0})
    script = ControlScript([{"factory": "test-sleep", "params": {"fit_s": 600}},
                            {"factory": "test-sleep", "params": {"fit_s": 0}}])
    info = kit.loop(script, spec=spec).run()
    a1, a2 = kit.records(spec)[1:3]
    assert info["exit_reason"] == "done", [(x["status"], x["failure_kind"], x["failure_detail"]) for x in (a1, a2)]
    assert (a1["failure_kind"], a2["status"]) == ("train_timeout", "valid")
    assert a1["train_seconds"] < 60 and "killed" in a1["failure_detail"]  # killed at limit + grace, not 600 s
