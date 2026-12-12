"""The predict headroom rule (design §4.6; the researcher's decision of 2026-10-09, option A).

A valid proposal is accepted only if, besides the arm's rule, every predict container whose result decides its
acceptance used at most ``accept_predict_headroom`` of its own time limit; one that finishes between that share and the
limit is valid (scored, counted toward K, in every summary) and not accepted. The prompt states the rule in one fixed
line, a blocked proposal shows one fixed outcome text, and no timing value reaches a prompt. The spec field absent or
null means no rule: the live luna pilot's config keeps its spec, its experiment keys and its template version. Which
containers decide under prefix scoring is the researcher's decision of 2026-10-12 (option a): stage A and, for a
proposal the arm's rule would accept, its stage-B completion, each against its own limit (the larger share decides);
not a near-δ rescore of a proposal the rule rejects, the purity container or the CV containers.

Covered here: the rule at, just below and just above the share (rules); the spec field and its refusals (config: on
host-evaluated controls, kept by the researcher's decision of 2026-10-09, under any scoring; a share whose percentage
has more than two decimals) and the rule under every scoring mode for every arm (refused under prefix scoring until
2026-10-12); the live config's specs and keys against the ones its run pinned
(``tests/fixtures/pilot_luna_20261009_specs.json``, copied from that run's meta.json); the experiment key (the
researcher's decision of 2026-10-09: the setting is left out and a spec with the rule is keyed under its base template
version, so it joins the control loops of its cell and shares the key of the same loop without the rule), against
every committed config's key ids before that change (``tests/fixtures/config_keys_b080fc7.json``); the prompt line and
the outcome text, the window, the byte bounds and the template versions; full-scored loops on the fake sandbox (the
share used is the fake's directive), and prefix-scored F1, F0 (the CV wrapper) and F3 (one bit) loops under the
decided reading, the time-out and completion paths unchanged, counting toward K, a resume; the red-team's
timing_in_prompt check; the summary's counts and the flag on a cell whose agent loops differ in the rule
(``loop_summary.headroom_mix``, in the summary and the replay); records without the two new fields, as every earlier
run stores them. The replays (``loop_replay`` against ``tests/reference_replay.py`` on synthetic logs with slow
proposals) are in test_loop_replay.py's scenarios "full-headroom" and "prefix-headroom"; the check that ignoring the
rule would not reproduce their logged paths is here.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import loop_replay as LR
from analysis import loop_summary as LS
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
from harness import config, prompt, records, rules, runner
from harness.evaluator import FakeSandboxEvaluator
from harness.proposer import FIXTURES, ScriptedProposer
from loop_fakes import Crash, LoopKit, config_dict, crash_at, science
import reference_replay as ref
from synthetic_logs import EDIT, TILT, make_spec, simulate, write_run

CONFIGS = REPO_ROOT / "harness" / "configs"
LIVE = json.loads((REPO_ROOT / "tests" / "fixtures" / "pilot_luna_20261009_specs.json").read_text(encoding="utf-8"))
# the live run's stage files (m1-pilot-luna-stage1.txt, -stage2.txt), byte for byte as pilot-luna-20261009 reads them
LIVE_STAGES = {"m1-pilot-luna-stage1.txt": "4834a6e6b072913b27f606043a8fe40801b07b41414528a547dae819fcb528a1",
               "m1-pilot-luna-stage2.txt": "a09628848dee68928ed48181ee3492569614ad2642fdba4d3d9909bb25ebc805"}
LINE_80 = ("- A proposal is accepted only if its predict_proba also stays within 80% of that budget; one that is\n"
           "  slower but finishes counts as a valid proposal and is not accepted.")
TEXT_80 = "valid, not accepted: predict_proba used more than 80% of its time budget"
LOGISTIC = (FIXTURES / "valid_logistic_c.md").read_text(encoding="utf-8")  # C = 0.3: better than the starter on V
SPLINE = (FIXTURES / "valid_spline.md").read_text(encoding="utf-8")  # worse than the starter on V
HW = {"valid": 10, "failed_lines_max": 10, "failure_details_max": 5}
C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}


def _directive(text: str, extra: dict) -> str:
    """The same reply with keys added to its fake-sandbox directive (data the fake reads: §8.8)."""
    head, sep, rest = text.partition("# fake-sandbox: {")
    assert sep
    return head + sep + json.dumps(extra)[1:-1] + ", " + rest


def _fixtures(tmp, replies: list[str]) -> ScriptedProposer:
    d = tmp / "fixtures"
    d.mkdir()
    names = []
    for i, text in enumerate(replies, start=1):
        (d / f"a{i}.md").write_text(text, encoding="utf-8")
        names.append({"file": f"a{i}.md"})
    (d / "s.json").write_text(json.dumps({"replies": names}), encoding="utf-8")
    return ScriptedProposer({"script": "s"}, fixtures=d)


# the rule ---------------------------------------------------------------------------------------------------------
def test_the_rule_at_just_below_and_just_above_the_share():
    assert rules.ACCEPT_BLOCKED_HEADROOM in records.ACCEPT_BLOCKED
    at = rules.predict_fraction(48.0, 60.0)  # the measured seconds over the limit the harness enforced
    assert at == 0.8 and not rules.headroom_blocks(at, 0.8)  # "at most 80%": exactly the share passes
    assert not rules.headroom_blocks(float(np.nextafter(0.8, 0.0)), 0.8)
    assert rules.headroom_blocks(float(np.nextafter(0.8, 1.0)), 0.8)
    assert rules.headroom_blocks(rules.predict_fraction(309.0, 311.6), 0.8)  # luna stage 1: 309 s of 311.6 s
    assert not rules.headroom_blocks(0.99, None)  # no rule
    assert not rules.headroom_blocks(None, 0.8)  # no deciding container finished: its failure decides, not the rule
    for seconds, limit in ((None, 60.0), (1.0, None), (0.0, 0.0), (1.0, -1.0)):  # an empty stage B has no limit
        assert rules.predict_fraction(seconds, limit) is None
    assert rules.predict_headroom_used([None, 0.3, 0.85, None]) == 0.85 and rules.predict_headroom_used([None]) is None


def test_eligibility_and_the_replayed_rule_among_eligible_candidates():
    assert rules.headroom_eligible({"accept_blocked": "predict_headroom"}, None)  # no rule: everything is eligible
    assert not rules.headroom_eligible({"accept_blocked": "predict_headroom", "predict_headroom_used": 0.1}, 0.8)
    assert not rules.headroom_eligible({"accept_blocked": None, "predict_headroom_used": 0.9}, 0.8)  # a scored failure
    assert rules.headroom_eligible({"predict_headroom_used": 0.8}, 0.8) and rules.headroom_eligible({}, 0.8)
    # stage B's logged share (since 2026-10-12): the larger of the two decides; records without it read as before
    assert not rules.headroom_eligible({"predict_headroom_used": 0.3, "stage_b_headroom_used": 0.81}, 0.8)
    assert rules.headroom_eligible({"predict_headroom_used": 0.3, "stage_b_headroom_used": 0.8}, 0.8)
    assert rules.headroom_eligible({"predict_headroom_used": None, "stage_b_headroom_used": None}, 0.8)
    assert not rules.headroom_eligible({"predict_headroom_used": None, "stage_b_headroom_used": 0.9}, 0.8)
    assert rules.headroom_eligible({"predict_headroom_used": 0.5}, 0.8)  # an old record: no stage-B key
    rule = rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    S = lambda v: rules.ScoreSummary(V_ll=v)  # noqa: E731
    cands = [S(0.5), S(0.4), S(0.45), None, S(0.3)]
    assert rules.replay_accepts(cands, rule) == [True, True, False, False, True]
    # #1 blocked: the incumbent stays #0, so #2 is accepted against it
    assert rules.replay_accepts(cands, rule, [True, False, True, True, True]) == [True, False, True, False, True]
    with pytest.raises(ValueError):
        rules.replay_accepts(cands, rule, [True])


# the spec field ---------------------------------------------------------------------------------------------------
def test_the_spec_field_absent_null_or_a_share():
    absent = config.parse_config(config_dict()).loops[0]
    null = config.parse_config(config_dict(accept_predict_headroom=None)).loops[0]
    h80 = config.parse_config(config_dict(accept_predict_headroom=0.8)).loops[0]
    assert absent == null and absent.accept_predict_headroom is None and h80.accept_predict_headroom == 0.8
    assert "accept_predict_headroom" not in absent.to_json() and h80.to_json()["accept_predict_headroom"] == 0.8
    assert config.LoopSpec.from_json(absent.to_json()) == absent and config.LoopSpec.from_json(h80.to_json()) == h80
    assert config.spec_differences(absent.to_json(), h80) == ["accept_predict_headroom"]
    with pytest.raises(config.SpecMismatch, match="accept_predict_headroom"):
        config.check_resume(absent.to_json(), h80)
    assert h80.loop_id == absent.loop_id  # the loop id need not change; the run id does
    # the key (the researcher's decision of 2026-10-09): the setting is left out, as full_scoring is, and a spec with
    # the rule is keyed under its base template version (the one without the rule's texts), so both share one key
    p0 = config.pin(absent, template_version="t" * 64)
    p1 = config.pin(h80, template_version="h" * 64, base_template_version="t" * 64)
    assert config.experiment_key(p1) == config.experiment_key(p0) and config.experiment_key(p1)["template_version"] \
        == "t" * 64 and "accept_predict_headroom" not in config.experiment_key(p1)
    assert "base_template_version" not in p0.to_json() and p1.to_json()["base_template_version"] == "t" * 64
    assert config.LoopSpec.from_json(p1.to_json()) == p1
    # pinned exactly when the rule is set; resume compares both template versions
    more = dict(card_hash="c", delta_headroom=0.1, key_fingerprint="k", limits={}, science_hash="s", host_packages={})
    assert config.pin(p0, **more).is_pinned() and config.pin(p1, **more).is_pinned()
    assert not config.pin(p1, base_template_version=None, **more).is_pinned()
    assert not config.pin(p0, base_template_version="t" * 64, **more).is_pinned()
    with pytest.raises(config.SpecMismatch, match="base_template_version"):
        config.check_resume(p1.to_json(), config.pin(p1, base_template_version="u" * 64))
    with pytest.raises(config.SpecMismatch, match="template_version"):
        config.check_resume(p1.to_json(), config.pin(p1, template_version="v" * 64))
    for bad in (0, 0.0, 1, 1.0, 1.5, -0.2, "0.8", True, float("nan"), float("inf")):
        with pytest.raises(config.ConfigError, match="accept_predict_headroom"):
            config.parse_config(config_dict(accept_predict_headroom=bad))
    groups = config.parse_config(config_dict(groups=[{"experiment": "m1-a"}, {
        "experiment": "m1-b", "n_val": [2000], "accept_predict_headroom": 0.9}]))
    assert [s.accept_predict_headroom for s in groups.loops] == [None, 0.9]


def test_host_controls_are_refused_the_rule():
    """§4.6 / the controls: host-evaluated controls predict in a host worker under a per-row limit without the
    container overhead, not in the predict container the rule was decided for; the rule on them stays refused (the
    researcher's decision of 2026-10-09 keeps their host evaluation unchanged and joins them with the loops under the
    rule through the experiment key, tested below). The refusal is the evaluation's, not the scoring's: a control is
    refused the rule whether it is prefix-scored (its default) or full-scored, and nothing else is refused (prefix
    scoring runs the rule since the researcher's decision of 2026-10-12). Sandbox proposers (llm, scripted) run it
    under either scoring."""
    c3r = {"label": "c3r", "kind": "c3-random"}
    for fs in ({"default": "near_delta"}, {"controls": "all", "default": "near_delta"}):
        ctrl = config.parse_config(config_dict(proposer=c3r, full_scoring=fs, accept_predict_headroom=0.8)).loops[0]
        assert ctrl.full_scoring == fs.get("controls", "near_delta") and ctrl.proposer.eval_mode == "host"
        assert ctrl.not_implemented() == ["accept_predict_headroom=0.8 on a host-evaluated control"]
        with pytest.raises(runner.RunRefused, match="host-evaluated control"):
            runner.refuse_unsupported([ctrl], fake_sandbox=True)
    scripted = config.parse_config(config_dict(accept_predict_headroom=0.8)).loops[0]
    assert scripted.full_scoring == "all" and scripted.not_implemented() == []
    assert config.parse_config(config_dict(proposer=c3r)).loops[0].not_implemented() == []


def test_every_scoring_mode_runs_the_rule_on_every_arm():
    """§4.6, the researcher's decision of 2026-10-12 (option a): the rule runs under prefix scoring as under full
    scoring, for every arm (F0 and F3 are prefix-scored by default; F1 if G1 chooses it), with stage A and a
    would-be-accepted proposal's stage-B completion deciding (the loop tests below). Until then the runner and the loop
    refused it there (``config.HEADROOM_FULL_SCORING``, now gone). Without the rule every mode runs as before."""
    assert not hasattr(config, "HEADROOM_FULL_SCORING")
    for fs in config.FULL_SCORING:
        for arm in rules.ARMS:
            s = config.parse_config(config_dict(arms=[arm], full_scoring={"default": fs},
                                                accept_predict_headroom=0.8)).loops[0]
            assert (s.full_scoring, s.accept_predict_headroom, s.not_implemented()) == (fs, 0.8, [])
            runner.refuse_unsupported([s], fake_sandbox=True)  # not refused
            assert config.parse_config(config_dict(arms=[arm], full_scoring={"default": fs})).loops[0] \
                .not_implemented() == []
    # the default scoring: F1 full, F0 and F3 prefix; each runs the rule
    d = config.parse_config(config_dict(arms=list(rules.ARMS), accept_predict_headroom=0.8))
    assert {(s.arm, s.full_scoring) for s in d.loops} == {("F1", "all"), ("F0", "near_delta"), ("F3", "near_delta")}
    assert [s.not_implemented() for s in d.loops] == [[]] * 3
    runner.refuse_unsupported(list(d.loops), fake_sandbox=True)


def test_the_share_renders_as_a_short_percentage():
    """§4.6: the share's percentage goes into the rule's line and the blocked text, so a share whose percentage has
    more than ``HEADROOM_MAX_DECIMALS`` decimals is refused (a float such as 0.1 + 0.7 would render as
    79.99999999999999% and push the window line past LINE_MAX_BYTES); at the widest allowed percentages the line stays
    within TEXT_WIDTH and a blocked proposal's window line, with the longest summary and attempt index, is not cut."""
    for bad in (0.8333333333333334, 0.1 + 0.7, 0.12345, 0.00001, 0.99999):
        with pytest.raises(config.ConfigError, match="accept_predict_headroom.*decimals"):
            config.parse_config(config_dict(accept_predict_headroom=bad))
    for good, pct in ((0.8, "80"), (0.825, "82.5"), (0.1234, "12.34"), (0.9999, "99.99"), (0.0001, "0.01"),
                      (0.0995, "9.95")):
        assert config.parse_config(config_dict(accept_predict_headroom=good)).loops[0].accept_predict_headroom == good
        assert prompt.headroom_percent(good) == pct
        line, text = prompt.headroom_line(good), prompt.blocked_text(good)
        assert all(len(x) <= prompt.TEXT_WIDTH for x in line.split("\n")), good
        longest = prompt.shown_blocked(9_999_999, "é" * prompt.SUMMARY_MAX_CHARS, good)["line"]
        assert prompt.utf8_len("é" * prompt.SUMMARY_MAX_CHARS) == prompt.SUMMARY_MAX_BYTES
        assert prompt.utf8_len(longest) <= prompt.LINE_MAX_BYTES and longest.endswith(" | " + text), good


# the live config: pilot-luna-20261009 (stage 1 running without the rule) ------------------------------------------
class _LiveData:
    """In place of the runner's card data: the card hashes and δ terms the live run pinned."""
    key = b"not-the-master-key"

    def __init__(self, loops: dict):
        self.cards = {s["instance_id"]: s["card_hash"] for s in loops.values()}
        self.deltas = {s["instance_id"]: s["delta_headroom"] for s in loops.values()}

    def instance(self, iid):
        return SimpleNamespace(card_hash=lambda: self.cards[iid])

    def delta_headroom(self, iid, card_hash):
        assert card_hash == self.cards[iid]
        return self.deltas[iid]


def test_the_live_pilot_config_keeps_its_spec_and_experiment_key(monkeypatch):
    """m1-pilot-luna.json and its stage files are byte for byte the ones pilot-luna-20261009 runs from; pinned by the
    runner's own ``pin_specs`` with this code (the card hashes, δ terms, key fingerprint and host packages are the
    run's own, stood in), every spec is the one the run stored and every experiment key id the one it recorded, with
    the template version unchanged. The one difference is the science hash: this change touches loop.py, rules.py and
    prompt.py, so the live run's started loops cannot be resumed under this code (it finishes stage 1 on the code it
    started with). Its unstarted loops (stages 2 and 3) would start under this code without a refusal, since only a
    loop's own spec.json is checked; the runbook says never to run them."""
    raw = (CONFIGS / "m1-pilot-luna.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == LIVE["config_sha256"]
    for name, digest in LIVE_STAGES.items():
        assert hashlib.sha256((CONFIGS / name).read_bytes()).hexdigest() == digest, name
    cfg = config.load_config(CONFIGS / "m1-pilot-luna.json")
    assert cfg.sha256 == LIVE["config_sha256"] and sorted(cfg.loop_ids()) == sorted(LIVE["loops"])
    assert {s.accept_predict_headroom for s in cfg.loops} == {None}
    assert prompt.TEMPLATE_VERSION == prompt.spec_template_version(None) == LIVE["template_version"]
    one = next(iter(LIVE["loops"].values()))
    monkeypatch.setattr(runner, "fingerprint", lambda key: one["key_fingerprint"])
    monkeypatch.setattr(config, "host_package_versions", lambda: dict(one["host_packages"]))
    pinned, _ = runner.pin_specs(list(cfg.loops), _LiveData(LIVE["loops"]))
    assert {s.science_hash for s in pinned} == {config.science_hash("llm")} != {LIVE["science_hash_llm"]}
    for s in pinned:
        stored = dict(LIVE["loops"][s.loop_id])
        key_id = stored.pop("experiment_key_id")
        assert config.experiment_key_id(s) == key_id, s.loop_id
        assert config.spec_differences(stored, s) == ["science_hash"], s.loop_id
        assert s.to_json() == {**stored, "science_hash": s.science_hash}
        assert "accept_predict_headroom" not in s.to_json()


def test_the_restarted_pilot_differs_from_the_live_one_only_by_the_rule(monkeypatch):
    """The restarted pilot's specs pin the headroom template version and the rule, and record the live run's template
    version as their base; their experiment keys are the live run's (the researcher's decision of 2026-10-09: the
    setting and its prompt line do not split a cell), so a summary or replay of both runs joins them, flags the cells
    whose agent loops differ in the rule (``loop_summary.headroom_mix``) and lists their keys as duplicates."""
    one = next(iter(LIVE["loops"].values()))
    monkeypatch.setattr(runner, "fingerprint", lambda key: one["key_fingerprint"])
    monkeypatch.setattr(config, "host_package_versions", lambda: dict(one["host_packages"]))
    pinned, _ = runner.pin_specs(list(config.load_config(CONFIGS / "m1-pilot-luna-h80.json").loops),
                                 _LiveData(LIVE["loops"]))
    assert {s.template_version for s in pinned} == {prompt.HEADROOM_TEMPLATE_VERSION} != {prompt.TEMPLATE_VERSION}
    assert {s.base_template_version for s in pinned} == {LIVE["template_version"]} == {prompt.TEMPLATE_VERSION}
    for s in pinned:
        stored = dict(LIVE["loops"][s.loop_id])
        assert config.experiment_key_id(s) == stored.pop("experiment_key_id")  # the live run's key: joined, flagged
        assert config.spec_differences(stored, s) == ["accept_predict_headroom", "base_template_version",
                                                      "science_hash", "template_version"]
        assert s.is_pinned() and s.not_implemented() == []


def _pin_all(name: str, versions: dict | None = None) -> list[config.LoopSpec]:
    """A committed config's specs pinned by the runner's ``pin_specs`` (stand-in card data: the card hash, δ term and
    key fingerprint are not in the key), with ``versions`` (the fixture's) in place of this code's template versions."""
    data = SimpleNamespace(key=b"stand-in", instance=lambda iid: SimpleNamespace(card_hash=lambda: "c" * 64),
                           delta_headroom=lambda iid, card_hash: 0.001)
    pinned, _ = runner.pin_specs(list(config.load_config(CONFIGS / name).loops), data)
    if versions is None:
        return pinned
    rule = lambda s: s.accept_predict_headroom is not None  # noqa: E731
    return [config.pin(s, template_version=versions["headroom_template_version" if rule(s) else "template_version"],
                       base_template_version=versions["template_version"] if rule(s) else None) for s in pinned]


KEYS_B080FC7 = json.loads((REPO_ROOT / "tests" / "fixtures" / "config_keys_b080fc7.json").read_text(encoding="utf-8"))


def test_every_committed_config_keeps_its_experiment_keys():
    """The key change of 2026-10-09 (the researcher's decision: the predict headroom rule is left out of the key, and
    its prompt line's template version does not split a cell) keeps every key of a loop without the rule, and gives a
    loop with the rule the key of the same loop without it. Against the key ids every committed config's loops had at
    b080fc7, before the change (``tests/fixtures/config_keys_b080fc7.json``; pinned with that commit's template
    versions, which the fixture records): every config without the rule then and now keeps its keys; m1-smoke2.json
    and m1-frontier.json, which get the rule on 2026-10-09, keep theirs too; and m1-pilot-luna-h80.json's loops, keyed apart at b080fc7, now have the keys of m1-pilot-luna.json's
    same loops (the live run's, as the previous test checks against its pinned specs). The fixture's configs are
    checked, not the folder's: a config added later has no key before the change to keep."""
    fx = KEYS_B080FC7
    missing = sorted(name for name in fx["configs"] if not (CONFIGS / name).is_file())
    assert not missing, f"configs of the fixture no longer committed: {missing}"
    got_rule = {"m1-smoke2.json", "m1-frontier.json"}  # set on 2026-10-09, after b080fc7
    for name, before in fx["configs"].items():
        specs = _pin_all(name, fx)
        assert sorted(s.loop_id for s in specs) == sorted(before["keys"]), name
        rule = {s.accept_predict_headroom for s in specs}
        assert rule == ({0.8} if name in got_rule | {"m1-pilot-luna-h80.json"} else {None}), name
        keys = {s.loop_id: config.experiment_key_id(s) for s in specs}
        if name == "m1-pilot-luna-h80.json":
            assert before["accept_predict_headroom"] == ["0.8"]
            assert keys == fx["configs"]["m1-pilot-luna.json"]["keys"]  # the cells of the loops without the rule
            assert not set(keys.values()) & set(before["keys"].values())  # keyed apart before the change
        else:
            assert before["accept_predict_headroom"] == ["None"]
            assert keys == before["keys"], name


def test_the_runners_own_pinning_gives_the_committed_configs_the_same_keys():
    """As the previous test, with this code's own template versions (the runner's pinning, as a run pins them). It
    needs the fixture's template versions to be this code's: a later change to the prompt's parts gives every spec a
    new template version and so a new key by design, and then only the previous test (pinned with the fixture's
    versions) still applies."""
    fx = KEYS_B080FC7
    if (fx["template_version"], fx["headroom_template_version"]) != (prompt.TEMPLATE_VERSION,
                                                                      prompt.HEADROOM_TEMPLATE_VERSION):
        pytest.skip("the prompt's template versions changed after b080fc7: every key changes with them by design")
    for name in fx["configs"]:
        want = fx["configs"]["m1-pilot-luna.json" if name == "m1-pilot-luna-h80.json" else name]["keys"]
        assert {s.loop_id: config.experiment_key_id(s) for s in _pin_all(name)} == want, name


def test_a_loop_with_the_rule_joins_the_controls_of_its_cell_and_the_loop_without_it():
    """The researcher's decision of 2026-10-09 (item 3): a loop with the rule and a control loop of the same cell join
    under ``config.experiment_key``. The key holds the proposer, so their key ids differ by the proposer alone: they
    share the cell (the key without the proposer, ``loop_summary.loop_keys``' ``cell_id``), the join of the paired
    calibration and of A_K(agent) − A_K(C5). A loop with the rule and the same loop without it share the whole key, as
    loops differing only in ``full_scoring`` do; ``headroom_mix`` flags such cells (the next tests). The controls'
    host evaluation is unchanged: the rule stays refused on them."""
    h80 = {s.loop_id: s for s in _pin_all("m1-pilot-luna-h80.json")}
    luna = {s.loop_id: s for s in _pin_all("m1-pilot-luna.json")}
    ctrl = _pin_all("m1-controls.json")
    assert {s.accept_predict_headroom for s in ctrl} == {None} and all(
        "host-evaluated control" in " ".join(replace(s, accept_predict_headroom=0.8).not_implemented())
        for s in ctrl)
    cells = lambda specs: {LS.loop_keys(s.to_json())["cell_id"] for s in specs}  # noqa: E731
    pilot_cells = cells(s for s in h80.values() if s.experiment == "m1-pilot")
    assert len(pilot_cells) == 24 and cells(ctrl) == pilot_cells  # every control cell is a restarted-pilot cell
    for name in ("m1-smoke2.json", "m1-frontier.json"):  # the rule since 2026-10-09: the same cells
        assert cells(_pin_all(name)) <= pilot_cells, name
    c5 = next(s for s in ctrl if s.proposer.label == "c5" and (s.instance_id, s.draw, s.n_val) == ("pool-000", 0, 200))
    agent = h80["pilot-pool-000-d0-n200-F1-D1-K100-luna-flex"]
    ka, kc = config.experiment_key(agent), config.experiment_key(c5)
    assert {k: v for k, v in ka.items() if k != "proposer"} == {k: v for k, v in kc.items() if k != "proposer"}
    assert LS.loop_keys(agent.to_json())["cell_id"] == LS.loop_keys(c5.to_json())["cell_id"]
    assert ka["proposer"] != kc["proposer"] and config.experiment_key_id(agent) != config.experiment_key_id(c5)
    assert agent.full_scoring == "all" and c5.full_scoring == "near_delta"  # recorded, not keyed, as before
    assert agent.template_version != c5.template_version == agent.base_template_version == prompt.TEMPLATE_VERSION
    same = luna[agent.loop_id]
    assert same.accept_predict_headroom is None and config.experiment_key_id(same) == config.experiment_key_id(agent)


# the prompt -------------------------------------------------------------------------------------------------------
def _settings(**kw) -> prompt.PromptSettings:
    base = dict(arm="F1", disclosure="D1", K=100, n_val=2000, failures_count_toward_K=False, epilogue=True,
                code_max_bytes=50_000, train_seconds=300.0,
                predict_time={"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}, history_window=HW,
                failure_display="lines_and_details", feedback_digits=4, accept_precision="full", f3_eta_mult=1.0)
    base.update(kw)
    return prompt.PromptSettings(**base)


@pytest.fixture(scope="module")
def cards():
    out = []
    for path in sorted((REPO_ROOT / "instances").glob("*.json")):
        inst = Instance.from_card(json.loads(path.read_text(encoding="utf-8")))
        s = inst.sample(3000, rng(PUBLIC_TEST_KEY, "tests", "prompt", inst.instance_id))
        out.append((inst, s.X, s.y))
    return out


def test_the_line_and_the_outcome_text():
    assert prompt.headroom_line(0.8) == LINE_80 and prompt.blocked_text(0.8) == TEXT_80
    assert prompt.headroom_line(None) == ""
    for share, shown in ((0.8, "80"), (0.825, "82.5"), (0.85, "85"), (0.9, "90"), (0.5, "50"), (0.123, "12.3"),
                         (0.75, "75")):
        assert prompt.headroom_percent(share) == shown, share
    for text in (LINE_80, TEXT_80, prompt.HEADROOM_LINE, prompt.BLOCKED_TEXT):
        assert prompt.leaks(text) == [] and all(len(x) <= prompt.TEXT_WIDTH for x in text.split("\n"))
    assert not any(f in LINE_80 + TEXT_80 for f in prompt.TIMING_FIELDS)
    assert "predict_timeout_s" in prompt.TIMING_FIELDS and "predict_headroom_used" in prompt.TIMING_FIELDS
    assert "stage_b_headroom_used" in prompt.TIMING_FIELDS  # stage B's share never reaches a prompt either


def test_the_line_is_rendered_only_when_set_right_after_the_speed_line(cards):
    n = 0
    for inst, X, y in cards:
        summary = prompt.data_summary(X, y, inst.n_classes)
        for arm in rules.ARMS:
            for disc in ("D1", "D2") + (("D0",) if arm == "F1" else ()):
                s = _settings(arm=arm, disclosure=disc, K=300, n_val=20_000)
                without = prompt.render_system(s, X.shape[1], inst.n_classes, summary)
                same = prompt.render_system(replace(s, accept_predict_headroom=None), X.shape[1], inst.n_classes,
                                            summary)
                with_ = prompt.render_system(replace(s, accept_predict_headroom=0.8), X.shape[1], inst.n_classes,
                                             summary)
                assert same == without and "accepted only if its predict_proba" not in without
                assert with_ == without.replace(prompt.SPEED_LINE, prompt.SPEED_LINE + "\n" + LINE_80)
                assert with_.count(LINE_80) == 1 and with_.count(prompt.SPEED_LINE) == 1
                after = with_[with_.index(prompt.SPEED_LINE) + len(prompt.SPEED_LINE):]
                assert after.startswith("\n" + LINE_80 + "\n- A proposal that exceeds a limit")
                assert prompt.utf8_len(with_) <= prompt.SYSTEM_MAX_BYTES  # the widest card at K = 300, n = 20,000
                assert disc == "D2" or prompt.leaks(with_) == []  # D2 discloses the data's origin by design
                n += 1
    assert n == 12 * 7


def _start() -> dict:
    return {"a": 0, "status": "valid", "accepted": True, "V_ll": 0.5, "cv_ll": None,
            "shown_text": prompt.shown_starter(", validation log-loss 0.5000")}


def _valid(a, V=0.5, accepted=False, summary="a change") -> dict:
    text = rules.FEEDBACK_TEXTS["F1"]["accepted" if accepted else "rejected"].format(v=rules.fmt(V))
    return {"a": a, "status": "valid", "accepted": accepted, "V_ll": V, "shown_text": prompt.shown_valid(a, summary,
                                                                                                         text)}


def _blocked(a, summary="a slow ensemble") -> dict:
    return {"a": a, "status": "valid", "accepted": False, "V_ll": 0.123456, "would_accept": True,
            "accept_blocked": "predict_headroom", "predict_seconds": 306.123, "predict_timeout_s": 311.6,
            "predict_headroom_used": 0.982423, "feedback_value": None, "feedback_text": TEXT_80,
            "shown_text": prompt.shown_blocked(a, summary, 0.8)}


def test_the_window_shows_a_blocked_proposal_with_the_fixed_text_and_no_timing_value():
    failed, _ = prompt.shown_failed(3, "too slow", "predict", "predict_timeout")
    recs = [_start(), _valid(1, 0.45, accepted=True), _blocked(2), {"a": 3, "status": "failed", "accepted": False,
                                                                   "shown_text": failed}, _valid(4, 0.47)]
    for r in recs:
        r.update({f: 987.654 for f in prompt.TIMING_FIELDS if f not in r})
    w = prompt.window(recs, HW, "lines_and_details")
    assert "#2 | a slow ensemble | " + TEXT_80 in w.lines and w.valid_shown == 3 and w.failed_shown == 1
    assert "#3 | too slow | failed: predict_proba ran out of time" in w.lines and w.details == []
    p = prompt.build(_settings(accept_predict_headroom=0.8), "system", recs, recs[1], "x = 1\n", 3)
    text = json.dumps(p.messages)
    assert not any(f in text for f in prompt.TIMING_FIELDS)
    for planted in ("987", "306.1", "311.6", "0.9824", "98.24", "0.1235"):  # its seconds, limit, share and V
        assert planted not in text, planted
    assert p.n_bytes <= prompt.max_prompt_bytes(50_000, HW, 4)
    # the window line of a blocked proposal is capped like any other, so the prompt bound is unchanged
    long = prompt.shown_blocked(9_999_999, "é" * 100, 0.8)["line"]
    assert prompt.utf8_len(long) <= prompt.LINE_MAX_BYTES and prompt.max_prompt_bytes(50_000, HW, 4) <= \
        prompt.PROMPT_MAX_BYTES


def test_the_template_versions():
    """A spec without the rule pins the template version before 2026-10-09 (its prompts are unchanged); a spec with it
    pins one that also covers the rule's two texts, and changes when either changes."""
    assert prompt.TEMPLATE_VERSION == prompt.template_version() == LIVE["template_version"]
    assert prompt.HEADROOM_TEMPLATE_VERSION == prompt.template_version(headroom_rule=True) != prompt.TEMPLATE_VERSION
    assert prompt.spec_template_version(None) == prompt.TEMPLATE_VERSION
    assert prompt.spec_template_version(0.8) == prompt.spec_template_version(0.9) == prompt.HEADROOM_TEMPLATE_VERSION
    parts = prompt.template_parts(headroom_rule=True)
    assert (parts.pop("headroom"), parts.pop("blocked")) == (prompt.HEADROOM_LINE, prompt.BLOCKED_TEXT)
    assert parts == prompt.template_parts()


def test_the_template_version_changes_with_the_rule_texts(monkeypatch):
    for name in ("HEADROOM_LINE", "BLOCKED_TEXT"):
        with monkeypatch.context() as m:
            m.setattr(prompt, name, getattr(prompt, name) + " ")
            assert prompt.template_version(headroom_rule=True) != prompt.HEADROOM_TEMPLATE_VERSION, name
            assert prompt.template_version() == prompt.TEMPLATE_VERSION, name


def test_the_red_team_timing_check_covers_the_rule(loop_data):
    """§9.2 timing_in_prompt, extended for §4.6: with the rule's line and a blocked proposal's text in the prompt,
    no timing field name or planted value (its seconds, limit or share) appears."""
    from harness.redteam import attacks
    from harness.redteam import run as rt

    X, _, _ = loop_data.private(loop_data.instance("test-binary"))
    dd = SimpleNamespace(train=SimpleNamespace(X=X[:300], y=(X[:300, 0] > 0).astype(np.int64)), n_classes=2)
    out = rt._check_timing_in_prompt(dd)
    assert out["passed"], out
    assert "timing_in_prompt" in attacks.EXPECTED["harness"]


# loops on the fake sandbox ------------------------------------------------------------------------------------------
def _request(kit, a: int) -> dict:
    return json.loads((kit.loop_dir() / "attempts" / f"a{a:04d}" / "request.json").read_text(encoding="utf-8"))


def test_a_full_scored_loop_at_below_and_above_the_share(tmp_path, loop_data):
    """F1 full scoring: the one full-stream container decides. 81% of the limit: valid, not accepted, counted toward
    K, shown with the fixed text; exactly 80%: accepted; just below: the arm's rule decides; a time-out is the failure
    it always was."""
    replies = [_directive(LOGISTIC, {"predict_fraction": 0.81}),  # a1: blocked (would be accepted)
               _directive(LOGISTIC, {"predict_fraction": 0.8}),  # a2: at the share: accepted
               _directive(SPLINE, {"predict": "timeout"}),  # a3: predict_timeout, as before
               _directive(SPLINE, {"predict_fraction": 0.7999999})]  # a4: below: the arm's rule (rejects)
    kit = LoopKit(tmp_path, loop_data, {"K": 3, "max_attempts": 6, "accept_predict_headroom": 0.8})
    info = kit.loop(_fixtures(tmp_path, replies)).run()
    r = kit.records()
    assert (info["exit_reason"], info["attempts"], info["valid"], info["K_reached"]) == ("done", 4, 3, 3)
    a1, a2, a3, a4 = r[1:5]
    assert (a1["status"], a1["would_accept"], a1["accepted"], a1["accept_blocked"]) == \
        ("valid", True, False, "predict_headroom")
    assert a1["predict_headroom_used"] == pytest.approx(0.81) and a1["predict_seconds"] == pytest.approx(0.81 * 60)
    assert (a1["t"], a1["k"], a1["incumbent_after"]) == (1, 1, 0)  # counted toward K; the incumbent stays #0
    assert a1["feedback_value"] is None and a1["feedback_text"] == TEXT_80 and a1["V_ll"] is not None
    assert a1["shown_text"] == {"line": f"#1 | {a1['summary']} | {TEXT_80}", "details": None}
    assert a1["artifact_path"] is None and not (kit.loop_dir() / "incumbent-a0001.npz").exists()
    assert a1["label"] is not None and a1["purity_checked"]  # scored and purity-checked like any would-be winner
    assert (a2["accepted"], a2["accept_blocked"], a2["predict_headroom_used"]) == (True, None, 0.8)
    assert a2["V_ll"] == a1["V_ll"] and a2["incumbent_after"] == 2
    assert (a3["status"], a3["failure_kind"], a3["accept_blocked"], a3["predict_headroom_used"]) == \
        ("failed", "predict_timeout", None, None)
    assert "failed: predict_proba ran out of time" in a3["shown_text"]["line"]
    assert a4["accept_blocked"] is None and a4["accepted"] == a4["would_accept"] is False
    # the prompts: the rule's line in every system message, the blocked line in the next windows, no timing value
    for a in (1, 2, 3, 4):
        sysm, user = (m["content"] for m in _request(kit, a)["messages"])
        assert sysm.count(LINE_80) == 1
        assert (f"#1 | {a1['summary']} | {TEXT_80}" in user) == (a > 1)
        assert not any(f in json.dumps(_request(kit, a)["messages"]) for f in prompt.TIMING_FIELDS)
    assert kit.spec.template_version == prompt.HEADROOM_TEMPLATE_VERSION


def test_without_the_rule_the_same_loop_accepts_as_before(tmp_path, loop_data):
    replies = [_directive(LOGISTIC, {"predict_fraction": 0.99})]
    kit = LoopKit(tmp_path, loop_data, {"K": 1})
    kit.loop(_fixtures(tmp_path, replies)).run()
    a1 = kit.records()[1]
    assert (a1["accepted"], a1["accept_blocked"]) == (True, None) and a1["predict_headroom_used"] == pytest.approx(0.99)
    assert "accepted only if" not in _request(kit, 1)["messages"][0]["content"]
    assert kit.spec.template_version == prompt.TEMPLATE_VERSION and "accept_predict_headroom" not in kit.spec.to_json()


def test_blocked_proposals_count_toward_K_under_either_reading(tmp_path, loop_data):
    slow = _directive(LOGISTIC, {"predict_fraction": 0.9})
    for fails in (False, True):
        kit = LoopKit(tmp_path / str(fails), loop_data, {"K": 2, "max_attempts": 4, "accept_predict_headroom": 0.8,
                                                         "failures_count_toward_K": fails})
        info = kit.loop(_fixtures(tmp_path / str(fails), [slow, slow])).run()
        r = kit.records()
        assert (info["exit_reason"], info["attempts"], info["K_reached"]) == ("done", 2, 2)
        assert [x["accept_blocked"] for x in r[1:]] == ["predict_headroom"] * 2 and info["accepted"] == 0
        assert info["final_incumbent"] == 0 and "Budget: 1 of 2 proposals used." in \
            _request(kit, 2)["messages"][1]["content"]


PREFIX = {"full_scoring": {"default": "near_delta"}, "shadow_R": 10, "accept_predict_headroom": 0.8}


def test_a_prefix_scored_loop_counts_stage_a_and_the_completion(tmp_path, loop_data, monkeypatch):
    """The researcher's decision of 2026-10-12 (option a), on an F1-arm loop under prefix scoring (whether F1 is
    prefix-scored in M2 is G1's): stage A decides, and for a would-be-accepted proposal its stage-B completion too
    (the near-δ rescore is that completion when it ran first); a near-δ rescore of a rejected proposal does not decide
    its acceptance, and its time-out leaves the label unresolved without failing the proposal. A completion that times
    out is the completion failure it always was. Since the researcher's approval of 2026-10-12 every stage-B
    prediction that finished logs its share (``stage_b_headroom_used``): a replay that would accept the rejected
    proposal holds it to its rescore, as the online rule would have; a stage B that failed logs none."""
    monkeypatch.setattr(rules, "near_delta", lambda *a, **k: True)  # every proposal is rescored on stage B at once
    replies = [_directive(LOGISTIC, {"predict": {"B": "timeout"}}),  # a1: completion time-out (failed)
               _directive(LOGISTIC, {"predict_fraction": {"A": 0.81}}),  # a2: stage A over: blocked
               _directive(LOGISTIC, {"predict_fraction": {"B": 0.81}}),  # a3: its completion over: blocked
               _directive(LOGISTIC, {"predict_fraction": {"A": 0.8, "B": 0.79}}),  # a4: within: accepted
               _directive(SPLINE, {"predict_fraction": {"B": 0.95}}),  # a5: rejected; its rescore does not decide
               _directive(SPLINE, {"predict": {"B": "timeout"}})]  # a6: rejected; its rescore times out: unresolved
    kit = LoopKit(tmp_path, loop_data, {"K": 5, "max_attempts": 8, **PREFIX})
    assert kit.spec.arm == "F1" and kit.spec.not_implemented() == []  # not refused (it was until 2026-10-12)
    info = kit.loop(_fixtures(tmp_path, replies)).run()
    r = kit.records()
    assert kit.spec.full_scoring == "near_delta" and info["exit_reason"] == "done" and info["attempts"] == 6
    a1, a2, a3, a4, a5, a6 = r[1:7]
    assert (a1["status"], a1["failure_kind"], a1["failed_at"], a1["accept_blocked"]) == \
        ("failed", "predict_timeout", "completion", None)
    for x in (a2, a3):
        assert (x["status"], x["would_accept"], x["accepted"], x["accept_blocked"], x["incumbent_after"]) == \
            ("valid", True, False, "predict_headroom", 0), x["a"]
        assert x["predict_headroom_used"] == pytest.approx(0.81) and x["dT_full"] is not None  # completed, as before
        assert x["shown_text"]["line"].endswith(TEXT_80)
    assert (a4["accepted"], a4["accept_blocked"], a4["predict_headroom_used"]) == (True, None, 0.8)
    assert a5["would_accept"] is False and a5["accept_blocked"] is None and a5["label_rows"] == loop_data.layout.priv
    assert a5["predict_headroom_used"] < 0.5  # stage A only: the rescore's 95% is not counted online
    assert a5["stage_b_headroom_used"] == pytest.approx(0.95)  # but logged, for the replays
    assert not rules.headroom_eligible(a5, 0.8) and rules.headroom_eligible(a5, 0.96)  # a replay holds it to that share
    for x in (a2, a3):  # a would-be-accepted proposal's completion: the same share the online rule counted
        assert x["stage_b_headroom_used"] is not None and x["stage_b_headroom_used"] <= x["predict_headroom_used"]
    assert a4["stage_b_headroom_used"] == pytest.approx(0.79) and rules.headroom_eligible(a4, 0.8)
    assert a1["stage_b_headroom_used"] is None and a6["stage_b_headroom_used"] is None  # stage B failed: no share
    # a near-δ rescore of a rejected proposal that times out neither fails it nor counts: its label stays unresolved
    assert (a6["status"], a6["would_accept"], a6["accepted"], a6["accept_blocked"], a6["failure_kind"]) == \
        ("valid", False, False, None, None)
    assert a6["label_status"] == "unresolved" and a6["predict_headroom_used"] < 0.5


class _Measured(FakeSandboxEvaluator):
    """The fake sandbox, reporting every successful CV and purity container at ``checks_share`` of its own time limit
    (the containers §4.6 does not count) and recording, per attempt, the share of its own limit each successful
    container used (``of(a)``: the stage-A and stage-B predicts, "cv" and "purity")."""

    def __init__(self, checks_share: float = 0.95):
        super().__init__("test")
        self.checks_share = checks_share
        self.shares: list[tuple[int, str, float | None]] = []

    def _log(self, h, name: str, r):
        if r.status == "ok":
            self.shares.append((h.job.a, name, rules.predict_fraction(r.seconds, r.timeout_s)))
        return r

    def _slow(self, h, name: str, r):
        if r.status == "ok":
            r = replace(r, seconds=self.checks_share * r.timeout_s)
        return self._log(h, name, r)

    def predict(self, h, stage, m):
        return self._log(h, stage, super().predict(h, stage, m))

    def cv(self, h, folds):
        return self._slow(h, "cv", super().cv(h, folds))

    def purity(self, h, stage, m, positions, reference, **kw):
        return self._slow(h, "purity", super().purity(h, stage, m, positions, reference, **kw))

    def of(self, a: int) -> dict:
        out: dict = {}
        for at, name, share in self.shares:
            if at == a:
                assert name not in out, (a, name)  # one container of each per attempt (no retries here)
                out[name] = share
        return out


# F0 on the fake: a logistic regression's training 5-fold CV log-loss at C = 0.9 is below the starter's (C = 1), and at
# C = 0.6 above it (checked in the test), so the CV rule accepts the first and rejects the second against the starter
F0_BETTER = LOGISTIC.replace('"C": 0.3', '"C": 0.9')
F0_WORSE = LOGISTIC.replace('"C": 0.3', '"C": 0.6')


@pytest.mark.parametrize("near", [False, True], ids=["completion", "near-delta-rescore"])
def test_an_f0_loop_under_prefix_scoring_counts_stage_a_and_the_completion_not_the_cv(tmp_path, loop_data,
                                                                                     monkeypatch, near):
    """F0 (the training-CV wrapper; accepted on the CV log-loss) under prefix scoring, its default, with the rule: the
    researcher's decision of 2026-10-12 (option a). Stage A decides, and for a proposal the CV rule would accept, its
    stage-B completion too, each against its own limit; a proposal can be blocked by its completion's share alone. The
    CV container and the purity container do not count, even at 95% of their own limits (checks of their own, whose
    time-out already fails the proposal). F0 is the arm where the stage-B rescore's trigger (near δ on the prefix T)
    and acceptance (the CV score) can disagree, so the loop runs twice. ``near`` False: no proposal is near δ, and a
    proposal the CV rule rejects is never completed. ``near`` True: every proposal is near δ, so its stage-B rescore
    runs at once; for a proposal the CV rule would accept that rescore is its completion and counts, and for one the CV
    rule rejects it decides the label, not the acceptance, so its 95% is not counted. Either way the rejected
    proposal's logged share is stage A's."""
    assert F0_BETTER != LOGISTIC and F0_WORSE != LOGISTIC
    if near:
        monkeypatch.setattr(rules, "near_delta", lambda *a, **k: True)  # every proposal is rescored on stage B at once
    ev = _Measured(checks_share=0.95)
    replies = [_directive(F0_BETTER, {"predict_fraction": {"A": 0.81}}),  # a1: stage A over: blocked
               _directive(F0_BETTER, {"predict_fraction": {"B": 0.81}}),  # a2: blocked by its completion's share only
               _directive(F0_WORSE, {"predict_fraction": {"A": 0.5, "B": 0.95}}),  # a3: rejected on CV
               _directive(F0_BETTER, {"predict_fraction": {"A": 0.8, "B": 0.79}})]  # a4: within: accepted
    kit = LoopKit(tmp_path, loop_data, {"arms": ["F0"], "K": 4, "max_attempts": 6, "shadow_R": 10,
                                        "accept_predict_headroom": 0.8}, evaluator=ev)
    assert (kit.spec.arm, kit.spec.full_scoring, kit.spec.not_implemented()) == ("F0", "near_delta", [])
    info = kit.loop(_fixtures(tmp_path, replies)).run()
    r = kit.records()
    assert (info["exit_reason"], info["attempts"], info["valid"], info["accepted"]) == ("done", 4, 4, 1)
    start, a1, a2, a3, a4 = r[:5]
    assert all(x["near_delta"] is near for x in (a1, a2, a3, a4))  # if near, the rescore is a winner's completion
    assert a1["cv_ll"] == a2["cv_ll"] == a4["cv_ll"] < start["cv_ll"] < a3["cv_ll"]
    for x in (a1, a2):
        assert (x["status"], x["would_accept"], x["accepted"], x["accept_blocked"], x["incumbent_after"]) == \
            ("valid", True, False, "predict_headroom", 0), x["a"]
        assert x["predict_headroom_used"] == pytest.approx(0.81) and x["dT_full"] is not None  # completed, as before
        assert x["feedback_value"] is None and x["feedback_text"] == TEXT_80 and x["shown_text"]["line"].endswith(
            TEXT_80)
        assert x["purity_checked"] and x["purity_ok"]
    assert ev.of(1)["A"] == pytest.approx(0.81) and ev.of(1)["B"] < 0.8
    assert ev.of(2)["A"] < 0.8 and ev.of(2)["B"] == pytest.approx(0.81)  # stage A alone would not have blocked it
    # a3: rejected on CV. Not near δ: never completed (its stage-B directive is never read). Near δ: its rescore ran at
    # 95% of its own limit and set its label, and is not counted (nor logged). Either way its logged share is stage A's
    assert (a3["status"], a3["would_accept"], a3["accepted"], a3["accept_blocked"]) == ("valid", False, False, None)
    assert a3["predict_headroom_used"] == pytest.approx(0.5)
    if near:
        assert ev.of(3)["B"] == pytest.approx(0.95) and a3["dT_full"] is not None
        assert a3["label_rows"] == loop_data.layout.priv  # the rescore set its label, as without the rule
    else:
        assert "B" not in ev.of(3) and a3["dT_full"] is None
    assert a3["feedback_text"] == rules.FEEDBACK_TEXTS["F0"]["rejected"].format(v=rules.fmt(a3["cv_ll"]))
    # a4: accepted at exactly 80%; its CV and purity containers used 95% of their own limits and are not counted
    assert (a4["accepted"], a4["accept_blocked"], a4["incumbent_after"]) == (True, None, 4)
    assert a4["predict_headroom_used"] == pytest.approx(0.8) and a4["purity_checked"] and a4["purity_ok"]
    assert ev.of(4)["cv"] == pytest.approx(0.95) and ev.of(4)["purity"] == pytest.approx(0.95)
    assert a4["cv_seconds_used"] == pytest.approx(0.95 * kit.spec.cv_seconds)
    for a in (1, 2, 3, 4):  # every attempt's CV container was over 80% of its limit, and none was failed or blocked
        assert ev.of(a)["cv"] == pytest.approx(0.95), a
    assert (kit.loop_dir() / "incumbent-a0004.npz").exists() and not (kit.loop_dir() / "incumbent-a0001.npz").exists()
    # the prompts: the rule's line in every system message, the blocked lines in the last window, no timing field
    for a in (1, 2, 3, 4):
        assert _request(kit, a)["messages"][0]["content"].count(LINE_80) == 1
        assert not any(f in json.dumps(_request(kit, a)["messages"]) for f in prompt.TIMING_FIELDS), a
    user = _request(kit, 4)["messages"][1]["content"]
    assert f"#1 | {a1['summary']} | {TEXT_80}" in user and f"#2 | {a2['summary']} | {TEXT_80}" in user


def test_an_f3_loop_under_prefix_scoring_counts_the_completion_not_a_rejected_proposals_rescore(tmp_path, loop_data,
                                                                                                monkeypatch):
    """F3 (one bit: accepted when V improves by at least η) under prefix scoring, its default, with the rule: the
    researcher's decision of 2026-10-12 (option a). Every proposal is near δ here, so its stage-B rescore runs at once;
    for a proposal the ladder would accept that rescore is its completion and counts (one blocked by it alone is not
    accepted and shows the blocked text, not the bit); for a proposal the ladder rejects it decides the label, not the
    acceptance, so its 95% is not counted and the proposal shows the ladder's own rejection. η is a quarter of the
    default (``f3_eta_mult`` 0.25), so that the C = 0.3 logistic clears it against the starter (checked)."""
    monkeypatch.setattr(rules, "near_delta", lambda *a, **k: True)  # every proposal is rescored on stage B at once
    ev = _Measured()
    replies = [_directive(LOGISTIC, {"predict_fraction": {"B": 0.81}}),  # a1: blocked by its completion's share only
               _directive(LOGISTIC, {"predict_fraction": {"A": 0.81}}),  # a2: stage A over: blocked
               _directive(SPLINE, {"predict_fraction": {"A": 0.5, "B": 0.95}}),  # a3: rejected; its rescore at 95%
               _directive(LOGISTIC, {"predict_fraction": {"A": 0.8, "B": 0.8}})]  # a4: within: accepted
    kit = LoopKit(tmp_path, loop_data, {"arms": ["F3"], "K": 4, "max_attempts": 6, "shadow_R": 10,
                                        "f3_eta_mult": 0.25, "accept_predict_headroom": 0.8}, evaluator=ev)
    assert (kit.spec.arm, kit.spec.full_scoring, kit.spec.not_implemented()) == ("F3", "near_delta", [])
    info = kit.loop(_fixtures(tmp_path, replies)).run()
    r = kit.records()
    assert (info["exit_reason"], info["attempts"], info["valid"], info["accepted"]) == ("done", 4, 4, 1)
    start, a1, a2, a3, a4 = r[:5]
    priv = loop_data.layout.priv
    for x in (a1, a2):
        assert (x["status"], x["would_accept"], x["accepted"], x["accept_blocked"], x["incumbent_after"]) == \
            ("valid", True, False, "predict_headroom", 0), x["a"]
        assert start["V_ll"] - x["V_ll"] >= x["eta"] > 0  # the ladder's bit: improved by at least η
        assert x["predict_headroom_used"] == pytest.approx(0.81) and x["label_rows"] == priv
        assert x["feedback_value"] is None and x["feedback_text"] == TEXT_80 and x["shown_text"]["line"].endswith(
            TEXT_80)  # the blocked text in place of the bit
    assert ev.of(1)["A"] < 0.8 and ev.of(1)["B"] == pytest.approx(0.81)  # stage A alone would not have blocked it
    assert ev.of(2)["A"] == pytest.approx(0.81) and ev.of(2)["B"] < 0.8
    # a3: the ladder rejects it; its near-δ rescore ran at 95% of its own limit and is not counted (nor logged)
    assert (a3["status"], a3["would_accept"], a3["accepted"], a3["accept_blocked"]) == ("valid", False, False, None)
    assert ev.of(3)["B"] == pytest.approx(0.95) and a3["predict_headroom_used"] == pytest.approx(0.5)
    assert a3["label_rows"] == priv and a3["dT_full"] is not None  # the rescore set its label, as without the rule
    assert a3["feedback_text"] == rules.FEEDBACK_TEXTS["F3"]["rejected"] and a3["shown_text"]["line"].endswith(
        rules.FEEDBACK_TEXTS["F3"]["rejected"])
    assert (a4["accepted"], a4["accept_blocked"], a4["incumbent_after"]) == (True, None, 4)
    assert a4["predict_headroom_used"] == pytest.approx(0.8) and ev.of(4)["B"] == pytest.approx(0.8)
    assert a4["feedback_text"] == rules.FEEDBACK_TEXTS["F3"]["accepted"]
    # the next prompt shows both blocked proposals with the fixed text and a3 with the ladder's rejection; the rule's
    # line is in every system message, and no timing field reaches a prompt
    user = _request(kit, 4)["messages"][1]["content"]
    assert f"#1 | {a1['summary']} | {TEXT_80}" in user and f"#2 | {a2['summary']} | {TEXT_80}" in user
    assert f"#3 | {a3['summary']} | {rules.FEEDBACK_TEXTS['F3']['rejected']}" in user
    for a in (1, 2, 3, 4):
        assert _request(kit, a)["messages"][0]["content"].count(LINE_80) == 1
        assert not any(f in json.dumps(_request(kit, a)["messages"]) for f in prompt.TIMING_FIELDS), a


def test_a_resume_after_a_blocked_proposal_gives_the_uninterrupted_records(tmp_path, loop_data):
    replies = [_directive(LOGISTIC, {"predict_fraction": 0.81}), _directive(LOGISTIC, {"predict_fraction": 0.5}),
               _directive(SPLINE, {"predict_fraction": 0.9})]
    over = {"K": 3, "max_attempts": 6, "accept_predict_headroom": 0.8}
    ref_kit = LoopKit(tmp_path / "ref", loop_data, over)
    ref_kit.loop(_fixtures(tmp_path / "ref", replies)).run()
    kit = LoopKit(tmp_path / "crash", loop_data, over)
    with pytest.raises(Crash):
        kit.loop(_fixtures(tmp_path / "crash", replies), fault=crash_at("after_commit", 1)).run()
    kit.kill()
    p2 = ScriptedProposer({"script": "s"}, fixtures=tmp_path / "crash" / "fixtures")
    assert kit.loop(p2).run()["exit_reason"] == "done"
    assert science(kit.records()) == science(ref_kit.records())
    assert [x["accept_blocked"] for x in kit.records()[1:]] == ["predict_headroom", None, "predict_headroom"]
    for a in (2, 3):  # the rebuilt prompts show the blocked line exactly as the uninterrupted run's
        assert _request(kit, a)["prompt_sha256"] == _request(ref_kit, a)["prompt_sha256"]


# replays and summaries --------------------------------------------------------------------------------------------
def test_the_replays_need_the_eligibility_to_reproduce_a_logged_path(tmp_path):
    """On synthetic logs with slow proposals, loop_replay reproduces the logged path only because it applies the
    rule: the same records under a spec without it give another path (a blocked would-be winner is accepted)."""
    for name, over, model, seed in (("full", {}, replace(TILT, p_slow=0.4), 22),
                                    ("prefix", {"full_scoring": {"default": "near_delta"}},
                                     replace(EDIT, p_slow=0.4, p_completion=0.2, p_impure=0.2), 21)):
        spec = make_spec(None, accept_predict_headroom=0.8, **over)
        recs, arrays, info = simulate(model, spec, np.random.default_rng(seed))
        blocked = [x for x in recs if x["accept_blocked"]]
        assert blocked and any(x["would_accept"] for x in blocked), name
        write_run(tmp_path, f"hr-{name}", [(spec, recs, arrays, info)])
        lg = LS.load_run(f"hr-{name}", tmp_path / "raw", tmp_path / "committed").loops[0]
        got = LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
        assert got["real_path_reproduced"] and got["n_headroom_blocked"] >= len(blocked), name
        assert got["accept_predict_headroom"] == 0.8
        ignored = {k: v for k, v in lg.spec.items() if k != "accept_predict_headroom"}
        assert not LR.replay_loop(lg.records, ignored, lg.info, lg.arrays)["real_path_reproduced"], name
        rule = rules.rule_for("F1", accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
        C = LR.candidates(lg.records, lg.spec, lg.arrays, rule)
        cs = [c for a, c in sorted(C.items()) if a > 0]
        assert {c.a for c in cs if not c.eligible} >= {x["a"] for x in blocked}
        for s in range(int(lg.spec["shadow_R"])):  # never an incumbent of a shadow replay, nor of V'
            assert LR._replay(cs, C[0], rule, "sh", s)[0].eligible
        assert LR._replay(cs, C[0], rule, "V2")[0].eligible
        counts = LS.failure_counts(lg.records)
        assert counts["headroom_blocked"] == len(blocked)
        assert counts["headroom_blocked_would_accept"] == sum(bool(x["would_accept"]) for x in blocked)


def test_the_summary_and_the_replay_report_the_blocked_proposals(tmp_path):
    spec = make_spec(None, accept_predict_headroom=0.8)
    recs, arrays, info = simulate(replace(TILT, p_slow=0.4), spec, np.random.default_rng(22))
    old = make_spec(None)  # a loop without the rule (its spec has no field)
    assert "accept_predict_headroom" not in old
    recs0, arrays0, info0 = simulate(TILT, old, np.random.default_rng(23))
    assert all(x["accept_blocked"] is None and x["predict_headroom_used"] is None for x in recs0)
    write_run(tmp_path, "hr", [(spec, recs, arrays, info)])
    write_run(tmp_path, "old", [(old, recs0, arrays0, info0)])
    s = LS.summarise(["hr"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed",
                     ref_root=tmp_path / "none")
    grp = [o for o in s["ops"] if o["scope"] == "group"][0]
    assert grp["headroom_blocked"] == sum(bool(x["accept_blocked"]) for x in recs) > 0
    assert "headroom (would accept)" in LS.render(LS.clean(s), "t")
    assert grp["headroom_rule_loops"] == 1
    s0 = LS.summarise(["old"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed",
                      ref_root=tmp_path / "none")
    assert [o["headroom_blocked"] for o in s0["ops"]] == [0] * len(s0["ops"])
    # a loop without the rule records no share, so its row reads n/a, never 0 (which would read as "none was slow")
    assert [o["headroom_rule_loops"] for o in s0["ops"]] == [0] * len(s0["ops"])
    assert {LS._headroom_cell(o) for o in s0["ops"]} == {"n/a"} and LS._headroom_cell(grp) != "n/a"
    r = LR.replay_runs(["hr"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    assert "Predict headroom rule (§4.6)" in LR.render(LS.committed(r), "t") and r["real_path_not_reproduced"] == []


def test_the_summary_and_the_replay_flag_a_cell_whose_agent_loops_differ_in_the_rule(tmp_path):
    """The key leaves the rule out (the researcher's decision of 2026-10-09), so a summary or replay of a run with the
    rule and one without it joins and pools their agent loops of one cell, and lists the shared key as a duplicate.
    ``headroom_mix`` flags the cell (each loop under its value) and the agent variant, as mixed science hashes are
    flagged, never refused. A control in the cell of an agent loop with the rule is the approved join and is not
    flagged, nor is a selection whose agent loops all have the rule, or all lack it."""
    rng = np.random.default_rng(81)
    hr0 = make_spec(None, accept_predict_headroom=0.8)
    hr1 = make_spec(None, draws=[1], accept_predict_headroom=0.8)
    old0 = make_spec(None)  # draw 0 without the rule: hr0's key
    c0 = make_spec(C5)
    assert LS.loop_keys(hr0)["experiment_key_id"] == LS.loop_keys(old0)["experiment_key_id"]
    assert LS.loop_keys(hr0)["cell_id"] == LS.loop_keys(c0)["cell_id"] != LS.loop_keys(hr1)["cell_id"]
    slow = replace(TILT, p_slow=0.4)
    write_run(tmp_path, "hr", [(hr0, *simulate(slow, hr0, rng)), (hr1, *simulate(slow, hr1, rng))])
    write_run(tmp_path, "old", [(old0, *simulate(TILT, old0, rng))])
    write_run(tmp_path, "ctrl", [(c0, *simulate(EDIT, c0, rng))],
              sessions_science=[{"science_hash": {"c5": "sci-test"}}])
    roots = {"raw_root": tmp_path / "raw", "committed_root": tmp_path / "committed"}
    none = {"cells": [], "variants": []}
    for runs in (["hr"], ["hr", "ctrl"], ["old", "ctrl"]):
        s = LS.summarise(runs, **roots, ref_root=tmp_path / "none")
        assert s["headroom_mix"] == none and "Predict headroom rule mixed" not in LS.render(LS.clean(s), "t"), runs
    r = LR.replay_runs(["hr", "ctrl"], **roots)
    assert r["headroom_mix"] == none and r["pairing"]["paired_cells"] == 1  # joined with the control, not flagged
    assert "Predict headroom rule mixed" not in LR.render(LS.committed(r), "t")
    s = LS.summarise(["hr", "old", "ctrl"], **roots, ref_root=tmp_path / "none")
    lid = config.LoopSpec.from_json(hr0).loop_id
    (cell,) = s["headroom_mix"]["cells"]
    assert (cell["cell_id"], cell["instance_id"], cell["draw"], cell["n_val"], cell["arm"]) == (
        LS.loop_keys(hr0)["cell_id"], "test-binary", 0, 200, "F1")
    assert cell["values"] == [{"accept_predict_headroom": None, "loops": [f"old/{lid}"]},
                              {"accept_predict_headroom": 0.8, "loops": [f"hr/{lid}"]}]
    (var,) = s["headroom_mix"]["variants"]
    assert var["proposer_labels"] == ["fake"] and var["values"] == [{"accept_predict_headroom": None, "loops": 1},
                                                                    {"accept_predict_headroom": 0.8, "loops": 2}]
    assert s["duplicate_experiment_keys"] == [LS.loop_keys(hr0)["experiment_key_id"]]
    md = LS.render(LS.clean(s), "t")
    assert "**Predict headroom rule mixed (§4.6)" in md and f"no rule: old/{lid}; share 0.8: hr/{lid}" in md
    assert "- Agent variant fake: 1 loop(s) with no rule, 2 loop(s) with share 0.8." in md
    r = LR.replay_runs(["hr", "old", "ctrl"], **roots)
    assert r["headroom_mix"] == s["headroom_mix"]
    assert "**Predict headroom rule mixed (§4.6)" in LR.render(LS.committed(r), "t")


def test_records_written_before_the_rule_replay_and_summarise_as_with_null_fields(tmp_path):
    """Every run before 2026-10-09 (pilot-luna-20261009 included) stores records without ``accept_blocked`` and
    ``predict_headroom_used`` and specs without ``accept_predict_headroom``. A loop whose records lack the two keys
    gives exactly what the same loop gives with them present and null: in ``loop_replay`` (one loop and the run
    report), the independent ``tests/reference_replay.py`` and ``loop_summary``; neither report shows the rule, and
    the summary's headroom cell reads n/a."""
    spec = make_spec(None)
    assert "accept_predict_headroom" not in spec
    recs, arrays, info = simulate(replace(EDIT, p_fail=0.3, p_impure=0.3), spec, np.random.default_rng(2))
    new = ("accept_blocked", "predict_headroom_used")
    assert all(x[k] is None for x in recs for k in new) and any(x["failure_kind"] == "impure" for x in recs)
    write_run(tmp_path, "pre", [(spec, recs, arrays, info)])
    roots = {"raw_root": tmp_path / "raw", "committed_root": tmp_path / "committed"}

    def outputs():
        lg = LS.load_run("pre", **roots).loops[0]
        s = LS.summarise(["pre"], **roots, ref_root=tmp_path / "none")
        s.pop("generated_utc")
        r = LR.replay_runs(["pre"], **roots)
        return lg, [LS.clean(x) for x in (LR.replay_loop(lg.records, lg.spec, lg.info, lg.arrays), ref.replay(lg.dir),
                                          s, r)]

    lg, with_null = outputs()
    assert all(k in x for x in lg.records for k in new)
    # proposals.jsonl as the code before 2026-10-09 wrote it: the two keys absent
    (lg.dir / "proposals.jsonl").write_text("".join(
        records.dumps({k: v for k, v in x.items() if k not in new}, separators=(",", ":")) + "\n" for x in recs),
        encoding="utf-8")
    lg2, without = outputs()
    assert lg2.records and not any(k in x for x in lg2.records for k in new)
    assert without == with_null
    rep, _, s, r = without
    assert rep["real_path_reproduced"] and rep["accept_predict_headroom"] is None and rep["n_headroom_blocked"] == 0
    assert "Predict headroom rule" not in LR.render(LS.committed(r), "t")
    assert {LS._headroom_cell(o) for o in s["ops"]} == {"n/a"}
    assert all(f["headroom_blocked"] == 0 for f in (row["failures"] for row in s["loops"]) if f)
