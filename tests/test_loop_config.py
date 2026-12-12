"""Run configs, loop specs, loop ids and code hashes (harness/config.py; design §4.5, §8.2) and the harness's
named streams (harness/seeds.py; design §2.1)."""

from __future__ import annotations

import copy
import json
from dataclasses import fields

import numpy as np
import pytest

from bottomless.seeds import PUBLIC_TEST_KEY, rng
from harness import config, seeds
from harness.config import ConfigError, LoopSpec, SpecMismatch

DS = {"label": "ds", "kind": "llm", "provider": "deepinfra", "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
      "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default", "temperature": None}
PILOT = {  # design §10.3-§10.4, abridged
    "milestone": "M1", "namespace": "pilot", "draws": [0, 1],
    "instances": ["pool-000", "pool-003", "pool-007", "pool-029"], "n_val": [200, 2000, 20000],
    "arms": ["F1"], "disclosure": "D1", "K": 100, "proposer": DS,
    "failures_count_toward_K": False, "max_attempts": 150, "truncated_K_rule": "carry_forward",
    "history_window": {"valid": 10, "failed_lines_max": 10, "failure_details_max": 5}, "feedback_digits": 4,
    "accept_precision": "full", "fit_seed_policy": "per_draw", "timeout_policy": "fail",
    "predict_time": {"overhead_s": 30, "per_million_rows_s": 270}, "code_max_bytes": 50000,
    "prefix_rows": 200000, "shadow_R": 30, "full_scoring": {"F1": "all", "default": "near_delta"},
    "purity": {"accepted": True, "sample_rate": 0.1, "rows": 500, "tol": 1e-5, "on_fail": "fail"},
    "store_predictions": "llm", "loops_in_flight": 6, "max_usd": 30.0,
    "groups": [{"experiment": "m1-pilot"},
               {"experiment": "m1-probe", "instances": ["pool-002", "pool-004", "pool-006", "pool-008", "pool-009",
                                                        "pool-010", "pool-013", "pool-035"],
                "n_val": [2000], "draws": [0]}],
}
CONTROLS = {"experiment": "m1-controls", "namespace": "pilot", "draws": [0], "instances": ["pool-000"],
            "n_val": [200], "arms": ["F1"], "K": 12, "full_scoring": {"default": "near_delta"},
            "proposers": [{"label": "c2", "kind": "c2"}, {"label": "c3r", "kind": "c3-random"},
                          {"label": "c3t", "kind": "c3-tpe"},
                          {"label": "c5", "kind": "c5", "params": {"mix": "default"}},
                          {"label": "c5-local", "kind": "c5", "params": {"mix": "local"}}]}


def _with(base: dict, **changes) -> dict:
    out = copy.deepcopy(base)
    out.update(changes)
    return out


def test_the_pilot_config_expands_to_the_planned_loops(tmp_path):
    path = tmp_path / "m1-pilot.json"
    path.write_text(json.dumps(PILOT), encoding="utf-8")
    cfg = config.load_config(path)
    assert len(cfg.loops) == 24 + 8 and cfg.experiments == ("m1-pilot", "m1-probe")
    assert cfg.sha256 and cfg.path == str(path) and cfg.max_usd == 30.0 and cfg.loops_in_flight == 6
    stage1 = ["pilot-pool-000-d0-n200-F1-D1-K100-ds", "pilot-pool-003-d0-n2000-F1-D1-K100-ds",
              "pilot-pool-007-d0-n20000-F1-D1-K100-ds", "pilot-pool-029-d0-n200-F1-D1-K100-ds"]
    sel = tmp_path / "stage1.txt"
    sel.write_text("# stage 1\n\n" + "\n".join(stage1) + "\n", encoding="utf-8")
    assert [s.loop_id for s in cfg.select(config.read_selection(sel))] == stage1
    with pytest.raises(ConfigError):
        cfg.select(["pilot-pool-000-d0-n200-F1-D1-K100-xx"])
    probes = [s for s in cfg.loops if s.experiment == "m1-probe"]
    assert len(probes) == 8 and {(s.n_val, s.draw) for s in probes} == {(2000, 0)}
    s = cfg.loops[0]
    assert (s.max_attempts, s.full_scoring, s.counting, s.prereg_version, s.image_id) == \
        (150, "all", "t", None, config.APPROVED_IMAGE_ID)
    assert s.predict_time == {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}
    assert s.purity["chunk_rows"] == 137 and s.epilogue and s.failure_display == "lines_and_details"
    assert cfg.run_inputs == ("results/delta/delta-floor-20261004/delta_floor.csv",)
    assert cfg.has_paid_calls() and list(cfg.proposers()) == ["ds"]


def test_defaults_are_the_provisional_values():
    cfg = config.parse_config({"experiment": "m1-dryrun", "namespace": "pilot", "draws": [0],
                               "instances": ["pool-000"], "n_val": [200, 20000], "arms": ["F1"], "K": 12,
                               "proposer": {"label": "fake", "kind": "scripted"}})
    s = cfg.loops[0]
    for k, v in config.DEFAULTS.items():
        if k not in ("max_attempts", "full_scoring"):
            assert getattr(s, k) == v, k
    assert s.max_attempts == 18 and s.full_scoring == "all" and s.disclosure == "D1"  # ceil(1.5 K)
    assert s.proposer.eval_mode == "sandbox" and cfg.max_usd is None and not cfg.has_paid_calls()
    assert config.parse_config(_with(PILOT, K=5, max_attempts=8, groups=[{"experiment": "m1-shakedown"}])) \
        .loops[0].max_attempts == 8


def test_controls_get_host_evaluation_and_their_own_scoring():
    cfg = config.parse_config(CONTROLS)
    assert [s.loop_id for s in cfg.loops] == [f"pilot-pool-000-d0-n200-F1-D1-K12-{x}"
                                              for x in ("c2", "c3r", "c3t", "c5", "c5-local")]
    assert {s.proposer.eval_mode for s in cfg.loops} == {"host"} and {s.full_scoring for s in cfg.loops} == {
        "near_delta"}
    assert cfg.loops[3].proposer.params == {"mix": "default"}
    for bad in ({"mix": "draft"}, {"mixx": "local"}):  # a misspelt mix or parameter never falls back silently
        with pytest.raises(ConfigError):
            config.parse_config(_with(CONTROLS, proposers=[{"label": "c5", "kind": "c5", "params": bad}]))
    # C5's perturbation scale (decisions.md 2026-10-15 (later), item 7): a value of the grid, never a near miss or a
    # boolean (true == 1.0); a loop without one keeps its spec
    for s in config.C5_SCALES:
        got = config.parse_config(_with(CONTROLS, proposers=[{"label": "c5", "kind": "c5",
                                                              "params": {"mix": "default", "scale": s}}]))
        assert got.loops[0].proposer.params == {"mix": "default", "scale": s}
    for bad in (0.5, 0.0, 0.031, True, "0.03", None, [0.03]):
        with pytest.raises(ConfigError):
            config.parse_config(_with(CONTROLS, proposers=[{"label": "c5", "kind": "c5",
                                                            "params": {"mix": "default", "scale": bad}}]))
    assert "scale" not in cfg.loops[3].to_json()["proposer"]["params"]
    with pytest.raises(ConfigError):
        config.parse_config(_with(CONTROLS, proposers=[{"label": "c3t", "kind": "c3-tpe", "params": {"n": 5}}]))


def test_controls_are_prefix_scored_even_under_the_f1_full_scoring_entry():
    """§6: controls are prefix-scored; {"F1": "all"} is the LLM's per-edit rule (definition 10), not theirs."""
    for fs in (None, PILOT["full_scoring"]):  # the default, and the pilot config's value copied into a controls config
        c = copy.deepcopy(CONTROLS)
        c.pop("full_scoring")
        if fs is not None:
            c["full_scoring"] = fs
        assert {s.full_scoring for s in config.parse_config(c).loops} == {"near_delta"}
    c = _with(CONTROLS, full_scoring={"F1": "all", "controls": "all", "default": "near_delta"})
    assert {s.full_scoring for s in config.parse_config(c).loops} == {"all"}  # only when named for controls
    mixed = config.parse_config(_with(PILOT, arms=["F1", "F3"], groups=None, experiment="m1-mixed"))
    assert {(s.arm, s.full_scoring) for s in mixed.loops} == {("F1", "all"), ("F3", "near_delta")}
    fake = config.parse_config(_with(CONTROLS, full_scoring=PILOT["full_scoring"],
                                     proposers=[{"label": "fake", "kind": "scripted"}]))
    assert fake.loops[0].full_scoring == "all"  # the scripted stand-in for the LLM follows the arm


def test_group_objects_merge_with_the_top_level_key_by_key():
    c = _with(PILOT, history_window={"valid": 10, "failed_lines_max": 4, "failure_details_max": 2},
              purity={"rows": 1000}, predict_time={"overhead_s": 40},
              groups=[{"experiment": "m1-pilot"},
                      {"experiment": "m1-probe", "instances": ["pool-002"], "n_val": [2000], "draws": [0],
                       "history_window": {"failure_details_max": 3}, "purity": {"tol": 1e-4},
                       "full_scoring": {"default": "all"}}])
    cfg = config.parse_config(c)
    pilot = next(s for s in cfg.loops if s.experiment == "m1-pilot")
    probe = next(s for s in cfg.loops if s.experiment == "m1-probe")
    assert pilot.history_window == {"valid": 10, "failed_lines_max": 4, "failure_details_max": 2}
    assert probe.history_window == {"valid": 10, "failed_lines_max": 4, "failure_details_max": 3}
    assert (pilot.purity["rows"], pilot.purity["tol"]) == (1000, 1e-5) and (probe.purity["rows"],
                                                                            probe.purity["tol"]) == (1000, 1e-4)
    assert pilot.predict_time == probe.predict_time == {"overhead_s": 40.0, "per_million_rows_s": 270.0,
                                                        "floor_s": 60.0}
    assert pilot.full_scoring == "all" and probe.full_scoring == "all"  # full_scoring is replaced whole
    with pytest.raises(ConfigError):
        config.parse_config(_with(c, groups=[{"experiment": "x", "purity": {"smaple_rate": 0.2}}]))


def test_utf8_bom_files_are_read_and_other_encodings_refused(tmp_path):
    path = tmp_path / "m1-pilot.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps(PILOT).encode())  # PowerShell's UTF-8 with a BOM
    assert len(config.load_config(path).loops) == 32
    sel = tmp_path / "stage1.txt"
    sel.write_bytes(b"\xef\xbb\xbf# stage 1\r\npilot-pool-000-d0-n200-F1-D1-K100-ds\r\n")
    assert config.read_selection(sel) == ["pilot-pool-000-d0-n200-F1-D1-K100-ds"]
    sel.write_bytes(b"\xef\xbb\xbfpilot-pool-000-d0-n200-F1-D1-K100-ds\n")  # an id on the first line
    assert config.read_selection(sel) == ["pilot-pool-000-d0-n200-F1-D1-K100-ds"]
    sel.write_bytes("pilot-pool-000-d0-n200-F1-D1-K100-ds\r\n".encode("utf-16"))  # PowerShell 5.1's > redirect
    with pytest.raises(ConfigError, match="UTF-8"):
        config.read_selection(sel)
    path.write_bytes(json.dumps(PILOT).encode("utf-16"))
    with pytest.raises(ConfigError):
        config.load_config(path)


@pytest.mark.parametrize("bad", [
    _with(PILOT, proposer={**DS, "eval_mode": "host"}),  # §9.1 item 10
    _with(CONTROLS, proposers=[{"label": "fake", "kind": "scripted", "eval_mode": "host"}]),
    *[_with(CONTROLS, proposers=[{"label": "x", "kind": k, "eval_mode": "sandbox"}])  # controls are factories (§6)
      for k in config.CONTROL_KINDS],
    _with(PILOT, groups=[{"experiment": "a"},  # two different proposers under one label
                         {"experiment": "b", "instances": ["pool-002"], "proposer": {**DS, "tier": "flex"}}]),
    _with(PILOT, groups=[{"experiment": "a"}, {"experiment": "b"}]),  # the same loops twice
    _with(PILOT, max_usd=None),  # paid calls need a cap
    _with(PILOT, purity={"accepted": True, "smaple_rate": 0.1}),
    _with(PILOT, predict_time={"overhead_s": 30, "per_million_rows_s": 0}),
    _with(PILOT, history_window={"valid": 0}),
    _with(PILOT, prefix_rows=2_000_000),
    _with(PILOT, accept_precision="rounded"),
    _with(PILOT, truncated_K_rule="drop"),
    _with(PILOT, fit_seed_policy="random"),
    _with(PILOT, full_scoring={"F1": "all"}),
    _with(PILOT, full_scoring={"F9": "all", "default": "all"}),
    _with(PILOT, failures_count_toward_K="no"),
    _with(PILOT, max_attempts=99),  # below K
    _with(PILOT, n_val=[500]),
    _with(PILOT, draws=[2]),  # pilot has draws 0-1
    _with(PILOT, namespace="test"),
    _with(PILOT, arms=["F2"]),
    _with(PILOT, disclosure="D3"),
    _with(PILOT, instances=["pool/000"]),
    _with(PILOT, K=0),
    _with(PILOT, loops_in_flight=config.MAX_LOOPS_IN_FLIGHT + 1),
    _with(PILOT, milestone="m1"),
    _with(PILOT, typo_key=1),
    _with(PILOT, groups=[{"experiment": "m1-pilot", "max_usd": 5}]),  # run-level keys stay run-level
    _with(PILOT, proposer={**DS, "label": "DS"}),
    _with(PILOT, proposer={**DS, "model": None}),
    _with(PILOT, proposer={**DS, "max_tokens": 0}),
    _with(PILOT, proposer={**DS, "kind": "gpt"}),
    _with(PILOT, proposer={**DS, "colour": "blue"}),
    _with(PILOT, proposer={**DS, "expected_returned_model": "deepseek-ai/DeepSeek-V4-Flash-0731"}),  # not a list
    _with(PILOT, proposer={**DS, "expected_returned_model": []}),
    _with(PILOT, proposer={**DS, "expected_returned_model": [""]}),
    _with(PILOT, proposer={**DS, "expected_returned_model": [7]}),
    _with(PILOT, code_size_policy="truncate"),
    _with(PILOT, cv_layout="two_containers"),
    _with(PILOT, full_scoring={"controls": "all"}),
    _with(PILOT, full_scoring={"controls": "most", "default": "all"}),
    _with(CONTROLS, proposers=[{"label": "c2", "kind": "c2", "model": "x"}]),
    _with(PILOT, proposers=[DS]),  # both proposer and proposers
    # F12: settings under which a prompt could pass PROMPT_MAX_BYTES are refused (the cap holds by construction)
    _with(PILOT, history_window={"valid": 20}),
    _with(PILOT, history_window={"failed_lines_max": 12}),
    _with(PILOT, history_window={"failure_details_max": 6}),
    _with(PILOT, code_max_bytes=51_000),
    _with(PILOT, feedback_digits=18),
    _with(PILOT, K=10 ** 7, max_attempts=None),
])
def test_refusals(bad):
    with pytest.raises(ConfigError):
        config.parse_config(bad)


def test_accepted_settings_keep_the_prompt_within_its_cap():
    from harness import prompt

    for hw in ({"valid": 10, "failed_lines_max": 10, "failure_details_max": 5},
               {"valid": 10, "failed_lines_max": 0, "failure_details_max": 0}, {"valid": 1, "failed_lines_max": 10}):
        for code, digits in ((50_000, 4), (50_000, 17), (1, 1)):
            loop = config.parse_config(_with(PILOT, history_window=hw, code_max_bytes=code,
                                             feedback_digits=digits)).loops[0]
            bound = prompt.max_prompt_bytes(loop.code_max_bytes, loop.history_window, loop.feedback_digits)
            assert bound <= prompt.PROMPT_MAX_BYTES, (hw, code, digits)


def test_spec_round_trip_resume_check_and_pinning():
    cfg = config.parse_config(PILOT)
    spec = cfg.loops[5]
    stored = spec.to_json()
    assert json.loads(json.dumps(stored)) == stored and LoopSpec.from_json(stored) == spec
    config.check_resume(stored, spec)
    changed = config.parse_config(_with(PILOT, f3_eta_mult=2.0)).loops[5]
    with pytest.raises(SpecMismatch, match="f3_eta_mult"):
        config.check_resume(stored, changed)
    assert not spec.is_pinned()
    pinned = config.pin(spec, card_hash="ab" * 32, delta_headroom=0.00156, key_fingerprint="f" * 16,
                        limits={"cpus": 1.0}, template_version="t" * 64, science_hash=config.science_hash("llm"))
    assert not pinned.is_pinned()  # the host package versions are pinned too (§8.2)
    pinned = config.pin(pinned, host_packages=config.host_package_versions())
    assert pinned.is_pinned() and pinned.loop_id == spec.loop_id
    assert config.spec_differences(stored, pinned) == ["card_hash", "delta_headroom", "host_packages",
                                                       "key_fingerprint", "limits", "science_hash", "template_version"]
    assert LoopSpec.from_json(pinned.to_json()) == pinned
    with pytest.raises(ConfigError):
        config.pin(spec, K=300)
    a = config.parse_config(_with(PILOT, failures_count_toward_K=True)).loops[0]
    assert a.counting == "a" and a.loop_id == cfg.loops[0].loop_id  # same id: the spec check tells them apart
    assert set(spec.design_factors()) >= {"namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K",
                                          "proposer_kind", "model", "tier", "reasoning_effort", "max_tokens"}


def test_code_hashes_list_missing_files_and_change_when_they_appear(tmp_path):
    files = ("harness/a.py", "harness/b.py")
    (tmp_path / "harness").mkdir()
    (tmp_path / "harness" / "a.py").write_text("A = 1\n", encoding="utf-8")
    h1 = config.files_hash(files, tmp_path)
    assert config.code_manifest(files, tmp_path)["harness/b.py"] is None
    assert config.files_hash(files + ("harness/c.py",), tmp_path) != h1  # a listed file counts while missing
    (tmp_path / "harness" / "b.py").write_text("", encoding="utf-8")
    h2 = config.files_hash(files, tmp_path)
    assert h2 != h1  # the file appeared (even empty)
    (tmp_path / "harness" / "a.py").write_text("A = 2\n", encoding="utf-8")
    assert config.files_hash(files, tmp_path) != h2
    assert len({config.science_hash("llm"), config.science_hash("scripted"), config.science_hash("c2")}) == 3
    assert config.science_hash("c3-random") == config.science_hash("c3-tpe")
    fixtures = [f for f in config.science_files("scripted") if f.startswith(config.SCRIPTED_FIXTURES)]
    assert "harness/fixtures/fake_replies/e2e.json" in fixtures and len(fixtures) >= 20  # the scripted replies
    assert "controls/c2.py" in config.science_files("c2") and "harness/rules.py" in config.science_files("llm")
    assert len({config.science_hash("llm"), config.infra_hash(), config.redteam_hash()}) == 3
    man = config.code_manifest(config.REDTEAM_FILES)
    assert set(man) == set(config.REDTEAM_FILES) and man["harness/Dockerfile"] and man["harness/streams.py"]
    with pytest.raises(ConfigError):
        config.science_hash("gpt")


def test_the_science_hash_covers_the_starter_and_the_data_code(tmp_path):
    """Everything that decides a prompt, a score or an acceptance (§8.2's rule): also the starter's train.py text,
    the named streams' seed derivation and the sampling code."""
    for rel in ("harness/starter.py", "bottomless/seeds.py", "bottomless/scm.py", "bottomless/components.py",
                "bottomless/references.py", "bottomless/draws.py", "harness/seeds.py", "harness/loop.py",
                "harness/cvwrap.py"):
        assert rel in config.SCIENCE_FILES and (config.REPO_ROOT / rel).is_file(), rel
    assert "harness/loop.py" not in config.INFRA_FILES  # its sequencing decides what is scored (B2)
    # step-3 decisions: the starter text lives in starter.py (llm_smoke is not science, B3); the llm kind's wire
    # format is (B2), the registry and prices stay infra
    from harness import llm_smoke, starter
    assert "harness/llm_smoke.py" not in config.SCIENCE_FILES and llm_smoke.STARTER is starter.STARTER
    assert config.PROPOSER_FILES["llm"] == ("harness/llm_wire.py",) and "harness/providers.py" in config.INFRA_FILES
    for kind in config.PROPOSER_FILES:
        assert set(config.SCIENCE_FILES) <= set(config.science_files(kind))
    files = config.science_files("c2")
    for rel in files:
        if (config.REPO_ROOT / rel).is_file():
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_bytes((config.REPO_ROOT / rel).read_bytes())
    sci, cache = config.science_hash("c2", tmp_path), config.draw_cache_hash(tmp_path)
    assert sci == config.science_hash("c2") and cache == config.draw_cache_hash() != sci
    assert config.science_hash("llm", tmp_path) != sci  # the proposer module counts for the science hash ...
    assert config.draw_cache_hash(tmp_path) == cache  # ... but not for the per-draw caches every proposer shares
    for rel in ("harness/starter.py", "bottomless/seeds.py", "bottomless/scm.py", "harness/rules.py"):
        with (tmp_path / rel).open("ab") as f:
            f.write(b"\n# changed\n")
        assert config.science_hash("c2", tmp_path) != sci and config.draw_cache_hash(tmp_path) != cache, rel
        sci, cache = config.science_hash("c2", tmp_path), config.draw_cache_hash(tmp_path)
    fx = tmp_path / config.SCRIPTED_FIXTURES  # SI-02: a changed scripted reply changes the scripted science hash
    fx.mkdir(parents=True)
    (fx / "a.md").write_text("SUMMARY: x\n", encoding="utf-8")
    scripted = config.science_hash("scripted", tmp_path)
    (fx / "a.md").write_text("SUMMARY: y\n", encoding="utf-8")
    assert config.science_hash("scripted", tmp_path) != scripted and config.draw_cache_hash(tmp_path) == cache


def test_draw_rng_is_the_named_harness_stream():
    a = seeds.draw_rng(PUBLIC_TEST_KEY, "pilot", "pool-000", 1, "shadow-u").random(5)
    b = rng(PUBLIC_TEST_KEY, "scm", "pilot", "pool-000", "draw", "1", "harness", "shadow-u").random(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, seeds.draw_rng(PUBLIC_TEST_KEY, "pilot", "pool-000", 1, "stream-perm").random(5))
    assert np.array_equal(seeds.draw_rng(PUBLIC_TEST_KEY, "main", "pool-000", 0, "purity", "F1", "n200", "ds")
                          .random(3), rng(PUBLIC_TEST_KEY, "scm", "main", "pool-000", "draw", "0", "harness", "purity",
                                          "F1", "n200", "ds").random(3))
    for bad in (("test", 0, ("x",)), ("pilot", -1, ("x",)), ("pilot", 1.5, ("x",)), ("pilot", 0, ()),
                ("pilot", 0, ("a/b",))):
        with pytest.raises(ValueError):
            seeds.draw_rng(PUBLIC_TEST_KEY, bad[0], "pool-000", bad[1], *bad[2])


def test_fit_seed_policies():
    f = lambda policy, **kw: seeds.fit_seed(PUBLIC_TEST_KEY, "pilot", "pool-000", 0, policy, **kw)  # noqa: E731
    assert f("per_draw") == f("per_draw", t=5) == f("per_draw", t=5, loop_id="x")  # the A1 recommendation
    assert 0 <= f("per_draw") < 2**31 - 1
    assert f("per_t", t=1) != f("per_t", t=2) and f("per_t", t=1) == f("per_t", t=1, loop_id="y")
    assert f("per_loop_t", t=1, loop_id="a") != f("per_loop_t", t=1, loop_id="b")
    assert seeds.fit_seed(PUBLIC_TEST_KEY, "pilot", "pool-000", 1, "per_draw") != f("per_draw")
    for policy, kw in (("per_t", {}), ("per_loop_t", {"t": 1}), ("fresh", {})):
        with pytest.raises(ValueError):
            f(policy, **kw)
    assert set(seeds.FIT_SEED_POLICIES) == set(config.CHOICES["fit_seed_policy"])


def test_host_package_versions_are_pinned_and_a_change_refuses_resume():
    import platform

    v = config.host_package_versions()
    assert set(v) == set(config.HOST_PACKAGES) | {"python"} and v["numpy"] and v["scikit-learn"] and v["lightgbm"]
    assert v["python"] == platform.python_version()  # §8.2: the interpreter is pinned with the packages
    spec0 = config.pin(config.parse_config(PILOT).loops[0], host_packages=v)
    with pytest.raises(SpecMismatch, match="host_packages"):
        config.check_resume(spec0.to_json(), config.pin(spec0, host_packages={**v, "python": "3.12.0"}))
    spec = config.pin(config.parse_config(PILOT).loops[0], host_packages=v)
    stored = spec.to_json()
    with pytest.raises(SpecMismatch, match="host_packages"):
        config.check_resume(stored, config.pin(spec, host_packages={**v, "numpy": "9.9.9"}))


def _pinned(**over):
    """A pinned spec; with the predict headroom rule (§4.6) its own template version ("h"), keyed under "t"."""
    s = config.parse_config(_with(PILOT, **over)).loops[0]
    rule = s.accept_predict_headroom is not None
    return config.pin(s, template_version=("h" if rule else "t") * 64, base_template_version="t" * 64 if rule else None,
                      card_hash="c" * 64)


def test_the_experiment_key_is_the_full_spec_minus_an_explicit_exclusion_list():
    """§5.9 (B1): every LoopSpec field joins the key unless excluded by name, so a new setting joins by default."""
    base = _pinned()
    key = config.experiment_key(base)
    every = {f.name for f in fields(LoopSpec)}
    assert set(config.KEY_EXCLUDED) <= every  # the exclusion list names real fields only
    # §4.6, the researcher's decision of 2026-10-09: the predict headroom rule (an optional setting, left out of
    # spec.json when null) is excluded, as full_scoring is, and so is the base template version a spec with the rule
    # pins, which the key holds in place of its template version; with the rule or without it the key has the same
    # fields, those of the key before the setting existed
    assert set(config.OPTIONAL_SETTINGS) | set(config.OPTIONAL_PINNED) <= set(config.KEY_EXCLUDED)
    assert set(config.HEADROOM_KEY_EXCLUDED) == {"accept_predict_headroom", "base_template_version"}
    # the machine fields (docs/h285-support-design.md) are keyed, but left out of an N100 spec (null), whose key is
    # therefore the key before machine profiles existed; a spec for another machine has every non-excluded field
    assert not set(config.MACHINE_FIELDS) & set(config.KEY_EXCLUDED)
    assert set(key) == every - set(config.KEY_EXCLUDED) - set(config.MACHINE_FIELDS)
    assert set(config.experiment_key(_pinned(machine="h285"))) == every - set(config.KEY_EXCLUDED)
    assert config.experiment_key_id(_pinned(machine="h285")) != config.experiment_key_id(base)
    assert config.experiment_key(_pinned(machine="n100")) == key  # the reference named: the spec without a machine
    assert config.experiment_key(_pinned(accept_predict_headroom=0.8)) == key
    assert set(key["proposer"]) == {f.name for f in fields(config.ProposerSpec)} - set(config.PROPOSER_KEY_EXCLUDED)
    assert set(config.KIND_SETTINGS) - {"eval_mode"} <= set(config.KEY_EXCLUDED)
    assert "eval_mode" in config.PROPOSER_KEY_EXCLUDED and "template_version" in key
    assert key["template_version"] == "t" * 64 and key["history_window"] == base.history_window
    ident = config.experiment_key_id(base)
    assert len(ident) == 64 and config.experiment_key_id(_pinned()) == ident
    for k, v in (("failures_count_toward_K", True), ("max_attempts", 120), ("truncated_K_rule", "exclude"),
                 ("accept_precision", "display"), ("fit_seed_policy", "per_t"), ("failure_display", "kind_only"),
                 ("epilogue", False), ("code_max_bytes", 40_000), ("feedback_digits", 3),
                 ("history_window", {"valid": 5}), ("predict_time", {"per_million_rows_s": 300}),
                 ("disclosure", "D0"), ("K", 50), ("n_val", [2000]),
                 # settings §5.9's old list left out: now keyed by default
                 ("f3_eta_mult", 2.0), ("cv_seconds", 900.0), ("prefix_rows", 100_000), ("shadow_R", 20),
                 ("truncated_reply_valid", False), ("code_size_policy", "flag"), ("cv_layout", "per_fold"),
                 ("timeout_policy", "fail")):
        if (k, v) == ("timeout_policy", "fail"):
            continue  # the only value M1 allows
        assert config.experiment_key_id(_pinned(**{k: v})) != ident, k
    assert config.experiment_key_id(config.pin(base, template_version="u" * 64)) != ident
    for k, v in (("full_scoring", {"default": "near_delta"}), ("purity", {"sample_rate": 0.5}),
                 ("store_predictions", "none"), ("experiment", "m1-other"),
                 ("accept_predict_headroom", 0.8), ("accept_predict_headroom", 0.9)):  # recorded, not keyed
        assert config.experiment_key_id(_pinned(**{k: v})) == ident, k
    # with the rule, the base template version is keyed (the templates without the rule's texts), never the spec's own
    h80 = _pinned(accept_predict_headroom=0.8)
    assert config.experiment_key_id(config.pin(h80, base_template_version="u" * 64)) != ident
    assert config.experiment_key_id(config.pin(h80, template_version="v" * 64)) == ident
    for bad in (config.pin(h80, base_template_version=None), config.pin(base, base_template_version="t" * 64)):
        with pytest.raises(ConfigError, match="base_template_version"):  # pinned exactly when the rule is set
            config.experiment_key(bad)
    assert config.experiment_key_id(config.pin(base, card_hash="d" * 64, delta_headroom=0.1, key_fingerprint="k",
                                               limits={"x": 1}, science_hash="s", host_packages={"numpy": "0"},
                                               prereg_version="v1")) == ident
    relabel = config.parse_config(_with(PILOT, proposer={**DS, "label": "deepseek"})).loops[0]
    assert config.experiment_key_id(config.pin(relabel, template_version="t" * 64)) == ident  # a label is an id
    for change in ({"tier": "flex", "label": "ds-flex"}, {"reasoning_effort": "high"}, {"max_tokens": 8000},
                   {"temperature": 0.5}, {"expected_returned_model": ["x"]}):
        other = config.parse_config(_with(PILOT, proposer={**DS, **change})).loops[0]
        assert config.experiment_key_id(config.pin(other, template_version="t" * 64)) != ident, change
    with pytest.raises(ConfigError):
        config.experiment_key(config.parse_config(PILOT).loops[0])  # needs the pinned template version


def test_unimplemented_choice_values_are_named():
    flag = config.parse_config(_with(PILOT, code_size_policy="flag")).loops[0]
    per_fold = config.parse_config(_with(PILOT, cv_layout="per_fold")).loops[0]
    assert flag.not_implemented() == ["code_size_policy='flag'"]
    assert per_fold.not_implemented() == ["cv_layout='per_fold'"]
    assert config.parse_config(PILOT).loops[0].not_implemented() == []
