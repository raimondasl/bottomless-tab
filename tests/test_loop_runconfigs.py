"""The committed M1 run configs and stage files (harness/configs/; design §10, §12(b) 23-26).

Every config parses (``config.load_config``) into the planned loops; every stage file names loops of its config; and
each config's planning reservation, computed with the runner's own budget code (``runner.budget_check`` →
``budget.plan``) without a key or any network call, fits the configs' $50 max_usd and the M1 cap ($50 from
2026-10-08, $70 from 2026-10-20, $110 from 2026-10-22, the researcher's decisions), within the $250 of approved pieces
(2026-10-23), except the six GLM-5.3 smoke loops together, which never fit at once. The second-proposer pilot of
2026-10-22 (m1-second-proposer-pilot.json: GLM-5.3 at low on the smoke test's 4 unrun loops) is the smoke config with
its own cells, effort, label, loops in flight and max_usd ($250, the approved total, so M1's cap binds). The two
frontier loops together fit only with little earlier spend, so they run one at a time, last in M1. ``max_usd`` caps
total recorded spend, not the run's own, so a test also states how much earlier spend each paid stage leaves room for.
gpt-6-luna (the primary proposer from 2026-10-08, m1-pilot-luna.json), GLM-5.3 (the second proposer from 2026-10-08,
m1-smoke2.json) and gpt-6.1-sol (the frontier pilot, m1-frontier.json) are pinned (2026-10-08, harness/providers.py),
so the runner's paid start-up (``providers.check_paid``) accepts them, and refuses a still-unpinned stand-in in place of
each (on OpenAI, which registers no unpinned model any more, a test-local copy of the provider:
``loop_fakes.unpinned_openai``). Every reservation comes from the price table, pinned or not. m1-pilot.json and its
stage files stay as the record of the stopped DeepSeek run pilot-f1-20261006. Every config writes out every setting of
``config.DEFAULTS`` (the §4.5 parameters and the §12(a) choices), so none runs on a silent default.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace

import pytest

from bottomless.seeds import REPO_ROOT
from harness import budget, config, llm, providers, runner
from loop_fakes import UNPINNED_OPENAI_MODEL, bypass_sandbox_gates, config_dict, roots, unpinned_openai

CONFIGS = REPO_ROOT / "harness" / "configs"
LOOPS = {"m1-dryrun.json": 6, "m1-shakedown.json": 2, "m1-pilot.json": 32, "m1-controls.json": 120,
         "m1-smoke2.json": 6, "m1-frontier.json": 2, "m1-pilot-luna.json": 32, "m1-pilot-luna-h80.json": 32,
         "m1-c5-calibration.json": 40,  # C5's retune (controls/c5_calibrate.py; tests/test_c5_calibrate.py)
         "m1-second-proposer-pilot.json": 4}  # the second-proposer pilot (results/decisions.md, 2026-10-22)
STAGES = {"m1-pilot-stage1.txt": ("m1-pilot.json", 4), "m1-pilot-stage2.txt": ("m1-pilot.json", 24),
          "m1-pilot-luna-stage1.txt": ("m1-pilot-luna.json", 4), "m1-pilot-luna-stage2.txt": ("m1-pilot-luna.json", 24),
          "m1-pilot-luna-h80-stage1.txt": ("m1-pilot-luna-h80.json", 4),
          "m1-pilot-luna-h80-stage2.txt": ("m1-pilot-luna-h80.json", 24),
          "m1-controls-stage1.txt": ("m1-controls.json", 4), "m1-controls-c2.txt": ("m1-controls.json", 24),
          "m1-smoke2-stage1.txt": ("m1-smoke2.json", 2),
          "m1-frontier-loop1.txt": ("m1-frontier.json", 1), "m1-frontier-loop2.txt": ("m1-frontier.json", 1)}
# design §7.3: the planning bound of one call (36,506 input tokens at the dearest input rate of the requested tier and
# 16,000 output tokens); a loop reserves it x max_attempts x 1.1 ($0.84, $1.04, $15.98, $20.73 at 150 attempts)
PER_CALL = {"ds": 0.00507036, "ds-flex": 0.004056288, "luna-flex": 0.006281625, "glm": 0.0968554,
            "glm-low": 0.0968554, "sol-flex": 0.1256325}  # GLM-5.3 at low: the same worst call as at high
EFFORT = {"glm": "high", "glm-low": "low"}  # every other llm proposer: "medium"
A13 = {"failures_count_toward_K": False, "truncated_K_rule": "carry_forward", "timeout_policy": "fail",
       "accept_precision": "full", "fit_seed_policy": "per_draw", "epilogue": True, "code_max_bytes": 50_000,
       "truncated_reply_valid": True, "failure_display": "lines_and_details", "feedback_digits": 4, "shadow_R": 30,
       "prefix_rows": 200_000, "store_predictions": "llm"}
# §4.6, the researcher's decisions of 2026-10-09: the predict headroom rule in the restarted luna pilot, and in the
# GLM-5.3 smoke and the frontier loops, so they keep the primary pilot's design; every other config predates it and
# leaves it out (no rule), the controls included (the rule is refused on host-evaluated controls)
HEADROOM = {"m1-pilot-luna-h80.json": 0.8, "m1-smoke2.json": 0.8, "m1-frontier.json": 0.8,
            "m1-second-proposer-pilot.json": 0.8}


def load(name: str) -> config.RunConfig:
    return config.load_config(CONFIGS / name)


# The 285H's trial-loop configs (issue #67; docs/h285-support-design.md section 11): not in LOOPS (whose tests pin the
# N100's limits); each is its source config with machine h285, the experiment and the luna cells changed, and its
# max_usd the recorded spend when it was set (SPENT_AT_SETTING: `runner budget` on the 285H) plus its planning
# reservation as its allowance (results/decisions.md, 2026-10-14 (late night), item 7). luna's was set again on
# 2026-10-15 for 12 loops in flight (the researcher's decision of 2026-10-15, issue #67), after the stopped 4-loop run
# had added 4 rows; GLM-5.3's and sol's on 2026-10-14; the load trial's on 2026-10-16 after sol's first trial loop
# (the researcher's decision of 2026-10-16, "option (a) for the factor", issue #67). SPENT_ROWS: costs.csv's data rows
# at each setting (the last rows then 2026-10-14T19:06:32, 2026-10-15T03:10:32 and 2026-10-16T04:53:07 UTC); the
# file is append-only.
SPENT_AT_SETTING = {"h285-trial-glm.json": 9.204, "h285-trial-sol.json": 9.204, "h285-trial-luna.json": 9.281,
                    "h285-trial-luna-load.json": 23.818}
SPENT_ROWS = {9.204: 625, 9.281: 629, 23.818: 653}
DRAFTS = {"h285-trial-glm.json": ("m1-smoke2.json", 6), "h285-trial-sol.json": ("m1-frontier.json", 2),
          "h285-trial-luna.json": ("m1-pilot-luna-h80.json", 12),
          "h285-trial-luna-load.json": ("m1-pilot-luna-h80.json", 24)}


@pytest.mark.parametrize("spent", sorted(SPENT_ROWS))
def test_the_trial_configs_spend_at_setting_is_the_recorded_spend_then(tmp_path, spent):
    """Each SPENT_AT_SETTING is what `runner budget` printed (spent_costs_csv_usd 9.203977, then 9.281124 after the
    stopped luna run, then 23.817961 after sol's first trial loop; no unbatched ledgers): the recorded spend of
    costs.csv's first SPENT_ROWS data rows, by llm.spent_usd, the function runner budget uses."""
    lines = (CONFIGS.parents[1] / "results" / "costs.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    head = tmp_path / "costs.csv"
    head.write_text("".join(lines[:SPENT_ROWS[spent] + 1]), encoding="utf-8")
    assert len(llm.csv_rows(head)) == SPENT_ROWS[spent] and round(llm.spent_usd(head), 3) == spent


def test_the_committed_files_are_exactly_the_planned_ones():
    """The M1 configs and stage files, the 285H's trial configs, the M2 configs (tests/test_m2_configs.py), the M3
    configs (tests/test_m3_configs.py) and the exploratory Sonnet 5.5 arm's pilot and block
    (tests/test_m4_sonnet_configs.py). Session lists live in subfolders, which these globs do not read: M3's in
    m3-sessions/ (tests/test_m3_sessions.py) and the Sonnet block's in m4-sonnet-sessions/
    (tests/test_m4_sonnet_configs.py)."""
    from test_m2_configs import M2_LOOPS, M2_STAGES
    from test_m3_configs import M3_LOOPS, NOT_RUN_CONFIGS
    from test_m4_sonnet_configs import M4_SONNET_LOOPS, M4_SONNET_NOT_RUN

    assert sorted(p.name for p in CONFIGS.glob("*.json")) == sorted([*LOOPS, *DRAFTS, *M2_LOOPS, *M3_LOOPS,
                                                                    *NOT_RUN_CONFIGS, *M4_SONNET_LOOPS,
                                                                    *M4_SONNET_NOT_RUN])
    assert sorted(p.name for p in CONFIGS.glob("*.txt")) == sorted([*STAGES, *M2_STAGES])


@pytest.mark.parametrize("name", sorted(DRAFTS))
def test_the_285h_trial_configs_are_their_sources_on_the_285h_with_their_allowance(name, no_network):
    import json

    src_name, n_loops = DRAFTS[name]
    draft, src = (json.loads((CONFIGS / n).read_text(encoding="utf-8")) for n in (name, src_name))
    changed = {k for k in set(draft) | set(src) if draft.get(k) != src.get(k)}
    assert changed <= {"comment", "machine", "max_usd", "experiment", "groups", "loops_in_flight"}, changed
    assert draft["machine"] == "h285" and "PLACEHOLDER" not in draft["comment"] and "DRAFT" not in draft["comment"]
    cfg, ref = load(name), load(src_name)
    assert len(cfg.loops) == n_loops and cfg.milestone == ref.milestone
    # max_usd: the spend when it was set plus the planning reservation in cents, so it never binds before the
    # reservation is spent; the comment states both
    reserve = budget.plan(list(cfg.loops), {}, budget.Spend(0.0, 0.0, 0.0, 0.0), None, cfg.milestone).reserve
    allowance = round(reserve, 2)
    spent = SPENT_AT_SETTING[name]
    assert cfg.max_usd == round(spent + allowance, 3) and cfg.max_usd >= spent + reserve
    assert f"max_usd {cfg.max_usd:g}:" in draft["comment"] and f"(${allowance:.2f};" in draft["comment"]
    assert f"(${spent:.3f})" in draft["comment"]
    assert {"h285-trial-luna.json": 12.44, "h285-trial-glm.json": 95.89, "h285-trial-sol.json": 41.46,
            "h285-trial-luna-load.json": 24.88}[name] == allowance
    for s in cfg.loops:
        assert s.accept_predict_headroom == 0.8 and s.machine == "h285" and s.proposer == ref.loops[0].proposer
    if name == "h285-trial-luna.json":  # all 12 pilot draw-0 cells, 12 loops in flight (decided 2026-10-15)
        assert {(s.instance_id, s.draw, s.n_val) for s in cfg.loops} == {
            (i, 0, n) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for n in (200, 2000, 20000)}
        assert cfg.loops_in_flight == 12
        assert {s.loop_id for s in cfg.loops} <= set(ref.loop_ids())  # the pilot's own loop ids, at draw 0
    elif name == "h285-trial-luna-load.json":  # the load trial: the 24 pilot cells with N100 quiet counterparts, all
        # in flight at once (the researcher's decision of 2026-10-16), and the rule script pins the same cells
        from analysis import h285_load_trial as lt

        cells = {(i, d, n) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for n in (200, 2000, 20000)
                 for d in (0, 1)}
        assert {(s.instance_id, s.draw, s.n_val) for s in cfg.loops} == cells
        assert {(i, n, d) for i, d, n in cells} == lt.LOAD_CELLS and s.experiment == "h285-trial-luna-load"
        assert cfg.loops_in_flight == 24 == len(cfg.loops) == config.MAX_LOOPS_IN_FLIGHT
        # the provider's process-wide bound on requests at once must not hold the loops back (it held the 12-loop trial
        # to about 4.2 busy slots at 4)
        assert providers.get(cfg.loops[0].proposer.provider).max_concurrency >= cfg.loops_in_flight
        assert {s.loop_id for s in cfg.loops} <= set(ref.loop_ids())  # the pilot's own loop ids
    else:  # the approved GLM-5.3 smoke and sol frontier loops, cell for cell
        assert [(s.instance_id, s.n_val, s.draw) for s in cfg.loops] == \
            [(s.instance_id, s.n_val, s.draw) for s in ref.loops]


@pytest.mark.parametrize("name", sorted(LOOPS))
def test_every_config_parses_into_the_planned_loops(name):
    cfg = load(name)
    assert len(cfg.loops) == LOOPS[name] and cfg.milestone == "M1" and cfg.sha256
    for s in cfg.loops:
        assert {k: getattr(s, k) for k in A13} == A13, s.loop_id
        assert s.predict_time == {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0}
        assert s.purity == {"accepted": True, "sample_rate": 0.1, "rows": 500, "tol": 1e-5, "chunk_rows": 137,
                            "on_fail": "fail"}
        assert s.max_attempts == (18 if s.K == 12 else 8 if s.K == 5 else 150)  # A13: 1.5 K (the shakedown: 8)
        assert s.full_scoring == ("near_delta" if s.proposer.kind in config.CONTROL_KINDS else "all")
        if s.proposer.kind == "llm":
            p = s.proposer
            assert (p.reasoning_effort, p.max_tokens, p.temperature) == (EFFORT.get(p.label, "medium"), 16_000, None)
            assert (s.arm, s.disclosure, s.namespace) == ("F1", "D1", "pilot")
    assert cfg.has_paid_calls() == (cfg.max_usd is not None)


@pytest.mark.parametrize("name", sorted(LOOPS))
def test_every_config_writes_out_every_setting(name):
    """Design §2.5: every §4.5 parameter and §12(a) choice (``config.DEFAULTS``) is written in each config, at the
    top level or in every group, so no loop takes a value from a code default the config does not show."""
    raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
    groups = raw.get("groups") or []
    missing = [k for k in config.DEFAULTS if k not in raw and not (groups and all(k in g for g in groups))]
    # an optional setting (absent: null, the behaviour before it existed) is left out only by configs that predate it
    assert missing == ([] if name in HEADROOM else list(config.OPTIONAL_SETTINGS)), (name, missing)
    assert raw.get("accept_predict_headroom") == HEADROOM.get(name), name
    assert {s.accept_predict_headroom for s in load(name).loops} == {HEADROOM.get(name)}, name


def test_the_grids():
    pilot = load("m1-pilot.json")
    assert pilot.experiments == ("m1-pilot", "m1-probe") and pilot.max_usd == 30.0
    groups = {e: [s for s in pilot.loops if s.experiment == e] for e in pilot.experiments}
    assert {(s.instance_id, s.draw, s.n_val) for s in groups["m1-pilot"]} == {
        (i, d, n) for i in ("pool-000", "pool-003", "pool-007", "pool-029") for d in (0, 1) for n in (200, 2000, 20000)}
    assert {(s.instance_id, s.draw, s.n_val) for s in groups["m1-probe"]} == {
        (i, 0, 2000) for i in ("pool-002", "pool-004", "pool-006", "pool-008", "pool-009", "pool-010", "pool-013",
                               "pool-035")}
    assert {(s.proposer.provider, s.proposer.model, s.proposer.tier) for s in pilot.loops} == {
        ("deepinfra", providers.DEEPSEEK, "default")}
    shake = load("m1-shakedown.json")
    assert [(s.proposer.label, s.proposer.tier, s.K) for s in shake.loops] == [("ds", "default", 5),
                                                                               ("ds-flex", "flex", 5)]
    ctrl = load("m1-controls.json")
    by_label = {}
    for s in ctrl.loops:
        by_label.setdefault(s.proposer.label, []).append(s)
        assert s.proposer.eval_mode == "host" and s.K == 100
    assert {k: len(v) for k, v in by_label.items()} == {"c2": 24, "c3r": 24, "c3t": 24, "c5": 24, "c5-local": 12,
                                                        "c5-global": 12}
    assert {s.proposer.params.get("mix") for s in ctrl.loops if s.proposer.kind == "c5"} == set(config.C5_MIXES)
    assert {s.draw for s in by_label["c5-local"] + by_label["c5-global"]} == {0}
    dry = load("m1-dryrun.json")
    assert sorted((s.proposer.label, s.n_val) for s in dry.loops) == [
        ("c2", 200), ("c3r", 200), ("c3t", 200), ("c5", 200), ("fake", 200), ("fake", 20000)]
    assert {s.proposer.params.get("script") for s in dry.loops if s.proposer.kind == "scripted"} == {"default"}
    # the primary proposer from 2026-10-08: the DeepSeek pilot's grid and settings, the proposer changed
    luna = load("m1-pilot-luna.json")
    assert luna.experiments == pilot.experiments and luna.max_usd == 40.0
    assert luna.loops_in_flight == pilot.loops_in_flight and luna.milestone == pilot.milestone
    assert [replace(s, proposer=pilot.loops[0].proposer) for s in luna.loops] == list(pilot.loops)
    assert {(s.proposer.label, s.proposer.provider, s.proposer.model, s.proposer.tier, s.proposer.reasoning_effort,
             s.proposer.max_tokens, s.proposer.temperature) for s in luna.loops} == {
        ("luna-flex", "openai", providers.GPT_LUNA, "flex", "medium", 16_000, None)}
    raw, raw_luna = (json.loads((CONFIGS / n).read_text(encoding="utf-8")) for n in ("m1-pilot.json",
                                                                                     "m1-pilot-luna.json"))
    assert {k: v for k, v in raw_luna.items() if k not in ("comment", "max_usd", "proposer")} == {
        k: v for k, v in raw.items() if k not in ("comment", "max_usd", "proposer")}
    smoke = load("m1-smoke2.json")
    assert {(s.instance_id, s.n_val) for s in smoke.loops} == {(i, n) for i in ("pool-000", "pool-003", "pool-007")
                                                              for n in (200, 2000)}
    assert {(s.proposer.label, s.proposer.provider, s.proposer.model, s.proposer.tier, s.proposer.reasoning_effort)
            for s in smoke.loops} == {("glm", "deepinfra", providers.GLM, "default", "high")}
    assert smoke.max_usd == 50.0  # at the M1 cap (2026-10-05), raised with it on 2026-10-08
    # the restarted luna pilot (§4.6, 2026-10-09): m1-pilot-luna.json with the predict headroom rule at 0.8, nothing
    # else changed (the same loop ids; the run id changes)
    h80 = load("m1-pilot-luna-h80.json")
    assert (h80.experiments, h80.max_usd, h80.loops_in_flight, h80.milestone) == (
        luna.experiments, luna.max_usd, luna.loops_in_flight, luna.milestone)
    assert [replace(s, accept_predict_headroom=None) for s in h80.loops] == list(luna.loops)
    assert {s.accept_predict_headroom for s in h80.loops} == {0.8} and h80.loop_ids() == luna.loop_ids()
    raw_h80 = json.loads((CONFIGS / "m1-pilot-luna-h80.json").read_text(encoding="utf-8"))
    assert raw_h80.pop("accept_predict_headroom") == 0.8 and "headroom" in raw_h80["comment"]
    assert {k: v for k, v in raw_h80.items() if k != "comment"} == {k: v for k, v in raw_luna.items()
                                                                     if k != "comment"}
    front = load("m1-frontier.json")
    assert front.max_usd == 50.0  # the same
    assert [(s.instance_id, s.n_val, s.proposer.provider, s.proposer.model, s.proposer.tier) for s in front.loops] == [
        ("pool-000", 200, "openai", providers.GPT_SOL, "flex"), ("pool-007", 2000, "openai", providers.GPT_SOL, "flex")]
    # §4.6, the researcher's decision of 2026-10-09: the GLM-5.3 smoke and the frontier loops get the rule at the
    # restarted pilot's share, so they keep the primary pilot's design; every one of their cells is a cell of the luna
    # pilot (the same settings but the proposer)
    for name, cfg in (("m1-smoke2.json", smoke), ("m1-frontier.json", front)):
        raw_cfg = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
        assert raw_cfg["accept_predict_headroom"] == 0.8 and "the researcher's decision of 2026-10-09" in \
            raw_cfg["comment"]
        assert {s.accept_predict_headroom for s in cfg.loops} == {0.8}
        h80_by_cell = {(s.instance_id, s.draw, s.n_val): s for s in h80.loops if s.experiment == "m1-pilot"}
        for s in cfg.loops:
            assert replace(s, proposer=h80.loops[0].proposer, experiment="m1-pilot") == \
                h80_by_cell[(s.instance_id, s.draw, s.n_val)], (name, s.loop_id)


def test_every_stage_file_names_loops_of_its_config():
    seen: dict[str, list[str]] = {}
    for stage, (name, n) in STAGES.items():
        ids = config.read_selection(CONFIGS / stage)
        assert len(ids) == n == len(set(ids)), stage
        load(name).select(ids)  # refuses an id that is not a loop of the config
        seen.setdefault(name, []).extend(ids)
    pilot = load("m1-pilot.json")
    s1, s2 = (config.read_selection(CONFIGS / f) for f in ("m1-pilot-stage1.txt", "m1-pilot-stage2.txt"))
    assert s1 == ["pilot-pool-000-d0-n200-F1-D1-K100-ds", "pilot-pool-003-d0-n2000-F1-D1-K100-ds",
                  "pilot-pool-007-d0-n20000-F1-D1-K100-ds", "pilot-pool-029-d0-n200-F1-D1-K100-ds"]
    pilot_ids = {s.loop_id for s in pilot.loops if s.experiment == "m1-pilot"}
    probes = [i for i in s2 if i not in pilot_ids]
    assert set(s1) | (set(s2) & pilot_ids) == pilot_ids and not set(s1) & set(s2)  # stage 2: the other 20
    assert probes == [f"pilot-{i}-d0-n2000-F1-D1-K100-ds" for i in ("pool-002", "pool-004", "pool-006", "pool-008")]
    assert config.read_selection(CONFIGS / "m1-controls-stage1.txt") == [
        "pilot-pool-000-d0-n200-F1-D1-K100-c2", "pilot-pool-003-d0-n2000-F1-D1-K100-c3r",
        "pilot-pool-007-d0-n20000-F1-D1-K100-c3t", "pilot-pool-029-d0-n200-F1-D1-K100-c5"]
    assert sorted(seen["m1-frontier.json"]) == sorted(load("m1-frontier.json").loop_ids())  # one loop per file
    # the luna pilot's stages: the DeepSeek pilot's, loop for loop, with the new proposer label
    for f in ("stage1", "stage2"):
        old, new = (config.read_selection(CONFIGS / f"m1-pilot{x}-{f}.txt") for x in ("", "-luna"))
        assert new == [i.removesuffix("-ds") + "-luna-flex" for i in old] and all(i.endswith("-ds") for i in old)
        # the restarted pilot's stages (§4.6): the luna pilot's, loop for loop
        assert config.read_selection(CONFIGS / f"m1-pilot-luna-h80-{f}.txt") == new
    assert config.read_selection(CONFIGS / "m1-smoke2-stage1.txt") == [
        "pilot-pool-000-d0-n200-F1-D1-K100-glm", "pilot-pool-007-d0-n2000-F1-D1-K100-glm"]


@pytest.fixture
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the budget check made a network call")

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)


def _plan(tmp_path, name: str, stage: str | None = None) -> budget.Plan:
    """The runner's budget check of a config (or one stage of it) on an empty costs.csv and no ledger: the config's
    own sizing, which must not depend on how much has been spent when the test runs (the next test covers that)."""
    csv = tmp_path / "costs.csv"
    if not csv.exists():
        csv.write_text(",".join(llm.COLUMNS) + "\n", encoding="utf-8", newline="\n")
    roots = runner.Roots(raw=tmp_path / "raw", committed=tmp_path / "committed", costs_csv=csv)
    only = config.read_selection(CONFIGS / stage) if stage else None
    return runner.budget_check(load(name), only, roots=roots)


def test_planning_reservations_fit_the_piece_and_the_m1_cap(tmp_path, no_network):
    # pieces 1 to 5 ($50 + $100 + $100 + $181 + $69: 2026-10-14 (late night), item 7, piece 3 applied on 2026-10-23,
    # S1, piece 4, approved 2026-11-11, applied on M3 day, and piece 5, approved 2026-11-30, the Sonnet block); the
    # M1 cap, raised from $40 on 2026-10-08, to $70 on 2026-10-20 (D2) and to $110 on 2026-10-22, is above the
    # configs' $50 max_usd, which still binds (the second-proposer pilot's max_usd is the $250 then approved in all,
    # so M1's cap binds it)
    assert llm.APPROVED_USD == 500.0 and budget.MILESTONE_CAPS["M1"] == 110.0
    plans = {name: _plan(tmp_path, name) for name in LOOPS}
    for name, pl in plans.items():
        cfg = load(name)
        for s in cfg.loops:
            if s.proposer.kind == "llm":
                want = PER_CALL[s.proposer.label] * s.max_attempts * budget.RESERVE_FACTOR
                assert pl.per_loop[s.loop_id] == pytest.approx(want, rel=1e-9)
        assert pl.reserve == pytest.approx(sum(pl.per_loop.values()))
        assert pl.limit == min(llm.APPROVED_USD, cfg.max_usd if cfg.max_usd is not None else llm.APPROVED_USD)
        assert pl.cap == 110.0
        assert pl.spend.total == 0.0
        if name != "m1-smoke2.json":
            assert pl.fits, (name, pl.message())
    assert plans["m1-pilot.json"].reserve == pytest.approx(26.77, abs=0.01)  # §7.3: $26.8 for the 32 loops
    assert plans["m1-pilot-luna.json"].reserve == pytest.approx(33.167, abs=1e-3)  # $33.17 for the 32 loops
    assert plans["m1-pilot-luna-h80.json"].reserve == plans["m1-pilot-luna.json"].reserve  # the rule costs no call
    for name in ("m1-smoke2.json", "m1-frontier.json"):  # nor in the configs that got it on 2026-10-09
        raw = json.loads((CONFIGS / name).read_text(encoding="utf-8"))
        assert raw.pop("accept_predict_headroom") == 0.8
        no_rule = config.parse_config(raw)
        assert budget.plan(list(no_rule.loops), {}, budget.Spend(0.0, 0.0, 0.0, 0.0), no_rule.max_usd,
                           "M1").reserve == plans[name].reserve
    assert plans["m1-shakedown.json"].reserve == pytest.approx(0.0803, abs=1e-4)  # §7.3, §10.2: $0.08 (B6)
    # GLM-5.3 at list prices: $15.98 a loop, so never all 6 at once ($95.89; 3 of them fit the $50 limits with nothing
    # spent) and stage 1's 2 only while recorded spend is at most $18.04
    smoke = plans["m1-smoke2.json"]
    assert smoke.reserve == pytest.approx(95.887, abs=1e-3) and not smoke.fits and smoke.loops_fit == 3
    assert plans["m1-controls.json"].reserve == plans["m1-dryrun.json"].reserve == 0.0  # no paid call
    # the frontier: both loops at once ($41.46) fit the $50 limits only with up to $8.54 of earlier spend (the next
    # test), so they run one at a time, last in M1; each loop alone fits
    front = plans["m1-frontier.json"]
    assert front.reserve == pytest.approx(41.4588, abs=1e-3) and front.fits and front.loops_fit == 2
    for stage in ("m1-frontier-loop1.txt", "m1-frontier-loop2.txt"):
        pl = _plan(tmp_path, "m1-frontier.json", stage)
        assert pl.fits and pl.reserve == pytest.approx(20.7294, abs=1e-4), pl.message()  # §7.3: $20.73
    for stage, name, want in (("m1-pilot-stage1.txt", "m1-pilot.json", None),
                              ("m1-pilot-luna-stage1.txt", "m1-pilot-luna.json", 4.1459),
                              ("m1-pilot-luna-stage2.txt", "m1-pilot-luna.json", 24.8752),
                              ("m1-pilot-luna-h80-stage1.txt", "m1-pilot-luna-h80.json", 4.1459),
                              ("m1-pilot-luna-h80-stage2.txt", "m1-pilot-luna-h80.json", 24.8752),
                              ("m1-smoke2-stage1.txt", "m1-smoke2.json", 31.9623)):
        pl = _plan(tmp_path, name, stage)
        assert pl.fits and (want is None or pl.reserve == pytest.approx(want, abs=1e-4)), (stage, pl.message())


def test_how_much_earlier_spend_each_paid_config_leaves_room_for():
    """max_usd caps recorded spend (costs.csv and every unbatched ledger), so each paid stage fits only while the M1
    spend before it stays below min(max_usd, the approved pieces, the M1 cap) minus its reservation: the
    frontier's one loop with up to $29.27 before it, both with up to $8.54."""
    def fits(name: str, spent: float, stage: str | None = None) -> bool:
        cfg = load(name)
        sel = cfg.select(config.read_selection(CONFIGS / stage) if stage else None)
        return budget.plan(sel, {}, budget.Spend(spent, spent, 0.0, 0.0), cfg.max_usd, "M1").fits

    for stage in ("m1-frontier-loop1.txt", "m1-frontier-loop2.txt"):
        assert fits("m1-frontier.json", 29.2, stage) and not fits("m1-frontier.json", 29.3, stage)
    assert fits("m1-frontier.json", 8.5) and not fits("m1-frontier.json", 8.6)  # both frontier loops at once
    assert fits("m1-smoke2.json", 18.0, "m1-smoke2-stage1.txt") and not fits("m1-smoke2.json", 18.1,
                                                                               "m1-smoke2-stage1.txt")
    assert not fits("m1-smoke2.json", 0.0)  # all 6 GLM-5.3 loops never fit at once
    cfg = load("m1-smoke2.json")  # one GLM-5.3 loop alone: up to $34.02 before it
    one = cfg.select([cfg.loop_ids()[0]])
    assert budget.plan(one, {}, budget.Spend(34.0, 34.0, 0.0, 0.0), cfg.max_usd, "M1").fits
    assert not budget.plan(one, {}, budget.Spend(34.05, 34.05, 0.0, 0.0), cfg.max_usd, "M1").fits
    assert fits("m1-pilot.json", 3.2) and not fits("m1-pilot.json", 3.3)
    assert fits("m1-pilot-luna.json", 6.8) and not fits("m1-pilot-luna.json", 6.9)  # all 32 at once
    assert fits("m1-pilot-luna.json", 15.1, "m1-pilot-luna-stage2.txt") and not fits("m1-pilot-luna.json", 15.2,
                                                                                      "m1-pilot-luna-stage2.txt")
    assert fits("m1-pilot-luna-h80.json", 6.8) and not fits("m1-pilot-luna-h80.json", 6.9)
    assert fits("m1-pilot-luna-h80.json", 15.1, "m1-pilot-luna-h80-stage2.txt") and \
        not fits("m1-pilot-luna-h80.json", 15.2, "m1-pilot-luna-h80-stage2.txt")
    assert fits("m1-shakedown.json", 0.9) and not fits("m1-shakedown.json", 0.95)


def test_the_runner_accepts_the_pinned_proposers_and_refuses_unpinned_stand_ins(monkeypatch):
    """§7.1: gpt-6-luna, GLM-5.3 and gpt-6.1-sol are pinned (2026-10-08), so a paid loop accepts them
    (``providers.check_paid``, which the runner's paid start-up calls) and their specs carry the pinned returned
    model. A still-unpinned stand-in in place of a pinned model is refused: DeepSeek-V4.1-Flash on DeepInfra, and on
    OpenAI, which registers no unpinned model since sol's pin, the test-local copy's stand-in
    (``loop_fakes.unpinned_openai``)."""
    for name, provider in (("m1-pilot-luna.json", "openai"), ("m1-pilot-luna-h80.json", "openai"),
                           ("m1-smoke2.json", "deepinfra"),
                           ("m1-frontier.json", "openai"), ("m1-shakedown.json", "deepinfra"),
                           ("m1-pilot.json", "deepinfra")):
        for s in load(name).loops:  # luna, GLM-5.3 and sol pinned 2026-10-08; DeepSeek by the M0 smoke calls
            assert providers.check_paid(s.proposer).name == provider, name
    for name, want in (("m1-pilot.json", (providers.DEEPSEEK,)), ("m1-pilot-luna.json", ("gpt-6-luna",)),
                       ("m1-smoke2.json", ("zai-org/GLM-5.3",)), ("m1-frontier.json", ("gpt-6.1-sol",))):
        assert runner.with_expected_models(load(name).loops[0].proposer).expected_returned_model == want, name
    unpinned_openai(monkeypatch)
    for name, stand_in in (("m1-pilot-luna.json", UNPINNED_OPENAI_MODEL), ("m1-frontier.json", UNPINNED_OPENAI_MODEL),
                           ("m1-smoke2.json", providers.DEEPSEEK41)):
        p = replace(load(name).loops[0].proposer, model=stand_in)
        providers.get(p.provider).price(p.model, p.tier)  # priced
        with pytest.raises(providers.ProviderError, match="not pinned"):
            providers.check_paid(p)
        assert runner.with_expected_models(p).expected_returned_model is None
    assert UNPINNED_OPENAI_MODEL not in providers.OPENAI.expected_returned_model  # never a real registry entry


# each committed config's proposer with a still-unpinned stand-in model (every committed one is pinned)
UNPINNED = [("m1-frontier.json", UNPINNED_OPENAI_MODEL), ("m1-pilot-luna.json", UNPINNED_OPENAI_MODEL),
            ("m1-smoke2.json", providers.DEEPSEEK41)]


@pytest.mark.parametrize("name,stand_in", UNPINNED)
def test_the_runner_s_paid_start_up_refuses_an_unpinned_proposer(name, stand_in, tmp_path, loop_data, monkeypatch):
    """Each committed config's proposer with a still-unpinned stand-in model (on OpenAI, the test-local copy's), run
    through the runner's paid start-up (a clean tree and the red-team gate passed, so the registry check is what
    refuses), on the test grid: refused before paid.lock, before any key is read and before any committed file is
    written."""
    proposer = asdict(load(name).loops[0].proposer)
    proposer["model"] = stand_in
    if proposer["provider"] == "openai":
        unpinned_openai(monkeypatch)
    cfg = config.parse_config(config_dict(K=2, max_attempts=3, proposer=proposer, max_usd=5.0))
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "t", "git_dirty_tracked": False,
                                                              "git_untracked_code": False})
    bypass_sandbox_gates(monkeypatch.setattr)
    with pytest.raises(runner.RunRefused, match="not pinned"):
        runner.Session(cfg, "unpinned", runner.Options(), rts, loop_data).run()
    assert not (rts.raw / "paid.lock").exists() and not (rts.committed / "unpinned" / "meta.json").exists()


@pytest.mark.parametrize("name,key_env", [("m1-pilot-luna.json", "OPENAI_API_KEY"),
                                          ("m1-smoke2.json", "DEEPINFRA_API_KEY"),
                                          ("m1-frontier.json", "OPENAI_API_KEY")])
def test_the_runner_s_paid_start_up_gets_past_the_registry_with_the_pinned_proposers(name, key_env, tmp_path,
                                                                                      loop_data, monkeypatch):
    """The committed luna, GLM-5.3 and gpt-6.1-sol proposers, pinned on 2026-10-08, pass the registry check of the
    runner's paid start-up: with no key anywhere, the next step refuses them for the missing key (not for a pin),
    paid.lock is released and no committed file is written."""
    proposer = asdict(load(name).loops[0].proposer)
    cfg = config.parse_config(config_dict(K=2, max_attempts=3, proposer=proposer, max_usd=5.0))
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "t", "git_dirty_tracked": False,
                                                              "git_untracked_code": False})
    monkeypatch.delenv(key_env, raising=False)
    bypass_sandbox_gates(monkeypatch.setattr)
    with pytest.raises(runner.RunRefused, match=f"{key_env} is not set"):
        runner.Session(cfg, "pinned", runner.Options(), rts, loop_data).run()
    assert not (rts.raw / "paid.lock").exists() and not (rts.committed / "pinned" / "meta.json").exists()


def test_the_control_kinds_are_no_longer_refused():
    for name in ("m1-controls.json", "m1-dryrun.json"):
        runner.refuse_unsupported(list(load(name).loops), fake_sandbox=False)
        runner.refuse_unsupported(list(load(name).loops), fake_sandbox=True)
    with pytest.raises(runner.RunRefused, match="scripted replies only"):
        runner.refuse_unsupported(list(load("m1-pilot.json").loops), fake_sandbox=True)


# the second-proposer pilot (results/decisions.md, 2026-10-22): its max_usd rests on `runner budget` on the N100 that
# day (costs.csv's 1,263 data rows then: the last one is the diagnostic's, after the 285H pilots' 14 of #121)
PILOT_SPENT, PILOT_ROWS, PILOT_M1 = 46.989, 1263, 45.86


def test_the_second_proposer_pilot_is_the_smoke_config_on_its_4_unrun_loops_at_low(tmp_path, no_network):
    """GLM-5.3 at effort low on the second-proposer smoke test's 4 loops that never ran (its pool-000 loops ran as the
    285H's GLM-5.3 trial), on the N100 (no machine key), as M1; everything else is m1-smoke2.json's. max_usd is set
    once to the $250 approved in all, so other machines' rows merging later cannot refuse part of the reservation; the
    limits that bind are M1's $110 cap and the approved pieces ($150 when it ran, $250 from 2026-10-23, S1), and,
    from M3 day ($431 with piece 4; $500 from 2026-11-30 with piece 5), its max_usd of $250; the reservation fits them
    with the spend when it was set and with $30 more of other milestones' spend."""
    import json

    raw, src = (json.loads((CONFIGS / n).read_text(encoding="utf-8"))
                for n in ("m1-second-proposer-pilot.json", "m1-smoke2.json"))
    changed = {k for k in set(raw) | set(src) if raw.get(k) != src.get(k)}
    assert changed == {"comment", "experiment", "instances", "loops_in_flight", "max_usd", "proposer"}
    assert {k for k in raw["proposer"] if raw["proposer"][k] != src["proposer"][k]} == {"label", "reasoning_effort"}
    assert (raw["proposer"]["reasoning_effort"], raw["proposer"]["label"]) == ("low", "glm-low")
    assert (raw["experiment"], raw["loops_in_flight"], "machine" in raw) == ("m1-second-proposer-pilot", 4, False)
    cfg, smoke = load("m1-second-proposer-pilot.json"), load("m1-smoke2.json")
    cells = {(s.namespace, s.instance_id, s.draw, s.n_val) for s in cfg.loops}
    ran = {("pilot", "pool-000", 0, 200), ("pilot", "pool-000", 0, 2000)}  # h285-trial-glm-20261015 (costs.csv)
    assert cells == {(s.namespace, s.instance_id, s.draw, s.n_val) for s in smoke.loops} - ran
    assert cells == {("pilot", i, 0, n) for i in ("pool-003", "pool-007") for n in (200, 2000)}
    for s in cfg.loops:
        p = s.proposer
        assert (p.provider, p.model, p.tier, p.max_tokens, p.temperature) == ("deepinfra", providers.GLM, "default",
                                                                               16_000, None)
        assert (s.K, s.max_attempts, s.accept_predict_headroom, s.machine) == (100, 150, 0.8, None)  # the N100
        assert s.loop_id.endswith("-glm-low")
    providers.check_paid(cfg.loops[0].proposer)  # pinned, and low is an effort GLM-5.3 runs as sent
    # the spend when it was set (`runner budget`: costs.csv's first PILOT_ROWS data rows); max_usd 250, the $250 then
    # approved in all, so M1's cap and max_usd bind (the approved pieces are $431 from M3 day, piece 4, and $500 from
    # 2026-11-30, piece 5)
    lines = (CONFIGS.parents[1] / "results" / "costs.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    head = tmp_path / "costs.csv"
    head.write_text("".join(lines[:PILOT_ROWS + 1]), encoding="utf-8")
    m1 = llm.spent_usd(head, "M1")
    assert round(llm.spent_usd(head), 3) == PILOT_SPENT and round(m1, 2) == PILOT_M1
    reserve = budget.plan(list(cfg.loops), {}, budget.Spend(0.0, 0.0, 0.0, 0.0), None, "M1").reserve
    assert reserve == pytest.approx(4 * PER_CALL["glm-low"] * 150 * budget.RESERVE_FACTOR, rel=1e-9)
    assert round(reserve, 2) == 63.92 and cfg.max_usd == 250.0
    for other in (0.0, 30.0):  # other milestones' rows (the 285H's grid) merged before the launch
        pl = budget.plan(list(cfg.loops), {}, budget.Spend(PILOT_SPENT + other, m1, 0.0, 0.0), cfg.max_usd, "M1")
        assert pl.fits and pl.limit == cfg.max_usd == 250.0 < llm.APPROVED_USD and pl.cap == 110.0, other
    assert m1 + reserve <= 110.0 < m1 + reserve + 0.25  # M1's cap is what binds, with $0.22 to spare
    assert "max_usd 250:" in raw["comment"] and f"${PILOT_SPENT:.3f}" in raw["comment"]
    assert "(decisions 2026-10-20, D1)" in raw["comment"] and "M1's $110 cap" in raw["comment"]
    assert "2026-10-22" in raw["comment"] and "--prereg-version e15508966955" in raw["comment"]
