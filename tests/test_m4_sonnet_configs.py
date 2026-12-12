"""The exploratory Claude Sonnet 5.5 proposer arm's configs (harness/configs/m4-sonnet-*.json; the researcher's
answers of 2026-11-30, results/decisions.md, 2026-11-30): its 2-loop pilot, its block (option 2) with the block's 29
session lists, and its pass bars.

The pilot (m4-sonnet-pilot.json, run id m4-sonnet-pilot-20261130) is the GLM-5.3 block's config
(m3-second-proposer.json) with only its comment, milestone (M4), loops in flight (2), proposer (claude-sonnet-5-5 at
effort medium, label sonnet-medium) and groups (pool-004 and pool-013 at n = 200, main draw 0) changed, so the prompt,
the disclosure, F1, K = 100, the 0.8 headroom rule, prefix scoring and the machine are the GLM block's. Its two loops
are kept as 2 of the arm's loops (namespace main): each is a cell of both the GLM-5.3 block's and the luna F1 grid's
committed partitions, with the GLM loop's design factors but the proposer's, the GLM block's template version and its
llm science hash. Every loop passes the runner's spec checks (``runner.pin_specs`` with stand-in SCM data, as
tests/test_m3_configs.py pins, and ``runner.refuse_unsupported``). Sonnet was pinned on 2026-11-30 (its smoke calls,
m4-sonnet-smoke-20261130, and the researcher's decision), so a paid loop takes it and its loops carry the pinned
returned model. The runner's planning guard holds about $55.54 a loop, so the pilot fitted under the then approved $431
only with M4's cap above its $111.09 hold: it fits with the cap at $120 (raised from $40 on 2026-11-30 by the
researcher's spend answer) and fits no loop at the old $40 (both set in the test).

The block (m4-sonnet-opt2.json, run id m4-sonnet-opt2-20261130; the researcher's spend answer of 2026-11-30, 21:20 UTC,
asked alone: "yes on option 2 set up this way") is the pilot's config with only its comment and groups changed: the
GLM-5.3 subset's other 58 cells (all 60 less the pilot's two), so every loop pins what the pilot's config would pin for
the same cell. Its groups list the cells in the block's fixed order (Claude's choice, made before any block outcome),
and the 29 session lists in harness/configs/m4-sonnet-sessions/ cut that order into pairs: stage A (p01-p11, 22 loops:
n = 200 and n = 2,000 at draws 0-1), a pause in which the researcher is asked, then stage B (p12-p29, 36 loops: draws
2-4). Piece 5 ($69) makes the approved total $500 and M4's cap is $270: a pair's hold ($111.09) fits while the
recorded spend is at most $388.91 and M4's at most $158.91; past those a session's pair is refused, and a single loop
($55.54) still fits up to $444.46 and $214.46. The bars file loads with analysis.m3_ops's loader and holds the bars for
the arm's label. No key, network or master seed is read.
"""

from __future__ import annotations

import argparse
import json
import re

import pytest

from analysis import m3_ops
from bottomless.seeds import REPO_ROOT
from harness import budget, config, llm, providers, runner
from test_m3_configs import CONFIGS, PIECE4, PIECE5, PIECES_BEFORE_4, load, raw, scm_stand_in

# the arm's run configs (loops each) and the files beside them that are not run configs (the pass bars)
M4_SONNET_LOOPS = {"m4-sonnet-pilot.json": 2, "m4-sonnet-opt2.json": 58}
M4_SONNET_NOT_RUN = ("m4-sonnet-bars.json",)
PILOT, BARS, GLM_CONFIG = "m4-sonnet-pilot.json", "m4-sonnet-bars.json", "m3-second-proposer.json"
BLOCK = "m4-sonnet-opt2.json"
PILOT_RUN, BLOCK_RUN = "m4-sonnet-pilot-20261130", "m4-sonnet-opt2-20261130"
RUN_IDS = {PILOT: PILOT_RUN, BLOCK: BLOCK_RUN}
LABEL = "sonnet-medium"
SONNET = {"label": LABEL, "kind": "llm", "provider": "anthropic", "model": "claude-sonnet-5-5",
          "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default", "temperature": None}
SIX = ("pool-002", "pool-004", "pool-006", "pool-013", "pool-029", "pool-035")  # the GLM-5.3 subset's instances
PILOT_CELLS = {("pool-004", 0, 200), ("pool-013", 0, 200)}  # (instance, draw, n)
GLM_CELLS = {(i, d, n) for i in SIX for d in range(5) for n in (200, 2000)}  # the GLM-5.3 subset's 60
# the block's fixed order (Claude's choice, made before any block outcome): n = 200 at draws 0-1 in plan section 5's
# option-1 order (the pilot's two cells left out), then eight units of six, each in SIX's order
OPTION1_ORDER = [("pool-002", 0, 200), ("pool-006", 0, 200), ("pool-029", 0, 200), ("pool-035", 0, 200),
                 ("pool-004", 1, 200), ("pool-002", 1, 200), ("pool-006", 1, 200), ("pool-013", 1, 200),
                 ("pool-029", 1, 200), ("pool-035", 1, 200)]
UNITS = ((2000, 0), (2000, 1), (200, 2), (2000, 2), (200, 3), (2000, 3), (200, 4), (2000, 4))  # (n, draw)
BLOCK_ORDER = OPTION1_ORDER + [(i, d, n) for n, d in UNITS for i in SIX]
EXPECTED_CELLS = {PILOT: PILOT_CELLS, BLOCK: GLM_CELLS - PILOT_CELLS}
SESSIONS = CONFIGS / "m4-sonnet-sessions"
N_SESSIONS, STAGE_A = 29, 11  # stage A: sessions p01-p11; the pause; stage B: p12-p29
# the keys the pilot may change from the GLM-5.3 block's config (code_changes.md A11), and the block from the pilot's
CHANGED_KEYS = {"comment", "milestone", "loops_in_flight", "max_usd", "namespace", "proposer", "groups"}
BLOCK_CHANGED_KEYS = {"comment", "groups"}
LOOPS = REPO_ROOT / "results" / "loops"
GLM_META = LOOPS / "m3-second-proposer" / "meta.json"
GLM_TEMPLATE = "66abc33ef6636d33ee61a1c5636815df4063f6544fd99f47a7953dc322120d34"
GLM_LLM_HASH = "4395d93eb58229df35437bda8421411bd8b94839558d261eaecf43b636e7c059"
LOOP_ID = re.compile(r"^(?P<ns>[a-z]+)-(?P<inst>pool-\d{3})-d(?P<d>\d+)-n(?P<n>\d+)-F1-D1-K100-(?P<label>[a-z0-9-]+)$")


def partition_cells(run: str) -> set[tuple]:
    """(namespace, instance, draw, n) of every F1 D1 K = 100 loop a committed run's partition.json lists."""
    ids = json.loads((LOOPS / run / "partition.json").read_text(encoding="utf-8"))["loops"]
    return {(m["ns"], m["inst"], int(m["d"]), int(m["n"])) for m in map(LOOP_ID.match, ids) if m}


def cell_id(cell: tuple) -> str:
    i, d, n = cell
    return f"main-{i}-d{d}-n{n}-F1-D1-K100-{LABEL}"


def session_file(k: int):
    return SESSIONS / f"m4-sonnet-opt2-p{k:02d}.txt"


def session_lists() -> list[list[str]]:
    """The 29 lists as the runner reads an --only-file list (``config.read_selection``), in order."""
    return [config.read_selection(session_file(k)) for k in range(1, N_SESSIONS + 1)]


def with_groups(name: str, groups: list) -> config.RunConfig:
    """``name``'s committed config with ``groups`` in place of its own, parsed as the runner parses a config."""
    return config.parse_config({**raw(name), "groups": groups})


def pin(loops) -> list[config.LoopSpec]:
    return runner.pin_specs(list(loops), scm_stand_in())[0]


@pytest.fixture(scope="module")
def pinned() -> dict[str, list[config.LoopSpec]]:
    return {name: pin(load(name).loops) for name in M4_SONNET_LOOPS}


def test_the_files_load_and_every_loop_pins(pinned):
    """1. The arm's files are exactly the planned ones; each run config loads with ``config.load_config``, and its
    loops pass ``runner.pin_specs`` with stand-in data and ``runner.refuse_unsupported``."""
    assert sorted(p.name for p in CONFIGS.glob("m4-*.json")) == sorted([*M4_SONNET_LOOPS, *M4_SONNET_NOT_RUN])
    for name, n in M4_SONNET_LOOPS.items():
        cfg = load(name)
        assert len(cfg.loops) == n and cfg.milestone == "M4" and cfg.sha256 and cfg.has_paid_calls(), name
        assert cfg.experiments == ("m4-sonnet",) and cfg.machine == "h285", name
        assert f"Run id '{RUN_IDS[name]}'" in raw(name)["comment"], name
        runner.refuse_unsupported(list(cfg.loops), fake_sandbox=False)
        assert len(pinned[name]) == n
        for s in pinned[name]:
            assert s.is_pinned() and s.prereg_version is None, s.loop_id  # a run's --prereg-version sets it
            assert s.proposer.expected_returned_model == (providers.SONNET,), s.loop_id  # pinned 2026-11-30


def test_the_pilot_is_the_glm_blocks_config_but_the_listed_keys():
    """2. The raw JSON equals m3-second-proposer.json's except the listed keys: the same prompt, disclosure, F1,
    K = 100, headroom 0.8, prefix scoring and machine."""
    pilot, glm = raw(PILOT), raw(GLM_CONFIG)
    assert set(pilot) == set(glm)
    assert {k for k in pilot if pilot[k] != glm[k]} <= CHANGED_KEYS
    assert {k: pilot[k] for k in sorted(CHANGED_KEYS - {"comment"})} == {
        "groups": [{"experiment": "m4-sonnet", "instances": ["pool-004", "pool-013"], "n_val": [200], "draws": [0]}],
        "loops_in_flight": 2, "max_usd": 500.0, "milestone": "M4", "namespace": "main", "proposer": SONNET}
    for k in ("arms", "disclosure", "K", "accept_predict_headroom", "prefix_rows", "shadow_R", "full_scoring",
              "store_predictions", "max_attempts", "machine", "predict_time", "cv_seconds"):
        assert pilot[k] == glm[k], k


def test_the_block_is_the_pilots_config_but_its_comment_and_cells():
    """C4. The block's raw JSON equals the pilot's except its comment and groups: 2 loops in flight, max_usd 500 (the
    approved total), milestone M4, namespace main and the same proposer, so every science key is the pilot's (and so,
    by test 2, the GLM-5.3 block's but the listed keys). The comment names the run, the option and the approval, the
    stages and the pause, the bars file, the hold, where a pair stops fitting and how its two loops can then run one
    at a time (two single-id sessions; --loops-in-flight does not lower the hold), the hard ceilings, the deadline,
    and that the file is fixed from the run's first session."""
    block, pilot = raw(BLOCK), raw(PILOT)
    assert set(block) == set(pilot)
    assert {k for k in block if block[k] != pilot[k]} == BLOCK_CHANGED_KEYS
    assert (block["loops_in_flight"], block["max_usd"], block["milestone"], block["namespace"], block["proposer"]) == \
        (2, 500.0, "M4", "main", SONNET)
    assert {g["experiment"] for g in block["groups"]} == {"m4-sonnet"}
    c = block["comment"]
    for words in (f"Run id '{BLOCK_RUN}'", "option 2", "2026-11-30 21:20 UTC", "yes on option 2 set up this way",
                  "results/decisions.md, 2026-11-30 (night)", "Stage A: sessions p01-p11, 22 loops",
                  "a pause, in which the researcher is asked, on operational numbers only",
                  "Stage B: sessions p12-p29, 36 loops", "harness/configs/m4-sonnet-bars.json",
                  "about $55.54 a loop", "$111.09 for a session's 2 loops", "at most about $388.91",
                  "at most about $158.91", "whatever --loops-in-flight says", "up to about $444.46 and $214.46",
                  "--only with its first id, then --only with its second", "M4's cap ($270)", "the $500 limit",
                  "piece 5 ($69)", "from $431 to $500", "from $120 to $270", "expected about $120-150",
                  "no session starts unless it can end by 2026-12-05 10:00 UTC",
                  "none starts after 2026-12-05 08:00 UTC", "made before any block outcome",
                  "harness/configs/m4-sonnet-sessions/m4-sonnet-opt2-pNN.txt",
                  "This file is fixed from its run's first session"):
        assert words in c, words


def test_the_cells_are_in_both_committed_partitions():
    """3. Every main-namespace loop's (instance, draw, n) is a cell of the GLM-5.3 block's and the luna F1 grid's
    committed partitions; a pilot-namespace loop (D3 b, not chosen) would be in neither. The loop ids follow
    main-<inst>-d<d>-n<n>-F1-D1-K100-<label>."""
    glm, luna = partition_cells("m3-second-proposer"), partition_cells("m2-f1-grid")
    assert len(glm) == 60 and len(luna) == 360
    assert {(i, d, n) for ns, i, d, n in glm} == GLM_CELLS and {ns for ns, *_ in glm} == {"main"}
    for name, want in EXPECTED_CELLS.items():
        cfg = load(name)
        assert {(s.instance_id, s.draw, s.n_val) for s in cfg.loops} == want, name
        assert {s.namespace for s in cfg.loops} == {"main"}  # D3 a: the pilot's loops are kept as the arm's
        for s in cfg.loops:
            cell = (s.namespace, s.instance_id, s.draw, s.n_val)
            if s.namespace == "main":
                assert cell in glm and cell in luna, s.loop_id
            else:
                assert cell not in glm and cell not in luna, s.loop_id
            assert s.loop_id == f"{s.namespace}-{s.instance_id}-d{s.draw}-n{s.n_val}-F1-D1-K100-{LABEL}"


def test_the_block_covers_the_58_remaining_cells_in_its_fixed_order():
    """C5. The pilot's cells and the block's are together exactly option 2's 60 (the GLM-5.3 subset), with no overlap;
    the block's loops are its 58 in the fixed order, which the config's groups give as listed."""
    pilot, block = load(PILOT), load(BLOCK)
    p = [(s.instance_id, s.draw, s.n_val) for s in pilot.loops]
    b = [(s.instance_id, s.draw, s.n_val) for s in block.loops]
    assert len(b) == len(set(b)) == 58 and len(BLOCK_ORDER) == 58
    assert not set(p) & set(b) and set(p) | set(b) == GLM_CELLS
    assert b == BLOCK_ORDER
    assert block.loop_ids() == [cell_id(c) for c in BLOCK_ORDER]


def test_the_29_session_lists_cut_the_fixed_order_into_pairs():
    """The session lists: exactly p01-p29 in harness/configs/m4-sonnet-sessions/, each with exactly 2 loop ids, read
    as the runner reads an --only-file list; in order they are the block's 58 loops in its fixed order (the config's
    own), each once, none of the pilot's; the runner's selection keeps each list's order. Each header names the run,
    the list's number of 29, its stage, and that the order was fixed before any block outcome."""
    assert sorted(p.name for p in SESSIONS.iterdir()) == [session_file(k).name for k in range(1, N_SESSIONS + 1)]
    lists, block = session_lists(), load(BLOCK)
    assert [len(x) for x in lists] == [2] * N_SESSIONS
    flat = [i for x in lists for i in x]
    assert flat == [cell_id(c) for c in BLOCK_ORDER] == block.loop_ids()
    assert len(set(flat)) == 58 and not set(flat) & set(load(PILOT).loop_ids())
    for k, ids in enumerate(lists, start=1):
        assert [s.loop_id for s in block.select(ids)] == ids, k
        text = session_file(k).read_text(encoding="utf-8")
        header = " ".join(x[2:] for x in text.splitlines() if x.startswith("#"))
        assert text.startswith(f"# Session list {k} of 29 of run {BLOCK_RUN} (harness/configs/m4-sonnet-opt2.json;")
        assert "which Claude chose before any block outcome" in header, k
        assert f"loops {2 * k - 1}-{2 * k} of the block's 58" in header, k
        assert ("Stage A" if k <= STAGE_A else "Stage B (sessions p12-p29, 36 loops)") in header, k
        assert ("after it the run pauses" in header) == (k == STAGE_A), k


def test_stage_a_is_draws_0_and_1_and_stage_b_draws_2_to_4():
    """Stage A (p01-p11, before the pause) holds exactly the 10 remaining n = 200 cells at draws 0-1 and the 12
    n = 2,000 cells at draws 0-1 (22 loops); stage B (p12-p29) the 36 at draws 2-4."""
    lists = session_lists()

    def cells(ids: list[str]) -> set[tuple]:
        return {(m["inst"], int(m["d"]), int(m["n"])) for m in map(LOOP_ID.match, ids)}

    cells_a = cells([i for x in lists[:STAGE_A] for i in x])
    cells_b = cells([i for x in lists[STAGE_A:] for i in x])
    n200 = {(i, d, 200) for i in SIX for d in (0, 1)} - PILOT_CELLS
    n2000 = {(i, d, 2000) for i in SIX for d in (0, 1)}
    assert len(n200) == 10 and len(n2000) == 12
    assert cells_a == n200 | n2000 and len(cells_a) == 22
    assert cells_b == {(i, d, n) for i in SIX for d in (2, 3, 4) for n in (200, 2000)} and len(cells_b) == 36


def test_every_block_spec_is_what_the_pilots_config_pins_for_its_cell(pinned):
    """The same experiment: each block loop's pinned spec equals what the pilot's config pins for the same cell (the
    pilot's file with the block's groups), field by field (prompt and template version, F1, D1, K, the attempt cap,
    the model, effort, max_tokens, tier, the headroom rule, prefix scoring, the machine and its factor, the limits and
    the science hash); and the pilot's two specs equal what the block's config pins for those two cells (the block's
    file with the pilot's groups), so the kept pilot loops are the block's experiment."""
    as_pilot = pin(with_groups(PILOT, raw(BLOCK)["groups"]).loops)
    assert [s.loop_id for s in as_pilot] == [s.loop_id for s in pinned[BLOCK]]
    for mine, theirs in zip(pinned[BLOCK], as_pilot):
        assert mine == theirs, mine.loop_id
    as_block = pin(with_groups(BLOCK, raw(PILOT)["groups"]).loops)
    assert as_block == pinned[PILOT]
    s = pinned[BLOCK][0]
    assert (s.arm, s.disclosure, s.K, s.max_attempts, s.accept_predict_headroom, s.machine) == \
        ("F1", "D1", 100, 150, 0.8, "h285")
    assert {x.machine_time_factor for x in pinned[BLOCK]} == {x.machine_time_factor for x in pinned[PILOT]} == {0.292}
    assert all(x.proposer == pinned[PILOT][0].proposer for x in [*pinned[BLOCK], *pinned[PILOT]])


def test_the_design_factors_are_the_glm_loops_but_the_proposer():
    """4. Each loop's design factors equal the matching GLM-5.3 loop's, except provider, model and effort."""
    glm = {(s.instance_id, s.draw, s.n_val): s for s in load(GLM_CONFIG).loops}
    differ = ("provider", "model", "reasoning_effort")
    for name in M4_SONNET_LOOPS:
        for s in load(name).loops:
            mine, theirs = s.design_factors(), glm[(s.instance_id, s.draw, s.n_val)].design_factors()
            assert set(mine) == set(theirs)
            assert {k: v for k, v in mine.items() if k not in differ} == \
                {k: v for k, v in theirs.items() if k not in differ}, s.loop_id
            assert tuple(mine[k] for k in differ) == ("anthropic", "claude-sonnet-5-5", "medium")


def test_the_template_version_is_the_glm_blocks(pinned):
    """5. The pinned specs' template version is the GLM-5.3 block's (its meta.json)."""
    meta = json.loads(GLM_META.read_text(encoding="utf-8"))["start"]
    assert meta["template_version"] == GLM_TEMPLATE
    for name in M4_SONNET_LOOPS:
        assert {s.template_version for s in pinned[name]} == {GLM_TEMPLATE}, name


def test_the_loops_in_flight_fit_anthropics_concurrency():
    """6. Concurrency: the loops in flight are within the provider's process-wide request bound."""
    for name in M4_SONNET_LOOPS:
        cfg = load(name)
        assert cfg.loops_in_flight == 2 <= providers.get("anthropic").max_concurrency == 4
        assert cfg.loops_in_flight <= config.MAX_LOOPS_IN_FLIGHT


def test_a_paid_loop_takes_sonnet_now_that_it_is_pinned():
    """7. Pinned on 2026-11-30 (m4-sonnet-smoke-20261130 and the researcher's decision): ``providers.check_paid``
    takes the arm's proposer."""
    for name in M4_SONNET_LOOPS:
        spec = load(name).loops[0].proposer
        assert providers.check_paid(spec) is providers.get("anthropic"), name


def test_the_planning_hold_is_about_55_54_a_loop():
    """8. The planning worst call: 36,250 + 256 input tokens at the 1-hour cache-write rate ($4.00) and 16,000 of
    output at $10.00, times the "us" geo multiplier 1.1: $0.33663. Held for 150 attempts x 1.1: about $55.54 a loop,
    $111.09 for the pilot's 2 loops or a block session's pair."""
    spec = load(PILOT).loops[0].proposer
    worst = 1.1 * ((36250 + 256) * 4.00 + 16000 * 10.00) / 1e6
    assert (budget.PLANNING_INPUT_TOKENS, budget.TEMPLATE_TOKENS, budget.RESERVE_FACTOR) == (36250, 256, 1.1)
    assert budget.worst_call_usd(spec) == pytest.approx(worst) == pytest.approx(0.3366264)
    hold = 150 * budget.worst_call_usd(spec) * budget.RESERVE_FACTOR
    assert hold == pytest.approx(55.54, abs=0.005)
    pl = budget.plan(load(PILOT).loops, {}, budget.Spend(0.0, 0.0, 0.0, 0.0), 500.0, "M4")
    assert len(pl.per_loop) == 2 and all(v == pytest.approx(hold) for v in pl.per_loop.values())
    assert pl.reserve == pytest.approx(111.09, abs=0.005)
    block = load(BLOCK)
    pl = budget.plan(block.loops, {}, budget.Spend(0.0, 0.0, 0.0, 0.0), block.max_usd, block.milestone)
    assert len(pl.per_loop) == 58 and all(v == pytest.approx(hold) for v in pl.per_loop.values())
    assert block.loops[0].proposer == spec


def test_the_pilot_fitted_only_with_m4s_cap_above_its_hold(monkeypatch):
    """9. At a synthetic spend of $286 (M4 at $0), under the approved $431 then in force: the pilot's 2 loops fit
    with M4's cap at $120 (its cap for the smoke and the pilot), and none fits at $40 (M4's cap before them). Both caps
    are set in the test: M4's cap is $270 from the block's spend answer (2026-11-30, 21:20 UTC)."""
    cfg = load(PILOT)
    spend = budget.Spend(286.0, 0.0, 0.0, 0.0)
    assert budget.MILESTONE_CAPS["M4"] == 270.0  # $40, then $120 (07:11 UTC), then $270 (21:20 UTC), 2026-11-30
    monkeypatch.setitem(budget.MILESTONE_CAPS, "M4", 120.0)
    pl = budget.plan(cfg.loops, {}, spend, cfg.max_usd, cfg.milestone, PIECES_BEFORE_4 + PIECE4)
    assert (pl.limit, pl.cap) == (431.0, 120.0)
    assert pl.fits and pl.loops_fit == 2 and pl.summary()["loops_that_fit"] == 2
    monkeypatch.setitem(budget.MILESTONE_CAPS, "M4", 40.0)
    pl = budget.plan(cfg.loops, {}, spend, cfg.max_usd, cfg.milestone, PIECES_BEFORE_4 + PIECE4)
    assert (pl.limit, pl.cap) == (431.0, 40.0)
    assert not pl.fits and pl.loops_fit == 0 and pl.summary()["loops_that_fit"] == 0


def test_a_block_pair_fits_up_to_the_new_limits_less_its_hold():
    """C5. Under piece 5 (approved total $500 = $431 + $69) and M4's $270 cap, a 2-loop session (here the last, p29;
    every session's pair holds the same $111.09) fits at the session's start only while the recorded spend is at most
    min($500, max_usd $500) - $111.09 = $388.91 and M4's recorded spend at most $270 - $111.09 = $158.91. Past either,
    the pair is refused (the runner refuses the whole session) and one loop of it still fits, up to $444.46 total
    ($500 - $55.54) and $214.46 for M4 ($270 - $55.54). Under the old limits ($431, M4 $120) the pair fitted only up
    to $319.91 and $8.91. The spends are synthetic; the runner reads the recorded spend at each session's start."""
    assert PIECE5 == 69.0 and llm.APPROVED_USD == PIECES_BEFORE_4 + PIECE4 + PIECE5 == 500.0
    assert budget.MILESTONE_CAPS["M4"] == 270.0
    cfg = load(BLOCK)
    pair = cfg.select(session_lists()[-1])
    hold = budget.plan(pair, {}, budget.Spend(0.0, 0.0, 0.0, 0.0), cfg.max_usd, cfg.milestone).reserve
    one = hold / 2
    assert hold == pytest.approx(111.0867, abs=1e-4) and one == pytest.approx(55.5434, abs=1e-4)
    total_edge = min(llm.APPROVED_USD, cfg.max_usd) - hold
    m4_edge = budget.MILESTONE_CAPS["M4"] - hold
    assert round(total_edge, 2) == 388.91 and round(m4_edge, 2) == 158.91  # where pairs stop fitting
    assert round(500.0 - one, 2) == 444.46 and round(270.0 - one, 2) == 214.46  # where single loops stop fitting
    assert round(431.0 - hold, 2) == 319.91 and round(120.0 - hold, 2) == 8.91  # the old limits'

    def at(total: float, m4: float) -> budget.Plan:
        return budget.plan(pair, {}, budget.Spend(total, m4, 0.0, 0.0), cfg.max_usd, cfg.milestone)

    eps = 0.001
    for pl, fits, n in ((at(total_edge - eps, 0.0), True, 2), (at(total_edge + eps, 0.0), False, 1),
                        (at(m4_edge - eps, m4_edge - eps), True, 2), (at(m4_edge + eps, m4_edge + eps), False, 1),
                        (at(500.0 - one - eps, 0.0), False, 1), (at(500.0 - one + eps, 0.0), False, 0),
                        (at(270.0 - one - eps, 270.0 - one - eps), False, 1),
                        (at(270.0 - one + eps, 270.0 - one + eps), False, 0)):
        assert (pl.limit, pl.cap) == (500.0, 270.0)
        assert (pl.fits, pl.loops_fit) == (fits, n), (pl.spend.total, pl.spend.milestone)
    # past the pair's edge each of the list's loops still fits alone, as its own session (--only <id>): the guard holds
    # for every loop a session selects (budget.plan has no loops-in-flight input), so only a 1-id selection holds
    # $55.54; --only-file and --only merge, so a single-id session passes --only alone
    ids = session_lists()[-1]
    for i in ids:
        alone = budget.plan(cfg.select([i]), {}, budget.Spend(total_edge + eps, 0.0, 0.0, 0.0), cfg.max_usd,
                            cfg.milestone)
        assert alone.fits and alone.reserve == pytest.approx(one), i
    both = argparse.Namespace(only=[ids[0]], only_file=str(session_file(N_SESSIONS)))
    assert runner._only(both) == [ids[0], *ids]
    assert runner._only(argparse.Namespace(only=[ids[1]], only_file=None)) == [ids[1]]


def test_the_bars_file_loads_and_holds_the_arms_label():
    """10. The bars file loads through analysis.m3_ops's loader, for the pilot's run and the block's (it names no
    run), and has the bars for the arm's label: projected cost per loop $17.50, failures 25% and cut replies 5%
    (GLM-5.3's), and logging "all"."""
    for name, run in RUN_IDS.items():
        bars = m3_ops.load_bars(CONFIGS / BARS, run)
        labels = {s.proposer.label for s in load(name).loops}
        assert labels == {LABEL} and set(bars["by_label"]) == labels and bars["default"] == {}
        assert bars["by_label"][LABEL] == {"max_projected_cost_per_loop_usd": 17.5, "max_failure_share": 0.25,
                                           "max_cut_reply_share": 0.05}
        assert set(bars["by_label"][LABEL]) <= set(m3_ops.NUMERIC_BARS)
        assert bars["logging"] == list(m3_ops.PROBLEM_KINDS)
    assert "run" not in raw(BARS)  # one file for the pilot and the block


def test_the_science_hash_is_the_glm_blocks(pinned):
    """11. The pinned specs' science hash is the GLM-5.3 block's llm hash (its meta.json): the loop, proposer and
    evaluator code is the block's; the arm's registry and budget edits are infra (config.INFRA_FILES)."""
    meta = json.loads(GLM_META.read_text(encoding="utf-8"))["start"]
    assert meta["code_hashes"]["science"]["llm"] == GLM_LLM_HASH
    for name in M4_SONNET_LOOPS:
        assert {s.science_hash for s in pinned[name]} == {GLM_LLM_HASH}, name
    assert config.key_science_hash("llm", namespace="main") == GLM_LLM_HASH
    assert "harness/providers.py" in config.INFRA_FILES and "harness/budget.py" in config.INFRA_FILES
    assert "harness/llm.py" in config.INFRA_FILES
