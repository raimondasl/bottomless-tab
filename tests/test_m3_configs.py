"""M3's run configs (harness/configs/m3-*.json; PREREG sections 5.4-5.6, 5.10, 5.11 and 7.5; the before-M3 amendment's
entries 25 and 30-36, as the researcher answered them on 2026-11-09).

One config per M3 loop block PREREG names, each on the 285H at the grid's factor 0.292: online confirmation's two
gated arms (240 loops, a run of their own), Bottomless-real F1 greedy (120), the real online top-2 at n = 200 (120) and
the GLM-5.3 second-proposer subset at effort low (60). Every config loads with ``harness.config.load_config``, and its
loops pass the runner's own spec checks: ``runner.pin_specs`` with stand-in data, which runs ``realdata.check_specs``
on the real-data loops (here on a stand-in of each pinned dataset built from the committed real-check record, so no
download, master seed or cache is read), and ``runner.refuse_unsupported``. Every arm's ``full_scoring`` is stated in
each config (entry 32: the gated arms' fallback to F1's entry is never relied on), with the real-data scoring of entry
35 (Decision A, option 1), and every LLM loop keeps its prediction files (Decision C). Piece 4 ($181, approved on
2026-11-11) is applied with them: ``max_usd`` is the MVP's $500, and the approved pieces ($431) and M3's cap bind.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT
from gates import common
from harness import budget, config, llm, machines, prompt, providers, realdata, rules, runner

CONFIGS = REPO_ROOT / "harness" / "configs"
REAL_CHECK = REPO_ROOT / "results" / "real-check" / "real-check-20261004b" / "datasets.jsonl"
M3_INSTANCES = REPO_ROOT / "results" / "m3-instances" / "m3-instances-20261016" / "meta.json"
# harness/configs files that are not run configs: the M3 blocks' pass bars (#205), read by analysis/m3_ops.py
NOT_RUN_CONFIGS = ("m3-bars.json",)
M3_LOOPS = {"m3-online-confirmation.json": 240, "m3-real-greedy.json": 120, "m3-real-online.json": 120,
            "m3-second-proposer.json": 60}
GATED = ("F1-fresh-seed", "F1-train-cv")
REAL6 = ("covertype", "miniboone", "higgs", "jannis", "adult", "electricity")  # PREREG section 5.11's primary six
GRID_FACTOR = 0.292
LIMITS = {"train_seconds": 87.6, "predict_seconds": 87.6}
PREDICT_TIME = {"overhead_s": 8.8, "per_million_rows_s": 78.8, "floor_s": 17.5}
FIGURES = {"train": "87", "pred_budget": "1.5", "speed": "1.7"}
# max_usd until piece 4: the recorded spend of results/costs.csv's first 1,897 data rows (037adb7), with no allowance
SPENT_AT_SETTING, SPENT_ROWS = 142.659, 1897
# the approved pieces: 1-3 ($250 from 2026-10-23, S1) and piece 4 ($181, approved 2026-11-11, applied on M3 day)
PIECES_BEFORE_4, PIECE4 = 250.0, 181.0
# piece 5 ($69, approved 2026-11-30 at 21:20 UTC: the Sonnet arm's block, option 2; harness/llm.py): $500 in all
PIECE5 = 69.0
# the spend before the GLM-5.3 block's first session: costs.csv's first 2,585 data rows, as #229 (block 3's cost rows)
# merged them (152627f), $206.110893 (results/decisions.md, 2026-11-24)
SPENT_BEFORE_GLM, GLM_ROWS = 206.110893, 2585
A13 = {"failures_count_toward_K": False, "truncated_K_rule": "carry_forward", "timeout_policy": "fail",
       "accept_precision": "full", "fit_seed_policy": "per_draw", "epilogue": True, "code_max_bytes": 50_000,
       "truncated_reply_valid": True, "failure_display": "lines_and_details", "feedback_digits": 4,
       "store_predictions": "llm", "f3_eta_mult": 1.0, "code_size_policy": "fail", "cv_layout": "one_container",
       "K": 100, "max_attempts": 150, "disclosure": "D1", "accept_predict_headroom": 0.8}
LUNA = ("luna-flex", "openai", "gpt-6-luna", "flex", "medium", 16_000, None)
GLM_LOW = ("glm-low", "deepinfra", "zai-org/GLM-5.3", "default", "low", 16_000, None)


def load(name: str) -> config.RunConfig:
    return config.load_config(CONFIGS / name)


def raw(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def six() -> tuple[str, ...]:
    """The six instances of the seeded draw (PREREG section 5.5; results/m3-instances/m3-instances-20261016)."""
    return tuple(json.loads(M3_INSTANCES.read_text(encoding="utf-8"))["instances"])


def step5_four() -> tuple[str, ...]:
    return tuple(json.loads(M3_INSTANCES.read_text(encoding="utf-8"))["if_descoping_step_5"]["instances"])


def real_records() -> dict[str, dict]:
    """The real-check record of each pinned dataset, by its config id."""
    out = {}
    for line in REAL_CHECK.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["dataset"].lower()] = d
    return out


def real_stand_in() -> SimpleNamespace:
    """A stand-in for ``realdata.RealCardData`` (kind "real"): each dataset's identity and size from the real-check
    record (``realdata.RealInstance``), the public test key, a fixed δ term. ``pin_specs`` then runs the real
    ``realdata.check_specs`` on it."""
    recs = real_records()

    def instance(iid: str) -> realdata.RealInstance:
        r = recs[iid]
        return realdata.RealInstance(iid, r["dataset"], r["target_option"], r["data_hash"], int(r["rows_dedup"]),
                                     len(r["class_names"]))

    return SimpleNamespace(kind="real", key=PUBLIC_TEST_KEY, instance=instance,
                           delta_headroom=lambda iid, card_hash: 0.001)


def scm_stand_in() -> SimpleNamespace:
    return SimpleNamespace(key=b"stand-in", instance=lambda iid: SimpleNamespace(card_hash=lambda: "c" * 64),
                           delta_headroom=lambda iid, card_hash: 0.001)


def pin_committed(cfg: config.RunConfig) -> list[config.LoopSpec]:
    """A committed config's loops pinned by the runner (``pin_specs``) with stand-in data of its kind: real for a
    Bottomless-real config (``realdata.check_specs`` runs), SCM otherwise (as tests/test_h285_support.py pins)."""
    data = real_stand_in() if cfg.has_real_data() else scm_stand_in()
    return runner.pin_specs(list(cfg.loops), data)[0]


@pytest.fixture(scope="module")
def pinned() -> dict[str, list[config.LoopSpec]]:
    return {name: pin_committed(load(name)) for name in M3_LOOPS}


def cells(cfg: config.RunConfig, **match) -> set[tuple]:
    return {(s.instance_id, s.n_val, s.draw, s.arm) for s in cfg.loops
            if all(getattr(s, k) == v for k, v in match.items())}


def test_the_m3_files_are_the_planned_ones():
    assert sorted(p.name for p in CONFIGS.glob("m3-*.json")) == sorted([*M3_LOOPS, *NOT_RUN_CONFIGS])
    assert sorted(p.name for p in CONFIGS.glob("m3-*.txt")) == []  # session lists are written at launch
    ids = []
    for name, n in M3_LOOPS.items():
        cfg = load(name)
        assert len(cfg.loops) == n and cfg.milestone == "M3" and cfg.sha256 and cfg.has_paid_calls(), name
        assert cfg.experiments == (name.removesuffix(".json"),), name  # run id and experiment: the file's name
        assert f"Run id '{name.removesuffix('.json')}'" in raw(name)["comment"], name
        ids += cfg.loop_ids()
    assert len(ids) == len(set(ids)) == sum(M3_LOOPS.values()) == 540
    from test_m2_configs import M2_LOOPS

    m2 = {i for name in M2_LOOPS for i in config.load_config(CONFIGS / name).loop_ids()}
    assert not m2 & set(ids)  # no M3 loop id is an M2 loop's


def test_the_blocks_cells():
    """PREREG sections 5.5, 5.10, 5.11 and 7.5, cell for cell."""
    inst = six()
    assert sorted(inst) == ["pool-002", "pool-004", "pool-006", "pool-013", "pool-029", "pool-035"]
    online = load("m3-online-confirmation.json")  # 6 x n in {200, 2k} x main draws 0-9 x the 2 gated arms
    assert cells(online) == {(i, n, d, a) for i in inst for n in (200, 2000) for d in range(10) for a in GATED}
    assert {s.namespace for s in online.loops} == {"main"}
    greedy = load("m3-real-greedy.json")  # 6 datasets x 2 n x 10 draws, F1
    assert cells(greedy) == {(i, n, d, "F1") for i in REAL6 for n in (200, 2000) for d in range(10)}
    ronline = load("m3-real-online.json")  # the top 2 online at n = 200
    assert cells(ronline) == {(i, 200, d, a) for i in REAL6 for d in range(10) for a in GATED}
    assert {s.namespace for c in (greedy, ronline) for s in c.loops} == {"real"}
    glm = load("m3-second-proposer.json")  # 6 x n in {200, 2k} x main draws 0-4
    assert cells(glm) == {(i, n, d, "F1") for i in inst for n in (200, 2000) for d in range(5)}
    assert {s.namespace for s in glm.loops} == {"main"}
    # every gated loop has its greedy partner: the luna grid's F1 loop (SCM) or the real greedy loop on the same draw
    grid = {(s.instance_id, s.n_val, s.draw) for s in config.load_config(CONFIGS / "m2-f1-grid.json").loops}
    assert {(i, n, d) for i, n, d, _ in cells(online)} <= grid
    assert {(i, n, d) for i, n, d, _ in cells(ronline)} <= {(i, n, d) for i, n, d, _ in cells(greedy)}
    assert set(GATED) == set(rules.GATED_ARMS)
    # descoping step 5's four (PREREG section 5.5): a subset of the GLM-5.3 cells, 40 loops
    assert len([s for s in glm.loops if s.instance_id in step5_four()]) == 40


@pytest.mark.parametrize("name", sorted(M3_LOOPS))
def test_every_m3_config_names_its_machine_and_factor(name, pinned):
    """PREREG section 5.4, M3's machines: the gated arms on their greedy partners' machine and factor, every real loop
    on one machine and factor, GLM-5.3 on the luna grid's; all the 285H at 0.292."""
    r = raw(name)
    assert r["machine"] == "h285" and load(name).machine == "h285"
    assert machines.spec_fields("h285") == {"machine": "h285", "machine_time_factor": GRID_FACTOR}
    assert "machine h285 at the profile's factor 0.292" in r["comment"] and "2026-10-17, item 1" in r["comment"]
    assert (r["predict_time"], r["cv_seconds"]) == ({"overhead_s": 30, "per_million_rows_s": 270, "floor_s": 60}, 1500)
    for s in pinned[name]:
        assert (s.machine, s.machine_time_factor) == ("h285", GRID_FACTOR), s.loop_id
        assert {k: s.limits[k] for k in LIMITS} == LIMITS and s.predict_time == PREDICT_TIME
        assert prompt.prompt_figures(s.limits["train_seconds"], s.predict_time, s.machine_time_factor) == FIGURES


@pytest.mark.parametrize("name", sorted(M3_LOOPS))
def test_every_m3_config_writes_out_every_setting(name):
    """Every §4.5 parameter and §12(a) choice is written in the config (at the top or in every group), and the loop
    settings are PREREG's, as in M2: F1's chain, D1, K = 100, 150 attempts, the 0.8 headroom rule (PREREG section 5.6:
    every LLM loop of M3), and the prediction files kept (Decision C)."""
    r = raw(name)
    groups = r.get("groups") or []
    assert [k for k in config.DEFAULTS if k not in r and not (groups and all(k in g for g in groups))] == []
    cfg = load(name)
    for s in cfg.loops:
        assert {k: getattr(s, k) for k in A13} == A13, s.loop_id
        assert s.proposer.kind == "llm" and s.proposer.eval_mode == "sandbox"
    runner.refuse_unsupported(list(cfg.loops), fake_sandbox=False)
    assert cfg.loops_in_flight <= config.MAX_LOOPS_IN_FLIGHT
    assert providers.get(cfg.loops[0].proposer.provider).max_concurrency >= cfg.loops_in_flight


def test_the_proposers():
    """luna exactly as the grid (PREREG section 5.5); GLM-5.3 at effort low (the before-M3 amendment's entry 25), with
    its pilot's label."""
    for name in M3_LOOPS:
        want = GLM_LOW if name == "m3-second-proposer.json" else LUNA
        for s in load(name).loops:
            p = s.proposer
            assert (p.label, p.provider, p.model, p.tier, p.reasoning_effort, p.max_tokens, p.temperature) == want
    assert raw("m3-second-proposer.json")["loops_in_flight"] == providers.get("deepinfra").max_concurrency == 8
    assert {raw(n)["loops_in_flight"] for n in M3_LOOPS if n != "m3-second-proposer.json"} == {24}


def test_every_arms_full_scoring_is_stated_and_the_real_data_scoring_is_prereg_s():
    """Entry 32: each M3 config states each arm's ``full_scoring`` (the gated arms' fallback to F1 is never used).
    SCM: accepted_or_near_delta, the greedy partners' (PREREG section 5.3). Real data (PREREG section 5.11 as entry 35
    words it): the prefix is min(pool, m_n); covertype prefix-scored at 200,000 rows under accepted_or_near_delta; the
    other five fully scored ('all') with the whole pool as the prefix."""
    recs = real_records()
    for name in M3_LOOPS:
        r = raw(name)
        for g in r["groups"]:
            fs = g.get("full_scoring", r.get("full_scoring"))
            arms = g.get("arms", r["arms"])
            assert set(arms) <= set(fs), (name, g.get("instances"))  # every arm stated, no fallback
        for s in load(name).loops:
            if config.is_real_namespace(s.namespace):
                pool = int(recs[s.instance_id]["test_pool"])
                assert s.prefix_rows == realdata.prefix_rows_for(pool, s.n_val) and s.shadow_R == 0
                want = "accepted_or_near_delta" if s.instance_id == "covertype" else "all"
                assert (s.full_scoring, s.prefix_rows < pool) == (want, s.instance_id == "covertype"), s.loop_id
            else:
                assert (s.full_scoring, s.prefix_rows, s.shadow_R) == ("accepted_or_near_delta", 200_000, 30)
    assert {int(recs[i]["test_pool"]) for i in REAL6 if i != "covertype"} == {122598, 91025, 76733, 41790, 38312}
    assert int(recs["covertype"]["test_pool"]) == 574012


def test_every_m3_spec_passes_the_runners_spec_checks(pinned):
    """``runner.pin_specs`` (``realdata.check_specs`` on the real loops) pins every loop; the gated arms' science hash
    holds the gate code and a real loop's the real-data code (``config.science_hash``)."""
    for name, specs in pinned.items():
        assert len(specs) == M3_LOOPS[name]
        for s in specs:
            assert s.is_pinned() and s.prereg_version is None  # a run's --prereg-version sets it
            want = config.science_hash("llm", namespace=s.namespace, gated=rules.is_gated(s.arm))
            assert s.science_hash == want, s.loop_id
    # the check is live: a real loop whose prefix is not PREREG section 5.11's is refused
    bad = raw("m3-real-greedy.json")
    bad["groups"] = [{**g, "prefix_rows": 200_000} for g in bad["groups"] if g["instances"] == ["adult"]]
    with pytest.raises(runner.RunRefused, match="adult"):
        runner.pin_specs(list(config.parse_config(bad).loops), real_stand_in())


def test_the_real_greedy_config_is_the_real_gates_design_config():
    """The real-data gates draw their loop sample from this config (``--design-config``): every cell lists all 10
    draws, and the sample under the real seed string is 5 of each cell's 10 (PREREG section 5.11; entry 33)."""
    loops = list(load("m3-real-greedy.json").loops)
    common.check_cells(loops)
    sample = common.loop_sample(loops, common.REAL_LOOP_SAMPLE_SEED)
    assert len(sample) == 60
    by_cell: dict = {}
    for s in loops:
        if s.loop_id in sample:
            by_cell[(s.instance_id, s.n_val)] = by_cell.get((s.instance_id, s.n_val), 0) + 1
    assert set(by_cell.values()) == {5} and len(by_cell) == 12


def test_piece_4_sets_max_usd_and_the_approved_pieces(tmp_path):
    """Piece 4, approved at $181 by the researcher on 2026-11-11 (results/decisions.md, 2026-11-11), is applied with
    these configs: ``llm.APPROVED_USD`` was $431 (pieces 1-3's $250 + $181; $500 from 2026-11-30 with piece 5's $69,
    the Sonnet arm's block), and every M3 config's max_usd is $500, the MVP cap, set once, as the M2 blocks' were, so
    the runner's planning guard (``budget.plan``) is bound by the approved pieces and M3's $250 cap, not by max_usd
    (at $500 the approved pieces and max_usd are equal). Before it, max_usd was held at the recorded spend of
    costs.csv's first SPENT_ROWS data rows, with no allowance, so no loop fitted at that spend under pieces 1-3. At
    the recorded spend before the GLM-5.3 block's first session (costs.csv's first GLM_ROWS data rows, not today's
    spend, which later runs raise), its 8 loops in flight fit in one session under the approved $431 (the session
    plan piece 4 was sized for). The placement and the cost-rows rule are the researcher's answers of 2026-11-11
    (decisions 1 and 2)."""
    assert PIECES_BEFORE_4 + PIECE4 == 431.0 < 500.0 and llm.APPROVED_USD == PIECES_BEFORE_4 + PIECE4 + PIECE5 == 500.0
    lines = (REPO_ROOT / "results" / "costs.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    head = tmp_path / "costs.csv"
    head.write_text("".join(lines[:SPENT_ROWS + 1]), encoding="utf-8")
    spent = llm.spent_usd(head)
    assert len(llm.csv_rows(head)) == SPENT_ROWS and round(spent, 3) == SPENT_AT_SETTING
    spent_now = llm.spent_usd(REPO_ROOT / "results" / "costs.csv")
    assert spent_now >= spent  # append-only
    for name in M3_LOOPS:
        cfg, c = load(name), raw(name)["comment"]
        assert cfg.max_usd == 500.0, name
        for words in ("max_usd 500: the MVP cap (PLAN section 13), set once, by the reviewed commit that applies "
                      "piece 4",
                      "was approved at $181 by the researcher on 2026-11-11 (results/decisions.md, 2026-11-11)",
                      "what binds is the approved pieces (llm.APPROVED_USD, $431 from M3 day) and M3's cap ($250",
                      "by Claude's reading of the answer's 'same as D2 and K = 300', not the researcher's words",
                      "Placement, the researcher's answer of 2026-11-11 (decision 1; results/decisions.md, 2026-11-11)",
                      "its cost rows go in one PR at its end (the researcher's answer of 2026-11-11, decision 2)"):
            assert words in c, (name, words)
        for gone in ("max_usd 142.659", "no allowance", "Placement, Claude's reading", "pending the researcher's answer",
                     "the answer may change this"):
            assert gone not in c, (name, gone)
        # before piece 4: max_usd at the recorded spend, under pieces 1-3, fitted no loop
        pl = budget.plan(cfg.loops, {}, budget.Spend(spent, 0.0, 0.0, 0.0), SPENT_AT_SETTING, cfg.milestone,
                         PIECES_BEFORE_4)
        assert not pl.fits and pl.loops_fit == 0, name
        # with piece 4: the approved pieces bind, not max_usd, and M3's cap
        pl = budget.plan(cfg.loops, {}, budget.Spend(spent_now, 0.0, 0.0, 0.0), cfg.max_usd, cfg.milestone)
        assert pl.limit == llm.APPROVED_USD and pl.cap == budget.MILESTONE_CAPS["M3"] == 250.0, name
    glm = load("m3-second-proposer.json")
    assert glm.loops_in_flight == 8
    before_glm = tmp_path / "costs-before-glm.csv"
    before_glm.write_text("".join(lines[:GLM_ROWS + 1]), encoding="utf-8")
    spent_glm = llm.spent_usd(before_glm)
    assert len(llm.csv_rows(before_glm)) == GLM_ROWS and round(spent_glm, 6) == SPENT_BEFORE_GLM
    pl = budget.plan(list(glm.loops[:glm.loops_in_flight]), {}, budget.Spend(spent_glm, 0.0, 0.0, 0.0), glm.max_usd,
                     glm.milestone, PIECES_BEFORE_4 + PIECE4)
    assert pl.fits and pl.loops_fit == 8
