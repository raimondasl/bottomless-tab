"""The M2 run configs (harness/configs/m2-*.json and their session lists m2-*.txt; PREREG sections 5.4-5.10, 7.1, 9.7).

One config per M2 block PREREG assigns, each on the 285H at the grid's factor 0.292 (the researcher's decision of
2026-10-17, results/decisions.md, 2026-10-17, item 1), which the h285 profile holds (harness/machines.py): the luna F1
grid with its own run id (open-items item 14), F0/F3 main draws 0-7 and, run last, 8-9, D2, K = 300 with its first
stage, the F0/F3/D2 pilots, and the host-run controls split along PREREG section 9.7's drop order. Every loop, pinned
by the runner's own ``pin_specs``, pins the template version and science hash the PREREG freeze record holds for its
proposer kind (results/prereg-freeze/prereg-freeze-record-20261018/record.json), and states the 285H's limits and
prompt figures at 0.292. The spend follows the researcher's answers of 2026-10-19 to PR #108's questions: the 12
pilots held to a $15 allowance, the F1 grid at max_usd 500 (the MVP cap, set once) in committed sessions of two whole
draws, and every other paid config at the recorded spend, with no allowance, until its piece. F0/F3 main draws 0-7 got
its piece on 2026-10-26 (the researcher's approval, decisions 2026-10-26, B; #139): max_usd 500, set once, in committed
sessions of two whole draws as the grid's. The three run-last blocks (F0/F3 main draws 8-9, D2, K = 300) got theirs
on 2026-11-08 (the researcher's approval, decisions 2026-11-08 (later), items 1 and 3; #175): max_usd 500, set once,
with PREREG section 9.7's compute trigger retired. The controls' first session is a committed 10-loop list; C5 under
F0/F3 and C3-random at n >= 2,000 waited for the reading before K = 300 until that trigger was retired, and C5 under
F0 is dropped (same entry, item 2), so C5 under F3 runs from its committed list, m2-c5-f0f3-f3.txt. The configs hold
no ``prereg_version`` key: the runner pins
it from its ``--prereg-version`` flag (PREREG section 1's before-M2 item, #106), so a spec pinned here without the flag
has a null ``prereg_version``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from bottomless.seeds import REPO_ROOT
from gates import common
from harness import budget, config, llm, machines, prompt, providers, runner

CONFIGS = REPO_ROOT / "harness" / "configs"
RECORD = REPO_ROOT / "results" / "prereg-freeze" / "prereg-freeze-record-20261018" / "record.json"
ADMISSION = REPO_ROOT / "results" / "admission" / "admission-20261002" / "meta.json"
M2_LOOPS = {"m2-f1-grid.json": 360, "m2-f0f3.json": 192, "m2-f0f3-d89.json": 48, "m2-d2.json": 40,
            "m2-k300.json": 24, "m2-pilots.json": 12, "m2-controls.json": 1200, "m2-controls-c3r-2k-20k.json": 240,
            "m2-c5-mixes.json": 24, "m2-c5-f0f3.json": 240}
# the session lists: K = 300's first stage, the grid's five sessions of two whole main draws (PR #108 question 1),
# the controls' first session (question 5) and F0/F3's four sessions of two whole main draws (decisions 2026-10-26, B)
GRID_SESSIONS = {f"m2-f1-grid-draws-{a}-{a + 1}.txt": (a, a + 1) for a in range(0, 10, 2)}
F0F3_SESSIONS = {f"m2-f0f3-draws-{a}-{a + 1}.txt": (a, a + 1) for a in range(0, 8, 2)}
# the controls' second session (decisions 2026-11-08, "Split G2"; #172, which left it out of this list) and C5 under
# F3 (decisions 2026-11-08 (later), item 2; #175)
M2_STAGES = {"m2-k300-stage1.txt": ("m2-k300.json", 4), "m2-controls-session1.txt": ("m2-controls.json", 10),
             "m2-controls-session2.txt": ("m2-controls.json", 238), "m2-c5-f0f3-f3.txt": ("m2-c5-f0f3.json", 120),
             **{name: ("m2-f1-grid.json", 72) for name in GRID_SESSIONS},
             **{name: ("m2-f0f3.json", 48) for name in F0F3_SESSIONS}}
PAID = ("m2-f1-grid.json", "m2-f0f3.json", "m2-f0f3-d89.json", "m2-d2.json", "m2-k300.json", "m2-pilots.json")
# PR #108 question 1 (the researcher's approval of 2026-10-19): the pilots' max_usd is the recorded spend plus their
# $15 allowance, the grid's the MVP cap, set once; every other paid config stays at the recorded spend until its piece.
# F0/F3's piece came with the researcher's approval of 2026-10-26 (decisions 2026-10-26, B; #139): the MVP cap, set once;
# the run-last blocks' with the approval of 2026-11-08 (decisions 2026-11-08 (later), item 3; #175), the same way
RUN_LAST = ("m2-f0f3-d89.json", "m2-d2.json", "m2-k300.json")
MAX_USD = {"m2-pilots.json": 51.464, "m2-f1-grid.json": 500.0, "m2-f0f3.json": 500.0,
           **{name: 500.0 for name in RUN_LAST}}
# the run-last blocks' max_usd 500 was set at main's recorded spend at 037adb7 (1,897 data rows); budget.plan's
# worst-case reservations then, the whole block (and K = 300's first stage)
RUN_LAST_SPENT_AT_SETTING, RUN_LAST_SPENT_ROWS = 142.659, 1897
RUN_LAST_RESERVE = {"m2-f0f3-d89.json": 49.75, "m2-d2.json": 41.46, "m2-k300.json": 74.63}
K300_STAGE1_RESERVE = 12.44
PILOT_ALLOWANCE = 15.0
# the approved pieces when question 1 was decided ($50 + $100); $250 from 2026-10-23, when piece 3 was applied (S1),
# the pieces in force while every M2 config's max_usd was set; llm.APPROVED_USD was $431 from M3 day (piece 4, $181,
# approved 2026-11-11) and is $500 from 2026-11-30 (piece 5, $69)
Q1_APPROVED_USD = 150.0
M2_APPROVED_USD = 250.0
# open-items item 14: the luna F1 grid's own run id; every other config's run id is its file's name too (PR #108
# question 2, approved by the researcher on 2026-10-19)
GRID_RUN_ID = "m2-f1-grid"
RUN_IDS = {name: name.removesuffix(".json") for name in M2_LOOPS}
GRID_FACTOR = 0.292  # results/decisions.md, 2026-10-17, item 1
# the 285H's limits at 0.292 (N100 seconds x 0.292, rounded half to even to 0.1 s) and the prompt's figures
LIMITS = {"train_seconds": 87.6, "predict_seconds": 87.6}
PREDICT_TIME = {"overhead_s": 8.8, "per_million_rows_s": 78.8, "floor_s": 17.5}
CV_SECONDS = 438.0  # 5 x the fit limit
FIGURES = {"train": "87", "pred_budget": "1.5", "speed": "1.7"}
# max_usd: results/costs.csv's recorded spend when the configs were written (680 data rows, the last at
# 2026-10-17T09:26:42 UTC), with no allowance; the file is append-only
SPENT_AT_SETTING, SPENT_ROWS = 36.464, 680
# F0/F3's max_usd 500 was set at main's recorded spend after the grid's last cost rows (#138): 1,645 data rows, the last
# at 2026-10-26T10:39:46 UTC; its comment states the room the approved pieces left then
F0F3_SPENT_AT_SETTING, F0F3_SPENT_ROWS = 90.210, 1645
PILOT4 = ("pool-000", "pool-003", "pool-007", "pool-029")
NS = (200, 2000, 20000)
A13 = {"failures_count_toward_K": False, "truncated_K_rule": "carry_forward", "timeout_policy": "fail",
       "accept_precision": "full", "fit_seed_policy": "per_draw", "epilogue": True, "code_max_bytes": 50_000,
       "truncated_reply_valid": True, "failure_display": "lines_and_details", "feedback_digits": 4, "shadow_R": 30,
       "prefix_rows": 200_000, "store_predictions": "llm", "f3_eta_mult": 1.0, "code_size_policy": "fail",
       "cv_layout": "one_container"}


def load(name: str) -> config.RunConfig:
    return config.load_config(CONFIGS / name)


def raw(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def twelve() -> tuple[str, ...]:
    """The 12 admitted instances (the M0 admission record, unchanged since 2026-10-02)."""
    return tuple(x["id"] for x in json.loads(ADMISSION.read_text(encoding="utf-8"))["admitted"])


def cells(cfg: config.RunConfig, **match) -> set[tuple]:
    return {(s.instance_id, s.n_val, s.draw) for s in cfg.loops
            if all(getattr(s, k) == v for k, v in match.items() if k != "label")
            and ("label" not in match or s.proposer.label == match["label"])}


# the science and red-team hashes the before-M3 amendment records (PREREG section 11, entry 34, 2026-11-16): the
# code has them since #186 (aedeeba); the committed freeze record keeps the frozen ones (PREREG section 5.4)
AMENDED_SCIENCE = {"llm": "4395d93eb58229df35437bda8421411bd8b94839558d261eaecf43b636e7c059",
                   "c2": "a40543e58f59b93b805ea15b2b9a25d7ee85864614e4223ed3425d1cf9717607",
                   "c3-random": "4858fa566e4979dd584cdf43f639605f1ca9c945820ccd5f00193f199a426933",
                   "c3-tpe": "4858fa566e4979dd584cdf43f639605f1ca9c945820ccd5f00193f199a426933",
                   "c5": "0fb80f0ff40eb62ee155be79b642a55baf8e803827492ac2ec68af873a7aaaf6"}
AMENDED_REDTEAM = "07ab8f48e672f73a70f3b6ecd2403ae62e82ce1df76e07eb0304eabf0e29d97e"


@pytest.fixture(scope="module")
def pinned() -> dict[str, list[config.LoopSpec]]:
    """Every M2 config's loops, pinned by the runner (``pin_specs``) with stand-in card data, as
    tests/test_h285_support.py pins the committed configs."""
    data = SimpleNamespace(key=b"stand-in", instance=lambda iid: SimpleNamespace(card_hash=lambda: "c" * 64),
                           delta_headroom=lambda iid, card_hash: 0.001)
    return {name: runner.pin_specs(list(load(name).loops), data)[0] for name in M2_LOOPS}


@pytest.fixture
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the budget check made a network call")

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)


def test_the_m2_files_are_the_planned_ones():
    assert sorted(p.name for p in CONFIGS.glob("m2-*.json")) == sorted(M2_LOOPS)
    assert sorted(p.name for p in CONFIGS.glob("m2-*.txt")) == sorted(M2_STAGES)
    for name, n in M2_LOOPS.items():
        cfg = load(name)
        assert len(cfg.loops) == n and cfg.milestone == "M2" and cfg.sha256, name
        assert cfg.has_paid_calls() == (name in PAID) == (cfg.max_usd is not None), name
    # every loop id is unique across the M2 configs, so no two blocks can hold the same loop
    ids = [i for name in M2_LOOPS for i in load(name).loop_ids()]
    assert len(ids) == len(set(ids)) == sum(M2_LOOPS.values()) == 2380


def test_the_h285_profile_holds_the_grids_factor():
    """The researcher's decision of 2026-10-17 (results/decisions.md, 2026-10-17, item 1): the grid's factor is 0.292.
    The profile is the one place the factor lives (docs/h285-support-design.md section 4), so this is how every M2
    config runs at 0.292; G1's 0.303, at which the trial loops ran, stays as ``machines.G1_FACTOR``."""
    h = machines.PROFILES["h285"]
    assert h.time_factor == GRID_FACTOR and h.slots == 6 and not h.provisional
    assert "2026-10-17, item 1" in h.source and machines.G1_FACTOR == 0.303
    assert machines.spec_fields("h285") == {"machine": "h285", "machine_time_factor": GRID_FACTOR}


@pytest.mark.parametrize("name", sorted(M2_LOOPS))
def test_every_m2_config_names_its_machine_and_factor(name, pinned):
    """Each config is for the 285H, says so and names the factor 0.292 with its source; each loop records machine
    h285 at 0.292, and its pinned limits are the N100's times 0.292."""
    r = raw(name)
    assert r["machine"] == "h285" and load(name).machine == "h285"
    assert "machine h285 at the profile's factor 0.292" in r["comment"] and "2026-10-17, item 1" in r["comment"]
    assert "PLACEHOLDER" not in r["comment"] and "DRAFT" not in r["comment"]
    # the config's own timing settings are N100 seconds (PREREG section 5.4); the machine scales them
    assert (r["predict_time"], r["cv_seconds"]) == ({"overhead_s": 30, "per_million_rows_s": 270, "floor_s": 60}, 1500)
    for s in pinned[name]:
        assert (s.machine, s.machine_time_factor) == ("h285", GRID_FACTOR), s.loop_id
        assert {k: s.limits[k] for k in LIMITS} == LIMITS and s.predict_time == PREDICT_TIME
        assert s.cv_seconds == CV_SECONDS == 5 * LIMITS["train_seconds"]


def test_every_m2_spec_pins_the_frozen_template_version_and_science_hash(pinned):
    """PREREG section 5.4: the first M2 specs pin the template version and science hash the freeze commit records for
    their proposer kind, and any difference is a dated amendment. The record's rows for the 285H at 0.292: an LLM loop
    (under the predict headroom rule at 0.8) pins 66abc33e... with base 344ba880...; a host-run control (no rule)
    pins 344ba880.... The red-team hash is the recorded one too. Since the before-M3 amendment (PREREG section 11,
    entry 34) the code's science and red-team hashes are the ones it records, so the configs pinned on today's code
    get those; M2's run records keep the frozen ones they were pinned with."""
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    rows = {(r["machine"], r["machine_time_factor"], r["accept_predict_headroom"]): r
            for r in rec["template_versions"]["rows"]}
    science = rec["code_hashes"]["science_hash"]
    assert rows[("h285", GRID_FACTOR, 0.8)]["template_version"].startswith("66abc33e")
    assert rows[("h285", GRID_FACTOR, 0.8)]["base_template_version"].startswith("344ba880")
    assert rows[("h285", GRID_FACTOR, None)]["template_version"].startswith("344ba880")
    assert {k: v[:8] for k, v in science.items()} == {"llm": "943dfceb", "c2": "eb4de026", "c3-random": "8110c086",
                                                     "c3-tpe": "8110c086", "c5": "036430fb"}
    kinds = set()
    for name, specs in pinned.items():
        for s in specs:
            row = rows[("h285", s.machine_time_factor, s.accept_predict_headroom)]
            assert (s.template_version, s.base_template_version) == \
                (row["template_version"], row["base_template_version"]), (name, s.loop_id)
            assert s.science_hash == AMENDED_SCIENCE[s.proposer.kind], (name, s.loop_id)  # entry 34
            assert s.is_pinned() and s.prereg_version is None  # a run's --prereg-version sets it (#106)
            kinds.add(s.proposer.kind)
    assert kinds == set(rec["code_hashes"]["m2_proposer_kinds"])  # every M2 proposer kind is configured
    assert config.redteam_hash() == AMENDED_REDTEAM != rec["code_hashes"]["redteam_hash"]  # entry 34


def test_every_m2_llm_loop_states_the_285h_figures_at_0292(pinned):
    """PREREG section 5.4's figure rule at 0.292: fit 87 s, a predict budget of 1.5 s and a speed figure of 1.7 s per
    20,000 rows (6 s x 0.292), the budget below the speed figure, and the headroom line under the rule."""
    summary = "TRAINING DATA (a fixed stand-in)"
    seen = 0
    for name in PAID:
        for s in pinned[name]:
            assert prompt.prompt_figures(s.limits["train_seconds"], s.predict_time, s.machine_time_factor) == FIGURES
            seen += 1
        s = pinned[name][0]
        text = prompt.render_system(prompt.settings_from_spec(s), 6, 3, summary)
        assert "fit has 87 seconds" in text and "about 1.5 seconds per\n  20,000 rows" in text
        assert prompt.SCALED_SPEED_LINE.format(speed="1.7") in text and prompt.SPEED_LINE not in text
        assert text.count(prompt.headroom_line(0.8)) == 1
        assert prompt.leaks(text) == [] or s.disclosure == "D2"  # D2 discloses the family by design
    assert seen == sum(M2_LOOPS[n] for n in PAID)
    prompt.check_figures(FIGURES)  # the speed line stays true


def test_the_luna_f1_grid_has_its_own_run_config_and_run_id(pinned):
    """Open-items item 14 (decisions 2026-10-15 (evening), item 14): the 360-loop luna F1 grid (D1, K = 100, the model
    named exactly gpt-6-luna) has its own config and run id, and is the only M2 block the gate runners' and the
    evaluator's filter (``gates.common.scope_miss`` with GRID_DISCLOSURES, GRID_KS and GRID_MODELS) takes."""
    assert runner.RUN_ID_RE.match(GRID_RUN_ID) and RUN_IDS["m2-f1-grid.json"] == GRID_RUN_ID
    assert len(set(RUN_IDS.values())) == len(RUN_IDS) and all(runner.RUN_ID_RE.match(i) for i in RUN_IDS.values())
    for name, rid in RUN_IDS.items():
        assert f"Run id '{rid}'" in raw(name)["comment"] or f"run id '{rid}'" in raw(name)["comment"], name
    assert f"gates.evaluate --input-run {GRID_RUN_ID}" in raw("m2-f1-grid.json")["comment"]
    grid = load("m2-f1-grid.json")
    assert grid.experiments == ("m2-f1-grid",) and len(twelve()) == 12
    assert {(s.instance_id, s.n_val, s.draw) for s in grid.loops} == {
        (i, n, d) for i in twelve() for n in NS for d in range(10)}
    scope = dict(disclosures=common.GRID_DISCLOSURES, Ks=common.GRID_KS, models=common.GRID_MODELS)
    assert common.GRID_MODELS == ("gpt-6-luna",) == (providers.GPT_LUNA,)
    for s in grid.loops:
        assert (s.namespace, s.arm, s.disclosure, s.K, s.proposer.model) == ("main", "F1", "D1", 100, "gpt-6-luna")
        assert common.scope_miss(s, **scope) is None, s.loop_id
    for name in M2_LOOPS:
        if name != "m2-f1-grid.json":
            assert all(common.scope_miss(s, **scope) is not None for s in load(name).loops), name


def test_the_blocks_cells():
    """PREREG sections 5.7-5.10 and 9.7, cell for cell."""
    t12 = twelve()
    f1 = {(i, n, d) for i in t12 for n in NS for d in range(10)}
    f0f3, d89 = load("m2-f0f3.json"), load("m2-f0f3-d89.json")
    for arm in ("F0", "F3"):  # n = 200 only; main draws 0-7 now, 8-9 run last (descoping step 3)
        assert cells(f0f3, arm=arm) == {(i, 200, d) for i in t12 for d in range(8)}
        assert cells(d89, arm=arm) == {(i, 200, d) for i in t12 for d in (8, 9)}
    assert {s.arm for s in f0f3.loops} == {s.arm for s in d89.loops} == {"F0", "F3"}
    assert {s.disclosure for c in (f0f3, d89) for s in c.loops} == {"D1"}
    d2 = load("m2-d2.json")  # the pilot instances (freeze list row 29) x n = 2k x 10
    assert {(s.arm, s.disclosure, s.K) for s in d2.loops} == {("F1", "D2", 100)}
    assert cells(d2) == {(i, 2000, d) for i in PILOT4 for d in range(10)}
    k300 = load("m2-k300.json")  # fresh loops told K = 300, attempt cap 450 (freeze list row 31)
    assert {(s.arm, s.disclosure, s.K, s.max_attempts) for s in k300.loops} == {("F1", "D1", 300, 450)}
    assert cells(k300) == {(i, n, d) for i in PILOT4 for n in NS for d in (0, 1)} and cells(k300) <= f1
    pilots = load("m2-pilots.json")  # 4 loops each of F0, F3 (n = 200) and D2 (n = 2,000), pilot draw 0
    by = {}
    for s in pilots.loops:
        assert (s.namespace, s.draw, s.K) == ("pilot", 0, 100)
        by.setdefault((s.arm, s.disclosure, s.n_val), set()).add(s.instance_id)
    assert by == {("F0", "D1", 200): set(PILOT4), ("F3", "D1", 200): set(PILOT4), ("F1", "D2", 2000): set(PILOT4)}
    ctrl = load("m2-controls.json")  # C2, C3-TPE and C5 on all 360 F1 cells; C3-random at n = 200
    for label in ("c2", "c3t", "c5"):
        assert cells(ctrl, label=label) == f1, label
    c3r_big = load("m2-controls-c3r-2k-20k.json")
    assert cells(ctrl, label="c3r") == {c for c in f1 if c[1] == 200}
    assert cells(c3r_big, label="c3r") == {c for c in f1 if c[1] != 200}  # together: every n
    assert {s.proposer.label for s in c3r_big.loops} == {"c3r"} and {s.arm for s in ctrl.loops} == {"F1"}
    mixes = load("m2-c5-mixes.json")  # 12 instances x n = 200 x draw 0, the draft scale 1.0
    for label, mix in (("c5-local", "local"), ("c5-global", "global")):
        assert cells(mixes, label=label) == {(i, 200, 0) for i in t12}
        assert {s.proposer.params.get("mix") for s in mixes.loops if s.proposer.label == label} == {mix}
    c5f = load("m2-c5-f0f3.json")  # exploratory: on the F0/F3 cells, under F0's and F3's acceptance
    for arm in ("F0", "F3"):
        assert cells(c5f, arm=arm) == cells(f0f3, arm=arm) | cells(d89, arm=arm)
    for c in (ctrl, c3r_big, mixes, c5f):
        for s in c.loops:
            assert s.proposer.eval_mode == "host" and s.namespace == "main" and s.K == 100
            assert "scale" not in s.proposer.params  # the draft C5, scale 1.0 (no retune, PREREG section 5.9)
    c5 = [s for c in (ctrl, c5f) for s in c.loops if s.proposer.kind == "c5"]
    assert {s.proposer.params.get("mix") for s in c5} == {"default"}


@pytest.mark.parametrize("name", sorted(M2_LOOPS))
def test_every_m2_config_writes_out_every_setting(name):
    """Design §2.5: every §4.5 parameter and §12(a) choice (``config.DEFAULTS``) is written in each config, the predict
    headroom rule included (0.8 on every LLM loop, PREREG section 5.6 and freeze list row 26; null on the host-run
    controls, which the harness refuses it on), so no loop takes a value from a code default the config does not
    show; and the settings are PREREG's."""
    r = raw(name)
    groups = r.get("groups") or []
    assert [k for k in config.DEFAULTS if k not in r and not (groups and all(k in g for g in groups))] == []
    assert r["full_scoring"] == {"F1": "accepted_or_near_delta", "controls": "near_delta", "default": "near_delta"}
    cfg = load(name)
    for s in cfg.loops:
        assert {k: getattr(s, k) for k in A13} == A13, s.loop_id
        assert s.max_attempts == 1.5 * s.K
        if s.proposer.kind == "llm":
            p = s.proposer
            assert s.accept_predict_headroom == 0.8
            assert (p.label, p.provider, p.model, p.tier, p.reasoning_effort, p.max_tokens, p.temperature) == (
                "luna-flex", "openai", "gpt-6-luna", "flex", "medium", 16_000, None)
            # PREREG section 5.3: F1 (D2 and K = 300 included) labels its accepted and near-delta proposals on the
            # full set; F0 and F3 keep definition 10's prefix rule
            assert s.full_scoring == ("accepted_or_near_delta" if s.arm == "F1" else "near_delta")
        else:
            assert s.accept_predict_headroom is None and s.full_scoring == "near_delta"
    runner.refuse_unsupported(list(cfg.loops), fake_sandbox=False)  # nothing the harness cannot run
    assert cfg.loops_in_flight == (6 if name not in PAID else min(24, M2_LOOPS[name]))
    assert cfg.loops_in_flight <= config.MAX_LOOPS_IN_FLIGHT
    if name in PAID:  # every luna call shares the OpenAI limit, which must not hold the loops back
        assert providers.get("openai").max_concurrency >= cfg.loops_in_flight


def test_the_k300_first_stage_names_four_loops_of_its_block():
    ids = config.read_selection(CONFIGS / "m2-k300-stage1.txt")
    sel = load("m2-k300.json").select(ids)  # refuses an id that is not a loop of the config
    assert len(ids) == len(set(ids)) == 4 == M2_STAGES["m2-k300-stage1.txt"][1]
    assert {s.instance_id for s in sel} == set(PILOT4) and {s.n_val for s in sel} == set(NS)
    assert {s.draw for s in sel} == {0}


def test_the_spend_at_setting_is_the_recorded_spend_then(tmp_path):
    """SPENT_AT_SETTING is the recorded spend of costs.csv's first SPENT_ROWS data rows (llm.spent_usd, the function
    `runner budget` uses), rounded down to the cent's tenth, so max_usd is at most the spend already recorded."""
    lines = (REPO_ROOT / "results" / "costs.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    head = tmp_path / "costs.csv"
    head.write_text("".join(lines[:SPENT_ROWS + 1]), encoding="utf-8")
    spent = llm.spent_usd(head)
    assert len(llm.csv_rows(head)) == SPENT_ROWS and round(spent, 3) == SPENT_AT_SETTING <= spent
    assert llm.csv_rows(head)[-1]["timestamp_utc"] == "2026-10-17T09:26:42+00:00"


def _fits(cfg: config.RunConfig, spent: float, only: list[str] | None = None,
          approved_usd: float | None = None) -> budget.Plan:
    """The runner's planning guard (``budget.plan``, as `runner budget` and a paid start run it) at ``spent``, at
    ``approved_usd`` of approved pieces (default ``llm.APPROVED_USD``)."""
    return budget.plan(cfg.select(only), {}, budget.Spend(spent, spent, 0.0, 0.0), cfg.max_usd, cfg.milestone,
                       approved_usd)


def _spent_at_setting(tmp_path, rows: int = SPENT_ROWS) -> float:
    """The recorded spend when the M2 configs' max_usd values were set: costs.csv's first SPENT_ROWS data rows (the
    test above), or F0/F3's F0F3_SPENT_ROWS, by llm.spent_usd, the function `runner budget` uses; not today's spend,
    which grows."""
    lines = (REPO_ROOT / "results" / "costs.csv").read_text(encoding="utf-8").splitlines(keepends=True)
    head = tmp_path / f"costs-at-setting-{rows}.csv"
    head.write_text("".join(lines[:rows + 1]), encoding="utf-8")
    assert len(llm.csv_rows(head)) == rows
    return llm.spent_usd(head)


def test_the_m2_spend_settings(no_network, tmp_path):
    """PR #108 question 1, the researcher's approval of 2026-10-19: M2 may use the $113.54 left of the $150 approved,
    the 12 pilots first, held to $15, then the F1 grid in sessions the budget check fits. Piece 3, applied on
    2026-10-23 (S1), adds $100 to the approved pieces ($250) and changes no max_usd.
    - The pilots: max_usd is the recorded spend when it was set plus $15, so at that spend they fit and nothing more
      fits once $15 more is recorded. Checked at that spend, not today's: their run has started (#121), so their
      config is fixed (question 2), and later spend need not leave them room.
    - The grid: max_usd 500, the MVP cap, set once, so its file never changes after its first session; the approved
      pieces (llm.APPROVED_USD) and M2's cap bind. All 360 loops never fit at once (about $373 reserved); each session
      of two whole draws ($74.63) fits at the recorded spend when the value was set, also after the pilots' $15, at
      Q1's $150 of approved pieces, at piece 3's $250 and at today's llm.APPROVED_USD ($431 from M3 day, $500 from
      2026-11-30 with piece 5).
    - F0/F3 (the researcher's approval of 2026-10-26, decisions 2026-10-26, B; #139): max_usd 500, the MVP cap, set
      once, so the approved pieces and M2's cap bind, as for the grid. All 192 loops never fit at once: they reserve
      $199.00, above the $159.79 of room left at the spend when the value was set ($90.210) and so at any later spend
      while the approved pieces stay at $250. Each session of two whole draws ($49.75) fits at that spend, at $250 of
      approved pieces; at today's spend the runner's own budget check decides each session, as for the grid.
    - Piece 4 (approved 2026-11-11, applied with M3's configs) raises the approved pieces to $431 and changes no M2
      max_usd; the readings above are made at the $250 in force when each value was set (M2_APPROVED_USD).
    - The run-last blocks (the researcher's approval of 2026-11-08, decisions 2026-11-08 (later), item 3; #175):
      max_usd 500, set once, as F0/F3's. At the spend when the value was set ($142.659) each block, and K = 300's
      first stage, fits at $250 of approved pieces; later, the runner's own budget check decides each session.
    - Any other paid config would stay at the recorded spend, with no allowance, and fit no loop until its piece;
      none is left."""
    spent_now = llm.spent_usd(REPO_ROOT / "results" / "costs.csv")
    assert spent_now >= SPENT_AT_SETTING  # append-only
    assert M2_APPROVED_USD == 250.0 and llm.APPROVED_USD == 500.0 and budget.MILESTONE_CAPS["M2"] == 320.0
    assert round(Q1_APPROVED_USD - SPENT_AT_SETTING, 2) == 113.54  # what M2 might use at Q1
    assert round(M2_APPROVED_USD - SPENT_AT_SETTING, 2) == round(113.54 + 100.0, 2)  # and piece 3's $100 more
    for name in PAID:
        cfg, c = load(name), raw(name)["comment"]
        assert cfg.milestone == "M2" and cfg.max_usd == MAX_USD.get(name, SPENT_AT_SETTING), name
        assert f"max_usd {cfg.max_usd:g}:" in c and (name in ("m2-f1-grid.json", "m2-f0f3.json", *RUN_LAST)
                                                      or f"(${SPENT_AT_SETTING:.3f}," in c)
        assert "PR #108, question 1" in c or "PR #108 question 1" in c, name
        if name not in MAX_USD:  # no allowance: no loop fits at the recorded spend or any later one
            assert "no allowance" in c and "once, by a reviewed commit before its run's first session" in c
            for spent in (SPENT_AT_SETTING, spent_now):
                pl = _fits(cfg, spent)
                assert not pl.fits and pl.loops_fit == 0, name
    spent_then = _spent_at_setting(tmp_path)
    assert round(spent_then, 3) == SPENT_AT_SETTING
    pilots = load("m2-pilots.json")
    assert pilots.max_usd == round(SPENT_AT_SETTING + PILOT_ALLOWANCE, 3)
    pl = _fits(pilots, spent_then)
    assert pl.fits and pl.reserve == pytest.approx(12.4377, abs=1e-4) and pl.reserve <= PILOT_ALLOWANCE
    assert not _fits(pilots, spent_then + PILOT_ALLOWANCE).fits  # held to $15
    grid = load("m2-f1-grid.json")
    assert grid.max_usd == 500.0 and "the MVP cap" in raw("m2-f1-grid.json")["comment"]
    whole = _fits(grid, spent_now)
    assert whole.reserve == pytest.approx(373.13, abs=0.01) and whole.reserve > budget.MILESTONE_CAPS["M2"]
    assert not whole.fits and whole.limit == llm.APPROVED_USD  # the approved pieces bind, not max_usd
    assert "about $373" in raw("m2-f1-grid.json")["comment"]
    for name in GRID_SESSIONS:
        ids = config.read_selection(CONFIGS / name)
        # at the spend when the grid's value was set, before and after the pilots' $15, as question 1 decided, at Q1's
        # $150 of approved pieces, at piece 3's $250 (M2_APPROVED_USD) and at llm.APPROVED_USD ($500 from 2026-11-30);
        # at today's spend the runner's own budget check decides each session (no session would fit after $15 more
        # above $160.37 recorded at $250, above $60.37 at $150)
        for approved in (Q1_APPROVED_USD, M2_APPROVED_USD, llm.APPROVED_USD):
            for spent in (spent_then, spent_then + PILOT_ALLOWANCE):
                pl = _fits(grid, spent, ids, approved)
                assert pl.fits and pl.reserve == pytest.approx(74.63, abs=0.01), (name, spent, approved)
                assert pl.limit == approved  # the limit is the approved pieces, not max_usd
        assert "$74.63 reserved" in (CONFIGS / name).read_text(encoding="utf-8")
    f0f3, c = load("m2-f0f3.json"), raw("m2-f0f3.json")["comment"]
    assert f0f3.max_usd == 500.0
    for words in ("max_usd 500: the MVP cap (PLAN section 13), set once,", "(decisions 2026-10-26, B; #139)",
                  "what binds is the approved pieces (llm.APPROVED_USD, $250 from 2026-10-23)", "M2's cap ($320)",
                  "max_usd caps total recorded spend, not a run's own",
                  "m2-f0f3-draws-0-1.txt to m2-f0f3-draws-6-7.txt (--only-file; two whole main draws each, 48 loops,"):
        assert words in c, words
    f0f3_then = _spent_at_setting(tmp_path, F0F3_SPENT_ROWS)
    assert round(f0f3_then, 3) == F0F3_SPENT_AT_SETTING and f0f3_then <= spent_now  # append-only
    room_then = M2_APPROVED_USD - f0f3_then
    whole = _fits(f0f3, spent_now, None, M2_APPROVED_USD)  # "while the approved pieces stay at $250"
    assert whole.reserve == pytest.approx(199.00, abs=0.005) and whole.reserve > room_then >= whole.room
    assert not whole.fits and whole.limit == M2_APPROVED_USD  # the approved pieces bind, not max_usd
    assert not _fits(f0f3, f0f3_then, None, M2_APPROVED_USD).fits
    assert (f"the 192 loops reserve ${whole.reserve:.2f}, above the room the approved pieces leave (${room_then:.2f} "
            f"at the ${F0F3_SPENT_AT_SETTING:.3f} recorded on main when this value was set, results/costs.csv's "
            f"{F0F3_SPENT_ROWS:,} rows, the last at 2026-10-26T10:39:46 UTC)") in c
    for name in F0F3_SESSIONS:
        ids = config.read_selection(CONFIGS / name)
        for spent in (f0f3_then,):  # at the setting's spend only; today's is the runner's budget check (#140 review)
            pl = _fits(f0f3, spent, ids, M2_APPROVED_USD)
            assert pl.fits and pl.reserve == pytest.approx(49.75, abs=0.005), (name, spent)
            assert pl.limit == M2_APPROVED_USD  # the limit is the approved pieces, not max_usd
        assert f"${pl.reserve:.2f} reserved" in (CONFIGS / name).read_text(encoding="utf-8")
        assert f"${pl.reserve:.2f} reserved" in c
    run_last_then = _spent_at_setting(tmp_path, RUN_LAST_SPENT_ROWS)
    assert round(run_last_then, 3) == RUN_LAST_SPENT_AT_SETTING and run_last_then <= spent_now  # append-only
    for name in RUN_LAST:
        cfg, c = load(name), raw(name)["comment"]
        assert cfg.max_usd == 500.0, name
        for words in ("max_usd 500: the MVP cap (PLAN section 13), set once,",
                      "(results/decisions.md, 2026-11-08 (later), item 3; #175;",
                      "what binds is the approved pieces (llm.APPROVED_USD, $250 from 2026-10-23)", "M2's cap ($320)",
                      "max_usd caps total recorded spend, not a run's own",
                      "section 9.7's compute trigger is retired by the dated amendment of 2026-11-08",
                      "2026-11-08 (later), item 1; #175", "the researcher's go (given on 2026-11-08, item 3)",
                      f"inside the room the approved pieces leave (${M2_APPROVED_USD - run_last_then:.2f} at the "
                      f"${RUN_LAST_SPENT_AT_SETTING:.3f} recorded on main when this value was set, results/costs.csv's "
                      f"{RUN_LAST_SPENT_ROWS:,} rows at 037adb7)"):
            assert words in c, (name, words)
        for gone in ("dropped only under", "no allowance", "is not approved yet", "$150 on 2026-10-19"):
            assert gone not in c, (name, gone)
        pl = _fits(cfg, run_last_then, None, M2_APPROVED_USD)
        assert pl.fits and pl.reserve == pytest.approx(RUN_LAST_RESERVE[name], abs=0.005), name
        assert pl.limit == M2_APPROVED_USD  # the limit is the approved pieces, not max_usd
        assert f"reserve ${pl.reserve:.2f}" in c, name
    k300 = load("m2-k300.json")
    pl = _fits(k300, run_last_then, config.read_selection(CONFIGS / "m2-k300-stage1.txt"), M2_APPROVED_USD)
    assert pl.fits and pl.reserve == pytest.approx(K300_STAGE1_RESERVE, abs=0.005)
    assert f"the first stage's 4 (m2-k300-stage1.txt) ${pl.reserve:.2f}" in raw("m2-k300.json")["comment"]


def test_every_m2_session_list_selects_its_count_from_its_config():
    """Every committed M2 --only-file list names distinct loops of its own config, as many as M2_STAGES says."""
    for name, (cfg_name, n) in M2_STAGES.items():
        ids = config.read_selection(CONFIGS / name)
        sel = load(cfg_name).select(ids)  # refuses an id that is not a loop of the config
        assert len(ids) == len(set(ids)) == len(sel) == n, name


def test_the_c5_under_f3_list_is_the_f3_half_of_its_config():
    """Decisions 2026-11-08 (later), item 2: C5 under F0 is dropped and C5 under F3 kept, so m2-c5-f0f3.json (itself
    unchanged) runs from a committed --only-file list of its 120 F3 loops, in its own order, built by
    analysis/m2_c5_f3_list.py; its header names the decision, the launch line and the config's sha256."""
    from analysis import m2_c5_f3_list

    c5f = load("m2-c5-f0f3.json")
    name = "m2-c5-f0f3-f3.txt"
    ids = config.read_selection(CONFIGS / name)
    sel = c5f.select(ids)  # refuses an id that is not a loop of the config
    assert len(ids) == len(set(ids)) == len(sel) == 120
    assert {s.arm for s in sel} == {"F3"} and {s.n_val for s in sel} == {200}
    assert ids == [s.loop_id for s in c5f.loops if s.arm == "F3"]  # every F3 loop, in the config's order
    text = (CONFIGS / name).read_text(encoding="utf-8")
    todo, sha = m2_c5_f3_list.f3_loops()
    assert text == m2_c5_f3_list.text(todo, sha)  # the committed list is the builder's output
    assert "# --config harness/configs/m2-c5-f0f3.json --run-id m2-c5-f0f3 --only-file <this file>" in text
    assert "2026-11-08 (later), item 2" in text


def test_the_grids_session_lists_are_two_whole_draws_each():
    """PR #108 question 1: the grid runs in the committed --only-file lists, each two whole main draws (12 instances x
    3 n x 2 draws = 72 loops); together they hold every grid loop once."""
    grid = load("m2-f1-grid.json")
    seen = []
    for name, draws in GRID_SESSIONS.items():
        sel = grid.select(config.read_selection(CONFIGS / name))  # refuses an id that is not a grid loop
        assert {(s.instance_id, s.n_val, s.draw) for s in sel} == {
            (i, n, d) for i in twelve() for n in NS for d in draws}, name
        seen += [s.loop_id for s in sel]
        assert f"--only-file harness/configs/{name}" in (CONFIGS / name).read_text(encoding="utf-8")
    assert sorted(seen) == sorted(grid.loop_ids()) and len(seen) == 360
    assert "m2-f1-grid-draws-0-1.txt to m2-f1-grid-draws-8-9.txt" in raw("m2-f1-grid.json")["comment"]


def test_the_f0f3_session_lists_are_two_whole_draws_each():
    """Decisions 2026-10-26, B (#139): F0/F3 main draws 0-7 runs, as the grid does, in the committed --only-file lists,
    each two whole main draws (12 instances x F0 and F3 x 2 draws = 48 loops, n = 200); together they hold every F0/F3
    loop once, and each header names its list of 4, its draws and loop count, and ends with its launch line."""
    f0f3 = load("m2-f0f3.json")
    seen = []
    for k, (name, draws) in enumerate(F0F3_SESSIONS.items(), start=1):
        ids = config.read_selection(CONFIGS / name)
        sel = f0f3.select(ids)  # refuses an id that is not an F0/F3 loop, and drops a repeated one
        assert len(ids) == len(set(ids)) == len(sel)  # so count the file's own lines too: no id is listed twice
        assert {(s.instance_id, s.arm, s.n_val, s.draw) for s in sel} == {
            (i, arm, 200, d) for i in twelve() for arm in ("F0", "F3") for d in draws}, name
        assert len(sel) == M2_STAGES[name][1] == 48
        seen += [s.loop_id for s in sel]
        text = (CONFIGS / name).read_text(encoding="utf-8")
        head = [line for line in text.splitlines() if line.startswith("#")]
        assert f"session list {k} of 4" in head[0] and f"main draws {draws[0]}-{draws[1]}, 48 loops" in head[1]
        assert head[-2:] == [
            "# uv run python -m harness.runner run --config harness/configs/m2-f0f3.json --run-id m2-f0f3 \\",
            f"#     --only-file harness/configs/{name} --prereg-version <the frozen PREREG's sha256>"]
    assert sorted(seen) == sorted(f0f3.loop_ids()) and len(seen) == len(set(seen)) == 192
    assert "m2-f0f3-draws-0-1.txt to m2-f0f3-draws-6-7.txt" in raw("m2-f0f3.json")["comment"]


def test_the_controls_first_session_is_one_loop_per_control_key():
    """PR #108 question 5: the controls run as an unpaid runner only when no paid session is live, at 6 in flight, and
    their first session is a committed 10-loop list, one loop per control key (C2, C3-TPE and C5 at each n, C3-random
    at n = 200), which runs to its end, sandbox checks included, before the first deciding reading."""
    ctrl = load("m2-controls.json")
    sel = ctrl.select(config.read_selection(CONFIGS / "m2-controls-session1.txt"))
    keys = [(s.proposer.kind, s.n_val) for s in sel]
    assert sorted(keys) == sorted([(k, n) for k in ("c2", "c3-tpe", "c5") for n in NS] + [("c3-random", 200)])
    assert len(set(keys)) == len(keys) == 10 and {s.draw for s in sel} == {0}
    assert len({s.instance_id for s in sel}) == 10  # each key on its own instance
    head = (CONFIGS / "m2-controls-session1.txt").read_text(encoding="utf-8")
    assert "runs to its end, sandbox" in head and "before the first deciding reading" in head
    for name in ("m2-controls.json", "m2-c5-mixes.json"):
        c = raw(name)["comment"]
        assert "only when no paid session is live, at 6 loops in flight (PR #108 question 5" in c, name
        assert load(name).loops_in_flight == 6
    c = raw("m2-controls.json")["comment"]
    assert "m2-controls-session1.txt" in c and "runs to its end, sandbox checks included, before the first " \
        "deciding reading" in c


def test_every_paid_config_is_fixed_from_its_runs_first_session():
    """PR #108 question 2: the file names stay the run ids, and a paid config is fixed from its run's first session
    (the runner refuses another config under the same run id), so any later change moves the remaining loops to a new
    run id; each paid comment says so."""
    for name in PAID:
        c = raw(name)["comment"]
        assert "This file is fixed from its run's first session" in c and "to a new run id (PR #108 question 2)" in c


def test_the_disk_figures_the_comments_state():
    """PR #108 question 4 (no settings change): the runner's start check (``runner.projected_bytes``) reserves a
    pred.npy (16.7 MB at 2 classes, every instance's count) for every valid proposal left, though the loop keeps it
    only for near-delta and would-be-accepted proposals: about 1.8-2.6 GB per grid loop and 150 GB for a 72-loop
    session, about 5.4-7.8 GB per K = 300 loop and 150 GB for the 24, as the configs' comments state."""
    from harness import streams

    layout = streams.StreamLayout()
    n_classes = {json.loads((REPO_ROOT / "instances" / f"{i}.json").read_text(encoding="utf-8"))["n_classes"]
                 for i in twelve()}
    assert n_classes == {2} and round(8 * layout.n_rows * 2 / 1e6, 1) == 16.7

    def gb(specs):
        return [runner.projected_bytes(s, s.max_attempts + 1, s.K, layout, 2) / 1e9 for s in specs]

    grid, k300 = load("m2-f1-grid.json"), load("m2-k300.json")
    g, k = gb(grid.loops), gb(k300.loops)
    assert (round(min(g), 1), round(max(g), 1)) == (1.8, 2.6) and (round(min(k), 1), round(max(k), 1)) == (5.4, 7.8)
    session = gb(grid.select(config.read_selection(CONFIGS / "m2-f1-grid-draws-0-1.txt")))
    assert round(sum(session)) == 150 and round(sum(k)) == 150
    # the pred.npy part alone, as decisions 2026-10-19 (Q4) states it: about 1.7 GB per grid loop, 5 GB per K = 300 loop
    assert (round(100 * 8 * layout.n_rows * 2 / 1e9, 1), round(300 * 8 * layout.n_rows * 2 / 1e9)) == (1.7, 5)
    g_c, k_c = raw("m2-f1-grid.json")["comment"], raw("m2-k300.json")["comment"]
    assert "(about 1.7 GB per grid loop, results/decisions.md, 2026-10-19, Q4)" in g_c
    assert "about 1.8-2.6 GB per loop by n and about 150 GB for a 72-loop session" in g_c
    assert "(about 5 GB per K = 300 loop, results/decisions.md, 2026-10-19, Q4)" in k_c
    assert "about 5.4-7.8 GB per loop by n and about 150 GB for the 24 loops at once" in k_c


def test_the_two_droppable_control_items_launch_apart_from_the_m2_start_controls():
    """PREREG section 9.7 drops an item only before it starts, and its drop order puts C5 under F0/F3 and C3-random at
    n >= 2,000 first. The researcher decided on 2026-10-19 (PR #108 question 7, option 7b; #107's reading 7): both are
    held until the reading before K = 300 and launched with K = 300 only if that reading leaves them undropped. So
    each has its own config and run id, holds no loop of the controls that start with M2, and its comment says so."""
    start = set(load("m2-controls.json").loop_ids())
    for name in ("m2-c5-f0f3.json", "m2-controls-c3r-2k-20k.json"):
        assert RUN_IDS[name] != RUN_IDS["m2-controls.json"] and not set(load(name).loop_ids()) & start
        c = raw(name)["comment"]
        assert ("held until analysis/m2_progress.py's reading before K = 300, and launched with K = 300 only if that "
                "reading leaves it undropped (option 7b") in c
        assert "does not start with M2" in c and "PR #108 question 7" in c
        assert "the script stops and asks if it has loops earlier" in c  # as decisions 2026-10-19 and the script say
    # the script holds the same two items (analysis/m2_progress.py, HELD_UNTIL_K300, since #109)
    from analysis import m2_progress as mp

    assert set(mp.HELD_UNTIL_K300) == {"c5-f0f3", "c3-random-n2k-20k"}
    assert {b for name in ("m2-c5-f0f3.json", "m2-controls-c3r-2k-20k.json") for b in BLOCKS_OF[name]} ==         set(mp.HELD_UNTIL_K300)


# The blocks of analysis/m2_progress.py (PREREG section 9.7's script) that each config's loops make up
BLOCKS_OF = {"m2-f1-grid.json": {"f1-grid": 360}, "m2-f0f3.json": {"f0f3-draws-0-7": 192},
             "m2-f0f3-d89.json": {"f0f3-draws-8-9": 48}, "m2-d2.json": {"d2": 40}, "m2-k300.json": {"k300": 24},
             "m2-controls.json": {"c2": 360, "c3-tpe": 360, "c5": 360, "c3-random-n200": 120},
             "m2-controls-c3r-2k-20k.json": {"c3-random-n2k-20k": 240}, "m2-c5-mixes.json": {"c5-mixes": 24},
             "m2-c5-f0f3.json": {"c5-f0f3": 240}}


def test_the_configs_make_up_the_blocks_the_descoping_trigger_reads(tmp_path):
    """analysis/m2_progress.py reads each loop's spec.json and places it in one pinned block (``block_of``): every
    main-namespace loop of the M2 configs, written as its spec.json and read back by the script's own reader, falls in
    exactly one block, the blocks' planned counts are met exactly, and every item of the drop order is one config that
    holds that item only, so dropping it is not launching that config. The pilots are namespace pilot, outside the
    script's inventory."""
    from analysis import m2_progress as mp

    got: dict[str, dict[str, int]] = {}
    path = tmp_path / "spec.json"
    for name in M2_LOOPS:
        for s in load(name).loops:
            path.write_text(json.dumps(s.to_json()), encoding="utf-8")
            spec = mp.read_spec(path)
            if s.namespace == "pilot":
                assert name == "m2-pilots.json"
                with pytest.raises(mp.Refused, match="main namespace only"):
                    mp.block_of(spec)
                continue
            b = mp.block_of(spec).id
            assert spec["machine_time_factor"] == mp.GRID_FACTOR == GRID_FACTOR  # the script stops on any other
            got.setdefault(name, {}).setdefault(b, 0)
            got[name][b] += 1
    assert got == BLOCKS_OF
    planned = {b.id: b.loops for b in mp.BLOCKS}
    assert {b: n for blocks in got.values() for b, n in blocks.items()} == planned
    for item in mp.DROP_ORDER:  # each drop item is its own config
        (owner,) = [name for name, blocks in got.items() if item in blocks]
        assert set(got[owner]) == {item}, (item, owner)
