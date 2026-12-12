"""analysis/m4_sonnet_cells.py (M4 reading R1, exploratory) on synthetic loops.jsonl lines only: cells are matched by
design factors (other proposers, n, draws, instances, arms, disclosures, K and namespaces are dropped); the unit rule
(balanced units against the other completed loops, the pilot's loops in the n = 200, draw 0 unit); the refusals (a
missing cell, a cell named twice, mixed machines, a loop in two lines, outside the planned cells, an existing --out,
inputs not committed), each writing nothing; no outcome field selects (every other field mutated, the selection
unchanged); mixed settings flagged, never refused; the paired differences by hand, their seeded replicates (the
project's stream layout, the two comparisons drawing the same cells), the subsets and carried-forward truncated loops;
the sha256s recorded; luna's and GLM-5.3's lines outside the shared cells never reach an output; the CLI prints fixed
lines only; and the filtered files feed analysis/m4_estimands.py unchanged.

decomp, on synthetic replay_loops.jsonl lines: the replay lines are matched to the selected cells by the loop and the
design factors only (every other field mutated, the match unchanged; a D2 or other-namespace loop of luna's with the
same instance, draw and n is told apart by its loops.jsonl line); each arm's decomposition is m4_decomposition.py's
own on the same lines (its read_replays and boot_report on a replay folder where every cell is shared, and, with
luna's and GLM-5.3's loops outside the cells, on a folder of each set's kept lines only), with its seed strings; the
refusals (a missing cell in a replay, a cell named twice, a Sonnet line outside the planned cells or not in the loops
files, a design factor that differs, a loop in two replay lines, no valid candidate set, two arm labels, a malformed
line or read that boot_report could not read, inputs not committed), each writing nothing and, at the CLI, exiting 2
with a refusal line; the operational numbers by hand, "not available" for a missing field; the sha256s; fixed CLI
lines.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_replay as LR
from analysis import m4_decomposition as M4D
from analysis import m4_estimands as M4E
from analysis import m4_sonnet_cells as M
from bottomless.seeds import REPO_ROOT as REAL_ROOT

B = 200
KS = [10, 30, 100]
SIX = list(M.INSTANCES)
RUNS = {"sonnet": "syn-sonnet-block", "luna": "syn-luna-grid", "glm": "syn-glm-block"}
PILOT_RUN = "syn-sonnet-pilot"
SCIENCE = {"sonnet": "a" * 64, "luna": "b" * 64, "glm": "a" * 64}
PREREG = {"sonnet": "p" * 64, "luna": "q" * 64, "glm": "p" * 64}


def line(arm: str, inst: str, draw: int, n: int, *, run_id: str | None = None, seed: int | None = None,
         truncated: bool = False, done: bool = True, machine: str = "h285", label: str | None = None,
         model: str | None = None, namespace: str = "main", armf: str = "F1", disclosure: str = "D1", K: int = 100,
         sentinel: bool = False) -> dict:
    """A synthetic loops.jsonl line with the fields analysis/loop_summary.py writes and inference.reads uses."""
    label = label or M.ARMS[arm]["proposer_label"]
    model = model or M.ARMS[arm]["model_requested"]
    run_id = run_id or RUNS[arm]
    if seed is None:
        seed = zlib.crc32(f"{arm}/{inst}/{draw}/{n}/{label}/{namespace}/{armf}/{disclosure}/{K}".encode())
    rng = np.random.default_rng(seed)
    big = 1e6 if sentinel else 1.0
    V0, T0 = big * (0.70 + 0.02 * rng.random()), big * (0.71 + 0.02 * rng.random())
    reads, vk, tk, acc, false, unres = [], V0, T0, 0, 0, 0
    for k in (10, 30, 100):
        vk -= big * 0.01 * rng.random()
        tk -= big * 0.01 * (rng.random() - 0.3)
        acc += int(rng.integers(0, 4)) * (1000000 if sentinel else 1)
        false += int(rng.integers(0, 2))
        unres += int(rng.integers(0, 2)) if k == 100 else 0
        reads.append({"K": k, "K_read": min(k, 90) if truncated else k, "truncated": truncated and k == 100,
                      "incumbent": 3, "V_K": vk, "T_K": tk, "vgain": V0 - vk, "E1": None, "E2": T0 - tk,
                      "n_accepted": acc + false + unres, "n_accepted_false": false,
                      "n_accepted_unresolved": unres})
    frng = np.random.default_rng(seed + 7)  # the operational fields, from their own stream
    att = int(frng.integers(100, 151))
    scale = 1000000 if sentinel else 1
    failures = {"attempts": att * scale, "valid": (att - int(frng.integers(0, 30))) * scale,
                "replies": (att - int(frng.integers(0, 5))) * scale, "cut_replies": int(frng.integers(0, 6)) * scale}
    failures["failed"] = failures["attempts"] - failures["valid"]
    costs = {"cost_usd_list": big * (2.0 + frng.random()), "cost_usd_billed_est": big * (1.0 + frng.random())}
    return {
        "run_id": run_id, "loop_id": f"{namespace}-{inst}-d{draw}-n{n}-{armf}-{disclosure}-K{K}-{label}",
        "experiment": run_id, "namespace": namespace, "instance_id": inst, "card_hash": "c" * 64, "draw": draw,
        "n_val": n, "arm": armf, "disclosure": disclosure, "K": K, "proposer_label": label, "proposer_kind": "llm",
        "model_requested": model, "provider": "syn", "reasoning_effort": "medium", "tier": "default",
        "max_tokens": 16000, "eval_mode": "sandbox", "counting": "t", "truncated_K_rule": "carry_forward",
        "max_attempts": 150, "full_scoring": "accepted_or_near_delta", "machine": machine,
        "machine_time_factor": 0.292, "history_window": {"valid": 10}, "accept_precision": "full",
        "feedback_digits": 4, "template_version": "t" * 64, "prereg_version": PREREG.get(arm, "p" * 64),
        "image_id": "sha256:" + "i" * 64, "host_packages": {"numpy": "x"}, "limits": {"cpus": 1},
        "science_hash": SCIENCE.get(arm, "a" * 64), "prefix_rows": 200000, "shadow_R": 30,
        "accept_predict_headroom": 0.8, "setting_id": "s" * 12, "cell_id": "c" * 12, "variant_id": arm[:12],
        "experiment_key_id": "k" * 64, "git_commit": "g" * 40, "done": done,
        "exit_reason": "truncated" if truncated else "done" if done else "paused: x", "truncated": truncated,
        "K_reached": 90 if truncated else 100, "sigma0_ll": big * (0.4 + 0.1 * rng.random()), "sigma0_err": 0.3,
        "V_0": V0, "T_0": T0, "index0_kind": "starter", "reads": reads,
        "ref": {"status": "ok", "R_ref": T0 - big * 0.05, "R_ref_sandbox": T0 - big * 0.049, "T_start": T0},
        "quality": {"n_valid": 90, "n_attempts": 100}, **costs, "failures": failures, "E1_SU_final": None,
        "E2_SU_final": None, "timing_median": {}}


def sonnet_lines(units: dict[tuple[int, int], list[str]], pilot: bool = True) -> list[dict]:
    """Sonnet's completed loops: for each (n, draw), the instances listed; pool-004 and pool-013 at n = 200, draw 0
    come from the pilot run (``pilot``)."""
    out = []
    for (n, d), insts in units.items():
        for i in insts:
            rid = PILOT_RUN if pilot and (n, d) == (200, 0) and i in ("pool-004", "pool-013") else None
            out.append(line("sonnet", i, d, n, run_id=rid))
    return out


def grid(arm: str, ns=(200, 2000), draws=range(5), insts=tuple(SIX)) -> list[dict]:
    return [line(arm, i, d, n) for n in ns for d in draws for i in insts]


ALL_200 = {(200, 0): SIX, (200, 1): SIX}


def write_lines(path: Path, lines: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r) + "\n" for r in lines).encode("utf-8"))
    return path


def select(tmp_path: Path, arms: dict[str, list[dict]]) -> dict:
    paths = {a: [write_lines(tmp_path / "in" / f"{a}.jsonl", rs)] for a, rs in arms.items()}
    lines, _, _ = M.read_inputs(paths, tmp_path)
    return M.select(lines)


def base_arms() -> dict[str, list[dict]]:
    return {"sonnet": sonnet_lines(ALL_200), "luna": grid("luna", ns=(200, 2000, 20000), draws=range(10)),
            "glm": grid("glm")}


def proper(sel: dict) -> dict:
    """What the selection chose: cells and loops per set, units, the planned cells left, the kept lines."""
    return {"sets": {st: [{k: v for k, v in r.items() if k != "mixed_settings"} for r in sel[st]] for st in M.SETS},
            "units": sel["units"], "planned_without_completed": sel["planned_without_completed"],
            "kept": {st: {a: [ln.loop for ln in sel["_lines"][st][a]] for a in M.ARMS} for st in M.SETS},
            "completed": sel["counts"]["sonnet_completed"]}


# the constants against the committed configs -------------------------------------------------------------------------
def test_the_instances_and_planned_cells_are_the_committed_configs():
    cells, cfgs = set(), []
    for name in ("m4-sonnet-pilot.json", "m4-sonnet-opt2.json"):
        c = json.loads((REAL_ROOT / "harness" / "configs" / name).read_text(encoding="utf-8"))
        cfgs.append(c)
        for g in c["groups"]:
            cells |= {(i, d, n) for i in g["instances"] for d in g["draws"] for n in g["n_val"]}
    assert cells == {(c[1], c[2], c[3]) for c in M.planned_cells()} and len(cells) == 60
    assert {c[1] for c in M.planned_cells()} == set(M.INSTANCES) and len(M.INSTANCES) == 6
    for c in cfgs:
        assert c["namespace"] == M.PLANNED["namespace"] and c["arms"] == [M.PLANNED["arm"]]
        assert c["disclosure"] == M.PLANNED["disclosure"] and c["K"] == M.PLANNED["K"]
        assert c["proposer"]["label"] == M.ARMS["sonnet"]["proposer_label"]
        assert c["proposer"]["model"] == M.ARMS["sonnet"]["model_requested"]


# cell matching ------------------------------------------------------------------------------------------------------
def test_cells_are_matched_by_design_factors_only(tmp_path):
    arms = base_arms()
    for arm in ("luna", "glm"):  # lines that share instance, draw and n with a Sonnet cell but not the cell
        arms[arm] += [line(arm, "pool-002", 0, 200, armf="F0"), line(arm, "pool-002", 0, 200, disclosure="D2"),
                      line(arm, "pool-002", 0, 200, K=300), line(arm, "pool-002", 0, 200, namespace="pilot"),
                      line(arm, "pool-002", 0, 200, label="c3-tpe", model="none"),
                      line(arm, "pool-002", 0, 200, label="c5", model=None)]
    arms["luna"] += [line("luna", "pool-000", 0, 200)]  # an instance outside the shared subset
    sel = select(tmp_path, arms)
    want = sorted((n, d, SIX.index(i)) for (n, d), insts in ALL_200.items() for i in insts)
    for arm in M.ARMS:
        kept = sel["_lines"]["balanced"][arm]
        assert sorted((ln.data["n_val"], ln.data["draw"], SIX.index(ln.data["instance_id"])) for ln in kept) == want
        assert all((ln.data["namespace"], ln.data["arm"], ln.data["disclosure"], ln.data["K"]) ==
                   ("main", "F1", "D1", 100) and ln.data["proposer_label"] == M.ARMS[arm]["proposer_label"]
                   for ln in kept)
        assert sel["_lines"]["other"][arm] == []
    assert sel["counts"]["other_proposer_lines_dropped"] == {"sonnet": 0, "luna": 2, "glm": 2}
    assert sel["counts"]["kept_lines"]["balanced"] == {"sonnet": 12, "luna": 12, "glm": 12}
    assert [r["loops"]["luna"] for r in sel["balanced"]] == [ln.loop for ln in sel["_lines"]["balanced"]["luna"]]


def test_the_filtered_files_hold_input_lines_unchanged_in_input_order(tmp_path):
    arms = base_arms()
    random.Random(3).shuffle(arms["luna"])
    paths = {a: [write_lines(tmp_path / "in" / f"{a}.jsonl", rs)] for a, rs in arms.items()}
    lines, _, _ = M.read_inputs(paths, tmp_path)
    texts = M.filtered_texts(M.select(lines))
    assert set(texts) == {f"{s}-{a}.jsonl" for s in M.SETS for a in M.ARMS}
    for a in M.ARMS:
        src = paths[a][0].read_text(encoding="utf-8").splitlines()
        out = texts[f"balanced-{a}.jsonl"].splitlines()
        assert out and all(x in src for x in out)
        assert [src.index(x) for x in out] == sorted(src.index(x) for x in out)  # input order
        assert texts[f"other-{a}.jsonl"] == ""


# the unit rule ------------------------------------------------------------------------------------------------------
def test_the_unit_rule_balanced_units_and_other_completed_loops(tmp_path):
    units = {(200, 0): SIX, (200, 1): SIX[:5], (2000, 0): SIX, (2000, 2): ["pool-002", "pool-035"]}
    arms = {"sonnet": sonnet_lines(units), "luna": grid("luna"), "glm": grid("glm")}
    sel = select(tmp_path, arms)
    key = [(r["n_val"], r["draw"], r["instance_id"]) for r in sel["balanced"]]
    assert key == [(200, 0, i) for i in SIX] + [(2000, 0, i) for i in SIX]  # unit order, then INSTANCES' order
    assert [(r["n_val"], r["draw"], r["instance_id"]) for r in sel["other"]] == \
        [(200, 1, i) for i in SIX[:5]] + [(2000, 2, "pool-002"), (2000, 2, "pool-035")]
    u = {(x["n_val"], x["draw"]): x for x in sel["units"]}
    assert len(u) == 10 and sum(x["complete"] for x in sel["units"]) == 2
    assert u[(200, 1)] == {"n_val": 200, "draw": 1, "complete": False, "completed": 5,
                           "missing_instances": ["pool-035"]}
    assert u[(2000, 4)]["completed"] == 0 and u[(2000, 4)]["missing_instances"] == SIX
    c = sel["counts"]
    assert (c["balanced_cells"], c["other_cells"], c["planned_without_completed"]) == (12, 7, 41)
    assert len(sel["planned_without_completed"]) == 41
    assert {"instance_id": "pool-035", "draw": 1, "n_val": 200} in sel["planned_without_completed"]
    for a in M.ARMS:
        assert len(sel["_lines"]["balanced"][a]) == 12 and len(sel["_lines"]["other"][a]) == 7


def test_the_pilot_loops_belong_to_the_n200_draw0_unit(tmp_path):
    sel = select(tmp_path, base_arms())
    d0 = [r for r in sel["balanced"] if (r["n_val"], r["draw"]) == (200, 0)]
    assert len(d0) == 6
    runs = {r["instance_id"]: r["loops"]["sonnet"].split("/")[0] for r in d0}
    assert runs["pool-004"] == runs["pool-013"] == PILOT_RUN
    assert {runs[i] for i in SIX if i not in ("pool-004", "pool-013")} == {RUNS["sonnet"]}
    # without the pilot's two loops the unit is incomplete: its four block loops go to the other set
    arms = base_arms()
    arms["sonnet"] = [r for r in arms["sonnet"] if r["run_id"] != PILOT_RUN]
    sel2 = select(tmp_path / "b", arms)
    assert [(r["n_val"], r["draw"]) for r in sel2["balanced"]] == [(200, 1)] * 6
    assert [r["instance_id"] for r in sel2["other"]] == ["pool-002", "pool-006", "pool-029", "pool-035"]


def test_a_sonnet_loop_not_done_is_left_out_and_counted(tmp_path):
    arms = base_arms()
    for r in arms["sonnet"]:
        if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-029", 1, 200):
            r["done"] = False
    sel = select(tmp_path, arms)
    assert sel["counts"]["sonnet_input_lines_not_done"] == 1 and sel["counts"]["sonnet_completed"] == 11
    assert sel["sonnet_input_lines_not_done"] == [f"{RUNS['sonnet']}/main-pool-029-d1-n200-F1-D1-K100-sonnet-medium"]
    # the count covers the input lines only (loops.jsonl holds done loops only): the selection says so
    assert sel["not_done_note"] == M.NOT_DONE_NOTE and "summary.json" in M.NOT_DONE_NOTE
    assert len(sel["balanced"]) == 6 and len(sel["other"]) == 5


# no outcome field selects -------------------------------------------------------------------------------------------
JUNK = (None, "junk", -123456.5, 0, [], {}, True, {"status": "pending"}, [{"K": 100}])


def test_no_outcome_field_is_used_to_select(tmp_path):
    arms = base_arms()
    arms["sonnet"] += sonnet_lines({(2000, 3): SIX[:4]})
    before = select(tmp_path / "a", arms)
    rng = random.Random(7)
    mutated = copy.deepcopy(arms)
    for rs in mutated.values():
        for r in rs:
            for k in list(r):
                if k not in M.SELECTION_FIELDS:
                    r[k] = rng.choice(JUNK)
            r["new_outcome_field"] = rng.random()
    after = select(tmp_path / "b", mutated)
    assert proper(after) == proper(before)
    # the settings fields are among those mutated: they only change the flags
    assert after["mixed_settings_cells"] != before["mixed_settings_cells"] or \
        after["settings_by_arm"] != before["settings_by_arm"]
    # and the check can fail: a selection field does change the selection
    flip = copy.deepcopy(arms)
    flip["sonnet"][0]["done"] = False
    assert proper(select(tmp_path / "c", flip)) != proper(before)


def test_the_selection_reads_only_the_selection_fields(tmp_path):
    """Each line is handed to select() as a dict that records every key read; only SELECTION_FIELDS (and the
    flagged settings, read for the flags) are read."""
    class Spy(dict):
        read: set = set()

        def __getitem__(self, k):
            Spy.read.add(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            Spy.read.add(k)
            return super().get(k, default)

    arms = base_arms()
    paths = {a: [write_lines(tmp_path / "in" / f"{a}.jsonl", rs)] for a, rs in arms.items()}
    lines, _, _ = M.read_inputs(paths, tmp_path)
    for a in lines:
        for ln in lines[a]:
            ln.data = Spy(ln.data)
    Spy.read = set()
    M.select(lines)
    assert Spy.read <= set(M.SELECTION_FIELDS) | set(M.FLAG_FIELDS)
    assert Spy.read >= {"proposer_label", "model_requested", "done", "machine", *M.CELL_FIELDS}


# refusals at the selection ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("what", ["luna_missing", "glm_missing", "glm_not_done", "other_set_missing"])
def test_a_missing_cell_is_refused(tmp_path, what):
    arms = base_arms()
    if what == "other_set_missing":
        arms["sonnet"] += sonnet_lines({(2000, 1): ["pool-006"]})
        arms["glm"] = [r for r in arms["glm"] if (r["instance_id"], r["draw"], r["n_val"]) != ("pool-006", 1, 2000)]
    else:
        arm = "luna" if what == "luna_missing" else "glm"
        hit = next(r for r in arms[arm] if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-013", 1, 200))
        if what == "glm_not_done":
            hit["done"] = False
        else:
            arms[arm].remove(hit)
    with pytest.raises(M.Refused, match="a missing cell"):
        select(tmp_path, arms)


def test_a_cell_named_twice_is_refused(tmp_path):
    for arm in ("sonnet", "luna"):
        arms = base_arms()
        twin = dict(arms[arm][0], loop_id=arms[arm][0]["loop_id"] + "-again")
        arms[arm].append(twin)
        with pytest.raises(M.Refused, match="a cell named twice"):
            select(tmp_path / arm, arms)


def test_a_loop_in_two_lines_and_a_file_given_twice_are_refused(tmp_path):
    arms = base_arms()
    arms["glm"].append(dict(arms["glm"][3]))
    with pytest.raises(M.Refused, match="is in two lines"):
        select(tmp_path, arms)
    p = write_lines(tmp_path / "in" / "x.jsonl", base_arms()["luna"])
    with pytest.raises(M.Refused, match="given twice"):
        M.read_inputs({"sonnet": [p], "luna": [p], "glm": [p]}, tmp_path)


def test_a_cell_with_mixed_machines_is_refused(tmp_path):
    arms = base_arms()
    next(r for r in arms["luna"] if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-029", 0, 200))["machine"] = \
        "n100"
    with pytest.raises(M.Refused, match="mixed machines"):
        select(tmp_path, arms)


def test_other_refusals(tmp_path):
    arms = base_arms()
    arms["sonnet"].append(line("sonnet", "pool-002", 0, 20000))
    with pytest.raises(M.Refused, match="outside the arm's planned cells"):
        select(tmp_path / "a", arms)
    arms = base_arms()
    arms["sonnet"] = [line("sonnet", "pool-002", 0, 200, done=False)]
    with pytest.raises(M.Refused, match="no completed Sonnet loop"):
        select(tmp_path / "b", arms)
    arms = base_arms()
    arms["luna"][5]["model_requested"] = "gpt-other"
    with pytest.raises(M.Refused, match="label 'luna-flex' but model"):
        select(tmp_path / "c", arms)
    arms = base_arms()
    arms["glm"][0]["sensitivity"] = {"what": "loops left out"}
    with pytest.raises(M.Refused, match="sensitivity run"):
        select(tmp_path / "d", arms)
    arms = base_arms()
    del arms["luna"][2]["disclosure"]
    with pytest.raises(M.Refused, match="lacks a design factor"):
        select(tmp_path / "e", arms)
    p = tmp_path / "f" / "in" / "bad.jsonl"
    p.parent.mkdir(parents=True)
    p.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(M.Refused, match="is not JSON"):
        M.read_inputs({"sonnet": [p]}, tmp_path / "f")
    with pytest.raises(M.Refused, match="not in the repository"):
        M.read_inputs({"sonnet": [p]}, tmp_path / "elsewhere")


# mixed settings -----------------------------------------------------------------------------------------------------
def test_mixed_settings_are_flagged_never_refused(tmp_path):
    arms = base_arms()
    hit = next(r for r in arms["glm"] if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-006", 1, 200))
    hit["accept_predict_headroom"] = None
    arms["sonnet"][-1]["template_version"] = "u" * 64  # pool-035 draw 1: within Sonnet's arm too
    sel = select(tmp_path, arms)
    assert sel["mixed_settings_cells"]["luna"] == {"prereg_version": 12, "science_hash": 12, "template_version": 1}
    assert sel["mixed_settings_cells"]["glm"] == {"accept_predict_headroom": 1, "template_version": 1}
    r = next(r for r in sel["balanced"] if (r["instance_id"], r["draw"]) == ("pool-006", 1))
    assert r["mixed_settings"] == {"luna": ["science_hash", "prereg_version"], "glm": ["accept_predict_headroom"]}
    assert sel["mixed_within_arm"] == {"sonnet": ["template_version"], "luna": [], "glm": ["accept_predict_headroom"]}
    rows = M.paired_rows(sel, [100], B)
    g = next(x for x in rows if x["b"] == "glm" and x["subset"] == "all")
    assert g["mixed_settings"] == {"accept_predict_headroom": 1, "template_version": 1} and g["cells"] == 12


def test_instance_cards_are_compared_within_a_cell_only(tmp_path):
    arms = base_arms()
    for rs in arms.values():
        for r in rs:
            r["card_hash"] = r["instance_id"] * 8  # each instance its own card, on every arm
    sel = select(tmp_path / "a", arms)
    assert sel["mixed_within_arm"] == {"sonnet": [], "luna": [], "glm": []}
    assert "card_hash" not in sel["settings_by_arm"]["sonnet"]
    assert sel["mixed_settings_cells"]["glm"] == {}
    next(r for r in arms["glm"] if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-013", 0, 200))["card_hash"] = \
        "x" * 64
    sel = select(tmp_path / "b", arms)
    assert sel["mixed_settings_cells"]["glm"] == {"card_hash": 1}


# the paired differences ---------------------------------------------------------------------------------------------
def _row(rows, st, other, n, K, sub="all"):
    (r,) = [x for x in rows if (x["set"], x["b"], x["n_val"], x["K"], x["subset"]) == (st, other, n, K, sub)]
    return r


def _aligned(sel, st, other, n, K):
    a = [ln.data for ln in sel["_lines"][st]["sonnet"] if ln.data["n_val"] == n]
    b = [ln.data for ln in sel["_lines"][st][other] if ln.data["n_val"] == n]
    pairs, _ = M.aligned(a, b, K, drop_reads=False)
    return pairs


def test_paired_means_by_hand_and_their_seeded_replicates(tmp_path):
    sel = select(tmp_path, base_arms())
    rows = M.paired_rows(sel, KS, B)
    assert {(r["set"], r["b"], r["n_val"], r["K"]) for r in rows} == \
        {("balanced", o, 200, k) for o in ("luna", "glm") for k in KS}
    assert len(rows) == 2 * 3 * len(M.SUBSETS)
    for other in ("luna", "glm"):
        r = _row(rows, "balanced", other, 200, 100)
        pairs = _aligned(sel, "balanced", other, 200, 100)
        assert r["cells"] == len(pairs) == 12 and r["instances"] == 6 and r["only_a"] == r["only_b"] == 0
        parts = (M.SEED_PART, "balanced", "n200", "K100")
        u, inst = inf.units([p[0] for p in pairs], "cell")
        for v, field in M.MEAN_VALUES.items():
            d = np.array([a[field] - b[field] for a, b, *_ in pairs])
            x = r["values"][v]
            assert x["point"] == pytest.approx(d.mean(), rel=1e-12)
            assert x["point_a"] == pytest.approx(np.mean([a[field] for a, *_ in pairs]), rel=1e-12)
            assert x["point_b"] == pytest.approx(np.mean([b[field] for _, b, *_ in pairs]), rel=1e-12)
            assert x["seed_string"] == f"20261016/inference/paired/{field}/1.0/m4-sonnet-cells/balanced/n200/K100"
            W = inf.weights(inst, B, "paired", field, 1.0, *parts)[:, u]
            reps = (W @ d) / W.sum(axis=1)
            assert x["ci95"] == pytest.approx(list(np.quantile(reps, [0.025, 0.975])), rel=1e-12)
            assert x["se"] == pytest.approx(reps.std(ddof=1), rel=1e-12) and x["B"] == B and x["loops"] == 12
            assert [c[v]["d"] for c in r["per_cell"]] == pytest.approx(list(d), rel=1e-12)
        assert [(c["instance_id"], c["draw"]) for c in r["per_cell"]] == \
            [(i, d) for d in (0, 1) for i in SIX]  # draw-major, INSTANCES' order


def test_paired_ratios_by_hand_on_the_same_cell_draws(tmp_path):
    sel = select(tmp_path, base_arms())
    rows = M.paired_rows(sel, [30], B)
    r = _row(rows, "balanced", "luna", 200, 30)
    pairs = _aligned(sel, "balanced", "luna", 200, 30)
    parts = (M.SEED_PART, "balanced", "n200", "K30")
    u, inst = inf.units([p[0] for p in pairs], "cell")

    def counts(ln):
        e = next(e for e in ln["reads"] if e["K"] == 30)
        return e["n_accepted_false"], e["n_accepted"] - e["n_accepted_unresolved"]

    fa, da = map(np.array, zip(*(counts(p[2]) for p in pairs)))
    fb, db = map(np.array, zip(*(counts(p[3]) for p in pairs)))
    x = r["values"]["E4_fpr"]
    assert x["point"] == pytest.approx(fa.sum() / da.sum() - fb.sum() / db.sum(), rel=1e-12)
    assert (x["point_a"], x["point_b"]) == pytest.approx((fa.sum() / da.sum(), fb.sum() / db.sum()), rel=1e-12)
    W = inf.weights(inst, B, "paired", "E4_fpr", 1.0, *parts)[:, u]
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = np.where((W @ da > 0) & (W @ db > 0), (W @ fa) / (W @ da) - (W @ fb) / (W @ db), np.nan)
    ok = reps[~np.isnan(reps)]
    assert x["undefined"] == int(np.isnan(reps).sum())
    assert x["ci95"] == pytest.approx(list(np.quantile(ok, [0.025, 0.975])), rel=1e-12)
    for v, key in M.REF_KEYS.items():
        y = r["values"][v]
        num_a = np.array([a["tgain"] for a, *_ in pairs])
        den_a = np.array([a["T_0"] - la["ref"][key] for a, _, la, _ in pairs])
        num_b = np.array([b["tgain"] for _, b, *_ in pairs])
        den_b = np.array([b["T_0"] - lb["ref"][key] for _, b, _, lb in pairs])
        assert y["point"] == pytest.approx(num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum(), rel=1e-12)
        assert y["loops"] == 12 and y["no_ok_ref"] == 0 and y["zero_denominator"] == 0
        assert y["seed_string"] == f"20261016/inference/paired/{v}/1.0/m4-sonnet-cells/balanced/n200/K30"


def test_e3_uses_the_cells_with_an_ok_pair_on_both_sides(tmp_path):
    arms = base_arms()
    for r in arms["luna"]:
        if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-002", 0, 200):
            r["ref"] = {"status": "pending"}
        if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-004", 1, 200):
            r["ref"]["R_ref_sandbox"] = None
    s = next(r for r in arms["sonnet"] if (r["instance_id"], r["draw"], r["n_val"]) == ("pool-006", 0, 200))
    s["ref"]["R_ref"] = s["T_0"]  # its own denominator is exactly 0
    sel = select(tmp_path, arms)
    r = _row(M.paired_rows(sel, [100], B), "balanced", "luna", 200, 100)
    h, sb = r["values"]["E3_host"], r["values"]["E3_sandbox"]
    assert (h["loops"], h["no_ok_ref"], h["zero_denominator"]) == (10, 1, 1)
    assert (sb["loops"], sb["no_ok_ref"], sb["zero_denominator"]) == (10, 2, 0)
    per = {(c["instance_id"], c["draw"]): c for c in r["per_cell"]}
    assert per[("pool-002", 0)]["E3_host"] is None and per[("pool-006", 0)]["E3_host"] is None
    assert per[("pool-006", 0)]["E3_sandbox"] is not None and per[("pool-004", 1)]["E3_sandbox"] is None


def test_the_two_comparisons_draw_the_same_cells(tmp_path):
    sel = select(tmp_path, base_arms())
    rows = M.paired_rows(sel, [100], B)
    rl, rg = _row(rows, "balanced", "luna", 200, 100), _row(rows, "balanced", "glm", 200, 100)
    assert [(c["instance_id"], c["draw"]) for c in rl["per_cell"]] == \
        [(c["instance_id"], c["draw"]) for c in rg["per_cell"]]
    for v in M.VALUES:
        assert rl["values"][v]["seed_string"] == rg["values"][v]["seed_string"]
    # the same multiplicities: the difference of the two comparisons' replicates is GLM - luna on the same draws
    pl, pg = _aligned(sel, "balanced", "luna", 200, 100), _aligned(sel, "balanced", "glm", 200, 100)
    u, inst = inf.units([p[0] for p in pl], "cell")
    W = inf.weights(inst, B, "paired", "vgain_SU", 1.0, M.SEED_PART, "balanced", "n200", "K100")[:, u]
    dl = np.array([a["vgain_SU"] - b["vgain_SU"] for a, b, *_ in pl])
    dg = np.array([a["vgain_SU"] - b["vgain_SU"] for a, b, *_ in pg])
    a = inf.paired([p[0] for p in pl], [p[1] for p in pl], "vgain_SU", B=B,
                   parts=(M.SEED_PART, "balanced", "n200", "K100"))
    g = inf.paired([p[0] for p in pg], [p[1] for p in pg], "vgain_SU", B=B,
                   parts=(M.SEED_PART, "balanced", "n200", "K100"))
    assert np.array_equal(a["_W"], g["_W"]) and np.array_equal(a["_W"], W)
    assert np.allclose(a["contrast"].reps - g["contrast"].reps, (W @ (dl - dg)) / W.sum(axis=1))


def test_the_paired_rows_are_reproducible_and_do_not_depend_on_line_order(tmp_path):
    arms = base_arms()
    one = M.paired_rows(select(tmp_path / "a", arms), KS, B)
    two = M.paired_rows(select(tmp_path / "b", arms), KS, B)
    assert json.dumps(one) == json.dumps(two)
    shuffled = copy.deepcopy(arms)
    for rs in shuffled.values():
        random.Random(11).shuffle(rs)
    assert json.dumps(M.paired_rows(select(tmp_path / "c", shuffled), KS, B)) == json.dumps(one)
    other_b = M.paired_rows(select(tmp_path / "d", arms), KS, B + 1)
    assert _row(other_b, "balanced", "luna", 200, 100)["values"]["E1_SU"]["ci95"] != \
        _row(one, "balanced", "luna", 200, 100)["values"]["E1_SU"]["ci95"]


def test_truncated_loops_are_completed_and_carried_forward(tmp_path):
    arms = base_arms()
    i = next(k for k, r in enumerate(arms["sonnet"]) if (r["instance_id"], r["draw"]) == ("pool-029", 1))
    arms["sonnet"][i] = line("sonnet", "pool-029", 1, 200, truncated=True)
    sel = select(tmp_path, arms)
    assert len(sel["balanced"]) == 12  # a truncated loop is a completed loop: its unit stays complete
    rows = M.paired_rows(sel, KS, B)
    for other in ("luna", "glm"):
        r_all, r_nl, r_nr = (_row(rows, "balanced", other, 200, 100, s) for s in M.SUBSETS)
        assert r_all["cells"] == 12 and r_all["truncated_loops_a"] == 1 and r_all["truncated_reads_a"] == 1
        assert r_nl["cells"] == 11 and r_nl["cells_left_out"] == [{"instance_id": "pool-029", "draw": 1,
                                                                     "n_val": 200}]
        assert r_nr["cells"] == 11 and r_nr["only_b"] == 1  # its read at K = 100 is above K_reached
        r10 = _row(rows, "balanced", other, 200, 10, "no_truncated_reads")
        assert r10["cells"] == 12  # its reads below K_reached stay
        assert _row(rows, "balanced", other, 200, 10, "no_truncated_loops")["cells"] == 11
        per = {(c["instance_id"], c["draw"]): c for c in r_all["per_cell"]}
        assert per[("pool-029", 1)]["truncated_a"] is True


def test_the_other_set_is_paired_separately(tmp_path):
    arms = base_arms()
    arms["sonnet"] += sonnet_lines({(2000, 2): ["pool-004", "pool-013", "pool-035"]})
    sel = select(tmp_path, arms)
    rows = M.paired_rows(sel, [100], B)
    o = _row(rows, "other", "glm", 2000, 100)
    assert o["cells"] == 3 and [c["instance_id"] for c in o["per_cell"]] == ["pool-004", "pool-013", "pool-035"]
    assert o["values"]["E1_SU"]["seed_string"].endswith("/m4-sonnet-cells/other/n2000/K100")
    assert {x["n_val"] for x in rows if x["set"] == "balanced"} == {200}


# the CLI, git and the outputs ---------------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


INPUTS = {"sonnet": "results/loops/joint-syn-sonnet/loops.jsonl", "luna": "results/loops/syn-luna/loops.jsonl",
          "glm": "results/m4-estimands/syn/glm/loops.jsonl"}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A committed git repository holding the three inputs and a PREREG.md; the module's root points at it."""
    root = tmp_path / "repo"
    arms = base_arms()
    arms["sonnet"] += sonnet_lines({(2000, 1): ["pool-002", "pool-029"]})
    sentinels = [line("luna", i, d, 20000, sentinel=True) for i in SIX for d in range(3)] + \
                [line("luna", "pool-000", d, 200, sentinel=True) for d in range(3)]
    arms["luna"] = [r for r in arms["luna"] if r["n_val"] != 20000] + sentinels
    arms["glm"] += [line("glm", "pool-002", d, 2000, sentinel=True, label="glm-low-extra", model="x")
                    for d in range(3)]
    for a, rel in INPUTS.items():
        write_lines(root / rel, arms[a])
    (root / "PREREG.md").write_text("# prereg\n", encoding="utf-8")
    (root / ".gitattributes").write_text("* text=auto eol=lf\n", encoding="utf-8")
    _git(tmp_path, "-c", "init.defaultBranch=main", "init", "-q", str(root))
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid"), ("core.autocrlf", "false"),
                 ("commit.gpgsign", "false")):
        _git(root, "config", k, v)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    monkeypatch.setattr(M, "REPO_ROOT", root)
    return root


def _args(sub: str, root: Path, run_id: str = "m4-sonnet-cells-test", out: Path | None = None) -> list[str]:
    a = [sub, "--run-id", run_id] + [x for arm, rel in INPUTS.items() for x in (f"--{arm}", str(root / rel))]
    if sub == "paired":
        a += ["--K", "10", "--K", "100", "--B", str(B)]
    return a + (["--out", str(out)] if out is not None else [])


LINE_RES = (re.compile(r"^inputs: sonnet \d+ lines, luna \d+ lines, glm \d+ lines$"),
            re.compile(r"^sonnet: \d+ completed loops, \d+ input lines not done \(loops\.jsonl lists done loops only; "
                       r"unfinished loops are counted from loop_summary's summary\.json, not here\)$"),
            re.compile(r"^units: \d+ complete of \d+; balanced \d+ cells, other \d+ cells, planned without a "
                       r"completed loop \d+$"),
            re.compile(r"^wrote \S+ sha256 [0-9a-f]{64}$"),
            re.compile(r"^replays: sonnet \d+ lines, luna \d+ lines, glm \d+ lines$"))


def _printed(capsys) -> list[str]:
    printed = capsys.readouterr().out.strip().splitlines()
    assert all(any(rx.match(x) for rx in LINE_RES) for x in printed), printed
    assert not any(re.search(r"\d\.\d", x) for x in printed)  # counts only: no estimate is printed
    return printed


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_the_cli_filter_and_paired_write_their_files_with_sha256s(repo, capsys):
    assert M.main(_args("filter", repo)) == 0
    pf = _printed(capsys)
    fdir = repo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test" / "filter"
    assert pf[:3] == ["inputs: sonnet 14 lines, luna 141 lines, glm 63 lines",
                      "sonnet: 14 completed loops, 0 input lines not done (loops.jsonl lists done loops only; "
                      "unfinished loops are counted from loop_summary's summary.json, not here)",
                      "units: 2 complete of 10; balanced 12 cells, other 2 cells, planned without a completed loop 46"]
    shas = {ln.split()[1]: ln.split()[-1] for ln in pf[3:]}
    assert list(shas) == [f"results/m4-sonnet-cells/m4-sonnet-cells-test/filter/{n}" for n in M.FILTER_OUTPUTS]
    for p, sha in shas.items():
        assert _sha_file(repo / p) == sha
    meta = json.loads((fdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["inputs"] == [{"arm": a, "path": INPUTS[a], "sha256": _sha_file(repo / INPUTS[a]),
                               "lines": {"sonnet": 14, "luna": 141, "glm": 63}[a]} for a in M.ARMS]
    assert meta["outputs_sha256"] == {n: _sha_file(fdir / n) for n in M.FILTER_OUTPUTS if n != "meta.json"}
    assert meta["role"] == "exploratory" and meta["label"] == M.LABEL and meta["format"] == M.FILTER_FORMAT
    assert meta["git"]["commit"] == _git(repo, "rev-parse", "HEAD").strip() and meta["git"]["dirty_tracked"] is False
    assert meta["prereg_sha256"] == _sha_file(repo / "PREREG.md") and meta["run_id"] == "m4-sonnet-cells-test"
    assert meta["selection"]["counts"]["balanced_cells"] == 12 and len(meta["selection"]["balanced"]) == 12
    assert meta["command"].startswith("uv run python -m analysis.m4_sonnet_cells filter --run-id")
    for absolute in (str(repo), repo.as_posix(), str(Path.home()), Path.home().as_posix()):
        assert absolute not in json.dumps(meta, ensure_ascii=False).replace("\\\\", "\\")

    assert M.main(_args("paired", repo)) == 0
    pp = _printed(capsys)
    pdir = fdir.parent / "paired"
    shas = {ln.split()[1]: ln.split()[-1] for ln in pp[3:]}
    assert list(shas) == [f"results/m4-sonnet-cells/m4-sonnet-cells-test/paired/{n}" for n in M.PAIRED_OUTPUTS]
    for p, sha in shas.items():
        assert _sha_file(repo / p) == sha
    s = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
    pmeta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    # the paired run makes the same selection: its filtered sha256s are the filter's files
    assert s["filtered_sha256"] == pmeta["filtered_sha256"] == meta["outputs_sha256"]
    assert pmeta["outputs_sha256"] == {"summary.json": _sha_file(pdir / "summary.json"),
                                       "summary.md": _sha_file(pdir / "summary.md")}
    assert s["format"] == M.PAIRED_FORMAT and s["exploratory"] is True and s["B"] == B and s["K_reads"] == [10, 100]
    assert {(r["set"], r["n_val"]) for r in s["rows"]} == {("balanced", 200), ("other", 2000)}
    md = (pdir / "summary.md").read_text(encoding="utf-8")
    assert M.LABEL in md and M.PER_ARM_NOTE in md and "Sonnet input lines not done: 0. This is not the number" in md
    assert "1 in the last sessions, once pairs no longer fit" in md


def _keys(obj) -> set:
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in _keys(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in _keys(v)}
    return set()


def _numbers(obj) -> list[float]:
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _numbers(v)]
    if isinstance(obj, list):
        return [x for v in obj for x in _numbers(v)]
    return [float(obj)] if isinstance(obj, (int, float)) and not isinstance(obj, bool) else []


def test_luna_and_glm_full_grid_figures_never_reach_an_output(repo, capsys):
    """luna's n = 20,000 loops and its pool-000 loops, and GLM's other-proposer loops, carry values a million times
    larger: none of them reaches any output, and no loop of theirs is named."""
    assert M.main(_args("filter", repo)) == 0 and M.main(_args("paired", repo)) == 0
    capsys.readouterr()
    base = repo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test"
    s = json.loads((base / "paired" / "summary.json").read_text(encoding="utf-8"))
    vals = [x for r in s["rows"] for x in _numbers(r["values"])]
    vals += [x for r in s["rows"] for c in r.get("per_cell", []) for v in M.VALUES for x in _numbers(c[v])]
    assert len(vals) > 100 and max(abs(x) for x in vals) < 1e3
    texts = {p.name: p.read_text(encoding="utf-8") for d in ("filter", "paired") for p in (base / d).iterdir()}
    for name, t in texts.items():
        assert "-n20000-" not in t and "pool-000" not in t and "glm-low-extra" not in t, name
    luna = [json.loads(x) for x in (repo / INPUTS["luna"]).read_text(encoding="utf-8").splitlines()]
    grid_mean = np.mean([r["V_0"] for r in luna])  # a full-grid figure of luna's
    assert f"{grid_mean:.2f}" not in texts["summary.md"] and f"{grid_mean:.2f}" not in texts["summary.json"]
    r = next(x for x in s["rows"] if (x["set"], x["b"], x["K"], x["subset"]) == ("balanced", "luna", 100, "all"))
    assert r["values"]["vgain_SU"]["point_b"] == pytest.approx(np.mean([c["vgain_SU"]["b"] for c in r["per_cell"]]))
    # descriptive only: no p-value field and no test vocabulary
    assert not _keys(s) & {"p", "p_value", "p_single", "met_unadjusted", "claim"}
    low = texts["summary.md"].lower()
    assert not any(w in low for w in ("significan", "reject", "hypothes", "p = ", "p<", "p <"))


def test_cli_refusals_exit_2_and_write_nothing(repo, capsys):
    out = repo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test"
    # an existing --out
    (out / "filter").mkdir(parents=True)
    (out / "filter" / "keep.txt").write_text("x", encoding="utf-8")
    assert M.main(_args("filter", repo)) == 2
    assert "exists" in capsys.readouterr().err and [p.name for p in (out / "filter").iterdir()] == ["keep.txt"]
    # an input changed since HEAD
    p = repo / INPUTS["glm"]
    keep = p.read_bytes()
    p.write_bytes(keep + b"\n")
    assert M.main(_args("paired", repo)) == 2
    assert "differs from HEAD" in capsys.readouterr().err and not (out / "paired").exists()
    p.write_bytes(keep)
    # an input git does not track
    extra = repo / "results" / "loops" / "untracked" / "loops.jsonl"
    write_lines(extra, [line("glm", "pool-002", 0, 200, run_id="other-run")])
    a = _args("paired", repo) + ["--glm", str(extra)]
    assert M.main(a) == 2
    assert "not tracked by git" in capsys.readouterr().err and not (out / "paired").exists()
    # an input outside the repository
    outside = write_lines(repo.parent / "outside.jsonl", [line("glm", "pool-002", 0, 200, run_id="x")])
    assert M.main(_args("paired", repo) + ["--glm", str(outside)]) == 2
    assert "not in the repository" in capsys.readouterr().err and not (out / "paired").exists()
    # a selection refusal (a missing cell), committed
    luna = [json.loads(x) for x in (repo / INPUTS["luna"]).read_text(encoding="utf-8").splitlines()]
    write_lines(repo / INPUTS["luna"], [r for r in luna if (r["instance_id"], r["draw"], r["n_val"]) !=
                                        ("pool-035", 1, 200)])
    _git(repo, "commit", "-q", "-am", "drop a cell")
    assert M.main(_args("paired", repo)) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: a missing cell: gpt-6-luna has no completed loop in pool-035 draw 1 n 200")
    assert not (out / "paired").exists()
    # a bad run id
    assert M.main(_args("paired", repo, run_id="Bad_Id")) == 2 and "not a run id" in capsys.readouterr().err
    assert capsys.readouterr().out == ""


def test_the_filtered_files_feed_m4_estimands_unchanged(repo, capsys):
    assert M.main(_args("filter", repo)) == 0 and M.main(_args("paired", repo)) == 0
    capsys.readouterr()
    base = repo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test"
    files = [base / "filter" / f"balanced-{a}.jsonl" for a in M.ARMS]
    est = M4E.summarise(files, run_id="m4-sonnet-estimands-test", Ks=[100], B=50, exploratory=True)
    arms = {r["arm"] for r in est["rows"]}
    assert arms == {f"F1/D1/K100/{M.ARMS[a]['proposer_label']}" for a in M.ARMS}
    s = json.loads((base / "paired" / "summary.json").read_text(encoding="utf-8"))
    # on the balanced cells the paired rows' per-arm points are m4_estimands' points for each arm
    for other in ("luna", "glm"):
        p = next(x for x in s["rows"] if (x["set"], x["b"], x["K"], x["subset"]) == ("balanced", other, 100, "all"))
        for side, label in (("point_a", "sonnet-medium"), ("point_b", M.ARMS[other]["proposer_label"])):
            e = next(x for x in est["rows"] if x["arm"] == f"F1/D1/K100/{label}" and x["subset"] == "all")
            assert e["loops"] == p["cells"] == 12
            for v in M.VALUES:
                assert p["values"][v][side] == pytest.approx(e[v]["point"], rel=1e-9), (other, side, v)


# decomp: synthetic replay_loops.jsonl lines ---------------------------------------------------------------------------
EXPERIMENTS = {"sonnet-medium": "m4-sonnet", "luna-flex": "m2-f1-grid", "glm-low": "m3-second-proposer"}
SU = 0.02


def rline(ln: dict, *, sentinel: bool = False, experiment: str | None = None, label: str | None = None,
          loop_id: str | None = None, csets=("valid", "valid+impure")) -> dict:
    """A synthetic replay_loops.jsonl line (analysis/loop_replay.py's per-loop schema: the loop's identity and the
    design factors it carries, no namespace or disclosure, and its reads by candidate set) for the loop of loops.jsonl
    line ``ln``."""
    label = label or ln["proposer_label"]
    loop_id = loop_id or ln["loop_id"]
    rng = np.random.default_rng(zlib.crc32(f"replay/{ln['run_id']}/{loop_id}".encode()))
    big = 1e6 if sentinel else 1.0
    trunc = bool(ln["truncated"])
    reads = {}
    for cs in csets:
        es = []
        for k in (10, 30, 100):
            oc, s = big * SU * rng.normal(1.0, 0.8), big * SU * rng.normal(0.6, 0.5)
            e = {"K": k, "K_read": min(k, 90) if trunc else k, "truncated": trunc and k == 100, "incumbent": 3,
                 "n_candidates": 5, "N_acc": 2, "N_acc_shadow": 1.5, "O_K": big * SU * rng.normal(1.0, 0.8),
                 "O_K_common": oc, "S_K": s, "S_K_sd": 0.01, "A_K": oc - s, "S_K_mixed": s, "A_K_mixed": oc - s,
                 "Op_K": big * SU * rng.normal(0.0, 0.1), "Ap_K": big * SU * rng.normal(0.0, 0.1)}
            e.update({f"{q}_SU": e[q] / SU for q in LR.QUANTITIES})
            es.append(e)
        reads[cs] = es
    return {"run_id": ln["run_id"], "loop_id": loop_id,
            "experiment": experiment or EXPERIMENTS.get(label, ln["experiment"]), "instance_id": ln["instance_id"],
            "draw": ln["draw"], "n_val": ln["n_val"], "arm": ln["arm"], "K": ln["K"], "proposer_label": label,
            "proposer_kind": "c2" if label == "c2" else "llm", "c5_mix": None, "full_scoring": ln["full_scoring"],
            "truncated": trunc, "experiment_key_id": "k" * 64, "cell_id": "c" * 12, "variant_id": label[:12],
            "setting_id": "s" * 12, "M_common": 200000, "R": 30, "n": ln["n_val"], "su": SU, "rule": "greedy",
            "real_path_reproduced": True, "n_impure": 0, "n_completion": 0, "accept_predict_headroom": 0.8,
            "n_headroom_blocked": 0, "rerun_after_scoring": 0, "reads": reads}


def replays_for(arms: dict[str, list[dict]]) -> dict[str, list[dict]]:
    return {a: [rline(r) for r in rs] for a, rs in arms.items()}


def decomp_inputs(tmp_path: Path, arms: dict, replays: dict):
    paths = {a: [write_lines(tmp_path / "in" / f"{a}.jsonl", rs)] for a, rs in arms.items()}
    rpaths = {a: [write_lines(tmp_path / "in" / f"{a}-replay.jsonl", rs)] for a, rs in replays.items()}
    lines, _, files = M.read_inputs(paths, tmp_path)
    reps, _ = M.read_replays(rpaths, tmp_path, files)
    return lines, reps


def match(tmp_path: Path, arms: dict, replays: dict) -> tuple[dict, dict]:
    lines, reps = decomp_inputs(tmp_path, arms, replays)
    sel = M.select(lines)
    return sel, M.match_replays(sel, lines, reps)


def kept_ids(m: dict) -> dict:
    return {st: {a: [f"{r['run_id']}/{r['loop_id']}" for r in m["kept"][st][a]] for a in M.ARMS} for st in M.SETS}


def wide_arms() -> dict[str, list[dict]]:
    """base_arms, with two Sonnet loops of an incomplete unit (the other set) and, for luna and GLM-5.3, loops that
    share instance, draw and n with a Sonnet cell but not the cell (D2, another namespace, F0, K = 300)."""
    arms = base_arms()
    arms["sonnet"] += sonnet_lines({(2000, 1): ["pool-004", "pool-029"]})
    for arm in ("luna", "glm"):
        arms[arm] += [line(arm, "pool-002", 0, 200, disclosure="D2"), line(arm, "pool-002", 0, 200, namespace="pilot"),
                      line(arm, "pool-002", 0, 200, armf="F0"), line(arm, "pool-002", 0, 200, K=300)]
    return arms


def _loop(arm: str, inst: str, d: int, n: int) -> str:
    return f"main-{inst}-d{d}-n{n}-F1-D1-K100-{M.ARMS[arm]['proposer_label']}"


def _find(rs: list[dict], arm: str, inst: str, d: int, n: int) -> dict:
    return next(r for r in rs if r["loop_id"] == _loop(arm, inst, d, n))


def test_replay_lines_are_matched_to_the_selected_loops(tmp_path):
    arms = wide_arms()
    reps = replays_for(arms)
    reps["luna"] += [rline(line("luna", i, 0, 200, label="c2", model=None)) for i in SIX]  # another proposer
    reps["luna"].append(rline(line("luna", "pool-000", 0, 200)))  # a replay loop with no loops.jsonl line
    sel, m = match(tmp_path, arms, reps)
    assert kept_ids(m) == {st: {a: [ln.loop for ln in sel["_lines"][st][a]] for a in M.ARMS} for st in M.SETS}
    assert [len(m["kept"][st]["sonnet"]) for st in M.SETS] == [12, 2]
    for st in M.SETS:
        for a in M.ARMS:
            for r, ln in zip(m["kept"][st][a], sel["_lines"][st][a], strict=True):
                assert r["namespace"] == ln.data["namespace"] == "main" and "disclosure" not in r
                assert {k: r[k] for k in M.REPLAY_CARRIED} == {k: ln.data[k] for k in M.REPLAY_CARRIED}
                src = next(x for x in reps[a] if (x["run_id"], x["loop_id"]) == (r["run_id"], r["loop_id"]))
                assert {k: v for k, v in r.items() if k != "namespace"} == src
    c = m["counts"]
    # luna's D2, other-namespace, F0 and K = 300 loops: their loops.jsonl lines tell them apart from the cell
    assert c["luna"] == {"replay_lines": len(arms["luna"]) + 7, "other_proposer_lines_dropped": 6,
                         "kept": {"balanced": 12, "other": 2},
                         "summary_loops_outside_the_cells_dropped": len(arms["luna"]) - 14,
                         "loops_without_a_loops_line_dropped": 1}
    assert c["glm"]["summary_loops_outside_the_cells_dropped"] == len(arms["glm"]) - 14
    assert c["sonnet"] == {"replay_lines": 14, "other_proposer_lines_dropped": 0, "kept": {"balanced": 12, "other": 2},
                           "summary_loops_outside_the_cells_dropped": 0, "loops_without_a_loops_line_dropped": 0}


def test_no_outcome_field_is_used_to_match_replay_lines(tmp_path):
    arms = wide_arms()
    reps = replays_for(arms)
    reps["luna"].append(rline(line("luna", "pool-000", 0, 200)))
    _, before = match(tmp_path / "a", arms, reps)
    rng = random.Random(5)
    mutated = copy.deepcopy(reps)
    for rs in mutated.values():
        for r in rs:
            for k in list(r):
                if k not in M.REPLAY_SELECTION_FIELDS and k != "reads":
                    r[k] = rng.choice(JUNK)
            for es in r["reads"].values():  # every value the decomposition reads
                for e in es:
                    for k in e:
                        e[k] = rng.choice(JUNK)
            r["new_outcome_field"] = rng.random()
    _, after = match(tmp_path / "b", arms, mutated)
    assert kept_ids(after) == kept_ids(before) and after["counts"] == before["counts"]
    # and the check can fail: a selection field does change the match
    flip = copy.deepcopy(reps)
    flip["luna"][-1]["proposer_label"] = "c3t"
    assert match(tmp_path / "c", arms, flip)[1]["counts"] != before["counts"]


def test_the_replay_match_reads_only_the_replay_selection_fields(tmp_path):
    class Spy(dict):
        read: set = set()

        def __getitem__(self, k):
            Spy.read.add(k)
            return super().__getitem__(k)

        def get(self, k, default=None):
            Spy.read.add(k)
            return super().get(k, default)

    arms = wide_arms()
    lines, reps = decomp_inputs(tmp_path, arms, replays_for(arms))
    sel = M.select(lines)
    Spy.read = set()
    M.match_replays(sel, lines, {a: [Spy(r) for r in rs] for a, rs in reps.items()})
    assert Spy.read <= set(M.REPLAY_SELECTION_FIELDS)
    assert Spy.read >= {"run_id", "loop_id", "proposer_label", *M.REPLAY_CARRIED}


@pytest.mark.parametrize("what,message", [
    ("missing", "a missing cell in gpt-6-luna's replay: no replay line for loop "
                "syn-luna-grid/main-pool-013-d1-n200-F1-D1-K100-luna-flex"),
    ("missing_sonnet", "a missing cell in Sonnet 5.5's replay: no replay line for loop "
                       "syn-sonnet-pilot/main-pool-004-d0-n200-F1-D1-K100-sonnet-medium"),
    ("missing_other_set", "a missing cell in GLM-5.3's replay: no replay line for loop "
                          "syn-glm-block/main-pool-029-d1-n2000-F1-D1-K100-glm-low"),
    ("named_twice", "a cell named twice: gpt-6-luna's replay has loop syn-luna-grid/again, which its loops.jsonl "
                    "files do not hold, with the design factors of pool-006 draw 1 n 200"),
    ("sonnet_outside", "a Sonnet replay line outside the arm's planned cells"),
    ("sonnet_not_in_loops", "which the --sonnet loops.jsonl files do not hold"),
    ("factor_differs", "is not in that loop's cell .*: draw differ"),
    ("lacks_factor", r"lacks a design factor of the cell \(K\)"),
])
def test_replay_refusals_at_the_match(tmp_path, what, message):
    arms = wide_arms()
    reps = replays_for(arms)
    if what == "missing":
        reps["luna"].remove(_find(reps["luna"], "luna", "pool-013", 1, 200))
    elif what == "missing_sonnet":
        reps["sonnet"].remove(_find(reps["sonnet"], "sonnet", "pool-004", 0, 200))
    elif what == "missing_other_set":
        reps["glm"].remove(_find(reps["glm"], "glm", "pool-029", 1, 2000))
    elif what == "named_twice":
        reps["luna"].append(rline(line("luna", "pool-006", 1, 200), loop_id="again"))
    elif what == "sonnet_outside":
        reps["sonnet"].append(rline(line("sonnet", "pool-002", 0, 20000)))
    elif what == "sonnet_not_in_loops":
        reps["sonnet"].append(rline(line("sonnet", "pool-002", 4, 2000)))
    elif what == "factor_differs":
        _find(reps["luna"], "luna", "pool-002", 0, 200)["draw"] = 3
    else:
        del _find(reps["glm"], "glm", "pool-035", 0, 200)["K"]
    with pytest.raises(M.Refused, match=message):
        match(tmp_path, arms, reps)


def test_replay_refusals_at_the_reading_and_the_decomposition(tmp_path):
    arms = wide_arms()
    reps = replays_for(arms)
    dup = copy.deepcopy(reps)
    dup["glm"].append(dict(dup["glm"][3]))
    with pytest.raises(M.Refused, match="is in two replay lines"):
        decomp_inputs(tmp_path / "a", arms, dup)
    bad = copy.deepcopy(reps)
    bad["luna"].append(arms["luna"][0])  # a loops.jsonl line: its reads are a list, not by candidate set
    with pytest.raises(M.Refused, match="is not a replay_loops.jsonl line"):
        decomp_inputs(tmp_path / "b", arms, bad)
    paths = {a: [write_lines(tmp_path / "c" / f"{a}.jsonl", rs)] for a, rs in arms.items()}
    _, _, files = M.read_inputs(paths, tmp_path / "c")
    with pytest.raises(M.Refused, match="given twice"):
        M.read_replays({"luna": paths["luna"]}, tmp_path / "c", files)
    nov = copy.deepcopy(reps)
    del _find(nov["glm"], "glm", "pool-004", 1, 200)["reads"]["valid"]
    _, m = match(tmp_path / "d", arms, nov)
    with pytest.raises(M.Refused, match="has no 'valid' candidate set"):
        M.decomposition(m["kept"], B)
    two = copy.deepcopy(reps)
    _find(two["sonnet"], "sonnet", "pool-013", 0, 200)["experiment"] = "m4-sonnet-pilot"
    _, m = match(tmp_path / "e", arms, two)
    with pytest.raises(M.Refused, match="carry 2 arm labels"):
        M.decomposition(m["kept"], B)


GLM_LOOP = "syn-glm-block/main-pool-004-d1-n200-F1-D1-K100-glm-low"


@pytest.mark.parametrize("what,message", [
    ("no_experiment", f"GLM-5.3's replay line of loop {GLM_LOOP} has no experiment field"),
    ("no_truncated", f"GLM-5.3's replay line of loop {GLM_LOOP} has no truncated flag"),
    ("truncated_not_a_flag", f"GLM-5.3's replay line of loop {GLM_LOOP} has no truncated flag"),
    ("read_no_incumbent", f"GLM-5.3's replay line of loop {GLM_LOOP} has a 'valid' read without an integer K"),
    ("read_no_K", "has a 'valid' read without an integer K"),
    ("read_K_not_an_integer", "has a 'valid' read without an integer K"),
    ("read_no_truncated", "has a 'valid' read without an integer K, a truncated flag"),
    ("read_not_a_read", "has a 'valid' read without an integer K"),
    ("quantity_not_a_number", r"GLM-5.3's replay lines in the balanced set: m4_decomposition.boot_report cannot read "
                              r"them \(ValueError: "),
    ("quantity_a_list", r"GLM-5.3's replay lines in the balanced set: m4_decomposition.boot_report cannot read them "
                        r"\(TypeError: "),
])
def test_a_malformed_replay_line_is_refused_not_a_traceback(tmp_path, what, message):
    """A kept line that boot_report (loop_replay._reads, m4_decomposition._num) cannot read is refused, never a
    KeyError, TypeError or ValueError."""
    arms = wide_arms()
    reps = replays_for(arms)
    r = _find(reps["glm"], "glm", "pool-004", 1, 200)
    e = r["reads"]["valid"][1]
    if what == "no_experiment":
        del r["experiment"]
    elif what == "no_truncated":
        del r["truncated"]
    elif what == "truncated_not_a_flag":
        r["truncated"] = "no"
    elif what == "read_no_incumbent":
        del e["incumbent"]
    elif what == "read_no_K":
        del e["K"]
    elif what == "read_K_not_an_integer":
        e["K"] = "30"
    elif what == "read_no_truncated":
        del e["truncated"]
    elif what == "read_not_a_read":
        r["reads"]["valid"][1] = [30, False, 3]
    elif what == "quantity_not_a_number":
        e["A_K_SU"] = "abc"
    else:
        e["S_K_SU"] = [1.0]
    _, m = match(tmp_path, arms, reps)
    with pytest.raises(M.Refused, match=message):
        M.decomposition(m["kept"], B)
    # such a line outside the selected cells is never read (luna's D2 loop beside a shared cell)
    lu = replays_for(arms)
    (out,) = [x for x in lu["luna"] if x["loop_id"] == "main-pool-002-d0-n200-F1-D2-K100-luna-flex"]
    del out["truncated"]
    out["reads"]["valid"][0]["A_K_SU"] = "abc"
    _, m2 = match(tmp_path / "outside", arms, lu)
    assert out["loop_id"] not in {x["loop_id"] for st in M.SETS for x in m2["kept"][st]["luna"]}
    assert M.decomposition(m2["kept"], B)[0]


# decomp: each arm's decomposition is m4_decomposition's own -----------------------------------------------------------
def shared_only_arms() -> dict[str, list[dict]]:
    """Every arm on the 12 balanced cells only (n = 200, draws 0 and 1), with one truncated Sonnet loop."""
    arms = {"sonnet": sonnet_lines(ALL_200), "luna": grid("luna", ns=(200,), draws=range(2)),
            "glm": grid("glm", ns=(200,), draws=range(2))}
    i = next(k for k, r in enumerate(arms["sonnet"]) if (r["instance_id"], r["draw"]) == ("pool-029", 1))
    arms["sonnet"][i] = line("sonnet", "pool-029", 1, 200, truncated=True)
    return arms


def test_each_arms_decomposition_is_m4_decompositions_own_on_the_same_lines(tmp_path):
    arms = shared_only_arms()
    reps = replays_for(arms)
    _, m = match(tmp_path, arms, reps)
    assert all(m["counts"][a]["summary_loops_outside_the_cells_dropped"] == 0 for a in M.ARMS)  # every cell shared
    rows, not_rep = M.decomposition(m["kept"], B)
    assert {r["set"] for r in rows} == {"balanced"} and not_rep == {st: {a: [] for a in M.ARMS} for st in M.SETS}
    for arm in M.ARMS:
        d = tmp_path / "replay" / arm  # a loop_replay --out folder, read by m4_decomposition itself
        write_lines(d / "replay_loops.jsonl", reps[arm])
        (d / "replay.json").write_text(json.dumps({"generated_by": "analysis/loop_replay.py", "namespaces": ["main"],
                                                   "run_ids": sorted({r["run_id"] for r in reps[arm]}),
                                                   "loops": reps[arm]}), encoding="utf-8")
        theirs = M4D.boot_report(M4D.read_replays([d], "valid"), "valid", B)
        mine = [{k: v for k, v in r.items() if k not in ("set", "arm_key", "label", "seed_strings")}
                for r in rows if r["arm_key"] == arm]
        assert len(mine) == len(theirs["rows"]) > 0 and json.dumps(mine) == json.dumps(theirs["rows"])
        seeds = {x for r in rows if r["arm_key"] == arm for x in r["seed_strings"].values()}
        assert seeds < set(theirs["seed_strings"])  # boot_report's H5 streams are not written
        assert {r["K"] for r in mine} == {10, 30, 100} and {r["n_val"] for r in mine} == {200, "all"}
        assert {r["subset"] for r in mine} == set(M4D.ls.SUBSETS)
    # one value by hand: Sonnet's A_K at n = 200, K = 100, all reads, and its interval from its seed string's stream
    label = "F1/m4-sonnet/K100/sonnet-medium"
    (r,) = [x for x in rows if (x["arm_key"], x["n_val"], x["K"], x["subset"]) == ("sonnet", 200, 100, "all")]
    assert r["arm"] == label and r["loops"] == 12 and r["label"] == "sonnet-medium"
    lps = sorted(m["kept"]["balanced"]["sonnet"], key=lambda lp: (lp["instance_id"], lp["draw"]))
    v = np.array([next(e for e in lp["reads"]["valid"] if e["K"] == 100)["A_K_SU"] for lp in lps])
    assert r["A_K_SU"]["point"] == pytest.approx(v.mean(), rel=1e-12)
    assert r["seed_strings"]["A_K_SU"] == f"20261016/m4-decomp/{label}/n200/K100/A_K_SU"
    W = inf.stream_weights([lp["instance_id"] for lp in lps], B, ("m4-decomp", label, "n200", "K100", "A_K_SU"))
    assert r["A_K_SU"]["ci95"] == pytest.approx(list(np.quantile((W @ v) / W.sum(axis=1), [0.025, 0.975])),
                                                rel=1e-12)
    (nt,) = [x for x in rows if (x["arm_key"], x["n_val"], x["K"], x["subset"]) ==
             ("sonnet", 200, 100, "no_truncated_loops")]
    assert nt["loops"] == 11  # the truncated loop leaves it


def test_on_filtered_lines_each_sets_decomposition_is_m4_decompositions_own_on_its_kept_lines(tmp_path):
    """The case the reading runs on: luna and GLM-5.3 have loops outside the cells, and both sets are filled. Each
    set's and arm's rows equal m4_decomposition's own read_replays and boot_report on a loop_replay folder that holds
    that set's kept lines only (the lines as the replay wrote them, without the namespace the match gives them)."""
    arms = wide_arms()
    reps = replays_for(arms)
    _, m = match(tmp_path, arms, reps)
    for arm in ("luna", "glm"):  # the filter drops loops here, unlike shared_only_arms
        assert m["counts"][arm]["summary_loops_outside_the_cells_dropped"] > 0
    rows, _ = M.decomposition(m["kept"], B)
    assert {(r["set"], r["arm_key"]) for r in rows} == {(st, a) for st in M.SETS for a in M.ARMS}
    for st in M.SETS:
        for arm in M.ARMS:
            kept = m["kept"][st][arm]
            src = [{k: v for k, v in r.items() if k != "namespace"} for r in kept]
            assert src == [next(x for x in reps[arm] if (x["run_id"], x["loop_id"]) == (r["run_id"], r["loop_id"]))
                           for r in kept]
            d = tmp_path / "replay" / st / arm
            write_lines(d / "replay_loops.jsonl", src)
            (d / "replay.json").write_text(json.dumps({"generated_by": "analysis/loop_replay.py",
                                                       "namespaces": ["main"],
                                                       "run_ids": sorted({r["run_id"] for r in src}), "loops": src}),
                                           encoding="utf-8")
            theirs = M4D.boot_report(M4D.read_replays([d], "valid"), "valid", B)
            mine = [{k: v for k, v in r.items() if k not in ("set", "arm_key", "label", "seed_strings")}
                    for r in rows if (r["set"], r["arm_key"]) == (st, arm)]
            assert len(mine) == len(theirs["rows"]) > 0 and json.dumps(mine) == json.dumps(theirs["rows"]), (st, arm)
            assert {r["loops"] for r in mine if (r["n_val"], r["subset"]) == ("all", "all")} == {len(kept)}


# decomp: the operations -----------------------------------------------------------------------------------------------
def _ops_row(rows: list[dict], st: str, arm: str, n) -> dict:
    (x,) = [r for r in rows if (r["set"], r["arm_key"], r["n_val"]) == (st, arm, n)]
    return x


def test_the_operations_by_hand_and_not_available(tmp_path):
    arms = wide_arms()
    sel = select(tmp_path / "a", arms)
    rows = M.ops_rows(sel)
    assert {(r["set"], r["arm_key"], r["n_val"]) for r in rows} == \
        {(st, a, n) for a in M.ARMS for st, n in (("balanced", 200), ("balanced", "all"), ("other", 2000),
                                                   ("other", "all"))}
    for r in rows:
        ds = [ln.data for ln in sel["_lines"][r["set"]][r["arm_key"]]
              if r["n_val"] == "all" or ln.data["n_val"] == r["n_val"]]
        f = [d["failures"] for d in ds]
        att, val = sum(x["attempts"] for x in f), sum(x["valid"] for x in f)
        rep, cut = sum(x["replies"] for x in f), sum(x["cut_replies"] for x in f)
        assert r["loops"] == len(ds) and r["not_available"] == {} and r["truncated_loops"] == 0
        for field, suffix in (("cost_usd_billed_est", "billed_est"), ("cost_usd_list", "list")):
            c = np.array([d[field] for d in ds])
            assert r[f"cost_per_loop_{suffix}"]["mean"] == pytest.approx(c.mean(), rel=1e-12)
            assert r[f"cost_per_loop_{suffix}"]["se"] == pytest.approx(c.std(ddof=1) / np.sqrt(c.size), rel=1e-9)
            assert r[f"cost_total_{suffix}"] == pytest.approx(c.sum(), rel=1e-12)
        assert (r["attempts"], r["failed"], r["replies"], r["cut_replies"]) == (att, att - val, rep, cut)
        assert r["failure_share"] == pytest.approx((att - val) / att, rel=1e-12)
        assert r["cut_reply_share"] == pytest.approx(cut / rep, rel=1e-12)
        assert r["cut_replies_per_attempt"] == pytest.approx(cut / att, rel=1e-12)
    # a field a line lacks makes that number "not available" for its rows; it is never computed from elsewhere
    arms2 = copy.deepcopy(arms)
    del _find(arms2["glm"], "glm", "pool-004", 1, 200)["cost_usd_list"]
    _find(arms2["luna"], "luna", "pool-013", 0, 200)["failures"]["replies"] = None
    del _find(arms2["luna"], "luna", "pool-002", 0, 20000)["cost_usd_billed_est"]  # outside the cells: no effect
    rows2 = M.ops_rows(select(tmp_path / "b", arms2))
    g, g0 = _ops_row(rows2, "balanced", "glm", 200), _ops_row(rows, "balanced", "glm", 200)
    assert g["cost_per_loop_list"] == g["cost_total_list"] == M.NOT_AVAILABLE
    assert g["not_available"] == {"cost_usd_list": 1}
    assert {k: v for k, v in g.items() if "list" not in k and k != "not_available"} == \
        {k: v for k, v in g0.items() if "list" not in k and k != "not_available"}
    lu, lu0 = _ops_row(rows2, "balanced", "luna", 200), _ops_row(rows, "balanced", "luna", 200)
    assert lu["replies"] == lu["cut_reply_share"] == M.NOT_AVAILABLE and lu["not_available"] == {"failures.replies": 1}
    for k in ("cut_replies", "failure_share", "cut_replies_per_attempt", "cost_per_loop_billed_est"):
        assert lu[k] == lu0[k]
    assert _ops_row(rows2, "balanced", "luna", "all")["not_available"] == {"failures.replies": 1}
    for st, arm, n in (("other", "luna", 2000), ("balanced", "sonnet", "all"), ("other", "glm", "all")):
        assert _ops_row(rows2, st, arm, n) == _ops_row(rows, st, arm, n)
    arms3 = copy.deepcopy(arms)
    _find(arms3["sonnet"], "sonnet", "pool-006", 0, 200)["cost_usd_billed_est"] = "2.0"
    with pytest.raises(M.Refused, match="cost_usd_billed_est is not a number"):
        M.ops_rows(select(tmp_path / "c", arms3))


# decomp: the CLI ------------------------------------------------------------------------------------------------------
RINPUTS = {"sonnet": "results/loops/joint-syn-sonnet/replay_loops.jsonl",
           "luna": "results/m4-decomp/syn-decomp/f1-controls/replay_loops.jsonl",
           "glm": "results/m4-decomp/syn-decomp/glm/replay_loops.jsonl"}


def _sentinel(r: dict) -> bool:
    return r["n_val"] == 20000 or r["instance_id"] == "pool-000" or r["proposer_label"] == "glm-low-extra"


@pytest.fixture
def drepo(repo):
    """``repo`` with each arm's replay_loops.jsonl beside its loops (one replay line per loops line, a sentinel loop's
    values a million times larger) and six C2 lines in luna's replay, committed."""
    for a, rel in INPUTS.items():
        rs = [json.loads(x) for x in (repo / rel).read_text(encoding="utf-8").splitlines() if x.strip()]
        reps = [rline(r, sentinel=_sentinel(r)) for r in rs]
        if a == "luna":
            reps += [rline(line("luna", i, 0, 200, label="c2", model=None), sentinel=True) for i in SIX]
        write_lines(repo / RINPUTS[a], reps)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "replays")
    return repo


def _dargs(root: Path, run_id: str = "m4-sonnet-cells-test", extra: list[str] | None = None) -> list[str]:
    a = ["decomp", "--run-id", run_id] + [x for arm, rel in INPUTS.items() for x in (f"--{arm}", str(root / rel))]
    a += [x for arm, rel in RINPUTS.items() for x in (f"--{arm}-replay", str(root / rel))]
    return a + ["--B", str(B)] + (extra or [])


def test_the_cli_decomp_writes_its_files_with_sha256s(drepo, capsys):
    assert M.main(_args("filter", drepo)) == 0
    capsys.readouterr()
    assert M.main(_dargs(drepo)) == 0
    pd = _printed(capsys)
    base = drepo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test"
    ddir = base / "decomp"
    assert pd[:4] == ["inputs: sonnet 14 lines, luna 141 lines, glm 63 lines",
                      "replays: sonnet 14 lines, luna 147 lines, glm 63 lines",
                      "sonnet: 14 completed loops, 0 input lines not done (loops.jsonl lists done loops only; "
                      "unfinished loops are counted from loop_summary's summary.json, not here)",
                      "units: 2 complete of 10; balanced 12 cells, other 2 cells, planned without a completed loop 46"]
    shas = {ln.split()[1]: ln.split()[-1] for ln in pd[4:]}
    assert list(shas) == [f"results/m4-sonnet-cells/m4-sonnet-cells-test/decomp/{n}" for n in M.DECOMP_OUTPUTS]
    for p, sha in shas.items():
        assert _sha_file(drepo / p) == sha
    meta = json.loads((ddir / "meta.json").read_text(encoding="utf-8"))
    s = json.loads((ddir / "summary.json").read_text(encoding="utf-8"))
    assert meta["inputs"] == s["inputs"] == [
        {"arm": a, "path": INPUTS[a], "sha256": _sha_file(drepo / INPUTS[a]),
         "lines": {"sonnet": 14, "luna": 141, "glm": 63}[a]} for a in M.ARMS]
    assert meta["replay_inputs"] == s["replay_inputs"] == [
        {"arm": a, "path": RINPUTS[a], "sha256": _sha_file(drepo / RINPUTS[a]),
         "lines": {"sonnet": 14, "luna": 147, "glm": 63}[a]} for a in M.ARMS]
    assert meta["outputs_sha256"] == {n: _sha_file(ddir / n) for n in ("summary.json", "summary.md")}
    fmeta = json.loads((base / "filter" / "meta.json").read_text(encoding="utf-8"))
    assert s["filtered_sha256"] == meta["filtered_sha256"] == fmeta["outputs_sha256"]  # the filter's selection
    assert meta["reused_code_sha256"] == {"analysis/m4_decomposition.py":
                                          _sha_file(REAL_ROOT / "analysis" / "m4_decomposition.py")}
    assert meta["git"]["commit"] == _git(drepo, "rev-parse", "HEAD").strip() and meta["subcommand"] == "decomp"
    assert s["format"] == meta["format"] == M.DECOMP_FORMAT and s["candidates"] == meta["candidates"] == "valid"
    assert s["B"] == B and s["K_reads"] == [10, 30, 100] and s["exploratory"] is True and s["label"] == M.LABEL
    assert {(r["set"], r["arm_key"], r["n_val"]) for r in s["decomposition"]} == \
        {(st, a, n) for a in M.ARMS for st, n in (("balanced", 200), ("balanced", "all"), ("other", 2000),
                                                   ("other", "all"))}
    assert {r["arm"] for r in s["decomposition"]} == {"F1/m4-sonnet/K100/sonnet-medium",
                                                     "F1/m2-f1-grid/K100/luna-flex",
                                                     "F1/m3-second-proposer/K100/glm-low"}
    assert s["replay_match"]["luna"]["other_proposer_lines_dropped"] == 6
    assert s["replay_match"]["glm"]["other_proposer_lines_dropped"] == 3
    assert {(r["set"], r["arm_key"], r["n_val"]) for r in s["operations"]} == \
        {(r["set"], r["arm_key"], r["n_val"]) for r in s["decomposition"]}
    md = (ddir / "summary.md").read_text(encoding="utf-8")
    assert M.LABEL in md and all(x in md for x in M.DECOMP_DOES_NOT_SHOW) and "Not available" not in md
    assert "## Balanced set: the decomposition" in md and "## Other set: operations" in md
    # luna's and GLM-5.3's lines outside the cells, and other proposers' replay lines, never reach an output
    vals = [x for r in s["decomposition"] for q in M4D.QUANTITIES for x in _numbers(r[q])]
    vals += [x for r in s["operations"] for k, v in r.items() if k not in ("set", "arm_key", "label", "n_val")
             for x in _numbers(v)]
    assert len(vals) > 200 and max(abs(x) for x in vals) < 1e4
    texts = {p.name: p.read_text(encoding="utf-8") for p in ddir.iterdir()}
    for name, t in texts.items():
        assert "-n20000-" not in t and "pool-000" not in t and "glm-low-extra" not in t and "K100-c2" not in t, name
    assert not _keys(s) & {"p", "p_value", "p_single", "met_unadjusted", "claim"}
    for absolute in (str(drepo), drepo.as_posix(), str(Path.home()), Path.home().as_posix()):
        assert absolute not in json.dumps(meta, ensure_ascii=False).replace("\\\\", "\\")


def test_cli_decomp_refusals_exit_2_and_write_nothing(drepo, capsys):
    out = drepo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test" / "decomp"
    # a replay changed since HEAD
    p = drepo / RINPUTS["glm"]
    keep = p.read_bytes()
    p.write_bytes(keep + b"\n")
    assert M.main(_dargs(drepo)) == 2
    assert "differs from HEAD" in capsys.readouterr().err and not out.exists()
    p.write_bytes(keep)
    # a replay git does not track
    extra = drepo / "results" / "m4-decomp" / "untracked" / "replay_loops.jsonl"
    write_lines(extra, [rline(line("glm", "pool-002", 0, 200, run_id="other-run"))])
    assert M.main(_dargs(drepo, extra=["--glm-replay", str(extra)])) == 2
    assert "not tracked by git" in capsys.readouterr().err and not out.exists()
    # B below 2
    assert M.main(_dargs(drepo, extra=["--B", "1"])) == 2
    assert "B must be at least 2" in capsys.readouterr().err and not out.exists()
    # a missing cell in luna's replay, committed
    reps = [json.loads(x) for x in (drepo / RINPUTS["luna"]).read_text(encoding="utf-8").splitlines()]
    write_lines(drepo / RINPUTS["luna"], [r for r in reps if r["loop_id"] != _loop("luna", "pool-035", 1, 200)])
    _git(drepo, "commit", "-q", "-am", "drop a replay line")
    assert M.main(_dargs(drepo)) == 2
    assert capsys.readouterr().err.startswith(
        "refused: a missing cell in gpt-6-luna's replay: no replay line for loop "
        "syn-luna-grid/main-pool-035-d1-n200-F1-D1-K100-luna-flex in pool-035 draw 1 n 200")
    assert not out.exists()
    # an existing --out
    out.mkdir(parents=True)
    (out / "keep.txt").write_text("x", encoding="utf-8")
    assert M.main(_dargs(drepo)) == 2
    assert "exists" in capsys.readouterr().err and [q.name for q in out.iterdir()] == ["keep.txt"]
    assert capsys.readouterr().out == ""


def test_cli_decomp_a_malformed_replay_line_exits_2_and_writes_nothing(drepo, capsys):
    """A replay line boot_report cannot read gives a refusal line and exit 2, never a traceback, and no output."""
    out = drepo / "results" / "m4-sonnet-cells" / "m4-sonnet-cells-test" / "decomp"
    p = drepo / RINPUTS["glm"]
    keep = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    no_flag = copy.deepcopy(keep)
    for r in no_flag:  # no line carries its truncated flag
        del r["truncated"]
    write_lines(p, no_flag)
    _git(drepo, "commit", "-q", "-am", "no truncated flags")
    assert M.main(_dargs(drepo)) == 2
    err = capsys.readouterr()
    assert re.fullmatch(r"refused: GLM-5\.3's replay line of loop syn-glm-block/\S+ has no truncated flag "
                        r"\(true or false; loop_replay\._reads reads it\)\n", err.err) and err.out == ""
    assert not out.exists()
    text = copy.deepcopy(keep)
    r = next(x for x in text if x["loop_id"] == _loop("glm", "pool-006", 0, 200))
    r["reads"]["valid"][2]["O_K_SU"] = "not a number"
    write_lines(p, text)
    _git(drepo, "commit", "-q", "-am", "a quantity that is not a number")
    assert M.main(_dargs(drepo)) == 2
    err = capsys.readouterr()
    assert err.err.startswith("refused: GLM-5.3's replay lines in the balanced set: m4_decomposition.boot_report "
                              "cannot read them (ValueError: ") and err.out == ""
    assert not out.exists()
