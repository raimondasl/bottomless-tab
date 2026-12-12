"""analysis/m4_loop_phases.py (analysis C2, Parts 2 and 3), on synthetic loops.jsonl lines and on label and check files
built here from them by a second computation (no line or summary of a real run is read):

- increments that add up to the cumulative reads, σ0 that varies across loops, and a subset whose last phase has
  fewer loops, whose phase means then do not add up;
- count differences, an undefined replicate, an undefined phase point and an undefined task share;
- each subset, every refusal and the seed strings;
- the 10% boundary (a rate of exactly 0.100 is not flagged);
- relative paths on Windows, and the CLI: fixed stdout lines only, the three files.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as LS
from analysis import m4_loop_phases as m
from analysis import paper_numbers as pn
from home_check import names_home

NS = (200, 2_000, 20_000)
SUBSETS = ("all", "no_truncated_loops", "no_truncated_reads")
MEANS = ("vgain_SU", "E2_SU", "E1_SU")
TASKS = m.TASK_ORDER
K300_TASKS = ("pool-000", "pool-003", "pool-007", "pool-029")
TRUNC = {("pool-000", 0, 200), ("pool-003", 0, 2_000)}  # the subset's two truncated loops, as in the entry
CLIMB = {"two_step": ("pool-000", "pool-002", "pool-004", "pool-006", "pool-008", "pool-009", "pool-010"),
         "one_step": ("pool-003", "pool-007", "pool-013", "pool-029", "pool-035")}
# pilot improving counts of 100 labelled: five below 10%, pool-002 exactly at it, pool-004 lowest, pool-035 highest
PILOT = {"pool-000": 15, "pool-002": 10, "pool-003": 8, "pool-004": 5, "pool-006": 9, "pool-007": 20, "pool-008": 12,
         "pool-009": 7, "pool-010": 11, "pool-013": 6, "pool-029": 25, "pool-035": 28}
GRID_ARM, K300_ARM = "F1/D1/K100/luna-flex", "F1/D1/K300/luna-flex"


# synthetic lines ------------------------------------------------------------------------------------------------------
def _line(run: str, Kb: int, reads: tuple, task: str, draw: int, n: int, rng, *, truncated: bool = False,
          flat: bool = False) -> dict:
    """One loops.jsonl line as loop_summary.loop_line writes it (the fields this module reads), with its own σ0."""
    sigma0 = float(rng.uniform(0.5, 1.5))
    su = sigma0 / math.sqrt(n)
    V0, T0 = 1.0 + float(rng.random()), 1.0 + float(rng.random())
    vg = e2 = 0.0
    acc = fal = 0
    out = []
    for K in reads:
        if not flat:
            dv = float(rng.exponential(2 * su))
            vg += dv
            e2 += dv * float(rng.uniform(-0.5, 1.0))
            da = int(rng.integers(0, 5))
            acc += da
            fal += int(rng.integers(0, da + 1))
        e1 = vg - e2
        out.append({"K": K, "K_read": K, "truncated": truncated and K == 300, "incumbent": acc, "V_K": V0 - vg,
                    "T_K": T0 - e2, "vgain": vg, "vgain_SU": vg / su, "E1": e1, "E1_SU": e1 / su, "E2": e2,
                    "E2_SU": e2 / su, "n_accepted": acc, "n_accepted_false": fal, "n_accepted_unresolved": 0})
    lab = int(rng.integers(20, 40))
    return {"run_id": run, "experiment": run, "loop_id": f"{run}-{task}-n{n}-d{draw}", "namespace": "main",
            "instance_id": task, "draw": draw, "n_val": n, "arm": "F1", "disclosure": "D1", "K": Kb,
            "proposer_label": "luna-flex", "counting": "t", "done": True, "truncated": truncated, "sigma0_ll": sigma0,
            "V_0": V0, "T_0": T0, "reads": out,
            "quality": {"n_valid": lab + 2, "n_attempts": lab + 5, "n_labelled": lab,
                        "n_improving": int(rng.integers(0, lab // 3))}}


def _read(line: dict, K: int) -> dict:
    return next(e for e in line["reads"] if e["K"] == K)


def _keep(line: dict, sub: str, K: int) -> bool:
    """loop_summary.keep, written again."""
    return sub == "all" or (sub == "no_truncated_loops" and not line["truncated"]) or \
        (sub == "no_truncated_reads" and not _read(line, K)["truncated"])


def _quality_entries(grid: list[dict], variant: str = "v-luna") -> list[dict]:
    out = []
    for t in TASKS:
        rs = [x for x in grid if x["instance_id"] == t]
        imp = sum(x["quality"]["n_improving"] for x in rs)
        lab = sum(x["quality"]["n_labelled"] for x in rs)
        by_n = {str(n): sum(x["quality"]["n_improving"] for x in rs if x["n_val"] == n)
                / sum(x["quality"]["n_labelled"] for x in rs if x["n_val"] == n) for n in NS}
        out.append({"variant_id": variant, "proposer_label": "luna-flex", "arm": "F1", "instance_id": t,
                    "improving": imp, "labelled": lab, "p_improve": imp / lab, "by_n": by_n})
    return out


def derive(ds: dict) -> dict:
    """The label and check files and the printed texts, computed from the lines' reads (not from increments)."""
    grid, k300 = ds["grid_lines"], ds["k300_lines"]
    boot_rows, est = [], {"grid": [], "k300": []}
    for name, lines, arm, run, Ks in (("grid", grid, GRID_ARM, "m2-f1-grid", (10, 30, 100)),
                                      ("k300", k300, K300_ARM, "m2-k300", (10, 30, 100, 300))):
        for n in NS:
            for K in Ks:
                g = {}
                for sub in SUBSETS:
                    kept = [x for x in lines if x["n_val"] == n and _keep(x, sub, K)]
                    es = [_read(x, K) for x in kept]
                    res = sum(e["n_accepted"] - e["n_accepted_unresolved"] for e in es)
                    boot_rows.append({
                        "namespace": "main", "arm": arm, "n_val": n, "K": K, "subset": sub, "loops": len(kept),
                        "truncated_loops": sum(x["truncated"] for x in kept),
                        "truncated_reads": sum(e["truncated"] for e in es),
                        **{v: {"point": float(np.mean([e[v] for e in es]))} for v in MEANS},
                        "E4_fpr": {"point": sum(e["n_accepted_false"] for e in es) / res if res else None}})
                    g[sub] = {"E6": {"ratio": float(np.sum([e["E2"] for e in es]) /
                                                    np.sum([e["vgain"] for e in es]))}}
                est[name].append({"experiment": run, "proposer_label": "luna-flex", "arm": "F1", "n_val": n, "K": K,
                                  **g})
    q = _quality_entries(grid)
    k100 = {n: [_read(x, 100) for x in grid if x["n_val"] == n] for n in NS}
    counts = {n: (sum(e["n_accepted_false"] for e in es), sum(e["n_accepted"] - e["n_accepted_unresolved"]
                                                              for e in es)) for n, es in k100.items()}
    rates = [e["improving"] / e["labelled"] for e in q]
    ds.update(
        boot={"rows": boot_rows},
        grid_summary={"estimands": est["grid"], "quality": {"per_instance": q}},
        k300_summary={"estimands": est["k300"], "quality": {"per_instance": []}},
        fpr_summary={"rows": [{"n_val": n, "false": c[0], "accepted_resolved": c[1]} for n, c in counts.items()]},
        f1c_summary={"quality": {"per_instance": copy.deepcopy(q) + [{
            "variant_id": "v-c2", "proposer_label": "c2", "arm": "F1", "instance_id": "pool-000", "improving": 1,
            "labelled": 2, "p_improve": 0.5, "by_n": {}}]}},
        printed={"fpr_counts": counts,
                 "e6": {n: pn.format_value(sum(e["E2"] for e in es) / sum(e["vgain"] for e in es), "fixed:4")
                        for n, es in k100.items()},
                 "e1": {n: pn.format_value(float(np.mean([e["E1_SU"] for e in es])), "fixed:4")
                        for n, es in k100.items()},
                 "e2": {n: pn.format_value(float(np.mean([e["E2_SU"] for e in es])), "signed:2")
                        for n, es in k100.items()},
                 "c39": (pn.format_value(min(rates), "fixed:3"), pn.format_value(max(rates), "fixed:3"))})
    return ds


def make_dataset(seed: int = 7, *, flat: set = frozenset()) -> dict:
    """The grid (360 lines: 12 tasks × 10 draws × 3 n) and the K = 300 subset (24 lines, two truncated loops), with
    every label and check file; ``flat`` holds (task, n) cells whose grid loops gain nothing."""
    rng = np.random.default_rng(seed)
    grid = [_line("m2-f1-grid", 100, (10, 30, 100), t, d, n, rng, flat=(t, n) in flat)
            for n in NS for t in TASKS for d in range(10)]
    k300 = [_line("m2-k300", 300, (10, 30, 100, 300), t, d, n, rng, truncated=(t, d, n) in TRUNC)
            for n in NS for t in K300_TASKS for d in (0, 1)]
    ds = {"grid_lines": grid, "k300_lines": k300,
          "admission": {"run_id": "adm", "admitted": [{"id": t, "measured_climb": c} for c, ids in CLIMB.items()
                                                      for t in ids]},
          "pilot": {"quality": {"per_instance": [{"variant_id": "v-pilot", "proposer_label": "luna-flex", "arm": "F1",
                                                  "instance_id": t, "improving": PILOT[t], "labelled": 100}
                                                 for t in TASKS]}}}
    return derive(ds)


def analyse(ds: dict, B: int = 10) -> dict:
    return m.analyse(**ds, B=B)


@pytest.fixture(scope="module")
def base():
    return make_dataset()


@pytest.fixture(scope="module")
def summary(base):
    return analyse(copy.deepcopy(base), B=200)


def _row(s: dict, set_name: str, n: int, phase: str, sub: str = "all") -> dict:
    return next(r for r in s["phases"] if r["set"] == set_name and r["n_val"] == n and r["phase"] == phase
                and r["subset"] == sub)


def _meta() -> dict:
    ins = [{"role": r, "path": f"{r}.json", "sha256": "0" * 64, "committed_unchanged": True, "matches_entry": False}
           for r in ("loops", "k300_loops")]
    return {"run_id": "syn", "inputs": ins, "git": {"commit": "0" * 40}, "prereg": {"sha256": "0" * 64},
            "code_sha256": {}, "command": "uv run python -m analysis.m4_loop_phases"}


# Part 2 ---------------------------------------------------------------------------------------------------------------
def test_increments_add_up_and_each_loop_uses_its_own_su(base, summary):
    grid = base["grid_lines"]
    assert len({x["sigma0_ll"] for x in grid}) == len(grid)  # σ0 varies across loops
    phases = {10: ["K0-10"], 30: ["K0-10", "K10-30"], 100: ["K0-10", "K10-30", "K30-100"]}
    for n in NS:
        for K, ph in phases.items():
            for v in MEANS:
                cum = float(np.mean([_read(x, K)[v] for x in grid if x["n_val"] == n]))
                assert math.fsum(_row(summary, "grid", n, p)[v]["point"] for p in ph) == pytest.approx(cum, abs=1e-12)
    # phase 11-30's mean validation gain is the mean of each loop's change in nats over its own σ0 / √n
    lines = [x for x in grid if x["n_val"] == 200]
    own = [(_read(x, 30)["vgain"] - _read(x, 10)["vgain"]) / (x["sigma0_ll"] / math.sqrt(200)) for x in lines]
    point = _row(summary, "grid", 200, "K10-30")["vgain_SU"]["point"]
    assert point == pytest.approx(float(np.mean(own)), abs=1e-12)
    pooled = float(np.mean([_read(x, 30)["vgain"] - _read(x, 10)["vgain"] for x in lines])) / \
        (float(np.mean([x["sigma0_ll"] for x in lines])) / math.sqrt(200))
    assert abs(point - pooled) > 1e-6  # a pooled SU would show
    cum = [c for c in summary["checks"]["cumulative"] if c["set"] == "grid"]
    assert len(cum) == 9 and all(c["phases_share_loops"] for c in cum)
    assert {r["subset"] for r in summary["phases"] if r["set"] == "grid"} == {"all"}


def test_each_subset_and_a_last_phase_with_fewer_loops(base, summary):
    k300 = base["k300_lines"]
    want = {"all": {n: (8, 8, 8, 8) for n in NS},
            "no_truncated_loops": {200: (7, 7, 7, 7), 2_000: (7, 7, 7, 7), 20_000: (8, 8, 8, 8)},
            "no_truncated_reads": {200: (8, 8, 8, 7), 2_000: (8, 8, 8, 7), 20_000: (8, 8, 8, 8)}}
    for sub, by_n in want.items():
        for n, loops in by_n.items():
            got = tuple(_row(summary, "k300", n, p, sub)["loops"] for p in ("K0-10", "K10-30", "K30-100", "K100-300"))
            assert got == loops, (sub, n)
    for n in NS:
        for sub in SUBSETS:
            psum = math.fsum(_row(summary, "k300", n, p, sub)["E2_SU"]["point"]
                             for p in ("K0-10", "K10-30", "K30-100", "K100-300"))
            cum = float(np.mean([_read(x, 300)["E2_SU"] for x in k300 if x["n_val"] == n and _keep(x, sub, 300)]))
            c = next(c for c in summary["checks"]["cumulative"] if c["set"] == "k300" and c["n_val"] == n
                     and c["subset"] == sub and c["K"] == 300)
            if sub == "no_truncated_reads" and n != 20_000:
                assert c["phases_share_loops"] is False and abs(psum - cum) > 1e-9  # the means do not add up
            else:
                assert c["phases_share_loops"] is True and psum == pytest.approx(cum, abs=1e-12)
    assert summary["checks"]["k300_truncation"][3] == {"n_val": 200, "K": 300, "truncated_loops": 1,
                                                        "truncated_reads": 1}


def test_phase_shares_and_fprs_are_ratios_of_sums_of_differences(base, summary):
    lines = [x for x in base["grid_lines"] if x["n_val"] == 2_000]
    num = den = 0.0
    fal = res = 0
    for a, b in ((0, 10), (10, 30), (30, 100)):
        def d(x, k):
            return _read(x, b)[k] - (_read(x, a)[k] if a else 0)
        r = _row(summary, "grid", 2_000, f"K{a}-{b}")
        dE2, dvg = sum(d(x, "E2") for x in lines), sum(d(x, "vgain") for x in lines)
        df = sum(d(x, "n_accepted_false") for x in lines)
        dr = sum(d(x, "n_accepted") - d(x, "n_accepted_unresolved") for x in lines)
        assert r["E6"]["point"] == pytest.approx(dE2 / dvg, abs=1e-12)
        assert (r["E4_fpr"]["false"], r["E4_fpr"]["resolved"]) == (df, dr) and r["E4_fpr"]["point"] == df / dr
        num, den, fal, res = num + r["E6"]["num_E2_nats"], den + r["E6"]["den_vgain_nats"], fal + df, res + dr
    # over phases 1-100 together: E6 and the FPR at K = 100
    k100 = [_read(x, 100) for x in lines]
    assert num / den == pytest.approx(sum(e["E2"] for e in k100) / sum(e["vgain"] for e in k100), abs=1e-12)
    assert (fal, res) == (sum(e["n_accepted_false"] for e in k100), sum(e["n_accepted"] for e in k100))


def _draw(instances: list[str], B: int, parts: tuple) -> np.ndarray:
    """A second two-stage draw from the stream's definition: SeedSequence([20261016, crc32(part), ...]); instances
    with replacement in first-seen order, then each drawn instance's loops with replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(p.encode()) for p in parts)]))
    order = list(dict.fromkeys(instances))
    members = {i: [k for k, x in enumerate(instances) if x == i] for i in order}
    W = np.zeros((B, len(instances)))
    for b in range(B):
        for i in rng.integers(0, len(order), len(order)):
            mem = members[order[i]]
            np.add.at(W[b], [mem[j] for j in rng.integers(0, len(mem), len(mem))], 1)
    return W


def _incs(k: int, gain) -> dict:
    g = float(gain(k))
    return {"vgain_SU": g, "E2_SU": 0.5 * g - 0.1 * (k % 2), "E1_SU": 0.5 * g + 0.1 * (k % 2), "vgain": g / 10,
            "E2": (0.5 * g - 0.1 * (k % 2)) / 10, "accepted": k % 3, "false": k % 2, "resolved": k % 3}


def test_replicates_follow_the_seed_strings_and_share_one_draw():
    assert m.seed_string("grid", 200, 30, 100, "all") == "20261016/loop-phases/grid/n200/K30-100/all"
    assert m.seed_parts("k300", 2_000, 100, 300, "no_truncated_reads") == \
        ("loop-phases", "k300", "n2000", "K100-300", "no_truncated_reads")
    ids = [f"pool-00{k % 3}" for k in range(9)]
    incs = [_incs(k, lambda k: k % 4 + 1) for k in range(9)]
    parts = m.seed_parts("grid", 200, 30, 100, "all")
    bs = m.phase_boots(incs, ids, 50, parts)
    W = _draw(ids, 50, parts)
    assert np.array_equal(W, inf.stream_weights(ids, 50, parts))
    col = {k: np.array([d[k] for d in incs]) for k in incs[0]}
    for v in MEANS:
        assert np.allclose(bs[v].reps, (W @ col[v]) / W.sum(axis=1))
    assert np.allclose(bs["E6"].reps, (W @ col["E2"]) / (W @ col["vgain"]), equal_nan=True)
    d = W @ col["resolved"]
    assert np.allclose(bs["E4_fpr"].reps, np.where(d > 0, (W @ col["false"]) / np.where(d > 0, d, 1), np.nan),
                       equal_nan=True)


def test_every_phase_has_its_own_seed_string(summary):
    ss = summary["seed_strings"]
    assert len(ss) == len(set(ss)) == 3 * 3 + 3 * 3 * 4
    assert all(re.fullmatch(r"20261016/loop-phases/(grid|k300)/n(200|2000|20000)/K(0-10|10-30|30-100|100-300)/"
                            r"(all|no_truncated_loops|no_truncated_reads)", s) for s in ss)
    assert _row(summary, "grid", 200, "K30-100")["seed_string"] == "20261016/loop-phases/grid/n200/K30-100/all"
    r = _row(summary, "k300", 20_000, "K100-300", "no_truncated_loops")
    assert r["seed_string"] == "20261016/loop-phases/k300/n20000/K100-300/no_truncated_loops"
    assert r["ph"] == "p100_300" and r["proposals"] == "101-300"


def test_an_undefined_replicate_is_dropped_and_counted():
    """Only pool-000's loops gain: a replicate that draws none of them has a summed validation gain of 0."""
    ids = ["pool-000"] * 3 + ["pool-003"] * 3 + ["pool-007"] * 3
    incs = [_incs(k, lambda k: 2.0 if k < 3 else 0.0) for k in range(9)]
    for k in range(3, 9):
        incs[k].update(E2=0.0, false=0, resolved=0)
    bs = m.phase_boots(incs, ids, 200, m.seed_parts("k300", 200, 100, 300, "all"))
    for v in ("E6", "E4_fpr"):
        e = m.estimate(bs[v], len(incs))
        assert e["point"] is not None and 0 < e["undefined"] < 200
        assert e["ci95"] is not None and all(math.isfinite(x) for x in e["ci95"]) and e["se"] is not None
    assert m.estimate(bs["vgain_SU"], len(incs))["undefined"] == 0
    one = m.estimate(m.phase_boots(incs[:1], ids[:1], 20, ("x",))["E6"], 1)  # one loop: a point, no interval or SE
    assert one["point"] is not None and one["ci95"] is None and one["se"] is None


def test_an_undefined_phase_point(base):
    """No loop at n = 20,000 of the subset gains after read 100: phase 101-300's share and FPR have no point."""
    ds = copy.deepcopy(base)
    for x in ds["k300_lines"]:
        if x["n_val"] == 20_000:
            x["reads"][3] = {**copy.deepcopy(x["reads"][2]), "K": 300, "K_read": 300}
    s = analyse(derive(ds), B=50)
    r = _row(s, "k300", 20_000, "K100-300")
    for v in ("E6", "E4_fpr"):
        assert r[v]["point"] is None and r[v]["ci95"] is None and r[v]["se"] is None and r[v]["undefined"] == 50
    assert r["vgain_SU"]["point"] == 0.0 and r["vgain_SU"]["ci95"] == [0.0, 0.0]
    md = m.render(LS.clean(s), _meta())
    assert re.search(r"\| 20,000 \| 101-300 \| 8 \| \+0\.0000 \| \[0\.0000, 0\.0000\] .* \| — \| — \| — \| — \|", md)


def test_an_undefined_task_share(base):
    """pool-010's loops at n = 200 gain nothing: its share and FPR are undefined, and the extremes leave it out."""
    s = analyse(make_dataset(flat={("pool-010", 200)}), B=20)
    t = next(r for r in s["tasks"] if r["n_val"] == 200 and r["instance_id"] == "pool-010")
    assert t["e6"] is None and t["e4_fpr"] is None and t["p_improve"] is not None and t["vgain_mean_SU"] == 0.0
    x = next(e for e in s["task_extremes"] if e["n_val"] == 200)
    assert x["undefined"] == 1 and x["undefined_ids"] == ["pool-010"] and x["e4_undefined_ids"] == ["pool-010"]
    assert "pool-010" not in x["e6_min"]["ids"] + x["e6_max"]["ids"] and x["vg_min"]["ids"] == ["pool-010"]
    defined = [r["e6"] for r in s["tasks"] if r["n_val"] == 200 and r["e6"] is not None]
    assert (x["e6_min"]["value"], x["e6_max"]["value"]) == (min(defined), max(defined))
    assert all(e["undefined"] == 0 for e in s["task_extremes"] if e["n_val"] != 200)
    md = m.render(LS.clean(s), _meta())
    assert "| pool-010 | two-step |  | 10 | — | +0.0000 |" in md and "Shares undefined: pool-010." in md
    assert "Smallest mean validation gain: +0.0000 (pool-010) SU." in md


def test_extremes_list_ties_and_give_the_lower_id():
    rows = [{"n_val": 200, "instance_id": i, "e6": e6, "vgain_mean_SU": vg, "e4_fpr": 0.5}
            for i, e6, vg in (("pool-009", 0.5, 1.0), ("pool-003", 0.5, 2.0), ("pool-007", 0.9, 1.0),
                              ("pool-013", 0.9, 3.0), ("pool-029", None, 0.0))]
    (x, *_) = m.extremes(rows)
    assert x["e6_min"] == {"value": 0.5, "ids": ["pool-003", "pool-009"], "id": "pool-003"}
    assert x["e6_max"] == {"value": 0.9, "ids": ["pool-007", "pool-013"], "id": "pool-007"}
    assert x["vg_min"] == {"value": 0.0, "ids": ["pool-029"], "id": "pool-029"} and x["undefined"] == 1


# Part 3 and the labels ------------------------------------------------------------------------------------------------
def test_task_rows_equal_a_second_computation(base, summary):
    grid = base["grid_lines"]
    rows = [r for r in summary["tasks"] if r["n_val"] == 200]
    assert [r["instance_id"] for r in rows] == list(TASKS) and len(summary["tasks"]) == 36
    for r in rows:
        ls_ = [x for x in grid if x["n_val"] == 200 and x["instance_id"] == r["instance_id"]]
        es = [_read(x, 100) for x in ls_]
        assert r["loops"] == 10
        assert r["e6"] == pytest.approx(sum(e["E2"] for e in es) / sum(e["vgain"] for e in es), abs=1e-12)
        assert r["e1_mean_SU"] == pytest.approx(float(np.mean([e["E1_SU"] for e in es])), abs=1e-12)
        assert r["p_improve"] == sum(x["quality"]["n_improving"] for x in ls_) / \
            sum(x["quality"]["n_labelled"] for x in ls_)
        assert r["e4_fpr"] == sum(e["n_accepted_false"] for e in es) / sum(e["n_accepted"] for e in es)
        assert r["climb_type"] == ("two_step" if r["instance_id"] in CLIMB["two_step"] else "one_step")
        assert r["pilot_flagged"] == (r["instance_id"] in m.LABELS["flagged"])


def test_the_10_percent_boundary(summary):
    assert m.is_flagged(10, 100) is False and m.is_flagged(9, 100) is True
    assert m.is_flagged(1, 10) is False and m.is_flagged(0, 1) is True
    assert summary["checks"]["labels"]["flagged"] == list(m.LABELS["flagged"])  # pool-002 (10 of 100) is not flagged
    assert summary["checks"]["labels"]["pilot_counts"]["pool-002"] == [10, 100]
    assert not next(r for r in summary["tasks"] if r["instance_id"] == "pool-002")["pilot_flagged"]


# refusals -------------------------------------------------------------------------------------------------------------
def _g(ds, i=5):
    return ds["grid_lines"][i]


def _set_read(line, K, **kw):
    _read(line, K).update(kw)


def _vgain_falls(ds):
    x = _g(ds)
    su = x["sigma0_ll"] / math.sqrt(x["n_val"])
    r10, r30 = _read(x, 10), _read(x, 30)
    vg = r10["vgain"] - 0.01
    r30.update(vgain=vg, vgain_SU=vg / su, E1=vg - r30["E2"], E1_SU=(vg - r30["E2"]) / su)


def _boot(ds, arm, n, K, sub="all"):
    return next(r for r in ds["boot"]["rows"] if r["arm"] == arm and r["n_val"] == n and r["K"] == K
                and r["subset"] == sub)


def _est(summary, n, K):
    return next(e for e in summary["estimands"] if e["n_val"] == n and e["K"] == K)


def _pilot(ds, t):
    return next(e for e in ds["pilot"]["quality"]["per_instance"] if e["instance_id"] == t)


def _block(summary, t):
    return next(e for e in summary["quality"]["per_instance"] if e["instance_id"] == t)


REFUSALS = [
    (lambda ds: ds["grid_lines"].pop(), "holds 359 lines"),
    (lambda ds: ds["k300_lines"].pop(), "holds 23 lines"),
    (lambda ds: _g(ds).update(arm="F0"), "differ from"),
    (lambda ds: _g(ds).update(counting="a"), "differ from"),
    (lambda ds: _g(ds).update(namespace="holdout"), "differ from"),
    (lambda ds: _g(ds).update(K=300), "differ from"),
    (lambda ds: _g(ds).update(proposer_label="glm-low"), "differ from"),
    (lambda ds: _g(ds).update(run_id="other"), "differ from"),
    (lambda ds: _g(ds).update(done=False), "not done"),
    (lambda ds: _g(ds).update(truncated=True), "truncated loop"),
    (lambda ds: _set_read(_g(ds), 100, truncated=True), "truncated read"),
    (lambda ds: _g(ds)["reads"].pop(1), "reads at exactly"),
    (lambda ds: _g(ds).update(n_val=500), "outside"),
    (lambda ds: _g(ds, 1).update(loop_id=_g(ds, 0)["loop_id"]), "more than one line"),
    (lambda ds: _g(ds, 1).update(draw=0), "one \\(task, draw, n\\) cell"),
    (lambda ds: _g(ds, 0).update(instance_id="pool-002", draw=99), "per task and n"),
    (lambda ds: ds["k300_lines"][0].update(loop_id=_g(ds, 0)["loop_id"]), "both files"),
    (lambda ds: _set_read(_g(ds), 30, E1_SU=_read(_g(ds), 30)["E1_SU"] + 1e-6), "E1_SU is not"),
    (lambda ds: _g(ds).update(sigma0_ll=_g(ds)["sigma0_ll"] * 1.01), "vgain_SU is not vgain"),
    (lambda ds: _g(ds).update(sigma0_ll=0.0), "σ0_ll"),
    (lambda ds: _set_read(_g(ds), 30, incumbent=None), "no incumbent"),
    (lambda ds: _set_read(_g(ds), 30, vgain=float("nan")), "no finite vgain"),
    (lambda ds: _set_read(_g(ds), 30, n_accepted_unresolved=_read(_g(ds), 30)["n_accepted"] + 1), "nest"),
    (lambda ds: _set_read(_g(ds), 10, n_accepted=_read(_g(ds), 30)["n_accepted"] + 1, n_accepted_false=0),
     "a count falls"),
    (_vgain_falls, "validation gain falls"),
    (lambda ds: _set_read(ds["k300_lines"][-1], 300, truncated=True), "truncated loops or reads"),
    (lambda ds: ds["boot"]["rows"].remove(_boot(ds, GRID_ARM, 200, 10)), "no single row"),
    (lambda ds: _boot(ds, GRID_ARM, 2_000, 30)["vgain_SU"].update(
        point=_boot(ds, GRID_ARM, 2_000, 30)["vgain_SU"]["point"] + 1e-6), "boot file's point"),
    (lambda ds: _boot(ds, K300_ARM, 200, 300, "no_truncated_reads")["E1_SU"].update(point=0.0), "boot file's point"),
    (lambda ds: _boot(ds, K300_ARM, 200, 300, "no_truncated_reads").update(loops=8), "counts other loops"),
    (lambda ds: _boot(ds, GRID_ARM, 200, 100)["E4_fpr"].update(point=0.5), "FPR"),
    (lambda ds: _est(ds["grid_summary"], 200, 30)["all"]["E6"].update(
        ratio=_est(ds["grid_summary"], 200, 30)["all"]["E6"]["ratio"] + 1e-9), "grid summary's E6"),
    (lambda ds: _est(ds["k300_summary"], 2_000, 300)["no_truncated_reads"]["E6"].update(ratio=None),
     "k300 summary's E6"),
    (lambda ds: ds["fpr_summary"]["rows"][0].update(false=ds["fpr_summary"]["rows"][0]["false"] + 1), "R23's"),
    (lambda ds: ds["printed"]["fpr_counts"].update({2_000: (0, 1)}), "C17's"),
    (lambda ds: ds["printed"]["e6"].update({200: "0.0000"}), "e6 at n = 200, K = 100 does not print"),
    (lambda ds: ds["printed"]["e1"].update({20_000: "9.9999"}), "e1 at n = 20000"),
    (lambda ds: ds["printed"]["e2"].update({2_000: "+99.99"}), "e2 at n = 2000"),
    (lambda ds: _block(ds["grid_summary"], "pool-007")["by_n"].update({"200": 0.0}), "by_n"),
    (lambda ds: _block(ds["grid_summary"], "pool-007").update(labelled=1), "grid summary's"),
    (lambda ds: ds["f1c_summary"]["quality"]["per_instance"][3].update(improving=0), "f1-controls summary's"),
    (lambda ds: ds["f1c_summary"]["quality"]["per_instance"][3].update(p_improve=0.0), "p_improve"),
    (lambda ds: ds["printed"].update(c39=("0.000", "1.000")), "C39's"),
    (lambda ds: ds["admission"]["admitted"][5].update(measured_climb="one_step"), "climb types"),
    (lambda ds: ds["admission"]["admitted"][0].pop("measured_climb"), "strata refused"),
    (lambda ds: ds["admission"].update(admitted=[]), "strata refused"),
    (lambda ds: _pilot(ds, "pool-002").update(improving=9), "pilot-flagged"),
    (lambda ds: _pilot(ds, "pool-004").update(improving=6), "lowest pilot rate"),
    (lambda ds: _pilot(ds, "pool-035").update(improving=25), "highest pilot rate"),
    (lambda ds: _pilot(ds, "pool-035").update(variant_id="v-other"), "one luna-flex F1 variant"),
    (lambda ds: _pilot(ds, "pool-035").update(labelled=0, improving=0), "labelled > 0"),
    (lambda ds: _g(ds).pop("quality"), "quality counts"),
    (lambda ds: _g(ds).pop("sigma0_ll"), "has no \\['sigma0_ll'\\]"),
    (lambda ds: _g(ds).update(draw="0"), "not an integer"),
    (lambda ds: _g(ds).update(truncated=None), "no truncated flag"),
    (lambda ds: _set_read(ds["k300_lines"][0], 10, truncated=None), "has no truncated flag"),
    (lambda ds: ds["admission"]["admitted"][-1].update(id="pool-099"), "admitted tasks are not the grid's"),
    (lambda ds: ds.update(admission=[]), "admission record is not a JSON object"),
    (lambda ds: _pilot(ds, "pool-035").update(instance_id="pool-099"), "pilot summary's luna-flex F1 tasks"),
    (lambda ds: ds["pilot"].update(quality={}), "no quality.per_instance list"),
    (lambda ds: ds["grid_summary"]["estimands"].pop(0), "no single estimand group"),
    (lambda ds: ds["grid_summary"]["quality"]["per_instance"].pop(), "has no luna-flex F1 entry for pool-035"),
    (lambda ds: _boot(ds, GRID_ARM, 200, 10)["E2_SU"].update(point=None), "is not a number"),
    (lambda ds: ds["fpr_summary"].pop("rows"), "no readable rows"),
]


@pytest.mark.parametrize("damage, why", REFUSALS)
def test_refusals(base, damage, why):
    ds = copy.deepcopy(base)
    damage(ds)
    with pytest.raises(m.Refused, match=why):
        analyse(ds)


def test_the_undamaged_dataset_passes(base):
    assert analyse(copy.deepcopy(base))["checks"]["status"] == "passed"


@pytest.mark.parametrize("order", [m.TASK_ORDER[:-1], (*m.TASK_ORDER[:-1], m.TASK_ORDER[0])])
def test_table_s21_order_must_list_the_grids_tasks(base, monkeypatch, order):
    monkeypatch.setattr(m, "TASK_ORDER", order)
    with pytest.raises(m.Refused, match="Table S2.1's order"):
        analyse(copy.deepcopy(base))


@pytest.mark.parametrize("raw, why", [(b"\xff\xfe", "not UTF-8"), (b"{\n", "not JSON"), (b"[1]\n", "not a JSON object"),
                                      (b"\n \n", "holds no line")])
def test_unreadable_loops_files_refuse(raw, why):
    with pytest.raises(m.Refused, match=why):
        m.parse_lines(raw, "loops")


def test_unreadable_json_files_refuse():
    with pytest.raises(m.Refused, match="not UTF-8 JSON"):
        m._json(b"{", "boot_summary")
    with pytest.raises(m.Refused, match="not a JSON object"):
        m._json(b"[]", "boot_summary")


# the CLI --------------------------------------------------------------------------------------------------------------
FILES = {"loops": "grid_lines", "k300-loops": "k300_lines", "admission": "admission", "pilot-summary": "pilot",
         "boot-summary": "boot", "grid-summary": "grid_summary", "k300-summary": "k300_summary",
         "fpr-summary": "fpr_summary", "f1-controls-summary": "f1c_summary"}


def _write(ds: dict, d: Path) -> list[str]:
    d.mkdir(parents=True, exist_ok=True)
    args = []
    for flag, key in FILES.items():
        p = d / (f"{key}.jsonl" if key.endswith("_lines") else f"{key}.json")
        text = "".join(json.dumps(x) + "\n" for x in ds[key]) if key.endswith("_lines") else json.dumps(ds[key])
        p.write_bytes(text.encode("utf-8"))
        args += [f"--{flag}", str(p)]
    return args


def test_cli_writes_three_files_and_prints_fixed_lines(base, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(m, "PRINTED", base["printed"])
    monkeypatch.setattr(m, "_committed_unchanged", lambda p: True)
    monkeypatch.setattr(m, "git_record", lambda: {"commit": "0" * 40, "dirty_tracked": False,
                                                   "untracked_code": False})
    args = _write(base, tmp_path / "in")
    out = tmp_path / "out"
    assert m.main(["--run-id", "syn-phases", *args, "--out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == "read 360 lines from (outside the repository)/grid_lines.jsonl"
    assert printed[1] == "read 24 lines from (outside the repository)/k300_lines.jsonl"
    assert len(printed) == 5 and all(re.fullmatch(r"wrote .+ sha256 [0-9a-f]{64}", x) for x in printed[2:])
    for name in m.OUTPUTS:
        raw = (out / name).read_bytes()
        text = raw.decode("utf-8")
        assert b"\r\n" not in raw and "Users" not in text and not names_home(text)
        assert not re.search(r"[A-Za-z]:[\\/]", text)  # no drive path, escaped in JSON or not
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert s["format"] == "bottomless-m4-loop-phases-v1" and s["exploratory"] is True and s["B"] == 2_000
    assert s["statistic"]["part2"][0].startswith("*Phases.*") and len(s["phases"]) == 45 and len(s["tasks"]) == 36
    assert meta["exploratory"] is True and set(meta["code_sha256"]) == set(m.CODE)
    assert [x["role"] for x in meta["inputs"]] == list(m.ENTRY_SHA256) and meta["inputs"][0]["lines"] == 360
    assert all(x["path"].startswith("(outside the repository)/") for x in meta["inputs"])
    assert meta["outputs_sha256"]["summary.json"] == printed[2].split()[-1]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "subset `no_truncated_reads`, n = 200: the phases up to K = 300 have 8, 8, 8, 7 loops" in md
    # a second run into the same folder refuses
    assert m.main(["--run-id", "syn-phases", *args, "--out", str(out)]) == 2
    assert capsys.readouterr().err.startswith("refused: the out folder already holds an output")


def test_inputs_must_be_tracked_and_unchanged(base, tmp_path, capsys):
    args = _write(base, tmp_path / "in")
    assert m.main(["--run-id", "syn-phases", *args, "--out", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err == "refused: the loops file is not tracked and unchanged against HEAD\n"
    with pytest.raises(m.Refused, match="cannot be read"):
        m.run("syn", tmp_path / "absent.jsonl", tmp_path / "x.jsonl", out=tmp_path / "o", check_git=False)
    with pytest.raises(m.Refused, match="safe id"):
        m.run("../up", tmp_path / "a", tmp_path / "b", out=tmp_path / "o")
    assert not (tmp_path / "out").exists()


def test_other_errors_print_only_their_type(monkeypatch, capsys):
    def boom(*a, **k):
        raise KeyError("C:\\secret\\path")
    monkeypatch.setattr(m, "run", boom)
    assert m.main(["--run-id", "x", "--loops", "a", "--k300-loops", "b"]) == 3
    assert capsys.readouterr().err == "failed: KeyError\n"


def test_relative_paths_on_windows(monkeypatch, tmp_path):
    monkeypatch.chdir(m.REPO_ROOT)
    rel = os.path.join("results", "loops", "m2-f1-grid", "loops.jsonl")  # backslashes on Windows
    want = "results/loops/m2-f1-grid/loops.jsonl"
    assert m._rel(rel) == want and m._rel(m.REPO_ROOT / "results" / "loops" / "m2-f1-grid" / "loops.jsonl") == want
    assert m._rel(tmp_path / "a.json") == "(outside the repository)/a.json"
    out = tmp_path / "o"
    assert m.typed_args(["--loops", rel, "--out", str(out), "--run-id", "r"], (Path(rel), out)) == \
        ["--loops", want, "--out", "(outside the repository)/o", "--run-id", "r"]
    assert m._command("r", {"loops": Path(rel)}, out) == \
        f"uv run python -m analysis.m4_loop_phases --run-id r --loops {want} --out (outside the repository)/o"
    if sys.platform == "win32":
        assert m.typed_args([f"--loops={tmp_path / 'x.jsonl'}"]) == ["--loops=(outside the repository)/x.jsonl"]
        assert m._rel("results\\loops\\m2-f1-grid\\loops.jsonl") == want


# the fixed definitions ------------------------------------------------------------------------------------------------
def test_the_definitions_are_the_entrys_verbatim():
    log = m.REPO_ROOT / "results" / "decisions.md"
    if not log.exists():
        pytest.skip("the decisions log is not in this clone")
    text = log.read_text(encoding="utf-8")
    start = text.index("## 2026-12-10 (early, later): analysis C2, the gains along the loop and by task")
    entry = text[start:text.index("\n## ", start + 10) if "\n## " in text[start + 10:] else len(text)]
    assert all(s in entry for v in m.STATISTIC.values() for s in v)
    assert m.phases(m.GRID) == [(0, 10), (10, 30), (30, 100)]
    assert m.phases(m.K300) == [(0, 10), (10, 30), (30, 100), (100, 300)]
    assert (m.GRID.arm, m.K300.arm, m.B_FIXED) == (GRID_ARM, K300_ARM, 2_000)
    assert sorted(m.TASK_ORDER) == sorted(PILOT) and len(set(m.TASK_ORDER)) == 12
