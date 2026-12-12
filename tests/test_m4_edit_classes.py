"""analysis/m4_edit_classes.py (analysis C1): the four classes of accepted edits and the FPR at other values of δ's
headroom term, on synthetic loop logs and hand-edited copies of them only. No record of a real run is read; the
committed summaries of R23 and the gain split (and the decisions entry) are read only to tie the module's constants to
them.

- the classes, sums and threshold counts on simulated F1 loops at n = 200 (K = 100, luna-flex label, namespace main;
  four loops with different σ0, and a headroom term that binds on some edits and not on others), against a second
  computation written here from the records;
- each class boundary (ΔT = ±Z × SE and ΔT = δ), SE = 0, a class with no edit, the undefined-replicate path;
- the c = 1% identity (the row is R23's FPR: point, interval and SE, exactly), monotonicity in c in every replicate,
  the exact seed strings and multipliers, the replicates against a second two-stage draw;
- every refusal: the fixed settings and checks 1 to 9;
- the CLI: fixed stdout lines only, the three files and their fields, relative paths only, and the exit codes.
"""

from __future__ import annotations

import copy
import json
import math
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from analysis import inference as inf
from analysis import loop_summary as LS
from analysis import m4_edit_classes as m
from analysis import m4_fpr_slow as fs
from analysis import m4_gain_split as gs
from bottomless.seeds import REPO_ROOT
from harness import rules
from synthetic_logs import EDIT, make_spec, simulate, write_run
from home_check import names_home

LUNA = {"label": "luna-flex", "kind": "scripted", "params": {"script": "e2e"}}
RUN = "syn-grid"
INSTANCE, CARD = "test-binary", "c" * 64  # synthetic_logs.make_spec's instance and card hash
HEADROOM = 0.012  # near the synthetic edits' 5 × SE, so the headroom term binds on some edits and the SE term on others
FLOOR_HEADER = "instance_id,family,card_hash,headroom_nats,mc_se_headroom,ref_name,delta_headroom_term\n"
CL = ("improving", "small", "zero", "worse")
MULTS = (0.0, 0.1, 0.5, 1.0, 2.0)


def _floor(path: Path, term: str = "0.012", card: str = CARD, instance: str = INSTANCE) -> Path:
    """A delta_floor.csv in the frozen file's columns, holding the synthetic instance's headroom term."""
    path.write_bytes((FLOOR_HEADER + f"{instance},test,{card},1.2,0.001,test-ref,{term}\n").encode("utf-8"))
    return path


def _loops(seeds=((0, 3, 1.0), (1, 11, 0.7), (2, 5, 1.3), (3, 8, 0.9))):
    """Four loops with different σ0, so a pooled SU in place of each loop's own would show."""
    out = []
    for d, seed, sigma0 in seeds:
        spec = make_spec(LUNA, delta_headroom=HEADROOM, namespace="main", draws=[d], K=100, max_attempts=150)
        recs, arrays, info = simulate(EDIT, spec, np.random.default_rng(seed), run_id=RUN, sigma0=sigma0)
        out.append((spec, recs, arrays, info))
    return out


@pytest.fixture(scope="module")
def grid(tmp_path_factory):
    """Four simulated loops written as a run, their loops.jsonl lines as loop_summary writes them, and a
    delta_floor.csv holding their instance's term."""
    root = tmp_path_factory.mktemp("grid")
    loops = _loops()
    write_run(root, RUN, loops)
    s = LS.summarise([RUN], raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "ref-hpo")
    lines = [json.loads(json.dumps(LS.clean(LS.loop_line(r)))) for r in s["loops"]]
    return root, loops, lines, _floor(root / "delta_floor.csv")


def _loader(root):
    return lambda rid, lid: gs.load_loop(root / "raw", rid, lid)


@pytest.fixture(scope="module")
def analysed(grid):
    root, _, lines, floor = grid
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fs, "NS", (200,))
        mp.setattr(m, "DELTA_FLOOR", floor)
        return m.analyse(lines, _loader(root))


@pytest.fixture
def at200(grid, monkeypatch):
    monkeypatch.setattr(fs, "NS", (200,))
    monkeypatch.setattr(m, "DELTA_FLOOR", grid[3])


def _acc(recs):
    return [r for r in recs if r["a"] > 0 and r["accepted"] and r["k"] <= 100]


def _units(grid):
    root, _, lines, _ = grid
    return [m.loop_classes(x, gs.load_loop(root / "raw", RUN, x["loop_id"])) for x in lines]


# the synthetic grid ---------------------------------------------------------------------------------------------------
def test_the_synthetic_grid_is_r23s_setting_and_not_trivial(grid, analysed):
    _, loops, lines, _ = grid
    assert {fs.setting_of(x) for x in lines} == {fs.ARM} and {x["n_val"] for x in lines} == {200}
    assert len({lp[3]["sigma0_ll"] for lp in loops}) == 4
    (row,) = analysed[0]["rows"]
    assert all(row["classes"][k]["count"] > 0 for k in CL)  # every class occurs
    c1 = m.c1_row(row)
    assert 0 < c1["se_binds"] < row["accepted"]  # both terms bind at c = 1%
    th = row["thresholds"]
    assert th[0]["at_or_below"] < th[-1]["at_or_below"]  # the threshold rows differ
    assert th[0]["se_binds"] == row["accepted"]  # at c = 0 the SE term binds on every edit with SE > 0


# Reading 1 against a second computation -------------------------------------------------------------------------------
def _second(loops):
    """The classes from the records by an if/elif chain, each loop's gain over its own σ0_ll / √n."""
    counts, su_parts, nats_parts, pooled = dict.fromkeys(CL, 0), {k: [] for k in CL}, {k: [] for k in CL}, []
    for spec, recs, _, info in loops:
        su = info["sigma0_ll"] / math.sqrt(spec["n_val"])
        per = {k: [] for k in CL}
        for r in _acc(recs):
            b = 1.96 * r["se_dT_ll"]
            k = ("improving" if r["dT_ll"] > r["delta"] else "small" if r["dT_ll"] > b else
                 "zero" if r["dT_ll"] >= -b else "worse")
            per[k].append(r["dT_ll"])
        for k in CL:
            counts[k] += len(per[k])
            su_parts[k].append(math.fsum(per[k]) / su)
            nats_parts[k].append(math.fsum(per[k]))
        pooled.append(per)
    return counts, {k: math.fsum(v) for k, v in su_parts.items()}, {k: math.fsum(v) for k, v in nats_parts.items()}, \
        pooled


def test_classes_equal_a_second_computation_with_each_loops_own_sigma0(grid, analysed):
    _, loops, lines, _ = grid
    summary, digests = analysed
    (row,) = summary["rows"]
    counts, su, nats, per_loop = _second(loops)
    total = sum(counts.values())
    assert row["accepted"] == total and row["false"] == total - counts["improving"] and row["loops"] == 4
    for k in CL:
        c = row["classes"][k]
        assert c["count"] == counts[k]
        assert c["share"]["point"] == pytest.approx(counts[k] / total, abs=1e-15)
        assert c["gain_su"] == pytest.approx(su[k], abs=1e-9)
        assert c["gain_nats"] == pytest.approx(nats[k], abs=1e-12)
        assert c["mean_gain_su_per_edit"] == pytest.approx(su[k] / counts[k], abs=1e-12)
    # σ0 varies across the loops: one pooled σ0 would give another sum
    s_bar = sum(lp[3]["sigma0_ll"] for lp in loops) / 4
    pooled_imp = sum(math.fsum(p["improving"]) for p in per_loop) / (s_bar / math.sqrt(200))
    assert abs(pooled_imp - row["classes"]["improving"]["gain_su"]) > 1e-6
    # (a) and the false promotions are R23's counts and the gain split's sums
    fr = [fs.read_counts(x)[0] for x in lines]
    assert (sum(c["resolved"] for c in fr), sum(c["false"] for c in fr)) == (row["accepted"], row["false"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fs, "NS", (200,))
        (g,) = gs.analyse(lines, _loader(grid[0]))[0]["rows"]
    assert g["improving"] == row["classes"]["improving"]["count"]
    assert g["gain_su"]["improving"] == row["classes"]["improving"]["gain_su"]  # the same edits in the same order
    assert g["gain_su"]["false"] == pytest.approx(math.fsum(row["classes"][k]["gain_su"] for k in CL[1:]), abs=1e-9)
    assert len(digests) == 4 and summary["exploratory"] is True and summary["z"] == 1.96
    assert summary["seed_strings"] == {"200": "20261016/edit-classes/n200"}
    assert summary["c_grid"] == ["0", "0.1", "0.5", "1", "2"]


# Reading 2 against a second computation -------------------------------------------------------------------------------
def test_thresholds_equal_a_second_computation(grid, analysed):
    _, loops, _, _ = grid
    (row,) = analysed[0]["rows"]
    for t, mult in zip(row["thresholds"], MULTS):
        below = binds = 0
        for _, recs, _, _ in loops:
            for r in _acc(recs):
                h = mult * r["delta_headroom"]
                dc = r["delta_se"] if r["delta_se"] > h else h
                below += r["dT_ll"] <= dc
                binds += r["delta_se"] > h
        assert (t["at_or_below"], t["se_binds"]) == (below, binds)
        assert t["multiplier"] == mult and type(t["multiplier"]) is float
        assert t["fpr"]["point"] == pytest.approx(below / row["accepted"], abs=1e-15)
        assert t["se_binds_share"] == pytest.approx(binds / row["accepted"], abs=1e-15)


def test_the_c1_multiplier_gives_the_logged_delta_bit_for_bit(grid):
    _, loops, _, _ = grid
    n = 0
    for _, recs, _, _ in loops:
        for r in _acc(recs):
            assert m.threshold(r["delta_headroom"], r["delta_se"], 1.0) == (r["delta"], r["delta_binding"])
            n += 1
    assert n > 0


def test_c1_row_is_r23s_fpr_exactly(grid, analysed):
    _, _, lines, _ = grid
    (row,) = analysed[0]["rows"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fs, "NS", (200,))
        r23, _ = fs.row_at(fs.select(lines), 200)
    c1 = m.c1_row(row)
    assert c1["fpr"] == r23["fpr"]  # point, interval ends, SE and undefined count: the same replicates
    assert c1["at_or_below"] == r23["false"] == row["false"] and row["accepted"] == r23["accepted_resolved"]
    assert c1["seed_string"] == fs.seed_string(200) == "20261016/fpr-slow/n200"
    assert all(t["seed_string"] == "20261016/fpr-slow/n200" for t in row["thresholds"])


def test_monotone_in_c_and_shares_summing_to_one_in_every_replicate(grid, at200):
    units = sorted(_units(grid), key=lambda x: (x["instance_id"], x["namespace"], x["draw"], x["loop_id"]))
    inst = [u["instance_id"] for u in units]
    den = np.array([u["accepted"] for u in units], np.float64)
    W2 = inf.stream_weights(inst, 2000, ("fpr-slow", "n200"))
    reps = np.stack([(W2 @ np.array([u["below"][j] for u in units], np.float64)) / (W2 @ den) for j in range(5)])
    assert not np.isnan(reps).any() and (np.diff(reps, axis=0) >= 0).all()
    assert (reps[-1] > reps[0]).any()
    W1 = inf.stream_weights(inst, 2000, ("edit-classes", "n200"))
    tot = sum(W1 @ np.array([u["counts"][k] for u in units], np.float64) for k in CL) / (W1 @ den)
    assert np.allclose(tot, 1.0, rtol=0, atol=1e-12)
    row = m.row_at(units, 200, {})
    pts = [t["fpr"]["point"] for t in row["thresholds"]]
    assert pts == sorted(pts)
    assert math.fsum(row["classes"][k]["share"]["point"] for k in CL) == pytest.approx(1.0, abs=1e-12)


# seeds and multipliers ------------------------------------------------------------------------------------------------
def _draw(instances: list[str], B: int, parts: tuple) -> np.ndarray:
    """A second two-stage draw from the stream's definition: SeedSequence([20261016, crc32(part), ...]); instances
    with replacement in first-seen order, then each drawn instance's loops with replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(p.encode()) for p in parts)]))
    order = list(dict.fromkeys(instances))
    members = {i: [k for k, x in enumerate(instances) if x == i] for i in order}
    W = np.zeros((B, len(instances)))
    for b in range(B):
        if len(order) == 1:
            np.add.at(W[b], rng.integers(0, len(instances), len(instances)), 1)
            continue
        for i in rng.integers(0, len(order), len(order)):
            mem = members[order[i]]
            np.add.at(W[b], [mem[j] for j in rng.integers(0, len(mem), len(mem))], 1)
    return W


def _unit(k: int, inst: str, counts: dict, below: list, se_binds: list | None = None) -> dict:
    acc = sum(counts.values())
    return {"loop_id": f"L{k}", "instance_id": inst, "namespace": "main", "draw": k, "accepted": acc, "su": 1.0,
            "counts": dict(counts), "gain_su": {c: 0.1 * counts[c] for c in CL},
            "gain_nats": {c: 0.01 * counts[c] for c in CL}, "below": list(below),
            "se_binds": list(se_binds or [acc] * 5)}


def _toy(k: int) -> dict:
    c = {"improving": k % 3 + 1, "small": k % 2, "zero": (k + 1) % 4, "worse": k % 3}
    f = c["small"] + c["zero"] + c["worse"]
    return _unit(k, f"i{k % 3}", c, [max(f - 2, 0), max(f - 1, 0), f, f, f + (k % 2)])


def test_seed_strings_multipliers_and_a_second_draw():
    assert m.C_GRID == (("0", 0.0), ("0.1", 0.1), ("0.5", 0.5), ("1", 1.0), ("2", 2.0))
    assert all(type(x) is float for _, x in m.C_GRID) and [x for _, x in m.C_GRID] == list(MULTS)
    assert m.Z == 1.96 and m.K_READ == fs.K_READ == 100 and m.B_FIXED == fs.B_FIXED == inf.BOOTSTRAP == 2000
    assert [m.seed_string(n) for n in (200, 2000, 20000)] == [
        "20261016/edit-classes/n200", "20261016/edit-classes/n2000", "20261016/edit-classes/n20000"]
    assert m.ROLE == gs.ROLE and m.EXPERIMENT == "m4-edit-classes" and m.FORMAT == "bottomless-m4-edit-classes-v1"
    units = sorted((_toy(k) for k in range(9)),
                   key=lambda x: (x["instance_id"], x["namespace"], x["draw"], x["loop_id"]))  # R23's order
    inst = [u["instance_id"] for u in units]
    W1, W2 = _draw(inst, 60, ("edit-classes", "n200")), _draw(inst, 60, ("fpr-slow", "n200"))
    assert np.array_equal(W1, inf.stream_weights(inst, 60, m.seed_parts(200)))
    assert np.array_equal(W2, inf.stream_weights(inst, 60, fs.seed_parts(200)))
    row = m.row_at(units, 200, {}, B=60)
    den = np.array([u["accepted"] for u in units], np.float64)
    for k in CL:
        reps = (W1 @ np.array([u["counts"][k] for u in units], np.float64)) / (W1 @ den)
        s = row["classes"][k]["share"]
        assert s["ci95"] == pytest.approx(list(np.quantile(reps, [0.025, 0.975])), abs=1e-15)
        assert s["se"] == pytest.approx(float(reps.std(ddof=1)), abs=1e-15)
    for j, t in enumerate(row["thresholds"]):
        reps = (W2 @ np.array([u["below"][j] for u in units], np.float64)) / (W2 @ den)
        assert t["fpr"]["ci95"] == pytest.approx(list(np.quantile(reps, [0.025, 0.975])), abs=1e-15)
        assert t["fpr"]["se"] == pytest.approx(float(reps.std(ddof=1)), abs=1e-15)


# one edit: boundaries, SE = 0, band order -----------------------------------------------------------------------------
def test_class_boundaries():
    se = 0.001
    d = rules.delta(0.002, se)  # the SE term binds: δ = 5 × SE
    dl, b = d["delta"], 1.96 * se
    assert d["delta_binding"] == "se" and b == m.Z * se
    up, down = (lambda x: math.nextafter(x, math.inf)), (lambda x: math.nextafter(x, -math.inf))
    assert m.edit_class(b, se, dl) == "zero" and m.edit_class(up(b), se, dl) == "small"
    assert m.edit_class(-b, se, dl) == "zero" and m.edit_class(down(-b), se, dl) == "worse"
    assert m.edit_class(dl, se, dl) == "small" and m.edit_class(up(dl), se, dl) == "improving"
    assert m.edit_class(0.0, se, dl) == "zero"
    h = rules.delta(0.01, se)  # the headroom term binds
    assert h["delta_binding"] == "headroom"
    assert m.edit_class(0.01, se, h["delta"]) == "small" and m.edit_class(up(0.01), se, h["delta"]) == "improving"


def test_se_zero():
    d = rules.delta(0.002, 0.0)
    assert (d["delta"], d["delta_se"], d["delta_binding"]) == (0.002, 0.0, "headroom")
    assert m.edit_class(0.0, 0.0, 0.002) == "zero" and m.edit_class(-0.0, 0.0, 0.002) == "zero"
    assert m.edit_class(5e-324, 0.0, 0.002) == "small" and m.edit_class(-5e-324, 0.0, 0.002) == "worse"
    assert m.edit_class(0.002, 0.0, 0.002) == "small"
    assert m.edit_class(math.nextafter(0.002, 1.0), 0.0, 0.002) == "improving"
    # thresholds: at c = 0 δ_0 = 0 and the headroom term binds on the tie; at c = 1% δ_c is the logged δ
    assert m.threshold(0.002, 0.0, 0.0) == (0.0, "headroom")
    assert m.threshold(0.002, 0.0, 1.0) == (d["delta"], d["delta_binding"])
    assert m.threshold(0.002, 5e-4, 0.0) == (5e-4, "se")


@pytest.mark.parametrize("dT, se, dl, z", [(0.0, 0.01, 0.015, 1.96), (0.0, 0.0, 0.0, 1.96),
                                           (0.0, 0.001, 0.00196, 1.96), (0.0, 0.001, 0.005, 6.0)])
def test_band_order_refuses(dT, se, dl, z):
    with pytest.raises(m.Refused, match="band order"):
        m.edit_class(dT, se, dl, z)


def test_an_edit_in_no_class_refuses():
    with pytest.raises(m.Refused, match="no class"):
        m.edit_class(float("nan"), 0.001, 0.005)


# a class with no edit; undefined replicates ---------------------------------------------------------------------------
def test_a_class_with_no_edit_is_a_valid_result():
    units = [_unit(k, f"i{k % 2}", {"improving": 2, "small": 1, "zero": 3, "worse": 0}, [3, 3, 4, 4, 4])
             for k in range(4)]
    row = m.row_at(units, 200, {}, B=100)
    w = row["classes"]["worse"]
    assert w["count"] == 0 and w["mean_gain_su_per_edit"] is None and w["gain_su"] == 0.0
    assert w["share"]["point"] == 0.0 and w["share"]["ci95"] == [0.0, 0.0] and w["share"]["undefined"] == 0
    assert row["false"] == 16 and row["accepted"] == 24


def test_undefined_replicates_are_dropped_and_counted():
    """A replicate that draws only the instances whose loops accepted nothing has Σ accepted = 0: it is dropped from
    every share's interval and counted, the same replicates for the four classes and the five thresholds."""
    zero = dict.fromkeys(CL, 0)
    units = [_unit(0, "i0", {"improving": 2, "small": 1, "zero": 1, "worse": 1}, [1, 2, 3, 3, 4]),
             _unit(1, "i1", zero, [0] * 5), _unit(2, "i2", zero, [0] * 5)]
    row = m.row_at(units, 200, {}, B=200)
    und = {row["classes"][k]["share"]["undefined"] for k in CL}
    und_t = {t["fpr"]["undefined"] for t in row["thresholds"]}
    (u1,), (u2,) = und, und_t
    assert 0 < u1 < 200 and 0 < u2 < 200
    for s in [row["classes"][k]["share"] for k in CL] + [t["fpr"] for t in row["thresholds"]]:
        assert s["point"] is not None and s["ci95"][0] is not None and s["se"] is not None


# loop-level refusals --------------------------------------------------------------------------------------------------
def _one(grid, pick=0):
    root, _, lines, _ = grid
    lg = gs.load_loop(root / "raw", RUN, lines[pick]["loop_id"])
    return copy.deepcopy(lines[pick]), copy.deepcopy(lg)


def _pick(grid, pred) -> int:
    """The first loop with an accepted edit (and at least two of them) that ``pred(record)`` holds for."""
    _, _, lines, _ = grid
    for i in range(len(lines)):
        _, lg = _one(grid, i)
        acc = _acc(lg.records)
        if len(acc) > 1 and any(pred(r) for r in acc):
            return i
    raise AssertionError("no loop of the synthetic grid has such an edit")


def test_one_loop_passes_unchanged(grid, at200):
    line, lg = _one(grid)
    u = m.loop_classes(line, lg)
    assert u["accepted"] == len(_acc(lg.records)) == sum(u["counts"].values())


def _nudge(x: float) -> float:
    return math.nextafter(x, math.inf)


@pytest.mark.parametrize("damage, why", [
    # check 3: δ as logged
    (lambda lg: _acc(lg.records)[0].update(se_dT_ll=float("nan")), "se_dT_ll is not finite"),
    (lambda lg: _acc(lg.records)[0].update(se_dT_ll=-1e-3), "se_dT_ll is not finite"),
    (lambda lg: _acc(lg.records)[0].update(se_dT_ll=True), "se_dT_ll is not finite"),
    (lambda lg: _acc(lg.records)[0].update(delta_headroom=0.0), "delta_headroom is not finite"),
    (lambda lg: _acc(lg.records)[0].update(delta_headroom=float("inf")), "delta_headroom is not finite"),
    (lambda lg: _acc(lg.records)[0].update(delta_se=float("nan")), "delta_se or delta is not finite"),
    (lambda lg: _acc(lg.records)[0].update(delta_se=_nudge(_acc(lg.records)[0]["delta_se"])), "rules.delta"),
    (lambda lg: _acc(lg.records)[0].update(delta=_nudge(_acc(lg.records)[0]["delta"])), "rules.delta"),
    (lambda lg: _acc(lg.records)[0].update(delta_binding={"se": "headroom", "headroom": "se"}[
        _acc(lg.records)[0]["delta_binding"]]), "rules.delta"),
    # check 1: the gain split's own checks
    (lambda lg: _acc(lg.records)[0].update(label=not _acc(lg.records)[0]["label"]), "label or dT_full"),
    (lambda lg: _acc(lg.records)[-1].update(parent_attempt=0), "one chain"),
])
def test_record_refusals(grid, at200, damage, why):
    line, lg = _one(grid)
    damage(lg)
    with pytest.raises(fs.Refused, match=why):
        m.loop_classes(line, lg)


def test_a_line_count_that_is_not_the_records_refuses(grid, at200):
    line, lg = _one(grid)
    next(e for e in line["reads"] if e["K"] == 100)["n_accepted_false"] += 1
    with pytest.raises(fs.Refused, match="counts"):  # the gain split's check
        m.loop_classes(line, lg)


def test_headroom_terms_that_differ_within_a_loop_refuse(grid, at200):
    """Halve the headroom term of an edit on which the SE term binds: its δ fields stay rules.delta's (check 3
    passes), but the loop's edits no longer share one term (check 4)."""
    i = _pick(grid, lambda r: r["delta_se"] > r["delta_headroom"])
    line, lg = _one(grid, i)
    r = next(x for x in _acc(lg.records) if x["delta_se"] > x["delta_headroom"])
    r["delta_headroom"] = r["delta_headroom"] / 2
    assert rules.delta(r["delta_headroom"], r["se_dT_ll"])["delta"] == r["delta"]
    with pytest.raises(m.Refused, match="not all the same"):
        m.loop_classes(line, lg)


@pytest.mark.parametrize("csv, why", [
    (dict(term="0.0125"), "not the frozen term"),
    (dict(card="d" * 64), "DeltaFloorMismatch"),
    (dict(instance="pool-000"), "DeltaFloorMismatch"),
])
def test_a_headroom_term_that_is_not_the_frozen_one_refuses(grid, at200, tmp_path, csv, why):
    line, lg = _one(grid)
    with pytest.raises(m.Refused, match=why):
        m.loop_classes(line, lg, floor=_floor(tmp_path / "floor.csv", **csv))


def test_a_line_without_a_card_hash_refuses(grid, at200):
    line, lg = _one(grid)
    line.pop("card_hash")
    with pytest.raises(m.Refused, match="card hash"):
        m.loop_classes(line, lg)


def test_the_c1_identity_per_edit_refuses(grid, at200):
    """A 1% row whose multiplier is not 1.0 does not give the logged δ on an edit where the headroom term binds."""
    i = _pick(grid, lambda r: r["delta_binding"] == "headroom")
    line, lg = _one(grid, i)
    bad = (("0", 0.0), ("0.1", 0.1), ("0.5", 0.5), ("1", 1.5), ("2", 2.0))
    with pytest.raises(m.Refused, match="c = 1% identity"):
        m.loop_classes(line, lg, grid=bad)
    with pytest.raises(m.Refused, match="no 1% row"):
        m.loop_classes(line, lg, grid=m.C_GRID[:3])


def test_the_c1_identity_per_loop_refuses(grid, at200, monkeypatch):
    """The gain split's check passes on the line as logged; this module reads a line whose false count is off."""
    line, lg = _one(grid)
    clean, real = copy.deepcopy(line), gs.loop_split
    monkeypatch.setattr(gs, "loop_split", lambda _line, _lg, K: real(clean, _lg, K))
    next(e for e in line["reads"] if e["K"] == 100)["n_accepted_false"] += 1
    with pytest.raises(m.Refused, match="n_accepted_false"):
        m.loop_classes(line, lg)


def test_a_class_that_disagrees_with_the_label_refuses(grid, at200, monkeypatch):
    """With the gain split's check passed on the records as logged, a flipped label is caught by check 5."""
    line, lg = _one(grid)
    clean, real = copy.deepcopy(lg), gs.loop_split
    monkeypatch.setattr(gs, "loop_split", lambda _line, _lg, K: real(_line, clean, K))
    r = _acc(lg.records)[0]
    r["label"] = not r["label"]
    with pytest.raises(m.Refused, match="label disagree"):
        m.loop_classes(line, lg)


def test_a_count_that_falls_as_c_rises_refuses(grid, at200):
    """The thresholds in falling order (the 1% row still 1.0): the count at or below δ_c falls."""
    units = _units(grid)
    i = next(k for k, u in enumerate(units) if u["below"][-1] > u["below"][0])
    line, lg = _one(grid, i)
    with pytest.raises(m.Refused, match="falls as c rises"):
        m.loop_classes(line, lg, grid=tuple(reversed(m.C_GRID)))


# the fixed settings ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over", [
    {"K": 50}, {"B": 100}, {"z": 2.0}, {"z": 2}, {"c_grid": m.C_GRID[:4]},
    {"c_grid": (("0", 0.0), ("0.1", math.nextafter(0.1, 1.0)), ("0.5", 0.5), ("1", 1.0), ("2", 2.0))},
    {"c_grid": (("0", 0), ("0.1", 0.1), ("0.5", 0.5), ("1", 1), ("2", 2))},
    {"c_grid": None}, {"delta_floor": Path("other") / "delta_floor.csv"},
])
def test_any_other_setting_refuses(tmp_path, over):
    with pytest.raises(m.Refused, match="fixed"):
        m.run("syn", tmp_path / "absent.jsonl", out=tmp_path / "out", **over)
    with pytest.raises(m.Refused, match="fixed"):
        m.analyse([], lambda rid, lid: None, **over)


def test_the_fixed_paths_are_the_entrys():
    assert m.DELTA_FLOOR == rules.DELTA_FLOOR_CSV
    assert fs._rel(m.DELTA_FLOOR) == "results/delta/delta-floor-20261004/delta_floor.csv"
    assert fs._rel(m.FPR_SUMMARY) == "results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json"
    assert fs._rel(m.GAIN_SPLIT_SUMMARY) == "results/m4-gain-split/m4-gain-split-20261204/summary.json"
    assert fs._rel(m.RAW_ROOT) == "results/raw/loops" and fs._rel(m.OUT_ROOT) == "results/m4-edit-classes"
    m.check_fixed(100, 2000, 1.96, m.C_GRID, rules.DELTA_FLOOR_CSV)  # the fixed values pass


def test_the_statistic_is_the_entrys_verbatim():
    log = REPO_ROOT / "results" / "decisions.md"
    if not log.exists():
        pytest.skip("the decisions log is not in this clone")
    text = log.read_text(encoding="utf-8")
    assert ("- **The statistic** (verbatim; the module's `STATISTIC`, which `summary.json` records). "
            + m.STATISTIC + "\n") in text


# checks 2, 8 and 9 ----------------------------------------------------------------------------------------------------
def test_the_constants_are_the_committed_summaries():
    """The module's RAW_DIGEST, RAW_LOOPS and PAPER against R23's and the gain split's committed files (no raw
    record is read)."""
    r23 = json.loads(m.FPR_SUMMARY.read_text(encoding="utf-8"))
    g = json.loads(m.GAIN_SPLIT_SUMMARY.read_text(encoding="utf-8"))
    gm = json.loads((m.GAIN_SPLIT_SUMMARY.parent / "meta.json").read_text(encoding="utf-8"))
    assert sorted(m.PAPER) == [200, 2000, 20000]
    for row in r23["rows"]:
        p = m.PAPER[row["n_val"]]
        assert (row["accepted_resolved"], row["false"], f"{row['fpr']['point']:.4f}") == (
            p["accepted"], p["false"], p["fpr_c1"])
    for row in g["rows"]:
        p = m.PAPER[row["n_val"]]
        assert (row["accepted"], row["false"], row["improving"]) == (p["accepted"], p["false"], p["improving"])
    assert m.check_raw(m.RAW_DIGEST, m.RAW_LOOPS, gm)["agree"] is True
    assert (m.RAW_DIGEST, m.RAW_LOOPS) == ("20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8", 360)
    # the committed files pass the committed test (check 8's first part)
    for p, role in ((m.FPR_SUMMARY, "fpr_summary"), (m.GAIN_SPLIT_SUMMARY, "gain_split_summary"),
                    (m.GAIN_SPLIT_SUMMARY.parent / "meta.json", "gain_split_meta")):
        _, rec = m.read_committed(p, role)
        assert rec["committed_unchanged"] is True


@pytest.mark.parametrize("meta, why", [
    ({"raw_records": {"digest": "0" * 64, "loops": 360}}, "meta.json does not record"),
    ({"raw_records": {"digest": m.RAW_DIGEST, "loops": 359}}, "meta.json does not record"),
    ({}, "no raw_records"),
])
def test_check_raw_refuses_another_meta(meta, why):
    with pytest.raises(m.Refused, match=why):
        m.check_raw(m.RAW_DIGEST, m.RAW_LOOPS, meta)


@pytest.mark.parametrize("digest, loops", [("0" * 64, 360), (m.RAW_DIGEST, 4)])
def test_check_raw_refuses_other_records(digest, loops):
    with pytest.raises(m.Refused, match="not the ones the gain split read"):
        m.check_raw(digest, loops, {"raw_records": {"digest": m.RAW_DIGEST, "loops": m.RAW_LOOPS}})


def test_the_raw_digest_is_the_gain_splits_form(grid, analysed):
    _, digests = analysed
    assert m.raw_digest_of(digests) == fs._sha(("\n".join(sorted(digests)) + "\n").encode("utf-8"))
    assert all(re.fullmatch(r"\S+ [0-9a-f]{64}", d) for d in digests)


def test_read_committed_refuses(tmp_path):
    with pytest.raises(m.Refused, match="not in this checkout"):
        m.read_committed(tmp_path / "absent.json", "fpr_summary")
    p = tmp_path / "s.json"
    p.write_bytes(b'{"rows": []}')
    with pytest.raises(m.Refused, match="not tracked and unchanged"):  # outside the repository: not committed
        m.read_committed(p, "fpr_summary")
    assert m.read_committed(p, "fpr_summary", check_git=False)[0] == {"rows": []}
    for bad in (b"[1, 2]", b"not json", b"\xff\xfe"):
        p.write_bytes(bad)
        with pytest.raises(m.Refused, match="not a readable JSON object"):
            m.read_committed(p, "fpr_summary", check_git=False)


def _r23(lines) -> dict:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fs, "NS", (200,))
        return json.loads(json.dumps(LS.clean({"rows": [fs.row_at(fs.select(lines), 200)[0]]})))


def _gain(grid) -> dict:
    root, _, lines, _ = grid
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fs, "NS", (200,))
        return json.loads(json.dumps(LS.clean(gs.analyse(lines, _loader(root))[0])))


@pytest.mark.parametrize("damage, why", [
    (lambda t: t.update(false=t["false"] + 1), "false, at_or_below_c1"),
    (lambda t: t.update(loops=t["loops"] + 1), "loops"),
    (lambda t: t.update(instances=2), "instances"),
    (lambda t: t.update(accepted_resolved=t["accepted_resolved"] + 1), "accepted"),
    (lambda t: t.update(accepted_unresolved=1), "accepted_unresolved"),
    (lambda t: t["fpr"].update(point=t["fpr"]["point"] + 1e-9), "fpr_point"),
    (lambda t: t["fpr"].update(ci95=[t["fpr"]["ci95"][0] + 1e-9, t["fpr"]["ci95"][1]]), "fpr_ci95"),
    (lambda t: t["fpr"].update(se=t["fpr"]["se"] + 1e-9), "fpr_se"),
    (lambda t: t.update(n_val=2000), "no row at n"),
])
def test_check_fpr(grid, analysed, damage, why):
    rows = analysed[0]["rows"]
    data = _r23(grid[2])
    assert m.check_fpr(rows, data, "r23")["agree"] is True
    damage(data["rows"][0])
    with pytest.raises(m.Refused, match=why):
        m.check_fpr(rows, data, "r23")


@pytest.mark.parametrize("damage, why", [
    (lambda t: t.update(improving=t["improving"] + 1), "improving"),
    (lambda t: t.update(false=t["false"] - 1), "false"),
    (lambda t: t.update(accepted=t["accepted"] + 1), "accepted"),
    (lambda t: t.update(left_out={"not done": 1}), "left_out"),
    (lambda t: t["gain_su"].update(false=t["gain_su"]["false"] + 1e-6), "gain_su_false"),
    (lambda t: t["gain_su"].update(improving=t["gain_su"]["improving"] - 1e-6), "gain_su_improving"),
    (lambda t: t["gain_nats"].update(improving=t["gain_nats"]["improving"] + 1e-9), "gain_nats_improving"),
    (lambda t: t["gain_nats"].update(false=t["gain_nats"]["false"] - 1e-9), "gain_nats_false"),
    (lambda t: t.update(n_val=20000), "no row at n"),
])
def test_check_gain(grid, analysed, damage, why):
    rows = analysed[0]["rows"]
    data = _gain(grid)
    assert m.check_gain(rows, data, "gs")["agree"] is True
    t = data["rows"][0]
    t["gain_su"]["false"] += 1e-12  # within the tolerance
    assert m.check_gain(rows, data, "gs")["agree"] is True
    damage(t)
    with pytest.raises(m.Refused, match=why):
        m.check_gain(rows, data, "gs")


def test_check_paper(analysed, monkeypatch):
    rows = analysed[0]["rows"]
    with pytest.raises(m.Refused, match="n values"):  # the module's own numbers are the real grid's, at three n
        m.check_paper(rows)
    (r,) = rows
    mine = {"accepted": r["accepted"], "false": r["false"], "improving": r["classes"]["improving"]["count"],
            "fpr_c1": f"{m.c1_row(r)['fpr']['point']:.4f}"}
    monkeypatch.setattr(m, "PAPER", {200: mine})
    assert m.check_paper(rows)["agree"] is True
    for k, v in (("fpr_c1", "0.0001"), ("accepted", mine["accepted"] + 1), ("improving", 0)):
        monkeypatch.setattr(m, "PAPER", {200: {**mine, k: v}})
        with pytest.raises(m.Refused, match=k):
            m.check_paper(rows)


# the CLI --------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stand_ins(grid, at200, tmp_path, monkeypatch):
    """R23's and the gain split's own runs on the synthetic grid stand in for their committed summaries; the module's
    constants are set to what those runs give."""
    root, _, lines, _ = grid
    lf = tmp_path / "loops.jsonl"
    lf.write_bytes("".join(json.dumps(x) + "\n" for x in lines).encode("utf-8"))
    monkeypatch.setattr(fs, "git_record", lambda: {"commit": "0" * 40, "dirty_tracked": False,
                                                   "untracked_code": False})
    fs.run("syn-r23", lf, out=tmp_path / "r23", eval_summary=tmp_path / "absent.json")
    gs.run("syn-gs", lf, raw_root=root / "raw", out=tmp_path / "gs", fpr_summary=tmp_path / "r23" / "summary.json",
           check_git=False)
    (r23,) = json.loads((tmp_path / "r23" / "summary.json").read_text(encoding="utf-8"))["rows"]
    (g,) = json.loads((tmp_path / "gs" / "summary.json").read_text(encoding="utf-8"))["rows"]
    gm = json.loads((tmp_path / "gs" / "meta.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(fs, "_committed_unchanged", lambda p: True)
    monkeypatch.setattr(m, "RAW_DIGEST", gm["raw_records"]["digest"])
    monkeypatch.setattr(m, "RAW_LOOPS", 4)
    monkeypatch.setattr(m, "PAPER", {200: {"accepted": r23["accepted_resolved"], "false": r23["false"],
                                           "improving": g["improving"], "fpr_c1": f"{r23['fpr']['point']:.4f}"}})
    args = ["--loops", str(lf), "--raw-root", str(root / "raw"),
            "--fpr-summary", str(tmp_path / "r23" / "summary.json"),
            "--gain-split-summary", str(tmp_path / "gs" / "summary.json")]
    return args, r23, g


TOP = ["format", "reading", "experiment", "role", "exploratory", "statistic", "statistic_source", "selection", "B",
       "seed", "z", "c_grid", "seed_strings", "rows", "cross_checks", "readings", "does_not_show"]


def test_cli_writes_three_files_and_prints_fixed_lines(stand_ins, tmp_path, capsys):
    args, r23, g = stand_ins
    out = tmp_path / "out"
    rc = m.main(["--run-id", "syn-classes", "--out", str(out), *args])
    assert rc == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("read 4 lines from ") and printed[1] == "read the raw records of 4 loops"
    assert all(re.fullmatch(r"wrote .+ sha256 [0-9a-f]{64}", x) for x in printed[2:]) and len(printed) == 5
    for name in m.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert "\r\n" not in text and "Users" not in text and not names_home(text)
        assert not re.search(r"[A-Za-z]:[\\/]", text)  # no drive path, escaped in JSON or not
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert list(s) == TOP
    assert s["exploratory"] is True and s["z"] == 1.96 and s["statistic"] == m.STATISTIC and s["B"] == 2000
    assert s["seed_strings"] == {"200": "20261016/edit-classes/n200"} and s["c_grid"] == ["0", "0.1", "0.5", "1", "2"]
    (r,) = s["rows"]
    assert list(r) == ["n_val", "loops", "instances", "accepted", "false", "left_out", "classes", "thresholds"]
    assert list(r["classes"]) == list(CL)
    assert all(list(c) == ["count", "share", "gain_su", "gain_nats", "mean_gain_su_per_edit"] and
               list(c["share"]) == ["point", "ci95", "se", "undefined"] for c in r["classes"].values())
    assert [t["c"] for t in r["thresholds"]] == ["0", "0.1", "0.5", "1", "2"]
    assert all(list(t) == ["c", "multiplier", "seed_string", "at_or_below", "fpr", "se_binds", "se_binds_share"]
               for t in r["thresholds"])
    # the c = 1% row is R23's FPR as its own run wrote it, interval included; the counts are the gain split's
    c1 = r["thresholds"][3]
    assert (c1["fpr"]["point"], c1["fpr"]["ci95"], c1["fpr"]["se"]) == (r23["fpr"]["point"], r23["fpr"]["ci95"],
                                                                        r23["fpr"]["se"])
    assert (r["accepted"], r["classes"]["improving"]["count"], r["false"]) == (g["accepted"], g["improving"],
                                                                               g["false"])
    assert set(s["cross_checks"]) == {"raw_records", "fpr_summary", "gain_split_summary", "paper_numbers"}
    assert all(v["agree"] is True for v in s["cross_checks"].values())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert list(meta["code_sha256"]) == list(m.CODE_FILES) and meta["exploratory"] is True
    assert [x["role"] for x in meta["inputs"]] == ["loops", "delta_floor", "fpr_summary", "gain_split_summary",
                                                   "gain_split_meta"]
    assert all(set(x) >= {"path", "sha256", "committed_unchanged"} for x in meta["inputs"])
    assert meta["raw_records"]["loops"] == 4 and meta["raw_records"]["digest"] == m.RAW_DIGEST
    st = meta["settings"]
    assert (st["K"], st["B"], st["z"]) == (100, 2000, 1.96)
    assert st["c_grid"] == [{"c": c, "multiplier": x} for c, x in m.C_GRID]
    assert st["seed_strings"] == {"classes": {"200": "20261016/edit-classes/n200"},
                                  "thresholds": {"200": "20261016/fpr-slow/n200"}}
    assert meta["outputs_sha256"]["summary.json"] == fs._sha((out / "summary.json").read_bytes())
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Reading 1" in md and "## Reading 2" in md and m.STATISTIC in md
    # a second run into the same folder refuses
    assert m.main(["--run-id", "syn-classes", "--out", str(out), *args]) == 2
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("refused: ")


@pytest.mark.parametrize("patch, why", [
    (("PAPER", dict(m.PAPER)), "n values"),
    (("RAW_DIGEST", "0" * 64), "not the ones the gain split read"),
])
def test_cli_refuses_with_one_line(stand_ins, tmp_path, monkeypatch, capsys, patch, why):
    args, _, _ = stand_ins
    monkeypatch.setattr(m, *patch)
    out = tmp_path / "out2"
    assert m.main(["--run-id", "syn-classes", "--out", str(out), *args]) == 2
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and err[0].startswith("refused: ") and why in err[0]
    assert not any((out / f).exists() for f in m.OUTPUTS)


def test_cli_refuses_uncommitted_summaries(stand_ins, tmp_path, monkeypatch, capsys):
    args, _, _ = stand_ins
    monkeypatch.setattr(fs, "_committed_unchanged", lambda p: None)
    assert m.main(["--run-id", "syn-classes", "--out", str(tmp_path / "out3"), *args]) == 2
    assert "not tracked and unchanged" in capsys.readouterr().err


def test_cli_other_errors_print_only_their_type(monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("a value 0.7022 and a path C:/somewhere")
    monkeypatch.setattr(m, "run", boom)
    assert m.main(["--run-id", "x", "--loops", "x.jsonl"]) == 3
    assert capsys.readouterr().err == "failed: RuntimeError\n"
