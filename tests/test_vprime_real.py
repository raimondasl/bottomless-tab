"""analysis/vprime_real.py, the real-data V′ placebo (PREREG §5.11; decisions 2026-11-08 (evening), E2): the reader of
real-shaped loop records (no shadow sets, T on the test pool's common rows) against a second route from the per-row
arrays, the loop filter (arm F1 only; real namespaces only; one loop per V′ set; the exclusion list), the row checks
(PREREG §5.11's prefix, the pool's floor), the two-stage bootstrap and its seed strings, its SE under the null and
under a one-dataset shift, the per-dataset line and the design's coverage, the MDD at 6 × 10, the adjusted and pooled
readings, the placebo centred at 0 where V is selected on, and the CLI. Synthetic records only, under tmp_path."""

from __future__ import annotations

import json
import math
import zlib
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import vprime_placebo as vp
from analysis import vprime_real as vr
from harness import config, realdata
from synthetic_logs import EDIT, TILT, make_spec, simulate, with_spec, write_run

POOL = 4000  # a synthetic test pool (real pools are at least 35,000 rows: the tests lower the floor)
FLOOR = 1000
SIG = 0.5
FULL = {"F1": "all", "default": "near_delta"}
PREFIX = {"F1": "accepted_or_near_delta", "default": "near_delta"}


def real_loop(rng, *, instance="adult", draw=0, n=200, pool=POOL, prefix=None, full=FULL, model=TILT, K=12,
              arm=None, max_attempts=24):
    """One real-shaped loop: namespace "real", shadow_R 0, T on a pool of ``pool`` rows, the records' shadow fields
    None and no shadow arrays, as ``harness.loopscore`` writes a real loop's."""
    prefix = realdata.prefix_rows_for(pool, n) if prefix is None else prefix
    spec = make_spec(None, namespace="real", instances=[instance], draws=[draw], n_val=[n], shadow_R=0,
                     prefix_rows=prefix, full_scoring=full, K=K, max_attempts=max_attempts)
    recs, arrays, info = simulate(model, spec, rng, M=pool)
    recs = [{**r, "shadow_ll": None, "shadow_err": None} for r in recs]
    arrays = {a: {k: v for k, v in z.items() if k not in ("sh_ll", "sh_err")} for a, z in arrays.items()}
    if arm is not None:
        spec = with_spec(spec, arm=arm)
    return spec, recs, arrays, info


def second_route(spec: dict, recs: list[dict], arrays: dict, info: dict) -> dict:
    """O′_K and x′ by another route: the incumbent from loop.json's final incumbent (a loop that ends at K), V′ from
    the per-row v2_ll arrays, T from the first M per-row t_ll, M from the spec by PREREG §5.11 directly."""
    pool = arrays[0]["t_ll"].size
    n = spec["n_val"]
    m = min(pool, max(realdata.PREFIX_FLOOR, realdata.PREFIX_PER_N * n))
    M = pool if spec["full_scoring"] == "all" else m
    inc = info["final_incumbent"]
    def e(a):
        return arrays[a]["v2_ll"].astype(np.float64).mean() - arrays[a]["t_ll"][:M].astype(np.float64).mean()

    su = info["sigma0_ll"] / math.sqrt(n)
    return {"incumbent": inc, "M": M, "Op_SU": (e(0) - e(inc)) / su,
            "xp_SU": (arrays[0]["v2_ll"].mean() - recs[0]["T_ll"]) / su}


def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def _read(root: Path, runs=("blk",), **kw) -> dict:
    return vr.read_runs(list(runs), raw_root=root / "raw", committed_root=root / "committed",
                        min_rows=kw.pop("min_rows", FLOOR), **kw)


# the reader -----------------------------------------------------------------------------------------------------------
def test_the_reader_matches_a_second_route_reads_two_t_ll_arrays_and_writes_nothing(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    loops = [real_loop(rng, instance=i, draw=d, n=n) for i in ("adult", "jannis") for d in (0, 1) for n in (200, 2000)]
    write_run(tmp_path, "blk", loops)
    calls = []
    orig = ls.LoopLog.arrays
    monkeypatch.setattr(ls.LoopLog, "arrays", lambda self, a, keys=("t_ll",): calls.append((self.loop_id, a, keys))
                        or orig(self, a, keys))
    before = _snapshot(tmp_path / "raw")
    rd = _read(tmp_path)
    assert _snapshot(tmp_path / "raw") == before
    assert len(rd["loops"]) == 8 and not rd["skipped"] and rd["namespaces"] == ["real"]
    assert all(c[2] == ("t_ll",) for c in calls)
    for lid in {c[0] for c in calls}:
        assert len([c for c in calls if c[0] == lid]) <= 2
    by = {r["loop_id"]: r for r in rd["loops"]}
    for spec, recs, arrays, info in loops:
        r = by[config.LoopSpec.from_json(spec).loop_id]
        want = second_route(spec, recs, arrays, info)
        assert r["incumbent"] == want["incumbent"] and r["M_common"] == want["M"] == POOL == r["pool_rows"]
        assert r["Op_SU"] == pytest.approx(want["Op_SU"], abs=1e-9)
        assert r["xp_SU"] == pytest.approx(want["xp_SU"], abs=1e-9)
        assert r["n_over_M"] == pytest.approx(r["n_val"] / POOL) and r["full_scoring"] == "all"
        assert set(vr.LOOP_FIELDS) <= set(r)
    assert any(r["incumbent"] > 0 for r in rd["loops"])


def test_a_prefix_scored_loop_reads_t_on_prefix_rows(tmp_path, monkeypatch):
    """Covertype's case at a test scale: the pool above m_n, so the loop is prefix-scored and its common rows are
    PREREG §5.11's min(pool, m_n), here 1,500 of 4,000 (m_n lowered by patching realdata's two constants)."""
    monkeypatch.setattr(realdata, "PREFIX_FLOOR", 1500)
    monkeypatch.setattr(realdata, "PREFIX_PER_N", 5)
    rng = np.random.default_rng(2)
    loops = [real_loop(rng, instance="covertype", draw=d, full=PREFIX, model=replace(TILT, prefix_offset=0.05))
             for d in range(3)]
    write_run(tmp_path, "blk", loops)
    rd = _read(tmp_path)
    for (spec, recs, arrays, info), r in zip(loops, sorted(rd["loops"], key=lambda r: r["draw"])):
        assert spec["prefix_rows"] == 1500 and r["M_common"] == 1500 and r["pool_rows"] == POOL
        want = second_route(spec, recs, arrays, info)
        assert want["M"] == 1500 and r["Op_SU"] == pytest.approx(want["Op_SU"], abs=1e-9)
        assert r["full_scoring"] == "accepted_or_near_delta"
    # T on the prefix, not on the whole pool: the prefix offset is in every candidate's T, so O′ is unchanged, but
    # T_0 on the common rows is not index 0's logged T on the whole pool
    r = rd["loops"][0]
    assert r["T0_common"] != pytest.approx(r["T_0"], abs=1e-6)


def test_a_loop_that_accepts_nothing_has_zero_placebo(tmp_path):
    rng = np.random.default_rng(3)
    write_run(tmp_path, "blk", [real_loop(rng, model=replace(EDIT, muT=1.0, sT=0.0))])
    r = _read(tmp_path)["loops"][0]
    assert r["incumbent"] == 0 and r["Op_SU"] == 0.0


# the loop filter ------------------------------------------------------------------------------------------------------
def test_gated_and_other_arms_are_left_out_and_listed(tmp_path):
    rng = np.random.default_rng(4)
    f1 = real_loop(rng, draw=0)
    gated = [real_loop(rng, draw=0, arm=a) for a in ("F1-fresh-seed", "F1-train-cv")]
    f3 = real_loop(rng, draw=1, arm="F3")
    write_run(tmp_path, "blk", [f1, *gated, f3])
    rd = _read(tmp_path)
    assert [r["arm"] for r in rd["loops"]] == ["F1"]
    whys = sorted(s["why"] for s in rd["skipped"])
    assert whys == sorted(f"arm {a}: only F1 is read (gated and other arms never)"
                          for a in ("F1-fresh-seed", "F1-train-cv", "F3"))


def test_scm_loops_are_refused(tmp_path):
    rng = np.random.default_rng(5)
    scm = make_spec(None, draws=[0])  # namespace "pilot", shadow sets
    write_run(tmp_path, "scm", [(scm, *simulate(TILT, scm, rng))])
    with pytest.raises(vr.Refused, match="not real ones"):
        _read(tmp_path, runs=("scm",))
    run = ls.load_run("scm", tmp_path / "raw", tmp_path / "committed")
    with pytest.raises(vr.Refused, match="not a real one"):
        vr.loop_values(run.loops[0])


def test_two_f1_loops_on_one_set_are_refused_unless_the_replaced_one_is_listed(tmp_path):
    """A rerun after a bug (the amendment's entry 30) runs under a new run id on the same V′ set: both runs together
    are refused until the replaced loop is on the exclusion list; a listed loop that is not there is refused."""
    rng = np.random.default_rng(6)
    first, other = real_loop(rng, draw=0), real_loop(rng, draw=1)
    rerun = real_loop(rng, draw=0)
    write_run(tmp_path, "blk", [first, other])
    write_run(tmp_path, "rerun", [rerun])
    with pytest.raises(vr.Refused, match="exclusion list"):
        _read(tmp_path, runs=("blk", "rerun"))
    lid = config.LoopSpec.from_json(first[0]).loop_id
    rd = _read(tmp_path, runs=("blk", "rerun"), exclude=[("blk", lid)])
    assert len(rd["loops"]) == 2 and rd["excluded"] == [f"blk/{lid}"]
    assert {(r["run_id"], r["draw"]) for r in rd["loops"]} == {("blk", 1), ("rerun", 0)}
    assert rd["skipped"] == [{"run_id": "blk", "loop_id": lid, "why": "on the exclusion list"}]
    with pytest.raises(vr.Refused, match="not among"):
        _read(tmp_path, runs=("blk", "rerun"), exclude=[("blk", lid), ("blk", "no-such-loop")])
    f = tmp_path / "excl.txt"
    f.write_text(f"# replaced by the rerun\nblk/{lid}\n\n", encoding="utf-8")
    assert vr.read_exclusions(f) == [("blk", lid)]
    f.write_text(lid + "\n", encoding="utf-8")
    with pytest.raises(vr.Refused, match="run_id/loop_id"):
        vr.read_exclusions(f)


# the row checks -------------------------------------------------------------------------------------------------------
def test_the_row_checks_refuse(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    spec, recs, arrays, info = real_loop(rng)
    cases = {
        "shadow": (with_spec(spec, shadow_R=1), "shadow_R is 1"),
        "prefix": (with_spec(spec, prefix_rows=POOL - 1), "not PREREG §5.11's"),
    }
    for run, (s, msg) in cases.items():
        write_run(tmp_path, run, [(s, recs, arrays, info)])
        with pytest.raises(vr.Refused, match=msg):
            _read(tmp_path, runs=(run,))
    write_run(tmp_path, "ok", [(spec, recs, arrays, info)])
    with pytest.raises(vr.Refused, match="below the pool's floor of 5000"):
        _read(tmp_path, runs=("ok",), min_rows=5000)
    assert vr.MIN_COMMON_ROWS == 35_000
    with pytest.raises(vr.Refused, match="floor of 35000"):  # the default floor: no real pool is this small
        vr.read_runs(["ok"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    # a prefix-scored loop whose prefix is the whole pool has no stage B
    ps = with_spec(spec, full_scoring="accepted_or_near_delta")
    write_run(tmp_path, "nostageb", [(ps, recs, arrays, info)])
    with pytest.raises(vr.Refused, match="do not fit"):
        _read(tmp_path, runs=("nostageb",))
    # an incumbent whose arrays hold fewer rows than the common rows
    inc = info["final_incumbent"]
    assert inc > 0
    short = {**arrays, inc: {**arrays[inc], "t_ll": arrays[inc]["t_ll"][:100]}}
    write_run(tmp_path, "short", [(spec, recs, short, info)])
    with pytest.raises(vr.Refused, match="fewer than its 4000 common rows"):
        _read(tmp_path, runs=("short",))


# the statistics -------------------------------------------------------------------------------------------------------
def _row(iid, d, n, op, xp, *, label="luna", ns="real", truncated=False, run="blk"):
    su = SIG / math.sqrt(n)
    return {"run_id": run, "loop_id": f"{iid}-d{d}-n{n}-{label}", "namespace": ns, "instance_id": iid, "draw": d,
            "n_val": n, "arm": "F1", "disclosure": "D1", "loop_K": 100, "proposer_label": label,
            "index0_kind": "starter", "machine": "h285", "truncated": truncated, "su": su, "V2_0": 0.4 + xp * su,
            "T_0": 0.4, "Op_SU": float(op), "xp_SU": float(xp), "prereg_version": None, "pool_rows": 40_000,
            "M_common": 40_000, "n_over_M": n / 40_000, "full_scoring": "all"}


DATASETS = ("adult", "covertype", "electricity", "higgs", "jannis", "miniboone")


def _grid(rng, *, D=10, ns=(200,), beta=0.0, inst_sd=0.0, mu=0.0):
    rows = []
    for i in DATASETS:
        u = inst_sd * rng.normal()
        for d in range(D):
            x = float(rng.normal())
            for n in ns:
                rows.append(_row(i, d, n, mu + u + beta * x + rng.normal(), x))
    return rows


def _ref_two_stage_se(v_by_unit: list[tuple[str, float]], B: int, parts: tuple) -> float:
    """An independent loop of the documented draw: SeedSequence([20261016, crc32 of each part]); per replicate the
    datasets (first-seen order) with replacement, then the units of each drawn dataset with replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(p.encode()) for p in parts)]))
    groups: OrderedDict = OrderedDict()
    for j, (inst, _) in enumerate(v_by_unit):
        groups.setdefault(inst, []).append(j)
    gl = [np.asarray(g) for g in groups.values()]
    v = np.array([x for _, x in v_by_unit])
    reps = []
    for _ in range(B):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in picks])
        reps.append(v[idx].mean())
    return float(np.std(reps, ddof=1))


def test_the_bootstrap_is_two_stage_with_the_real_seed_string():
    rows = _grid(np.random.default_rng(11), inst_sd=0.7)
    B = 2000
    out = vr.analyse(vp.set_units(rows), B=B)[200]
    x = out["arms"]["F1/D1/K100/luna"]
    sets = sorted(rows, key=lambda r: (r["instance_id"], r["draw"]))
    want = _ref_two_stage_se([(r["instance_id"], r["Op_SU"]) for r in sets], B, ("vprime-real", "n200"))
    assert x["se"] == pytest.approx(want, rel=1e-9) and x["B"] == B and (x["sets"], x["instances"]) == (60, 6)
    assert out["seed_string"] == "20261016/vprime-real/n200"
    assert x["mean"] == pytest.approx(np.mean([r["Op_SU"] for r in rows]))
    assert x["z"] == pytest.approx(x["mean"] / x["se"]) and x["flag"] == (abs(x["z"]) > 3)
    assert x["mdd_here"] == pytest.approx(vr.MDD_MULT * x["se"])
    # another n's sets never enter n's draw
    both = vr.analyse(vp.set_units(rows + _grid(np.random.default_rng(12), ns=(2000,))), B=B)
    assert both[200]["arms"] == out["arms"] and both[2000]["seed_string"] == "20261016/vprime-real/n2000"


def test_the_two_stage_se_is_conservative_under_the_null_and_blind_to_a_one_dataset_shift():
    """At 6 datasets x 10 sets through the module's own draw (n = 200's): under the null (every dataset at 0) the
    two-stage SE is about √(5/6 + 9/10) ≈ 1.32 times the mean's true SE, so the flag is conservative there, and the
    one-stage SE is about right; a shift confined to one dataset raises the SE with the mean and is never flagged,
    while that dataset's plain mean and SE show it (module docstring, "Readings per n" and "Per dataset")."""
    inst = [i for i in DATASETS for _ in range(10)]
    W = inf.stream_weights(inst, vr.BOOTSTRAP, vr.seed_parts(200))
    rng = np.random.default_rng(19)
    R, true = 300, 1 / math.sqrt(60)
    null = [vr.describe(rng.normal(size=60), W, inst) for _ in range(R)]
    assert 1.2 < np.mean([x["se"] for x in null]) / true < 1.42
    assert 0.93 < np.mean([x["se_sets_one_stage"] for x in null]) / true < 1.07
    assert sum(x["flag"] for x in null) <= 3 and np.std([x["z"] for x in null]) < 0.9
    shifted, plain_z = [], []
    for _ in range(R):
        v = rng.normal(size=60)
        v[:10] += 3.0  # every set of the first dataset
        shifted.append(vr.describe(v, W, inst))
        m = ls.mean_se(v[:10].tolist())
        plain_z.append(m["mean"] / m["se"])
    assert not any(x["flag"] for x in shifted) and np.median(plain_z) > 7


def test_the_per_dataset_reading_and_the_design_coverage():
    rows = _grid(np.random.default_rng(18), ns=(200, 2000))
    rows = [r for r in rows if (r["instance_id"], r["draw"], r["n_val"]) != ("jannis", 7, 2000)]
    rows.append(_row("bank-marketing", 0, 200, 0.1, 0.2))  # the spare: not in the design
    rep = vr.report({"loops": rows}, B=200)
    arm = "F1/D1/K100/luna"
    x = rep["by_n"][2000]["arms"][arm]
    assert list(x["by_dataset"]) == list(DATASETS)
    for i in DATASETS:
        vals = [r["Op_SU"] for r in rows if r["instance_id"] == i and r["n_val"] == 2000]
        m = x["by_dataset"][i]
        assert m["n"] == len(vals) and m["mean"] == pytest.approx(np.mean(vals))
        assert m["se"] == pytest.approx(np.std(vals, ddof=1) / math.sqrt(len(vals)))
        assert not {"z", "flag"} & set(m)
    assert rep["by_n"][200]["arms"][arm]["by_dataset"]["bank-marketing"]["se"] is None  # one set: no SE
    c = rep["coverage"][arm]
    got = {(s["instance_id"], s["n_val"]): s["sets"] for s in c["sets"]}
    assert c["of"] == 10 and len(got) == 12
    assert got[("jannis", 2000)] == 9 and all(v == 10 for k, v in got.items() if k != ("jannis", 2000))
    assert c["missing"] == ["jannis d7 n2000"] and c["outside_design"] == ["bank-marketing d0 n200"]
    no_higgs = vr.coverage(vp.set_units([r for r in rows if r["instance_id"] != "higgs"]))[arm]
    assert len(no_higgs["missing"]) == 21 and sum(m.startswith("higgs ") for m in no_higgs["missing"]) == 20
    rd = {"run_ids": ["blk"], "namespaces": ["real"], "skipped": [], "excluded": [], "not_started": {"blk": 0},
          "loops": rows}
    md = vr.render(rd, rep, run_id="t", command="c")
    assert f"| {arm} | jannis | 10 of 10 | 9 of 10 |" in md
    assert "**1 design cell missing**: jannis d7 n2000." in md and "bank-marketing d0 n200" in md
    assert "## Per dataset (SU; descriptive: no flag, no test)" in md
    j = x["by_dataset"]["jannis"]
    assert f"| {arm} | 2000 | jannis | 9 | {vp._pm(j['mean'], j['se'])} |" in md


def test_the_mdd_is_at_six_by_ten():
    """At 6 datasets x 10 V′ sets: SE = sqrt(sd_b² / 6 + sd_w² / 60); MDD = (z_0.975 + z_0.80) SE, t on 5 df."""
    g = {"i1": [0.0, 2.0], "i2": [1.0, 3.0], "i3": [5.0, 7.0]}  # sd_w² = 2, sd_b² = 6 (one-way ANOVA)
    v = [x for vs in g.values() for x in vs]
    inst = [i for i, vs in g.items() for _ in vs]
    d = vr.describe(v, np.ones((10, len(v))), inst)["design"]
    se = math.sqrt(6 / 6 + 2 / 60)
    assert d["point"]["se"] == pytest.approx(se)
    assert d["point"]["mdd"]["z"] == pytest.approx((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se)
    assert d["point"]["mdd"]["t"] == pytest.approx((stats.t.ppf(0.975, 5) + stats.t.ppf(0.80, 5)) * se)


def test_one_v_set_has_no_se_flag_or_mdd():
    out = vr.analyse(vp.set_units([_row("adult", 0, 200, 0.3, 0.1)]), B=500)[200]
    x = out["arms"]["F1/D1/K100/luna"]
    assert (x["se"], x["z"], x["flag"], x["ci95"], x["mdd_here"]) == (None, None, None, None, None)
    assert x["mean"] == 0.3


def test_the_adjusted_reading_is_row_79s_estimator():
    rows = _grid(np.random.default_rng(13), beta=0.6)
    out = vr.analyse(vp.set_units(rows), B=400)[200]
    adj = out["adjusted"]
    X = np.array([[r["xp_SU"], 1.0] for r in rows])
    coef = np.linalg.lstsq(X, np.array([r["Op_SU"] for r in rows]), rcond=None)[0]
    assert adj["beta"]["mean"] == pytest.approx(coef[0], abs=1e-12) and adj["unadjusted_only"] == []
    a = adj["arms"]["F1/D1/K100/luna"]
    assert a["adjusted"]["mean"] == pytest.approx(a["unadjusted"]["mean"] - coef[0] * a["mean_xp"])
    assert a["unadjusted"]["se"] == pytest.approx(out["arms"]["F1/D1/K100/luna"]["se"], rel=1e-9)  # n's draw


def test_the_pooled_reading_takes_the_dataset_draw_cell():
    rows = _grid(np.random.default_rng(14), ns=(200, 2000), inst_sd=0.5)
    rows = [r for r in rows if not (r["instance_id"] == "adult" and r["draw"] == 0 and r["n_val"] == 2000)]
    B = 1500
    p = vr.pooled(vp.set_units(rows), B=B)
    x = p["arms"]["F1/D1/K100/luna"]
    cells: dict = {}
    for r in rows:
        cells.setdefault((r["instance_id"], r["draw"]), []).append(r["Op_SU"])
    vals = [(k[0], float(np.mean(v))) for k, v in sorted(cells.items())]
    assert (x["cells"], x["cells_with_every_n"], x["n_vals"], x["loops"]) == (60, 59, [200, 2000], 119)
    assert x["mean"] == pytest.approx(np.mean([v for _, v in vals]))
    assert x["se"] == pytest.approx(_ref_two_stage_se(vals, B, ("vprime-real", "pooled")), rel=1e-9)
    assert p["seed_string"] == "20261016/vprime-real/pooled"


def test_truncated_loops_are_read_again_without_them():
    rows = _grid(np.random.default_rng(15), D=3)
    rows[0]["truncated"] = True
    rep = vr.report({"loops": rows}, B=100)
    assert rep["without_truncated"]["loops_left_out"] == [rows[0]["loop_id"]]
    assert rep["by_n"][200]["arms"]["F1/D1/K100/luna"]["sets"] == 18
    assert rep["without_truncated"]["by_n"][200]["arms"]["F1/D1/K100/luna"]["sets"] == 17
    assert vr.report({"loops": rows[1:]}, B=100)["without_truncated"] is None


def test_the_placebo_is_centred_at_zero_where_v_is_selected_on(tmp_path):
    """Loops that select on V and tilt V downwards (TILT): their V optimism is large, while V′, never used for
    selection, gives a placebo within its noise of 0."""
    rng = np.random.default_rng(16)
    loops = [real_loop(rng, instance=i, draw=d, K=20, max_attempts=40) for i in DATASETS for d in range(5)]
    write_run(tmp_path, "blk", loops)
    rd = _read(tmp_path)
    x = vr.analyse(vp.set_units(rd["loops"]), B=1000)[200]["arms"]["F1/D1/K20/fake"]
    assert x["sets"] == 30 and abs(x["mean"]) < 3 * x["se"]
    opt = []
    for spec, recs, arrays, info in loops:
        inc, su = info["final_incumbent"], info["sigma0_ll"] / math.sqrt(spec["n_val"])
        v = lambda a, key: arrays[a][key].astype(np.float64).mean()  # noqa: E731
        opt.append(((v(0, "v_ll") - v(0, "t_ll")) - (v(inc, "v_ll") - v(inc, "t_ll"))) / su)
    assert np.mean(opt) > 5 * x["se"] and np.mean(opt) > 1.0


# the seed strings and the CLI -----------------------------------------------------------------------------------------
def test_the_seed_strings_are_used_nowhere_else_and_the_scm_ones_not_here():
    root = Path(vr.__file__).resolve().parents[1]
    users = [p.relative_to(root).as_posix() for d in ("analysis", "gates", "controls", "harness", "real", "bottomless")
             for p in (root / d).rglob("*.py") if "vprime-real" in p.read_text(encoding="utf-8")]
    # analysis/rederive/vprime.py re-derives this same reading blind, so it must use the same seed strings
    assert sorted(users) == ["analysis/rederive/vprime.py", "analysis/vprime_real.py"]
    assert "vprime-placebo" not in Path(vr.__file__).read_text(encoding="utf-8")


def test_the_cli_writes_meta_and_summary_and_refuses_scm(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(vr, "MIN_COMMON_ROWS", FLOOR)
    rng = np.random.default_rng(17)
    write_run(tmp_path, "blk", [real_loop(rng, instance=i, draw=d, n=n) for i in ("adult", "higgs") for d in (0, 1)
                                for n in (200, 2000)] + [real_loop(rng, draw=2, arm="F1-train-cv")])
    out = tmp_path / "out"
    before = _snapshot(tmp_path / "raw")
    args = ["--run-id", "vprime-real-test", "--loops-run", "blk", "--raw-root", str(tmp_path / "raw"),
            "--committed-root", str(tmp_path / "committed"), "--out", str(out)]
    assert vr.main(args) == 0
    assert _snapshot(tmp_path / "raw") == before
    assert {p.name for p in out.iterdir()} == {"meta.json", "summary.md", "summary.json", "loops.jsonl"}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["bootstrap"]["seed_strings"] == {"200": "20261016/vprime-real/n200",
                                                  "2000": "20261016/vprime-real/n2000"}
    assert meta["bootstrap"]["pooled_seed_string"] == "20261016/vprime-real/pooled"
    assert meta["mdd"]["design"] == {"datasets": 6, "sets_per_dataset": 10} and meta["arm"] == "F1"
    assert meta["loops_used"] == 8 and [s["why"] for s in meta["loops_left_out"]] == [
        "arm F1-train-cv: only F1 is read (gated and other arms never)"]
    assert meta["paid_calls"] == 0 and meta["namespaces"] == ["real"]
    (arm,) = meta["arms"]
    assert meta["science_hashes"] == {arm: ["sci-test"]} and meta["design_cells_missing"] == {arm: 120 - 8}
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert len(summ["coverage"][arm]["missing"]) == 112 and summ["coverage"][arm]["outside_design"] == []
    md = (out / "summary.md").read_text(encoding="utf-8")
    for s in ("## The placebo per arm and n (SU; the primary readings, descriptive)", "**The unit is the V′ set**",
              "## Coverage of the design (V′ sets read of 10 per dataset and n)", "**The input** is every M3 run",
              "## Per dataset (SU; descriptive: no flag, no test)", "one-stage SE",
              "## Second reading", "## Pooled over n", "## Per V′ set", "## Loops left out",
              "## What this does not show", "A shift confined to one dataset", "Loops that are not done"):
        assert s in md
    assert f"| {arm} | adult | 2 of 10 | 2 of 10 |" in md and f"| {arm} | covertype | 0 of 10 | 0 of 10 |" in md
    lines = [json.loads(x) for x in (out / "loops.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 8 and all(set(vr.LOOP_FIELDS) <= set(x) for x in lines)
    scm = make_spec(None, draws=[0])
    write_run(tmp_path, "scm", [(scm, *simulate(TILT, scm, rng))])
    assert vr.main(args[:3] + ["scm"] + args[4:]) == 2 and "refused" in capsys.readouterr().err
