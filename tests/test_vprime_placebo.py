"""analysis/vprime_placebo.py (PREREG freeze list rows 38 and 78): the V′ set as the unit (loops sharing a set count
once), the two-stage bootstrap (instances, then V′ sets) and its seed string, the MDD formula, the descriptive flag,
the reading adjusted for the index-0 candidate's own V′ excess, G1's aggregation, the refusals, the raw-record reader
(against loop_replay, read-only, two arrays per loop) and the CLI's files. Synthetic inputs only."""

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
from analysis import loop_replay as lr
from analysis import loop_summary as ls
from analysis import vprime_placebo as vp
from harness import rules
from synthetic_logs import EDIT, SEEDSWAP, TILT, make_spec, simulate, write_loop, write_run

SIG = 0.5
C5 = {"label": "c5", "kind": "c5", "params": {"mix": "default"}}
C2 = {"label": "c2", "kind": "c2"}


def _row(iid, d, n, label, op, xp, *, run="syn", ns="pilot", index0="starter", truncated=False, loop_id=None,
         V2_0=None, T_0=0.4, machine="n100"):
    su = SIG / math.sqrt(n)
    return {"run_id": run, "loop_id": loop_id or f"{ns}-{iid}-d{d}-n{n}-{label}", "namespace": ns,
            "instance_id": iid, "draw": d, "n_val": n, "arm": "F1", "disclosure": "D1", "loop_K": 100,
            "proposer_label": label, "index0_kind": index0, "machine": machine, "truncated": truncated, "su": su,
            "V2_0": T_0 + xp * su if V2_0 is None else V2_0, "T_0": T_0, "Op_SU": float(op), "xp_SU": float(xp),
            "prereg_version": None}


def _grid(rng, *, I=4, D=2, n=200, arms=(("luna", 0.0),), beta=0.0, inst_sd=0.0, noise=1.0, c2=None):
    """Per-loop rows: every arm on every (instance, draw) V′ set at n; x′ shared by the starter arms of a set."""
    rows = []
    for i in range(I):
        u = inst_sd * rng.normal()
        for d in range(D):
            x = float(rng.normal())
            for label, mu in arms:
                rows.append(_row(f"i{i}", d, n, label, mu + u + beta * x + noise * rng.normal(), x))
            if c2 is not None:
                xc = float(rng.normal())
                rows.append(_row(f"i{i}", d, n, "c2", c2 + beta * xc + noise * rng.normal(), xc, index0="c2-base"))
    return rows


def _ref_two_stage_se(v_by_set: list[tuple[str, float]], B: int, parts: tuple) -> float:
    """An independent plain loop of the documented draw: SeedSequence([20261016, crc32 of each part]); per replicate
    the instances (first-seen order) with replacement, then the sets of each drawn instance with replacement."""
    rng = np.random.default_rng(np.random.SeedSequence([20261016, *(zlib.crc32(p.encode()) for p in parts)]))
    groups: OrderedDict = OrderedDict()
    for j, (inst, _) in enumerate(v_by_set):
        groups.setdefault(inst, []).append(j)
    gl = [np.asarray(g) for g in groups.values()]
    v = np.array([x for _, x in v_by_set])
    reps = []
    for _ in range(B):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        idx = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in picks])
        reps.append(v[idx].mean())
    return float(np.std(reps, ddof=1))


# the unit: the V′ set -------------------------------------------------------------------------------------------------
def test_loops_sharing_a_v_set_count_once():
    """Two arms on the same 8 V′ sets that move together (G1's finding): the all-arms reading has 8 units, not 16
    loops, and the same SE as either arm; a second loop of one arm on a set is averaged into that set."""
    rng = np.random.default_rng(1)
    a = _grid(rng, arms=(("luna", 0.3),))
    b = [{**r, "proposer_label": "c3r", "loop_id": r["loop_id"] + "-c3r"} for r in a]
    out = vp.analyse(vp.set_units(a + b), B=2000)[200]
    al, lu = out["all_arms"], out["arms"]["F1/D1/K100/luna"]
    assert (al["sets"], al["loops"], lu["sets"]) == (8, 16, 8)
    assert al["mean"] == pytest.approx(lu["mean"]) and al["se"] == pytest.approx(lu["se"], rel=1e-12)
    # 16 loops counted as independent would give a smaller SE
    assert ls.mean_se([r["Op_SU"] for r in a + b])["se"] < 0.8 * ls.mean_se([r["Op_SU"] for r in a])["se"]
    # a replicate loop of luna on one set (another run): the set counts once, at the mean of its two loops
    extra = {**a[0], "run_id": "rerun", "Op_SU": a[0]["Op_SU"] + 2.0}
    units = vp.set_units(a + [extra])
    u0 = [u for u in units if (u["instance_id"], u["draw"]) == (a[0]["instance_id"], a[0]["draw"])]
    assert len(units) == 8 and len(u0) == 1 and u0[0]["loops"] == 2
    assert u0[0]["Op_SU"] == pytest.approx(a[0]["Op_SU"] + 1.0)
    out2 = vp.analyse(units, B=200)[200]["arms"]["F1/D1/K100/luna"]
    assert (out2["sets"], out2["loops"], out2["sets_with_several_loops"]) == (8, 9, 1)
    assert out2["mean"] == pytest.approx(np.mean([u["Op_SU"] for u in units]))


def test_all_arms_is_one_value_per_set():
    rng = np.random.default_rng(2)
    rows = _grid(rng, arms=(("luna", 0.0), ("c3r", 1.0)), I=3, D=2)
    rows = [r for r in rows if not (r["proposer_label"] == "c3r" and r["instance_id"] == "i2")]  # c3r covers 4 sets
    out = vp.analyse(vp.set_units(rows), B=200)[200]
    per_set: dict = {}
    for r in rows:
        per_set.setdefault((r["instance_id"], r["draw"]), []).append(r["Op_SU"])
    assert out["all_arms"]["sets"] == 6 and out["all_arms"]["arms_per_set"] == {2: 4, 1: 2}
    assert out["all_arms"]["mean"] == pytest.approx(np.mean([np.mean(v) for v in per_set.values()]))
    assert out["arms"]["F1/D1/K100/c3r"]["sets"] == 4


# the two-stage bootstrap ----------------------------------------------------------------------------------------------
def test_the_bootstrap_is_two_stage_with_its_own_seed_string():
    rng = np.random.default_rng(3)
    rows = _grid(rng, I=5, D=3, inst_sd=1.0)
    units = vp.set_units(rows)
    B = 3000
    got = vp.analyse(units, B=B)[200]["arms"]["F1/D1/K100/luna"]
    sets = sorted(units, key=lambda u: (u["instance_id"], u["draw"]))
    want = _ref_two_stage_se([(u["instance_id"], u["Op_SU"]) for u in sets], B, ("vprime-placebo", "n200"))
    assert got["se"] == pytest.approx(want, rel=1e-9) and got["B"] == B
    assert vp.seed_string(vp.seed_parts(200)) == "20261016/vprime-placebo/n200"
    # another seed string gives other replicates
    assert _ref_two_stage_se([(u["instance_id"], u["Op_SU"]) for u in sets], B, ("inference", "mean")) != want


def test_instances_are_resampled_first():
    """Sets within an instance identical (an instance effect only): resampling sets within an instance changes
    nothing, so the SE is the instances' bootstrap SE, about sqrt(5) times the one-stage SE over 30 sets."""
    rng = np.random.default_rng(4)
    rows = []
    for i in range(6):
        u = float(rng.normal())
        rows += [_row(f"i{i}", d, 200, "luna", u, float(rng.normal())) for d in range(5)]
    got = vp.analyse(vp.set_units(rows), B=10_000)[200]["arms"]["F1/D1/K100/luna"]
    means = np.array([rows[5 * i]["Op_SU"] for i in range(6)])
    inst_se = math.sqrt(means.var(ddof=0) / 6)  # the bootstrap SE of a mean of 6 resampled values
    assert got["se"] == pytest.approx(inst_se, rel=0.05)
    assert got["se"] > 1.8 * got["se_sets_one_stage"]


def test_one_draw_per_n_shared_by_every_arm():
    """Arms on the same sets get the same multiplicities (an arm shifted by c has its interval shifted by c), and
    another n's sets never enter an n's draw."""
    rng = np.random.default_rng(5)
    a = _grid(rng, I=4, D=3)
    b = [{**r, "proposer_label": "c5", "loop_id": r["loop_id"] + "-c5", "Op_SU": r["Op_SU"] + 0.7} for r in a]
    out = vp.analyse(vp.set_units(a + b), B=1000)[200]["arms"]
    x, y = out["F1/D1/K100/luna"], out["F1/D1/K100/c5"]
    assert y["se"] == pytest.approx(x["se"], rel=1e-12)
    assert np.allclose(np.array(y["ci95"]) - np.array(x["ci95"]), 0.7)
    other_n = _grid(np.random.default_rng(6), I=4, D=3, n=2000)
    both = vp.analyse(vp.set_units(a + other_n), B=1000)
    alone = vp.analyse(vp.set_units(a), B=1000)
    assert both[200]["arms"]["F1/D1/K100/luna"] == alone[200]["arms"]["F1/D1/K100/luna"]
    assert both[2000]["seed_string"] == "20261016/vprime-placebo/n2000"


def test_each_arm_resamples_its_own_sets_under_uneven_coverage():
    """An arm on a subset of the sets (as the K = 300 and second-proposer subsets will be) gets its own two-stage
    bootstrap over its own sets; an arm on every set and the all-arms reading resample every set."""
    rng = np.random.default_rng(31)
    rows = _grid(rng, I=4, D=3, arms=(("luna", 0.2), ("c3r", 0.5)), inst_sd=0.5)
    rows = [r for r in rows if r["proposer_label"] == "luna" or r["instance_id"] in ("i0", "i1")]
    B = 2000
    out = vp.analyse(vp.set_units(rows), B=B)[200]
    parts = ("vprime-placebo", "n200")

    def ref(label):
        rs = sorted((r for r in rows if r["proposer_label"] == label), key=lambda r: (r["instance_id"], r["draw"]))
        return _ref_two_stage_se([(r["instance_id"], r["Op_SU"]) for r in rs], B, parts)

    c3r, luna = out["arms"]["F1/D1/K100/c3r"], out["arms"]["F1/D1/K100/luna"]
    assert (c3r["sets"], c3r["instances"], c3r["covers_every_set"], c3r["undefined"]) == (6, 2, False, 0)
    assert c3r["se"] == pytest.approx(ref("c3r"), rel=1e-9) and luna["se"] == pytest.approx(ref("luna"), rel=1e-9)
    per_set: dict = {}
    for r in sorted(rows, key=lambda r: (r["instance_id"], r["draw"])):
        per_set.setdefault((r["instance_id"], r["draw"]), []).append(r["Op_SU"])
    want = _ref_two_stage_se([(k[0], float(np.mean(v))) for k, v in per_set.items()], B, parts)
    assert out["all_arms"]["se"] == pytest.approx(want, rel=1e-9)
    # the adjusted reading's joint draw: replicates that draw none of c3r's 2 instances are left out and counted
    assert out["adjusted"]["arms"]["F1/D1/K100/c3r"]["unadjusted"]["undefined"] > 0


def test_arms_pooling_machines_are_flagged_not_refused():
    rows = _grid(np.random.default_rng(32), I=3, D=2)
    rows[0]["machine"] = "h285"
    out = vp.analyse(vp.set_units(rows), B=50)
    assert out[200]["arms"]["F1/D1/K100/luna"]["machines"] == ["h285", "n100"]
    assert vp.mixed_machines(out) == ["F1/D1/K100/luna at n = 200 (h285, n100)"]
    assert vp.mixed_machines(vp.analyse(vp.set_units(rows[1:]), B=50)) == []


def test_the_seed_string_is_used_nowhere_else():
    root = Path(vp.__file__).resolve().parents[1]
    users = [p.relative_to(root).as_posix() for d in ("analysis", "gates", "controls", "harness", "real", "bottomless")
             for p in (root / d).rglob("*.py") if "vprime-placebo" in p.read_text(encoding="utf-8")]
    # analysis/rederive/vprime.py re-derives this same reading blind, so it must use the same seed string
    assert sorted(users) == ["analysis/rederive/vprime.py", "analysis/vprime_placebo.py"]


# the MDD and the flag -------------------------------------------------------------------------------------------------
def test_the_mdd_formula_by_hand():
    """One-way ANOVA on {i1: 0, 2; i2: 1, 3; i3: 5, 7}: MSW = 2, MSB = 14, n0 = 2, so sd_w² = 2 and sd_b² = 6;
    at 12 x 10 the SE is sqrt(6 / 12 + 2 / 120), and the MDD is (z_0.975 + z_0.80) SE (t: on 11 df)."""
    d = vp.design_mdd({"i1": [0.0, 2.0], "i2": [1.0, 3.0], "i3": [5.0, 7.0]})
    assert d["sd_within"] == pytest.approx(math.sqrt(2)) and d["sd_between"] == pytest.approx(math.sqrt(6))
    se = math.sqrt(6 / 12 + 2 / 120)
    assert d["point"]["se"] == pytest.approx(se)
    assert d["point"]["mdd"]["z"] == pytest.approx((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * se)
    assert d["point"]["mdd"]["z"] == pytest.approx(2.0137, abs=1e-4)
    assert d["point"]["mdd"]["t"] == pytest.approx((stats.t.ppf(0.975, 11) + stats.t.ppf(0.80, 11)) * se)
    assert d["pessimistic"]["se"] > d["point"]["se"] and d["instance_term_estimated"]
    one = vp.design_mdd({"i1": [0.0, 2.0, 4.0]})
    assert not one["instance_term_estimated"] and one["point"]["se"] == pytest.approx(2 / math.sqrt(120))
    x = vp.analyse(vp.set_units(_grid(np.random.default_rng(7))), B=500)[200]["arms"]["F1/D1/K100/luna"]
    assert x["mdd_here"] == pytest.approx(2.8015852 * x["se"], rel=1e-6)


@pytest.mark.parametrize("B", [500, 2000])
@pytest.mark.parametrize("value", [0.1, 0.4, 1.3])
def test_one_v_set_has_no_se_z_flag_or_mdd(value, B):
    """One V′ set: the replicates are that value up to rounding (an SD near 1e-17, not 0), which must not read as an
    SE: no SE, z, flag, interval or MDD here, for the arm, the all-arms and the adjusted readings."""
    out = vp.analyse(vp.set_units([_row("i0", 0, 200, "luna", value, 0.2)]), B=B)[200]
    for x in (out["arms"]["F1/D1/K100/luna"], out["all_arms"], out["adjusted"]["arms"]["F1/D1/K100/luna"]["adjusted"],
              out["adjusted"]["arms"]["F1/D1/K100/luna"]["unadjusted"]):
        assert (x["se"], x["z"], x["flag"], x["ci95"]) == (None, None, None, None), x
    assert out["arms"]["F1/D1/K100/luna"]["mdd_here"] is None and out["arms"]["F1/D1/K100/luna"]["mean"] == value
    # several sets with one value: replicates that do not vary are no spread either
    same = [_row(f"i{i}", d, 200, "luna", value, 0.1 * i + d) for i in range(3) for d in range(2)]
    x = vp.analyse(vp.set_units(same), B=B)[200]["arms"]["F1/D1/K100/luna"]
    assert (x["se"], x["z"], x["flag"], x["mdd_here"]) == (None, None, None, None)
    assert vp.boot_se(np.full(B, value) + 1e-17, 2, value) is None and vp.boot_se(np.array([0.0, 1.0]), 1, 1.0) is None


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_flag_is_two_sided_at_three(sign):
    """Shifting every set by c shifts every replicate by c and keeps the SE: z = c / SE just above 3 flags and just
    below does not, on both sides."""
    base = _grid(np.random.default_rng(34), I=5, D=2)
    m = np.mean([r["Op_SU"] for r in base])
    se = vp.analyse(vp.set_units(base), B=1000)[200]["arms"]["F1/D1/K100/luna"]["se"]
    for k, want in ((3.02, True), (2.98, False)):
        rows = [{**r, "Op_SU": r["Op_SU"] - m + sign * k * se} for r in base]
        x = vp.analyse(vp.set_units(rows), B=1000)[200]["arms"]["F1/D1/K100/luna"]
        assert x["se"] == pytest.approx(se, rel=1e-9) and x["z"] == pytest.approx(sign * k, rel=1e-6)
        assert x["flag"] is want


def test_the_flag_power_at_the_mdd():
    """The flag (|z| > 3) catches an effect of the MDD's size (2.80 SE) less than 80% of the time: about 42%."""
    assert vp.FLAG_POWER_AT_MDD == pytest.approx(stats.norm.sf(3 - 2.8015852), abs=1e-6)
    assert 0.40 < vp.FLAG_POWER_AT_MDD < 0.45


def test_adjusted_by_n_checks_w_and_a_constant_covariate():
    rows = vp.set_units(_grid(np.random.default_rng(35), I=3, D=2, arms=(("luna", 0.0), ("c3r", 0.0))))
    with pytest.raises(ValueError, match="multiplicities"):
        inf.adjusted_by_n(rows, np.ones((5, len(rows) - 1)), value="Op_SU", covariate="xp_SU")
    flat = [{**u, "xp_SU": 0.3} for u in rows]  # x′ does not vary: β̂ has no value, whatever rounding gives
    W = np.random.default_rng(36).integers(0, 3, (200, len(flat))).astype(float)
    by = inf.adjusted_by_n(flat, W, value="Op_SU", covariate="xp_SU")[200]
    assert by["beta"].point is None and np.isnan(by["beta"].reps).all()


def test_the_flag_is_descriptive_and_never_excludes():
    rng = np.random.default_rng(8)
    rows = _grid(rng, I=5, D=2, arms=(("luna", 3.0), ("c3r", 0.0)), noise=0.3)
    out = vp.analyse(vp.set_units(rows), B=2000)[200]
    hi, lo = out["arms"]["F1/D1/K100/luna"], out["arms"]["F1/D1/K100/c3r"]
    assert hi["flag"] and hi["z"] == pytest.approx(hi["mean"] / hi["se"]) and abs(hi["z"]) > 3
    assert not lo["flag"] and abs(lo["z"]) <= 3
    # the flagged arm stays in every reading
    assert out["all_arms"]["loops"] == len(rows) and out["all_arms"]["mean"] == pytest.approx(
        np.mean([(r["Op_SU"] + s["Op_SU"]) / 2 for r, s in zip(rows[::2], rows[1::2])]))
    assert set(out["adjusted"]["arms"]) == {"F1/D1/K100/luna", "F1/D1/K100/c3r"}


# the adjusted reading -------------------------------------------------------------------------------------------------
def test_the_adjusted_reading_is_row_79s_estimator_on_the_starter_arms():
    """The researcher's decision of 2026-10-17: C2 (index 0 its base model) is left out of the adjusted reading and
    of β̂_n, and reported unadjusted only; β̂_n is the OLS slope over the starter arms with an intercept per arm."""
    rng = np.random.default_rng(9)
    rows = _grid(rng, I=8, D=6, arms=(("luna", 0.2), ("c3r", 0.5)), beta=0.6, noise=0.3, c2=0.0)
    out = vp.analyse(vp.set_units(rows), B=400)[200]
    adj = out["adjusted"]
    assert set(adj["arms"]) == {"F1/D1/K100/luna", "F1/D1/K100/c3r"}
    assert adj["unadjusted_only"] == ["F1/D1/K100/c2"] and "F1/D1/K100/c2" in out["arms"]
    assert adj["beta"]["mean"] == pytest.approx(0.6, abs=0.1) and adj["beta"]["se"] > 0  # re-estimated per replicate
    for a, x in adj["arms"].items():
        arm = out["arms"][a]
        assert x["unadjusted"]["mean"] == pytest.approx(arm["mean"])
        assert x["unadjusted"]["se"] == pytest.approx(arm["se"], rel=1e-9)  # the same draw (every set)
        assert x["mean_xp"] == pytest.approx(arm["mean_xp"])
        assert x["adjusted"]["mean"] == pytest.approx(x["unadjusted"]["mean"] - adj["beta"]["mean"] * x["mean_xp"])
    assert adj["arms"]["F1/D1/K100/luna"]["mean_xp"] == pytest.approx(adj["arms"]["F1/D1/K100/c3r"]["mean_xp"])
    # β̂ is the OLS slope over the starter arms with an intercept per arm, computed independently: C2 is not in it
    st = [r for r in rows if r["index0_kind"] == "starter"]
    labels = sorted({r["proposer_label"] for r in st})
    X = np.array([[r["xp_SU"]] + [float(r["proposer_label"] == lab) for lab in labels] for r in st])
    coef = np.linalg.lstsq(X, np.array([r["Op_SU"] for r in st]), rcond=None)[0]
    assert adj["beta"]["mean"] == pytest.approx(coef[0], abs=1e-12)
    # with a real slope the adjustment removes the x′ noise
    assert adj["arms"]["F1/D1/K100/luna"]["adjusted"]["se"] < 0.8 * out["arms"]["F1/D1/K100/luna"]["se"]
    # an n with C2 alone has no adjusted reading
    only_c2 = vp.analyse(vp.set_units([r for r in rows if r["index0_kind"] != "starter"]), B=50)[200]
    assert only_c2["adjusted"] is None and only_c2["arms"]["F1/D1/K100/c2"]["sets"] == 48


@pytest.mark.parametrize("how", ["base", "second loop"])
def test_an_arm_with_a_non_starter_loop_is_unadjusted_only(how):
    """An arm is a starter arm only when every loop's index 0 is the starter: one luna loop whose index 0 is a base
    model (or a second luna loop on one set with one) moves luna to unadjusted only, and β̂_n is then the OLS over
    the remaining starter arm (c3r) alone."""
    rows = _grid(np.random.default_rng(41), I=5, D=3, arms=(("luna", 0.2), ("c3r", 0.5)), beta=0.6, noise=0.3)
    luna0 = next(r for r in rows if r["proposer_label"] == "luna")
    if how == "base":
        rows = [{**r, "index0_kind": "c2-base"} if r is luna0 else r for r in rows]
    else:
        rows = rows + [{**luna0, "run_id": "rerun", "index0_kind": "c2-base", "V2_0": 9.0}]
    adj = vp.analyse(vp.set_units(rows), B=200)[200]["adjusted"]
    assert adj["unadjusted_only"] == ["F1/D1/K100/luna"] and list(adj["arms"]) == ["F1/D1/K100/c3r"]
    c3 = [r for r in rows if r["proposer_label"] == "c3r"]
    X = np.array([[r["xp_SU"], 1.0] for r in c3])
    coef = np.linalg.lstsq(X, np.array([r["Op_SU"] for r in c3]), rcond=None)[0]
    assert adj["beta"]["mean"] == pytest.approx(coef[0], abs=1e-12)


def test_starter_arms_on_a_subset_of_the_sets_get_their_own_joint_draw():
    """C2 on every set at n, the one starter arm on 2 of 4 instances: the adjusted reading resamples the starter
    arm's sets alone (two-stage, n's stream), so its unadjusted SE there is its own bootstrap's."""
    rows = _grid(np.random.default_rng(42), I=4, D=3, arms=(), c2=0.0, inst_sd=0.5)
    luna = [r for r in _grid(np.random.default_rng(43), I=4, D=3, arms=(("luna", 0.3),), beta=0.5, inst_sd=0.5)
            if r["instance_id"] in ("i0", "i1")]
    out = vp.analyse(vp.set_units(rows + luna), B=1000)[200]
    adj = out["adjusted"]
    assert adj["sets"] == 6 and adj["unadjusted_only"] == ["F1/D1/K100/c2"]
    rs = sorted(luna, key=lambda r: (r["instance_id"], r["draw"]))
    want = _ref_two_stage_se([(r["instance_id"], r["Op_SU"]) for r in rs], 1000, ("vprime-placebo", "n200"))
    x = adj["arms"]["F1/D1/K100/luna"]
    assert x["unadjusted"]["se"] == pytest.approx(want, rel=1e-9)
    assert out["arms"]["F1/D1/K100/luna"]["se"] == pytest.approx(want, rel=1e-9)
    assert x["unadjusted"]["undefined"] == 0


def test_one_spread_free_reading_has_no_design_mdd():
    """Every set one value: the variance components are rounding (about 1e-17), so no 12 x 10 SE or MDD."""
    d = vp.design_mdd({"i0": [0.4, 0.4], "i1": [0.4, 0.4], "i2": [0.4]})
    assert d["no_spread"] and d["point"] == {"se": None, "mdd": {"z": None, "t": None}}
    assert d["pessimistic"]["mdd"]["z"] is None
    assert not vp.design_mdd({"i0": [0.4, 0.5], "i1": [0.4]})["no_spread"]


# G1's aggregation and truncated loops ---------------------------------------------------------------------------------
def test_g1s_aggregation_pools_each_draw_over_n():
    rows = [_row("i0", 0, 200, "luna", 1.0, 0.1), _row("i0", 0, 2000, "luna", 0.0, 0.2),
            _row("i0", 1, 2000, "luna", 2.0, 0.3), _row("i1", 0, 200, "luna", -1.0, 0.4),
            _row("i1", 0, 20000, "luna", 0.5, 0.5)]
    g = vp.g1_aggregation(vp.set_units(rows), B=200)
    x = g["arms"]["F1/D1/K100/luna"]
    draws = [0.5, 2.0, -0.25]
    assert (x["draws"], x["instances"], x["sets"]) == (3, 2, 5)
    assert x["mean"] == pytest.approx(np.mean(draws))
    assert x["se_plain"] == pytest.approx(np.std(draws, ddof=1) / math.sqrt(3))
    assert g["seed_string"] == "20261016/vprime-placebo/g1-draws"


def test_g1s_aggregation_resamples_each_arms_own_draws():
    rng = np.random.default_rng(37)
    rows = _grid(rng, I=4, D=2, arms=(("luna", 0.2), ("c3r", 0.5)), inst_sd=0.5)
    rows = [r for r in rows if r["proposer_label"] == "luna" or r["instance_id"] in ("i0", "i1")]
    B = 1000
    g = vp.g1_aggregation(vp.set_units(rows), B=B)["arms"]
    for label, x in (("c3r", g["F1/D1/K100/c3r"]), ("luna", g["F1/D1/K100/luna"])):
        rs = sorted((r for r in rows if r["proposer_label"] == label), key=lambda r: (r["instance_id"], r["draw"]))
        want = _ref_two_stage_se([(r["instance_id"], r["Op_SU"]) for r in rs], B, ("vprime-placebo", "g1-draws"))
        assert x["se_boot"] == pytest.approx(want, rel=1e-9)
    assert g["F1/D1/K100/c3r"]["draws"] == 4


def test_truncated_loops_are_read_again_without_them():
    rows = _grid(np.random.default_rng(10), I=3, D=2)
    rows[0]["truncated"] = True
    rep = vp.report({"loops": rows}, B=100)
    assert rep["without_truncated"]["loops_left_out"] == [rows[0]["loop_id"]]
    assert rep["by_n"][200]["arms"]["F1/D1/K100/luna"]["sets"] == 6
    assert rep["without_truncated"]["by_n"][200]["arms"]["F1/D1/K100/luna"]["sets"] == 5
    assert vp.report({"loops": rows[1:]}, B=100)["without_truncated"] is None


# refusals -------------------------------------------------------------------------------------------------------------
def test_refusals_on_malformed_rows():
    rows = _grid(np.random.default_rng(11), arms=(("luna", 0.0), ("c3r", 0.0)))
    with pytest.raises(vp.Refused, match="twice"):
        vp.set_units(rows + [rows[0]])
    bad = [dict(r) for r in rows]
    bad[1] = {**bad[1], "V2_0": bad[1]["V2_0"] + 1e-6}  # c3r's starter on luna's first set: 3e-5 SU off
    with pytest.raises(vp.Refused, match="do not share one V′ set"):
        vp.set_units(bad)
    noise = [dict(r) for r in rows]
    noise[1] = {**noise[1], "V2_0": noise[1]["V2_0"] + 1e-10, "T_0": noise[1]["T_0"] - 1e-10}  # floating-point noise
    assert len(vp.set_units(noise)) == len(rows)
    with pytest.raises(vp.Refused, match="not positive"):
        vp.set_units([{**rows[0], "su": 0.0}] + rows[1:])
    with pytest.raises(vp.Refused, match="finite"):
        vp.set_units([{**rows[0], "Op_SU": float("nan")}] + rows[1:])
    with pytest.raises(vp.Refused, match="lacks"):
        vp.set_units([{k: v for k, v in rows[0].items() if k != "xp_SU"}] + rows[1:])
    with pytest.raises(vp.Refused, match="no V′ set"):
        vp.analyse([])
    # C2's index 0 is its own base model: it may differ from the starter's on the same set
    c2 = {**rows[0], "proposer_label": "c2", "loop_id": "c2-loop", "index0_kind": "c2-base", "V2_0": 9.0}
    assert len(vp.set_units(rows + [c2])) == len(rows) + 1


# the raw-record reader and the CLI ------------------------------------------------------------------------------------
def _snapshot(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture()
def raw_runs(tmp_path):
    """Two loops of one run on two draws: F1 (full scoring) and C5 (prefix scoring), plus a loop not done."""
    rng = np.random.default_rng(21)
    f1 = make_spec(None, draws=[0])
    c5 = make_spec(C5, draws=[1])
    undone = make_spec(None, draws=[1], K=13)
    recs, arrays, info = simulate(EDIT, undone, rng)
    loops = [(f1, *simulate(TILT, f1, rng)), (c5, *simulate(replace(EDIT, prefix_offset=0.05), c5, rng)),
             (undone, recs, arrays, {**info, "done": False})]
    write_run(tmp_path, "syn", loops)
    return tmp_path


def test_the_reader_matches_the_replay_reads_two_arrays_and_writes_nothing(raw_runs, monkeypatch):
    calls = []
    orig = ls.LoopLog.arrays
    monkeypatch.setattr(ls.LoopLog, "arrays", lambda self, a, *k: calls.append((self.loop_id, a)) or orig(self, a, *k))
    before = _snapshot(raw_runs / "raw")
    rd = vp.read_runs(["syn"], raw_root=raw_runs / "raw", committed_root=raw_runs / "committed")
    assert _snapshot(raw_runs / "raw") == before
    assert len(rd["loops"]) == 2 and [s["why"] for s in rd["skipped"]] == ["not done"]
    assert {r["full_scoring"] for r in rd["loops"]} == {"all", "near_delta"}
    for lid in {c[0] for c in calls}:
        assert len([c for c in calls if c[0] == lid]) <= 2
    monkeypatch.setattr(ls.LoopLog, "arrays", orig)
    run = ls.load_run("syn", raw_runs / "raw", raw_runs / "committed")
    for r in rd["loops"]:
        lg = next(x for x in run.loops if x.loop_id == r["loop_id"])
        full = lr.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
        e = next(e for e in full["reads"]["valid"] if e["K"] == lg.spec["K"])
        assert r["incumbent"] == e["incumbent"] and r["incumbent"] > 0
        assert r["Op_SU"] == pytest.approx(e["Op_K_SU"], abs=1e-12)
        su = lg.info["sigma0_ll"] / math.sqrt(lg.n)
        assert r["xp_SU"] == pytest.approx((lg.records[0]["V2_ll"] - lg.records[0]["T_ll"]) / su)
    assert rd["replay_check"]["compared"] == 0 and len(rd["replay_check"]["not_in_replay"]) == 2


def test_the_replay_check_reads_the_committed_replay(raw_runs):
    """With loop_replay's own replay_loops.jsonl committed, every loop agrees; a changed incumbent is listed and kept
    out of the comparison, a changed O′_K shows in the largest difference."""
    assert lr.main(["--run-id", "syn", "--raw-root", str(raw_runs / "raw"),
                    "--committed-root", str(raw_runs / "committed")]) == 0
    kw = {"raw_root": raw_runs / "raw", "committed_root": raw_runs / "committed"}
    rc = vp.read_runs(["syn"], **kw)["replay_check"]
    assert rc["compared"] == 2 and rc["max_abs_diff_SU"] <= 1e-12 and not rc["incumbent_differs"]
    p = raw_runs / "committed" / "syn" / "replay_loops.jsonl"
    lps = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    for lp, change in zip(lps, ("incumbent", "Op_K_SU")):
        e = next(e for e in lp["reads"]["valid"] if e["K"] == lp["K"])
        e[change] = e[change] + (1 if change == "incumbent" else 0.5)
    p.write_text("".join(json.dumps(lp) + "\n" for lp in lps), encoding="utf-8")
    rc = vp.read_runs(["syn"], **kw)["replay_check"]
    assert rc["incumbent_differs"] == [lps[0]["loop_id"]] and rc["compared"] == 1
    assert rc["max_abs_diff_SU"] == pytest.approx(0.5, abs=1e-9)


def test_a_loop_that_accepts_nothing_and_a_truncated_read(tmp_path):
    """Index 0 kept to K: O′_K is 0. A loop stopped at max_attempts: its read is carried forward, flagged truncated,
    and matches the replay's."""
    rng = np.random.default_rng(33)
    none = make_spec(None, draws=[0])
    trunc = make_spec(None, draws=[1], max_attempts=14)
    write_run(tmp_path, "syn", [(none, *simulate(replace(EDIT, muT=1.0, sT=0.0), none, rng)),
                                (trunc, *simulate(replace(TILT, p_fail=0.5), trunc, rng))])
    rd = vp.read_runs(["syn"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    by = {r["draw"]: r for r in rd["loops"]}
    assert by[0]["incumbent"] == 0 and by[0]["Op_SU"] == 0.0 and not by[0]["truncated"]
    assert by[1]["truncated"]
    lg = next(x for x in ls.load_run("syn", tmp_path / "raw", tmp_path / "committed").loops
              if x.loop_id == by[1]["loop_id"])
    e = next(e for e in lr.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)["reads"]["valid"]
             if e["K"] == lg.spec["K"])
    assert e["truncated"] and e["incumbent"] == by[1]["incumbent"]
    assert by[1]["Op_SU"] == pytest.approx(e["Op_K_SU"], abs=1e-12)


def test_c2s_a_per_v_set(tmp_path):
    """Row 38's C2 check: each C2 loop's A_K is the replay's (valid candidates, the loop's K); per n, one value per
    set, with its own two-stage bootstrap and seed string; other arms carry no A_K; the replay check compares it."""
    rng = np.random.default_rng(38)
    loops = []
    for d in (0, 1):
        s = make_spec(C2, draws=[d])
        loops.append((s, *simulate(replace(SEEDSWAP, prefix_offset=0.1), s, rng)))
    f1 = make_spec(None, draws=[0], instances=["test-other"])  # another arm (an F1 loop): no A_K
    loops.append((f1, *simulate(TILT, f1, rng)))
    write_run(tmp_path, "syn", loops)
    kw = {"raw_root": tmp_path / "raw", "committed_root": tmp_path / "committed"}
    rd = vp.read_runs(["syn"], **kw)
    run = ls.load_run("syn", tmp_path / "raw", tmp_path / "committed")
    for r in rd["loops"]:
        lg = next(x for x in run.loops if x.loop_id == r["loop_id"])
        if r["proposer_kind"] != "c2":
            assert r["A_SU"] is None
            continue
        e = next(e for e in lr.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)["reads"]["valid"]
                 if e["K"] == lg.spec["K"])
        assert r["A_SU"] == pytest.approx(e["A_K_SU"], abs=1e-12)
    rep = vp.report(rd, B=500)
    c2 = rep["c2_a"]
    assert list(c2) == [200] and list(c2[200]["arms"]) == ["F1/D1/K12/c2"]
    x = c2[200]["arms"]["F1/D1/K12/c2"]
    a_vals = sorted((r["draw"], r["A_SU"]) for r in rd["loops"] if r["A_SU"] is not None)
    assert x["sets"] == 2 and x["mean"] == pytest.approx(np.mean([v for _, v in a_vals]))
    assert c2[200]["seed_string"] == "20261016/vprime-placebo/c2-a/n200"
    want = _ref_two_stage_se([("test-binary", v) for _, v in a_vals], 500, ("vprime-placebo", "c2-a", "n200"))
    assert x["se"] == pytest.approx(want, rel=1e-9) and x["flag"] is not None
    assert lr.main(["--run-id", "syn", "--raw-root", str(tmp_path / "raw"),
                    "--committed-root", str(tmp_path / "committed")]) == 0
    rc = vp.read_runs(["syn"], **kw)["replay_check"]
    assert rc["c2_A_compared"] == 2 and rc["c2_A_max_abs_diff_SU"] <= 1e-12


def test_c2s_a_reads_the_valid_candidates(tmp_path):
    """A C2 loop with impure candidates: its A_K is the replay's on the valid candidates, not on all scored ones (the
    two differ for this loop)."""
    s = make_spec(C2, draws=[0])
    model = replace(SEEDSWAP, prefix_offset=0.1, p_fail=0.2, p_impure=0.4, p_completion=0.4)
    write_run(tmp_path, "syn", [(s, *simulate(model, s, np.random.default_rng(8)))])
    rd = vp.read_runs(["syn"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    lg = ls.load_run("syn", tmp_path / "raw", tmp_path / "committed").loops[0]
    res = lr.replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
    at_k = {c: next(e for e in res["reads"][c] if e["K"] == lg.spec["K"])["A_K_SU"] for c in ("valid", "all_scored")}
    assert res["n_impure"] > 0 and abs(at_k["valid"] - at_k["all_scored"]) > 0.05
    assert rd["loops"][0]["A_SU"] == pytest.approx(at_k["valid"], abs=1e-12)


def test_c2s_a_per_set_statistics():
    """The C2 check's statistics on synthetic per-loop rows: one value per set (a replicate loop is averaged in), the
    two-stage bootstrap against the independent draw, the flag and a refusal of a non-finite A_K."""
    rows = []
    rng = np.random.default_rng(39)
    for i in range(4):
        for d in range(3):
            rows.append({**_row(f"i{i}", d, 200, "c2", 0.0, 0.0, index0="c2-base"), "A_SU": float(rng.normal(0, 0.2))})
    extra = {**rows[0], "run_id": "rerun", "A_SU": rows[0]["A_SU"] + 1.0}
    c2 = vp.c2_a_check(vp.set_units(rows + [extra]), B=800)[200]["arms"]["F1/D1/K100/c2"]
    vals = [r["A_SU"] for r in rows]
    vals[0] += 0.5
    assert (c2["sets"], c2["loops"]) == (12, 13) and c2["mean"] == pytest.approx(np.mean(vals))
    ref = sorted(zip([r["instance_id"] for r in rows], [r["draw"] for r in rows], vals))
    want = _ref_two_stage_se([(i, v) for i, _, v in ref], 800, ("vprime-placebo", "c2-a", "n200"))
    assert c2["se"] == pytest.approx(want, rel=1e-9)
    assert c2["flag"] == (abs(c2["mean"] / c2["se"]) > 3)
    assert vp.c2_a_check(vp.set_units(_grid(np.random.default_rng(40))), B=10) == {}
    with pytest.raises(vp.Refused, match="A_SU"):
        vp.set_units([{**rows[0], "A_SU": float("inf")}] + rows[1:])


def test_two_arms_with_different_starters_on_one_set_are_refused(tmp_path):
    rng = np.random.default_rng(22)
    a, b = make_spec(None, draws=[0]), make_spec(C5, draws=[0])
    write_run(tmp_path, "syn", [(a, *simulate(TILT, a, rng)), (b, *simulate(EDIT, b, rng))])
    rd = vp.read_runs(["syn"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")
    with pytest.raises(vp.Refused, match="do not share one V′ set"):
        vp.report(rd, B=10)


def test_an_incumbent_without_arrays_is_refused(tmp_path):
    spec = make_spec(None, draws=[0])
    recs, arrays, info = simulate(TILT, spec, np.random.default_rng(23))
    inc = rules.read_at_K(recs, spec["K"], spec["truncated_K_rule"], exit_reason=info["exit_reason"])["incumbent"]
    assert inc > 0
    recs[inc] = {**recs[inc], "arrays_path": None}
    write_run(tmp_path, "syn", [(spec, recs, arrays, info)])
    with pytest.raises(vp.Refused, match="no scored arrays"):
        vp.read_runs(["syn"], raw_root=tmp_path / "raw", committed_root=tmp_path / "committed")


def test_namespaces_are_pooled_only_when_exploratory(raw_runs, capsys):
    main_spec = make_spec(None, namespace="main", draws=[3])
    write_loop(raw_runs / "raw" / "main-run", main_spec, *simulate(TILT, main_spec, np.random.default_rng(24)))
    args = ["--run-id", "x", "--loops-run", "syn", "--loops-run", "main-run", "--raw-root", str(raw_runs / "raw"),
            "--committed-root", str(raw_runs / "committed"), "--out", str(raw_runs / "out")]
    assert vp.main(args) == 2 and "refused" in capsys.readouterr().err
    assert vp.main(args + ["--exploratory"]) == 0
    meta = json.loads((raw_runs / "out" / "meta.json").read_text(encoding="utf-8"))
    assert meta["exploratory"] and meta["namespaces"] == ["main", "pilot"]


def test_the_cli_writes_meta_and_summary(raw_runs):
    out = raw_runs / "out"
    before = _snapshot(raw_runs / "raw")
    assert vp.main(["--run-id", "vprime-placebo-test", "--loops-run", "syn", "--raw-root", str(raw_runs / "raw"),
                    "--committed-root", str(raw_runs / "committed"), "--out", str(out), "--g1-comparison"]) == 0
    assert _snapshot(raw_runs / "raw") == before
    assert {p.name for p in out.iterdir()} == {"meta.json", "summary.md", "summary.json", "loops.jsonl"}
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert set(meta["packages"]) == {"python", "numpy", "scipy"} and meta["packages"]["numpy"] == np.__version__
    assert meta["bootstrap"]["B"] == 2_000 == inf.BOOTSTRAP and meta["bootstrap"]["seed_strings"] == {
        "200": "20261016/vprime-placebo/n200"}
    assert meta["bootstrap"]["g1_seed_string"] == "20261016/vprime-placebo/g1-draws"
    assert meta["exploratory"] and "pilot-namespace loops, never confirmatory" in meta["exploratory_reasons"]
    assert meta["loops_used"] == 2 and meta["git"] and meta["mdd"]["design"] == {"instances": 12,
                                                                                  "sets_per_instance": 10}
    md = (out / "summary.md").read_text(encoding="utf-8")
    for s in ("## The placebo per arm and n (SU)", "**The unit is the V′ set**", "## Second reading",
              "Exploratory: G1's aggregation", "**EXPLORATORY:", "## What this does not show"):
        assert s in md
    lines = [json.loads(x) for x in (out / "loops.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and all(set(vp.LOOP_FIELDS) <= set(x) for x in lines)
