"""analysis/inference.py (PREREG freeze list items 3, 9, 11; rows 2, 7, 79, 84, 85): the bootstrap p-values against the
percentile intervals they invert, TOST and the other claims, Holm and BH by hand, Holm with step-level interval
checks (and going on past a missed point threshold), the bootstrap/mixed-model decision with its "Holm stopped"
status (Claude's choice 57), the multiplicity of H3's n = 200 Bonferroni (open-items-3 item 1), the two-stage resampling
(loop_summary's), the loop's setting kept by ``reads`` and the refusals of pooled settings and duplicate cells, and the
estimators on synthetic loops: the H1 slope (exact power laws, the SU identity, undefined replicates against the
band), H2's share contrast against its ratio replicate by replicate, the paired contrasts on shared cells only, and
E1's adjustment for the starter's validation excess. Synthetic data only; no loop record is read."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from analysis import inference as inf
from analysis import loop_summary as ls


# p-values, intervals, claims ------------------------------------------------------------------------------------------
def test_boot_p_values_by_hand():
    b = inf.Boot(0.5, np.array([-1.0, 0.0, 1.0, 2.0, 3.0]))
    assert b.p_greater(0.0) == pytest.approx((1 + 2) / 6)  # #{θ* ≤ 0} = 2
    assert b.p_less(0.0) == pytest.approx((1 + 4) / 6)  # #{θ* ≥ 0} = 4
    assert b.p(inf.nonzero()) == pytest.approx(min(1.0, 2 * 3 / 6))
    assert b.p(inf.band(-2.0, 2.5)) == pytest.approx(max((1 + 0) / 6, (1 + 1) / 6))
    assert b.p(inf.at_least(1.0)) == pytest.approx((1 + 3) / 6)
    assert b.p(inf.at_most(1.0)) == pytest.approx((1 + 3) / 6)
    assert inf.Boot(None, np.zeros(5)).p(inf.nonzero()) == 1.0


def test_boot_p_inverts_the_percentile_interval():
    """p < α exactly when the matching percentile interval excludes the null, away from the 1/(B+1) granularity."""
    rng = np.random.default_rng(1)
    reps = rng.normal(0.3, 1.0, 4000)
    b = inf.Boot(0.3, reps)
    for alpha in (0.05, 0.1, 0.01):
        lo, hi = b.interval(1 - alpha)
        for null in np.linspace(-4, 4, 161):
            p = b.p(inf.nonzero()) if null == 0 else min(1.0, 2 * min(b.p_greater(null), b.p_less(null)))
            if p < alpha - 0.003:
                assert not lo <= null <= hi
            elif p > alpha + 0.003:
                assert lo <= null <= hi
    # a normal bootstrap distribution: the two-sided p is the normal tail
    big = inf.Boot(1.96, rng.normal(1.96, 1.0, 200_000))
    assert big.p(inf.nonzero()) == pytest.approx(0.05, abs=0.003)


def test_claim_checks_and_levels():
    rng = np.random.default_rng(2)
    b = inf.Boot(-0.5, rng.normal(-0.5, 0.05, 20000))
    tight = inf.band(-0.65, -0.35)
    assert b.passes(tight, 0.05)  # 90% interval about ±0.08
    assert b.check_level(tight, 0.05) == pytest.approx(0.90)
    assert b.check_level(inf.nonzero(), 0.05) == pytest.approx(0.95)
    assert not b.passes(inf.band(-0.55, -0.35), 0.05)
    assert b.passes(inf.at_most(-0.35), 0.05) and not b.passes(inf.at_least(-0.35), 0.05)
    assert b.passes(inf.nonzero(), 0.05)
    assert b.passes(inf.nonzero(point_at_least=-1.0), 0.05) and not b.passes(inf.nonzero(point_at_least=0.0), 0.05)
    s = b.summary(tight)
    assert s["met_unadjusted"] and s["ci90"][0] > -0.65 and s["ci95"][0] < s["ci90"][0]
    with pytest.raises(ValueError):
        inf.Claim("band", lo=1.0)
    with pytest.raises(ValueError):
        inf.band(1.0, 0.0)
    with pytest.raises(ValueError):
        inf.Claim("at_least", lo=0.0, point_at_least=0.3)


def test_undefined_replicates_drop_or_count_against():
    reps = np.array([0.1, 0.2, 0.3, np.nan, np.nan, 0.15, 0.25, 0.05, 0.12, 0.22])
    drop = inf.Boot(0.2, reps, undefined="drop")
    against = inf.Boot(0.2, reps, undefined="against")
    assert inf.Boot(0.2, reps).undefined == "against"  # the default: docs/prereg-open-items-2.md item 5
    assert drop.n_undefined == 2 and drop.B == 10
    assert drop.p_greater(0.0) == pytest.approx(1 / 9)  # 0 of 8 at or below 0
    assert against.p_greater(0.0) == pytest.approx((1 + 2) / 11)  # the 2 undefined count on that side
    assert against.p_less(0.4) == pytest.approx((1 + 2) / 11)  # and on the other side
    lo, hi = against.interval(0.9)
    assert lo == -math.inf and hi == math.inf  # 20% undefined: both 5% tails are unbounded
    lo, hi = drop.interval(0.9)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert not against.passes(inf.band(-1.0, 1.0), 0.05)
    assert drop.passes(inf.band(-1.0, 1.0), 0.05)
    assert drop.summary()["undefined_share"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        inf.Boot(0.2, reps, undefined="ignore")


def test_quantile_with_infinities_matches_numpy_on_finite_parts():
    x = np.array([3.0, -np.inf, 1.0, 2.0, np.inf, 0.0])
    assert inf._quantile(x, 0.5) == pytest.approx(np.quantile(np.array([3.0, -1e300, 1.0, 2.0, 1e300, 0.0]), 0.5))
    assert inf._quantile(x, 0.0) == -math.inf and inf._quantile(x, 1.0) == math.inf
    f = np.array([0.3, 0.1, 0.7, 0.2])
    assert inf._quantile(f, 0.25) == np.quantile(f, 0.25)


def test_wald_p_and_intervals_are_the_normal_ones():
    w = inf.Wald(0.4, 0.1)
    assert w.p(inf.nonzero()) == pytest.approx(2 * stats.norm.sf(4.0))
    assert w.p(inf.at_least(0.2)) == pytest.approx(stats.norm.sf(2.0))
    assert w.p(inf.at_most(0.5)) == pytest.approx(stats.norm.cdf(-1.0))
    assert w.p(inf.band(0.3, 0.6)) == pytest.approx(max(stats.norm.sf(1.0), stats.norm.cdf(-2.0)))
    lo, hi = w.interval(0.9)
    assert lo == pytest.approx(0.4 - 1.6448536269514722 * 0.1)
    t = inf.Wald(0.4, 0.1, df=11)
    assert t.interval(0.95)[1] == pytest.approx(0.4 + stats.t.ppf(0.975, 11) * 0.1)
    rng = np.random.default_rng(3)
    for _ in range(200):  # for a Wald estimate, p <= α and the interval check are the same test
        w = inf.Wald(float(rng.normal()), float(rng.uniform(0.1, 1.0)))
        for c in (inf.band(-1.0, 1.0), inf.at_least(-0.5), inf.at_most(0.5), inf.nonzero()):
            a = float(rng.uniform(0.005, 0.1))
            assert (w.p(c) < a) == w.passes(c, a)


# multiplicity ---------------------------------------------------------------------------------------------------------
def test_holm_and_bh_by_hand():
    p = [0.01, 0.04, 0.03, 0.005]
    h = inf.holm(p)
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4x, 3x, 2x, 1x = 0.02, 0.03, 0.06, 0.04 -> running max 0.02, 0.03, 0.06, 0.06
    assert h["adjusted"] == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert h["reject"] == [True, False, False, True]
    assert h["step_alpha"] == pytest.approx([0.05 / 3, 0.05 / 1, 0.05 / 2, 0.05 / 4])
    assert h["rank"] == [1, 3, 2, 0]
    b = inf.bh(p, 0.1)
    # m p / i: 0.02, 0.02, 0.04, 0.04 (in sorted order), then running min from the top
    assert b["adjusted"] == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert all(b["reject"])


def test_holm_matches_brute_force():
    rng = np.random.default_rng(4)
    for _ in range(50):
        p = rng.uniform(0, 0.2, 8)
        h = inf.holm(p)
        order = np.argsort(p)
        reject = np.zeros(8, bool)
        for j, i in enumerate(order):
            if p[i] > 0.05 / (8 - j):
                break
            reject[i] = True
        assert h["reject"] == reject.tolist()


def test_holm_decide_uses_step_level_intervals():
    rng = np.random.default_rng(5)
    c = inf.at_least(0.0)

    def boot(mu):
        return inf.Boot(mu, rng.normal(mu, 0.2, 20000))

    weak = boot(0.37)  # one-sided p about 0.032
    alone = inf.holm_decide([(c, weak)])
    assert alone[0]["passed"] and alone[0]["interval_level"] == pytest.approx(0.90)
    # two such tests: the first is judged at 0.05 / 2 on its 95% interval and fails, and so does the second
    two = inf.holm_decide([(c, weak), (c, boot(0.37))])
    assert [r["passed"] for r in two] == [False, False]
    first = min(two, key=lambda r: r["rank"])
    assert first["step_alpha"] == pytest.approx(0.025) and first["interval_level"] == pytest.approx(0.95)
    # with a strong test first, the weak one is judged at 0.05 / 1 and passes
    mixed = inf.holm_decide([(c, weak), (c, boot(1.0))])
    assert mixed[1]["rank"] == 0 and mixed[0]["step_alpha"] == pytest.approx(0.05)
    assert mixed[0]["passed"] and mixed[1]["passed"]
    # the first failure stops Holm: the last test would pass at its own level, alone
    a, b_, last = boot(0.38), boot(0.36), boot(0.35)
    stop = inf.holm_decide([(c, a), (c, b_), (c, last)])
    assert not any(r["passed"] for r in stop) and last.passes(c, 0.05)
    assert stop[2]["rank"] == 2 and stop[2]["p_holm"] >= stop[0]["p_holm"]


def test_holm_goes_on_past_a_missed_point_threshold():
    """H4's FPR cut with its point below 30% but its interval far from 0: it rejects its null, ranks first and fails
    its own point condition; Holm goes on, and the next test is judged at the next step's level."""
    rng = np.random.default_rng(15)
    cut = inf.Boot(0.20, rng.normal(0.20, 0.03, 20000))
    share = inf.Boot(0.30, rng.normal(0.30, 0.10, 20000))  # one-sided p about 0.0015: passes at 0.05 / 1
    out = inf.holm_decide([(inf.nonzero(point_at_least=0.30), cut), (inf.at_least(0.0), share)])
    assert out[0]["rank"] == 0 and out[0]["rejected"] and not out[0]["point_ok"] and not out[0]["passed"]
    assert out[1]["rank"] == 1 and out[1]["step_alpha"] == pytest.approx(0.05) and out[1]["passed"]
    # a cut ranked first that does not reject (two-sided p about 0.03 > 0.05 / 2) still stops Holm: the next test
    # (one-sided p about 0.04) would pass alone at 0.05 but fails
    flat = inf.Boot(0.20, rng.normal(0.20, 0.0925, 20000))
    next_ = inf.Boot(0.35, rng.normal(0.35, 0.2, 20000))
    stop = inf.holm_decide([(inf.nonzero(point_at_least=0.30), flat), (inf.at_least(0.0), next_)])
    assert stop[0]["rank"] == 0 and not stop[0]["rejected"] and not stop[0]["passed"]
    assert stop[1]["rank"] == 1 and not stop[1]["passed"] and next_.passes(inf.at_least(0.0), 0.05)
    # decide(): the cut is "not supported" and the share "supported"; both methods give the same here
    tests = [inf.Test("fpr cut", inf.nonzero(point_at_least=0.30), cut, inf.Wald(0.20, 0.03)),
             inf.Test("share", inf.at_least(0.0), share, inf.Wald(0.30, 0.10))]
    st = {r["name"]: r["status"] for r in inf.decide(tests)}
    assert st == {"fpr cut": "not supported", "share": "supported"}


def test_decide_statuses():
    rng = np.random.default_rng(6)
    good = inf.Boot(1.0, rng.normal(1.0, 0.1, 20000))
    tests = [inf.Test("both", inf.at_least(0.0), good, inf.Wald(1.0, 0.1)),
             inf.Test("mixed fails", inf.at_least(0.0), good, inf.Wald(0.1, 0.5)),
             inf.Test("neither", inf.at_least(0.0), inf.Boot(0.0, rng.normal(0, 1, 20000)), inf.Wald(0.0, 1.0)),
             inf.Test("tau", inf.at_least(0.5), inf.Boot(0.9, rng.normal(0.9, 0.05, 20000)))]
    out = {r["name"]: r for r in inf.decide(tests)}
    assert out["both"]["status"] == "supported"
    assert out["mixed fails"]["status"] == "not supported (methods disagree)"
    assert out["neither"]["status"] == "not supported"
    assert out["tau"]["status"] == "supported (bootstrap only)" and out["tau"]["mixed"] is None
    assert out["both"]["bootstrap"]["step_alpha"] < 0.05
    with pytest.raises(ValueError):
        inf.decide([tests[0], tests[0]])


def test_multiplicity_doubles_p_and_halves_the_level():
    """Evidence's ``multiplicity`` (H3's mixed-model side at n = 200: a Bonferroni over its two named gates, the
    researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1): p = min(1, m p) and the claim is
    judged at α / m, so an "at least" claim reads the lower end of the (1 − α) interval instead of the (1 − 2α) one,
    by hand against scipy's t; m = 1 is the evidence without it, value for value; it is recorded in the summary."""
    w1, w2 = inf.Wald(0.4, 0.1, df=11), inf.Wald(0.4, 0.1, df=11, multiplicity=2)
    c = inf.at_least(0.2)
    assert w1.p(c) == pytest.approx(stats.t.sf(2.0, 11), rel=1e-12) and w1.multiplicity == 1
    assert w2.p(c) == pytest.approx(2 * stats.t.sf(2.0, 11), rel=1e-12) and w2.p_single(c) == w1.p(c)
    for a in (0.05 / 8, 0.0125, 0.05):
        assert w1.check_level(c, a) == 1.0 - 2.0 * a and w2.check_level(c, a) == pytest.approx(1.0 - a, abs=1e-15)
        assert w2.check_level(inf.nonzero(), a) == pytest.approx(1.0 - a / 2, abs=1e-15)
        lo = 0.4 - stats.t.ppf(1.0 - a / 2, 11) * 0.1  # the (1 − α) interval's lower end
        assert w2.interval(w2.check_level(c, a))[0] == pytest.approx(lo, rel=1e-12)
        assert w2.passes(c, a) == (lo > 0.2) == w1.passes(c, a / 2)
    # a claim between the two lower ends: met at α on the single test, not after the Bonferroni
    x = 0.4 - 0.1 * (stats.t.ppf(0.95, 11) + stats.t.ppf(0.975, 11)) / 2
    assert w1.passes(inf.at_least(x), 0.05) and not w2.passes(inf.at_least(x), 0.05)
    assert w1.p(inf.at_least(x)) < 0.05 <= w2.p(inf.at_least(x))
    assert inf.Wald(0.0, 0.1, multiplicity=2).p(inf.at_least(0.0)) == 1.0  # min(1, 2 × 0.5)
    assert inf.Wald(-0.3, 0.1, multiplicity=2).p(inf.at_least(0.0)) == 1.0  # capped at 1
    rng = np.random.default_rng(91)
    for _ in range(200):  # p <= α and the interval check stay the same test with the multiplicity
        w = inf.Wald(float(rng.normal()), float(rng.uniform(0.1, 1.0)), df=11, multiplicity=2)
        for cl in (inf.band(-1.0, 1.0), inf.at_least(-0.5), inf.at_most(0.5), inf.nonzero(),
                   inf.nonzero(side="positive")):
            a = float(rng.uniform(0.005, 0.1))
            assert (w.p(cl) < a) == w.passes(cl, a)
    s1, s2 = w1.summary(c), w2.summary(c)
    assert "multiplicity" not in s1 and "p_single" not in s1
    assert s2["multiplicity"] == 2 and s2["p"] == w2.p(c) and s2["p_single"] == w1.p(c)
    assert {k: v for k, v in s2.items() if k not in ("multiplicity", "p_single", "p", "met_unadjusted")} == \
        {k: v for k, v in s1.items() if k not in ("p", "met_unadjusted")}
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="multiplicity"):
            inf.Wald(0.4, 0.1, multiplicity=bad)
    # Holm orders the test by its adjusted p and judges it at its step's level / m
    other = inf.Wald(1.0, 0.25)  # p about 3e-5: ranks first
    out = inf.holm_decide([(c, w2), (inf.at_least(0.0), other)])
    assert out[0]["p"] == w2.p(c) and out[0]["rank"] == 1 and out[0]["step_alpha"] == 0.05
    assert out[0]["interval_level"] == pytest.approx(0.95, abs=1e-15)
    assert out[0]["interval"][0] == pytest.approx(0.4 - stats.t.ppf(0.975, 11) * 0.1, rel=1e-12)


def _fixed_boot(mu: float, sd: float = 1.0, B: int = 20_000) -> inf.Boot:
    """Replicates at the normal quantiles: a bootstrap whose p-values and intervals are fixed, with no draw."""
    return inf.Boot(mu, stats.norm.ppf((np.arange(B) + 0.5) / B, mu, sd))


def test_holm_decide_reports_each_tests_own_interval_check():
    """PREREG section 3.1 (Claude's choice 57): each test's own interval check at its step's level is reported
    whether or not Holm reached it (``interval_check``), beside whether Holm had stopped before it (``holm_stopped``);
    ``rejected`` is the two together, as before."""
    c = inf.at_least(0.0)
    # one-sided p about 0.030, 0.040 and 0.001: ranked 1, 2 and 0; the rank-1 test fails at 0.05 / 2, so Holm stops
    tests = [(c, inf.Wald(1.881, 1.0)), (c, inf.Wald(1.751, 1.0)), (c, inf.Wald(3.09, 1.0))]
    out = inf.holm_decide(tests)
    assert [r["rank"] for r in out] == [1, 2, 0]
    assert [r["interval_check"] for r in out] == [False, True, True]  # the third would pass at 0.05 on its own
    assert [r["holm_stopped"] for r in out] == [False, True, False]
    assert [r["rejected"] for r in out] == [False, False, True] and [r["passed"] for r in out] == [False, False, True]
    for (cl, ev), r in zip(tests, out):
        assert r["interval_check"] == ev.rejects(cl, r["step_alpha"])
        assert r["rejected"] == (r["interval_check"] and not r["holm_stopped"])


def test_decide_holm_stopped_status_in_both_methods():
    """PREREG section 3.1 (Claude's choice 57): a claim that passes one method's Holm run and fails the other's only
    because that run had stopped before reaching it, its own interval check passing there, is "not supported (Holm
    stopped in the bootstrap run)" or "(... in the mixed-model run)", not "methods disagree"; a claim whose own check
    fails on the other method is still "methods disagree", one that passes neither run is still "not supported", and
    the bootstrap-only status is unchanged. Two tests: the one ranked first is judged at 0.05 / 2, the second at
    0.05."""
    c = inf.at_least(0.0)
    strong_b, strong_m = _fixed_boot(4.0), inf.Wald(4.0, 1.0)  # p about 3e-5: pass at either step
    weak_b, weak_m = _fixed_boot(1.881), inf.Wald(1.881, 1.0)  # p about 0.030: fails at 0.025, would pass at 0.05
    ok_b, ok_m = _fixed_boot(1.751), inf.Wald(1.751, 1.0)  # p about 0.040: passes at 0.05
    assert weak_m.p(c) < ok_m.p(c) < 0.05 and weak_b.p(c) < ok_b.p(c) < 0.05 < 2 * weak_b.p(c)
    # the mixed-model run stops at "a" (ranked first there, failing its own check); "b" passes its own check at
    # 0.05 but is never reached; both pass the bootstrap run
    out = {r["name"]: r for r in inf.decide([inf.Test("a", c, strong_b, weak_m), inf.Test("b", c, strong_b, ok_m)])}
    assert out["a"]["status"] == "not supported (methods disagree)"  # its own mixed-model check failed
    assert not out["a"]["mixed"]["holm_stopped"] and not out["a"]["mixed"]["interval_check"]
    assert out["b"]["status"] == "not supported (Holm stopped in the mixed-model run)"
    assert out["b"]["bootstrap"]["passed"] and not out["b"]["mixed"]["passed"]
    assert out["b"]["mixed"]["holm_stopped"] and out["b"]["mixed"]["interval_check"]
    assert out["b"]["mixed"]["rank"] == 1 and out["b"]["mixed"]["step_alpha"] == 0.05
    # the mirror: the bootstrap run stops at "a", and "b" passes the mixed-model run
    out = {r["name"]: r for r in inf.decide([inf.Test("a", c, weak_b, strong_m), inf.Test("b", c, ok_b, strong_m)])}
    assert out["a"]["status"] == "not supported (methods disagree)"
    assert out["b"]["status"] == "not supported (Holm stopped in the bootstrap run)"
    assert out["b"]["bootstrap"]["holm_stopped"] and out["b"]["bootstrap"]["interval_check"]
    assert out["b"]["mixed"]["passed"] and not out["b"]["mixed"]["holm_stopped"]
    # stopped, but its own check fails there too (p about 0.07 > 0.05): still "methods disagree"
    late_m = inf.Wald(1.476, 1.0)
    out = {r["name"]: r for r in inf.decide([inf.Test("a", c, strong_b, weak_m), inf.Test("b", c, strong_b, late_m)])}
    assert out["b"]["mixed"]["holm_stopped"] and not out["b"]["mixed"]["interval_check"]
    assert out["b"]["status"] == "not supported (methods disagree)"
    # stopped in both runs, own checks passing in both: it passes neither run, so "not supported" as before
    out = {r["name"]: r for r in inf.decide([inf.Test("a", c, weak_b, weak_m), inf.Test("b", c, ok_b, ok_m)])}
    assert out["b"]["bootstrap"]["holm_stopped"] and out["b"]["mixed"]["holm_stopped"]
    assert out["a"]["status"] == out["b"]["status"] == "not supported"
    # the narrowest reading: the point condition must hold too on the stopped side (H4's cut: point at least 30%,
    # read on the mixed side's condition_point), else the claim would not pass there even if Holm reached it
    cut_b = _fixed_boot(4.0, 0.5)  # its point 4.0 is at least 0.30
    first = inf.Test("a", c, strong_b, weak_m)  # p about 0.030 < the cut's 0.036: ranked first, and fails at 0.025
    for cp, status in ((0.35, "not supported (Holm stopped in the mixed-model run)"),
                       (0.25, "not supported (methods disagree)")):
        cut_m = inf.Wald(2.1, 1.0, condition_point=cp)  # two-sided p about 0.036: passes at 0.05, fails at 0.025
        out = {r["name"]: r for r in inf.decide([first, inf.Test("cut", inf.H4_CUT, cut_b, cut_m)])}
        assert out["a"]["mixed"]["rank"] == 0 and not out["a"]["mixed"]["passed"]
        assert out["cut"]["bootstrap"]["passed"] and out["cut"]["mixed"]["holm_stopped"]
        assert out["cut"]["mixed"]["interval_check"] and out["cut"]["mixed"]["point_ok"] == (cp >= 0.30)
        assert out["cut"]["status"] == status
    # a bootstrap-only test (H4's tau) stopped in its run keeps its own status
    out = {r["name"]: r for r in inf.decide([inf.Test("a", c, weak_b, strong_m), inf.Test("tau", c, ok_b)])}
    assert out["tau"]["status"] == "not supported (bootstrap only)" and out["tau"]["bootstrap"]["holm_stopped"]


# resampling -----------------------------------------------------------------------------------------------------------
def test_weights_are_loop_summarys_two_stage_bootstrap():
    inst = ["a", "a", "b", "b", "b", "c"]
    W = inf.weights(inst, 50, "x")
    idx = ls.cluster_indices(inst, ls._rng("inference", "x"), 50)
    assert np.array_equal(W, np.stack([np.bincount(i, minlength=6) for i in idx]))
    assert np.array_equal(W, inf.weights(inst, 50, "x"))  # fixed seed
    assert not np.array_equal(W, inf.weights(inst, 50, "y"))
    one = inf.weights(["a"] * 5, 30)
    assert np.all(one.sum(1) == 5)  # one instance: the one-stage bootstrap over units


def test_units_by_cell_keep_draws_together():
    rs = [{"namespace": "main", "instance_id": "i0", "draw": d, "n_val": n} for d in (0, 1) for n in (200, 2000)]
    u, inst = inf.units(rs, "cell")
    assert u.tolist() == [0, 0, 1, 1] and inst == ["i0", "i0"]
    u, inst = inf.units(rs)
    assert u.tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        inf.units(rs, "draw")


# synthetic loops ------------------------------------------------------------------------------------------------------
def _line(iid, draw, n, label, *, V0, T0, VK, TK, sigma=0.5, done=True, truncated=False, arm="F1", ns="main",
          **setting):
    """A loops.jsonl line; ``setting``: further fields of the line (disclosure, the loop's K, setting_id, ...)."""
    return {"run_id": "syn", "loop_id": f"{iid}-d{draw}-n{n}-{arm}-{label}", "namespace": ns, "instance_id": iid,
            "draw": draw, "n_val": n, "arm": arm, "proposer_label": label, "index0_kind": "starter", "done": done,
            "sigma0_ll": sigma, "V_0": V0, "T_0": T0,
            "reads": [{"K": 10, "V_K": V0, "T_K": T0, "truncated": False},
                      {"K": 100, "V_K": VK, "T_K": TK, "truncated": truncated,
                       "E1": (V0 - VK) - (T0 - TK)}], **setting}


def test_reads_per_loop_values_and_skips():
    good = _line("i0", 0, 200, "llm", V0=0.40, T0=0.45, VK=0.30, TK=0.43)
    rows = [good, _line("i0", 1, 200, "llm", V0=0.4, T0=0.45, VK=0.3, TK=0.43, done=False),
            {**good, "loop_id": "noT", "reads": [{"K": 100, "V_K": 0.3, "T_K": None}]},
            _line("i0", 2, 200, "llm", V0=0.4, T0=0.45, VK=0.3, TK=0.43, truncated=True)]
    skipped = []
    rs = inf.reads(rows, drop_truncated=True, skipped=skipped)
    assert len(rs) == 1 and [s[2] for s in skipped] == ["not done", "T_K unknown", "truncated"]
    r = rs[0]
    su = 0.5 / math.sqrt(200)
    assert r["O"] == pytest.approx(good["reads"][1]["E1"])
    assert r["O_SU"] == pytest.approx(r["O"] / su)
    assert r["x"] == pytest.approx((0.40 - 0.45) / su)
    assert r["tgain_SU"] == pytest.approx(0.02 / su) and r["vgain_SU"] == pytest.approx(0.10 / su)
    assert len(inf.reads(rows)) == 2  # truncated reads stay in by default


def _settings_rows(disclosures=("D1", "D2"), loop_K=100, I=3, D=2, ns=(200, 2000, 20000)):
    rng = np.random.default_rng(16)
    return inf.reads([_line(f"i{i}", d, n, "llm", V0=0.4, T0=0.4, VK=0.38 - 0.002 * rng.random(), TK=0.39,
                            disclosure=dc, K=loop_K, setting_id=f"set-{dc}", variant_id="var-llm", machine="n100")
                      for dc in disclosures for i in range(I) for d in range(D) for n in ns])


def test_reads_carries_the_setting_and_arm_of_tells_settings_apart():
    rs = _settings_rows()
    r = rs[0]
    assert (r["disclosure"], r["loop_K"], r["K"], r["setting_id"], r["variant_id"], r["machine"]) == \
        ("D1", 100, 100, "set-D1", "var-llm", "n100")
    assert {inf.arm_of(x) for x in rs} == {"F1/D1/K100/llm", "F1/D2/K100/llm"}
    assert inf.arm_of(_settings_rows(("D1",), loop_K=300)[0]) == "F1/D1/K300/llm"
    assert inf.arm_of({"arm": "F1", "proposer_label": "llm"}) == "F1/llm"  # fields absent: left out


def test_estimators_refuse_pooled_settings_and_duplicate_cells():
    """M2 runs D2 (and K = 300) loops on the cells of the D1 loops: passing them together must not pool them silently,
    and a loop listed twice must not count its cell twice."""
    both = _settings_rows()
    d1 = [r for r in both if r["disclosure"] == "D1"]
    at200 = [r for r in both if r["n_val"] == 200]
    with pytest.raises(ValueError, match="one arm"):
        inf.h1_slope(both, B=10)
    with pytest.raises(ValueError, match="one arm"):
        inf.h2_share(at200, B=10)
    with pytest.raises(ValueError, match="one arm"):
        inf.mean_boot(both, "O_SU", B=10)
    with pytest.raises(ValueError, match="one arm"):
        inf.paired(at200, at200, "O_SU", B=10)
    assert inf.mean_boot(both, "O_SU", B=10, pool_arms=True).point is not None  # pooling only when asked for
    assert set(inf.e1_adjusted(both, B=10)["by_n"][200]["arms"]) == {"F1/D1/K100/llm", "F1/D2/K100/llm"}
    dup = d1 + d1[:1]
    with pytest.raises(ValueError, match="two loops"):
        inf.h1_slope(dup, B=10)
    with pytest.raises(ValueError, match="two loops"):
        inf.h2_share([r for r in dup if r["n_val"] == 200], B=10)
    with pytest.raises(ValueError, match="two loops"):
        inf.mean_boot(dup, "O_SU", B=10)
    with pytest.raises(ValueError, match="two loops"):
        inf.e1_adjusted(dup, B=10)
    assert inf.h1_slope(d1, B=10)["n_loops"] == len(d1)


def _f1(rng, I=6, D=4, ns=(200, 2000, 20000), c=0.02, b=-0.5, noise=0.0, sigmas=None, label="llm"):
    """F1 loops with optimism c (n / 200)^b in nats (plus noise), the starter's T_0 = 0.4."""
    out = []
    for i in range(I):
        for d in range(D):
            s = sigmas[(i, d)] if sigmas else 0.5
            for n in ns:
                o = c * (n / 200) ** b + noise * rng.normal() * s / math.sqrt(n)
                tg = 0.01
                out.append(_line(f"i{i}", d, n, label, V0=0.4, T0=0.4, VK=0.4 - (o + tg), TK=0.4 - tg, sigma=s))
    return inf.reads(out)


def test_h1_slope_exact_power_law():
    rs = _f1(np.random.default_rng(7))
    h = inf.h1_slope(rs, B=300)
    assert h["slope"].point == pytest.approx(-0.5)
    assert np.allclose(h["slope"].reps, -0.5)
    assert h["undefined_share"] == 0.0 and h["cells"] == 24 and h["instances"] == 6
    assert h["slope"].passes(h["claim"], 0.05)
    assert h["identity"]["unweighted"]["gap"] == pytest.approx(0.0, abs=1e-12)  # σ0 the same everywhere
    assert h["identity"]["sigma0_weighted"]["gap"] == pytest.approx(0.0, abs=1e-12)


def test_h1_su_identity_needs_sigma0_weights_when_sigma0_varies():
    rng = np.random.default_rng(8)
    sig = {(i, d): float(rng.uniform(0.2, 0.9)) for i in range(6) for d in range(4)}
    # optimism proportional to σ0 at n = 200 but not at the other n: per-n means of O and of SU then scale differently
    rs = _f1(rng, sigmas=sig, noise=1.0)
    h = inf.h1_slope(rs, B=200)
    assert h["identity"]["sigma0_weighted"]["gap"] == pytest.approx(0.0, abs=1e-12)  # balanced cells: exact
    assert abs(h["identity"]["unweighted"]["gap"]) > 1e-4  # unweighted mean SU: only approximate


def test_h1_slope_undefined_replicates_count_against_the_band():
    rng = np.random.default_rng(9)
    rs = _f1(rng, I=4, D=3)
    # the n = 20,000 loops' optimism scatters around a small positive mean: the point is defined, but some
    # replicates' n = 20,000 means are <= 0
    big = [r for r in rs if r["n_val"] == 20000]
    eps = rng.normal(0, 0.006, len(big))
    for r, e in zip(big, eps - eps.mean()):
        r["O"] += e
    h = inf.h1_slope(rs, B=2000)
    s = h["slope"]
    assert s.point == pytest.approx(-0.5) and 0.05 < h["undefined_share"] < 0.6
    assert s.undefined == "against" and s.n_undefined == round(h["undefined_share"] * 2000)
    lo, hi = s.interval(0.9)
    assert lo == -math.inf and hi == math.inf and not s.passes(h["claim"], 0.05)
    assert s.p(h["claim"]) >= (1 + s.n_undefined) / (s.B + 1)
    neg = inf.h1_slope([{**r, "O": -abs(r["O"])} if r["n_val"] == 20000 else r for r in rs], B=50)
    assert neg["slope"].point is None and neg["slope"].p(neg["claim"]) == 1.0
    with pytest.raises(ValueError):
        inf.h1_slope(rs + _f1(rng, I=1, D=1, label="c5"), B=10)


def test_h2_share_contrast_agrees_with_the_ratio_in_every_replicate():
    rng = np.random.default_rng(10)
    rows = []
    for i in range(6):
        for d in range(5):
            vg = float(rng.uniform(0.0, 0.04))
            tg = float(rng.uniform(-0.01, 0.03))
            rows.append(_line(f"i{i}", d, 200, "llm", V0=0.4, T0=0.42, VK=0.4 - vg, TK=0.42 - tg))
    rs = inf.reads(rows)
    h = inf.h2_share(rs, B=500)
    o = np.array([r["O_SU"] for r in rs])
    g = np.array([r["vgain_SU"] for r in rs])
    assert h["contrast"].point == pytest.approx(o.mean() - 0.5 * g.mean())
    assert h["ratio"].point == pytest.approx(o.sum() / g.sum())
    assert (h["contrast"].point >= 0) == (h["ratio"].point >= 0.5)
    ok = ~np.isnan(h["ratio"].reps)
    assert np.array_equal(h["contrast"].reps[ok] >= 0, h["ratio"].reps[ok] >= 0.5)
    assert h["claim"] == inf.at_least(0.0)
    with pytest.raises(ValueError):
        inf.h2_share(rs + inf.reads([_line("i9", 0, 2000, "llm", V0=0.4, T0=0.4, VK=0.3, TK=0.39)]), B=10)


def test_paired_contrasts_use_shared_cells_only():
    f1 = inf.reads([_line(f"i{i}", d, 200, "llm", V0=0.4, T0=0.4, VK=0.35, TK=0.38 - 0.001 * d, arm="F1")
                    for i in range(3) for d in range(10)])
    f0 = inf.reads([_line(f"i{i}", d, 200, "llm", V0=0.4, T0=0.4, VK=0.39, TK=0.385, arm="F0")
                    for i in range(3) for d in range(8)])  # F0 has draws 0-7 only
    out = inf.f0_f1(f0, f1, B=300)
    assert out["n_pairs"] == 24 and out["only_b"] == 6 and out["only_a"] == 0
    exp = np.mean([0.015 - 0.7 * (0.02 + 0.001 * d) for i in range(3) for d in range(8)])
    assert out["contrast"].point == pytest.approx(exp)
    assert out["ratio"].point == pytest.approx(0.015 / np.mean([0.02 + 0.001 * d for d in range(8)]))
    ok = ~np.isnan(out["ratio"].reps)
    assert np.array_equal(out["contrast"].reps[ok] >= 0, out["ratio"].reps[ok] >= 0.7)
    assert out["claim"] == inf.at_least(0.0)
    with pytest.raises(ValueError):
        inf.paired(f0 + f0[:1], f1, "tgain")
    t = inf.tpe_contrast(f1, f1, B=50)
    assert t["contrast"].point == 0.0 and t["claim"] == inf.band(-0.5, 0.5)


def test_primary_contrasts_refuse_another_n_or_read_k():
    """The primary contrasts are pinned to their setting (review of 2026-10-15): H2's TPE comparison and share and
    H3's F0 against F1 take reads at n = 200, K = 100 only, on both sides; H1's slope reads at K = 100 only. Rows at
    another n or K are refused, not pooled (``shared_cells`` keys on n, so they would otherwise pass)."""
    def rows(n=200, K=100, arm="F1"):
        return [{**r, "K": K} for r in inf.reads([_line(f"i{i}", d, n, "llm", V0=0.4, T0=0.4, VK=0.35, TK=0.38,
                                                         arm=arm) for i in range(3) for d in range(4)])]

    f1, f0 = rows(), rows(arm="F0")
    for bad, msg in ((rows(n=2000), r"n = 200, K = 100"), (rows(K=300), r"\(200, 300\)")):
        with pytest.raises(ValueError, match=msg):
            inf.tpe_contrast(f1 + bad, f1, B=10)
        with pytest.raises(ValueError, match="TPE side"):
            inf.tpe_contrast(f1, f1 + bad, B=10)
        with pytest.raises(ValueError, match="F0 side"):
            inf.f0_f1(f0 + [{**r, "arm": "F0"} for r in bad], f1, B=10)
        with pytest.raises(ValueError, match="F1 side"):
            inf.f0_f1(f0, f1 + bad, B=10)
    with pytest.raises(ValueError, match="h2_share"):
        inf.h2_share(rows(n=2000), B=10)
    with pytest.raises(ValueError, match="h2_share"):
        inf.h2_share(rows(K=30), B=10)
    assert inf.h2_share(f1, B=10)["n_loops"] == 12
    no_k = [{k: v for k, v in r.items() if k != "K"} for r in f1]
    with pytest.raises(ValueError):
        inf.tpe_contrast(no_k, f1, B=10)  # a row without a read K is refused
    h1 = _f1(np.random.default_rng(17), I=3, D=2)
    with pytest.raises(ValueError, match="h1_slope"):
        inf.h1_slope(h1[:-1] + [{**h1[-1], "K": 300}], B=10)
    assert inf.h1_slope(h1, B=10)["slope"].point == pytest.approx(-0.5)


def _e1_rows(rng, beta=0.6, I=8, D=6, arms=(("llm", 0.4), ("tpe", 1.0)), x_shift=None):
    rows = []
    for i in range(I):
        for d in range(D):
            x = float(rng.normal())  # the starter's V excess in SU: common to the arms of a cell
            for label, mu in arms:
                xx = x + (x_shift or {}).get(label, 0.0)
                e1 = mu + beta * xx + 0.3 * rng.normal()
                su = 0.5 / math.sqrt(200)
                T0, tg = 0.4, 0.01
                V0 = T0 + xx * su
                VK = V0 - (e1 * su + tg)
                rows.append(_line(f"i{i}", d, 200, label, V0=V0, T0=T0, VK=VK, TK=T0 - tg))
    return inf.reads(rows)


def test_e1_adjusted_recovers_beta_and_adjusts_by_hand():
    rng = np.random.default_rng(11)
    rs = _e1_rows(rng)
    out = inf.e1_adjusted(rs, pairs=[("F1/llm", "F1/tpe")], B=400)
    # docs/prereg-open-items-2.md item 6: a pre-specified estimate with its interval beside E1, no test, outside BH
    assert out["role"] == inf.DESCRIPTIVE and out["prespecified"] and not hasattr(inf, "ROLE_OPEN")
    by = out["by_n"][200]
    assert by["beta"].point == pytest.approx(0.6, abs=0.1)
    lo, hi = by["beta"].interval(0.95)
    assert lo < 0.6 < hi
    llm = [r for r in rs if r["proposer_label"] == "llm"]
    a = by["arms"]["F1/llm"]
    assert a["unadjusted"].point == pytest.approx(np.mean([r["O_SU"] for r in llm]))
    assert a["mean_x"] == pytest.approx(np.mean([r["x"] for r in llm]))
    assert a["adjusted"].point == pytest.approx(a["unadjusted"].point - by["beta"].point * a["mean_x"])
    # x is common to the two arms of every cell, so the adjusted paired difference is the unadjusted one
    pr = by["pairs"]["F1/llm - F1/tpe"]
    assert pr.point == pytest.approx(a["unadjusted"].point - by["arms"]["F1/tpe"]["unadjusted"].point)
    assert np.allclose(pr.reps, by["arms"]["F1/llm"]["unadjusted"].reps - by["arms"]["F1/tpe"]["unadjusted"].reps)


def test_e1_adjusted_is_pinned_across_the_adjusted_by_n_refactor():
    """Values from e1_adjusted before its estimator moved into ``adjusted_by_n`` (2026-10-16; freeze list row 78):
    the points and the replicates must not drift."""
    by = inf.e1_adjusted(_e1_rows(np.random.default_rng(11)), pairs=[("F1/llm", "F1/tpe")], B=300)["by_n"][200]
    assert by["beta"].point == pytest.approx(0.5487189200969925, abs=1e-12)
    assert by["beta"].reps[0] == pytest.approx(0.5092810008833031, abs=1e-12)
    assert by["beta"].reps[-1] == pytest.approx(0.5471136628316704, abs=1e-12)
    assert by["beta"].reps.sum() == pytest.approx(162.90625226855445, abs=1e-9)
    a = by["arms"]["F1/llm"]["adjusted"]
    assert a.point == pytest.approx(0.3553468327312441, abs=1e-12)
    assert a.reps.sum() == pytest.approx(108.78426710948055, abs=1e-9)
    assert by["pairs"]["F1/llm - F1/tpe"].reps[7] == pytest.approx(-0.8263384927401883, abs=1e-12)


def test_e1_adjusted_pools_over_the_starter_arms_only():
    """The researcher's decision of 2026-10-17 (C2 left out of the adjustment): an arm whose index 0 is not the starter
    (C2's base model), or a mixed arm, is left out of β̂ and listed under ``unadjusted_only``, and its pairs go."""
    rng = np.random.default_rng(14)
    rs = _e1_rows(rng, arms=(("llm", 0.4), ("tpe", 1.0), ("c2", 0.0)))
    for r in rs:
        if r["proposer_label"] == "c2":
            r["index0_kind"] = "c2-base"
    starters = [r for r in rs if r["proposer_label"] != "c2"]
    pairs = [("F1/llm", "F1/tpe"), ("F1/llm", "F1/c2")]
    out = inf.e1_adjusted(rs, pairs=pairs, B=200)
    ref = inf.e1_adjusted(starters, pairs=pairs[:1], B=200)
    assert out["unadjusted_only"] == ["F1/c2"] and ref["unadjusted_only"] == []
    by, rb = out["by_n"][200], ref["by_n"][200]
    assert set(by["arms"]) == {"F1/llm", "F1/tpe"} and set(by["pairs"]) == {"F1/llm - F1/tpe"}
    assert by["beta"].point == rb["beta"].point and np.array_equal(by["beta"].reps, rb["beta"].reps)
    # a mixed arm (one llm loop whose index 0 is not the starter) is left out as a whole
    mixed = [dict(r) for r in starters]
    mixed[0]["index0_kind"] = "c2-base"
    assert inf.e1_adjusted(mixed, B=50)["unadjusted_only"] == [inf.arm_of(mixed[0])]
    assert set(inf.e1_adjusted(mixed, B=50)["by_n"][200]["arms"]) == {"F1/tpe"} - {inf.arm_of(mixed[0])}


def test_e1_beta_is_pooled_within_arms():
    """Arms with different means and different x levels: the within-arm slope is β; a slope over all loops with one
    intercept would not be."""
    rng = np.random.default_rng(12)
    rs = _e1_rows(rng, beta=0.5, arms=(("llm", 0.0), ("tpe", 3.0)), x_shift={"tpe": 2.0})
    by = inf.e1_adjusted(rs, B=100)["by_n"][200]
    assert by["beta"].point == pytest.approx(0.5, abs=0.06)
    x = np.array([r["x"] for r in rs])
    e = np.array([r["O_SU"] for r in rs])
    naive = np.polyfit(x, e, 1)[0]
    assert abs(naive - 0.5) > 0.3


def test_e1_adjustment_reduces_noise_and_targets_the_same_mean():
    """E[x] = 0 (fresh V rows), so the adjusted reading estimates the same mean with less spread (simulation)."""
    rng = np.random.default_rng(13)
    un, ad = [], []
    for _ in range(150):
        rs = _e1_rows(rng, beta=0.6, I=6, D=4, arms=(("llm", 0.4),))
        a = inf.e1_adjusted(rs, B=1)["by_n"][200]["arms"]["F1/llm"]
        un.append(a["unadjusted"].point)
        ad.append(a["adjusted"].point)
    assert np.mean(ad) == pytest.approx(0.4, abs=0.03) and np.mean(un) == pytest.approx(0.4, abs=0.05)
    assert np.std(ad) < 0.7 * np.std(un)


def test_mean_boot_matches_loop_summarys_interval():
    rs = _e1_rows(np.random.default_rng(14), arms=(("llm", 0.4),))
    b = inf.mean_boot(rs, "O_SU", B=500)
    assert b.point == pytest.approx(np.mean([r["O_SU"] for r in rs]))
    # the same scheme as loop_summary.mean_ci (whose stream is seeded differently): intervals of similar width
    ci = ls.mean_ci([r["O_SU"] for r in rs], [r["instance_id"] for r in rs], ("x",), B=500)
    lo, hi = b.interval(0.95)
    assert (hi - lo) == pytest.approx(ci[1] - ci[0], rel=0.25)


# sided claims, the condition point, a failed mixed model, BH (open-items items 2, 3, 5, 6) ----------------------------
def test_sided_nonzero_claims():
    """H4's cut excludes 0 on the side where the gate is better: p is twice that side's one-sided p, and an interval
    wholly on the other side does not reject."""
    rng = np.random.default_rng(31)
    up = inf.Boot(0.4, rng.normal(0.4, 0.1, 20000))
    down = inf.Boot(-0.4, rng.normal(-0.4, 0.1, 20000))
    pos, neg = inf.nonzero(side="positive"), inf.nonzero(side="negative")
    assert up.p(pos) == pytest.approx(min(1.0, 2 * up.p_greater(0.0)))
    assert down.p(neg) == pytest.approx(min(1.0, 2 * down.p_less(0.0)))
    assert up.passes(pos, 0.05) and not up.passes(neg, 0.05) and up.passes(inf.nonzero(), 0.05)
    assert down.passes(neg, 0.05) and not down.passes(pos, 0.05) and down.p(pos) == pytest.approx(1.0)
    assert inf.H4_CUT == inf.nonzero(point_at_least=0.30, side="positive")
    with pytest.raises(ValueError):
        inf.Claim("at_least", lo=0.0, side="positive")
    with pytest.raises(ValueError):
        inf.nonzero(side="up")
    for _ in range(200):  # for a Wald estimate, p < α and the sided interval check are the same test
        w = inf.Wald(float(rng.normal()), float(rng.uniform(0.1, 1.0)))
        for c in (pos, neg):
            a = float(rng.uniform(0.005, 0.1))
            assert (w.p(c) < a) == w.passes(c, a)


def test_condition_point_carries_h4s_30_percent_to_the_mixed_side():
    """The mixed model's Wald estimate is a difference in FPR; H4's 30% point is read on row 86's ratio."""
    w = inf.Wald(0.20, 0.03, condition_point=0.25)
    assert w.rejects(inf.H4_CUT, 0.05) and not w.point_ok(inf.H4_CUT) and not w.passes(inf.H4_CUT, 0.05)
    w = inf.Wald(0.20, 0.03, condition_point=0.35)
    assert w.passes(inf.H4_CUT, 0.05) and w.summary(inf.H4_CUT)["condition_point"] == 0.35
    assert inf.Wald(0.20, 0.03).point_ok(inf.H4_CUT) is False  # 0.20 < 0.30 on its own point
    assert inf.Wald(None, math.nan, condition_point=0.9).point_ok(inf.H4_CUT) is False


def test_a_failed_mixed_model_makes_the_claim_not_supported():
    """Open-items item 5: a failed mixed model is "not supported (mixed model failed)" even when the bootstrap passes;
    in the mixed-model Holm run it holds its place with p = 1, ranks last and removes only its own claim."""
    rng = np.random.default_rng(32)
    h1 = inf.Boot(-0.5, rng.normal(-0.5, 0.03, 20000))
    good = inf.Boot(1.0, rng.normal(1.0, 0.1, 20000))
    fail = inf.MixedFailed("no positive definite Hessian for b")
    assert fail.point is None and fail.p(inf.band(*inf.H1_BAND)) == 1.0 and not fail.rejects(inf.band(-1, 1), 0.05)
    assert fail.interval(0.9) == (-math.inf, math.inf)
    tests = [inf.Test("H1 slope", inf.band(*inf.H1_BAND), h1, fail),
             inf.Test("share", inf.at_least(0.0), good, inf.Wald(1.0, 0.1))]
    out = {r["name"]: r for r in inf.decide(tests)}
    assert out["H1 slope"]["status"] == "not supported (mixed model failed)"
    assert out["H1 slope"]["bootstrap"]["passed"]  # the bootstrap alone would have supported it
    assert out["H1 slope"]["mixed"]["failed"] == "no positive definite Hessian for b"
    assert out["H1 slope"]["mixed"]["rank"] == 1 and out["H1 slope"]["mixed"]["p"] == 1.0
    assert out["share"]["status"] == "supported" and out["share"]["mixed"]["rank"] == 0
    assert out["share"]["role"] == inf.PRIMARY


def test_a_test_that_cannot_be_computed_is_not_testable():
    """PREREG section 3.1 (Claude's choice there; the review of 2026-10-16): a test that cannot be computed for a
    method (``NotTestable``, or evidence without a full-sample point: H4's cut when FPR_greedy is 0, τ on fewer than 6
    gates) stays in both Holm runs with p = 1, ranks last, stops no test ranked before it, and is "not supported (not
    testable)"; a failed mixed model keeps its own status."""
    rng = np.random.default_rng(34)
    good = inf.Boot(1.0, rng.normal(1.0, 0.1, 20000))
    nt = inf.NotTestable("tau on fewer than 6 gates")
    assert nt.point is None and nt.p(inf.at_least(0.5)) == 1.0 and nt.interval(0.9) == (-math.inf, math.inf)
    assert not nt.rejects(inf.H4_CUT, 0.05) and not nt.passes(inf.H4_CUT, 0.05)
    assert nt.summary(inf.at_least(0.5))["not_testable"] == "tau on fewer than 6 gates"
    assert inf.not_testable(nt) and inf.not_testable(inf.Boot(None, np.zeros(5)))
    assert not inf.not_testable(inf.MixedFailed("x")) and not inf.not_testable(None) and not inf.not_testable(good)
    cut = inf.h4_cut_from_replicates(0.0, np.zeros(50), 0.0, np.zeros(50))["cut"]  # greedy promotes no false edit
    assert cut.point is None
    tests = [inf.Test("tau", inf.at_least(0.5), nt),
             inf.Test("H4 cut", inf.H4_CUT, cut, inf.NotTestable("greedy promotes no false edit")),
             inf.Test("H3 n=200", inf.at_least(0.0), good, inf.NotTestable("every best-gate candidate undefined")),
             inf.Test("H1 slope", inf.band(*inf.H1_BAND), inf.Boot(None, np.full(50, np.nan)), inf.MixedFailed("x")),
             inf.Test("share", inf.at_least(0.0), good, inf.Wald(1.0, 0.1))]
    out = {r["name"]: r for r in inf.decide(tests)}
    for name, sides in (("tau", ["bootstrap"]), ("H4 cut", ["bootstrap", "mixed"]), ("H3 n=200", ["mixed"]),
                        ("H1 slope", ["bootstrap"])):
        assert out[name]["status"] == "not supported (not testable)" and out[name]["not_testable"] == sides, name
    assert out["tau"]["bootstrap_only"] and not out["H4 cut"]["bootstrap_only"]
    assert out["H3 n=200"]["bootstrap"]["passed"]  # the bootstrap alone would have supported it
    assert out["share"]["status"] == "supported" and out["share"]["not_testable"] == []
    # the p = 1 tests rank last in each run and stop nothing before them: the two computable tests first
    assert {out["share"]["bootstrap"]["rank"], out["H3 n=200"]["bootstrap"]["rank"]} == {0, 1}
    assert out["share"]["mixed"]["rank"] == 0 and out["share"]["mixed"]["passed"]
    assert all(out[k]["mixed"]["p"] == 1.0 for k in ("H4 cut", "H3 n=200", "H1 slope"))


def test_bh_decide_by_hand():
    rng = np.random.default_rng(33)
    evs = [inf.Boot(0.3, rng.normal(0.3, 0.1, 20000)),  # one-sided p about 0.0013
           inf.Boot(0.18, rng.normal(0.18, 0.1, 20000)),  # about 0.036: BH-adjusted about 0.054
           inf.Boot(0.05, rng.normal(0.05, 0.1, 20000))]  # about 0.31
    tests = [(f"c{i}", inf.at_least(0.0), e) for i, e in enumerate(evs)]
    out = inf.bh_decide(tests)
    p = [e.p(inf.at_least(0.0)) for e in evs]
    assert [r["p"] for r in out] == p
    assert [r["p_bh"] for r in out] == pytest.approx(inf.bh(p, 0.1)["adjusted"])
    assert out[1]["p_bh"] == pytest.approx(1.5 * p[1]) and out[2]["p_bh"] == pytest.approx(p[2])
    assert [r["passed"] for r in out] == [True, True, False]
    assert all(r["role"] == inf.SECONDARY for r in out)
    # a point condition fails its own claim only
    pc = inf.bh_decide([("cut", inf.nonzero(point_at_least=0.5, side="positive"), evs[0])])
    assert pc[0]["rejected"] and not pc[0]["point_ok"] and not pc[0]["passed"]
    with pytest.raises(ValueError):
        inf.bh_decide([tests[0], tests[0]])
    assert inf.bh_decide([]) == []


# H1's log-K statement (open-items item 4) -----------------------------------------------------------------------------
def _k300_line(iid, draw, n, o_su_by_k, *, sigma=0.5, loop_K=300, label="llm", disclosure="D1", drop_k=None):
    su = sigma / math.sqrt(n)
    V0, T0, tg = 0.40, 0.40, 0.01
    reads = [{"K": k, "V_K": V0 - (o * su + tg), "T_K": T0 - tg, "truncated": False}
             for k, o in o_su_by_k.items() if k != drop_k]
    return {"run_id": "syn", "loop_id": f"{iid}-d{draw}-n{n}-K{loop_K}-{label}", "namespace": "main",
            "instance_id": iid, "draw": draw, "n_val": n, "arm": "F1", "proposer_label": label,
            "disclosure": disclosure, "K": loop_K, "index0_kind": "starter", "done": True, "sigma0_ll": sigma,
            "V_0": V0, "T_0": T0,
            "reads": reads}


def _k300_rows(rng, slope=0.4, I=4, D=2, ns=(200, 2000, 20000), noise=0.3, **kw):
    out = []
    for i in range(I):
        for d in range(D):
            for n in ns:
                a = 1.0 + rng.normal(0, 0.3)
                out.append(_k300_line(f"i{i}", d, n, {k: a + slope * math.log(k) + noise * rng.normal()
                                                      for k in inf.LOGK_KS}, **kw))
    return out


def test_h1_logk_recovers_the_slope_and_its_mean_is_the_slope_of_the_means():
    rng = np.random.default_rng(34)
    rows = _k300_rows(rng, slope=0.4, I=6, D=4, noise=0.0)
    out = inf.h1_logk(rows, B=300)
    assert out["status"] == "tested" and out["role"] == inf.SECONDARY and out["claim"] == inf.at_least(0.0)
    assert out["n_loops"] == 72 and out["cells"] == 24 and out["instances"] == 6
    assert out["slope"].point == pytest.approx(0.4) and np.allclose(out["slope"].reps, 0.4)
    assert all(s["slope"] == pytest.approx(0.4) for s in out["per_loop"])
    # with noise: the mean of the per-loop slopes is the least-squares slope of the pooled per-K means
    noisy = inf.h1_logk(_k300_rows(rng, slope=0.2, I=6, D=4), B=300)
    x = np.log(np.array(inf.LOGK_KS, float))
    means = np.array([noisy["per_k"]["pooled"][k].point for k in inf.LOGK_KS])
    assert noisy["slope"].point == pytest.approx(float(np.polyfit(x, means, 1)[0]), abs=1e-12)
    # and replicate by replicate: the pooled per-K means are on the slope's own replicates
    reps = np.column_stack([noisy["per_k"]["pooled"][k].reps for k in inf.LOGK_KS])
    assert np.allclose(noisy["slope"].reps, inf._ls_slope(x, reps))
    assert noisy["per_k"]["role"] == inf.DESCRIPTIVE and set(noisy["per_k"]["by_n"]) == {200, 2000, 20000}
    assert set(noisy["per_k"]["by_n"][200]) == set(inf.LOGK_KS)


def test_h1_logk_slope_by_hand_and_simulation():
    """A loop's slope by hand, and a simulation with a known mean slope: the 90% interval covers it."""
    vals = {10: 1.0, 30: 1.5, 100: 1.7, 300: 2.6}
    one = inf.h1_logk([_k300_line("i0", 0, 200, vals)], B=10)
    x = np.log([10, 30, 100, 300])
    y = np.array([vals[k] for k in (10, 30, 100, 300)])
    by_hand = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
    assert one["per_loop"][0]["slope"] == pytest.approx(by_hand)
    rng = np.random.default_rng(35)
    covered, est = 0, []
    for _ in range(40):
        o = inf.h1_logk(_k300_rows(rng, slope=0.15, I=6, D=2, noise=0.6), B=200)
        lo, hi = o["slope"].interval(0.90)
        covered += lo <= 0.15 <= hi
        est.append(o["slope"].point)
    # per-loop slope SD 0.6 / sqrt(6.5); 36 loops: SE about 0.039
    assert abs(np.mean(est) - 0.15) < 3 * 0.6 / math.sqrt(6.5) / math.sqrt(36 * 40)
    assert covered >= 32  # nominal 36 of 40; a bootstrap over 6 instances is somewhat narrow


def test_h1_logk_is_untested_without_k300_loops_and_skips_incomplete_ones():
    rng = np.random.default_rng(36)
    k100 = _k300_rows(rng, I=2, D=1, loop_K=100)
    out = inf.h1_logk(k100, B=10)
    assert out["status"] == "untested" and out["slope"] is None and out["per_k"] is None
    assert all(s[2] == "not a K = 300 loop" for s in out["skipped"]) and len(out["skipped"]) == len(k100)
    assert inf.h1_logk([], B=10)["status"] == "untested"
    rows = _k300_rows(rng, I=3, D=2)
    rows[0] = _k300_line("i0", 0, 200, {k: 1.0 for k in inf.LOGK_KS}, drop_k=30)
    out = inf.h1_logk(rows + k100, B=50)
    assert out["status"] == "tested" and out["n_loops"] == len(rows) - 1
    assert ("syn", rows[0]["loop_id"], "no read at K = 30") in out["skipped"]
    with pytest.raises(ValueError, match="one arm"):
        inf.h1_logk(rows + _k300_rows(rng, I=1, D=1, disclosure="D2"), B=10)


# H4's FPR cut (row 86; open-items item 6) -----------------------------------------------------------------------------
def _real_edits(rng, datasets=6, loops=20, p_pos=0.3, tpr=0.8, fa=0.3, sd_ds=0.0, per_cell=2):
    """Edits of real-data greedy loops: label 1 with probability p_pos; the gate accepts a positive with probability
    tpr and a negative with probability fa (per dataset, fa + N(0, sd_ds)). ``per_cell`` loops share a draw (a
    draw's loops at n = 200 and 2,000: one (dataset, draw) cell)."""
    loop, ds, lab, acc, draw = [], [], [], [], []
    for d in range(datasets):
        f = float(np.clip(fa + rng.normal(0, sd_ds), 0.02, 0.98))
        for j in range(loops):
            m = int(rng.integers(5, 30))
            y = rng.random(m) < p_pos
            a = np.where(y, rng.random(m) < tpr, rng.random(m) < f)
            loop += [f"ds{d}-l{j}"] * m
            ds += [f"ds{d}"] * m
            draw += [j // per_cell] * m
            lab += y.tolist()
            acc += a.tolist()
    return loop, ds, np.array(lab), np.array(acc), draw


def test_h4_loop_counts_by_hand():
    loop = ["a", "a", "a", "b", "b", "c"]
    ds = ["x", "x", "x", "x", "x", "y"]
    lab = np.array([1, 0, 0, 1, 0, 0], bool)
    acc = np.array([1, 1, 0, 0, 1, 0], bool)
    c = inf.h4_loop_counts(loop, ds, lab, acc, draw=[0, 0, 0, 0, 0, 3])
    assert c["loops"] == ["a", "b", "c"] and c["dataset"] == ["x", "x", "y"] and c["L"] == 3 and c["datasets"] == 2
    assert c["draw"] == [0, 0, 3]
    assert c["N_l"].tolist() == [3, 2, 1] and c["A_l"].tolist() == [2, 1, 0]
    assert c["FPgr_l"].tolist() == [2, 1, 1] and c["FPg_l"].tolist() == [1, 1, 0]
    assert c["fpr_gate"] == pytest.approx(2 / 3) and c["fpr_greedy"] == pytest.approx(4 / 6)
    assert c["cut"] == pytest.approx(1 - (2 / 3) / (4 / 6)) and c["acceptance_share"] == pytest.approx(0.5)
    assert inf.h4_loop_counts(loop, ds, lab, acc)["draw"] is None
    with pytest.raises(ValueError, match="two datasets"):
        inf.h4_loop_counts(loop, ["x", "z", "x", "x", "x", "y"], lab, acc)
    with pytest.raises(ValueError, match="two draws"):
        inf.h4_loop_counts(loop, ds, lab, acc, draw=[0, 1, 0, 0, 0, 3])
    for bad in ([0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 1.5], [0, 0, 0, 0, 0]):
        with pytest.raises(ValueError):
            inf.h4_loop_counts(loop, ds, lab, acc, draw=bad)
    with pytest.raises(ValueError):
        inf.h4_loop_counts(loop, ds, lab, acc * 2.0)
    with pytest.raises(ValueError):
        inf.h4_loop_counts(loop[:-1], ds, lab, acc)
    none = inf.h4_loop_counts(loop, ds, lab, np.zeros(6))
    assert none["fpr_gate"] is None and none["cut"] is None
    with pytest.raises(ValueError, match="draw"):  # the joint draw's cells need the draws
        inf.h4_cut_boot(inf.h4_loop_counts(loop, ds, lab, acc), cells=[("x", 0), ("y", 3)], B=10)
    c3 = inf.h4_loop_counts(loop, ds, lab, acc, draw=[0, 0, 0, 0, 0, 3])
    with pytest.raises(TypeError):  # the evaluation's cells are required (the review of 2026-10-16)
        inf.h4_cut_boot(c3, B=10)
    with pytest.raises(ValueError, match="pass them"):
        inf.h4_cut_boot(c3, cells=None, B=10)
    with pytest.raises(ValueError, match="every loop"):  # y's draw 3 is missing
        inf.h4_cut_boot(c3, cells=[("x", 0)], B=10)
    cells = [{"instance": "x", "namespace": "real-a", "draw": 0}, {"instance": "y", "namespace": "real-a", "draw": 3}]
    assert inf.h4_cut_boot(c3, cells=cells, B=10)["cells"] == 2
    with pytest.raises(ValueError, match="namespace"):
        inf.h4_cut_boot(c3, cells=[*cells, {"instance": "x", "namespace": "real-b", "draw": 0}], B=10)
    with pytest.raises(ValueError, match="draw index"):
        inf.h4_cut_boot(c3, cells=[*cells, {"instance": "x", "namespace": "real-a", "draw": None, "loop": "z"}], B=10)


def _evaluator_multiplicities():
    """The evaluator's two-stage draw: ``cluster_multiplicities`` on m1/prefreeze-gates (the joint draw), or
    ``loop_multiplicities`` on an older gates/evaluate.py; the same generator and draw order."""
    from gates import evaluate as ev

    return getattr(ev, "cluster_multiplicities", None) or ev.loop_multiplicities


def _evaluator_real_joint_rng():
    """The evaluator's generator for the real-data evaluation's joint draw: ``gates.evaluate._rng`` of seed 20261016
    and the documented parts of ``20261016/bootstrap/real/joint`` (``bootstrap_seed``; m1/prefreeze-gates)."""
    from gates.evaluate import _rng

    return _rng(20261016, "bootstrap", "real", "joint")


def test_stream_weights_are_the_evaluators_two_stage_draw():
    """``stream_weights`` with the evaluator's parts reproduces the evaluator's two-stage draw on its generator
    exactly (the same SeedSequence and draw order), and ``weights`` keeps this module's own streams."""
    inst = ["d1", "d0", "d1", "d2", "d0", "d0", "d2", "d1"]
    mine = inf.stream_weights(inst, 500, inf.H4_SEED_PARTS)
    theirs = _evaluator_multiplicities()(inst, 500, _evaluator_real_joint_rng())
    assert np.array_equal(mine, theirs) and inf.H4_SEED_PARTS == ("bootstrap", "real", "joint")
    assert np.array_equal(inf.weights(inst, 50, "x"), inf.stream_weights(inst, 50, ("inference", "x")))
    assert inf.export_loop_order(["b", "a10", "a2"]) == [1, 2, 0]  # string order, as np.unique on the ids
    with pytest.raises(ValueError):
        inf.export_loop_order([1, "1"])


def _evaluator_way(loop, ds, draw, B):
    """The evaluator's joint draw on these loops (docs/prereg-open-items-2.md item 1): the (dataset, draw) cells sorted
    by dataset then draw, their two-stage multiplicities on the real/joint stream, and each loop's (in sorted loop id
    order, as the export's columns) its cell's; returns (sorted loops, per-edit loop position, the loops' (B, L)
    multiplicities)."""
    loops, pos = np.unique(np.array(loop), return_inverse=True)
    first = {lid: (d, k) for lid, d, k in zip(loop, ds, draw)}
    cells = sorted({(str(d), int(k)) for d, k in first.values()})
    Wc = _evaluator_multiplicities()([c[0] for c in cells], B, _evaluator_real_joint_rng())
    at = {c: i for i, c in enumerate(cells)}
    Wl = Wc[:, [at[(str(first[lid][0]), int(first[lid][1]))] for lid in loops]]
    return loops, pos, Wl


def test_h4_cut_two_routes_agree_replicate_by_replicate():
    """Row 86's cut by this module's bootstrap (from per-loop counts with draws) and from replicates made the
    evaluator's way (its joint draw of (dataset, draw) cells on the documented real/joint stream, each loop taking
    its cell's multiplicity, the gate's FPR per replicate, greedy's FPR on the same rows): the same point and the same
    replicates, so the two routes cannot give two verdicts; a draw's two loops share their multiplicity."""
    from gates.evaluate import _div

    rng = np.random.default_rng(37)
    loop, ds, lab, acc, draw = _real_edits(rng, sd_ds=0.05)
    c = inf.h4_loop_counts(loop, ds, lab, acc, draw=draw)
    direct = 1 - ((acc & ~lab).sum() / acc.sum()) / ((~lab).sum() / lab.size)
    assert c["cut"] == pytest.approx(direct, abs=1e-12)
    ours = inf.h4_cut_boot(c, cells=list(zip(c["dataset"], c["draw"])), B=4000)
    assert ours["role"] == inf.PRIMARY and ours["claim"] == inf.H4_CUT and ours["cut"].undefined == "against"
    assert ours["seed_string"] == "20261016/bootstrap/real/joint" and ours["cells"] == 60
    assert ours["cells_without_edits"] == 0
    loops, pos, Wl = _evaluator_way(loop, ds, draw, 4000)
    assert ours["export_loops"] == [str(x) for x in loops] and np.array_equal(ours["multiplicities"], Wl)
    j0, j1 = list(loops).index("ds0-l0"), list(loops).index("ds0-l1")  # draw 0 of ds0 at its two n: one unit
    assert np.array_equal(Wl[:, j0], Wl[:, j1])
    W = Wl[:, pos]
    g = _div((W * (acc & ~lab)[None, :]).sum(1), (W * acc[None, :]).sum(1))
    r = _div((W * (~lab)[None, :]).sum(1), W.sum(1))
    theirs = inf.h4_cut_from_replicates(float((acc & ~lab).sum() / acc.sum()), g, float((~lab).sum() / lab.size), r)
    assert theirs["cut"].point == pytest.approx(ours["cut"].point, abs=1e-12)
    assert np.allclose(theirs["cut"].reps, ours["cut"].reps, rtol=1e-12, atol=1e-12, equal_nan=True)
    for lv in (0.95, 0.90, 1 - 0.05 / 8):
        assert ours["cut"].interval(lv) == pytest.approx(theirs["cut"].interval(lv), abs=1e-12)
    with pytest.raises(ValueError):
        inf.h4_cut_from_replicates(0.4, g, 0.7, r[:-1])
    # one more cell in the evaluation (a loop with no accepted edit, drawn as an empty unit of its dataset): other
    # resamples, which is why the evaluation's cells are required
    more = inf.h4_cut_boot(c, B=300, cells=[*zip(c["dataset"], c["draw"]), ("ds5", 99)])
    assert more["cells"] == 61 and more["cells_without_edits"] == 1
    assert not np.array_equal(more["multiplicities"], ours["multiplicities"][:300])


def test_h4_cut_undefined_replicates_count_against():
    reps = inf.h4_cut_from_replicates(0.2, [0.2, np.nan, 0.25, 0.21], 0.7, [0.7, 0.7, 0.0, 0.72])
    cut = reps["cut"]
    assert cut.n_undefined == 2 and cut.undefined == "against"
    assert cut.point == pytest.approx(1 - 0.2 / 0.7)


# replicates from elsewhere and H3's Occam statement (open-items items 3, 12) ------------------------------------------
def test_replicate_evidence_is_boot_on_a_1d_array():
    rng = np.random.default_rng(38)
    reps = rng.normal(0.01, 0.01, 2000)
    ev = inf.replicate_evidence(0.01, reps)
    b = inf.Boot(0.01, reps)
    assert ev.p(inf.band(-0.03, 0.03)) == b.p(inf.band(-0.03, 0.03)) and ev.interval(0.9) == b.interval(0.9)
    with pytest.raises(ValueError):
        inf.replicate_evidence(0.01, reps.reshape(2, -1))
    with pytest.raises(ValueError):
        inf.replicate_evidence(0.01, [0.0, math.inf])
    assert inf.replicate_evidence(0.01, [0.0, math.nan], undefined="against").undefined == "against"


def test_occam_statement_labels_pooled_secondary_and_per_n_descriptive():
    """Open-items item 3: the pooled TOST is a secondary claim (BH at q = 0.1), the per-n readings descriptive."""
    rng = np.random.default_rng(39)
    st = inf.occam_statement((0.004, rng.normal(0.004, 0.008, 2000)),
                             {200: (0.01, rng.normal(0.01, 0.02, 2000)), 2000: (0.0, rng.normal(0.0, 0.02, 2000))})
    assert st["pooled"]["role"] == inf.SECONDARY and st["pooled"]["claim"] == inf.band(-0.03, 0.03)
    assert set(st["per_n"]) == {200, 2000}
    assert all(v["role"] == inf.DESCRIPTIVE and "claim" not in v for v in st["per_n"].values())
    logk = inf.h1_logk(_k300_rows(rng, I=4, D=2), B=200)
    fam = inf.bh_decide([("H3 Occam vs replay (pooled)", st["pooled"]["claim"], st["pooled"]["evidence"]),
                         ("H1 grows with log K", logk["claim"], logk["slope"])])
    assert fam[0]["passed"] and fam[0]["role"] == inf.SECONDARY
    assert "secondary" in inf.SECONDARY and "BH" in inf.SECONDARY and "Holm" in inf.PRIMARY
    assert "exploratory" in inf.SECONDARY and "PLAN §10" in inf.SECONDARY  # PLAN §10 labels secondary contrasts so
    assert "not in Holm or BH" in inf.DESCRIPTIVE


# the reader of the evaluator's export ----------------------------------------------------------------------------------
class _FakeExport:
    """A stand-in with the interface of ``gates.evaluate.Replicates`` (m1/prefreeze-gates, format v2: ``index``,
    ``arrays`` keyed "<stratum>/<gate>/<metric>" and "<stratum>/<pair>/<gate>/<metric>", ``reps``, ``point``,
    ``strata``, ``same_edits``, ``pairs``, ``pair_reps``, ``pair_point``), since this branch does not carry that
    class."""

    def __init__(self, index, arrays):
        self.index, self.arrays = index, arrays

    def reps(self, st, g, m):
        return self.arrays[f"{st}/{g}/{m}"]

    def point(self, st, g, m):
        return self.index["strata"][st]["gates"][g]["point"][m]

    def strata(self):
        return list(self.index["strata"])

    def same_edits(self, st, *gs):
        return len({self.index["strata"][st]["gates"][g]["edit_set_sha256"] for g in gs}) == 1

    def pairs(self, st):
        return list(self.index["strata"][st].get("pairs", {}))

    def pair_reps(self, st, pair, g, m):
        return self.arrays[f"{st}/{pair}/{g}/{m}"]

    def pair_point(self, st, pair, g, m):
        return self.index["strata"][st]["pairs"][pair]["point"][g][m]


def _joint_seed(namespace):
    parts = ["bootstrap", namespace, "joint"]
    return {"seed": 20261016, "parts": parts, "string": "/".join(["20261016", *parts])}


_PREREG = "f" * 64  # a stand-in for the frozen PREREG.md's sha256


def _settings(namespace, B=2000):
    """A stand-in for an evaluation's ``EvalSettings.to_json()`` (m1/prefreeze-gates' fields)."""
    return {"reference_gate": "effect_size_k1", "extra_rates": [], "match_within": "stratum", "ties": "fractional",
            "edit_flag": "accepted", "gain_field": "dT_ll", "done_only": True, "bootstrap": B, "ci": 0.95,
            "seed": 20261016, "chunk": 100, "pooled_from": [2000], "arms": ["F1"], "proposer_kinds": ["llm"],
            "disclosures": ["D1"], "Ks": [100], "proposer_models": ["gpt-6-luna"], "seed_namespace": namespace,
            "primary_bootstrap": B, "pairs": [["occam_B32", "fresh_seed"]]}


def _frozen(namespace="real"):
    """What a confirmatory read passes: the frozen settings and the frozen PREREG's sha256."""
    return {"expected_settings": _settings(namespace), "prereg_sha256": _PREREG}


def _confirmatory_index(namespace, B, loop_namespace):
    """The index fields a confirmatory read checks: loop records of one data namespace, not an exploratory run, one
    loop per cell and n, the settings and the PREREG sha256 of the evaluation."""
    return {"synthetic": False, "loop_namespaces": [loop_namespace], "exploratory": False,
            "max_loops_per_cell_and_n": 1, "settings": _settings(namespace, B), "prereg_sha256": _PREREG}


def _real_export(rng, B=3000, namespace="real", primary=True, primary_bootstrap=None):
    """H4's real-data all-n stratum exported the evaluator's way (format v2): the joint draw of (dataset, draw) cells
    on the documented stream of ``20261016/bootstrap/<namespace>/joint`` (``bootstrap_seed``), the loops in sorted
    order taking their cells' multiplicities, the gate's and greedy's native FPR per replicate by ``_gate_metrics``
    (greedy: every edit accepted, score dV). ``primary_bootstrap``: the index's (default: B, so that a test can set
    ``inference.PRIMARY_BOOTSTRAP`` to B)."""
    from gates.evaluate import Ranked, _gate_metrics, _rng

    loop, ds, lab, acc, draw = _real_edits(rng, sd_ds=0.05)
    loops, pos = np.unique(np.array(loop), return_inverse=True)
    first = {lid: (d, k) for lid, d, k in zip(loop, ds, draw)}
    cells = sorted({(str(d), int(k)) for d, k in first.values()})
    at = {c: i for i, c in enumerate(cells)}
    Wc = _evaluator_multiplicities()([c[0] for c in cells], B, _rng(20261016, "bootstrap", namespace, "joint"))
    loop_cell = [at[(str(first[lid][0]), int(first[lid][1]))] for lid in loops]
    Wl = Wc[:, loop_cell]
    ref_acc = rng.random(acc.size) < 0.5
    ref_score = Ranked(rng.normal(size=acc.size))
    dT = np.where(lab, 0.01, -0.01)
    gate, out, arrays = "split_validation", {}, {}
    for g, score, a in ((gate, acc + rng.normal(0, 0.1, acc.size), acc),
                        ("greedy", 0.1 + rng.random(acc.size), np.ones(acc.size, bool))):
        args = (Ranked(score), ref_score, lab, dT, a, ref_acc)
        pt = _gate_metrics(*args, np.ones((1, acc.size)), [("matched", None)])
        bt = _gate_metrics(*args, Wl[:, pos], [("matched", None)])
        out[g] = {"edit_set": "all", "edit_set_sha256": "s",
                  "point": {m: float(pt[m][0]) for m in ("native_fpr", "native_rate")}}
        for m in ("native_fpr", "native_rate"):
            arrays[f"pooled/{g}/{m}"] = bt[m]
    pb = B if primary_bootstrap is None else primary_bootstrap
    index = {"format": inf.EXPORT_FORMAT, "seed_namespace": namespace, "primary": primary, "B": B,
             "primary_bootstrap": pb, "seed": _joint_seed(namespace),
             **_confirmatory_index(namespace, B, "real-x" if namespace == "real" else "main"),
             "cells": [{"instance": c[0], "namespace": "real-x", "draw": c[1]} for c in cells],
             "strata": {"pooled": {"loops": [str(x) for x in loops],
                                   "instances": [str(first[lid][0]) for lid in loops], "cells": loop_cell,
                                   "draws": [int(first[lid][1]) for lid in loops], "gates": out}}}
    return _FakeExport(index, arrays), gate, (loop, ds, lab, acc, draw), Wl


def test_h4_cut_from_the_export_reads_greedy_from_it_and_matches_this_modules_route(monkeypatch):
    """The export route reads both the gate's and greedy's native FPR from the export; with per-loop counts it also
    rebuilds the resamples from the export (step 5) or takes them, checks both arrays, and gives h4_cut_boot's
    replicates exactly (``inference.PRIMARY_BOOTSTRAP`` is set to the test's B; the real count is 20,000)."""
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", 3000)
    rng = np.random.default_rng(40)
    rp, gate, (loop, ds, lab, acc, draw), Wl = _real_export(rng)
    c = inf.h4_loop_counts(loop, ds, lab, acc, draw=draw)
    assert np.array_equal(inf.export_multiplicities(rp, "pooled"), Wl)
    out = inf.h4_cut_from_export(rp, gate, c, **_frozen())
    assert out["rebuilt"] and out["claim"] == inf.H4_CUT and out["seed_string"] == "20261016/bootstrap/real/joint"
    direct = 1 - rp.reps("pooled", gate, "native_fpr") / rp.reps("pooled", "greedy", "native_fpr")
    assert np.allclose(out["cut"].reps, direct, equal_nan=True) and out["cut"].undefined == "against"
    assert out["cut"].point == pytest.approx(c["cut"], abs=1e-12)
    passed = inf.h4_cut_from_export(rp, gate, c, Wl, **_frozen())
    assert not passed["rebuilt"] and np.array_equal(passed["cut"].reps, out["cut"].reps, equal_nan=True)
    gr = inf.greedy_fpr_reps(c, rp.index["strata"]["pooled"]["loops"], Wl)
    assert np.allclose(gr, rp.reps("pooled", "greedy", "native_fpr"))
    # the same stream on the export's cells (its index["cells"] as they are): the same replicates, not merely close
    ours = inf.h4_cut_boot(c, cells=rp.index["cells"], B=3000)["cut"]
    assert np.allclose(out["cut"].reps, ours.reps, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_the_export_reader_refuses_the_wrong_export(monkeypatch):
    rng = np.random.default_rng(41)
    rp, gate, (loop, ds, lab, acc, draw), Wl = _real_export(rng, B=200)
    c = inf.h4_loop_counts(loop, ds, lab, acc, draw=draw)
    F = _frozen()
    # the real primary count is 20,000: an export of 200 is refused although its own flag says primary
    with pytest.raises(ValueError, match="primary count"):
        inf.h4_cut_from_export(rp, gate, c, Wl, **F)
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", 200)
    assert inf.h4_cut_from_export(rp, gate, c, **F)["cut"].B == 200
    for kw, msg in ((dict(namespace="scm"), "seed namespace"), (dict(primary=False), "primary count"),
                    (dict(primary_bootstrap=100), "primary count")):
        bad, *_ = _real_export(np.random.default_rng(41), B=200, **kw)
        with pytest.raises(ValueError, match=msg):
            inf.h4_cut_from_export(bad, gate, c, Wl, **F)
    # multiplicities of another seed: the pairing with the counts would break silently; refused
    other = _evaluator_multiplicities()(rp.index["strata"]["pooled"]["instances"], 200, np.random.default_rng(99))
    with pytest.raises(ValueError, match="not the export's resamples"):
        inf.h4_cut_from_export(rp, gate, c, other, **F)
    with pytest.raises(ValueError, match="not the export's resamples"):  # the right resamples in another loop order
        inf.h4_cut_from_export(rp, gate, c, Wl[:, ::-1], **F)
    with pytest.raises(ValueError, match=r"\(B, loops\)"):
        inf.h4_cut_from_export(rp, gate, c, Wl[:-1], **F)
    ix = rp.index
    for bad_seed in (_joint_seed("scm"), {**_joint_seed("real"), "parts": ["bootstrap", "real", "pooled"]},
                     {**_joint_seed("real"), "seed": 1}):
        good = ix["seed"]
        ix["seed"] = bad_seed
        with pytest.raises(ValueError, match="seed"):
            inf.h4_cut_from_export(rp, gate, c, **F)
        ix["seed"] = good

    def refused(bad_ix, msg, primary=True, **kw):
        with pytest.raises(ValueError, match=msg):
            inf.check_export(_FakeExport(bad_ix, {}), seed_namespace="real", primary=primary, **{**F, **kw})

    for bad_ix in ({**ix, "synthetic": True}, {**ix, "loop_namespaces": ["synthetic"]}, {**ix, "loop_namespaces": []},
                   {**ix, "loop_namespaces": ["main"]}):  # generated edits, or SCM loops under the real namespace
        refused(bad_ix, "loop records|namespaces")
    # an exploratory run's export (the review of 2026-10-16): pooled namespaces, two loops in a cell and n, or the
    # flag itself (an index that does not record it is refused too); for a primary or a secondary claim alike
    for bad_ix, msg in (({**ix, "loop_namespaces": ["real-x", "real-y"]}, "one data namespace"),
                        ({**ix, "max_loops_per_cell_and_n": 2}, "one loop per"),
                        ({k: v for k, v in ix.items() if k != "max_loops_per_cell_and_n"}, "one loop per"),
                        ({**ix, "exploratory": True}, "not exploratory"),
                        ({k: v for k, v in ix.items() if k != "exploratory"}, "not exploratory")):
        refused(bad_ix, msg)
        refused(bad_ix, msg, primary=False, confirmatory=True)
    # another evaluation's settings: the sensitivity analysis's edit set, another reference gate or scope, a missing
    # field; the free fields (B, its primary count, ci, chunk) may differ
    would = {**ix, "settings": {**ix["settings"], "edit_flag": "would_accept"}}
    refused(would, "edit_flag")
    refused(would, "sensitivity", expected_settings=would["settings"])  # even when it is what the caller expects
    for k, v in (("reference_gate", "effect_size_k2"), ("proposer_models", ["glm-5.3"]), ("pooled_from", [20000]),
                 ("gain_field", "dT_full_else_ll")):
        refused({**ix, "settings": {**ix["settings"], k: v}}, k)
    refused({**ix, "settings": {k: v for k, v in ix["settings"].items() if k != "pairs"}}, "pairs")
    inf.check_export(_FakeExport({**ix, "settings": {**ix["settings"], "ci": 0.9, "chunk": 7, "bootstrap": 20_000}},
                                 {}), seed_namespace="real", primary=True, **F)
    refused({**ix, "prereg_sha256": "e" * 64}, "PREREG")
    refused(ix, "PREREG", prereg_sha256="f" * 12)  # a prefix is not the frozen sha256
    refused(ix, "frozen settings and PREREG", expected_settings=None)
    refused(ix, "frozen settings and PREREG", prereg_sha256=None)
    with pytest.raises(TypeError):  # H4's read always passes them
        inf.h4_cut_from_export(rp, gate, c)
    with pytest.raises(ValueError, match="confirmatory"):
        inf.check_export(rp, seed_namespace="real", primary=True, confirmatory=False)
    # a descriptive read (not confirmatory) checks the format, seed and namespace only
    inf.check_export(_FakeExport({**ix, "synthetic": True, "exploratory": True}, {}), seed_namespace="real",
                     primary=False)
    with pytest.raises(ValueError, match="not a bottomless-gate-replicates-v2"):
        inf.check_export(_FakeExport({**ix, "format": "bottomless-gate-replicates-v1"}, {}), seed_namespace="real",
                         primary=False)
    st = ix["strata"]["pooled"]
    with pytest.raises(ValueError, match="datasets"):
        inf.h4_cut_from_export(rp, gate, {**c, "dataset": ["other"] * len(c["dataset"])}, Wl, **F)
    with pytest.raises(ValueError, match="draws"):
        inf.h4_cut_from_export(rp, gate, {**c, "draw": [k + 1 for k in c["draw"]]}, Wl, **F)
    with pytest.raises(ValueError, match="map onto"):
        inf.export_multiplicities(_FakeExport({**ix, "strata": {"pooled": {**st, "cells": st["cells"][:-1]}}}, {}),
                                  "pooled")
    st["gates"][gate]["edit_set"] = "subset"
    with pytest.raises(ValueError, match="every edit"):
        inf.h4_cut_from_export(rp, gate, c, Wl, **F)
    st["gates"][gate]["edit_set"] = "all"
    st["gates"]["greedy"]["edit_set_sha256"] = "other"
    with pytest.raises(ValueError, match="same edits"):
        inf.h4_cut_from_export(rp, gate, c, **F)
    st["gates"]["greedy"]["edit_set_sha256"] = "s"
    st["gates"]["greedy"]["point"]["native_rate"] = 0.99
    with pytest.raises(ValueError, match="greedy accepted"):
        inf.h4_cut_from_export(rp, gate, c, **F)
    st["gates"]["greedy"]["point"]["native_rate"] = 1.0
    with pytest.raises(ValueError, match="does not match"):
        inf.h4_cut_from_export(rp, gate, {**c, "fpr_gate": c["fpr_gate"] + 0.01}, Wl, **F)
    with pytest.raises(ValueError, match="loops"):
        inf.greedy_fpr_reps(c, st["loops"][:-1], Wl[:, :-1])


def _occam_export(rng, B=2000, same=True):
    """An SCM export with the Occam/fresh-seed pair on the edits both carry, per stratum (the gates' own arrays are
    on their own edits; with ``same`` False they differ)."""
    pair = "occam_B32&fresh_seed"
    index = {"format": inf.EXPORT_FORMAT, "seed_namespace": "scm", "primary": False, "B": B,
             "seed": _joint_seed("scm"), **_confirmatory_index("scm", B, "main"), "strata": {}}
    arrays = {}
    for st, (mo, mr) in {"n=200": (0.70, 0.69), "n=2000": (0.74, 0.75), "n>=2000": (0.75, 0.75),
                         "pooled": (0.73, 0.725)}.items():
        common = rng.normal(0, 0.01, B)  # one resample: the two gates move together
        arrays[f"{st}/{pair}/occam_B32/auc"] = mo + common + rng.normal(0, 0.004, B)
        arrays[f"{st}/{pair}/fresh_seed/auc"] = mr + common + rng.normal(0, 0.004, B)
        arrays[f"{st}/occam_B32/auc"] = mo + 0.05 + rng.normal(0, 0.02, B)  # own edits: not the pair's
        arrays[f"{st}/fresh_seed/auc"] = mr - 0.05 + rng.normal(0, 0.02, B)
        index["strata"][st] = {
            "gates": {"occam_B32": {"edit_set_sha256": "occ", "point": {"auc": mo + 0.05}},
                      "fresh_seed": {"edit_set_sha256": "occ" if same else "fs", "point": {"auc": mr - 0.05}}},
            "pairs": {pair: {"gates": ["occam_B32", "fresh_seed"], "point": {"occam_B32": {"auc": mo},
                                                                             "fresh_seed": {"auc": mr}}}}}
    return _FakeExport(index, arrays), arrays


def test_occam_from_the_export_reads_the_pair_arrays():
    """docs/prereg-open-items-2.md item 7: H3's Occam statement on the edits both gates carry, from the export's pair
    arrays (not the gates' own), whether or not the two gates scored the same edits; pooled secondary, single-n
    strata descriptive; an undefined pooled replicate counts against the claim (item 5)."""
    F = _frozen("scm")
    for same in (True, False):
        rp, arrays = _occam_export(np.random.default_rng(42), same=same)
        out = inf.occam_from_export(rp, **F)
        ev = out["pooled"]["evidence"]
        assert out["pooled"]["role"] == inf.SECONDARY and ev.point == pytest.approx(0.005)
        assert np.allclose(ev.reps, arrays["pooled/occam_B32&fresh_seed/occam_B32/auc"]
                           - arrays["pooled/occam_B32&fresh_seed/fresh_seed/auc"])
        assert ev.undefined == "against" and out["same_edits"]["pooled"] is same
        assert set(out["per_n"]) == {200, 2000}  # single-n strata only; n>=2000 is not a per-n reading
        assert all(v["role"] == inf.DESCRIPTIVE and v["evidence"].undefined == "drop" for v in out["per_n"].values())
        assert inf.bh_decide([("occam", out["pooled"]["claim"], ev)])[0]["passed"]
    # the pooled TOST is a pre-specified secondary claim: an export of generated edits, of an exploratory run, of
    # other settings or of another PREREG is refused (the review of 2026-10-16)
    ix = rp.index
    for bad, msg in (({**ix, "synthetic": True}, "loop records"), ({**ix, "loop_namespaces": ["synthetic"]},
                                                                    "loop records"),
                     ({**ix, "loop_namespaces": ["main", "pilot"]}, "one data namespace"),
                     ({**ix, "exploratory": True}, "not exploratory"), ({**ix, "max_loops_per_cell_and_n": 2},
                                                                       "one loop per"),
                     ({**ix, "settings": {**ix["settings"], "edit_flag": "would_accept"}}, "edit_flag"),
                     ({**ix, "prereg_sha256": "e" * 64}, "PREREG")):
        with pytest.raises(ValueError, match=msg):
            inf.occam_from_export(_FakeExport(bad, arrays), **F)
    with pytest.raises(TypeError):
        inf.occam_from_export(rp)
    del rp.index["strata"]["n=200"]["pairs"]["occam_B32&fresh_seed"]
    with pytest.raises(ValueError, match="not exported"):
        inf.occam_from_export(rp, **F)
    with pytest.raises(ValueError, match="seed namespace"):
        inf.occam_from_export(_FakeExport({**rp.index, "seed_namespace": "real"}, arrays), **F)


def test_undefined_replicates_count_against_every_claim_by_default():
    """docs/prereg-open-items-2.md item 5: the evidence a claim is judged on counts an undefined replicate against
    it, with its share reported; descriptive ratios leave it out."""
    assert inf.replicate_evidence(0.1, [0.1, np.nan]).undefined == "against"
    rp, _ = _occam_export(np.random.default_rng(43))
    F = _frozen("scm")
    rp.arrays["n=200/occam_B32/auc"][:5] = np.nan
    e = inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=False, **F)
    assert e.undefined == "against" and e.summary()["undefined_share"] == pytest.approx(5 / 2000)
    assert inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=False,
                               undefined="drop").undefined == "drop"
    with pytest.raises(ValueError, match="primary count"):  # a primary contrast's evidence needs B >= 20,000
        inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=True, **F)
    with pytest.raises(ValueError, match="seed namespace"):
        inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="real", primary=False, **F)
    # evidence a claim is judged on (undefined against it) is a confirmatory read: checked as such, secondary too
    with pytest.raises(ValueError, match="frozen settings and PREREG"):
        inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=False)
    syn = _FakeExport({**rp.index, "synthetic": True}, rp.arrays)
    with pytest.raises(ValueError, match="loop records"):
        inf.export_evidence(syn, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=False, **F)
    assert inf.export_evidence(syn, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=False,
                               undefined="drop").B == 2000  # a descriptive read of it is not refused
    with pytest.raises(ValueError, match="against the claim"):
        inf.export_evidence(rp, "n=200", "occam_B32", "auc", seed_namespace="scm", primary=True, undefined="drop")
    rs = _e1_rows(np.random.default_rng(44), arms=(("llm", 0.4),))
    assert inf.mean_boot(rs, "O_SU", B=20).undefined == "against"




def test_the_reader_on_the_evaluators_own_export(monkeypatch, tmp_path):
    """End to end with ``gates.evaluate`` (m1/prefreeze-gates, format v2; skipped where gates/ is older): a synthetic
    real-data evaluation exported to disk and read back; generated edits are refused for a claim, and with the index
    fields of a loop-record evaluation set as a stand-in, H4's cut from the export (greedy from the export, checked
    against per-loop counts from ``matched_points`` with draws, and against the frozen settings, here the
    ``EvalSettings`` defaults) equals ``h4_cut_boot``'s replicates on the export's cells; an SCM evaluation's Occam pair
    is read on the edits both gates carry. Synthetic edits only."""
    ev = pytest.importorskip("gates.evaluate")
    if getattr(ev, "REPLICATES_FORMAT", None) != inf.EXPORT_FORMAT:
        pytest.skip("gates/evaluate.py here does not write the v2 export (m1/prefreeze-gates does)")
    from gates.scores import GateSettings

    B = 300
    monkeypatch.setattr(inf, "PRIMARY_BOOTSTRAP", B)
    monkeypatch.setattr(ev, "PRIMARY_BOOTSTRAP", B)
    loops = ev.synthetic_loops(instances=4, loops_per_instance=3, ns=(200, 2000), proposals_per_loop=16)
    tab = ev.build_table(loops)
    s = ev.EvalSettings(bootstrap=B, primary_bootstrap=B, chunk=100, seed_namespace="real")
    _, rep = ev.evaluate_replicates(tab, s)
    w = ev.write_replicates(tmp_path / "real", rep)
    rp = ev.read_replicates(tmp_path / "real", json_sha256=w["json_sha256"])
    with pytest.raises(ValueError, match="loop records"):  # generated edits are never primary evidence
        inf.h4_cut_from_export(rp, "split_validation", {}, expected_settings=s, prereg_sha256=_PREREG)
    assert rp.index["max_loops_per_cell_and_n"] == 1 and rp.index["settings"] == s.to_json()
    # this test's stand-in for an evaluation of loop records under a frozen PREREG (gates.evaluate.run writes these)
    stand_in = dict(synthetic=False, exploratory=False, prereg_sha256=_PREREG)
    rp.index.update(loop_namespaces=["real-test"], **stand_in)
    gate = "split_validation"
    mp = ev.matched_points(tab, ev.strata_masks(tab, s)["pooled"], gate, s)
    c = inf.h4_loop_counts(mp["loop"].tolist(), mp["instance"].tolist(), mp["label"], mp["accept_gate"],
                           draw=mp["draw"].tolist())
    with pytest.raises(ValueError, match="edit_flag"):  # the sensitivity analysis's settings are not the frozen ones
        inf.h4_cut_from_export(rp, gate, c, expected_settings=ev.EvalSettings(
            bootstrap=B, primary_bootstrap=B, chunk=100, seed_namespace="real", edit_flag="would_accept"),
            prereg_sha256=_PREREG)
    out = inf.h4_cut_from_export(rp, gate, c, expected_settings=ev.EvalSettings(seed_namespace="real"),
                                 prereg_sha256=_PREREG)
    assert out["rebuilt"] and out["seed_string"] == "20261016/bootstrap/real/joint"
    boot = inf.h4_cut_boot(c, B=B, cells=rp.index["cells"])
    assert np.allclose(out["cut"].reps, boot["cut"].reps, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert np.array_equal(inf.export_multiplicities(rp, "pooled"), rp.multiplicities("pooled"))
    # the SCM export: Occam and fresh-seed replay on overlapping, different edits
    ext = [{"gate": g, "loop_id": lp.ctx.loop_id, "a": a, "score": float(lp.truth[a].dT) + off, "accept": True}
           for lp in loops for a in lp.truth for g, off, keep in (("occam_B32", 0.001, a % 2 == 0),
                                                                    ("fresh_seed", -0.001, a % 3 != 0)) if keep]
    tab2 = ev.build_table(loops, GateSettings(), ext)
    s2 = ev.EvalSettings(bootstrap=B, chunk=100)
    _, rep2 = ev.evaluate_replicates(tab2, s2)
    with pytest.raises(ValueError, match="loop records"):  # the pooled TOST is never judged on generated edits
        inf.occam_from_export(rep2, expected_settings=s2, prereg_sha256=_PREREG)
    rep2.index.update(loop_namespaces=["main"], **stand_in)
    occ = inf.occam_from_export(rep2, expected_settings=ev.EvalSettings(), prereg_sha256=_PREREG)
    assert not occ["same_edits"]["pooled"] and occ["pooled"]["role"] == inf.SECONDARY
    pr = "occam_B32&fresh_seed"
    assert np.allclose(occ["pooled"]["evidence"].reps, rep2.pair_reps("pooled", pr, "occam_B32", "auc")
                       - rep2.pair_reps("pooled", pr, "fresh_seed", "auc"), equal_nan=True)
