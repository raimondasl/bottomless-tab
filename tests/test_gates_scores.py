"""The score-only gates (gates/scores.py) on synthetic edits with known answers; no loop record is read."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.stats import binom, norm

from gates import EDIT_FLAG, EDIT_FLAGS, is_edit
from gates import scores as gs
from gates.scores import EditData, GateSettings, LoopContext

S = GateSettings()


def edit(d: np.ndarray, *, a: int = 1, t: int = 1, err=None, tr=None, prior=0, is_edit_=True) -> EditData:
    d = np.asarray(d, np.float64)
    return EditData(a=a, t=t, dV=float(d.mean()), sd_dV=float(d.std(ddof=1)), v_diff=d,
                    err_diff=None if err is None else np.asarray(err, np.int8),
                    tr_diff=None if tr is None else np.asarray(tr, np.float64), prior_accepts=prior, edit=is_edit_)


def ctx(n: int, K: int = 100, sigma0: float | None = 0.5, loop_id: str = "loop-x",
        starter_sd: float | None | str = "sigma0") -> LoopContext:
    """A loop context; the starter's validation-loss sd (Thresholdout's default unit) equals sigma0 unless given."""
    return LoopContext(loop_id, n, K, sigma0, sigma0 if starter_sd == "sigma0" else starter_sd)


# the edit set -------------------------------------------------------------------------------------------------------
def test_edit_set_contract():
    rec = {"a": 3, "status": "valid", "accepted": False, "would_accept": True}
    assert EDIT_FLAG in EDIT_FLAGS
    assert is_edit(rec, "F1", "would_accept") and not is_edit(rec, "F1", "accepted")
    assert not is_edit({**rec, "accepted": True}, "F3", "accepted")  # F1 edits only (PLAN §8.1)
    assert not is_edit({**rec, "a": 0, "accepted": True}, "F1", "accepted")  # index 0 is the starter
    assert not is_edit({**rec, "status": "failed", "accepted": True}, "F1", "accepted")
    with pytest.raises(ValueError):
        is_edit(rec, "F1", "label")


def test_gate_inputs_hold_no_truth():
    """No gate can read a label, a true risk or a private row: the inputs have no such field."""
    names = {f.name for f in dataclasses.fields(EditData)} | {f.name for f in dataclasses.fields(LoopContext)}
    assert not {x for x in names if "label" in x or "dT" in x or x.startswith("T") or "delta" in x or "priv" in x}


# greedy, effect size, Bonferroni --------------------------------------------------------------------------------------
def test_greedy():
    assert gs.greedy(edit([0.1, -0.05, 0.02])).accept
    e0 = EditData(a=1, t=1, dV=0.0, sd_dV=0.1)
    assert gs.greedy(e0).score == 0.0 and not gs.greedy(e0).accept


def test_effect_size_threshold_and_score():
    rng = np.random.default_rng(1)
    d = 0.05 + rng.standard_normal(400)
    e, c = edit(d), ctx(400)
    se = d.std(ddof=1) / 20
    for k in (0.5, 1.0, 2.0):
        o = gs.effect_size(e, c, k)
        assert o.score == pytest.approx(d.mean() / se, rel=1e-12)
        assert o.accept == (d.mean() > k * se)
    # exactly at k SE is a rejection (strict ">")
    at = EditData(a=1, t=1, dV=1.0 * 0.2, sd_dV=0.2 * 20, v_diff=None)
    assert gs.paired_se(at, 400) == pytest.approx(0.2)
    assert not gs.effect_size(at, c, 1.0).accept and gs.effect_size(at, c, 0.5).accept


def test_effect_size_zero_se():
    c = ctx(10)
    up = EditData(a=1, t=1, dV=0.1, sd_dV=0.0)
    same = EditData(a=1, t=1, dV=0.0, sd_dV=0.0)
    assert gs.effect_size(up, c, 2.0).score == math.inf and gs.effect_size(up, c, 2.0).accept
    assert gs.effect_size(same, c, 0.5).score == 0.0 and not gs.effect_size(same, c, 0.5).accept


def test_se_from_rows_when_record_lacks_it():
    d = np.array([0.3, -0.1, 0.2, 0.0])
    e = dataclasses.replace(edit(d), sd_dV=None)
    assert gs.paired_se(e, 4) == pytest.approx(d.std(ddof=1) / 2)


def test_bonferroni_is_effect_size_score_at_level_alpha_over_K():
    rng = np.random.default_rng(2)
    c = ctx(200, K=100)
    level = 0.05 / 100
    assert gs.bonferroni_level(c, S) == pytest.approx(level)
    for _ in range(50):
        e = edit(rng.normal(rng.uniform(-0.05, 0.4), 1.0, 200))
        b, z = gs.bonferroni(e, c, S), gs.effect_size(e, c, 1.0)
        assert b.score == z.score
        assert b.accept == (b.score >= norm.isf(level))


def test_mcnemar():
    c = ctx(100, K=50)
    err = np.array([1] * 30 + [-1] * 10 + [0] * 60)
    o = gs.bonferroni_mcnemar(edit(np.ones(100), err=err), c, S)
    assert o.score == pytest.approx(20 / math.sqrt(40))
    assert o.accept == (norm.sf(20 / math.sqrt(40)) <= 0.05 / 50)
    assert gs.discordant(edit(np.ones(100), err=err)) == (30, 10)


def test_mcnemar_when_no_row_flips():
    """n+ = n- = 0: z = 0 (the researcher's decision of 2026-10-15, freeze-list row 66; it was -inf), the score
    z_score gives a zero difference with zero SE and the limit at n+ = n-, never accepted (p = 1). So the edit ranks
    with the edits that flip rows evenly, above any that flips rows only the wrong way."""
    c = ctx(100, K=50)
    none = gs.bonferroni_mcnemar(edit(np.ones(100), err=np.zeros(100)), c, S)
    assert none.score == 0.0 and not none.accept and none.info == {"n_plus": 0, "n_minus": 0}
    assert none.score == gs.z_score(0.0, 0.0)
    even = gs.bonferroni_mcnemar(edit(np.ones(100), err=np.array([1] * 4 + [-1] * 4 + [0] * 92)), c, S)
    wrong = gs.bonferroni_mcnemar(edit(np.ones(100), err=np.array([-1] * 3 + [0] * 97)), c, S)
    assert even.score == none.score == 0.0 and wrong.score == pytest.approx(-math.sqrt(3)) and wrong.score < 0.0
    one = gs.bonferroni_mcnemar(edit(np.ones(100), err=np.array([1] + [0] * 99)), c, S)
    assert one.score == 1.0 > none.score and not one.accept
    out = gs.score_loop(c, [edit(np.ones(100), a=1, t=1, err=np.zeros(100), tr=np.zeros(100))], S)
    assert out[1]["bonferroni_mcnemar"].score == 0.0 and not out[1]["bonferroni_mcnemar"].accept


# split validation -------------------------------------------------------------------------------------------------
def test_split_masks_parity_nested_and_halves():
    A200, B200 = gs.split_masks(200)
    A2k, _ = gs.split_masks(2000)
    assert A200.sum() == B200.sum() == 100 and not (A200 & B200).any()
    assert np.array_equal(A2k[:200], A200)  # the validation sets are nested prefixes, and so are the halves
    A, B = gs.split_masks(7, "halves")
    assert A.tolist() == [True] * 4 + [False] * 3
    with pytest.raises(ValueError):
        gs.split_masks(1)


def test_split_validation_decision_and_score():
    c = ctx(4)
    d = np.array([0.4, 0.1, 0.2, -0.3])  # A = rows 0, 2: mean 0.3; B = rows 1, 3: mean -0.1
    o = gs.split_validation(edit(d), c, S)
    assert o.info["dV_A"] == pytest.approx(0.3) and o.info["dV_B"] == pytest.approx(-0.1)
    assert not o.accept and o.score == pytest.approx(-0.1)
    d2 = np.array([0.4, 0.1, 0.2, 0.3])
    o2 = gs.split_validation(edit(d2), c, S)
    assert o2.accept and o2.score == pytest.approx(0.2)
    assert gs.split_validation(edit(d2), c, dataclasses.replace(S, split_score="B")).score == pytest.approx(0.2)
    with pytest.raises(ValueError):
        gs.split_validation(edit(d2), ctx(5), S)  # rows must be n


# REUSE ------------------------------------------------------------------------------------------------------------
def test_reuse_delta_formula_and_union_bound():
    for t, p in ((1, 0), (5, 2), (40, 7)):
        direct = 0.05 / (t * (t + 1)) / ((p + 1) * (p + 2)) / math.comb(t - 1, p)
        assert math.exp(gs.reuse_log_delta(t, p, 0.05)) == pytest.approx(direct, rel=1e-10)
    # Theorem 1's sum over rounds and histories (K = 1): sum_t sum_p C(t-1, p) delta_{t,p} <= alpha
    total = sum(math.comb(t - 1, p) * math.exp(gs.reuse_log_delta(t, p, 0.05)) for t in range(1, 160)
                for p in range(t))
    assert total <= 0.05
    with pytest.raises(ValueError):
        gs.reuse_log_delta(3, 3, 0.05)


def test_second_moment_ucb_solves_eq5():
    for m2, n, L in ((0.0, 50, 3.0), (0.04, 200, 8.0), (0.5, 1000, 12.0)):
        q = gs.second_moment_ucb(m2, n, L)
        assert q >= m2
        assert n * gs._kl(m2, q) == pytest.approx(L, rel=1e-6)
    assert gs.second_moment_ucb(0.04, 200, 8.0) > gs.second_moment_ucb(0.04, 200, 4.0)
    assert gs.second_moment_ucb(1.0, 10, 1.0) == 1.0


def test_reuse_lcb_covers_the_mean():
    """An empirical check of Lemma A1's bound, independent of its derivation: over many samples of bounded Z with
    a known mean, lcb > mean happens at most delta of the time."""
    rng = np.random.default_rng(3)
    delta, n, trials, mu, sd = 0.2, 100, 2000, 0.1, 0.4
    L = math.log(2 / delta)
    a, b = (-1 - mu) / sd, (1 - mu) / sd  # E[clip(X, -1, 1)] for X ~ N(mu, sd^2), exactly
    mean = -norm.cdf(a) + norm.sf(b) + mu * (norm.cdf(b) - norm.cdf(a)) + sd * (norm.pdf(a) - norm.pdf(b))
    lcbs = np.array([gs.reuse_lcb(np.clip(mu + sd * rng.standard_normal(n), -1, 1), L) for _ in range(trials)])
    assert np.mean(lcbs > mean) <= delta
    assert np.all(lcbs < np.clip(mu + sd * rng.standard_normal((trials, n)), -1, 1).mean(axis=1) + 1.0)


def test_reuse_lcb_refuses_unbounded():
    with pytest.raises(ValueError):
        gs.reuse_lcb(np.array([0.5, 1.5]), 3.0)


def test_log_sign_pvalue_matches_scipy_and_does_not_underflow():
    for up, down in ((0, 0), (0, 5), (3, 2), (12, 4), (40, 10), (130, 70)):
        M = up + down
        expect = 1.0 if M == 0 else binom.sf(up - 1, M, 0.5)
        assert math.exp(gs.log_sign_pvalue(up, down)) == pytest.approx(expect, rel=1e-9, abs=1e-300)
    huge = gs.log_sign_pvalue(15000, 2000)
    assert math.isfinite(huge) and huge < -5000


def test_reuse_routes_and_history():
    rng = np.random.default_rng(4)
    n = 2000
    c = ctx(n)
    strong = [edit(0.5 + 0.2 * rng.standard_normal(n), a=2 * i + 1, t=2 * i + 1, prior=i,
                   err=np.where(rng.random(n) < 0.3, 1, 0)) for i in range(4)]
    out = gs.reuse(strong, c, S, "bounded")
    assert all(o.accept for o in out)  # a large, consistent improvement is certified
    assert [o.info["p"] for o in out] == [0, 1, 2, 3]  # p counts the gate's own promotions
    sign = gs.reuse(strong, c, S, "sign")
    assert all(o.accept for o in sign) and all(o.score >= 0 for o in sign)
    for e, o in zip(strong, sign):
        up, down = gs.discordant(e)
        ld = gs.reuse_log_delta(e.t, o.info["p"], 0.05)
        assert o.accept == (gs.log_sign_pvalue(up, down) <= math.log(0.5) + ld)
    weak = [edit(0.001 + 0.2 * rng.standard_normal(n), a=i + 1, t=i + 1, prior=i) for i in range(3)]
    w = gs.reuse(weak, c, S, "bounded")
    assert not any(o.accept for o in w) and [o.info["p"] for o in w] == [0, 0, 0]
    g = gs.reuse(weak, c, dataclasses.replace(S, reuse_history="greedy"), "bounded")
    assert [o.info["p"] for o in g] == [0, 1, 2]  # the loop's own acceptances


def test_reuse_bounded_decision_is_lcb_above_gamma():
    rng = np.random.default_rng(5)
    e = edit(0.3 + 0.1 * rng.standard_normal(500), t=3)
    o = gs.reuse([e], ctx(500), S, "bounded")[0]
    L = math.log(2) - gs.reuse_log_delta(3, 0, 0.05)
    assert o.score == pytest.approx(gs.reuse_lcb(e.v_diff / gs.L_MAX, L) * gs.L_MAX)
    assert o.accept == (o.score > 0)


def test_l_max_bounds_every_scored_loss():
    from bottomless import risk

    F = np.array([[1.0 - 1e-12, 1e-12, 0.0], [0.99901, 0.0, 0.0]])  # row sums within ROW_SUM_TOL of 1
    F = risk.check_proba(F, 2, 3)
    worst = risk.log_loss_rows(np.array([2, 2]), F)
    assert worst.max() <= gs.L_MAX


# Thresholdout ------------------------------------------------------------------------------------------------------
def tq(dV: float, dTR: float, a: int, n: int = 100) -> EditData:
    return EditData(a=a, t=a, dV=dV, sd_dV=1.0, v_diff=None, tr_diff=np.full(3000, dTR))


def test_thresholdout_answers_without_noise():
    """With negligible noise, the answer is the training mean unless the holdout differs by more than T."""
    s = dataclasses.replace(S, thresholdout_threshold=4.0, thresholdout_noise=1e-9)
    c = ctx(100, sigma0=0.5)  # unit 0.05, T = 0.2
    qs = [tq(0.01, 0.05, 1), tq(0.01, 0.5, 2), tq(-0.02, -0.1, 3)]
    out = gs.thresholdout(qs, c, s)
    assert out[0].score == pytest.approx(0.05) and not out[0].info["holdout"] and out[0].accept
    assert out[1].score == pytest.approx(0.01) and out[1].info["holdout"] and out[1].accept
    assert out[2].score == pytest.approx(-0.1) and not out[2].accept


def test_thresholdout_budget_and_exhaustion():
    s = dataclasses.replace(S, thresholdout_threshold=0.0, thresholdout_noise=1e-9, thresholdout_budget=2)
    qs = [tq(0.01, 1.0, a) for a in range(1, 6)]
    out = gs.thresholdout(qs, ctx(100), s)
    assert [o.info["holdout"] for o in out[:2]] == [True, True]
    assert all(o.info["exhausted"] and not o.accept and o.score == -math.inf for o in out[2:])


def test_thresholdout_reproducible_per_loop():
    qs = [tq(0.01 * a, 0.02 * a, a) for a in range(1, 30)]
    a1 = [o.score for o in gs.thresholdout(qs, ctx(100, loop_id="L1"), S)]
    a2 = [o.score for o in gs.thresholdout(qs, ctx(100, loop_id="L1"), S)]
    b = [o.score for o in gs.thresholdout(qs, ctx(100, loop_id="L2"), S)]
    assert a1 == a2 and a1 != b
    g = [o.score for o in gs.thresholdout(qs, ctx(100, loop_id="L1"),
                                          dataclasses.replace(S, thresholdout_distribution="gaussian"))]
    assert g != a1


def test_thresholdout_needs_its_unit():
    qs = [tq(0.01, 0.02, 1)]
    with pytest.raises(ValueError, match="starter"):
        gs.thresholdout(qs, ctx(100, sigma0=None), S)
    with pytest.raises(ValueError, match="sigma0"):
        gs.thresholdout(qs, ctx(100, sigma0=None, starter_sd=0.5), dataclasses.replace(S, thresholdout_unit="su"))
    out = gs.thresholdout(qs, ctx(100, sigma0=None), dataclasses.replace(S, thresholdout_unit="se"))
    assert len(out) == 1


def test_thresholdout_default_unit_is_the_starters_validation_spread():
    """The researcher's decision of 2026-10-13: by default T and sigma scale with the starter's per-row validation
    log-loss sd / sqrt(n), not with sigma0 (computed from the true P). Here the starter's sd is 0.5 and sigma0 a
    tenth of it: the default answers as the 'su' unit would with sigma0 = 0.5."""
    assert S.thresholdout_unit == "starter"
    s = dataclasses.replace(S, thresholdout_threshold=4.0, thresholdout_noise=1e-9)
    qs = [tq(0.01, 0.05, 1), tq(0.01, 0.5, 2), tq(0.01, 0.13, 3)]  # T = 0.2 at sd 0.5; 0.02 at sd 0.05
    default = gs.thresholdout(qs, ctx(100, sigma0=0.05, starter_sd=0.5), s)
    su = gs.thresholdout(qs, ctx(100, sigma0=0.5, starter_sd=0.05), dataclasses.replace(s, thresholdout_unit="su"))
    assert [o.info["holdout"] for o in default] == [o.info["holdout"] for o in su] == [False, True, False]
    assert [o.score for o in default] == pytest.approx([o.score for o in su])
    small = gs.thresholdout(qs, ctx(100, sigma0=0.5, starter_sd=0.05), s)  # T = 0.02: every query goes to holdout
    assert all(o.info["holdout"] for o in small)


# one loop ----------------------------------------------------------------------------------------------------------
def test_score_loop_every_gate_on_edits_only():
    rng = np.random.default_rng(6)
    n = 200
    props = []
    for a in range(1, 9):
        d = rng.normal(0.02, 0.3, n)
        props.append(edit(d, a=a, t=a, err=np.sign(d) * (rng.random(n) < 0.1), tr=rng.normal(0.03, 0.05, 3000),
                          prior=a // 2, is_edit_=a % 2 == 0))
    out = gs.score_loop(ctx(n), props, S)
    assert sorted(out) == [2, 4, 6, 8]
    for g in out.values():
        assert set(g) == set(gs.gate_names(S))
    # Thresholdout's "valid" queries: the other proposals use the same noise stream, so answers can differ
    v = gs.score_loop(ctx(n), props, dataclasses.replace(S, thresholdout_queries="valid"))
    assert sorted(v) == [2, 4, 6, 8]
    assert [v[a]["greedy"].score for a in v] == [out[a]["greedy"].score for a in out]


def test_score_loop_refuses_repeated_attempts():
    e = edit(np.ones(10) * 0.1)
    with pytest.raises(ValueError):
        gs.score_loop(ctx(10), [e, e], S)


def test_settings_validation_and_names():
    assert gs.gate_names(S)[:4] == ("greedy", "effect_size_k0.5", "effect_size_k1", "effect_size_k2")
    for bad in ({"split": "random"}, {"reuse_alpha": 0.0}, {"thresholdout_noise": 0.0},
                {"effect_size_ks": (1.0, 1.0)}, {"thresholdout_budget": -1}):
        with pytest.raises(ValueError):
            GateSettings(**bad)
    assert set(gs.SETTING_NOTES) == set(S.to_json())  # every setting has its documented source


# added by the adversarial review (2026-10-12): rules the tests above did not pin --------------------------------------
def test_split_validation_needs_both_halves():
    d = np.array([-0.4, 0.1, -0.2, 0.3])  # A = rows 0, 2: mean -0.3; B = rows 1, 3: mean 0.2
    o = gs.split_validation(edit(d), ctx(4), S)
    assert o.info["dV_A"] == pytest.approx(-0.3) and o.info["dV_B"] == pytest.approx(0.2)
    assert not o.accept and o.score == pytest.approx(-0.3)


def test_reuse_sign_level_is_rho_delta():
    """Round t = 1 with no promotion: delta = 0.05 / (1 * 2) / (1 * 2) = 0.0125 and rho delta = 0.00625. With 30
    discordant rows, n+ = 22 gives pi = P(Bin(30, 1/2) >= 22) = 0.00806 (between the two: rejected) and n+ = 23
    gives 0.00261 (accepted)."""
    n = 100
    for up, ok in ((22, False), (23, True)):
        err = np.array([1] * up + [-1] * (30 - up) + [0] * (n - 30))
        o = gs.reuse([edit(np.full(n, 0.1), t=1, err=err)], ctx(n), S, "sign")[0]
        assert math.exp(gs.log_sign_pvalue(up, 30 - up)) == pytest.approx(binom.sf(up - 1, 30, 0.5))
        assert o.accept is ok and (o.score >= 0) is ok


def figure1(queries, sigma: float, T: float, rng: np.random.Generator, budget=None) -> list:
    """Dwork et al. (arXiv 1506.02629 v2) Figure 1, written out again from the paper: gamma ~ Lap(2 sigma) once,
    then per query (None once the budget is spent) eta ~ Lap(4 sigma); if |E_h - E_t| > T + gamma + eta the answer
    is E_h + xi with xi ~ Lap(sigma), the budget falls by one and gamma is drawn again; else the answer is E_t."""
    T_hat = T + rng.laplace(0.0, 2.0 * sigma)
    out = []
    for E_h, E_t in queries:
        if budget is not None and budget < 1:
            out.append(None)
            continue
        eta = rng.laplace(0.0, 4.0 * sigma)
        if abs(E_h - E_t) > T_hat + eta:
            xi = rng.laplace(0.0, sigma)
            T_hat = T + rng.laplace(0.0, 2.0 * sigma)
            budget = None if budget is None else budget - 1
            out.append(E_h + xi)
        else:
            out.append(E_t)
    return out


def test_thresholdout_is_figure_1():
    """An independent replica of Figure 1 on the gate's own per-loop noise stream (the draws in the figure's order:
    gamma, then per query eta, and on a holdout answer xi then a fresh gamma) gives the same answers, with the noise
    at its default scale (sigma = one SU, T = 4 SU) and queries near the threshold, so both branches occur."""
    rng = np.random.default_rng(12)
    n, sigma0 = 100, 0.5
    unit = sigma0 / math.sqrt(n)
    qs = [tq(float(v), float(t), a) for a, (v, t) in
          enumerate(zip(rng.normal(0, 0.1, 60), rng.normal(0, 0.25, 60)), start=1)]
    pairs = [(q.dV, float(q.tr_diff.mean())) for q in qs]
    for budget in (None, 8):
        s = dataclasses.replace(S, thresholdout_budget=budget)
        got = gs.thresholdout(qs, ctx(n, sigma0=sigma0, loop_id="L9"), s)
        want = figure1(pairs, unit, 4.0 * unit, gs.loop_rng(S.seed, "L9", "thresholdout"), budget)
        if budget is None:
            assert 5 < sum(o.info["holdout"] for o in got) < 55
        else:
            assert sum(o.info["holdout"] for o in got) == budget and want[-1] is None
        for o, w in zip(got, want):
            if w is None:
                assert o.info["exhausted"] and o.score == -math.inf and not o.accept
            else:
                assert o.score == pytest.approx(w, rel=1e-12, abs=1e-15) and o.accept == (w > 0)
