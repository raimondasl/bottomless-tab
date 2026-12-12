"""analysis/mixed_model.py (PREREG freeze list row 49, item 9) against an independent second implementation
(``tests/reference_mixed.py``: dense REML by Nelder-Mead; the log-link likelihood by brute-force grid integration, with
one residual SD per row for the per-n and SU options, and its maximum, instance-only and nested), a closed form
(balanced one-way REML = ANOVA), simulations with known parameters (the LMM's and the log-link model's SEs against the
spread of their estimates; the log-link model's parameters recovered), the paired contrasts on the bootstrap's shared
cells, the refusals of pooled settings, every mixed model's t reference on instances − 1 df (open-items-3 item 3) with
its refusal below 2 instances, and H3's n = 200 Bonferroni over its two gates (item 1). Synthetic data only; no loop
record is read."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import stats

import reference_mixed as ref
from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import mixed_model as mm


def _lmm_data(seed, I=6, D=4, per=(1, 3), sd_u=0.7, sd_v=0.4, sd_e=1.0, arms=False):
    rng = np.random.default_rng(seed)
    y, X, inst, draw = [], [], [], []
    for i in range(I):
        u = rng.normal(0, sd_u)
        for d in range(D):
            v = rng.normal(0, sd_v)
            for k in range(int(rng.integers(per[0], per[1] + 1))):
                arm = k % 2 if arms else 0
                y.append(1.0 + 0.5 * arm + u + v + rng.normal(0, sd_e))
                X.append([1.0, float(arm)] if arms else [1.0])
                inst.append(f"i{i}")
                draw.append(d)
    return np.array(y), np.array(X), inst, draw


@pytest.mark.parametrize("seed,arms", [(1, False), (2, True), (3, True)])
def test_lmm_matches_dense_reference(seed, arms):
    y, X, inst, draw = _lmm_data(seed, arms=arms)
    fit = mm.lmm(y, X, inst, draw)
    r = ref.reml_dense(y, X, inst, draw)
    assert fit.draw_term
    np.testing.assert_allclose(fit.beta, r["beta"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(fit.cov, r["cov"], rtol=1e-3, atol=1e-6)
    assert fit.sd_resid == pytest.approx(r["sd_e"], rel=1e-3)
    assert fit.sd_instance == pytest.approx(r["sd_u"], rel=1e-3, abs=1e-3)
    assert fit.sd_draw == pytest.approx(r["sd_v"], rel=1e-3, abs=1e-3)
    assert fit.neg2ll == pytest.approx(r["neg2ll"], abs=1e-6)


def test_lmm_ml_matches_dense_reference_without_draw_term():
    # one row per cell: the draw intercept is left out (it cannot be told from the residual)
    y, X, inst, draw = _lmm_data(4, I=8, D=5, per=(1, 1))
    fit = mm.lmm(y, X, inst, draw)
    assert not fit.draw_term and fit.sd_draw is None
    r = ref.reml_dense(y, X, inst, draw, draw_term=False)
    np.testing.assert_allclose(fit.beta, r["beta"], rtol=1e-4)
    assert fit.wald([1.0]).se == pytest.approx(math.sqrt(r["cov"][0, 0]), rel=1e-3)


def test_lmm_converged_needs_a_successful_run_at_the_optimum(monkeypatch):
    """``converged``: some run that reported success reached the chosen optimum. With every optimiser run reporting
    failure it is False; with the chosen run's own flag False but another run successful at the same criterion it is
    True (the L-BFGS-B "ABNORMAL" line-search end at the optimum; ``tests/test_h4_mixed_sim.py`` has a real case)."""
    y, X, inst, draw = _lmm_data(1)
    fit = mm.lmm(y, X, inst, draw)
    assert fit.converged is True and json.dumps(fit.summary())  # a plain bool: the summary is JSON
    real = mm.optimize.minimize
    calls = []

    def first_abnormal(*a, **k):
        r = real(*a, **k)
        calls.append(k.get("method"))
        if len(calls) == 1:
            r.success, r.fun = False, r.fun - 1e-13  # the chosen run, a hair below the others, flagged abnormal
        return r

    monkeypatch.setattr(mm.optimize, "minimize", first_abnormal)
    assert mm.lmm(y, X, inst, draw).converged

    def all_fail(*a, **k):
        r = real(*a, **k)
        r.success = False
        return r

    monkeypatch.setattr(mm.optimize, "minimize", all_fail)
    assert not mm.lmm(y, X, inst, draw).converged


def test_lmm_balanced_one_way_is_anova():
    # balanced one-way random effects: REML equals the ANOVA estimates (when positive), and the mean's SE is
    # sqrt(MSB / N)
    rng = np.random.default_rng(5)
    I, n = 7, 5
    groups = {f"g{i}": list(2.0 + rng.normal(0, 0.8) + rng.normal(0, 1.0, n)) for i in range(I)}
    y = [x for v in groups.values() for x in v]
    inst = [g for g, v in groups.items() for _ in v]
    fit = mm.lmm(y, np.ones((len(y), 1)), inst, list(range(len(y))))
    vc = ls.variance_components(groups)
    assert vc["sd_between"] > 0
    assert fit.sd_instance == pytest.approx(vc["sd_between"], rel=1e-4)
    assert fit.sd_resid == pytest.approx(vc["sd_within"], rel=1e-4)
    grand = np.mean(y)
    msb = n * sum((np.mean(v) - grand) ** 2 for v in groups.values()) / (I - 1)
    assert fit.beta[0] == pytest.approx(grand)
    assert fit.wald([1.0]).se == pytest.approx(math.sqrt(msb / (I * n)), rel=1e-4)


def test_lmm_se_matches_spread_in_simulation():
    """The Wald SE is calibrated: over simulated datasets with known parameters the mean estimate is unbiased and the
    SD of the estimates is close to the mean SE (the normal reference; 8 instances)."""
    est, se = [], []
    for s in range(60):
        y, X, inst, draw = _lmm_data(100 + s, I=8, D=4, per=(2, 2), sd_u=0.5, sd_v=0.3, sd_e=1.0)
        f = mm.lmm(y, X, inst, draw)
        est.append(f.beta[0])
        se.append(f.wald([1.0]).se)
    est = np.array(est)
    true_sd = math.sqrt(0.5 ** 2 / 8 + 0.3 ** 2 / 32 + 1.0 / 64)
    assert abs(est.mean() - 1.0) < 3 * true_sd / math.sqrt(est.size)
    assert est.std(ddof=1) == pytest.approx(true_sd, rel=0.25)
    assert np.mean(se) == pytest.approx(true_sd, rel=0.25)


def test_arm_contrast_equals_paired_mean_on_balanced_cells():
    rng = np.random.default_rng(6)
    rows = []
    for i in range(5):
        u = rng.normal(0, 0.5)
        for d in range(4):
            v = rng.normal(0, 0.5)
            for arm, mu in (("llm", 1.0), ("tpe", 0.4)):
                rows.append({"instance_id": f"i{i}", "draw": d, "namespace": "main", "n_val": 200, "arm": "F1",
                             "proposer_label": arm, "O_SU": mu + u + v + rng.normal(0, 0.3)})
    fit = mm.fit_rows(rows, "O_SU", by_arm=True)
    w = mm.arm_contrast(fit, "F1/llm", "F1/tpe")
    pr = inf.paired([r for r in rows if r["proposer_label"] == "llm"], [r for r in rows if r["proposer_label"] == "tpe"],
                    "O_SU", B=50)
    assert w.point == pytest.approx(pr["contrast"].point, abs=1e-9)
    assert fit.names == ["F1/llm", "F1/tpe"]
    with pytest.raises(ValueError):
        fit.wald({"F1/c5": 1.0})


def _arm_rows(rng, arm, draws, I=3, mu=0.015, sd=0.004):
    rows = []
    for i in range(I):
        for d in draws:
            rows.append({"instance_id": f"i{i}", "draw": d, "namespace": "main", "n_val": 200, "K": 100, "arm": arm,
                         "proposer_label": "llm", "tgain": mu + 0.002 * i + 0.001 * d + rng.normal(0, sd),
                         "O_SU": rng.normal()})
    return rows


def test_paired_fit_uses_the_bootstraps_shared_cells_only():
    """Row 84's F0 against F1: F0 has draws 0-7 and F1 draws 0-9. The mixed model on the shared cells' contrasts gives
    the bootstrap's paired point (balanced cells); on every F1 row it would estimate another contrast."""
    rng = np.random.default_rng(16)
    f0, f1 = _arm_rows(rng, "F0", range(8)), _arm_rows(rng, "F1", range(10), mu=0.02)
    boot = inf.f0_f1(f0, f1, B=50)
    mixed = mm.f0_f1(f0, f1)
    assert mixed["n_pairs"] == boot["n_pairs"] == 24 and mixed["only_b"] == boot["only_b"] == 6
    assert mixed["contrast"].point == pytest.approx(boot["contrast"].point, abs=1e-9)
    assert mixed["claim"] == boot["claim"] == inf.at_least(0.0)
    assert mixed["role"] == boot["role"] == inf.PRIMARY
    every = mm.arm_contrast(mm.fit_rows(f0 + f1, "tgain", by_arm=True), "F0/llm", "F1/llm", 0.7)
    assert abs(every.point - boot["contrast"].point) > 3e-4  # F1's draws 8-9 pulled in
    tpe = [{**r, "proposer_label": "tpe", "O_SU": r["O_SU"] - 0.3 + rng.normal(0, 0.2)} for r in f1[:-3]]
    t, tb = mm.tpe_contrast(f1, tpe), inf.tpe_contrast(f1, tpe, B=50)
    assert t["n_pairs"] == tb["n_pairs"] == 27 and t["only_a"] == 3
    assert t["claim"] == tb["claim"] == inf.band(*inf.TPE_BAND)
    # unbalanced (instance i2 has 7 cells): the GLS intercept weights instances; it equals the cells' mean only when
    # the instance variance is 0, and it always lies between the instance means
    d = {}
    for p in tb["pairs"]:
        d.setdefault(p["instance_id"], []).append(p["d"])
    means = [np.mean(v) for v in d.values()]
    assert min(means) - 1e-12 <= t["contrast"].point <= max(means) + 1e-12
    if t["fit"].sd_instance < 1e-6:
        assert t["contrast"].point == pytest.approx(tb["contrast"].point, abs=1e-9)


def _cell_diffs(seed, I=8, D=10, mu=0.2, sd_u=0.4, sd_e=0.6, n_per=None):
    """Per-cell contrasts with a known mean mu, an instance effect (SD sd_u) and cell noise (SD sd_e): the rows of
    two arms on the same cells whose difference is d (arm a = b + d)."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for i in range(I):
        u = rng.normal(0, sd_u)
        for k in range((n_per or {}).get(i, D)):
            base = rng.normal(0, 1.0)  # a cell effect shared by the two arms: cancels in the difference
            dd = mu + u + rng.normal(0, sd_e)
            common = {"instance_id": f"i{i}", "draw": k, "namespace": "main", "n_val": 200, "K": 100, "arm": "F1"}
            b.append({**common, "proposer_label": "tpe", "O_SU": base})
            a.append({**common, "proposer_label": "llm", "O_SU": base + dd})
    return a, b


def test_paired_fit_is_intercept_only_with_instance_intercepts_against_the_dense_reference():
    """Open-items item 6 (a): the per-cell differences, intercept only, random instance intercepts and no draw term;
    the estimate, SE and SDs match the independent dense REML on the same differences."""
    a, b = _cell_diffs(21, n_per={0: 6, 3: 9})
    t = mm.tpe_contrast(a, b)
    f = t["fit"]
    assert not f.draw_term and f.names == ["contrast"] and f.n_cells == f.n_obs == len(a)
    d = np.array([ra["O_SU"] - rb["O_SU"] for ra, rb in zip(a, b)])
    inst = [r["instance_id"] for r in a]
    r = ref.reml_dense(d, np.ones((d.size, 1)), inst, list(range(d.size)), draw_term=False)
    assert t["contrast"].point == pytest.approx(float(r["beta"][0]), abs=1e-6)
    assert t["contrast"].se == pytest.approx(math.sqrt(r["cov"][0, 0]), rel=1e-3)
    assert f.sd_instance == pytest.approx(r["sd_u"], rel=1e-3, abs=1e-4)
    assert f.sd_resid == pytest.approx(r["sd_e"], rel=1e-3)


def test_paired_fit_recovers_known_parameters_and_its_se_is_calibrated():
    """Simulations with known parameters (open-items item 6 (a), (b)): the per-cell contrast's mean is recovered and
    the Wald SE matches the spread of the estimates, sqrt(sd_u² / I + sd_e² / (I D)) with balanced cells. The stacked
    fit (one mean per arm, a shared cell intercept), which the decision replaced, gives the same point on balanced
    cells but a smaller SE when the contrast varies by instance."""
    I, D, mu, sd_u, sd_e = 8, 10, 0.2, 0.4, 0.6
    true_sd = math.sqrt(sd_u ** 2 / I + sd_e ** 2 / (I * D))
    est, se, stacked_se = [], [], []
    for s in range(40):
        a, b = _cell_diffs(300 + s, I=I, D=D, mu=mu, sd_u=sd_u, sd_e=sd_e)
        t = mm.tpe_contrast(a, b)
        est.append(t["contrast"].point)
        se.append(t["contrast"].se)
        if s < 8:
            st = mm.arm_contrast(mm.fit_rows(a + b, "O_SU", by_arm=True), "F1/llm", "F1/tpe")
            assert st.point == pytest.approx(t["contrast"].point, abs=1e-9)
            stacked_se.append(st.se)
    est, se = np.array(est), np.array(se)
    assert abs(est.mean() - mu) < 3 * true_sd / math.sqrt(est.size)
    assert est.std(ddof=1) == pytest.approx(true_sd, rel=0.3)
    assert np.mean(se) == pytest.approx(true_sd, rel=0.2)
    assert np.mean(stacked_se) < 0.75 * np.mean(se[:8])
    # F0 against F1 in the same form: the contrast (T_0 - T_K)_F0 - 0.7 (T_0 - T_K)_F1 per shared cell
    rng = np.random.default_rng(22)
    f0, f1 = _arm_rows(rng, "F0", range(8), I=6), _arm_rows(rng, "F1", range(10), I=6, mu=0.02)
    m = mm.f0_f1(f0, f1)
    c = np.array([ra["tgain"] - 0.7 * rb["tgain"] for ra, rb in zip(*inf.shared_cells(f0, f1)[:2])])
    assert m["contrast"].point == pytest.approx(c.mean(), abs=1e-9) and not m["fit"].draw_term


def test_h2_share_mixed_side_is_the_mean_contrast_on_balanced_cells():
    rng = np.random.default_rng(17)
    rows = [{"instance_id": f"i{i}", "draw": d, "namespace": "main", "n_val": 200, "K": 100, "arm": "F1",
             "proposer_label": "llm", "vgain_SU": float(rng.uniform(0, 3)), "tgain_SU": float(rng.normal(0.3, 0.5))}
            for i in range(6) for d in range(4)]
    m = mm.h2_share(rows)
    assert m["contrast"].point == pytest.approx(np.mean([0.5 * r["vgain_SU"] - r["tgain_SU"] for r in rows]))
    assert m["claim"] == inf.at_least(0.0)
    with pytest.raises(ValueError, match="one n"):
        mm.h2_share(rows + [{**rows[0], "n_val": 2000}])
    with pytest.raises(ValueError, match="n = 200, K = 100"):  # one n, but not H2's
        mm.h2_share([{**r, "n_val": 2000} for r in rows])
    with pytest.raises(ValueError, match="n = 200, K = 100"):
        mm.h2_share([{**r, "K": 300} for r in rows])


def test_mixed_primary_contrasts_refuse_another_n_or_read_k():
    """The mixed-model sides of H2's TPE comparison and H3's F0 against F1 take reads at n = 200, K = 100 only, on both
    sides (review of 2026-10-15)."""
    rng = np.random.default_rng(19)
    f0, f1 = _arm_rows(rng, "F0", range(4)), _arm_rows(rng, "F1", range(4))
    tpe = [{**r, "proposer_label": "tpe"} for r in f1]
    for bad in ([{**r, "n_val": 2000} for r in f1], [{**r, "K": 300} for r in f1]):
        with pytest.raises(ValueError, match="LLM side"):
            mm.tpe_contrast(f1 + bad, tpe)
        with pytest.raises(ValueError, match="TPE side"):
            mm.tpe_contrast(f1, tpe + [{**r, "proposer_label": "tpe"} for r in bad])
        with pytest.raises(ValueError, match="F0 side"):
            mm.f0_f1(f0 + [{**r, "arm": "F0"} for r in bad], f1)
        with pytest.raises(ValueError, match="F1 side"):
            mm.f0_f1(f0, f1 + bad)
    assert mm.f0_f1(f0, f1)["n_pairs"] == 12 and mm.tpe_contrast(f1, tpe)["n_pairs"] == 12


def test_mixed_fits_refuse_pooled_settings_and_duplicate_cells():
    rng = np.random.default_rng(18)
    d1 = [{**r, "disclosure": "D1"} for r in _arm_rows(rng, "F1", range(4))]
    d2 = [{**r, "disclosure": "D2"} for r in d1]
    with pytest.raises(ValueError, match="one arm"):
        mm.fit_rows(d1 + d2, "tgain")
    with pytest.raises(ValueError, match="two loops"):
        mm.fit_rows(d1 + d1[:1], "tgain", by_arm=True)
    with pytest.raises(ValueError, match="one arm"):
        mm.paired_fit(d1 + d2, d1, "tgain")
    o = [{**r, "O": 0.01, "sigma0": 0.5} for r in d1]
    with pytest.raises(ValueError, match="one arm"):
        mm.loglink_rows(o + [{**r, "disclosure": "D2"} for r in o])
    with pytest.raises(ValueError, match="two loops"):
        mm.loglink_rows(o + o[:1])


def test_best_gate_is_the_full_sample_lowest_matched_dfpr():
    dfpr = {"split": -0.08, "replay": -0.11, "trcv": -0.20, "judge": 0.01}
    assert mm.best_gate(dfpr, ["split", "replay"]) == "replay"  # n = 200: H3's two named gates only
    assert mm.best_gate(dfpr, list(dfpr)) == "trcv"
    assert mm.best_gate({"a": -0.1, "b": -0.1}, ["b", "a"]) == "b"  # a tie: the first candidate
    with pytest.raises(ValueError):
        mm.best_gate(dfpr, ["split", "occam"])  # a candidate not computed: the caller's error
    with pytest.raises(ValueError):
        mm.best_gate(dfpr, [])
    # docs/prereg-open-items-2.md item 5: an undefined candidate is skipped, as in the bootstrap's selection
    assert mm.best_gate({"split": math.nan, "replay": -0.02}, ["split", "replay"]) == "replay"
    assert mm.best_gate({"split": None, "replay": 0.03}, ["split", "replay"]) == "replay"
    # every candidate undefined on the full sample: a data outcome, not an error (the review of 2026-10-16); the
    # mixed-model side is then not testable (PREREG section 3.1): p = 1 in its Holm run, "not supported (not testable)"
    for undefined in ({"a": math.nan}, {"a": None, "b": math.inf}):
        assert mm.best_gate(undefined, list(undefined)) is None
    rng = np.random.default_rng(70)
    good = inf.Boot(0.06, rng.normal(0.06, 0.01, 20000))
    res = inf.decide([inf.Test("H3 n=200", inf.at_least(0.05), good, inf.NotTestable("every candidate undefined")),
                      inf.Test("share", inf.at_least(0.0), good, inf.Wald(1.0, 0.1))])
    assert res[0]["status"] == "not supported (not testable)" and res[0]["mixed"]["p"] == 1.0
    assert res[1]["status"] == "supported" and res[1]["mixed"]["rank"] == 0


def test_gate_loop_differences_mean_is_the_matched_fpr_difference():
    from gates.evaluate import matched_weights

    rng = np.random.default_rng(7)
    loops = np.repeat(np.arange(12), 15)
    label = rng.random(loops.size) < 0.4
    s_gate = label * 0.8 + rng.normal(0, 1, loops.size)
    s_ref = label * 0.3 + rng.normal(0, 1, loops.size)
    m = 50.0
    wg, wr = matched_weights(s_gate, m), matched_weights(s_ref, m)
    order, d = mm.gate_loop_differences(list(loops), label, wg, wr)
    dfpr = (wg * ~label).sum() / m - (wr * ~label).sum() / m
    assert order == list(range(12))
    assert d.mean() == pytest.approx(dfpr)
    with pytest.raises(ValueError):
        mm.gate_loop_differences(list(loops), label, wg, wr * 0.5)


def _loglink_data(seed, I, D, a, b, sig, tu, tw, ns=(200, 2000, 20000)):
    rng = np.random.default_rng(seed)
    O, n, ii, dd = [], [], [], []
    for i in range(I):
        u = rng.normal(0, tu)
        for d in range(D):
            w = rng.normal(0, tw) if tw else 0.0
            for nv in ns:
                O.append(math.exp(a + u + w + b * math.log(nv)) + rng.normal(0, sig))
                n.append(nv)
                ii.append(f"i{i}")
                dd.append(d)
    return np.array(O), np.array(n), ii, dd


A_TRUE = math.log(0.02) + 0.5 * math.log(200)  # E[O] = 0.02 at n = 200 (b = -0.5)


def test_loglink_loglik_matches_grid_integration():
    O, n, ii, dd = _loglink_data(8, I=3, D=2, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.2)
    for sd_v in (None, 0.2):
        for nodes in (10, 20):
            ll = mm.loglink_loglik(O, n, ii, dd, a=A_TRUE, b=-0.5, sigma=0.004, sd_instance=0.3, sd_draw=sd_v,
                                   nodes=nodes)
            g = ref.loglink_grid(O, n, ii, dd, A_TRUE, -0.5, 0.004, 0.3, sd_v, points=801 if sd_v else 3201)
            assert ll == pytest.approx(g, abs=2e-4)
    # away from the truth (a mode far from the prior's centre) the adaptive nodes still agree
    ll = mm.loglink_loglik(O, n, ii, dd, a=A_TRUE + 0.4, b=-0.45, sigma=0.006, sd_instance=0.5, sd_draw=0.1)
    g = ref.loglink_grid(O, n, ii, dd, A_TRUE + 0.4, -0.45, 0.006, 0.5, 0.1, points=801)
    assert ll == pytest.approx(g, abs=2e-4)


def test_loglink_tiny_draw_sd_is_the_instance_only_model():
    O, n, ii, dd = _loglink_data(9, I=4, D=3, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.0)
    kw = dict(a=A_TRUE, b=-0.5, sigma=0.004, sd_instance=0.3)
    assert mm.loglink_loglik(O, n, ii, dd, sd_draw=1e-7, **kw) == \
        pytest.approx(mm.loglink_loglik(O, n, ii, None, **kw), abs=1e-6)


def test_loglink_fit_matches_grid_maximum():
    O, n, ii, dd = _loglink_data(10, I=6, D=2, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.0)
    fit = mm.loglink(O, n, ii, dd, residual="common", draw_term=False)
    x = ref.loglink_fit_grid(O, n, ii, [A_TRUE - 0.2, -0.4, math.log(0.005), math.log(0.2)])
    assert fit.converged and fit.quadrature_check < 1e-3
    assert fit.b == pytest.approx(x[1], abs=2e-3)
    assert fit.a == pytest.approx(x[0], abs=2e-2)
    assert fit.sigma[0] == pytest.approx(math.exp(x[2]), rel=2e-3)
    assert fit.sd_instance == pytest.approx(math.exp(x[3]), rel=2e-2)


def test_loglink_nested_fit_matches_grid_maximum():
    """The draw-term model's optimum against the brute-force grid likelihood maximised by Nelder-Mead from a start of
    its own (tiny data: 3 instances x 2 draws x 3 n)."""
    O, n, ii, dd = _loglink_data(15, I=3, D=2, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.2)
    fit = mm.loglink(O, n, ii, dd, residual="common")
    assert fit.converged and not fit.at_boundary and not fit.held_flat
    x = ref.loglink_fit_grid(O, n, ii, [A_TRUE - 0.2, -0.4, math.log(0.005), math.log(0.3), math.log(0.15)], draw=dd,
                             points=81)
    assert fit.b == pytest.approx(x[1], abs=1e-4)
    assert fit.a == pytest.approx(x[0], abs=1e-3)
    assert fit.sigma[0] == pytest.approx(math.exp(x[2]), rel=1e-3)
    assert fit.sd_instance == pytest.approx(math.exp(x[3]), rel=1e-3)
    assert fit.sd_draw == pytest.approx(math.exp(x[4]), rel=1e-3)
    at_grid = ref.loglink_grid(O, n, ii, dd, *x[:2], *np.exp(x[2:]), points=801)
    at_fit = ref.loglink_grid(O, n, ii, dd, fit.a, fit.b, fit.sigma[0], fit.sd_instance, fit.sd_draw, points=801)
    assert at_grid - at_fit < 1e-5 and at_fit == pytest.approx(-0.5 * fit.neg2ll, abs=1e-4)


def test_loglink_per_n_and_su_likelihoods_match_grid_integration():
    """The two residual options' likelihoods against the grid with one residual SD per row."""
    O, n, ii, dd = _loglink_data(16, I=3, D=2, a=A_TRUE, b=-0.5, sig=0.003, tu=0.3, tw=0.2)
    per_n = {200: 0.006, 2000: 0.003, 20000: 0.0015}
    rng = np.random.default_rng(16)
    s0 = {(i, d): float(rng.uniform(0.3, 0.6)) for i in set(ii) for d in set(dd)}
    su = np.array([s0[(i, d)] / math.sqrt(v) for i, d, v in zip(ii, dd, n)])
    for sd_v, pts in ((None, 3201), (0.2, 801)):
        kw = dict(a=A_TRUE, b=-0.5, sd_instance=0.3, sd_draw=sd_v)
        ll = mm.loglink_loglik(O, n, ii, dd, sigma=[per_n[v] for v in sorted(per_n)], **kw)
        g = ref.loglink_grid(O, n, ii, dd, A_TRUE, -0.5, [per_n[v] for v in n], 0.3, sd_v, points=pts)
        assert ll == pytest.approx(g, abs=2e-4)
        ll = mm.loglink_loglik(O, n, ii, dd, sigma=1.1, su=su, **kw)
        g = ref.loglink_grid(O, n, ii, dd, A_TRUE, -0.5, 1.1 * su, 0.3, sd_v, points=pts)
        assert ll == pytest.approx(g, abs=2e-4)


def test_loglink_se_is_calibrated_in_simulation():
    """The log-link model's Wald SE for b against the spread of b̂ when the model holds (one σ, 24 data sets of
    8 instances x 3 draws x 3 n; the normal reference)."""
    est, se = [], []
    for s in range(24):
        O, n, ii, dd = _loglink_data(500 + s, I=8, D=3, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.2)
        f = mm.loglink(O, n, ii, dd, residual="common")
        assert f.se_b is not None
        est.append(f.b)
        se.append(f.se_b)
    est, se = np.array(est), np.array(se)
    assert abs(est.mean() + 0.5) < 3 * est.std(ddof=1) / math.sqrt(est.size)
    assert np.mean(se) == pytest.approx(est.std(ddof=1), rel=0.3)
    assert np.mean(np.abs(est + 0.5) <= 1.959963984540054 * se) >= 0.8


def test_loglink_su_residual_is_the_default():
    """Loop noise of one SU at every n (σ0 per draw): the SU residual (the decided default, open-items item 5)
    recovers b and an SD of about 1 SU."""
    rng = np.random.default_rng(3)
    rows = []
    for i in range(8):
        u = rng.normal(0, 0.3)
        for d in range(4):
            s0, w = float(rng.uniform(0.3, 0.6)), rng.normal(0, 0.2)
            for nv in (200, 2000, 20000):
                rows.append({"instance_id": f"i{i}", "draw": d, "namespace": "sim", "n_val": nv, "arm": "F1",
                             "proposer_label": "sim", "sigma0": s0,
                             "O": (1.5 * math.exp(u + w) + rng.normal()) * s0 / math.sqrt(nv)})
    fit = mm.loglink_rows(rows)
    assert fit.residual == "su" and "log_sigma_su" in fit.names and fit.sigma_ns is None
    assert fit.converged and abs(fit.b + 0.5) < 3 * fit.se_b
    assert fit.sigma[0] == pytest.approx(1.0, rel=0.2)
    su = [r["sigma0"] / math.sqrt(r["n_val"]) for r in rows]
    O, n, ii, dd = ([r[k] for r in rows] for k in ("O", "n_val", "instance_id", "draw"))
    assert mm.loglink(O, n, ii, dd, su=su).b == pytest.approx(fit.b, abs=1e-12)
    assert mm.loglink_rows(rows, residual="su").b == pytest.approx(fit.b, abs=1e-12)
    with pytest.raises(ValueError):
        mm.loglink(O, n, ii, dd)  # the default needs each row's SU
    with pytest.raises(ValueError):
        mm.loglink(O, n, ii, dd, residual="common", su=su)
    with pytest.raises(ValueError):
        mm.loglink(O, n, ii, dd, residual="su", su=[0.0] * len(su))


def test_loglink_recovers_known_parameters():
    O, n, ii, dd = _loglink_data(11, I=12, D=10, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.2)
    fit = mm.loglink(O, n, ii, dd, residual="common")
    assert fit.converged and fit.quadrature_check < 1e-3 and not fit.at_boundary
    assert abs(fit.b + 0.5) < 3 * fit.se_b and fit.se_b < 0.05
    assert fit.sigma[0] == pytest.approx(0.004, rel=0.15)
    assert fit.sd_instance == pytest.approx(0.3, abs=0.15)
    assert fit.sd_draw == pytest.approx(0.2, abs=0.08)
    w = fit.wald_b()
    assert w.p(inf.band(*inf.H1_BAND)) < 0.05 and w.passes(inf.band(*inf.H1_BAND), 0.05)


def test_loglink_zero_draw_sd_is_held_at_the_boundary():
    O, n, ii, dd = _loglink_data(12, I=8, D=4, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.0)
    fit = mm.loglink(O, n, ii, dd, residual="common")
    assert fit.sd_draw < 0.05
    if fit.at_boundary:
        assert fit.at_boundary == ["log_sd_draw"] and fit.sd_draw == 0.0 and "log_sd_draw" not in fit.names
    elif fit.held_flat:
        assert fit.held_flat == ["log_sd_draw"] and "log_sd_draw" not in fit.names
    assert fit.se_b is not None and abs(fit.b + 0.5) < 3 * fit.se_b
    inst_only = mm.loglink(O, n, ii, dd, residual="common", draw_term=False)
    assert fit.b == pytest.approx(inst_only.b, abs=0.01)
    assert fit.se_b == pytest.approx(inst_only.se_b, rel=0.1)


def test_loglink_doubles_the_nodes_until_the_quadrature_check_passes(monkeypatch):
    O, n, ii, dd = _loglink_data(14, I=6, D=3, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.0)
    base = mm.loglink(O, n, ii, dd, residual="common", draw_term=False)
    assert base.nodes == mm.NODES and base.quadrature_check <= mm.QC_TOL
    monkeypatch.setattr(mm, "QC_TOL", 0.0)  # never accurate enough: the nodes double up to the most allowed
    more = mm.loglink(O, n, ii, dd, residual="common", draw_term=False)
    assert more.nodes == mm.NODES_MAX
    assert more.b == pytest.approx(base.b, abs=1e-4) and more.se_b == pytest.approx(base.se_b, rel=1e-2)


def test_loglink_per_n_residual_option():
    O, n, ii, dd = _loglink_data(13, I=8, D=4, a=A_TRUE, b=-0.5, sig=0.004, tu=0.3, tw=0.0)
    fit = mm.loglink(O, n, ii, dd, residual="per_n", draw_term=False)
    assert fit.sigma_ns == [200, 2000, 20000] and len(fit.sigma) == 3 and fit.residual == "per_n"
    assert all(s == pytest.approx(0.004, rel=0.3) for s in fit.sigma)
    with pytest.raises(ValueError):
        mm.loglink(O, n, ii, dd, residual="by_k")


# H1's failure rule (open-items item 5) --------------------------------------------------------------------------------
def _h1_rows(seed, I=6, D=3):
    """F1 loops at K = 100 (``inference.reads`` fields) with optimism of one SU at every n around 1.5 SU."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(I):
        u = rng.normal(0, 0.3)
        for d in range(D):
            s0, w = float(rng.uniform(0.3, 0.6)), rng.normal(0, 0.2)
            for nv in (200, 2000, 20000):
                rows.append({"instance_id": f"i{i}", "draw": d, "namespace": "sim", "n_val": nv, "K": 100, "arm": "F1",
                             "proposer_label": "sim", "sigma0": s0,
                             "O": (1.5 * math.exp(u + w) + rng.normal()) * s0 / math.sqrt(nv)})
    return rows


def test_h1_mixed_is_the_su_fit_once(monkeypatch):
    rows = _h1_rows(41)
    out = mm.h1_mixed(rows)
    assert not out["failed"] and out["why"] is None and out["residual"] == "su" and out["role"] == inf.PRIMARY
    assert out["fit"].residual == "su" and out["claim"] == inf.band(*inf.H1_BAND)
    assert isinstance(out["evidence"], inf.Wald) and out["evidence"].point == pytest.approx(out["fit"].b)
    assert out["evidence"].se == pytest.approx(out["fit"].se_b)
    assert out["fit"].summary()["quadrature_ok"] is True
    assert out["n_loops"] == len(rows)
    calls = []
    real = mm.loglink

    def counting(*a, **k):
        calls.append(k.get("residual"))
        return real(*a, **k)

    monkeypatch.setattr(mm, "loglink", counting)
    mm.h1_mixed(rows + [{**rows[0], "n_val": 500, "draw": 99}])  # an n outside H1's three is left out
    assert calls == ["su"]


def test_h1_mixed_fails_without_a_positive_definite_hessian_and_is_not_refitted(monkeypatch):
    """Forced failure: every Hessian is negative definite, so none remains positive definite after the flat SDs are
    held. H1's mixed evidence is not available, the claim is "not supported (mixed model failed)" although the
    bootstrap would support it, and nothing is refitted with another specification."""
    rows = _h1_rows(42)
    calls = []
    real = mm.loglink

    def counting(*a, **k):
        calls.append(k.get("residual"))
        return real(*a, **k)

    monkeypatch.setattr(mm, "_hessian", lambda f, x, h=1e-4: -np.eye(x.size))
    monkeypatch.setattr(mm, "loglink", counting)
    out = mm.h1_mixed(rows)
    assert out["failed"] and out["why"] == "no positive definite Hessian for b" and calls == ["su"]
    assert out["fit"].se_b is None and not out["fit"].converged
    assert isinstance(out["evidence"], inf.MixedFailed) and out["evidence"].why == out["why"]
    rng = np.random.default_rng(42)
    boot = inf.Boot(-0.5, rng.normal(-0.5, 0.03, 20000))
    res = inf.decide([inf.Test("H1 slope", out["claim"], boot, out["evidence"])])[0]
    assert res["status"] == "not supported (mixed model failed)" and res["bootstrap"]["passed"]


def test_h1_mixed_fails_when_the_fit_does_not_converge(monkeypatch):
    """Forced failure: the optimiser stops after one step, so the gradient at the reported optimum is not small."""
    rows = _h1_rows(43)
    real = mm.optimize.minimize

    def one_step(*a, **k):
        k["options"] = {**k.get("options", {}), "maxiter": 1}
        return real(*a, **k)

    monkeypatch.setattr(mm.optimize, "minimize", one_step)
    out = mm.h1_mixed(rows)
    assert out["failed"] and isinstance(out["evidence"], inf.MixedFailed) and not out["fit"].converged
    assert out["why"] in ("no positive definite Hessian for b",
                          "the fit did not converge (the gradient at the optimum is not small)")


def test_h1_mixed_fails_on_the_gradient_check_alone(monkeypatch):
    """Forced failure of the gradient check only (review of 2026-10-15): every optimiser result is moved 0.05 off its
    optimum in a (the intercept), so the Hessian there is still positive definite and b has an SE, but the largest
    gradient of the scaled −log L is far above ``GRAD_TOL``. The reason is "did not converge", not the Hessian's."""
    rows = _h1_rows(45)
    real = mm.optimize.minimize

    def off(*a, **k):
        r = real(*a, **k)
        r.x = r.x + np.eye(r.x.size)[0] * 0.05
        return r

    monkeypatch.setattr(mm.optimize, "minimize", off)
    out = mm.h1_mixed(rows)
    f = out["fit"]
    assert f.se_b is not None and math.isfinite(f.se_b) and not f.converged
    assert out["failed"] and out["why"] == "the fit did not converge (the gradient at the optimum is not small)"
    assert isinstance(out["evidence"], inf.MixedFailed)


def test_h1_mixed_fails_on_a_numerical_error(monkeypatch):
    """An error raised inside the fit (its body, after the inputs are checked) is raised as FitError and is a fit
    that did not converge: the claim is "not supported (mixed model failed)"."""
    def boom(*a, **k):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(mm, "_loglink_fit", boom)
    out = mm.h1_mixed(_h1_rows(44, I=2, D=1))
    assert out["failed"] and out["fit"] is None and "LinAlgError" in out["why"]
    with pytest.raises(mm.FitError):
        mm.loglink_rows(_h1_rows(44, I=2, D=1))

    def value_error(*a, **k):  # scipy's ValueError inside the fit (e.g. a non-finite value) is a fit outcome
        raise ValueError("array must not contain infs or NaNs")

    monkeypatch.setattr(mm, "_loglink_fit", value_error)
    out = mm.h1_mixed(_h1_rows(44, I=2, D=1))
    assert out["failed"] and isinstance(out["evidence"], inf.MixedFailed) and "ValueError" in out["why"]


def test_h1_mixed_fails_when_the_quadrature_check_stays_above_tolerance(monkeypatch):
    """docs/prereg-open-items-2.md item 4: a quadrature check still above QC_TOL at NODES_MAX is a failure (it was
    reported only before); the nodes are doubled up to NODES_MAX first, and nothing is refitted otherwise."""
    rows = _h1_rows(47)
    monkeypatch.setattr(mm, "QC_TOL", 0.0)  # never accurate enough
    out = mm.h1_mixed(rows)
    f = out["fit"]
    assert f.nodes == mm.NODES_MAX and not f.quadrature_ok and f.se_b is not None and f.converged
    assert out["failed"] and "quadrature check" in out["why"] and isinstance(out["evidence"], inf.MixedFailed)
    assert f.summary()["failure"] == out["why"]


def test_h1_mixed_refuses_a_wrong_input_before_the_fit(monkeypatch):
    """A wrong input is the caller's error, refused with a ValueError before any fit, never "mixed model failed"."""
    rows = _h1_rows(46, I=3, D=2)
    calls = []
    monkeypatch.setattr(mm, "loglink", lambda *a, **k: calls.append(1))
    bad = [rows[:-1] + [{**rows[-1], "K": 300}],  # a read at another K
           rows[:-1] + [{**rows[-1], "sigma0": 0.0}],  # no SU
           rows[:-1] + [{**rows[-1], "O": math.nan}],
           rows + rows[:1],  # two loops in a cell
           rows + [{**rows[0], "proposer_label": "other", "draw": 7}],  # two settings
           [{**r, "n_val": 500} for r in rows]]  # no loop at H1's n
    for b in bad:
        with pytest.raises(ValueError):
            mm.h1_mixed(b)
    assert calls == []


# H4's FPR cut against greedy (open-items item 6 (c)) ------------------------------------------------------------------
def _real_counts(seed, datasets=6, loops=20, p_pos=0.3, tpr=0.8, fa=0.3, sd_ds=0.0, per_cell=1, sd_draw=0.0):
    """Real-data greedy loops: ``loops`` per dataset, ``per_cell`` of them in each (dataset, draw) cell (2: a draw's
    loops at n = 200 and 2,000), with a draw effect of SD ``sd_draw`` on the gate's false-acceptance rate."""
    rng = np.random.default_rng(seed)
    loop, ds, lab, acc, draw = [], [], [], [], []
    for d in range(datasets):
        f = float(np.clip(fa + rng.normal(0, sd_ds), 0.02, 0.98))
        fd = {}
        for j in range(loops):
            k = j // per_cell
            if k not in fd:  # the stream of the data before draws were added when sd_draw is 0
                fd[k] = float(np.clip(f + rng.normal(0, sd_draw), 0.02, 0.98)) if sd_draw > 0 else f
            m = int(rng.integers(5, 30))
            y = rng.random(m) < p_pos
            a = np.where(y, rng.random(m) < tpr, rng.random(m) < fd[k])
            loop += [f"ds{d}-l{j}"] * m
            ds += [f"ds{d}"] * m
            draw += [k] * m
            lab += y.tolist()
            acc += a.tolist()
    lab, acc = np.array(lab), np.array(acc)
    return inf.h4_loop_counts(loop, ds, lab, acc, draw=draw), lab, acc


def test_gate_greedy_loop_differences_mean_is_the_pooled_fpr_difference():
    c, lab, acc = _real_counts(51)
    direct = (acc & ~lab).sum() / acc.sum() - (~lab).sum() / lab.size
    N, A, L = lab.size, acc.sum(), 120
    fg, fr = (acc & ~lab).sum() / acc.sum(), (~lab).sum() / lab.size
    fixed = mm.gate_greedy_loop_differences(c, "fixed")
    delta = mm.gate_greedy_loop_differences(c, "delta")
    for d in (fixed, delta):
        assert d.size == c["L"] == 120 and d.mean() == pytest.approx(direct, abs=1e-12)
    # by hand on one loop: (FP_gate,l N / A - FP_greedy,l) L / N, and the linearisation
    assert fixed[0] == pytest.approx((c["FPg_l"][0] * N / A - c["FPgr_l"][0]) * L / N)
    assert delta[0] == pytest.approx(fg - fr + L * ((c["FPg_l"][0] - fg * c["A_l"][0]) / A
                                                    - (c["FPgr_l"][0] - fr * c["N_l"][0]) / N))
    assert delta.std() < fixed.std()  # the linearisation removes the part that moves with the loop's acceptances
    with pytest.raises(ValueError, match="accepts no edit"):
        mm.gate_greedy_loop_differences({**c, "A": 0.0}, "fixed")
    with pytest.raises(ValueError, match="per_loop"):
        mm.gate_greedy_loop_differences(c, "ratio")
    with pytest.raises(ValueError):  # the matched comparator refuses unequal acceptance, as before
        mm.gate_loop_differences(list(range(lab.size)), lab, acc.astype(float), np.ones(lab.size))


def test_h4_fpr_cut_is_the_decided_specification():
    """docs/prereg-open-items-2.md item 2 (decided 2026-10-15): the delta method's per-loop value with a t reference
    on datasets - 1 = 5 df, pinned and used by default, with no refusal; the result says so. Counts without each
    loop's draw are refused (item 1's draw-within-dataset intercept), as are an unknown option and one dataset."""
    c, _, _ = _real_counts(53)
    assert mm.H4_PER_LOOP == "delta" and mm.H4_REFERENCE == "t"
    out = mm.h4_fpr_cut(c)
    assert out["per_loop"] == "delta" and out["reference"] == "t" and out["df"] == 5.0 and out["decided"]
    assert out["evidence"].df == 5.0 and not out["failed"] and out["why"] is None
    d = mm.gate_greedy_loop_differences(c, "delta")
    assert np.array_equal(out["d"], d)
    sim = mm.h4_fpr_cut(c, per_loop="fixed", reference="normal")  # the simulation's options only
    assert not sim["decided"] and sim["role"] == mm.EXPLORATORY_SPEC and out["role"] == inf.PRIMARY
    with pytest.raises(ValueError, match="reference"):
        mm.h4_fpr_cut(c, reference="z")
    with pytest.raises(ValueError, match="per_loop"):
        mm.h4_fpr_cut(c, per_loop="ratio")
    with pytest.raises(ValueError, match="draw"):
        mm.h4_fpr_cut({**c, "draw": None})
    one = {**c, "datasets": 1}
    with pytest.raises(ValueError, match="2 datasets"):
        mm.h4_fpr_cut(one)


def test_h4_fpr_cut_is_not_testable_when_the_cut_is_undefined(monkeypatch):
    """PREREG section 3.1 (the review of 2026-10-16): when row 86's cut is undefined on the full sample, because the
    gate accepts none of the real accepted edits (FPR_gate undefined) or greedy promotes no false edit (FPR_greedy is
    0, so every per-loop value would be 0), no model is fitted and both methods' evidence has no point: p = 1, the
    claim never passes, and ``decide`` reports "not supported (not testable)"; the 30% point is never read on the FPR
    difference instead of the ratio."""
    rng = np.random.default_rng(56)
    loop = [f"ds{d}-l{j}" for d in range(6) for j in range(4) for _ in range(5)]
    ds = [x.split("-")[0] for x in loop]
    draw = [int(x.split("-l")[1]) // 2 for x in loop]
    lab = rng.random(len(loop)) < 0.3
    acc = rng.random(len(loop)) < 0.5
    fits = []
    monkeypatch.setattr(mm, "lmm", lambda *a, **k: fits.append(1))
    for name, la, ac in (("gate accepts nothing", lab, np.zeros(len(loop), bool)),
                         ("no false edit", np.ones(len(loop), bool), acc)):
        c = inf.h4_loop_counts(loop, ds, la, ac, draw=draw)
        assert c["cut"] is None, name
        out = mm.h4_fpr_cut(c)
        ev = out["evidence"]
        assert isinstance(ev, inf.NotTestable) and out["undefined"] and not out["failed"] and out["fit"] is None, name
        assert ev.p(inf.H4_CUT) == 1.0 and not ev.passes(inf.H4_CUT, 0.05) and out["role"] == inf.PRIMARY
        boot = inf.h4_cut_boot(c, cells=list(zip(c["dataset"], c["draw"])), B=50)["cut"]
        assert boot.point is None
        res = inf.decide([inf.Test("H4", inf.H4_CUT, boot, ev)])[0]
        assert res["status"] == "not supported (not testable)" and res["not_testable"] == ["bootstrap", "mixed"]
    assert "FPR_greedy is 0" in out["undefined"] and fits == []  # no fit of all-zero per-loop values
    # counts whose acceptance total says nothing was accepted are read the same way
    c, _, _ = _real_counts(53)
    empty = mm.h4_fpr_cut({**c, "A": 0.0})
    assert isinstance(empty["evidence"], inf.NotTestable) and "accepts no real edit" in empty["undefined"]


def test_h4_fpr_cut_has_the_draw_within_dataset_intercept():
    """Item 1's draw-within-dataset intercept: with a draw's two loops (n = 200 and 2,000) in one (dataset, draw)
    cell, the fit has the draw term, and its estimate and SE match the independent dense REML with random dataset and
    draw intercepts on the same per-loop values; with one loop per cell the term drops out."""
    c, _, _ = _real_counts(54, per_cell=2, sd_ds=0.05, sd_draw=0.08)
    out = mm.h4_fpr_cut(c)
    f = out["fit"]
    assert f.draw_term and f.n_cells == 60 and f.n_obs == 120 and f.n_instances == 6
    r = ref.reml_dense(out["d"], np.ones((120, 1)), c["dataset"], c["draw"], draw_term=True)
    assert out["beta"].point == pytest.approx(float(r["beta"][0]), abs=1e-6)
    assert out["beta"].se == pytest.approx(math.sqrt(r["cov"][0, 0]), rel=1e-3)
    assert f.sd_draw == pytest.approx(r["sd_v"], rel=1e-3, abs=1e-4)
    assert out["evidence"].df == 5.0 and out["evidence"].point == pytest.approx(-out["beta"].point)
    assert not mm.h4_fpr_cut(_real_counts(54)[0])["fit"].draw_term


def test_h4_fpr_cut_mixed_model_against_the_dense_reference_and_balanced_mean():
    """Intercept only, random dataset intercepts, no draw term; on 20 loops per dataset (balanced) the intercept is
    the mean of d, i.e. FPR_gate - FPR_greedy, for both per-loop values; the dense REML on the same d agrees; the
    evidence is oriented as the cut (positive: the gate is better) with the 30% point read on row 86's ratio; the t
    reference uses datasets - 1 df."""
    c, lab, acc = _real_counts(52, sd_ds=0.06)
    for per_loop in mm.H4_PER_LOOP_OPTIONS:
        out = mm.h4_fpr_cut(c, per_loop=per_loop, reference="normal")
        f = out["fit"]
        assert not f.draw_term and f.n_instances == 6 and f.n_obs == 120 and f.names == ["fpr_gate_minus_greedy"]
        assert out["per_loop"] == per_loop and out["df"] is None
        assert out["beta"].point == pytest.approx(out["mean_d"], abs=1e-9)
        assert out["beta"].point == pytest.approx(c["fpr_gate"] - c["fpr_greedy"], abs=1e-9)
        r = ref.reml_dense(out["d"], np.ones((120, 1)), c["dataset"], list(range(120)), draw_term=False)
        assert out["beta"].point == pytest.approx(float(r["beta"][0]), abs=1e-6)
        assert out["beta"].se == pytest.approx(math.sqrt(r["cov"][0, 0]), rel=1e-3)
        ev = out["evidence"]
        assert ev.point == pytest.approx(-out["beta"].point) and ev.se == out["beta"].se
        assert ev.condition_point == pytest.approx(c["cut"]) and out["claim"] == inf.H4_CUT
        lo, hi = out["beta"].interval(0.95)
        assert ev.rejects(inf.H4_CUT, 0.05) == (hi < 0)  # the gate-better side of β's interval
        assert ev.passes(inf.H4_CUT, 0.05) == ((hi < 0) and c["cut"] >= 0.30)
        t = mm.h4_fpr_cut(c, per_loop=per_loop, reference="t")
        assert t["df"] == 5.0 and t["evidence"].df == 5.0 and t["evidence"].se == pytest.approx(ev.se)
        assert t["evidence"].interval(0.95)[1] - t["evidence"].point == \
            pytest.approx(stats.t.ppf(0.975, 5) * ev.se)


def test_h4_fpr_cut_recovers_known_parameters_and_both_ses_against_the_spread():
    """Known parameters: label 1 with probability 0.3; the gate accepts positives with 0.8 and negatives with 0.3
    (+ a dataset effect); FPR_greedy = 0.7, FPR_gate = 0.21 / 0.45 = 0.467 at the mean, so the difference is about
    -0.233 and the cut about 1/3. Over 40 simulated sets of 6 datasets x 20 loops the estimate is unbiased for the
    pooled difference (the same point for both per-loop values). With N / A fixed the Wald SE is larger than the
    spread of the estimate, because the gate's false promotions and its acceptances move together (a ratio), which
    a fixed denominator ignores; the linearisation's SE is close to the spread (``analysis/h4_mixed_sim.py`` has the
    full simulation)."""
    est, se_fixed, se_delta, cut = [], [], [], []
    for s in range(40):
        c, _, _ = _real_counts(600 + s, sd_ds=0.0)
        fx = mm.h4_fpr_cut(c, per_loop="fixed", reference="normal")
        de = mm.h4_fpr_cut(c, per_loop="delta", reference="normal")
        assert fx["beta"].point == pytest.approx(de["beta"].point, abs=1e-9)
        est.append(fx["beta"].point)
        se_fixed.append(fx["beta"].se)
        se_delta.append(de["beta"].se)
        cut.append(fx["cut"])
    est = np.array(est)
    assert abs(est.mean() - (0.21 / 0.45 - 0.7)) < 0.02
    assert np.mean(cut) == pytest.approx(1 / 3, abs=0.03)
    sd = est.std(ddof=1)
    assert 1.3 * sd < np.mean(se_fixed) < 2.6 * sd
    assert np.mean(se_delta) == pytest.approx(sd, rel=0.3)


# the failure rule, one for every mixed model (docs/prereg-open-items-2.md item 4) --------------------------------------
def _gate_edits(seed, I=6, D=5, ns=(2000, 20000), sd_u=0.08):
    """Per-edit inputs of one pooled stratum (``gates.evaluate.matched_points``' shape): each (instance, draw) cell
    has a loop at each n of ``ns``; the gate's matched weights beat the reference's on false promotions, with an
    instance effect."""
    from gates.evaluate import matched_weights

    rng = np.random.default_rng(seed)
    loop, inst, draw, lab = [], [], [], []
    for i in range(I):
        for d in range(D):
            for n in ns:
                m = int(rng.integers(8, 20))
                loop += [f"i{i}-d{d}-n{n}"] * m
                inst += [f"i{i}"] * m
                draw += [d] * m
                lab += (rng.random(m) < 0.4).tolist()
    lab = np.array(lab)
    u = {f"i{i}": rng.normal(0, sd_u * 10) for i in range(I)}
    s_gate = lab * 1.0 + np.array([u[k] for k in inst]) * ~lab + rng.normal(0, 1, lab.size)
    s_ref = lab * 0.4 + rng.normal(0, 1, lab.size)
    m = float(round(0.4 * lab.size))
    return loop, inst, draw, lab, matched_weights(s_gate, m), matched_weights(s_ref, m)


def test_gate_contrast_has_instance_and_draw_intercepts_against_the_dense_reference():
    """H3's gate contrast in a pooled stratum (a draw's loops at two n): intercept only, random instance and
    (instance, draw) intercepts; the per-loop values' mean is the matched FPR difference, the estimate matches the
    dense REML; at one n each cell holds one loop and the draw term drops out; a loop without a draw index is a cell
    of its own, as in the evaluator."""
    loop, inst, draw, lab, wg, wr = _gate_edits(61)
    out = mm.gate_contrast(loop, inst, draw, lab, wg, wr)
    neg = ~np.asarray(lab)
    assert out["mean_d"] == pytest.approx(float((wg * neg).sum() - (wr * neg).sum()) / float(wr.sum()))
    none = mm.gate_contrast(loop, inst, [None] * len(draw), lab, wg, wr)
    assert none["fit"].n_cells == none["fit"].n_obs == 60 and not none["fit"].draw_term
    f = out["fit"]
    assert not out["failed"] and f.draw_term and f.n_cells == 30 and f.n_obs == 60 and out["role"] == inf.PRIMARY
    order, d = mm.gate_loop_differences(loop, lab, wg, wr)
    cell = {k: (i, dd) for k, i, dd in zip(loop, inst, draw)}
    r = ref.reml_dense(d, np.ones((d.size, 1)), [cell[k][0] for k in order], [cell[k][1] for k in order])
    assert out["contrast"].point == pytest.approx(float(r["beta"][0]), abs=1e-6)
    assert out["contrast"].se == pytest.approx(math.sqrt(r["cov"][0, 0]), rel=1e-3)
    # a t reference on instances - 1 = 5 df (docs/prereg-open-items-3.md item 3, decided 2026-10-17; this was row
    # 49's normal reference, df None, before); the point and SE above are unchanged by it
    assert out["contrast"].df == 5.0 and out["df"] == 5.0 and out["instances"] == 6
    one = [k.endswith("n2000") for k in loop]
    sub = [np.asarray(x)[one] for x in (loop, inst, draw, lab, wg, wr)]
    m = float(sub[5].sum())
    from gates.evaluate import matched_weights
    o1 = mm.gate_contrast(sub[0], sub[1], sub[2], sub[3], matched_weights(sub[4] + 0.0, m),
                          matched_weights(sub[5] + 0.0, m))
    assert not o1["fit"].draw_term
    with pytest.raises(ValueError, match="two"):
        mm.gate_contrast(loop, inst, [0] + list(draw[1:]) if draw[0] != 0 else [1] + list(draw[1:]), lab, wg, wr)


# H3's best gate on the mixed-model side: the full-sample caller (h3_best_gate_contrast) ------------------------------
def _h3_points(gate, seed, ns=(2000, 20000), flip=False):
    """One gate's per-edit points in one stratum, in ``gates.evaluate.matched_points``' shape, and their matched FPR
    difference (gate − k = 1); ``flip`` swaps the two weights, so the gate is the worse one."""
    loop, inst, draw, lab, wg, wr = _gate_edits(seed, ns=ns)
    if flip:
        wg, wr = wr, wg
    lab = np.asarray(lab, bool)
    p = {"gate": gate, "reference_gate": "effect_size_k1", "loop": np.array(loop), "instance": np.array(inst),
         "draw": np.array(draw, dtype=object), "namespace": np.array(["scm"] * len(loop), dtype=object),
         "label": lab, "w_gate": wg, "w_ref": wr}
    return p, float((wg * ~lab).sum() - (wr * ~lab).sum()) / float(wr.sum())


def test_h3_candidates_per_stratum_are_item_7s_in_section_7_2_order():
    """Open-items item 7: at n = 200 only split-validation and fresh-seed replay, in the pooled n >= 2,000 stratum every
    ranked gate (row 70) but the reference itself, in PREREG section 7.2's order, by the evaluator's names; the
    strata are the evaluator's labels; a gate H3 does not name at n = 200 is never chosen there, however low."""
    from gates import evaluate as ge, judge, occam, replay, scores

    assert mm.H3_CANDIDATES["n=200"] == ("split_validation", "fresh_seed")
    assert mm.H3_RANKED == ("effect_size_k1", "split_validation", "train_cv", "fresh_seed", "thresholdout",
                            "reuse_sign", "bonferroni_mcnemar", "llm_judge", "fresh_agent_recovery", "occam_B32")
    assert mm.H3_CANDIDATES["n>=2000"] == mm.H3_RANKED[1:] and mm.H3_REFERENCE not in mm.H3_CANDIDATES["n>=2000"]
    assert set(mm.H3_CANDIDATES) == {"n=200", f"n>={ge.EvalSettings().pooled_from[0]}"}
    assert mm.H3_REFERENCE == ge.EvalSettings().reference_gate
    names = {*scores.gate_names(), *replay.RESULT_GATE.values(), judge.RESULT_GATE, occam.result_gate(0),
             occam.result_gate(32)}
    assert set(mm.H3_RANKED) <= names
    for g in ("greedy", "effect_size_k0.5", "effect_size_k2", "reuse", "bonferroni", "occam_B16", "occam_B64"):
        assert all(g not in c for c in mm.H3_CANDIDATES.values()), g  # not ranked (row 70)
    p200, v200 = _h3_points("fresh_seed", 71, ns=(200,))
    dfpr = {g: 0.05 for g in mm.H3_RANKED}
    dfpr.update(effect_size_k1=0.0, train_cv=-0.5, occam_B32=-0.4, split_validation=v200 + 0.01, fresh_seed=v200)
    out = mm.h3_best_gate_contrast("n=200", dfpr, {"fresh_seed": p200})
    assert out["chosen"] == "fresh_seed" and out["candidates"] == ["split_validation", "fresh_seed"]
    assert list(out["matched_dfpr"]) == ["split_validation", "fresh_seed"] and out["role"] == inf.PRIMARY
    # n >= 2,000: every candidate worse than k = 1; the reference is not a candidate, so the best of the others is
    pw, vw = _h3_points("bonferroni_mcnemar", 72, flip=True)
    assert vw > 0
    worse = {**{g: vw + 0.03 for g in mm.H3_RANKED}, "effect_size_k1": 0.0, "bonferroni_mcnemar": vw}
    out = mm.h3_best_gate_contrast("n>=2000", worse, {"bonferroni_mcnemar": pw})
    assert out["chosen"] == "bonferroni_mcnemar" and out["evidence"].point > 0
    assert out["candidates"] == list(mm.H3_RANKED[1:])
    for bad in ("pooled", "n=2000", "n=20000", "n>=200"):
        with pytest.raises(ValueError, match="strata"):
            mm.h3_best_gate_contrast(bad, dfpr, {"fresh_seed": p200})


def test_h3_best_gate_contrast_choice_and_tie_rule():
    """The lowest full-sample matched_dfpr is chosen; a tie goes to the earlier gate in section 7.2's order, whatever
    the input's order; an undefined candidate is skipped; only the chosen gate's points are read."""
    pts, v = _h3_points("thresholdout", 73)
    dfpr = {g: v + 0.1 for g in mm.H3_RANKED}
    dfpr.update(effect_size_k1=0.0, thresholdout=v, llm_judge=v)  # a tie: Thresholdout (5th) before the judge (8th)
    seen = []

    def get(g):
        seen.append(g)
        return {"thresholdout": pts, "llm_judge": {**pts, "gate": "llm_judge"}}[g]

    out = mm.h3_best_gate_contrast("n>=2000", dict(reversed(list(dfpr.items()))), get)
    assert out["chosen"] == "thresholdout" and out["ties"] == ["thresholdout", "llm_judge"] and seen == ["thresholdout"]
    seen.clear()
    out = mm.h3_best_gate_contrast("n>=2000", {**dfpr, "thresholdout": math.nan}, get)  # skipped: the judge is next
    assert out["chosen"] == "llm_judge" and out["ties"] == ["llm_judge"] and seen == ["llm_judge"]
    po = {**pts, "gate": "occam_B32"}
    with pytest.raises(ValueError, match="not its matched_dfpr"):  # chosen at v − 0.01, but its points give v
        mm.h3_best_gate_contrast("n>=2000", {**dfpr, "occam_B32": v - 0.01}, {"occam_B32": po})
    out = mm.h3_best_gate_contrast("n>=2000", {**dfpr, "occam_B32": v}, {"occam_B32": po, "thresholdout": pts})
    assert out["chosen"] == "thresholdout"  # tied with the judge and Occam at v: the earliest of the three
    assert out["ties"] == ["thresholdout", "llm_judge", "occam_B32"]
    p200, v200 = _h3_points("split_validation", 74, ns=(200,))
    tie200 = {"split_validation": v200, "fresh_seed": v200}
    out = mm.h3_best_gate_contrast("n=200", dict(reversed(list(tie200.items()))), {"split_validation": p200})
    assert out["chosen"] == "split_validation" and out["ties"] == ["split_validation", "fresh_seed"]


def test_h3_best_gate_contrast_is_not_testable_when_every_candidate_is_undefined(monkeypatch):
    """PREREG sections 3.1 and 8 (Claude's choice there): every candidate undefined on the full sample, so best_gate
    returns None; nothing is fitted and no points are read, the evidence is NotTestable (p = 1), and decide reports
    "not supported (not testable)" for the mixed model while the other tests keep their places. A candidate not
    computed at all is the caller's error."""
    fits = []
    monkeypatch.setattr(mm, "lmm", lambda *a, **k: fits.append(1))

    def never(g):
        raise AssertionError("no points are read when no gate is chosen")

    rng = np.random.default_rng(75)
    cases = (("n=200", {"split_validation": None, "fresh_seed": math.nan}, inf.at_most(-0.05), -0.08),
             ("n>=2000", {**{g: math.nan for g in mm.H3_RANKED}, "effect_size_k1": 0.0, "occam_B32": math.inf,
                          "train_cv": None}, inf.at_least(-0.05), 0.0))
    for stratum, vals, claim, centre in cases:
        out = mm.h3_best_gate_contrast(stratum, vals, never)
        ev = out["evidence"]
        assert isinstance(ev, inf.NotTestable) and out["chosen"] is None and out["contrast"] is None
        assert out["fit"] is None and not out["failed"] and stratum in out["undefined"] and out["ties"] == []
        assert ev.p(claim) == 1.0 and not ev.passes(claim, 0.05)
        boot = inf.Boot(centre, rng.normal(centre, 0.005, 20000))
        res = inf.decide([inf.Test(f"H3 {stratum}", claim, boot, ev),
                          inf.Test("share", inf.at_least(0.0), inf.Boot(0.5, rng.normal(0.5, 0.05, 20000)),
                                   inf.Wald(1.0, 0.1))])
        assert res[0]["status"] == "not supported (not testable)" and res[0]["not_testable"] == ["mixed"]
        assert res[0]["mixed"]["p"] == 1.0 and res[0]["bootstrap"]["passed"]  # the bootstrap alone would pass
        assert res[1]["status"] == "supported" and res[1]["mixed"]["rank"] == 0
    assert fits == []
    with pytest.raises(ValueError, match="not all computed"):
        mm.h3_best_gate_contrast("n=200", {"split_validation": -0.1}, never)  # fresh-seed replay missing
    with pytest.raises(ValueError, match="not all computed"):
        mm.h3_best_gate_contrast("n>=2000", {g: -0.1 for g in mm.H3_RANKED if g != "llm_judge"}, never)


def test_h3_best_gate_contrast_evidence_is_the_chosen_gates_gate_contrast(monkeypatch):
    """The evidence is gate_contrast on the chosen gate's points (one fit), at n = 200 (no draw term) and in the pooled
    stratum (draw-within-instance intercepts); under the failure rule it is MixedFailed; points that are not the
    chosen gate's against k = 1, pool namespaces or do not reproduce its matched_dfpr are refused before any fit."""
    calls = []
    real_fit = mm._lmm_fit

    def counting(*a, **k):
        calls.append(1)
        return real_fit(*a, **k)

    monkeypatch.setattr(mm, "_lmm_fit", counting)
    for stratum, ns, chosen in (("n=200", (200,), "split_validation"),
                                ("n>=2000", (2000, 20000), "fresh_agent_recovery")):
        pts, v = _h3_points(chosen, 76, ns=ns)
        dfpr = {**{g: v + 0.02 for g in mm.H3_RANKED}, chosen: v}
        calls.clear()
        out = mm.h3_best_gate_contrast(stratum, dfpr, {chosen: pts})
        assert calls == [1]  # one fit: the chosen gate's
        gc = mm.gate_contrast(pts["loop"], pts["instance"], pts["draw"], pts["label"], pts["w_gate"], pts["w_ref"])
        ev, ref_ev = out["evidence"], gc["contrast"]
        assert isinstance(ev, inf.Wald) and not out["failed"] and out["why"] is None and out["chosen"] == chosen
        assert ev.point == pytest.approx(ref_ev.point, rel=1e-12, abs=1e-15)
        # a t reference on instances - 1 = 5 df (docs/prereg-open-items-3.md item 3; df None, the normal reference,
        # before), and at n = 200 the Bonferroni over the two named gates (item 1), on the evidence only
        assert ev.se == pytest.approx(ref_ev.se, rel=1e-12) and ev.df == ref_ev.df == out["df"] == 5.0
        assert ev.multiplicity == out["multiplicity"] == (2 if stratum == "n=200" else 1) and ref_ev.multiplicity == 1
        assert out["contrast"]["mean_d"] == pytest.approx(v) and out["contrast"]["loops"] == gc["loops"]
        assert out["fit"] is out["contrast"]["fit"] and out["fit"].draw_term == (len(ns) > 1)
        calls.clear()
        for bad, match in (({**pts, "gate": "train_cv"}, "not"), ({**pts, "reference_gate": "greedy"}, "not"),
                           ({**pts, "namespace": np.array(["scm"] * (len(pts["loop"]) - 1) + ["main"])}, "namespaces"),
                           ({**pts, "w_gate": pts["w_ref"]}, "not its matched_dfpr")):
            with pytest.raises(ValueError, match=match):
                mm.h3_best_gate_contrast(stratum, dfpr, {chosen: bad})
        with pytest.raises(ValueError, match="no per-edit points"):
            mm.h3_best_gate_contrast(stratum, dfpr, {})
        assert calls == []
    real_min = mm.optimize.minimize

    def all_fail(*a, **k):
        r = real_min(*a, **k)
        r.success = False
        return r

    monkeypatch.setattr(mm.optimize, "minimize", all_fail)
    out = mm.h3_best_gate_contrast(stratum, dfpr, {chosen: pts})
    assert out["failed"] and isinstance(out["evidence"], inf.MixedFailed) and out["chosen"] == chosen
    res = inf.decide([inf.Test("H3", inf.at_most(-0.05), inf.Boot(-0.1, np.full(100, -0.1)), out["evidence"])])[0]
    assert res["status"] == "not supported (mixed model failed)"


def test_h3_best_gate_contrast_on_the_evaluators_own_points():
    """End to end with ``gates.evaluate`` (m1/prefreeze-gates; skipped where gates/ has no ``matched_points``): a small
    synthetic evaluation at n = 200, 2,000 and 20,000, with the gates H3 ranks that the evaluator does not score
    itself joined as external results; in each H3 stratum, each candidate's ``matched_dfpr`` from the evaluator's
    summary and the evaluator's ``matched_points`` as the points. Checked independently: ``gate_contrast`` on every
    candidate's points (their mean is the summary's matched_dfpr), the lowest chosen, a tie to the earlier gate;
    h3_best_gate_contrast's chosen gate and its Wald point and SE equal that. Synthetic edits only."""
    ev = pytest.importorskip("gates.evaluate")
    if not hasattr(ev, "matched_points"):
        pytest.skip("gates/evaluate.py here has no matched_points (m1/prefreeze-gates does)")
    from gates.scores import GateSettings

    loops = ev.synthetic_loops(instances=4, loops_per_instance=3, ns=(200, 2000, 20000), proposals_per_loop=16)
    rng = np.random.default_rng(77)
    noise = {"train_cv": 0.02, "fresh_seed": 0.008, "llm_judge": 0.03, "fresh_agent_recovery": 0.015,
             "occam_B32": 0.004}  # the ranked gates the evaluator joins as external results, each with its own noise
    ext = []
    for lp in loops:
        for a in sorted(lp.truth):
            for g, sd in noise.items():
                x = float(lp.truth[a].dT) + sd * float(rng.standard_normal())
                ext.append({"gate": g, "loop_id": lp.ctx.loop_id, "a": a, "score": x, "accept": x > 0})
    tab = ev.build_table(loops, GateSettings(), ext)
    settings = ev.EvalSettings(bootstrap=0)
    summary = ev.evaluate(tab, settings)
    masks = ev.strata_masks(tab, settings)
    assert set(mm.H3_CANDIDATES) <= set(masks)
    for stratum, cands in mm.H3_CANDIDATES.items():
        mask = masks[stratum]
        dfpr = {g: summary["strata"][stratum]["gates"][g]["matched_dfpr"] for g in cands}
        assert all(v is not None for v in dfpr.values()) and len(set(dfpr.values())) > 1, stratum
        gcs = {}
        for g in cands:
            p = ev.matched_points(tab, mask, g, settings)
            gcs[g] = mm.gate_contrast(p["loop"], p["instance"], p["draw"], p["label"], p["w_gate"], p["w_ref"])
            assert gcs[g]["mean_d"] == pytest.approx(dfpr[g], rel=1e-9, abs=1e-12), (stratum, g)
        low = min(gc["mean_d"] for gc in gcs.values())
        expect = next(g for g in cands if gcs[g]["mean_d"] <= low + 1e-12)
        out = mm.h3_best_gate_contrast(stratum, dfpr, lambda g: ev.matched_points(tab, mask, g, settings))
        assert out["chosen"] == expect, (stratum, dfpr)
        ev_ref = gcs[expect]["contrast"]
        assert isinstance(out["evidence"], inf.Wald) and isinstance(ev_ref, inf.Wald), stratum
        assert out["evidence"].point == pytest.approx(ev_ref.point, rel=1e-12, abs=1e-15)
        assert out["evidence"].se == pytest.approx(ev_ref.se, rel=1e-12)
        assert out["fit"].draw_term == (stratum != "n=200")  # the pooled stratum holds a draw's loops at two n


def _lmm_models():
    """Every LMM of the decision rule as (name, call, evidence key, a wrong input's call)."""
    rng = np.random.default_rng(62)
    rows = [{"instance_id": f"i{i}", "draw": d, "namespace": "main", "n_val": 200, "K": 100, "arm": "F1",
             "proposer_label": "llm", "vgain_SU": float(rng.uniform(0, 3)) + i,
             "tgain_SU": float(rng.normal(0.3, 0.5)) - 0.5 * i} for i in range(6) for d in range(4)]
    a, b = _cell_diffs(63)
    f0, f1 = _arm_rows(rng, "F0", range(8), I=6, sd=0.01), _arm_rows(rng, "F1", range(10), I=6, mu=0.02, sd=0.01)
    ge = _gate_edits(64)
    c, _, _ = _real_counts(65, sd_ds=0.12, per_cell=2)
    return [("h2_share", lambda: mm.h2_share(rows), "contrast", lambda: mm.h2_share([])),
            ("tpe_contrast", lambda: mm.tpe_contrast(a, b), "contrast",
             lambda: mm.tpe_contrast(a, [{**r, "draw": r["draw"] + 100} for r in b])),
            ("f0_f1", lambda: mm.f0_f1(f0, f1), "contrast", lambda: mm.f0_f1(f0, [{**r, "K": 300} for r in f1])),
            ("gate_contrast", lambda: mm.gate_contrast(*ge), "contrast",
             lambda: mm.gate_contrast(ge[0], ge[1], ge[2][:-1], ge[3], ge[4], ge[5])),
            ("h4_fpr_cut", lambda: mm.h4_fpr_cut(c), "evidence", lambda: mm.h4_fpr_cut({**c, "draw": None}))]


@pytest.mark.parametrize("which", range(5))
def test_every_lmm_fails_by_the_one_rule(which, monkeypatch):
    """Each LMM (H2's share, H2's TPE contrast, F0 against F1, H3's gate contrast, H4's cut): fit as decided it gives a
    Wald estimate; a fit that does not converge, whose Hessian is not positive definite, or that stops on an error of
    its own gives ``MixedFailed`` and "not supported (mixed model failed)" in ``decide``, with one fit and no refit; a
    wrong input raises before any fit."""
    name, call, key, bad = _lmm_models()[which]
    ok = call()
    assert not ok["failed"] and isinstance(ok[key], inf.Wald), name
    assert ok["fit"].hessian_pd and ok["fit"].converged and ok["fit"].failure is None
    assert "log_ratio_instance" not in ok["fit"].at_boundary, name  # so the Hessian below has a variance to judge
    calls = []
    real_fit = mm._lmm_fit

    def counting(*a, **k):
        calls.append(1)
        return real_fit(*a, **k)

    monkeypatch.setattr(mm, "_lmm_fit", counting)
    real_min = mm.optimize.minimize

    def all_fail(*a, **k):
        r = real_min(*a, **k)
        r.success = False
        return r

    with monkeypatch.context() as m:
        m.setattr(mm.optimize, "minimize", all_fail)
        out = call()
    assert out["failed"] and "did not converge" in out["why"] and isinstance(out[key], inf.MixedFailed), name
    assert calls == [1]  # one fit, no refit under another specification
    with monkeypatch.context() as m:
        m.setattr(mm, "_hessian", lambda f, x, h=1e-4: -np.eye(x.size))  # clearly negative curvature: not held
        out = call()
    assert out["failed"] and out["why"] == "the Hessian is not positive definite", name
    assert isinstance(out[key], inf.MixedFailed) and out["fit"].held_flat == []

    def boom(*a, **k):
        raise np.linalg.LinAlgError("singular")

    with monkeypatch.context() as m:
        m.setattr(mm, "_lmm_fit", boom)
        out = call()
    assert out["failed"] and out["fit"] is None and "LinAlgError" in out["why"], name
    res = inf.decide([inf.Test(name, inf.at_least(-1e9), inf.Boot(0.0, np.zeros(100)), out[key])])[0]
    assert res["status"] == "not supported (mixed model failed)"
    calls.clear()
    with pytest.raises(ValueError):
        bad()
    assert calls == [], name


def test_a_flat_variance_is_held_and_the_lmm_input_is_checked_first():
    """A variance whose log leaves the criterion flat (curvature below FLAT_CURV) is held at its estimate and the fit
    stands; a variance at zero is held at the boundary; inputs that are not finite, not aligned or not of full rank
    raise ValueError before the fit."""
    H = np.array([[2.0, 0.001], [0.001, -0.005]])  # the second coordinate flat (its whole row) and slightly negative
    keep, held = mm._hold_flat(H, [0, 1], lambda j: True)
    assert keep == [0] and held == [1]
    keep, held = mm._hold_flat(np.array([[2.0, 0.0], [0.0, -0.5]]), [0, 1], lambda j: True)
    assert keep == [0, 1] and held == []  # clearly negative: not held, so not positive definite
    # a saddle along a mixed direction (the review of 2026-10-16): a small diagonal but a large coupling is not flat
    for saddle in ([[2.0, 0.6], [0.6, 0.005]], [[2.0, 0.3], [0.3, 1e-6 - 0.01]]):
        keep, held = mm._hold_flat(np.array(saddle), [0, 1], lambda j: True)
        assert keep == [0, 1] and held == []
    y1, X1, i1, d1 = _lmm_data(67, D=6, per=(2, 3), sd_v=0.8)
    assert mm.lmm(y1, X1, i1, d1).at_boundary == []  # both variances free, so the Hessian is 2 x 2
    with pytest.MonkeyPatch.context() as m:  # inside a real fit, the saddle fails the rule
        m.setattr(mm, "_hessian", lambda f, x, h=1e-4: np.array([[4.0, 1.2], [1.2, 0.01]])[:x.size, :x.size])
        f2 = mm.lmm(y1, X1, i1, d1)
    assert f2.draw_term and f2.failure == "the Hessian is not positive definite" and f2.held_flat == []
    with pytest.raises(ValueError, match="2 instances"):  # one instance: its variance is not identified
        mm.lmm(y1, X1, ["i0"] * len(y1), d1)
    y, X, inst, draw = _lmm_data(66, sd_u=0.0, sd_v=0.0)
    f = mm.lmm(y, X, inst, draw)
    assert f.failure is None and (f.at_boundary or f.held_flat or f.sd_instance > 0)
    for kw in ({"y": np.r_[y[:-1], np.nan]}, {"inst": inst[:-1]}, {"X": np.column_stack([X, X])}):
        args = {"y": y, "X": X, "inst": inst, "draw": draw, **kw}
        with pytest.raises(ValueError):
            mm.lmm(args["y"], args["X"], args["inst"], args["draw"])


# the t reference on instances − 1 df (docs/prereg-open-items-3.md item 3) and H3's n = 200 Bonferroni (item 1) ------
def _models_with_their_instances():
    """Every mixed model of the decision rule as (name, its result, the evidence key, its claim, the number of
    instances in its input counted here, the fit's own point and SE, by hand from β and its covariance or b)."""
    rng = np.random.default_rng(62)
    rows = [{"instance_id": f"i{i}", "draw": d, "namespace": "main", "n_val": 200, "K": 100, "arm": "F1",
             "proposer_label": "llm", "vgain_SU": float(rng.uniform(0, 3)) + i,
             "tgain_SU": float(rng.normal(0.3, 0.5)) - 0.5 * i} for i in range(6) for d in range(4)]
    a, b = _cell_diffs(63)
    f0, f1 = _arm_rows(rng, "F0", range(8), I=6, sd=0.01), _arm_rows(rng, "F1", range(10), I=6, mu=0.02, sd=0.01)
    ge = _gate_edits(64)
    p200, v200 = _h3_points("split_validation", 79, ns=(200,))
    p2k, v2k = _h3_points("train_cv", 80)
    h1rows = _h1_rows(41)
    out = []
    for name, res, key, claim, inst in (
            ("h2_share", mm.h2_share(rows), "contrast", inf.at_least(0.0), [r["instance_id"] for r in rows]),
            ("tpe_contrast", mm.tpe_contrast(a, b), "contrast", inf.band(*inf.TPE_BAND),
             [r["instance_id"] for r in a]),
            ("f0_f1", mm.f0_f1(f0, f1), "contrast", inf.at_least(0.0), [r["instance_id"] for r in f0]),
            ("gate_contrast", mm.gate_contrast(*ge), "contrast", inf.at_most(-0.05), ge[1]),
            ("h3 n=200", mm.h3_best_gate_contrast("n=200", {"split_validation": v200, "fresh_seed": v200 + 0.01},
                                                  {"split_validation": p200}), "evidence", inf.at_most(-0.05),
             p200["instance"]),
            ("h3 n>=2000", mm.h3_best_gate_contrast("n>=2000", {**{g: v2k + 0.02 for g in mm.H3_RANKED},
                                                                 "train_cv": v2k}, {"train_cv": p2k}),
             "evidence", inf.at_least(-0.05), p2k["instance"]),
            ("h1_mixed", mm.h1_mixed(h1rows), "evidence", inf.band(*inf.H1_BAND),
             [r["instance_id"] for r in h1rows])):
        fit = res["fit"]
        point, se = ((fit.b, fit.se_b) if isinstance(fit, mm.LogLinkFit) else
                     (float(fit.beta[0]), math.sqrt(float(fit.cov[0, 0]))))
        out.append((name, res, key, claim, len(set(inst)), point, se))
    return out


def test_every_mixed_model_takes_a_t_reference_on_instances_minus_one():
    """The researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 3: every mixed model's Wald test
    (H2's share, H2's TPE contrast, F0 against F1, H3's gate contrast and best-gate caller in both strata, H1's
    log-link model) uses a t reference on instances − 1 df, instances being the distinct instances of its own input
    (counted here); the point and SE are the fit's own, unchanged, and the p-value and intervals are scipy's t, by
    hand on each fixed fit, wider than the normal reference's (the earlier rule, row 49). H4 keeps datasets − 1."""
    expect = {"h2_share": 6, "tpe_contrast": 8, "f0_f1": 6, "gate_contrast": 6, "h3 n=200": 6, "h3 n>=2000": 6,
              "h1_mixed": 6}
    models = _models_with_their_instances()
    assert [m[0] for m in models] == list(expect)
    for name, res, key, claim, k, point, se in models:
        ev = res[key]
        assert k == expect[name], name
        df = float(k - 1)
        assert isinstance(ev, inf.Wald) and not res["failed"], name
        assert ev.df == df and res["df"] == df and res["fit"].n_instances == k, name
        assert ev.point == pytest.approx(point, rel=1e-12, abs=1e-15) and ev.se == pytest.approx(se, rel=1e-12), name
        for level in (0.90, 0.95, 1 - 2 * 0.05 / 8, 0.99):  # the Holm levels' intervals, by hand
            h = stats.t.ppf(1 - (1 - level) / 2, df) * se
            lo, hi = ev.interval(level)
            assert lo == pytest.approx(point - h, rel=1e-12, abs=1e-15), (name, level)
            assert hi == pytest.approx(point + h, rel=1e-12, abs=1e-15), (name, level)
            n_lo, n_hi = inf.Wald(point, se).interval(level)
            assert hi - lo > n_hi - n_lo, (name, level)  # wider than the normal reference's
        if claim.kind == "band":
            p = max(stats.t.sf((point - claim.lo) / se, df), stats.t.cdf((point - claim.hi) / se, df))
        elif claim.kind == "at_least":
            p = stats.t.sf((point - claim.lo) / se, df)
        else:
            p = stats.t.cdf((point - claim.hi) / se, df)
        m = 2 if name == "h3 n=200" else 1  # item 1: the Bonferroni over H3's two named gates, at n = 200 only
        assert ev.multiplicity == m, name
        assert ev.p(claim) == pytest.approx(min(1.0, m * p), rel=1e-9, abs=1e-15), name
        assert ev.summary(claim)["df"] == df, name
    c, _, _ = _real_counts(65, sd_ds=0.12, per_cell=2)
    h4 = mm.h4_fpr_cut(c)
    assert h4["df"] == h4["evidence"].df == 5.0 and c["datasets"] == 6  # H4: datasets − 1, as decided on 2026-10-15


def test_the_t_reference_counts_only_the_instances_the_fit_uses():
    """df = the fit's own instances − 1: an instance with no shared cell (paired_fit) or with rows only at an n outside
    H1's (h1_mixed) is dropped by the fit and not counted (docs/prereg-open-items-3.md item 3)."""
    a, b = _cell_diffs(63)
    extra = dict(a[0], instance_id="i-unshared")
    res = mm.tpe_contrast(a + [extra], b)
    assert len({r["instance_id"] for r in a + [extra]}) - 1 > res["fit"].n_instances - 1 == res["contrast"].df
    rows = _h1_rows(41)
    off = dict(rows[0], instance_id="i-off-n", n_val=50)
    assert 50 not in inf.H1_NS
    res = mm.h1_mixed(rows + [off])
    assert len({r["instance_id"] for r in rows + [off]}) - 1 > res["fit"].n_instances - 1 == res["evidence"].df


def test_a_t_reference_needs_at_least_two_instances():
    """A t reference on instances − 1 df with fewer than 2 instances has no value: every mixed model refuses it with
    a ValueError, an input error, before any fit (``instance_df``)."""
    assert mm.instance_df(["a", "b", "a"], "x") == 1.0 and mm.instance_df(list("abcdefghijkl"), "x") == 11.0
    for one in ([], ["a"], ["a", "a"]):
        with pytest.raises(ValueError, match="t reference on instances"):
            mm.instance_df(one, "x")
    rng = np.random.default_rng(81)
    rows = [{"instance_id": "i0", "draw": d, "namespace": "main", "n_val": 200, "K": 100, "arm": "F1",
             "proposer_label": "llm", "vgain_SU": float(rng.uniform(0, 3)), "tgain_SU": float(rng.normal(0.3, 0.5))}
            for d in range(6)]
    a, b = _cell_diffs(82, I=1)
    f0, f1 = _arm_rows(rng, "F0", range(8), I=1), _arm_rows(rng, "F1", range(10), I=1)
    loop, inst, draw, lab, wg, wr = _gate_edits(83, I=1)
    pts = {"gate": "split_validation", "reference_gate": "effect_size_k1", "loop": np.array(loop),
           "instance": np.array(inst), "draw": np.array(draw, dtype=object), "label": np.asarray(lab, bool),
           "w_gate": wg, "w_ref": wr}
    v = float(mm.gate_loop_differences(loop, lab, wg, wr)[1].mean())
    h1rows = _h1_rows(84, I=1)
    calls = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mm, "_lmm_fit", lambda *x, **k: calls.append(1))
        mp.setattr(mm, "loglink", lambda *x, **k: calls.append(1))
        for call in (lambda: mm.h2_share(rows), lambda: mm.tpe_contrast(a, b), lambda: mm.f0_f1(f0, f1),
                     lambda: mm.paired_fit(a, b, "O_SU"), lambda: mm.gate_contrast(loop, inst, draw, lab, wg, wr),
                     lambda: mm.h3_best_gate_contrast("n=200", {"split_validation": v, "fresh_seed": v + 0.1},
                                                      {"split_validation": pts}),
                     lambda: mm.h1_mixed(h1rows)):
            with pytest.raises(ValueError, match="t reference on instances"):
                call()
    assert calls == []


def test_h3_n200_mixed_side_is_a_bonferroni_over_its_two_gates():
    """The researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1: at n = 200 the full-sample best
    of the two named gates is tested at α_j / 2, p = min(1, 2p), so the interval check of H3's "at least 5 pp" claim
    reads the equal-tailed (1 − α_j) interval instead of the (1 − 2α_j) one (here on gate − k = 1, so its upper end:
    the claim is at_most(−0.05) in this orientation); recorded as multiplicity 2. In the pooled n ≥ 2,000 stratum
    there is no adjustment (multiplicity 1): the evidence is gate_contrast's own. By hand against scipy's t."""
    pts, v = _h3_points("fresh_seed", 78, ns=(200,))
    out = mm.h3_best_gate_contrast("n=200", {"split_validation": v + 0.01, "fresh_seed": v}, {"fresh_seed": pts})
    ev, raw = out["evidence"], out["contrast"]["contrast"]
    assert out["chosen"] == "fresh_seed" and out["multiplicity"] == mm.H3_MULTIPLICITY["n=200"] == 2
    assert ev.multiplicity == 2 and raw.multiplicity == 1 and "Bonferroni" in out["selection"]
    assert ev.point == raw.point and ev.se == raw.se and ev.df == raw.df == 5.0
    point, se, df = ev.point, ev.se, ev.df
    between = point + se * (stats.t.ppf(0.95, df) + stats.t.ppf(0.975, df)) / 2  # between the 90% and 95% upper ends
    for x in (-0.05, between):
        c = inf.at_most(x)
        assert ev.p(c) == min(1.0, 2.0 * raw.p(c))
        assert ev.p(c) == pytest.approx(min(1.0, 2.0 * stats.t.cdf((point - x) / se, df)), rel=1e-9, abs=1e-15)
        assert ev.summary(c)["multiplicity"] == 2 and ev.summary(c)["p_single"] == raw.p(c)
        for a in (0.05 / 8, 0.05 / 4, 0.0125, 0.025, 0.05):
            assert ev.check_level(c, a) == pytest.approx(1.0 - a, abs=1e-15)
            assert raw.check_level(c, a) == pytest.approx(1.0 - 2.0 * a, abs=1e-15)
            hi = point + stats.t.ppf(1.0 - a / 2, df) * se  # the (1 − α_j) interval's upper end
            assert ev.interval(ev.check_level(c, a))[1] == pytest.approx(hi, rel=1e-12, abs=1e-15)
            assert ev.passes(c, a) == (hi < x) == raw.passes(c, a / 2)
    c = inf.at_most(between)  # met by the single test at 0.05, not after the Bonferroni
    assert raw.passes(c, 0.05) and not ev.passes(c, 0.05)
    boot = inf.Boot(point, np.full(100, point))  # a bootstrap that passes
    assert inf.decide([inf.Test("H3 n=200", c, boot, raw)])[0]["status"] == "supported"
    res = inf.decide([inf.Test("H3 n=200", c, boot, ev)])[0]
    assert res["status"] == "not supported (methods disagree)"
    assert res["mixed"]["multiplicity"] == 2 and res["mixed"]["p"] == ev.p(c) and res["mixed"]["p_single"] == raw.p(c)
    assert res["mixed"]["interval_level"] == pytest.approx(0.95, abs=1e-15)
    # n >= 2,000: unchanged, the evidence is gate_contrast's own Wald (t on instances − 1, no multiplicity)
    p2, v2 = _h3_points("thresholdout", 85)
    o2 = mm.h3_best_gate_contrast("n>=2000", {**{g: v2 + 0.02 for g in mm.H3_RANKED}, "thresholdout": v2},
                                  {"thresholdout": p2})
    assert o2["multiplicity"] == mm.H3_MULTIPLICITY["n>=2000"] == 1 and "Bonferroni" not in o2["selection"]
    assert o2["evidence"] is o2["contrast"]["contrast"] and o2["evidence"].multiplicity == 1
    c2 = inf.at_least(-0.05)
    assert o2["evidence"].check_level(c2, 0.05) == 1.0 - 2.0 * 0.05
    assert "multiplicity" not in o2["evidence"].summary(c2)
    # not testable at n = 200: the record still says 2; the evidence is NotTestable, p = 1
    nt = mm.h3_best_gate_contrast("n=200", {"split_validation": None, "fresh_seed": math.nan}, {})
    assert nt["multiplicity"] == 2 and nt["df"] is None and isinstance(nt["evidence"], inf.NotTestable)
    assert nt["evidence"].p(c) == 1.0
