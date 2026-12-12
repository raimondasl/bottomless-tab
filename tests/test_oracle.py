import numpy as np
import pytest
from scipy import stats

from bottomless import risk
from bottomless.oracle import NODES, W_GAUSS, W_KRONROD, Oracle, OracleError, QuadConfig

from helpers import GENERATED, lg_closed_form, lg_population_risk, linear_gaussian_instance, make_rng

# every resolution knob finer than production: window, grid, mass interval, certified tail, peak and cell resolution,
# sharp-unit zones, kink grid, panels and tolerance
REFINED = QuadConfig(window_sd=18.0, laplace_window_sd=45.0, coarse_points=1601, drop_nats=60.0, tail_margin=60.0,
                     min_peak_points=9, cell_nats=0.5, cell_sum_nats=2.0, panel_tv=1.0, unit_width=1.0, unit_nats=1e-16,
                     kink_grid=513, panels=64, max_panels=8192, tol=1e-13)


def test_gauss_kronrod_constants():
    for k in range(0, 24):
        exact = 0.0 if k % 2 else 2.0 / (k + 1)
        assert abs((W_KRONROD * NODES**k).sum() - exact) < 1e-14
        if k <= 13:
            assert abs((W_GAUSS * NODES**k).sum() - exact) < 1e-14


@pytest.mark.parametrize("n_classes", [2, 3])
def test_closed_form_classification(n_classes):
    """Review B1: linear-Gaussian blanket with warps, co-parents and a grandchild."""
    inst = linear_gaussian_instance("classification", n_classes)
    s = inst.sample(5_000, make_rng("lg", str(n_classes)))
    mean, var, log_norm = lg_closed_form(inst, s.X)
    cdf_t = stats.norm.cdf((np.asarray(inst.thresholds)[None, :] - mean[:, None]) / np.sqrt(var)[:, None])
    cdf = np.concatenate([np.zeros((len(mean), 1)), cdf_t, np.ones((len(mean), 1))], axis=1)
    P_exact = np.diff(cdf, axis=1)
    P, err = Oracle(inst).class_probs(s.X)
    assert np.max(np.abs(P - P_exact)) < 1e-9
    assert err.max() < 1e-9
    post = Oracle(inst).posterior(s.X, moments=True)
    assert np.max(np.abs(post.log_norm - log_norm)) < 1e-9
    assert np.max(np.abs(post.mean - mean) / np.sqrt(var)) < 1e-9
    assert np.max(np.abs(post.var / var - 1.0)) < 1e-8


@pytest.mark.parametrize("n_classes", [2, 3])
def test_monte_carlo_matches_analytic_risk(n_classes):
    """PLAN §12 G0 item 1: on a linear-Gaussian instance, the Monte Carlo risk of the Bayes predictor matches the
    analytic risk within 3 SE: sampled-label and exact-label means over 1e5 rows against the population risk from
    the SEM parameters, and sampled labels against the closed-form exact risk on the same rows (label noise only).
    The resolution is the SE, about 1e-3 nats: an end-to-end check of sampler, labels and scoring, not of
    exactness at 1e-6. (The first seed tried, with 5e4 rows and four comparisons per instance, gave z = -3.7 on one
    of them; eight more seeds averaged z = -0.2, so it was chance. This seed was fixed before it was run.)"""
    inst = linear_gaussian_instance("classification", n_classes)
    analytic = lg_population_risk(inst)
    s = inst.sample(100_000, make_rng("lg-mc", "100k", str(n_classes)))
    P, err = Oracle(inst).class_probs(s.X, strict=True)
    mean, var, _ = lg_closed_form(inst, s.X)
    cdf_t = stats.norm.cdf((np.asarray(inst.thresholds)[None, :] - mean[:, None]) / np.sqrt(var)[:, None])
    P_cf = np.diff(np.concatenate([np.zeros((len(mean), 1)), cdf_t, np.ones((len(mean), 1))], axis=1), axis=1)
    for metric in ("log_loss", "error"):
        sampled = risk.SAMPLED[metric](s.y, P)
        for rows, target in ((sampled, analytic[metric]), (risk.EXACT[metric](P, P), analytic[metric]),
                             (sampled - risk.EXACT[metric](P_cf, P_cf), 0.0)):
            m, se = risk.mean_and_se(rows)
            assert abs(m - target) < 3 * se, (metric, m, target, se)


def test_closed_form_regression():
    inst = linear_gaussian_instance("regression")
    s = inst.sample(5_000, make_rng("lg", "reg"))
    mean, var, _ = lg_closed_form(inst, s.X)
    m, v, err = Oracle(inst).moments(s.X)
    assert np.max(np.abs(m - mean) / np.sqrt(var)) < 1e-9
    assert np.max(np.abs(v / var - 1.0)) < 1e-8


@pytest.mark.parametrize("name", list(GENERATED))
def test_refinement_convergence(generated, name):
    """Review B2: production vs a much finer configuration."""
    inst = generated[name]
    s = inst.sample(1_500, make_rng("refine", name))
    if inst.task == "classification":
        P, err = Oracle(inst).class_probs(s.X)
        P_ref, _ = Oracle(inst, REFINED).class_probs(s.X)
        assert np.max(np.abs(P - P_ref)) < 1e-9
    else:
        m, v, err = Oracle(inst).moments(s.X)
        m_ref, v_ref, _ = Oracle(inst, REFINED).moments(s.X)
        assert np.max(np.abs(m - m_ref)) < 1e-9 and np.max(np.abs(v - v_ref)) < 1e-9
    assert err.max() < 1e-9
    assert np.all(np.abs(np.sum(P, axis=1) - 1.0) < 1e-12) if inst.task == "classification" else True


@pytest.mark.parametrize("name", ["binary", "three_class", "sharp", "heavy"])
def test_calibration_bounded(generated, name):
    """Review C1: per-class bounded calibration z on sampled labels."""
    inst = generated[name]
    s = inst.sample(20_000, make_rng("calib", name))
    P, _ = Oracle(inst).class_probs(s.X)
    onehot = np.eye(inst.n_classes)[s.y]
    z = (onehot - P).sum(axis=0) / np.sqrt((P * (1 - P)).sum(axis=0))
    assert np.all(np.abs(z) < 5), z


@pytest.mark.parametrize("name", list(GENERATED))
def test_latent_pit_is_uniform(generated, name):
    """Review C2: u = F(z_true | x), with z_true inserted as a breakpoint, is uniform."""
    inst = generated[name]
    n = 20_000
    s = inst.sample(n, make_rng("pit", name))
    u = Oracle(inst).posterior(s.X, breaks=s.Z[:, inst.target][:, None]).cdf[:, 0]
    D = stats.kstest(u, "uniform").statistic
    crit = np.sqrt(-np.log(1e-5 / 2) / (2 * n))  # alpha = 1e-5
    assert D < crit, (D, crit)
    assert abs(u.mean() - 0.5) < 4.5 * np.sqrt(1 / 12 / n)


def test_non_finite_features_are_flagged(generated):
    """Review finding 1: an infinite feature used to give silent NaN probabilities. Such a row is flagged (err = inf,
    NaN probabilities, a warning; OracleError naming it when strict) and the other rows are unaffected."""
    inst = generated["binary"]
    s = inst.sample(10, make_rng("nonfinite"))
    X = s.X.copy()
    X[3, 0] = np.inf
    X[6, 1] = np.nan
    with pytest.warns(RuntimeWarning, match="rows 3, 6"):
        P, err = Oracle(inst).class_probs(X)
    assert np.all(np.isinf(err[[3, 6]])) and np.all(np.isnan(P[[3, 6]]))
    keep = np.setdiff1d(np.arange(10), [3, 6])
    assert np.array_equal(P[keep], Oracle(inst).class_probs(s.X[keep])[0])
    with pytest.raises(OracleError) as e:
        Oracle(inst).class_probs(X, strict=True)
    assert e.value.rows.tolist() == [3, 6]
