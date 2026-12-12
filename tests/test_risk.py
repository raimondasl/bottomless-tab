import numpy as np
import pytest

from bottomless import risk
from bottomless.oracle import Oracle

from helpers import make_rng


def _random_proba(g, n, K):
    F = g.dirichlet(np.ones(K), size=n)
    return F


def test_clip_and_ties():
    F = np.array([[0.0, 1.0], [0.5, 0.5]])
    Q = risk.clip_renorm(F)
    assert np.allclose(Q.sum(axis=1), 1.0) and Q.min() > 0
    assert list(risk.hard_labels(F)) == [1, 0]  # ties go to the lowest index


@pytest.mark.parametrize("bad", [np.full((3, 2), np.nan), -np.ones((3, 2)), np.ones((3, 2)), np.ones((2, 2)) / 2])
def test_invalid_predictions_rejected(bad):
    with pytest.raises(risk.InvalidPrediction):
        risk.check_proba(bad, 3, 2)


@pytest.mark.parametrize("metric", ["log_loss", "error", "brier"])
def test_exact_risk_equals_expected_sampled_risk(metric):
    """Review C4: averaging sampled losses over labels drawn from P recovers the exact risk."""
    g = make_rng("risk", metric)
    n, K = 200_000, 3
    P = _random_proba(g, n, K)
    F = _random_proba(g, n, K)
    y = (g.uniform(size=(n, 1)) > np.cumsum(P, axis=1)).sum(axis=1)
    exact = risk.EXACT[metric](P, F)
    sampled = risk.SAMPLED[metric](y, F)
    diff = sampled - exact
    assert abs(diff.mean()) < 4.5 * diff.std() / np.sqrt(n)


def test_bayes_has_lowest_exact_log_loss():
    g = make_rng("risk", "gibbs")
    P = _random_proba(g, 1000, 3)
    F = _random_proba(g, 1000, 3)
    assert risk.exact_log_loss_rows(P, P).mean() < risk.exact_log_loss_rows(P, F).mean()


@pytest.mark.slow
def test_no_model_beats_bayes_on_sampled_labels(generated):
    """Review C3 (sampled labels, paired, one-sided). The exact-risk version is vacuous (Gibbs)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    for name in ["binary", "three_class", "sharp"]:
        inst = generated[name]
        train = inst.sample(50_000, make_rng("nbb-train", name))
        test = inst.sample(50_000, make_rng("nbb-test", name))
        model = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(train.X, train.y)
        F = model.predict_proba(test.X)
        P, _ = Oracle(inst).class_probs(test.X)
        d = risk.log_loss_rows(test.y, F) - risk.log_loss_rows(test.y, P)
        assert d.mean() > -4.5 * d.std(ddof=1) / np.sqrt(d.size), name
