import numpy as np
import pytest

from bottomless import risk
from bottomless.oracle import checked_class_probs
from harness.scorer import ScoringSets, score_predictions
from helpers import make_rng


@pytest.fixture(scope="module")
def sets(generated):
    inst = generated["binary"]
    v = inst.sample(2_000, make_rng("scorer", "v"))
    v2 = inst.sample(2_000, make_rng("scorer", "v2"))
    p = inst.sample(20_000, make_rng("scorer", "p"))
    P, err_max = checked_class_probs(inst, np.concatenate([v.X, v2.X, p.X]))
    g = make_rng("scorer", "shadow")
    priv_P = P[4_000:]
    shadow_y = (g.uniform(size=(len(priv_P), 1)) > np.cumsum(priv_P, axis=1)).sum(axis=1)
    return inst, ScoringSets(2, v.X, v.y, v2.X, v2.y, p.X, priv_P, shadow_y, perm_seed=7, priv_P_err=err_max), P


def test_pooling_round_trip_and_bayes_scores(sets):
    inst, s, P_all = sets
    X_pooled, perm = s.pooled_inputs()
    assert np.array_equal(X_pooled, np.concatenate([s.val_X, s.val2_X, s.priv_X])[perm])
    pred_pooled = P_all[perm]  # the Bayes predictor, in pooled order
    out = score_predictions(s, pred_pooled, perm, shadow_n=2_000, shadow_R=5)
    # Bayes predictor: V, V' and the shadow sets estimate the same risk as T
    for key in ("V_log_loss", "V2_log_loss"):
        sd = out["rows"][key].std() / np.sqrt(2_000)
        assert abs(out[key] - out["T_log_loss"]) < 4.5 * sd
    assert abs(out["shadow_log_loss"].mean() - out["T_log_loss"]) < 4.5 * 0.6 / np.sqrt(10_000)


def test_invalid_predictions_raise(sets):
    _, s, P_all = sets
    _, perm = s.pooled_inputs()
    bad = P_all[perm].copy()
    bad[5, 0] = np.nan
    with pytest.raises(risk.InvalidPrediction):
        score_predictions(s, bad, perm)
    with pytest.raises(risk.InvalidPrediction):
        score_predictions(s, P_all[perm][:-1], perm)
