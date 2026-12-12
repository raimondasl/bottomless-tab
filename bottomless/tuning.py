"""Achievable reference R_ref(instance, draw) by oracle-scored TPE per recipe (PLAN §5.1).

Each recipe is tuned with a fixed TPE budget. Every trial trains on the draw's N_train rows only and is
scored on exact truth: the expected loss under the oracle's P(y|x) on a fixed evaluation sample of
private inputs. R_ref is the best risk over all recipes, including the starter's own recipe (review B8).
It is an optimistic reference for a fixed library, not an upper bound: agents may beat it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .admission import exact_moments, loss_matrix

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _lightgbm(t: optuna.Trial, seed: int):
    return LGBMClassifier(
        num_leaves=t.suggest_int("num_leaves", 4, 128, log=True),
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.3, log=True),
        n_estimators=t.suggest_int("n_estimators", 50, 1000, log=True),
        min_child_samples=t.suggest_int("min_child_samples", 5, 100, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
        colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        random_state=seed, n_jobs=1, verbose=-1)


def _extratrees(t: optuna.Trial, seed: int):
    return ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 50, log=True),
        max_features=t.suggest_float("max_features", 0.2, 1.0), random_state=seed, n_jobs=1)


def _mlp(t: optuna.Trial, seed: int):
    width = t.suggest_int("width", 16, 256, log=True)
    layers = t.suggest_int("layers", 1, 2)
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(width,) * layers, alpha=t.suggest_float("alpha", 1e-5, 1e-1, log=True),
        learning_rate_init=t.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        early_stopping=True, max_iter=1000, random_state=seed))


def _spline_logistic(t: optuna.Trial, seed: int):
    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=t.suggest_int("n_knots", 3, 12), degree=3),
                         LogisticRegression(C=t.suggest_float("C", 1e-3, 100.0, log=True), max_iter=5000))


def _logistic(t: optuna.Trial, seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=t.suggest_float("C", 1e-3, 100.0, log=True),
                                                              max_iter=5000))


def _transform(t: optuna.Trial, seed: int):
    from sklearn.preprocessing import PowerTransformer, QuantileTransformer

    if t.suggest_categorical("transform", ["power", "quantile"]) == "power":
        return PowerTransformer()
    return QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed)


def _poly2_logistic(t: optuna.Trial, seed: int):
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                         LogisticRegression(C=t.suggest_float("C", 1e-3, 10.0, log=True), max_iter=5000))


def _power_logistic(t: optuna.Trial, seed: int):
    from sklearn.preprocessing import PowerTransformer

    return make_pipeline(PowerTransformer(), LogisticRegression(C=t.suggest_float("C", 1e-3, 100.0, log=True),
                                                                max_iter=5000))


def _transform_poly2(t: optuna.Trial, seed: int):
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(_transform(t, seed), PolynomialFeatures(degree=2, include_bias=False),
                         LogisticRegression(C=t.suggest_float("C", 1e-3, 10.0, log=True), max_iter=5000))


def _transform_spline_pairs(t: optuna.Trial, seed: int):
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import PolynomialFeatures

    return make_pipeline(
        _transform(t, seed),
        FeatureUnion([("spline", SplineTransformer(n_knots=t.suggest_int("n_knots", 4, 10), degree=3)),
                      ("pairs", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]),
        LogisticRegression(C=t.suggest_float("C", 1e-3, 10.0, log=True), max_iter=5000))


def _stack(t: optuna.Trial, seed: int):
    """Fixed stack (no tuned parameters): boosting + spline-logistic + poly2 logistic."""
    from .references import combined_library_v3

    return combined_library_v3()["combo_stack_hgb_spline_poly2"](seed)


RECIPES = {"lightgbm": _lightgbm, "extratrees": _extratrees, "mlp": _mlp, "spline_logistic": _spline_logistic,
           "logistic": _logistic,
           # amended library (PLAN 5.1, 2026-10-02)
           "poly2_logistic": _poly2_logistic, "power_logistic": _power_logistic,
           "transform_poly2": _transform_poly2, "transform_spline_pairs": _transform_spline_pairs,
           "stack": _stack}
FIXED_RECIPES = {"stack"}  # no tuned parameters: one trial suffices


@dataclass
class TuneResult:
    recipe: str
    best_risk: float
    best_params: dict
    n_trials: int
    seconds: float
    best_pred: np.ndarray


def tune_recipe(recipe: str, X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, P_eval: np.ndarray,
                metric: str = "log_loss", n_trials: int = 100, seed: int = 0) -> TuneResult:
    best = {"risk": np.inf, "pred": None}
    build = RECIPES[recipe]

    def objective(trial: optuna.Trial) -> float:
        model = build(trial, seed).fit(X_train, y_train)
        F = model.predict_proba(X_eval)
        risk = exact_moments(P_eval, loss_matrix(F, metric))[0]
        if risk < best["risk"]:
            best.update(risk=risk, pred=F)
        return risk

    t0 = time.perf_counter()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    n_trials = 1 if recipe in FIXED_RECIPES else n_trials
    study.optimize(objective, n_trials=n_trials)
    return TuneResult(recipe, float(study.best_value), study.best_params, n_trials, time.perf_counter() - t0,
                      best["pred"])


def achievable_reference(X_train, y_train, X_eval, P_eval, metric="log_loss", n_trials=100, seed=0,
                         recipes=tuple(RECIPES)) -> dict[str, TuneResult]:
    return {r: tune_recipe(r, X_train, y_train, X_eval, P_eval, metric, n_trials, seed) for r in recipes}
