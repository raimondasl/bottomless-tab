"""Starter models, one-shot canonical edits, and the achievable-reference library (PLAN §5.1).

The pre-screen uses a small fixed grid. The admission run at M0 replaces it with oracle-tuned TPE per
recipe. Everything here trains on the N_train training rows only, never on validation rows.
"""

from __future__ import annotations

from typing import Callable

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

Factory = Callable[[int], object]  # seed -> unfitted estimator


def starters() -> dict[str, Factory]:
    """Deliberately simple linear starters; the strength knob is the regularisation."""
    return {
        "logistic": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        "logistic_c0.01": lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)),
    }


def one_shot_edits() -> dict[str, Factory]:
    """Admission rule 2: no single canonical edit may close more than 60% of the headroom."""
    return {
        "hgb_default": lambda s: HistGradientBoostingClassifier(random_state=s),
        "rf_default": lambda s: RandomForestClassifier(random_state=s, n_jobs=1),
        "mlp_default": lambda s: make_pipeline(StandardScaler(), MLPClassifier(random_state=s, max_iter=500)),
    }


def prescreen_library() -> dict[str, Factory]:
    """A small fixed grid over the four recipe families, plus the starter recipe (review B8)."""
    lib: dict[str, Factory] = {"starter_logistic": starters()["logistic"]}
    for lr, leaves, it in [(0.05, 15, 200), (0.05, 31, 300), (0.1, 15, 100), (0.03, 7, 500)]:
        lib[f"hgb_lr{lr}_l{leaves}_it{it}"] = (
            lambda s, lr=lr, leaves=leaves, it=it: HistGradientBoostingClassifier(
                learning_rate=lr, max_leaf_nodes=leaves, max_iter=it, l2_regularization=1.0, random_state=s))
    for leaf, feat in [(5, 1.0), (20, 1.0), (10, "sqrt")]:
        lib[f"et_leaf{leaf}_{feat}"] = (
            lambda s, leaf=leaf, feat=feat: ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=leaf, max_features=feat, random_state=s, n_jobs=1))
    for hidden, alpha in [((64,), 1e-3), ((128, 64), 1e-2)]:
        lib[f"mlp_{'x'.join(map(str, hidden))}_a{alpha}"] = (
            lambda s, hidden=hidden, alpha=alpha: make_pipeline(
                StandardScaler(), MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True,
                                                max_iter=1000, random_state=s)))
    for knots, C in [(5, 1.0), (8, 0.3), (8, 3.0)]:
        lib[f"spline_k{knots}_C{C}"] = (
            lambda s, knots=knots, C=C: make_pipeline(
                StandardScaler(), SplineTransformer(n_knots=knots, degree=3),
                LogisticRegression(C=C, max_iter=5000)))
    return lib


# --- stricter admission harness (generator round 2, 2026-10-01; proposal, not yet adopted) -------
def one_shot_edits_strict() -> dict[str, Factory]:
    """The plan's rule-2 list plus the defaults of every other library family (spline-logistic, LightGBM).

    Round 1 of the generator panel showed that the plan's list misses the recipe family that wins the
    reference, so a single spline edit could close all the headroom while rule 2 passed.
    """
    from lightgbm import LGBMClassifier

    return {**one_shot_edits(),
            "spline_default": lambda s: make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3),
                                                      LogisticRegression(C=1.0, max_iter=5000)),
            "lgbm_default": lambda s: LGBMClassifier(random_state=s, n_jobs=1, verbose=-1)}


def combined_library() -> dict[str, Factory]:
    """Recipes that combine families, so the reference is not capped at one family's reach."""
    from sklearn.ensemble import StackingClassifier
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import PolynomialFeatures

    lib: dict[str, Factory] = {}
    for C in (0.1, 1.0):
        lib[f"combo_spline_interact_C{C}"] = (
            lambda s, C=C: make_pipeline(
                StandardScaler(),
                FeatureUnion([("spline", SplineTransformer(n_knots=6, degree=3)),
                              ("pairs", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]),
                LogisticRegression(C=C, max_iter=5000)))
    lib["combo_stack_hgb_spline"] = lambda s: StackingClassifier(
        estimators=[("hgb", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=200,
                                                           l2_regularization=1.0, random_state=s)),
                    ("spline", make_pipeline(StandardScaler(), SplineTransformer(n_knots=8, degree=3),
                                             LogisticRegression(C=3.0, max_iter=5000)))],
        final_estimator=LogisticRegression(max_iter=5000), cv=5, stack_method="predict_proba", n_jobs=1)
    return lib


def family(name: str) -> str:
    for prefix, fam in (("starter", "linear"), ("logistic", "linear"), ("hgb", "boosting"), ("lgbm", "boosting"),
                        ("et_", "bagging"), ("rf_", "bagging"), ("mlp", "mlp"), ("spline", "spline"),
                        ("combo_", "combined")):
        if name.startswith(prefix):
            return fam
    raise ValueError(name)


# --- round 3 harness: every single-edit family seen to close headroom in rounds 1-2 ---------------
def _poly2(C: float):
    from sklearn.preprocessing import PolynomialFeatures

    return lambda s: make_pipeline(StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
                                   LogisticRegression(C=C, max_iter=5000))


def _power_logistic(C: float):
    from sklearn.preprocessing import PowerTransformer

    return lambda s: make_pipeline(PowerTransformer(), LogisticRegression(C=C, max_iter=5000))


def one_shot_edits_v3() -> dict[str, Factory]:
    """Strict one-shots plus default degree-2 polynomial logistic and power-transformed logistic."""
    return {**one_shot_edits_strict(), "poly2_default": _poly2(1.0), "power_logistic_default": _power_logistic(1.0)}


def single_family_extras_v3() -> dict[str, Factory]:
    """Extra grid members for single-edit families beyond the pre-screen grid (poly2, power-logistic)."""
    return {"poly2_C0.1": _poly2(0.1), "poly2_C1.0": _poly2(1.0), "power_logistic_C1.0": _power_logistic(1.0)}


def combined_library_v3() -> dict[str, Factory]:
    """Combined recipes able to reach two-step structure (transform then interact; several families)."""
    from sklearn.ensemble import StackingClassifier
    from sklearn.pipeline import FeatureUnion
    from sklearn.preprocessing import PolynomialFeatures, PowerTransformer

    lib = dict(combined_library())
    for C in (0.1, 1.0):
        lib[f"combo_power_poly2_C{C}"] = (
            lambda s, C=C: make_pipeline(PowerTransformer(), PolynomialFeatures(degree=2, include_bias=False),
                                         LogisticRegression(C=C, max_iter=5000)))
    from sklearn.preprocessing import QuantileTransformer

    lib["combo_quantile_poly2_C0.1"] = lambda s: make_pipeline(
        QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=s),
        PolynomialFeatures(degree=2, include_bias=False), LogisticRegression(C=0.1, max_iter=5000))
    lib["combo_power_spline_pairs_C0.3"] = lambda s: make_pipeline(
        PowerTransformer(),
        FeatureUnion([("spline", SplineTransformer(n_knots=6, degree=3)),
                      ("pairs", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False))]),
        LogisticRegression(C=0.3, max_iter=5000))
    lib["combo_stack_hgb_spline_poly2"] = lambda s: StackingClassifier(
        estimators=[("hgb", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, max_iter=200,
                                                           l2_regularization=1.0, random_state=s)),
                    ("spline", make_pipeline(StandardScaler(), SplineTransformer(n_knots=8, degree=3),
                                             LogisticRegression(C=3.0, max_iter=5000))),
                    ("poly2", _poly2(0.1)(s))],
        final_estimator=LogisticRegression(max_iter=5000), cv=5, stack_method="predict_proba", n_jobs=1)
    return lib


def family_v3(name: str) -> str:
    for prefix, fam in (("poly2", "poly2"), ("power_logistic", "power_linear")):
        if name.startswith(prefix):
            return fam
    return family(name)
