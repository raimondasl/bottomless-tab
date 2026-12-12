"""One scoring function for validation (sampled labels) and true risk (exact P(y|x)).

Every score goes through the same clipping, renormalisation and tie rule, so V, V', T and the Bayes
risk are comparable (review B6/D1). Functions return per-row losses; callers average them, which also
gives the paired standard errors the gates and SU need.

Classification predictions are probability matrices F [n, K]; regression predictions are vectors.
The clip value is a proposal pending PREREG (``CLIP_EPS``).
"""

from __future__ import annotations

import numpy as np

CLIP_EPS = 1e-6
ROW_SUM_TOL = 1e-3


class InvalidPrediction(ValueError):
    pass


def check_proba(F: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.shape != (n, n_classes):
        raise InvalidPrediction(f"expected shape {(n, n_classes)}, got {F.shape}")
    if not np.all(np.isfinite(F)):
        raise InvalidPrediction("non-finite probabilities")
    if np.any(F < 0):
        raise InvalidPrediction("negative probabilities")
    if np.any(np.abs(F.sum(axis=1) - 1.0) > ROW_SUM_TOL):
        raise InvalidPrediction(f"row sums differ from 1 by more than {ROW_SUM_TOL}")
    return F


def check_values(f: np.ndarray, n: int) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    if f.shape != (n,):
        raise InvalidPrediction(f"expected shape {(n,)}, got {f.shape}")
    if not np.all(np.isfinite(f)):
        raise InvalidPrediction("non-finite predictions")
    return f


def clip_renorm(F: np.ndarray, eps: float = CLIP_EPS) -> np.ndarray:
    F = np.clip(F, eps, 1.0)
    return F / F.sum(axis=1, keepdims=True)


def hard_labels(F: np.ndarray) -> np.ndarray:
    """argmax with ties going to the lowest class index."""
    return np.argmax(F, axis=1)


# per-row losses against sampled labels (validation scores) -------------------------------------
def log_loss_rows(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    Q = clip_renorm(F)
    return -np.log(Q[np.arange(len(y)), y])


def error_rows(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    """0-1 loss (1 - accuracy) per row."""
    return (hard_labels(F) != y).astype(float)


def brier_rows(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    onehot = np.zeros_like(F)
    onehot[np.arange(len(y)), y] = 1.0
    return ((F - onehot) ** 2).sum(axis=1)


def squared_error_rows(y: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (f - y) ** 2


# per-row exact expected losses given the oracle (true risk) -------------------------------------
def exact_log_loss_rows(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    return -(P * np.log(clip_renorm(F))).sum(axis=1)


def exact_error_rows(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 1.0 - P[np.arange(P.shape[0]), hard_labels(F)]


def exact_brier_rows(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    return ((F - P) ** 2).sum(axis=1) + (P * (1.0 - P)).sum(axis=1)


def exact_squared_error_rows(mean: np.ndarray, var: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (f - mean) ** 2 + var


def exact_log_loss_second_moment_rows(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """E[loss^2 | x] for log-loss, for the exact per-row loss variance (SU denominator)."""
    return (P * np.log(clip_renorm(F)) ** 2).sum(axis=1)


EXACT = {"log_loss": exact_log_loss_rows, "error": exact_error_rows, "brier": exact_brier_rows}
SAMPLED = {"log_loss": log_loss_rows, "error": error_rows, "brier": brier_rows}


def mean_and_se(rows: np.ndarray) -> tuple[float, float]:
    rows = np.asarray(rows, dtype=float)
    return float(rows.mean()), float(rows.std(ddof=1) / np.sqrt(rows.size))
