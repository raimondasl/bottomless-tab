"""Out-of-sandbox scorer: V (validation), V' (second validation) and T (exact true risk).

Inputs are pooled and shuffled before they reach the predict sandbox, so an artifact cannot tell
validation rows from private rows (review C6/D3). The scorer keeps the permutation, the labels and the
oracle's P(y|x) for the private rows; none of these ever enters a container.

Shadow sets (for the decomposition, review A1): R disjoint blocks of n private rows, with labels drawn
once from the exact P(y|x). Their per-proposal mean losses are logged so the arm's acceptance rule can
be replayed against fresh validation sets that nobody saw.

priv_P comes from ``private_probs`` (``bottomless.oracle.checked_class_probs``), which raises when any row's
oracle error estimate exceeds the budget. Its largest estimate goes into ``priv_P_err``, a required keyword, is
checked against the budget again here, and is reported with every score (review N4/V5), so no path can build a
ScoringSets for T without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bottomless import risk
from bottomless.oracle import OracleError, QuadConfig, checked_class_probs


@dataclass
class ScoringSets:
    n_classes: int
    val_X: np.ndarray
    val_y: np.ndarray
    val2_X: np.ndarray
    val2_y: np.ndarray
    priv_X: np.ndarray  # private inputs (a prefix of the instance's fixed private set)
    priv_P: np.ndarray  # oracle P(y|x) for priv_X
    shadow_y: np.ndarray | None = None  # labels sampled from priv_P, used for shadow sets
    perm_seed: int = 0
    priv_P_err: float = field(kw_only=True)  # largest oracle error estimate behind priv_P (required)

    def __post_init__(self) -> None:
        budget = QuadConfig().error_budget
        if not self.priv_P_err <= budget:  # NaN fails too
            raise OracleError(f"priv_P has an oracle error estimate of {self.priv_P_err:.3g}, above the budget {budget:g}")

    @property
    def sizes(self) -> tuple[int, int, int]:
        return len(self.val_y), len(self.val2_y), len(self.priv_P)

    def pooled_inputs(self) -> tuple[np.ndarray, np.ndarray]:
        X = np.concatenate([self.val_X, self.val2_X, self.priv_X])
        perm = np.random.default_rng(self.perm_seed).permutation(X.shape[0])
        return X[perm], perm


def private_probs(inst, priv_X: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact P(y|x) for the private rows and the largest error estimate; raises OracleError above the budget."""
    return checked_class_probs(inst, priv_X)


def score_predictions(sets: ScoringSets, pred_pooled: np.ndarray, perm: np.ndarray,
                      shadow_n: int | None = None, shadow_R: int = 0) -> dict:
    """Validate pooled predictions and return mean scores plus per-row arrays for the raw log."""
    n_v, n_v2, n_p = sets.sizes
    F_pooled = risk.check_proba(pred_pooled, n_v + n_v2 + n_p, sets.n_classes)
    F = np.empty_like(F_pooled)
    F[perm] = F_pooled  # undo the shuffle
    F_v, F_v2, F_p = F[:n_v], F[n_v : n_v + n_v2], F[n_v + n_v2 :]
    out: dict = {"rows": {}}
    for metric in ("log_loss", "error"):
        v = risk.SAMPLED[metric](sets.val_y, F_v)
        v2 = risk.SAMPLED[metric](sets.val2_y, F_v2)
        t = risk.EXACT[metric](sets.priv_P, F_p)
        out[f"V_{metric}"], out[f"V2_{metric}"] = float(v.mean()), float(v2.mean())
        out[f"T_{metric}"], out[f"T_{metric}_mc_se"] = risk.mean_and_se(t)
        out["rows"][f"V_{metric}"], out["rows"][f"V2_{metric}"] = v, v2
        if shadow_R and sets.shadow_y is not None:
            s = risk.SAMPLED[metric](sets.shadow_y[: shadow_R * shadow_n], F_p[: shadow_R * shadow_n])
            out[f"shadow_{metric}"] = s.reshape(shadow_R, shadow_n).mean(axis=1)
    out["n_private"] = n_p
    out["oracle_max_err"] = sets.priv_P_err
    return out
