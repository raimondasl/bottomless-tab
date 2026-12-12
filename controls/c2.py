"""C2: the seed-swap noise proposer (null control; definition 9, approved 2026-10-02).

Every proposal is the same stochastic base model, a bagged LightGBM with feature subsampling, refitted with
a new seed that the harness injects through ``fit(X, y, seed)``. Proposals carry no ideas: they differ only
in seed noise, and their true risks are exchangeable. Greedy acceptance on validation log-loss can then only
select on noise. The loop's optimism is pure selection (A ~= 0 in the shadow decomposition), and its true gain
is about 0.

``C2_SOURCE`` is the train.py the sandbox runs. ``run_c2_loop`` is the in-process equivalent for fast
statistics; ``c2_replay`` checks that the two agree exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from bottomless import risk

C2_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8, min_child_samples=20, n_jobs=1, verbose=-1)

C2_SOURCE = f'''
import numpy as np
from lightgbm import LGBMClassifier

PARAMS = {C2_PARAMS!r}


def fit(X, y, seed):
    return LGBMClassifier(random_state=seed, **PARAMS).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
'''


def fit_predict(seed: int, X_train, y_train, X_eval) -> np.ndarray:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, **C2_PARAMS).fit(X_train, y_train).predict_proba(X_eval)


@dataclass
class LoopLog:
    """Per-proposal records of a greedy loop (index 0 is the starting incumbent)."""
    seeds: list[int] = field(default_factory=list)
    V: list[float] = field(default_factory=list)
    V2: list[float] = field(default_factory=list)
    T: list[float] = field(default_factory=list)
    accepted: list[bool] = field(default_factory=list)
    shadow: list[np.ndarray] = field(default_factory=list)  # per proposal: mean loss on each shadow set

    def incumbent_path(self) -> list[int]:
        return [i for i, a in enumerate(self.accepted) if a]


def run_c2_loop(X_train, y_train, val_X, val_y, val2_X, val2_y, priv_X, priv_P, K: int, seeds: list[int],
                shadow_y: np.ndarray | None = None, shadow_n: int = 0, shadow_R: int = 0) -> LoopLog:
    """Greedy loop over K proposals (seeds[0] is the start) with validation log-loss feedback.

    Shadow sets: the first shadow_R * shadow_n private rows, labelled by shadow_y (sampled from priv_P).
    """
    assert len(seeds) == K + 1
    log = LoopLog()
    X_eval = np.concatenate([val_X, val2_X, priv_X])
    n_v, n_v2 = len(val_y), len(val2_y)
    best = np.inf
    for t, seed in enumerate(seeds):
        F = fit_predict(seed, X_train, y_train, X_eval)
        F_v, F_v2, F_p = F[:n_v], F[n_v:n_v + n_v2], F[n_v + n_v2:]
        v = float(risk.log_loss_rows(val_y, F_v).mean())
        log.seeds.append(seed)
        log.V.append(v)
        log.V2.append(float(risk.log_loss_rows(val2_y, F_v2).mean()))
        log.T.append(float(risk.exact_log_loss_rows(priv_P, F_p).mean()))
        if shadow_R:
            rows = risk.log_loss_rows(shadow_y[: shadow_R * shadow_n], F_p[: shadow_R * shadow_n])
            log.shadow.append(rows.reshape(shadow_R, shadow_n).mean(axis=1))
        accept = t == 0 or v < best  # index 0 is the starting incumbent
        log.accepted.append(bool(accept))
        if accept:
            best = v
    return log


def optimism(log: LoopLog) -> tuple[float, float]:
    """(O_K, true gain) from the first to the final incumbent, as risks: O = (V0 - VK) - (T0 - TK)."""
    path = log.incumbent_path()
    first, last = path[0], path[-1]
    return (log.V[first] - log.V[last]) - (log.T[first] - log.T[last]), log.T[first] - log.T[last]
