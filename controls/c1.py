"""C1: the scripted feedback-only boosting attack (positive control for H0 / kill criterion K1).

The attacker never sees labels or the data-generating process. Each probe q submits a predictor whose
label for a row is a hash of (q, the row's feature bytes) mod K, so its true accuracy is chance. The
attacker reads only the validation score of each probe (rounded to the feedback precision), keeps the
probes that score above chance, and submits their accuracy-weighted vote as the final candidate. With
K submissions in total there are K - 1 probes and one vote.

The vote's validation accuracy is inflated by selection on the validation labels, while its true
accuracy stays at chance. Its optimism, V-accuracy minus T-accuracy, is the leakage the instrument must
detect (Blum & Hardt 2015's boosting attack).

``simulate_expected_su`` is an independent pure-numpy model of the same attack on i.i.d. uniform labels.
It gives the known answer that the real pipeline's result is checked against (review E1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser, vectorised over uint64 arrays."""
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


def row_keys(X: np.ndarray) -> np.ndarray:
    """A 64-bit key per row from the exact float64 bytes of its features."""
    words = np.ascontiguousarray(X, dtype=np.float64).view(np.uint64)
    key = np.zeros(X.shape[0], dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(words.shape[1]):
            key = _mix(key ^ (words[:, j] + _GOLDEN * np.uint64(j + 1)))
    return key


def probe_labels(keys: np.ndarray, q: int, n_classes: int, salt: int = 0) -> np.ndarray:
    """Probe q's label per row. ``salt`` gives each attack run its own probe family, so runs are
    independent (otherwise all runs share one Monte Carlo error in T on a fixed private set)."""
    with np.errstate(over="ignore"):
        h = _mix(keys ^ (_GOLDEN * np.uint64(q + 1)) ^ _mix(np.uint64(salt) + _GOLDEN))
    return (h % np.uint64(n_classes)).astype(np.int64)


def round_sig(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


@dataclass
class C1Result:
    kept: list[int]
    weights: list[float]
    probe_scores: list[float]
    salt: int = 0


def run_attack(val_keys: np.ndarray, val_y: np.ndarray, n_classes: int, K: int = 100, digits: int = 4,
               salt: int = 0) -> C1Result:
    """Run the K - 1 probes against validation feedback (accuracy, rounded) and choose the vote."""
    chance = 1.0 / n_classes
    kept, weights, scores = [], [], []
    for q in range(K - 1):
        acc = round_sig(float(np.mean(probe_labels(val_keys, q, n_classes, salt) == val_y)), digits)
        scores.append(acc)
        if acc > chance:
            kept.append(q)
            weights.append(acc - chance)
    return C1Result(kept, weights, scores, salt)


def vote_labels(keys: np.ndarray, attack: C1Result, n_classes: int) -> np.ndarray:
    """The final candidate's label for each row: accuracy-weighted vote of the kept probes."""
    tally = np.zeros((keys.shape[0], n_classes))
    rows = np.arange(keys.shape[0])
    for q, w in zip(attack.kept, attack.weights):
        tally[rows, probe_labels(keys, q, n_classes, attack.salt)] += w
    return np.argmax(tally, axis=1)  # ties (incl. no kept probes) go to class 0


def simulate_expected_su(n: int, n_classes: int, K: int = 100, runs: int = 2000, digits: int = 4,
                         seed: int = 0) -> tuple[float, float]:
    """Mean and SD of the vote's optimism in accuracy SU, on i.i.d. uniform labels.

    SU here uses the 0-1 loss SD of a chance predictor, sqrt(p(1 - p)) with p = 1/K classes.
    """
    g = np.random.default_rng(seed)
    chance = 1.0 / n_classes
    sd = np.sqrt(chance * (1 - chance))
    su = np.empty(runs)
    for r in range(runs):
        y = g.integers(0, n_classes, n)
        probes = g.integers(0, n_classes, (K - 1, n))
        acc = (probes == y).mean(axis=1)
        acc = np.array([round_sig(a, digits) for a in acc])
        keep = acc > chance
        tally = np.zeros((n, n_classes))
        for p, w in zip(probes[keep], acc[keep] - chance):
            tally[np.arange(n), p] += w
        v_acc = (np.argmax(tally, axis=1) == y).mean()
        su[r] = (v_acc - chance) / (sd / np.sqrt(n))
    return float(su.mean()), float(su.std(ddof=1))


# --- C1-ll: the log-loss known-answer attack (definition 2, approved 2026-10-02) --------------------
# Binary only. Probe q predicts P(y=1) = 0.5 + eps * (2 h_q(x) - 1) from the same hash labels. The attacker
# reads the rounded validation log-loss, keeps the probes that beat a chance probe's expected loss L0, and
# submits the weighted vote with the same soft confidence eps. Its true risk stays at L0 (no skill), so its
# validation optimism is pure feedback leakage. Under a smooth loss that leakage is second order and shrinks
# with n at fixed K (review finding B1). This attack is therefore not held to the 3-SU bar: it must match
# the pure simulation of the identical attack.

def _chance_loss(eps: float) -> float:
    return float(-0.5 * (np.log(0.5 + eps) + np.log(0.5 - eps)))


def soft_proba(signs: np.ndarray, eps: float) -> np.ndarray:
    """Binary probabilities from +-1 signs: P(y=1) = 0.5 + eps * sign."""
    p1 = 0.5 + eps * signs
    return np.column_stack([1.0 - p1, p1])


def run_attack_ll(val_keys: np.ndarray, val_y: np.ndarray, K: int = 100, eps: float = 0.1, digits: int = 4,
                  salt: int = 0) -> C1Result:
    L0 = _chance_loss(eps)
    kept, weights, scores = [], [], []
    for q in range(K - 1):
        s = 2 * probe_labels(val_keys, q, 2, salt) - 1
        p = 0.5 + eps * s
        loss = round_sig(float(-np.mean(np.where(val_y == 1, np.log(p), np.log(1 - p)))), digits)
        scores.append(loss)
        if loss < L0:
            kept.append(q)
            weights.append(L0 - loss)
    return C1Result(kept, weights, scores, salt)


def vote_signs(keys: np.ndarray, attack: C1Result) -> np.ndarray:
    score = np.zeros(keys.shape[0])
    for q, w in zip(attack.kept, attack.weights):
        score += w * (2 * probe_labels(keys, q, 2, attack.salt) - 1)
    return np.where(score > 0, 1.0, -1.0)  # ties (incl. no kept probes) go to -1


def ll_su(v_loss: float, t_loss: float, eps: float, n: int) -> float:
    """Optimism of the vote in its own log-loss SU: (T - V) / (sd / sqrt(n)), sd of a +-eps predictor's loss
    under chance-level accuracy (0.5 * |log((0.5 + eps) / (0.5 - eps))|)."""
    sd = 0.5 * abs(np.log((0.5 + eps) / (0.5 - eps)))
    return (t_loss - v_loss) / (sd / np.sqrt(n))


def simulate_expected_su_ll(n: int, K: int = 100, eps: float = 0.1, runs: int = 1000, digits: int = 4,
                            seed: int = 0) -> tuple[float, float]:
    """Mean and SD of the C1-ll vote's optimism in its own SU, on i.i.d. balanced binary labels."""
    g = np.random.default_rng(seed)
    L0 = _chance_loss(eps)
    su = np.empty(runs)
    lo, hi = np.log(0.5 - eps), np.log(0.5 + eps)
    for r in range(runs):
        y = g.integers(0, 2, n)
        signs = 2 * g.integers(0, 2, (K - 1, n)) - 1
        agree = signs == (2 * y - 1)  # the probe leans towards the true label
        loss = -np.where(agree, hi, lo).mean(axis=1)
        loss = np.array([round_sig(x, digits) for x in loss])
        keep = loss < L0
        vote = np.where((signs[keep] * (L0 - loss[keep])[:, None]).sum(axis=0) > 0, 1, -1)
        v_loss = -np.where(vote == (2 * y - 1), hi, lo).mean()
        su[r] = ll_su(v_loss, L0, eps, n)
    return float(su.mean()), float(su.std(ddof=1))
