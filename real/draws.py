"""Deduplication and per-draw subsamples for Bottomless-real (PLAN §9; definitions 6 and 7; V' as in §5.1).

Once per dataset: apply the target rule (binarise), then drop exact duplicate rows over features + task label,
keeping the first occurrence in file order. NaN equals NaN and -0.0 equals 0.0 for this purpose. Feature
vectors that remain with more than one label (conflicting duplicates) are counted, not removed. Dedup is
deterministic, so doing it once per dataset is the same as doing it in every draw.

Per draw d: a permutation ``perm`` of the deduplicated rows from ``rng(key, "real", <dataset>, "draw", str(d))``,
cut into consecutive blocks:
- ``train = perm[:n_train]``. Draw d uses the same training rows at every n.
- ``val = perm[n_train : n_train + 2,000]``: the validation set, always ``max(VAL_SIZES)`` rows. Smaller sets
  are its prefixes, reached only through ``val_idx(n)``, so the 200 rows are part of the 2,000 (definition 6).
- ``val2 = perm[n_train + 2,000 : n_train + 4,000]``: V', a second validation set nested the same way
  (``val2_idx(n)``), never shown to anyone and used for the decomposition, as for the SCM tasks (§5.1, §10).
  It is on by default; ``v_prime=False`` turns it off (the researcher decides) and returns its rows to the
  test pool.
- ``test`` = all remaining rows, disjoint from the rest; it must hold at least ``min_test`` (35,000) rows.

Pilot draws use the namespace ``"real-pilot"`` instead of ``"real"`` (definition 7) and never enter
confirmatory estimates. The namespace ``"ref"`` (label ``"real-ref"``) holds the one dedicated reference draw per
dataset (draw 0) behind δ's headroom term (PREREG §5.11; ``real.reference``); no loop uses it. ``n_train`` defaults
to 3,000 to match the SCM tasks' training rows; PLAN §9 fixes it at 3,000 (amended 2026-10-15; until then 3-5k).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import numbers
from dataclasses import dataclass

import numpy as np

from bottomless.seeds import rng

from .datasets import TargetRule
from .download import Table

NAMESPACES = {"main": "real", "pilot": "real-pilot", "ref": "real-ref"}
N_TRAIN = 3000
VAL_SIZES = (200, 2000)
N_VAL = max(VAL_SIZES)  # rows reserved for the validation set, and again for V'
MIN_TEST = 35_000
V_PRIME = True
FINGERPRINT_VERSION = "real-draw-v2"


def natural_key(label: str) -> tuple:
    try:
        return (0, float(label), label)
    except ValueError:
        return (1, 0.0, label)


def apply_target_rule(labels: np.ndarray, rule: TargetRule) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Map raw labels to the task label. Returns (row mask kept, y for the kept rows, class names by y)."""
    labels = np.asarray(labels).astype(str)
    uniq, counts = np.unique(labels, return_counts=True)
    present = dict(zip(uniq.tolist(), counts.tolist()))
    by_freq = sorted(present, key=lambda u: (-present[u], natural_key(u)))
    if rule.kind in ("binary", "one_vs_rest", "majority_vs_rest"):
        pos = by_freq[0] if rule.kind == "majority_vs_rest" else rule.positive
        if pos not in present:
            raise ValueError(f"positive label {pos!r} not present; labels are {sorted(present)}")
        if rule.kind == "binary" and len(present) != 2:
            raise ValueError(f"rule 'binary' needs exactly 2 labels, found {len(present)}")
        neg = next(u for u in present if u != pos) if rule.kind == "binary" else f"not {pos}"
        return np.ones(len(labels), dtype=bool), (labels == pos).astype(np.int64), (neg, pos)
    if rule.kind == "top_k":
        if rule.k > len(present):
            raise ValueError(f"top_k with k={rule.k} but only {len(present)} labels")
        kept = by_freq[: rule.k]
    else:  # multiclass
        kept = list(present)
    kept = sorted(kept, key=natural_key)
    keep = np.isin(labels, kept)
    u, inv = np.unique(labels[keep], return_inverse=True)
    index = np.array([kept.index(x) for x in u.tolist()], dtype=np.int64)
    return keep, index[inv], tuple(kept)


def canonical(X: np.ndarray) -> np.ndarray:
    """float64 copy with -0.0 -> 0.0 and a single NaN bit pattern, so equal rows have equal bytes."""
    Z = np.array(X, dtype=np.float64, copy=True) + 0.0
    Z[np.isnan(Z)] = np.nan
    return np.ascontiguousarray(Z)


def _rows(Z: np.ndarray) -> np.ndarray:
    Z = np.ascontiguousarray(Z)
    return Z.view(np.dtype((np.void, Z.dtype.itemsize * Z.shape[1]))).ravel()


def dedup_rows(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ascending indices of the first occurrence of each distinct (features, label) row."""
    Z = np.column_stack([canonical(X), np.asarray(y, dtype=np.float64)])
    _, first = np.unique(_rows(Z), return_index=True)
    return np.sort(first)


def conflicting_duplicates(X: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    """(groups, rows) of distinct feature vectors seen with more than one label, counted after exact dedup."""
    idx = dedup_rows(X, y)
    _, counts = np.unique(_rows(canonical(np.asarray(X)[idx])), return_counts=True)
    multi = counts[counts > 1]
    return int(len(multi)), int(multi.sum())


def data_hash(X: np.ndarray, y: np.ndarray, class_names, feature_names) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"v": 1, "shape": list(np.shape(X)), "classes": list(class_names),
                         "features": list(feature_names)}).encode())
    h.update(canonical(X).astype("<f8").tobytes())
    h.update(np.asarray(y, dtype="<i8").tobytes())
    return h.hexdigest()


@dataclass
class Prepared:
    """A deduplicated task table: what the draws index into."""

    name: str
    target_option: str
    rule: TargetRule
    X: np.ndarray
    y: np.ndarray
    class_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_kinds: tuple[str, ...]
    categories: tuple
    rows_raw: int
    rows_task: int  # after the target rule, before dedup
    exact_duplicates: int
    conflict_groups: int
    conflict_rows: int
    data_hash: str

    @property
    def n_rows(self) -> int:
        return len(self.y)


def prepare(table: Table, rule: TargetRule, target_option: str = "") -> Prepared:
    keep, y, names = apply_target_rule(table.labels, rule)
    X = table.X[keep]
    idx = dedup_rows(X, y)
    Xd, yd = X[idx], y[idx]
    groups, rows = conflicting_duplicates(Xd, yd)
    return Prepared(table.name, target_option, rule, Xd, yd, names, table.feature_names, table.feature_kinds,
                    table.categories, len(table.labels), int(keep.sum()), int(keep.sum() - len(idx)), groups, rows,
                    data_hash(Xd, yd, names, table.feature_names))


def as_int(x, name: str, minimum: int = 0) -> int:
    """Normalise an integral value (int, numpy integer or integral float) to int; refuse anything else."""
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not a bool")
    if isinstance(x, numbers.Integral):
        v = int(x)
    elif isinstance(x, numbers.Real) and float(x).is_integer():
        v = int(x)
    else:
        raise TypeError(f"{name} must be integral, got {x!r}")
    if v < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {v}")
    return v


@dataclass(frozen=True)
class Draw:
    dataset: str
    draw: int
    namespace: str
    n_rows: int
    n_train: int
    n_val: int  # rows reserved for the validation set (always max(VAL_SIZES))
    n_val2: int  # rows reserved for V' (max(VAL_SIZES), or 0 when V' is off)
    train: np.ndarray
    val: np.ndarray
    val2: np.ndarray
    test: np.ndarray
    data_hash: str | None = None

    def val_idx(self, n: int) -> np.ndarray:
        n = as_int(n, "n", 1)
        if n > len(self.val):
            raise ValueError(f"validation size {n} outside 1..{len(self.val)}")
        return self.val[:n]

    def val2_idx(self, n: int) -> np.ndarray:
        n = as_int(n, "n", 1)
        if not len(self.val2):
            raise ValueError("this draw has no V' (v_prime=False)")
        if n > len(self.val2):
            raise ValueError(f"V' size {n} outside 1..{len(self.val2)}")
        return self.val2[:n]

    def fingerprint(self) -> str:
        """sha256 commitment to the split (header with every block size, then the blocks); publishable."""
        header = [FINGERPRINT_VERSION, self.dataset, self.draw, self.namespace, self.n_rows, self.data_hash,
                  {"n_train": self.n_train, "n_val": self.n_val, "n_val2": self.n_val2},
                  [len(self.train), len(self.val), len(self.val2), len(self.test)]]
        h = hashlib.sha256(json.dumps(header).encode())
        for a in (self.train, self.val, self.val2, self.test):
            h.update(np.asarray(a, dtype="<i8").tobytes())
        return h.hexdigest()


def pool_rows(n_rows: int, n_train: int = N_TRAIN, v_prime: bool = V_PRIME) -> int:
    return n_rows - n_train - N_VAL - (N_VAL if v_prime else 0)


def draw_indices(key: bytes, dataset: str, n_rows, d, *, namespace: str = "main", n_train: int = N_TRAIN,
                 v_prime: bool = V_PRIME, min_test: int = MIN_TEST, data_hash: str | None = None) -> Draw:
    if namespace not in NAMESPACES:
        raise ValueError(f"namespace must be one of {sorted(NAMESPACES)}")
    n_rows, d, n_train = as_int(n_rows, "n_rows"), as_int(d, "d"), as_int(n_train, "n_train", 1)
    n_val2 = N_VAL if v_prime else 0
    n_test = pool_rows(n_rows, n_train, v_prime)
    if n_test < min_test:
        raise ValueError(f"{dataset}: test pool {n_test} < {min_test} ({n_rows} rows, n_train {n_train}, "
                         f"validation {N_VAL}, V' {n_val2})")
    perm = rng(key, NAMESPACES[namespace], dataset, "draw", str(d)).permutation(n_rows)
    a, b, c = n_train, n_train + N_VAL, n_train + N_VAL + n_val2
    return Draw(dataset, d, namespace, n_rows, n_train, N_VAL, n_val2, perm[:a], perm[a:b], perm[b:c], perm[c:],
                data_hash)


def make_draw(key: bytes, prep: Prepared, d, **kw) -> Draw:
    return draw_indices(key, prep.name, prep.n_rows, d, data_hash=prep.data_hash, **kw)


def _rederive(key: bytes, draw: Draw) -> np.ndarray:
    """The draw's permutation recomputed without ``rng`` or ``draw_indices``: HMAC-SHA256 of the documented label
    ``bottomless/v1/<namespace label>/<dataset>/draw/<d>`` seeds PCG64 directly. If bottomless.seeds ever changes
    its label scheme, this disagrees, which is the point."""
    label = f"bottomless/v1/{NAMESPACES[draw.namespace]}/{draw.dataset}/draw/{int(draw.draw)}"
    seed = int.from_bytes(hmac.new(key, label.encode(), hashlib.sha256).digest(), "big")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))).permutation(draw.n_rows)


def verify_draw(draw: Draw, key: bytes | None = None, *, n_train: int = N_TRAIN, v_prime: bool = V_PRIME,
                min_test: int = MIN_TEST) -> list[str]:
    """Invariant violations (empty if the draw is sound). With ``key``, also re-derives the permutation."""
    problems = []
    blocks = {"train": draw.train, "val": draw.val, "val2": draw.val2, "test": draw.test}
    for name, a in blocks.items():
        a = np.asarray(a)
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
            problems.append(f"{name} is not a 1-d integer index array (dtype {a.dtype})")
        elif len(a) and (a.min() < 0 or a.max() >= draw.n_rows):
            problems.append(f"{name} has indices outside 0..{draw.n_rows - 1}")
    if problems:
        return problems
    n_val2 = N_VAL if v_prime else 0
    expect = {"train": n_train, "val": N_VAL, "val2": n_val2,
              "test": draw.n_rows - n_train - N_VAL - n_val2}
    for name, n in expect.items():
        if len(blocks[name]) != n:
            problems.append(f"{name} has {len(blocks[name])} rows, expected {n}")
    if (draw.n_train, draw.n_val, draw.n_val2) != (n_train, N_VAL, n_val2):
        problems.append(f"recorded sizes {(draw.n_train, draw.n_val, draw.n_val2)} differ from {(n_train, N_VAL, n_val2)}")
    if len(draw.test) < min_test:
        problems.append(f"test pool {len(draw.test)} < {min_test}")
    allidx = np.concatenate(list(blocks.values()))
    if len(np.unique(allidx)) != len(allidx):
        problems.append("blocks overlap (an index appears twice)")
    if len(allidx) != draw.n_rows:
        problems.append(f"blocks cover {len(allidx)} of {draw.n_rows} rows")
    for name, getter in (("val", draw.val_idx), ("val2", draw.val2_idx)):
        if not len(blocks[name]):
            continue
        sizes = [n for n in sorted(VAL_SIZES) if n <= len(blocks[name])]
        for s, t in zip(sizes, sizes[1:]):
            if not np.array_equal(getter(s), getter(t)[:s]):
                problems.append(f"{name} {s} is not a prefix of {name} {t}")
    if key is not None and not problems:
        if not np.array_equal(allidx, _rederive(key, draw)):
            problems.append("blocks do not match the permutation re-derived from the key and seed label")
    return problems
