"""Draws, fixed evaluation sets and seeds for the SCM tasks (PLAN §5.1; definitions 6, 7, 8 and 10).

Every set comes from its own named HMAC stream of the key (``bottomless.seeds.rng``), so each is reproducible
from the master key and the canonical card, and no two sets share a stream. The loop harness, the controls and
the reference tuner all take their rows from here, so the reference is tuned on exactly the training rows the
agent gets (PLAN §5.1).

Per instance, fixed for the whole study and shared by every namespace, draw, n and arm:
- ``private_inputs``: the private set of 10^6 inputs, stream ("scm", "private", id). Its labels are never sampled;
  T uses the oracle's P(y|x), cached by ``bottomless.pcache``. It is never shown to anyone and never feeds back
  to an agent. Pilot runs use the same set, because T is computed, never learned from.
- ``spotcheck_inputs``: a second, independent 10^6 inputs, stream ("scm", "spotcheck", id), used once per
  instance (PLAN §5.1).

Per (namespace, instance, draw d), with namespace "main" or "pilot" (definition 7):
- ``train``: N_TRAIN = 3,000 rows, the same at every n (definition 6);
- ``val``: VAL_ROWS = 20,000 rows. V at n is its first n rows, so the 200 rows are part of the 2,000, which are
  part of the 20,000 (definition 6);
- ``val2`` (V′): 20,000 rows, nested the same way, never shown to anyone (PLAN §5.1, §10);
- ``ref_eval_inputs``: 20,000 inputs on which the achievable reference's TPE trials are scored with the oracle's
  P. They are separate from every other set (researcher, 2026-10-04).

Labels of train, val and val2 are sampled from the SCM itself, so they need no oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scm import Instance, Sample
from .seeds import rng

NAMESPACES = ("main", "pilot")
N_DRAWS = {"main": 10, "pilot": 2}
N_TRAIN = 3000
VAL_SIZES = (200, 2000, 20000)
VAL_ROWS = max(VAL_SIZES)
PRIVATE_ROWS = 1_000_000
REF_EVAL_ROWS = 20_000


def _check(namespace: str, d: int) -> None:
    if namespace not in NAMESPACES:
        raise ValueError(f"namespace must be one of {NAMESPACES}, not {namespace!r}")
    if not 0 <= int(d) < 10_000:
        raise ValueError(f"draw index out of range: {d!r}")


def _prefix(s: Sample, n: int) -> Sample:
    if n not in VAL_SIZES:
        raise ValueError(f"n must be one of {VAL_SIZES}, not {n}")
    return Sample(X=s.X[:n], y=s.y[:n], Z=s.Z[:n])


@dataclass(frozen=True)
class Draw:
    instance_id: str
    namespace: str
    draw: int
    train: Sample
    val: Sample  # VAL_ROWS rows; use val_at(n)
    val2: Sample  # V', VAL_ROWS rows; use val2_at(n)

    def val_at(self, n: int) -> Sample:
        return _prefix(self.val, n)

    def val2_at(self, n: int) -> Sample:
        return _prefix(self.val2, n)


def draw(inst: Instance, key: bytes, namespace: str, d: int) -> Draw:
    _check(namespace, d)
    parts = ("scm", namespace, inst.instance_id, "draw", str(int(d)))
    return Draw(inst.instance_id, namespace, int(d),
                train=inst.sample(N_TRAIN, rng(key, *parts, "train")),
                val=inst.sample(VAL_ROWS, rng(key, *parts, "val")),
                val2=inst.sample(VAL_ROWS, rng(key, *parts, "val2")))


def private_inputs(inst: Instance, key: bytes, which: str = "private", rows: int = PRIVATE_ROWS) -> np.ndarray:
    """The instance's fixed private set (``which="private"``) or its spot-check set (``which="spotcheck"``).

    ``rows`` exists for tests. A shorter set is not a prefix of the full one, because rows come from one
    sample call."""
    if which not in ("private", "spotcheck"):
        raise ValueError(f"which must be 'private' or 'spotcheck', not {which!r}")
    return inst.sample(rows, rng(key, "scm", which, inst.instance_id)).X


def ref_eval_inputs(inst: Instance, key: bytes, namespace: str, d: int, rows: int = REF_EVAL_ROWS) -> np.ndarray:
    _check(namespace, d)
    return inst.sample(rows, rng(key, "scm", namespace, inst.instance_id, "draw", str(int(d)), "ref-eval")).X


def seed(key: bytes, namespace: str, instance_id: str, d: int, purpose: str) -> int:
    """A 31-bit integer seed for one purpose of one (namespace, instance, draw), e.g. "ref-tpe"."""
    _check(namespace, d)
    return int(rng(key, "scm", namespace, instance_id, "draw", str(int(d)), "seed", purpose).integers(2**31 - 1))
