"""Named random streams of the loop harness (design §2.1).

``draw_rng(key, ns, iid, d, *purpose)`` is the stream ("scm", ns, iid, "draw", d, "harness", *purpose) of
``bottomless.seeds.rng``. It is fixed per (namespace, instance, draw) and shared by every n, arm and proposer that
names the same purpose (common random numbers). It lives here rather than in ``bottomless/draws.py`` so that
ref-hpo's code hash stays unchanged.

Purposes: "stream-perm" (§5.2), "shadow-u" (§5.6), "cv-folds" (§4.3), "fit-seed" (§12 A1), "c5-edits" (§6.3),
"purity" (§9.3).

Bottomless-real's loops (PREREG §5.11) name their own data namespace, ``real`` (``REAL_NAMESPACES``, which equals
``config.REAL_NAMESPACES``: a test checks it; no real pilot namespace, the researcher's decision of 2026-11-08). Its
streams are the same formula with that namespace, so none is shared with an SCM draw (main, pilot) or with
``real.draws``' own permutation, and no SCM stream changes.
"""

from __future__ import annotations

import numpy as np

from bottomless.draws import NAMESPACES
from bottomless.seeds import rng

# §12 A1, not decided: "per_draw" (recommended) is one seed per (namespace, instance, draw) for every proposal, n
# and arm; "per_t" is a fresh seed per valid-proposal index t, shared across arms; "per_loop_t" is a seed per loop
# and t.
FIT_SEED_POLICIES = ("per_draw", "per_t", "per_loop_t")
REAL_NAMESPACES = ("real",)  # Bottomless-real's loop namespace (real.draws.NAMESPACES["main"])
HARNESS_NAMESPACES = NAMESPACES + REAL_NAMESPACES


def draw_rng(key: bytes, namespace: str, instance_id: str, d: int, *purpose) -> np.random.Generator:
    if namespace not in HARNESS_NAMESPACES:
        raise ValueError(f"namespace must be one of {HARNESS_NAMESPACES}, not {namespace!r}")
    if isinstance(d, bool) or not 0 <= int(d) < 10_000 or int(d) != d:
        raise ValueError(f"draw index out of range: {d!r}")
    if not purpose:
        raise ValueError("draw_rng needs a purpose")
    return rng(key, "scm", namespace, instance_id, "draw", str(int(d)), "harness", *(str(p) for p in purpose))


def fit_seed(key: bytes, namespace: str, instance_id: str, d: int, policy: str, t: int | None = None,
             loop_id: str | None = None) -> int:
    """The seed ``fit(X, y, seed)`` receives under ``fit_seed_policy``. ``t`` is the index the proposal gets if it
    is valid (a failed attempt's retry reuses it)."""
    if policy == "per_draw":
        parts: tuple = ()
    elif policy == "per_t":
        if t is None:
            raise ValueError("fit_seed_policy 'per_t' needs t")
        parts = (f"t{int(t)}",)
    elif policy == "per_loop_t":
        if t is None or not loop_id:
            raise ValueError("fit_seed_policy 'per_loop_t' needs t and loop_id")
        parts = (loop_id, f"t{int(t)}")
    else:
        raise ValueError(f"fit_seed_policy must be one of {FIT_SEED_POLICIES}, not {policy!r}")
    return int(draw_rng(key, namespace, instance_id, d, "fit-seed", *parts).integers(2**31 - 1))
