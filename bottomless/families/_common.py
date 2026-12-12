"""Frozen copies of the generator helpers the pool families use (2026-10-02).

Copied verbatim from bottomless/generator.py (commit f7bd0ac, the state the design panel ran on). The pool
families must not depend on code that can still change: editing any function here REDEFINES EVERY POOL
INSTANCE (the same id would map to a different data-generating process). Golden values in
tests/test_families.py fail if that happens.
"""

from __future__ import annotations

import numpy as np

from bottomless.components import Mechanism
from bottomless.generator import UnstableInstance
from bottomless.scm import Instance, Node


def _max_slope(mech: Mechanism, P: np.ndarray, j: int, delta: float = 1e-4) -> float:
    z = P[:, j : j + 1]
    up = mech.varying(P, j, z + delta)
    down = mech.varying(P, j, z - delta)
    return float(np.max(np.abs(up - down)) / (2 * delta))


def _stability_check(inst: Instance, rng: np.random.Generator, n: int = 200_000) -> None:
    s = inst.sample(n, rng)
    if not np.all(np.isfinite(s.X)) or not np.all(np.isfinite(s.Z)):
        raise UnstableInstance("non-finite values in a fresh sample")
    sd = s.Z.std(axis=0)
    if np.any(sd < 0.5) or np.any(sd > 2.0):
        raise UnstableInstance(f"node scales outside [0.5, 2]: {np.round(sd, 2).tolist()}")
    if np.max(np.abs(s.Z)) > 50:
        raise UnstableInstance("extreme latent values")


def _forward_target(nodes: list[Node], t: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample z_t by simulating only the ancestors of the target."""
    needed = {t}
    for j in range(t, -1, -1):
        if j in needed:
            needed.update(nodes[j].parents)
    Z = np.zeros((n, t + 1))
    for j in range(t + 1):
        if j in needed:
            Z[:, j] = nodes[j].mean(Z) + nodes[j].noise.sample(rng, n)
    return Z[:, t]
