"""Random tabular SCM generator (PLAN §5.1).

Every node is standardised at generation so its latent value has variance about 1. A non-root node
gets signal fraction r2: f_j is scaled to variance r2 and the noise has sd sqrt(1 - r2). The scaling
constants are stored in the card, so the card alone defines the SCM exactly; the random draws used to
build it never need to be reproduced.

Generator invariants beyond the card checks in ``Instance.validate``:
- a posterior-sharpness floor (review A5): for each child c of the target,
  sd(eps_c) / max|df_c/dz_y| >= ``sharpness_floor`` over the pilot sample, so the posterior of z_y
  is never narrower than the oracle's coarse scan can resolve;
- every mechanism output has non-negligible variance before scaling.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from . import GENERATOR_VERSION
from .components import Mechanism, Noise, Warp
from .scm import Instance, Node
from .seeds import rng as derive_rng


@dataclass
class GeneratorConfig:
    task: str = "classification"
    n_classes: int = 2
    n_nodes: tuple[int, int] = (10, 20)
    max_parents: int = 3
    target_parents: tuple[int, int] = (1, 3)
    target_children: tuple[int, int] = (2, 5)
    mechanism_weights: dict = field(default_factory=lambda: {
        "linear": 0.2, "tanh": 0.25, "mlp": 0.25, "product": 0.15, "threshold": 0.15})
    r2: tuple[float, float] = (0.4, 0.9)  # signal fraction of non-root nodes
    target_r2: tuple[float, float] | None = None  # override for the target
    child_r2: tuple[float, float] | None = None  # override for the target's children
    noise_weights: dict = field(default_factory=lambda: {"gaussian": 1.0})  # non-target nodes
    target_noise: str = "gaussian"
    student_t_nu: tuple[float, float] = (5.0, 12.0)
    warp_prob: float = 0.3
    mlp_hidden: tuple[int, int] = (3, 8)
    gain: tuple[float, float] = (1.0, 2.5)  # pre-activation scale of nonlinear mechanisms
    sharpness_floor: float = 0.05
    n_pilot: int = 50_000
    n_threshold_sample: int = 1_000_000

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


def _choice(rng: np.random.Generator, weights: dict) -> str:
    keys = sorted(weights)
    p = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


def _uniform(rng: np.random.Generator, lo_hi: tuple[float, float]) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _random_mechanism(rng: np.random.Generator, kind: str, p: int, cfg: GeneratorConfig) -> Mechanism:
    g = _uniform(rng, cfg.gain)
    if kind == "linear":
        params = {"w": rng.standard_normal(p) / math.sqrt(p), "b": 0.0}
    elif kind == "tanh":
        params = {"w": g * rng.standard_normal(p) / math.sqrt(p), "b": float(0.5 * rng.standard_normal())}
    elif kind == "threshold":
        direction = rng.standard_normal(p)
        direction /= np.linalg.norm(direction)
        steep = float(rng.uniform(1.5, 5.0))
        offset = float(0.5 * rng.standard_normal())
        params = {"w": steep * direction, "b": -steep * offset}
    elif kind == "mlp":
        h = int(rng.integers(cfg.mlp_hidden[0], cfg.mlp_hidden[1] + 1))
        params = {"W": g * rng.standard_normal((p, h)) / math.sqrt(p),
                  "c": 0.5 * rng.standard_normal(h), "v": rng.standard_normal(h)}
    else:  # product
        pairs = []
        if p == 1:
            pairs.append((0, 0, float(rng.standard_normal())))
        else:
            n_pairs = int(rng.integers(1, min(2, p * (p - 1) // 2) + 1))
            all_pairs = [(i, k) for i in range(p) for k in range(i + 1, p)]
            for idx in rng.choice(len(all_pairs), size=n_pairs, replace=False):
                i, k = all_pairs[idx]
                pairs.append((i, k, float(rng.standard_normal())))
        params = {"w": rng.standard_normal(p) / math.sqrt(p), "b": 0.0, "pairs": pairs}
    return Mechanism(kind, p, params)


def _max_slope(mech: Mechanism, P: np.ndarray, j: int, delta: float = 1e-4) -> float:
    z = P[:, j : j + 1]
    up = mech.varying(P, j, z + delta)
    down = mech.varying(P, j, z - delta)
    return float(np.max(np.abs(up - down)) / (2 * delta))


def _random_noise(rng: np.random.Generator, sd: float, cfg: GeneratorConfig, family: str | None = None) -> Noise:
    family = family or _choice(rng, cfg.noise_weights)
    nu = _uniform(rng, cfg.student_t_nu) if family == "student_t" else None
    return Noise(family, sd, nu)


def _random_warp(rng: np.random.Generator, cfg: GeneratorConfig) -> Warp:
    if rng.uniform() >= cfg.warp_prob:
        return Warp()
    kind = ["affine", "exp", "sinh"][int(rng.integers(3))]
    if kind == "affine":
        a = float(rng.choice([-1.0, 1.0]) * math.exp(rng.uniform(math.log(0.2), math.log(5.0))))
        return Warp("affine", a, float(3.0 * rng.standard_normal()))
    if kind == "exp":
        return Warp("exp", float(rng.uniform(0.3, 0.7)))
    return Warp("sinh", float(rng.uniform(0.5, 1.5)))


def _random_dag(rng: np.random.Generator, cfg: GeneratorConfig) -> tuple[list[list[int]], int]:
    d = int(rng.integers(cfg.n_nodes[0], cfg.n_nodes[1] + 1))
    parents: list[list[int]] = [[]]
    for j in range(1, d):
        k = min(j, int(rng.integers(0, cfg.max_parents + 1)))
        parents.append(sorted(int(p) for p in rng.choice(j, size=k, replace=False)))
    t = int(rng.integers(max(1, d // 4), max(2, (3 * d) // 4)))
    t = min(t, d - 2)  # leave room for children
    n_par = int(rng.integers(cfg.target_parents[0], cfg.target_parents[1] + 1))
    if len(parents[t]) < n_par:
        extra = [p for p in range(t) if p not in parents[t]]
        add = rng.choice(extra, size=min(len(extra), n_par - len(parents[t])), replace=False)
        parents[t] = sorted(parents[t] + [int(p) for p in add])
    later = list(range(t + 1, d))
    n_ch = min(len(later), int(rng.integers(cfg.target_children[0], cfg.target_children[1] + 1)))
    have = [c for c in later if t in parents[c]]
    candidates = [c for c in later if t not in parents[c]]
    need = max(0, n_ch - len(have))
    for c in rng.choice(candidates, size=min(need, len(candidates)), replace=False):
        parents[int(c)] = sorted(parents[int(c)] + [t])
    return parents, t


def check_config(cfg: GeneratorConfig) -> None:
    if cfg.task not in ("classification", "regression"):
        raise ValueError(f"unknown task {cfg.task!r}")
    if cfg.task == "classification" and cfg.n_classes < 2:
        raise ValueError("classification needs n_classes >= 2")
    if cfg.target_noise not in ("gaussian", "laplace"):
        raise ValueError("target noise must be gaussian or laplace")
    if cfg.task == "regression" and cfg.noise_weights.get("student_t", 0) > 0:
        raise ValueError("regression excludes Student-t noise (Var(loss) needs high moments through products)")
    if cfg.target_parents[0] < 1 or cfg.target_children[0] < 1:
        raise ValueError("the target needs at least one parent and one child")
    if cfg.n_nodes[0] < 4:
        raise ValueError("need at least 4 nodes")
    for name in ("n_nodes", "target_parents", "target_children", "r2", "student_t_nu", "mlp_hidden", "gain"):
        lo, hi = getattr(cfg, name)
        if lo > hi:
            raise ValueError(f"{name}: lower bound above upper bound")
    if not (0 < cfg.r2[0] and cfg.r2[1] < 1):
        raise ValueError("r2 must lie in (0, 1)")


class UnstableInstance(ValueError):
    pass


def generate(key: bytes, instance_id: str, cfg: GeneratorConfig | None = None, max_attempts: int = 10) -> Instance:
    """Generate one instance from the structure stream ``("instance", instance_id, "structure")``.

    If the built instance fails the stability check (node scales far from 1, non-finite or extreme
    warped values on a fresh sample), it is rebuilt from ``(..., "structure", "attempt<k>")``. Attempt 0
    uses the plain structure stream, so stable instances never depend on the retry logic.
    """
    cfg = cfg or GeneratorConfig()
    check_config(cfg)
    last_error = None
    for attempt in range(max_attempts):
        parts = ("instance", instance_id, "structure") + ((f"attempt{attempt}",) if attempt else ())
        try:
            inst = _build(derive_rng(key, *parts), instance_id, cfg)
            _stability_check(inst, derive_rng(key, *parts, "check"))
        except UnstableInstance as e:
            last_error = e
            continue
        inst.meta["seed_label"] = "/".join(parts)
        inst.meta["attempt"] = attempt
        return inst
    raise UnstableInstance(f"{instance_id}: no stable instance in {max_attempts} attempts ({last_error})")


def _stability_check(inst: Instance, rng: np.random.Generator, n: int = 200_000) -> None:
    s = inst.sample(n, rng)
    if not np.all(np.isfinite(s.X)) or not np.all(np.isfinite(s.Z)):
        raise UnstableInstance("non-finite values in a fresh sample")
    sd = s.Z.std(axis=0)
    if np.any(sd < 0.5) or np.any(sd > 2.0):
        raise UnstableInstance(f"node scales outside [0.5, 2]: {np.round(sd, 2).tolist()}")
    if np.max(np.abs(s.Z)) > 50:
        raise UnstableInstance("extreme latent values")


def _build(rng: np.random.Generator, instance_id: str, cfg: GeneratorConfig, max_tries: int = 20) -> Instance:
    parents, t = _random_dag(rng, cfg)
    d = len(parents)
    target_children = {c for c in range(d) if t in parents[c]}

    Z = np.empty((cfg.n_pilot, d))
    nodes: list[Node] = []
    retries = 0
    for j in range(d):
        noise_family = cfg.target_noise if j == t else None
        if not parents[j]:
            noise = _random_noise(rng, 1.0, cfg, noise_family)
            nodes.append(Node([], None, noise))
            Z[:, j] = noise.sample(rng, cfg.n_pilot)
            continue
        r2_range = cfg.r2
        if j == t and cfg.target_r2 is not None:
            r2_range = cfg.target_r2
        if j in target_children and cfg.child_r2 is not None:
            r2_range = cfg.child_r2
        r2 = _uniform(rng, r2_range)
        P = Z[:, parents[j]]
        mech = None
        for shrink in (1.0, 0.7, 0.5, 0.3):  # back off the signal fraction if the sharpness floor cannot be met
            r2_j = r2 * shrink
            noise = _random_noise(rng, math.sqrt(1.0 - r2_j), cfg, noise_family)
            for attempt in range(max_tries):
                kind = _choice(rng, cfg.mechanism_weights) if attempt < max_tries - 1 else "linear"
                cand = _random_mechanism(rng, kind, len(parents[j]), cfg)
                raw = cand.raw(P)
                sd_raw = float(np.std(raw))
                if not (sd_raw > 1e-3 and np.all(np.isfinite(raw))):
                    retries += 1
                    continue
                cand.shift = float(np.mean(raw))
                cand.scale = math.sqrt(r2_j) / sd_raw
                if j in target_children:
                    slope = _max_slope(cand, P, parents[j].index(t))
                    if slope > 0 and noise.sd / slope < cfg.sharpness_floor:
                        retries += 1
                        continue
                mech = cand
                break
            if mech is not None:
                break
        if mech is None:
            raise UnstableInstance(f"node {j}: sharpness floor unmet even at reduced signal")
        nodes.append(Node(list(parents[j]), mech, noise))
        Z[:, j] = mech(P) + noise.sample(rng, cfg.n_pilot)

    for j in range(d):
        if j != t:
            nodes[j].warp = _random_warp(rng, cfg)
    feature_nodes = [int(j) for j in rng.permutation([j for j in range(d) if j != t])]

    thresholds: list[float] = []
    n_classes = 0
    if cfg.task == "classification":
        n_classes = cfg.n_classes
        zt = _forward_target(nodes, t, cfg.n_threshold_sample, rng)
        thresholds = [float(q) for q in np.quantile(zt, np.arange(1, n_classes) / n_classes)]

    meta = {"generator_version": GENERATOR_VERSION, "generator_config": cfg.to_dict(),
            "stats": {"n_nodes": d, "target_parents": len(nodes[t].parents),
                      "target_children": len(target_children),
                      "target_mechanism": nodes[t].mechanism.kind,
                      "child_mechanisms": sorted(nodes[c].mechanism.kind for c in target_children),
                      "mechanism_retries": retries}}
    return Instance(instance_id, cfg.task, n_classes, nodes, t, thresholds, feature_nodes, meta)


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
