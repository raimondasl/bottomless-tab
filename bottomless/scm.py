"""A tabular SCM instance: nodes in topological order, one target, and the public instance card.

Every node j has latent value z_j = f_j(z_pa(j)) + eps_j. Every node except the target is observed as a
feature column x = g_j(z_j) (g_j a monotone warp). Columns appear in an anonymised order
(``feature_nodes``). For classification the label is k when t_{k-1} < z_y <= t_k; children of the
target consume the continuous z_y.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from . import GENERATOR_VERSION
from .components import Mechanism, Noise, Warp

CARD_SCHEMA_VERSION = 2  # v2 (2026-10-02): adds the hashed fields family and design_version
SUPPORTED_CARD_SCHEMAS = (1, 2)
TASKS = ("classification", "regression")


@dataclass
class Node:
    parents: list[int]
    mechanism: Mechanism | None  # None for root nodes (f = 0)
    noise: Noise
    warp: Warp = field(default_factory=Warp)

    def mean(self, Z: np.ndarray) -> np.ndarray:
        if self.mechanism is None:
            return np.zeros(Z.shape[0])
        return self.mechanism(Z[:, self.parents])

    def to_dict(self) -> dict:
        return {"parents": list(self.parents),
                "mechanism": None if self.mechanism is None else self.mechanism.to_dict(),
                "noise": self.noise.to_dict(), "warp": self.warp.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        mech = None if d["mechanism"] is None else Mechanism.from_dict(d["mechanism"])
        return cls([int(p) for p in d["parents"]], mech, Noise.from_dict(d["noise"]), Warp.from_dict(d["warp"]))


@dataclass
class Sample:
    X: np.ndarray  # [n, d-1] observed features, columns in card order
    y: np.ndarray  # int labels (classification) or z_y (regression)
    Z: np.ndarray  # [n, d] all latent values (internal; never leaves the scorer)


@dataclass
class Instance:
    instance_id: str
    task: str
    n_classes: int  # 0 for regression
    nodes: list[Node]
    target: int
    thresholds: list[float]
    feature_nodes: list[int]
    meta: dict = field(default_factory=dict)
    # provenance is kept exactly as stored, so a card's hash does not change when it is reloaded elsewhere
    generator_version: str = GENERATOR_VERSION
    numpy_version: str = np.__version__
    # generator family and its design version (pool instances); part of the hashed card
    family: str | None = None
    design_version: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    # structure -----------------------------------------------------------------------------------
    @property
    def d(self) -> int:
        return len(self.nodes)

    def children(self, j: int) -> list[int]:
        return [c for c, node in enumerate(self.nodes) if j in node.parents]

    def validate(self) -> None:
        """Exactness invariants that can be checked from the card alone (review A1, B5)."""
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}")
        for j, node in enumerate(self.nodes):
            if any(p >= j or p < 0 for p in node.parents) or len(set(node.parents)) != len(node.parents):
                raise ValueError(f"node {j}: parents must be distinct earlier nodes (topological order)")
            if (node.mechanism is None) != (len(node.parents) == 0):
                raise ValueError(f"node {j}: root nodes have no mechanism and non-roots need one")
            if node.mechanism is not None and node.mechanism.n_inputs != len(node.parents):
                raise ValueError(f"node {j}: mechanism input count does not match parents")
        t = self.target
        if not self.nodes[t].parents:
            raise ValueError("target must have at least one parent")
        if not self.children(t):
            raise ValueError("target must have at least one child")
        if self.nodes[t].warp.kind != "identity":
            raise ValueError("the target is never warped")
        if self.nodes[t].noise.family not in ("gaussian", "laplace"):
            raise ValueError("target noise must be gaussian or laplace (light tails keep the posterior window finite)")
        expected = sorted(j for j in range(self.d) if j != t)
        if sorted(self.feature_nodes) != expected:
            raise ValueError("feature_nodes must be a permutation of every non-target node")
        if self.task == "classification":
            if self.n_classes < 2 or len(self.thresholds) != self.n_classes - 1:
                raise ValueError("classification needs n_classes >= 2 and n_classes - 1 thresholds")
            if not all(np.isfinite(self.thresholds)):
                raise ValueError("thresholds must be finite")
            if any(b <= a for a, b in zip(self.thresholds, self.thresholds[1:])):
                raise ValueError("thresholds must be strictly increasing")
        else:
            if self.n_classes != 0 or self.thresholds:
                raise ValueError("regression has n_classes = 0 and no thresholds")
            for j, node in enumerate(self.nodes):
                if node.noise.family == "student_t" and node.noise.nu <= 8:
                    raise ValueError("regression needs finite 8th moments: student_t nu must exceed 8")

    # sampling ------------------------------------------------------------------------------------
    def sample(self, n: int, rng: np.random.Generator) -> Sample:
        Z = np.empty((n, self.d))
        for j, node in enumerate(self.nodes):
            Z[:, j] = node.mean(Z) + node.noise.sample(rng, n)
        X = self.observe(Z)
        return Sample(X=X, y=self.label(Z[:, self.target]), Z=Z)

    def observe(self, Z: np.ndarray) -> np.ndarray:
        return np.column_stack([self.nodes[j].warp.forward(Z[:, j]) for j in self.feature_nodes])

    def latents_from_features(self, X: np.ndarray) -> np.ndarray:
        """Invert the warps. Returns [n, d] latent values with NaN in the target column."""
        Z = np.full((X.shape[0], self.d), np.nan)
        for col, j in enumerate(self.feature_nodes):
            Z[:, j] = self.nodes[j].warp.inverse(X[:, col])
        return Z

    def label(self, z_target: np.ndarray) -> np.ndarray:
        if self.task == "regression":
            return z_target.copy()
        return np.searchsorted(np.asarray(self.thresholds), z_target, side="left")

    # card ----------------------------------------------------------------------------------------
    def to_card(self) -> dict:
        return {"schema_version": CARD_SCHEMA_VERSION, "generator_version": self.generator_version,
                "numpy_version": self.numpy_version, "instance_id": self.instance_id, "task": self.task,
                "n_classes": self.n_classes, "target": self.target, "thresholds": list(self.thresholds),
                "feature_nodes": list(self.feature_nodes), "nodes": [n.to_dict() for n in self.nodes],
                "family": self.family, "design_version": self.design_version, "meta": self.meta}

    @classmethod
    def from_card(cls, card: dict) -> "Instance":
        if card["schema_version"] not in SUPPORTED_CARD_SCHEMAS:
            raise ValueError(f"unsupported card schema {card['schema_version']}")
        return cls(card["instance_id"], card["task"], int(card["n_classes"]),
                   [Node.from_dict(n) for n in card["nodes"]], int(card["target"]),
                   [float(t) for t in card["thresholds"]], [int(j) for j in card["feature_nodes"]],
                   card.get("meta", {}), card["generator_version"], card["numpy_version"],
                   card.get("family"), card.get("design_version"))

    def card_json(self) -> str:
        return json.dumps(self.to_card(), sort_keys=True, indent=1)

    def card_hash(self) -> str:
        """SHA-256 of everything that defines the data-generating process (the card minus ``meta``)."""
        card = self.to_card()
        card.pop("meta")
        canonical = json.dumps(card, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()
