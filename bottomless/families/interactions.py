# Library family bottomless.families.interactions: ported from analysis/generator_panel/round2/interactions_dense.py on 2026-10-02
# (researcher decision: mixed pool). Code unchanged except the helper import (families/_common.py).
"""Design "interactions_dense": dense oblique linear signal plus 2-4 strong pairwise interactions.

Goal (generator panel round 2): a Bayes logit that is NON-ADDITIVE and spread out, so that no single
model family reaches the reference and a combined model (splines plus interaction terms) is needed.

Structure (v0.4):
- 8-12 target parents, about half noisy linear copies of 1-2 upstream roots (so parents correlate). The
  target mechanism is a ``product`` mechanism: a dense linear part over all parents with comparable
  mixed-sign weights, 2-4 pairwise interaction terms q * x_i * x_k on disjoint parent pairs, and 1-2 mild
  squares q * x_i^2 (additive curvature). Variance shares of the parts are drawn per instance
  (interactions 0.34-0.48, squares 0.04-0.10, the rest linear). Splines cannot represent the
  interactions; trees fit the dense part poorly at N = 3,000.
- 3-5 children of z_y, each linear in z_y plus 1-2 co-parents (explaining away: the evidence is a dense
  oblique contrast x_c - b * co that the combined logistic fits efficiently and MLPs / trees do not).
- Monotone exp / sinh / affine warps on about a third of the NON-interaction columns (additive curvature a
  linear starter misses and splines fix). Interaction parents get identity or affine warps only, so each
  interaction stays a product of observed columns.
- 0-1 distractor descendants outside the blanket. 15-23 nodes.
- Calibration: the share of the exact Bayes logit that is linear in the raw features (R^2 of an OLS fit
  on 3,000 oracle-scored rows) must lie in R2_LIN_BAND = (0.76, 0.85). Out-of-band draws are rebuilt from
  the next attempt stream, exactly like unstable ones. Too low means so much headroom that a tuned MLP
  gets within 20% of the reference; too high means too little headroom (iterations 1-3).

History: v0.1 (it1, 4/8 multistep), v0.2 (it2, more interaction share: 1/8), v0.3 (it3, calibration, no
tanh / gated children, 2-3 children: 2/8; rule 1 and strict rule 2 passed 8/8, the tuned-MLP family failed
6/8). v0.4 raises the child count because MLP family closure fell with the number of explaining-away
children across all 16 evaluated linear-children candidates (Spearman -0.54); v0.4 itself went to the
final run untested. Dropped after iterations 1-2: saturating (tanh) children near the label threshold
(they give the label away almost monotonically in x_c and remove headroom) and gated children z_y * co
(heteroscedastic evidence that tuned MLPs and boosting fit nearly as well as the combined reference).

Exactness: only the existing Node/Mechanism/Noise/Warp classes are used; every non-target node is
observed; noise is additive with a known density; warps are monotone and observational; the label is the
median threshold of the continuous z_y, which children consume. Instance.validate() runs in
Instance.__post_init__; the repo generator's stability check and the children's sharpness floor are reused.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.families._common import _forward_target, _max_slope, _stability_check  # frozen copies
from bottomless.generator import UnstableInstance
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "interactions_dense"
DESIGN_VERSION = "0.4"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05

N_UP = (1, 2)
N_PARENTS = (8, 12)
N_COPARENTS = (1, 2)
N_CHILDREN = (3, 5)
N_DISTRACT = (0, 1)
N_PAIRS = (2, 4)
N_SQUARES = (1, 2)
# variance shares inside f_y (the rest is the dense linear part)
SHARE_INT = (0.34, 0.48)
SHARE_SQ = (0.04, 0.10)
TARGET_R2 = (0.80, 0.92)
LIN_CHILD_R2 = (0.5, 0.8)
WARP_PROB = 0.35
NOISE_WEIGHTS = {"gaussian": 0.6, "laplace": 0.2, "student_t": 0.2}
# calibration on the exact Bayes logit
R2_LIN_BAND = (0.76, 0.85)
N_CALIB = 3000
MAX_ATTEMPTS = 12


class _Builder:
    """Adds nodes in topological order and keeps a pilot sample for standardisation."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.nodes: list[Node] = []
        self.Z: list[np.ndarray] = []

    def noise(self, sd: float, family: str | None = None) -> Noise:
        r = self.rng
        if family is None:
            keys = sorted(NOISE_WEIGHTS)
            p = np.array([NOISE_WEIGHTS[k] for k in keys])
            family = keys[r.choice(len(keys), p=p / p.sum())]
        nu = float(r.uniform(5.0, 12.0)) if family == "student_t" else None
        return Noise(family, sd, nu)

    def root(self, family: str | None = None) -> int:
        nz = self.noise(1.0, family)
        self.nodes.append(Node([], None, nz))
        self.Z.append(nz.sample(self.rng, N_PILOT))
        return len(self.nodes) - 1

    def P(self, parents: list[int]) -> np.ndarray:
        return np.column_stack([self.Z[p] for p in parents])

    def add(self, parents: list[int], mech: Mechanism, r2: float, family: str | None = None,
            target_input: int | None = None) -> int:
        """Standardise ``mech`` to variance r2 on the pilot; back off r2 if a target child is too sharp."""
        P = self.P(parents)
        raw = mech.raw(P)
        sd_raw = float(np.std(raw))
        if not (sd_raw > 1e-3 and np.all(np.isfinite(raw))):
            raise UnstableInstance("degenerate mechanism output")
        mech.shift = float(np.mean(raw))
        for shrink in (1.0, 0.8, 0.6, 0.4):
            r2_j = r2 * shrink
            mech.scale = math.sqrt(r2_j) / sd_raw
            nz = self.noise(math.sqrt(1.0 - r2_j), family)
            if target_input is None:
                break
            slope = _max_slope(mech, P, target_input)
            if slope <= 0 or nz.sd / slope >= SHARPNESS_FLOOR:
                break
        else:
            raise UnstableInstance("sharpness floor unmet")
        self.nodes.append(Node(list(parents), mech, nz))
        self.Z.append(mech(P) + nz.sample(self.rng, N_PILOT))
        return len(self.nodes) - 1


def _signed(r: np.random.Generator, lo: float, hi: float, size=None):
    return r.choice([-1.0, 1.0], size=size) * r.uniform(lo, hi, size=size)


def _random_warp(r: np.random.Generator, curved: bool) -> Warp:
    """curved=False: identity or affine only (interaction parents)."""
    if r.uniform() >= WARP_PROB:
        return Warp()
    kind = ["affine", "exp", "sinh"][int(r.integers(3))] if curved else "affine"
    if kind == "affine":
        a = float(r.choice([-1.0, 1.0]) * math.exp(r.uniform(math.log(0.2), math.log(5.0))))
        return Warp("affine", a, float(3.0 * r.standard_normal()))
    if kind == "exp":
        return Warp("exp", float(r.uniform(0.3, 0.7)))
    return Warp("sinh", float(r.uniform(0.5, 1.5)))


def _target_mechanism(b: _Builder, pa: list[int], pairs_idx: list[tuple[int, int]], sq_idx: list[int],
                      share_int: float, share_sq: float) -> Mechanism:
    """Dense linear part + interaction pairs + squares, mixed at the requested variance shares."""
    r = b.rng
    p = len(pa)
    P = b.P(pa)
    w = _signed(r, 0.5, 1.0, p)
    lin = P @ w
    qi = _signed(r, 0.7, 1.3, len(pairs_idx))
    u_int = sum(q * P[:, i] * P[:, k] for q, (i, k) in zip(qi, pairs_idx))
    share_lin = 1.0 - share_int - share_sq
    lam_int = math.sqrt(share_int / share_lin * lin.var() / u_int.var())
    pairs = [[int(i), int(k), float(q * lam_int)] for q, (i, k) in zip(qi, pairs_idx)]
    qs = _signed(r, 0.7, 1.3, len(sq_idx))
    u_sq = sum(q * P[:, i] ** 2 for q, i in zip(qs, sq_idx))
    lam_sq = math.sqrt(share_sq / share_lin * lin.var() / u_sq.var())
    pairs += [[int(i), int(i), float(q * lam_sq)] for q, i in zip(qs, sq_idx)]
    pairs.sort()
    return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs})


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    b = _Builder(r)
    ri = lambda lo_hi: int(r.integers(lo_hi[0], lo_hi[1] + 1))  # noqa: E731

    # 1. upstream roots (they correlate some of the target's parents)
    up = [b.root() for _ in range(ri(N_UP))]

    # 2. target parents: roots or noisy linear functions of an upstream node
    pa = []
    for _ in range(ri(N_PARENTS)):
        if r.uniform() < 0.5:
            pa.append(b.root())
            continue
        u = int(r.choice(up))
        pa.append(b.add([u], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), float(r.uniform(0.2, 0.6))))

    # 3. co-parents of the children
    co = [b.root() for _ in range(ri(N_COPARENTS))]

    # 4. interaction pairs (disjoint) and squares among the parents
    n_pairs = min(ri(N_PAIRS), len(pa) // 2)
    perm = [int(x) for x in r.permutation(len(pa))]
    pairs_idx = [tuple(sorted((perm[2 * m], perm[2 * m + 1]))) for m in range(n_pairs)]
    in_pairs = {i for pr in pairs_idx for i in pr}
    sq_idx = sorted(int(i) for i in r.choice(len(pa), size=ri(N_SQUARES), replace=False))
    share_int = float(r.uniform(*SHARE_INT))
    share_sq = float(r.uniform(*SHARE_SQ))

    # 5. the target
    t_mech = _target_mechanism(b, pa, pairs_idx, sq_idx, share_int, share_sq)
    t_family = "gaussian" if r.uniform() < 0.75 else "laplace"
    t = b.add(pa, t_mech, float(r.uniform(*TARGET_R2)), family=t_family)

    # 6. children: linear evidence with 1-2 co-parents (explaining away)
    n_ch = ri(N_CHILDREN)
    for _ in range(n_ch):
        n_co = int(r.integers(1, 3))
        cps = sorted(int(x) for x in r.choice(co + pa, size=min(n_co, len(co + pa)), replace=False))
        parents = [t] + cps
        wv = np.concatenate([[float(_signed(r, 0.8, 1.2))], _signed(r, 0.7, 1.4, len(cps))])
        b.add(parents, Mechanism("linear", len(parents), {"w": wv, "b": 0.0}), float(r.uniform(*LIN_CHILD_R2)),
              target_input=0)

    # 7. distractors: descendants of non-target nodes (outside the blanket)
    d_now = len(b.nodes)
    for _ in range(ri(N_DISTRACT)):
        pool = [j for j in range(len(b.nodes)) if j != t]
        src = sorted(int(x) for x in r.choice(pool, size=int(r.integers(1, 3)), replace=False))
        wv = r.standard_normal(len(src)) / math.sqrt(len(src))
        b.add(src, Mechanism("linear", len(src), {"w": wv, "b": 0.0}), float(r.uniform(0.3, 0.8)))

    nodes = b.nodes
    d = len(nodes)
    int_nodes = {pa[i] for i in in_pairs}
    for j in range(d):
        if j != t:
            nodes[j].warp = _random_warp(r, curved=j not in int_nodes)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt_big = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt_big, 0.5))]
    children = [c for c in range(d) if t in nodes[c].parents]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": len(pa), "target_children": len(children),
                      "coparents": len(co), "distractors": d - d_now, "n_pairs": len(pairs_idx),
                      "n_squares": len(sq_idx), "share_int": round(share_int, 4), "share_sq": round(share_sq, 4),
                      "target_noise": t_family,
                      "warped": sum(nodes[j].warp.kind not in ("identity", "affine") for j in range(d))}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def bayes_logit_r2_lin(inst: Instance, rng: np.random.Generator, n: int = N_CALIB) -> float:
    """R^2 of an OLS fit of the exact Bayes logit (clipped at 1e-6) on the raw features."""
    s = inst.sample(n, rng)
    P, _ = Oracle(inst).class_probs(s.X, strict=True)  # raises OracleError rather than fit rows above the error budget
    p = np.clip(P[:, 1], 1e-6, 1 - 1e-6)
    lg = np.log(p / (1 - p))
    A = np.column_stack([np.ones(n), s.X])
    coef, *_ = np.linalg.lstsq(A, lg, rcond=None)
    res = lg - A @ coef
    return float(1.0 - res.var() / lg.var())


def make_instance(key: bytes, instance_id: str, max_attempts: int = MAX_ATTEMPTS) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"). Unstable or out-of-band builds
    retry on (..., "structure", "attempt<k>") as bottomless.generator.generate does for unstable ones. If no
    attempt lands in R2_LIN_BAND, the stable attempt closest to the band is returned (meta: in_band False)."""
    last = None
    best = None  # (distance to band, attempt, instance)
    lo, hi = R2_LIN_BAND
    for attempt in range(max_attempts):
        parts = ("instance", instance_id, "structure") + ((f"attempt{attempt}",) if attempt else ())
        try:
            inst = _build(derive_rng(key, *parts), instance_id)
            _stability_check(inst, derive_rng(key, *parts, "check"))
        except UnstableInstance as e:
            last = e
            continue
        r2 = bayes_logit_r2_lin(inst, derive_rng(key, *parts, "calib"))
        inst.meta["seed_label"] = "/".join(parts)
        inst.meta["attempt"] = attempt
        inst.meta["stats"]["calib_r2_lin"] = round(r2, 4)
        dist = max(lo - r2, r2 - hi, 0.0)
        inst.meta["in_band"] = dist == 0.0
        if dist == 0.0:
            return inst
        if best is None or dist < best[0]:
            best = (dist, attempt, inst)
    if best is None:
        raise UnstableInstance(f"{instance_id}: no stable instance in {max_attempts} attempts ({last})")
    return best[2]
