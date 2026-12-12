# Library family bottomless.families.skew_interact: ported from analysis/generator_panel/round3/free_design3.py on 2026-10-02
# (researcher decision: mixed pool). Code unchanged except the helper import (families/_common.py).
"""free_design3: "unwarp, then interact" SCM (scratch design for generator option B, round 3; not part of
the repo).

Goal: the best achievable model needs two different edits (a feature transform AND an interaction model),
and no single model family gets most of the way.

Evidence behind it (rounds 1-2 and this design's probes, all exploratory):
- additive structure is closed by one spline edit; products of observed columns by one degree-2
  polynomial edit; regimes by boosting; MLPs fit linear + quadratic logits well (rounds 1-2);
- if the interacting parents are seen only through strong exp warps, a polynomial on the raw columns
  cannot express u_i * u_j = log(x_i) log(x_j) / (a_i a_j), additive models (splines, power-logistic)
  cannot express any product, and an MLP on standardised log-normal columns struggles; only
  "power-transform, then degree-2 features" reaches the structure (probe: combo 1.0, poly2 0.2-0.4,
  power-logistic 0.05-0.2, spline <= 0.25, MLP 0.15-0.55);
- boosting is invariant to monotone warps, so it is the family to beat. Its weakness is dense, smooth,
  oblique linear signal. Linear signal on UNWARPED columns raises boosting's excess loss without adding
  headroom (the logistic starter already fits it), which pushed boosting from 0.72-0.87 down to
  0.59-0.67 in the probes.

The Bayes logit (probit link through the posterior of z_y) is built from
  S: 4-6 Gaussian root parents, exp-warped (a in WARP_A), with a dense zero-diagonal quadratic form
     plus linear terms (the "unwarp, then interact" part);
  L: 5-8 Gaussian root parents, unwarped (identity or affine), linear terms 1.5-2.2x the S weights;
  W: 0-1 Gaussian root parents, exp-warped, linear only (a pure transform gain);
  children: 1-2 linear children in z_y with 1-2 co-parents (L parents, or fresh roots that are
     exp-warped with probability FRESH_CO_WARP_P); explaining away gives oblique contrasts that trees fit
     badly; a child is exp-warped with probability CHILD_WARP_P;
plus 2-3 distractor roots (exp-warped with probability 0.5) and 0-1 non-blanket descendant.

Exactness: every non-target node is observed, noise is additive with a known density, warps are
monotone and observational (exp/affine/identity), the label thresholds the continuous z_y at its median
and children consume z_y. Mechanisms are the repo's Mechanism kinds (product for the target, linear
elsewhere); scaling constants are stored in the card.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.families._common import _forward_target, _max_slope, _stability_check  # frozen copies
from bottomless.generator import UnstableInstance
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "free_design3"
DESIGN_VERSION = "3"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05

# knobs (module-level so experiments can override them)
S_SIZE = (4, 6)  # exp-warped interacting parents
L_SIZE = (5, 8)  # unwarped linear parents
W_SIZE = (0, 1)  # exp-warped linear-only parents
W_S = (0.5, 1.0)  # |linear weight| of S and W parents
W_L_MULT = (1.5, 2.2)  # L weights relative to S weights
PAIR_DENSITY = (0.6, 1.0)
QUAD_SHARE = (0.5, 0.7)  # share of Var(f_y) carried by the quadratic form (relative to the linear part)
WARP_A = (1.0, 1.4)  # exp warp strength on S / W parents
TARGET_R2 = (0.84, 0.92)
TARGET_LAPLACE_P = 0.15
N_CHILDREN = (1, 2)
CHILD_R2 = (0.5, 0.75)
CHILD_WARP_P = 0.6
FRESH_CO_WARP_P = 0.5  # fresh co-parent roots of children: exp-warped with this probability
N_DISTRACT = (2, 3)
N_DESC = (0, 1)


def _u(r: np.random.Generator, lo: float, hi: float) -> float:
    return float(r.uniform(lo, hi))


def _i(r: np.random.Generator, lo: int, hi: int) -> int:
    return int(r.integers(lo, hi + 1))


def _sign(r: np.random.Generator) -> float:
    return float(r.choice([-1.0, 1.0]))


def _standardise(mech: Mechanism, P: np.ndarray, r2: float) -> Mechanism:
    raw = mech.raw(P)
    sd = float(np.std(raw))
    if not (sd > 1e-3 and np.all(np.isfinite(raw))):
        raise UnstableInstance("degenerate mechanism output")
    mech.shift = float(np.mean(raw))
    mech.scale = math.sqrt(r2) / sd
    return mech


class _Builder:
    def __init__(self, r: np.random.Generator):
        self.r = r
        self.nodes: list[Node] = []
        self.Z = np.empty((N_PILOT, 0))

    def add(self, parents: list[int], mech: Mechanism | None, noise: Noise) -> int:
        j = len(self.nodes)
        self.nodes.append(Node(list(parents), mech, noise))
        col = noise.sample(self.r, N_PILOT)
        if mech is not None:
            col = col + mech(self.Z[:, parents])
        self.Z = np.column_stack([self.Z, col])
        return j

    def root(self) -> int:
        return self.add([], None, Noise("gaussian", 1.0))


def _exp_warp(r: np.random.Generator) -> Warp:
    return Warp("exp", _u(r, *WARP_A))


def _plain_warp(r: np.random.Generator) -> Warp:
    if r.uniform() < 0.5:
        return Warp()
    return Warp("affine", _sign(r) * math.exp(_u(r, math.log(0.3), math.log(3.0))), float(2.0 * r.standard_normal()))


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    B = _Builder(r)
    n_s, n_l, n_w = _i(r, *S_SIZE), _i(r, *L_SIZE), _i(r, *W_SIZE)
    roles = ["S"] * n_s + ["L"] * n_l + ["W"] * n_w
    roles = [roles[k] for k in r.permutation(len(roles))]
    par = [B.root() for _ in roles]
    role_of = dict(zip(par, roles))
    S = [j for j in par if role_of[j] == "S"]
    L = [j for j in par if role_of[j] == "L"]
    Wn = [j for j in par if role_of[j] == "W"]
    p = len(par)
    P = B.Z[:, par]

    # target prior: dense linear over all parents + a zero-diagonal quadratic form over S
    w = np.array([_sign(r) * _u(r, *W_S) for _ in par])
    l_mult = _u(r, *W_L_MULT)
    for k, j in enumerate(par):
        if role_of[j] == "L":
            w[k] *= l_mult
    dens = _u(r, *PAIR_DENSITY)
    si = [par.index(j) for j in S]
    pairs0 = [(a, b, float(r.standard_normal())) for x, a in enumerate(si) for b in si[x + 1:] if r.uniform() < dens]
    if len(pairs0) < 2:
        pairs0 = [(si[0], si[1], 1.0), (si[1], si[2], -1.0)]
    lin_raw = P @ w
    cross_raw = sum(q * P[:, a] * P[:, b] for a, b, q in pairs0)
    rho_q = _u(r, *QUAD_SHARE)
    kq = math.sqrt(rho_q / (1.0 - rho_q) * float(np.var(lin_raw)) / float(np.var(cross_raw)))
    pairs = [(a, b, q * kq) for a, b, q in pairs0]
    r2_t = _u(r, *TARGET_R2)
    mech_t = _standardise(Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs}), P, r2_t)
    target_noise = "laplace" if r.uniform() < TARGET_LAPLACE_P else "gaussian"
    t = B.add(par, mech_t, Noise(target_noise, math.sqrt(1.0 - r2_t)))

    # children: linear in z_y plus 1-2 co-parents (unwarped L parents, or fresh roots that may be warped)
    n_c = _i(r, *N_CHILDREN)
    kids = []
    fresh = []
    child_warped = []
    for _ in range(n_c):
        n_co = _i(r, 1, 2)
        picks = r.choice(len(L) + 1, size=n_co, replace=False)  # index len(L) = a fresh root
        co = []
        for k in picks:
            if k == len(L):
                fresh.append(B.root())
                co.append(fresh[-1])
            else:
                co.append(L[int(k)])
        co = sorted(co)
        parents = [t] + co  # fresh roots come after t, so the inputs are re-sorted below
        wl = np.array([_sign(r) * _u(r, 0.8, 1.3)] + [_sign(r) * _u(r, 0.5, 1.1) for _ in co])
        r2_c = _u(r, *CHILD_R2)
        made = None
        for shrink in (1.0, 0.8, 0.6):
            Pc = B.Z[:, parents]
            mech = _standardise(Mechanism("linear", len(parents), {"w": wl.copy(), "b": 0.0}), Pc, r2_c * shrink)
            sd = math.sqrt(1.0 - r2_c * shrink)
            slope = _max_slope(mech, Pc, 0)
            if slope > 0 and sd / slope < SHARPNESS_FLOOR:
                continue
            made = (mech, sd)
            break
        if made is None:
            raise UnstableInstance("child sharpness floor unmet")
        mech, sd = made
        order = sorted(range(len(parents)), key=lambda k: parents[k])
        mech = Mechanism("linear", len(parents), {"w": np.asarray(mech.params["w"])[order], "b": 0.0},
                         mech.shift, mech.scale)
        c = B.add([parents[k] for k in order], mech, Noise("gaussian", sd))
        kids.append(c)
        child_warped.append(bool(r.uniform() < CHILD_WARP_P))

    # distractors: isolated roots and a non-blanket descendant of a child or an L parent
    n_dis = _i(r, *N_DISTRACT)
    dis = [B.root() for _ in range(n_dis)]
    n_desc = _i(r, *N_DESC)
    desc = []
    for _ in range(n_desc):
        src = int(r.choice(kids + L))
        r2_d = _u(r, 0.4, 0.8)
        mech = _standardise(Mechanism("linear", 1, {"w": np.array([1.0]), "b": 0.0}), B.Z[:, [src]], r2_d)
        desc.append(B.add([src], mech, Noise("gaussian", math.sqrt(1.0 - r2_d))))

    nodes = B.nodes
    d = len(nodes)
    warped_exp = []
    for j in range(d):
        if j == t:
            continue
        if j in S or j in Wn:
            nodes[j].warp = _exp_warp(r)
        elif j in kids:
            nodes[j].warp = _exp_warp(r) if child_warped[kids.index(j)] else _plain_warp(r)
        elif j in fresh:
            nodes[j].warp = _exp_warp(r) if r.uniform() < FRESH_CO_WARP_P else _plain_warp(r)
        elif j in dis:
            nodes[j].warp = _exp_warp(r) if r.uniform() < 0.5 else _plain_warp(r)
        else:
            nodes[j].warp = _plain_warp(r)
        if nodes[j].warp.kind == "exp":
            warped_exp.append(j)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "n_S": n_s, "n_L": n_l, "n_W": n_w, "n_pairs": len(pairs0),
                      "quad_share": round(rho_q, 3), "l_mult": round(l_mult, 3), "target_r2": round(r2_t, 3),
                      "target_noise": target_noise, "n_children": n_c, "children_warped": sum(child_warped),
                      "n_fresh_co": len(fresh), "n_distract": n_dis, "n_desc": n_desc, "n_exp_warped": len(warped_exp)}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def make_instance(key: bytes, instance_id: str, max_attempts: int = 10) -> Instance:
    last = None
    for attempt in range(max_attempts):
        parts = ("instance", instance_id, "structure") + ((f"attempt{attempt}",) if attempt else ())
        try:
            inst = _build(derive_rng(key, *parts), instance_id)
            _stability_check(inst, derive_rng(key, *parts, "check"))
        except UnstableInstance as e:
            last = e
            continue
        inst.meta["seed_label"] = "/".join(parts)
        inst.meta["attempt"] = attempt
        return inst
    raise UnstableInstance(f"{instance_id}: no stable instance in {max_attempts} attempts ({last})")
