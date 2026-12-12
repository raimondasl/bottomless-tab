"""free_design: wide-blanket SCMs whose Bayes logit mixes dense linear evidence with several distinct
nonlinear pieces (scratch design for generator option B; not part of the repo).

Idea (from the 2026-10-01 pre-screen): the few random instances that passed both admission rules had
large Markov blankets (4-6 children, each with co-parents and a different mechanism), so the evidence
about z_y is spread over many features and combined in different ways. Instances where one default tree
took most of the headroom had the nonlinearity concentrated in one strong interaction. This generator
builds the first kind on purpose:

- the target has 4-7 parents and an informative prior (signal fraction 0.7-0.9). Its mechanism is
  dense linear over all parents (trees learn dense oblique structure poorly at N = 3k) plus 40-70% of
  variance in one or two squares of single parents (additive, non-monotone: logistic misses them) and,
  in about a third of instances, a smaller cross term (an interaction that additive models miss). A
  pure cross term (tried in iteration 3) let one default tree take most of the headroom;
- the target has 3-6 children, each with one or two co-parents, and each child gets a "role" that puts
  a different kind of structure into the Bayes logit:
    lin  linear explaining-away  (x_c - b.co: dense linear, logistic gets it, trees do not)
    sq   additive non-monotone   (x_c - b co - q co^2: needs a feature transform of co)
    sat  saturating child        (tanh(g z): the logit is a nonlinear transform of x_c)
    mod  slope modulation        (a z + q z co: an x_c-by-co interaction)
    thr  oblique soft threshold  (expit(s(u z + v co)): informative only near a boundary)
  Role weights are drawn per instance (Dirichlet), so instances differ in character;
- mild monotone warps on 15-45% of features, correlated background nodes, side co-parents, and
  non-blanket descendants (11-25 nodes in all).

Exactness: every non-target node is observed, noise is additive with a known density, warps are
monotone and observational, the label thresholds the continuous z_y at its median and children consume
z_y. Mechanisms are the repo's Mechanism kinds; scaling constants are stored in the card.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import UnstableInstance, _forward_target, _max_slope, _stability_check
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "free_design"
DESIGN_VERSION = "4"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05
ROLES = ("lin", "sq", "sat", "mod", "thr")


def _u(r: np.random.Generator, lo: float, hi: float) -> float:
    return float(r.uniform(lo, hi))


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


def _share_coef(base: np.ndarray, extra: np.ndarray, share: float) -> float:
    """Coefficient c so that c * extra has `share` of the variance of base + c * extra (ignoring covariance)."""
    vb, ve = float(np.var(base)), float(np.var(extra))
    if ve < 1e-9:
        return 0.0
    return math.sqrt(share / (1.0 - share) * vb / ve)


def _background_mech(r: np.random.Generator, p: int) -> tuple[str, dict]:
    kind = ["linear", "tanh", "mlp", "product"][int(r.choice(4, p=[0.4, 0.25, 0.2, 0.15]))]
    g = _u(r, 1.0, 2.0)
    if kind == "linear":
        return kind, {"w": r.standard_normal(p) / math.sqrt(p), "b": 0.0}
    if kind == "tanh":
        return kind, {"w": g * r.standard_normal(p) / math.sqrt(p), "b": float(0.5 * r.standard_normal())}
    if kind == "mlp":
        h = int(r.integers(2, 5))
        return kind, {"W": g * r.standard_normal((p, h)) / math.sqrt(p), "c": 0.5 * r.standard_normal(h),
                      "v": r.standard_normal(h)}
    i, k = (0, 0) if p == 1 else tuple(sorted(int(v) for v in r.choice(p, 2, replace=False)))
    return kind, {"w": r.standard_normal(p) / math.sqrt(p), "b": 0.0, "pairs": [(i, k, float(r.standard_normal()))]}


class _Builder:
    def __init__(self, r: np.random.Generator):
        self.r = r
        self.nodes: list[Node] = []
        self.Z = np.empty((N_PILOT, 0))
        self.roles: dict[int, str] = {}

    def add(self, parents: list[int], mech: Mechanism | None, noise: Noise) -> int:
        j = len(self.nodes)
        self.nodes.append(Node(list(parents), mech, noise))
        col = noise.sample(self.r, N_PILOT)
        if mech is not None:
            col = col + mech(self.Z[:, parents])
        self.Z = np.column_stack([self.Z, col])
        return j

    def root(self) -> int:
        fam = ["gaussian", "laplace", "student_t"][int(self.r.choice(3, p=[0.7, 0.2, 0.1]))]
        nu = _u(self.r, 6.0, 12.0) if fam == "student_t" else None
        return self.add([], None, Noise(fam, 1.0, nu))

    def background(self, pool: list[int], max_par: int = 3) -> int:
        k = int(self.r.integers(1, min(max_par, len(pool)) + 1))
        parents = sorted(int(p) for p in self.r.choice(pool, size=k, replace=False))
        kind, params = _background_mech(self.r, k)
        r2 = _u(self.r, 0.3, 0.75)
        mech = _standardise(Mechanism(kind, k, params), self.Z[:, parents], r2)
        return self.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))


def _target_mechanism(r: np.random.Generator, P: np.ndarray) -> tuple[Mechanism, dict]:
    """Dense linear over all parents, plus one or two squares and possibly a smaller cross term."""
    p = P.shape[1]
    w = np.array([_sign(r) * _u(r, 0.5, 1.0) for _ in range(p)])
    lin = P @ w
    # a pure cross term let one default tree take the headroom (iteration 3), so the interaction only
    # appears next to an additive square, with a smaller coefficient
    shape = ["square", "square2", "both"][int(r.choice(3, p=[0.35, 0.3, 0.35]))]
    pairs = []
    share = _u(r, 0.4, 0.7)
    sq = [int(v) for v in r.choice(p, 2, replace=False)]
    if shape in ("square", "both", "square2"):
        pairs.append((sq[0], sq[0], _sign(r)))
    if shape == "square2":
        pairs.append((sq[1], sq[1], _sign(r) * _u(r, 0.5, 1.0)))
    if shape == "both":
        i, k = sorted(int(v) for v in r.choice(p, 2, replace=False))
        pairs.append((i, k, _sign(r) * _u(r, 0.4, 0.8)))
    if pairs:
        quad = sum(q * P[:, i] * P[:, k] for i, k, q in pairs)
        c = _share_coef(lin, quad, share)
        pairs = [(i, k, q * c) for i, k, q in pairs]
    mech = Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs})
    return mech, {"target_shape": shape, "target_quad_share": share if pairs else 0.0}


def _child_mechanism(r: np.random.Generator, role: str, P: np.ndarray) -> Mechanism:
    """Column 0 of P is z_y; the rest are co-parents."""
    p = P.shape[1]
    z = P[:, 0]
    a = _sign(r) * _u(r, 0.6, 1.2)
    b = np.array([_sign(r) * _u(r, 0.5, 1.2) for _ in range(p - 1)])
    if role == "lin":
        return Mechanism("linear", p, {"w": np.concatenate([[a], b]), "b": 0.0})
    if role == "sq":  # a z + b.co + q co_1^2
        w = np.concatenate([[a], b])
        quad = P[:, 1] ** 2
        q = _sign(r) * _share_coef(P @ w, quad, _u(r, 0.4, 0.7))
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(1, 1, q)]})
    if role == "mod":  # a z + b.co + q z co_1
        w = np.concatenate([[a], b])
        inter = z * P[:, 1]
        q = _sign(r) * _share_coef(P @ w, inter, _u(r, 0.35, 0.6))
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(0, 1, q)]})
    if role == "sat":  # tanh(g z + small co) -- saturating in z
        g = _u(r, 2.0, 3.5)
        w = np.concatenate([[_sign(r) * g], 0.4 * b])
        return Mechanism("tanh", p, {"w": w, "b": float(0.4 * r.standard_normal())})
    # thr: oblique soft threshold in (z, co)
    d = np.concatenate([[a], b])
    d /= np.linalg.norm(d)
    steep = _u(r, 1.5, 3.5)
    return Mechanism("threshold", p, {"w": steep * d, "b": float(-steep * 0.4 * r.standard_normal())})


def _warp(r: np.random.Generator, prob: float) -> Warp:
    if r.uniform() >= prob:
        return Warp()
    kind = ["affine", "exp", "sinh"][int(r.choice(3, p=[0.3, 0.35, 0.35]))]
    if kind == "affine":
        return Warp("affine", _sign(r) * math.exp(_u(r, math.log(0.3), math.log(3.0))), float(2.0 * r.standard_normal()))
    if kind == "exp":
        return Warp("exp", _u(r, 0.25, 0.5))
    return Warp("sinh", _u(r, 0.5, 1.0))


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    B = _Builder(r)
    # 1. background: roots and correlated pre-target nodes
    n_roots = int(r.integers(3, 7))
    for _ in range(n_roots):
        B.root()
    n_pre = int(r.integers(2, 6))
    for _ in range(n_pre):
        B.background(list(range(len(B.nodes))))
    pre_pool = list(range(len(B.nodes)))

    # 2. target: several parents, dense linear + squares (+ a smaller cross term)
    m_p = int(r.integers(4, min(7, len(pre_pool)) + 1))
    t_par = sorted(int(p) for p in r.choice(pre_pool, size=m_p, replace=False))
    P = B.Z[:, t_par]
    mech_t, tinfo = _target_mechanism(r, P)
    r2_t = _u(r, 0.7, 0.9)
    mech_t = _standardise(mech_t, P, r2_t)
    target_noise = "gaussian" if r.uniform() < 0.8 else "laplace"
    t = B.add(t_par, mech_t, Noise(target_noise, math.sqrt(1 - r2_t)))

    # 3. co-parent nodes that sit beside the target (independent of it)
    n_side = int(r.integers(1, 4))
    for _ in range(n_side):
        B.background(pre_pool)
    co_pool = [j for j in range(len(B.nodes)) if j != t]

    # 4. children with roles; per-instance role weights so instances differ in character
    m_c = int(r.integers(3, 7))
    role_w = r.dirichlet(np.array([1.2, 0.5, 0.6, 0.8, 1.0]))
    roles = [str(ROLES[int(r.choice(len(ROLES), p=role_w))]) for _ in range(m_c)]
    if "lin" not in roles:
        roles[0] = "lin"
    if all(x == "lin" for x in roles):
        roles[-1] = str(r.choice(["sq", "sat", "mod", "thr"]))
    children = []
    for role in roles:
        pool = co_pool + children  # a child may also take an earlier child as co-parent
        n_co = int(r.integers(1, 3)) if role in ("lin", "sat", "thr") else 1 + int(r.uniform() < 0.3)
        co = [int(c) for c in r.choice(pool, size=min(n_co, len(pool)), replace=False)]
        parents = [t] + co
        P = B.Z[:, parents]
        r2_c = _u(r, 0.3, 0.65)
        mech = None
        for shrink in (1.0, 0.7, 0.5):
            r2_j = r2_c * shrink
            cand = _standardise(_child_mechanism(r, role, P), P, r2_j)
            sd = math.sqrt(1 - r2_j)
            slope = _max_slope(cand, P, 0)
            if slope > 0 and sd / slope < SHARPNESS_FLOOR:
                continue
            mech = cand
            break
        if mech is None:
            raise UnstableInstance("child sharpness floor unmet")
        noise_fam = "gaussian" if r.uniform() < 0.85 else "laplace"
        c = _add_child(B, parents, mech, Noise(noise_fam, sd))
        B.roles[c] = role
        children.append(c)

    # 5. non-blanket descendants (grandchildren and noisy proxies)
    n_desc = int(r.integers(1, 5))
    for _ in range(n_desc):
        pool = children + [j for j in range(len(B.nodes)) if j != t and j not in children]
        k = int(r.integers(1, 3))
        first = int(r.choice(children))
        rest = [int(v) for v in r.choice([j for j in pool if j != first], size=k - 1, replace=False)] if k > 1 else []
        parents = sorted([first] + rest)
        kind, params = _background_mech(r, len(parents))
        r2 = _u(r, 0.3, 0.7)
        mech = _standardise(Mechanism(kind, len(parents), params), B.Z[:, parents], r2)
        B.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))

    nodes = B.nodes
    d = len(nodes)
    warp_prob = _u(r, 0.15, 0.45)
    for j in range(d):
        if j != t:
            nodes[j].warp = _warp(r, warp_prob)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": len(t_par), "target_children": len(children),
                      "child_roles": [B.roles[c] for c in children], "warp_prob": warp_prob,
                      "target_r2": r2_t, **tinfo}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def _add_child(B: _Builder, parents: list[int], mech: Mechanism, noise: Noise) -> int:
    """Add a child with parents in sorted order, permuting the mechanism's inputs to match."""
    order = sorted(range(len(parents)), key=lambda i: parents[i])
    if order != list(range(len(parents))):
        mech = _permute_inputs(mech, order)
        parents = [parents[i] for i in order]
    return B.add(parents, mech, noise)


def _permute_inputs(mech: Mechanism, order: list[int]) -> Mechanism:
    """Mechanism with inputs reordered: new input i is old input order[i]."""
    inv = {old: new for new, old in enumerate(order)}
    params = {}
    for k, v in mech.params.items():
        if k == "pairs":
            params[k] = [tuple(sorted((inv[i], inv[kk]))) + (q,) for i, kk, q in v]
        elif k in ("w",):
            params[k] = np.asarray(v, dtype=float)[order]
        elif k == "W":
            params[k] = np.asarray(v, dtype=float)[order, :]
        else:
            params[k] = v
    return Mechanism(mech.kind, mech.n_inputs, params, mech.shift, mech.scale)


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
