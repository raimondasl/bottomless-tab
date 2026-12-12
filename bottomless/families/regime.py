# Library family bottomless.families.regime: ported from analysis/generator_panel/round2/regime_mixture.py on 2026-10-02
# (researcher decision: mixed pool, tree-type slot). Code unchanged except the helper import (families/_common.py).
"""regime_mixture: SCMs whose target is a mixture of dense linear experts gated by observed regime nodes,
with explaining-away children that add bumpy additive nuisance terms (scratch design for generator
option B, round 2; not part of the repo).

Why. Round 1 failed because the Bayes logit was additive, so one tuned spline-logistic closed all the
headroom. Round-2 iterations of this design showed two more one-step traps: a sharp gate is found by one
tree split, and a smooth gate times a linear expert is learned well by an MLP. So the Bayes logit here
has three parts, each easy for a different family and hard for the others:

1. Dense linear evidence over correlated experts (clusters of proxies of a few factors, mixed signs).
   The logistic starter has it; trees fit contrasts of correlated columns poorly at N = 3k.
2. Regime interactions. The target's prior mean is a soft mixture of linear experts,

       f_y = w.x + sum_g w_g G_g + sum_g G_g * (D_g . x_sub(g)),

   with 2-3 regime nodes G_g. Each G_g is a smooth-threshold node (an observed feature) on its own
   root u_g: expit(s (u_g - c)), standardised, plus small Gaussian noise. Because u_g is independent of
   the experts, G * x has no additive projection (iteration 3: gates on expert parents leaked headroom
   to splines). With G at its extremes the slope
   vector is w + D or w - D. Built from the repo kinds: G is a ``threshold`` mechanism and f_y a
   ``product`` mechanism (linear part plus pairwise products G * x_i). Splines miss every product;
   trees fit products of continuous features poorly; MLPs learn them well.
3. Bumpy additive nuisance terms. Two "wig" children are x_c = a z_y + h(n_c) + eps, where n_c is a
   nuisance root and h a sum of four alternating tanh steps (two bumps). Explaining away puts -beta h(n_c)
   into the Bayes logit: an additive, non-monotone term that splines and trees fit and MLPs fit poorly.
   The child's mechanism is an ``mlp`` mechanism with sparse hidden units (one near-linear unit on z_y,
   four step units on n_c).

One more child: a linear explaining-away child, or a "mod" child whose slope on z_y is gated by a
regime node (a z + q z G). A combined model (splines plus pairwise products) can represent all three
parts; no single family can.

Exactness: every non-target node is observed; noise is additive with a known density; warps are monotone
and observational (only affine warps on blanket nodes); the label thresholds the continuous z_y at its
median, and children consume z_y. Scaling constants are stored in the card.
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

DESIGN = "regime_mixture"
DESIGN_VERSION = "4"

# knob ranges (iteration drivers may override them per candidate)
CFG = {"share_int": (0.35, 0.55), "gate_steep": (0.8, 2.5), "target_r2": (0.65, 0.85),
       "wig_share": (0.5, 0.65), "wig_r2": (0.6, 0.8), "other_child_r2": (0.25, 0.5), "experts": (6, 10)}
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05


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
    """c so that c * extra carries `share` of the variance of base + c * extra (ignoring covariance)."""
    vb, ve = float(np.var(base)), float(np.var(extra))
    if ve < 1e-9:
        return 0.0
    return math.sqrt(share / (1.0 - share) * vb / ve)


def _background_mech(r: np.random.Generator, p: int) -> tuple[str, dict]:
    kind = ["linear", "tanh", "mlp"][int(r.choice(3, p=[0.5, 0.3, 0.2]))]
    g = _u(r, 1.0, 2.0)
    if kind == "linear":
        return kind, {"w": r.standard_normal(p) / math.sqrt(p), "b": 0.0}
    if kind == "tanh":
        return kind, {"w": g * r.standard_normal(p) / math.sqrt(p), "b": float(0.5 * r.standard_normal())}
    h = int(r.integers(2, 5))
    return kind, {"W": g * r.standard_normal((p, h)) / math.sqrt(p), "c": 0.5 * r.standard_normal(h),
                  "v": r.standard_normal(h)}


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

    def root(self, family: str | None = None) -> int:
        fam = family or ["gaussian", "laplace", "student_t"][int(self.r.choice(3, p=[0.75, 0.2, 0.05]))]
        nu = _u(self.r, 8.0, 14.0) if fam == "student_t" else None
        return self.add([], None, Noise(fam, 1.0, nu))

    def linear_proxy(self, parent: int) -> int:
        r2 = _u(self.r, 0.55, 0.85)
        mech = _standardise(Mechanism("linear", 1, {"w": [_sign(self.r)], "b": 0.0}), self.Z[:, [parent]], r2)
        return self.add([parent], mech, Noise("gaussian", math.sqrt(1 - r2)))

    def background(self, pool: list[int], max_par: int = 3) -> int:
        k = int(self.r.integers(1, min(max_par, len(pool)) + 1))
        parents = sorted(int(p) for p in self.r.choice(pool, size=k, replace=False))
        kind, params = _background_mech(self.r, k)
        r2 = _u(self.r, 0.3, 0.75)
        mech = _standardise(Mechanism(kind, k, params), self.Z[:, parents], r2)
        return self.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))

    def gate(self) -> tuple[int, dict]:
        """A smooth-threshold regime node on its own root (so it is independent of the experts)."""
        k = 1
        parents = [self.root()]
        P = self.Z[:, parents]
        v = self.r.standard_normal(k)
        v /= np.linalg.norm(v)
        u = P @ v
        sd = float(np.std(u))
        q = _u(self.r, 0.3, 0.7)  # regime balance
        c = float(np.quantile(u, q))
        s = _u(self.r, *CFG["gate_steep"])  # steepness per sd of the gate direction
        mech = Mechanism("threshold", k, {"w": s * v / sd, "b": -s * c / sd})
        r2 = _u(self.r, 0.85, 0.97)
        mech = _standardise(mech, P, r2)
        j = self.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))
        return j, {"balance": round(q, 3), "steep": round(s, 3), "r2": round(r2, 3), "n_parents": k}


def _target_mechanism(r: np.random.Generator, Z: np.ndarray, parents: list[int], experts: list[int],
                      gates: list[int]) -> tuple[Mechanism, dict]:
    idx = {p: i for i, p in enumerate(parents)}
    P = Z[:, parents]
    w = np.zeros(len(parents))
    for e in experts:
        w[idx[e]] = _sign(r) * _u(r, 0.4, 1.0)
    lin = P @ w
    share_int = _u(r, *CFG["share_int"])
    pairs: list[tuple[int, int, float]] = []
    gate_shares = r.dirichlet(np.ones(len(gates)) * 3.0) if len(gates) > 1 else np.array([1.0])
    for g, gs in zip(gates, gate_shares):
        n_sub = int(r.integers(max(3, (len(experts) + 1) // 2), len(experts) + 1))
        sub = sorted(int(v) for v in r.choice(experts, size=n_sub, replace=False))
        D = np.array([_sign(r) * _u(r, 0.4, 1.0) for _ in sub])
        inter = sum(D[a] * P[:, idx[g]] * P[:, idx[e]] for a, e in enumerate(sub))
        cg = _share_coef(lin, inter, share_int * gs / (1 - share_int + share_int * gs))
        for a, e in enumerate(sub):
            i, k = sorted((idx[g], idx[e]))
            pairs.append((i, k, float(D[a] * cg)))
        w[idx[g]] = _u(r, -0.3, 0.3) * float(np.std(lin)) / max(float(np.std(P[:, idx[g]])), 1e-6)
    mech = Mechanism("product", len(parents), {"w": w, "b": 0.0, "pairs": pairs})
    return mech, {"share_int": round(share_int, 3)}


def _wig_mechanism(r: np.random.Generator, P: np.ndarray, share: float) -> tuple[Mechanism, dict]:
    """x_c = a tanh(e z)/e + h(n): column 0 of P is z_y, column 1 the nuisance root n.

    h is four alternating tanh steps (two bumps) at sorted knots in sd units of n.
    """
    e0 = _u(r, 0.2, 0.35)
    for _ in range(50):
        knots = np.sort(r.uniform(-1.8, 1.8, 4))
        if np.min(np.diff(knots)) > 0.45:
            break
    g = _u(r, 2.0, 4.0)
    sn = float(np.std(P[:, 1]))
    mn = float(np.mean(P[:, 1]))
    base_v = _sign(r) / e0
    base = base_v * np.tanh(e0 * P[:, 0])
    alt = _sign(r) * np.array([1.0, -1.0, 1.0, -1.0])
    extra = sum(alt[k] * np.tanh(g * ((P[:, 1] - mn) / sn - knots[k])) for k in range(4))
    amp = _share_coef(base, extra, share)
    W = np.zeros((2, 5))
    W[0, 0] = e0
    W[1, 1:] = g / sn
    c = np.concatenate([[0.0], -g * (mn / sn + knots)])
    v = np.concatenate([[base_v], amp * alt])
    return Mechanism("mlp", 2, {"W": W, "c": c, "v": v}), {"knots": [round(float(k), 3) for k in knots],
                                                             "steep": round(g, 3), "share": round(share, 3)}


def _other_child_mechanism(r: np.random.Generator, role: str, P: np.ndarray) -> Mechanism:
    """Column 0 of P is z_y; for 'mod' column 1 is a regime node; the rest are co-parents."""
    p = P.shape[1]
    z = P[:, 0]
    a = _sign(r) * _u(r, 0.6, 1.2)
    b = np.array([_sign(r) * _u(r, 0.5, 1.2) for _ in range(p - 1)])
    if role == "lin":
        return Mechanism("linear", p, {"w": np.concatenate([[a], b]), "b": 0.0})
    w = np.concatenate([[a], 0.5 * b])  # mod: a z + b.co + q z G
    q = _sign(r) * _share_coef(P @ w, z * P[:, 1], _u(r, 0.4, 0.65))
    return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(0, 1, q)]})


def _permute_inputs(mech: Mechanism, order: list[int]) -> Mechanism:
    """Mechanism with inputs reordered: new input i is old input order[i]."""
    inv = {old: new for new, old in enumerate(order)}
    params = {}
    for k, v in mech.params.items():
        if k == "pairs":
            params[k] = [tuple(sorted((inv[i], inv[kk]))) + (q,) for i, kk, q in v]
        elif k == "w":
            params[k] = np.asarray(v, dtype=float)[order]
        elif k == "W":
            params[k] = np.asarray(v, dtype=float)[order, :]
        else:
            params[k] = v
    return Mechanism(mech.kind, mech.n_inputs, params, mech.shift, mech.scale)


def _add_child(B: _Builder, parents: list[int], mech: Mechanism, r2: float, fam: str) -> int:
    """Standardise, check the sharpness floor on z_y (column 0), then add with parents sorted."""
    P = B.Z[:, parents]
    mech = _standardise(mech, P, r2)
    sd = math.sqrt(1 - r2)
    slope = _max_slope(mech, P, 0)
    if not (slope > 0 and sd / slope >= SHARPNESS_FLOOR):
        raise UnstableInstance("child sharpness floor unmet")
    order = sorted(range(len(parents)), key=lambda i: parents[i])
    if order != list(range(len(parents))):
        mech = _permute_inputs(mech, order)
        parents = [parents[i] for i in order]
    return B.add(parents, mech, Noise(fam, sd))


def _warp(r: np.random.Generator, prob: float, affine_only: bool) -> Warp:
    if r.uniform() >= prob:
        return Warp()
    kind = "affine" if affine_only else ["affine", "exp", "sinh"][int(r.choice(3, p=[0.4, 0.3, 0.3]))]
    if kind == "affine":
        return Warp("affine", _sign(r) * math.exp(_u(r, math.log(0.3), math.log(3.0))), float(2.0 * r.standard_normal()))
    if kind == "exp":
        return Warp("exp", _u(r, 0.2, 0.4))
    return Warp("sinh", _u(r, 0.4, 0.9))


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    B = _Builder(r)
    # 1. correlated background: factor roots with one or two linear proxies each, an optional extra root
    #    and an optional nonlinear node
    factors = [B.root() for _ in range(int(r.integers(3, 5)))]
    for f in factors:
        for _ in range(int(r.integers(1, 3))):
            B.linear_proxy(f)
    for _ in range(int(r.integers(0, 2))):
        B.root()
    for _ in range(int(r.integers(0, 2))):
        B.background(list(range(len(B.nodes))))
    pre_pool = list(range(len(B.nodes)))

    # 2. regime nodes (2-3, each on its own root)
    n_gates = int(r.choice([2, 3]))
    gates, ginfo = [], []
    for _ in range(n_gates):
        g, gi = B.gate()
        gates.append(g)
        ginfo.append(gi)

    # 3. target: soft mixture of dense linear experts
    m = int(r.integers(CFG["experts"][0], min(CFG["experts"][1], len(pre_pool)) + 1))
    experts = sorted(int(v) for v in r.choice(pre_pool, size=m, replace=False))
    t_par = sorted(experts + gates)
    mech_t, tinfo = _target_mechanism(r, B.Z, t_par, experts, gates)
    r2_t = _u(r, *CFG["target_r2"])
    mech_t = _standardise(mech_t, B.Z[:, t_par], r2_t)
    target_noise = "gaussian" if r.uniform() < 0.85 else "laplace"
    t = B.add(t_par, mech_t, Noise(target_noise, math.sqrt(1 - r2_t)))

    # 4. children: two bumpy-nuisance children and one linear or regime-modulated child
    n_wig = 2
    roles = ["wig"] * n_wig + [str(r.choice(["lin", "mod"], p=[0.4, 0.6]))]
    roles = [roles[i] for i in r.permutation(len(roles))]
    co_pool = [j for j in pre_pool if j not in experts] or list(pre_pool)
    children, cinfo = [], []
    for role in roles:
        fam = "gaussian" if r.uniform() < 0.85 else "laplace"
        if role == "wig":
            nuis = B.root("gaussian")
            parents = [t, nuis]
            share = _u(r, *CFG["wig_share"])
            r2_c = _u(r, *CFG["wig_r2"])
            mech, info = _wig_mechanism(r, B.Z[:, parents], share)
        else:
            if role == "mod":
                co = [int(r.choice(gates))] + ([int(r.choice(co_pool))] if r.uniform() < 0.5 else [])
            else:
                n_co = min(int(r.integers(1, 3)), len(co_pool))
                co = [int(c) for c in r.choice(co_pool, size=n_co, replace=False)]
            parents = [t] + co
            r2_c = _u(r, *CFG["other_child_r2"])
            mech, info = _other_child_mechanism(r, role, B.Z[:, parents]), {}
        c = _add_child(B, parents, mech, r2_c, fam)
        B.roles[c] = role
        children.append(c)
        cinfo.append({"role": role, "r2": round(r2_c, 3), **info})

    # 5. non-blanket descendants
    for _ in range(int(r.integers(0, 2))):
        first = int(r.choice(children))
        others = [j for j in range(len(B.nodes)) if j not in (t, first)]
        parents = sorted([first] + ([int(r.choice(others))] if r.uniform() < 0.5 else []))
        kind, params = _background_mech(r, len(parents))
        r2 = _u(r, 0.3, 0.7)
        mech = _standardise(Mechanism(kind, len(parents), params), B.Z[:, parents], r2)
        B.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))

    nodes = B.nodes
    d = len(nodes)
    blanket = set(t_par) | set(children)
    for c in children:
        blanket |= set(nodes[c].parents)
    blanket.discard(t)
    warp_prob = _u(r, 0.1, 0.35)
    for j in range(d):
        if j != t and j not in gates:
            nodes[j].warp = _warp(r, warp_prob, affine_only=j in blanket)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "n_blanket": len(blanket), "target_parents": len(t_par), "n_experts": m,
                      "n_gates": n_gates, "gates": ginfo, "target_children": len(children),
                      "child_roles": [B.roles[c] for c in children], "children": cinfo,
                      "warp_prob": round(warp_prob, 3), "target_r2": round(r2_t, 3),
                      "target_noise": target_noise, **tinfo}}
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
