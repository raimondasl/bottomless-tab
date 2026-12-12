"""round1_plus_interactions: free_design (round 1) plus spread-out NON-ADDITIVE structure
(scratch design for generator option B, round 2; not part of the repo).

Round 1 failed because the Bayes logit was additive (dense linear plus a few one-dimensional curves),
so one tuned spline-logistic closed the whole headroom. This design keeps free_design's wide blanket
(dense linear evidence spread over many parents and explaining-away children, which default trees fit
poorly at N = 3k) and its additive squares (which linear models miss), and adds interaction structure
that additive models cannot represent:

- the target's prior mean is a product mechanism: dense linear over 5-8 parents, plus additive squares,
  plus an off-diagonal quadratic form (pure interaction, no diagonal) drawn per instance as one of
    full     most pairs active with independent coefficients (a full-rank, indefinite form);
    gates    two parents each gate a dense slope over the others (regime structure);
    pairs    3-6 separate cross products z_i z_k;
- children carry interactions too. Roles (per-instance Dirichlet weights):
    lin     a z + b.co                    (explaining away: dense linear evidence)
    sq      a z + b.co + q co^2           (additive curvature in a co-parent)
    sat     tanh(g z + ...)               (saturating evidence)
    mod     a z + b.co + q z co           (the slope on z depends on a co-parent: gated evidence)
    pairco  a z + b1 co1 + b2 co2 + q co1 co2  (the evidence carries a co-parent interaction)
    thr     expit(s (u z + v.co))         (oblique soft threshold)
    bump    lin(z) + sum_k bump_k(co_k)   (additive local curvature: a bump, dip or sharp step per co-parent)
- a calibration filter redraws structures whose Bayes logit is too close to, or too far from, linear
  (1 - R^2 of a weighted linear fit of the exact Bayes logit on the raw features, outside [0.4, 0.55]);
- warps on Markov-blanket features are mild (affine, or sinh with a <= 0.6), so the interactions stay
  close to products of observed columns (a combined spline + pairwise-product model can reach them);
  stronger exp/sinh warps appear only outside the blanket.

Exactness: every non-target node is observed, noise is additive with a known density, warps are
monotone and observational, the label thresholds the continuous z_y at its median and children consume
z_y. Mechanisms are the repo's Mechanism kinds (product = linear + pairwise products; a node's mechanism
sees all its parents); scaling constants are stored in the card.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import UnstableInstance, _forward_target, _max_slope, _stability_check
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "round1_plus_interactions"
DESIGN_VERSION = "3.1"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05
ROLES = ("lin", "sq", "sat", "mod", "pairco", "thr", "bump")
LIN_GAIN = 0.1  # tanh(0.1 s) / 0.1 is linear to within 3% over |s| <= 3

CFG = {
    "n_roots": (5, 8),
    "n_pre": (0, 2),             # correlated pre-target background nodes
    "target_parents": (5, 8),
    "target_r2": (0.72, 0.9),
    "nl_share": (0.3, 0.55),     # share of Var f_y that is not linear (v3.1: re-centred, see below)
    "int_frac": (0.5, 0.8),      # share of the nonlinear part that is interaction (rest: additive squares)
    # v1 lesson: low-rank interactions (one oblique product, one gate) are easy for an MLP, so the
    # interaction is spread over many independent pairs (a full-rank, indefinite quadratic form)
    "int_shape_p": {"full": 0.6, "gates": 0.2, "pairs": 0.2},
    "n_side": (1, 3),            # co-parent nodes beside the target
    "n_children": (3, 5),
    "child_r2": (0.35, 0.65),
    # v1 lesson: children that are linear-Gaussian in z_y keep the Bayes logit near the span of
    # splines + pairwise products; sat/thr/mod bend it into shapes MLPs and trees reach as easily
    # v3: "bump" children add additive local curvature in a co-parent (spline-friendly, harder for an MLP)
    "role_alpha": [1.2, 0.5, 0.15, 0.3, 1.0, 0.15, 1.0],
    "bump_prob": 0.6,           # force at least one bump child with this probability
    # v3: calibration filter. 1 - R^2 of a weighted linear fit of the exact Bayes logit on the raw
    # features (4,000 structure-stream rows) predicted headroom, h/se and strict closure at Spearman
    # 0.93-0.94 over the 16 v1/v2 candidates; outside this band rule 1 (below) or rule 2 (above) failed
    "nonlin_band": (0.4, 0.55),
    "n_calib": 4000,
    "max_attempts": 30,
    # v3.1 (from v1-v3 evidence, n = 24): exp/sinh warps on blanket features, heavy-tailed roots and
    # non-blanket decoys widen the combined reference's Bayes gap (Spearman 0.3-0.5) and go with higher
    # tree/MLP closure, so blanket features get mild warps only, roots are gaussian or laplace, and
    # there is at most one decoy descendant. Without heavy-tailed roots the interaction is stronger in
    # the bulk, so nl_share was re-centred from (0.45, 0.7) to (0.3, 0.55): about half the raw draws
    # then fall in the calibration band (pre-filter median 0.53 on 32 draws)
    "n_desc": (0, 1),
    "warp_prob": (0.15, 0.4),
}


def _u(r: np.random.Generator, lo: float, hi: float) -> float:
    return float(r.uniform(lo, hi))


def _i(r: np.random.Generator, lo_hi) -> int:
    return int(r.integers(lo_hi[0], lo_hi[1] + 1))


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

    def root(self) -> int:
        fam = "laplace" if self.r.uniform() < 0.15 else "gaussian"
        return self.add([], None, Noise(fam, 1.0))

    def background(self, pool: list[int], max_par: int = 2) -> int:
        k = int(self.r.integers(1, min(max_par, len(pool)) + 1))
        parents = sorted(int(p) for p in self.r.choice(pool, size=k, replace=False))
        kind, params = _background_mech(self.r, k)
        r2 = _u(self.r, 0.3, 0.7)
        mech = _standardise(Mechanism(kind, k, params), self.Z[:, parents], r2)
        return self.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))


# ------------------------------------------------------------------------------------- target
def _to_latent(w_std: np.ndarray, pairs_std: list[tuple[int, int, float]], mu: np.ndarray, sd: np.ndarray):
    """Convert f = w.s + sum q s_i s_k on standardised inputs s = (z - mu) / sd to latent-scale params."""
    w = w_std / sd
    pairs = []
    for i, k, q in pairs_std:
        qq = q / (sd[i] * sd[k])
        if i == k:
            w[i] -= 2.0 * qq * mu[i]
        else:
            w[i] -= qq * mu[k]
            w[k] -= qq * mu[i]
        pairs.append((int(i), int(k), float(qq)))
    return w, pairs


def _target_mechanism(r: np.random.Generator, P: np.ndarray) -> tuple[Mechanism, dict]:
    p = P.shape[1]
    mu, sd = P.mean(axis=0), P.std(axis=0)
    S = (P - mu) / sd
    w = np.array([_sign(r) * _u(r, 0.5, 1.0) for _ in range(p)])
    lin = S @ w
    nl_share = _u(r, *CFG["nl_share"])
    int_frac = _u(r, *CFG["int_frac"])
    shapes = list(CFG["int_shape_p"])
    shape = shapes[int(r.choice(len(shapes), p=list(CFG["int_shape_p"].values())))]

    # interaction block: off-diagonal quadratic form on standardised parents
    Q = np.zeros((p, p))
    allp = [(i, k) for i in range(p) for k in range(i + 1, p)]
    if shape == "gates":  # two or three parents each gate a dense slope over the others
        for g in r.choice(p, size=min(p - 1, int(r.integers(2, 4))), replace=False):
            v = np.array([_sign(r) * _u(r, 0.5, 1.0) for _ in range(p)])
            v[int(g)] = 0.0
            Q[int(g), :] += v
    elif shape == "full":  # each pair active with prob 0.6-0.9, independent coefficients
        keep = _u(r, 0.6, 0.9)
        for i, k in allp:
            if r.uniform() < keep:
                Q[i, k] += _sign(r) * _u(r, 0.4, 1.0)
    else:  # 4-7 separate cross products
        n_pairs = int(r.integers(4, 8))
        for idx in r.choice(len(allp), size=min(n_pairs, len(allp)), replace=False):
            i, k = allp[int(idx)]
            Q[i, k] += _sign(r) * _u(r, 0.6, 1.0)
    if not np.any(Q):
        i, k = allp[int(r.integers(len(allp)))]
        Q[i, k] = 1.0
    Qs = 0.5 * (Q + Q.T)
    np.fill_diagonal(Qs, 0.0)
    int_pairs = [(i, k, 2.0 * Qs[i, k]) for i in range(p) for k in range(i + 1, p) if abs(Qs[i, k]) > 1e-12]
    inter = sum(q * S[:, i] * S[:, k] for i, k, q in int_pairs)

    # additive block: one or two squares
    n_sq = 1 + int(r.uniform() < 0.5)
    sq_idx = [int(v) for v in r.choice(p, size=n_sq, replace=False)]
    sq_pairs = [(i, i, _sign(r) * _u(r, 0.6, 1.0)) for i in sq_idx]
    add = sum(q * (S[:, i] ** 2 - 1.0) for i, _, q in sq_pairs)

    # scale the blocks: Var(lin) : Var(add) : Var(inter) = (1 - nl) : nl (1 - f) : nl f
    vl = float(np.var(lin))
    c_int = math.sqrt(nl_share * int_frac * vl / (1.0 - nl_share) / max(float(np.var(inter)), 1e-12))
    c_add = math.sqrt(nl_share * (1.0 - int_frac) * vl / (1.0 - nl_share) / max(float(np.var(add)), 1e-12))
    pairs_std = [(i, k, q * c_int) for i, k, q in int_pairs] + [(i, i, q * c_add) for i, _, q in sq_pairs]
    w_lat, pairs_lat = _to_latent(w.copy(), pairs_std, mu, sd)
    mech = Mechanism("product", p, {"w": w_lat, "b": 0.0, "pairs": pairs_lat})
    f = mech.raw(P)
    info = {"int_shape": shape, "nl_share": nl_share, "int_frac": int_frac, "n_int_pairs": len(int_pairs),
            "squares": len(sq_pairs),
            "var_share_lin": float(np.var(lin) / np.var(f)),
            "var_share_int": float(np.var(c_int * inter) / np.var(f)),
            "var_share_add": float(np.var(c_add * add) / np.var(f))}
    return mech, info


# ------------------------------------------------------------------------------------- children
def _child_mechanism(r: np.random.Generator, role: str, P: np.ndarray) -> Mechanism:
    """Column 0 of P is z_y; the rest are co-parents."""
    p = P.shape[1]
    z = P[:, 0]
    a = _sign(r) * _u(r, 0.6, 1.2)
    b = np.array([_sign(r) * _u(r, 0.5, 1.2) for _ in range(p - 1)])
    w = np.concatenate([[a], b])
    if role == "lin":
        return Mechanism("linear", p, {"w": w, "b": 0.0})
    if role == "sq":  # a z + b.co + q co_1^2
        q = _sign(r) * _share_coef(P @ w, P[:, 1] ** 2, _u(r, 0.4, 0.7))
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(1, 1, q)]})
    if role == "mod":  # a z + b.co + q z co_1
        q = _sign(r) * _share_coef(P @ w, z * P[:, 1], _u(r, 0.35, 0.6))
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(0, 1, q)]})
    if role == "pairco":  # a z + b.co + q co_1 co_2
        q = _sign(r) * _share_coef(P @ w, P[:, 1] * P[:, 2], _u(r, 0.4, 0.65))
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": [(1, 2, q)]})
    if role == "sat":
        g = _u(r, 2.0, 3.5)
        ws = np.concatenate([[_sign(r) * g], 0.4 * b])
        return Mechanism("tanh", p, {"w": ws, "b": float(0.4 * r.standard_normal())})
    if role == "bump":  # near-linear in z plus an additive bump or step in each co-parent
        return _bump_child(r, P)
    d = w / np.linalg.norm(w)  # thr
    steep = _u(r, 1.5, 3.5)
    return Mechanism("threshold", p, {"w": steep * d, "b": float(-steep * 0.4 * r.standard_normal())})


def _bump_child(r: np.random.Generator, P: np.ndarray) -> Mechanism:
    """mlp mechanism with a block-sparse W: f = a_z * lin(z) + sum_k a_k * shape_k(co_k)."""
    p = P.shape[1]
    mu, sd = P.mean(axis=0), P.std(axis=0)
    terms = [(0, [(LIN_GAIN, 0.0, 1.0 / LIN_GAIN)])]  # (input, [(gain, offset, out) on the standardised input])
    for k in range(1, p):
        if r.uniform() < 0.7:  # bump or dip between two smooth steps
            a, centre, half = _u(r, 1.5, 3.0), 0.6 * float(r.standard_normal()), _u(r, 0.5, 1.1)
            terms.append((k, [(a, -a * (centre - half), 1.0), (a, -a * (centre + half), -1.0)]))
        else:  # sharp step
            a, c0 = _u(r, 2.0, 4.0), 0.7 * float(r.standard_normal())
            terms.append((k, [(a, -a * c0, 1.0)]))
    share_z = _u(r, 0.4, 0.65)
    units = []
    for k, us in terms:
        g = sum(v * np.tanh(a * (P[:, k] - mu[k]) / sd[k] + c) for a, c, v in us)
        wt = math.sqrt(share_z) if k == 0 else math.sqrt((1.0 - share_z) / (p - 1))
        wt *= _sign(r) / max(float(np.std(g)), 1e-9)
        units += [(k, a / sd[k], c - a * mu[k] / sd[k], v * wt) for a, c, v in us]
    h = len(units)
    W, cv, vv = np.zeros((p, h)), np.zeros(h), np.zeros(h)
    for u, (k, a, c, v) in enumerate(units):
        W[k, u], cv[u], vv[u] = a, c, v
    return Mechanism("mlp", p, {"W": W, "c": cv, "v": vv})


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


def _add_sorted(B: _Builder, parents: list[int], mech: Mechanism, noise: Noise) -> int:
    order = sorted(range(len(parents)), key=lambda i: parents[i])
    if order != list(range(len(parents))):
        mech = _permute_inputs(mech, order)
        parents = [parents[i] for i in order]
    return B.add(parents, mech, noise)


def _warp(r: np.random.Generator, prob: float, mild_only: bool) -> Warp:
    if r.uniform() >= prob:
        return Warp()
    kinds, p = (["affine", "sinh"], [0.6, 0.4]) if mild_only else (["affine", "exp", "sinh"], [0.3, 0.35, 0.35])
    kind = kinds[int(r.choice(len(kinds), p=p))]
    if kind == "affine":
        return Warp("affine", _sign(r) * math.exp(_u(r, math.log(0.3), math.log(3.0))), float(2.0 * r.standard_normal()))
    if kind == "exp":
        return Warp("exp", _u(r, 0.25, 0.5))
    return Warp("sinh", _u(r, 0.3, 0.6) if mild_only else _u(r, 0.5, 1.0))


# ------------------------------------------------------------------------------------- build
def _build(r: np.random.Generator, instance_id: str) -> Instance:
    B = _Builder(r)
    for _ in range(_i(r, CFG["n_roots"])):
        B.root()
    for _ in range(_i(r, CFG["n_pre"])):
        B.background(list(range(len(B.nodes))))
    pre_pool = list(range(len(B.nodes)))

    # target
    m_p = min(len(pre_pool), _i(r, CFG["target_parents"]))
    t_par = sorted(int(p) for p in r.choice(pre_pool, size=m_p, replace=False))
    P = B.Z[:, t_par]
    mech_t, tinfo = _target_mechanism(r, P)
    r2_t = _u(r, *CFG["target_r2"])
    mech_t = _standardise(mech_t, P, r2_t)
    target_noise = "gaussian" if r.uniform() < 0.8 else "laplace"
    t = B.add(t_par, mech_t, Noise(target_noise, math.sqrt(1 - r2_t)))
    interaction_nodes = {t_par[i] for i, k, _ in mech_t._pairs} | {t_par[k] for i, k, _ in mech_t._pairs}

    # side co-parents (independent of the target)
    for _ in range(_i(r, CFG["n_side"])):
        B.background(pre_pool)
    co_pool = [j for j in range(len(B.nodes)) if j != t]

    # children with roles
    m_c = _i(r, CFG["n_children"])
    role_w = r.dirichlet(np.array(CFG["role_alpha"]))
    roles = [str(ROLES[int(r.choice(len(ROLES), p=role_w))]) for _ in range(m_c)]
    if "lin" not in roles:
        roles[0] = "lin"
    if "pairco" not in roles:
        roles[-1] = "pairco"
    if "bump" not in roles and r.uniform() < CFG["bump_prob"]:
        swap = [i for i, x in enumerate(roles) if x != "pairco" and (x != "lin" or roles.count("lin") > 1)]
        if swap:
            roles[swap[0]] = "bump"
    children = []
    for role in roles:
        pool = co_pool + children
        if role == "pairco":
            n_co = 2
        elif role in ("lin", "sat", "thr"):
            n_co = int(r.integers(1, 3))
        else:
            n_co = 1 + int(r.uniform() < 0.3)
        co = [int(c) for c in r.choice(pool, size=min(n_co, len(pool)), replace=False)]
        if role == "pairco" and len(co) < 2:
            role = "mod"
        parents = [t] + co
        P = B.Z[:, parents]
        r2_c = _u(r, *CFG["child_r2"])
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
        c = _add_sorted(B, parents, mech, Noise(noise_fam, sd))
        B.roles[c] = role
        children.append(c)
        if role in ("mod", "pairco", "bump"):
            interaction_nodes.add(c)
            interaction_nodes.update(co)

    # non-blanket descendants
    for _ in range(_i(r, CFG["n_desc"])):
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
    warp_prob = _u(r, *CFG["warp_prob"])
    for j in range(d):
        if j != t:
            nodes[j].warp = _warp(r, warp_prob, mild_only=j in blanket or j in interaction_nodes)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": len(t_par), "target_children": len(children),
                      "child_roles": [B.roles[c] for c in children], "warp_prob": warp_prob,
                      "target_r2": r2_t, "target_noise": target_noise, "blanket_size": len(blanket),
                      "blanket_nodes": sorted(int(b) for b in blanket), **tinfo}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def bayes_nonlinearity(inst: Instance, r: np.random.Generator, n: int) -> float:
    """1 - R^2 of a linear fit (weights P(1-P)) of the exact Bayes logit on the raw feature columns."""
    s = inst.sample(n, r)
    P, _ = Oracle(inst).class_probs(s.X)
    p1 = np.clip(P[:, 1], 1e-9, 1 - 1e-9)
    ell = np.log(p1) - np.log1p(-p1)
    wt = p1 * (1 - p1)
    A = np.column_stack([np.ones(n), s.X])
    sw = np.sqrt(wt)
    coef, *_ = np.linalg.lstsq(A * sw[:, None], ell * sw, rcond=None)
    res = ell - A @ coef
    m = np.average(ell, weights=wt)
    return float(np.average(res**2, weights=wt) / np.average((ell - m) ** 2, weights=wt))


def make_instance(key: bytes, instance_id: str, max_attempts: int | None = None) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"); retries use an "attempt<k>" suffix.

    A structure is redrawn if it is unstable or if its Bayes-logit nonlinearity (computed exactly with the
    oracle on rows from the structure stream) falls outside CFG["nonlin_band"].
    """
    last = None
    lo, hi = CFG["nonlin_band"]
    for attempt in range(max_attempts or CFG["max_attempts"]):
        parts = ("instance", instance_id, "structure") + ((f"attempt{attempt}",) if attempt else ())
        try:
            inst = _build(derive_rng(key, *parts), instance_id)
            _stability_check(inst, derive_rng(key, *parts, "check"))
            nl = bayes_nonlinearity(inst, derive_rng(key, *parts, "calib"), CFG["n_calib"])
            if not lo <= nl <= hi:
                raise UnstableInstance(f"Bayes-logit nonlinearity {nl:.3f} outside [{lo}, {hi}]")
        except UnstableInstance as e:
            last = e
            continue
        inst.meta["seed_label"] = "/".join(parts)
        inst.meta["attempt"] = attempt
        inst.meta["stats"]["bayes_nonlin"] = nl
        return inst
    raise UnstableInstance(f"{instance_id}: no stable instance in {max_attempts} attempts ({last})")
