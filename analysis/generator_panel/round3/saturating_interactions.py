"""Design "saturating_interactions" (generator panel round 3; scratch, not part of the repo).

Goal: a Bayes logit whose improvement over the linear starter needs at least two different edits
(pairwise products AND per-feature splines / power transforms). Version 0.4 (the final-run version; the
docstring was updated after the run, the code is byte-identical to saturating_interactions_v04.py below it).

The target's prior mechanism is one `mlp` mechanism (tanh units) over 9-13 Gaussian/Laplace root parents:

- one near-linear dense unit tanh(eps * w.z) / eps over all target parents (the linear starter gets it);
- 2-3 oblique saturating products on an interaction block of 4-5 Gaussian roots: for two unit-norm random
  projections a = u.z and b = v.z on DISJOINT halves of the block, four tanh units
      phi(g (a + b)) - phi(g (a - b)),  phi(s) = tanh(s - h) - tanh(s + h),
  which is 2 * phi''(0) g^2 a b for small g and saturates for large g. g is 0.2-0.4 (mild: nearly bilinear in
  the bulk, saturating in the tails). It has no additive projection and a zero-diagonal bilinear form, so
  splines / power transforms cannot fit it, pairwise products fit its polynomial projection, and trees fit
  it badly because it is oblique. Interaction-block parents get identity / affine warps only;
- 1-2 additive "wiggles": an odd difference of two tanh bumps (centres +-0.8-1.2 sd, half-width 0.5-0.8) on
  a Gaussian root with identity / affine warp: splines and trees fit it, degree-2 polynomials cannot (odd)
  and MLPs fit it poorly at N = 3k;
- variance shares inside f_y: products 0.45-0.55, wiggles 0.18-0.28, the rest the dense unit;
- curved monotone warps (exp a 0.4-0.8 or sinh a 0.6-1.2, probability 0.7) on the dense parents, the
  children's co-parents and distractors (0.3 on children): additive curvature in the observed columns.
Children (3-4) are linear in z_y plus 1-2 co-parents (explaining away: dense oblique evidence that trees fit
badly). 0-1 non-blanket distractor. 15-21 nodes.

Calibration band: a build is accepted only if the holdout R^2 of an additive fit (PowerTransformer +
8-knot splines + ridge) of the exact Bayes logit on 5,000 calibration rows lies in ADD_R2_BAND = [0.70, 0.88];
otherwise it is rebuilt on (..., "structure", "attempt<k>"). This uses the oracle inside the generator.

History: v0.1 axis-aligned pairs, g 0.6-1.4 (probes: boosting the reference 3/3); oblique products with
g 0.4-0.8 (probe: 1/3 multistep, the saturating residual unreachable by every combo); v0.2 g 0.2-0.4
(iteration 1: 4/8); v0.3 larger shares (iteration 2: 5/8); v0.4 adds the band (iteration 3: 6/8).

Exactness: only the repo's Node / Mechanism / Noise / Warp classes; every non-target node is observed;
noise is additive with a known density; warps are monotone and observational; the label is the median
threshold of the continuous z_y, which the children consume. Instance.validate() runs in __post_init__;
the repo generator's stability check and the children's sharpness floor are reused.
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

DESIGN = "saturating_interactions"
DESIGN_VERSION = "0.4"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05
MAX_ATTEMPTS = 10
# calibration: holdout R^2 of an additive fit (power transform + cubic splines + ridge) of the exact Bayes
# logit on the observed columns. Too additive leaves too little headroom for rule 1 (iterations 1-2:
# Spearman -0.81 between this statistic and h/se); the lower bound guards against extreme headroom.
ADD_R2_BAND = (0.70, 0.88)
N_CALIB, N_CALIB_FIT = 5000, 4000

CFG = {
    "n_dense": (4, 6),          # dense linear parents (curved warps likely)
    "n_inter": (4, 5),          # parents of the saturating-product block (identity / affine warps)
    "pair_density": (0.6, 1.0),  # share of pairs in the block that carry a saturating product
    "oblique": True,            # True: products of dense random projections of the block instead of pairs
    "n_oblique": (2, 3),
    "n_wiggle": (1, 2),         # parents carrying an additive wiggle (identity / affine warps)
    "gain": (0.2, 0.4),         # g of the saturating products (pre-activation per unit sd)
    "h": (0.6, 1.2),            # plateau offset of phi
    "wig_gain": (1.5, 2.5),     # steepness of the wiggle steps
    "wig_center": (0.8, 1.2),   # |centre| of the two bumps of a wiggle, in sd
    "wig_halfwidth": (0.5, 0.8),
    "share_int": (0.45, 0.55),  # variance shares inside f_y (rest: dense linear)
    "share_wig": (0.18, 0.28),
    "dense_w": (0.5, 1.0),      # |weights| of the dense unit, per parent sd
    "target_r2": (0.75, 0.90),
    "n_children": (3, 4),
    "n_coparents": (1, 2),
    "child_r2": (0.5, 0.8),
    "n_distract": (0, 1),
    "p_curved_dense": 0.7,      # curved warp probability on dense parents and co-parents
    "p_curved_child": 0.3,
    "exp_a": (0.4, 0.8),
    "sinh_a": (0.6, 1.2),
    "p_laplace_root": 0.25,
    "p_laplace_target": 0.2,
}


class _Builder:
    """Adds nodes in topological order and keeps a pilot sample for standardisation."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.nodes: list[Node] = []
        self.Z: list[np.ndarray] = []

    def root(self, family: str = "gaussian") -> int:
        nz = Noise(family, 1.0)
        self.nodes.append(Node([], None, nz))
        self.Z.append(nz.sample(self.rng, N_PILOT))
        return len(self.nodes) - 1

    def P(self, parents: list[int]) -> np.ndarray:
        return np.column_stack([self.Z[p] for p in parents])

    def add(self, parents: list[int], mech: Mechanism, r2: float, family: str = "gaussian",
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
            nz = Noise(family, math.sqrt(1.0 - r2_j))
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


def _u(r, lo_hi):
    return float(r.uniform(lo_hi[0], lo_hi[1]))


def _ri(r, lo_hi):
    return int(r.integers(lo_hi[0], lo_hi[1] + 1))


def _signed(r, lo, hi, size=None):
    return r.choice([-1.0, 1.0], size=size) * r.uniform(lo, hi, size=size)


def _curved_warp(r) -> Warp:
    if r.uniform() < 0.5:
        return Warp("exp", _u(r, CFG["exp_a"]))
    return Warp("sinh", _u(r, CFG["sinh_a"]))


def _flat_warp(r) -> Warp:
    if r.uniform() < 0.5:
        return Warp()
    a = float(r.choice([-1.0, 1.0]) * math.exp(r.uniform(math.log(0.3), math.log(3.0))))
    return Warp("affine", a, float(2.0 * r.standard_normal()))


def _target_mechanism(r, P: np.ndarray, dense_idx, pairs, wig_idx, shares):
    """Columns of W (p x h), biases c and output weights v for the target's mlp mechanism."""
    p = P.shape[1]
    cols, cs, vs, groups = [], [], [], []

    # dense near-linear unit over all parents
    w = _signed(r, *CFG["dense_w"], size=p)
    eps = 0.15 / float(np.std(P @ w))
    cols.append(eps * w)
    cs.append(0.0)
    vs.append(1.0 / eps)
    groups.append("lin")

    # saturating products
    for a_vec, b_vec, q, g, h in pairs:
        for sgn_k, c, v in ((+1, -h, +1), (+1, +h, -1), (-1, -h, -1), (-1, +h, +1)):
            col = g * (a_vec + sgn_k * b_vec)
            cols.append(col)
            cs.append(c)
            vs.append(q * v)
            groups.append("int")

    # additive wiggles: bump(z - m) - bump(z + m), bump(u) = tanh(s u + s hw) - tanh(s u - s hw)
    for j, m, s, hw, a in wig_idx:
        for centre, sign in ((m, +1.0), (-m, -1.0)):
            for off, v in ((+s * hw, +1.0), (-s * hw, -1.0)):
                col = np.zeros(p)
                col[j] = s
                cols.append(col)
                cs.append(-s * centre + off)
                vs.append(a * sign * v)
                groups.append("wig")

    W = np.column_stack(cols)
    c = np.asarray(cs)
    v = np.asarray(vs)
    groups = np.asarray(groups)
    H = np.tanh(P @ W + c)
    parts = {gname: H[:, groups == gname] @ v[groups == gname] for gname in ("lin", "int", "wig")
             if np.any(groups == gname)}
    # rescale the int and wig groups to the requested variance shares relative to the linear part
    share_lin = 1.0 - sum(shares.values())
    var_lin = parts["lin"].var()
    for gname, share in shares.items():
        if gname in parts and share > 0:
            lam = math.sqrt(share / share_lin * var_lin / parts[gname].var())
            v[groups == gname] *= lam
    return W, c, v, groups


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    b = _Builder(r)

    def root_family():
        return "laplace" if r.uniform() < CFG["p_laplace_root"] else "gaussian"

    dense = [b.root(root_family()) for _ in range(_ri(r, CFG["n_dense"]))]
    inter = [b.root("gaussian") for _ in range(_ri(r, CFG["n_inter"]))]
    wig = [b.root("gaussian") for _ in range(_ri(r, CFG["n_wiggle"]))]
    co = [b.root(root_family()) for _ in range(_ri(r, CFG["n_coparents"]))]
    pa = dense + inter + wig
    pos = {node: i for i, node in enumerate(pa)}

    # saturating products on a random subset of the pairs in the interaction block
    p_all = len(pa)
    block = np.array([pos[j] for j in inter])
    pairs = []
    if CFG["oblique"]:
        # saturating products of two random projections of the block on disjoint halves (unit norm each),
        # so the bilinear form has a zero diagonal and no additive projection
        for _ in range(_ri(r, CFG["n_oblique"])):
            perm = r.permutation(len(block))
            cut = len(block) // 2
            A, B = block[perm[:cut]], block[perm[cut:]]
            a_vec, b_vec = np.zeros(p_all), np.zeros(p_all)
            ua, ub = r.standard_normal(len(A)), r.standard_normal(len(B))
            a_vec[A], b_vec[B] = ua / np.linalg.norm(ua), ub / np.linalg.norm(ub)
            pairs.append((a_vec, b_vec, float(_signed(r, 0.7, 1.3)), _u(r, CFG["gain"]), _u(r, CFG["h"])))
    else:
        all_pairs = [(a, c) for ai, a in enumerate(inter) for c in inter[ai + 1:]]
        n_pairs = max(1, int(round(_u(r, CFG["pair_density"]) * len(all_pairs))))
        chosen = [all_pairs[k] for k in sorted(r.choice(len(all_pairs), size=n_pairs, replace=False))]
        for a, c in chosen:
            a_vec, b_vec = np.zeros(p_all), np.zeros(p_all)
            a_vec[pos[a]], b_vec[pos[c]] = 1.0, 1.0
            pairs.append((a_vec, b_vec, float(r.standard_normal()), _u(r, CFG["gain"]), _u(r, CFG["h"])))
    wig_spec = [(pos[j], _u(r, CFG["wig_center"]), _u(r, CFG["wig_gain"]), _u(r, CFG["wig_halfwidth"]),
                 float(r.choice([-1.0, 1.0]))) for j in wig]
    shares = {"int": _u(r, CFG["share_int"]), "wig": _u(r, CFG["share_wig"])}
    W, c, v, groups = _target_mechanism(r, b.P(pa), [pos[j] for j in dense], pairs, wig_spec, shares)
    t_mech = Mechanism("mlp", len(pa), {"W": W, "c": c, "v": v})
    t_family = "laplace" if r.uniform() < CFG["p_laplace_target"] else "gaussian"
    t = b.add(pa, t_mech, _u(r, CFG["target_r2"]), family=t_family)

    # children: linear in z_y plus 1-2 co-parents (explaining away)
    children = []
    for _ in range(_ri(r, CFG["n_children"])):
        pool = co + dense
        cps = sorted(int(x) for x in r.choice(pool, size=min(int(r.integers(1, 3)), len(pool)), replace=False))
        parents = [t] + cps
        wv = np.concatenate([[float(_signed(r, 0.8, 1.2))], _signed(r, 0.6, 1.2, len(cps))])
        children.append(b.add(parents, Mechanism("linear", len(parents), {"w": wv, "b": 0.0}),
                              _u(r, CFG["child_r2"]), target_input=0))

    # distractors: descendants of non-target nodes outside the blanket
    d_now = len(b.nodes)
    for _ in range(_ri(r, CFG["n_distract"])):
        pool = [j for j in range(len(b.nodes)) if j != t]
        src = sorted(int(x) for x in r.choice(pool, size=int(r.integers(1, 3)), replace=False))
        wv = r.standard_normal(len(src)) / math.sqrt(len(src))
        b.add(src, Mechanism("linear", len(src), {"w": wv, "b": 0.0}), _u(r, (0.3, 0.8)))

    nodes = b.nodes
    d = len(nodes)
    for j in range(d):
        if j == t:
            continue
        if j in dense or j in co or j >= d_now:
            curved = r.uniform() < CFG["p_curved_dense"]
        elif j in children:
            curved = r.uniform() < CFG["p_curved_child"]
        else:  # interaction-block and wiggle parents
            curved = False
        nodes[j].warp = _curved_warp(r) if curved else _flat_warp(r)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "n_dense": len(dense), "n_inter": len(inter), "n_pairs": len(pairs),
                      "n_wiggle": len(wig), "target_parents": len(pa), "target_children": len(children),
                      "coparents": len(co), "distractors": d - d_now,
                      "share_int": round(shares["int"], 3), "share_wig": round(shares["wig"], 3),
                      "gain_med": round(float(np.median([p[3] for p in pairs])), 3),
                      "hidden_units": int(W.shape[1]), "target_noise": t_family,
                      "curved": int(sum(nodes[j].warp.kind in ("exp", "sinh") for j in range(d)))}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def additive_r2(inst: Instance, rng: np.random.Generator) -> float:
    """Holdout R^2 of PowerTransformer + SplineTransformer(8) + Ridge fitted to the exact Bayes logit."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PowerTransformer, SplineTransformer

    s = inst.sample(N_CALIB, rng)
    P, _ = Oracle(inst).class_probs(s.X)
    p1 = np.clip(P[:, 1], 1e-6, 1 - 1e-6)
    lg = np.log(p1 / (1 - p1))
    m = make_pipeline(PowerTransformer(), SplineTransformer(n_knots=8), Ridge(alpha=1e-2))
    m.fit(s.X[:N_CALIB_FIT], lg[:N_CALIB_FIT])
    res = lg[N_CALIB_FIT:] - m.predict(s.X[N_CALIB_FIT:])
    return float(1.0 - res.var() / lg[N_CALIB_FIT:].var())


def make_instance(key: bytes, instance_id: str) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"). Unstable builds, and builds whose
    Bayes-logit additive R^2 is outside ADD_R2_BAND, retry on (..., "structure", "attempt<k>") as
    bottomless.generator.generate does for unstable ones. If no attempt is in the band, the stable attempt
    closest to it is returned (meta["in_band"] False)."""
    last = None
    best = None  # (distance to band, instance)
    lo, hi = ADD_R2_BAND
    for attempt in range(MAX_ATTEMPTS):
        parts = ("instance", instance_id, "structure") + ((f"attempt{attempt}",) if attempt else ())
        try:
            inst = _build(derive_rng(key, *parts), instance_id)
            _stability_check(inst, derive_rng(key, *parts, "check"))
        except UnstableInstance as e:
            last = e
            continue
        r2 = additive_r2(inst, derive_rng(key, *parts, "calib"))
        inst.meta["seed_label"] = "/".join(parts)
        inst.meta["attempt"] = attempt
        inst.meta["stats"]["calib_add_r2"] = round(r2, 4)
        dist = max(lo - r2, r2 - hi, 0.0)
        inst.meta["in_band"] = dist == 0.0
        if dist == 0.0:
            return inst
        if best is None or dist < best[0]:
            best = (dist, inst)
    if best is None:
        raise UnstableInstance(f"{instance_id}: no stable instance in {MAX_ATTEMPTS} attempts ({last})")
    return best[1]
