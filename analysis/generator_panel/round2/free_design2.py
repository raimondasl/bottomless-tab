"""free_design2: a "triangle" SCM whose Bayes logit has three parts, each fitted badly by a different
model family, so that only a combined model (splines + pairwise interactions) reaches the reference
(scratch design for generator option B, round 2; not part of the repo).

Evidence behind it (round 1 and this design's iterations, all exploratory):
- an additive (GAM-like) Bayes logit lets one spline edit close ~100% of the headroom (round 1);
- pairwise products in the prior make splines useless, but a ReLU MLP then fits linear + quadratic
  logits about as well as an explicit pairs basis (closures 0.75-1.0) at any width, rank or noise level
  tried (iterations 1-3 of this design);
- MLPs fit additive bumps poorly (round-1 additive_smooth: MLP family closures 0.16-0.64);
- the reference's generic all-pairs combo only pays off with few features (~9-14): with ~18-20
  features the true pairs gain 20-35% of headroom but the generic combo gains nothing;
- products placed in a child's co-parent term ("explaining away") leak to additive models, which learn
  a saturating transform of the child column, so the products live in the prior here;
- quadratic forms put their variance in the tails, where |logit| is large and errors cost little, so
  shares are calibrated on boundary-weighted variance, not raw variance;
- sharper bumps hurt the MLP more (spectral bias), but past ~6-knot resolution they also hurt the
  reference combo and favour trees, so the bump sharpness is intermediate.

The Bayes logit is built from
  dense linear signal   over 5-8 parents and the children        trees fit it badly at N = 3k
  pairwise products     dense random quadratic form over 4-6      additive models (splines) cannot
                        target parents (prior mechanism)
  additive bumps/dips   on co-parents of 1-2 informative          MLPs fit them badly
                        "bump children"
plus 1-2 isolated distractor roots and one non-blanket proxy (12-17 nodes in practice).

Mechanisms:
- target prior f_y: `product` mechanism = dense linear over all parents + a random quadratic form
  (zero diagonal, density 0.6-1) over a subset S of Gaussian root parents, carrying a drawn share
  0.35-0.55 of f_y's variance;
- bump children: block-sparse `mlp` mechanism: a near-linear unit tanh(0.1 z_y)/0.1, near-linear units
  on non-bumped co-parents and near-symmetric bumps/dips (difference of two tanh steps) on 1-2
  co-parents that have no linear term. The likelihood puts -(alpha/sd^2) bump(co) into the posterior
  mean: an additive, almost purely non-monotone term in the logit;
- one linear child with 1-2 co-parents (explaining away: dense oblique linear evidence);
- calibration: the bump amplitude is set in closed form (the bumps cancel out of the posterior score,
  so the weights do not depend on it) so that bumps carry a drawn share B in [0.45, 0.65] of the
  boundary-weighted (p(1-p)) non-linear variance of the Gaussian-posterior score; structures whose
  required rescaling is outside [0.2, 2] are redrawn on the next "attempt<k>" stream.

Warps: S parents, bump co-parents and bump children get identity/affine warps only (so the reference's
pairs and uniform-knot splines see the true shapes); other Gaussian-latent columns may get mild
exp/sinh warps.

Exactness: every non-target node is observed, noise is additive with a known density, warps are
monotone and observational, the label thresholds the continuous z_y at its median and children consume
z_y. Mechanisms are the repo's Mechanism kinds; scaling constants are stored in the card.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import UnstableInstance, _forward_target, _max_slope, _stability_check
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "free_design2"
DESIGN_VERSION = "8"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05
LIN_GAIN = 0.1  # tanh(0.1 z) / 0.1 is linear to within 3% over |z| <= 3

# knobs (module-level so experiments can override them)
M_P = (5, 8)  # target parents
S_SIZE = (4, 6)  # parents in the quadratic form
TARGET_R2 = (0.70, 0.88)
BUMP_SHARE = (0.45, 0.65)  # boundary-weighted share of the non-linear variance carried by bumps
N_BUMP_CHILDREN = (1, 2)
BUMP_CHILD_R2 = (0.60, 0.85)
QUAD_SHARE = (0.35, 0.55)  # share of the prior mean variance in the quadratic form
NU_RANGE = (0.2, 2.0)  # allowed bump rescaling (else redraw)
N_ISOLATED = (1, 2)  # distractor roots (no children)
N_PROXIES = (1, 1)  # distractor descendants outside the Markov blanket
STRICT_BUDGET = True  # experiments may disable the redraw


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


def _residual(f: np.ndarray, P: np.ndarray) -> np.ndarray:
    """f minus its best linear fit on the columns of P (plus intercept)."""
    A = np.column_stack([P, np.ones(P.shape[0])])
    coef, *_ = np.linalg.lstsq(A, f, rcond=None)
    return f - A @ coef


def _wvar(x: np.ndarray, w: np.ndarray) -> float:
    m = np.average(x, weights=w)
    return float(np.average((x - m) ** 2, weights=w))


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

    def root(self, probs: tuple = (0.7, 0.2, 0.1)) -> int:
        fam = ["gaussian", "laplace", "student_t"][int(self.r.choice(3, p=list(probs)))]
        nu = _u(self.r, 6.0, 12.0) if fam == "student_t" else None
        return self.add([], None, Noise(fam, 1.0, nu))

    def background(self, pool: list[int], max_par: int = 2) -> int:
        k = _i(self.r, 1, min(max_par, len(pool)))
        parents = sorted(int(p) for p in self.r.choice(pool, size=k, replace=False))
        kind = ["linear", "tanh"][int(self.r.choice(2, p=[0.6, 0.4]))]
        g = _u(self.r, 1.0, 2.0)
        w = self.r.standard_normal(k) / math.sqrt(k)
        params = {"w": w * (g if kind == "tanh" else 1.0),
                  "b": float(0.3 * self.r.standard_normal()) if kind == "tanh" else 0.0}
        r2 = _u(self.r, 0.4, 0.8)
        mech = _standardise(Mechanism(kind, k, params), self.Z[:, parents], r2)
        return self.add(parents, mech, Noise("gaussian", math.sqrt(1 - r2)))


def _bump_units(r: np.random.Generator) -> list[tuple[float, float, float]]:
    """(input weight, bias, output weight) of a smooth bump (s=+1) or dip (s=-1) on a standardised input."""
    a = _u(r, 1.5, 2.5)
    centre = float(np.clip(0.2 * r.standard_normal(), -0.3, 0.3))  # near-symmetric: little linear signal
    half = _u(r, 0.55, 1.0)
    s = _sign(r)
    return [(a, -a * (centre - half), s), (a, -a * (centre + half), -s)]


def _mlp_from_terms(p: int, terms: list[tuple[int, float, float, float]]) -> Mechanism:
    """terms: (input index, w, c, v) hidden units; W is block-sparse, so f is a sum of 1-D functions."""
    W = np.zeros((p, len(terms)))
    c, v = np.zeros(len(terms)), np.zeros(len(terms))
    for h, (k, w, cc, vv) in enumerate(terms):
        W[k, h], c[h], v[h] = w, cc, vv
    return Mechanism("mlp", p, {"W": W, "c": c, "v": v})


def _bump_child(r: np.random.Generator, P: np.ndarray) -> tuple[Mechanism, dict]:
    """Column 0 of P is z_y, the rest are co-parents: near-linear in z_y and the co-parents, plus 1-2
    co-parent bumps, with variance shares phi_z (z_y), phi_b (bumps) and the rest linear co-parents."""
    p = P.shape[1]
    co = list(range(1, p))
    n_b = min(len(co), _i(r, 1, 2))
    bumped = [int(v) for v in r.choice(co, size=n_b, replace=False)]
    phi_z, phi_b = _u(r, 0.35, 0.50), _u(r, 0.40, 0.55)
    phi_l = max(0.05, 1.0 - phi_z - phi_b)
    # bumped co-parents enter only through their (near-symmetric) bump: almost no linear signal
    lin_co = [(k, LIN_GAIN, 0.0, _sign(r) * _u(r, 0.5, 1.0) / LIN_GAIN) for k in co if k not in bumped]
    bumps = []
    for k in bumped:
        amp = _u(r, 0.7, 1.3)
        bumps += [(k, w, c, v * amp) for w, c, v in _bump_units(r)]
    vz = float(np.var(_mlp_from_terms(p, [(0, LIN_GAIN, 0.0, 1.0 / LIN_GAIN)]).raw(P)))
    vb = float(np.var(_mlp_from_terms(p, bumps).raw(P)))
    a = _sign(r) * math.sqrt(phi_z / vz)
    if lin_co:
        cl = math.sqrt(phi_l / float(np.var(_mlp_from_terms(p, lin_co).raw(P))))
    else:
        cl, phi_b = 0.0, 1.0 - phi_z
    cb = math.sqrt(phi_b / vb)
    terms = [(0, LIN_GAIN, 0.0, a / LIN_GAIN)] + [(k, w, c, v * cl) for k, w, c, v in lin_co] + \
            [(k, w, c, v * cb) for k, w, c, v in bumps]
    return _mlp_from_terms(p, terms), {"phi_z": round(phi_z, 3), "phi_b": round(phi_b, 3), "n_bumps": n_b,
                                       "z_weight": a, "bump_terms": [(k, w, c, v * cb) for k, w, c, v in bumps]}


def _permute_inputs(mech: Mechanism, order: list[int]) -> Mechanism:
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


def _add_sorted(B: _Builder, parents: list[int], mech: Mechanism, noise: Noise) -> tuple[int, Mechanism]:
    order = sorted(range(len(parents)), key=lambda i: parents[i])
    if order != list(range(len(parents))):
        mech = _permute_inputs(mech, order)
        parents = [parents[i] for i in order]
    return B.add(parents, mech, noise), mech


def _child(B: _Builder, make, parents: list[int], r2: float, noise_fam: str):
    """Standardise a child mechanism (column 0 = z_y), backing off r2 if the sharpness floor is unmet.
    Returns the node, the mechanism in the unsorted input order [z_y, co...], the noise sd and info."""
    P = B.Z[:, parents]
    for shrink in (1.0, 0.8, 0.6):
        r2_j = r2 * shrink
        mech, info = make(P)
        mech = _standardise(mech, P, r2_j)
        sd = math.sqrt(1 - r2_j)
        slope = _max_slope(mech, P, 0)
        if slope > 0 and sd / slope < SHARPNESS_FLOOR:
            continue
        c, _ = _add_sorted(B, parents, mech, Noise(noise_fam, sd))
        return c, mech, sd, info
    raise UnstableInstance("child sharpness floor unmet")


def _warp(r: np.random.Generator, allow_nonlinear: bool) -> Warp:
    if allow_nonlinear and r.uniform() < 0.6:
        if r.uniform() < 0.5:
            return Warp("exp", _u(r, 0.25, 0.4))
        return Warp("sinh", _u(r, 0.5, 0.9))
    return Warp("affine", _sign(r) * math.exp(_u(r, math.log(0.3), math.log(3.0))), float(2.0 * r.standard_normal()))


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    B = _Builder(r)
    # 1. target parents (mostly independent roots) and side roots for the bump children
    m_p = _i(r, *M_P)
    n_bg = _i(r, 0, min(1, m_p - 4))
    par_roots = [B.root((0.75, 0.25, 0.0)) for _ in range(m_p - n_bg)]
    side_roots = [B.root((0.85, 0.15, 0.0)) for _ in range(_i(r, 1, 3))]
    bgs = [B.background(par_roots + side_roots) for _ in range(n_bg)]
    t_par = sorted(par_roots + bgs)
    P = B.Z[:, t_par]
    gauss = [j for j in par_roots if B.nodes[j].noise.family == "gaussian"]
    pool_s = gauss if len(gauss) >= 3 else par_roots
    S = sorted(int(j) for j in r.choice(pool_s, size=min(_i(r, *S_SIZE), len(pool_s)), replace=False))

    # 2. target prior: dense linear + a random quadratic form (zero diagonal) over S
    p = len(t_par)
    w = np.array([_sign(r) * _u(r, 0.5, 1.0) for _ in range(p)])
    dens = _u(r, 0.6, 1.0)
    si = [t_par.index(j) for j in S]
    pairs0 = [(min(a, b), max(a, b), float(r.standard_normal())) for x, a in enumerate(si) for b in si[x + 1:]
              if r.uniform() < dens]
    if len(pairs0) < 2:
        pairs0 = [(min(si[0], si[1]), max(si[0], si[1]), 1.0), (min(si[1], si[2]), max(si[1], si[2]), -1.0)]
    lin_raw = P @ w
    cross_raw = sum(q * P[:, i] * P[:, k] for i, k, q in pairs0)
    c0 = math.sqrt(float(np.var(lin_raw)) / float(np.var(cross_raw)))  # cross_n has the linear part's variance
    cross_res = _residual(c0 * cross_raw, P)
    r2_t = _u(r, *TARGET_R2)
    target_noise = "gaussian" if r.uniform() < 0.85 else "laplace"
    sd_t = math.sqrt(1 - r2_t)

    def target_mech(kappa: float) -> Mechanism:
        pairs = [(i, k, q * c0 * kappa) for i, k, q in pairs0]
        return _standardise(Mechanism("product", p, {"w": w.copy(), "b": 0.0, "pairs": pairs}), P, r2_t)

    rho_q = _u(r, *QUAD_SHARE)  # share of f_y's variance in the quadratic form (cross_n has unit ratio)
    kappa = math.sqrt(rho_q / (1.0 - rho_q))
    t = B.add(t_par, target_mech(kappa), Noise(target_noise, sd_t))

    # 3. children: bump children (additive bumps on co-parents) + one linear child
    special = set(S)
    bump_pool = side_roots + [j for j in par_roots if j not in S]
    n_bc = _i(r, *N_BUMP_CHILDREN)
    kids = []  # (node, mech in [z, co...] order, sd, kind, info, parents in [z, co...] order)
    for _ in range(n_bc):
        co = [int(c) for c in r.choice(bump_pool, size=min(_i(r, 1, 3), len(bump_pool)), replace=False)]
        c, mech, sd, info = _child(B, lambda P_: _bump_child(r, P_), [t] + co, _u(r, *BUMP_CHILD_R2), "gaussian")
        kids.append((c, mech, sd, "bump", info, [t] + co))
        special.update(co)
        special.add(c)
    lin_pool = [j for j in range(len(B.nodes)) if j != t and j not in {k[0] for k in kids}]
    co = [int(c) for c in r.choice(lin_pool, size=_i(r, 1, 2), replace=False)]

    def make_lin(P_, n=len(co)):
        wl = np.array([_sign(r) * _u(r, 0.6, 1.2)] + [_sign(r) * _u(r, 0.5, 1.2) for _ in range(n)])
        return Mechanism("linear", len(wl), {"w": wl, "b": 0.0}), {}

    fam = "gaussian" if r.uniform() < 0.8 else "laplace"
    c, mech, sd, _ = _child(B, make_lin, [t] + co, _u(r, 0.5, 0.75), fam)
    kids.append((c, mech, sd, "lin", {}, [t] + co))

    # 4. calibrate the quadratic form's amplitude on the boundary-weighted variance of the posterior score
    prec = 1.0 / sd_t**2
    bump_u = np.zeros(N_PILOT)
    terms = []
    for c, mech, sd, kind, info, par in kids:
        Pc = B.Z[:, par]
        if kind == "bump":
            alpha = mech.scale * info["z_weight"]  # near-linear unit: slope a at z = 0
            bumps = _mlp_from_terms(len(par), info["bump_terms"]).raw(Pc)
            bump_u += -(alpha / sd**2) * mech.scale * _residual(bumps, Pc[:, 1:])
        else:
            alpha = mech.scale * float(mech.params["w"][0])
        prec += alpha**2 / sd**2
        terms.append((alpha, sd, B.Z[:, c] - mech(Pc), Pc[:, 0]))
    s = 1.0 / math.sqrt(prec)
    bump_u *= s
    share = _u(r, *BUMP_SHARE)
    # Gaussian-posterior score u on the pilot; the bumps cancel out of x_c - g_c(co), so the weights
    # p(1-p) do not depend on the bump scale and the scale nu has a closed form.
    mech_t = B.nodes[t].mechanism
    f = mech_t(P)
    z = B.Z[:, t]
    mu = s**2 * (f / sd_t**2 + sum(a * (a * zz + e) / sd**2 for a, sd, e, zz in terms))
    u = (mu - np.median(z)) / s
    pp = ndtr(u)
    wts = pp * (1.0 - pp)
    cross_u = s / sd_t**2 * mech_t.scale * kappa * cross_res
    vb_w, vc_w = _wvar(bump_u, wts), _wvar(cross_u, wts)
    nu = math.sqrt(share / (1.0 - share) * vc_w / vb_w)
    if STRICT_BUDGET and not (NU_RANGE[0] <= nu <= NU_RANGE[1]):
        raise UnstableInstance(f"bump scale out of range (nu={nu:.2f})")
    for c, mech, sd, kind, info, par in kids:
        if kind != "bump":
            continue
        node = B.nodes[c]
        nb = len(info["bump_terms"])
        v = np.asarray(node.mechanism.params["v"], dtype=float).copy()
        v[-nb:] *= nu
        params = {**node.mechanism.params, "v": v}
        new = Mechanism("mlp", node.mechanism.n_inputs, params, 0.0, node.mechanism.scale)
        new.shift = float(np.mean(new.raw(B.Z[:, node.parents])))
        node.mechanism = new
    v_b = float(np.var(bump_u)) * nu**2
    achieved = vb_w * nu**2 / (vb_w * nu**2 + vc_w)
    vc_u = float(np.var(cross_u))

    # 5. distractors: 2-3 isolated roots and 1-2 non-blanket proxies of children or side roots
    n_iso = _i(r, *N_ISOLATED)
    for _ in range(n_iso):
        B.root()
    n_desc = _i(r, *N_PROXIES)
    for _ in range(n_desc):
        first = int(r.choice([k[0] for k in kids] + side_roots))
        r2_d = _u(r, 0.4, 0.8)
        mech = _standardise(Mechanism("linear", 1, {"w": np.array([1.0]), "b": 0.0}), B.Z[:, [first]], r2_d)
        B.add([first], mech, Noise("gaussian", math.sqrt(1 - r2_d)))

    nodes = B.nodes
    d = len(nodes)
    warp_prob = _u(r, 0.3, 0.6)
    for j in range(d):
        if j == t or r.uniform() >= warp_prob:
            continue
        heavy = nodes[j].noise.family != "gaussian" and not nodes[j].parents
        nodes[j].warp = _warp(r, allow_nonlinear=j not in special and not heavy)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": p, "n_quad_parents": len(S), "n_quad_pairs": len(pairs0),
                      "n_bump_children": n_bc, "target_children": n_bc + 1, "n_distractors": n_iso + n_desc,
                      "bump_share_target": round(share, 3), "bump_share_achieved": round(achieved, 3),
                      "quad_kappa": round(kappa, 4), "quad_share_f": round(rho_q, 3), "bump_nu": round(nu, 3), "u_var_bump": round(v_b, 3), "u_var_quad": round(vc_u, 3),
                      "target_r2": round(r2_t, 3), "target_noise": target_noise, "warp_prob": round(warp_prob, 3),
                      "posterior_sd": round(s, 4), "prior_precision_share": round((1 / sd_t**2) / prec, 3),
                      "bump_children": [{k: v for k, v in kd[4].items() if k in ("phi_z", "phi_b", "n_bumps")}
                                        for kd in kids if kd[3] == "bump"]}}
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
