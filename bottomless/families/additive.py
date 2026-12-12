# Library family bottomless.families.additive: ported from analysis/generator_panel/round1/additive_smooth.py on 2026-10-02
# (researcher decision: mixed pool). Code unchanged except the helper import (families/_common.py).
"""Design "additive_smooth": a GAM-like Bayes logit (scratch design for the M0 option-B generator redesign).

Structure (every instance draws its own sizes, shapes, weights and noise):
- pre-target block: roots plus "upstream" nodes (linear/tanh of 1-2 earlier nodes) that correlate features;
- target y: several parents (5-9). Its mechanism is a SUM of one-dimensional smooth terms, one per parent:
  near-linear, saturating (tanh), bump/dip (difference of tanh), linear-plus-saturating, or (product family)
  quadratic. A sampled share rho of the target's signal variance is curvature that no linear model sees;
- children of y (2-5): linear (or mildly saturating) in z_y plus additive smooth terms in 0-3 co-parents,
  so the Bayes logit also carries additive curvature in the co-parents; child noise is sometimes Laplace or
  Student-t, which bends the evidence from x_c into a bounded, nonlinear function;
- downstream decoys: nodes after y that depend on children but not on y (outside the blanket);
- monotone warps (affine, sinh or exp) on about a third of the features;
- the Markov blanket has at least 10 features (structures with fewer are redrawn).

Exactness: only existing Mechanism kinds ("mlp" with a block-sparse W gives additive tanh terms, "product"
with diagonal pairs gives additive quadratics), additive known-density noise, observational monotone warps,
the label is the median threshold of the continuous z_y, and children consume z_y.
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

DESIGN = "additive_smooth"
DESIGN_VERSION = "0.4.0"
N_PILOT = 50_000
SHARPNESS_FLOOR = 0.05

CFG = {
    "n_pre": (7, 14),             # nodes before the target
    "root_prob": 0.5,             # chance a pre-target node (after node 0) is a root
    "target_parents": (5, 9),
    "target_r2": (0.75, 0.92),
    "rho": (0.45, 0.75),          # curvature share of the target's signal variance
    "n_children": (2, 5),
    "min_blanket": 10,            # retry (new attempt stream) if the Markov blanket is smaller
    "child_r2": (0.5, 0.85),
    "child_target_share": (0.4, 0.85),  # share of a child's signal variance carried by z_y
    "child_coparents": (0, 3),
    "n_down": (0, 4),
    "upstream_r2": (0.2, 0.7),
    "warp_prob": 0.35,
    "target_laplace_prob": 0.2,
    "child_noise": {"gaussian": 0.7, "laplace": 0.15, "student_t": 0.15},
    "product_prob": 0.35,         # additive-quadratic (product) instead of additive-tanh (mlp)
}


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def _i(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


# ------------------------------------------------------------------------------------- 1-D shapes
LIN_GAIN = 0.1  # tanh(0.1 z) / 0.1 is linear to within 3% over |z| <= 3


def _shape_units(rng, kind: str) -> list[tuple[float, float, float]]:
    """Hidden units (input weight, bias, output weight) of one smooth 1-D shape on a standardised input."""
    if kind == "lin":
        return [(LIN_GAIN, 0.0, 1.0 / LIN_GAIN)]
    if kind == "sat":
        a, c0 = rng.uniform(1.2, 3.0), 0.7 * rng.standard_normal()
        return [(a, -a * c0, 1.0)]
    if kind == "bump":  # bump (s = +1) or dip (s = -1) between two smooth steps
        a, centre, half = rng.uniform(1.0, 2.5), 0.6 * rng.standard_normal(), rng.uniform(0.5, 1.2)
        s = float(rng.choice([-1.0, 1.0]))
        return [(a, -a * (centre - half), s), (a, -a * (centre + half), -s)]
    if kind == "linsat":  # slope change: linear plus a saturating step
        a, c0 = rng.uniform(1.5, 3.0), 0.6 * rng.standard_normal()
        beta = float(rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0]))
        return [(LIN_GAIN, 0.0, 1.0 / LIN_GAIN), (a, -a * c0, beta)]
    raise ValueError(kind)


def _units_eval(units, z):
    return sum(v * np.tanh(w * z + c) for w, c, v in units)


def _additive_mlp(p: int, terms: list[tuple[int, list, float]]) -> Mechanism:
    """terms: (input index, units, weight). W is block-sparse, so f is a sum of 1-D functions."""
    cols = [(k, w, c, v * wt) for k, units, wt in terms for (w, c, v) in units]
    h = len(cols)
    W = np.zeros((p, h))
    cvec, vvec = np.zeros(h), np.zeros(h)
    for col, (k, w, c, v) in enumerate(cols):
        W[k, col], cvec[col], vvec[col] = w, c, v
    return Mechanism("mlp", p, {"W": W, "c": cvec, "v": vvec})


def _std(x):
    s = float(np.std(x))
    return s if s > 1e-9 else 1.0


def _curvature_share(f: np.ndarray, P: np.ndarray) -> float:
    """1 - R^2 of the best linear fit of f on its inputs (latent scale)."""
    A = np.column_stack([P, np.ones(P.shape[0])])
    coef, *_ = np.linalg.lstsq(A, f, rcond=None)
    return float(np.var(f - A @ coef) / np.var(f))


def _solve_lambda(lin: np.ndarray, nonlin: np.ndarray, P: np.ndarray, rho: float) -> float:
    """Scale of the nonlinear block so the curvature share of lin + lam * nonlin is about rho."""
    best, best_gap = 1.0, np.inf
    for lam in np.exp(np.linspace(math.log(0.05), math.log(20.0), 61)):
        gap = abs(_curvature_share(lin + lam * nonlin, P) - rho)
        if gap < best_gap:
            best, best_gap = float(lam), gap
    return best


# ------------------------------------------------------------------------------------- mechanisms
def _target_mechanism(rng, P: np.ndarray, rho: float) -> tuple[Mechanism, dict]:
    p = P.shape[1]
    Ps = (P - P.mean(axis=0)) / P.std(axis=0)
    family = "product" if rng.uniform() < CFG["product_prob"] else "mlp"
    # at least two curved and two linear-containing terms
    n_nl = int(rng.integers(2, max(3, p - 1)))
    nl_idx = set(int(k) for k in rng.choice(p, size=n_nl, replace=False))
    weights = np.exp(0.35 * rng.standard_normal(p)) * rng.choice([-1.0, 1.0], size=p)
    info = {"family": family, "n_curved": n_nl, "shapes": []}
    if family == "product":
        lin_w = weights.copy()
        lin_w[list(nl_idx)] *= rng.uniform(0.0, 0.8, size=len(nl_idx))  # curved inputs keep a weaker slope
        q = np.zeros(p)
        for k in nl_idx:
            q[k] = rng.uniform(0.5, 1.5) * rng.choice([-1.0, 1.0])
        lin = Ps @ lin_w
        nonlin = sum(q[k] * (Ps[:, k] ** 2 - 1.0) for k in nl_idx)
        lam = _solve_lambda(lin, nonlin, P, rho)
        # raw f in latent units: w . z + sum q z^2, with standardisation folded into w and q
        mu, sd = P.mean(axis=0), P.std(axis=0)
        w = lin_w / sd
        pairs = []
        for k in sorted(nl_idx):
            qq = lam * q[k] / sd[k] ** 2
            w[k] += -2.0 * qq * mu[k]
            pairs.append((k, k, float(qq)))
            info["shapes"].append("quad")
        mech = Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs})
        info["lambda"] = lam
        return mech, info
    terms_lin, terms_nl = [], []
    first_nl = min(nl_idx)
    for k in range(p):
        if k == first_nl:
            kind = "bump"  # every additive-tanh target has at least one non-monotone term
        elif k in nl_idx:
            kind = str(rng.choice(["sat", "bump", "linsat", "bump"]))
        else:
            kind = "lin"
        units = _shape_units(rng, kind)
        # express units on the latent scale: w (z - mu)/sd + c  ->  (w/sd) z + (c - w mu/sd)
        mu, sd = float(P[:, k].mean()), float(P[:, k].std())
        units = [(w / sd, c - w * mu / sd, v) for w, c, v in units]
        g = _units_eval(units, P[:, k])
        units = [(w, c, v / _std(g)) for w, c, v in units]
        (terms_nl if k in nl_idx else terms_lin).append((k, units, float(weights[k])))
        info["shapes"].append(kind)
    ev = lambda terms: sum(wt * _units_eval(u, P[:, k]) for k, u, wt in terms) if terms else np.zeros(P.shape[0])
    lam = _solve_lambda(ev(terms_lin), ev(terms_nl), P, rho)
    mech = _additive_mlp(p, terms_lin + [(k, u, wt * lam) for k, u, wt in terms_nl])
    info["lambda"] = lam
    return mech, info


def _child_mechanism(rng, P: np.ndarray, j_t: int, share: float) -> tuple[Mechanism, dict]:
    """Linear (or mildly saturating) in z_y at input j_t, additive smooth in the co-parents."""
    p = P.shape[1]
    co = [k for k in range(p) if k != j_t]
    family = "product" if (co and rng.uniform() < CFG["product_prob"]) else "mlp"
    mu, sd = P.mean(axis=0), P.std(axis=0)
    co_w = np.exp(0.35 * rng.standard_normal(len(co))) if co else np.zeros(0)
    co_w = co_w / math.sqrt(float((co_w**2).sum())) if co else co_w
    sign_t = float(rng.choice([-1.0, 1.0]))
    a_t = math.sqrt(share)
    a_co = math.sqrt(1.0 - share) if co else 0.0
    info = {"family": family, "target_shape": "lin", "co_shapes": []}
    if family == "product":
        w = np.zeros(p)
        w[j_t] = sign_t * a_t / sd[j_t]
        pairs = []
        for idx, k in enumerate(co):
            lin_part = rng.uniform(0.0, 0.7)
            sgn = float(rng.choice([-1.0, 1.0]))
            # standardised: lin_part * zs + (1 - lin_part) * (zs^2 - 1) / sqrt(2)
            wq = a_co * co_w[idx] * (1.0 - lin_part) / math.sqrt(2.0)
            qq = sgn * wq / sd[k] ** 2
            w[k] = sgn * a_co * co_w[idx] * lin_part / sd[k] - 2.0 * qq * mu[k]
            pairs.append((k, k, float(qq)))
            info["co_shapes"].append("quad")
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs}), info
    terms = []
    t_kind = "sat_mild" if rng.uniform() < 0.25 else "lin"
    if t_kind == "lin":
        units = _shape_units(rng, "lin")
    else:
        a, c0 = rng.uniform(0.6, 1.2), 0.5 * rng.standard_normal()
        units = [(a, -a * c0, 1.0)]
    info["target_shape"] = t_kind
    units = [(w / sd[j_t], c - w * mu[j_t] / sd[j_t], v) for w, c, v in units]
    g = _units_eval(units, P[:, j_t])
    terms.append((j_t, [(w, c, v / _std(g)) for w, c, v in units], sign_t * a_t))
    for idx, k in enumerate(co):
        kind = str(rng.choice(["lin", "sat", "bump", "linsat"], p=[0.25, 0.25, 0.3, 0.2]))
        units = _shape_units(rng, kind)
        units = [(w / sd[k], c - w * mu[k] / sd[k], v) for w, c, v in units]
        g = _units_eval(units, P[:, k])
        terms.append((k, [(w, c, v / _std(g)) for w, c, v in units],
                      float(rng.choice([-1.0, 1.0])) * a_co * float(co_w[idx])))
        info["co_shapes"].append(kind)
    return _additive_mlp(p, terms), info


def _upstream_mechanism(rng, p: int) -> Mechanism:
    w = rng.standard_normal(p) / math.sqrt(p)
    if rng.uniform() < 0.5:
        return Mechanism("linear", p, {"w": w, "b": 0.0})
    return Mechanism("tanh", p, {"w": rng.uniform(0.8, 1.8) * w, "b": float(0.4 * rng.standard_normal())})


def _noise(rng, family: str, sd: float) -> Noise:
    return Noise(family, sd, float(rng.uniform(5.0, 12.0)) if family == "student_t" else None)


def _warp(rng) -> Warp:
    if rng.uniform() >= CFG["warp_prob"]:
        return Warp()
    kind = str(rng.choice(["affine", "sinh", "exp"], p=[0.3, 0.3, 0.4]))
    if kind == "affine":
        a = float(rng.choice([-1.0, 1.0]) * math.exp(rng.uniform(math.log(0.2), math.log(5.0))))
        return Warp("affine", a, float(3.0 * rng.standard_normal()))
    if kind == "exp":
        return Warp("exp", float(rng.uniform(0.3, 0.6)))
    return Warp("sinh", float(rng.uniform(0.5, 1.0)))


def _finish(mech: Mechanism, P: np.ndarray, r2: float) -> Mechanism:
    raw = mech.raw(P)
    sd = float(np.std(raw))
    if not (sd > 1e-3 and np.all(np.isfinite(raw))):
        raise UnstableInstance("degenerate mechanism output")
    mech.shift = float(np.mean(raw))
    mech.scale = math.sqrt(r2) / sd
    return mech


# ------------------------------------------------------------------------------------- build
def _build(rng: np.random.Generator, instance_id: str) -> Instance:
    n_pre = _i(rng, CFG["n_pre"])
    n_ch = _i(rng, CFG["n_children"])
    n_down = _i(rng, CFG["n_down"])
    t = n_pre
    d = n_pre + 1 + n_ch + n_down
    Z = np.empty((N_PILOT, d))
    nodes: list[Node] = []
    info: dict = {}

    # pre-target block
    for j in range(n_pre):
        if j == 0 or rng.uniform() < CFG["root_prob"]:
            fam = str(rng.choice(["gaussian", "gaussian", "laplace", "student_t"]))
            noise = _noise(rng, fam, 1.0)
            nodes.append(Node([], None, noise))
            Z[:, j] = noise.sample(rng, N_PILOT)
            continue
        k = min(j, _i(rng, (1, 2)))
        par = sorted(int(x) for x in rng.choice(j, size=k, replace=False))
        r2 = _u(rng, CFG["upstream_r2"])
        mech = _finish(_upstream_mechanism(rng, k), Z[:, par], r2)
        noise = _noise(rng, "gaussian", math.sqrt(1.0 - r2))
        nodes.append(Node(par, mech, noise))
        Z[:, j] = mech(Z[:, par]) + noise.sample(rng, N_PILOT)

    # target
    k_p = min(n_pre, _i(rng, CFG["target_parents"]))
    t_par = sorted(int(x) for x in rng.choice(n_pre, size=k_p, replace=False))
    rho = _u(rng, CFG["rho"])
    mech, tinfo = _target_mechanism(rng, Z[:, t_par], rho)
    r2_t = _u(rng, CFG["target_r2"])
    mech = _finish(mech, Z[:, t_par], r2_t)
    t_fam = "laplace" if rng.uniform() < CFG["target_laplace_prob"] else "gaussian"
    t_noise = _noise(rng, t_fam, math.sqrt(1.0 - r2_t))
    nodes.append(Node(t_par, mech, t_noise))
    Z[:, t] = mech(Z[:, t_par]) + t_noise.sample(rng, N_PILOT)
    tinfo.update(rho=rho, r2=r2_t, noise=t_fam, curvature_share=_curvature_share(mech(Z[:, t_par]), Z[:, t_par]))
    info["target"] = tinfo

    # children: z_y plus 0-3 co-parents from any earlier observed node
    info["children"] = []
    for c in range(t + 1, t + 1 + n_ch):
        pool = [x for x in range(c) if x != t]
        n_co = min(len(pool), _i(rng, CFG["child_coparents"]))
        co = [int(x) for x in rng.choice(pool, size=n_co, replace=False)] if n_co else []
        par = sorted(co + [t])
        j_t = par.index(t)
        share = _u(rng, CFG["child_target_share"]) if co else 1.0
        r2 = _u(rng, CFG["child_r2"])
        fam = str(rng.choice(list(CFG["child_noise"]), p=list(CFG["child_noise"].values())))
        noise = _noise(rng, fam, math.sqrt(1.0 - r2))
        P = Z[:, par]
        for shrink in (1.0, 0.8, 0.6, 0.4):
            m, cinfo = _child_mechanism(rng, P, j_t, share)
            m = _finish(m, P, r2 * shrink)
            noise = _noise(rng, fam, math.sqrt(1.0 - r2 * shrink))
            slope = _max_slope(m, P, j_t)
            if slope <= 0 or noise.sd / slope >= SHARPNESS_FLOOR:
                break
        else:
            raise UnstableInstance("child sharpness floor unmet")
        nodes.append(Node(par, m, noise))
        Z[:, c] = m(P) + noise.sample(rng, N_PILOT)
        cinfo.update(n_co=n_co, share=share, r2=r2 * shrink, noise=fam)
        info["children"].append(cinfo)

    # a dense linear part needs a wide blanket: small blankets let one default tree model take the headroom
    blanket = set(t_par) | set(range(t + 1, t + 1 + n_ch))
    for c in range(t + 1, t + 1 + n_ch):
        blanket |= set(nodes[c].parents)
    blanket.discard(t)
    if len(blanket) < CFG["min_blanket"]:
        raise UnstableInstance(f"Markov blanket has {len(blanket)} features (< {CFG['min_blanket']})")

    # downstream decoys: depend on children / other post-target nodes, never on y
    for j in range(t + 1 + n_ch, d):
        pool = list(range(t + 1, j))
        k = min(len(pool), _i(rng, (1, 2)))
        par = sorted(int(x) for x in rng.choice(pool, size=k, replace=False))
        r2 = _u(rng, CFG["upstream_r2"])
        mech = _finish(_upstream_mechanism(rng, k), Z[:, par], r2)
        noise = _noise(rng, "gaussian", math.sqrt(1.0 - r2))
        nodes.append(Node(par, mech, noise))
        Z[:, j] = mech(Z[:, par]) + noise.sample(rng, N_PILOT)

    for j in range(d):
        if j != t:
            nodes[j].warp = _warp(rng)
    feature_nodes = [int(j) for j in rng.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, 1_000_000, rng)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "design_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in CFG.items()},
            "stats": {"n_nodes": d, "n_pre": n_pre, "n_children": n_ch, "n_down": n_down,
                      "target_parents": len(t_par), "blanket_size": len(blanket),
                      "blanket_nodes": sorted(int(b) for b in blanket), **info}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def make_instance(key: bytes, instance_id: str, max_attempts: int = 10) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"); retries use an "attempt<k>" suffix."""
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
