# Library family bottomless.families.heterogeneous: ported from analysis/generator_panel/round3/heterogeneous.py on 2026-10-02
# (researcher decision: mixed pool). Code unchanged except the helper import (families/_common.py).
"""Design "heterogeneous" (generator panel round 3; scratch, not part of the repo).

Goal: a Bayes logit made of three structure types of comparable strength on DIFFERENT blanket features,
so that each single model family captures roughly one part and only a combined recipe reaches all of them:

  P  pairwise interactions (poly-type): a dense zero-diagonal quadratic form over 4-5 target parents,
     in the target's prior (``product`` mechanism). Some of these parents are observed through exp warps,
     so on the raw columns the interaction is log(x_i) log(x_k): power transform first, then interact.
  B  smooth additive curves (spline-type): bumps / wiggles on 2-3 nuisance roots, entering the logit by
     explaining away through 1-2 "wig" children x_c = a z_y + lam_B h(n) + eps (``mlp`` mechanism: a
     near-linear unit on z_y plus tanh units on the nuisance roots).
  S  sharp thresholds (tree-type): steep tanh steps on 1-2 roots, carried by the same wig children.

plus a dense linear part (target parents, a linear explaining-away child) that the logistic starter has.

Calibration (no oracle and no model fits): every child is linear(-Gaussian) in z_y and the target noise is
Gaussian, so the posterior of z_y is (up to the near-linear unit, |error| < 0.2%) Gaussian with a constant
sd s and mean mu(x). P(y=1|x) = Phi((mu - t)/s). Each part's contribution to mu is residualised on the
observed (warped) columns, and its boundary-weighted second-order log-loss value
    W_k = 1/2 E[ phi(m)^2 / (Phi(m) Phi(-m)) * (r_k / s)^2 ],   m = (mu - t) / s
is driven to total * share_k by rescaling the part's amplitude (fixed-point iterations on the pilot).

Exactness: only the repo's Node / Mechanism / Noise / Warp classes; every non-target node is observed;
noise is additive with a known density; warps are monotone and observational (identity, affine, exp,
sinh); the label is the median threshold of the continuous z_y, which the children consume. The oracle
does not rely on the Gaussian approximation above (that is only used to set amplitudes).

History (evaluate_candidate_v3, PUBLIC_TEST_KEY, exploratory): v0.1 it1 7/8 multistep (one rule-1 fail);
v0.2 it2 7/8 (one poly2_default > 0.6); v0.3 it3 7/8 (one rule-1 fail at 4.97); v0.5 (this file; only
build-checked before) final 22/24, both failures poly2_default > 0.6 with only 2-3 of 4 quad parents warped.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.families._common import _forward_target, _max_slope, _stability_check  # frozen copies
from bottomless.generator import UnstableInstance
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "heterogeneous"
DESIGN_VERSION = "0.5"
N_PILOT = 40_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05
EPS = 0.02  # near-linear unit tanh(EPS z) / EPS
MAX_ATTEMPTS = 10

# knobs (module level so experiment drivers can override them)
CFG = {
    "n_lin": (3, 4),          # dense-linear target parents
    "p_lin_copy": 0.4,        # a linear parent is a noisy copy of a shared upstream root
    "n_quad": (4, 5),         # target parents in the quadratic form
    "quad_density": (0.75, 1.0),
    "quad_lin_w": (0.1, 0.3),  # small linear weight of quad parents
    "n_bump": (2, 2),
    "n_step": (1, 1),
    "n_wig": (1, 2),          # children carrying bumps and steps
    "n_lin_child": (1, 1),
    "n_co": (0, 0),           # extra co-parent roots of the linear child
    "n_distract": (0, 0),
    "sd_y": (0.55, 0.75),     # target noise sd (unnormalised units)
    "v_lin": (0.5, 0.9),      # variance of the dense linear prior part
    "wig_slope": (0.7, 1.0),
    "wig_sd": (0.6, 0.9),
    "lin_child_slope": (0.6, 1.0),
    "lin_child_sd": (0.7, 1.0),
    "total": (0.11, 0.17),    # W_P + W_B + W_S (nats, second order)
    "share_P": (0.45, 0.55),
    "share_S": (0.05, 0.10),
    "bump_slope": (1.5, 2.5),
    "step_slope": (3.0, 6.0),
    "warp_quad": 0.8,
    "warp_bump": 0.6,
    "warp_step": 0.5,
    "warp_lin": 0.25,
    "exp_a": (0.6, 1.1),
    "exp_a_lin": (0.4, 0.8),
    "max_sd_m": 3.5,          # cap on the sd of the Bayes probit score (else redraw)
}


def _u(r, lo_hi) -> float:
    return float(r.uniform(lo_hi[0], lo_hi[1]))


def _i(r, lo_hi) -> int:
    return int(r.integers(lo_hi[0], lo_hi[1] + 1))


def _sign(r) -> float:
    return float(r.choice([-1.0, 1.0]))


def _resid(f: np.ndarray, A: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(A, f, rcond=None)
    return f - A @ coef


# ------------------------------------------------------------------------------------------- plan
def _bump_units(r) -> list[tuple[float, float, float]]:
    """(w, c, v) tanh units v tanh(w n + c) on a standard-normal root: a bump/dip (2 units) or a
    bump-then-dip wiggle (3 units), centred within about 1 sd of the mean."""
    s = _u(r, CFG["bump_slope"])
    sg = _sign(r)
    if r.uniform() < 0.5:
        centre = _u(r, (-0.8, 0.8))
        half = _u(r, (0.5, 1.0))
        cs = [centre - half, centre + half]
        vs = [sg, -sg]
    else:
        centre = _u(r, (-0.5, 0.5))
        half = _u(r, (0.7, 1.1))
        cs = [centre - half, centre, centre + half]
        vs = [sg, -2.0 * sg, sg]
    return [(s, -s * c, v) for c, v in zip(cs, vs)]


def _step_units(r) -> list[tuple[float, float, float]]:
    A = _u(r, CFG["step_slope"])
    c = _u(r, (-0.7, 0.7))
    return [(A, -A * c, _sign(r))]


def _exp_warp(r, a_range) -> Warp:
    return Warp("exp", _u(r, a_range))


def _affine(r) -> Warp:
    return Warp("affine", _sign(r) * math.exp(_u(r, (math.log(0.3), math.log(3.0)))), float(2.0 * r.standard_normal()))


def _draw_plan(r) -> dict:
    """All random choices of one structure; amplitudes (lam) and normalisations are set later."""
    spec: list[dict] = []  # node specs in topological order

    def add(**kw) -> int:
        spec.append(kw)
        return len(spec) - 1

    def root_family(p=(0.7, 0.2, 0.1)):
        fam = ["gaussian", "laplace", "student_t"][int(r.choice(3, p=list(p)))]
        return fam, (_u(r, (6.0, 12.0)) if fam == "student_t" else None)

    fam, nu = root_family()
    up = add(role="up", kind="root", family=fam, nu=nu)
    lin = []
    for _ in range(_i(r, CFG["n_lin"])):
        if r.uniform() < CFG["p_lin_copy"]:
            lin.append(add(role="lin", kind="copy", parents=[up], r2=_u(r, (0.3, 0.6))))
        else:
            fam, nu = root_family()
            lin.append(add(role="lin", kind="root", family=fam, nu=nu))
    quad = [add(role="quad", kind="root", family="gaussian", nu=None) for _ in range(_i(r, CFG["n_quad"]))]
    bump = [add(role="bump", kind="root", family="gaussian", nu=None, units=_bump_units(r), amp=_u(r, (0.8, 1.2)))
            for _ in range(_i(r, CFG["n_bump"]))]
    step = []
    for _ in range(_i(r, CFG["n_step"])):
        fam, nu = root_family((0.8, 0.2, 0.0))
        step.append(add(role="step", kind="root", family=fam, nu=nu, units=_step_units(r), amp=_u(r, (0.8, 1.2))))
    co = []
    for _ in range(_i(r, CFG["n_co"])):
        fam, nu = root_family()
        co.append(add(role="co", kind="root", family=fam, nu=nu))

    # target prior: dense linear + zero-diagonal quadratic form over the quad parents
    pa = lin + quad
    w = np.array([_sign(r) * _u(r, (0.5, 1.0)) for _ in lin] + [_sign(r) * _u(r, CFG["quad_lin_w"]) for _ in quad])
    dens = _u(r, CFG["quad_density"])
    qi = list(range(len(lin), len(pa)))
    pairs0 = [(a, b, float(r.standard_normal())) for x, a in enumerate(qi) for b in qi[x + 1:] if r.uniform() < dens]
    while len(pairs0) < 3:
        a, b = sorted(int(v) for v in r.choice(qi, size=2, replace=False))
        if all((a, b) != (p[0], p[1]) for p in pairs0):
            pairs0.append((a, b, _sign(r) * _u(r, (0.7, 1.3))))
    y = add(role="y", kind="target", parents=pa, w=w, pairs0=pairs0, v_lin=_u(r, CFG["v_lin"]), sd=_u(r, CFG["sd_y"]))

    # wig children: bump and step roots are dealt out over the wig children
    feats = [("bump", j) for j in bump] + [("step", j) for j in step]
    order = [int(v) for v in r.permutation(len(feats))]
    n_wig = min(_i(r, CFG["n_wig"]), len(feats))
    groups = [[] for _ in range(n_wig)]
    for pos, idx in enumerate(order):
        groups[pos % n_wig].append(feats[idx])
    wig = [add(role="wig", kind="wig", parents=[y] + [j for _, j in g], terms=g,
               slope=_sign(r) * _u(r, CFG["wig_slope"]), sd=_u(r, CFG["wig_sd"])) for g in groups]
    linch = []
    for _ in range(_i(r, CFG["n_lin_child"])):
        pool = co + lin
        k = min(len(pool), _i(r, (1, 2)))
        cps = [int(v) for v in r.choice(pool, size=k, replace=False)]
        linch.append(add(role="linchild", kind="linchild", parents=[y] + cps,
                         slope=_sign(r) * _u(r, CFG["lin_child_slope"]),
                         wco=[_sign(r) * _u(r, (0.5, 1.0)) for _ in cps], sd=_u(r, CFG["lin_child_sd"]),
                         family="gaussian"))
    distract = []
    for _ in range(_i(r, CFG["n_distract"])):
        pool = [j for j in range(len(spec)) if j != y]
        k = _i(r, (1, 2))
        ps = sorted(int(v) for v in r.choice(pool, size=k, replace=False))
        distract.append(add(role="distract", kind="lin", parents=ps, w=list(r.standard_normal(k) / math.sqrt(k)),
                            r2=_u(r, (0.3, 0.7))))

    # warps (observational only)
    warps = []
    for j, sp in enumerate(spec):
        role = sp["role"]
        if role == "y":
            warps.append(Warp())
        elif role == "quad" and r.uniform() < CFG["warp_quad"]:
            warps.append(_exp_warp(r, CFG["exp_a"]))
        elif role == "bump" and r.uniform() < CFG["warp_bump"]:
            warps.append(_exp_warp(r, CFG["exp_a"]))
        elif role == "step" and r.uniform() < CFG["warp_step"]:
            warps.append(Warp("exp", _u(r, CFG["exp_a"])) if r.uniform() < 0.5 else Warp("sinh", _u(r, (0.8, 1.5))))
        elif role in ("lin", "up") and r.uniform() < CFG["warp_lin"]:
            warps.append(Warp("exp", _u(r, CFG["exp_a_lin"])))
        elif r.uniform() < 0.3:
            warps.append(_affine(r))
        else:
            warps.append(Warp())
    # guarantee the blind spots: at least one warped bump root, at least half of the quad parents warped
    curved = lambda w: w.kind in ("exp", "sinh")  # noqa: E731
    if bump and not any(curved(warps[j]) for j in bump):
        warps[bump[0]] = _exp_warp(r, CFG["exp_a"])
    need = math.ceil(len(quad) / 2)
    for j in quad:
        if sum(curved(warps[q]) for q in quad) >= need:
            break
        if not curved(warps[j]):
            warps[j] = _exp_warp(r, CFG["exp_a"])
    feature_nodes = [int(v) for v in r.permutation([j for j in range(len(spec)) if j != y])]
    total = _u(r, CFG["total"])
    sP, sS = _u(r, CFG["share_P"]), _u(r, CFG["share_S"])
    shares = {"P": sP, "S": sS, "B": max(0.15, 1.0 - sP - sS)}
    norm = sum(shares.values())
    shares = {k: v / norm for k, v in shares.items()}
    # unit-sd noise draws for the pilot (fixed, so the calibration is a deterministic function of lam)
    E = np.empty((N_PILOT, len(spec)))
    fams = []
    for j, sp in enumerate(spec):
        fam = sp.get("family", "gaussian")
        nu = sp.get("nu")
        fams.append((fam, nu))
        E[:, j] = Noise(fam, 1.0, nu).sample(r, N_PILOT)
    return {"spec": spec, "y": y, "lin": lin, "quad": quad, "bump": bump, "step": step, "co": co, "wig": wig,
            "linch": linch, "distract": distract, "warps": warps, "feature_nodes": feature_nodes, "E": E,
            "fams": fams, "total": total, "shares": shares}


# ------------------------------------------------------------------------------------------ assemble
def _units_raw(units, x: np.ndarray) -> np.ndarray:
    return sum(v * np.tanh(w * x + c) for w, c, v in units)


def _assemble(plan: dict, lam: dict, ky: float | None = None) -> tuple[list[Node], np.ndarray, dict]:
    """Build nodes for amplitudes lam = {P, B, S}. ky=None: unnormalised target (calibration); otherwise
    z_y is rescaled by ky and its children compensate, so the observable law does not change."""
    spec, E = plan["spec"], plan["E"]
    n, d = E.shape
    Z = np.empty((n, d))
    nodes: list[Node] = []
    info: dict = {"wig": {}, "linch": {}}
    kyy = 1.0 if ky is None else ky
    for j, sp in enumerate(spec):
        fam, nu = plan["fams"][j]
        kind = sp["kind"]
        if kind == "root":
            nz = Noise(fam, 1.0, nu)
            nodes.append(Node([], None, nz))
            Z[:, j] = E[:, j]
            continue
        P = Z[:, sp["parents"]]
        if kind in ("copy", "lin"):
            k = len(sp["parents"])
            w = [1.0] if kind == "copy" else sp["w"]
            mech = Mechanism("linear", k, {"w": np.asarray(w, float), "b": 0.0})
            raw = mech.raw(P)
            mech.shift = float(raw.mean())
            mech.scale = math.sqrt(sp["r2"]) / float(raw.std())
            nz = Noise(fam, math.sqrt(1.0 - sp["r2"]), nu)
        elif kind == "target":
            pa = sp["parents"]
            w = np.asarray(sp["w"], float)
            lin_raw = P @ w
            c_lin = math.sqrt(sp["v_lin"] / float(lin_raw.var()))
            q_raw = sum(q * P[:, a] * P[:, b] for a, b, q in sp["pairs0"])
            c_q = 1.0 / float(q_raw.std())
            pairs = [[int(a), int(b), float(q * c_q * lam["P"] / c_lin)] for a, b, q in sp["pairs0"]]
            mech = Mechanism("product", len(pa), {"w": w, "b": 0.0, "pairs": pairs})
            raw = mech.raw(P)
            mech.shift = float(raw.mean())
            mech.scale = c_lin * kyy
            nz = Noise("gaussian", sp["sd"] * kyy)
            info["y"] = {"c_lin": c_lin, "c_q": c_q, "quad_unit": c_q * q_raw}
        elif kind == "wig":
            p = len(sp["parents"])
            terms = [(0, EPS, 0.0, sp["slope"] / (EPS * kyy))]
            bump_part = np.zeros(n)
            step_part = np.zeros(n)
            for col, (tkind, root) in enumerate(sp["terms"], start=1):
                rs = spec[root]
                h = _units_raw(rs["units"], P[:, col])
                cnorm = rs["amp"] / float(h.std())
                amp = lam["B"] if tkind == "bump" else lam["S"]
                for w_, c_, v_ in rs["units"]:
                    terms.append((col, w_, c_, v_ * cnorm * amp))
                if tkind == "bump":
                    bump_part += cnorm * h
                else:
                    step_part += cnorm * h
            W = np.zeros((p, len(terms)))
            c = np.zeros(len(terms))
            v = np.zeros(len(terms))
            for hdx, (k, w_, c_, v_) in enumerate(terms):
                W[k, hdx], c[hdx], v[hdx] = w_, c_, v_
            mech = Mechanism("mlp", p, {"W": W, "c": c, "v": v})
            raw = mech.raw(P)
            mech.shift = float(raw.mean())
            kc = 1.0 if ky is None else 1.0 / math.sqrt(float(raw.var()) + sp["sd"] ** 2)
            mech.scale = kc
            nz = Noise("gaussian", sp["sd"] * kc)
            info["wig"][j] = {"slope": sp["slope"], "sd": sp["sd"], "bump": bump_part, "step": step_part}
        elif kind == "linchild":
            p = len(sp["parents"])
            w = np.asarray([sp["slope"] / kyy] + list(sp["wco"]), float)
            mech = Mechanism("linear", p, {"w": w, "b": 0.0})
            raw = mech.raw(P)
            mech.shift = float(raw.mean())
            kc = 1.0 if ky is None else 1.0 / math.sqrt(float(raw.var()) + sp["sd"] ** 2)
            mech.scale = kc
            nz = Noise("gaussian", sp["sd"] * kc)
            info["linch"][j] = {"slope": sp["slope"], "sd": sp["sd"]}
        else:
            raise ValueError(kind)
        nodes.append(Node(list(sp["parents"]), mech, nz))
        Z[:, j] = mech(P) + nz.sd * E[:, j]
    for j, wp in enumerate(plan["warps"]):
        nodes[j].warp = wp
    return nodes, Z, info


def _parts(plan: dict, lam: dict) -> dict:
    """Gaussian-posterior decomposition of the Bayes score on the pilot (unnormalised target)."""
    nodes, Z, info = _assemble(plan, lam, None)
    y = plan["y"]
    sd_y = plan["spec"][y]["sd"]
    prec = 1.0 / sd_y**2
    ev = np.zeros(Z.shape[0])
    B = np.zeros(Z.shape[0])
    S = np.zeros(Z.shape[0])
    for j, wi in info["wig"].items():
        a, sd = wi["slope"], wi["sd"]
        prec += a * a / sd**2
        x_minus_g = Z[:, j] - (nodes[j].mechanism(Z[:, nodes[j].parents]) - a * Z[:, y])  # a z + eps
        ev += a * x_minus_g / sd**2
        B += -(a / sd**2) * lam["B"] * wi["bump"]
        S += -(a / sd**2) * lam["S"] * wi["step"]
    for j, li in info["linch"].items():
        a, sd = li["slope"], li["sd"]
        prec += a * a / sd**2
        x_minus_g = Z[:, j] - (nodes[j].mechanism(Z[:, nodes[j].parents]) - a * Z[:, y])
        ev += a * x_minus_g / sd**2
    s2 = 1.0 / prec
    f = nodes[y].mechanism(Z[:, nodes[y].parents])
    mu = s2 * (f / sd_y**2 + ev)
    Pq = s2 * lam["P"] * info["y"]["quad_unit"] / sd_y**2
    B, S = s2 * B, s2 * S
    s = math.sqrt(s2)
    t = float(np.median(Z[:, y]))
    m = (mu - t) / s
    Phi = np.clip(ndtr(m), 1e-12, 1 - 1e-12)
    phi = np.exp(-0.5 * m * m) / math.sqrt(2 * math.pi)
    omega = phi**2 / (Phi * (1 - Phi))
    feat = [j for j in plan["feature_nodes"]]
    X = np.column_stack([nodes[j].warp.forward(Z[:, j]) for j in feat])
    A = np.column_stack([np.ones(X.shape[0]), X])
    # latent-coordinate design (what a perfect unwarping would give)
    Al = np.column_stack([np.ones(X.shape[0]), Z[:, feat]])
    W = {}
    for k, part in (("P", Pq), ("B", B), ("S", S), ("mu", mu), ("L", mu - Pq - B - S)):
        rk = _resid(part, A)
        W[k] = 0.5 * float(np.mean(omega * (rk / s) ** 2))
    W["mu_latent"] = 0.5 * float(np.mean(omega * (_resid(mu, Al) / s) ** 2))
    W["sd_m"] = float(m.std())
    W["s"] = s
    return W


def _calibrate(plan: dict) -> tuple[dict, dict]:
    tgt = {k: plan["total"] * v for k, v in plan["shares"].items()}
    lam = {"P": 0.6, "B": 0.6, "S": 0.4}
    W = None
    for _ in range(7):
        W = _parts(plan, lam)
        for k in ("P", "B", "S"):
            if W[k] > 1e-9:
                lam[k] *= math.sqrt(tgt[k] / W[k])
    W = _parts(plan, lam)
    return lam, W


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    plan = _draw_plan(r)
    lam, W = _calibrate(plan)
    for k in ("P", "B", "S"):
        if not (0.5 < W[k] / (plan["total"] * plan["shares"][k]) < 2.0):
            raise UnstableInstance(f"calibration of part {k} did not converge")
    if W["sd_m"] > CFG["max_sd_m"]:
        raise UnstableInstance("Bayes score too sharp")
    # normalise z_y to unit variance (children compensate)
    nodes0, Z0, _ = _assemble(plan, lam, None)
    ky = 1.0 / float(Z0[:, plan["y"]].std())
    nodes, Z, _ = _assemble(plan, lam, ky)
    y = plan["y"]
    for c in plan["wig"] + plan["linch"]:
        P = Z[:, nodes[c].parents]
        slope = _max_slope(nodes[c].mechanism, P, 0)
        if slope > 0 and nodes[c].noise.sd / slope < SHARPNESS_FLOOR:
            raise UnstableInstance("sharpness floor unmet")
    zt = _forward_target(nodes, y, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt, 0.5))]
    sp = plan["spec"]
    stats = {"n_nodes": len(nodes), "n_features": len(nodes) - 1, "n_lin": len(plan["lin"]),
             "n_quad": len(plan["quad"]), "n_pairs": len(sp[y]["pairs0"]), "n_bump": len(plan["bump"]),
             "n_step": len(plan["step"]), "n_wig": len(plan["wig"]), "n_distract": len(plan["distract"]),
             "warped_quad": sum(plan["warps"][j].kind != "identity" and plan["warps"][j].kind != "affine"
                                for j in plan["quad"]),
             "warped_bump": sum(plan["warps"][j].kind in ("exp", "sinh") for j in plan["bump"]),
             "total": round(plan["total"], 4), "shares": {k: round(v, 3) for k, v in plan["shares"].items()},
             "lam": {k: round(v, 4) for k, v in lam.items()}, "W": {k: round(v, 5) for k, v in W.items()},
             "ky": round(ky, 4)}
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": stats}
    return Instance(instance_id, "classification", 2, nodes, y, thresholds, plan["feature_nodes"], meta)


def make_instance(key: bytes, instance_id: str, max_attempts: int = MAX_ATTEMPTS) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"); unstable builds retry on
    (..., "structure", "attempt<k>") as bottomless.generator.generate does."""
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
