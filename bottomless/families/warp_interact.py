# Library family bottomless.families.warp_interact: ported from analysis/generator_panel/round3/warp_then_interact.py on 2026-10-02
# (researcher decision: mixed pool). Code unchanged except the helper import (families/_common.py).
"""Design "warp_then_interact" (generator panel round 3): interactions hidden behind strong curved warps.

Goal: a two-step climb. The Bayes logit is (in the LATENT coordinates) a dense linear part plus a few
pairwise interactions, but every feature is observed through an exp warp, strong on the interacting
parents. So:
- polynomial features on the raw columns mis-specify the interactions (exp(a z_i) * exp(a z_k) is not
  z_i * z_k), and
- a power transform alone unwarps the columns but stays linear (misses the interactions);
- only "unwarp, then add interactions" (power transform + degree-2 features) reaches the reference.

Structure (v0.6; the version evaluated in the final run):
- 1-2 upstream roots; 9-13 target parents, each a noisy linear function of an upstream root (r2 0.05-0.4,
  so parents are only mildly correlated). Parents are non-roots so their latent mean can be shifted to
  mu in MU_RANGE > 0, which makes a Yeo-Johnson power transform an accurate unwarp of x = exp(a z).
- Target: a ``product`` mechanism built in CENTRED latent coordinates: dense linear part (mixed signs,
  |w| 0.5-1.0) + 2-4 disjoint interaction pairs q (z_i - m_i)(z_k - m_k) (interaction share of Var f_y
  0.50-0.65) + 0-1 centred squares. The centring terms are folded into w and b, so the interaction part
  has no linear projection. At least MIN_PLAIN parents stay outside every pair; interacting parents get
  small linear weights (W_INT), so most of their signal is in the interactions. (An oblique low-rank
  interaction form is implemented but disabled: P_OBLIQUE = 0; it was tried in v0.5 and did not help.)
- 3-5 children, linear in z_y plus 1-2 co-parents (explaining away); co-parents are shifted non-roots too.
- Warps: exp(a z) on every non-target node: a in A_STRONG (1.0-1.6) on the interacting parents, a in
  A_MILD (0.3-0.65) on everything else (other parents, children, co-parents, upstream roots, distractors).
- 0-1 distractor descendants outside the blanket. 16-23 nodes in the final run.
- No calibration / rejection step: only unstable builds are retried (none were in the final run).

Exactness: only the existing Node/Mechanism/Noise/Warp classes; every non-target node is observed; noise
is additive with a known density; warps are monotone and observational; the label is the median threshold
of the continuous z_y, which children consume. Instance.validate() runs in Instance.__post_init__; the
repo generator's stability check and the children's sharpness floor are reused.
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

DESIGN = "warp_then_interact"
DESIGN_VERSION = "0.6"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05

N_UP = (1, 2)
N_PARENTS = (9, 13)
PARENT_R2 = (0.05, 0.4)  # share of a parent explained by its upstream root
N_COPARENTS = (1, 2)
N_CHILDREN = (3, 5)
N_DISTRACT = (0, 1)
N_PAIRS = (2, 4)
N_SQUARES = (0, 1)
MIN_PLAIN = 3  # parents outside every interaction pair
P_OBLIQUE = 0.0  # probability that the interaction is a low-rank form over the interacting set
OBLIQUE_RANK = (1, 2)
SHARE_INT = (0.50, 0.65)  # variance shares inside f_y (centred coordinates)
SHARE_SQ = (0.03, 0.08)
TARGET_R2 = (0.80, 0.92)
LIN_CHILD_R2 = (0.4, 0.7)
A_STRONG = (1.0, 1.6)  # exp warp strength on interacting parents (latent sd is about 1)
A_MILD = (0.3, 0.65)  # exp warp strength on every other feature
W_INT = (0.15, 0.4)  # |linear weight| of interacting parents (others: 0.5-1.0)
MU_RANGE = (0.5, 1.5)  # latent mean of shifted non-root features
NOISE_WEIGHTS = {"gaussian": 0.7, "laplace": 0.15, "student_t": 0.15}
MAX_ATTEMPTS = 10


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
        nu = float(r.uniform(6.0, 12.0)) if family == "student_t" else None
        return Noise(family, sd, nu)

    def root(self, family: str | None = None) -> int:
        nz = self.noise(1.0, family)
        self.nodes.append(Node([], None, nz))
        self.Z.append(nz.sample(self.rng, N_PILOT))
        return len(self.nodes) - 1

    def P(self, parents: list[int]) -> np.ndarray:
        return np.column_stack([self.Z[p] for p in parents])

    def add(self, parents: list[int], mech: Mechanism, r2: float, family: str | None = None,
            target_input: int | None = None, mean: float = 0.0) -> int:
        """Standardise ``mech`` to variance r2 on the pilot, with latent mean ``mean``; back off r2 if a
        target child is too sharp."""
        P = self.P(parents)
        raw = mech.raw(P)
        sd_raw = float(np.std(raw))
        if not (sd_raw > 1e-3 and np.all(np.isfinite(raw))):
            raise UnstableInstance("degenerate mechanism output")
        m_raw = float(np.mean(raw))
        for shrink in (1.0, 0.8, 0.6, 0.4):
            r2_j = r2 * shrink
            mech.scale = math.sqrt(r2_j) / sd_raw
            mech.shift = m_raw - mean / mech.scale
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


def _exp_warp(r: np.random.Generator, strong: bool) -> Warp:
    return Warp("exp", float(r.uniform(*(A_STRONG if strong else A_MILD))))


def _target_mechanism(b: _Builder, pa: list[int], pairs_idx, sq_idx, share_int: float,
                      share_sq: float, oblique: bool) -> Mechanism:
    """Dense linear part + centred interaction pairs + centred squares at the requested variance shares."""
    r = b.rng
    p = len(pa)
    P = b.P(pa)
    m = P.mean(axis=0)
    C = P - m
    w = _signed(r, 0.5, 1.0, p)
    for i in sorted({i for pr in pairs_idx for i in pr}):
        w[i] = _signed(r, *W_INT)
    lin = C @ w
    if oblique:
        # products of dense linear combinations of the interacting parents: sum_r s_r (a_r . c_S)(b_r . c_S)
        S = sorted({i for pr in pairs_idx for i in pr})
        coef: dict[tuple[int, int], float] = {}
        for _ in range(int(r.integers(OBLIQUE_RANK[0], OBLIQUE_RANK[1] + 1))):
            a, bb = r.standard_normal(len(S)), r.standard_normal(len(S))
            s = float(r.choice([-1.0, 1.0]))
            for ii, i in enumerate(S):
                for kk in range(ii, len(S)):
                    k = S[kk]
                    c = a[ii] * bb[kk] + (a[kk] * bb[ii] if kk != ii else 0.0)
                    coef[(i, k)] = coef.get((i, k), 0.0) + s * c
        keys = sorted(coef)
        u_int = sum(coef[ik] * C[:, ik[0]] * C[:, ik[1]] for ik in keys)
        raw_terms = [(i, k, coef[(i, k)]) for i, k in keys]
    else:
        qi = _signed(r, 0.7, 1.3, len(pairs_idx))
        u_int = sum(q * C[:, i] * C[:, k] for q, (i, k) in zip(qi, pairs_idx))
        raw_terms = [(int(i), int(k), float(q)) for q, (i, k) in zip(qi, pairs_idx)]
    share_lin = 1.0 - share_int - share_sq
    lam_int = math.sqrt(share_int / share_lin * lin.var() / u_int.var())
    terms = [(int(i), int(k), float(q * lam_int)) for i, k, q in raw_terms]
    if sq_idx:
        qs = _signed(r, 0.7, 1.3, len(sq_idx))
        u_sq = sum(q * C[:, i] ** 2 for q, i in zip(qs, sq_idx))
        lam_sq = math.sqrt(share_sq / share_lin * lin.var() / u_sq.var())
        terms += [(int(i), int(i), float(q * lam_sq)) for q, i in zip(qs, sq_idx)]
    # fold the centring into the linear part: q (z_i - m_i)(z_k - m_k) = q z_i z_k - q m_k z_i - q m_i z_k + q m_i m_k
    w_raw = w.copy()
    b0 = float(-w @ m)
    for i, k, q in terms:
        w_raw[i] -= q * m[k]
        w_raw[k] -= q * m[i]
        b0 += q * m[i] * m[k]
    pairs = sorted([[i, k, q] for i, k, q in terms])
    return Mechanism("product", p, {"w": w_raw, "b": b0, "pairs": pairs})


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    b = _Builder(r)
    ri = lambda lo_hi: int(r.integers(lo_hi[0], lo_hi[1] + 1))  # noqa: E731
    mu = lambda: float(r.uniform(*MU_RANGE))  # noqa: E731

    up = [b.root() for _ in range(ri(N_UP))]
    pa = []
    for _ in range(ri(N_PARENTS)):
        u = int(r.choice(up))
        pa.append(b.add([u], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), float(r.uniform(*PARENT_R2)),
                        mean=mu()))
    co = []
    for _ in range(ri(N_COPARENTS)):
        u = int(r.choice(up))
        co.append(b.add([u], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), float(r.uniform(*PARENT_R2)),
                        mean=mu()))

    n_pairs = min(ri(N_PAIRS), (len(pa) - MIN_PLAIN) // 2)  # keep >= MIN_PLAIN parents out of the pairs
    perm = [int(x) for x in r.permutation(len(pa))]
    pairs_idx = [tuple(sorted((perm[2 * m], perm[2 * m + 1]))) for m in range(n_pairs)]
    n_sq = ri(N_SQUARES)
    sq_idx = sorted(int(i) for i in r.choice(len(pa), size=n_sq, replace=False)) if n_sq else []
    share_int = float(r.uniform(*SHARE_INT))
    share_sq = float(r.uniform(*SHARE_SQ)) if sq_idx else 0.0
    oblique = bool(r.uniform() < P_OBLIQUE)

    t_mech = _target_mechanism(b, pa, pairs_idx, sq_idx, share_int, share_sq, oblique)
    t_family = "gaussian" if r.uniform() < 0.8 else "laplace"
    t = b.add(pa, t_mech, float(r.uniform(*TARGET_R2)), family=t_family)

    n_ch = ri(N_CHILDREN)
    for _ in range(n_ch):
        n_co = int(r.integers(1, 3))
        pool = co + pa
        cps = sorted(int(x) for x in r.choice(pool, size=min(n_co, len(pool)), replace=False))
        parents = [t] + cps
        wv = np.concatenate([[float(_signed(r, 0.8, 1.2))], _signed(r, 0.7, 1.4, len(cps))])
        b.add(parents, Mechanism("linear", len(parents), {"w": wv, "b": 0.0}), float(r.uniform(*LIN_CHILD_R2)),
              target_input=0, mean=mu())

    d_now = len(b.nodes)
    for _ in range(ri(N_DISTRACT)):
        pool = [j for j in range(len(b.nodes)) if j != t]
        src = sorted(int(x) for x in r.choice(pool, size=int(r.integers(1, 3)), replace=False))
        wv = r.standard_normal(len(src)) / math.sqrt(len(src))
        b.add(src, Mechanism("linear", len(src), {"w": wv, "b": 0.0}), float(r.uniform(0.3, 0.8)), mean=mu())

    nodes = b.nodes
    d = len(nodes)
    int_nodes = {pa[i] for pr in pairs_idx for i in pr}
    for j in range(d):
        if j != t:
            nodes[j].warp = _exp_warp(r, strong=j in int_nodes)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt_big = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt_big, 0.5))]
    children = [c for c in range(d) if t in nodes[c].parents]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": len(pa), "target_children": len(children),
                      "coparents": len(co), "distractors": d - d_now, "n_pairs": len(pairs_idx),
                      "n_squares": len(sq_idx), "oblique": oblique, "share_int": round(share_int, 4), "share_sq": round(share_sq, 4),
                      "target_noise": t_family,
                      "warp_a": [round(nodes[j].warp.a, 3) for j in range(d) if j != t]}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def make_instance(key: bytes, instance_id: str, max_attempts: int = MAX_ATTEMPTS) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"). Unstable builds retry on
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
