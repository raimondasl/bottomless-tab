"""Design "feature_engineering": a generator for a feature-engineering climb (option B, PLAN section 5.1).

Structure of every instance (sizes, weights, pair terms, child mechanisms and warps all vary by id):
- p = 8-14 independent root parents of the target, entering densely (all weights of similar size,
  random signs), so the linear part of the Bayes logit is spread over many features;
- the target z_y = dense linear combination + 1-3 pair terms (``product`` mechanism): the largest
  pair term is always a square z_i^2 (additive, non-monotone), the others are squares or cross
  products z_i z_k (interactions); the pair terms carry 30-50% of Var f_y; Gaussian noise;
- 2-4 children of y (linear, tanh or small MLP in z_y, with 0-2 co-parents), so the posterior also
  contains residual terms x_c - g_c(co-parents);
- 2-5 distractors outside the Markov blanket (proxies of parents, grandchildren of y);
- moderately strong monotone warps (exp a in [0.5, 0.9], sinh a in [0.8, 1.4]) on 85% of blanket
  features; non-blanket features get affine / exp / sinh warps half of the time.

Intended climb for the logistic starter: undo the warps (log / arcsinh / quantile transform), add the
additive nonlinearity (splines), add the specific interactions, then combine and tune. Trees are warp
invariant but learn the dense linear part poorly at N = 3,000; the default MLP overfits.

Exactness: every non-target node is observed; noise is additive Gaussian; warps are monotone and
observational; the label is the median threshold of the continuous z_y, which the children consume.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import _forward_target, _max_slope
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "feature_engineering"

KNOBS = dict(
    n_parents=(8, 14),          # dense parents of the target
    n_children=(2, 4),          # children of the target
    n_coparents=(1, 3),         # extra roots that feed the children only
    n_distract=(2, 5),          # nodes outside the blanket
    target_r2=(0.88, 0.96),     # signal fraction of z_y given its parents
    child_r2=(0.55, 0.85),      # signal fraction of the children
    nonlin_share=(0.3, 0.5),    # share of Var f_y from the square / interaction terms
    n_pairs=(1, 3),
    square_prob=0.5,            # chance a non-leading pair term is a square (else a cross product)
    child_kind={"linear": 0.5, "tanh": 0.3, "mlp": 0.2},
    exp_a=(0.5, 0.9),           # exp warp x = exp(a z)
    sinh_a=(0.8, 1.4),          # sinh warp x = sinh(a z) / a
    blanket_warp_prob=0.85,
    other_warp_prob=0.5,
    sharpness_floor=0.05,
    n_pilot=50_000,
)


def _u(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _i(rng, lo_hi):
    return int(rng.integers(lo_hi[0], lo_hi[1] + 1))


def _pick(rng, weights):
    keys = sorted(weights)
    p = np.array([weights[k] for k in keys], float)
    return keys[int(rng.choice(len(keys), p=p / p.sum()))]


def _standardise(mech: Mechanism, P: np.ndarray, r2: float) -> Mechanism:
    raw = mech.raw(P)
    mech.shift = float(raw.mean())
    mech.scale = math.sqrt(r2) / float(raw.std())
    return mech


def _strong_warp(rng, k):
    if rng.uniform() < 0.5:
        return Warp("exp", _u(rng, k["exp_a"]))
    return Warp("sinh", _u(rng, k["sinh_a"]))


def _other_warp(rng, k):
    if rng.uniform() >= k["other_warp_prob"]:
        return Warp()
    r = rng.uniform()
    if r < 0.34:
        return Warp("affine", float(rng.choice([-1.0, 1.0]) * math.exp(rng.uniform(-1.0, 1.0))),
                    float(2.0 * rng.standard_normal()))
    return _strong_warp(rng, k)


def make_instance(key: bytes, instance_id: str, knobs: dict | None = None) -> Instance:
    k = {**KNOBS, **(knobs or {})}
    rng = derive_rng(key, "instance", instance_id, "structure")
    n_pilot = k["n_pilot"]

    p = _i(rng, k["n_parents"])
    n_co = _i(rng, k["n_coparents"])
    n_ch = _i(rng, k["n_children"])
    n_dis = _i(rng, k["n_distract"])

    nodes: list[Node] = []
    Z: list[np.ndarray] = []

    def add(node: Node, z: np.ndarray) -> int:
        nodes.append(node)
        Z.append(z)
        return len(nodes) - 1

    # roots: parents of y, then co-parents of the children
    for _ in range(p + n_co):
        noise = Noise("gaussian", 1.0)
        add(Node([], None, noise), noise.sample(rng, n_pilot))
    parents = list(range(p))
    coparents = list(range(p, p + n_co))

    # target: dense linear + quadratic / interaction terms
    w = rng.choice([-1.0, 1.0], size=p) * rng.uniform(0.6, 1.4, size=p)
    w /= np.linalg.norm(w)  # Var(linear part) = 1 for independent unit roots
    share = _u(rng, k["nonlin_share"])
    n_pairs = _i(rng, k["n_pairs"])
    pair_var = share / (1.0 - share)
    split = np.sort(rng.dirichlet(np.ones(n_pairs)))[::-1] * pair_var
    pairs = []
    used = set()
    for pi, v in enumerate(split):
        for _ in range(20):
            if pi == 0 or rng.uniform() < k["square_prob"]:  # the largest term is always a square
                i = int(rng.integers(p))
                pr = (i, i)
            else:
                i, j = sorted(int(x) for x in rng.choice(p, size=2, replace=False))
                pr = (i, j)
            if pr not in used:
                break
        used.add(pr)
        q = math.sqrt(v / 2.0) if pr[0] == pr[1] else math.sqrt(v)  # Var(z^2) = 2, Var(z_i z_j) = 1
        pairs.append((pr[0], pr[1], float(rng.choice([-1.0, 1.0]) * q)))
    mech_t = Mechanism("product", p, {"w": w.tolist(), "b": 0.0, "pairs": pairs})
    r2_t = _u(rng, k["target_r2"])
    Pt = np.column_stack([Z[j] for j in parents])
    _standardise(mech_t, Pt, r2_t)
    noise_t = Noise("gaussian", math.sqrt(1.0 - r2_t))
    t = add(Node(list(parents), mech_t, noise_t), mech_t(Pt) + noise_t.sample(rng, n_pilot))

    # children of y
    children = []
    pool = coparents + parents
    for _ in range(n_ch):
        n_other = int(rng.integers(0, 3))
        others = sorted(int(x) for x in rng.choice(pool, size=min(n_other, len(pool)), replace=False))
        pa = sorted(others + [t])
        jt = pa.index(t)
        r2_c = _u(rng, k["child_r2"])
        noise_c = Noise("gaussian", math.sqrt(1.0 - r2_c))
        P = np.column_stack([Z[j] for j in pa])
        mech = None
        for attempt in range(30):
            kind = _pick(rng, k["child_kind"]) if attempt < 29 else "linear"
            m = len(pa)
            if kind == "linear":
                wc = 0.6 * rng.standard_normal(m)
                wc[jt] = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.2)
                cand = Mechanism("linear", m, {"w": wc.tolist(), "b": 0.0})
            elif kind == "tanh":
                wc = 0.8 * rng.standard_normal(m)
                wc[jt] = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.0)
                cand = Mechanism("tanh", m, {"w": wc.tolist(), "b": float(0.5 * rng.standard_normal())})
            else:
                h = int(rng.integers(3, 6))
                W = 1.5 * rng.standard_normal((m, h)) / math.sqrt(m)
                cand = Mechanism("mlp", m, {"W": W.tolist(), "c": (0.5 * rng.standard_normal(h)).tolist(),
                                            "v": rng.standard_normal(h).tolist()})
            raw = cand.raw(P)
            if not (np.all(np.isfinite(raw)) and raw.std() > 1e-3):
                continue
            _standardise(cand, P, r2_c)
            # z_y must carry real signal into the child: |corr| floor
            if abs(np.corrcoef(cand(P), Z[t])[0, 1]) < 0.25:
                continue
            slope = _max_slope(cand, P, jt)
            if slope > 0 and noise_c.sd / slope < k["sharpness_floor"]:
                continue
            mech = cand
            break
        if mech is None:
            raise RuntimeError("no child mechanism found")
        children.append(add(Node(pa, mech, noise_c), mech(P) + noise_c.sample(rng, n_pilot)))

    # distractors (outside the blanket): proxies of parents / co-parents, grandchildren of y
    for _ in range(n_dis):
        src_pool = parents + coparents + children
        n_src = int(rng.integers(1, 3))
        pa = sorted(int(x) for x in rng.choice(src_pool, size=n_src, replace=False))
        r2_d = _u(rng, (0.3, 0.8))
        P = np.column_stack([Z[j] for j in pa])
        kind = "linear" if rng.uniform() < 0.6 else "tanh"
        wd = rng.standard_normal(len(pa)) / math.sqrt(len(pa))
        cand = Mechanism(kind, len(pa), {"w": (wd * (1.5 if kind == "tanh" else 1.0)).tolist(), "b": 0.0})
        _standardise(cand, P, r2_d)
        noise_d = Noise("gaussian", math.sqrt(1.0 - r2_d))
        add(Node(pa, cand, noise_d), cand(P) + noise_d.sample(rng, n_pilot))

    # warps: strong on the Markov blanket, mixed elsewhere
    blanket = set(parents) | set(children)
    for c in children:
        blanket |= set(nodes[c].parents)
    blanket.discard(t)
    for j, node in enumerate(nodes):
        if j == t:
            continue
        if j in blanket:
            node.warp = _strong_warp(rng, k) if rng.uniform() < k["blanket_warp_prob"] else Warp()
        else:
            node.warp = _other_warp(rng, k)

    d = len(nodes)
    feature_nodes = [int(j) for j in rng.permutation([j for j in range(d) if j != t])]
    zt = _forward_target(nodes, t, 1_000_000, rng)
    thresholds = [float(np.quantile(zt, 0.5))]
    meta = {"design": DESIGN, "knobs": {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in k.items()},
            "stats": {"n_nodes": d, "n_parents": p, "n_children": n_ch, "n_coparents": n_co,
                      "n_distract": n_dis, "target_r2": r2_t, "nonlin_share": share, "pairs": pairs,
                      "child_kinds": [nodes[c].mechanism.kind for c in children],
                      "warps": {str(j): nodes[j].warp.kind for j in sorted(blanket)}}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)
