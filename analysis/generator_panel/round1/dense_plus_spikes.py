"""Design "dense_plus_spikes": a dense, near-linear Markov blanket plus 1-3 low-dimensional nonlinear spikes.

Structure (v0.4):
- The target has 6-10 parents entering linearly with comparable, mixed-sign weights. Most parents are
  noisy copies of 1-3 shared upstream factors, so the signal sits partly in contrasts between
  correlated columns. 3-6 children are linear in z_y plus 1-2 strong co-parents ("explaining away":
  a child's evidence is x_c - b * x_co). The Bayes log-odds therefore has a large dense oblique part
  that the logistic starter gets and default trees learn poorly at N = 3,000.
- On top, 1-3 "spikes" that a linear model misses, drawn per instance from a menu (at least one is
  inside the target mechanism):
    parent level (inside f_y):  square q*x_i^2, interaction q*x_i*x_k  (product mechanism)
                                smooth step or bump in one parent      (sparse MLP mechanism)
    child level:                quadratic child q*(z_y - v)^2, sharp threshold child, gated child
                                z_y * (1 + q*co) (evidence strength depends on a co-parent).
- The spike share kappa of the target mechanism's variance is drawn per instance (range per family).
- 30% of non-target columns get a monotone warp (affine / exp / sinh); non-target noise is Gaussian,
  Laplace or Student-t; target noise is Gaussian or Laplace; 0-2 distractor descendants.

Exactness: only the existing Node/Mechanism/Noise/Warp classes are used; every non-target node is
observed; noise is additive with a known density; warps are monotone and observational; the label is
the median threshold of the continuous z_y, which children consume. Instance.validate() runs in
Instance.__post_init__; the generator's stability check and the children's sharpness floor are reused.
"""

from __future__ import annotations

import math

import numpy as np

from bottomless import GENERATOR_VERSION
from bottomless.components import Mechanism, Noise, Warp
from bottomless.generator import UnstableInstance, _forward_target, _max_slope, _stability_check
from bottomless.scm import Instance, Node
from bottomless.seeds import rng as derive_rng

DESIGN = "dense_plus_spikes"
DESIGN_VERSION = "0.4"
N_PILOT = 50_000
N_THRESHOLD = 1_000_000
SHARPNESS_FLOOR = 0.05

# per-instance ranges (final, v0.4: iteration 3 plus a per-family spike share)
N_UP = (1, 3)
N_PARENTS = (6, 10)
N_COPARENTS = (1, 3)
N_CHILDREN = (3, 6)
N_DISTRACT = (0, 2)
TARGET_R2 = (0.82, 0.94)
LIN_CHILD_R2 = (0.6, 0.85)
SPIKE_CHILD_R2 = (0.65, 0.88)
# spike share of the target mechanism's variance, per family: smooth squares / products give less
# headroom per unit share than sharp steps / bumps, which default trees also pick up more easily
KAPPA = {"product": (0.4, 0.55), "mlp": (0.28, 0.42)}
WARP_PROB = 0.3
NOISE_WEIGHTS = {"gaussian": 0.6, "laplace": 0.2, "student_t": 0.2}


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
        nu = float(r.uniform(5.0, 12.0)) if family == "student_t" else None
        return Noise(family, sd, nu)

    def root(self, family: str | None = None) -> int:
        nz = self.noise(1.0, family)
        self.nodes.append(Node([], None, nz))
        self.Z.append(nz.sample(self.rng, N_PILOT))
        return len(self.nodes) - 1

    def P(self, parents: list[int]) -> np.ndarray:
        return np.column_stack([self.Z[p] for p in parents])

    def add(self, parents: list[int], mech: Mechanism, r2: float, family: str | None = None,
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


def _target_mechanism(b: _Builder, pa: list[int], spikes: list[dict], kappa: float) -> Mechanism:
    """Dense linear part over all parents plus the parent-level spikes, mixed at variance share kappa."""
    r = b.rng
    p = len(pa)
    P = b.P(pa)
    w = _signed(r, 0.5, 1.0, p)
    lin = P @ w
    kinds = {s["kind"] for s in spikes}
    if not spikes:
        return Mechanism("linear", p, {"w": w, "b": 0.0})
    if kinds <= {"square", "interaction"}:
        unit = np.zeros(P.shape[0])
        pairs = []
        for s in spikes:
            i, k = (s["i"], s["i"]) if s["kind"] == "square" else tuple(sorted((s["i"], s["k"])))
            q = float(_signed(r, 0.7, 1.3))
            pairs.append([i, k, q])
            unit = unit + q * P[:, i] * P[:, k]
        lam = math.sqrt(kappa / (1 - kappa) * lin.var() / unit.var())
        pairs = [[i, k, q * lam] for i, k, q in pairs]
        return Mechanism("product", p, {"w": w, "b": 0.0, "pairs": pairs})
    # sparse MLP: near-linear units (small input weight) plus sharp step / bump units on single parents
    eps = 0.12
    W_cols, c, v = [], [], []
    for i in range(p):
        col = np.zeros(p)
        col[i] = eps
        W_cols.append(col)
        c.append(0.0)
        v.append(w[i] / eps)
    n_lin = len(v)
    for s in spikes:
        i = s["i"]
        g = float(r.uniform(2.0, 5.0))
        amp = float(_signed(r, 0.8, 1.2))
        col = np.zeros(p)
        col[i] = g
        if s["kind"] == "step":
            thr = float(r.uniform(-0.8, 0.8))
            W_cols.append(col)
            c.append(-g * thr)
            v.append(amp)
            s["thr"] = thr
        else:  # bump
            centre = float(r.uniform(-0.6, 0.6))
            half = float(r.uniform(0.4, 0.8))
            for edge, sign in ((centre - half, 1.0), (centre + half, -1.0)):
                W_cols.append(col.copy())
                c.append(-g * edge)
                v.append(sign * amp)
            s["centre"], s["half"] = centre, half
    W = np.column_stack(W_cols)
    c = np.array(c)
    v = np.array(v)
    H = np.tanh(P @ W + c)
    lin_part = H[:, :n_lin] @ v[:n_lin]
    spike_part = H[:, n_lin:] @ v[n_lin:]
    lam = math.sqrt(kappa / (1 - kappa) * lin_part.var() / spike_part.var())
    v[n_lin:] *= lam
    return Mechanism("mlp", p, {"W": W, "c": c, "v": v})


def _random_warp(r: np.random.Generator) -> Warp:
    if r.uniform() >= WARP_PROB:
        return Warp()
    kind = ["affine", "exp", "sinh"][int(r.integers(3))]
    if kind == "affine":
        a = float(r.choice([-1.0, 1.0]) * math.exp(r.uniform(math.log(0.2), math.log(5.0))))
        return Warp("affine", a, float(3.0 * r.standard_normal()))
    if kind == "exp":
        return Warp("exp", float(r.uniform(0.3, 0.7)))
    return Warp("sinh", float(r.uniform(0.5, 1.5)))


def _build(r: np.random.Generator, instance_id: str) -> Instance:
    b = _Builder(r)
    ri = lambda lo_hi: int(r.integers(lo_hi[0], lo_hi[1] + 1))  # noqa: E731

    # 1. upstream roots (they correlate the target's parents)
    up = [b.root() for _ in range(ri(N_UP))]

    # 2. target parents: roots or noisy linear/tanh functions of 1-2 upstream nodes
    pa = []
    for _ in range(ri(N_PARENTS)):
        if r.uniform() < 0.3:
            pa.append(b.root())
            continue
        src = sorted(int(u) for u in r.choice(up, size=int(r.integers(1, min(2, len(up)) + 1)), replace=False))
        kind = "linear" if r.uniform() < 0.7 else "tanh"
        wv = r.standard_normal(len(src)) / math.sqrt(len(src))
        params = {"w": wv if kind == "linear" else 1.5 * wv, "b": 0.0 if kind == "linear" else float(0.3 * r.standard_normal())}
        pa.append(b.add(src, Mechanism(kind, len(src), params), float(r.uniform(0.4, 0.8))))

    # 3. co-parents of the children (roots or linear in an upstream node)
    co = []
    for _ in range(ri(N_COPARENTS)):
        if r.uniform() < 0.5:
            co.append(b.root())
        else:
            u = int(r.choice(up))
            co.append(b.add([u], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), float(r.uniform(0.2, 0.5))))

    # 4. spikes: 1-3 in total, parent-level ones share one target mechanism family
    n_ch = ri(N_CHILDREN)
    n_spikes = int(r.choice([1, 2, 2, 3]))
    family = "product" if r.uniform() < 0.5 else "mlp"
    parent_menu = ["square", "square", "interaction"] if family == "product" else ["step", "bump"]
    child_menu = ["child_quadratic", "child_threshold", "child_gated"]
    spikes: list[dict] = []
    n_child_spikes = 0
    for n_done in range(n_spikes):
        if n_done == 0 or r.uniform() < 0.65 or n_child_spikes >= min(2, n_ch - 2):
            kind = parent_menu[int(r.integers(len(parent_menu)))]
            i = int(r.integers(len(pa)))
            s = {"kind": kind, "i": i}
            if kind == "interaction":
                s["k"] = int(r.choice([k for k in range(len(pa)) if k != i]))
            spikes.append(s)
        else:
            spikes.append({"kind": child_menu[int(r.integers(len(child_menu)))]})
            n_child_spikes += 1
    parent_spikes = [s for s in spikes if not s["kind"].startswith("child")]
    child_spikes = [s for s in spikes if s["kind"].startswith("child")]
    kappa = float(r.uniform(*KAPPA[family])) if parent_spikes else 0.0

    # 5. the target
    t_mech = _target_mechanism(b, pa, parent_spikes, kappa)
    t_family = "gaussian" if r.uniform() < 0.75 else "laplace"
    t = b.add(pa, t_mech, float(r.uniform(*TARGET_R2)), family=t_family)
    zt = b.Z[t]
    med = float(np.median(zt))

    # 6. children: linear evidence plus the child-level spikes
    others = up + pa + co
    kinds = ["linear"] * (n_ch - len(child_spikes)) + [s["kind"] for s in child_spikes]
    order = r.permutation(len(kinds))
    for idx in order:
        kind = kinds[int(idx)]
        n_co = int(r.integers(1, 3)) if kind == "linear" else int(kind == "child_gated" or r.uniform() < 0.4)
        cps = [int(x) for x in r.choice(co + pa, size=min(n_co, len(co + pa)), replace=False)]
        parents = [t] + cps
        if kind == "linear":
            wv = np.concatenate([[float(_signed(r, 0.8, 1.2))], _signed(r, 0.7, 1.4, len(cps))])
            mech = Mechanism("linear", len(parents), {"w": wv, "b": 0.0})
            b.add(parents, mech, float(r.uniform(*LIN_CHILD_R2)), target_input=0)
            continue
        spec = next(s for s in child_spikes if s["kind"] == kind and "done" not in s)
        spec["done"] = True
        r2 = float(r.uniform(*SPIKE_CHILD_R2))
        if kind == "child_quadratic":
            vertex = med + float(r.uniform(-0.6, 0.6))
            q = 1.0
            wv = np.concatenate([[-2.0 * q * vertex], 0.4 * r.standard_normal(len(cps))])
            mech = Mechanism("product", len(parents), {"w": wv, "b": 0.0, "pairs": [[0, 0, q]]})
            spec["vertex"] = vertex
        elif kind == "child_threshold":
            k = float(r.uniform(3.0, 8.0))
            at = med + float(_signed(r, 0.3, 1.0))
            wv = np.concatenate([[k], 0.5 * k * r.standard_normal(len(cps))])
            mech = Mechanism("threshold", len(parents), {"w": wv, "b": -k * at})
            spec["at"], spec["steep"] = at, k
        else:  # child_gated: z_y * (1 + q * co); its evidence strength depends on the co-parent
            q = float(_signed(r, 0.8, 1.5))
            wv = np.array([float(_signed(r, 0.3, 0.8)), 0.3 * float(r.standard_normal())])
            mech = Mechanism("product", 2, {"w": wv, "b": 0.0, "pairs": [[0, 1, q]]})
        b.add(parents, mech, r2, target_input=0)
        spec.pop("done")

    # 7. distractors: descendants of non-target nodes (not in the blanket)
    d_now = len(b.nodes)
    for _ in range(ri(N_DISTRACT)):
        pool = [j for j in range(len(b.nodes)) if j != t]
        src = sorted(int(x) for x in r.choice(pool, size=int(r.integers(1, 3)), replace=False))
        kind = "linear" if r.uniform() < 0.6 else "tanh"
        wv = r.standard_normal(len(src)) / math.sqrt(len(src))
        params = {"w": wv if kind == "linear" else 1.5 * wv, "b": 0.0 if kind == "linear" else float(0.3 * r.standard_normal())}
        b.add(src, Mechanism(kind, len(src), params), float(r.uniform(0.3, 0.8)))

    nodes = b.nodes
    d = len(nodes)
    for j in range(d):
        if j != t:
            nodes[j].warp = _random_warp(r)
    feature_nodes = [int(j) for j in r.permutation([j for j in range(d) if j != t])]
    zt_big = _forward_target(nodes, t, N_THRESHOLD, r)
    thresholds = [float(np.quantile(zt_big, 0.5))]
    children = [c for c in range(d) if t in nodes[c].parents]
    meta = {"design": DESIGN, "design_version": DESIGN_VERSION, "generator_version": GENERATOR_VERSION,
            "stats": {"n_nodes": d, "target_parents": len(pa), "target_children": len(children),
                      "coparents": len(co), "distractors": d - d_now, "target_mechanism": t_mech.kind,
                      "target_noise": t_family, "kappa": round(kappa, 4),
                      "spikes": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}
                                 for s in spikes],
                      "warped": sum(nodes[j].warp.kind != "identity" for j in range(d))}}
    return Instance(instance_id, "classification", 2, nodes, t, thresholds, feature_nodes, meta)


def make_instance(key: bytes, instance_id: str, max_attempts: int = 10) -> Instance:
    """Deterministic from rng(key, "instance", instance_id, "structure"); unstable builds retry on
    (..., "structure", "attempt<k>") exactly as bottomless.generator.generate does."""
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
