"""Cross-check the production oracle against an independent reference (``tests/reference_oracle.py``).

The reference was written from the SCM definition without reading ``bottomless/oracle.py``. Two methods:
- high-precision scipy.integrate.quad per row (epsabs = epsrel = 1e-13, break points at thresholds,
  modes and kinks, a tail-bounded window): tolerances |dP| <= 1e-7, |dF| <= 1e-7 for the posterior CDF,
  |d mean| <= 1e-7 * posterior sd, |d var| <= 2e-7 * var, |d log normaliser| <= 1e-7;
- importance sampling (1e5 draws) from the target's own prior: |d| <= 5 * max(SE, 1e-4) on every row. Where
  the prior proposal is unreliable (ESS < 1000, or > 1% of the weight on the outermost 0.1% of draws:
  posteriors far in the prior's tail or much narrower than the prior), its SE means nothing, so the reference
  redoes the row with a defensive mixture proposal (10% prior, 90% Student-t at the posterior modes) and the
  same test applies; every row must reach ESS >= ``MIN_ESS`` with the proposal used.

Rows: 200 drawn from the instance plus ~50 adversarial rows per instance (posterior straddling a class
threshold, the sharpest posteriors in a 1e5-row pool, extreme Markov-blanket feature values, target
residuals at the extremes expected in a 10^6-row private set, and prior/likelihood conflict). The oracle is
run twice: on those rows, and on a shuffled batch holding three copies of them (beyond its 512-row chunk).

Four instances, selected by required properties (``Spec``) so that coverage survives changes to the
generator's random stream, jointly cover binary, 3-class and regression; every mechanism kind as a child of
the target, including product children quadratic in the target (bimodal likelihoods, one with Laplace kinks);
Laplace and Student-t child noise; Laplace and Gaussian targets; every warp kind; and children with r2 in
(0.9, 0.95). A linear-Gaussian instance checks the reference itself against the closed form.

Runtime is about 60-80 s single-threaded, mostly importance sampling (1e5 draws x ~1,000 rows).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pytest
from scipy import stats

from bottomless.components import MECHANISM_KINDS
from bottomless.generator import GeneratorConfig, generate
from bottomless.oracle import Oracle
from bottomless.seeds import PUBLIC_TEST_KEY
from bottomless.seeds import rng as derive_rng

from reference_oracle import ReferenceOracle, linear_gaussian_posterior

N_RANDOM = 200
N_POOL = 100_000  # extremes near the 1e-5 quantile (the private set of 1e6 rows reaches 1e-6)
N_COPIES = 3  # the shuffled, tripled batch exceeds the oracle's 512-row chunk
IS_DRAWS = 100_000
QUAD_TOL_P = 1e-7
QUAD_TOL_MEAN_SD = 1e-7
QUAD_TOL_VAR_REL = 2e-7
QUAD_TOL_LOGNORM = 1e-7
IS_Z = 5.0
IS_FLOOR = 1e-4
MIN_ESS = 100.0  # the delta-method SE is only trusted above this effective sample size
CDF_OFFSETS = np.array([-0.3, -0.05, 0.0, 0.05, 0.3])  # posterior CDF probes around the true z
FAST = 200_000  # n_threshold_sample: thresholds only need to be fixed, not population quantiles to 1e-3

@dataclass(frozen=True)
class Spec:
    """An instance family: a generator config, the properties the cross-check needs from it, and the
    preferred candidate. Instance ids are ``ind-<name>-<k>``; ``preferred`` is tried first, then
    k = 0, 1, ...  Selecting by required properties keeps the coverage when the generator's random
    stream changes; the ids chosen are printed by ``test_instance_coverage``."""

    cfg: GeneratorConfig
    needs: frozenset
    preferred: int = 0


INSTANCES: dict[str, Spec] = {
    # binary; every warp kind; sharp children; a product child quadratic in the target, linear, threshold
    "bin-sharp-warp": Spec(GeneratorConfig(
        n_classes=2, warp_prob=1.0, child_r2=(0.9, 0.95), target_children=(3, 5), n_threshold_sample=FAST),
        frozenset({"child:product-quadratic", "child:linear", "child:threshold"}), 8),
    # 3-class; Laplace target; Laplace and Student-t children; a Laplace product child quadratic in the target
    # (bimodal likelihood with kinks); tanh child
    "tri-heavy": Spec(GeneratorConfig(
        n_classes=3, noise_weights={"laplace": 1.0, "student_t": 1.0}, target_noise="laplace", warp_prob=0.5,
        target_children=(3, 5), n_threshold_sample=FAST),
        frozenset({"child-noise:laplace", "child-noise:student_t", "child:tanh", "child:product-quadratic"}), 10),
    # regression; affine, exp and sinh warps on sharp tanh and mlp children
    "reg-warp-sharp": Spec(GeneratorConfig(
        task="regression", warp_prob=1.0, child_r2=(0.9, 0.95), target_children=(3, 4)),
        frozenset({"child:tanh", "child:mlp", "warp:affine", "warp:exp", "warp:sinh"}), 3),
    # regression; Laplace target; Laplace (kinked) children including a non-monotone mlp; no Student-t
    # (the generator excludes it for regression)
    "reg-heavy": Spec(GeneratorConfig(
        task="regression", noise_weights={"gaussian": 1.0, "laplace": 1.0}, target_noise="laplace",
        target_children=(3, 4)),
        frozenset({"child-noise:laplace", "child:mlp"}), 4),
}
MAX_CANDIDATES = 40

LINEAR_GAUSSIAN = Spec(GeneratorConfig(
    n_classes=3, mechanism_weights={"linear": 1.0}, warp_prob=1.0, child_r2=(0.9, 0.95), target_children=(3, 5),
    n_threshold_sample=FAST), frozenset({"child:linear"}), 0)


# ------------------------------------------------------------------------------------------- rows


def properties(inst) -> set[str]:
    t = inst.target
    tags = {f"target-noise:{inst.nodes[t].noise.family}",
            "task:regression" if inst.task == "regression" else f"task:{inst.n_classes}-class"}
    for c in inst.children(t):
        node = inst.nodes[c]
        tags |= {f"child:{node.mechanism.kind}", f"child-noise:{node.noise.family}"}
        j = node.parents.index(t)
        if node.mechanism.kind == "product" and any(
                int(i) == j and int(k) == j for i, k, _ in node.mechanism.params["pairs"]):
            tags.add("child:product-quadratic")
    tags |= {f"warp:{inst.nodes[b].warp.kind}" for b in _blanket(inst)}
    return tags


@lru_cache(maxsize=None)
def instance(name: str):
    """(instance id, instance): the first candidate whose properties include the spec's needs."""
    spec = INSTANCES.get(name, LINEAR_GAUSSIAN)
    order = [spec.preferred] + [k for k in range(MAX_CANDIDATES) if k != spec.preferred]
    for k in order:
        iid = f"ind-{name}-{k}"
        inst = generate(PUBLIC_TEST_KEY, iid, spec.cfg)
        if spec.needs <= properties(inst):
            return iid, inst
    raise AssertionError(f"{name}: no candidate among {MAX_CANDIDATES} has {sorted(spec.needs)}")


def _blanket(inst) -> list[int]:
    t = inst.target
    ch = inst.children(t)
    co = sorted({p for c in ch for p in inst.nodes[c].parents if p != t} - set(ch))
    return list(ch) + [p for p in inst.nodes[t].parents if p not in ch] + [p for p in co if p not in inst.nodes[t].parents]


def adversarial_latents(inst, iid: str) -> tuple[np.ndarray, list[str]]:
    """Latent rows built to be hard for a 1-D posterior integrator. Any x is a valid query: the posterior
    only needs the target's Markov blanket, so descendants of the children are left as sampled."""
    pool = inst.sample(N_POOL, derive_rng(PUBLIC_TEST_KEY, "oracle-independent", iid, "pool"))
    g = derive_rng(PUBLIC_TEST_KEY, "oracle-independent", iid, "adversarial")
    Zp = pool.Z
    t = inst.target
    tnode = inst.nodes[t]
    ch = sorted(inst.children(t))
    m = tnode.mean(Zp)
    eps_ch = {c: Zp[:, c] - inst.nodes[c].mean(Zp) for c in ch}

    def with_target(idx: np.ndarray, z_new: np.ndarray, child_noise: np.ndarray) -> np.ndarray:
        Z = Zp[idx].copy()
        Z[:, t] = z_new
        for c in ch:  # index order is topological, so a child that feeds another child is updated first
            Z[:, c] = inst.nodes[c].mean(Z) + child_noise * eps_ch[c][idx]
        return Z

    blocks, kinds = [], []
    # 1) mass straddling a class threshold, from sharp (noise-free children) and noisy children
    if inst.task == "classification":
        idx = g.choice(N_POOL, 12, replace=False)
        thr = np.array([inst.thresholds[i % len(inst.thresholds)] for i in range(12)])
        off = np.array([0.0, 0.0, 0.02, -0.02, 0.1, -0.1] * 2)
        noise = np.array([0.0, 1.0] * 6)
        blocks.append(with_target(idx, thr + off, noise))
        kinds += ["threshold"] * 12
    # 2) prior/likelihood conflict: children placed noise-free at a target value 1-3 prior sds away
    n_conf = 6 if inst.task == "classification" else 12
    idx = g.choice(N_POOL, n_conf, replace=False)
    shift = np.resize([1.0, -1.0, 2.0, -2.0, 3.0, -3.0], n_conf) * tnode.noise.sd
    blocks.append(with_target(idx, m[idx] + shift, np.zeros(n_conf)))
    kinds += ["conflict"] * n_conf
    # 3) the sharpest posteriors in the pool by a Fisher-information proxy at the true z
    info = np.zeros(N_POOL)
    for c in ch:
        node = inst.nodes[c]
        j = node.parents.index(t)
        P = Zp[:, node.parents]
        hstep = 1e-5
        Pp, Pm = P.copy(), P.copy()
        Pp[:, j] += hstep
        Pm[:, j] -= hstep
        slope = (node.mechanism(Pp) - node.mechanism(Pm)) / (2 * hstep)
        info += slope ** 2 / node.noise.sd ** 2
    sharp = np.argsort(info)[-12:]
    blocks.append(Zp[sharp])
    kinds += ["sharpest"] * 12
    # 4) extreme values of Markov-blanket features (children first)
    chosen: list[int] = []
    for b in _blanket(inst):
        for i in (int(np.argmin(Zp[:, b])), int(np.argmax(Zp[:, b]))):
            if i not in chosen and len(chosen) < 14:
                chosen.append(i)
    blocks.append(Zp[np.array(chosen)])
    kinds += ["extreme-feature"] * len(chosen)
    # 5) target residuals at the extremes a 10^6-row private set will contain, children noisy as sampled
    idx = g.choice(N_POOL, 12, replace=False)
    if tnode.noise.family == "laplace":
        b = tnode.noise.sd / math.sqrt(2.0)
        r = np.array([14, -14, 12, -12, 10, -10, 8, -8, 6, -6, 4, -4], dtype=float) * b
    else:
        r = np.array([5, -5, 4.5, -4.5, 4, -4, 3.5, -3.5, 3, -3, 2.5, -2.5]) * tnode.noise.sd
    blocks.append(with_target(idx, m[idx] + r, np.ones(12)))
    kinds += ["tail-residual"] * 12
    return np.vstack(blocks), kinds


@dataclass
class Case:
    name: str
    inst: object
    X: np.ndarray
    z_true: np.ndarray
    kinds: np.ndarray
    Q: np.ndarray
    ora: dict = field(default_factory=dict)
    ref: dict = field(default_factory=dict)
    imp: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)


@lru_cache(maxsize=None)
def case(name: str) -> Case:
    iid, inst = instance(name)
    rand = inst.sample(N_RANDOM, derive_rng(PUBLIC_TEST_KEY, "oracle-independent", iid, "random"))
    Zadv, kadv = adversarial_latents(inst, iid)
    Z = np.vstack([rand.Z, Zadv])
    X = inst.observe(Z)
    z_true = Z[:, inst.target]
    Q = z_true[:, None] + CDF_OFFSETS[None, :]
    c = Case(name, inst, X, z_true, np.array(["random"] * N_RANDOM + kadv), Q)

    t0 = time.perf_counter()
    ora = Oracle(inst)
    if inst.task == "classification":
        c.ora["P"], c.ora["err"] = ora.class_probs(X)
    else:
        c.ora["mean"], c.ora["var"], c.ora["err"] = ora.moments(X)
    post = ora.posterior(X, breaks=Q)
    c.ora["cdf"], c.ora["log_norm"] = post.cdf, post.log_norm
    c.seconds["oracle"] = time.perf_counter() - t0
    # the same rows again, three times over in a shuffled batch that spans several oracle chunks and mixes
    # sharp and broad posteriors; copy k of row i is compared with the reference like the first run
    perm = derive_rng(PUBLIC_TEST_KEY, "oracle-independent", iid, "batch").permutation(N_COPIES * len(X))
    src = np.tile(np.arange(len(X)), N_COPIES)[perm]
    if inst.task == "classification":
        big = ora.class_probs(X[src])[0]
    else:
        big = np.column_stack(ora.moments(X[src])[:2])
    big_cdf = ora.posterior(X[src], breaks=Q[src]).cdf
    c.ora["batch_src"], c.ora["batch"], c.ora["batch_cdf"] = src, big, big_cdf

    ref = ReferenceOracle(inst)
    t0 = time.perf_counter()
    c.ref = ref.quadrature(X, cdf_points=Q, moments=inst.task == "regression")
    c.seconds["quad"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    c.imp = ref.importance(X, n_draws=IS_DRAWS, cdf_points=Q,
                           rng=derive_rng(PUBLIC_TEST_KEY, "oracle-independent", iid, "importance"))
    c.seconds["importance"] = time.perf_counter() - t0
    return c


def _worst(values: np.ndarray, kinds: np.ndarray) -> str:
    i = int(np.unravel_index(np.argmax(values), values.shape)[0])
    return f"row {i} ({kinds[i]})"


# ------------------------------------------------------------------------------------------ tests


def test_instance_coverage():
    """The selected instances jointly cover every case the cross-check is meant to exercise."""
    tags: set[str] = set()
    for name in INSTANCES:
        iid, inst = instance(name)
        t = inst.target
        print(f"\n  {name}: {iid} (attempt {inst.meta.get('attempt', 0)}), target {inst.nodes[t].mechanism.kind}/"
              f"{inst.nodes[t].noise.family}, children "
              + ", ".join(f"{inst.nodes[c].mechanism.kind}/{inst.nodes[c].noise.family}/{inst.nodes[c].warp.kind}"
                          for c in inst.children(t)))
        tags |= properties(inst)
    assert {f"child:{k}" for k in MECHANISM_KINDS} <= tags
    assert "child:product-quadratic" in tags, "need a child that is quadratic in the target (bimodal likelihood)"
    assert {"child-noise:gaussian", "child-noise:laplace", "child-noise:student_t"} <= tags
    assert {"target-noise:gaussian", "target-noise:laplace"} <= tags
    assert {"warp:identity", "warp:affine", "warp:exp", "warp:sinh"} <= tags
    assert {"task:2-class", "task:3-class", "task:regression"} <= tags


def test_reference_matches_closed_form():
    """Validate the reference itself (and the oracle) on a linear-Gaussian instance: the posterior is
    Gaussian with a closed-form mean and variance."""
    _, inst = instance("lingauss")
    assert all(inst.nodes[c].mechanism.kind == "linear" for c in inst.children(inst.target))
    s = inst.sample(60, derive_rng(PUBLIC_TEST_KEY, "oracle-independent", "lingauss", "rows"))
    mu, var = linear_gaussian_posterior(inst, s.X)
    sd = np.sqrt(var)
    F = stats.norm.cdf((np.asarray(inst.thresholds)[None, :] - mu[:, None]) / sd[:, None])
    P_cf = np.diff(np.hstack([np.zeros((len(mu), 1)), F, np.ones((len(mu), 1))]), axis=1)
    Q = mu[:, None] + sd[:, None] * np.array([-3.0, -1.0, 0.0, 0.5, 2.0])
    F_cf = stats.norm.cdf((Q - mu[:, None]) / sd[:, None])
    ref = ReferenceOracle(inst).quadrature(s.X, cdf_points=Q, moments=True)
    assert np.max(np.abs(ref["P"] - P_cf)) < 1e-11
    assert np.max(np.abs(ref["cdf"] - F_cf)) < 1e-11
    assert np.max(np.abs(ref["mean"] - mu) / sd) < 1e-10
    assert np.max(np.abs(ref["var"] - var) / var) < 1e-10
    P_o, _ = Oracle(inst).class_probs(s.X)
    print(f"\n  linear-Gaussian closed form: ref max|dP| {np.max(np.abs(ref['P'] - P_cf)):.1e}, "
          f"max|dF| {np.max(np.abs(ref['cdf'] - F_cf)):.1e}, max|dmean|/sd {np.max(np.abs(ref['mean'] - mu) / sd):.1e}, "
          f"max|dvar|/var {np.max(np.abs(ref['var'] - var) / var):.1e}; oracle max|dP| {np.max(np.abs(P_o - P_cf)):.1e}")
    assert np.max(np.abs(P_o - P_cf)) < QUAD_TOL_P


@pytest.mark.parametrize("name", list(INSTANCES))
def test_reference_is_self_consistent(name):
    """The reference's own error budget: QUADPACK's abserr (relative to the normaliser, or to sd / var for
    the moments), QUADPACK status, and the window's tail bound."""
    c = case(name)
    flagged = [i for i, f in enumerate(c.ref["flags"]) if f]
    print(f"\n  {name}: ref rel_err max {c.ref['rel_err'].max():.1e}, tail bound max {c.ref['tail_bound'].max():.1e}, "
          f"rows with QUADPACK flags {len(flagged)}, rows with >1 mode {int((c.ref['n_modes'] > 1).sum())}")
    assert np.max(c.ref["rel_err"]) < 1e-9, _worst(c.ref["rel_err"], c.kinds)
    assert np.max(c.ref["tail_bound"]) < 1e-15, _worst(c.ref["tail_bound"], c.kinds)
    assert not flagged, [(i, c.kinds[i], c.ref["flags"][i]) for i in flagged[:5]]


@pytest.mark.parametrize("name", list(INSTANCES))
def test_oracle_matches_quadrature(name):
    c = case(name)
    report = [f"{name}: {len(c.X)} rows, oracle {c.seconds['oracle']:.2f}s, ref quad {c.seconds['quad']:.1f}s"]
    if c.inst.task == "classification":
        dP = np.abs(c.ora["P"] - c.ref["P"])
        dPb = np.abs(c.ora["batch"] - c.ref["P"][c.ora["batch_src"]])
        report.append(f"max|dP| = {dP.max():.2e} at {_worst(dP, c.kinds)} (shuffled x{N_COPIES} batch {dPb.max():.2e})")
        assert max(dP.max(), dPb.max()) <= QUAD_TOL_P, report
    else:
        sd = np.sqrt(c.ref["var"])
        dm = np.abs(c.ora["mean"] - c.ref["mean"]) / sd
        dv = np.abs(c.ora["var"] - c.ref["var"]) / c.ref["var"]
        src = c.ora["batch_src"]
        dmb = np.abs(c.ora["batch"][:, 0] - c.ref["mean"][src]) / sd[src]
        dvb = np.abs(c.ora["batch"][:, 1] - c.ref["var"][src]) / c.ref["var"][src]
        report.append(f"max|dmean|/sd = {dm.max():.2e} at {_worst(dm, c.kinds)}; max|dvar|/var = {dv.max():.2e} "
                      f"(shuffled x{N_COPIES} batch {dmb.max():.2e}, {dvb.max():.2e})")
        assert max(dm.max(), dmb.max()) <= QUAD_TOL_MEAN_SD, report
        assert max(dv.max(), dvb.max()) <= QUAD_TOL_VAR_REL, report
    dF = np.abs(c.ora["cdf"] - c.ref["cdf"])
    dFb = np.abs(c.ora["batch_cdf"] - c.ref["cdf"][c.ora["batch_src"]])
    dL = np.abs(c.ora["log_norm"] - c.ref["log_norm"])
    report.append(f"max|dF| = {dF.max():.2e} at {_worst(dF, c.kinds)} (shuffled batch {dFb.max():.2e}); "
                  f"max|dlogZ| = {dL.max():.2e}")
    print("\n  " + "; ".join(report))
    assert max(dF.max(), dFb.max()) <= QUAD_TOL_P, report
    assert dL.max() <= QUAD_TOL_LOGNORM, report


@pytest.mark.parametrize("name", list(INSTANCES))
def test_oracle_matches_importance_sampling(name):
    c = case(name)
    mix = c.imp["proposal"] == "mixture"
    report = [f"{name}: IS {c.seconds['importance']:.1f}s, prior-proposal ESS min {c.imp['ess_prior'].min():.1f}, "
              f"{int(mix.sum())} rows on the mixture proposal "
              f"({', '.join(f'{k}:{int((c.kinds[mix] == k).sum())}' for k in sorted(set(c.kinds[mix])))}), "
              f"ESS used min {c.imp['ess'].min():.0f}"]
    assert c.imp["ess"].min() >= MIN_ESS, report
    if c.inst.task == "classification":
        z = np.abs(c.ora["P"] - c.imp["P"]) / np.maximum(c.imp["P_se"], IS_FLOOR)
    else:
        sd = np.sqrt(c.ora["var"])
        z = (np.abs(c.ora["mean"] - c.imp["mean"]) / np.maximum(c.imp["mean_se"], IS_FLOOR * sd))[:, None]
    zF = np.abs(c.ora["cdf"] - c.imp["cdf"]) / np.maximum(c.imp["cdf_se"], IS_FLOOR)
    zz = np.max(np.hstack([z, zF]), axis=1)
    report.append(f"max |d|/max(SE, 1e-4) = {zz.max():.2f} at {_worst(zz, c.kinds)}"
                  + (f" (mixture rows: {zz[mix].max():.2f})" if mix.any() else ""))
    print("\n  " + "; ".join(report))
    assert zz.max() <= IS_Z, report
