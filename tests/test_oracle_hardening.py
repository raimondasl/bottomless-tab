"""Regression tests for the oracle audit's numerics findings (N1-N6), for the gaps the round-1 verifiers found
(three roots in one kink cell, sharp features below one noise scale, rows that aborted or padded a batch) and for
those the round-2 verifiers found (rows with many hidden units that skipped the cell-by-cell check, a bump from many
children inside one cell, the prior's mode between Kronrod nodes, a round-off estimate that vanished at the prior
mean, a huge finite feature that aborted a batch): on each case the oracle returns the right answer or says it
cannot (err above the budget, a warning, or OracleError naming the rows), never a silently wrong one.

Truths come from the independent reference (tests/reference_oracle.py), from scipy.integrate.quad, or, for sharp
features the reference does not resolve, from a brute-force composite Gauss-Legendre rule graded around the
feature, with every density written out here.
"""

from __future__ import annotations

import json
import math
import tracemalloc
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from scipy.special import logsumexp

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, QuadConfig, _LogPost, checked_class_probs
from bottomless.scm import Instance, Node
from bottomless.seeds import REPO_ROOT
from harness.scorer import ScoringSets, score_predictions

from helpers import make_rng
from reference_oracle import ReferenceOracle

BUDGET = QuadConfig().error_budget
GL_X, GL_W = np.polynomial.legendre.leggauss(20)
CARDS = sorted(p.stem for p in (REPO_ROOT / "instances").glob("*.json"))


def card(iid: str) -> Instance:
    return Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))


def child_mean(inst, z, c, zt):
    node = inst.nodes[c]
    P = z[node.parents].copy()
    P[node.parents.index(inst.target)] = zt
    return float(node.mechanism(P[None, :])[0])


def with_prior_mean(inst, z, mu):
    """Move one target parent so that f_y(pa_y) = mu."""
    tn = inst.nodes[inst.target]
    for p in tn.parents:
        def gap(v, p=p):
            zz = z.copy()
            zz[p] = v
            return float(tn.mechanism(zz[None, tn.parents])[0]) - mu
        try:
            v = optimize.brentq(gap, -60.0, 60.0, xtol=1e-14)
        except ValueError:
            continue
        out = z.copy()
        out[p] = v
        return out
    raise AssertionError("no target parent reaches the requested prior mean")


def resimulate(inst, z, node, value):
    """Set one latent value and recompute every later node with its own noise draw (descendants follow)."""
    eps = np.array([z[j] - inst.nodes[j].mean(z[None, :])[0] for j in range(inst.d)])
    out = z.copy()
    out[node] = value
    for j in range(node + 1, inst.d):
        out[j] = inst.nodes[j].mean(out[None, :])[0] + eps[j]
    return out


def graded_probs(logf, lo, hi, thresholds, cuts=(), features=(), panels=8):
    """Brute-force class probabilities of the density exp(logf) on [lo, hi]: composite Gauss-Legendre (20 nodes,
    `panels` panels per piece), the pieces split at the thresholds and cuts and graded around every feature
    (centre, width) at centre +- width 2^k / 4, so each piece is smooth on its own scale."""
    pts = [lo, hi, *thresholds, *cuts]
    for c, w in features:
        pts.append(c)
        k = w / 4.0
        while k < hi - lo:
            pts += [c - k, c + k]
            k *= 2.0
    pts = np.unique(np.clip(pts, lo, hi))
    a, b = pts[:-1], pts[1:]
    e = np.linspace(0.0, 1.0, panels + 1)
    pa, pb = (a[:, None] + (b - a)[:, None] * e[:-1]).ravel(), (a[:, None] + (b - a)[:, None] * e[1:]).ravel()
    z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
    lw = logf(z) + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)
    cls = np.repeat(np.searchsorted(thresholds, 0.5 * (a + b)), panels)
    total = logsumexp(lw)
    return np.array([math.exp(logsumexp(lw[cls == k]) - total) for k in range(len(thresholds) + 1)])


def graded_mass(logf, lo, hi, features=(), panels=8):
    """Brute-force integral of exp(logf) on [lo, hi], graded around the features as in graded_probs."""
    pts = [lo, hi]
    for c, w in features:
        pts.append(c)
        k = w / 4.0
        while k < hi - lo:
            pts += [c - k, c + k]
            k *= 2.0
    pts = np.unique(np.clip(pts, lo, hi))
    a, b = pts[:-1], pts[1:]
    e = np.linspace(0.0, 1.0, panels + 1)
    pa, pb = (a[:, None] + (b - a)[:, None] * e[:-1]).ravel(), (a[:, None] + (b - a)[:, None] * e[1:]).ravel()
    z = (0.5 * (pa + pb))[:, None] + (0.5 * (pb - pa))[:, None] * GL_X
    return math.exp(logsumexp(logf(z) + np.log(0.5 * (pb - pa))[:, None] + np.log(GL_W)))


# N1: a dominant mode outside the initial window -------------------------------------------------------
@pytest.mark.parametrize("iid,child,mu,beyond", [("pool-029", 20, -20.0, 100.0), ("pool-029", 20, 20.0, 200.0),
                                                 ("pool-035", 23, -20.0, 200.0), ("pool-035", 21, 20.0, 100.0)])
def test_far_mode_behind_a_valley_is_found(iid, child, mu, beyond):
    """Audit N1: the prior mean is pushed 40 prior sds away and a saturating (mlp) child is observed far beyond its
    range, so the dominant mode sits on the other side of the threshold, outside the initial window and behind a
    valley hundreds of nats deep. The old window search returned the wrong class with P = 1 and err = 0 on all
    four rows."""
    inst = card(iid)
    z = with_prior_mean(inst, inst.sample(1, make_rng("hardening", "far-mode", iid)).Z[0], mu)
    f_lo, f_hi = child_mean(inst, z, child, -200.0), child_mean(inst, z, child, 200.0)
    far, near = (f_hi, f_lo) if mu < 0 else (f_lo, f_hi)
    z[child] = far + np.sign(far - near) * beyond  # favours the side opposite the prior mean
    X = inst.observe(z[None, :])
    P, err = Oracle(inst).class_probs(X, strict=True)
    ref = ReferenceOracle(inst).quadrature(X)  # it used to overflow on these rows (N6)
    assert ref["tail_bound"][0] < 1e-15 and not ref["flags"][0]
    assert P[0, 1 if mu < 0 else 0] > 1 - 1e-12  # all the mass sits on the far mode's side of the threshold
    assert np.abs(P - ref["P"]).max() < 1e-9, (P, ref["P"])
    assert err[0] <= BUDGET


@pytest.mark.parametrize("iid", CARDS)
def test_ordinary_rows_take_the_fast_path(iid):
    """On SCM rows of the admitted cards: the certified tail never widens the window (rows pass at the first window,
    or through the certified band for the Laplace target of pool-009), so the grid, mass interval and maximum are
    those of a run without the certificate; no row is checked cell by cell, gets sharp-unit edges or is flagged;
    and err (the larger of K15 - G7, the certified tail and the round-off estimate) stays near round-off."""
    inst = card(iid)
    X = inst.sample(512, make_rng("hardening", "tail", iid)).X
    o = Oracle(inst)
    lp = _LogPost(inst, inst.latents_from_features(X))
    lo, hi, m, info = o._locate(lp)
    lo0, hi0, m0, _ = Oracle(inst, QuadConfig(tail_margin=-np.inf))._locate(lp)
    assert np.array_equal(lo, lo0) and np.array_equal(hi, hi0) and np.array_equal(m, m0)
    assert info["refined"][0].size == 0 and not info["flagged"].any() and not info["dead"].any()
    zr, _, zflag = lp.zones(np.arange(512), lo, hi, m, o.cfg)
    assert zr.size == 0 and not zflag.any()
    post = o.posterior(X, breaks=np.asarray(inst.thresholds), strict=True)
    rel = info["log_tail"] - post.log_norm
    assert rel.max() < -o.cfg.tail_margin + 5.0, rel.max()
    assert post.err.max() < 1e-12
    assert np.all(post.panels == o.cfg.panels)


# N2: a narrow dominant peak between grid points ---------------------------------------------------------
def narrow_peak_instance(b: float, centre: float, sd_prior: float = 2.0, ratio: float = 6.3) -> Instance:
    """The audit's synthetic card: a broad prior times a tanh child whose likelihood is a plateau ~20 nats below a
    peak of width ~1 / (ratio * b) at z = centre. It passes Instance.validate but breaks the generator's sharpness
    floor by orders of magnitude."""
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", sd_prior)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * centre}), Noise("gaussian", 1.0 / ratio))]
    return Instance("synthetic-narrow", "classification", 2, nodes, 1, [0.5], [0, 2])


def narrow_peak_truth(b, centre, sd_prior=2.0, ratio=6.3, thr=0.5):
    f = lambda z: stats.norm.pdf(z, 0, sd_prior) * np.exp(-0.5 * (ratio * np.tanh(b * (z - centre))) ** 2)
    w = 60 / (ratio * b)
    cuts = sorted([-12 * sd_prior, centre - w, centre, centre + w, thr, 12 * sd_prior])
    parts = [integrate.quad(f, a, e, limit=1000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    return sum(p for p, e in zip(parts, cuts[1:]) if e <= thr) / sum(parts)


@pytest.mark.parametrize("b", [128.0, 2048.0, 8192.0, 1e6])
@pytest.mark.parametrize("centre", [0.06, 0.0137, 0.03])
def test_narrow_peak_is_resolved_or_flagged(b, centre):
    """Audit N2: the old grid only densified around its own maximum, so this peak was missed (P0 0.599 against
    0.99990) with err ~ 1e-16. Now: correct to 1e-9, or err says it is not."""
    inst = narrow_peak_instance(b, centre)
    X = inst.observe(np.zeros((1, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        P, err = Oracle(inst).class_probs(X)
    d = abs(P[0, 0] - narrow_peak_truth(b, centre))
    assert d <= max(1e-9, err[0]), (P[0, 0], d, err[0])
    assert d <= 1e-9  # the current implementation resolves all of these


def test_dominant_peak_outside_the_hull_is_found():
    """The resolution rule's own job: a narrow child peak 10 prior sds out rises 60 nats above the child's plateau, 10
    nats above the density at the prior mean, and carries about 40% of the mass, although every scan point near it
    sits 50 nats below the grid maximum, outside the 40-nat hull. Only bisecting the cell whose upper bound comes
    within 40 nats of the maximum finds it."""
    b, centre, ratio = 1e4, 10.0, math.sqrt(120.0)
    inst = narrow_peak_instance(b, centre, sd_prior=1.0, ratio=ratio)
    P, err = Oracle(inst).class_probs(inst.observe(np.zeros((1, 3))), strict=True)
    T = narrow_peak_truth(b, centre, sd_prior=1.0, ratio=ratio)
    assert 0.3 < 1.0 - T < 0.6 and abs(P[0, 0] - T) < 1e-9, (P[0, 0], T, err[0])


def test_gaussian_cell_rule_tightens_with_the_residual():
    """Round-2 review verifier: the |r| part of the Gaussian 1-nat rule had no test. A Gaussian child sits 200 noise sds
    from its observed value except on a narrow mlp bump (0.45 sd high, total variation 0.9 sd) at z = 11, which lifts
    its log density by ~90 nats there, so the bump holds nearly all the mass although every scan point near it is far
    below the maximum. With the rule at T / s (the round-1 rule, blind to |r|) the round-2 code gave P0 = 0.9999997
    against 5.7e-11. The mass interval now also covers every cell that can matter, which resolves this row even with
    that rule, so the test pins the answer more than the rule."""
    R, d, z1, h, W = 200.0, 0.45, 11.0, 0.004, 1e4
    mlp = Mechanism("mlp", 1, {"W": [[W, W]], "c": [-W * (z1 - h), -W * (z1 + h)], "v": [d / 2, -d / 2]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mlp, Noise("gaussian", 1.0))]
    inst = Instance("large-r-bump", "classification", 2, nodes, 1, [5.0], [0, 2])
    P, err = Oracle(inst).class_probs(np.array([[0.0, R]]), strict=True)
    f = lambda z: (d / 2) * (np.tanh(W * (z - z1 + h)) - np.tanh(W * (z - z1 - h)))  # noqa: E731
    T = graded_probs(lambda z: -0.5 * z * z - 0.5 * (R - f(z)) ** 2, -15.0, 15.0, [5.0],
                     features=[(z1 - h, 1.0 / W), (z1 + h, 1.0 / W)])
    assert T[0] < 1e-9 and abs(P[0, 0] - T[0]) < 1e-12, (P[0], T, err[0])


@pytest.mark.parametrize("case,cfg", [("kinks", QuadConfig(max_kink_cells=2)), ("kinks", QuadConfig(max_kink_depth=3)),
                                      ("zones", QuadConfig(max_refine_points=5)),
                                      ("resolve", QuadConfig(max_refine_depth=3)),
                                      ("resolve", QuadConfig(max_refine_points=3))])
def test_caps_flag_the_row(case, cfg):
    """Round-2 review verifier: four caps had no test. Each row is resolved with the default caps and flagged (err =
    inf, a warning naming it) when its cap is tight: kink cells and depth (the three-root card), zone edges (a sharp
    step), and bisection depth and points (the narrow peak outside the hull). The kink caps are backed by the node
    check and the zone cap shares max_refine_points with the bisection, so for those the test pins the flag, not which
    rule raised it."""
    if case == "kinks":
        inst = three_root_instance(5e-5, -0.3, 0.2)
        X = np.array([[0.0, float(inst.nodes[2].mechanism(np.array([[-0.3]]))[0])]])
    elif case == "zones":
        inst, X = step_instance("gaussian", 0.99, 1e6, 0.42), np.array([[0.0, 4.0]])
    else:
        inst = narrow_peak_instance(1e4, 10.0, sd_prior=1.0, ratio=math.sqrt(120.0))
        X = inst.observe(np.zeros((1, 3)))
    _, err = Oracle(inst).class_probs(X, strict=True)
    assert err[0] <= BUDGET
    with pytest.warns(RuntimeWarning, match="rows 0$"):
        _, err = Oracle(inst, cfg).class_probs(X)
    assert np.isinf(err[0])


def hidden_bump_instance(pairs: int, z1: float, z2: float, r0: float = 20.0, change: float = 0.99):
    """The round-2 adversarial verifier's card: prior N(0, 1) and 2 x pairs Gaussian children (sd 1), each a step
    A tanh(+-W (z - z_k)) with W = 1e12, observed at r0 - A. An 'up' child's residual drops by a = 2 A at z1 and a
    'down' child's rises back at z2, so each changes its log density by g = r0 a - a^2 / 2 (0.99 nat), and together
    they raise it by pairs x g on [z1, z2] only. Returns the card, the row and pairs x g."""
    a = change / r0
    A, W = a / 2.0, 1e12
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0))]
    nodes += [Node([1], Mechanism("tanh", 1, {"w": [W], "b": -W * z1}, 0.0, A), Noise("gaussian", 1.0))
              for _ in range(pairs)]
    nodes += [Node([1], Mechanism("tanh", 1, {"w": [-W], "b": W * z2}, 0.0, A), Noise("gaussian", 1.0))
              for _ in range(pairs)]
    inst = Instance("adv-hidden-bump", "classification", 2, nodes, 1, [0.5], [0] + list(range(2, 2 + 2 * pairs)))
    return inst, np.concatenate([[0.0], np.full(2 * pairs, r0 - A)])[None, :], pairs * (r0 * a - a * a / 2.0)


@pytest.mark.parametrize("pairs", [30, 48])
@pytest.mark.parametrize("z1,z2", [(9.005, 9.055), (9.49, 9.53)])
def test_bump_from_many_children_between_grid_points_is_found(pairs, z1, z2):
    """Round-2 adversarial verifier: the cell rule bounds each child's change across a cell (here 0.99 nat), not their
    sum, and the mass interval came from grid values only, so a bump of 30 to 47 nats inside the scan cell [9.0, 9.06],
    just outside the 40-nat hull, was dropped without warning: |dP| up to 0.65 with err 1.3e-11 at 48 pairs. The mass
    interval now covers every final cell that can matter. The likelihood is piecewise constant, so the truth is closed
    form: P(z <= t) = [Phi(t) + B (mass of [z1, z2] below t)] / [1 + B mass of [z1, z2]], B = e^(pairs g) - 1."""
    inst, X, ng = hidden_bump_instance(pairs, z1, z2)
    P, err = Oracle(inst).class_probs(X, strict=True)
    bump = math.exp(stats.norm.logsf(z1)) - math.exp(stats.norm.logsf(z2))
    T0 = stats.norm.cdf(0.5) / (1.0 + math.expm1(ng) * bump)  # the threshold 0.5 lies below the bump
    assert abs(P[0, 0] - T0) < 1e-10, (P[0, 0], T0, err[0])


def test_fast_path_bounds_the_children_together():
    """The fast path's share of the same gap: a cell's interior can exceed its end values by the sum of the factors'
    changes, so the fast path also caps that sum (cell_sum_nats). 60 weak linear children change their log densities
    by about 0.1 nat each across a scan cell; the row is checked cell by cell, and is exact either way."""
    w, n = 0.17, 60
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0))]
    nodes += [Node([1], Mechanism("linear", 1, {"w": [w], "b": 0.0}), Noise("gaussian", 1.0)) for _ in range(n)]
    inst = Instance("synthetic-many", "classification", 2, nodes, 1, [0.3], [0] + list(range(2, 2 + n)))
    X = np.concatenate([[0.0], np.full(n, 0.1)])[None, :]
    prec = 1.0 + n * w * w
    T0 = stats.norm.cdf((0.3 - n * w * 0.1 / prec) * math.sqrt(prec))
    seen = {}
    for cfg in (QuadConfig(), QuadConfig(cell_sum_nats=np.inf)):
        o = Oracle(inst, cfg)

        def spy(*args, fast=o._fast_path, key=cfg.cell_sum_nats):
            seen[key] = fast(*args)
            return seen[key]

        o._fast_path = spy
        P, _ = o.class_probs(X, strict=True)
        assert abs(P[0, 0] - T0) < 1e-12
    assert not seen[QuadConfig().cell_sum_nats][0] and seen[np.inf][0]


def far_modes_instance(prior: str, D1: float, D2: float, delta: float) -> Instance:
    """The round-2 review verifier's card: target noise N(0, 1) or Laplace (sd 1) at mu = 0, and two Gaussian children
    (sd 1) with mechanisms a tanh(z -+ D) observed at 0. Each child is saturated near mu and has a narrow mode at its
    centre, sitting delta nats above the prior's own mode (a^2 = D^2 + 2 delta, or 2 D / b + 2 delta for Laplace)."""
    b = Noise(prior, 1.0).scale
    a1, a2 = ((math.sqrt(D * D + 2 * delta) if prior == "gaussian" else math.sqrt(2 * D / b + 2 * delta))
              for D in (D1, D2))
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise(prior, 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": -D1}, 0.0, a1), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [1.0], "b": D2}, 0.0, a2), Noise("gaussian", 1.0))]
    return Instance("review-hidden-prior", "classification", 2, nodes, 1, [1000.0], [0, 2, 3])


@pytest.mark.parametrize("prior,D1,D2,delta", [("gaussian", 3000.0, 2836.5057, 6.0),
                                               ("gaussian", 3000.0, 2836.5057, 4.0), ("laplace", 3e4, 3e4, 5.0)])
def test_prior_mode_between_kronrod_nodes_is_found(prior, D1, D2, delta):
    """Round-2 review verifier: the far modes stretch the 40-nat hull over thousands of prior sds, so a uniform panel is
    ~180 prior sds wide. Panel edges followed the children and sharp units, not the prior's own scale, so the prior's
    mode fell between Kronrod nodes and K15 = G7: P0 0.514 against 0.848 with err 5.7e-9, accepted by
    checked_class_probs (the Laplace variant was flagged). Where the uniform panels are wide next to the prior's
    scale, the prior now counts as one more residual of the walk over the final cells. Truth: the prior's mode has
    mass sqrt(2 pi) (2 b for Laplace), the children being saturated there; around a far mode at z = +-D + t, the log
    density plus (a1^2 + a2^2) / 2 is -+D t - t^2 / 2 + delta - (D^2 / 2 + delta) tanh(t)^2 (Laplace: -+t / b + delta -
    (D / b + delta) tanh(t)^2), written so that nothing cancels."""
    inst = far_modes_instance(prior, D1, D2, delta)
    P, err = Oracle(inst).class_probs(np.zeros((1, 3)))
    b = Noise(prior, 1.0).scale

    def far(D, sign):
        if prior == "gaussian":
            logf = lambda t: -sign * D * t - 0.5 * t * t + delta - (0.5 * D * D + delta) * np.tanh(t) ** 2  # noqa: E731
            w = 1.0 / D
        else:
            logf = lambda t: -sign * t / b + delta - (D / b + delta) * np.tanh(t) ** 2  # noqa: E731
            w = 1.0 / math.sqrt(D / b)
        return graded_mass(logf, -80 * w, 80 * w, features=[(0.0, w)])

    centre = math.sqrt(2.0 * math.pi) if prior == "gaussian" else 2.0 * b
    left, right = far(D2, -1.0), far(D1, 1.0)
    T0 = (centre + left) / (centre + left + right)
    assert abs(P[0, 0] - T0) < 1e-9 and err[0] <= BUDGET, (P[0, 0], T0, err[0])
    # the edges at the ends of the prior's run of live cells (a valley separates it from the far modes) also resolve
    # this row, so check the walk directly: around mu its edges are at most 1.5 panel_tv prior scales apart
    o = Oracle(inst)
    lo, hi, m, info = o._locate(_LogPost(inst, inst.latents_from_features(np.zeros((1, 3)))))
    near = np.sort(info["refined"][1][np.abs(info["refined"][1]) < 8.0 * b])
    assert (hi - lo)[0] / o.cfg.panels > 50.0 * b and near.size >= 3
    assert np.diff(near).max() <= 1.5 * o.cfg.panel_tv * b and near[0] < -4.0 * b and near[-1] > 4.0 * b, near


# sharp features below one noise scale (round-1 verifier): a step of height a < 1 noise sd, width 1 / b ------------
def step_instance(prior: str, a: float, b: float, c: float) -> Instance:
    """Prior N(0, 2^2) or Laplace with sd 2; one Gaussian child (sd 1) with mean (a / 2) tanh(b (z - c)). The step
    changes the residual by less than one noise sd, so the round-1 rule never resolved it; at residual r the log
    density still jumps by about r a nats over a width 1 / b."""
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise(prior, 2.0)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}, 0.0, a / 2.0), Noise("gaussian", 1.0))]
    return Instance("synthetic-step", "classification", 3, nodes, 1, [-1.5, 2.5], [0, 2])


@pytest.mark.parametrize("prior", ["gaussian", "laplace"])
@pytest.mark.parametrize("b", [1e3, 1e6])
def test_sharp_step_is_resolved(prior, b):
    """The round-1 verifier found 469 of 2,320 such rows silently wrong (|dP| up to 3.4e-4 with err ~ 1e-16): a
    step inside one fine panel, or between a panel edge and the first Kronrod node. Sharp tanh units now get panel
    edges across their transition zone. c = 0.6 is a scan-grid point for both priors (the step then sits at a cell
    edge)."""
    pr = Noise(prior, 2.0)
    for a in (0.6, 0.99):
        for r in (0.0, 4.0):
            for c in (0.6, 0.42):
                inst = step_instance(prior, a, b, c)
                P, err = Oracle(inst).class_probs(np.array([[0.0, r]]), strict=True)
                logf = lambda z: pr.logpdf(z) - 0.5 * (r - 0.5 * a * np.tanh(b * (z - c))) ** 2  # noqa: B023
                T = graded_probs(logf, -120.0, 120.0, [-1.5, 2.5], cuts=[0.0], features=[(c, 1.0 / b)])
                assert np.abs(P[0] - T).max() < 1e-10, (a, r, c, P[0], T, err[0])


# N3: kinks ---------------------------------------------------------------------------------------------
def two_root_instance(c: float, thr: float, sd_l: float = 0.3) -> Instance:
    """A Laplace child quadratic in the target, f = (z - c)^2: observed at delta^2 it has kinks at c +- delta."""
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("product", 1, {"w": [-2 * c], "b": c * c, "pairs": [[0, 0, 1.0]]}),
                  Noise("laplace", sd_l))]
    return Instance("synthetic-kinks", "classification", 2, nodes, 1, [thr], [0, 2])


def two_root_truth(c, d, thr, sd_l=0.3):
    b = sd_l / math.sqrt(2.0)
    f = lambda z: math.exp(-0.5 * z * z - abs(d * d - (z - c) ** 2) / b)
    cuts = sorted([-12.0, c - d, c + d, thr, 12.0])
    parts = [integrate.quad(f, a, e, limit=500, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    return sum(p for p, e in zip(parts, cuts[1:]) if e <= thr) / sum(parts)


def kinks_of(inst, X):
    lp = _LogPost(inst, inst.latents_from_features(X))
    o = Oracle(inst)
    lo, hi, m, _ = o._locate(lp)
    rows, roots, flag = lp.kinks(np.arange(X.shape[0]), lo, hi, o.cfg)
    return np.sort(roots[rows == 0]), flag[0]


@pytest.mark.parametrize("d", [1e-3, 2e-3, 0.05])
def test_close_kinks_are_found(d):
    """Audit N3: two roots of a Laplace child's residual inside one cell of the old 1,025-point kink grid were both
    missed and the error estimate stayed at 1e-16 while the truth was off by 1.5e-8."""
    g = make_rng("hardening", "kinks", str(d))
    for c in g.uniform(-0.5, 0.5, 6):
        inst = two_root_instance(c, c + 0.4)
        X = np.array([[0.0, d * d]])
        roots, flag = kinks_of(inst, X)
        assert not flag
        assert np.allclose(roots, [c - d, c + d], rtol=0, atol=1e-12)
        P, err = Oracle(inst).class_probs(X, strict=True)
        assert abs(P[0, 0] - two_root_truth(c, d, c + 0.4)) < 1e-12


EPS3 = 1e-3


def three_root_instance(delta: float, z0: float, sd_l: float) -> Instance:
    """The review verifier's card: a Laplace mlp child f = tanh(eps z) / eps - 2 delta tanh((z - z0) / delta), observed
    at f(z0), has roots at z0 and about z0 +- 1.9 delta, all inside one cell of the kink grid that shows a sign change.
    max |f'| is about 1, so it passes the families' sharpness floor."""
    mech = Mechanism("mlp", 1, {"W": [[EPS3, 1.0 / delta]], "c": [0.0, -z0 / delta], "v": [1.0 / EPS3, -2.0 * delta]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("laplace", sd_l))]
    return Instance("synthetic-3roots", "classification", 2, nodes, 1, [z0 + 0.3], [0, 2])


@pytest.mark.parametrize("sd_l,delta,z0", [(0.2, 5e-5, -0.3), (0.2, 3e-5, -0.377), (0.07, 3e-5, -0.377),
                                           (0.2, 1e-5, 0.1234), (0.2, 1e-4, 0.0)])
def test_three_roots_in_one_cell_are_found(sd_l, delta, z0):
    """Round-1 review: the finder bracketed a sign-change cell once and found 1 of 3 roots; the node check did not
    fire and |dP| reached 3.6e-8 with err ~ 1e-13. Cells are now bisected until provably monotone. The last row had
    all roots but a feature narrower than its panel (|dP| 1.2e-9); its tanh unit now gets zone edges."""
    inst = three_root_instance(delta, z0, sd_l)
    f = lambda z: np.tanh(EPS3 * z) / EPS3 - 2.0 * delta * np.tanh((z - z0) / delta)
    x = float(inst.nodes[2].mechanism(np.array([[z0]]))[0])
    roots = [z0] + [optimize.brentq(lambda z: x - f(z), z0 + s * delta, z0 + s * 3.0 * delta, xtol=1e-300, rtol=1e-15)
                    for s in (-1.0, 1.0)]
    X = np.array([[0.0, x]])
    found, flag = kinks_of(inst, X)
    assert not flag and found.size == 3
    assert np.abs(found - np.sort(roots)).max() < 1e-12 * max(1.0, abs(z0))
    P, err = Oracle(inst).class_probs(X, strict=True)
    b = sd_l / math.sqrt(2.0)
    T = graded_probs(lambda z: -0.5 * z * z - np.abs(x - f(z)) / b, -14.0, 14.0, [z0 + 0.3], cuts=roots,
                     features=[(z0, delta)])
    assert abs(P[0, 0] - T[0]) < 1e-12, (P[0, 0], T[0], err[0])


def test_three_roots_near_a_local_maximum_are_found():
    """The adversarial verifier's card: an N-shaped mlp child f = L tanh(z / L) - A tanh(z / w), observed just below its
    local maximum, so a shallow dip adds two roots next to a third (64 of 2,904 rows silent, |dP| up to 7.3e-8)."""
    L, A, w = 100.0, 0.05, 0.01
    mech = Mechanism("mlp", 1, {"W": [[1.0 / L, 1.0 / w]], "c": [0.0, 0.0], "v": [L, -A]})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mech, Noise("laplace", 3.0))]
    inst = Instance("adv-three-roots", "classification", 2, nodes, 1, [0.5], [0, 2])
    f = lambda z: L * np.tanh(z / L) - A * np.tanh(z / w)
    zm = optimize.minimize_scalar(lambda z: -f(z), bounds=(-3 * w, 0.0), method="bounded", options={"xatol": 1e-14}).x
    xc = float(f(zm)) - 1e-4
    g = np.linspace(zm - 5 * w, zm + 5 * A + 10 * w, 200_001)
    i = np.flatnonzero(np.sign(xc - f(g[:-1])) * np.sign(xc - f(g[1:])) <= 0)
    roots = [optimize.brentq(lambda z: xc - f(z), g[k], g[k + 1], xtol=1e-17, rtol=1e-15) for k in i]
    assert len(roots) == 3
    mus = np.array([-0.1, 0.1, 0.5])
    X = np.column_stack([mus, np.full(3, xc)])
    P, err = Oracle(inst).class_probs(X, strict=True)
    b = Noise("laplace", 3.0).scale
    for k, mu in enumerate(mus):
        logf = lambda z: -0.5 * (z - mu) ** 2 - np.abs(xc - f(z)) / b  # noqa: B023, E731
        T = graded_probs(logf, mu - 14.0, mu + 14.0, [0.5], cuts=roots, features=[(zm, w)])
        assert abs(P[k, 0] - T[0]) < 1e-12, (mu, P[k, 0], T[0], err[k])


def test_missed_kink_is_flagged(monkeypatch):
    """If kink insertion misses a root, the residual changes sign between the Kronrod nodes of a panel; the row is
    flagged (err = inf) instead of passing with K15 = G7."""
    inst = two_root_instance(0.1, 0.5)
    X = np.array([[0.0, 0.05 ** 2]])
    none = (np.array([], dtype=int), np.array([]))
    monkeypatch.setattr(_LogPost, "kinks", lambda self, rows, lo, hi, cfg: none + (np.zeros(lo.shape[0], dtype=bool),))
    with pytest.warns(RuntimeWarning, match="could not resolve"):
        _, err = Oracle(inst).class_probs(X)
    assert np.isinf(err[0])
    with pytest.raises(OracleError):
        Oracle(inst).class_probs(X, strict=True)


def test_missed_kink_next_to_a_panel_edge_is_flagged(monkeypatch):
    """Round-1 verifiers: a missed root between a panel edge and the panel's first Kronrod node (0.4% of the panel)
    was never flagged. Here the finder reports only one of the two roots plus an edge 1e-6 left of the other, so the
    missed root sits in that blind zone; the residual at the panel edges is now part of the check."""
    inst = two_root_instance(0.1, 0.5)
    X = np.array([[0.0, 0.05 ** 2]])  # roots at 0.05 and 0.15
    pts = (np.array([0, 0]), np.array([0.05, 0.15 - 1e-6]))
    monkeypatch.setattr(_LogPost, "kinks", lambda self, rows, lo, hi, cfg: pts + (np.zeros(lo.shape[0], dtype=bool),))
    with pytest.warns(RuntimeWarning, match="could not resolve"):
        _, err = Oracle(inst).class_probs(X)
    assert np.isinf(err[0])


def test_too_many_kinks_flag_the_row():
    inst = two_root_instance(0.1, 0.5)
    _, err = Oracle(inst, QuadConfig(max_kinks=1, error_budget=np.inf)).class_probs(np.array([[0.0, 0.05 ** 2]]))
    assert np.isinf(err[0])


# N5: one sharp, strongly conflicting row must not abort the batch ------------------------------------------
def test_sharp_conflicting_row_does_not_overflow():
    """Audit N5: pool-035 child 24's slope in the target is scaled by node 16; with z16 = 1e4, the prior mean 1500
    above the threshold and the child pinned at it, exp(vals - m) overflowed and the whole batch raised."""
    inst = card("pool-035")
    thr = inst.thresholds[0]
    s = inst.sample(5, make_rng("hardening", "sharp-row"))
    z = s.Z[0].copy()
    z[16] = 1e4
    z = with_prior_mean(inst, z, thr + 1500.0)
    z[24] = child_mean(inst, z, 24, thr)  # the sharp child alone puts the target at the threshold
    X = np.vstack([s.X[1:3], inst.observe(z[None, :])])
    P, err = Oracle(inst).class_probs(X, strict=True)
    alone, _ = Oracle(inst).class_probs(s.X[1:3])
    assert np.abs(P[:2] - alone).max() < 1e-14
    # truth: the posterior lives within a few likelihood sds of the threshold, where the prior is smooth
    lp = _LogPost(inst, inst.latents_from_features(X[2:]))
    slope = abs(child_mean(inst, z, 24, thr + 1.0) - child_mean(inst, z, 24, thr))
    w = 60 * inst.nodes[24].noise.sd / slope
    zl, zr = np.linspace(thr - w, thr, 200_001), np.linspace(thr, thr + w, 200_001)
    vl, vr = lp(zl[None, :])[0], lp(zr[None, :])[0]
    top = max(vl.max(), vr.max())
    below, above = (integrate.simpson(np.exp(v - top), x=g) for v, g in ((vl, zl), (vr, zr)))
    assert abs(P[2, 0] - below / (below + above)) < 1e-9
    assert err.max() <= BUDGET


def test_exp_offset_guards_against_a_low_grid_maximum(monkeypatch):
    """Audit N5, directly: the fine stage exponentiates relative to the larger of the grid maximum and the largest
    value at its own nodes. With the grid maximum understated by 2,000 nats, exp(vals - m) would overflow; the
    results must not change."""
    inst = card("pool-035")
    X = inst.sample(8, make_rng("hardening", "offset")).X
    P0, _ = Oracle(inst).class_probs(X)
    locate = Oracle._locate

    def low(self, lp):
        lo, hi, m, info = locate(self, lp)
        return lo, hi, m - 2000.0, info

    monkeypatch.setattr(Oracle, "_locate", low)
    P1, err = Oracle(inst).class_probs(X, strict=True)
    assert np.abs(P1 - P0).max() < 1e-14 and err.max() <= BUDGET


# one row must not abort, pad or slow down a batch ----------------------------------------------------------
def test_unresolvable_rows_are_flagged_one_by_one():
    """Round-1 verifiers: a row whose window needs more than max_doublings (pool-000, children consistent with
    z_y = 1e5), a row whose log density overflows (pool-035, z16 = 1e17, descendants resimulated) and a row with an
    infinite feature each raised and lost the whole batch. Now each is flagged (err = inf, NaN probabilities), the
    other rows are unchanged, and a strict call raises OracleError naming exactly those rows."""
    for iid, make_bad in (("pool-000", lambda inst, z: _consistent_children(inst, z, 1e5)),
                          ("pool-035", lambda inst, z: resimulate(inst, z, 16, 1e17))):
        inst = card(iid)
        S = inst.sample(40, make_rng("hardening", "batch", iid))
        bad = inst.observe(make_bad(inst, S.Z[0])[None, :])[0]
        inf_row = S.X[1].copy()
        inf_row[2] = np.inf
        X = np.insert(S.X, [3, 17], [bad, inf_row], axis=0)
        flagged = [3, 18]
        normal = np.setdiff1d(np.arange(X.shape[0]), flagged)
        alone, _ = Oracle(inst).class_probs(S.X, strict=True)
        with pytest.warns(RuntimeWarning, match="rows 3, 18"):
            P, err = Oracle(inst).class_probs(X)
        assert np.all(np.isinf(err[flagged])) and np.all(np.isnan(P[flagged]))
        assert np.abs(P[normal] - alone).max() < 1e-15 and err[normal].max() <= BUDGET
        with pytest.raises(OracleError) as e:
            checked_class_probs(inst, X)
        assert e.value.rows.tolist() == flagged


def test_rows_with_a_nan_log_density_are_flagged():
    """A product child whose co-parent is 1e308 overflows to inf - inf = NaN on part of the grid. The row is flagged
    (the evaluation reports non-finite rows instead of raising for the batch) and the other rows are unchanged."""
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.7], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1, 2], Mechanism("product", 2, {"w": [2.0, 0.5], "b": 0.0, "pairs": [[0, 1, 1.0]]}),
                  Noise("gaussian", 0.5))]
    inst = Instance("synthetic-nan", "classification", 2, nodes, 2, [0.1], [0, 1, 3])
    S = inst.sample(20, make_rng("hardening", "nan"))
    X = S.X.copy()
    X[5, 1] = 1e308  # the co-parent: 2 x 1e308 = inf, and 1e308 z = -inf for z < 0
    alone, _ = Oracle(inst).class_probs(np.delete(S.X, 5, axis=0), strict=True)
    with pytest.warns(RuntimeWarning, match="rows 5$"), np.errstate(over="ignore", invalid="ignore"):
        P, err = Oracle(inst).class_probs(X)
    assert np.isinf(err[5]) and np.abs(np.delete(P, 5, axis=0) - alone).max() < 1e-15


def test_huge_finite_feature_does_not_abort_the_batch():
    """Round-2 adversarial verifier: a co-parent of 1.7e308 saturates a tanh child, and the round-off estimate
    multiplied the unit's slope (exactly 0) by its overflowing terms: 0 x inf = NaN, and posterior() raised for the
    whole batch. Such a row is now flagged and the others are unchanged."""
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.7], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([2, 1], Mechanism("tanh", 2, {"w": [1.0, 10.0], "b": 0.0}), Noise("gaussian", 0.5))]
    inst = Instance("adv-nan-floor", "classification", 2, nodes, 2, [0.1], [0, 1, 3])
    S = inst.sample(32, make_rng("hardening", "nan-floor"))
    X = S.X.copy()
    X[0, 1] = 1.7e308
    alone, _ = Oracle(inst).class_probs(S.X[1:], strict=True)
    with pytest.warns(RuntimeWarning, match="rows 0$"), np.errstate(over="ignore", invalid="ignore"):
        P, err = Oracle(inst).class_probs(X)
    assert np.isinf(err[0]) and np.abs(P[1:] - alone).max() < 1e-15 and err[1:].max() <= BUDGET


def _consistent_children(inst, z, zt):
    z = z.copy()
    for c in inst.children(inst.target):
        z[c] = child_mean(inst, z, c, zt)
    return z


def comb_instance() -> Instance:
    """The adversarial verifier's card: a 400-unit square-wave mlp child of the target (transitions 1e-15 wide,
    residual jumps of 2 noise sds) that a co-parent x' moves into the prior's range only for x' near 1."""
    H, sharp = 400, 1e15
    centres = 100.0 + np.linspace(-5.0, 5.0, H)
    W = np.vstack([np.full(H, sharp), np.full(H, sharp * 100.0)])
    v = np.where(np.arange(H) % 2 == 0, 1.0, -1.0)
    mlp = Mechanism("mlp", 2, {"W": W.tolist(), "c": (-sharp * centres).tolist(), "v": v.tolist()})
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.5], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([2, 1], mlp, Noise("gaussian", 1.0))]
    return Instance("adv-comb", "classification", 2, nodes, 2, [0.1], [0, 1, 3])


def comb_truth(z, thr=0.1):
    """f is piecewise constant between the 400 transitions, so the class masses are sums of Gaussian integrals."""
    H = 400
    centres = 100.0 + np.linspace(-5.0, 5.0, H)
    v = np.where(np.arange(H) % 2 == 0, 1.0, -1.0)
    t = centres - 100.0 * z[1]
    order = np.argsort(t)
    edges, vs = np.concatenate([[-np.inf], t[order], [np.inf]]), v[order]
    mass = np.zeros(2)
    for k in range(H + 1):
        lik = stats.norm.pdf(z[3] - (vs[:k].sum() - vs[k:].sum()))
        cdf = lambda u: stats.norm.cdf(u, 0.5 * z[0], 1.0)  # noqa: E731
        a, b = edges[k], edges[k + 1]
        mass += lik * np.array([max(cdf(min(b, thr)) - cdf(a), 0.0), max(cdf(b) - cdf(max(a, thr)), 0.0)])
    return mass / mass.sum()


def test_pathological_row_does_not_pad_the_batch(monkeypatch):
    """Round-1 verifier: one row with ~20,000 refinement edges and a 400-unit child made 127 ordinary rows of its
    chunk take 223 s and 12 GB (every row got its edges as empty panels). Rows with many edges are now integrated in
    their own groups and every evaluation is split to point_budget (rows x points x hidden units); the row is still
    exact. With a small max_row_work the same row is flagged instead, and nothing else changes."""
    inst = comb_instance()
    S = inst.sample(600, make_rng("hardening", "comb"))
    Xn = S.X[np.abs(S.Z[:, 1] - 1.0) > 0.3][:127]  # transitions far outside the posterior
    z = S.Z[0].copy()
    z[1], z[2] = 1.0, 0.3
    z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + 0.5
    X = np.vstack([Xn, inst.observe(z[None, :])])
    alone, _ = Oracle(inst).class_probs(Xn, strict=True)
    work = [0]
    call = _LogPost.__call__

    def counted(self, z, *args):
        work[0] += z.size * self.units
        return call(self, z, *args)

    monkeypatch.setattr(_LogPost, "__call__", counted)
    tracemalloc.start()
    P, err = Oracle(inst).class_probs(X, strict=True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    monkeypatch.undo()
    assert peak < 300 * 2 ** 20, peak / 2 ** 20
    assert work[0] < 4e8, work[0]  # padding the 127 rows with the bad row's edges would cost about 4e9
    assert np.abs(P[:-1] - alone).max() < 1e-15
    assert np.abs(P[-1] - comb_truth(z)).max() < 1e-12
    with pytest.warns(RuntimeWarning, match="rows 127"):
        P2, err2 = Oracle(inst, QuadConfig(max_row_work=10 ** 6)).class_probs(X)
    assert np.isinf(err2[-1]) and np.abs(P2[:-1] - alone).max() < 1e-15


def spike_instance(H: int, zA: float = 0.3, d: float = 0.012, b: float = 1e6) -> Instance:
    """The round-2 adversarial verifier's card: prior N(0, 1); child A linear with slope 1000 (posterior sd 1e-3, so
    the scan grid quadruples to 25,664 points); child B an mlp with H hidden units and v = 0, which adds nothing but
    hidden units per point; child C a tanh spike 7e-8 wide (sd 1 / 14.1), d from A's peak and 28 nats above it."""
    c = zA + d
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [1000.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": [[1.0] * H], "c": [0.0] * H, "v": [0.0] * H}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}), Noise("gaussian", 1.0 / 14.1))]
    return Instance("adv-wide-spike", "classification", 2, nodes, 1, [zA + d / 2], [0, 2, 3, 4])


@pytest.mark.parametrize("H", [77, 78, 100])
def test_rows_with_many_hidden_units_are_checked_cell_by_cell(H):
    """Round-2 adversarial verifier: the cell-by-cell check scanned rows in blocks of point_budget // (grid points x
    hidden units) rows, which is 0 once a row alone exceeds the budget (78 or more units on the 25,664-point grid), and
    a block of 0 rows skipped every row: the spike was missed, P = [1, 1e-9] against [1.8e-8, 1], err 7e-14. Such a row
    is now scanned in blocks of columns (77 units: whole rows)."""
    zA, d, b = 0.3, 0.012, 1e6
    inst = spike_instance(H, zA, d, b)
    P, err = Oracle(inst).class_probs(np.array([[0.0, 1000.0 * zA, 0.0, 0.0]]), strict=True)
    def logf(z):
        return -0.5 * z * z - 0.5 * (1000.0 * (zA - z)) ** 2 - 0.5 * (14.1 * np.tanh(b * (z - zA - d))) ** 2

    T = graded_probs(logf, zA - 0.03, zA + 0.04, [zA + d / 2], features=[(zA, 1e-3), (zA + d, 1.0 / (14.1 * b))])
    assert T[1] > 0.99 and np.abs(P[0] - T).max() < 1e-12, (P[0], T, err[0])


def test_kink_search_handles_a_child_with_many_hidden_units():
    """The same block size of 0 skipped the kink search for a Laplace mlp child with 15,504 or more hidden units; the
    missed root then flagged the row through the node check. With 16,000 units (one of them active, f = tanh(z)) the
    root is found and the row is exact."""
    H, x = 16_000, math.tanh(0.2)
    mlp = Mechanism("mlp", 1, {"W": [[1.0] * H], "c": [0.0] * H, "v": [1.0] + [0.0] * (H - 1)})
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], mlp, Noise("laplace", 0.3))]
    inst = Instance("synthetic-wide-kink", "classification", 2, nodes, 1, [0.5], [0, 2])
    X = np.array([[0.0, x]])
    roots, flag = kinks_of(inst, X)
    assert not flag and roots.size == 1 and abs(roots[0] - 0.2) < 1e-12
    P, err = Oracle(inst).class_probs(X, strict=True)
    bl = Noise("laplace", 0.3).scale
    T = graded_probs(lambda z: -0.5 * z * z - np.abs(x - np.tanh(z)) / bl, -14.0, 14.0, [0.5], cuts=[0.2])
    assert np.abs(P[0] - T).max() < 1e-12, (P[0], T, err[0])


# precision floor: rows far in the prior's tail ----------------------------------------------------------------
def test_round_off_floor_is_reported():
    """Round-1 verifier: with the posterior thousands of prior sds from mu, the log prior is a number of size ~1e7 or
    more whose round-off (~1e-8 nats) the K15 - G7 estimate cannot see. err now includes an estimate of that floor.
    The N5 construction with the prior mean 5,000 above the threshold (about 11,000 prior sds) gets a finite err above
    the budget from it alone; ordinary rows of the same card keep a round-off-level err."""
    inst = card("pool-035")
    s = inst.sample(5, make_rng("hardening", "sharp-row"))
    z = s.Z[0].copy()
    z[16] = 1e4
    z = with_prior_mean(inst, z, inst.thresholds[0] + 5000.0)
    z[24] = child_mean(inst, z, 24, inst.thresholds[0])
    with pytest.warns(RuntimeWarning, match="rows 0"):
        P, err = Oracle(inst).class_probs(np.vstack([inst.observe(z[None, :]), s.X[1:]]))
    assert BUDGET < err[0] < 1e-6 and abs(P[0].sum() - 1.0) < 1e-12
    assert err[1:].max() < 1e-12


@pytest.mark.parametrize("mu,sd,n", [(1e14, 1.0, 16), (1e10, 1.0, 64), (1e8, 1e-6, 16)])
def test_round_off_floor_covers_rows_at_the_prior_mean(mu, sd, n):
    """Round-2 adversarial verifier: the round-off term took each factor's slope at the single node with the largest log
    density. A Gaussian prior's slope vanishes at mu, so on SCM rows of a card whose target bias is 1e10 to 1e14 prior
    sds (an uninformative child; the card passes Instance.validate) the estimate fell to ~1e-15 while every node is
    rounded to ulp(z), a sizeable share of the prior sd: P or the PIT cdf were off by up to 2e-5 with err ~4e-16. The
    estimate now takes the slopes at the posterior's 1% and 99% quantiles. Every row, on the class and the PIT paths,
    is right to the budget or flagged. Truth: the posterior is the prior, with offsets from mu computed exactly."""
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": mu}), Noise("gaussian", sd)),
             Node([1], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0))]
    inst = Instance("adv-floor", "classification", 2, nodes, 1, [mu + 0.3 * sd], [0, 2])
    s = inst.sample(n, make_rng("hardening", "floor", str(mu)))
    exact = lambda t: stats.norm.cdf(float(Fraction(float(t)) - Fraction(mu)) / sd)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        P, err = Oracle(inst).class_probs(s.X)
        post = Oracle(inst).posterior(s.X, breaks=s.Z[:, 1:2])
    d_class = np.abs(P[:, 0] - exact(inst.thresholds[0]))
    d_pit = np.abs(post.cdf[:, 0] - np.array([exact(z) for z in s.Z[:, 1]]))
    for d, e in ((d_class, err), (d_pit, post.err)):
        assert np.all((d <= BUDGET) | (e > BUDGET)), (d.max(), e[d > BUDGET].min())
    if mu / sd >= 1e14:  # the floor is far above the budget here: the hard rows are there, and flagged
        assert d_class.max() > BUDGET and np.all(err > BUDGET)


# N4 / V5: the error budget is enforced in the T pipeline ----------------------------------------------------
def test_error_budget_is_enforced(generated):
    inst = generated["binary"]
    X = inst.sample(200, make_rng("hardening", "budget")).X
    tight = QuadConfig(error_budget=1e-300)  # every row is over this budget
    with pytest.warns(RuntimeWarning, match="estimated error above"):
        Oracle(inst, tight).class_probs(X)
    with pytest.raises(OracleError) as e:
        Oracle(inst, tight).class_probs(X, strict=True)
    assert e.value.rows.size == 200
    with pytest.raises(OracleError):
        checked_class_probs(inst, X, tight)
    P, err_max = checked_class_probs(inst, X)
    assert 0 <= err_max <= BUDGET
    v, v2 = inst.sample(100, make_rng("hardening", "v")), inst.sample(100, make_rng("hardening", "v2"))
    with pytest.raises(TypeError):  # priv_P_err is required, so no path can build ScoringSets without it
        ScoringSets(2, v.X, v.y, v2.X, v2.y, X, P)
    with pytest.raises(OracleError):
        ScoringSets(2, v.X, v.y, v2.X, v2.y, X, P, priv_P_err=1e-6)
    with pytest.raises(OracleError):
        ScoringSets(2, v.X, v.y, v2.X, v2.y, X, P, priv_P_err=float("nan"))
    sets = ScoringSets(2, v.X, v.y, v2.X, v2.y, X, P, priv_P_err=err_max)
    pooled, perm = sets.pooled_inputs()
    F = np.full((pooled.shape[0], 2), 0.5)
    assert score_predictions(sets, F, perm)["oracle_max_err"] == err_max


# N6: the reference oracle on rows it used to raise on ----------------------------------------------------------
@pytest.mark.parametrize("offset", [0.0, 1e-3])
def test_reference_handles_a_sharp_row_at_the_threshold(offset):
    """Audit N6 / round-1 verifier: with z16 = 1e3, pool-035's child 24 is very sharp in the target; pinned next to
    the threshold, the reference needed a 9.5e7-point fine grid and raised. It now rebuilds its coarse grid over the
    region that can matter, and its scalar/vector cross-check allows for the round-off of large residual terms."""
    inst = card("pool-035")
    z = resimulate(inst, inst.sample(1, make_rng("hardening", "ref-sharp")).Z[0], 16, 1e3)
    z[24] = child_mean(inst, z, 24, inst.thresholds[0] + offset)
    X = inst.observe(z[None, :])
    ref = ReferenceOracle(inst).quadrature(X)
    P, err = Oracle(inst).class_probs(X, strict=True)
    assert not ref["flags"][0] and ref["rel_err"][0] < 1e-9
    assert np.abs(P - ref["P"]).max() < 1e-9, (P, ref["P"], err)
