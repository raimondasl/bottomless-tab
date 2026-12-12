"""Shadow-set labels (harness/loopscore.py; design §5.6, definition 8)."""

from __future__ import annotations

import numpy as np
from scipy import stats

from bottomless.seeds import PUBLIC_TEST_KEY
from harness import loopscore, streams
from harness.loopscore import ScoringData
from harness.streams import StreamLayout
from helpers import make_rng

KEY = PUBLIC_TEST_KEY


def test_inverse_cdf_labels_never_equal_k():
    P = np.array([[0.6, 0.4 - 1e-10]] * 4)  # oracle rows may sum to 1 within 1e-9 (pcache.ROW_SUM_TOL)
    u = np.array([1.0 - 5e-11, 0.0, 0.7, 0.3])
    assert ((u[:, None] > np.cumsum(P, axis=1)).sum(axis=1)[0]) == 2  # what the forced 1 prevents
    assert loopscore.shadow_labels(u, P).tolist() == [1, 0, 1, 0]
    tenths = np.full((2, 10), 0.1)  # the cumulative sum ends at 1 - 2^-53 in floating point
    assert loopscore.shadow_labels(np.array([np.nextafter(1.0, 0.0), 0.95]), tenths).tolist() == [9, 9]
    Pz = np.tile([0.0, 0.5, 0.5], (2000, 1))  # a class with probability 0 is never drawn
    yz = loopscore.shadow_labels(make_rng("shadow", "zero").random(2000), Pz)
    assert set(np.unique(yz)) == {1, 2}
    big = make_rng("shadow", "k").dirichlet([0.3] * 7, 50_000)
    assert loopscore.shadow_labels(make_rng("shadow", "u").random(50_000), big).max() <= 6


def test_the_uniforms_are_per_draw_and_nested():
    u = loopscore.shadow_uniforms(KEY, "pilot", "test-inst", 0, 5000)
    assert np.array_equal(u[:1000], loopscore.shadow_uniforms(KEY, "pilot", "test-inst", 0, 1000))
    assert not np.array_equal(u, loopscore.shadow_uniforms(KEY, "pilot", "test-inst", 1, 5000))
    assert u.min() >= 0.0 and u.max() < 1.0


def test_class_frequencies_match_P():
    rows = 300_000
    for k, alpha in ((2, [1.0, 1.0]), (3, [0.5, 1.0, 2.0])):
        P = make_rng("shadow", "freq", str(k)).dirichlet(alpha, rows)
        y = loopscore.shadow_labels(loopscore.shadow_uniforms(KEY, "pilot", f"freq-{k}", 0, rows), P)
        observed = np.bincount(y, minlength=k)
        expected = P.sum(axis=0)
        chi2 = float(((observed - expected) ** 2 / expected).sum())
        assert stats.chi2.sf(chi2, k - 1) > 1e-4, (k, observed, expected)
        bins = np.minimum((P[:, 0] * 10).astype(int), 9)  # and within strata of P, not only on average
        for b in range(10):
            sel = bins == b
            o, e = (y[sel] == 0).sum(), P[sel, 0].sum()
            assert abs(o - e) < 5 * np.sqrt((P[sel, 0] * (1 - P[sel, 0])).sum()) + 1


def test_labels_are_identical_between_prefix_and_full_scoring():
    g = make_rng("shadow", "prefix")
    lay = StreamLayout(val=400, val2=400, train=200, priv=6000)
    P = g.dirichlet([1.0, 1.0], lay.priv)
    u = loopscore.shadow_uniforms(KEY, "pilot", "prefix-test", 0, lay.priv)
    data = ScoringData(2, g.integers(0, 2, lay.val), g.integers(0, 2, lay.val2), g.integers(0, 2, lay.train), P, 0.0,
                       loopscore.shadow_labels(u, P))
    perm = streams.permutation(KEY, "pilot", "prefix-test", 0, lay.n_rows)
    F = g.dirichlet([3.0, 3.0], lay.n_rows)[perm]
    n, R = 200, 10
    m = lay.m_n(prefix_rows=1500, shadow_R=R, n=n)
    assert m == 2000  # R x n binds: every shadow row is predicted in the prefix
    pos_a, _ = streams.stage_positions(perm, lay.cut(m))
    full = loopscore.score_stream(F, lay, perm, data, n, shadow_R=R)
    pre = loopscore.score_stream(F[pos_a], lay, perm, data, n, m=m, shadow_R=R)
    assert np.array_equal(full.rows["sh_ll"], pre.rows["sh_ll"]) and np.array_equal(full.rows["sh_err"],
                                                                                     pre.rows["sh_err"])
    assert full.fields["shadow_ll"] == pre.fields["shadow_ll"]
    # labels from only the rows a prefix needs equal those from the full set
    assert np.array_equal(loopscore.shadow_labels(u[:R * n], P[:R * n]), data.shadow_y[:R * n])
