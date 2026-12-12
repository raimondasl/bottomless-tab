"""Scoring of one prediction stream (harness/loopscore.py; design §5.3-§5.7), checked against
``harness.scorer.score_predictions`` as an independent second path."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from bottomless import draws, risk
from bottomless.oracle import checked_class_probs
from bottomless.seeds import PUBLIC_TEST_KEY
from harness import loopscore, records, streams
from harness.loopscore import ScoreFailure, ScoringData
from harness.scorer import ScoringSets, score_predictions
from harness.streams import StreamLayout
from helpers import make_rng

KEY = PUBLIC_TEST_KEY
LAYOUT = StreamLayout(val=20_000, val2=20_000, train=3_000, priv=5_000)


@pytest.fixture(scope="module")
def setup(generated):
    inst = generated["binary"]
    dr = draws.draw(inst, KEY, "pilot", 0)
    priv_X = draws.private_inputs(inst, KEY, rows=LAYOUT.priv)
    P, err = checked_class_probs(inst, priv_X)
    X_all = streams.assemble_inputs(dr.val.X, dr.val2.X, dr.train.X, priv_X, LAYOUT)
    perm = streams.permutation(KEY, "pilot", inst.instance_id, 0, LAYOUT.n_rows)
    shadow_y = loopscore.shadow_labels(loopscore.shadow_uniforms(KEY, "pilot", inst.instance_id, 0, LAYOUT.priv), P)
    data = ScoringData(2, dr.val.y, dr.val2.y, dr.train.y, P, err, shadow_y)
    parent = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(dr.train.X, dr.train.y)
    child = make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=5000)).fit(dr.train.X, dr.train.y)
    return {"dr": dr, "priv_X": priv_X, "P": P, "err": err, "perm": perm, "data": data, "shadow_y": shadow_y,
            "F_parent": parent.predict_proba(X_all), "F_child": child.predict_proba(X_all)}


def _reference(s, F_orig, n, R):
    """The old scorer on the same rows: its own pooling, its own permutation."""
    dr = s["dr"]
    sets = ScoringSets(2, dr.val.X[:n], dr.val.y[:n], dr.val2.X[:n], dr.val2.y[:n], s["priv_X"], s["P"],
                       s["shadow_y"], perm_seed=11, priv_P_err=s["err"])
    _, sperm = sets.pooled_inputs()
    F = np.concatenate([F_orig[:n], F_orig[LAYOUT.val2_offset:LAYOUT.val2_offset + n], F_orig[LAYOUT.priv_offset:]])
    return score_predictions(sets, F[sperm], sperm, shadow_n=n, shadow_R=R)


@pytest.mark.parametrize("n,R", [(200, 5), (2000, 2)])
def test_equals_the_scorer(setup, n, R):
    s = setup
    out = loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=R)
    ref = _reference(s, s["F_child"], n, R)
    f = out.fields
    for mine, theirs in (("V_ll", "V_log_loss"), ("V_err", "V_error"), ("V2_ll", "V2_log_loss"),
                         ("V2_err", "V2_error"), ("T_ll", "T_log_loss"), ("T_ll_se", "T_log_loss_mc_se"),
                         ("T_err", "T_error"), ("T_err_se", "T_error_mc_se"), ("oracle_max_err", "oracle_max_err")):
        assert f[mine] == ref[theirs], mine
    assert f["shadow_ll"] == ref["shadow_log_loss"].tolist() and f["shadow_err"] == ref["shadow_error"].tolist()
    assert np.array_equal(out.rows["v_ll"], ref["rows"]["V_log_loss"])
    assert f["T_rows"] == LAYOUT.priv and out.rows["sh_ll"].shape == (R, n)
    tr = risk.log_loss_rows(s["dr"].train.y, s["F_child"][LAYOUT.train_offset:LAYOUT.priv_offset])
    assert f["TR_ll"] == float(tr.mean())  # in-sample training rows, from the same stream
    assert set(f) <= set(records.FIELDS)


def test_paired_fields_delta_and_label(setup):
    s, n = setup, 200
    parent = loopscore.score_stream(s["F_parent"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=5)
    assert parent.fields["dV"] is None and parent.fields["label"] is None  # the starter has no parent
    child = loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=5,
                                   prefix_rows=2000, parent=parent.rows, delta_headroom=0.001)
    f, pr, cr = child.fields, parent.rows, child.rows
    assert f["dV"] == parent.fields["V_ll"] - f["V_ll"]  # the difference of the logged means, as the rules use
    assert f["sd_dV"] == pytest.approx(np.std(pr["v_ll"] - cr["v_ll"], ddof=1), rel=1e-12)
    assert f["corr_v_parent"] == pytest.approx(np.corrcoef(cr["v_ll"], pr["v_ll"])[0, 1], rel=1e-10)
    assert f["dV2"] == pytest.approx(parent.fields["V2_ll"] - f["V2_ll"], abs=1e-15)
    for metric in ("ll", "err"):
        d = pr[f"t_{metric}"] - cr[f"t_{metric}"]
        assert f[f"dT_{metric}"] == pytest.approx(parent.fields[f"T_{metric}"] - f[f"T_{metric}"], abs=1e-15)
        assert f[f"se_dT_{metric}"] == pytest.approx(d.std(ddof=1) / math.sqrt(d.size), rel=1e-12)
    d = pr["t_ll"][:2000] - cr["t_ll"][:2000]
    assert f["dT_ll_prefix"] == pytest.approx(d.mean(), abs=1e-15)
    assert f["se_dT_ll_prefix"] == pytest.approx(d.std(ddof=1) / math.sqrt(2000), rel=1e-12)
    assert f["delta_se"] == pytest.approx(5 * f["se_dT_ll"]) and f["delta"] == max(0.001, f["delta_se"])
    assert f["delta_binding"] == ("headroom" if 0.001 >= f["delta_se"] else "se")
    assert f["label"] == (f["dT_ll"] > f["delta"]) and f["near_delta"] == (abs(f["dT_ll"] - f["delta"]) <
                                                                           3 * f["se_dT_ll"])
    assert (f["label_rows"], f["label_status"]) == (LAYOUT.priv, "resolved")
    assert f["T_ll_prefix"] == pytest.approx(cr["t_ll"][:2000].mean(), abs=1e-15)
    with pytest.raises(ValueError):
        loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], s["data"], 2000, parent=parent.rows)


def test_prefix_stage_matches_the_full_stream(setup):
    s, n, R = setup, 200, 5
    m = LAYOUT.m_n(prefix_rows=2000, shadow_R=R, n=n)
    F_stream = s["F_child"][s["perm"]]
    pos_a, pos_b = streams.stage_positions(s["perm"], LAYOUT.cut(m))
    parent = loopscore.score_stream(s["F_parent"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=R)
    full = loopscore.score_stream(F_stream, LAYOUT, s["perm"], s["data"], n, shadow_R=R, prefix_rows=m,
                                  parent=parent.rows, delta_headroom=0.001)
    pre = loopscore.score_stream(F_stream[pos_a], LAYOUT, s["perm"], s["data"], n, m=m, shadow_R=R,
                                 prefix_rows=m, parent=parent.rows, delta_headroom=0.001)
    for k in ("V_ll", "V_err", "V2_ll", "V2_err", "TR_ll", "TR_err", "dV", "sd_dV", "dV2", "shadow_ll", "shadow_err"):
        assert pre.fields[k] == full.fields[k], k
    assert pre.fields["T_rows"] == m and pre.fields["T_ll_prefix"] is None and pre.fields["dT_ll_prefix"] is None
    assert pre.fields["T_ll"] == full.fields["T_ll_prefix"] and pre.fields["dT_ll"] == full.fields["dT_ll_prefix"]
    assert pre.fields["label_rows"] == m and np.array_equal(pre.rows["t_ll"], full.rows["t_ll"][:m])
    assert np.array_equal(pre.rows["sh_ll"], full.rows["sh_ll"])
    merged = streams.merge_stages(F_stream[pos_a], pos_a, F_stream[pos_b], pos_b)  # a completed proposal
    again = loopscore.score_stream(merged, LAYOUT, s["perm"], s["data"], n, shadow_R=R, prefix_rows=m,
                                   parent=parent.rows, delta_headroom=0.001)
    assert again.fields == full.fields


def test_full_set_prefix_fields_use_the_rows_a_prefix_label_would_use(setup):
    """When R × n > prefix_rows (n = 20,000 with R = 30: 600,000 rows), a prefix label is computed on m_n rows, so
    the full set's prefix fields (the AMB-08 comparison) must be too."""
    s, n, R = setup, 200, 20
    m = LAYOUT.m_n(prefix_rows=2000, shadow_R=R, n=n)
    assert m == 4000
    F_stream = s["F_child"][s["perm"]]
    parent = loopscore.score_stream(s["F_parent"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=R)
    full = loopscore.score_stream(F_stream, LAYOUT, s["perm"], s["data"], n, shadow_R=R, prefix_rows=2000,
                                  parent=parent.rows, delta_headroom=0.001)
    pos_a, _ = streams.stage_positions(s["perm"], LAYOUT.cut(m))
    pre = loopscore.score_stream(F_stream[pos_a], LAYOUT, s["perm"], s["data"], n, m=m, shadow_R=R,
                                 parent=parent.rows, delta_headroom=0.001)
    f = full.fields
    assert (f["T_ll_prefix"], f["T_err_prefix"], f["dT_ll_prefix"], f["se_dT_ll_prefix"]) == \
        (pre.fields["T_ll"], pre.fields["T_err"], pre.fields["dT_ll"], pre.fields["se_dT_ll"])
    assert pre.fields["label_rows"] == m and f["T_ll_prefix"] != float(full.rows["t_ll"][:2000].mean())


def test_shadow_slicing(setup):
    s, n, R = setup, 200, 5
    out = loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], s["data"], n, shadow_R=R)
    F_P = s["F_child"][LAYOUT.priv_offset:]
    for k in range(R):
        rows = slice(k * n, (k + 1) * n)
        assert out.fields["shadow_ll"][k] == float(risk.log_loss_rows(s["shadow_y"][rows], F_P[rows]).mean())
        assert out.fields["shadow_err"][k] == float(risk.error_rows(s["shadow_y"][rows], F_P[rows]).mean())
    with pytest.raises(ValueError):
        loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], s["data"], 2000, shadow_R=3)


def test_invalid_predictions_become_invalid_proba(setup):
    s = setup
    F = s["F_child"][s["perm"]]
    bad = [F[:-1], F[:, :1], np.where(np.arange(F.size).reshape(F.shape) == 7, np.nan, F), -F,
           np.full_like(F, 0.6)]
    for b in bad:
        with pytest.raises(ScoreFailure) as e:
            loopscore.score_stream(b, LAYOUT, s["perm"], s["data"], 200)
        assert e.value.kind == "invalid_proba"
    pos_a, _ = streams.stage_positions(s["perm"], LAYOUT.cut(2000))
    with pytest.raises(ScoreFailure):
        loopscore.score_stream(F[pos_a][:-1], LAYOUT, s["perm"], s["data"], 200, m=2000)


def test_oracle_error_and_shapes_are_refused(setup):
    s = setup
    with pytest.raises(ValueError):
        ScoringData(2, s["dr"].val.y, s["dr"].val2.y, s["dr"].train.y, s["P"], 2e-8)
    with pytest.raises(ValueError):
        ScoringData(2, s["dr"].val.y, s["dr"].val2.y, s["dr"].train.y, s["P"], float("nan"))
    short = ScoringData(2, s["dr"].val.y[:100], s["dr"].val2.y, s["dr"].train.y, s["P"], s["err"])
    with pytest.raises(ValueError):
        loopscore.score_stream(s["F_child"][s["perm"]], LAYOUT, s["perm"], short, 50)


def test_three_classes_against_the_scorer():
    g = make_rng("loopscore", "k3")
    lay = StreamLayout(val=600, val2=600, train=300, priv=2000)
    P = g.dirichlet([1.0, 2.0, 3.0], lay.priv)
    y = lambda rows: g.integers(0, 3, rows)  # noqa: E731
    data = ScoringData(3, y(lay.val), y(lay.val2), y(lay.train), P, 0.0,
                       loopscore.shadow_labels(g.random(lay.priv), P))
    F = g.dirichlet([2.0, 2.0, 2.0], lay.n_rows)
    perm = g.permutation(lay.n_rows)
    out = loopscore.score_stream(F[perm], lay, perm, data, 300, shadow_R=4)
    sets = ScoringSets(3, np.zeros((300, 1)), data.val_y[:300], np.zeros((300, 1)), data.val2_y[:300],
                       np.zeros((lay.priv, 1)), P, data.shadow_y, priv_P_err=0.0)
    sperm = np.random.default_rng(3).permutation(600 + lay.priv)
    Fs = np.concatenate([F[:300], F[600:900], F[lay.priv_offset:]])
    ref = score_predictions(sets, Fs[sperm], sperm, shadow_n=300, shadow_R=4)
    assert (out.fields["V_ll"], out.fields["V2_err"], out.fields["T_ll"], out.fields["T_err"]) == \
        (ref["V_log_loss"], ref["V2_error"], ref["T_log_loss"], ref["T_error"])
    assert out.fields["shadow_ll"] == ref["shadow_log_loss"].tolist()


def test_sigma0_against_monte_carlo_with_sampled_labels(setup):
    s = setup
    F_P = s["F_child"][LAYOUT.priv_offset:]
    sig = loopscore.sigma0(s["P"], F_P)
    g = make_rng("loopscore", "sigma0")
    reps = 200
    c = np.cumsum(s["P"], axis=1)
    c[:, -1] = 1.0
    y = (g.random((reps, LAYOUT.priv))[..., None] > c[None]).sum(axis=-1)  # labels drawn from P, reps per row
    Q = risk.clip_renorm(F_P)
    ll = -np.log(np.take_along_axis(np.broadcast_to(Q, (reps,) + Q.shape), y[..., None], axis=-1)[..., 0])
    err = (risk.hard_labels(F_P)[None] != y).astype(float)
    assert sig["T_ll"] == pytest.approx(ll.mean(), rel=0.01)
    assert sig["sigma0_ll"] == pytest.approx(ll.std(), rel=0.02)
    assert sig["sigma0_err"] == pytest.approx(err.std(), rel=0.02)
    assert sig["T_err"] == pytest.approx(float(risk.exact_error_rows(s["P"], F_P).mean()), rel=1e-12)
