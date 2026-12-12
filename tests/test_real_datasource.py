"""Bottomless-real's data source in the harness (PREREG §1 "before M3", §5.11; ``harness/realdata.py``).

The data source on small synthetic tables (one with missing numeric and nominal cells, as adult has): its blocks are
the draw's rows after the train_mean_mode fill, re-derived here by hand; the stream holds V, V', train and the test
pool, features only; the scorer gets one-hot P and no shadow labels; the data summary's "no missing values" is true.
Then the config and science-hash wiring (SCM unchanged), the runner's refusals, and a fake-sandbox run of a real loop
through the runner, fully and prefix scored. The harness's named streams open to ``real`` with #181's
``harness/seeds.py`` change, and only to it (tested); the tests that build a real draw's stream check that the change
is in (``streams_take_real``).

Nothing here downloads a dataset or reads the master seed; the frozen δ file is read by its exact path only, and no
test prints a value from it.
"""

from __future__ import annotations

import csv
import math
import subprocess

import numpy as np
import pytest

from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
from harness import config, prompt, realdata, records, runner, seeds
from harness.config import ConfigError
from harness.starter import DataSource, draw_data
from loop_fakes import roots
from real import delta as rdelta
from real import draws as rdraws
from real import reference as rr
from real.datasets import DATASETS, TargetRule
from real.download import Table

KEY = PUBLIC_TEST_KEY
FROZEN = REPO_ROOT / "results" / "real-delta" / "real-delta-20261029" / "delta_real.csv"
N_ROWS, MIN_TEST = 10_000, 1_000  # 7,000 rows of train, V and V', and a 3,000-row test pool
POOL = N_ROWS - 7_000
DELTA = 0.001


def toy_prep(name="adult", n=N_ROWS, seed=4, missing=True):
    """A deduplicated binary task: two numeric columns, a nominal one (skewed codes) and a numeric one, the last two
    with missing cells when ``missing``."""
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, 4))
    X[:, 2] = g.choice(4, size=n, p=[0.1, 0.6, 0.2, 0.1]).astype(float)
    y = (g.uniform(size=n) < 1 / (1 + np.exp(-2.0 * X[:, 0] * X[:, 1] - 0.5 * X[:, 2]))).astype(int)
    if missing:
        X[g.choice(n, size=n * 3 // 100, replace=False), 2] = np.nan
        X[g.choice(n, size=n // 100, replace=False), 3] = np.nan
    t = Table(name, X, y.astype(str), tuple(f"f{i}" for i in range(4)), ("numeric", "numeric", "nominal", "numeric"),
              (None, None, ("a", "b", "c", "d"), None), "md5")
    return rdraws.prepare(t, TargetRule("binary", positive="1"), "binary")


@pytest.fixture(scope="module")
def prep():
    return toy_prep()


def source(prep, namespace="real", d=0):
    return realdata.RealDataSource(prep, KEY, namespace, d, instance_id="adult", min_test=MIN_TEST)


def delta_csv(path, prep, missing="train_mean_mode", dataset="adult"):
    row = dict.fromkeys(rdelta.CSV_FIELDS, "") | {"dataset": dataset, "data_hash": prep.data_hash, "missing": missing,
                                                  "delta_headroom_term": str(DELTA)}
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rdelta.CSV_FIELDS), lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    return path


@pytest.fixture
def streams_take_real():
    """The ``harness/seeds.py`` change is in (this branch): ``draw_rng`` takes ``real``, and only that."""
    assert seeds.HARNESS_NAMESPACES == seeds.NAMESPACES + ("real",)


def card_data(prep, tmp_path, **kw):
    return realdata.RealCardData(KEY, tables={"adult": prep}, delta_csv=delta_csv(tmp_path / "delta_real.csv", prep),
                                 min_test=MIN_TEST, **kw)


def by_hand(prep, namespace="main", d=0):
    """The draw's four blocks after the train_mean_mode fill, written out here (not with real.reference): a numeric
    column's missing cells take its training mean, the nominal column's its most frequent training code."""
    dr = rdraws.draw_indices(KEY, prep.name, prep.n_rows, d, namespace=namespace, min_test=MIN_TEST)
    tr = prep.X[dr.train]
    fill = np.array([np.nanmean(tr[:, j]) for j in range(tr.shape[1])])
    codes, counts = np.unique(tr[~np.isnan(tr[:, 2]), 2], return_counts=True)
    fill[2] = codes[np.argmax(counts)]
    out = []
    for idx in (dr.train, dr.val, dr.val2, dr.test):
        X = prep.X[idx].copy()
        for j in range(X.shape[1]):
            X[np.isnan(X[:, j]), j] = fill[j]
        out.append((X, prep.y[idx]))
    return dr, out


# --- the namespaces and the frozen δ file ---------------------------------------------------------------------------
def test_the_real_namespace_is_real_draws_main_label():
    assert config.REAL_NAMESPACES == (rdraws.NAMESPACES["main"],) == ("real",)  # no pilot loops (2026-11-08)
    assert realdata.LOOP_NAMESPACES == {"real": "main"} and realdata.N_DRAWS == {"real": 10}
    assert not hasattr(realdata, "REAL_PILOT_DRAWS") and rdraws.NAMESPACES["pilot"] == "real-pilot"  # kept there
    assert not set(config.REAL_NAMESPACES) & set(seeds.NAMESPACES)  # never an SCM namespace (the gates rely on it)
    assert seeds.REAL_NAMESPACES == config.REAL_NAMESPACES == ("real",)  # the harness's streams take exactly these
    assert all(realdata.harness_streams_take(KEY, ns) for ns in ("main", "pilot", "real"))
    with pytest.raises(ValueError, match="namespace must be one of"):
        seeds.draw_rng(KEY, "real-pilot", "covertype", 0, "stream-perm")


def test_with_the_pending_change_a_real_stream_is_its_own(streams_take_real):
    for ns in config.REAL_NAMESPACES:  # the SCM formula with the real namespace
        assert realdata.harness_streams_take(KEY, ns)
        a = seeds.draw_rng(KEY, ns, "covertype", 3, "stream-perm").random(4)
        assert np.array_equal(a, rng(KEY, "scm", ns, "covertype", "draw", "3", "harness", "stream-perm").random(4))
        for other in ("main", "pilot"):
            assert not np.array_equal(a, seeds.draw_rng(KEY, other, "covertype", 3, "stream-perm").random(4))
        assert not np.array_equal(a, rng(KEY, ns, "covertype", "draw", "3").random(4))  # nor real.draws' own label
    for bad in ("real-pilot", "real-ref", "ref", "Real"):  # no pilot loops; the reference draw has no loop
        assert not realdata.harness_streams_take(KEY, bad)


def test_the_frozen_real_delta_file_is_named_and_loads():
    assert rdelta.DELTA_REAL_CSV == FROZEN and FROZEN.is_file()
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", FROZEN.relative_to(REPO_ROOT).as_posix()],
                             cwd=REPO_ROOT, capture_output=True, text=True)
    assert tracked.returncode == 0, "the frozen file must be committed"
    with FROZEN.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert tuple(reader.fieldnames) == rdelta.CSV_FIELDS
    assert sorted(r["dataset"] for r in rows) == sorted(rr.PRIMARY)  # PREREG §5.11's six, one row each
    for r in rows:
        assert r["missing"] == "train_mean_mode" == realdata.MISSING_RULE and int(r["n_train"]) == 3000
        assert r["target_option"] == DATASETS[r["dataset"]].default_target
        assert realdata.dataset_name(r["dataset"].lower()) == r["dataset"]  # each one a config can name
        term = rdelta.headroom_term(r["dataset"], r["data_hash"], "train_mean_mode")  # no path: DELTA_REAL_CSV
        assert math.isfinite(term) and term == float(r["delta_headroom_term"])
        with pytest.raises(rdelta.DeltaRealMismatch):  # the rule the rows were made under, and only that one
            rdelta.headroom_term(r["dataset"], r["data_hash"], "train_mean")
    with pytest.raises(rdelta.DeltaRealMismatch, match="0 rows"):  # the spare has no frozen term
        rdelta.headroom_term("bank-marketing", "ab" * 32, "train_mean_mode")


# --- the data source ----------------------------------------------------------------------------------------------
def test_the_source_is_a_data_source_with_its_own_namespace_and_identity(prep):
    src = source(prep)
    assert isinstance(src, DataSource) and not src.shadow_supported()
    assert (src.namespace, src.instance_id, src.draw, src.n_classes) == ("real", "adult", 0, 2)
    assert src.card_hash == prep.data_hash  # the dataset's data hash as the card hash
    assert src.layout == realdata.layout(prep.n_rows) == runner.streams.StreamLayout(2000, 2000, 3000, POOL)
    ident = src.identity()
    dr = rdraws.make_draw(KEY, prep, 0, namespace="main", min_test=MIN_TEST)
    assert ident["draw_fingerprint"] == dr.fingerprint() and ident["pool_rows"] == POOL
    assert ident["missing"] == "train_mean_mode" and ident["filled_cells"] == int(np.isnan(prep.X).sum()) > 0
    assert "train" not in ident and not any(isinstance(v, np.ndarray) for v in ident.values())  # never the indices


def same(got, want):
    """Equal to the last bit except a filled numeric cell, whose mean may differ in the last place (np.nanmean's
    summation order is not the fill's)."""
    return got.shape == want.shape and np.allclose(got, want, rtol=0.0, atol=1e-12)


def test_the_blocks_are_the_draws_rows_after_the_fill(prep):
    src = source(prep)
    dr, ((Xt, yt), (Xv, yv), (Xv2, yv2), (Xs, ys)) = by_hand(prep)
    assert same(src.train().X, Xt) and np.array_equal(src.train().y, yt)
    assert same(src.val().X, Xv) and np.array_equal(src.val().y, yv)
    assert same(src.val2().X, Xv2) and np.array_equal(src.val2().y, yv2)
    X, P, err = src.eval_pool()
    assert same(X, Xs) and err == 0.0
    for got, idx in ((src.train().X, dr.train), (src.val().X, dr.val), (src.val2().X, dr.val2), (X, dr.test)):
        raw = prep.X[idx]
        kept = ~np.isnan(raw)
        assert np.array_equal(got[kept], raw[kept])  # every cell that was not missing, bit for bit
        assert set(np.unique(got[np.isnan(raw[:, 2]), 2])) == {1.0}  # the nominal column's training mode
    assert P.shape == (POOL, 2) and np.array_equal(P.argmax(axis=1), ys) and np.array_equal(P.sum(axis=1), np.ones(POOL))
    assert set(np.unique(P)) == {0.0, 1.0}  # one-hot labels as P
    for b in (src.train().X, src.val().X, src.val2().X, X):
        assert np.all(np.isfinite(b))
    for get in (src.val, src.val2):  # definition 6: the 200 rows are the first of the 2,000
        assert np.array_equal(get(200).X, get(2000).X[:200]) and np.array_equal(get(200).y, get().y[:200])


def test_a_dataset_with_no_missing_value_is_unchanged_by_the_fill():
    p = toy_prep(missing=False)
    src = realdata.RealDataSource(p, KEY, "real", 3, instance_id="adult", min_test=MIN_TEST)
    dr = rdraws.make_draw(KEY, p, 3, namespace="main", min_test=MIN_TEST)
    assert src.identity()["filled_cells"] == 0
    for got, idx in ((src.train().X, dr.train), (src.val().X, dr.val), (src.val2().X, dr.val2),
                     (src.eval_pool()[0], dr.test)):
        assert got.tobytes() == p.X[idx].tobytes()


def test_draws_namespaces_and_bad_rows_are_refused(prep):
    a = source(prep, "real", 0)
    assert not np.array_equal(source(prep, "real", 1).train().X, a.train().X)
    for ns, d in (("real", 10), ("real-pilot", 0), ("real", -1), ("real", True), ("pilot", 0), ("main", 0),
                  ("real-ref", 0)):
        with pytest.raises(realdata.RealDataRefused):
            realdata.RealDataSource(prep, KEY, ns, d, min_test=MIN_TEST)
    with pytest.raises(ValueError, match="test pool"):  # the 35,000-row floor by default
        realdata.RealDataSource(prep, KEY, "real", 0)
    bad = toy_prep(missing=False)
    bad.X[0, 1] = np.inf
    with pytest.raises(realdata.RealDataRefused, match="non-finite"):
        realdata.RealDataSource(bad, KEY, "real", 0, min_test=MIN_TEST)


def test_the_stream_holds_v_v_prime_train_and_the_pool_and_the_scorer_the_labels(prep, streams_take_real):
    src = source(prep)
    dd, X_all = draw_data(src, KEY, 30 * 200)  # shadow rows asked for: real data have none
    lay = dd.layout
    assert X_all.shape == (lay.n_rows, 4) and np.all(np.isfinite(X_all))  # features only: no label column
    assert np.array_equal(X_all[:2000], src.val().X)
    assert np.array_equal(X_all[lay.val2_offset:lay.train_offset], src.val2().X)  # V' is in the stream
    assert np.array_equal(X_all[lay.train_offset:lay.priv_offset], src.train().X)
    assert np.array_equal(X_all[lay.priv_offset:], src.eval_pool()[0])
    sc = dd.scoring
    assert sc.shadow_y is None and sc.oracle_max_err == 0.0 and np.array_equal(sc.P, src.eval_pool()[1])
    assert np.array_equal(sc.val_y, src.val().y) and np.array_equal(sc.val2_y, src.val2().y)
    assert np.array_equal(dd.train.y, src.train().y) and dd.card_hash == prep.data_hash
    assert dd.name == "real-adult-d0" and dd.folds.shape == (3000,) and set(np.unique(dd.folds)) == set(range(5))
    text = prompt.data_summary(dd.train.X, dd.train.y, dd.n_classes)
    assert "3,000 rows; 4 features named V1 to V4" in text and "no missing values." in text
    assert "nan" not in text.lower()


def test_card_data_reads_the_frozen_term_for_its_own_data_and_rule(prep, tmp_path):
    data = card_data(prep, tmp_path)
    inst = data.instance("adult")
    assert (inst.dataset, inst.card_hash(), inst.n_classes, inst.pool) == ("adult", prep.data_hash, 2, POOL)
    assert data.delta_headroom("adult", inst.card_hash()) == DELTA
    assert data.source(inst, "real", 0).delta_headroom(tmp_path / "delta_real.csv") == DELTA
    with pytest.raises(realdata.RealDataRefused, match="made for data"):
        data.delta_headroom("adult", "ab" * 32)
    other = realdata.RealCardData(KEY, tables={"adult": prep}, min_test=MIN_TEST,
                                  delta_csv=delta_csv(tmp_path / "other.csv", prep, missing="train_mean"))
    with pytest.raises(realdata.RealDataRefused, match="missing-value rule"):
        other.delta_headroom("adult", prep.data_hash)
    with pytest.raises(realdata.RealDataRefused, match="made for data"):  # the frozen file: adult's, not the toy's
        realdata.RealCardData(KEY, tables={"adult": prep}).delta_headroom("adult", prep.data_hash)
    with pytest.raises(realdata.RealDataRefused, match="not a pinned real dataset"):
        data.instance("pool-000")
    with pytest.raises(realdata.RealDataRefused, match="no table"):  # a table of another dataset under this id
        realdata.RealCardData(KEY, tables={"adult": toy_prep(name="higgs")}).instance("adult")
    changed = toy_prep(seed=5)
    with pytest.raises(realdata.RealDataRefused, match="not the pinned"):
        data.source(inst, "real", 0, changed)


def test_card_data_never_downloads(tmp_path):
    data = realdata.RealCardData(KEY, cache_dir=tmp_path / "empty")
    with pytest.raises(realdata.RealDataRefused, match="never downloads"):
        data.instance("miniboone")
    assert not (tmp_path / "empty").exists() or not any((tmp_path / "empty").iterdir())
    assert realdata.dataset_name("miniboone") == "MiniBooNE" and set(realdata.INSTANCE_IDS.values()) == set(DATASETS)


# --- the config and the science hash ------------------------------------------------------------------------------
def real_cfg(**over) -> dict:
    base = {"experiment": "m3-test", "namespace": "real", "draws": [0], "instances": ["adult"], "n_val": [200],
            "arms": ["F1"], "K": 6, "max_attempts": 12, "prefix_rows": POOL, "shadow_R": 0, "loops_in_flight": 1,
            "proposer": {"label": "fake", "kind": "scripted", "params": {"script": "e2e"}}}
    base.update(over)
    return base


def test_a_config_names_real_datasets_and_refuses_what_real_data_cannot_run():
    cfg = config.parse_config(real_cfg(namespace="real", instances=sorted(realdata.INSTANCE_IDS),
                                       draws=list(range(10)), n_val=[200, 2000]))
    assert len(cfg.loops) == 7 * 10 * 2 and cfg.has_real_data()
    assert cfg.loops[0].loop_id.startswith("real-adult-d0-n200-F1-D1-K6-")
    assert cfg.run_inputs[0] == "results/real-delta/real-delta-20261029/delta_real.csv"
    assert not any("delta_floor" in x for x in cfg.run_inputs)
    llm = {"label": "luna", "kind": "llm", "provider": "openai", "model": "m", "tier": "default", "max_tokens": 100}
    assert config.parse_config(real_cfg(proposer=llm, max_usd=1.0)).loops[0].proposer.kind == "llm"
    for over, msg in (({"shadow_R": 30}, "shadow_R 0"), ({"disclosure": "D2"}, "D2"), ({"n_val": [20000]}, "n_val"),
                      ({"draws": [10]}, "draws 0-9"), ({"namespace": "real-pilot"}, "namespace must be one of"),
                      ({"instances": ["pool-000"]}, "not pinned real"), ({"instances": ["MiniBooNE"]}, "lowercase"),
                      ({"namespace": "real-ref"}, "namespace must be one of"),
                      ({"proposer": {"label": "c5", "kind": "c5"}}, "proposers"),
                      ({"groups": [{"experiment": "m3-a"}, {"experiment": "m1-b", "namespace": "pilot",
                                                           "instances": ["pool-000"], "shadow_R": 30}]}, "not both")):
        with pytest.raises(ConfigError, match=msg):
            config.parse_config(real_cfg(**over))
    scm = config.parse_config({**real_cfg(), "namespace": "pilot", "instances": ["pool-000"], "shadow_R": 30})
    assert not scm.has_real_data() and "delta_floor" in scm.run_inputs[0]


def test_only_a_real_loops_science_hash_holds_the_real_data_code(tmp_path):
    for kind in config.PROPOSER_FILES:
        base = config.science_hash(kind)
        assert config.science_hash(kind, namespace="main") == config.science_hash(kind, namespace="pilot") == base
        assert config.science_files(kind, namespace="pilot") == config.science_files(kind)
        assert config.science_hash(kind, namespace="real") != base
        assert set(config.science_files(kind, namespace="real")) == \
            set(config.science_files(kind)) | set(config.REAL_SCIENCE_FILES)
    hashed = set(config.SCIENCE_FILES) | set(config.INFRA_FILES) | set(config.REDTEAM_FILES)
    assert not set(config.REAL_SCIENCE_FILES) & hashed  # no SCM hash reads the real-data code
    files = config.science_files("llm", namespace="real")
    for rel in files:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((config.REPO_ROOT / rel).read_bytes())
    real, scm = config.science_hash("llm", tmp_path, "real"), config.science_hash("llm", tmp_path)
    assert real == config.science_hash("llm", namespace="real") and scm == config.science_hash("llm")
    for rel in config.REAL_SCIENCE_FILES:
        with (tmp_path / rel).open("ab") as f:
            f.write(b"\n# changed\n")
        assert config.science_hash("llm", tmp_path, "real") != real and config.science_hash("llm", tmp_path) == scm, rel
        real = config.science_hash("llm", tmp_path, "real")


def test_default_data_follows_the_config(monkeypatch):
    monkeypatch.setattr(realdata, "load_master_key", lambda: KEY)
    import bottomless.seeds as bseeds

    monkeypatch.setattr(bseeds, "load_master_key", lambda: KEY)
    assert isinstance(runner.default_data(config.parse_config(real_cfg())), realdata.RealCardData)
    scm = config.parse_config({**real_cfg(), "namespace": "pilot", "instances": ["pool-000"], "shadow_R": 30})
    assert isinstance(runner.default_data(scm), runner.CardData) and not runner.is_real_data(runner.CardData(KEY))


# --- the runner -----------------------------------------------------------------------------------------------------
def test_a_refused_real_run_writes_no_provenance(prep, tmp_path):
    rts = roots(tmp_path)
    with pytest.raises(runner.RunRefused, match="not PREREG"):
        runner.Session(config.parse_config(real_cfg(prefix_rows=1000)), "real0", runner.Options(fake_sandbox=True),
                       rts, card_data(prep, tmp_path)).run()
    assert not (rts.committed / "real0" / "meta.json").exists()


def real_specs(**over):
    return list(config.parse_config(real_cfg(**over)).loops)


PREFIX_SCORED = {"F1": "accepted_or_near_delta", "default": "near_delta"}


def test_the_real_prefix_is_prereg_min_of_pool_and_m_n():
    """PREREG.md line 675: the first min(pool, m_n) test-pool rows, m_n = max(200,000, 30 n) (section 5.3)."""
    assert (realdata.PREFIX_FLOOR, realdata.PREFIX_PER_N) == (200_000, 30)
    assert realdata.prefix_rows_for(POOL, 200) == POOL and realdata.prefix_rows_for(38_312, 2000) == 38_312
    assert realdata.prefix_rows_for(574_012, 200) == realdata.prefix_rows_for(574_012, 2000) == 200_000
    assert realdata.prefix_rows_for(10 ** 6, 20_000) == 600_000  # the formula's 30 n term


def test_a_small_pool_is_fully_scored_on_the_whole_pool(streams_take_real):
    """The small-pool case (the five pools below 200,000 rows): the prefix is the whole pool, so the loop is fully
    scored with prefix_rows equal to the pool; anything else is refused."""
    insts = {"adult": realdata.RealInstance("adult", "adult", "binary", "ab" * 32, N_ROWS, 2)}
    for n in (200, 2000):
        realdata.check_specs(real_specs(n_val=[n]), insts, KEY)  # prefix_rows = POOL, fully scored
    for over, msg in (({"prefix_rows": POOL + 1}, "above"), ({"prefix_rows": 1000}, "not PREREG"),
                      ({"prefix_rows": POOL - 1}, "not PREREG"),
                      ({"prefix_rows": POOL, "full_scoring": PREFIX_SCORED}, "no stage B"),
                      ({"prefix_rows": 1000, "full_scoring": PREFIX_SCORED}, "not PREREG"),
                      ({"prefix_rows": 200_000}, "above")):
        with pytest.raises(realdata.RealDataRefused, match=msg):
            realdata.check_specs(real_specs(**over), insts, KEY)


def test_a_covertype_sized_pool_takes_a_200000_row_prefix(streams_take_real):
    """The covertype-sized case (574,012 pool rows): prefix_rows 200,000 at n = 200 and 2,000, prefix or fully scored;
    any other prefix is refused, the whole pool included."""
    pool = 574_012
    insts = {"covertype": realdata.RealInstance("covertype", "covertype", "type2_vs_rest", "ab" * 32, pool + 7_000, 2)}
    base = {"instances": ["covertype"], "n_val": [200, 2000]}
    for scoring in (PREFIX_SCORED, {"F1": "all", "default": "near_delta"}):
        realdata.check_specs(real_specs(**base, prefix_rows=200_000, full_scoring=scoring), insts, KEY)
    for over, msg in (({"prefix_rows": 199_999}, "not PREREG"), ({"prefix_rows": 200_001}, "not PREREG"),
                      ({"prefix_rows": pool}, "not PREREG"),
                      ({"prefix_rows": pool, "full_scoring": PREFIX_SCORED}, "no stage B"),
                      ({"prefix_rows": pool + 1}, "above"), ({"prefix_rows": 60_000}, "not PREREG")):
        with pytest.raises(realdata.RealDataRefused, match=msg):
            realdata.check_specs(real_specs(**base, **over), insts, KEY)


def test_pinning_refuses_what_the_harness_cannot_score(prep, tmp_path, loop_data, streams_take_real):
    data = card_data(prep, tmp_path)
    pinned, pins = runner.pin_specs(real_specs(), data)
    s = pinned[0]
    assert (s.card_hash, s.delta_headroom, s.namespace, s.prefix_rows) == (prep.data_hash, DELTA, "real", POOL)
    assert s.science_hash == config.science_hash("scripted", namespace="real") != config.science_hash("scripted")
    assert pins["cards"] == {"adult": prep.data_hash}
    for over, msg in (({"prefix_rows": POOL + 1}, "above"), ({"prefix_rows": 1000}, "not PREREG"),
                      ({"full_scoring": PREFIX_SCORED}, "no stage B")):
        with pytest.raises(runner.RunRefused, match=msg):
            runner.pin_specs(real_specs(**over), data)
    with pytest.raises(runner.RunRefused, match="made for data"):  # the frozen δ file holds adult's term, not the toy's
        runner.pin_specs(real_specs(), realdata.RealCardData(KEY, tables={"adult": prep}, min_test=MIN_TEST))
    no_row = realdata.RealCardData(KEY, tables={"adult": prep}, min_test=MIN_TEST,
                                   delta_csv=delta_csv(tmp_path / "higgs.csv", prep, dataset="higgs"))
    with pytest.raises(runner.RunRefused, match="0 rows"):
        runner.pin_specs(real_specs(), no_row)
    scm = config.parse_config({**real_cfg(), "namespace": "pilot", "instances": ["test-binary"], "shadow_R": 30})
    with pytest.raises(runner.RunRefused, match="namespaces differ"):
        runner.pin_specs(real_specs(), loop_data)
    with pytest.raises(runner.RunRefused, match="namespaces differ"):
        runner.pin_specs(list(scm.loops), data)


@pytest.mark.parametrize("scoring", ["all", "accepted_or_near_delta"])
def test_a_real_loop_runs_through_the_runner(prep, tmp_path, scoring, streams_take_real, monkeypatch):
    """Fully scored on the small toy pool as the rule says (prefix = the pool). The prefix-scored path needs a pool
    above m_n, so for it the rule's two constants are scaled down here (m_n = 1,000 below the 3,000-row pool), to run
    stage A and stage B through the runner without a 200,000-row table."""
    prefix = POOL
    if scoring != "all":
        monkeypatch.setattr(realdata, "PREFIX_FLOOR", 1000)
        monkeypatch.setattr(realdata, "PREFIX_PER_N", 1)
        prefix = 1000
    data = card_data(prep, tmp_path)
    cfg = config.parse_config(real_cfg(prefix_rows=prefix, full_scoring={"F1": scoring, "default": "near_delta"}))
    rts = roots(tmp_path)
    out = runner.Session(cfg, "real1", runner.Options(fake_sandbox=True), rts, data).run()
    loop_id = cfg.loops[0].loop_id
    assert out["exit_reason"] == "done" and out["loops"][loop_id]["K_reached"] == 6
    d = rts.raw / "real1" / "loops" / loop_id
    recs = records.read_jsonl(d / "proposals.jsonl")
    spec = records.read_json(d / "spec.json")
    assert spec["namespace"] == "real" and spec["card_hash"] == prep.data_hash and spec["shadow_R"] == 0
    assert spec["science_hash"] == config.science_hash("scripted", namespace="real")
    scored = [r for r in recs if r["V_ll"] is not None]
    assert scored and all(r["V2_ll"] is not None and r["shadow_ll"] is None and r["oracle_max_err"] == 0.0
                          for r in scored)  # V' scored from the first loop on; no shadow sets
    assert recs[0]["T_rows"] == POOL  # the starter: the whole pool
    rows = {r["T_rows"] for r in scored}
    assert rows == ({POOL} if scoring == "all" else {POOL, 1000})  # stage A's 1,000 rows, and completions
    labelled = [r for r in scored if r["a"] > 0 and r["label_status"] == "resolved"]
    assert labelled and all(r["delta_headroom"] == DELTA for r in labelled)
    req = records.read_json(d / "attempts" / "a0001" / "request.json")
    system = req["messages"][0]["content"]
    assert "3,000 rows; 4 features named V1 to V4" in system and "no missing values." in system
    assert "nan" not in system.lower().replace("nanmean", "")
    meta = records.read_json(rts.committed / "real1" / "meta.json")["start"]
    assert meta["namespaces"] == ["real"] and meta["card_hashes"] == {"adult": prep.data_hash}
    assert meta["code_hashes"]["science"] == {"scripted": config.science_hash("scripted", namespace="real")}
    assert meta["code_hashes"]["real_data"] == realdata.code_hash()
    caches = list((rts.raw / "draws" / f"real-{realdata.code_hash()[:8]}" / "draws").glob(
        "real-adult-d0-*-fake-sandbox"))
    assert len(caches) == 1 and records.read_json(caches[0] / "starter.json")["card_hash"] == prep.data_hash
    ev = [e for e in records.read_jsonl(rts.raw / "real1" / "events.jsonl") if e.get("event") == "stream"]
    dr = rdraws.make_draw(KEY, prep, 0, namespace="main", min_test=MIN_TEST)
    assert ev and ev[0]["real_draw"]["draw_fingerprint"] == dr.fingerprint()
