"""Bottomless-real pipeline, offline only: pinned table, target rules, dedup, nested disjoint draws with V', seed
namespaces and fingerprints, md5 refusal, strict ARFF parsing, the verified parse cache, and the G0 check end to
end on synthetic files (file:// URLs)."""

import json

import numpy as np
import pytest

import real.check as real_check
from bottomless.seeds import PUBLIC_TEST_KEY, fingerprint, rng
from real.check import (HARD_CHECKS, check_dataset, exit_code, parse_targets, recommend, run_check,
                        validate_run_id)
from real.datasets import DATASETS, SPARE_PREFERENCE, RealDataset, TargetRule
from real.download import (ChecksumError, _count_fields, arff_path, fetch, load_table, md5_file, parse_arff,
                           scan_arff, verify_md5)
from real.draws import (MIN_TEST, N_TRAIN, N_VAL, VAL_SIZES, Draw, apply_target_rule, conflicting_duplicates,
                        dedup_rows, draw_indices, prepare, verify_draw)

OTHER_KEY = b"bottomless-other-test-key-for-real-draws"
PLAN_ROWS = {"covertype": 581_012, "MiniBooNE": 130_064, "higgs": 98_050, "jannis": 83_733, "adult": 48_842,
             "electricity": 45_312, "bank-marketing": 45_211}
N = 50_000  # rows in synthetic draws


def toy_dataset(name: str, path, md5: str, **kw) -> RealDataset:
    base = dict(name=name, openml_id=999_999, version=1, file_id=1, target="class", n_classes_raw=2,
                expected_rows=0, expected_majority=0, expected_minority=0, n_features=3, n_numeric=2, n_nominal=1,
                expected_missing_cells=0, md5=md5, licence="test", upstream_licence="test",
                target_options={"binary": TargetRule("binary", positive="y")}, default_target="binary",
                source_url=path.as_uri())
    base.update(kw)
    return RealDataset(**base)


ARFF_HEADER = """% synthetic test file
@relation 'toy data'
@attribute 'f 0' numeric
@attribute f1 {'a','b',c}
@attribute f2 REAL
@attribute 'class' {'x','y'}
@data
"""
HEADER_LINES = ARFF_HEADER.count("\n")


def _toy_rows(n, seed=0, inf_row=None):
    g = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        f2 = "?" if 30 <= i < 40 else ("inf" if i == inf_row else repr(round(float(g.normal()), 6)))
        rows.append(f"{g.normal():.6f},{'abc'[i % 3]},{f2},{'xy'[int(g.uniform() < 0.3)]}")
    return rows


def _write(path, rows):
    path.write_bytes((ARFF_HEADER + "\n".join(rows) + "\n").encode())
    return path


def _toy_check_file(path):
    rows = _toy_rows(4300)
    rows += rows[:20]  # 20 exact duplicates
    rows += [r[:-1] + ("y" if r[-1] == "x" else "x") for r in rows[20:25]]  # 5 conflicting feature-duplicates
    _write(path, rows)
    labels = [r[-1] for r in rows]
    return len(rows), labels.count("x"), labels.count("y")


def _toy_for_check(tmp_path, name="toy"):
    src = tmp_path / f"{name}.arff"
    n_rows, nx, ny = _toy_check_file(src)
    return toy_dataset(name, src, md5_file(src), expected_rows=n_rows, expected_majority=max(nx, ny),
                       expected_minority=min(nx, ny), expected_missing_cells=10)


SMALL = dict(n_train=50, min_test=100)


# --- pinned table -------------------------------------------------------------------------------------------

def test_pinned_table_matches_plan_and_is_well_formed():
    assert {n: d.expected_rows for n, d in DATASETS.items()} == PLAN_ROWS
    assert len({d.openml_id for d in DATASETS.values()}) == len(DATASETS)
    for d in DATASETS.values():
        assert len(d.md5) == 32 and int(d.md5, 16) >= 0
        assert d.default_target in d.target_options
        assert d.n_features == d.n_numeric + d.n_nominal
        assert d.url.startswith(f"https://openml.org/data/v1/download/{d.file_id}/")
        # metadata-only bound: even before dedup, train + validation + V' + a 35k test pool fit at N_train = 3k
        assert d.expected_rows - N_TRAIN - 2 * N_VAL >= MIN_TEST
    assert DATASETS["bank-marketing"].expected_rows - N_TRAIN - 2 * N_VAL == 38_211
    assert DATASETS["covertype"].rule() == TargetRule("one_vs_rest", positive="2", note=DATASETS["covertype"].rule().note)
    assert DATASETS["jannis"].default_target == "majority_vs_rest" and DATASETS["higgs"].openml_id == 23512
    assert DATASETS["covertype"].required
    assert all(name in DATASETS and not DATASETS[name].required for name, _ in SPARE_PREFERENCE)
    with pytest.raises(KeyError):
        DATASETS["jannis"].rule("no-such-option")


# --- target rules --------------------------------------------------------------------------------------------

def test_target_rules():
    labels = np.array(["1", "2", "2", "3", "2", "1", "10", "3", "3"])
    keep, y, names = apply_target_rule(labels, TargetRule("one_vs_rest", positive="2"))
    assert keep.all() and names == ("not 2", "2") and y.tolist() == [0, 1, 1, 0, 1, 0, 0, 0, 0]
    _, y, names = apply_target_rule(labels, TargetRule("majority_vs_rest"))  # tie 2 vs 3: natural order wins
    assert names[1] == "2" and y.sum() == 3
    keep, y, names = apply_target_rule(labels, TargetRule("top_k", k=2))
    assert names == ("2", "3") and keep.sum() == 6 and y.tolist() == [0, 0, 1, 0, 1, 1]
    keep, y, names = apply_target_rule(labels, TargetRule("top_k", k=3))
    assert names == ("1", "2", "3") and keep.sum() == 8
    keep, y, names = apply_target_rule(labels, TargetRule("multiclass"))
    assert names == ("1", "2", "3", "10") and keep.all() and y[6] == 3  # numeric order, not "10" < "2"
    with pytest.raises(ValueError):
        apply_target_rule(labels, TargetRule("binary", positive="2"))  # three or more labels
    with pytest.raises(ValueError):
        apply_target_rule(labels, TargetRule("one_vs_rest", positive="7"))
    with pytest.raises(ValueError):
        TargetRule("top_k", k=1)


# --- dedup ---------------------------------------------------------------------------------------------------

def test_dedup_exact_rows_nan_and_signed_zero():
    X = np.array([[1.0, 2.0], [1.0, 2.0], [np.nan, 0.0], [np.nan, -0.0], [1.0, 3.0], [1.0, 2.0], [np.nan, 0.0]])
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    assert dedup_rows(X, y).tolist() == [0, 2, 4, 5, 6]  # first occurrences, file order
    # (1, 2) appears with labels 0 and 1, and (nan, 0) with 1 and 0: two groups, four rows
    assert conflicting_duplicates(X, y) == (2, 4)
    assert conflicting_duplicates(X[[0, 4]], y[[0, 4]]) == (0, 0)


def test_prepare_binarises_before_dedup():
    # rows 0 and 1 differ only in the raw label (3 vs 4); after "2 vs rest" both are 'not 2' and collapse
    from real.download import Table
    X = np.array([[0.0, 1.0], [0.0, 1.0], [5.0, 5.0], [6.0, 6.0]])
    t = Table("t", X, np.array(["3", "4", "2", "2"]), ("a", "b"), ("numeric", "numeric"), (None, None), "")
    p = prepare(t, TargetRule("one_vs_rest", positive="2"), "type2_vs_rest")
    assert (p.rows_raw, p.rows_task, p.n_rows, p.exact_duplicates) == (4, 4, 3, 1)
    assert p.y.tolist() == [0, 1, 1]
    q = prepare(t, TargetRule("multiclass"))
    assert q.n_rows == 4 and q.conflict_groups == 1 and q.data_hash != p.data_hash
    assert prepare(t, TargetRule("one_vs_rest", positive="2")).data_hash == p.data_hash


# --- draws ---------------------------------------------------------------------------------------------------

def _sets(d):
    return [set(a.tolist()) for a in (d.train, d.val, d.val2, d.test)]


def test_draw_blocks_partition_and_nest_with_v_prime():
    d = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0)
    assert verify_draw(d, PUBLIC_TEST_KEY) == []
    tr, va, v2, te = _sets(d)
    assert (len(tr), len(va), len(v2), len(te)) == (N_TRAIN, N_VAL, N_VAL, N - N_TRAIN - 2 * N_VAL)
    blocks = [tr, va, v2, te]
    assert all(not (a & b) for i, a in enumerate(blocks) for b in blocks[i + 1:])
    assert set().union(*blocks) == set(range(N))
    perm = rng(PUBLIC_TEST_KEY, "real", "toy", "draw", "0").permutation(N)
    assert np.array_equal(d.val2, perm[N_TRAIN + N_VAL: N_TRAIN + 2 * N_VAL])  # V' right after val
    for get in (d.val_idx, d.val2_idx):
        assert np.array_equal(get(200), get(2000)[:200])  # 200 within 2,000
        with pytest.raises(ValueError):
            get(2001)
    assert not set(d.val2_idx(2000).tolist()) & set(d.val_idx(2000).tolist())
    with pytest.raises(ValueError):  # 41,999 - 7,000 < 35,000
        draw_indices(PUBLIC_TEST_KEY, "toy", 41_999, 0)


def test_v_prime_can_be_turned_off():
    on = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0)
    off = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0, v_prime=False)
    assert len(off.val2) == 0 and len(off.test) == len(on.test) + N_VAL
    assert np.array_equal(on.train, off.train) and np.array_equal(on.val, off.val)  # same permutation
    with pytest.raises(ValueError):
        off.val2_idx(200)
    assert verify_draw(off, PUBLIC_TEST_KEY, v_prime=False) == []
    assert verify_draw(off, PUBLIC_TEST_KEY, v_prime=True)  # sizes do not match a V' draw
    draw_indices(PUBLIC_TEST_KEY, "toy", 40_000, 0, v_prime=False)  # 40,000 - 5,000 fits without V'


def test_reserved_validation_size_is_fixed():
    with pytest.raises(TypeError):
        draw_indices(PUBLIC_TEST_KEY, "toy", N, 0, n_val=200)
    d = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0)
    assert len(d.val) == max(VAL_SIZES) == d.n_val and d.n_val2 == max(VAL_SIZES)


def test_fingerprint_commits_to_block_sizes():
    a = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0)
    b = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0, n_train=3001)  # same permutation, shifted boundaries
    c = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0, v_prime=False)
    assert np.array_equal(np.concatenate([a.train, a.val, a.val2, a.test]),
                          np.concatenate([b.train, b.val, b.val2, b.test]))
    assert len({a.fingerprint(), b.fingerprint(), c.fingerprint()}) == 3
    # moving one row from val2 to test keeps the concatenation; the header still changes
    moved = Draw(a.dataset, a.draw, a.namespace, a.n_rows, a.n_train, a.n_val, a.n_val2, a.train, a.val,
                 a.val2[:-1], np.concatenate([a.val2[-1:], a.test]))
    assert moved.fingerprint() != a.fingerprint()


def test_draw_arguments_are_normalised():
    ref = draw_indices(PUBLIC_TEST_KEY, "toy", N, 3).fingerprint()
    for d, n in ((np.int64(3), N), (3.0, float(N)), (3, np.int32(N))):
        dr = draw_indices(PUBLIC_TEST_KEY, "toy", n, d)
        assert dr.fingerprint() == ref and type(dr.draw) is int and type(dr.n_rows) is int
    for bad in (3.5, True, "3", None):
        with pytest.raises(TypeError):
            draw_indices(PUBLIC_TEST_KEY, "toy", N, bad)
    with pytest.raises(ValueError):
        draw_indices(PUBLIC_TEST_KEY, "toy", N, -1)
    with pytest.raises(TypeError):
        draw_indices(PUBLIC_TEST_KEY, "toy", N + 0.5, 0)


def test_verify_draw_catches_faults():
    d = draw_indices(PUBLIC_TEST_KEY, "toy", N, 0)

    def with_(**kw):
        f = dict(d.__dict__)
        f.update(kw)
        return Draw(**f)

    assert verify_draw(with_(test=d.test.astype(float)))  # not integer
    assert verify_draw(with_(test=np.concatenate([d.test[:-1], [N]])))  # out of range
    assert verify_draw(with_(test=np.concatenate([d.test[:-1], d.train[:1]])))  # overlap
    assert verify_draw(with_(train=d.train[:-1], test=np.concatenate([d.train[-1:], d.test])))  # sizes
    assert verify_draw(d, OTHER_KEY)  # not the permutation of this key
    swapped_train, swapped_test = d.train.copy(), d.test.copy()
    swapped_train[0], swapped_test[0] = d.test[0], d.train[0]
    s = with_(train=swapped_train, test=swapped_test)
    assert verify_draw(s) == []  # sizes, range and partition all still hold
    assert verify_draw(s, PUBLIC_TEST_KEY) == ["blocks do not match the permutation re-derived from the key and seed label"]


def test_draws_are_deterministic_and_keyed():
    a = draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 3)
    b = draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 3)
    assert all(np.array_equal(x, y) for x, y in zip(_sets_arrays(a), _sets_arrays(b)))
    assert a.fingerprint() == b.fingerprint()
    # the seed label is exactly ("real", dataset, "draw", d)
    assert np.array_equal(a.train, rng(PUBLIC_TEST_KEY, "real", "toy", "draw", "3").permutation(45_000)[:N_TRAIN])
    for other in (draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 4), draw_indices(OTHER_KEY, "toy", 45_000, 3),
                  draw_indices(PUBLIC_TEST_KEY, "toy2", 45_000, 3)):
        assert not np.array_equal(a.train, other.train) and a.fingerprint() != other.fingerprint()


def _sets_arrays(d):
    return (d.train, d.val, d.val2, d.test)


def test_pilot_namespace_differs_from_main():
    main = draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 0, namespace="main")
    pilot = draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 0, namespace="pilot")
    assert pilot.namespace == "pilot" and main.fingerprint() != pilot.fingerprint()
    overlap = len(set(main.train.tolist()) & set(pilot.train.tolist())) / N_TRAIN
    assert overlap < 0.15  # independent: expected 3,000 / 45,000 = 0.067
    assert np.array_equal(pilot.train, rng(PUBLIC_TEST_KEY, "real-pilot", "toy", "draw", "0").permutation(45_000)[:N_TRAIN])
    assert verify_draw(pilot, PUBLIC_TEST_KEY) == []
    with pytest.raises(ValueError):
        draw_indices(PUBLIC_TEST_KEY, "toy", 45_000, 0, namespace="confirmatory")


# --- download and parse --------------------------------------------------------------------------------------

def test_md5_mismatch_is_refused(tmp_path):
    src = tmp_path / "src" / "toy.arff"
    src.parent.mkdir()
    src.write_bytes(b"@relation t\n@attribute a numeric\n@attribute class {x,y}\n@data\n1,x\n2,y\n")
    good = md5_file(src)
    verify_md5(src, good)
    with pytest.raises(ChecksumError):
        verify_md5(src, "0" * 32)
    cache = tmp_path / "cache"
    wrong = toy_dataset("toy", src, "0" * 32)
    with pytest.raises(ChecksumError):
        fetch(wrong, cache)
    assert not arff_path(wrong, cache).exists() and not list(cache.glob("*.part"))
    right = toy_dataset("toy", src, good)
    path = fetch(right, cache)
    assert path.read_bytes() == src.read_bytes() and not list(cache.glob("*.part"))
    assert json.loads(path.with_name(path.stem + ".provenance.json").read_text())["md5"] == good
    assert fetch(right, cache, download=False) == path  # cached copy re-verified
    path.write_bytes(path.read_bytes() + b"3,x\n")  # tampered cache
    with pytest.raises(ChecksumError):
        fetch(right, cache)
    with pytest.raises(FileNotFoundError):
        fetch(right, tmp_path / "empty", download=False)


def test_parse_arff_nominal_codes_and_missing(tmp_path):
    p = tmp_path / "t.arff"
    p.write_bytes((ARFF_HEADER + "1.5,a,2,'y'\n?,c,3.25,x\n-2,?,?,y\n0,'b',1e3,x\n").encode())
    t = parse_arff(p, "class", "t")
    assert t.feature_names == ("f 0", "f1", "f2") and t.feature_kinds == ("numeric", "nominal", "numeric")
    assert t.categories == (None, ("a", "b", "c"), None)
    assert t.labels.tolist() == ["y", "x", "y", "x"]
    expect = np.array([[1.5, 0, 2], [np.nan, 2, 3.25], [-2, np.nan, np.nan], [0, 1, 1000]])
    assert np.array_equal(t.X, expect, equal_nan=True)
    p.write_bytes((ARFF_HEADER + "1,d,2,x\n").encode())
    with pytest.raises(ValueError):
        parse_arff(p, "class")


def test_parse_refuses_rows_with_the_wrong_field_count(tmp_path):
    p = tmp_path / "short.arff"
    p.write_bytes((ARFF_HEADER + "1.5,a,2,y\n0.5,b,x\n").encode())  # second data row is short
    with pytest.raises(ValueError, match=rf"line {HEADER_LINES + 2}: expected 4 fields, found 3"):
        parse_arff(p, "class")
    p.write_bytes((ARFF_HEADER + "1.5,a,2,y,9\n").encode())
    with pytest.raises(ValueError, match="expected 4 fields, found 5"):
        scan_arff(p)
    p.write_bytes((ARFF_HEADER + "1.5,'a,2,y\n").encode())
    with pytest.raises(ValueError, match="unterminated quote"):
        scan_arff(p)
    assert _count_fields("1,'a,b',2,x") == 4 and _count_fields("O'Brien,1") == 2 and _count_fields('"x\\"y",2') == 2
    p.write_bytes((ARFF_HEADER + "% comment\n\n1.5,a,2,y\n").encode())
    assert scan_arff(p) == 1


def test_parse_refuses_numeric_targets(tmp_path):
    p = tmp_path / "num.arff"
    p.write_bytes(b"@relation r\n@attribute a numeric\n@attribute class numeric\n@data\n1,0\n2,1\n")
    with pytest.raises(ValueError, match="only nominal"):
        parse_arff(p, "class")


def test_parsed_cache_is_verified_and_stale_copies_are_reparsed(tmp_path):
    src = _write(tmp_path / "toy.arff", _toy_rows(60))
    ds = toy_dataset("toy", src, md5_file(src))
    cache = tmp_path / "cache"
    first = load_table(ds, cache)
    assert first.parsed_cache == "parsed (cache absent)"
    assert load_table(ds, cache).parsed_cache == "verified"
    npz = arff_path(ds, cache).with_suffix(".parsed.npz")
    side = arff_path(ds, cache).with_suffix(".parsed.json")

    def same(t):
        return np.array_equal(t.X, first.X, equal_nan=True) and np.array_equal(t.labels, first.labels)

    with npz.open("wb") as f:  # tampered content, valid archive
        np.savez(f, X=first.X + 1.0, labels=first.labels)
    t = load_table(ds, cache)
    assert t.parsed_cache == "parsed (cache stale: content sha256 mismatch)" and same(t)
    assert load_table(ds, cache).parsed_cache == "verified"
    side.write_text(side.read_text()[: len(side.read_text()) // 2])  # truncated sidecar
    t = load_table(ds, cache)
    assert t.parsed_cache.startswith("parsed (cache stale: unreadable") and same(t)
    npz.write_bytes(npz.read_bytes()[:100])  # truncated archive
    t = load_table(ds, cache)
    assert t.parsed_cache.startswith("parsed (cache stale: unreadable") and same(t)
    info = json.loads(side.read_text())
    info["key"]["scipy"] = "0.0.0"  # parsed under another scipy
    side.write_text(json.dumps(info))
    assert load_table(ds, cache).parsed_cache == "parsed (cache stale: cache key differs)"
    assert not list(cache.glob("*.part"))


# --- the G0 check --------------------------------------------------------------------------------------------

def test_check_end_to_end_on_synthetic_file(tmp_path):
    ds = _toy_for_check(tmp_path)
    kw = dict(key_kind="public", cache_dir=tmp_path / "cache", n_draws=3, out_root=tmp_path / "results",
              registry={"toy": ds}, **SMALL)
    meta = run_check("t1", ["toy"], **kw)
    assert meta["complete"] and meta["all_hard_checks_passed"] and exit_code(meta) == 0
    assert meta["seed_key"] == "public" and meta["seed_key_fingerprint"] == fingerprint(PUBLIC_TEST_KEY)
    assert meta["sessions"][0]["cache_dir"] == "custom" and len(meta["warnings"]) == 2  # n_train 50, 3 draws
    out = tmp_path / "results" / "t1"
    r = json.loads((out / "datasets.jsonl").read_text().splitlines()[0])
    assert (r["rows_raw"], r["rows_dedup"], r["exact_duplicates"]) == (4325, 4305, 20)
    assert (r["conflict_groups"], r["conflict_rows"]) == (5, 10)
    assert (r["missing_cells"], r["rows_with_missing"], r["n_numeric"], r["n_nominal"]) == (10, 10, 2, 1)
    assert r["test_pool"] == 4305 - 50 - 2 * N_VAL and r["fits"] and r["draw_invariants_ok"] and r["v_prime"]
    assert r["no_inf_features"] and r["md5_verified"] and r["parsed_cache"] == "parsed (cache absent)"
    assert (r["session_index"], r["git_dirty"] in (True, False)) == (0, True) and len(r["git_commit"]) in (0, 40)
    assert "val2_2000_share_range" in r["draws"] and len(r["draws"]["draws_sha256"]) == 64
    summary = (out / "summary.md").read_text(encoding="utf-8")
    for text in ("Testing only", "What this check does not show", "Records produced by", "V' 2,000 rows",
                 "Warning: n_train 50"):
        assert text in summary
    # resumable: a rerun skips the finished dataset and reuses the verified parse; changed parameters are refused
    meta2 = run_check("t1", ["toy"], **kw)
    assert len(meta2["sessions"]) == 2 and len((out / "datasets.jsonl").read_text().splitlines()) == 1
    assert meta2["complete"] and not meta2["mixed_commits"]
    with pytest.raises(ValueError):
        run_check("t1", ["toy"], **{**kw, "n_draws": 4})
    with pytest.raises(ValueError):
        run_check("t1", ["toy"], **{**kw, "v_prime": False})
    m3 = run_check("t2", ["toy"], **{**kw, "v_prime": False})
    r3 = json.loads((tmp_path / "results" / "t2" / "datasets.jsonl").read_text().splitlines()[0])
    assert m3["complete"] and r3["test_pool"] == 4305 - 50 - N_VAL and r3["parsed_cache_verified"]
    assert "val2_2000_share_range" not in r3["draws"]


def test_check_validates_arguments_before_any_work(tmp_path):
    ds = toy_dataset("toy", tmp_path / "missing.arff", "0" * 32)  # would fail if it were ever fetched
    kw = dict(key_kind="public", out_root=tmp_path / "results", registry={"toy": ds}, **SMALL)
    with pytest.raises(ValueError, match="--only"):
        run_check("v1", ["toy"], ["electricity"], **kw)
    with pytest.raises(ValueError, match="not being checked"):
        run_check("v1", ["toy"], targets={"jannis": "top2"}, **kw)
    with pytest.raises(KeyError):
        run_check("v1", ["toy"], targets={"toy": "no-such-option"}, **kw)
    for bad in ("../x", "a/b", "a\\b", "", "..", "x..y"):
        with pytest.raises(ValueError):
            run_check(bad, ["toy"], **kw)
    assert not (tmp_path / "results").exists()
    assert validate_run_id("real-check-20261003.a_1") == "real-check-20261003.a_1"
    assert parse_targets(["covertype=top2", " jannis = top3"], list(DATASETS)) == {"covertype": "top2", "jannis": "top3"}
    with pytest.raises(ValueError, match="NAME=OPTION"):
        parse_targets(["covertype"], list(DATASETS))
    with pytest.raises(ValueError, match="not among the datasets"):
        parse_targets(["covertype=top2"], ["electricity"])


def test_check_errors_give_nonzero_exit(tmp_path):
    src = _write(tmp_path / "toy.arff", _toy_rows(10))
    ds = toy_dataset("toy", src, "0" * 32)  # md5 will not match
    meta = run_check("e1", ["toy"], key_kind="public", cache_dir=tmp_path / "cache", out_root=tmp_path / "results",
                     registry={"toy": ds}, **SMALL)
    assert not meta["complete"] and exit_code(meta) == 1
    assert meta["sessions"][-1]["errors"][0]["error"].startswith("ChecksumError")


def test_master_key_must_match_the_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(real_check, "load_master_key", lambda: b"not-the-project-master-key-000000000")
    ds = toy_dataset("toy", tmp_path / "missing.arff", "0" * 32)
    with pytest.raises(ValueError, match="MASTER_KEY_FINGERPRINT"):
        run_check("m1", ["toy"], key_kind="master", out_root=tmp_path / "results", registry={"toy": ds}, **SMALL)
    assert not (tmp_path / "results").exists()


def test_infinite_feature_fails_a_hard_check(tmp_path):
    src = _write(tmp_path / "inf.arff", _toy_rows(4300, inf_row=100))
    rows = _toy_rows(4300, inf_row=100)
    labels = [r[-1] for r in rows]
    ds = toy_dataset("inf", src, md5_file(src), expected_rows=4300, expected_missing_cells=10,
                     expected_majority=max(labels.count("x"), labels.count("y")),
                     expected_minority=min(labels.count("x"), labels.count("y")))
    r = check_dataset(ds, PUBLIC_TEST_KEY, cache_dir=tmp_path / "cache", n_draws=2, **SMALL)
    assert r["inf_cells"] == 1 and not r["no_inf_features"] and not r["hard_checks_passed"]
    assert r["draw_invariants_ok"] and r["fits"]


def test_recommend_spare_rule_and_blocking():
    def rec(name, ok=True):
        return {"dataset": name, "hard_checks_passed": ok, "required": DATASETS[name].required,
                **{c: ok for c in HARD_CHECKS}}
    names = list(DATASETS)
    r = recommend([rec(n) for n in names])
    assert r["spare"] == SPARE_PREFERENCE[0][0] and len(r["primary"]) == 6 and r["note"] is None
    assert r["blocking"] == []
    r = recommend([rec(n, ok=(n != "adult")) for n in names])
    assert r["spare"] is None and len(r["primary"]) == 6 and "adult" in r["failed"] and r["blocking"] == []
    r = recommend([rec(n, ok=(n != "covertype")) for n in names])
    assert "covertype" in r["failed"] and len(r["blocking"]) == 1 and "covertype" in r["blocking"][0]


def test_run_warnings_follow_plan_section_9():
    """PLAN §9 fixes N_train at 3,000 (amended 2026-10-15; until then 3-5k) and 10 draws."""
    assert real_check.run_warnings(3000, 10) == []
    assert real_check.run_warnings(N_TRAIN, real_check.PLAN_DRAWS) == []
    assert real_check.run_warnings(4000, 10) == ["n_train 4000 is not PLAN §9's 3,000"]
    assert len(real_check.run_warnings(5000, 9)) == 2
