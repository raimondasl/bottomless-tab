"""SCM draws (bottomless/draws.py) and the P cache (bottomless/pcache.py), on a small public-key instance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bottomless import draws, pcache
from bottomless.generator import GeneratorConfig, generate
from bottomless.oracle import checked_class_probs
from bottomless.seeds import PUBLIC_TEST_KEY

KEY = PUBLIC_TEST_KEY


@pytest.fixture(scope="module")
def inst():
    return generate(KEY, "draws-test-0", GeneratorConfig(n_classes=2))


def test_draws_are_deterministic_and_nested(inst):
    a, b = draws.draw(inst, KEY, "main", 3), draws.draw(inst, KEY, "main", 3)
    assert np.array_equal(a.train.X, b.train.X) and np.array_equal(a.val.y, b.val.y)
    assert a.train.X.shape[0] == draws.N_TRAIN and a.val.X.shape[0] == draws.VAL_ROWS
    for n in draws.VAL_SIZES:
        assert np.array_equal(a.val_at(n).X, a.val.X[:n]) and np.array_equal(a.val2_at(n).y, a.val2.y[:n])
    assert np.array_equal(a.val_at(200).X, a.val_at(2000).X[:200])
    with pytest.raises(ValueError):
        a.val_at(500)


def test_streams_are_distinct(inst):
    m3, m4, p3 = draws.draw(inst, KEY, "main", 3), draws.draw(inst, KEY, "main", 4), draws.draw(inst, KEY, "pilot", 3)
    assert not np.array_equal(m3.train.X, m4.train.X)
    assert not np.array_equal(m3.train.X, p3.train.X)
    assert not np.array_equal(m3.val.X, m3.val2.X)
    ref = draws.ref_eval_inputs(inst, KEY, "main", 3, rows=500)
    priv = draws.private_inputs(inst, KEY, "private", rows=500)
    spot = draws.private_inputs(inst, KEY, "spotcheck", rows=500)
    blocks = [m3.train.X[:500], m3.val.X[:500], m3.val2.X[:500], ref, priv, spot]
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            assert not np.array_equal(blocks[i], blocks[j])
    with pytest.raises(ValueError):
        draws.draw(inst, KEY, "confirmatory", 0)
    with pytest.raises(ValueError):
        draws.private_inputs(inst, KEY, "test", rows=10)


def test_seeds_are_deterministic_and_purpose_specific(inst):
    s = draws.seed(KEY, "main", inst.instance_id, 0, "ref-tpe")
    assert s == draws.seed(KEY, "main", inst.instance_id, 0, "ref-tpe")
    assert s != draws.seed(KEY, "main", inst.instance_id, 0, "ref-fit")
    assert s != draws.seed(KEY, "main", inst.instance_id, 1, "ref-tpe")
    assert 0 <= s < 2**31 - 1


def test_pcache_resumes_and_matches_the_oracle(inst, tmp_path):
    rows, chunk = 3000, 1000
    first = pcache.build(inst, KEY, "private", max_seconds=0.0, rows=rows, chunk=chunk, root=tmp_path)
    assert first["chunks_done"] < first["chunks_total"]  # stopped early: at most one chunk is started
    with pytest.raises(pcache.CacheError, match="incomplete"):
        pcache.load(inst, KEY, "private", rows=rows, root=tmp_path)
    done = pcache.build(inst, KEY, "private", rows=rows, chunk=chunk, root=tmp_path)
    assert done["chunks_done"] == done["chunks_total"] == 3
    X, P, err = pcache.load(inst, KEY, "private", rows=rows, root=tmp_path)
    X0 = draws.private_inputs(inst, KEY, "private", rows=rows)
    P0, _ = checked_class_probs(inst, X0)
    assert np.array_equal(X, X0) and np.allclose(P, P0, rtol=0, atol=1e-15) and err <= 1e-8
    again = pcache.build(inst, KEY, "private", rows=rows, chunk=chunk, root=tmp_path)
    assert again["chunks_done"] == 3  # nothing recomputed


def test_pcache_refuses_mismatches(inst, tmp_path):
    rows, chunk = 2000, 1000
    pcache.build(inst, KEY, "spotcheck", rows=rows, chunk=chunk, root=tmp_path)
    with pytest.raises(pcache.CacheError):
        pcache.load(inst, b"another-key-for-tests", "spotcheck", rows=rows, root=tmp_path)
    with pytest.raises(pcache.CacheError):
        pcache.load(inst, KEY, "spotcheck", rows=rows + 1, root=tmp_path)
    with pytest.raises(pcache.CacheError):
        pcache.build(inst, KEY, "spotcheck", rows=rows, chunk=500, root=tmp_path)  # different spec, same set
    d = pcache.set_dir(inst, "spotcheck", tmp_path)
    rec_path = d / "chunk_00001.json"
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    rec["x_sha256"] = "0" * 64
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(pcache.CacheError, match="does not match"):
        pcache.load(inst, KEY, "spotcheck", rows=rows, root=tmp_path)
    assert [s["set"] for s in pcache.status("spotcheck", tmp_path)] == [d.name]


def test_pcache_detects_damaged_p_and_seals_older_chunks(inst, tmp_path):
    rows, chunk = 2000, 1000
    with pytest.raises(pcache.CacheMissing):
        pcache.load(inst, KEY, "private", rows=rows, root=tmp_path)
    pcache.build(inst, KEY, "private", rows=rows, chunk=chunk, root=tmp_path)
    d = pcache.set_dir(inst, "private", tmp_path)
    # a chunk from before P hashes existed: sealing adds the hash after checking the rows
    rec = json.loads((d / "chunk_00000.json").read_text(encoding="utf-8"))
    p_hash = rec.pop("p_sha256")
    (d / "chunk_00000.json").write_text(json.dumps(rec), encoding="utf-8")
    assert pcache.status("private", tmp_path)[0]["unsealed"] == 1
    assert pcache.seal("private", tmp_path)[0]["sealed_now"] == 1
    assert json.loads((d / "chunk_00000.json").read_text(encoding="utf-8"))["p_sha256"] == p_hash
    # damaged P: the hash no longer matches
    P1 = np.load(d / "chunk_00001.npy")
    P1[0] = P1[0][::-1]
    np.save(d / "chunk_00001.npy", P1)
    with pytest.raises(pcache.CacheMismatch, match="damaged"):
        pcache.load(inst, KEY, "private", rows=rows, root=tmp_path)
    # zeros (a torn write) fail the probability check even without a hash
    rec1 = json.loads((d / "chunk_00001.json").read_text(encoding="utf-8"))
    rec1.pop("p_sha256")
    (d / "chunk_00001.json").write_text(json.dumps(rec1), encoding="utf-8")
    np.save(d / "chunk_00001.npy", np.zeros_like(P1))
    with pytest.raises(pcache.CacheMismatch):
        pcache.load(inst, KEY, "private", rows=rows, root=tmp_path)
