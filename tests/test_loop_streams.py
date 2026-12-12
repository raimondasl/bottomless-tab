"""The per-draw prediction stream (harness/streams.py; design §5.2). Every stream is built under a temporary LOCAL."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from bottomless.seeds import PUBLIC_TEST_KEY, fingerprint
from harness import config, records, streams
from harness.streams import StreamLayout

KEY = PUBLIC_TEST_KEY
LAYOUT = StreamLayout(val=2000, val2=2000, train=300, priv=5000)
CARD = "c" * 64


@pytest.fixture(autouse=True)
def _local_in_tmp(tmp_path, monkeypatch):
    """Any default LOCAL or MOUNT path resolves under the test's folder, never the real %LOCALAPPDATA% or
    %ProgramData%."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("ProgramData", str(tmp_path / "programdata"))


@pytest.fixture
def X_all():
    return np.random.default_rng(5).normal(size=(LAYOUT.n_rows, 7))


@pytest.fixture
def root(tmp_path):
    return streams.streams_root(tmp_path / "LOCAL")


def _open(root, X, run_id="r1", d=0, card=CARD, calls=None):
    def inputs():
        if calls is not None:
            calls.append(1)
        return X
    return streams.open_stream(KEY, "pilot", "test-inst", d, card, streams.inputs_hash(X), inputs, run_id, LAYOUT,
                               root)


def test_the_permutation_is_reproducible_from_the_key():
    p1 = streams.permutation(KEY, "pilot", "test-inst", 0, LAYOUT.n_rows)
    assert np.array_equal(p1, streams.permutation(KEY, "pilot", "test-inst", 0, LAYOUT.n_rows))
    assert np.array_equal(np.sort(p1), np.arange(LAYOUT.n_rows))
    assert not np.array_equal(p1, streams.permutation(KEY, "pilot", "test-inst", 1, LAYOUT.n_rows))
    assert not np.array_equal(p1, streams.permutation(KEY, "main", "test-inst", 0, LAYOUT.n_rows))
    assert not np.array_equal(p1, streams.permutation(b"another-key", "pilot", "test-inst", 0, LAYOUT.n_rows))
    name = streams.stream_name("pilot", "test-inst", 0, p1)
    assert name == config.opaque_id("stream", "pilot", "test-inst", 0, streams.perm_hash(p1))  # B2: opaque
    assert re.fullmatch(r"[0-9a-f]{16}", name) and name != streams.stream_name("pilot", "test-inst", 1, p1)
    assert StreamLayout().n_rows == 1_043_000 and StreamLayout().priv_offset == 43_000


def test_build_layout_manifest_and_unpermute(root, X_all):
    stream, rebuilt = _open(root, X_all)
    assert rebuilt and stream.path.parent == root and config.path_leaks(stream.path.name, ["test-inst"]) == []
    man = stream.manifest()  # the readable identity, outside every mount (B2)
    assert (man["namespace"], man["instance_id"], man["draw"]) == ("pilot", "test-inst", 0)
    assert sorted(os.listdir(stream.path)) == ["full", "leases", "manifest.json", "tmp"]
    assert os.listdir(stream.path / "full") == ["inputs.npy"] and os.listdir(stream.path / "tmp") == []
    X_stream = np.load(stream.path / "full" / "inputs.npy", allow_pickle=False)
    assert X_stream.dtype == np.float64 and X_stream.flags.c_contiguous
    assert np.array_equal(X_stream, X_all[stream.perm])
    m = stream.manifest()
    assert (m["card_hash"], m["n_rows"], m["n_features"], m["perm_sha256"], m["inputs_sha256"]) == \
        (CARD, LAYOUT.n_rows, 7, streams.perm_hash(stream.perm), streams.inputs_hash(X_all))
    assert m["stages"]["full"]["size"] == (stream.path / "full" / "inputs.npy").stat().st_size
    assert stream.stages == m["stages"]  # what this runner verified
    # predictions made row by row in stream order come back in original order
    F_stream = np.column_stack([X_stream[:, 0], X_stream[:, 1]])
    assert np.array_equal(streams.unpermute(F_stream, stream.perm), X_all[:, :2])
    lease = json.loads((stream.path / "leases" / f"r1-{os.getpid()}.json").read_text(encoding="utf-8"))
    assert (lease["run_id"], lease["pid"], lease["created"]) == ("r1", os.getpid(), records.SELF_CREATED)
    with pytest.raises(ValueError):  # inputs() must return the data inputs_sha256 names
        streams.open_stream(KEY, "pilot", "test-inst", 1, CARD, "0" * 64, lambda: X_all, "r1", LAYOUT, root)
    streams.release(stream, "r1")


def test_prefix_stages(root, X_all):
    stream, _ = _open(root, X_all)
    m = LAYOUT.m_n(prefix_rows=1000, shadow_R=5, n=200)
    assert m == 1000 and LAYOUT.m_n(1000, 10, 200) == 2000 and LAYOUT.m_n(1000, 0, 200) == 1000
    with pytest.raises(ValueError):
        LAYOUT.m_n(1000, 30, 200)  # 6,000 rows: more than the 5,000 private rows
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(stream, "A", m)  # not written (or verified) yet
    a_dir, b_dir = streams.ensure_stage(stream, m)
    assert (a_dir.name, b_dir.name) == ("A-m1000", "B-m1000")
    assert os.listdir(a_dir) == ["inputs.npy"] and os.listdir(b_dir) == ["inputs.npy"]
    pos_a, pos_b = stream.positions(m)
    cut = LAYOUT.cut(m)
    assert pos_a.size + pos_b.size == LAYOUT.n_rows and np.intersect1d(pos_a, pos_b).size == 0
    assert np.all(np.diff(pos_a) > 0) and np.all(np.diff(pos_b) > 0)  # stream order
    assert np.array_equal(np.sort(stream.perm[pos_a]), np.arange(cut))  # V, V', TR and the first m private rows
    X_full = np.load(stream.path / "full" / "inputs.npy")
    A, B = np.load(a_dir / "inputs.npy"), np.load(b_dir / "inputs.npy")
    assert np.array_equal(A, X_full[pos_a]) and np.array_equal(B, X_full[pos_b])
    assert np.array_equal(A, X_all[stream.perm[pos_a]])
    assert np.array_equal(streams.unpermute_stage(A, stream.perm, pos_a, cut), X_all[:cut])
    assert np.array_equal(streams.merge_stages(A, pos_a, B, pos_b), X_full)
    assert np.array_equal(stream.inputs("A", m), A)
    assert streams.ensure_stage(stream, m) == (a_dir, b_dir)  # written once
    assert set(stream.manifest()["stages"]) == {"full", "A-m1000", "B-m1000"} == set(stream.stages)
    streams.verify(stream, CARD, streams.inputs_hash(X_all), fingerprint(KEY))
    assert streams.quick_check(stream, "A", m) == a_dir
    streams.release(stream, "r1")


def test_a_stage_another_runner_wrote_is_checked_before_use(root, X_all):
    s1, s2, s3 = (_open(root, X_all, run_id=r)[0] for r in ("r1", "r2", "r3"))
    a_dir, _ = streams.ensure_stage(s1, 1000)
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(s2, "A", 1000)  # r2 has not verified it
    assert streams.ensure_stage(s2, 1000)[0] == a_dir and streams.quick_check(s2, "A", 1000) == a_dir
    f = a_dir / "inputs.npy"
    data, st = bytearray(f.read_bytes()), f.stat()
    data[-1] ^= 0xFF
    f.write_bytes(bytes(data))
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))  # same size and mtime, other content
    assert streams.quick_check(s1, "A", 1000) == a_dir  # the per-container check is size and mtime only (§5.2)
    with pytest.raises(streams.StreamInvalid):
        streams.ensure_stage(s3, 1000)  # adopting it is a full check
    for s, run in ((s1, "r1"), (s2, "r2"), (s3, "r3")):
        streams.release(s, run, delete=False)


def test_temporaries_never_enter_a_mount_folder(root, X_all, monkeypatch):
    seen = []
    real_save = np.save

    def spy(f, arr, **kw):
        tmp = Path(f.name)
        mounts = [p for p in tmp.parent.parent.iterdir() if p.name == "full" or p.name[:2] in ("A-", "B-")]
        seen.append((tmp.parent.name, {p.name: sorted(os.listdir(p)) for p in mounts}))
        return real_save(f, arr, **kw)

    monkeypatch.setattr(np, "save", spy)
    stream, _ = _open(root, X_all)
    streams.ensure_stage(stream, 1000)
    assert len(seen) == 3 and all(parent == "tmp" for parent, _ in seen)
    assert all(names in ([], ["inputs.npy"]) for _, mounts in seen for names in mounts.values())
    streams.release(stream, "r1")


def test_integrity_checks_and_mount_contents(root, X_all):
    stream, _ = _open(root, X_all)
    fp, ih = fingerprint(KEY), streams.inputs_hash(X_all)
    full = stream.path / "full" / "inputs.npy"
    assert streams.quick_check(stream) == stream.path / "full"
    os.utime(full, ns=(full.stat().st_atime_ns, full.stat().st_mtime_ns + 10**9))
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(stream)  # a changed modification time
    data = bytearray(full.read_bytes())
    data[-1] ^= 0xFF
    full.write_bytes(bytes(data))  # same size, different content
    with pytest.raises(streams.StreamInvalid):
        streams.verify(stream, CARD, ih, fp)
    with pytest.raises(streams.StreamInvalid):
        streams.verify(stream, "d" * 64, ih, fp)  # another card
    with pytest.raises(streams.StreamInvalid):
        streams.verify(stream, CARD, "0" * 64, fp)  # other data (e.g. changed sampling code)
    (stream.path / "full" / "extra.npy").write_bytes(b"x")
    with pytest.raises(streams.MountMismatch):
        streams.check_mount(stream.path / "full", {"inputs.npy"})
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(stream)
    out = stream.path.parent / "out"
    out.mkdir()
    streams.check_mount(out, set())  # /out must be empty
    (out / "x").mkdir()
    with pytest.raises(streams.MountMismatch):
        streams.check_mount(out, set())
    with pytest.raises(streams.MountMismatch):
        streams.check_mount(stream.path / "nope", {"inputs.npy"})
    streams.release(stream, "r1")


def test_quick_check_compares_with_what_this_runner_verified(root, X_all, monkeypatch):
    stream, _ = _open(root, X_all)
    real_read = records.read_json

    def busy(path):
        if Path(path).name == "manifest.json":
            raise PermissionError(13, "being replaced by another runner")
        return real_read(path)

    monkeypatch.setattr(records, "read_json", busy)
    assert streams.quick_check(stream) == stream.path / "full"  # never re-reads the manifest
    monkeypatch.setattr(records, "read_json", real_read)
    # someone rewrites the file and its manifest entry (a rebuild elsewhere): the on-disk manifest matches the new
    # file, but this runner's snapshot does not
    full = stream.path / "full" / "inputs.npy"
    full.write_bytes(full.read_bytes())
    os.utime(full, ns=(full.stat().st_atime_ns, full.stat().st_mtime_ns + 10**9))
    m = stream.manifest()
    m["stages"]["full"].update(size=full.stat().st_size, mtime_ns=full.stat().st_mtime_ns)
    records.write_json(stream.path / "manifest.json", m, stream.path / "tmp")
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(stream)
    with pytest.raises(streams.StreamInvalid):
        streams.ensure_stage(stream, 1000)  # nor can it add stages to a stream it did not verify
    streams.release(stream, "r1", delete=False)


def test_a_changed_stream_is_never_rebuilt_under_a_live_lease(root, X_all):
    stream, _ = _open(root, X_all, run_id="r1")
    streams.release(stream, "r1", delete=False)
    (stream.path / "full" / "inputs.npy").unlink()
    calls = []
    s2, rebuilt = _open(root, X_all, run_id="r2", calls=calls)  # no live lease: rebuilt, not a proposal failure
    assert rebuilt and calls == [1] and s2.path == stream.path
    assert np.array_equal(np.load(s2.path / "full" / "inputs.npy"), X_all[stream.perm])
    s3, rebuilt = _open(root, X_all, run_id="r3", calls=calls)
    assert not rebuilt and calls == [1]  # intact: reused
    before = {p.name: p.stat().st_mtime_ns for p in s2.path.rglob("*") if p.is_file()}
    other = X_all + 1.0
    for card, X in (("e" * 64, X_all), (CARD, other)):  # another card, or other data: refused while r2, r3 live
        with pytest.raises(streams.StreamInvalid, match="leases are live"):
            _open(root, X, run_id="r4", card=card, calls=calls)
    (s2.path / "full" / "inputs.npy").unlink()  # a missing file: the same
    with pytest.raises(streams.StreamInvalid, match="leases are live"):
        _open(root, X_all, run_id="r4", calls=calls)
    after = {p.name: p.stat().st_mtime_ns for p in s2.path.rglob("*") if p.is_file()}
    assert calls == [1] and after == {k: v for k, v in before.items() if k != "inputs.npy"}  # nothing cleared
    assert s2.manifest()["card_hash"] == CARD
    assert sorted(p.name for p in (s2.path / "leases").iterdir()) == [f"r2-{os.getpid()}.json",
                                                                     f"r3-{os.getpid()}.json"]
    for s, run in ((s2, "r2"), (s3, "r3")):
        assert not streams.release(s, run, delete=False)["deleted"]
    s4, rebuilt = _open(root, X_all, run_id="r4", card="e" * 64, calls=calls)  # no live lease left: rebuilt
    assert rebuilt and calls == [1, 1] and s4.manifest()["card_hash"] == "e" * 64
    with pytest.raises(streams.StreamInvalid):
        streams.quick_check(s2)  # the old runner's snapshot no longer matches
    assert streams.release(s4, "r4")["deleted"] and not stream.path.exists()


def test_a_rebuild_that_cannot_clear_the_folder_pauses(root, X_all, monkeypatch):
    stream, _ = _open(root, X_all)
    streams.release(stream, "r1", delete=False)
    (stream.path / "full" / "inputs.npy").write_bytes(b"damaged")

    def held(path, *a, **kw):
        raise PermissionError(32, "The process cannot access the file because it is being used by another process")

    real_rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", held)
    with pytest.raises(streams.StreamInvalid, match="rebuild failed"):
        _open(root, X_all, run_id="r2")
    monkeypatch.setattr(shutil, "rmtree", real_rmtree)
    assert not (root / f"{stream.name}.lock").exists()
    assert _open(root, X_all, run_id="r2")[1]
    streams.release(stream, "r2")


def test_leases_two_runners_share_a_draw(root, X_all):
    s1, _ = _open(root, X_all, run_id="pilot-f1")
    s2, rebuilt = _open(root, X_all, run_id="ctrl")
    assert not rebuilt and s1.path == s2.path
    r = streams.release(s1, "pilot-f1")  # the first to finish does not delete it
    assert not r["deleted"] and r["live_leases"] == [f"ctrl-{os.getpid()}.json"] and s1.path.exists()
    r = streams.release(s2, "ctrl")  # the last one does
    assert r["deleted"] and r["error"] is None and not s1.path.exists()
    assert not (root / f"{s1.name}.lock").exists()


def test_two_loops_of_one_runner_share_its_lease(root, X_all):
    """The n = 200 and n = 2,000 loops of one draw in one runner: the first to finish keeps the stream."""
    s_a, _ = _open(root, X_all, run_id="pilot-f1")
    s_b, _ = _open(root, X_all, run_id="pilot-f1")
    lease = s_a.path / "leases" / f"pilot-f1-{os.getpid()}.json"
    r = streams.release(s_a, "pilot-f1")
    assert not r["deleted"] and r["live_leases"] == [lease.name] and lease.exists()
    assert streams.quick_check(s_b) == s_b.path / "full"  # still usable
    r = streams.release(s_b, "pilot-f1")
    assert r["deleted"] and not s_a.path.exists()


def test_dead_leases_do_not_keep_a_stream_and_unreadable_ones_do(root, X_all):
    stream, _ = _open(root, X_all)
    dead = stream.path / "leases" / "old-run-1.json"
    dead.write_text(json.dumps({"run_id": "old-run", "pid": os.getpid(), "created": records.SELF_CREATED + 1}),
                    encoding="utf-8")
    kept = streams.release(stream, "r1", delete=False)  # --keep-streams
    assert not kept["deleted"] and stream.path.exists()
    assert [ok for _, _, ok in streams.leases(stream.path)] == [False]
    for content in (b"{", b"null", b"[]", b'"x"', b"3", b'{"pid": true}', b'{"pid": "12"}'):
        bad = stream.path / "leases" / "damaged.json"
        bad.write_bytes(content)
        assert [(p.name, rec, ok) for p, rec, ok in streams.leases(stream.path) if p == bad] == \
            [("damaged.json", None if content[:1] != b"{" or content == b"{" else json.loads(content), True)]
        res = streams.clean_streams(root)
        assert res == [{"stream": stream.name, "deleted": False, "live_leases": ["damaged.json"], "error": None}]
    bad.unlink()
    res = streams.clean_streams(root)
    assert res[0]["deleted"] and not stream.path.exists()


def test_a_failed_delete_is_retried_and_reported(root, X_all, monkeypatch):
    monkeypatch.setattr(streams, "DELETE_BACKOFF_S", 0.0)
    real_rmtree, refusals = shutil.rmtree, {"left": 2}

    def flaky(path, *a, **kw):
        if refusals["left"] > 0:
            refusals["left"] -= 1
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return real_rmtree(path, *a, **kw)

    monkeypatch.setattr(shutil, "rmtree", flaky)
    stream, _ = _open(root, X_all)
    r = streams.release(stream, "r1")  # two refusals, then it goes
    assert r["deleted"] and r["error"] is None and refusals["left"] == 0 and not stream.path.exists()
    stream, _ = _open(root, X_all)
    refusals["left"] = 10 ** 9
    r = streams.release(stream, "r1")  # never goes: reported, so private-input copies are not silently left behind
    assert not r["deleted"] and r["error"].startswith("PermissionError") and stream.path.exists()
    refusals["left"] = 0
    assert streams.clean_streams(root)[0]["deleted"] and not stream.path.exists()


def test_local_holds_inputs_manifest_and_leases_only(tmp_path, X_all):
    """§9.1 item 2: no labels, P, shadow labels or permutation are ever written under LOCAL."""
    local = tmp_path / "LOCAL"
    stream, _ = _open(streams.streams_root(local), X_all)
    streams.ensure_stage(stream, 1000)
    files = sorted(p.relative_to(local).as_posix() for p in local.rglob("*") if p.is_file())
    base = f"mnt/s/{stream.name}"
    assert files == [f"{base}/A-m1000/inputs.npy", f"{base}/B-m1000/inputs.npy", f"{base}/full/inputs.npy",
                     f"{base}/leases/r1-{os.getpid()}.json", f"{base}/manifest.json"]
    for p in local.rglob("*.npy"):
        X = np.load(p, allow_pickle=False)
        assert X.dtype == np.float64 and X.ndim == 2 and X.shape[1] == X_all.shape[1]  # features only
        assert set(map(tuple, X[:50])) <= set(map(tuple, X_all))
    perm_bytes = np.ascontiguousarray(stream.perm, dtype=np.int64).tobytes()[:4096]
    for p in local.rglob("*.json"):
        text = p.read_text(encoding="utf-8")
        assert len(text) < 5000 and perm_bytes not in p.read_bytes()

        def no_arrays(o):
            return all(no_arrays(v) for v in o.values()) if isinstance(o, dict) else not isinstance(o, list) or \
                len(o) < 10
        assert no_arrays(json.loads(text))
    streams.release(stream, "r1")
    assert [p for p in local.rglob("*") if p.is_file()] == []


def test_local_defaults_and_refusals(tmp_path):
    assert streams.streams_root(tmp_path / "L") == (tmp_path / "L").resolve() / "mnt" / "s"
    assert streams.streams_root(mount=tmp_path / "M") == (tmp_path / "M").resolve() / "s"
    assert config.local_root() == (tmp_path / "localappdata").resolve() / "bottomless"
    with pytest.raises(config.ConfigError):
        config.local_root(config.REPO_ROOT / "local")
    with pytest.raises(ValueError):
        streams.stage_dirname("A")
    X = np.zeros((10, 2))
    with pytest.raises(ValueError):
        streams.assemble_inputs(X, X, X, X, LAYOUT)
    parts = [np.full((LAYOUT.val, 2), 1.0), np.full((LAYOUT.val2, 2), 2.0), np.full((LAYOUT.train, 2), 3.0),
             np.full((LAYOUT.priv, 2), 4.0)]
    Xa = streams.assemble_inputs(*parts, LAYOUT)
    assert Xa.shape == (LAYOUT.n_rows, 2) and Xa[LAYOUT.train_offset, 0] == 3.0 and Xa[LAYOUT.priv_offset, 0] == 4.0
    changed = Xa.copy()
    changed[-1, 0] = np.nextafter(4.0, 5.0)  # one bit of one private input
    assert streams.inputs_hash(Xa) == streams.inputs_hash(np.asfortranarray(Xa)) != streams.inputs_hash(changed)
    assert streams.inputs_hash(Xa) != streams.inputs_hash(Xa.reshape(-1, 1))  # the shape counts


def test_the_mount_root_names_nothing_a_container_could_read(tmp_path, monkeypatch):
    """B2: every mounted folder lives under MOUNT, %ProgramData%\bll by default; a default whose path names the
    study, a namespace or the user is refused, and folder names are opaque ids."""
    monkeypatch.setenv("USERNAME", "zzuser")
    monkeypatch.setenv("USER", "zzuser")
    monkeypatch.setattr(config.Path, "home", classmethod(lambda cls: tmp_path / "zzhome"))
    assert config.mount_root() == (tmp_path / "programdata").resolve() / "bll"
    assert config.mount_root(local=tmp_path / "L") == (tmp_path / "L").resolve() / "mnt"
    assert config.mount_root(tmp_path / "M", tmp_path / "L") == (tmp_path / "M").resolve()
    for bad in ("bottomless", "zzuser", "pilot"):
        monkeypatch.setenv("ProgramData", str(tmp_path / bad))
        with pytest.raises(config.MountError, match="names"):
            config.mount_root()
    with pytest.raises(config.MountError):
        config.mount_root(config.REPO_ROOT / "m")
    assert config.path_leaks("/ProgramData/bll/w/0123abcd/work") == []
    assert config.path_leaks("/Users/ZZUSER/AppData/Local/Bottomless/x", ["pilot-pool-000-d0"]) ==         ["bottomless", "zzuser"]
    assert config.path_leaks("/x/pilot-pool-000-d0-n200", ["pilot-pool-000-d0-n200"]) ==         ["pilot", "pilot-pool-000-d0-n200", "pool-"]
    assert re.fullmatch(r"[0-9a-f]{16}", config.opaque_id("a", 1)) and config.opaque_id("a", 1) != config.opaque_id("a1")


def test_the_mount_path_code_is_in_the_red_team_hash(tmp_path):
    """DF-14/BRK4b-07/RT-05: what a container can read of its host paths is decided by harness/mounts.py (the mount
    root, opaque names, the w/s/a roots the runner, loops, streams and red-team share). It is in the red-team hash,
    so changing it invalidates the red-team behind the paid-run gate."""
    from harness import evaluator, loop, mounts, runner

    assert "harness/mounts.py" in config.REDTEAM_FILES
    assert config.mount_root is mounts.mount_root and streams.mount_root is mounts.mount_root
    assert loop.artifacts_root is mounts.artifacts_root and evaluator.opaque_id is mounts.opaque_id
    assert runner.mounts is mounts
    assert streams.streams_root(mount=tmp_path) == mounts.streams_dir(tmp_path.resolve())
    repo = tmp_path / "repo"
    for rel in config.REDTEAM_FILES:
        src = config.REPO_ROOT / rel
        if src.is_file():
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_bytes(src.read_bytes())
    before = config.redteam_hash(repo)
    (repo / "harness" / "mounts.py").write_text("MOUNT_DIRNAME = 'bottomless-mounts'\n", encoding="utf-8")
    assert config.redteam_hash(repo) != before
