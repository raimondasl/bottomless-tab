"""Mounts and what crosses into a container (design §5.1, §5.2, §9.1 items 1-2, §11).

The evaluator's mount lists per mode are declared data (``evaluator.MOUNTS``); SandboxEvaluator
launches exactly these, after the content check of every mount source tested here.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from harness import prompt, sandbox, streams
from harness.evaluator import MOUNTS, check_mounts
from harness.starter import DataSource, DrawData, SCMDataSource, TrainRows, draw_data
from harness.streams import MountMismatch

# §9.1 item 1, as the design writes it
DESIGN = {
    "train": {"/work": (True, {"train.py"}), "/data": (True, {"train.npz"}), "/out": (False, set())},
    "predict": {"/work": (True, {"train.py"}), "/model": (True, {"model.pkl"}), "/data": (True, {"inputs.npy"}),
                "/out": (False, set())},
    "cv_train": {"/work": (True, {"train.py", "proposal.py"}), "/data": (True, {"train.npz"}),
                 "/out": (False, set())},
}


def test_mount_lists_per_mode_are_the_design_s():
    for mode, want in DESIGN.items():
        got = {dst: (ro, set(files)) for dst, ro, files in MOUNTS[mode]}
        assert got == want, mode
    for mode in ("purity", "cv_predict"):  # predict containers: the same four mounts
        assert {dst for dst, _, _ in MOUNTS[mode]} == {"/work", "/model", "/data", "/out"}
    for mode, mounts in MOUNTS.items():
        assert [ro for dst, ro, _ in mounts if dst == "/out"] == [False]  # only /out is writable
        assert all(ro for dst, ro, _ in mounts if dst != "/out")
        assert "/model" not in {d for d, _, _ in mounts} or mode not in ("train", "cv_train")  # never into train


def _sources(tmp_path, mode):
    out = {}
    for dst, _, files in MOUNTS[mode]:
        d = tmp_path / mode / dst.strip("/")
        d.mkdir(parents=True)
        for f in files:
            (d / f).write_bytes(b"x")
        out[dst] = d
    return out


@pytest.mark.parametrize("mode", list(MOUNTS))
def test_the_content_check_of_every_mount_source(tmp_path, mode):
    src = _sources(tmp_path, mode)
    check_mounts(mode, src)
    dst = next(d for d, _, files in MOUNTS[mode] if files)
    (src[dst] / "extra.txt").write_bytes(b"secret")  # any extra file, of any extension
    with pytest.raises(MountMismatch):
        check_mounts(mode, src)
    (src[dst] / "extra.txt").unlink()
    victim = sorted(src[dst].iterdir())[0]
    victim.unlink()  # a missing file
    with pytest.raises(MountMismatch):
        check_mounts(mode, src)
    victim.write_bytes(b"x")
    (src["/out"] / "leftover").write_bytes(b"x")  # /out must be empty
    with pytest.raises(MountMismatch):
        check_mounts(mode, src)
    (src["/out"] / "leftover").unlink()
    with pytest.raises(MountMismatch):
        check_mounts(mode, {**src, "/private": tmp_path})  # an undeclared mount
    with pytest.raises(MountMismatch):
        check_mounts(mode, {k: v for k, v in src.items() if k != "/out"})
    sub = tmp_path / "private" / "x"
    sub.mkdir(parents=True)
    with pytest.raises(MountMismatch):
        check_mounts(mode, {**src, "/out": sub})  # a never-mounted folder


def test_stream_stage_folders_are_mountable_as_data(tmp_path):
    folder = tmp_path / "full"
    folder.mkdir()
    np.save(folder / streams.STAGE_FILE, np.zeros((3, 2)), allow_pickle=False)
    src = _sources(tmp_path, "predict")
    check_mounts("predict", {**src, "/data": folder})


def test_train_npz_keys_are_exactly_x_and_y(tmp_path, monkeypatch):
    seen = {}

    def fake_run(name, mounts, env, args, limits, timeout, image):
        data = next(src for src, dst, _ in mounts if dst == "/data")
        with np.load(data / "train.npz", allow_pickle=False) as z:
            seen["keys"] = sorted(z.files)
        seen["mounts"] = sorted(dst for _, dst, _ in mounts)
        return 1, "", "", 0.1, False

    monkeypatch.setattr(sandbox, "_docker_run", fake_run)
    monkeypatch.setattr(sandbox, "docker_healthy", lambda: True)
    sb = sandbox.Sandbox(root=tmp_path)
    wd = sb.new_workdir()
    sb.train(wd, "x = 1\n", np.zeros((5, 3)), np.zeros(5, dtype=int), 7)
    assert seen == {"keys": ["X", "y"], "mounts": ["/data", "/out", "/work"]}


def test_no_harness_object_carries_latent_values(tmp_path):
    from helpers import linear_gaussian_instance
    from loop_fakes import KEY

    from bottomless import draws

    inst = linear_gaussian_instance()
    lay = streams.StreamLayout(val=200, val2=200, train=3000, priv=300)
    X = draws.private_inputs(inst, KEY, rows=lay.priv)
    P = np.full((lay.priv, 2), 0.5)
    src = SCMDataSource(inst, KEY, "pilot", 0, X, P, 0.0, lay)
    dd, X_all = draw_data(src, KEY, 0)
    p = X.shape[1]

    def walk(obj, path="dd", depth=0):
        assert type(obj).__name__ != "Sample", path
        if isinstance(obj, np.ndarray):
            assert obj.ndim < 2 or obj.shape[1] in (p, 2), f"{path} has {obj.shape[1]} columns (latent: {inst.d})"
        elif dataclasses.is_dataclass(obj) and depth < 4:
            for f in dataclasses.fields(obj):
                walk(getattr(obj, f.name), f"{path}.{f.name}", depth + 1)

    walk(dd)
    for attr in vars(src).values():
        walk(attr, "source")
    assert isinstance(src, DataSource)  # F9: the §5.1 protocol (Bottomless-real implements it in M3)
    assert not isinstance(object(), DataSource) and src.shadow_supported()
    assert src.val(50).X.shape == (50, p) and src.val2(50).y.shape == (50,) and src.eval_pool()[0].shape[0] == lay.priv
    assert not hasattr(src.train(), "Z") and set(dataclasses.asdict(src.train())) == {"X", "y"}
    assert isinstance(dd, DrawData) and isinstance(dd.train, TrainRows) and X_all.shape == (lay.n_rows, p)
    summary = prompt.data_summary(dd.train.X, dd.train.y, 2)
    assert len([ln for ln in summary.splitlines() if ln.startswith("V")]) == p
