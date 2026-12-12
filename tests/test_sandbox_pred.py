"""The host's check of a container-written pred.npy (harness.sandbox._read_pred) and Docker-failure detection."""

from __future__ import annotations

import numpy as np

from harness.sandbox import _infra_failure, _read_pred


def test_valid_file_is_read(tmp_path):
    p = tmp_path / "pred.npy"
    np.save(p, np.full((5, 2), 0.5), allow_pickle=False)
    pred, why = _read_pred(p, 5, 2)
    assert why == "" and pred.shape == (5, 2)


def test_malformed_files_are_rejected_without_raising(tmp_path):
    cases = {}
    p = tmp_path / "empty.npy"
    p.write_bytes(b"")
    cases["empty"] = p
    p = tmp_path / "huge.npy"
    with open(p, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": "<f8", "fortran_order": False, "shape": (10**12, 2)})
    cases["huge header"] = p
    p = tmp_path / "zip.npy"
    with open(p, "wb") as f:
        np.savez(f, a=np.zeros(3))
    cases["zip"] = p
    p = tmp_path / "f4.npy"
    np.save(p, np.full((5, 2), 0.5, dtype=np.float32))
    cases["float32"] = p
    p = tmp_path / "shape.npy"
    np.save(p, np.full((4, 2), 0.5))
    cases["wrong shape"] = p
    p = tmp_path / "fortran.npy"
    np.save(p, np.asfortranarray(np.full((5, 2), 0.5)))
    cases["fortran"] = p
    p = tmp_path / "object.npy"
    np.save(p, np.array([{"evil": 1}] * 10, dtype=object), allow_pickle=True)
    cases["object"] = p
    p = tmp_path / "trailing.npy"
    np.save(p, np.full((5, 2), 0.5))
    with open(p, "ab") as f:
        f.write(b"extra")
    cases["trailing bytes"] = p
    for name, path in cases.items():
        pred, why = _read_pred(path, 5, 2)
        assert pred is None and why, name


def test_docker_failures_are_told_apart_from_proposal_failures(monkeypatch):
    import harness.sandbox as sb
    monkeypatch.setattr(sb, "docker_healthy", lambda: True)
    assert _infra_failure(125, "docker: Error response from daemon")  # docker run's own failure
    assert not _infra_failure(1, "Traceback ... ValueError: bad input")  # the proposal's own crash
    assert not _infra_failure(137, "")  # killed at the memory limit: the proposal's failure
    # a proposal printing a Docker error message is still the proposal's failure while Docker is healthy
    assert not _infra_failure(1, "error during connect: is the docker daemon running?")
    monkeypatch.setattr(sb, "docker_healthy", lambda: False)
    assert _infra_failure(1, "error during connect")  # the engine really is down
    assert not _infra_failure(0, "")
