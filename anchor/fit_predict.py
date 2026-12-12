"""The TabICL family-fit anchor, its model side (PREREG section 5.1, "The anchor is TabICL", approved 2026-10-15).

It runs in the anchor's own environment (``anchor/pyproject.toml``: ``tabicl==2.2.0``, ``torch==2.14.1`` CPU and
``huggingface-hub==1.33.0`` from PyPI), separate from the main project's ``uv.lock``, on the host only and never in
the sandbox, so the sandbox image, ``HOST_PACKAGES`` and every hash stay unchanged (PREREG section 5.1). It sees no
seed, no oracle and no label of a private row: ``anchor/run_anchor.py``, in the main environment, writes a work
folder's inputs (draw 0's 3,000 training rows with their labels, and the private inputs without labels) and scores
what this writes. Nothing here downloads anything: the checkpoint is a local file whose sha256 must be PREREG's
(``CHECKPOINT_SHA256``), and the hub is switched off (``HF_HUB_OFFLINE``) before tabicl is imported.

    uv run --project anchor --no-sync python anchor/fit_predict.py probe --checkpoint <the .ckpt file>
    uv run --project anchor --no-sync python anchor/fit_predict.py predict --work <folder> --checkpoint <the .ckpt> \
        [--max-minutes 20]

``predict`` is resumable: the private rows are predicted in chunks of the work folder's ``chunk_rows``, each written
atomically as ``proba_NNNNN.npy`` (float64, one column per class 0 .. k − 1) and skipped on a restart; it stops
starting new chunks after ``--max-minutes``. Each session refits the model (same rows, same seed) and writes
``session_NNN.json`` with its versions, settings, timings and the probabilities of the first ``PROBE_ROWS`` private
rows, which the driver compares with chunk 0's, so a fit that differs between sessions, or a prediction that depends
on the chunk it is made in, is caught before anything is scored.

numpy is the only import at the top: tabicl and torch are imported inside ``tabicl_factory`` and ``probe``, so the
main project's tests import this file (with a stub model) without them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# PREREG section 5.1 ("The anchor is TabICL"), pinned
TABICL_VERSION = "2.2.0"
TORCH_VERSION = "2.14.1"
HF_HUB_VERSION = "1.33.0"
CHECKPOINT_NAME = "tabicl-classifier-v2-20260212.ckpt"
CHECKPOINT_REPO = "jingang/TabICL"
CHECKPOINT_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
CHECKPOINT_SHA256 = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
PINS = {"tabicl": TABICL_VERSION, "torch": TORCH_VERSION, "huggingface-hub": HF_HUB_VERSION}
# Claude's choices where PREREG pins nothing (flagged in the PR for the researcher):
TORCH_THREADS = 1  # CLAUDE.md: single-threaded workers on the N100
DEVICE = "cpu"  # PREREG: torch CPU
# TabICLClassifier's settings beyond these are the package's defaults (recorded per session with get_params()); these
# are the keyword arguments passed, and the probe refuses a tabicl whose constructor lacks any of them
TABICL_KWARGS = ("model_path", "checkpoint_version", "allow_auto_download", "device", "random_state")
PROBE_ROWS = 64  # the first private rows, predicted in every session and compared with chunk 0's
ROW_SUM_TOL = 1e-6
LF = "\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_npy(path: Path, a: np.ndarray) -> None:
    import io

    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    _write_atomic(path, buf.getvalue())


def chunk_path(work: Path, i: int) -> Path:
    return Path(work) / f"proba_{i:05d}.npy"


def chunks(rows: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size, rows)) for s in range(0, rows, size)]


def load_inputs(work: Path) -> dict:
    """The work folder's inputs (``inputs.npz``, written by the driver; no pickles)."""
    with np.load(Path(work) / "inputs.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in ("X_train", "y_train", "X_private", "n_classes", "seed", "chunk_rows")}
    out["n_classes"], out["seed"], out["chunk_rows"] = (int(out[k]) for k in ("n_classes", "seed", "chunk_rows"))
    X, y, Xp, k = out["X_train"], out["y_train"], out["X_private"], out["n_classes"]
    if X.ndim != 2 or Xp.ndim != 2 or X.shape[1] != Xp.shape[1] or y.shape != (X.shape[0],):
        raise ValueError("inputs.npz: X_train, y_train and X_private do not fit together")
    if k < 2 or y.min() < 0 or y.max() >= k or out["chunk_rows"] < 1:
        raise ValueError("inputs.npz: labels must be classes 0 .. n_classes - 1, and chunk_rows at least 1")
    return out


def full_proba(model, X: np.ndarray, k: int) -> np.ndarray:
    """The model's probabilities with one column per class 0 .. k − 1 (a class absent from the training rows gets 0),
    checked: finite, non-negative, each row summing to 1."""
    classes = [int(c) for c in model.classes_]
    if len(set(classes)) != len(classes) or any(c < 0 or c >= k for c in classes):
        raise ValueError(f"the model's classes {classes} are not classes 0 .. {k - 1}")
    F = np.asarray(model.predict_proba(X), np.float64)
    if F.shape != (X.shape[0], len(classes)):
        raise ValueError(f"predict_proba returned shape {F.shape}, expected {(X.shape[0], len(classes))}")
    out = np.zeros((X.shape[0], k))
    out[:, classes] = F
    if not (np.all(np.isfinite(out)) and np.all(out >= 0) and np.all(np.abs(out.sum(1) - 1.0) <= ROW_SUM_TOL)):
        raise ValueError("predict_proba returned rows that are not probabilities")
    return out


def predict_session(work: Path, factory: Callable[[int], object], *, max_seconds: float, info: dict | None = None,
                    max_chunks: int | None = None) -> dict:
    """One session: fit ``factory(seed)`` on the training rows, predict the probe rows, then every missing chunk of
    the private rows until done or ``max_seconds`` have passed (no new chunk is started after that; ``max_chunks``
    caps the chunks written, for tests). Writes ``session_NNN.json`` and returns it."""
    work = Path(work)
    t_start, cpu_start = time.perf_counter(), time.process_time()
    started = datetime.now(timezone.utc).isoformat()
    inp = load_inputs(work)
    X, y, Xp, k = inp["X_train"], inp["y_train"], inp["X_private"], inp["n_classes"]
    model = factory(inp["seed"])
    t0 = time.perf_counter()
    model.fit(X, y)
    fit_s = time.perf_counter() - t0
    probe = full_proba(model, Xp[:PROBE_ROWS], k)
    written = []
    for i, (s, e) in enumerate(chunks(Xp.shape[0], inp["chunk_rows"])):
        if chunk_path(work, i).exists():
            continue
        if time.perf_counter() - t_start > max_seconds or (max_chunks is not None and len(written) >= max_chunks):
            break
        t0 = time.perf_counter()
        save_npy(chunk_path(work, i), full_proba(model, Xp[s:e], k))
        written.append({"chunk": i, "rows": e - s, "seconds": round(time.perf_counter() - t0, 3)})
    n_done = sum(chunk_path(work, i).exists() for i in range(len(chunks(Xp.shape[0], inp["chunk_rows"]))))
    params = model.get_params() if hasattr(model, "get_params") else {}
    sessions = sorted(work.glob("session_*.json"))
    rec = {"session": len(sessions), "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
           "seed": inp["seed"], "fit_seconds": round(fit_s, 3), "chunks_written": written, "chunks_done": n_done,
           "chunks_total": len(chunks(Xp.shape[0], inp["chunk_rows"])), "probe_rows": int(probe.shape[0]),
           "probe": probe.tolist(), "params": {key: repr(v) for key, v in params.items()},
           "wall_seconds": round(time.perf_counter() - t_start, 3),
           "cpu_seconds": round(time.process_time() - cpu_start, 3), "info": info or {}}
    _write_atomic(work / f"session_{rec['session']:03d}.json", (json.dumps(rec) + LF).encode())
    return rec


def _versions() -> dict:
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for name in PINS:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def pins_ok(versions: dict) -> list[str]:
    """Why the anchor environment's versions are not PREREG's (empty: they are). torch's CPU build may carry a local
    tag (2.14.1+cpu)."""
    why = []
    for name, want in PINS.items():
        got = versions.get(name)
        ok = got == want or (name == "torch" and got == f"{want}+cpu")
        if not ok:
            why.append(f"{name} is {got}, PREREG pins {want}")
    return why


def check_checkpoint(path: Path) -> str:
    """The checkpoint's sha256, refused unless it is PREREG's."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"no checkpoint at {path}: it is downloaded once, with the researcher's approval")
    got = sha256_file(path)
    if got != CHECKPOINT_SHA256:
        raise SystemExit(f"the checkpoint's sha256 is {got}, not PREREG's {CHECKPOINT_SHA256}")
    return got


def _offline() -> None:
    """No hub access from this process: set before tabicl or huggingface_hub is imported."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def tabicl_factory(checkpoint: Path) -> Callable[[int], object]:
    """``seed -> TabICLClassifier`` on the pinned local checkpoint, CPU, ``TORCH_THREADS`` threads, no download."""
    check_checkpoint(checkpoint)
    _offline()
    import torch
    from tabicl import TabICLClassifier

    torch.set_num_threads(TORCH_THREADS)
    missing = [p for p in TABICL_KWARGS if p not in inspect.signature(TabICLClassifier).parameters]
    if missing:
        raise SystemExit(f"this tabicl's TabICLClassifier has no {missing}: the anchor's call needs review")

    def make(seed: int):
        return TabICLClassifier(model_path=str(checkpoint), checkpoint_version=CHECKPOINT_NAME,
                                allow_auto_download=False, device=DEVICE, random_state=int(seed))

    return make


def probe(checkpoint: Path | None) -> dict:
    """The environment's versions, the pins' check, the checkpoint's sha256 and TabICLClassifier's parameters."""
    _offline()
    v = _versions()
    out = {"versions": v, "pin_problems": pins_ok(v), "platform": platform.platform(),
           "checkpoint": None, "checkpoint_ok": False, "tabicl_kwargs_missing": None, "torch_threads": None}
    if checkpoint is not None and Path(checkpoint).is_file():
        out["checkpoint"] = sha256_file(Path(checkpoint))
        out["checkpoint_ok"] = out["checkpoint"] == CHECKPOINT_SHA256
    try:
        import torch
        from tabicl import TabICLClassifier

        torch.set_num_threads(TORCH_THREADS)
        out["torch_threads"] = torch.get_num_threads()
        out["torch_cuda_build"] = torch.version.cuda
        out["tabicl_kwargs_missing"] = [p for p in TABICL_KWARGS
                                        if p not in inspect.signature(TabICLClassifier).parameters]
    except Exception as e:  # reported, never hidden: the driver refuses to run on a failed probe
        out["import_error"] = f"{type(e).__name__}: {e}"
    out["ok"] = (not out["pin_problems"] and out["checkpoint_ok"] and out["tabicl_kwargs_missing"] == []
                 and "import_error" not in out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--checkpoint", type=Path, required=True)
    q = sub.add_parser("predict")
    q.add_argument("--work", type=Path, required=True)
    q.add_argument("--checkpoint", type=Path, required=True)
    q.add_argument("--max-minutes", type=float, default=20.0)
    a = ap.parse_args(argv)
    if a.cmd == "probe":
        print(json.dumps(probe(a.checkpoint)))
        return 0
    pr = probe(a.checkpoint)
    if not pr["ok"]:
        print(json.dumps(pr), file=sys.stderr)
        raise SystemExit("the anchor environment is not PREREG's (see the probe above)")
    rec = predict_session(a.work, tabicl_factory(a.checkpoint), max_seconds=60.0 * a.max_minutes,
                          info={"environment": pr})
    print(json.dumps({k: rec[k] for k in ("session", "chunks_done", "chunks_total", "wall_seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
