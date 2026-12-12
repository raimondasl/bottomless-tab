"""Sandbox entrypoint. Runs INSIDE the container; never imported by the scorer.

Proposal contract (disclosed to the proposer): ``train.py`` defines

    def fit(X: np.ndarray, y: np.ndarray, seed: int): -> model      # any picklable object
    def predict_proba(model, X: np.ndarray) -> np.ndarray          # shape [len(X), n_classes]

Modes:
- ``train``: reads /data/train.npz (X, y), calls fit with $SEED, pickles the model to /out/model.pkl.
- ``predict``: loads /work/train.py and /model/model.pkl, reads /data/inputs.npy (one pooled, shuffled
  matrix with no row ids), calls predict_proba on fixed-size chunks (the order and chunking are the
  harness's), and writes float64 /out/pred.npy.

The container has no network, a read-only root filesystem, no labels in predict mode, and only the
files mounted for that mode.
"""

from __future__ import annotations

import importlib.util
import os
import pickle
import sys
import time

import numpy as np

MAX_MODEL_BYTES = 256 * 1024 * 1024


def _load_proposal():
    spec = importlib.util.spec_from_file_location("proposal", "/work/train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("fit", "predict_proba"):
        if not callable(getattr(module, name, None)):
            raise SystemExit(f"train.py must define {name}()")
    return module


def train() -> None:
    proposal = _load_proposal()
    data = np.load("/data/train.npz", allow_pickle=False)
    seed = int(os.environ["SEED"])
    t0 = time.perf_counter()
    model = proposal.fit(data["X"], data["y"], seed)
    blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    if len(blob) > MAX_MODEL_BYTES:
        raise SystemExit(f"model artifact is {len(blob)} bytes, above the {MAX_MODEL_BYTES} limit")
    with open("/out/model.pkl", "wb") as f:
        f.write(blob)
    print(f"[harness] fit_seconds={time.perf_counter() - t0:.3f} model_bytes={len(blob)}", file=sys.stderr)


def predict() -> None:
    proposal = _load_proposal()
    with open("/model/model.pkl", "rb") as f:
        model = pickle.load(f)  # the artifact is unpickled only here, inside the sandbox
    X = np.load("/data/inputs.npy", allow_pickle=False)
    n_classes = int(os.environ["N_CLASSES"])
    chunk = int(os.environ.get("CHUNK_ROWS", "20000"))
    out = np.empty((X.shape[0], n_classes), dtype=np.float64)
    t0 = time.perf_counter()
    for s in range(0, X.shape[0], chunk):
        block = np.asarray(proposal.predict_proba(model, X[s : s + chunk].copy()), dtype=np.float64)
        if block.shape != (min(chunk, X.shape[0] - s), n_classes):
            raise SystemExit(f"predict_proba returned shape {block.shape}")
        out[s : s + chunk] = block
    np.save("/out/pred.npy", out, allow_pickle=False)
    print(f"[harness] predict_seconds={time.perf_counter() - t0:.3f} rows={X.shape[0]}", file=sys.stderr)


if __name__ == "__main__":
    {"train": train, "predict": predict}[sys.argv[1]]()
