"""Cache of the oracle's P(y|x) on each instance's fixed private and spot-check sets (PLAN §5.1; definition 10).

The checked oracle (``checked_class_probs``) runs once per instance and set, single-threaded, in resumable chunks of
CHUNK rows; no runner recomputes P per session. The cache lives in private/cache/pcache/ (gitignored) and is never
mounted into a container. Each chunk is written atomically and flushed to disk: P to ``chunk_NNNNN.npy``, then a
JSON record holding the row range, the SHA-256 of the input rows it was computed on and of P itself, the largest
oracle error estimate and the commit. The JSON marks the chunk as done. ``load`` regenerates the inputs from the
key, checks both hashes and that every row of P is finite and sums to 1, and returns (X, P, err_max).
- A missing or unfinished cache raises ``CacheMissing``.
- A changed card, key, sampler or a damaged chunk raises ``CacheMismatch``.
Chunks written before P hashes existed are checked for finite rows that sum to 1, then sealed with ``seal``.

    uv run python -m bottomless.pcache build --instances pool-000,pool-002 [--set private|spotcheck] [--max-minutes 20]
    uv run python -m bottomless.pcache status [--set private|spotcheck]
    uv run python -m bottomless.pcache seal [--set private|spotcheck]   # add P hashes to older chunks

Build uses the master key (``load_master_key``); the key is never printed or written.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .draws import PRIVATE_ROWS, private_inputs
from .oracle import checked_class_probs
from .scm import Instance
from .seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT, fingerprint, load_master_key

CHUNK = 50_000
ROOT = REPO_ROOT / "private" / "cache" / "pcache"


class CacheError(RuntimeError):
    pass


class CacheMissing(CacheError):
    """No cache yet, or not finished: wait for the build."""


class CacheMismatch(CacheError):
    """The cache does not match this card, key or row count, or a chunk is damaged: stop and investigate."""


ROW_SUM_TOL = 1e-9


def _p_hash(P: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(P, dtype=np.float64).tobytes()).hexdigest()


def _p_sane(P: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(P)) and np.all(P >= 0) and np.all(np.abs(P.sum(axis=1) - 1.0) <= ROW_SUM_TOL))


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def set_dir(inst: Instance, which: str, root: Path = ROOT) -> Path:
    return root / f"{inst.instance_id}-{which}-{inst.card_hash()[:16]}"


def _x_hash(X: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float64).tobytes()).hexdigest()


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def _chunks(rows: int, chunk: int) -> list[tuple[int, int]]:
    return [(s, min(s + chunk, rows)) for s in range(0, rows, chunk)]


def done_chunks(d: Path) -> dict[int, dict]:
    out = {}
    for p in sorted(d.glob("chunk_*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        if (d / f"chunk_{rec['index']:05d}.npy").exists():
            out[rec["index"]] = rec
    return out


def build(inst: Instance, key: bytes, which: str = "private", max_seconds: float = float("inf"),
          rows: int = PRIVATE_ROWS, chunk: int = CHUNK, root: Path = ROOT) -> dict:
    """Compute missing chunks until done or until max_seconds have passed; return a progress record."""
    d = set_dir(inst, which, root)
    d.mkdir(parents=True, exist_ok=True)
    manifest = d / "manifest.json"
    spec = {"instance_id": inst.instance_id, "which": which, "card_hash": inst.card_hash(), "rows": rows,
            "chunk": chunk, "key_fingerprint": fingerprint(key)}
    if manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if {k: old.get(k) for k in spec} != spec:
            raise CacheMismatch(f"{d} was built with a different spec: {old} vs {spec}")
    else:
        manifest.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    done = done_chunks(d)
    todo = [(i, s, e) for i, (s, e) in enumerate(_chunks(rows, chunk)) if i not in done]
    if not todo:
        return {"instance_id": inst.instance_id, "which": which, "chunks_done": len(done), "chunks_total": len(done)}
    X = private_inputs(inst, key, which, rows)
    t_start = time.perf_counter()
    with threadpool_limits(limits=1):
        for i, s, e in todo:
            if time.perf_counter() - t_start > max_seconds:
                break
            t0 = time.perf_counter()
            P, err = checked_class_probs(inst, X[s:e])  # raises OracleError above the error budget
            if not _p_sane(P):
                raise CacheMismatch(f"oracle rows {s}-{e} of {inst.instance_id} are not probabilities")
            buf = io.BytesIO()
            np.save(buf, P, allow_pickle=False)
            _write_atomic(d / f"chunk_{i:05d}.npy", buf.getvalue())
            rec = {"index": i, "start": s, "end": e, "x_sha256": _x_hash(X[s:e]), "p_sha256": _p_hash(P),
                   "err_max": float(err), "seconds": round(time.perf_counter() - t0, 3), "git_commit": _git_commit(),
                   "finished_utc": datetime.now(timezone.utc).isoformat()}
            _write_atomic(d / f"chunk_{i:05d}.json", json.dumps(rec).encode())
            done[i] = rec
    total = len(_chunks(rows, chunk))
    return {"instance_id": inst.instance_id, "which": which, "chunks_done": len(done), "chunks_total": total}


def load(inst: Instance, key: bytes, which: str = "private", rows: int = PRIVATE_ROWS, root: Path = ROOT,
         verify: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """(X, P, err_max) for the whole set; raises CacheError if the cache is incomplete or does not match."""
    d = set_dir(inst, which, root)
    if not (d / "manifest.json").exists():
        raise CacheMissing(f"no P cache for {inst.instance_id}/{which}; run: uv run python -m bottomless.pcache build")
    spec = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    if spec["rows"] != rows or spec["card_hash"] != inst.card_hash() or spec["key_fingerprint"] != fingerprint(key):
        raise CacheMismatch(f"P cache {d} does not match this card, key or row count")
    done = done_chunks(d)
    chunks = _chunks(rows, spec["chunk"])
    missing = [i for i in range(len(chunks)) if i not in done]
    if missing:
        raise CacheMissing(f"P cache {d} is incomplete: {len(missing)} of {len(chunks)} chunks missing")
    X = private_inputs(inst, key, which, rows)
    P = np.empty((rows, inst.n_classes))
    for i, (s, e) in enumerate(chunks):
        rec = done[i]
        if (rec["start"], rec["end"]) != (s, e) or (verify and rec["x_sha256"] != _x_hash(X[s:e])):
            raise CacheMismatch(f"P cache chunk {i} of {d} does not match the regenerated inputs")
        try:
            Pi = np.load(d / f"chunk_{i:05d}.npy", allow_pickle=False)
        except Exception as e:
            raise CacheMismatch(f"P cache chunk {i} of {d} cannot be read: {type(e).__name__}") from None
        if Pi.shape != (e - s, inst.n_classes) or not _p_sane(Pi) or (
                "p_sha256" in rec and rec["p_sha256"] != _p_hash(Pi)):
            raise CacheMismatch(f"P cache chunk {i} of {d} is damaged")
        P[s:e] = Pi
    return X, P, max(rec["err_max"] for rec in done.values())


def seal(which: str = "private", root: Path = ROOT) -> list[dict]:
    """Add the P hash to finished chunks written before P hashes existed, after checking each chunk's rows."""
    out = []
    for d in sorted(root.glob(f"*-{which}-*")) if root.exists() else []:
        sealed = 0
        for i, rec in done_chunks(d).items():
            if "p_sha256" in rec:
                continue
            Pi = np.load(d / f"chunk_{i:05d}.npy", allow_pickle=False)
            if Pi.shape[0] != rec["end"] - rec["start"] or not _p_sane(Pi):
                raise CacheMismatch(f"chunk {i} of {d} is damaged; delete chunk_{i:05d}.json and rebuild it")
            rec["p_sha256"] = _p_hash(Pi)
            _write_atomic(d / f"chunk_{i:05d}.json", json.dumps(rec).encode())
            sealed += 1
        out.append({"set": d.name, "sealed_now": sealed})
    return out


def status(which: str = "private", root: Path = ROOT) -> list[dict]:
    out = []
    for d in sorted(root.glob(f"*-{which}-*")) if root.exists() else []:
        spec = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        done = done_chunks(d)
        out.append({"set": d.name, "chunks_done": len(done), "chunks_total": len(_chunks(spec["rows"], spec["chunk"])),
                    "oracle_seconds": round(sum(r["seconds"] for r in done.values()), 1),
                    "err_max": max((r["err_max"] for r in done.values()), default=None),
                    "unsealed": sum("p_sha256" not in r for r in done.values())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "status", "seal"])
    ap.add_argument("--instances", default="", help="comma-separated ids (default: every card in instances/)")
    ap.add_argument("--set", dest="which", choices=["private", "spotcheck"], default="private")
    ap.add_argument("--max-minutes", type=float, default=20.0, help="stop starting new chunks after this long")
    a = ap.parse_args()
    if a.command == "status":
        for rec in status(a.which):
            print(json.dumps(rec))
        return
    if a.command == "seal":
        for rec in seal(a.which):
            print(json.dumps(rec))
        return
    key = load_master_key()
    if fingerprint(key) != MASTER_KEY_FINGERPRINT:
        raise SystemExit("the master key does not match the recorded fingerprint; stop and ask the researcher")
    ids = a.instances.split(",") if a.instances else sorted(p.stem for p in (REPO_ROOT / "instances").glob("*.json"))
    deadline = time.perf_counter() + 60 * a.max_minutes
    for iid in ids:
        left = deadline - time.perf_counter()
        if left <= 0:
            break
        inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))
        print(json.dumps(build(inst, key, a.which, max_seconds=left)), flush=True)


if __name__ == "__main__":
    main()
