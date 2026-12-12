"""The per-draw pooled prediction stream (design §5.2).

Rows before permutation are ``[V: 20,000 | V': 20,000 | TR: 3,000 | PRIV: 10^6]``. The stream holds ``X_all[π]``
(float64, C order) with ``π = draw_rng(key, ns, iid, d, "stream-perm").permutation(N)``, written once per
(namespace, instance, draw) and shared by every n, arm and proposer of the draw. π itself is never written: it is
recomputed from the key, and only its sha256 is stored.

Folder ``<root>/<id>/`` under MOUNT (``streams_root``), ``<id>`` = ``mounts.opaque_id("stream", ns, iid, d, π-hash)``
(B2: a container sees the host path of its mount source, so the name says nothing about the draw):
- ``manifest.json`` (never mounted; the readable identity: namespace, instance, draw): shapes, the sha256, size and
  mtime of each stage file, π's sha256, the sha256 of X_all in original order (the data identity: a stream built
  from other inputs, for example by changed sampling code, fails the check), card hash, key fingerprint;
- one mount folder per stage, each holding exactly ``inputs.npy``: ``full/``, and for prefix-scored arms
  ``A-m<m>/`` and ``B-m<m>/`` (stage A = stream positions whose original index is below 43,000 + m, with
  m = max(prefix_rows, shadow_R × n); stage B = the rest, both in stream order), written lazily. The folders carry
  m because one draw can need two prefix sizes (m = 200,000 at n ≤ 2,000 and 600,000 at n = 20,000);
- ``tmp/`` for atomic-write temporaries (never mounted) and ``leases/`` (one file per runner using the stream).

The per-draw lock ``<root>/<name>.lock`` (outside the folder) covers building, adding stages, taking and dropping
leases and deleting. A stream folder is deleted, or cleared for a rebuild, only when no live lease remains; a stream
that fails its check while another lease is live is refused (``StreamInvalid``: pause), never rebuilt under a runner
that may be predicting from it. A missing or changed stream is infrastructure, never charged to a proposal.

Each ``Stream`` keeps the stage entries it verified (``stages``); ``quick_check`` compares the stage file with that
snapshot, never with the manifest on disk, so a stream rebuilt or rewritten since is refused, and a manifest being
replaced by another runner cannot make it fail. Within a process, leases are counted per (stream, run id): every
``open_stream`` needs one ``release``, and the lease file goes with the last one.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from bottomless.draws import N_TRAIN, PRIVATE_ROWS, VAL_ROWS
from bottomless.seeds import fingerprint

from . import records
from .mounts import mount_root, opaque_id, streams_dir
from .seeds import draw_rng

STAGE_FILE = "inputs.npy"
MANIFEST = "manifest.json"
VERSION = 2
DELETE_BACKOFF_S = 0.25  # a failed stream delete is retried after 0.25, 0.5, 1, 2 s


class StreamInvalid(RuntimeError):
    """The stream is missing, incomplete or changed: infrastructure (rebuild or pause), never a proposal failure."""


class MountMismatch(RuntimeError):
    """A mount source does not hold exactly its expected files: ``launch_failed`` (infrastructure)."""


@dataclass(frozen=True)
class StreamLayout:
    val: int = VAL_ROWS
    val2: int = VAL_ROWS
    train: int = N_TRAIN
    priv: int = PRIVATE_ROWS

    @property
    def val2_offset(self) -> int:
        return self.val

    @property
    def train_offset(self) -> int:
        return self.val + self.val2

    @property
    def priv_offset(self) -> int:
        return self.val + self.val2 + self.train

    @property
    def n_rows(self) -> int:
        return self.priv_offset + self.priv

    def m_n(self, prefix_rows: int, shadow_R: int, n: int) -> int:
        """Private rows a prefix stage covers: enough for the prefix and for every shadow set (§5.2, §5.6)."""
        m = max(int(prefix_rows), int(shadow_R) * int(n))
        if not 0 < m <= self.priv:
            raise ValueError(f"m_n = {m} does not fit the {self.priv} private rows")
        return m

    def cut(self, m: int) -> int:
        """Original-row cut of stage A for m private rows."""
        return self.priv_offset + int(m)


FULL_LAYOUT = StreamLayout()


def assemble_inputs(val_X: np.ndarray, val2_X: np.ndarray, train_X: np.ndarray, priv_X: np.ndarray,
                    layout: StreamLayout) -> np.ndarray:
    """X_all in original order (features only)."""
    for name, X, rows in (("val", val_X, layout.val), ("val2", val2_X, layout.val2), ("train", train_X, layout.train),
                          ("priv", priv_X, layout.priv)):
        if X.shape[0] != rows:
            raise ValueError(f"{name} has {X.shape[0]} rows, the layout {rows}")
    return np.concatenate([val_X, val2_X, train_X, priv_X]).astype(np.float64, copy=False)


def inputs_hash(X_all: np.ndarray) -> str:
    """The data identity of a stream: sha256 of X_all in original order (shape, then float64 C-order bytes)."""
    X = np.ascontiguousarray(X_all, dtype=np.float64)
    h = hashlib.sha256(repr(X.shape).encode())
    h.update(X.reshape(-1).view(np.uint8))
    return h.hexdigest()


def permutation(key: bytes, namespace: str, instance_id: str, d: int, n_rows: int) -> np.ndarray:
    return draw_rng(key, namespace, instance_id, d, "stream-perm").permutation(n_rows)


def perm_hash(perm: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(perm, dtype=np.int64).tobytes()).hexdigest()


def stream_name(namespace: str, instance_id: str, d: int, perm: np.ndarray) -> str:
    """The stream folder's opaque name (B2); its manifest holds the readable identity."""
    return opaque_id("stream", namespace, instance_id, int(d), perm_hash(perm))


# permutation algebra (used by the scorer) ---------------------------------------------------------------------
def unpermute(F_stream: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Predictions in original row order from predictions in stream order: F[π] = F_stream."""
    F = np.empty_like(F_stream)
    F[perm] = F_stream
    return F


def stage_positions(perm: np.ndarray, cut: int) -> tuple[np.ndarray, np.ndarray]:
    """Stream positions of stage A (original index < cut) and stage B (the rest), each in stream order."""
    return np.flatnonzero(perm < cut), np.flatnonzero(perm >= cut)


def unpermute_stage(F_stage: np.ndarray, perm: np.ndarray, positions: np.ndarray, cut: int) -> np.ndarray:
    """Stage A predictions (rows at ``positions``) in original order; they cover original rows [0, cut)."""
    orig = perm[positions]
    if orig.size != cut or (orig.size and orig.max() >= cut):
        raise ValueError("positions do not cover original rows [0, cut) exactly")
    F = np.empty((cut,) + F_stage.shape[1:], dtype=F_stage.dtype)
    F[orig] = F_stage
    return F


def merge_stages(F_A: np.ndarray, pos_A: np.ndarray, F_B: np.ndarray, pos_B: np.ndarray) -> np.ndarray:
    """Full-stream predictions in stream order from the two stages (a prefix proposal completed to 10^6)."""
    F = np.empty((pos_A.size + pos_B.size,) + F_A.shape[1:], dtype=F_A.dtype)
    F[pos_A], F[pos_B] = F_A, F_B
    return F


# files --------------------------------------------------------------------------------------------------------
def streams_root(local: Path | None = None, mount: Path | None = None) -> Path:
    """``MOUNT/s`` (``mounts.mount_root``: with a LOCAL override, ``<LOCAL>/mnt/s``)."""
    return streams_dir(mount_root(mount, local))


def stage_dirname(stage: str, m: int | None = None) -> str:
    if stage == "full":
        return "full"
    if stage in ("A", "B") and m:
        return f"{stage}-m{int(m)}"
    raise ValueError(f"stage must be 'full', or 'A'/'B' with m, not {stage!r}")


def _retry_read(fn: Callable, tries: int = 6):
    """A read that Windows may refuse for a moment while another process replaces or scans the file."""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 * 2 ** i)


def _sha256_file(path: Path, block: int = 1 << 22) -> str:
    def run() -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(block):
                h.update(chunk)
        return h.hexdigest()
    return _retry_read(run)


def _regular(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
        return False
    return stat.S_ISREG(st.st_mode)


def check_mount(folder: Path, expected: set[str] | frozenset[str]) -> None:
    """Refuse unless ``folder`` holds exactly the regular files ``expected`` (an empty set for ``/out``)."""
    try:
        names = set(os.listdir(folder))
    except OSError as e:
        raise MountMismatch(f"{folder}: cannot list ({type(e).__name__})") from None
    if names != set(expected) or not all(_regular(Path(folder) / n) for n in names):
        raise MountMismatch(f"{folder}: expected {sorted(expected)}, found {sorted(names)}")


def _write_stage(path: Path, X: np.ndarray, tmp_dir: Path, rows: int) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    records.write_atomic(path, lambda f: np.save(f, np.ascontiguousarray(X, dtype=np.float64), allow_pickle=False),
                         tmp_dir)
    st = path.stat()
    return {"dir": path.parent.name, "rows": int(rows), "sha256": _sha256_file(path), "size": st.st_size,
            "mtime_ns": st.st_mtime_ns}


@dataclass
class Stream:
    """An open stream: its folder, π (in memory only), layout, and the stage entries this runner verified."""
    path: Path
    perm: np.ndarray
    layout: StreamLayout
    stages: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def lock_path(self) -> Path:
        return self.path.parent / f"{self.name}.lock"

    def manifest(self) -> dict:
        """The manifest on disk now (``stages`` is what this runner verified)."""
        return _retry_read(lambda: records.read_json(self.path / MANIFEST))

    def stage_dir(self, stage: str, m: int | None = None) -> Path:
        return self.path / stage_dirname(stage, m)

    def positions(self, m: int) -> tuple[np.ndarray, np.ndarray]:
        return stage_positions(self.perm, self.layout.cut(m))

    def inputs(self, stage: str = "full", m: int | None = None) -> np.ndarray:
        """Read-only memmap of a stage file (host-evaluated controls read rows by index from it)."""
        return np.load(self.stage_dir(stage, m) / STAGE_FILE, mmap_mode="r", allow_pickle=False)


def _expected(manifest: dict, stream: Stream, card_hash: str, inputs_sha256: str, key_fp: str) -> list[str]:
    bad = []
    for k, v in (("version", VERSION), ("name", stream.name), ("card_hash", card_hash),
                 ("inputs_sha256", inputs_sha256), ("key_fingerprint", key_fp),
                 ("perm_sha256", perm_hash(stream.perm)), ("layout", asdict(stream.layout)),
                 ("n_rows", stream.layout.n_rows)):
        if manifest.get(k) != v:
            bad.append(k)
    if not isinstance(manifest.get("stages"), dict) or "full" not in manifest["stages"]:
        bad.append("stages.full")
    return bad


def _check_stage(stream: Stream, stage: str, ent: dict) -> None:
    """Full check of one stage file against its manifest entry: the folder holds only it, with its size and sha256."""
    try:
        folder = stream.path / ent["dir"]
        check_mount(folder, {STAGE_FILE})
        f = folder / STAGE_FILE
        ok = f.stat().st_size == ent["size"] and _sha256_file(f) == ent["sha256"]
    except (KeyError, TypeError, OSError, MountMismatch) as e:
        raise StreamInvalid(f"{stream.name}/{stage}: {type(e).__name__}: {e}") from None
    if not ok:
        raise StreamInvalid(f"{stream.name}: {stage} does not match its manifest")


def verify(stream: Stream, card_hash: str, inputs_sha256: str, key_fp: str) -> dict:
    """Full check (at lease acquisition): the manifest matches, and every stage file it lists has its sha256."""
    try:
        manifest = stream.manifest()
    except (OSError, ValueError) as e:
        raise StreamInvalid(f"{stream.name}: manifest unreadable ({type(e).__name__})") from None
    bad = _expected(manifest, stream, card_hash, inputs_sha256, key_fp) if isinstance(manifest, dict) else ["manifest"]
    if bad:
        raise StreamInvalid(f"{stream.name}: manifest differs in {bad}")
    for stage, ent in manifest["stages"].items():
        _check_stage(stream, stage, ent)
    return manifest


def quick_check(stream: Stream, stage: str = "full", m: int | None = None) -> Path:
    """Before each container: the stage folder holds only its file, with the size and mtime this runner verified.
    Returns the folder to mount read-only at /data."""
    name = stage_dirname(stage, m)
    ent = stream.stages.get(name)
    if ent is None:
        raise StreamInvalid(f"{stream.name}/{name}: not verified by this runner (open_stream, ensure_stage)")
    folder = stream.path / name
    try:
        check_mount(folder, {STAGE_FILE})
        st = (folder / STAGE_FILE).stat()
    except (OSError, MountMismatch) as e:
        raise StreamInvalid(f"{stream.name}/{name}: {type(e).__name__}: {e}") from None
    if st.st_size != ent["size"] or st.st_mtime_ns != ent["mtime_ns"]:
        raise StreamInvalid(f"{stream.name}/{name}: size or mtime differs from what this runner verified")
    return folder


def _clear(stream: Stream) -> None:
    """Remove everything except the leases (called only when no live lease remains)."""
    for child in stream.path.iterdir() if stream.path.exists() else []:
        if child.name == "leases":
            continue
        shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()


def _build(stream: Stream, X_all: np.ndarray, card_hash: str, inputs_sha256: str, key_fp: str, ns: str, iid: str,
           d: int) -> dict:
    if X_all.ndim != 2 or X_all.shape[0] != stream.layout.n_rows:
        raise ValueError(f"X_all has shape {X_all.shape}; the layout needs {stream.layout.n_rows} rows")
    if inputs_hash(X_all) != inputs_sha256:
        raise ValueError("inputs() does not return the data that inputs_sha256 names")
    _clear(stream)
    tmp = stream.path / "tmp"
    for sub in ("tmp", "leases"):
        (stream.path / sub).mkdir(parents=True, exist_ok=True)
    full = _write_stage(stream.stage_dir("full") / STAGE_FILE, X_all[stream.perm], tmp, stream.layout.n_rows)
    manifest = {"version": VERSION, "name": stream.name, "namespace": ns, "instance_id": iid, "draw": int(d),
                "card_hash": card_hash, "inputs_sha256": inputs_sha256, "key_fingerprint": key_fp,
                "layout": asdict(stream.layout), "n_rows": stream.layout.n_rows, "n_features": int(X_all.shape[1]),
                "dtype": "float64", "perm_sha256": perm_hash(stream.perm), "stages": {"full": full},
                "created_utc": records.utc_now()}
    records.write_json(stream.path / MANIFEST, manifest, tmp)
    return manifest


# leases -------------------------------------------------------------------------------------------------------
_USERS: dict[tuple[str, str], int] = {}  # (stream folder, run id) -> open_stream calls not yet released here
_USERS_LOCK = threading.Lock()


def _lease_path(stream: Stream, run_id: str) -> Path:
    if not run_id or any(c in run_id for c in '/\\:'):
        raise ValueError(f"bad run id {run_id!r}")
    return stream.path / "leases" / f"{run_id}-{os.getpid()}.json"


def _user_key(stream: Stream, run_id: str) -> tuple[str, str]:
    return os.path.normcase(os.path.abspath(stream.path)), run_id


def leases(stream_dir: Path) -> list[tuple[Path, dict | None, bool]]:
    """Every lease file: (path, record or None if unreadable, live). Unreadable leases count as live."""
    out = []
    for f in sorted((Path(stream_dir) / "leases").glob("*.json")):
        try:
            rec = records.read_json(f)
        except (OSError, ValueError):
            rec = None
        if not isinstance(rec, dict):
            rec, live = None, True
        else:
            pid = rec.get("pid")
            live = records.holder_alive(rec) if isinstance(pid, int) and not isinstance(pid, bool) else True
        out.append((f, rec, live))
    return out


def open_stream(key: bytes, namespace: str, instance_id: str, d: int, card_hash: str, inputs_sha256: str,
                inputs: Callable[[], np.ndarray], run_id: str, layout: StreamLayout = FULL_LAYOUT,
                root: Path | None = None, lock_timeout_s: float = 1800.0) -> tuple[Stream, bool]:
    """Take a lease on the draw's stream, building it first if it is missing or fails its full check.

    ``inputs_sha256`` is ``inputs_hash(X_all)`` for the data the stream must hold; ``inputs()`` returns X_all in
    original order and is called only for a build. A stream that fails its check is cleared and rebuilt only when no
    live lease remains; otherwise this raises StreamInvalid (pause: another runner, or another loop of this process,
    may be predicting from it). Returns (stream, rebuilt)."""
    root = Path(root) if root is not None else streams_root()
    perm = permutation(key, namespace, instance_id, d, layout.n_rows)
    stream = Stream(root / stream_name(namespace, instance_id, d, perm), perm, layout)
    key_fp = fingerprint(key)
    records.wait_lock(stream.lock_path, lock_timeout_s, purpose="stream", stream=stream.name)
    try:
        try:
            manifest, rebuilt = verify(stream, card_hash, inputs_sha256, key_fp), False
        except StreamInvalid as e:
            live = [p.name for p, _, ok in leases(stream.path) if ok]
            if live:
                raise StreamInvalid(f"{e}; not rebuilt while leases are live: {live}") from None
            try:
                _build(stream, inputs(), card_hash, inputs_sha256, key_fp, namespace, instance_id, d)
            except OSError as e2:  # e.g. a file still open somewhere: pause, never a crash or a proposal failure
                raise StreamInvalid(f"{stream.name}: rebuild failed ({type(e2).__name__}: {e2})") from None
            manifest, rebuilt = verify(stream, card_hash, inputs_sha256, key_fp), True
        stream.stages = dict(manifest["stages"])
        lease, ukey = _lease_path(stream, run_id), _user_key(stream, run_id)
        with _USERS_LOCK:
            users = _USERS.get(ukey, 0)
        if users == 0 or not lease.exists():
            records.write_json(lease, {"run_id": run_id, **records.self_identity(), "acquired_utc": records.utc_now()},
                               stream.path / "tmp")
        with _USERS_LOCK:
            _USERS[ukey] = users + 1
        return stream, rebuilt
    finally:
        records.release_lock(stream.lock_path)


def ensure_stage(stream: Stream, m: int, lock_timeout_s: float = 1800.0) -> tuple[Path, Path]:
    """Write stages A and B for m private rows if they are missing, and add them to this runner's verified stages
    (stages another runner wrote are checked by sha256 first). Returns their mount folders."""
    a_dir, b_dir = stream.stage_dir("A", m), stream.stage_dir("B", m)
    records.wait_lock(stream.lock_path, lock_timeout_s, purpose="stream-stage", stream=stream.name)
    try:
        try:
            manifest = stream.manifest()
        except (OSError, ValueError) as e:
            raise StreamInvalid(f"{stream.name}: manifest unreadable ({type(e).__name__})") from None
        stages = manifest.get("stages") if isinstance(manifest, dict) else None
        if not isinstance(stages, dict) or stages.get("full") != stream.stages.get("full"):
            raise StreamInvalid(f"{stream.name}: the stream changed since this runner verified it")
        if a_dir.name not in stages or b_dir.name not in stages:
            X = stream.inputs("full")
            pos_a, pos_b = stream.positions(m)
            tmp = stream.path / "tmp"
            for folder, pos in ((a_dir, pos_a), (b_dir, pos_b)):
                stages[folder.name] = _write_stage(folder / STAGE_FILE, X[pos], tmp, pos.size)
            del X
            records.write_json(stream.path / MANIFEST, manifest, tmp)
        else:
            for folder in (a_dir, b_dir):
                if stream.stages.get(folder.name) != stages[folder.name]:
                    _check_stage(stream, folder.name, stages[folder.name])
        stream.stages.update({a_dir.name: stages[a_dir.name], b_dir.name: stages[b_dir.name]})
        return a_dir, b_dir
    finally:
        records.release_lock(stream.lock_path)


def _delete(stream_dir: Path, tries: int = 5) -> str | None:
    """Delete a stream folder, stage files first; returns None or the last error (the caller logs it)."""
    err = None
    for i in range(tries):
        try:
            stage_first = lambda p: not (p.name == "full" or p.name.startswith(("A-", "B-")))  # noqa: E731
            for child in sorted(Path(stream_dir).iterdir(), key=stage_first):
                shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
            Path(stream_dir).rmdir()
            return None
        except FileNotFoundError:
            if not Path(stream_dir).exists():
                return None
        except OSError as e:
            err = f"{type(e).__name__}: {e}"
        if i < tries - 1:
            time.sleep(DELETE_BACKOFF_S * 2 ** i)
    return err


def _delete_if_unleased(stream_dir: Path) -> dict:
    live = [str(p.name) for p, _, ok in leases(stream_dir) if ok]
    if live:
        return {"stream": Path(stream_dir).name, "deleted": False, "live_leases": live, "error": None}
    err = _delete(stream_dir)
    return {"stream": Path(stream_dir).name, "deleted": err is None, "live_leases": [], "error": err}


def release(stream: Stream, run_id: str, delete: bool = True, lock_timeout_s: float = 1800.0) -> dict:
    """Drop one use of this runner's lease. The lease file goes with this process's last use under ``run_id``;
    then, with ``delete`` (no ``--keep-streams``), the stream is deleted if no live lease remains. The result says
    what happened, including a failed delete, so it can be logged."""
    records.wait_lock(stream.lock_path, lock_timeout_s, purpose="stream-release", stream=stream.name)
    try:
        lease, ukey = _lease_path(stream, run_id), _user_key(stream, run_id)
        with _USERS_LOCK:
            left = max(_USERS.get(ukey, 0) - 1, 0)
            if left:
                _USERS[ukey] = left
            else:
                _USERS.pop(ukey, None)
        if left:  # other loops of this process still use the stream under this run id
            return {"stream": stream.name, "deleted": False, "live_leases": [lease.name], "error": None}
        if os.path.lexists(lease) and not records.unlink_retry(lease) and os.path.lexists(lease):
            return {"stream": stream.name, "deleted": False, "live_leases": [lease.name],
                    "error": "the lease file could not be removed"}
        if not delete:
            return {"stream": stream.name, "deleted": False, "live_leases": None, "error": None}
        return _delete_if_unleased(stream.path)
    finally:
        records.release_lock(stream.lock_path)


def clean_streams(root: Path | None = None, lock_timeout_s: float = 60.0) -> list[dict]:
    """``runner clean-streams``: delete every stream folder that has no live lease; report each one."""
    root = Path(root) if root is not None else streams_root()
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        lock = root / f"{d.name}.lock"
        try:
            records.wait_lock(lock, lock_timeout_s, purpose="clean-streams", stream=d.name)
        except TimeoutError as e:
            out.append({"stream": d.name, "deleted": False, "live_leases": None, "error": str(e)})
            continue
        try:
            out.append(_delete_if_unleased(d))
        finally:
            records.release_lock(lock)
    return out
