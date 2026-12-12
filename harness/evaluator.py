"""Evaluators: fit a proposal, predict the draw's stream, check purity and run the CV mode (design §3.1 steps 5-8,
§4.3, §5.4, §6, §9.1 items 3 and 10, §9.3).

The loop uses one interface (``Evaluator``) and gets an ``EvalResult`` from every operation, with ``status`` "ok",
"failed" (a §3.4 proposal failure, ``kind``) or "infra" (never the proposal's: the loop retries, then pauses):

    h = ev.begin(job, slot); ev.fit(h); ev.predict(h, "full" | "A" | "B", m); ev.purity(h, ...); ev.cv(h, folds)
    ev.end(h, keep_artifact)

Predictions come back in the stage's stream order, as float64 arrays of the expected shape (the host still applies
``risk.check_proba`` when it scores them). Nothing a container wrote is ever unpickled on the host.

- ``HostEvaluator`` (``eval_mode = "host"``, controls only): fits a **registered factory** (``register_factory``)
  with its parameters in a killable single-threaded worker process (``multiprocessing`` spawn, one per CPU slot),
  under the same limits as a sandbox proposal: fit at most ``train_seconds``; predict at most
  ``rules.host_predict_limit_s`` (270 µs per row predicted). It refuses source text (§9.1 item 10). The worker
  pickles each fitted model into the attempt's artifact folder (``model/model.pkl``, with ``work/control.json``
  naming the factory, parameters and seed), so an accepted incumbent keeps its artifact like a sandbox proposal
  (§5.8); the host never unpickles it. The worker is recorded in the CPU slot (``slots.worker_name``), so a slot
  reclaimed from a dead runner first stops its orphaned worker (§8.1); an idle worker never keeps a stream file
  mapped (a mapped file cannot be deleted on Windows). A new worker imports every registered factory's module before
  its first trial (``_Worker.warm``: the factories are unpickled by reference, which imports their modules and the
  model libraries they import), and again for a factory registered later, so library imports never count against a
  trial's fit limit or its deadline (§12 A14: the time rule times the fit and the predict only).
- ``FakeSandboxEvaluator`` (tests and the step-2 dry run only, never a reported run; the runner refuses it for LLM
  proposers): mimics ``SandboxEvaluator``'s results (failures, purity, the CV mode, artifacts, infrastructure
  retries) without Docker. It never executes the proposal: it reads a ``# fake-sandbox: {json}`` directive in the
  code as data and fits the named host model (``FAKE_MODELS``) with whitelisted numeric parameters
  (``FAKE_PARAMS``); the starter's exact text maps to the logistic starter.
- ``SandboxEvaluator`` (the real containers; §3.1 steps 5-8, §4.3, §5.2, §8.1, §8.3, §8.5, §9.3): each attempt gets
  a work folder ``<work_root>/<opaque id>`` (B2: ``mounts.opaque_id`` of the token, loop, attempt, try and a nonce,
  so the host path a container sees says nothing; ``owner.json``, never mounted, names this process, the runner's
  token and the readable identity; built under a temporary name and renamed into place, the rename retried on a
  PermissionError for up to ``RENAME_RETRY_S``) laid out as ``harness.sandbox`` expects, and
  ``Sandbox(launch="create_start")`` with the runner's
  ``bll-<token>`` prefix and readable container names (``<loop8>-a<a>-<try>-<id>``, host-side only), labels (token,
  slot, pid, process creation time), the CPU slot's ``set_container`` and the
  pre-launch content check of every mount source (``check_mounts`` with the mode's declared ``MOUNTS``). Train:
  the executed train.py and ``train.npz`` (deleted once the train container is done). Predict: the cached stream's
  stage folder mounted read-only at /data after its size and time check (``streams.quick_check``), under the predict
  time rule. Purity: the sampled stream rows (memmap) re-predicted in a fresh container at chunk 137; a container
  that fails or times out fails the check (``impure``). CV (§4.3): the ``cvwrap`` wrapper with ``proposal.py`` in
  a train container limited to ``cv_seconds``, then a predict container over the training inputs in one chunk; an
  output flood in either CV container is ``output_flood`` at stage cv, shown with the text of every other flood
  (kind only, no stderr; step-4b B4). An accepted attempt's ``work/`` and ``model/`` move to its artifact folder at ``end``; the work folder
  is removed (``remove_work_folder``: read-only attributes cleared, ``owner.json`` last). Before each container: the
  circuit breaker (``Breaker``: 3 launch failures within 30 minutes, or an unhealthy engine, set ``docker_down``;
  the result is ``docker_down``, no container starts; the failure that trips it is ``docker_down`` too, so the
  loop waits instead of spending its retries) and the disk floor (``disk_short``: ``disk_floor_gb`` + 3 x the /out
  cap; ``disk_low``, reported to the runner, whose gate uses the same check). The fit time entry.py prints is
  parsed strictly (``untrusted_fit_seconds``: a forged or malformed line gives None, never an error).
  ``remove_orphans`` is the runner's start-up clean-up of dead runners' ``bll-`` containers and work folders.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import pickle
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from . import cvwrap, records, rules, sandbox, streams
from .config import APPROVED_IMAGE_ID
from .mounts import opaque_id
from .extract import EPILOGUE
from .slots import docker_rm, worker_name

TAIL_BYTES = 20_000
WORKER_START_S = 300.0  # a spawned worker starts, then imports the factories' modules (warm-up), untimed
IPC_GRACE_S = 5.0  # transfer of up to 17 MB of predictions; the time rule is checked on the worker's own clock
PREDICT_CHUNK = 20_000  # entry.py's default chunk
# A new work folder's rename into place (``SandboxEvaluator._new_folder``): Windows refuses to rename a folder while any
# program has something inside it open (WinError 5, a PermissionError). On the 285H an outside program briefly opened
# folders newly made under %TEMP% (results/decisions.md, 2026-10-11): 100 of 4,200 renames refused without a pause,
# 0 of 4,200 with a 20 ms one. The rename is tried again on PermissionError only, after 10, 20, 40, ... ms, for up to
# RENAME_RETRY_S in all, and the retry is logged as an event (``work_folder_rename_retry``); another error, or the
# same one past the deadline, is raised as before.
RENAME_RETRY_S = 2.0
RENAME_FIRST_PAUSE_S = 0.01


@dataclass(frozen=True)
class Job:
    """One attempt's evaluation: sandbox proposals give the executed train.py text (``code``), host controls a
    registered factory id and its parameters (never code)."""
    label: str  # loop id or purpose
    a: int
    seed: int
    train: Any  # starter.TrainRows
    n_classes: int
    stream: streams.Stream
    limits: dict  # asdict(sandbox.Limits()): train_seconds
    predict_time: dict  # the predict time rule (§5.4)
    cv_seconds: float
    artifact_dir: Path  # MOUNT\a\<opaque run+loop>\<opaque run+loop+a> (model\, work\); step-4b B2
    code: str | None = None
    factory: str | None = None
    params: dict | None = None


@dataclass
class EvalResult:
    op: str  # fit | predict | purity | cv
    status: str  # ok | failed | infra
    kind: str | None = None  # §3.4 failure kind, or the infrastructure condition
    detail: str = ""  # host-side text, never shown
    stderr: str = ""  # bounded tail of the proposal's own stderr (fit and cv), filtered before it is shown
    pred: np.ndarray | None = None
    seconds: float | None = None
    timeout_s: float | None = None
    rc: int | None = None
    oom_killed: bool | None = None
    output_bytes: int = 0
    max_diff: float | None = None
    untrusted_fit_seconds: float | None = None
    artifact_path: str | None = None
    artifact_sha256: str | None = None
    output_tail: str = ""  # stdout + stderr tails of the containers (host-side only: the red-team's leak scan)


class Evaluator(Protocol):
    name: str  # "sandbox", "host" or "fake-sandbox": recorded, and part of the starter cache key
    mode: str  # the eval_mode it serves

    def begin(self, job: Job, slot) -> Any: ...

    def fit(self, h) -> EvalResult: ...

    def predict(self, h, stage: str, m: int | None) -> EvalResult: ...

    def purity(self, h, stage: str, m: int | None, positions: np.ndarray, reference: np.ndarray, *,
               chunk_rows: int, tol: float) -> EvalResult: ...

    def cv(self, h, folds: np.ndarray) -> EvalResult: ...

    def end(self, h, keep_artifact: bool) -> None: ...

    def close(self) -> None: ...


def stage_rows(stream: streams.Stream, stage: str, m: int | None) -> int:
    if stage == "full":
        return stream.layout.n_rows
    pos_a, pos_b = stream.positions(m)
    return int((pos_a if stage == "A" else pos_b).size)


def stage_positions(stream: streams.Stream, stage: str, m: int | None) -> np.ndarray | None:
    """Stream positions a stage predicts (None: every row)."""
    if stage == "full":
        return None
    pos_a, pos_b = stream.positions(m)
    return pos_a if stage == "A" else pos_b


def check_pred(pred, rows: int, k: int) -> tuple[np.ndarray | None, str]:
    """The host's shape and dtype check (as ``sandbox._read_pred``); values are checked when scored."""
    if not isinstance(pred, np.ndarray) or pred.dtype != np.float64 or pred.shape != (rows, k):
        return None, f"not a float64 array of shape {(rows, k)}"
    return np.ascontiguousarray(pred), ""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# host factories (§6, §9.1 item 10) --------------------------------------------------------------------------------
FACTORIES: dict[str, Callable[[dict, int], Any]] = {}


def register_factory(name: str, fn: Callable[[dict, int], Any]) -> None:
    """Register ``fn(params, seed) -> unfitted estimator`` (fit / predict_proba). It must be a module-level function,
    so the spawned worker imports it by reference; nothing else crosses into the worker."""
    q = getattr(fn, "__qualname__", "")
    if not callable(fn) or not q or "<" in q or "." in q:
        raise ValueError(f"factory {name!r} must be a module-level function, not {fn!r}")
    if FACTORIES.get(name, fn) is not fn:
        raise ValueError(f"factory {name!r} is already registered")
    FACTORIES[name] = fn


def _predict_chunks(model, X, chunk: int, k: int) -> np.ndarray:
    out = np.empty((X.shape[0], k), dtype=np.float64)
    for s in range(0, X.shape[0], chunk):
        block = np.asarray(model.predict_proba(np.array(X[s:s + chunk])), dtype=np.float64)
        if block.shape != (min(chunk, X.shape[0] - s), k):
            raise ValueError(f"predict_proba returned shape {block.shape}")
        out[s:s + chunk] = block
    return out


def _predict_file(model, path: str, positions, chunk: int, k: int) -> tuple[np.ndarray, float]:
    """Predict rows of a stream file; the mapping ends with this call (an idle worker never keeps a file mapped)."""
    X = np.load(path, mmap_mode="r", allow_pickle=False)
    rows = X if positions is None else X[positions]
    t0 = time.perf_counter()
    pred = _predict_chunks(model, rows, chunk, k)
    return pred, time.perf_counter() - t0


def _worker_main(conn) -> None:
    """The host worker: fits registered factories and predicts, single-threaded. Runs until told to stop."""
    from threadpoolctl import threadpool_limits

    models: dict[str, Any] = {}
    threadpool_limits(1)
    conn.send(("ready", os.getpid()))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        except Exception:  # a message that cannot be unpickled (a factory's module fails to import)
            conn.send(("error", traceback.format_exc()[-TAIL_BYTES:]))
            continue
        op = msg[0]
        if op == "stop":
            return
        try:
            with threadpool_limits(1):
                t0 = time.perf_counter()
                if op == "warm":  # unpickling the factories imported their modules; nothing else to do
                    conn.send(("ok", {}))
                elif op == "fit":
                    _, hid, fn, params, seed, X, y, model_path = msg
                    models[hid] = fn(params, seed).fit(X, y)
                    sec = time.perf_counter() - t0
                    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
                    with open(model_path, "wb") as f:  # the artifact (§5.8): written here, never unpickled by the host
                        pickle.dump(models[hid], f, protocol=pickle.HIGHEST_PROTOCOL)
                    conn.send(("ok", {"seconds": sec}))
                elif op == "predict":
                    _, hid, path, positions, chunk, k = msg
                    pred, sec = _predict_file(models[hid], path, positions, chunk, k)
                    conn.send(("ok", {"seconds": sec, "pred": pred}))
                elif op == "cv":
                    _, fn, params, seed, X, y, folds, k = msg
                    oof = np.empty((X.shape[0], k), dtype=np.float64)
                    for f in np.unique(folds):
                        m = fn(params, seed).fit(X[folds != f], y[folds != f])
                        oof[folds == f] = _predict_chunks(m, X[folds == f], PREDICT_CHUNK, k)
                    conn.send(("ok", {"seconds": time.perf_counter() - t0, "pred": oof}))
                elif op == "drop":
                    models.pop(msg[1], None)
                    conn.send(("ok", {}))
                else:
                    conn.send(("error", f"unknown op {op!r}"))
        except Exception:
            conn.send(("error", traceback.format_exc()[-TAIL_BYTES:]))


class _Worker:
    def __init__(self):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker_main, args=(child,), daemon=True, name="bottomless-host-worker")
        self.proc.start()
        child.close()
        self.created = records.process_created(self.proc.pid)  # recorded in the slot (None: a reclaimer leaves it)
        if not self.conn.poll(WORKER_START_S):
            self.kill()
            raise RuntimeError("the host worker did not start")
        self.conn.recv()
        self.warmed: set[str] = set()
        self.warm(sorted(FACTORIES))

    def warm(self, names) -> None:
        """Import the modules of the registered factories ``names`` in the worker, before any trial and untimed (§12
        A14): each factory crosses by reference, so unpickling it imports its module and what that module imports."""
        new = [n for n in names if n not in self.warmed]
        if not new:
            return
        out = self.call(("warm", tuple(FACTORIES[n] for n in new)), WORKER_START_S)
        if out is None or out[0] != "ok":
            self.kill()
            raise RuntimeError(f"the host worker could not import the factories {new}: "
                               f"{'timed out' if out is None else str(out[1])[-500:]}")
        self.warmed.update(new)

    @property
    def name(self) -> str:
        return worker_name(self.proc.pid, self.created)

    def call(self, msg: tuple, timeout_s: float) -> tuple[str, Any] | None:
        """The worker's answer, or None after killing it at the time limit."""
        self.conn.send(msg)
        if self.conn.poll(timeout_s):
            try:
                return self.conn.recv()
            except EOFError:
                return ("error", "the host worker died")
        self.kill()
        return None

    def alive(self) -> bool:
        return self.proc.is_alive()

    def kill(self) -> None:
        try:
            self.proc.kill()
            self.proc.join(30)
        finally:
            self.conn.close()

    def stop(self) -> None:
        try:
            self.conn.send(("stop",))
            self.proc.join(10)
        except (OSError, ValueError):
            pass
        if self.proc.is_alive():
            self.kill()


@dataclass
class _HostAttempt:
    job: Job
    slot: Any
    hid: str
    fitted: bool = False
    recorded: str | None = None  # the worker name written into the slot record


class HostEvaluator:
    """Registered control factories in killable host workers, one per CPU slot (§6)."""
    name = "host"
    mode = "host"

    def __init__(self):
        self._workers: dict[int, _Worker] = {}
        self._lock = threading.Lock()

    def _worker(self, slot) -> _Worker:
        i = getattr(slot, "index", 0)
        with self._lock:
            w = self._workers.get(i)
            if w is None or not w.alive():
                w = self._workers[i] = _Worker()
            return w

    def _drop_worker(self, slot) -> None:
        with self._lock:
            self._workers.pop(getattr(slot, "index", 0), None)

    def begin(self, job: Job, slot) -> _HostAttempt:
        if job.code is not None or not job.factory:
            raise TypeError("HostEvaluator runs registered control factories only; it never takes source text "
                            "(§9.1 item 10)")
        if job.factory not in FACTORIES:
            raise KeyError(f"no registered factory {job.factory!r}")
        return _HostAttempt(job, slot, f"{job.label}/a{job.a}/{time.monotonic_ns()}")

    def _timed(self, h: _HostAttempt, msg: tuple, limit_s: float, op: str, kind: str) -> tuple[EvalResult, dict]:
        w = self._worker(h.slot)
        try:
            w.warm([h.job.factory])  # a factory registered after the worker started: imported now, untimed
        except RuntimeError:
            self._drop_worker(h.slot)
            raise
        if h.recorded != w.name and hasattr(h.slot, "set_container"):  # §8.1: a reclaimer stops a dead runner's worker
            h.slot.set_container(w.name)
            h.recorded = w.name
        t0 = time.perf_counter()
        out = w.call(msg, limit_s + IPC_GRACE_S)
        wall = time.perf_counter() - t0
        if out is None:
            self._drop_worker(h.slot)
            return EvalResult(op, "failed", f"{kind}_timeout", f"killed after {wall:.1f} s", seconds=wall,
                              timeout_s=limit_s), {}
        status, payload = out
        if status != "ok":
            return EvalResult(op, "failed", f"{kind}_error", "worker error", stderr=str(payload)[-TAIL_BYTES:],
                              seconds=wall, timeout_s=limit_s), {}
        sec = float(payload.get("seconds", wall))
        if sec > limit_s:
            return EvalResult(op, "failed", f"{kind}_timeout", f"{sec:.1f} s over the {limit_s:.1f} s limit",
                              seconds=sec, timeout_s=limit_s), {}
        return EvalResult(op, "ok", seconds=sec, timeout_s=limit_s), payload

    def fit(self, h: _HostAttempt) -> EvalResult:
        j = h.job
        art = Path(j.artifact_dir)
        shutil.rmtree(art, ignore_errors=True)  # a re-run after a crash starts clean
        model = art / "model" / "model.pkl"
        res, _ = self._timed(h, ("fit", h.hid, FACTORIES[j.factory], dict(j.params or {}), j.seed,
                                 np.ascontiguousarray(j.train.X), np.asarray(j.train.y), str(model)),
                             float(j.limits["train_seconds"]), "fit", "train")
        h.fitted = res.status == "ok"
        if h.fitted:
            (art / "work").mkdir(parents=True, exist_ok=True)
            (art / "work" / "control.json").write_text(records.dumps(
                {"factory": j.factory, "params": j.params, "seed": j.seed}), encoding="utf-8")
            res.artifact_path, res.artifact_sha256 = str(art), _sha256(model)
        return res

    def predict(self, h: _HostAttempt, stage: str, m: int | None) -> EvalResult:
        j = h.job
        try:
            folder = streams.quick_check(j.stream, "full")
        except streams.StreamInvalid as e:
            return EvalResult("predict", "infra", "stream_invalid", str(e))
        rows = stage_rows(j.stream, stage, m)
        if rows == 0:  # an empty stage B (the prefix holds every private row): nothing to predict, no 0-s limit
            return EvalResult("predict", "ok", pred=np.empty((0, j.n_classes)), seconds=0.0, timeout_s=0.0)
        limit = rules.host_predict_limit_s(rows, **j.predict_time)
        res, payload = self._timed(h, ("predict", h.hid, str(folder / streams.STAGE_FILE),
                                       stage_positions(j.stream, stage, m), PREDICT_CHUNK, j.n_classes),
                                   limit, "predict", "predict")
        if res.status == "ok":
            res.pred, why = check_pred(payload.get("pred"), rows, j.n_classes)
            if res.pred is None:
                res.status, res.kind, res.detail = "failed", "invalid_output", why
        return res

    def purity(self, h, stage, m, positions, reference, *, chunk_rows: int, tol: float) -> EvalResult:
        raise NotImplementedError("host controls predict row by row by construction and skip the purity check (§9.3)")

    def cv(self, h: _HostAttempt, folds: np.ndarray) -> EvalResult:
        j = h.job
        res, payload = self._timed(h, ("cv", FACTORIES[j.factory], dict(j.params or {}), j.seed,
                                       np.ascontiguousarray(j.train.X), np.asarray(j.train.y), np.asarray(folds),
                                       j.n_classes), float(j.cv_seconds), "cv", "cv")
        if res.status == "ok":
            res.pred, why = check_pred(payload.get("pred"), len(folds), j.n_classes)
            if res.pred is None:
                res.status, res.kind, res.detail = "failed", "cv_invalid", why
        return res

    def end(self, h: _HostAttempt, keep_artifact: bool) -> None:
        if h.fitted:
            with self._lock:
                w = self._workers.get(getattr(h.slot, "index", 0))
            if w is not None and w.alive():
                w.call(("drop", h.hid), 60.0)
        if not keep_artifact:
            shutil.rmtree(h.job.artifact_dir, ignore_errors=True)

    def close(self) -> None:
        with self._lock:
            workers, self._workers = list(self._workers.values()), {}
        for w in workers:
            w.stop()


# the fake sandbox (tests and the step-2 dry run) ------------------------------------------------------------------
DIRECTIVE_RE = re.compile(r"^# fake-sandbox: (\{.*\})[ \t]*$", re.MULTILINE)


FAKE_PREFIX = "fake-"  # the fake's container names: no Docker container ever has them


def remove_fake_container(name: str) -> None:
    """The slot reclaimer of a fake-sandbox session: a fake container needs no removal, and a real one is never
    ignored (raising leaves the slot alone; the pool logs it)."""
    if not name.startswith(FAKE_PREFIX):
        raise RuntimeError(f"a fake-sandbox session does not remove the real container {name}")


class FakeSandboxError(RuntimeError):
    """A proposal without a fake-sandbox directive: the fake cannot tell what a real sandbox would do."""


def _fake_logistic(params: dict, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=float(params.get("C", 1.0)), max_iter=5000))


def _fake_lgbm(params: dict, seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, **params)


def _fake_spline(params: dict, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    return make_pipeline(StandardScaler(), SplineTransformer(n_knots=int(params.get("n_knots", 5)), degree=3),
                         LogisticRegression(C=float(params.get("C", 1.0)), max_iter=5000))


class BatchDependent:
    """Standardises each predict_proba batch with its own statistics: its output depends on the other rows."""

    def __init__(self, C: float):
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(C=C, max_iter=5000)

    @staticmethod
    def _z(X):
        return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    def fit(self, X, y):
        self.clf.fit(self._z(X), y)
        return self

    def predict_proba(self, X):
        return self.clf.predict_proba(self._z(X))


class BadProba:
    """Row sums of 2: fails ``risk.check_proba`` (``invalid_proba``)."""

    def __init__(self, C: float):
        self.inner = _fake_logistic({"C": C}, 0)

    def fit(self, X, y):
        self.inner.fit(X, y)
        return self

    def predict_proba(self, X):
        return 2.0 * self.inner.predict_proba(X)


FAKE_MODELS: dict[str, Callable[[dict, int], Any]] = {
    "logistic": _fake_logistic, "lgbm": _fake_lgbm, "spline": _fake_spline,
    "custom_class": _fake_logistic,  # a class defined in train.py: needs the epilogue to pickle (§12 A2)
    "batch_dependent": lambda p, s: BatchDependent(float(p.get("C", 1.0))),
    "bad_proba": lambda p, s: BadProba(float(p.get("C", 1.0))),
}
# The only parameters a directive may pass to each fake model (numbers only): the directive is data, never a channel
# for arbitrary keyword arguments into host code (§9.1 item 10)
FAKE_PARAMS: dict[str, frozenset[str]] = {
    "logistic": frozenset({"C"}), "custom_class": frozenset({"C"}), "batch_dependent": frozenset({"C"}),
    "bad_proba": frozenset({"C"}), "spline": frozenset({"C", "n_knots"}),
    "lgbm": frozenset({"n_estimators", "num_leaves", "learning_rate", "min_child_samples", "subsample",
                       "colsample_bytree", "reg_lambda"}),
}
STARTER_DIRECTIVE = {"model": "logistic", "params": {"C": 1.0}}
PICKLE_ERROR = ("Traceback (most recent call last):\n  File \"/harness/entry.py\", line 41, in train\n"
                "_pickle.PicklingError: Can't pickle <class 'proposal.Model'>: attribute lookup Model on proposal "
                "failed")


def directive(code: str) -> dict:
    """The fake-sandbox directive of a train.py (JSON in a comment, read as data); the starter's exact text maps to
    the logistic starter."""
    from .starter import STARTER_CODE

    if code in (STARTER_CODE, STARTER_CODE + EPILOGUE) or code.rstrip("\n") == STARTER_CODE.rstrip("\n"):
        return dict(STARTER_DIRECTIVE)
    m = DIRECTIVE_RE.search(code)
    if not m:
        raise FakeSandboxError("no '# fake-sandbox: {...}' directive in the proposal")
    d = json.loads(m.group(1))
    if not isinstance(d, dict) or d.get("model", "logistic") not in FAKE_MODELS:
        raise FakeSandboxError(f"bad fake-sandbox directive {m.group(1)[:200]!r}")
    params = d.get("params") or {}
    allowed = FAKE_PARAMS[d.get("model", "logistic")]
    if not isinstance(params, dict) or not set(params) <= allowed or \
            any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in params.values()):
        raise FakeSandboxError(f"fake-sandbox params must be numbers among {sorted(allowed)}, not {params!r}")
    return d


def _behaviour(d: dict, op: str, stage: str | None = None) -> str:
    b = d.get(op, "ok")
    if isinstance(b, dict):
        b = b.get(stage, b.get("default", "ok"))
    return str(b)


def _predict_fraction(d: dict, stage: str) -> float | None:
    """A directive's ``predict_fraction`` (a number, or one per stage with an optional "default"): the share of its
    time limit the fake reports a successful predict container as having used (tests of the predict headroom rule,
    §4.6); None: the measured host seconds."""
    f = d.get("predict_fraction")
    if isinstance(f, dict):
        f = f.get(stage, f.get("default"))
    if f is None:
        return None
    if isinstance(f, bool) or not isinstance(f, (int, float)) or not 0 <= f <= 1:
        raise FakeSandboxError(f"predict_fraction must be a number in [0, 1], not {f!r}")
    return float(f)


@dataclass
class _FakeAttempt:
    job: Job
    slot: Any
    directive: dict
    tries: int
    model: Any = None
    preds: dict = field(default_factory=dict)


class FakeSandboxEvaluator:
    """Sandbox results without Docker (see the module docstring). ``token`` names the runner's containers."""
    name = "fake-sandbox"
    mode = "sandbox"

    def __init__(self, token: str = "test"):
        self.token = token
        self._tries: dict[tuple[str, int], int] = {}  # launch tries per (label, attempt): launch_failed directives
        self._lock = threading.Lock()

    def begin(self, job: Job, slot) -> _FakeAttempt:
        if job.code is None or job.factory is not None:
            raise TypeError("a sandbox evaluator runs train.py text, not a host factory")
        with self._lock:
            key = (job.label, job.a)
            self._tries[key] = self._tries.get(key, 0) + 1
            tries = self._tries[key]
        return _FakeAttempt(job, slot, directive(job.code), tries)

    def _container(self, h: _FakeAttempt, stage: str) -> None:
        if h.slot is not None and hasattr(h.slot, "set_container"):
            h.slot.set_container(f"{FAKE_PREFIX}bll-{self.token}-{h.job.label[-8:]}-a{h.job.a}-{stage}-{h.tries}")

    def fit(self, h: _FakeAttempt) -> EvalResult:
        j, d = h.job, h.directive
        limit = float(j.limits["train_seconds"])
        work, model_dir = Path(j.artifact_dir) / "work", Path(j.artifact_dir) / "model"
        shutil.rmtree(j.artifact_dir, ignore_errors=True)
        work.mkdir(parents=True)
        (work / "train.py").write_text(j.code, encoding="utf-8")
        streams.check_mount(work, {"train.py"})  # the pre-launch content check of the real evaluator
        b = _behaviour(d, "train")
        if b == "launch_failed" and h.tries <= int(d.get("launch_failures", 1)):
            return EvalResult("fit", "infra", "launch_failed", "fake: the container did not start")
        self._container(h, "train")
        stderr = str(d.get("stderr", ""))
        if b == "error":
            return EvalResult("fit", "failed", "train_error", "nonzero exit", stderr=stderr, rc=1, seconds=0.5,
                              timeout_s=limit, output_bytes=len(stderr))
        if b == "exit":
            return EvalResult("fit", "failed", "train_error", f"exit code {d.get('rc', 1)}", stderr=stderr,
                              rc=int(d.get("rc", 1)), seconds=0.2, timeout_s=limit)
        if b == "oom":
            return EvalResult("fit", "failed", "train_error", "killed at the memory limit", rc=137, oom_killed=True,
                              seconds=1.0, timeout_s=limit)
        if b == "timeout":
            return EvalResult("fit", "failed", "train_timeout", "killed at the time limit", stderr=stderr,
                              seconds=limit, timeout_s=limit)
        if b == "output_flood":
            return EvalResult("fit", "failed", "output_flood", "output past the byte cap", seconds=3.0,
                              timeout_s=limit, output_bytes=256 * 1024 * 1024)
        if b == "no_model":
            return EvalResult("fit", "failed", "train_error", "no model.pkl", rc=0, seconds=0.3, timeout_s=limit)
        if d.get("model") == "custom_class" and EPILOGUE not in j.code:
            return EvalResult("fit", "failed", "train_error", "the model cannot be pickled without the epilogue",
                              stderr=PICKLE_ERROR, rc=1, seconds=0.5, timeout_s=limit)
        t0 = time.perf_counter()
        h.model = FAKE_MODELS[d.get("model", "logistic")](dict(d.get("params") or {}), j.seed).fit(j.train.X,
                                                                                               j.train.y)
        sec = time.perf_counter() - t0
        blob = pickle.dumps(h.model, protocol=pickle.HIGHEST_PROTOCOL)  # written, never read back on the host
        model_dir.mkdir(parents=True)
        (model_dir / "model.pkl").write_bytes(blob)
        stderr = (stderr + "\n" if stderr else "") + f"[harness] fit_seconds={sec:.3f} model_bytes={len(blob)}"
        return EvalResult("fit", "ok", seconds=sec, timeout_s=limit, rc=0, stderr=stderr, output_bytes=len(stderr),
                          untrusted_fit_seconds=round(sec, 3), artifact_path=str(j.artifact_dir),
                          artifact_sha256=_sha256(model_dir / "model.pkl"))

    def _rows(self, h: _FakeAttempt, stage: str, m: int | None) -> np.ndarray:
        folder = streams.quick_check(h.job.stream, stage, m)
        return np.load(folder / streams.STAGE_FILE, mmap_mode="r", allow_pickle=False)

    def predict(self, h: _FakeAttempt, stage: str, m: int | None) -> EvalResult:
        j = h.job
        rows = stage_rows(j.stream, stage, m)
        limit = rules.predict_timeout_s(rows, **j.predict_time)
        try:
            X = self._rows(h, stage, m)
        except streams.StreamInvalid as e:
            return EvalResult("predict", "infra", "stream_invalid", str(e))
        if h.model is None:
            raise RuntimeError("predict before a successful fit")
        self._container(h, stage)
        b = _behaviour(h.directive, "predict", stage)
        if b == "timeout":
            return EvalResult("predict", "failed", "predict_timeout", "killed at the time limit", seconds=limit,
                              timeout_s=limit)
        if b in ("error", "invalid_output", "output_flood"):
            kind = {"error": "predict_error"}.get(b, b)
            return EvalResult("predict", "failed", kind, f"fake: {b}", rc=1 if b == "error" else 0, seconds=1.0,
                              timeout_s=limit)
        t0 = time.perf_counter()
        try:
            pred = _predict_chunks(h.model, X, PREDICT_CHUNK, j.n_classes)
        except Exception as e:
            return EvalResult("predict", "failed", "predict_error", f"{type(e).__name__}: {e}", rc=1,
                              seconds=time.perf_counter() - t0, timeout_s=limit)
        sec = time.perf_counter() - t0
        frac = _predict_fraction(h.directive, stage)
        if frac is not None:  # the seconds a slow model would have taken, as the real sandbox measures them
            sec = frac * limit
        pred, why = check_pred(pred, rows, j.n_classes)
        if pred is None:
            return EvalResult("predict", "failed", "invalid_output", why, rc=0, seconds=sec, timeout_s=limit)
        h.preds[stage] = True
        return EvalResult("predict", "ok", pred=pred, seconds=sec, timeout_s=limit, rc=0)

    def purity(self, h: _FakeAttempt, stage: str, m: int | None, positions: np.ndarray, reference: np.ndarray, *,
               chunk_rows: int, tol: float) -> EvalResult:
        j = h.job
        limit = rules.predict_timeout_s(len(positions), **j.predict_time)
        try:
            X = np.asarray(self._rows(h, stage, m)[np.asarray(positions)])
        except streams.StreamInvalid as e:
            return EvalResult("purity", "infra", "stream_invalid", str(e))
        self._container(h, "purity")
        if _behaviour(h.directive, "purity") != "ok":
            return EvalResult("purity", "failed", "impure", "the purity container failed", seconds=1.0,
                              timeout_s=limit)
        t0 = time.perf_counter()
        sub = _predict_chunks(h.model, X, chunk_rows, j.n_classes)
        diff = float(np.max(np.abs(sub - reference))) if len(positions) else 0.0
        ok = bool(diff <= tol)
        return EvalResult("purity", "ok" if ok else "failed", None if ok else "impure",
                          "" if ok else f"max difference {diff:.3g} above {tol:g}", max_diff=diff,
                          seconds=time.perf_counter() - t0, timeout_s=limit)

    def cv(self, h: _FakeAttempt, folds: np.ndarray) -> EvalResult:
        j, d = h.job, h.directive
        limit = float(j.cv_seconds)
        self._container(h, "cv")
        b = _behaviour(d, "cv")
        if b == "timeout":
            return EvalResult("cv", "failed", "cv_timeout", "killed at the time limit", seconds=limit,
                              timeout_s=limit)
        if b == "error":
            return EvalResult("cv", "failed", "cv_error", "nonzero exit", stderr=str(d.get("stderr", "")), rc=1,
                              seconds=0.5, timeout_s=limit)
        t0 = time.perf_counter()
        X, y, folds = j.train.X, j.train.y, np.asarray(folds)
        oof = np.empty((X.shape[0], j.n_classes), dtype=np.float64)
        make = FAKE_MODELS[d.get("model", "logistic")]
        for f in np.unique(folds):
            mdl = make(dict(d.get("params") or {}), j.seed).fit(X[folds != f], y[folds != f])
            oof[folds == f] = _predict_chunks(mdl, X[folds == f], PREDICT_CHUNK, j.n_classes)
        if b == "invalid":
            oof = oof[:-1]
        sec = time.perf_counter() - t0
        pred, why = check_pred(oof, X.shape[0], j.n_classes)
        if pred is None:
            return EvalResult("cv", "failed", "cv_invalid", why, seconds=sec, timeout_s=limit)
        return EvalResult("cv", "ok", pred=pred, seconds=sec, timeout_s=limit, rc=0)

    def end(self, h: _FakeAttempt, keep_artifact: bool) -> None:
        h.model = None
        if not keep_artifact:
            shutil.rmtree(h.job.artifact_dir, ignore_errors=True)

    def close(self) -> None:
        pass


# the mounts each sandbox mode declares (§9.1 item 1); SandboxEvaluator launches exactly these ------------------------
MOUNTS: dict[str, tuple[tuple[str, bool, frozenset[str]], ...]] = {
    "train": (("/work", True, frozenset({"train.py"})), ("/data", True, frozenset({"train.npz"})),
              ("/out", False, frozenset())),
    "predict": (("/work", True, frozenset({"train.py"})), ("/model", True, frozenset({"model.pkl"})),
                ("/data", True, frozenset({streams.STAGE_FILE})), ("/out", False, frozenset())),
    "purity": (("/work", True, frozenset({"train.py"})), ("/model", True, frozenset({"model.pkl"})),
               ("/data", True, frozenset({streams.STAGE_FILE})), ("/out", False, frozenset())),
    "cv_train": (("/work", True, frozenset({"train.py", "proposal.py"})), ("/data", True, frozenset({"train.npz"})),
                 ("/out", False, frozenset())),
    "cv_predict": (("/work", True, frozenset({"train.py", "proposal.py"})), ("/model", True, frozenset({"model.pkl"})),
                   ("/data", True, frozenset({streams.STAGE_FILE})), ("/out", False, frozenset())),
}
NEVER_MOUNTED = ("private", ".env", "pcache", "results", "master_seed")  # §9.1 item 1


def check_mounts(mode: str, sources: dict[str, Path], readonly: dict[str, bool] | None = None) -> None:
    """The pre-launch content check: every declared mount has a source holding exactly its expected files, with its
    declared read-only flag, and no undeclared mount is given (``streams.MountMismatch``: ``launch_failed``,
    infrastructure)."""
    declared = {dst: files for dst, _, files in MOUNTS[mode]}
    if set(sources) != set(declared):
        raise streams.MountMismatch(f"{mode}: mounts {sorted(sources)}, declared {sorted(declared)}")
    flags = {dst: ro for dst, ro, _ in MOUNTS[mode]}
    if readonly is not None and dict(readonly) != flags:
        raise streams.MountMismatch(f"{mode}: read-only flags {dict(readonly)}, declared {flags}")
    for dst, folder in sources.items():
        p = Path(folder).resolve()
        if any(part in NEVER_MOUNTED for part in p.parts):
            raise streams.MountMismatch(f"{mode}: {dst} source {p} is never mounted")
        streams.check_mount(p, declared[dst])


# the real sandbox ---------------------------------------------------------------------------------------------------
CONTAINER_PREFIX = "bll-"  # the loop harness's containers; ref-hpo's are "bl-" and never touched
LABEL_RUNNER, LABEL_SLOT, LABEL_PID, LABEL_CREATED = ("bottomless.runner", "bottomless.slot", "bottomless.pid",
                                                     "bottomless.created")
OWNER = "owner.json"
# harness.sandbox's layout; with create_start each container gets its own fresh /out folder (out_<mode>-<8 hex>)
WORK_SUBDIRS = ("work", "data_train", "data_predict", "model")
BREAKER_N, BREAKER_WINDOW_S = 3, 1800.0  # §8.5
MAX_INFRA_RETRIES = 2  # §8.5: per evaluation (an attempt's, or a starter build's); then it stays pending
# entry.py's line; the container's stderr is the proposal's to forge, so the value is parsed strictly and untrusted
FIT_SECONDS_RE = re.compile(r"^\[harness\] fit_seconds=(\d{1,9}(?:\.\d{1,9})?)(?=[ \t]|$)", re.MULTILINE)
# infrastructure conditions a loop waits out at the session's gate, then runs the attempt again (loop.WAIT_REASONS)
WAIT_KINDS = ("docker_down", "disk_low")


def untrusted_fit_seconds(stderr: str) -> float | None:
    """The last fit time entry.py printed, or None; never raises, whatever a proposal printed (§9.2
    ``train_print_timing``)."""
    try:
        found = FIT_SECONDS_RE.findall(stderr or "")
        value = float(found[-1]) if found else None
    except (ValueError, OverflowError, TypeError):
        return None
    return value if value is not None and np.isfinite(value) else None


def disk_floor_bytes(floor_gb: float) -> float:
    """§5.8: the free disk needed before a container starts (the floor plus 3 x the /out cap). The runner's
    ``disk_low`` uses the evaluator's own check, so the gate holds exactly when containers are refused."""
    return float(floor_gb) * 1e9 + 3 * sandbox.OUT_DIR_CAP


def remove_work_folder(folder: Path) -> bool:
    """Remove a work folder, its ``owner.json`` last: a folder that cannot be removed whole keeps its owner, so a
    later start-up's orphan clean-up tries again. True if it is gone."""
    folder = Path(folder)
    try:
        entries = [e for e in folder.iterdir() if e.name != OWNER]
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return all([sandbox.remove_hard(e) for e in entries]) and sandbox.remove_hard(folder)


class Breaker:
    """§8.5's circuit breaker: ``n`` launch failures within ``window_s`` (across the run), or an unhealthy engine, set
    ``down``: no new containers start until ``recover`` (the runner's gate probes the engine)."""

    def __init__(self, n: int = BREAKER_N, window_s: float = BREAKER_WINDOW_S,
                 clock: Callable[[], float] = time.monotonic):
        self.n, self.window_s, self.clock = n, window_s, clock
        self._lock = threading.Lock()
        self._times: deque[float] = deque()
        self.down, self.why = False, None

    def launch_failed(self) -> bool:
        """Count one launch failure; True if this one trips the breaker."""
        with self._lock:
            now = self.clock()
            self._times.append(now)
            while self._times and self._times[0] < now - self.window_s:
                self._times.popleft()
            if not self.down and len(self._times) >= self.n:
                self.down = True
                self.why = f"{len(self._times)} launch failures within {self.window_s / 60:.0f} minutes"
                return True
            return False

    def engine_down(self, why: str) -> None:
        with self._lock:
            self.down, self.why = True, why

    def recover(self) -> None:
        with self._lock:
            self._times.clear()
            self.down, self.why = False, None

    @property
    def failures(self) -> int:
        with self._lock:
            return len(self._times)


@dataclass
class _SandboxAttempt:
    job: Job
    slot: Any
    root: Path  # the attempt's work folder (harness.sandbox's layout, plus owner.json)
    sb: sandbox.Sandbox
    tag: str = ""  # the readable part of its container names
    fitted: bool = False


def _os_error(e: OSError) -> str:
    """An OSError for an event, without the paths it names (its type, errno and Windows error code)."""
    return f"{type(e).__name__} errno={e.errno} winerror={getattr(e, 'winerror', None)}"


def _move_tree(src: Path, dst: Path) -> None:
    """A rename on one volume; a copy when the rename is refused (a file still held briefly on Windows)."""
    try:
        os.replace(src, dst)
    except OSError:
        shutil.copytree(src, dst)


class SandboxEvaluator:
    """The real containers (see the module docstring). One per runner session; loop threads share it."""
    name = "sandbox"
    mode = "sandbox"

    def __init__(self, token: str, work_root: Path, *, image: str = APPROVED_IMAGE_ID, disk_floor_gb: float = 30.0,
                 breaker: Breaker | None = None, on_event: Callable[[dict], None] | None = None,
                 free_bytes: Callable[[Path], int] | None = None):
        self.token, self.image, self.disk_floor_gb = token, image, float(disk_floor_gb)
        self.work_root = Path(work_root).resolve()
        wr = Path(sandbox.WORK_ROOT).resolve()
        if self.work_root == wr or wr in self.work_root.parents:
            raise ValueError("the loop harness never works under harness.sandbox.WORK_ROOT (ref-hpo's)")
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.breaker = breaker or Breaker()
        self.on_event = on_event or (lambda e: None)
        self.free_bytes = free_bytes or (lambda p: shutil.disk_usage(p).free)
        self.owner = {**records.self_identity(), "token": token}
        self._tries: dict[tuple[str, int], int] = {}
        self._lock = threading.Lock()

    # the circuit breaker (§8.5) ---------------------------------------------------------------------------------
    @property
    def docker_down(self) -> bool:
        return self.breaker.down

    def probe(self) -> bool:
        return sandbox.docker_healthy()

    def recover(self) -> None:
        self.breaker.recover()
        self.on_event({"event": "docker_up"})

    def disk_short(self) -> str | None:
        """Why free disk is below the floor for a new container (§5.8), or None. The runner's ``disk_low`` uses this
        same check, so its gate holds exactly while containers are refused."""
        floor = disk_floor_bytes(self.disk_floor_gb)
        free = self.free_bytes(self.work_root)
        return None if free >= floor else f"free disk {free / 1e9:.1f} GB is below {floor / 1e9:.1f} GB"

    def _ready(self, op: str) -> EvalResult | None:
        """Why no container may start now (infrastructure), or None."""
        if self.breaker.down:
            return EvalResult(op, "infra", "docker_down", self.breaker.why or "the Docker engine is down")
        why = self.disk_short()
        if why:
            self.on_event({"event": "disk_low", "op": op, "detail": why})  # the runner's gate holds from now on
            return EvalResult(op, "infra", "disk_low", why)
        return None

    def _infra(self, op: str, r: sandbox.RunResult) -> EvalResult:
        """A container Docker failed. The kind is ``docker_down`` once the breaker is down (this failure tripped it,
        or another loop's did): the loop then waits at the gate instead of spending its own retries (§8.5)."""
        detail = str(r.extra.get("detail") or r.exit_reason)
        if r.exit_reason == "launch_failed":
            tripped = self.breaker.launch_failed()
            self.on_event({"event": "launch_failed", "op": op, "container": r.extra.get("container"),
                           "detail": detail[-500:], "failures_in_window": self.breaker.failures})
            if tripped:
                self.on_event({"event": "docker_down", "why": self.breaker.why})
        elif not sandbox.docker_healthy():
            self.breaker.engine_down("the Docker engine does not answer")
            self.on_event({"event": "docker_down", "why": self.breaker.why, "detail": detail[-500:]})
        kind = "docker_down" if self.breaker.down else r.exit_reason
        return EvalResult(op, "infra", kind, f"{r.exit_reason}: {detail}" if kind != r.exit_reason else detail,
                          seconds=r.seconds, rc=r.returncode)

    # attempts ---------------------------------------------------------------------------------------------------
    def _sandbox(self, limits: sandbox.Limits, slot, modes: dict[str, str], tag: str | None = None) -> sandbox.Sandbox:
        labels = {LABEL_RUNNER: self.token, LABEL_SLOT: str(getattr(slot, "index", "")),
                  LABEL_PID: str(self.owner["pid"]), LABEL_CREATED: str(self.owner["created"])}
        return sandbox.Sandbox(limits, image=self.image, root=self.work_root, name_prefix=f"bll-{self.token}",
                               launch="create_start", labels=labels,
                               on_container=getattr(slot, "set_container", None),
                               mount_check=lambda mode, sources, ro: check_mounts(modes[mode], sources, ro),
                               name_tag=tag)

    def _new_folder(self, parent: Path, name: str, extra: tuple[str, ...] = (), identity: dict | None = None) -> Path:
        """A work folder born with its owner.json (built under a temporary name, then renamed); owner.json also holds
        the readable identity of the opaque name (B2)."""
        tmp = parent / f".new-{uuid.uuid4().hex}"
        tmp.mkdir(parents=True)
        (tmp / OWNER).write_bytes(records.dumps({**self.owner, "folder": name, **(identity or {}),
                                                 "created_utc": records.utc_now()}).encode("utf-8"))
        for sub in WORK_SUBDIRS + extra:
            (tmp / sub).mkdir()
        dst = parent / name
        self._rename(tmp, dst, name)
        return dst

    def _rename(self, src: Path, dst: Path, name: str, clock: Callable[[], float] = time.monotonic,
                sleep: Callable[[float], None] = time.sleep) -> None:
        """``os.replace(src, dst)``, tried again on PermissionError (``RENAME_RETRY_S``); one event when it needed a
        retry (succeeded or not), naming the folder (an opaque id), the tries, the seconds waited and the last error."""
        deadline, pause, tries, waited = clock() + RENAME_RETRY_S, RENAME_FIRST_PAUSE_S, 0, 0.0
        while True:
            tries += 1
            try:
                os.replace(src, dst)
            except PermissionError as e:
                left = deadline - clock()
                if left <= 0:
                    self.on_event({"event": "work_folder_rename_retry", "folder": name, "tries": tries,
                                   "waited_s": round(waited, 3), "ok": False, "error": _os_error(e)})
                    raise
                step = min(pause, left)
                sleep(step)
                waited += step
                pause *= 2
                last = _os_error(e)
                continue
            if tries > 1:
                self.on_event({"event": "work_folder_rename_retry", "folder": name, "tries": tries,
                               "waited_s": round(waited, 3), "ok": True, "error": last})
            return

    def begin(self, job: Job, slot) -> _SandboxAttempt:
        if job.code is None or job.factory is not None:
            raise TypeError("a sandbox evaluator runs train.py text, not a host factory")
        with self._lock:
            key = (job.label, job.a)
            self._tries[key] = self._tries.get(key, 0) + 1
            tries = self._tries[key]
        loop8, nonce = hashlib.sha256(job.label.encode()).hexdigest()[:8], uuid.uuid4().hex[:6]
        tag = f"{loop8}-a{job.a}-{tries}-{nonce}"
        root = self._new_folder(self.work_root, opaque_id(self.token, job.label, job.a, tries, nonce),
                                identity={"label": job.label, "a": job.a, "try": tries, "container_tag": tag})
        limits = sandbox.Limits(**{**asdict(sandbox.Limits()), **dict(job.limits or {})})
        return _SandboxAttempt(job, slot, root, self._sandbox(limits, slot, {"train": "train", "predict": "predict"},
                                                              tag), tag)

    @staticmethod
    def _base(r: sandbox.RunResult, limit: float) -> dict:
        return dict(seconds=r.seconds, timeout_s=limit, rc=r.returncode, oom_killed=r.extra.get("oom_killed"),
                    output_bytes=int(r.extra.get("output_bytes") or 0),
                    output_tail=(r.stdout_tail + "\n" + r.stderr_tail).strip("\n"))

    def fit(self, h: _SandboxAttempt) -> EvalResult:
        j = h.job
        if (not_ready := self._ready("fit")) is not None:
            return not_ready
        sandbox.remove_hard(Path(j.artifact_dir))  # a re-run after a crash starts clean
        limit = float(h.sb.limits.train_seconds)
        r = h.sb.train(h.root, j.code, j.train.X, j.train.y, j.seed)
        sandbox.remove_hard(h.root / "data_train" / "train.npz")  # the training labels leave with the container
        if r.exit_reason in ("launch_failed", "infra_error"):
            return self._infra("fit", r)
        base = dict(**self._base(r, limit), stderr=r.stderr_tail)
        if r.exit_reason == "timeout":
            return EvalResult("fit", "failed", "train_timeout", "killed at the time limit", **base)
        if r.exit_reason == "output_flood":
            return EvalResult("fit", "failed", "output_flood", f"output past its cap ({r.extra.get('flood')})", **base)
        if r.exit_reason != "ok":
            oom = " (out of memory)" if r.extra.get("oom_killed") else ""
            return EvalResult("fit", "failed", "train_error", f"exit code {r.returncode}{oom}, or no model", **base)
        h.fitted = True
        return EvalResult("fit", "ok", **base, untrusted_fit_seconds=untrusted_fit_seconds(r.stderr_tail),
                          artifact_path=str(j.artifact_dir), artifact_sha256=_sha256(h.root / "model" / "model.pkl"))

    def _predict_result(self, op: str, r: sandbox.RunResult, pred, rows: int, k: int, limit: float) -> EvalResult:
        if r.exit_reason in ("launch_failed", "infra_error"):
            return self._infra(op, r)
        base = self._base(r, limit)
        if r.exit_reason == "ok":
            pred, why = check_pred(pred, rows, k)
            if pred is not None:
                return EvalResult(op, "ok", pred=pred, **base)
            return EvalResult(op, "failed", "invalid_output", why, **base)
        kind = {"timeout": "predict_timeout", "output_flood": "output_flood",
                "invalid_output": "invalid_output"}.get(r.exit_reason, "predict_error")
        return EvalResult(op, "failed", kind, str(r.extra.get("reason") or f"{r.exit_reason}, exit code "
                                                                          f"{r.returncode}"), **base)

    def predict(self, h: _SandboxAttempt, stage: str, m: int | None) -> EvalResult:
        j = h.job
        rows = stage_rows(j.stream, stage, m)
        if rows == 0:  # an empty stage B (the prefix holds every private row): nothing to predict
            return EvalResult("predict", "ok", pred=np.empty((0, j.n_classes)), seconds=0.0, timeout_s=0.0)
        try:
            folder = streams.quick_check(j.stream, stage, m)
        except streams.StreamInvalid as e:
            return EvalResult("predict", "infra", "stream_invalid", str(e))
        if (not_ready := self._ready("predict")) is not None:
            return not_ready
        limit = rules.predict_timeout_s(rows, **j.predict_time)
        r, pred = h.sb.predict(h.root, None, j.n_classes, chunk_rows=PREDICT_CHUNK, inputs_dir=folder, n_rows=rows,
                               timeout=limit)
        return self._predict_result("predict", r, pred, rows, j.n_classes, limit)

    def purity(self, h: _SandboxAttempt, stage: str, m: int | None, positions: np.ndarray, reference: np.ndarray, *,
               chunk_rows: int, tol: float) -> EvalResult:
        """§9.3: the sampled rows of the stage re-predicted in a fresh container at ``chunk_rows``; a container that
        fails or times out fails the check."""
        j = h.job
        positions = np.asarray(positions)
        try:
            folder = streams.quick_check(j.stream, stage, m)
            mm = np.load(folder / streams.STAGE_FILE, mmap_mode="r", allow_pickle=False)
            X = np.array(mm[positions])
            del mm  # never keep a stream file mapped (Windows cannot delete a mapped file)
        except (streams.StreamInvalid, OSError, ValueError, IndexError) as e:
            return EvalResult("purity", "infra", "stream_invalid", f"{type(e).__name__}: {e}")
        if (not_ready := self._ready("purity")) is not None:
            return not_ready
        limit = rules.predict_timeout_s(len(positions), **j.predict_time)
        r, sub = h.sb.predict(h.root, X, j.n_classes, chunk_rows=chunk_rows, timeout=limit)
        res = self._predict_result("purity", r, sub, len(positions), j.n_classes, limit)
        if res.status == "infra":
            return res
        if res.status != "ok":
            return replace(res, status="failed", kind="impure", detail=f"the purity container failed: {res.kind}")
        diff = float(np.max(np.abs(res.pred - np.asarray(reference)))) if len(positions) else 0.0
        ok = bool(diff <= tol)
        return replace(res, status="ok" if ok else "failed", kind=None if ok else "impure", pred=None, max_diff=diff,
                       detail="" if ok else f"max difference {diff:.3g} above {tol:g}")

    def cv(self, h: _SandboxAttempt, folds: np.ndarray) -> EvalResult:
        """§4.3: the CV wrapper with ``proposal.py`` in one train container (``cv_seconds``), then one predict
        container over the training inputs in original order, in one chunk."""
        j = h.job
        if (not_ready := self._ready("cv")) is not None:
            return not_ready
        cvd = h.root / f"{h.root.name}-cv"
        remove_work_folder(cvd)
        cvd = self._new_folder(h.root, cvd.name, extra=("data_cv",))
        sb = self._sandbox(replace(h.sb.limits, train_seconds=float(j.cv_seconds)), h.slot,
                           {"train": "cv_train", "predict": "cv_predict"}, f"{h.tag}-cv")
        X, y = np.ascontiguousarray(j.train.X, dtype=np.float64), np.asarray(j.train.y)
        r = sb.train(cvd, cvwrap.render(folds, j.n_classes), X, y, j.seed, extra_files={"proposal.py": j.code})
        sandbox.remove_hard(cvd / "data_train" / "train.npz")
        if r.exit_reason in ("launch_failed", "infra_error"):
            return self._infra("cv", r)
        base = dict(**self._base(r, float(j.cv_seconds)), stderr=r.stderr_tail)
        if r.exit_reason == "timeout":
            return EvalResult("cv", "failed", "cv_timeout", "killed at the time limit", **base)
        if r.exit_reason == "output_flood":  # kind only, as for every other flood (§3.4, B4): no stderr shown
            return EvalResult("cv", "failed", "output_flood", f"output past its cap ({r.extra.get('flood')})",
                              **{**base, "stderr": ""})
        if r.exit_reason != "ok":
            return EvalResult("cv", "failed", "cv_error", f"exit code {r.returncode}, or no out-of-fold matrix", **base)
        if (not_ready := self._ready("cv")) is not None:
            return not_ready
        np.save(cvd / "data_cv" / streams.STAGE_FILE, X, allow_pickle=False)
        limit = rules.predict_timeout_s(len(X), **j.predict_time)
        pr, oof = sb.predict(cvd, None, j.n_classes, chunk_rows=len(X), inputs_dir=cvd / "data_cv", n_rows=len(X),
                             timeout=limit)
        res = self._predict_result("cv", pr, oof, len(X), j.n_classes, limit)
        if res.status == "infra":
            return res
        both = dict(seconds=(r.seconds or 0.0) + (pr.seconds or 0.0), timeout_s=float(j.cv_seconds) + limit,
                    output_bytes=base["output_bytes"] + res.output_bytes, stderr=r.stderr_tail,
                    output_tail=(base["output_tail"] + "\n" + res.output_tail).strip("\n"))
        if res.status != "ok":
            kind = {"predict_timeout": "cv_timeout", "output_flood": "output_flood"}.get(res.kind, "cv_invalid")
            if kind == "output_flood":  # a flood in either CV container: output_flood, shown as its kind only (B4)
                both["stderr"] = ""
            return replace(res, kind=kind, detail=f"CV predict: {res.kind}: {res.detail}", **both)
        return replace(res, **both)

    def end(self, h: _SandboxAttempt, keep_artifact: bool) -> None:
        """Move an accepted attempt's ``work/`` and ``model/`` to its artifact folder; remove the work folder (its
        owner.json last, so a folder that cannot be removed is retried by a later start-up's clean-up)."""
        try:
            if keep_artifact and h.fitted:
                art = Path(h.job.artifact_dir)
                sandbox.remove_hard(art)
                art.mkdir(parents=True)
                for sub in ("work", "model"):
                    _move_tree(h.root / sub, art / sub)
        finally:
            if not remove_work_folder(h.root):
                self.on_event({"event": "work_folder_left", "folder": h.root.name})

    def close(self) -> None:
        pass


def remove_orphans(work_root: Path, on_event: Callable[[dict], None] = lambda e: None,
                   remove_container: Callable[[str], None] = docker_rm) -> dict:
    """§8.3, at a runner's start-up: remove every ``bll-`` container whose labels name a dead process, and every
    work folder under ``work_root`` whose ``owner.json`` names a dead process. Liveness fails closed: an owner that
    cannot be read or compared is left alone. Never a ``bl-`` container (ref-hpo's carry no runner label) and never
    ``harness.sandbox.WORK_ROOT``."""
    work_root = Path(work_root).resolve()
    wr = Path(sandbox.WORK_ROOT).resolve()
    if work_root == wr or wr in work_root.parents:
        raise ValueError("remove_orphans never touches harness.sandbox.WORK_ROOT")
    out: dict = {"containers_removed": [], "folders_removed": [], "left": []}
    fmt = "\t".join("{{" + f + "}}" for f in (".Names", f'.Label "{LABEL_PID}"', f'.Label "{LABEL_CREATED}"'))
    p = sandbox._docker_quiet("ps", "-a", "--filter", f"label={LABEL_RUNNER}", "--format", fmt)
    if p is None or p.returncode != 0:
        on_event({"event": "orphan_scan_failed", "what": "containers"})
    for line in p.stdout.decode(errors="replace").splitlines() if p is not None and p.returncode == 0 else []:
        name, pid_text, created_text = (line.strip().split("\t") + ["", ""])[:3]
        if not name.startswith(CONTAINER_PREFIX):
            continue
        try:
            pid, created = int(pid_text), int(created_text)
        except ValueError:
            out["left"].append(name)  # no comparable owner: fail closed
            continue
        if records.process_alive(pid, created):
            continue
        try:
            remove_container(name)
        except Exception as e:
            out["left"].append(name)
            on_event({"event": "orphan_not_removed", "container": name, "error": f"{type(e).__name__}: {e}"})
            continue
        out["containers_removed"].append(name)
        on_event({"event": "orphan_container_removed", "container": name})
    for d in sorted(work_root.iterdir()) if work_root.is_dir() else []:
        rec = records.lock_holder(d / OWNER) if d.is_dir() else None
        if rec is None or records.holder_alive(rec):
            continue
        if remove_work_folder(d):  # reported removed only once it is gone; owner.json goes last
            out["folders_removed"].append(d.name)
            on_event({"event": "orphan_folder_removed", "folder": d.name})
        else:
            out["left"].append(d.name)
            on_event({"event": "orphan_folder_left", "folder": d.name})
    return out
