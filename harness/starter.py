"""Per-draw data and the starter cache (design §3.1 index 0, §4.3 folds, §5.1, §5.3, §5.6).

- ``DataSource`` is the protocol every data source implements (§5.1; Bottomless-real's source in M3 too).
  ``SCMDataSource`` takes rows only from ``bottomless.draws`` and drops ``Sample.Z`` at the boundary: no harness
  object carries latent values. ``TrainRows`` (X, y of the 3,000 training rows) go to the train sandbox and the data
  summary; validation labels, P and shadow labels go to the scorer only (``ScoringData``).
- ``draw_data`` assembles one draw: the stream inputs X_all (returned once, for the stream build), the scoring
  truth, the shadow labels and the CV folds.
- The **starter cache** (one per namespace, instance, draw; shared by every run, n and arm): the starter
  (``STARTER``, the train.py of ``references.starters()["logistic"]``) fitted once in the sandbox and
  predicted once on the draw's full stream. Being shared by every loop of the draw, it is fitted with the draw's
  per-draw fit seed whatever a loop's ``fit_seed_policy`` (``STARTER_SEED_POLICY``; the logistic starter ignores its
  seed); index 0's record states that policy and the evaluator mode that built the cache. Stored: its float64
  predictions in stream order, T_0, σ0 for log-loss and error, its 5-fold CV score, the fit seed, and
  ``starter_host_diff`` (the largest absolute difference from a host fit of the same starter on up to 20,000 private
  rows). The cache's identity holds everything its predictions depend on: the draw's inputs, the stream's
  permutation (predictions are in stream order), the key, the layout, the evaluator, ``config.draw_cache_hash()``,
  the host package versions and the image ID; a cache that differs in any of them is rebuilt, never reused. It is
  built under a per-draw lock inside one CPU slot, with the loop's infrastructure rule (§8.5): a failed launch is
  retried up to twice, ``docker_down`` and ``disk_low`` are waited out at the session's gate with the slot
  released, then ``StarterPaused`` ends the session without charging anything to a proposal.
- ``compare_ref_pair`` (§5.3): where a ref-hpo pair exists for the draw, the difference between the starter's T_0
  and the pair's ``T_start`` is logged; otherwise "no pair".
"""

from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from bottomless import draws, risk
from bottomless.seeds import REPO_ROOT, fingerprint

from . import config, loopscore, mounts, records
from .loopscore import ScoringData
from .seeds import draw_rng, fit_seed
from .streams import Stream, StreamLayout, perm_hash, unpermute

# The starter's train.py: exactly references.starters()["logistic"] (index 0, §3.1). It lives here, in the
# science hash, and llm_smoke imports it (step-3 decision B3).
STARTER = '''import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit(X: np.ndarray, y: np.ndarray, seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X, y)


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)
'''
STARTER_CODE = STARTER
STARTER_SEED_POLICY = "per_draw"  # the shared starter cannot take a per-loop or per-t seed (see above)
HOST_DIFF_ROWS = 20_000
N_FOLDS = 5
REF_HPO_ROOT = REPO_ROOT / "results" / "ref-hpo"


@dataclass(frozen=True)
class TrainRows:
    """What harness code sees of the training rows: no latent values."""
    X: np.ndarray
    y: np.ndarray


@dataclass(frozen=True)
class Labelled:
    X: np.ndarray
    y: np.ndarray


@runtime_checkable
class DataSource(Protocol):
    """One draw's rows (§5.1): the SCM source now, Bottomless-real's in M3 (one-hot labels as P, no shadow sets)."""
    namespace: str
    instance_id: str
    draw: int
    n_classes: int
    card_hash: str
    layout: StreamLayout

    def train(self) -> TrainRows: ...  # the training rows with labels: train sandbox and data summary only

    def val(self, n: int | None = None) -> Labelled: ...  # nested prefixes (definition 6); X, y only

    def val2(self, n: int | None = None) -> Labelled: ...

    def eval_pool(self) -> tuple[np.ndarray, np.ndarray, float]: ...  # private inputs, exact P (or one-hot), err

    def shadow_supported(self) -> bool: ...


class SCMDataSource:
    """One SCM draw (§5.1): rows from ``bottomless.draws``, the instance's private set and its exact P."""

    def __init__(self, inst, key: bytes, namespace: str, d: int, priv_X: np.ndarray, P: np.ndarray, err: float,
                 layout: StreamLayout):
        dr = draws.draw(inst, key, namespace, d)
        self.namespace, self.instance_id, self.draw = namespace, inst.instance_id, int(d)
        self.n_classes, self.card_hash, self.layout = inst.n_classes, inst.card_hash(), layout
        self._train = TrainRows(dr.train.X[:layout.train], dr.train.y[:layout.train])
        self._val = Labelled(dr.val.X[:layout.val], dr.val.y[:layout.val])
        self._val2 = Labelled(dr.val2.X[:layout.val2], dr.val2.y[:layout.val2])
        if priv_X.shape[0] < layout.priv or P.shape[0] < layout.priv:
            raise ValueError(f"the private set has {priv_X.shape[0]} rows; the layout needs {layout.priv}")
        self._priv = (priv_X[:layout.priv], P[:layout.priv], float(err))

    def train(self) -> TrainRows:
        return self._train

    def val(self, n: int | None = None) -> Labelled:
        return Labelled(self._val.X[:n], self._val.y[:n])

    def val2(self, n: int | None = None) -> Labelled:
        return Labelled(self._val2.X[:n], self._val2.y[:n])

    def eval_pool(self) -> tuple[np.ndarray, np.ndarray, float]:
        return self._priv

    def shadow_supported(self) -> bool:
        return True


def cv_folds(key: bytes, namespace: str, instance_id: str, d: int, y: np.ndarray, n_folds: int = N_FOLDS) -> \
        np.ndarray:
    """Stratified fold of each training row (int8), from the named stream "cv-folds": identical for every proposal
    of a draw and for the M2 training-CV gate (§4.3)."""
    g = draw_rng(key, namespace, instance_id, d, "cv-folds")
    y = np.asarray(y)
    folds = np.empty(y.size, dtype=np.int8)
    for c in np.unique(y):
        idx = g.permutation(np.flatnonzero(y == c))
        folds[idx] = np.arange(idx.size) % n_folds
    return folds


@dataclass
class DrawData:
    """Everything the harness holds for one (namespace, instance, draw)."""
    namespace: str
    instance_id: str
    draw: int
    n_classes: int
    card_hash: str
    layout: StreamLayout
    train: TrainRows
    scoring: ScoringData
    inputs_sha256: str
    folds: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.namespace}-{self.instance_id}-d{self.draw}"


def draw_data(source: DataSource, key: bytes, shadow_rows: int) -> tuple[DrawData, np.ndarray]:
    """(DrawData, X_all). ``shadow_rows``: private rows that get shadow labels (R × the largest n; one uniform per
    row, so the labels of a prefix are the same whatever the count)."""
    from .streams import assemble_inputs, inputs_hash

    lay, tr = source.layout, source.train()
    priv_X, P, err = source.eval_pool()
    X_all = assemble_inputs(source.val().X, source.val2().X, tr.X, priv_X, lay)
    rows = min(int(shadow_rows), lay.priv)
    shadow_y = None
    if rows and source.shadow_supported():
        u = loopscore.shadow_uniforms(key, source.namespace, source.instance_id, source.draw, rows)
        shadow_y = loopscore.shadow_labels(u, P[:rows])
    scoring = ScoringData(source.n_classes, source.val().y, source.val2().y, tr.y, P, err, shadow_y)
    scoring.check(lay)
    dd = DrawData(source.namespace, source.instance_id, source.draw, source.n_classes, source.card_hash, lay, tr,
                  scoring, inputs_hash(X_all), cv_folds(key, source.namespace, source.instance_id, source.draw, tr.y))
    return dd, X_all


# the starter cache (§5.3) ---------------------------------------------------------------------------------------
@dataclass
class StarterCache:
    path: Path
    meta: dict
    pred: np.ndarray  # stream order, float64
    cv_oof: np.ndarray | None

    @property
    def fit_seed(self) -> int:
        return int(self.meta["fit_seed"])


def cache_dir(raw_root: Path, dd: DrawData, evaluator_name: str) -> Path:
    suffix = "" if evaluator_name == "sandbox" else f"-{evaluator_name}"
    return Path(raw_root) / "draws" / f"{dd.name}-{config.draw_cache_hash()[:8]}{suffix}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _identity(dd: DrawData, stream: Stream, key: bytes, evaluator) -> dict:
    """Everything the cached predictions depend on; ``_load`` refuses a cache that differs in any of it."""
    return {"name": dd.name, "card_hash": dd.card_hash, "inputs_sha256": dd.inputs_sha256,
            "perm_sha256": perm_hash(stream.perm), "key_fingerprint": fingerprint(key), "layout": asdict(dd.layout),
            "n_classes": dd.n_classes, "evaluator": evaluator.name, "eval_mode": evaluator.mode,
            "seed_policy": STARTER_SEED_POLICY, "draw_cache_hash": config.draw_cache_hash(),
            "host_packages": config.host_package_versions(), "image_id": config.APPROVED_IMAGE_ID,
            "starter_sha256": hashlib.sha256(STARTER_CODE.encode()).hexdigest()}


def _load(d: Path, ident: dict) -> StarterCache | None:
    try:
        meta = records.read_json(d / "starter.json")
        if any(meta.get(k) != v for k, v in ident.items()) or _sha256(d / "pred.npy") != meta["pred_sha256"]:
            return None
        pred = np.load(d / "pred.npy", allow_pickle=False)
        cv = np.load(d / "cv_oof.npy", allow_pickle=False) if meta.get("cv_ll") is not None else None
    except (OSError, ValueError, KeyError):
        return None
    return StarterCache(d, meta, pred, cv)


class StarterFailed(RuntimeError):
    """The starter could not be fitted, predicted or cross-validated: a harness or infrastructure problem."""


class StarterPaused(StarterFailed):
    """Infrastructure kept the starter from being built (§8.5: its retries ran out, or the session's gate ended the
    wait for Docker or disk): the session stops with ``exit_reason``; nothing is charged to any proposal."""

    def __init__(self, exit_reason: str, detail: str):
        super().__init__(f"{exit_reason}: {detail}")
        self.exit_reason = exit_reason


INFRA_WAIT_S = 30.0  # as loop.INFRA_WAIT_S: how long a build waits at the gate before it tries again


def starter_cache(dd: DrawData, stream: Stream, key: bytes, evaluator, slots, raw_root: Path, *, limits: dict,
                  predict_time: dict, cv_seconds: float, work_root: Path, lock_timeout_s: float = 3600.0,
                  on_event: Callable[[dict], None] = lambda e: None, ref_root: Path = REF_HPO_ROOT,
                  gate: Callable[[], str | None] = lambda: None, wait_s: float = INFRA_WAIT_S) -> StarterCache:
    """Load the draw's starter cache, or build it (under the per-draw lock, in one CPU slot). ``on_event`` gets the
    ref-hpo comparison, any lock warning and the build's infrastructure events (the caller's own log); ``gate`` is
    the session's (it holds while Docker is down or disk is low, and returns an exit reason to give up)."""
    d = cache_dir(raw_root, dd, evaluator.name)
    lock = d.parent / f"{d.name}.lock"
    d.parent.mkdir(parents=True, exist_ok=True)
    records.wait_lock(lock, lock_timeout_s, purpose="starter-cache", draw=dd.name)
    try:
        cache = _load(d, _identity(dd, stream, key, evaluator))
        if cache is None:
            cache = _build(d, dd, stream, key, evaluator, slots, limits=limits, predict_time=predict_time,
                           cv_seconds=cv_seconds, work_root=work_root, on_event=on_event, gate=gate, wait_s=wait_s)
    finally:
        if not records.release_lock(lock):
            on_event({"event": "release_lock_failed", "lock": str(lock), "purpose": "starter-cache"})
    on_event(compare_ref_pair(dd, cache.meta, ref_root))
    return cache


def _evaluate(evaluator, job, slot, dd: DrawData):
    """Fit, predict and cross-validate once: ((fit, predict, cv), None), or (None, the infrastructure result)."""
    h = evaluator.begin(job, slot)
    try:
        out = []
        for op, run in (("fit", lambda: evaluator.fit(h)), ("predict", lambda: evaluator.predict(h, "full", None)),
                        ("CV", lambda: evaluator.cv(h, dd.folds))):
            r = run()
            if r.status == "infra":
                return None, r
            if r.status != "ok":
                raise StarterFailed(f"{dd.name}: starter {op} {r.status} {r.kind}: {r.detail}")
            out.append(r)
        return tuple(out), None
    finally:
        evaluator.end(h, keep_artifact=False)


def _wait(gate: Callable[[], str | None], seconds: float, poll_s: float = 5.0) -> str | None:
    """Wait ``seconds`` (the gate holds while Docker is down or disk is low); the gate's exit reason ends it."""
    deadline = time.monotonic() + seconds
    while True:
        reason = gate()
        left = deadline - time.monotonic()
        if reason or left <= 0:
            return reason
        time.sleep(min(poll_s, left))


def _build(d: Path, dd: DrawData, stream: Stream, key: bytes, evaluator, slots, *, limits: dict, predict_time: dict,
           cv_seconds: float, work_root: Path, on_event: Callable[[dict], None] = lambda e: None,
           gate: Callable[[], str | None] = lambda: None, wait_s: float = INFRA_WAIT_S) -> StarterCache:
    """Fit, predict and cross-validate the starter in one CPU slot, then write the cache (the caller holds the lock).

    Infrastructure follows the loop's rule (§8.5): an evaluation Docker or the host fails is retried with a fresh
    launch up to ``MAX_INFRA_RETRIES`` times; ``docker_down`` and ``disk_low`` are waited out at the gate with the
    slot released; then ``StarterPaused``. Only a failure of the starter itself is ``StarterFailed``."""
    from .evaluator import MAX_INFRA_RETRIES, WAIT_KINDS, Job

    seed = fit_seed(key, dd.namespace, dd.instance_id, dd.draw, STARTER_SEED_POLICY)
    work = Path(work_root) / mounts.opaque_id("starter", dd.name, os.getpid())  # B2: an opaque name
    job = Job(label=f"starter-{dd.name}", a=0, seed=seed, train=dd.train, n_classes=dd.n_classes, stream=stream,
              limits=limits, predict_time=predict_time, cv_seconds=cv_seconds, artifact_dir=work, code=STARTER_CODE)
    retries = 0
    while True:
        with slots.acquire(holder=f"starter-{dd.name}") as slot:
            done, infra = _evaluate(evaluator, job, slot, dd)
            if done is not None:
                fit, pr, cv = done
                pred = risk.check_proba(pr.pred, dd.layout.n_rows, dd.n_classes)
                oof = risk.check_proba(cv.pred, dd.layout.train, dd.n_classes)
                meta = {**_identity(dd, stream, key, evaluator), **_summaries(dd, stream, pred, oof, seed),
                        "fit_seed": seed, "train_seconds": fit.seconds, "predict_seconds": pr.seconds,
                        "built_utc": records.utc_now()}
                tmp = d.parent / "tmp"
                d.mkdir(parents=True, exist_ok=True)
                records.write_atomic(d / "pred.npy", lambda f: np.save(f, pred, allow_pickle=False), tmp)
                records.write_atomic(d / "cv_oof.npy", lambda f: np.save(f, oof, allow_pickle=False), tmp)
                meta["pred_sha256"] = _sha256(d / "pred.npy")
                records.write_json(d / "starter.json", meta, tmp)
                return StarterCache(d, meta, pred, oof)
        why = f"{dd.name}: starter {infra.op} {infra.kind}: {infra.detail}"
        on_event({"event": "starter_infra", "draw": dd.name, "op": infra.op, "kind": infra.kind,
                  "detail": str(infra.detail)[-500:]})
        if infra.kind in WAIT_KINDS:  # not a retry: no container may start until it clears
            reason = _wait(gate, wait_s)
            if reason:
                raise StarterPaused(reason, why)
            continue
        retries += 1
        if retries > MAX_INFRA_RETRIES:
            raise StarterPaused("paused: infrastructure", why)


def compare_ref_pair(dd: DrawData, meta: dict, ref_root: Path = REF_HPO_ROOT) -> dict:
    """§5.3: the starter's T_0 against ``T_start`` of the draw's ref-hpo pair (same card), where one exists. ref-hpo
    pairs score the host-fitted starter on 10^6 private rows; the pilot pairs are not run yet (PI-07)."""
    out = {"event": "starter_ref_pair", "draw": dd.name, "T_0": meta.get("T_ll"), "pair": None}
    for f in sorted(Path(ref_root).glob("*/pairs-*.jsonl")) if Path(ref_root).is_dir() else []:
        try:
            pairs = records.read_jsonl(f)
        except (OSError, records.RecordsDamaged) as e:
            out.setdefault("unreadable", []).append(f"{f.parent.name}/{f.name}: {type(e).__name__}")
            continue
        for p in pairs:
            if p.get("pair") == dd.name and p.get("card_hash") == dd.card_hash and p.get("T_start") is not None:
                out.update(pair=f"{f.parent.name}/{f.name}", T_start=p["T_start"], n_private=p.get("n_private"),
                           diff=float(meta["T_ll"]) - float(p["T_start"]))
    if out["pair"] is None:
        out["result"] = "no pair"
    return out


def _summaries(dd: DrawData, stream: Stream, pred: np.ndarray, oof: np.ndarray, seed: int) -> dict:
    from bottomless.references import starters

    lay, sc = dd.layout, dd.scoring
    F = unpermute(pred, stream.perm)
    F_P = F[lay.priv_offset:]
    s0 = loopscore.sigma0(sc.P, F_P)
    cv_rows = risk.log_loss_rows(dd.train.y, oof)
    rows = min(HOST_DIFF_ROWS, lay.priv)
    inv = np.empty_like(stream.perm)
    inv[stream.perm] = np.arange(stream.perm.size)
    X_priv = np.asarray(stream.inputs("full")[np.sort(inv[lay.priv_offset:lay.priv_offset + rows])])
    order = np.argsort(np.argsort(inv[lay.priv_offset:lay.priv_offset + rows]))  # back to original row order
    host = starters()["logistic"](seed).fit(dd.train.X, dd.train.y).predict_proba(X_priv[order])
    return {"T_ll": s0["T_ll"], "T_err": s0["T_err"], "sigma0_ll": s0["sigma0_ll"], "sigma0_err": s0["sigma0_err"],
            "cv_ll": float(cv_rows.mean()),
            "cv_fold_ll": [float(cv_rows[dd.folds == f].mean()) for f in range(N_FOLDS)],
            "starter_host_diff": float(np.max(np.abs(host - F_P[:rows]))), "host_diff_rows": rows,
            "oracle_max_err": float(sc.oracle_max_err)}
