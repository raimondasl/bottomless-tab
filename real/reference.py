"""The real-data reference pairs behind δ's headroom term (PREREG §5.11 "δ on real data"; freeze list row 35, item 8).

δ_real = max(1% of the dataset's headroom, 5 × the edit's paired SE of ΔT on the test-pool rows used for the label)
(``real.delta``). The headroom is T_start − R_ref on one dedicated reference draw per dataset (3,000 training rows,
its own namespace, scored on its test pool): one pair per dataset, six in all, run before any real-data LLM loop and
frozen by ``analysis/real_delta.py``. If even this does not fit the compute, the pre-stated fallback is the SE term
alone (``real.delta``).

A pair is ``bottomless.refhpo``'s pair on real rows: the same library (9 TPE recipes of ``TRIALS`` trials and the 24
fixed grid members), the same per-entry units with their trial logs, the same refit check, the same sandbox replay on
the agents' approved image with "the next-best trial that passes" and its safety cap, and the same choice of R_ref (the
lowest risk on the scored rows among the candidates that pass), paired with SCM's logistic starter. ``finalize`` follows
``refhpo.finalize`` line for line but for the record's fields; tests run both on the same units, with and without a
replay breach, and compare them.

The replay runs "within the agents' limits" (decisions 2026-10-04 (night), item 2), the N100's (PREREG §5.4): fit
300 s, 3 GB and the rest of ``harness.sandbox.Limits()``, and to predict the test pool the frozen predict rule at its
row count, ``harness.rules.predict_timeout_s`` with ``harness.config.DEFAULTS["predict_time"]``: 30 s + 270 s per
10^6 rows, never below 60 s (``replay_limits``). That is 185.0 s on covertype's 574,012 rows, 63.1 s on MiniBooNE's
122,598 and the 60 s floor on the other four, against ``Limits()``'s flat 300 s, which on SCM's 10^6 rows is the rule's
own value. So ``replay_in_sandbox`` is ref-hpo's ported here with the limits as an argument (``bottomless/refhpo.py``
and its code hash unchanged); each replay and each pair record the limit, and the freeze checks it.

What differs is where the rows come from (Claude's reading of "the way SCM built it", freeze list row 35; PREREG names
none of it):

- **The reference draw**: draw 0 of the namespace "ref" (``real.draws``, seed label ``real-ref``), with the blocks every
  real draw has: train (``N_TRAIN`` = 3,000 rows), val and val2 (2,000 rows each), and the rest as its test pool, so
  its pool has the size the loops' pools have. Its sha256 commitment (``Draw.fingerprint``) is recorded; its indices
  are not. The draw's invariants are checked, the permutation re-derived from the key, before anything is fitted.
- **The training rows**: the draw's 3,000 training rows, as on SCM the agent's own 3,000.
- **The ref-eval rows** (what the TPE trials are scored on; on SCM 20,000 fresh inputs with the oracle's P): the draw's
  val then val2 rows, 4,000 labelled rows, with one-hot labels as P. No loop uses this draw, so its validation blocks
  are free; real data have no fresh inputs, and taking them from the test pool would shrink it.
- **The scored rows** (on SCM the instance's 10^6 private rows with exact P): the whole test pool with one-hot labels as
  P, so ``risk.exact_log_loss_rows`` is the sampled test-pool log-loss (design §5.1's plan for Bottomless-real). "Its
  test pool" is read as the whole pool, not the loops' prefix of min(pool, m_n) rows; they differ only on covertype.
- **T_start**: SCM's starter exactly (``references.starters()["logistic"]``, the harness's ``STARTER``), fitted on the
  training rows and scored on the test pool.
- **Missing values** (``--missing``; the researcher's decision, #131's decision 1: which rule runs is not chosen
  here). SCM has none; adult has 6,465 missing cells in 3,620 rows, all in three nominal columns (workclass,
  occupation, native-country), and higgs one row with 9, all numeric. The starter and 24 of the library's 33 entries
  (all but the LightGBM, HGB and extra-trees ones) cannot fit or score a row with a missing value.
  - ``none`` (the default, the rows as they are): a pair whose rows hold a missing value in any block stops before
    any unit runs (``MissingValues``), so adult and higgs stop.
  - ``train_mean``: before any model sees them, each missing cell of every block takes its column's mean over the
    draw's 3,000 training rows; then everything runs as on complete rows. The starter's T_start is then what mean
    imputation fitted on the training rows inside the starter gives (equal to rounding, tested), and the whole
    library runs. A nominal column is stored as its categories' codes in declared order (``real.download``), so on
    adult the mean is an average of category codes, which can fall between two categories.
  - ``train_mean_mode``: as ``train_mean`` on numeric columns; a nominal column's missing cells (``Prepared.
    feature_kinds``) take its most frequent category over the training rows instead (a tie goes to the lowest code,
    the category declared first). On an all-numeric table, as higgs is, it is ``train_mean`` exactly (tested on a
    toy table).
  Under either fill, a dataset with no missing value changes in nothing, bit for bit (tested), so one setting serves
  all six.
- **Seeds**: the TPE and fit seeds come from the draw's own label, ``("real-ref", dataset, "draw", "0", "seed",
  purpose)``, as ``bottomless.draws.seed`` gives each SCM pair its own.
- **The data**: the pinned file (md5-checked by ``real.download``), the decided target option, deduplicated by
  ``real.draws.prepare``; its ``data_hash`` must equal the G0 check's (``results/real-check/real-check-20261004b``), so
  the pools are those PREREG §5.11 cites. Files come from the cache only, unless ``--download`` is given.

Resumable as ref-hpo is: each (pair, entry) unit is appended to ``units.jsonl`` once its trials are on disk, a pair's
settings are fixed in its ``spec.json`` (a resume under others is refused), a pair finished once has ``pair.json``, a
lock keeps two workers off one pair, every worker writes a heartbeat file and a session line, and everything runs
single-threaded. Workers share one list, taken in ``ORDER`` (any dataset outside it last): each takes the next pair
that is neither finished nor locked by a live worker, so a worker that ends early leaves nothing behind. A pair that
another worker has finished counts as done, whether it was finished before this worker reached it or while this one
ran, so a run whose pairs all finished ends "completed". Start at most 3 workers on the N100, detached
(``bottomless.detach``), staggered on files: start one, wait for ``partition.json`` and its session line, then the
next. A detached worker's name must not start with ``loops-`` or ``memlog-``, so the slot pool counts it as a ref-hpo
worker (``harness.slots``). A pair finished but not yet in any ``pairs-w<k>.jsonl`` (a worker stopped between the two
writes) is recorded by the next worker to start. Raw trials and per-row losses stay in results/raw/real-ref/<run_id>/
(gitignored); the committed record is results/real-ref/<run_id>/ (meta.json, partition.json, pairs-w<k>.jsonl,
sessions-w<k>.jsonl).

- **A clean tree, refused at start**: a worker refuses to start unless ``harness.gitstate.git_state`` finds no change
  outside results/ and no untracked code (the runner's rule: the run's own files under results/ never count), with the
  committed G0 check (``G0_CHECK``) as a run input, so it must be tracked and unchanged too; all before it writes
  ``partition.json`` or ``meta.json``. The commit and both flags are recorded in meta.json and in every session's start
  line, meta.json records the G0 check's sha256, and the freeze reads them all.
- **The pair locks** are this module's (``_lock``), not ``refhpo._lock``: the owner is written through the handle that
  creates the file, so a lock is never seen empty while it is being taken, and an empty or unreadable lock younger than
  ``LOCK_GRACE_SECONDS`` counts as held (``refhpo._lock`` creates the file empty, then writes it, and a worker reading
  it in between took the pair too). A stale lock (its process gone, or empty and old) is taken over by re-reading it
  (a worker whose lock is no longer the one it judged stale backs off: the liveness check can take seconds, PowerShell
  on Windows), writing the owner in one replace, waiting ``TAKEOVER_SETTLE_SECONDS`` and reading it back: a worker that
  finds another's owner there backs off, so two workers that found the same stale lock at once do not both take the
  pair. Only a worker stalled for longer than that between its re-read and its replace could still take it beside
  another.
- **One N100 pause** (``--max-minutes``): after that many minutes a worker starts no new unit and no new finalisation,
  records "time limit" and exits; the unit or finalisation already running completes first, so a worker can run past
  it by one entry's study or one pair's finalisation. Every finished unit is on disk, so the same command at the next
  pause resumes where it stopped. Set it to the pause's length less that margin; 0 (the default) means no limit.

    uv run python -m real.reference run --run-id real-ref-YYYYMMDD [--datasets covertype,...] [--missing none]
        [--trials 200] [--worker 0 --workers 3] [--max-minutes 0] [--no-replay] [--cache-dir PATH] [--download]
    uv run python -m real.reference status --run-id real-ref-YYYYMMDD

Importing this module needs no master seed, no dataset and no Docker.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import platform
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from bottomless import refhpo, risk
from bottomless.refhpo import (REPLAY_TOL, TRAIN_TEMPLATE, InfraError, SpecMismatch, _append, _jsonl, _write_json,
                               _write_text, build, exact_rows, library, predict, run_unit)
from bottomless.seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT, fingerprint, load_master_key, rng

from . import REAL_VERSION
from .datasets import DATASETS, RealDataset
from .draws import MIN_TEST, N_TRAIN, NAMESPACES, Prepared, make_draw, prepare, verify_draw

NAMESPACE = "ref"
DRAW = 0
PRIMARY = ("covertype", "MiniBooNE", "higgs", "jannis", "adult", "electricity")  # PREREG §5.11's six
# the order workers take pairs in: widest and largest first (features, then test-pool rows), so the last pair to start
# is a small one
ORDER = ("covertype", "jannis", "MiniBooNE", "higgs", "adult", "electricity")
EXPERIMENT = "real-ref"
OUT_ROOT = REPO_ROOT / "results" / EXPERIMENT
RAW_ROOT = REPO_ROOT / "results" / "raw" / EXPERIMENT
G0_CHECK = REPO_ROOT / "results" / "real-check" / "real-check-20261004b" / "summary.json"
PREREG_PATH = REPO_ROOT / "PREREG.md"
STARTER = "logistic"  # references.starters()'s key: SCM's starter
MISSING = ("none", "train_mean", "train_mean_mode")  # the researcher chooses which runs (module docstring)
DEFAULT_MISSING = "none"
FILLS = ("train_mean", "train_mean_mode")
LOCK_GRACE_SECONDS = 60  # an empty or unreadable lock younger than this is being written: held, not stale
TAKEOVER_SETTLE_SECONDS = 1.0  # a stale lock's taker reads its owner back after this, and backs off if overwritten
CODE_FILES = ("bottomless/tuning.py", "bottomless/references.py", "bottomless/refhpo.py", "bottomless/draws.py",
              "bottomless/risk.py", "real/reference.py", "real/draws.py", "real/download.py", "real/datasets.py")
PACKAGES = refhpo.PACKAGES


class MissingValues(RuntimeError):
    """The rows hold a missing value and ``--missing none`` is set: the pair needs the researcher's decision."""


@dataclass(frozen=True)
class Rows:
    """Labelled rows: what ``refhpo.run_unit`` reads of its training sample (X, y)."""
    X: np.ndarray
    y: np.ndarray


def starter(seed: int):
    """The starter whose test-pool risk is T_start: SCM's, exactly."""
    from bottomless.references import starters

    return starters()[STARTER](seed)


def fill_missing(train: Rows, *others: Rows, kinds: tuple[str, ...] | None = None) -> tuple[list[Rows], int]:
    """``--missing train_mean`` (``kinds`` None): every missing cell of every block takes its column's mean over the
    training rows. ``--missing train_mean_mode`` (``kinds``, the columns' ``Prepared.feature_kinds``): the same on
    numeric columns, and on a nominal column the most frequent category code among the training rows, a tie going to
    the lowest code (the category declared first). Returns the blocks (train first) and the number of cells filled;
    blocks with none are returned as they are."""
    blocks = [train, *others]
    if kinds is not None and (len(kinds) != train.X.shape[1] or set(kinds) - {"numeric", "nominal"}):
        raise ValueError(f"kinds must name each of the {train.X.shape[1]} columns numeric or nominal, not {kinds!r}")
    if not any(np.isnan(b.X).any() for b in blocks):
        return blocks, 0
    count = (~np.isnan(train.X)).sum(axis=0)
    if (count == 0).any():
        raise MissingValues(f"columns {np.flatnonzero(count == 0).tolist()} have no value in the training rows")
    fill = np.nansum(train.X, axis=0) / count  # np.nanmean's arithmetic
    for j in [j for j, kind in enumerate(kinds or ()) if kind == "nominal"]:
        codes, n_rows = np.unique(train.X[~np.isnan(train.X[:, j]), j], return_counts=True)  # codes ascending
        fill[j] = codes[np.argmax(n_rows)]  # argmax takes the first of a tie: the lowest code
    out, n = [], 0
    for b in blocks:
        miss = np.isnan(b.X)
        n += int(miss.sum())
        out.append(Rows(np.where(miss, fill, b.X), b.y) if miss.any() else b)
    return out, n


def onehot(y: np.ndarray, k: int) -> np.ndarray:
    """One-hot labels as P: the exact-risk functions then give the sampled losses."""
    P = np.zeros((len(y), k), dtype=np.float64)
    P[np.arange(len(y)), np.asarray(y, dtype=np.int64)] = 1.0
    return P


def seed(key: bytes, dataset: str, purpose: str) -> int:
    """A 31-bit seed for one purpose of the dataset's reference draw (as ``bottomless.draws.seed`` for SCM)."""
    return int(rng(key, NAMESPACES[NAMESPACE], dataset, "draw", str(DRAW), "seed", purpose).integers(2**31 - 1))


def pair_id(dataset: str) -> str:
    return f"{NAMESPACE}-{dataset}-d{DRAW}"


def code_hash() -> str:
    """The code that defines a real reference pair (refhpo's own files and the real-data ones)."""
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update((REPO_ROOT / rel).read_bytes())
    return h.hexdigest()[:16]


def reference_rows(key: bytes, prep: Prepared, *, n_train: int = N_TRAIN, min_test: int = MIN_TEST):
    """The dataset's reference draw and its (train, ref-eval, test pool) rows; refuses a draw that fails its checks."""
    dr = make_draw(key, prep, DRAW, namespace=NAMESPACE, n_train=n_train, min_test=min_test)
    problems = verify_draw(dr, key, n_train=n_train, min_test=min_test)
    if problems:
        raise ValueError(f"{prep.name}: the reference draw fails its checks: {problems[:3]}")
    ev = np.concatenate([dr.val, dr.val2])
    return (dr, Rows(prep.X[dr.train], prep.y[dr.train]), Rows(prep.X[ev], prep.y[ev]),
            Rows(prep.X[dr.test], prep.y[dr.test]))


def g0_data_hashes(path: Path = G0_CHECK) -> dict[str, str]:
    """Each dataset's data_hash in the G0 real-data check (the pools PREREG §5.11 cites)."""
    return {r["dataset"]: r["data_hash"] for r in json.loads(Path(path).read_text(encoding="utf-8"))["records"]}


def _missing(rows: Rows) -> int:
    return int(np.isnan(rows.X).any(axis=1).sum())


def replay_limits(rows: int):
    """The agents' N100 limits for a replay that predicts ``rows`` rows (PREREG §5.4; module docstring):
    ``harness.sandbox.Limits()`` (fit 300 s, 3 GB) with the predict limit of the frozen rule at ``rows`` rows."""
    from harness import config, rules
    from harness.sandbox import Limits

    return Limits(predict_seconds=rules.predict_timeout_s(rows, **config.DEFAULTS["predict_time"]))


def replay_in_sandbox(entry: str, params: dict, fit_seed: int, train: Rows, X_priv: np.ndarray, host_F: np.ndarray,
                      P: np.ndarray, image: str, limits) -> dict:
    """``refhpo.replay_in_sandbox`` under ``limits`` (``replay_limits``) instead of ``Limits()``, the limit recorded:
    train and predict the test pool in the real sandbox.

    Returns {"passes": bool, ...}: False only if the model breaks a limit or fails inside its container. Raises
    InfraError when Docker itself fails."""
    from harness.sandbox import Sandbox, docker_healthy

    if not docker_healthy():
        raise InfraError("the Docker engine does not answer")
    est = build(entry, params, fit_seed)
    blob = base64.b64encode(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL)).decode()
    sb = Sandbox(limits=limits, image=image)
    wd = sb.new_workdir()
    rec = {"entry": entry, "params": params, "image_id": image, "predict_limit_s": limits.predict_seconds}
    try:
        tr = sb.train(wd, TRAIN_TEMPLATE.format(blob=blob), train.X, train.y, seed=fit_seed)
        rec.update(train=tr.exit_reason, train_seconds=round(tr.seconds, 2))
        if tr.exit_reason == "infra_error":
            raise InfraError(f"train: {tr.stderr_tail[-300:]}")
        if tr.exit_reason != "ok":
            return {**rec, "passes": False, "breach": f"train {tr.exit_reason}", "stderr": tr.stderr_tail[-500:]}
        pr, pred = sb.predict(wd, X_priv, P.shape[1])
        rec.update(predict=pr.exit_reason, predict_seconds=round(pr.seconds, 2))
        if pr.exit_reason == "infra_error":
            raise InfraError(f"predict: {pr.stderr_tail[-300:]}")
        if pred is None:
            return {**rec, "passes": False, "breach": f"predict {pr.exit_reason}", "stderr": pr.stderr_tail[-500:],
                    **pr.extra}
        try:
            pred = risk.check_proba(pred, X_priv.shape[0], P.shape[1])
        except risk.InvalidPrediction as e:
            return {**rec, "passes": False, "breach": f"predict invalid_output: {e}"}
        diff = float(np.max(np.abs(pred - host_F)))
        return {**rec, "passes": True, "max_abs_diff": diff, "matches_host": diff <= REPLAY_TOL,
                "risk_sandbox": float(risk.exact_log_loss_rows(P, pred).mean())}
    finally:
        sb.cleanup(wd)


def finalize(dataset: str, units: list[dict], raw: Path, train: Rows, ev: Rows, test: Rows, k: int, fit_seed: int,
             image: str | None, ident: dict, heartbeat=None) -> dict:
    """Refit each entry's best, re-score it on the test pool, choose R_ref (replaying candidates), pair it with the
    starter: ``refhpo.finalize`` with the real data's record (module docstring)."""
    from harness.sandbox import MAX_MODEL_BYTES, docker_healthy

    beat = heartbeat or (lambda extra: None)
    if image is not None and not docker_healthy():
        raise InfraError("the Docker engine does not answer")  # before the re-scoring, not after
    P_eval, X_priv, P_priv = onehot(ev.y, k), test.X, onehot(test.y, k)
    limits = replay_limits(len(X_priv)) if image is not None else None

    def score(entry: str, params: dict, model=None) -> dict:
        model = model if model is not None else build(entry, params, fit_seed).fit(train.X, train.y)
        ll, err, pred_s = exact_rows(model, X_priv, P_priv)
        r, se = risk.mean_and_se(ll)
        return {"risk": r, "se": se, "error": float(err.mean()), "predict_test_s": round(pred_s, 2), "model": model}

    entries = []
    for u in units:
        if u["best_params"] is None:
            entries.append({"entry": u["entry"], "ok": False, "n_failed": u["n_failed"]})
            continue
        beat({"entry": u["entry"], "step": "re-score"})
        try:  # one entry's failure on the test pool never fails the pair
            model = build(u["entry"], u["best_params"], fit_seed).fit(train.X, train.y)
            ll_eval, _, _ = exact_rows(model, ev.X, P_eval)
            s = score(u["entry"], u["best_params"], model)
            e = {"entry": u["entry"], "ok": True, "best_n": u["best_n"], "risk_eval": u["best_risk"],
                 "refit_diff": abs(float(ll_eval.mean()) - u["best_risk"]),
                 **{x: s[x] for x in ("risk", "se", "error", "predict_test_s")}}
            if u.get("first100_n") is not None and u["first100_n"] != u["best_n"]:
                e["risk_first100"] = score(u["entry"], u["first100_params"])["risk"]
            elif u.get("first100_n") is not None:
                e["risk_first100"] = s["risk"]
        except Exception as ex:
            e = {"entry": u["entry"], "ok": False, "failure": f"host test-pool re-score: {type(ex).__name__}: "
                                                             f"{str(ex)[:200]}"}
        entries.append(e)

    # candidates: each entry's best; a breach brings that entry's next trials (by ref-eval risk) into the pool
    trial_logs = {u["entry"]: sorted((t for t in _jsonl(raw / f"trials-{u['entry'].replace(':', '_')}.jsonl")
                                      if t.get("ok")), key=lambda t: t["risk"]) for u in units}
    pool = [{"entry": e["entry"], "params": next(u for u in units if u["entry"] == e["entry"])["best_params"],
             "rank_in_entry": 0, "risk": e["risk"], "se": e["se"], "error": e["error"]} for e in entries if e["ok"]]
    replays, skipped, chosen, seen = [], [], None, set()

    def bring_next(entry: str, rank: int) -> None:
        """Add the entry's next trial by ref-eval risk that is not a known breach or a repeat."""
        log = trial_logs.get(entry, [])
        for r in range(rank + 1, len(log)):
            t = log[r]
            sig = (entry, json.dumps(t["params"], sort_keys=True))
            if sig in seen:
                continue
            if t.get("bytes", 0) > MAX_MODEL_BYTES:  # over the sandbox's model-size limit: a known breach
                seen.add(sig)
                skipped.append({"entry": entry, "rank_in_entry": r, "breach": "model size (host check)"})
                continue
            try:
                sc = score(entry, t["params"])
            except Exception as ex:
                seen.add(sig)
                skipped.append({"entry": entry, "rank_in_entry": r, "breach": f"host test-pool re-score: "
                                                                             f"{type(ex).__name__}"})
                continue
            pool.append({"entry": entry, "params": t["params"], "rank_in_entry": r, "risk": sc["risk"],
                         "se": sc["se"], "error": sc["error"]})
            return

    if image is None:  # replay switched off: the lowest risk wins
        chosen = min(pool, key=lambda c: c["risk"]) if pool else None
    else:
        while pool:
            if len(replays) >= refhpo.SAFETY_CAP:
                raise InfraError(f"replay safety cap ({refhpo.SAFETY_CAP}) reached without a passing candidate; "
                                 "needs a decision")
            cand = min(pool, key=lambda c: c["risk"])
            pool.remove(cand)
            seen.add((cand["entry"], json.dumps(cand["params"], sort_keys=True)))
            beat({"entry": cand["entry"], "step": f"replay {len(replays) + 1}"})
            model = build(cand["entry"], cand["params"], fit_seed).fit(train.X, train.y)
            rec = replay_in_sandbox(cand["entry"], cand["params"], fit_seed, train, X_priv,
                                    predict(model, X_priv, k), P_priv, image, limits)
            replays.append({**rec, "rank_in_entry": cand["rank_in_entry"], "risk_host": cand["risk"]})
            if rec["passes"]:
                chosen = cand
                break
            bring_next(cand["entry"], cand["rank_in_entry"])
    beat({"entry": None, "step": "starter"})
    st = starter(fit_seed).fit(train.X, train.y)
    ll_start, err_start, _ = exact_rows(st, X_priv, P_priv)
    t_start, t_start_se = risk.mean_and_se(ll_start)
    ok_entries = [e for e in entries if e["ok"]]
    out = {"pair": pair_id(dataset), "namespace": NAMESPACE, "dataset": dataset, "draw": DRAW, **ident,
           "n_train": int(len(train.y)), "n_eval": int(len(ev.y)), "n_test": int(len(test.y)),
           "starter": STARTER, "fit_seed": fit_seed, "entries": entries, "T_start": t_start,
           "T_start_se": t_start_se, "error_start": float(err_start.mean()), "replay": image is not None,
           "image_id": image, "replay_limits": None if limits is None else asdict(limits), "replays": replays,
           "skipped_known_breaches": skipped,
           "status": "ok" if chosen else "no candidate passed the sandbox limits",
           "code_hashes": sorted({u.get("code_hash") for u in units if u.get("code_hash")}),
           "real_code_hash": code_hash(),
           "selection": "lowest test-pool risk among entry bests; a limit breach brings that entry's next trials in",
           "eval_selected_entry": min(ok_entries, key=lambda e: e["risk_eval"])["entry"] if ok_entries else None,
           "eval_selected_risk": min(ok_entries, key=lambda e: e["risk_eval"])["risk"] if ok_entries else None}
    if chosen is not None:
        ll_ref, _, _ = exact_rows(build(chosen["entry"], chosen["params"], fit_seed).fit(train.X, train.y),
                                  X_priv, P_priv)
        diff = ll_start - ll_ref
        last = replays[-1] if replays else {}
        out.update(ref_entry=chosen["entry"], ref_rank_in_entry=chosen["rank_in_entry"], ref_params=chosen["params"],
                   R_ref=chosen["risk"], R_ref_se=chosen["se"], R_ref_error=chosen["error"],
                   R_ref_sandbox=last.get("risk_sandbox"), ref_matches_host=last.get("matches_host"),
                   headroom=float(diff.mean()), headroom_paired_se=float(diff.std(ddof=1) / np.sqrt(diff.size)))
        np.savez_compressed(raw / "rows.npz", starter=ll_start.astype(np.float32), ref=ll_ref.astype(np.float32))
    return out


def _spec(prep: Prepared, dr, key: bytes, trials: int, names: list[str], missing: str, n_eval: int,
          n_test: int) -> dict:
    return {"namespace": NAMESPACE, "dataset": prep.name, "draw": DRAW, "target_option": prep.target_option,
            "data_hash": prep.data_hash, "draw_fingerprint": dr.fingerprint(), "key_fingerprint": fingerprint(key),
            "trials": trials, "n_train": dr.n_train, "eval_rows": n_eval, "test_rows": n_test,
            "entries": sorted(names), "starter": STARTER, "missing": missing}


def run_pair(prep: Prepared, key: bytes, raw_root: Path, *, trials: int = refhpo.TRIALS,
             entries: list[str] | None = None, missing: str = DEFAULT_MISSING, image: str | None = None,
             deadline: float = float("inf"), heartbeat=None, expected_data_hash: str | None = None,
             ds: RealDataset | None = None, n_train: int = N_TRAIN, min_test: int = MIN_TEST) -> dict | None:
    """Run the missing units of the dataset's pair, then finalise it (replaying in the sandbox when ``image`` is given).

    Returns the pair record; None if the deadline passed; {"pending": reason} if the units are done but Docker failed
    (a later run finalises the pair). Raises ``MissingValues`` before any unit if the rows hold a missing value under
    ``missing="none"``."""
    if missing not in MISSING:
        raise ValueError(f"missing must be one of {MISSING}, not {missing!r}")
    if expected_data_hash is not None and prep.data_hash != expected_data_hash:
        raise ValueError(f"{prep.name}: data_hash {prep.data_hash[:16]} is not the G0 check's "
                         f"{expected_data_hash[:16]}; these are not the data PREREG §5.11 cites (stop and ask)")
    raw = raw_root / pair_id(prep.name)
    raw.mkdir(parents=True, exist_ok=True)
    names = entries or list(library())
    dr, train, ev, test = reference_rows(key, prep, n_train=n_train, min_test=min_test)
    spec = _spec(prep, dr, key, trials, names, missing, len(ev.y), len(test.y))
    if (raw / "spec.json").exists():
        old = json.loads((raw / "spec.json").read_text(encoding="utf-8"))
        if old != spec:
            raise SpecMismatch(f"{raw.name} was started with other settings: {old} vs {spec}")
    else:
        _write_json(raw / "spec.json", spec)
    if (raw / "pair.json").exists():
        return json.loads((raw / "pair.json").read_text(encoding="utf-8"))
    missing_rows = {"train": _missing(train), "eval": _missing(ev), "test": _missing(test)}
    if missing == "none" and any(missing_rows.values()):
        raise MissingValues(f"{prep.name}: rows with a missing value (train, eval, test pool) {missing_rows}, which the "
                            "starter and most of the library cannot fit or score; this needs the researcher's decision "
                            f"(--missing one of {FILLS})")
    filled = 0
    if missing in FILLS:
        (train, ev, test), filled = fill_missing(train, ev, test, kinds=prep.feature_kinds
                                                 if missing == "train_mean_mode" else None)
    k = len(prep.class_names)
    P_eval = onehot(ev.y, k)
    tpe_seed, fit_seed = seed(key, prep.name, "ref-tpe"), seed(key, prep.name, "ref-fit")
    units = {u["entry"]: u for u in _jsonl(raw / "units.jsonl")}
    for name in names:
        if name in units:
            continue
        if time.perf_counter() > deadline:
            return None
        if heartbeat:
            heartbeat({"pair": raw.name, "entry": name, "trial": 0})
        unit, log = run_unit(name, train, ev.X, P_eval, trials, tpe_seed, fit_seed,
                             heartbeat=(lambda extra: heartbeat({"pair": raw.name, **extra})) if heartbeat else None)
        _write_text(raw / f"trials-{name.replace(':', '_')}.jsonl", "\n".join(json.dumps(r) for r in log) + "\n")
        _append(raw / "units.jsonl", unit)  # the unit counts as done only after its trials are on disk
        units[name] = unit
    if time.perf_counter() > deadline:
        return None
    ident = {"target_option": prep.target_option, "data_hash": prep.data_hash, "draw_fingerprint": dr.fingerprint(),
             "rows_dedup": prep.n_rows, "class_names": list(prep.class_names), "missing": missing,
             "missing_rows": missing_rows, "filled_cells": filled}
    if ds is not None:
        ident.update(openml_id=ds.openml_id, version=ds.version, md5=ds.md5)
    t0 = time.perf_counter()
    try:
        rec = finalize(prep.name, [units[n] for n in names], raw, train, ev, test, k, fit_seed, image, ident,
                       heartbeat=(lambda extra: heartbeat({"pair": raw.name, **extra})) if heartbeat else None)
    except InfraError as e:
        return {"pending": f"docker: {str(e)[:200]}"}
    rec.update(trials=trials, unit_seconds=round(sum(units[n].get("seconds", 0.0) for n in names), 1),
               finalize_seconds=round(time.perf_counter() - t0, 1), finished_utc=datetime.now(timezone.utc).isoformat())
    _write_json(raw / "pair.json", rec)
    return rec


def _rel(path: Path) -> str:
    """A repository-relative path for the record; a path outside the repository (a test's) as it is."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _git_state() -> dict:
    """The tree's state by the runner's rule (``harness.gitstate.git_state``; changes under results/ do not count), with
    the committed G0 check as a run input: it must be tracked and unchanged."""
    from harness.gitstate import git_state

    return git_state(REPO_ROOT, run_inputs=(G0_CHECK,))


def g0_sha256(path: Path = G0_CHECK) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


GIT_FIELDS = ("git_commit", "git_dirty_tracked", "git_untracked_code")


def _lock(raw: Path, owner: dict) -> bool:
    """Take the pair's lock unless a live process holds it: ``refhpo._lock`` with the owner written through the
    O_EXCL handle that creates the file, and an empty or unreadable lock younger than ``LOCK_GRACE_SECONDS`` held
    (being written), not stale. An older one, or one whose recorded process is gone, is taken over."""
    from bottomless.detach import alive

    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "lock.json"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    except FileExistsError:
        try:
            before = path.read_bytes()
        except OSError:
            before = None
        try:
            if before is None:
                raise OSError("unreadable")
            held = json.loads(before.decode("utf-8"))
            live = held.get("pid") != owner["pid"] and "pid" in held and "created" in held and alive(held)
        except (OSError, ValueError):  # empty or damaged: held while young, stale once old
            try:
                live = time.time() - path.stat().st_mtime < LOCK_GRACE_SECONDS
            except OSError:
                live = True  # cannot tell: leave the pair to its holder
        if live:
            return False
        # alive() can take seconds (PowerShell on Windows, longer than TAKEOVER_SETTLE_SECONDS), and another taker may
        # have replaced the stale lock meanwhile: take over only the lock that was judged stale, so the window between
        # the last read and the replace is short against the settle time (the review of 2026-10-28)
        try:
            if path.read_bytes() != before:
                return False
        except OSError:
            return False
        _replace_owner(path, owner)  # a stale lock: take it over, then make sure no other taker overwrote it
        time.sleep(TAKEOVER_SETTLE_SECONDS)
        try:
            return json.loads(path.read_text(encoding="utf-8")) == owner
        except (OSError, ValueError):
            return False
    with os.fdopen(fd, "wb") as f:
        f.write(json.dumps(owner).encode())
        f.flush()
        os.fsync(f.fileno())
    return True


def _replace_owner(path: Path, owner: dict) -> None:
    """Write the owner over a stale lock in one replace, through a file of this process's own (two takers never share
    a temporary file)."""
    tmp = path.with_name(f"{path.name}.{owner['pid']}.tmp")
    with tmp.open("wb") as f:
        f.write(json.dumps(owner).encode())
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the lock open for a moment
            if attempt == 4:
                raise
            time.sleep(0.2)


def _status(out: Path, raw_root: Path) -> None:
    pairs = [p for f in sorted(out.glob("pairs-*.jsonl")) for p in _jsonl(f)] if out.exists() else []
    print(json.dumps({"pairs_done": len({p["pair"] for p in pairs}), "no_ref": sum(p.get("R_ref") is None for p in pairs),
                      "datasets_done": sorted({p["dataset"] for p in pairs})}))
    now = datetime.now(timezone.utc)
    for w in sorted(raw_root.glob("worker-*.json")) if raw_root.exists() else []:
        rec = json.loads(w.read_text(encoding="utf-8"))
        age = (now - datetime.fromisoformat(rec["updated_utc"])).total_seconds()
        print(json.dumps({k: rec.get(k) for k in ("worker", "pair", "entry", "trial", "step", "pairs_done",
                                                   "exit_reason", "failed", "pending", "needs_decision")}
                         | {"updated_seconds_ago": round(age)}))


def main() -> None:
    from .download import load_table

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--datasets", default=",".join(PRIMARY), help="comma-separated pinned names (default: the six)")
    ap.add_argument("--missing", choices=MISSING, default=DEFAULT_MISSING,
                    help="missing values: none (stop on them), train_mean or train_mean_mode (the researcher's "
                         "decision; see the module docstring)")
    ap.add_argument("--trials", type=int, default=refhpo.TRIALS)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="start no new unit or finalisation after this many minutes, to fit one N100 pause; the same "
                         "command resumes at the next (0: no limit)")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=None, help="the datasets' cache (default data/real)")
    ap.add_argument("--download", action="store_true", help="download a dataset that is not cached (default: refuse)")
    a = ap.parse_args()
    out, raw_root = OUT_ROOT / a.run_id, RAW_ROOT / a.run_id
    if a.command == "status":
        _status(out, raw_root)
        return
    names = a.datasets.split(",")
    unknown = [n for n in names if n not in DATASETS]
    if unknown or len(set(names)) != len(names):
        raise SystemExit(f"--datasets must name distinct pinned datasets; unknown: {unknown}")
    if not 0 <= a.worker < a.workers or a.workers > 3:
        raise SystemExit("--worker must be in 0..workers-1, and at most 3 workers run at once on the N100")
    from harness.gitstate import GitStateError
    try:
        gs = _git_state()
    except GitStateError as e:
        raise SystemExit(f"git could not report the tree's state ({e}); refusing to start") from None
    if gs["git_dirty_tracked"] or gs["git_untracked_code"]:  # before partition.json and meta.json exist
        raise SystemExit(f"the tree is not clean (harness.gitstate): {gs['dirty_reasons'][:5]} changed outside results/, "
                         f"{gs['untracked_code'][:5]} untracked code; commit or remove them, then start again")
    git = {k: gs[k] for k in GIT_FIELDS}
    key = load_master_key()
    if fingerprint(key) != MASTER_KEY_FINGERPRINT:
        raise SystemExit("the master key does not match the recorded fingerprint; stop and ask the researcher")
    img = None if a.no_replay else refhpo.image_id()
    if not a.no_replay and img is None:
        raise SystemExit("the sandbox image is not available (is Docker running?); refusing to start with replay on")
    from harness.config import APPROVED_IMAGE_ID
    if img is not None and img != APPROVED_IMAGE_ID:
        raise SystemExit(f"the sandbox image is {img[:19]}, not the agents' approved {APPROVED_IMAGE_ID[:19]}; "
                         "refusing to replay on another image")
    g0, g0_sha = g0_data_hashes(), g0_sha256()
    out.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    targets = {n: DATASETS[n].default_target for n in names}
    part = {"datasets": names, "targets": targets, "workers": a.workers, "trials": a.trials, "replay": not a.no_replay,
            "missing": a.missing}
    part_path = out / "partition.json"
    if part_path.exists():
        if json.loads(part_path.read_text(encoding="utf-8")) != part:
            raise SystemExit(f"{part_path} records a different partition; use a new run id or the same arguments")
    else:
        _write_json(part_path, part)
    from harness.config import DEFAULTS
    from harness.sandbox import Limits
    meta_path = out / "meta.json"
    if not meta_path.exists():
        _write_json(meta_path, {
            "experiment": EXPERIMENT, "run_id": a.run_id, "milestone": "before M3 (PREREG §5.11)",
            "python": platform.python_version(), "packages": {p: version(p) for p in PACKAGES},
            "real_version": REAL_VERSION, "key_fingerprint": fingerprint(key), "image_id": img, **git,
            "prereg_sha256": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
            "namespace": NAMESPACE, "seed_label": NAMESPACES[NAMESPACE], "draw": DRAW, "n_train": N_TRAIN,
            "ref_eval": "the reference draw's val then val2 rows", "scored_rows": "the reference draw's whole test pool",
            "starter": STARTER, "missing": a.missing, "trials": a.trials, "predict_chunk": refhpo.PREDICT_CHUNK,
            "replay_tol": refhpo.REPLAY_TOL, "safety_cap": refhpo.SAFETY_CAP, "code_hash": code_hash(),
            "refhpo_code_hash": refhpo.code_hash(),
            "replay_limits": {"limits": {k: v for k, v in asdict(Limits()).items() if k != "predict_seconds"},
                              "predict_time": DEFAULTS["predict_time"],
                              "predict_seconds": "harness.rules.predict_timeout_s(test-pool rows, "
                                                 "**harness.config.DEFAULTS['predict_time']), per pair (PREREG §5.4)"},
            "library": sorted(library()),
            "datasets": {n: {"openml_id": DATASETS[n].openml_id, "version": DATASETS[n].version,
                             "md5": DATASETS[n].md5, "target_option": targets[n], "g0_data_hash": g0.get(n)}
                         for n in names},
            "g0_check": {"path": _rel(G0_CHECK), "sha256": g0_sha},
            "model_requested": None, "model_returned": None, "reasoning_effort": None, "tokens": 0, "cost_usd": 0.0,
            "raw_log": _rel(raw_root)})
    else:  # a resume or a later worker: refuse at the start what the freeze refuses at the end (the review of 2026-10-28)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        now = {"commit": git["git_commit"], "PREREG": hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest(),
               "G0 check": g0_sha}
        then = {"commit": meta.get("git_commit"), "PREREG": meta.get("prereg_sha256"),
                "G0 check": (meta.get("g0_check") or {}).get("sha256")}
        moved = [k for k in now if now[k] != then[k]]
        if moved:
            raise SystemExit(f"run {a.run_id} was started at another {', '.join(moved)} than this checkout's: the "
                             "freeze takes one commit per run, so run it at meta.json's commit or use a new run id")
    mine = sorted(names, key=lambda n: ORDER.index(n) if n in ORDER else len(ORDER))  # shared; locks keep them apart
    session = {"run_id": a.run_id, "worker": a.worker, "workers": a.workers, "datasets": mine, "trials": a.trials,
               "missing": a.missing, "max_minutes": a.max_minutes, "image_id": img, **git, "code_hash": code_hash(),
               "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
               "stale_workdirs_removed": refhpo._clean_stale_workdirs()}
    from bottomless.detach import _creation
    owner = {"pid": os.getpid(), "created": _creation(os.getpid()), "worker": a.worker}
    if owner["created"] is None:
        raise SystemExit("cannot read this process's creation time; refusing to start (pair locks rely on it)")
    sessions_path = out / f"sessions-w{a.worker}.jsonl"
    _append(sessions_path, session)
    status_path = raw_root / f"worker-{a.worker}.json"
    pairs_path = out / f"pairs-w{a.worker}.jsonl"
    done = {d.name for d in raw_root.glob(f"{NAMESPACE}-*") if (d / "pair.json").exists()}
    recorded = {p["pair"] for f in out.glob("pairs-*.jsonl") for p in _jsonl(f)}
    for pid in sorted(done - recorded):  # finished, but its worker stopped before recording it
        if pid in {pair_id(n) for n in names}:
            _append(pairs_path, json.loads((raw_root / pid / "pair.json").read_text(encoding="utf-8")))
    state = {"pair": None, "entry": None, "failed": [], "pending": [], "needs_decision": [], "skipped_locked": []}

    def heartbeat(extra: dict) -> None:
        state.update(extra)
        rec = {**session, **state, "pairs_done": len(done), "updated_utc": datetime.now(timezone.utc).isoformat()}
        for _ in range(5):
            try:
                _write_json(status_path, rec)
                return
            except PermissionError:
                time.sleep(0.5)

    deadline = time.perf_counter() + 60 * a.max_minutes if a.max_minutes > 0 else float("inf")
    exit_reason = "completed"
    try:
        with threadpool_limits(limits=1):
            for name in mine:
                pid = pair_id(name)
                if pid in done:
                    continue
                try:
                    if (raw_root / pid / "pair.json").exists():  # finished by another worker, which may still hold it
                        done.add(pid)
                        continue
                    if not _lock(raw_root / pid, owner):
                        state["skipped_locked"].append(pid)
                        continue
                    if (raw_root / pid / "pair.json").exists():  # finished by another worker since the check above
                        done.add(pid)
                        continue
                    heartbeat({"pair": pid, "entry": None, "step": "load"})
                    ds = DATASETS[name]
                    prep = prepare(load_table(ds, a.cache_dir, download=a.download), ds.rule(targets[name]),
                                   targets[name])
                    rec = run_pair(prep, key, raw_root, trials=a.trials, missing=a.missing, image=img,
                                   deadline=deadline, heartbeat=heartbeat, expected_data_hash=g0.get(name), ds=ds)
                    del prep
                except MissingValues as e:
                    state["needs_decision"].append({"pair": pid, "reason": str(e)[:500]})
                    _append(sessions_path, {"pid": os.getpid(), "pair": pid, "needs_decision": str(e)[:500]})
                    continue
                except Exception as e:  # one pair's failure never stops the others
                    state["failed"].append(pid)
                    _append(sessions_path, {"pid": os.getpid(), "pair": pid, "error": f"{type(e).__name__}: {e}"[:500],
                                            "traceback": traceback.format_exc()[-3000:]})
                    continue
                if rec is None:
                    exit_reason = "time limit"
                    break
                if "pending" in rec:
                    state["pending"].append({"pair": pid, "reason": rec["pending"]})
                    continue
                _append(pairs_path, rec)
                done.add(pid)
        finished = [p for p in state["skipped_locked"] if (raw_root / p / "pair.json").exists()]
        done.update(finished)  # held by another worker when passed, finished by it since: done, not held
        state["skipped_locked"] = [p for p in state["skipped_locked"] if p not in finished]
        if exit_reason == "completed" and any(state[x] for x in ("pending", "failed", "needs_decision",
                                                                 "skipped_locked")):
            exit_reason = (f"{len(state['pending'])} pending, {len(state['failed'])} failed, "
                           f"{len(state['needs_decision'])} need a decision, "
                           f"{len(state['skipped_locked'])} held by another worker")
    except BaseException as e:
        exit_reason = f"stopped: {type(e).__name__}"
        raise
    finally:
        heartbeat({"pair": None, "entry": None, "exit_reason": exit_reason})
        _append(sessions_path, {"pid": os.getpid(), "worker": a.worker, "exit_reason": exit_reason,
                                "failed": state["failed"], "pending": state["pending"],
                                "needs_decision": state["needs_decision"], "skipped_locked": state["skipped_locked"],
                                "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
