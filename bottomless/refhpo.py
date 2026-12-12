"""Achievable reference R_ref per (namespace, instance, draw) (PLAN §5.1; the researcher's decisions of 2026-10-04).

For one pair (namespace, instance, draw d):
1. Library: the 9 TPE-tuned recipes of ``bottomless.tuning`` (TRIALS trials each) and the 24 fixed admission-grid
   members (``bottomless.references``: the pre-screen grid, the single-family extras and the combined recipes; the
   grid includes the fixed stack, so it is not added twice). Every model is fitted on the draw's 3,000 training
   rows (``bottomless.draws``): the rows the agent gets. Seeds come from the pair's own streams.
2. Every trial is scored exactly on the pair's 20,000 ref-eval inputs with the oracle's P(y|x) (log-loss selects;
   the exact error is logged) and logged with its parameters, fit and predict seconds and pickled size. A trial
   whose fit or prediction fails is logged as failed.
3. Each entry's best trial is refitted with the same parameters and seed (its 20,000-row risk must equal the
   logged one; a mismatch is flagged) and re-scored on the instance's fixed 10^6 private rows (P from
   ``bottomless.pcache``). For a TPE entry whose best came after trial 100, the first-100 best is re-scored too
   (the 100-vs-200 diagnostic).
4. R_ref is the lowest 10^6 risk among the candidates that pass a replay in the real sandbox: train, then predict
   the 10^6 private rows under the agents' limits (``harness.sandbox.Limits``), on the image pinned by its ID at
   session start. Candidates start as each entry's best. If a candidate breaks a limit (timeout, crash, memory,
   model size, invalid output), its entry's next trials by 20,000-row risk join the pool, re-scored on 10^6, so
   "the next-best trial that passes" wins (researcher, 2026-10-04). Trials whose pickled model is over the
   sandbox's size limit are known breaches and are skipped without a replay; repeated parameter sets are replayed
   once. A replay whose predictions differ from the host's beyond REPLAY_TOL still counts as passing; the
   difference and the sandbox risk are recorded (R_ref_sandbox). A Docker failure is never treated as a breach:
   the pair stays pending and is finalised by a later run. If SAFETY_CAP replays pass without a pass, the pair is
   left pending as "needs a decision", never finalised without a reference.
5. R_ref is reported with its Monte Carlo SE and paired with the logistic starter on the same rows. Picking the
   lowest of about 33 risks on the rows it is reported on biases it slightly low; the entry chosen on the 20,000
   ref-eval rows and its 10^6 risk are reported alongside.

Each (pair, entry) study is one unit; a pair's settings are fixed in its spec.json and a resume under different
settings is refused. A pair is finalised once all its units exist; a lock file keeps two workers off one pair. A
study is deterministic given its seeds, so an interrupted unit is rerun from its start. Everything runs
single-threaded. Raw trials, per-row losses and the ref-eval P stay in results/raw/ref-hpo/<run_id>/ (gitignored);
the committed record is results/ref-hpo/<run_id>/ (meta.json, pairs-<ns>-w<k>.jsonl, sessions-<ns>-w<k>.jsonl).

    uv run python -m bottomless.refhpo run --run-id ref-hpo-YYYYMMDD --namespace main --draws 0-9 \
        [--instances pool-000,...] [--trials 200] [--worker 0 --workers 3] [--max-minutes 0] [--no-replay]
    uv run python -m bottomless.refhpo status --run-id ref-hpo-YYYYMMDD
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pickle
import platform
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import optuna
from threadpoolctl import threadpool_limits

from . import draws, pcache, risk
from .oracle import checked_class_probs
from .scm import Instance, Sample
from .seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT, fingerprint, load_master_key

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRIALS = 200
PREDICT_CHUNK = 100_000
SAFETY_CAP = 60  # replays per pair; reaching it leaves the pair pending for a decision, never final
REPLAY_TOL = 1e-6  # max |sandbox - host| probability recorded as a match
HEARTBEAT_EVERY = 10  # trials
STALE_WORKDIR_SECONDS = 2 * 3600
PACKAGES = ("numpy", "scipy", "scikit-learn", "lightgbm", "optuna")
TRAIN_TEMPLATE = '''import base64
import pickle

from sklearn.base import clone

_EST = pickle.loads(base64.b64decode({blob!r}))


def fit(X, y, seed):
    return clone(_EST).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
'''


class InfraError(RuntimeError):
    """Docker (not the model) failed during a replay: the pair stays pending."""


class SpecMismatch(RuntimeError):
    """A pair's saved settings differ from this run's: refuse to mix them."""


def library() -> dict[str, tuple[str, object]]:
    """Entry name -> ("tpe", builder(trial, seed)) or ("fixed", factory(seed))."""
    from .references import combined_library_v3, prescreen_library, single_family_extras_v3
    from .tuning import FIXED_RECIPES, RECIPES

    lib: dict[str, tuple[str, object]] = {f"tpe:{r}": ("tpe", RECIPES[r]) for r in RECIPES if r not in FIXED_RECIPES}
    grid = {**prescreen_library(), **single_family_extras_v3(), **combined_library_v3()}
    lib.update({f"grid:{k}": ("fixed", f) for k, f in grid.items()})
    return lib


def build(entry: str, params: dict, seed: int):
    kind, maker = library()[entry]
    return maker(optuna.trial.FixedTrial(params), seed) if kind == "tpe" else maker(seed)


def predict(model, X: np.ndarray, k: int) -> np.ndarray:
    return np.vstack([risk.check_proba(model.predict_proba(X[s:s + PREDICT_CHUNK]), len(X[s:s + PREDICT_CHUNK]), k)
                      for s in range(0, len(X), PREDICT_CHUNK)])


def exact_rows(model, X: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-row exact log-loss and error, and predict seconds."""
    t0 = time.perf_counter()
    F = predict(model, X, P.shape[1])
    sec = time.perf_counter() - t0
    return risk.exact_log_loss_rows(P, F), risk.exact_error_rows(P, F), sec


def _append(path: Path, rec: dict) -> None:
    """Append one JSON line durably; a torn tail from an earlier crash is cut back to the last newline first."""
    with path.open("ab") as f:
        size = f.seek(0, os.SEEK_END)
        if size:
            with path.open("rb") as r:
                data = r.read()
            if not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
                f.seek(0, os.SEEK_END)
        f.write((json.dumps(rec) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())


def _jsonl(path: Path) -> list[dict]:
    """Records of a JSONL file; a torn last line (a crash mid-append) is skipped, never fatal."""
    if not path.exists():
        return []
    out = []
    lines = [x for x in path.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
    return out


def _write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_json(path: Path, rec: dict) -> None:
    _write_text(path, json.dumps(rec))


def code_hash() -> str:
    """Hash of the code that defines the reference: units made by different code are flagged, not mixed silently."""
    h = hashlib.sha256()
    for name in ("tuning.py", "references.py", "refhpo.py", "draws.py", "risk.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def pair_id(namespace: str, iid: str, d: int) -> str:
    return f"{namespace}-{iid}-d{d}"


def run_unit(entry: str, train: Sample, X_eval: np.ndarray, P_eval: np.ndarray, trials: int, tpe_seed: int,
             fit_seed: int, heartbeat=None) -> tuple[dict, list[dict]]:
    """One library entry's study on one pair: the unit record and its per-trial log."""
    kind, maker = library()[entry]
    log: list[dict] = []

    def evaluate(model_fn, params) -> float:
        rec = {"n": len(log), "params": params}
        try:
            t0 = time.perf_counter()
            model = model_fn().fit(train.X, train.y)
            rec["fit_s"] = round(time.perf_counter() - t0, 4)
            ll, err, pred_s = exact_rows(model, X_eval, P_eval)
            rec.update(risk=float(ll.mean()), error=float(err.mean()), pred_s=round(pred_s, 4),
                       bytes=len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)), ok=True)
        except Exception as e:  # a failed trial is logged, never fatal to the study
            rec.update(ok=False, failure=f"{type(e).__name__}: {str(e)[:200]}")
        log.append(rec)
        if heartbeat and len(log) % HEARTBEAT_EVERY == 0:
            heartbeat({"entry": entry, "trial": len(log)})
        return rec["risk"] if rec.get("ok") else float("inf")

    def objective(t: optuna.Trial) -> float:
        maker(t, fit_seed)  # registers this trial's parameter suggestions
        params = dict(t.params)
        # fit exactly what build(entry, params, seed) rebuilds at the refit
        return evaluate(lambda: maker(optuna.trial.FixedTrial(params), fit_seed), params)

    t_start = time.perf_counter()
    if kind == "fixed":
        evaluate(lambda: maker(fit_seed), {})
    else:
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=tpe_seed))
        study.optimize(objective, n_trials=trials)
    ok = [r for r in log if r.get("ok")]
    best = min(ok, key=lambda r: r["risk"]) if ok else None
    first100 = [r for r in ok if r["n"] < 100]
    b100 = min(first100, key=lambda r: r["risk"]) if first100 else None
    unit = {"entry": entry, "kind": kind, "trials": trials if kind == "tpe" else 1, "n_trials": len(log),
            "n_failed": len(log) - len(ok), "best_n": best["n"] if best else None,
            "best_params": best["params"] if best else None, "best_risk": best["risk"] if best else None,
            "best_error": best["error"] if best else None,
            "first100_n": b100["n"] if b100 else None, "first100_params": b100["params"] if b100 else None,
            "first100_risk": b100["risk"] if b100 else None, "seconds": round(time.perf_counter() - t_start, 2),
            "code_hash": code_hash()}
    return unit, log


def replay_in_sandbox(entry: str, params: dict, fit_seed: int, train: Sample, X_priv: np.ndarray, host_F: np.ndarray,
                      P: np.ndarray, image: str) -> dict:
    """Train and predict the private rows in the real sandbox under the agents' limits.

    Returns {"passes": bool, ...}: False only if the model breaks a limit or fails inside its container. Raises
    InfraError when Docker itself fails."""
    from harness.sandbox import Sandbox, docker_healthy

    if not docker_healthy():
        raise InfraError("the Docker engine does not answer")
    est = build(entry, params, fit_seed)
    blob = base64.b64encode(pickle.dumps(est, protocol=pickle.HIGHEST_PROTOCOL)).decode()
    sb = Sandbox(image=image)
    wd = sb.new_workdir()
    rec = {"entry": entry, "params": params, "image_id": image}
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


def image_id() -> str | None:
    from harness.sandbox import IMAGE
    try:
        p = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE], capture_output=True, text=True,
                           timeout=60)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return p.stdout.strip() or None


def finalize(inst: Instance, namespace: str, d: int, units: list[dict], raw: Path, train: Sample, X_eval, P_eval,
             X_priv: np.ndarray, P_priv: np.ndarray, priv_err: float, fit_seed: int, image: str | None,
             heartbeat=None) -> dict:
    """Refit each entry's best, re-score on the private rows, choose R_ref (replaying candidates), pair it."""
    from .references import starters
    from harness.sandbox import MAX_MODEL_BYTES, docker_healthy

    k = P_priv.shape[1]
    beat = heartbeat or (lambda extra: None)
    if image is not None and not docker_healthy():
        raise InfraError("the Docker engine does not answer")  # before an hour of re-scoring, not after

    def score(entry: str, params: dict, model=None) -> dict:
        model = model if model is not None else build(entry, params, fit_seed).fit(train.X, train.y)
        ll, err, pred_s = exact_rows(model, X_priv, P_priv)
        r, se = risk.mean_and_se(ll)
        return {"risk": r, "se": se, "error": float(err.mean()), "predict_1e6_s": round(pred_s, 2), "model": model}

    entries = []
    for u in units:
        if u["best_params"] is None:
            entries.append({"entry": u["entry"], "ok": False, "n_failed": u["n_failed"]})
            continue
        beat({"entry": u["entry"], "step": "re-score"})
        try:  # one entry's failure on the 10^6 rows never fails the pair
            model = build(u["entry"], u["best_params"], fit_seed).fit(train.X, train.y)
            ll_eval, _, _ = exact_rows(model, X_eval, P_eval)
            s = score(u["entry"], u["best_params"], model)
            e = {"entry": u["entry"], "ok": True, "best_n": u["best_n"], "risk_eval": u["best_risk"],
                 "refit_diff": abs(float(ll_eval.mean()) - u["best_risk"]),
                 **{x: s[x] for x in ("risk", "se", "error", "predict_1e6_s")}}
            if u.get("first100_n") is not None and u["first100_n"] != u["best_n"]:
                e["risk_first100"] = score(u["entry"], u["first100_params"])["risk"]
            elif u.get("first100_n") is not None:
                e["risk_first100"] = s["risk"]
        except Exception as ex:
            e = {"entry": u["entry"], "ok": False, "failure": f"host 10^6 re-score: {type(ex).__name__}: {str(ex)[:200]}"}
        entries.append(e)

    # candidates: each entry's best; a breach brings that entry's next trials (by 20k risk) into the pool
    trial_logs = {u["entry"]: sorted((t for t in _jsonl(raw / f"trials-{u['entry'].replace(':', '_')}.jsonl")
                                      if t.get("ok")), key=lambda t: t["risk"]) for u in units}
    pool = [{"entry": e["entry"], "params": next(u for u in units if u["entry"] == e["entry"])["best_params"],
             "rank_in_entry": 0, "risk": e["risk"], "se": e["se"], "error": e["error"]} for e in entries if e["ok"]]
    replays, skipped, chosen, seen = [], [], None, set()

    def bring_next(entry: str, rank: int) -> None:
        """Add the entry's next trial by 20k risk that is not a known breach or a repeat."""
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
                skipped.append({"entry": entry, "rank_in_entry": r, "breach": f"host 10^6 re-score: {type(ex).__name__}"})
                continue
            pool.append({"entry": entry, "params": t["params"], "rank_in_entry": r, "risk": sc["risk"],
                         "se": sc["se"], "error": sc["error"]})
            return

    if image is None:  # replay switched off: the lowest risk wins
        chosen = min(pool, key=lambda c: c["risk"]) if pool else None
    else:
        while pool:
            if len(replays) >= SAFETY_CAP:
                raise InfraError(f"replay safety cap ({SAFETY_CAP}) reached without a passing candidate; needs a decision")
            cand = min(pool, key=lambda c: c["risk"])
            pool.remove(cand)
            seen.add((cand["entry"], json.dumps(cand["params"], sort_keys=True)))
            beat({"entry": cand["entry"], "step": f"replay {len(replays) + 1}"})
            model = build(cand["entry"], cand["params"], fit_seed).fit(train.X, train.y)
            rec = replay_in_sandbox(cand["entry"], cand["params"], fit_seed, train, X_priv,
                                    predict(model, X_priv, k), P_priv, image)
            replays.append({**rec, "rank_in_entry": cand["rank_in_entry"], "risk_host": cand["risk"]})
            if rec["passes"]:
                chosen = cand
                break
            bring_next(cand["entry"], cand["rank_in_entry"])
    beat({"entry": None, "step": "starter"})
    starter = starters()["logistic"](fit_seed).fit(train.X, train.y)
    ll_start, err_start, _ = exact_rows(starter, X_priv, P_priv)
    t_start, t_start_se = risk.mean_and_se(ll_start)
    ok_entries = [e for e in entries if e["ok"]]
    out = {"pair": pair_id(namespace, inst.instance_id, d), "namespace": namespace, "instance_id": inst.instance_id,
           "draw": d, "card_hash": inst.card_hash(), "n_private": int(len(X_priv)), "priv_err_max": priv_err,
           "fit_seed": fit_seed, "entries": entries, "T_start": t_start, "T_start_se": t_start_se,
           "error_start": float(err_start.mean()), "replay": image is not None, "image_id": image,
           "replays": replays, "skipped_known_breaches": skipped,
           "status": "ok" if chosen else "no candidate passed the sandbox limits",
           "code_hashes": sorted({u.get("code_hash") for u in units if u.get("code_hash")}),
           "selection": "lowest 10^6 risk among entry bests; a limit breach brings that entry's next trials in",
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


def _spec(inst: Instance, key: bytes, namespace: str, d: int, trials: int, eval_rows: int, names: list[str]) -> dict:
    return {"namespace": namespace, "instance_id": inst.instance_id, "draw": d, "card_hash": inst.card_hash(),
            "key_fingerprint": fingerprint(key), "trials": trials, "eval_rows": eval_rows, "entries": sorted(names)}


def run_pair(inst: Instance, key: bytes, namespace: str, d: int, raw_root: Path, trials: int = TRIALS,
             private_loader=None, eval_rows: int = draws.REF_EVAL_ROWS, entries: list[str] | None = None,
             image: str | None = None, deadline: float = float("inf"), heartbeat=None) -> dict | None:
    """Run the missing units of one pair, then finalise it (replaying in the sandbox when ``image`` is given).

    Returns the pair record; None if the deadline passed; {"pending": reason} if the units are done but the P cache
    is not ready or Docker failed (a later run finalises the pair)."""
    raw = raw_root / pair_id(namespace, inst.instance_id, d)
    raw.mkdir(parents=True, exist_ok=True)
    names = entries or list(library())
    spec = _spec(inst, key, namespace, d, trials, eval_rows, names)
    if (raw / "spec.json").exists():
        old = json.loads((raw / "spec.json").read_text(encoding="utf-8"))
        if old != spec:
            raise SpecMismatch(f"{raw.name} was started with other settings: {old} vs {spec}")
    else:
        _write_json(raw / "spec.json", spec)
    if (raw / "pair.json").exists():
        return json.loads((raw / "pair.json").read_text(encoding="utf-8"))
    dr = draws.draw(inst, key, namespace, d)
    X_eval = draws.ref_eval_inputs(inst, key, namespace, d, rows=eval_rows)
    p_path = raw / "eval_P.npy"
    P_eval = np.load(p_path, allow_pickle=False) if p_path.exists() else None
    if P_eval is None or P_eval.shape != (eval_rows, inst.n_classes):
        P_eval, _ = checked_class_probs(inst, X_eval)
        tmp = raw / "eval_P.npy.tmp"
        with tmp.open("wb") as f:
            np.save(f, P_eval, allow_pickle=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p_path)
    tpe_seed = draws.seed(key, namespace, inst.instance_id, d, "ref-tpe")
    fit_seed = draws.seed(key, namespace, inst.instance_id, d, "ref-fit")
    units = {u["entry"]: u for u in _jsonl(raw / "units.jsonl")}
    for name in names:
        if name in units:
            continue
        if time.perf_counter() > deadline:
            return None
        if heartbeat:
            heartbeat({"pair": raw.name, "entry": name, "trial": 0})
        unit, log = run_unit(name, dr.train, X_eval, P_eval, trials, tpe_seed, fit_seed,
                             heartbeat=(lambda extra: heartbeat({"pair": raw.name, **extra})) if heartbeat else None)
        _write_text(raw / f"trials-{name.replace(':', '_')}.jsonl", "\n".join(json.dumps(r) for r in log) + "\n")
        _append(raw / "units.jsonl", unit)  # the unit counts as done only after its trials are on disk
        units[name] = unit
    if time.perf_counter() > deadline:
        return None
    try:
        X_priv, P_priv, err = (private_loader or (lambda i: pcache.load(i, key, "private")))(inst)
    except pcache.CacheMissing as e:
        return {"pending": f"P cache: {str(e)[:200]}"}
    try:
        rec = finalize(inst, namespace, d, [units[n] for n in names], raw, dr.train, X_eval, P_eval, X_priv, P_priv,
                       err, fit_seed, image, heartbeat=(lambda extra: heartbeat({"pair": raw.name, **extra}))
                       if heartbeat else None)
    except InfraError as e:
        return {"pending": f"docker: {str(e)[:200]}"}
    rec.update(trials=trials, eval_rows=eval_rows, finished_utc=datetime.now(timezone.utc).isoformat())
    _write_json(raw / "pair.json", rec)
    return rec


def _draw_list(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def _clean_stale_workdirs() -> int:
    """Remove sandbox work folders left by a killed worker (they can hold private inputs)."""
    from harness.sandbox import WORK_ROOT
    n = 0
    for d in WORK_ROOT.glob("*") if WORK_ROOT.exists() else []:
        try:
            if d.is_dir() and time.time() - d.stat().st_mtime > STALE_WORKDIR_SECONDS:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            pass
    return n


def _lock(raw: Path, owner: dict) -> bool:
    """Take the pair's lock unless a live process holds it."""
    from .detach import alive
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / "lock.json"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            held = json.loads(path.read_text(encoding="utf-8"))
            live = held.get("pid") != owner["pid"] and "pid" in held and "created" in held and alive(held)
        except (OSError, ValueError):
            live = False  # unreadable or damaged: stale
        if live:
            return False
        _write_json(path, owner)
        return True
    os.close(fd)
    _write_json(path, owner)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--namespace", choices=draws.NAMESPACES, default="main")
    ap.add_argument("--instances", default="", help="comma-separated ids (default: every card in instances/)")
    ap.add_argument("--draws", default="")
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop starting new units after this long (0: no limit)")
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args()
    ns = a.namespace
    out = REPO_ROOT / "results" / "ref-hpo" / a.run_id
    raw_root = REPO_ROOT / "results" / "raw" / "ref-hpo" / a.run_id
    if a.command == "status":
        pairs = [p for f in sorted(out.glob("pairs-*.jsonl")) for p in _jsonl(f)] if out.exists() else []
        print(json.dumps({"pairs_done": len(pairs), "no_ref": sum(p.get("R_ref") is None for p in pairs)}))
        now = datetime.now(timezone.utc)
        for w in sorted(raw_root.glob("worker-*.json")) if raw_root.exists() else []:
            rec = json.loads(w.read_text(encoding="utf-8"))
            age = (now - datetime.fromisoformat(rec["updated_utc"])).total_seconds()
            print(json.dumps({k: rec.get(k) for k in ("namespace", "worker", "pair", "entry", "trial", "step",
                                                       "pairs_done", "exit_reason", "failed", "pending")}
                             | {"updated_seconds_ago": round(age)}))
        return
    ids = a.instances.split(",") if a.instances else sorted(p.stem for p in (REPO_ROOT / "instances").glob("*.json"))
    dl = _draw_list(a.draws) if a.draws else list(range(draws.N_DRAWS[ns]))
    if any(not 0 <= d < draws.N_DRAWS[ns] for d in dl):
        raise SystemExit(f"draws for namespace {ns} must be in 0..{draws.N_DRAWS[ns] - 1}")
    key = load_master_key()
    if fingerprint(key) != MASTER_KEY_FINGERPRINT:
        raise SystemExit("the master key does not match the recorded fingerprint; stop and ask the researcher")
    img = None if a.no_replay else image_id()
    if not a.no_replay and img is None:
        raise SystemExit("the sandbox image is not available (is Docker running?); refusing to start with replay on")
    out.mkdir(parents=True, exist_ok=True)
    raw_root.mkdir(parents=True, exist_ok=True)
    part = {"instances": ids, "draws": dl, "workers": a.workers, "trials": a.trials, "replay": not a.no_replay}
    part_path = out / f"partition-{ns}.json"
    if part_path.exists():
        if json.loads(part_path.read_text(encoding="utf-8")) != part:
            raise SystemExit(f"{part_path} records a different partition; use a new run id or the same arguments")
    else:
        _write_json(part_path, part)
    from harness.sandbox import Limits
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    meta_path = out / "meta.json"
    if not meta_path.exists():
        _write_json(meta_path, {
            "experiment": "ref-hpo", "run_id": a.run_id, "python": platform.python_version(),
            "packages": {p: version(p) for p in PACKAGES}, "key_fingerprint": fingerprint(key),
            "image_id": img, "git_commit": git("rev-parse", "HEAD"), "ref_eval_rows": draws.REF_EVAL_ROWS,
            "predict_chunk": PREDICT_CHUNK, "replay_tol": REPLAY_TOL, "safety_cap": SAFETY_CAP,
            "code_hash": code_hash(), "limits": asdict(Limits()),
            "library": sorted(library()), "card_hashes": {i: Instance.from_card(json.loads(
                (REPO_ROOT / "instances" / f"{i}.json").read_text())).card_hash() for i in ids}})
    pairs = [(iid, d) for iid in ids for d in dl]
    mine = [p for i, p in enumerate(pairs) if i % a.workers == a.worker]
    session = {"run_id": a.run_id, "worker": a.worker, "workers": a.workers, "namespace": ns,
               "pairs": [f"{i}-d{d}" for i, d in mine], "trials": a.trials, "image_id": img,
               "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
               "code_hash": code_hash(), "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
               "stale_workdirs_removed": _clean_stale_workdirs()}
    from .detach import _creation
    owner = {"pid": os.getpid(), "created": _creation(os.getpid()), "worker": a.worker}
    if owner["created"] is None:
        raise SystemExit("cannot read this process's creation time; refusing to start (pair locks rely on it)")
    _append(out / f"sessions-{ns}-w{a.worker}.jsonl", session)
    status_path = raw_root / f"worker-{ns}-{a.worker}.json"
    pairs_path = out / f"pairs-{ns}-w{a.worker}.jsonl"
    done_pairs = {d.name for d in raw_root.glob(f"{ns}-*") if (d / "pair.json").exists()}  # written atomically
    state = {"pair": None, "entry": None, "failed": [], "pending": [], "skipped_locked": []}

    def heartbeat(extra: dict) -> None:
        state.update(extra)
        rec = {**session, **state, "pairs_done": len(done_pairs), "updated_utc": datetime.now(timezone.utc).isoformat()}
        for _ in range(5):
            try:
                _write_json(status_path, rec)
                return
            except PermissionError:
                time.sleep(0.5)

    deadline = time.perf_counter() + 60 * a.max_minutes if a.max_minutes > 0 else float("inf")
    cache: dict[str, tuple] = {}

    def private_loader(inst: Instance):
        if inst.instance_id not in cache:
            cache.clear()  # one instance's 10^6 rows in memory at a time
            cache[inst.instance_id] = pcache.load(inst, key, "private")
        return cache[inst.instance_id]

    exit_reason = "completed"
    try:
        with threadpool_limits(limits=1):
            for iid, d in mine:
                pid = pair_id(ns, iid, d)
                if pid in done_pairs:
                    continue
                try:
                    if not _lock(raw_root / pid, owner):
                        state["skipped_locked"].append(pid)
                        continue
                    inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))
                    rec = run_pair(inst, key, ns, d, raw_root, trials=a.trials, private_loader=private_loader,
                                   image=img, deadline=deadline, heartbeat=heartbeat)
                except Exception as e:  # one pair's failure never stops the others
                    state["failed"].append(pid)
                    _append(out / f"sessions-{ns}-w{a.worker}.jsonl", {"pid": os.getpid(), "pair": pid,
                            "error": f"{type(e).__name__}: {e}"[:500], "traceback": traceback.format_exc()[-3000:]})
                    continue
                if rec is None:
                    exit_reason = "time limit"
                    break
                if "pending" in rec:
                    state["pending"].append({"pair": pid, "reason": rec["pending"]})
                    continue
                _append(pairs_path, rec)
                done_pairs.add(pid)
        if exit_reason == "completed" and (state["pending"] or state["failed"] or state["skipped_locked"]):
            exit_reason = (f"{len(state['pending'])} pending, {len(state['failed'])} failed, "
                           f"{len(state['skipped_locked'])} held by another worker")
    except BaseException as e:
        exit_reason = f"stopped: {type(e).__name__}"
        raise
    finally:
        heartbeat({"pair": None, "entry": None, "exit_reason": exit_reason})
        _append(out / f"sessions-{ns}-w{a.worker}.jsonl", {"pid": os.getpid(), "worker": a.worker, "exit_reason": exit_reason,
                                                           "failed": state["failed"], "pending": state["pending"],
                                                           "finished_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
