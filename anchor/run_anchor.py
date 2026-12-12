"""The TabICL family-fit anchor's host driver: criterion 4's quantity per admitted instance (PREREG section 5.1).

Admission criterion 4 is not enforced; the anchor is measured outside the sandbox and reported per instance; it is
descriptive and decides nothing: it admits, drops or re-references no instance (PREREG section 5.1).

Per admitted instance, on main draw 0 (PREREG section 5.1, "No small-n flag": fitted on main draw 0's 3,000 training
rows; N_train is fixed at every n, so the anchor has no n):
1. the pair (main, instance, draw 0) of the achievable reference (``analysis.loop_summary.ref_for`` on the ref-hpo
   records: R_ref and T_start, both on the instance's 10^6 private rows);
2. draw 0's training rows (``bottomless.draws.draw``) and the private inputs with the oracle's P (``bottomless.pcache
   .load``, which regenerates the inputs from the key and checks them against the cache's hashes), both from the master
   seed, whose file is given by path (``--seed-file``) and is never copied, printed or passed on;
3. a work folder (``private/anchor/<run_id>/<instance>/``, gitignored) holding ``inputs.npz``: the training rows with
   their labels and the private inputs without labels, the TabICL seed and the chunk size;
4. ``anchor/fit_predict.py predict`` in the anchor's own environment (``anchor/pyproject.toml``; ``uv run --project
   anchor --no-sync``, so nothing is installed by a run), which fits TabICL on the 3,000 rows and writes the private
   rows' probabilities in chunks, resumably;
5. once every chunk is written: T_anchor, the exact log-loss against the oracle's P on the same 10^6 private rows
   (``bottomless.risk``, the same clipping as every T), and **criterion 4's quantity as PREREG section 5.1 states it,
   (R_ref − T_anchor) / (T_start − R_ref)**: positive when the anchor beats the reference, as a share of the headroom.
   One line per finished instance goes to ``results/anchor-tabicl/<run_id>/instances.jsonl``; a finished instance is
   skipped on a restart, and an unfinished one resumes at its next chunk.

Each session appends to ``sessions.jsonl`` and rewrites ``meta.json`` and ``summary.md``. The session stops starting
work after ``--max-minutes`` (default 20: CLAUDE.md's chunks of under about 25 minutes); the model side stops starting
new chunks then. Before anything is fitted, the anchor environment's probe must pass (PREREG's versions, the
checkpoint's sha256, the constructor's parameters). A session's fit is checked against the others' on the first
``fit_predict.PROBE_ROWS`` private rows, and against chunk 0's prediction of the same rows, before anything is scored.

PREREG section 5.1 also says the anchor never runs while a timed run is live on the machine: ``run`` refuses to start
without ``--confirm-no-timed-run``, the researcher's statement that none is (this script cannot see the other runs).

    uv run python anchor/run_anchor.py run --run-id anchor-tabicl-<date> --seed-file <path> --confirm-no-timed-run \
        [--instances pool-000,...] [--max-minutes 20] [--checkpoint <.ckpt>] [--ref-runs ref-hpo-...]
    uv run python anchor/run_anchor.py status --run-id anchor-tabicl-<date>

No paid call, no network (the model side runs with the hub switched off), no Docker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from analysis import loop_summary as ls
from analysis import post_freeze as pf
from anchor import fit_predict as fp
from bottomless import draws, pcache, risk
from bottomless.scm import Instance
from bottomless.seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT, fingerprint, load_master_key

EXPERIMENT = "anchor-tabicl"
OUT_ROOT = REPO_ROOT / "results" / EXPERIMENT
WORK_ROOT = REPO_ROOT / "private" / "anchor"  # gitignored (private/): inputs, probabilities, session records
CHECKPOINT = WORK_ROOT / "checkpoint" / fp.CHECKPOINT_NAME  # where the approved download is put (or --checkpoint)
ANCHOR_DIR = Path(__file__).resolve().parent
FIT_PREDICT = ANCHOR_DIR / "fit_predict.py"
# PREREG section 5.1's 12 admitted instances
ADMITTED = ("pool-000", "pool-002", "pool-004", "pool-006", "pool-008", "pool-010", "pool-009", "pool-003",
            "pool-007", "pool-013", "pool-029", "pool-035")
NAMESPACE, DRAW = "main", 0  # PREREG section 5.1: criterion 4's quantity on main draw 0
# Claude's choices where PREREG pins nothing (flagged in the PR for the researcher):
SEED_PURPOSE = "anchor-tabicl"  # TabICL's random_state: draws.seed(key, "main", instance, 0, SEED_PURPOSE)
CHUNK_ROWS = 10_000  # private rows per chunk of the model side (100 chunks per instance)
PROBE_TOL = 1e-5  # the largest |difference| in probability allowed between sessions' fits and chunk 0's prediction;
# 1e-6 until the researcher's decision of 2026-11-16, after pool-004 differed by 1.22e-06 on 2026-11-14 (the size of
# the prediction call; most likely float32 rounding). pool-000 and pool-002 finished under 1e-6, the rest under 1e-5
QUANTITY = "(R_ref - T_anchor) / (T_start - R_ref)"  # PREREG section 5.1, criterion 4's quantity
LF = "\n"


class AnchorError(RuntimeError):
    """Stop and ask: a refused input, a failed probe, a work folder that does not match, or fits that differ."""


def criterion4(r_ref: float, t_anchor: float, t_start: float) -> float | None:
    """PREREG section 5.1's quantity, (R_ref − T_anchor) / (T_start − R_ref); None when the headroom is not
    positive (no share of it is defined)."""
    head = t_start - r_ref
    return None if not head > 0 else (r_ref - t_anchor) / head


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).is_file():
        return []
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    """Append one line durably; a torn last line from an earlier crash is cut back to the last newline first."""
    path = Path(path)
    with path.open("ab") as f:
        size = f.seek(0, os.SEEK_END)
        if size:
            data = path.read_bytes()
            if not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
                f.seek(0, os.SEEK_END)
        f.write((json.dumps(rec) + LF).encode())
        f.flush()
        os.fsync(f.fileno())


def load_instances(ids: Sequence[str]) -> list[Instance]:
    unknown = [i for i in ids if i not in ADMITTED]
    if unknown:
        raise AnchorError(f"not among PREREG section 5.1's 12 admitted instances: {unknown}")
    return [Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{i}.json").read_text(encoding="utf-8")))
            for i in ids]


def prepare_work(inst: Instance, key: bytes, work: Path, X_priv: np.ndarray, chunk_rows: int) -> dict:
    """The work folder's inputs for the model side: written once (``inputs.npz``, ``inputs.json``); on a restart the
    recorded hashes must match the rows regenerated now, or the folder is refused."""
    work = Path(work)
    train = draws.draw(inst, key, NAMESPACE, DRAW).train
    seed = draws.seed(key, NAMESPACE, inst.instance_id, DRAW, SEED_PURPOSE)
    y = np.asarray(train.y, np.int64)
    info = {"instance_id": inst.instance_id, "card_hash": inst.card_hash(), "namespace": NAMESPACE, "draw": DRAW,
            "n_train": int(train.X.shape[0]), "n_private": int(X_priv.shape[0]), "n_features": int(train.X.shape[1]),
            "n_classes": int(inst.n_classes), "seed_purpose": SEED_PURPOSE, "seed": int(seed),
            "chunk_rows": int(chunk_rows), "train_X_sha256": _sha(np.asarray(train.X, np.float64)),
            "train_y_sha256": _sha(y), "private_X_sha256": _sha(np.asarray(X_priv, np.float64))}
    rec = work / "inputs.json"
    if rec.is_file():
        old = json.loads(rec.read_text(encoding="utf-8"))
        if old != info:
            differ = sorted(k for k in info if old.get(k) != info[k])
            raise AnchorError(f"{work} was prepared from other rows or settings: {differ}")
        if (work / "inputs.npz").is_file() or all_chunks_done(work, info):
            return info
    work.mkdir(parents=True, exist_ok=True)
    tmp = work / "inputs.npz.tmp"
    with tmp.open("wb") as f:
        np.savez(f, X_train=np.asarray(train.X, np.float64), y_train=y, X_private=np.asarray(X_priv, np.float64),
                 n_classes=np.int64(inst.n_classes), seed=np.int64(seed), chunk_rows=np.int64(chunk_rows))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, work / "inputs.npz")
    fp._write_atomic(rec, (json.dumps(info, indent=1) + LF).encode())
    return info


def all_chunks_done(work: Path, info: dict) -> bool:
    return all(fp.chunk_path(work, i).is_file() for i in range(len(fp.chunks(info["n_private"], info["chunk_rows"]))))


def sessions_of(work: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(work).glob("session_*.json"))]


def assemble(work: Path, info: dict) -> np.ndarray:
    """Every chunk's probabilities (no pickles), checked as every prediction is (``risk.check_proba``)."""
    parts = []
    for i, (s, e) in enumerate(fp.chunks(info["n_private"], info["chunk_rows"])):
        F = np.load(fp.chunk_path(work, i), allow_pickle=False)
        parts.append(risk.check_proba(F, e - s, info["n_classes"]))
    return np.vstack(parts)


def probe_diff(F: np.ndarray, sessions: list[dict]) -> float:
    """The largest |difference| between any session's probe rows and chunk 0's prediction of the same rows."""
    if not sessions:
        raise AnchorError("no session record in the work folder")
    diffs = []
    for s in sessions:
        p = np.asarray(s["probe"], np.float64)
        diffs.append(float(np.max(np.abs(p - F[:p.shape[0]]))))
    return max(diffs)


def finish(inst: Instance, work: Path, info: dict, P_priv: np.ndarray, err_max: float, ref: dict) -> dict:
    """The instance's line: T_anchor on the private rows and criterion 4's quantity. Removes ``inputs.npz`` (the
    rows can be regenerated); keeps the probabilities and the session records."""
    F = assemble(work, info)
    sess = sessions_of(work)
    d = probe_diff(F, sess)
    if not d <= PROBE_TOL:
        raise AnchorError(f"{inst.instance_id}: the sessions' fits or chunk 0 differ by {d:.3g} (> {PROBE_TOL}) on the "
                          "probe rows: the fit is not reproducible across sessions or chunks; needs a decision")
    t_rows = risk.exact_log_loss_rows(P_priv, F)
    t, se = risk.mean_and_se(t_rows)
    q = criterion4(ref["R_ref"], t, ref["T_start"])
    first = sess[0]
    line = {"instance_id": inst.instance_id, "card_hash": inst.card_hash(), "namespace": NAMESPACE, "draw": DRAW,
            "n_train": info["n_train"], "n_private": info["n_private"], "metric": "log_loss (exact, oracle P)",
            "T_anchor": t, "T_anchor_se": se, "R_ref": ref["R_ref"], "R_ref_se": ref.get("R_ref_se"),
            "T_start": ref["T_start"], "T_start_se": ref.get("T_start_se"), "headroom": ref["T_start"] - ref["R_ref"],
            "anchor_minus_ref": t - ref["R_ref"], "criterion4": q, "criterion4_quantity": QUANTITY,
            "criterion4_undefined": None if q is not None else "the headroom T_start - R_ref is not positive",
            "ref_source": ref.get("source"), "ref_entry": ref.get("ref_entry"), "seed": info["seed"],
            "seed_purpose": SEED_PURPOSE, "chunk_rows": info["chunk_rows"], "train_X_sha256": info["train_X_sha256"],
            "train_y_sha256": info["train_y_sha256"], "private_X_sha256": info["private_X_sha256"],
            "proba_sha256": _sha(F), "pcache_err_max": err_max, "sessions": len(sess), "probe_max_diff": d,
            "fit_seconds": [s["fit_seconds"] for s in sess],
            "predict_seconds": round(sum(c["seconds"] for s in sess for c in s["chunks_written"]), 3),
            "cpu_seconds_model_side": round(sum(s["cpu_seconds"] for s in sess), 3),
            "params": first.get("params"), "environment": (first.get("info") or {}).get("environment"),
            "finished_utc": datetime.now(timezone.utc).isoformat()}
    npz = Path(work) / "inputs.npz"
    if npz.is_file():
        npz.unlink()
    return line


def anchor_command(*args: str, project: Path = ANCHOR_DIR) -> list[str]:
    """The anchor environment's command: ``uv run --no-sync`` in its own project (never installs anything)."""
    return ["uv", "run", "--project", str(project), "--no-sync", "python", str(project / "fit_predict.py"), *args]


def anchor_env() -> dict:
    """The model side's environment variables: single-threaded (CLAUDE.md), the hub off (also set inside it)."""
    return {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}


def subprocess_prober(checkpoint: Path) -> Callable[[], dict]:
    def probe() -> dict:
        r = subprocess.run(anchor_command("probe", "--checkpoint", str(checkpoint)), capture_output=True, text=True,
                           env=anchor_env())
        if r.returncode != 0:
            return {"ok": False, "error": (r.stderr or r.stdout)[-2000:]}
        return json.loads(r.stdout.strip().splitlines()[-1])
    return probe


def subprocess_runner(checkpoint: Path) -> Callable[[Path, float], None]:
    def run(work: Path, max_seconds: float) -> None:
        r = subprocess.run(anchor_command("predict", "--work", str(work), "--checkpoint", str(checkpoint),
                                          "--max-minutes", f"{max(max_seconds, 0.0) / 60.0:.3f}"),
                           capture_output=True, text=True, env=anchor_env())
        if r.returncode != 0:
            raise AnchorError(f"the model side failed on {work.name}: {(r.stderr or r.stdout)[-2000:]}")
    return run


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def render(run_id: str, lines: list[dict], meta: dict) -> str:
    L = [f"# The TabICL family-fit anchor: {run_id}", "",
         "Generated by `anchor/run_anchor.py`; do not edit by hand. **Descriptive; decides nothing** (PREREG section "
         "5.1: admission criterion 4 is not enforced; the anchor admits, drops or re-references no instance). TabICL "
         f"{fp.TABICL_VERSION} with the checkpoint `{fp.CHECKPOINT_NAME}` (sha256 `{fp.CHECKPOINT_SHA256[:16]}`), fitted "
         "on main draw 0's 3,000 training rows outside the sandbox; T is the exact log-loss on the instance's 10^6 "
         f"private rows. Criterion 4's quantity: {QUANTITY} (positive: the anchor beats the reference, as a share of "
         "the headroom).", "",
         f"- Git: {(meta['git'].get('commit') or '')[:12]}{' (dirty)' if meta['git'].get('dirty_tracked') else ''}; "
         f"instances finished: {len(lines)} of {len(meta['instances'])}.", "",
         "| instance | T_anchor (± MC SE) | R_ref | T_start | criterion 4's quantity |", "|---|---:|---:|---:|---:|"]
    for x in sorted(lines, key=lambda r: r["instance_id"]):
        q = "undefined" if x["criterion4"] is None else f"{x['criterion4']:+.3f}"
        L.append(f"| {x['instance_id']} | {x['T_anchor']:.5f} ± {x['T_anchor_se']:.5f} | {x['R_ref']:.5f} | "
                 f"{x['T_start']:.5f} | {q} |")
    L += ["", "## What this does not show", "",
          "- One pretrained model at its package defaults on one draw per instance; another anchor, setting or draw "
          "could differ.",
          "- The quantity has no interval here: T_anchor's Monte Carlo SE is shown, R_ref's and T_start's are in the "
          "lines; they are not paired.",
          "- It decides nothing: no instance is admitted, dropped or re-referenced on it.", ""]
    return LF.join(L)


def run(*, run_id: str, key_file: Path, instances: Sequence[Instance], out: Path, work_root: Path, ref_root: Path,
        ref_runs: list[str] | None, max_seconds: float, runner: Callable[[Path, float], None],
        prober: Callable[[], dict], private_loader: Callable[[Instance], tuple] | None = None,
        expect_fingerprint: str | None = MASTER_KEY_FINGERPRINT, chunk_rows: int = CHUNK_ROWS,
        command: str = "") -> dict:
    """One session (module docstring). Returns the session record."""
    t_start, started = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    key = load_master_key(Path(key_file))
    if expect_fingerprint is not None and fingerprint(key) != expect_fingerprint:
        raise AnchorError("the seed file's key does not match the project's fingerprint: stop and ask the researcher")
    env = prober()
    if not env.get("ok"):
        raise AnchorError(f"the anchor environment's probe failed: {json.dumps(env)[:2000]}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lines_path = out / "instances.jsonl"
    done = {r["instance_id"] for r in read_jsonl(lines_path)}
    pairs = ls.load_ref_pairs(ref_root, ref_runs)
    loader = private_loader or (lambda inst: pcache.load(inst, key, "private"))
    notes, finished, exit_reason = [], [], "every instance finished or skipped"
    for inst in instances:
        iid = inst.instance_id
        if iid in done:
            continue
        left = max_seconds - (time.perf_counter() - t_start)
        if left <= 0:
            exit_reason = "the session's time is up"
            break
        ref = ls.ref_for(pairs, NAMESPACE, iid, DRAW, inst.card_hash())
        if ref["status"] != "ok":
            notes.append({"instance_id": iid, "skipped": f"reference pair: {ref['status']}"})
            continue
        X_priv, P_priv, err = loader(inst)
        if ref.get("n_private") != X_priv.shape[0]:
            raise AnchorError(f"{iid}: the reference pair was scored on {ref.get('n_private')} private rows, these are "
                              f"{X_priv.shape[0]}: T_anchor would not pair with R_ref and T_start")
        work = Path(work_root) / run_id / iid
        info = prepare_work(inst, key, work, X_priv, chunk_rows)
        if not all_chunks_done(work, info):
            runner(work, left)
        if not all_chunks_done(work, info):
            notes.append({"instance_id": iid, "unfinished": sum(fp.chunk_path(work, i).is_file() for i in range(
                len(fp.chunks(info["n_private"], info["chunk_rows"]))))})
            exit_reason = "the session's time is up"
            break
        line = finish(inst, work, info, P_priv, err, ref)
        append_jsonl(lines_path, line)
        finished.append(iid)
    lines = read_jsonl(lines_path)
    session = {"started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
               "wall_seconds": round(time.perf_counter() - t_start, 1), "finished": finished, "notes": notes,
               "exit_reason": exit_reason, "command": command}
    append_jsonl(out / "sessions.jsonl", session)
    sessions = read_jsonl(out / "sessions.jsonl")
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "generated_by": "anchor/run_anchor.py",
            "descriptive": True, "decides_nothing": True,
            "prereg": "PREREG section 5.1, 'Admission criterion 4 is not enforced' and 'The anchor is TabICL'",
            "prereg_version": pf.FROZEN_PREREG_SHA256, "git": ls.git_info(),
            "instances": [{"instance_id": i.instance_id, "card_hash": i.card_hash()} for i in instances],
            "namespace": NAMESPACE, "draw": DRAW, "n_val": None, "n_val_note": "the anchor has no n (PREREG 5.1)",
            "arm": EXPERIMENT, "criterion4_quantity": QUANTITY,
            "model_requested": {"tabicl": fp.TABICL_VERSION, "torch": fp.TORCH_VERSION,
                                "huggingface-hub": fp.HF_HUB_VERSION, "checkpoint": fp.CHECKPOINT_NAME,
                                "checkpoint_repo": fp.CHECKPOINT_REPO, "checkpoint_revision": fp.CHECKPOINT_REVISION,
                                "checkpoint_sha256": fp.CHECKPOINT_SHA256},
            "model_returned": env, "reasoning_effort": None, "docker_image": None, "host_only": True,
            "settings": {"seed_purpose": SEED_PURPOSE, "chunk_rows": chunk_rows, "probe_rows": fp.PROBE_ROWS,
                         "probe_tol": PROBE_TOL, "torch_threads": fp.TORCH_THREADS, "device": fp.DEVICE,
                         "tabicl_kwargs": list(fp.TABICL_KWARGS), "K": None, "history_window": None,
                         "precision": None},
            "packages_main_env": {p: version(p) for p in ("numpy", "scipy", "scikit-learn")},
            "key_fingerprint_checked": expect_fingerprint is not None, "paid_calls": 0, "tokens": 0, "cost_usd": 0.0,
            "wall_seconds_sessions": round(sum(s["wall_seconds"] for s in sessions), 1),
            "cpu_seconds_model_side_finished": round(sum(x["cpu_seconds_model_side"] for x in lines), 1),
            "started_utc": sessions[0]["started_utc"], "updated_utc": session["finished_utc"],
            "exit_reason": exit_reason, "instances_finished": len(lines),
            "raw_log": _rel(Path(work_root) / run_id), "sessions": len(sessions), "command": command}
    fp._write_atomic(out / "meta.json", (json.dumps(meta, indent=1) + LF).encode())
    fp._write_atomic(out / "summary.md", render(run_id, lines, meta).encode("utf-8"))
    return session


def status(run_id: str, work_root: Path = WORK_ROOT, out_root: Path = OUT_ROOT) -> list[dict]:
    """Per instance with a work folder: chunks done and the model side's measured seconds per 1,000 rows, with the
    projected hours left at that rate (for the pilot's measurement before projecting the run's compute)."""
    done = {r["instance_id"] for r in read_jsonl(Path(out_root) / run_id / "instances.jsonl")}
    rows = []
    for work in sorted((Path(work_root) / run_id).glob("*/")):
        rec = work / "inputs.json"
        if not rec.is_file():
            continue
        info = json.loads(rec.read_text(encoding="utf-8"))
        total = len(fp.chunks(info["n_private"], info["chunk_rows"]))
        n_done = sum(fp.chunk_path(work, i).is_file() for i in range(total))
        timed = [c for s in sessions_of(work) for c in s["chunks_written"]]
        per_k = 1000 * sum(c["seconds"] for c in timed) / sum(c["rows"] for c in timed) if timed else None
        left_rows = info["n_private"] - sum(e - s for i, (s, e) in enumerate(fp.chunks(info["n_private"],
                                                                                      info["chunk_rows"]))
                                            if fp.chunk_path(work, i).is_file())
        rows.append({"instance_id": info["instance_id"], "finished": info["instance_id"] in done,
                     "chunks_done": n_done, "chunks_total": total, "seconds_per_1000_rows": per_k,
                     "projected_hours_left": None if per_k is None else round(per_k * left_rows / 1000 / 3600, 2)})
    return rows


def masked_args(args: Sequence[str]) -> list[str]:
    """The command line as recorded: the seed file's path is replaced by a placeholder."""
    out, mask = [], False
    for x in args:
        if mask:
            out.append("<seed file>")
            mask = False
        elif x == "--seed-file":
            out.append(x)
            mask = True
        elif x.startswith("--seed-file="):
            out.append("--seed-file=<seed file>")
        else:
            out.append(x)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run-id", required=True)
    r.add_argument("--seed-file", type=Path, required=True, help="the master seed's file (read, never copied)")
    r.add_argument("--confirm-no-timed-run", action="store_true",
                   help="the researcher's statement that no timed run is live on this machine (PREREG section 5.1)")
    r.add_argument("--instances", default=",".join(ADMITTED))
    r.add_argument("--max-minutes", type=float, default=20.0)
    r.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    r.add_argument("--ref-root", type=Path, default=ls.REF_HPO_ROOT)
    r.add_argument("--ref-runs", default=None, help="comma-separated ref-hpo run ids (default: every run)")
    s = sub.add_parser("status")
    s.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        for row in status(a.run_id):
            print(json.dumps(row))
        return 0
    if not a.confirm_no_timed_run:
        raise SystemExit("PREREG section 5.1: the anchor never runs while a timed run is live on this machine; "
                         "pass --confirm-no-timed-run once you have checked that none is")
    cmd = "uv run python anchor/run_anchor.py " + " ".join(masked_args(argv if argv is not None else sys.argv[1:]))
    session = run(run_id=a.run_id, key_file=a.seed_file, instances=load_instances(a.instances.split(",")),
                  out=OUT_ROOT / a.run_id, work_root=WORK_ROOT, ref_root=a.ref_root,
                  ref_runs=a.ref_runs.split(",") if a.ref_runs else None, max_seconds=60.0 * a.max_minutes,
                  runner=subprocess_runner(a.checkpoint), prober=subprocess_prober(a.checkpoint), command=cmd)
    print(json.dumps(session))
    return 0


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):  # single-threaded (CLAUDE.md: single-threaded workers on the N100)
        raise SystemExit(main())
