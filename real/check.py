"""G0 Bottomless-real dataset check (PLAN §9, §12 G0).

For each pinned dataset (``real.datasets``):
1. download it (or reuse the cache) and verify the pinned md5;
2. parse it strictly and compare the rows, raw class sizes, feature types and missing cells with OpenML's
   metadata (this checks the parser); no feature may be infinite;
3. apply the target rule (default option unless ``--target name=option``), deduplicate, and report rows before
   and after, conflicting feature-duplicates, class balance, feature types, missing values and rows holding
   the sentinel -999;
4. test whether n_train + 2,000 (validation) + 2,000 (V', unless ``--no-v-prime``) + 35,000 fits after dedup;
5. build the main-namespace draws and check their invariants: integer indices in range, exact block sizes,
   disjoint blocks covering every row, nested prefixes, and the permutation re-derived independently from the
   key. Only aggregates and a sha256 commitment to the draws are recorded, never the indices.

Then it recommends 6 datasets plus 1 spare: datasets failing a hard check are excluded, and the spare is the
first passing dataset in ``SPARE_PREFERENCE``. A failing required dataset (covertype) blocks the
recommendation. The researcher decides.

    uv run python -m real.check --run-id real-check-YYYYMMDD [--datasets a,b,...] [--only a,b]
        [--key master|public] [--cache-dir PATH] [--target covertype=top2] [--n-train 3000] [--draws 10]
        [--no-v-prime] [--no-download] [--out-root PATH]

Resumable: each finished dataset is appended to datasets.jsonl (stamped with its session, git commit and dirty
flag), and a rerun with the same run id and parameters skips it (one invocation per large dataset keeps each
run short). meta.json keeps a session per invocation; summary.md and summary.json are written once every
expected dataset is done. The exit status is non-zero if any dataset errored or the run is incomplete.

``--key public`` uses PUBLIC_TEST_KEY and is for testing only (the summary says so). The default, ``master``,
reads the key in-process with ``load_master_key()`` and refuses it unless its fingerprint matches
``MASTER_KEY_FINGERPRINT``; the key is never printed, logged or written (its fingerprint is not secret).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bottomless.seeds import MASTER_KEY_FINGERPRINT, PUBLIC_TEST_KEY, REPO_ROOT, fingerprint, load_master_key

from . import REAL_VERSION
from .datasets import DATASETS, SPARE_PREFERENCE, TARGET_DECISIONS, RealDataset
from .download import DEFAULT_CACHE, arff_path, load_table
from .draws import MIN_TEST, N_TRAIN, N_VAL, V_PRIME, VAL_SIZES, make_draw, pool_rows, prepare, verify_draw

SENTINEL = -999.0
HARD_CHECKS = ("rows_match_openml", "class_sizes_match_openml", "types_match_openml", "missing_match_openml",
               "no_inf_features", "fits", "draw_invariants_ok")
PLAN_N_TRAIN = 3000  # PLAN §9: N_train = 3,000 (amended 2026-10-15; until then 3-5k)
PLAN_DRAWS = 10  # PLAN §9
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for pkg in ("numpy", "scipy", "scikit-learn"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = None
    return out


def _range(values) -> list[float]:
    return [round(float(min(values)), 4), round(float(max(values)), 4)]


def validate_run_id(run_id: str) -> str:
    if not RUN_ID.match(run_id or "") or ".." in run_id:
        raise ValueError(f"run id {run_id!r} must match {RUN_ID.pattern} and contain no '..'")
    return run_id


def parse_targets(entries: list[str], dataset_names: list[str]) -> dict[str, str]:
    """``NAME=OPTION`` entries -> dict; refuses entries without '=' and names not being checked."""
    out = {}
    for e in entries:
        if "=" not in e:
            raise ValueError(f"--target {e!r} must look like NAME=OPTION")
        name, opt = (s.strip() for s in e.split("=", 1))
        if name not in dataset_names:
            raise ValueError(f"--target {e!r}: {name!r} is not among the datasets checked ({dataset_names})")
        out[name] = opt
    return out


def cache_dir_label(cache_dir: Path | None) -> str:
    p = Path(cache_dir or DEFAULT_CACHE).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return "custom"


def run_warnings(n_train: int, n_draws: int) -> list[str]:
    w = []
    if n_train != PLAN_N_TRAIN:
        w.append(f"n_train {n_train} is not PLAN §9's {PLAN_N_TRAIN:,}")
    if n_draws != PLAN_DRAWS:
        w.append(f"{n_draws} draws instead of PLAN §9's {PLAN_DRAWS}")
    return w


def check_dataset(ds: RealDataset, key: bytes, *, cache_dir: Path | None = None, target_option: str | None = None,
                  n_train: int = N_TRAIN, v_prime: bool = V_PRIME, min_test: int = MIN_TEST, n_draws: int = 10,
                  download: bool = True) -> dict:
    t0, c0 = time.time(), time.process_time()
    option = target_option or ds.default_target
    rule = ds.rule(option)
    table = load_table(ds, cache_dir, download=download)  # md5 verified inside; parsed cache sha256-checked
    raw_labels, raw_counts = np.unique(table.labels, return_counts=True)
    raw = {str(k): int(v) for k, v in zip(raw_labels, raw_counts)}
    kinds = list(table.feature_kinds)
    miss = np.isnan(table.X)
    n_inf = int(np.isinf(table.X).sum())
    missing_by_feature = {table.feature_names[j]: int(m) for j, m in enumerate(miss.sum(axis=0)) if m}
    num = np.array([k == "numeric" for k in kinds])
    sentinel_rows = int(np.any(table.X[:, num] == SENTINEL, axis=1).sum()) if num.any() else 0

    prep = prepare(table, rule, option)
    k = len(prep.class_names)
    counts = np.bincount(prep.y, minlength=k)
    shares = counts / counts.sum()
    test_pool = pool_rows(prep.n_rows, n_train, v_prime)
    fits = test_pool >= min_test

    blocks = [("val", n) for n in VAL_SIZES] + ([("val2", n) for n in VAL_SIZES] if v_prime else [])
    draws_info: dict = {"n_draws": n_draws, "namespace": "main"}
    invariants_ok = False
    if fits:
        tr_s, b_s = [], {b: [] for b in blocks}
        fps, problems = [], []
        sh = lambda idx: np.bincount(prep.y[idx], minlength=k) / len(idx)
        for d in range(n_draws):
            dr = make_draw(key, prep, d, n_train=n_train, v_prime=v_prime, min_test=min_test)
            problems += [f"draw {d}: {p}" for p in verify_draw(dr, key, n_train=n_train, v_prime=v_prime,
                                                               min_test=min_test)]
            fps.append(dr.fingerprint())
            tr_s.append(sh(dr.train))
            for name, n in blocks:
                b_s[(name, n)].append(sh(dr.val_idx(n) if name == "val" else dr.val2_idx(n)))
        invariants_ok = not problems and n_draws > 0
        col = 1 if k == 2 else int(np.argmin(counts))  # binary: the positive class; else the smallest class
        draws_info.update({
            "reported_class": prep.class_names[col],
            "train_share_range": _range([s[col] for s in tr_s]),
            **{f"{name}_{n}_share_range": _range([s[col] for s in b_s[(name, n)]]) for name, n in blocks},
            "test_pool": test_pool, "problems": problems[:10],
            "draws_sha256": hashlib.sha256("".join(fps).encode()).hexdigest()})

    rec = {
        "dataset": ds.name, "openml_id": ds.openml_id, "version": ds.version, "md5": ds.md5, "md5_verified": True,
        "parsed_cache": table.parsed_cache, "parsed_cache_verified": table.parsed_cache == "verified",
        "parsed_content_sha256": table.content_sha256, "date_checked": ds.date_checked, "required": ds.required,
        "file_bytes": arff_path(ds, cache_dir).stat().st_size,
        "target_option": option, "rule_kind": rule.kind, "rule_note": rule.note, "class_names": list(prep.class_names),
        "raw_classes": raw, "rows_raw": prep.rows_raw,
        "rows_match_openml": prep.rows_raw == ds.expected_rows,
        "class_sizes_match_openml": (len(raw) == ds.n_classes_raw and max(raw.values()) == ds.expected_majority
                                     and min(raw.values()) == ds.expected_minority),
        "rows_task": prep.rows_task, "rows_dedup": prep.n_rows, "exact_duplicates": prep.exact_duplicates,
        "conflict_groups": prep.conflict_groups, "conflict_rows": prep.conflict_rows,
        "class_counts": {prep.class_names[i]: int(c) for i, c in enumerate(counts)},
        "minority_share": round(float(shares.min()), 4),
        "positive_share": round(float(shares[1]), 4) if k == 2 else None,
        "n_features": len(kinds), "n_numeric": kinds.count("numeric"), "n_nominal": kinds.count("nominal"),
        "types_match_openml": (len(kinds), kinds.count("numeric"), kinds.count("nominal"))
                              == (ds.n_features, ds.n_numeric, ds.n_nominal),
        "max_nominal_cardinality": max((len(c) for c in table.categories if c is not None), default=0),
        "missing_cells": int(miss.sum()), "rows_with_missing": int(miss.any(axis=1).sum()),
        "missing_match_openml": int(miss.sum()) == ds.expected_missing_cells,
        "missing_by_feature": missing_by_feature, "inf_cells": n_inf, "no_inf_features": n_inf == 0,
        "sentinel_rows": sentinel_rows,
        "n_train": n_train, "reserved_val": N_VAL, "reserved_val2": N_VAL if v_prime else 0, "v_prime": v_prime,
        "val_sizes": list(VAL_SIZES), "min_test": min_test, "test_pool": test_pool, "fits": fits,
        "draw_invariants_ok": invariants_ok, "draws": draws_info, "data_hash": prep.data_hash,
    }
    derived = []
    if rec["minority_share"] < 0.15:
        derived.append(f"minority share {rec['minority_share']:.1%}")
    if rec["conflict_rows"] > 0.005 * prep.n_rows:
        derived.append(f"{rec['conflict_rows']} rows in conflicting feature-duplicates")
    if sentinel_rows:
        derived.append(f"{sentinel_rows} rows hold the value -999")
    rec["caveats"] = list(ds.caveats) + derived
    rec["hard_checks_passed"] = all(rec[c] for c in HARD_CHECKS)
    rec["seconds"] = round(time.time() - t0, 1)
    rec["cpu_seconds"] = round(time.process_time() - c0, 1)
    return rec


def recommend(records: list[dict]) -> dict:
    """Six primary datasets plus one spare, from the records that pass every hard check."""
    ok = [r["dataset"] for r in records if r["hard_checks_passed"]]
    failed = {r["dataset"]: [c for c in HARD_CHECKS if not r[c]] for r in records if not r["hard_checks_passed"]}
    spare, reason = None, None
    if len(ok) > 6:
        for name, why in SPARE_PREFERENCE:
            if name in ok:
                spare, reason = name, why
                break
    primary = [n for n in ok if n != spare]
    note = None
    if len(primary) > 6:
        note = f"{len(primary)} datasets pass and no spare preference applies; trim to 6 by hand"
    elif len(primary) < 6:
        note = (f"{len(primary)} of {len(records)} checked datasets pass every hard check; PLAN §9 wants 6 plus "
                "1 spare")
    blocking = [f"required dataset {r['dataset']} failed {', '.join(failed[r['dataset']])}; the transfer test "
                "needs it (REUSE comparability), so no dataset set can be recommended until it is fixed"
                for r in records if r.get("required") and r["dataset"] in failed]
    return {"primary": primary, "spare": spare, "spare_reason": reason, "failed": failed, "note": note,
            "blocking": blocking}


def _fmt_share(r: dict) -> str:
    if r["positive_share"] is not None:
        return f"{r['positive_share']:.3f}"
    return f"min {r['minority_share']:.3f}"


def write_summary(out: Path, meta: dict, records: list[dict], rec: dict) -> None:
    p = meta["params"]
    lines = [f"# Bottomless-real dataset check: {meta['run_id']}", ""]
    if meta["seed_key"] != "master":
        lines += [f"**Seed key: {meta['seed_key']}. Testing only; not a reported run. Draw statistics would differ "
                  "under the master key.**", ""]
    if rec["blocking"]:
        lines += ["**BLOCKING: " + " ".join(rec["blocking"]) + ".**", ""]
    pairs = {}
    for r in records:
        pairs.setdefault((r["git_commit"], r["git_dirty"]), []).append(r["dataset"])
    vp = (f"V' {p['reserved_val2']:,} rows (nested {p['val_sizes']})" if p["v_prime"]
          else "no V' (turned off with --no-v-prime)")
    lines += [f"- Milestone: G0 (PLAN §9, §12). real {p['real_version']}; seed key fingerprint "
              f"{meta['seed_key_fingerprint']}.",
              f"- Per draw: n_train {p['n_train']:,}; validation {p['reserved_val']:,} rows (nested {p['val_sizes']}); "
              f"{vp}; test pool = the rest, >= {p['min_test']:,}. {p['n_draws']} main-namespace draws.",
              f"- Pinned versions were checked against the OpenML API on {records[0]['date_checked']}"
              " (see `real/datasets.py`).",
              "- Records produced by: " + "; ".join(f"{c[:10]}{' (dirty)' if dirty else ''}: {', '.join(ds)}"
                                                    for (c, dirty), ds in pairs.items()) + "."]
    if len(pairs) > 1:
        lines.append("- **Warning: records come from more than one commit or dirty state.**")
    for w in meta.get("warnings", []):
        lines.append(f"- **Warning: {w}.**")
    lines += ["",
              "| Dataset | OpenML id (v) | Target option | Rows raw / task / dedup | Exact dups | Conflicting groups (rows) "
              "| Positive share | Numeric / nominal | Missing cells (rows) | Test pool | Fits | Hard checks |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        lines.append(f"| {r['dataset']} | {r['openml_id']} (v{r['version']}) | {r['target_option']} | "
                     f"{r['rows_raw']:,} / {r['rows_task']:,} / {r['rows_dedup']:,} | {r['exact_duplicates']:,} | "
                     f"{r['conflict_groups']:,} ({r['conflict_rows']:,}) | {_fmt_share(r)} | "
                     f"{r['n_numeric']} / {r['n_nominal']} | {r['missing_cells']:,} ({r['rows_with_missing']:,}) | "
                     f"{r['test_pool']:,} | {'yes' if r['fits'] else 'NO'} | "
                     f"{'pass' if r['hard_checks_passed'] else 'FAIL'} |")
    blocks = [("val", n) for n in p["val_sizes"]] + ([("val2", n) for n in p["val_sizes"]] if p["v_prime"] else [])
    head = " | ".join(("Val " if b == "val" else "V' ") + str(n) for b, n in blocks)
    lines += ["", "## Draws (class share ranges over draws; aggregates only)", "",
              f"| Dataset | Class reported | Train | {head} | Invariants |",
              "|---|---|---|" + "---|" * len(blocks) + "---|"]
    for r in records:
        d = r["draws"]
        if "train_share_range" not in d:
            lines.append(f"| {r['dataset']} | - | - |" + " - |" * len(blocks) + " not built |")
            continue
        vals = " | ".join(f"{d[f'{b}_{n}_share_range'][0]:.3f}-{d[f'{b}_{n}_share_range'][1]:.3f}" for b, n in blocks)
        lines.append(f"| {r['dataset']} | {d['reported_class']} | {d['train_share_range'][0]:.3f}-"
                     f"{d['train_share_range'][1]:.3f} | {vals} | {'ok' if r['draw_invariants_ok'] else 'FAIL'} |")
    lines += ["", "## Recommendation (Claude proposes; the researcher decides)", "",
              f"- Primary ({len(rec['primary'])}): {', '.join(rec['primary']) or 'none'}.",
              f"- Spare: {rec['spare'] or 'none'}" + (f" ({rec['spare_reason']})." if rec["spare"] else ".")]
    if rec["failed"]:
        lines.append("- Failed hard checks: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in rec["failed"].items()))
    if rec["note"]:
        lines.append(f"- Note: {rec['note']}.")
    pending = {r["dataset"]: (r["target_option"], TARGET_DECISIONS[r["dataset"]]) for r in records
               if r["dataset"] in TARGET_DECISIONS}
    lines += ["", "## Decisions pending", "",
              f"- V': {'on' if p['v_prime'] else 'off'} in this run (default on; `--no-v-prime` turns it off and "
              "returns its 2,000 rows to the test pool)."]
    lines += [f"- {k}: used {opt}; {v}." for k, (opt, v) in pending.items()]
    lines += ["", "## Caveats", ""]
    for r in records:
        if r["caveats"]:
            lines.append(f"- {r['dataset']}: " + "; ".join(r["caveats"]) + ".")
    lines += ["", "## What this check does not show", "",
              "- Headroom: nothing here measures how far a starter is from a strong model on these draws, so it "
              "does not show that a loop can climb on every dataset.",
              "- Label noise beyond exact feature-duplicates with conflicting labels.",
              "- That a finite test pool equals the population: the truth for real data is the test pool of each draw.",
              "- Gate behaviour of any kind; no model was trained."]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def exit_code(meta: dict) -> int:
    """0 only when the run is complete and the last session had no dataset errors."""
    return 0 if meta.get("complete") and not meta["sessions"][-1]["errors"] else 1


def run_check(run_id: str, dataset_names: list[str], only: list[str] | None = None, *, key_kind: str = "master",
              cache_dir: Path | None = None, targets: dict[str, str] | None = None, n_train: int = N_TRAIN,
              v_prime: bool = V_PRIME, min_test: int = MIN_TEST, n_draws: int = 10, download: bool = True,
              out_root: Path | None = None, registry: dict[str, RealDataset] | None = None) -> dict:
    registry = registry or DATASETS
    validate_run_id(run_id)
    unknown = [n for n in dataset_names if n not in registry]
    if unknown:
        raise KeyError(f"unknown datasets {unknown}; pinned: {sorted(registry)}")
    if len(set(dataset_names)) != len(dataset_names):
        raise ValueError(f"datasets listed twice: {dataset_names}")
    outside = [n for n in (only or []) if n not in dataset_names]
    if outside:
        raise ValueError(f"--only {outside} not among --datasets {dataset_names}")
    stray = [n for n in (targets or {}) if n not in dataset_names]
    if stray:
        raise ValueError(f"target options given for datasets not being checked: {stray}")
    targets = {n: (targets or {}).get(n) or registry[n].default_target for n in dataset_names}
    for n, opt in targets.items():
        registry[n].rule(opt)  # unknown options fail before any download
    if key_kind == "public":
        key = PUBLIC_TEST_KEY
    elif key_kind == "master":
        key = load_master_key()  # in-process only; never printed, logged or written
        if fingerprint(key) != MASTER_KEY_FINGERPRINT:
            raise ValueError("private/master_seed does not match MASTER_KEY_FINGERPRINT; "
                             "run `uv run python -m bottomless.seeds check`")
    else:
        raise ValueError("key_kind must be 'master' or 'public'")
    key_fp = fingerprint(key)
    out = Path(out_root or REPO_ROOT / "results" / "real-check") / run_id
    out.mkdir(parents=True, exist_ok=True)
    params = {"datasets": dataset_names, "targets": targets, "n_train": n_train, "val_sizes": list(VAL_SIZES),
              "reserved_val": N_VAL, "v_prime": v_prime, "reserved_val2": N_VAL if v_prime else 0,
              "min_test": min_test, "n_draws": n_draws, "namespace": "main", "real_version": REAL_VERSION,
              "pinned": {n: {"openml_id": registry[n].openml_id, "version": registry[n].version,
                             "md5": registry[n].md5} for n in dataset_names}}
    meta_path, rec_path = out / "meta.json", out / "datasets.jsonl"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta["params"] != params or meta["seed_key"] != key_kind or meta["seed_key_fingerprint"] != key_fp:
            raise ValueError(f"{run_id}: parameters or seed key differ from the existing run")
    else:
        meta = {"experiment": "real-check", "run_id": run_id, "milestone": "G0", "seed_key": key_kind,
                "seed_key_fingerprint": key_fp, "params": params, "warnings": run_warnings(n_train, n_draws),
                "prereg_version": None, "arm": None, "model_requested": None, "model_returned": None,
                "reasoning_effort": None, "docker_image": None, "run_location": "host (no sandbox; no model calls)",
                "tokens": 0, "cost_usd": 0.0, "raw_log": None, "sessions": []}
    for w in meta["warnings"]:
        print(f"warning: {w}", flush=True)
    todo = only or dataset_names
    session = {"index": len(meta["sessions"]), "git_commit": _git("rev-parse", "HEAD"),
               "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
               "datasets_this_session": todo, "cache_dir": cache_dir_label(cache_dir),
               "packages": _versions(), "started_utc": datetime.now(timezone.utc).isoformat(), "errors": []}
    meta["sessions"].append(session)
    meta["complete"] = False
    meta_path.write_text(json.dumps(meta, indent=1))
    done = set()
    if rec_path.exists():
        done = {r["dataset"] for r in map(json.loads, rec_path.read_text().splitlines()) if r}
    t_start, c_start = time.time(), time.process_time()
    try:
        for name in todo:
            if name in done:
                continue
            try:
                r = check_dataset(registry[name], key, cache_dir=cache_dir, target_option=targets[name],
                                  n_train=n_train, v_prime=v_prime, min_test=min_test, n_draws=n_draws,
                                  download=download)
            except Exception as e:  # recorded; the dataset stays undone so a rerun retries it
                session["errors"].append({"dataset": name, "error": f"{type(e).__name__}: {e}"})
                print(f"{name}: ERROR {type(e).__name__}: {e}", flush=True)
                continue
            r.update(session_index=session["index"], git_commit=session["git_commit"], git_dirty=session["git_dirty"])
            with rec_path.open("a") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{name}: rows {r['rows_raw']:,} -> {r['rows_dedup']:,}, test pool {r['test_pool']:,}, "
                  f"hard checks {'pass' if r['hard_checks_passed'] else 'FAIL'} ({r['seconds']} s)", flush=True)
        session["exit_reason"] = "completed" if not session["errors"] else "completed with errors"
    except BaseException as e:
        session["exit_reason"] = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        session.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.time() - t_start, 1),
                       cpu_seconds=round(time.process_time() - c_start, 1))
        records = [json.loads(x) for x in rec_path.read_text().splitlines() if x] if rec_path.exists() else []
        by_name = {r["dataset"]: r for r in records}
        if set(by_name) >= set(dataset_names):
            ordered = [by_name[n] for n in dataset_names]
            rec = recommend(ordered)
            commits = sorted({(r["git_commit"], r["git_dirty"]) for r in ordered})
            meta.update(complete=True, recommendation=rec,
                        all_hard_checks_passed=all(r["hard_checks_passed"] for r in ordered),
                        record_commits=[{"git_commit": c, "git_dirty": dd} for c, dd in commits],
                        mixed_commits=len(commits) > 1,
                        cpu_seconds_total=round(sum(r["cpu_seconds"] for r in ordered), 1))
            (out / "summary.json").write_text(json.dumps({"records": ordered, "recommendation": rec}, indent=1))
            write_summary(out, meta, ordered, rec)
        meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated pinned names (the full set)")
    ap.add_argument("--only", default=None, help="check just these this session (resumable)")
    ap.add_argument("--key", choices=("master", "public"), default="master")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--target", action="append", default=[], metavar="NAME=OPTION",
                    help="target option override, e.g. covertype=top2 (repeatable)")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--draws", type=int, default=PLAN_DRAWS)
    ap.add_argument("--no-v-prime", action="store_true", help="do not reserve V' (its rows join the test pool)")
    ap.add_argument("--no-download", action="store_true", help="use cached files only")
    ap.add_argument("--out-root", type=Path, default=None, help="default results/real-check")
    a = ap.parse_args()
    names = a.datasets.split(",")
    try:
        targets = parse_targets(a.target, names)
        validate_run_id(a.run_id)
    except ValueError as e:
        ap.error(str(e))
    m = run_check(a.run_id, names, a.only.split(",") if a.only else None, key_kind=a.key, cache_dir=a.cache_dir,
                  targets=targets, n_train=a.n_train, v_prime=not a.no_v_prime, n_draws=a.draws,
                  download=not a.no_download, out_root=a.out_root)
    print(json.dumps({k: m.get(k) for k in ("complete", "all_hard_checks_passed", "recommendation")}))
    sys.exit(exit_code(m))


if __name__ == "__main__":
    main()
