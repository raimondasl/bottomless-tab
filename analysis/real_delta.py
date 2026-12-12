"""Freeze δ's headroom term per real dataset from the reference pairs (PREREG §5.11 "δ on real data"; freeze list
row 35, item 8), as ``analysis/delta_floor.py`` froze SCM's per instance.

Reads the committed record of one ``real.reference`` run, results/real-ref/<run>/ (meta.json, partition.json,
pairs-w<k>.jsonl, sessions-w<k>.jsonl), and writes results/real-delta/<run_id>/:
- ``delta_real.csv``, the frozen input of ``real.delta.headroom_term``: one row per dataset with its pins (OpenML id
  and version, target option, ``data_hash``, the reference draw's fingerprint), the missing-value rule, the rows,
  T_start and R_ref with their SEs, the reference entry, the headroom T_start − R_ref on the reference draw's test
  pool with its paired SE, and ``delta_headroom_term`` = 0.01 × the headroom. It is written only when every planned
  dataset has a finished pair with a reference and every check below passes; otherwise the summary says what is
  missing and the exit status is 1. Nothing is imputed.
- ``summary.md`` (per dataset, the checks, the compute, what this does not show) and ``meta.json`` (the freeze's own
  start, finish and exit reason; the source run's first start, last finish, each worker's last exit reason and its
  worker-hours, the pairs' unit and finalise seconds; no tokens and no cost).

The checks, every one of which must pass for anything to be frozen:
- the run is the one PREREG §5.11 asks for: its partition names exactly the six datasets (``REQUIRED_DATASETS``), with
  ``REQUIRED_TRIALS`` (200) TPE trials, the sandbox replay on and every pair replayed on the agents' approved image
  (``harness.config.APPROVED_IMAGE_ID``), with the G0 check's data hash recorded for every dataset; so a smoke run
  (fewer trials, no replay, other datasets) never becomes a loadable file;
- a clean tree by the runner's rule (``harness.gitstate``): ``git_dirty_tracked`` and ``git_untracked_code`` recorded
  and false in meta.json and in every session's start line, and every session's ``git_commit`` meta.json's, so all
  workers ran one commit;
- the G0 check, a run input of the clean-tree check at start: meta.json's ``g0_check`` sha256 that of the committed
  file (``real.reference.G0_CHECK``) now, and each dataset's recorded G0 data hash that file's;
- the pins: meta.json's ``key_fingerprint`` the master key's (``bottomless.seeds.MASTER_KEY_FINGERPRINT``); its
  ``prereg_sha256`` the current PREREG.md's (so a dated amendment between the pairs and the freeze stops it); one real
  code hash, meta.json's ``code_hash``, in every session's start line and every pair; each pair's units' code hashes
  exactly ``[meta.json's refhpo_code_hash]``; ``n_train`` 3,000 (``real.draws.N_TRAIN``) in meta.json and every pair;
  the library, ``sorted(refhpo.library())``, in meta.json and as every pair's entries;
- the replay's limits, the agents' N100 limits (PREREG §5.4): meta.json's predict-time rule
  ``harness.config.DEFAULTS["predict_time"]``, and each pair's limits ``real.reference.replay_limits`` at its test-pool
  rows (fit 300 s and 3 GB as ``harness.sandbox.Limits()``, to predict 30 s + 270 s per 10^6 rows, never below 60 s),
  in the pair and in every one of its replays, of which a pair replayed must record at least one;
- one record per dataset (repeats identical but for the file and finish time are used once; any other difference is
  ambiguous and left out, ``analysis.refhpo_summary.dedupe``);
- each pair's data_hash equal to the G0 check's; one image, one missing-value rule and one trial count across the run,
  equal to the partition's;
- each headroom equal to T_start − R_ref. A headroom at or below 0 is flagged, not refused (the SE term then always
  binds there).
The SE term is computed per edit when the label is made (``real.delta``), so it is not here.

    uv run python -m analysis.real_delta --run real-ref-YYYYMMDD --run-id real-delta-YYYYMMDD [--root DIR] [--out-root DIR]

No master seed, no dataset and no Docker are needed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from analysis.refhpo_summary import dedupe, read_jsonl
from bottomless import refhpo
from bottomless.seeds import MASTER_KEY_FINGERPRINT, REPO_ROOT
from harness.config import APPROVED_IMAGE_ID, DEFAULTS
from real.delta import CSV_FIELDS, HEADROOM_FRACTION, SE_MULT
from real.draws import N_TRAIN
from real.reference import G0_CHECK, PREREG_PATH, PRIMARY, g0_data_hashes, g0_sha256, pair_id, replay_limits

RUN_ROOT = REPO_ROOT / "results" / "real-ref"
OUT_ROOT = REPO_ROOT / "results" / "real-delta"
HEADROOM_TOL = 1e-9  # |headroom − (T_start − R_ref)|: both come from the same per-row losses
REQUIRED_DATASETS = frozenset(PRIMARY)  # PREREG §5.11's six
REQUIRED_TRIALS = refhpo.TRIALS
REQUIRED_IMAGE = APPROVED_IMAGE_ID  # the replay's image; None would mean no replay, which is refused
REQUIRED_KEY_FINGERPRINT = MASTER_KEY_FINGERPRINT
REQUIRED_N_TRAIN = N_TRAIN  # 3,000 (PREREG §5.11)
REQUIRED_PREDICT_TIME = DEFAULTS["predict_time"]  # the N100's frozen predict rule (PREREG §5.4)
GIT_FLAGS = ("git_dirty_tracked", "git_untracked_code")


def required_library() -> list[str]:
    """The reference library's entries, as ``real.reference`` records them."""
    return sorted(refhpo.library())


def prereg_sha256() -> str:
    return hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()


def g0_check() -> tuple[str, dict[str, str]]:
    """The committed G0 check now: its sha256 and each dataset's data hash."""
    return g0_sha256(G0_CHECK), g0_data_hashes(G0_CHECK)


def expected_limits(n_test: int) -> dict:
    """A pair's replay limits by the frozen rule at its test-pool rows (``real.reference.replay_limits``)."""
    return asdict(replay_limits(int(n_test)))


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    part = json.loads((run_dir / "partition.json").read_text(encoding="utf-8"))
    pairs = [{**p, "_source": f.name} for f in sorted(run_dir.glob("pairs-*.jsonl")) for p in read_jsonl(f)]
    sessions = [s for f in sorted(run_dir.glob("sessions-*.jsonl")) for s in read_jsonl(f)]
    return {"meta": meta, "partition": part, "pairs": pairs, "sessions": sessions}


def freeze(run: dict) -> dict:
    """The frozen rows (when complete) and every problem found (module docstring)."""
    meta, part = run["meta"], run["partition"]
    recs, dup, amb = dedupe(run["pairs"])
    by = {p["dataset"]: p for p in recs}
    planned = list(part["datasets"])
    problems = []
    if set(planned) != REQUIRED_DATASETS:
        problems.append(f"the partition's datasets {sorted(planned)} are not PREREG §5.11's {sorted(REQUIRED_DATASETS)}")
    if part.get("trials") != REQUIRED_TRIALS:
        problems.append(f"the partition's trial count {part.get('trials')} is not {REQUIRED_TRIALS}")
    if not part.get("replay"):
        problems.append("the partition ran without the sandbox replay")
    starts = [s for s in run["sessions"] if "started_utc" in s]  # a worker's start line (ends and errors have none)
    if not starts:
        problems.append("no session start line")
    unclean = [f for f in GIT_FLAGS if meta.get(f) is not False]
    if unclean:
        problems.append(f"meta.json does not record a clean tree ({unclean} not false; harness.gitstate)")
    dirty = sorted({str(s.get("worker")) for s in starts if any(s.get(f) is not False for f in GIT_FLAGS)})
    if dirty:
        problems.append(f"the sessions of workers {dirty} do not record a clean tree ({list(GIT_FLAGS)} not false)")
    commit = meta.get("git_commit")
    other = sorted({str(s.get("worker")) for s in starts if s.get("git_commit") != commit})
    if not commit or other:
        problems.append(f"the sessions of workers {other} ran another commit than meta.json's {commit!r}")
    g0_sha, g0_now = g0_check()
    if (meta.get("g0_check") or {}).get("sha256") != g0_sha:
        problems.append(f"meta.json's G0 check sha256 {str((meta.get('g0_check') or {}).get('sha256'))[:12]} is not the "
                        f"committed {G0_CHECK.name}'s {g0_sha[:12]}")
    problems += [f"{d}: meta.json's G0 data hash is not the committed G0 check's" for d in planned
                 if meta.get("datasets", {}).get(d, {}).get("g0_data_hash") not in (None, g0_now.get(d))]
    if meta.get("key_fingerprint") != REQUIRED_KEY_FINGERPRINT:
        problems.append(f"the key fingerprint {meta.get('key_fingerprint')!r} is not the master key's "
                        f"{REQUIRED_KEY_FINGERPRINT!r}")
    if meta.get("prereg_sha256") != prereg_sha256():
        problems.append(f"meta.json's PREREG sha256 {str(meta.get('prereg_sha256'))[:12]} is not the current "
                        f"PREREG.md's {prereg_sha256()[:12]}")
    code = meta.get("code_hash")
    codes = {s.get("code_hash") for s in starts} | {by[d].get("real_code_hash") for d in planned if d in by}
    if not code or codes - {code}:
        problems.append(f"the real code hash is not meta.json's {code!r} in every session and pair: "
                        f"{sorted(map(str, codes - {code}))}")
    units = meta.get("refhpo_code_hash")
    bad = [d for d in planned if d in by and by[d].get("code_hashes") != [units]]
    if not units or bad:
        problems.append(f"the units' code hashes are not [meta.json's refhpo_code_hash {units!r}] in the pairs of "
                        f"{bad}")
    bad = [d for d in planned if d in by and by[d].get("n_train") != REQUIRED_N_TRAIN]
    if meta.get("n_train") != REQUIRED_N_TRAIN or bad:
        problems.append(f"n_train is not {REQUIRED_N_TRAIN} (meta.json: {meta.get('n_train')}; pairs of {bad})")
    lib = required_library()
    bad = [d for d in planned if d in by and sorted(e.get("entry") for e in by[d].get("entries", [])) != lib]
    if meta.get("library") != lib or bad:
        problems.append(f"the library is not the reference library's {len(lib)} entries (meta.json: "
                        f"{'the same' if meta.get('library') == lib else 'other'}; pairs of {bad})")
    if (meta.get("replay_limits") or {}).get("predict_time") != REQUIRED_PREDICT_TIME:
        problems.append(f"meta.json's predict-time rule {(meta.get('replay_limits') or {}).get('predict_time')} is "
                        f"not the N100's {REQUIRED_PREDICT_TIME} (PREREG §5.4)")
    for d in planned:
        p = by.get(d)
        if p is None:
            continue
        if not isinstance(p.get("n_test"), int) or p["n_test"] <= 0:
            problems.append(f"{d}: the pair records no test-pool row count")
            continue
        want = expected_limits(p["n_test"])
        if p.get("replay_limits") != want:
            problems.append(f"{d}: the replay limits {p.get('replay_limits')} are not the agents' {want} at "
                            f"{p['n_test']} test-pool rows (PREREG §5.4)")
        elif not p.get("replays"):
            problems.append(f"{d}: the pair records no replay, so no limit was applied")
        elif any(r.get("predict_limit_s") != want["predict_seconds"] for r in p.get("replays", [])):
            problems.append(f"{d}: a replay ran under another predict limit than {want['predict_seconds']} s")
    problems += [f"{d}: no G0 data hash in the run's meta.json" for d in planned
                 if not meta.get("datasets", {}).get(d, {}).get("g0_data_hash")]
    problems += [f"{d}: no finished pair" for d in planned if d not in by and pair_id(d) not in amb]
    problems += [f"{a}: repeated records differ (ambiguous, left out)" for a in amb]
    problems += [f"{d}: a pair outside the partition" for d in by if d not in planned]
    for name, field, want, whose in (("image", "image_id", REQUIRED_IMAGE, "the agents' approved"),
                                     ("missing-value rule", "missing", part["missing"], "the partition's"),
                                     ("trial count", "trials", part["trials"], "the partition's")):
        seen = {json.dumps(by[d].get(field)) for d in planned if d in by}
        if len(seen) > 1:
            problems.append(f"more than one {name} across the run: {sorted(seen)}")
        if want is not None and seen and seen != {json.dumps(want)}:
            problems.append(f"the pairs' {name} {sorted(seen)} is not {whose} {want!r}")
    rows, flags = [], []
    for d in planned:
        p = by.get(d)
        if p is None:
            continue
        g0 = meta.get("datasets", {}).get(d, {}).get("g0_data_hash")
        if g0 is not None and p.get("data_hash") != g0:
            problems.append(f"{d}: data_hash differs from the G0 check's")
        if p.get("status") != "ok" or p.get("R_ref") is None:
            problems.append(f"{d}: no reference ({p.get('status')})")
            continue
        if "n_test" not in p:  # listed above
            continue
        h = p["headroom"]
        if abs(h - (p["T_start"] - p["R_ref"])) > HEADROOM_TOL:
            problems.append(f"{d}: headroom {h} is not T_start − R_ref ({p['T_start'] - p['R_ref']})")
        if h <= 0:
            flags.append(f"{d}: headroom {h:.6g} nats is at or below 0, so the SE term always binds there")
        rows.append({"dataset": d, "openml_id": p.get("openml_id"), "version": p.get("version"),
                     "target_option": p["target_option"], "data_hash": p["data_hash"],
                     "draw_fingerprint": p["draw_fingerprint"], "missing": p["missing"], "n_train": p["n_train"],
                     "n_test": p["n_test"], "T_start": p["T_start"], "T_start_se": p["T_start_se"],
                     "R_ref": p["R_ref"], "R_ref_se": p["R_ref_se"], "ref_entry": p["ref_entry"],
                     "headroom_nats": h, "headroom_paired_se": p["headroom_paired_se"],
                     "delta_headroom_term": HEADROOM_FRACTION * h})
    return {"rows": rows, "pairs": by, "planned": planned, "problems": problems, "flags": flags,
            "duplicates": dup, "complete": not problems and len(rows) == len(planned)}


def _fmt(x, nd: int = 6) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def summary_lines(run_name: str, run: dict, fr: dict) -> list[str]:
    meta, by = run["meta"], fr["pairs"]
    status = "complete: frozen" if fr["complete"] else "INCOMPLETE: nothing frozen"
    lines = [f"# δ's headroom term on real data: {run_name} ({status})", "",
             "Generated by `analysis/real_delta.py`; do not edit by hand.", "",
             "δ_real = max(1% of the dataset's headroom, 5 × the edit's paired SE of ΔT on the test-pool rows used for "
             "the label), which term binds being logged (PREREG §5.11; definition 5 per dataset). The headroom is "
             "T_start − R_ref on the dataset's dedicated reference draw (namespace `ref`, draw 0: 3,000 training rows, "
             "R_ref tuned on its 4,000 validation rows, both scored on its whole test pool; `real/reference.py`). The "
             "SE term is computed per edit when the label is made (`real/delta.py`).", "",
             f"- Source: `results/real-ref/{run_name}` at {str(meta.get('git_commit'))[:10]}"
             f"{'' if all(meta.get(f) is False for f in GIT_FLAGS) else ' (not a clean tree)'}; starter "
             f"`{meta.get('starter')}`; missing values "
             f"`{meta.get('missing')}`; {meta.get('trials')} TPE "
             f"trials per tuned entry; sandbox replay {'on' if meta.get('image_id') else 'off'}; PREREG sha256 "
             f"{str(meta.get('prereg_sha256'))[:12]}.",
             f"- Pairs: {len(fr['rows'])} with a reference of {len(fr['planned'])} planned."]
    secs = [by[d].get("unit_seconds", 0.0) + by[d].get("finalize_seconds", 0.0) for d in fr["planned"] if d in by]
    if secs:
        lines.append(f"- Compute: {sum(secs) / 3600:.2f} worker-hours over {len(secs)} pairs (unit and finalise time "
                     "as recorded in the pair records).")
    lines += ["", "| dataset | rows (dedup) | test pool | rows with a missing value (train / eval / test; cells "
                  "filled) | T_start ± SE | "
                  "R_ref ± SE | reference entry | headroom ± paired SE (nats) | 1% of headroom (δ term) | "
                  "entry chosen on the 4,000 eval rows | replay matched host |",
              "|---|---:|---:|---|---|---|---|---|---:|---|---|"]
    for d in fr["planned"]:
        p = by.get(d)
        if p is None:
            lines.append(f"| {d} | - | - | - | - | - | - | pending | - | - | - |")
            continue
        m = p.get("missing_rows", {})
        h = p.get("headroom")
        lines.append(f"| {d} | {p.get('rows_dedup', 0):,} | {p.get('n_test', 0):,} | {m.get('train')} / {m.get('eval')} / "
                     f"{m.get('test')}; {p.get('filled_cells')} | {_fmt(p['T_start'])} ± {_fmt(p['T_start_se'])} | "
                     f"{_fmt(p.get('R_ref'))} ± "
                     f"{_fmt(p.get('R_ref_se'))} | `{p.get('ref_entry')}` | {_fmt(h)} ± "
                     f"{_fmt(p.get('headroom_paired_se'))} | {_fmt(None if h is None else HEADROOM_FRACTION * h, 7)} "
                     f"| `{p.get('eval_selected_entry')}` | {p.get('ref_matches_host')} |")
    lines += ["", "## Checks", ""]
    lines += [f"- **Problem:** {x}." for x in fr["problems"]] or [
        f"- The run is PREREG §5.11's: the six datasets, {REQUIRED_TRIALS} trials, replayed on the approved image under "
        "the agents' N100 limits (PREREG §5.4), from a clean tree at one commit, with the master key, the current "
        "PREREG.md and the committed G0 check. "
        "Every dataset has one finished pair with a reference; data hashes equal the G0 check's; one real code hash "
        "(meta.json's) in every session and pair, the units' code hash meta.json's refhpo hash, n_train "
        f"{REQUIRED_N_TRAIN:,} and the whole library in every pair; one image, missing-value rule and trial count; "
        "each headroom equals T_start − R_ref."]
    lines += [f"- **Flag:** {x}." for x in fr["flags"]]
    if fr["duplicates"]:
        lines.append(f"- Repeated identical records, used once: {', '.join(fr['duplicates'])}.")
    lines += ["", "## What this does not show", "",
              "- The SE term: it depends on each edit and on the rows its label uses, so which term binds is known only "
              "per edit.",
              "- The headroom of any loop's own draw: one reference draw per dataset sets the scale of δ's first term, "
              "as SCM's admission headroom did; a loop's draw has its own T_0 and could have its own R_ref.",
              "- That R_ref is the best achievable: it is the best of a fixed library, and picking the lowest of about "
              "33 test-pool risks biases it slightly low; the entry chosen on the 4,000 validation rows is shown beside it.",
              "- The truth on real data is the test pool itself, a finite sample, so T_start and R_ref carry the SEs "
              "shown."]
    return lines


def source_run_times(run: dict, fr: dict) -> dict:
    """The source run's span, each worker's last exit reason and the worker-hours of the pairs used (CLAUDE.md's
    meta.json: timestamps, exit reason, CPU totals; the workers are single-threaded)."""
    starts = [s["started_utc"] for s in run["sessions"] if s.get("started_utc")]
    ends = [s for s in run["sessions"] if "exit_reason" in s]
    last = {}
    for s in ends:  # sessions in file order: a worker's later line wins
        last[str(s.get("worker"))] = s["exit_reason"]
    secs = {d: fr["pairs"][d].get("unit_seconds", 0.0) + fr["pairs"][d].get("finalize_seconds", 0.0)
            for d in fr["planned"] if d in fr["pairs"]}
    return {"source_started_utc": min(starts, default=None),
            "source_finished_utc": max((s["finished_utc"] for s in ends if s.get("finished_utc")), default=None),
            "source_exit_reasons": last, "source_worker_seconds": {d: round(x, 1) for d, x in secs.items()},
            "source_worker_hours": round(sum(secs.values()) / 3600, 3)}


def main() -> int:
    started = datetime.now(timezone.utc).isoformat()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the real.reference run id")
    ap.add_argument("--run-id", required=True, help="this freeze's run id")
    ap.add_argument("--root", type=Path, default=RUN_ROOT, help="the folder holding the run (default results/real-ref)")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = ap.parse_args()
    run = load_run(a.root / a.run)
    fr = freeze(run)
    out = a.out_root / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    if fr["complete"]:
        with (out / "delta_real.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(CSV_FIELDS), lineterminator="\n")
            w.writeheader()
            w.writerows(fr["rows"])
    lines = summary_lines(a.run, run, fr)
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    src = run["meta"]
    meta = {"experiment": "real-delta", "run_id": a.run_id, "source_run": a.run,
            "source": str((a.root / a.run).resolve().relative_to(REPO_ROOT.resolve()))
            if (a.root / a.run).resolve().is_relative_to(REPO_ROOT.resolve()) else "custom",
            "fraction": HEADROOM_FRACTION, "se_mult": SE_MULT, "complete": fr["complete"], "problems": fr["problems"],
            "flags": fr["flags"], "datasets": fr["planned"], "starter": src.get("starter"), "missing": src.get("missing"),
            "source_git_commit": src.get("git_commit"), "source_code_hash": src.get("code_hash"),
            "source_refhpo_code_hash": src.get("refhpo_code_hash"), "source_image_id": src.get("image_id"),
            "source_replay_limits": {d: p.get("replay_limits") for d, p in fr["pairs"].items()},
            "key_fingerprint": src.get("key_fingerprint"), "prereg_sha256": src.get("prereg_sha256"),
            **source_run_times(run, fr), "tokens": 0, "cost_usd": 0.0,
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")), "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "completed" if fr["complete"] else "incomplete: nothing frozen"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return 0 if fr["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
