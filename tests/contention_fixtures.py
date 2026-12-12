"""Synthetic contention records for the sensitivity-reading tests: attempts.csv in ``analysis/pilot_contention.py``'s
own columns (its CSV_FIELDS), with busy and any_overlap set from the share as that script sets them, and the
meta.json beside it."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

from analysis.pilot_contention import CSV_FIELDS

NO_CONTAINER = "no container (the reply failed before training)"
BEFORE_COVERAGE = "container phase starts before the transcripts' coverage"
PILOT = "pilot-luna-20261010"


def att(loop: str, a: int, *, outcome: str = "valid", share: float | None = 0.0, n: int = 200,
        excluded: str | None = None) -> dict:
    """One attempts.csv row. An attempt left out of the record's analysis (``excluded``) has no share and blank
    flags; otherwise busy = share >= 0.5 and any_overlap = share > 0."""
    ok = excluded is None
    status = "valid" if outcome == "valid" else "failed"
    flag = (lambda x: int(x)) if ok else (lambda x: "")  # noqa: E731
    return {"loop_id": loop, "n_val": n, "a": a, "k": "", "tercile": 1 if ok else "", "status": status,
            "outcome": outcome, "failure_stage": "" if status == "valid" else "predict", "stage_reached": "",
            "predict_timeout_s": "", "tries": 1, "phase_start_utc": "", "phase_end_utc": "", "phase_seconds": "",
            "overlap_seconds": f"{100 * share:.3f}" if ok else "", "overlap_share": f"{share:.4f}" if ok else "",
            "overlap_uncapped_seconds": "", "overlap_nopoll_seconds": "",
            "busy": flag(ok and share >= 0.5), "any_overlap": flag(ok and share > 0),
            "busy_no_polls": flag(ok and share >= 0.5), "train_seconds": "", "predict_seconds": "",
            "excluded": excluded or ""}


def csv_text(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_record(folder: Path, rows: list[dict], *, run_id: str = "contention-test", pilot_run: str | None = PILOT,
                 coverage_end: str = "2026-10-12T18:08:34.882+00:00", meta: bool = True,
                 sha: str | None = None, busy_share: float | None = 0.5) -> Path:
    """attempts.csv (and, with ``meta``, a meta.json with the record and summarise blocks the rules read) in
    ``folder``; returns the CSV's path. ``sha`` overrides the SHA256 the meta.json holds; ``pilot_run`` or
    ``busy_share`` None leaves that field out of it."""
    folder.mkdir(parents=True, exist_ok=True)
    b = csv_text(rows).encode("utf-8")
    p = folder / "attempts.csv"
    p.write_bytes(b)
    if meta:
        s = {"pilot_run": pilot_run, "attempts_csv_sha256": sha or hashlib.sha256(b).hexdigest(),
             "busy_share_threshold": busy_share}
        (folder / "meta.json").write_text(json.dumps({
            "experiment": "contention", "run_id": run_id, "record": {"coverage_end_utc": coverage_end},
            "summarise": {k: v for k, v in s.items() if v is not None}}), encoding="utf-8")
    return p
