"""The gate counts of M3's online gated arms (PREREG §7.5; harness/gated.py), beside the frozen loop summary.

    uv run python -m analysis.gated_summary --run-id <run_id> [--run-id <run_id> ...]

``analysis/loop_summary.py`` and ``analysis/loop_replay.py`` are frozen by hash (PREREG section 8; the freeze record's
``ANALYSIS_FILES``), so a gated loop's own counts are read here, with the frozen loader (``loop_summary.load_run``),
and nothing in those two files changes. The frozen summary reads a gated loop's logged ``accepted`` flags and
incumbent path as it reads any loop's. The frozen replay knows nothing of the gate: on a gated loop it would replay
greedy alone, so a gated run is never passed to it (a replay of a gated loop reads the gate's logged verdicts through
``harness.rules.replay_accepts``, which refuses any verdict the loop never logged).

Per gated loop: the proposals greedy would accept that the headroom rule let through (``greedy_accepted``: those the
gate judged), of those the ones the gate accepted (``gate_accepted``: the loop's accepted edits) and stopped
(``gate_blocked``), those with a failed gate unit, and the gate's container seconds and fits (``records.gate_counts``).
Per record, ``edit_class`` tells the outcomes apart. Reads only raw records; counts only (no score, label or gain).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from analysis.loop_summary import COMMITTED_ROOT, RAW_ROOT, load_run
from harness import records, rules

EDIT_CLASSES = ("index0", "failed", "greedy_rejected", "headroom_blocked", "gate_blocked", "accepted")


def edit_class(rec: dict) -> str:
    """One record's outcome: the starting incumbent, a failure, a valid proposal greedy rejected, one the predict
    headroom rule blocked, one the gate stopped, or one accepted (in a gated loop: greedy and the gate both accepted
    it)."""
    if rec["a"] == 0:
        return "index0"
    if rec["status"] != "valid":
        return "failed"
    if rec.get("accepted"):
        return "accepted"
    if rec.get("accept_blocked"):
        return "headroom_blocked"
    if rec.get("gate_blocked"):
        return "gate_blocked"
    return "greedy_rejected"


def gated_rows(run_ids: list[str], raw_root: Path = RAW_ROOT, committed_root: Path = COMMITTED_ROOT) -> list[dict]:
    """One row per gated loop of the runs (other loops are skipped): its identity, whether it is done, its gate counts
    and its records' outcome classes."""
    out = []
    for run_id in dict.fromkeys(run_ids):
        for lg in load_run(run_id, raw_root, committed_root).loops:
            arm = lg.spec["arm"]
            if not rules.is_gated(arm):
                continue
            classes = {c: 0 for c in EDIT_CLASSES}
            for r in lg.records:
                classes[edit_class(r)] += 1
            out.append({"run_id": run_id, "loop_id": lg.loop_id, "arm": arm, "gate": rules.GATED_ARMS[arm],
                        "instance_id": lg.spec["instance_id"], "draw": lg.spec["draw"], "n_val": lg.n,
                        "done": lg.done, **records.gate_counts(lg.records), "classes": classes})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", action="append", required=True)
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=COMMITTED_ROOT)
    a = ap.parse_args(argv)
    print(json.dumps(gated_rows(a.run_id, a.raw_root, a.committed_root), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
