r"""M4 reading R28-GATES: the replay gates' and Occam's failure and time-out shares by n and by (source machine, replay
machine) (PREREG.md:1061, "Reported beside the gates' readings, descriptive (Claude's choice, section 11): each replay
gate's and Occam's failure and time-out shares, by n and by (source machine, replay machine)"; PREREG.md:180).

    uv run --no-sync python -m analysis.gate_failures --run-id ID --gate-run RUN [--gate-run ...]
        [--gates-root results/raw/gates] [--out DIR]

**One reading, one implementation.** R28-GATES covers part of R28 (the M4 map's critic: "R28 and R28-GATES are
duplicates"), so this module is a wrapper over ``analysis.m4_failures``: the same reading of each gate run folder (its
whitelists, its checks before counting, among them that ``results.jsonl`` is the recorded copy, and its counting), with
the summary cut to what R28-GATES names. Per gate run x n x (source machine, machine): units and failed units by kind
(train_timeout, predict_timeout, cv_timeout, other), the time-out share of units, the edits with at least one failed or
time-out unit (child or parent; per n, and within each pair's row on that pair's units only), and for Occam the
reproduction units by B (Occam's pooled rows labelled where they include an exploratory B). The judge's runs are
refused here: its unparsable rate, the training-CV rejections and the abandoned-loop counts are R28's
(``analysis.m4_failures``).

**Role: descriptive**, as ``analysis.m4_failures``'s (the Occam B = 16 and B = 64 rows are exploratory gates, and
Occam's pooled rows that include them are labelled so).
``--out`` defaults to ``results/gate-failures/<run-id>``. It prints only ``wrote <out>``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from analysis import m4_failures as mf
from bottomless.seeds import REPO_ROOT
from harness.runner import RUN_ID_RE

FORMAT = "bottomless-m4-gate-failures-v1"
SCRIPT = "analysis/gate_failures.py"
READING = "R28-GATES"
EXPERIMENT = "gate-failures"
DEFAULT_GATES_ROOT = REPO_ROOT / "results" / "raw" / "gates"
DEFAULT_OUT_ROOT = REPO_ROOT / "results" / "gate-failures"
GATES = ("fresh-seed", "train-cv", "occam")  # the replay gates and Occam

RUN_KEYS = ("gate", "namespace", "machine", "session_machines", "results_sha256", "units_sha256", "decisions_sha256",
            "decide_pending")
ENTRY_KEYS = ("namespace", "n", "edits", "units", "by_pair", "failed", "failed_share", "timeouts", "timeout_share",
              "edits_with_failure", "edits_with_timeout", "edits_in_more_than_one_pair", "pooled_B", "pooled_label")
TOTAL_KEYS = ENTRY_KEYS + ("units_recorded", "units_listed", "units_unlisted", "units_unlisted_failed",
                           "units_in_more_than_one_n", "unit_counts_over_n")
REPRO_KEYS = ("units", "failed", "failed_share", "timeouts", "timeout_share", "failed_by_kind")
DROPPED_PROBLEMS = (mf.PROBLEM_CV_UNEXPLAINED, mf.PROBLEM_CV_NOT_REJECTED, mf.PROBLEM_PARSE)
STATISTICS = {
    "unit_per_n": mf.STATISTICS["unit_per_n"],
    "by_pair": mf.STATISTICS["by_pair"],
    "edits_with_failure": mf.STATISTICS["edits_with_failure"],
    "occam": "Occam: the reproduction units by B (units, failed, time-outs and failed units by kind, as by_pair counts "
             "them); describe units are in by_pair, under (null, null). Occam's by_pair rows, failed and time-out "
             "counts, shares and edit counts pool every B (pooled_B). B = 16 and 64 are exploratory gates (PREREG "
             "§7.2): where the pool includes one, pooled_label is 'includes exploratory B = ...' and summary.md labels "
             "the rows.",
}
NOT_SHOWN = mf.NOT_SHOWN + ("The judge's unparsable rate, the training-CV rejections for a failed CV and the "
                            "abandoned-loop counts are not here: they are R28's (analysis/m4_failures.py).",)


def _entry(x: dict, keys: tuple[str, ...]) -> dict:
    out = {k: x[k] for k in keys if k in x}
    if x.get("occam") is not None:
        out["occam_reproductions_by_B"] = {B: {"B": o["B"], "exploratory": o["exploratory"],
                                               **{k: o["reproduce"][k] for k in REPRO_KEYS}}
                                           for B, o in x["occam"].items()}
    return out


def project_run(r: dict) -> dict:
    """One run of ``analysis.m4_failures``'s summary cut to what R28-GATES names."""
    return {**{k: r[k] for k in RUN_KEYS}, "by_n": {k: _entry(x, ENTRY_KEYS) for k, x in r["by_n"].items()},
            "totals": _entry(r["totals"], TOTAL_KEYS),
            "problems": [p for p in r["problems"] if p not in DROPPED_PROBLEMS]}


def gate_of(gates_root: Path, run_id: str) -> object:
    """The gate a run folder's meta.json names (only that field is kept), before anything else is read."""
    p = Path(gates_root) / run_id / "meta.json"
    if not p.is_file():
        raise mf.Refused(f"{run_id}: no meta.json in its run folder")
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise mf.Refused(f"{run_id}/meta.json is not JSON") from None
    return d.get("gate") if isinstance(d, dict) else None


def reading(run_id: str, gate_runs: list[str], gates_root: Path, out: Path, argv: list[str], *,
            copies: dict[str, str] | None = None) -> dict[str, Path]:
    if not RUN_ID_RE.match(run_id):
        raise mf.Refused(f"{run_id!r} is not a run id")
    for r in gate_runs:
        if not RUN_ID_RE.match(r):
            raise mf.Refused(f"{r!r} is not a run id")
        g = gate_of(gates_root, r)
        if g not in GATES:
            raise mf.Refused(f"{r}: a {g!r} run; R28-GATES reads the replay gates and Occam only {GATES}")
    mf._check_out(out)
    started = datetime.now(timezone.utc).isoformat()
    roots = {"gates-root": Path(gates_root), "out": Path(out)}
    command = mf.shown_command("analysis.gate_failures", argv, roots)
    copies = mf.RECORDED_RESULTS_SHA256 if copies is None else copies
    runs, inputs = mf.build(Path(gates_root), gate_runs, copies)
    head = mf.summary_head(run_id, kind="part", fmt=FORMAT, reading=READING, script=SCRIPT)
    summary = {**head, "statistics": dict(STATISTICS), "not_shown": list(NOT_SHOWN), "gate_runs": list(gate_runs),
               "runs": {r: project_run(x) for r, x in runs.items()}}
    meta = {**mf.base_meta(run_id=run_id, command=command, started=started, inputs=inputs, roots=roots,
                           reading=READING, experiment=EXPERIMENT, script=SCRIPT, extra_scripts=(SCRIPT,)),
            "gates_root": mf.shown(gates_root, roots), "gate_runs": list(gate_runs),
            "recorded_results_sha256": {r: copies[r] for r in gate_runs},
            "raw_logs": [mf.shown(Path(gates_root) / r, roots) for r in gate_runs], "machine": summary["machine"]}
    return mf.write_outputs(out, summary, meta, title="Replay gates' and Occam's failures by n and machine pair "
                                                      "(R28-GATES)", command=command)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="analysis.gate_failures", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--gate-run", action="append", required=True, help="a gate run id (repeatable)")
    ap.add_argument("--gates-root", type=Path, default=DEFAULT_GATES_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="default: results/gate-failures/<run-id>")
    a = ap.parse_args(argv)
    out = a.out if a.out is not None else DEFAULT_OUT_ROOT / a.run_id
    try:
        reading(a.run_id, a.gate_run, a.gates_root, out, argv)
    except mf.Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"wrote {mf.shown(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
