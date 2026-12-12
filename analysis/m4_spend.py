"""The study's recorded API spend and the paid runs' CPU, read from ``results/costs.csv`` (M4; the paper's Statements
and Supplement S11.5).

    uv run python -m analysis.m4_spend --run-id m4-spend-YYYYMMDD [--costs results/costs.csv] [--out <folder>]

**What it reads.** One committed file, ``results/costs.csv`` (append-only, one row per paid call batch,
CLAUDE.md "Paid runs"), and nothing else: no loop record, score, label, gate reading or estimand. It writes
``summary.json``, ``summary.md`` and ``meta.json`` to ``results/m4-spend/<run_id>/`` (or ``--out``).

**What it sums** (accounting, not an estimate: no interval, no test):

- *Spend* per row by ``harness.llm.spent_usd``'s rule, the larger of ``cost_usd_list`` and ``cost_usd_billed_est``.
  Calls of unknown cost are already at their worst-case price in those columns. The total is checked against
  ``harness.llm.spent_usd`` on the same file and refused if the two differ by more than 1e-9 dollars.
- *Rows, calls, spend and CPU core-hours* in total, by milestone and by (milestone, experiment).
- *CPU core-hours* as recorded on the paid rows. A run with no paid call (the scripted controls, the reference
  fits, the offline replays) has no row, so it is not in this total; ``cpu_core_hours_whole`` is the total rounded
  to whole hours, for print.
- *Returned model strings* per (provider, model requested): the rows, each distinct non-empty ``model_returned``
  with its row count, the rows that record none, and whether every recorded string equals the one requested.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from analysis import loop_summary as ls
from analysis import m4_fpr_slow as fs
from harness import llm

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "m4-spend"
FORMAT = "bottomless-m4-spend-v1"
ROLE = "accounting (not an estimate: no interval and no test)"
COSTS = REPO_ROOT / "results" / "costs.csv"
OUT_ROOT = REPO_ROOT / "results" / "m4-spend"
PREREG_PATH = REPO_ROOT / "PREREG.md"
LF = "\n"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
TOL_USD = 1e-9
COMMAND_FORM = ("effective: rebuilt from the parsed arguments, an argument at its default left out, paths relative to "
                "the repository root; argv holds the arguments as typed, each path value relative to the repository "
                "root")
NEEDED = ("milestone", "experiment", "provider", "model_requested", "model_returned", "n_calls", "cost_usd_list",
          "cost_usd_billed_est", "cpu_core_hours")
DOES_NOT_SHOW = (
    "the CPU of runs with no paid call (the scripted controls, the reference fits, the offline replays and "
    "scoring), which have no row in costs.csv",
    "what a provider finally billed: the spend is the larger of the list cost and the billed estimate per row",
)


class Refused(ValueError):
    """The costs file cannot be summed as asked."""


def _num(x: str, what: str, *, integer: bool = False) -> float:
    if x is None or x.strip() == "":
        return 0
    try:
        v = int(x) if integer else float(x)
    except ValueError:
        raise Refused(f"{what} is not a number") from None
    if not math.isfinite(v) or v < 0:
        raise Refused(f"{what} is not a finite non-negative number")
    return v


def row_usd(row: dict) -> float:
    """harness.llm.spent_usd's rule for one row."""
    return max(_num(row.get("cost_usd_list"), "cost_usd_list"),
               _num(row.get("cost_usd_billed_est"), "cost_usd_billed_est"))


def parse(raw: bytes) -> list[dict]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("the costs file is not UTF-8") from None
    rd = csv.DictReader(io.StringIO(text, newline=""))
    missing = [c for c in NEEDED if c not in (rd.fieldnames or [])]
    if missing:
        raise Refused(f"the costs file lacks the columns {missing}")
    rows = list(rd)
    if not rows:
        raise Refused("the costs file has no rows")
    for i, r in enumerate(rows, start=2):
        if not (r.get("milestone") or "").strip() or not (r.get("experiment") or "").strip():
            raise Refused(f"line {i} has no milestone or experiment")
    return rows


def _acc() -> dict:
    return {"rows": 0, "n_calls": 0, "usd": 0.0, "cpu_core_hours": 0.0}


def _add(a: dict, r: dict) -> None:
    a["rows"] += 1
    a["n_calls"] += int(_num(r.get("n_calls"), "n_calls", integer=True))
    a["usd"] += row_usd(r)
    a["cpu_core_hours"] += _num(r.get("cpu_core_hours"), "cpu_core_hours")


def summarise(rows: list[dict]) -> dict:
    total, by_m, by_e = _acc(), defaultdict(_acc), defaultdict(_acc)
    models: dict[tuple, dict] = {}
    for r in rows:
        _add(total, r)
        _add(by_m[r["milestone"]], r)
        _add(by_e[(r["milestone"], r["experiment"])], r)
        k = (r["provider"], r["model_requested"])
        m = models.setdefault(k, {"rows": 0, "returned": Counter(), "rows_without_returned": 0})
        m["rows"] += 1
        ret = (r.get("model_returned") or "").strip()
        if ret:
            m["returned"][ret] += 1
        else:
            m["rows_without_returned"] += 1
    total["cpu_core_hours_whole"] = int(round(total["cpu_core_hours"]))
    return {
        "total": total,
        "by_milestone": [{"milestone": k, **v} for k, v in sorted(by_m.items())],
        "by_experiment": [{"milestone": k[0], "experiment": k[1], **v} for k, v in sorted(by_e.items())],
        "models": [{"provider": k[0], "model_requested": k[1], "rows": v["rows"],
                    "returned": dict(sorted(v["returned"].items())),
                    "rows_without_returned": v["rows_without_returned"],
                    "returned_matches_requested": all(s == k[1] for s in v["returned"])}
                   for k, v in sorted(models.items())],
    }


def _f(x: float, d: int = 4) -> str:
    return f"{x:,.{d}f}"


def render(summary: dict, meta: dict) -> str:
    t = summary["total"]
    out = [f"# Recorded spend and paid-run CPU: {meta['run_id']}", "",
           f"Generated by `analysis/m4_spend.py` (`{meta['command']}`); do not edit by hand. Role: {ROLE}. It reads "
           f"`{meta['inputs'][0]['path']}` only (sha256 `{meta['inputs'][0]['sha256']}`, {t['rows']} rows).", "",
           "Spend per row is the larger of the list cost and the billed estimate (`harness.llm.spent_usd`'s rule); "
           "calls of unknown cost are at their worst-case price.", "",
           f"- Total recorded spend: **${_f(t['usd'])}** over {t['rows']:,} rows and {t['n_calls']:,} calls.",
           f"- CPU core-hours recorded on the paid rows: **{_f(t['cpu_core_hours'], 2)}** "
           f"(whole hours: {t['cpu_core_hours_whole']:,}).", "",
           "## By milestone", "", "| milestone | rows | calls | spend ($) | CPU core-hours |", "|---|---:|---:|---:|---:|"]
    out += [f"| {r['milestone']} | {r['rows']:,} | {r['n_calls']:,} | {_f(r['usd'])} | {_f(r['cpu_core_hours'], 2)} |"
            for r in summary["by_milestone"]]
    out += ["", "## By experiment", "", "| milestone | experiment | rows | calls | spend ($) | CPU core-hours |",
            "|---|---|---:|---:|---:|---:|"]
    out += [f"| {r['milestone']} | `{r['experiment']}` | {r['rows']:,} | {r['n_calls']:,} | {_f(r['usd'])} | "
            f"{_f(r['cpu_core_hours'], 2)} |" for r in summary["by_experiment"]]
    out += ["", "## Returned model strings", "",
            "| provider | model requested | rows | returned (rows) | rows with none | all equal requested |",
            "|---|---|---:|---|---:|---|"]
    for m in summary["models"]:
        ret = "; ".join(f"`{k}` ({v:,})" for k, v in m["returned"].items()) or "none"
        out.append(f"| {m['provider']} | `{m['model_requested']}` | {m['rows']:,} | {ret} | "
                   f"{m['rows_without_returned']:,} | {m['returned_matches_requested']} |")
    out += ["", "## What it does not show", ""] + [f"- {x}." for x in DOES_NOT_SHOW]
    return LF.join(out) + LF


def run(run_id: str, *, costs: Path = COSTS, out: Path | None = None, argv: list[str] | None = None) -> dict:
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not fs.SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    costs = Path(costs)
    try:
        raw = costs.read_bytes()
    except OSError as e:
        raise Refused(f"the costs file cannot be read ({type(e).__name__})") from None
    rows = parse(raw)
    summary = summarise(rows)
    check = llm.spent_usd(costs)
    if abs(check - summary["total"]["usd"]) > TOL_USD:
        raise Refused("the total differs from harness.llm.spent_usd on the same file")
    summary = {"format": FORMAT, "run_id": run_id, "role": ROLE, **summary, "does_not_show": list(DOES_NOT_SHOW)}
    command = f"uv run python -m analysis.m4_spend --run-id {run_id}"
    if costs.resolve() != COSTS.resolve():
        command += f" --costs {fs._rel(costs)}"
    if out.resolve() != (OUT_ROOT / run_id).resolve():
        command += f" --out {fs._rel(out)}"
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "format": FORMAT, "generated_by": "analysis/m4_spend.py",
            "role": ROLE, "git": fs.git_record(),
            "prereg": {"path": "PREREG.md", "sha256": fs._sha(PREREG_PATH.read_bytes())},
            "code_sha256": {"analysis/m4_spend.py": fs._sha((REPO_ROOT / "analysis/m4_spend.py").read_bytes())},
            "command": command, "command_form": COMMAND_FORM,
            "argv": None if argv is None else fs.typed_args(argv, (costs, out)),
            "packages": fs._packages(),
            "inputs": [{"role": "costs", "path": fs._rel(costs), "sha256": fs._sha(raw), "rows": len(rows),
                        "committed_unchanged": fs._committed_unchanged(costs)}],
            "spent_usd_check": check, "out": fs._rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": fs._sha(sj), "summary.md": fs._sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((fs._rel(out / name), fs._sha(b)))
    return {"rows": len(rows), "costs": fs._rel(costs), "written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--costs", type=Path, default=COSTS, help="default results/costs.csv")
    ap.add_argument("--out", type=Path, default=None, help="default results/m4-spend/<run_id>")
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        res = run(a.run_id, costs=a.costs, out=a.out, argv=typed)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value
        print(f"failed: {type(e).__name__}", file=sys.stderr)
        return 3
    print(f"read {res['rows']} rows from {res['costs']}")
    for path, sha in res["written"]:
        print(f"wrote {path} sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
