"""M4 reading R32 (with Gap 22a's fix): the online gated arms' own counts, written to files, never to the console.

    uv run python -m analysis.m4_gated_counts --run-id <id> --loops-run <run> [--loops-run <run> ...]
        [--raw-root DIR] [--committed-root DIR] [--out DIR]

**Why it exists.** Amendment 32 (PREREG.md:1643-1645) says the gated arms' counts are read by
``analysis/gated_summary.py``. That tool prints every gated loop's counts as JSON to stdout and has no ``--out``
(``analysis/gated_summary.py:66-73``), so its output cannot be held and committed with a ``meta.json`` (runbook Gap 22).
This module leaves ``analysis/gated_summary.py`` unchanged and calls its ``gated_rows`` as it is
(``analysis/gated_summary.py:48-63``: one row per gated loop, through the frozen loader ``loop_summary.load_run``; other
loops are skipped), then writes the rows and their sums to files. The console gets fixed lines only.

**One namespace per call.** Rows of more than one data namespace (an SCM call and a real call together) are refused,
following the summaries' pooling rule (PREREG.md:1213). A row's namespace is its loop's ``spec.json`` ``namespace``
(the file ``load_run`` parsed). So the SCM gated run and the real gated run are two calls, each with its own ``--out``.

**Outputs** (``--out``, default ``results/gated-counts/<run_id>``; an existing folder is refused):

- ``rows.jsonl``: ``gated_rows()``'s rows exactly as ``gated_summary`` prints them, one per line, sorted by run id and
  loop id;
- ``summary.json`` (format ``bottomless-m4-gated-counts-v1``): per (run, arm, gate, n_val) the loops, the loops done,
  the sums over the group's loops of ``records.gate_counts``' six fields (``harness/records.py:504-513``) and of the
  records' outcome classes (``gated_summary.EDIT_CLASSES``), and three pooled shares over ``greedy_accepted``, labelled
  descriptive, all over every gated loop of the group, done or not, and the same again over the done loops alone
  (``done_only``) (``STATISTICS`` holds each statistic's text: Claude's proposal, since amendment 32 fixes no
  aggregate);
- ``summary.md``;
- ``meta.json``: git commit and dirty flags (``loop_summary.git_info``), PREREG.md's sha256, every input file's path
  and sha256 (each run's committed meta.json, partition.json and sessions.jsonl and raw ledger.jsonl, and each gated
  loop's spec.json, loop.json and proposals.jsonl, the files ``load_run`` reads for the rows), the sha256s of
  ``analysis/gated_summary.py`` and of this module, UTC times, the command and package versions.

Every path written is relative to the repository root; a file under a ``--raw-root`` or ``--committed-root`` outside
the repository is named relative to that root, as ``<raw-root>/...`` or ``<committed-root>/...`` (never an absolute or
home path). The console prints the input counts (loop runs, gated loops) and each file written with its sha256, never a
count of accepted or blocked edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import gated_summary as gs
from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT
from harness import records

FORMAT = "bottomless-m4-gated-counts-v1"
OUT_ROOT = REPO_ROOT / "results" / "gated-counts"
OUTPUTS = ("rows.jsonl", "summary.json", "summary.md", "meta.json")
COUNT_FIELDS = ("greedy_accepted", "gate_accepted", "gate_blocked", "with_failed_units", "gate_cpu_seconds",
                "gate_fits")  # records.gate_counts
SHARES = ("gate_accepted", "gate_blocked", "with_failed_units")  # each over greedy_accepted
RUN_FILES = (("committed", "meta.json"), ("committed", "partition.json"), ("committed", "sessions.jsonl"),
             ("raw", "ledger.jsonl"))
LOOP_FILES = ("spec.json", "loop.json", "proposals.jsonl")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
LF = "\n"

STATISTICS = {
    "status": "Claude's proposal: amendment 32 (PREREG.md:1643-1645) names the reader, analysis/gated_summary.py, but "
              "fixes no aggregate beyond its per-loop counts; every statistic below is descriptive",
    "groups": "one group per (run_id, arm, gate, n_val) of the gated rows (analysis/gated_summary.gated_rows); "
              "'loops' every gated loop of the group, 'loops_done' those whose loop.json says done",
    "sums": "sums over every gated loop of the group, done or not, of records.gate_counts' greedy_accepted (the "
            "proposals greedy would accept that the headroom rule let through, i.e. those the gate judged), "
            "gate_accepted, gate_blocked, with_failed_units, gate_cpu_seconds and gate_fits "
            "(harness/records.py:504-513), and of the records' outcome classes (gated_summary.EDIT_CLASSES)",
    "shares": "pooled ratios of the group's sums, each over the sum of greedy_accepted: gate_accepted / "
              "greedy_accepted, gate_blocked / greedy_accepted and with_failed_units / greedy_accepted; null when "
              "greedy_accepted sums to 0; no interval (descriptive)",
    "done_only": "the same loops count, sums, classes and shares over the group's done loops alone (loop.json says "
                 "done), beside the all-loops ones; they are equal when every gated loop of the group is done",
}


class Refused(ValueError):
    """The selection cannot be summarised as asked (module docstring)."""


# paths and hashes ---------------------------------------------------------------------------------------------------
def _rel(p: Path | str, roots: dict[str, Path] | None = None) -> str:
    """A path as written into an output: relative to the repository root; else relative to a named root
    (``<raw-root>/...``); else the file name alone (never an absolute or home path)."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    for label, root in (roots or {}).items():
        try:
            rest = p.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
        return f"<{label}>" if rest == "." else f"<{label}>/{rest}"
    return p.name


def _clean(msg: str, roots: dict[str, Path]) -> str:
    """A refusal message with every root's absolute path written as its label (the console names no home path)."""
    for label, root in roots.items():
        forms = {str(Path(root).resolve()), Path(root).resolve().as_posix()}
        if Path(root).is_absolute():
            forms |= {str(Path(root)), Path(root).as_posix()}
        for form in sorted(forms, key=len, reverse=True):
            msg = msg.replace(form, f"<{label}>")
    return msg


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha_bytes(Path(p).read_bytes())


def _command(argv: list[str], roots: dict[str, Path] | None = None) -> str:
    """The command line with every absolute path argument (also in ``--flag=value``) written as ``_rel`` writes it."""
    def one(x: str) -> str:
        flag, eq, val = x.partition("=")
        if eq and flag.startswith("--") and Path(val).is_absolute():
            return f"{flag}={_rel(val, roots)}"
        return _rel(x, roots) if Path(x).is_absolute() else x
    return "uv run python -m analysis.m4_gated_counts " + " ".join(one(x) for x in argv)


# the reading --------------------------------------------------------------------------------------------------------
def _spec(raw_root: Path, run_id: str, loop_id: str) -> dict:
    return records.read_json(Path(raw_root) / run_id / "loops" / loop_id / "spec.json")


def check_namespaces(rows: list[dict], specs: dict[tuple, dict]) -> str:
    """The one namespace of the rows; rows of more than one are refused (PREREG.md:1213)."""
    ns = sorted({specs[(r["run_id"], r["loop_id"])]["namespace"] for r in rows})
    if len(ns) > 1:
        raise Refused(f"the gated rows span namespaces {ns}; one namespace per call (PREREG.md:1213): run the SCM and "
                      "the real gated runs in separate calls, each with its own --out")
    return ns[0]


def _div(a, b):
    return None if not b else a / b


def _totals(rs: list[dict]) -> tuple[dict, dict, dict]:
    """The sums, outcome classes and pooled shares of some gated rows (``STATISTICS``)."""
    sums = {k: sum(r[k] for r in rs) for k in COUNT_FIELDS}
    sums["gate_cpu_seconds"] = float(sums["gate_cpu_seconds"])
    sums["gate_fits"] = int(sums["gate_fits"])
    classes = {c: sum(int(r["classes"][c]) for r in rs) for c in gs.EDIT_CLASSES}
    shares = {f"{k}_of_greedy_accepted": _div(sums[k], sums["greedy_accepted"]) for k in SHARES}
    return sums, classes, shares


def groups(rows: list[dict]) -> list[dict]:
    """Per (run_id, arm, gate, n_val): loops, loops done, the sums and the pooled shares over every gated loop, and the
    same over the done loops alone (``done_only``; ``STATISTICS``)."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["run_id"], r["arm"], r["gate"], int(r["n_val"]))].append(r)
    out = []
    for (run_id, arm, gate, n), rs in sorted(by.items()):
        sums, classes, shares = _totals(rs)
        done = [r for r in rs if r["done"]]
        d_sums, d_classes, d_shares = _totals(done)
        out.append({"run_id": run_id, "arm": arm, "gate": gate, "n_val": n, "loops": len(rs),
                    "loops_done": len(done), "sums": sums, "classes": classes, "shares": shares,
                    "shares_label": "descriptive",
                    "done_only": {"loops": len(done), "sums": d_sums, "classes": d_classes, "shares": d_shares,
                                  "shares_label": "descriptive"}})
    return out


def input_files(run_ids: list[str], rows: list[dict], raw_root: Path, committed_root: Path) -> list[dict]:
    """Every file ``load_run`` read that the rows rest on (module docstring), with its sha256 (a missing optional file,
    such as a run without a ledger, is skipped)."""
    roots = {"raw-root": Path(raw_root), "committed-root": Path(committed_root)}
    out = []
    for run_id in run_ids:
        for where, name in RUN_FILES:
            p = (Path(committed_root) if where == "committed" else Path(raw_root)) / run_id / name
            if p.is_file():
                out.append({"path": _rel(p, roots), "sha256": _sha_file(p)})
        for r in sorted((r for r in rows if r["run_id"] == run_id), key=lambda r: r["loop_id"]):
            for name in LOOP_FILES:
                p = Path(raw_root) / run_id / "loops" / r["loop_id"] / name
                if p.is_file():
                    out.append({"path": _rel(p, roots), "sha256": _sha_file(p)})
    return out


def summarise(run_ids: list[str], *, run_id: str, raw_root: Path = ls.RAW_ROOT,
              committed_root: Path = ls.COMMITTED_ROOT) -> dict:
    """The rows (``gated_summary.gated_rows``, sorted by run and loop), their namespace, groups and inputs. Refused when
    the runs hold no gated loop or the rows span namespaces."""
    run_ids = ls.unique_runs(run_ids)
    for rid in [run_id, *run_ids]:
        if not SAFE_ID.match(rid):
            raise Refused(f"{rid!r} is not a run id")
    roots = {"raw-root": Path(raw_root), "committed-root": Path(committed_root)}
    for rid in run_ids:
        if not (Path(raw_root) / rid / "loops").is_dir():
            raise Refused(f"no raw loop records for run {rid!r} under {_rel(Path(raw_root) / rid, roots)}")
    try:
        rows = gs.gated_rows(run_ids, Path(raw_root), Path(committed_root))
    except ls.SummaryRefused as e:
        raise Refused(_clean(str(e), roots)) from None
    if not rows:
        raise Refused(f"the runs {run_ids} hold no gated loop (harness.rules.GATED_ARMS)")
    rows = sorted(rows, key=lambda r: (r["run_id"], r["loop_id"]))
    specs = {(r["run_id"], r["loop_id"]): _spec(raw_root, r["run_id"], r["loop_id"]) for r in rows}
    namespace = check_namespaces(rows, specs)
    return {"format": FORMAT, "run_id": run_id, "reading": "R32 (with Gap 22a's fix)", "role": "descriptive",
            "exploratory": False, "namespace": namespace, "loops_runs": run_ids, "gated_loops": len(rows),
            "groups": groups(rows), "statistics": STATISTICS,
            "_rows": rows, "_specs": specs,
            "_inputs": input_files(run_ids, rows, Path(raw_root), Path(committed_root))}


# output -------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def render(s: dict, command: str) -> str:
    L = [f"# Gated arms' own counts: {s['run_id']}", "",
         "Generated by `analysis/m4_gated_counts.py` from `analysis/gated_summary.gated_rows` (amendment 32, "
         "PREREG.md:1643-1645); do not edit by hand. Descriptive: counts only, no score, label or gain.", "",
         f"- Namespace: {s['namespace']}.",
         f"- Loop runs: {', '.join(s['loops_runs'])}; {s['gated_loops']} gated loop(s) (other loops skipped).",
         "- The statistics are Claude's proposal (amendment 32 fixes no aggregate); their text is in summary.json's "
         "`statistics`.", "",
         "| run | arm | gate | n | loops (done) | greedy accepted | gate accepted | gate blocked | with failed units | "
         "gate CPU s | gate fits | gate accepted / greedy accepted | gate blocked / greedy accepted | "
         "failed units / greedy accepted |",
         "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for g in s["groups"]:
        x, sh = g["sums"], g["shares"]
        L.append(f"| {g['run_id']} | {g['arm']} | {g['gate']} | {g['n_val']} | {g['loops']} ({g['loops_done']}) | "
                 f"{x['greedy_accepted']} | {x['gate_accepted']} | {x['gate_blocked']} | {x['with_failed_units']} | "
                 f"{x['gate_cpu_seconds']:.1f} | {x['gate_fits']} | {_f(sh['gate_accepted_of_greedy_accepted'])} | "
                 f"{_f(sh['gate_blocked_of_greedy_accepted'])} | {_f(sh['with_failed_units_of_greedy_accepted'])} |")
    L += ["", "## Done loops only", "",
          "The same sums and shares over each group's done loops alone (`done_only` in summary.json).", "",
          "| run | arm | gate | n | done loops | greedy accepted | gate accepted | gate blocked | with failed units | "
          "gate CPU s | gate fits | gate accepted / greedy accepted | gate blocked / greedy accepted | "
          "failed units / greedy accepted |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for g in s["groups"]:
        d = g["done_only"]
        x, sh = d["sums"], d["shares"]
        L.append(f"| {g['run_id']} | {g['arm']} | {g['gate']} | {g['n_val']} | {d['loops']} | "
                 f"{x['greedy_accepted']} | {x['gate_accepted']} | {x['gate_blocked']} | {x['with_failed_units']} | "
                 f"{x['gate_cpu_seconds']:.1f} | {x['gate_fits']} | {_f(sh['gate_accepted_of_greedy_accepted'])} | "
                 f"{_f(sh['gate_blocked_of_greedy_accepted'])} | {_f(sh['with_failed_units_of_greedy_accepted'])} |")
    L += ["", "## Outcome classes (records per class, summed over the group's loops)", "",
          "| run | arm | gate | n | " + " | ".join(gs.EDIT_CLASSES) + " |",
          "|---|---|---|---:|" + "---:|" * len(gs.EDIT_CLASSES)]
    for g in s["groups"]:
        L.append(f"| {g['run_id']} | {g['arm']} | {g['gate']} | {g['n_val']} | "
                 + " | ".join(str(g["classes"][c]) for c in gs.EDIT_CLASSES) + " |")
    L += ["", "## What this does not show", "",
          "- No score, label, true gain or false-positive rate: the gate's verdicts are counted, not judged against "
          "the truth.",
          "- The shares are pooled ratios of sums over loops, with no interval; they are descriptive and test nothing.",
          "- The counts are the online gate's on the gated loops' own paths, which differ from their greedy partners' "
          "after the first stopped edit; they are not the offline gate evaluation's counts.",
          "- The main sums and the outcome classes include every gated loop of a group, done or not (`loops_done` "
          "says how many are done); the done-only table leaves the not-done ones out.", "",
          f"Command: `{command}`", ""]
    return LF.join(L)


def meta_of(s: dict, *, command: str, started: str) -> dict:
    specs = list(s["_specs"].values())
    prereg = REPO_ROOT / "PREREG.md"
    here = Path(__file__)
    return {"experiment": "m4-gated-counts", "run_id": s["run_id"], "generated_by": "analysis/m4_gated_counts.py",
            "reading": s["reading"], "role": s["role"], "exploratory": False,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "git": ls.git_info(), "prereg_sha256": _sha_file(prereg) if prereg.is_file() else None,
            "code_sha256": {"analysis/gated_summary.py": _sha_file(Path(gs.__file__)),
                            "analysis/m4_gated_counts.py": _sha_file(here)},
            "inputs": s["_inputs"], "loops_runs": s["loops_runs"], "namespace": s["namespace"],
            "instances": sorted({sp["instance_id"] for sp in specs}),
            "card_hashes": {k: sorted({sp["card_hash"] for sp in specs if sp["instance_id"] == k})
                            for k in sorted({sp["instance_id"] for sp in specs})},
            "n_val": sorted({int(sp["n_val"]) for sp in specs}), "draws": sorted({int(sp["draw"]) for sp in specs}),
            "arms": sorted({sp["arm"] for sp in specs}),
            "models_requested": sorted({str((sp.get("proposer") or {}).get("model")) for sp in specs}),
            "reasoning_effort": sorted({str((sp.get("proposer") or {}).get("reasoning_effort")) for sp in specs}),
            "K": sorted({int(sp["K"]) for sp in specs}),
            "history_window": sorted({json.dumps(sp.get("history_window"), sort_keys=True) for sp in specs}),
            "accept_precision": sorted({str(sp.get("accept_precision")) for sp in specs}),
            "prereg_version_of_loops": sorted({str(sp.get("prereg_version")) for sp in specs}),
            "packages": {"python": platform.python_version(), "numpy": np.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}


def _write(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return _sha_bytes(data)


def write(s: dict, out: Path, *, command: str, started: str) -> dict[str, str]:
    """The four outputs in ``out``, a new folder (refused if it exists); returns each file's sha256."""
    out = Path(out)
    if out.exists():
        raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
    out.mkdir(parents=True)
    rows = ls.committed(s["_rows"])
    body = ls.committed({k: v for k, v in s.items() if not k.startswith("_")})
    shas = {"rows.jsonl": _write(out / "rows.jsonl", "".join(json.dumps(r) + LF for r in rows)),
            "summary.json": _write(out / "summary.json", json.dumps(body, indent=1) + LF),
            "summary.md": _write(out / "summary.md", ls.committed(render(body, command)))}
    shas["meta.json"] = _write(out / "meta.json", json.dumps(ls.committed(meta_of(s, command=command,
                                                                                   started=started)), indent=1) + LF)
    return shas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this reading's run id")
    ap.add_argument("--loops-run", action="append", required=True, help="a gated loop run (repeatable; one namespace)")
    ap.add_argument("--raw-root", type=Path, default=ls.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=ls.COMMITTED_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="a new folder (default results/gated-counts/<run_id>)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = _command(argv, {"raw-root": a.raw_root, "committed-root": a.committed_root})
    out = a.out or OUT_ROOT / a.run_id
    try:
        if out.exists():
            raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
        s = summarise(a.loops_run, run_id=a.run_id, raw_root=a.raw_root, committed_root=a.committed_root)
        shas = write(s, out, command=command, started=started)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"inputs: {len(s['loops_runs'])} loop run(s), {s['gated_loops']} gated loop(s)")
    for name in OUTPUTS:
        print(f"wrote {_rel(out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
