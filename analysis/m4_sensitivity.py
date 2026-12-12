"""M4 reading R45 (check): truncated loops, not-done loops and replacements, from committed loop summaries.

    uv run python -m analysis.m4_sensitivity --run-id <id> --summary <summary.json> [--summary ...]
        [--runlist results/g3-runlist/g3-runlist-20261127/runlist.json] [--out DIR]

**What it checks** (PREREG.md:1198-1201, section 9.4; :1203-1209, section 9.5; :1177; amendments 22 and 30; runbook
R45 and Gap 18; docs/g3-interface.md section 12.2). It reads ``analysis/loop_summary.py`` summary.json files only (no
raw record, no array), each file's path and sha256 recorded:

- each run's ``runs`` block (``analysis/loop_summary.py:1163-1170``: ``loops_in_config``, ``loops_started``,
  ``loops_done``, ``loops_pending``, ``not_started``);
- the per-loop rows of its ``loops`` block (``run_id``, ``loop_id``, ``done``, ``truncated``, ``n_val``; the same lines
  as loop_summary's loops.jsonl, which holds the done ones);
- whether every estimand group carries the ``no_truncated_loops`` and ``no_truncated_reads`` subsets
  (``analysis/loop_summary.py:94``, ``:864-881``): only the keys are looked at, never a value;
- the run-id list's ``replacements`` (``--runlist``, format ``bottomless-g3-runlist-v1``).

A run in several summaries must have the same ``runs`` entry in each, and a loop in several summaries the same row;
otherwise the call is refused. A summary that is a loop_summary sensitivity reading (an ``exclusion`` block: loops left
out) is refused, since its counts would not be the run's (Claude's choice). Each run's per-loop rows must number its
``loops_started`` and hold its ``loops_done`` done loops (refused otherwise).

**Definitions** (Claude's reading, also in summary.json's ``statistics``):
- *not done*: a started loop whose loop.json does not say done (loop_summary's ``loops_pending``). A loop of the
  config that never started (``not_started``) is counted apart: a block dropped before it started (amendment 29) is
  not "pending or abandoned" in PREREG.md:1207's sense.
- *truncated*: a loop row's ``truncated`` flag (loop.json; the flag G3's "without truncated loops" reads, interface
  13 item 13).
- *export input runs*: ``m2-f1-grid`` (the SCM gate export's input run) and ``m3-real-greedy`` (the real one). A run
  absent from every summary is reported as not given (null), never as having no truncated loop.

**Outputs** (``--out``, default ``results/m4-sensitivity/<run_id>``; an existing folder is refused): ``summary.json``
(format ``bottomless-m4-sensitivity-v1``), ``summary.md`` and ``meta.json``, every path in them relative to the
repository root (a file outside it by its name only). The console prints fixed lines only: the input counts; per run,
its loop counts (config, started, done, pending, not started); ``export input runs with a truncated loop: none|<runs>``
(and ``export input runs not in the summaries: <runs>`` when one is missing); ``loops not done: <n>``; and each file
written with its sha256. These are operational counts, never an estimate.

R45's contingent part (b), a non-confirmatory evaluator run on copies without the truncated loops' edits, is not here:
it is built only if this check finds a truncated loop in ``m3-real-greedy`` (the map's ordering, item 6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT

FORMAT = "bottomless-m4-sensitivity-v1"
RUNLIST_FORMAT = "bottomless-g3-runlist-v1"
OUT_ROOT = REPO_ROOT / "results" / "m4-sensitivity"
RUNLIST = REPO_ROOT / "results" / "g3-runlist" / "g3-runlist-20261127" / "runlist.json"
EXPORT_INPUT_RUNS = ("m2-f1-grid", "m3-real-greedy")  # the SCM and the real gate exports' input runs
OUTPUTS = ("summary.json", "summary.md", "meta.json")
RUN_KEYS = ("loops_in_config", "loops_started", "loops_done", "loops_pending", "not_started")
ROW_KEYS = ("run_id", "loop_id", "done", "truncated", "n_val")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
LF = "\n"

STATISTICS = {
    "status": "a check (role 'check'); the definitions are Claude's reading of PREREG.md:1201, :1207 and :1177",
    "not_done": "a started loop whose loop.json does not say done (loop_summary's loops_pending); loops of a config "
                "that never started are counted apart (not_started_total), since a block dropped before it started is "
                "not 'pending or abandoned' in PREREG.md:1207's sense",
    "truncated": "a loop row's truncated flag (from its loop.json), the flag G3's 'without truncated loops' reading "
                 "uses; truncated_by_n counts truncated loops per n_val among each run's started loops",
    "export_inputs_truncated": "per export input run (m2-f1-grid, m3-real-greedy), the ids of its truncated loops; "
                               "null when the run is in none of the summaries given",
    "estimand_subsets": "whether every estimand group of every summary carries loop_summary's no_truncated_loops and "
                        "no_truncated_reads subsets (keys only; no value is read)",
    "replacements": "the run-id list's replacements, as listed",
}


class Refused(ValueError):
    """The inputs cannot be checked as asked (module docstring)."""


# paths and hashes ---------------------------------------------------------------------------------------------------
def _rel(p: Path | str) -> str:
    """Relative to the repository root, or the file name alone for a path outside it (never absolute or home)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).name


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _command(argv: list[str]) -> str:
    def one(x: str) -> str:
        flag, eq, val = x.partition("=")
        if eq and flag.startswith("--") and Path(val).is_absolute():
            return f"{flag}={_rel(val)}"
        return _rel(x) if Path(x).is_absolute() else x
    return "uv run python -m analysis.m4_sensitivity " + " ".join(one(x) for x in argv)


def _load(path: Path) -> tuple[dict, dict]:
    """A JSON file and its {path, sha256}; refused when unreadable."""
    try:
        raw = Path(path).read_bytes()
        obj = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise Refused(f"{_rel(path)} cannot be read as JSON ({type(e).__name__})") from None
    if not isinstance(obj, dict):
        raise Refused(f"{_rel(path)} is not a JSON object")
    return obj, {"path": _rel(path), "sha256": _sha_bytes(raw)}


# the check ------------------------------------------------------------------------------------------------------------
def read_summary(path: Path) -> tuple[dict, dict]:
    s, ident = _load(path)
    if s.get("generated_by") != "analysis/loop_summary.py" or not isinstance(s.get("runs"), dict) or \
            not isinstance(s.get("loops"), list):
        raise Refused(f"{ident['path']} is not an analysis/loop_summary.py summary.json")
    if "exclusion" in s:
        raise Refused(f"{ident['path']} is a sensitivity summary (loops left out); pass the full summaries")
    return s, {**ident, "run_ids": list(s.get("run_ids") or []), "namespaces": list(s.get("namespaces") or []),
               "exploratory": bool(s.get("exploratory"))}


def read_runlist(path: Path) -> tuple[list, dict]:
    rl, ident = _load(path)
    if rl.get("format") != RUNLIST_FORMAT or not isinstance(rl.get("replacements"), list):
        raise Refused(f"{ident['path']} is not a run-id list ({RUNLIST_FORMAT}) with a replacements list")
    return rl["replacements"], ident


def merge(summaries: list[tuple[dict, dict]]) -> tuple[dict, dict, dict]:
    """The runs' entries, the loop rows (each once) and where each run was found; refused on any disagreement."""
    runs: dict[str, dict] = {}
    rows: dict[tuple, dict] = {}
    found: dict[str, list[int]] = defaultdict(list)
    for i, (s, ident) in enumerate(summaries):
        for rid, entry in s["runs"].items():
            if not SAFE_ID.match(str(rid)):
                raise Refused(f"{ident['path']} names a run that is not a run id")
            e = {k: entry.get(k) for k in RUN_KEYS}
            if rid in runs and runs[rid] != e:
                raise Refused(f"run {rid!r} has different loop counts in two summaries ({ident['path']})")
            runs[rid] = e
            found[rid].append(i)
        for r in s["loops"]:
            row = {k: r.get(k) for k in ROW_KEYS}
            key = (row["run_id"], row["loop_id"])
            if key in rows and rows[key] != row:
                raise Refused(f"loop {key[0]}/{key[1]} differs between two summaries ({ident['path']})")
            rows[key] = row
    for rid, e in runs.items():
        mine = [r for r in rows.values() if r["run_id"] == rid]
        if len(mine) != e["loops_started"] or sum(bool(r["done"]) for r in mine) != e["loops_done"]:
            raise Refused(f"run {rid!r}: the summaries' loop rows do not match its runs block")
    if {r["run_id"] for r in rows.values()} - set(runs):
        raise Refused("a loop row names a run that no summary's runs block holds")
    return runs, rows, found


def subsets_present(summaries: list[tuple[dict, dict]]) -> dict:
    groups = [g for s, _ in summaries for g in s.get("estimands") or []]
    have = sum(isinstance(g, dict) and "no_truncated_loops" in g and "no_truncated_reads" in g for g in groups)
    return {"groups": len(groups), "with_both_subsets": have, "all": have == len(groups)}


def check(summary_paths: list[Path], *, run_id: str, runlist: Path = RUNLIST) -> dict:
    if not SAFE_ID.match(run_id):
        raise Refused(f"{run_id!r} is not a run id")
    if not summary_paths:
        raise Refused("no --summary given")
    summaries = [read_summary(Path(p)) for p in summary_paths]
    if len({i["sha256"] for _, i in summaries}) < len(summaries):
        raise Refused("the same summary is given twice")
    replacements, rl_ident = read_runlist(Path(runlist))
    runs, rows, found = merge(summaries)
    per_run = {}
    for rid in sorted(runs):
        e = runs[rid]
        mine = sorted((r for r in rows.values() if r["run_id"] == rid), key=lambda r: r["loop_id"])
        by_n = Counter(int(r["n_val"]) for r in mine)
        trunc = Counter(int(r["n_val"]) for r in mine if r["truncated"])
        per_run[rid] = {"config": e["loops_in_config"], "started": e["loops_started"], "done": e["loops_done"],
                        "pending": list(e["loops_pending"] or []), "not_started": list(e["not_started"] or []),
                        "truncated_by_n": {str(n): trunc.get(n, 0) for n in sorted(by_n)},
                        "loops_by_n": {str(n): by_n[n] for n in sorted(by_n)},
                        "truncated_loops": [r["loop_id"] for r in mine if r["truncated"]],
                        "summaries": [summaries[i][1]["path"] for i in found[rid]]}
    export = {rid: (per_run[rid]["truncated_loops"] if rid in per_run else None) for rid in EXPORT_INPUT_RUNS}
    not_done = sum(len(v["pending"]) for v in per_run.values())
    not_started = sum(len(v["not_started"]) for v in per_run.values())
    subsets = subsets_present(summaries)
    exploratory = any(i["exploratory"] for _, i in summaries)
    out = {"format": FORMAT, "run_id": run_id, "reading": "R45 (part a)", "role": "check",
           "exploratory": exploratory,
           "summaries": [i for _, i in summaries], "runlist": rl_ident, "per_run": per_run,
           "export_inputs_truncated": export, "not_done_total": not_done, "not_started_total": not_started,
           "estimand_subsets": subsets, "replacements": replacements, "statistics": STATISTICS}
    out["conclusions"] = conclusions(out)
    return out


def conclusions(s: dict) -> list[str]:
    L = []
    trunc = [rid for rid, ids in s["export_inputs_truncated"].items() if ids]
    missing = [rid for rid, ids in s["export_inputs_truncated"].items() if ids is None]
    if trunc:
        L.append(f"Export input runs with a truncated loop: {', '.join(trunc)}. The export-based tests without "
                 f"truncated loops need the contingent non-confirmatory evaluator run on copies without those loops' "
                 f"edits (R45 part b).")
    clean = [rid for rid, ids in s["export_inputs_truncated"].items() if ids == []]
    if clean:
        L.append(f"Export input runs with no truncated loop: {', '.join(clean)}. Their gate copies without truncated "
                 f"loops' edits are the copies themselves, so no filtered evaluator run is needed for them.")
    if missing:
        L.append(f"Export input runs not in the summaries given: {', '.join(missing)}; nothing is concluded for them.")
    if s["not_done_total"]:
        L.append(f"{s['not_done_total']} started loop(s) are not done. The reading with not-done loops at their last "
                 f"nested K (PREREG.md:1207) needs a new reader: loop_summary.loop_row computes reads for done loops "
                 f"only (analysis/loop_summary.py:614).")
    else:
        L.append("No started loop is not done, so the reading with not-done loops at their last nested K "
                 "(PREREG.md:1207) has no loop to add and equals the primary reading.")
    if s["not_started_total"]:
        L.append(f"{s['not_started_total']} loop(s) of the configs never started (listed per run); Claude's reading: "
                 f"a loop that never started is not a not-done loop in PREREG.md:1207's sense.")
    if s["replacements"]:
        L.append(f"The run-id list holds {len(s['replacements'])} replacement(s): the reading without approved "
                 f"replacements (PREREG.md:1177) leaves them out.")
    else:
        L.append("The run-id list holds no replacement, so the reading without approved replacements (PREREG.md:1177) "
                 "is the primary reading.")
    sub = s["estimand_subsets"]
    L.append(f"Estimand groups carrying both truncation subsets (no_truncated_loops, no_truncated_reads): "
             f"{sub['with_both_subsets']} of {sub['groups']}" + (" (all)." if sub["all"] else " (not all)."))
    return L


# output ---------------------------------------------------------------------------------------------------------------
def render(s: dict, command: str) -> str:
    L = [f"# Sensitivity check (truncation, not-done loops, replacements): {s['run_id']}", "",
         "Generated by `analysis/m4_sensitivity.py` from committed `analysis/loop_summary.py` summaries; do not edit "
         "by hand. A check (R45, part a): operational counts only, no estimate.", ""]
    if s["exploratory"]:
        L += ["**EXPLORATORY: at least one input summary pools namespaces (loop_summary --exploratory).**", ""]
    L += ["## Inputs", ""]
    L += [f"- `{i['path']}` ({', '.join(i['run_ids'])}; namespaces {', '.join(i['namespaces'])}), sha256 "
          f"`{i['sha256'][:12]}…`" for i in s["summaries"]]
    L += [f"- Run-id list `{s['runlist']['path']}`, sha256 `{s['runlist']['sha256'][:12]}…`.", "",
          "## Loops per run", "",
          "| run | in config | started | done | pending | not started | loops by n | truncated by n |",
          "|---|---:|---:|---:|---:|---:|---|---|"]
    for rid, v in s["per_run"].items():
        cfg = "—" if v["config"] is None else v["config"]
        L.append(f"| {rid} | {cfg} | {v['started']} | {v['done']} | {len(v['pending'])} | {len(v['not_started'])} | "
                 + ", ".join(f"{n}: {c}" for n, c in v["loops_by_n"].items()) + " | "
                 + (", ".join(f"{n}: {c}" for n, c in v["truncated_by_n"].items()) or "—") + " |")
    L += ["", "## Export input runs", ""]
    for rid, ids in s["export_inputs_truncated"].items():
        L.append(f"- `{rid}`: " + ("not in the summaries given" if ids is None else
                                    "no truncated loop" if not ids else ", ".join(f"`{x}`" for x in ids)))
    L += ["", "## Conclusions", ""] + [f"- {x}" for x in s["conclusions"]]
    L += ["", "## What this does not show", "",
          "- It reads loop counts and flags only: no estimand, test or gate result is recomputed here. The estimands "
          "without truncated loops are loop_summary's own subsets; the export-based tests without truncated loops "
          "come from the evaluator run of R45 part b, if one is needed.",
          "- A loop's `truncated` flag is its loop.json's; a run absent from every summary is not checked.", "",
          f"Command: `{command}`", ""]
    return LF.join(L)


def meta_of(s: dict, *, command: str, started: str) -> dict:
    prereg = REPO_ROOT / "PREREG.md"
    return {"experiment": "m4-sensitivity", "run_id": s["run_id"], "generated_by": "analysis/m4_sensitivity.py",
            "reading": s["reading"], "role": s["role"], "exploratory": s["exploratory"],
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "git": ls.git_info(),
            "prereg_sha256": _sha_bytes(prereg.read_bytes()) if prereg.is_file() else None,
            "code_sha256": {"analysis/m4_sensitivity.py": _sha_bytes(Path(__file__).read_bytes())},
            "inputs": [{"path": i["path"], "sha256": i["sha256"]} for i in s["summaries"]]
            + [{"path": s["runlist"]["path"], "sha256": s["runlist"]["sha256"]}],
            "loop_runs": sorted(s["per_run"]),
            "packages": {"python": platform.python_version(), "numpy": np.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}


def _write(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return _sha_bytes(data)


def write(s: dict, out: Path, *, command: str, started: str) -> dict[str, str]:
    out = Path(out)
    if out.exists():
        raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
    out.mkdir(parents=True)
    body = ls.committed(s)
    shas = {"summary.json": _write(out / "summary.json", json.dumps(body, indent=1) + LF),
            "summary.md": _write(out / "summary.md", ls.committed(render(body, command)))}
    shas["meta.json"] = _write(out / "meta.json", json.dumps(ls.committed(meta_of(s, command=command,
                                                                                   started=started)), indent=1) + LF)
    return shas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this check's run id")
    ap.add_argument("--summary", action="append", type=Path, required=True,
                    help="an analysis/loop_summary.py summary.json (repeatable)")
    ap.add_argument("--runlist", type=Path, default=RUNLIST, help="the G3 run-id list (its replacements)")
    ap.add_argument("--out", type=Path, default=None, help="a new folder (default results/m4-sensitivity/<run_id>)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = _command(argv)
    out = a.out or OUT_ROOT / a.run_id
    try:
        if out.exists():
            raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
        s = check(a.summary, run_id=a.run_id, runlist=a.runlist)
        shas = write(s, out, command=command, started=started)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"inputs: {len(s['summaries'])} summaries, {len(s['per_run'])} loop runs")
    for rid, v in s["per_run"].items():
        cfg = "unknown" if v["config"] is None else v["config"]
        print(f"run {rid}: config {cfg}, started {v['started']}, done {v['done']}, pending {len(v['pending'])}, "
              f"not started {len(v['not_started'])}")
    trunc = [rid for rid, ids in s["export_inputs_truncated"].items() if ids]
    missing = [rid for rid, ids in s["export_inputs_truncated"].items() if ids is None]
    print(f"export input runs with a truncated loop: {', '.join(trunc) or 'none'}")
    if missing:
        print(f"export input runs not in the summaries: {', '.join(missing)}")
    print(f"loops not done: {s['not_done_total']}")
    for name in OUTPUTS:
        print(f"wrote {_rel(out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
