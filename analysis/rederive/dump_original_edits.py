"""Dump the ORIGINAL evaluator's per-edit table, once, as the edit program's field-by-field target.

The re-derivation's edit program (analysis/rederive/edits.py, written blind) rebuilds every edit's gate scores and
decisions. No committed or 285H file holds the original's per-edit scores (docs/rederive/edits.md, open point 1), so
the main session runs the original code once and keeps its table: results/decisions.md, 2026-12-05 (evening),
"First-stage targets". This is the original program, not a new analysis, and it computes no paper number.

Tables, each rebuilt with the original's own call as its committed meta.json records it:
- `scm`, `scm-would-accept`, `real`: ``gates.evaluate.load_loops`` and ``build_table`` with the meta's input runs,
  settings (round-tripped through ``analysis.g3_runner.eval_settings``), the default gate settings (checked equal to
  the meta's), and the stored gate results the meta names (checked against the meta's sha256 pins);
- `nongrid-<run>` for m2-d2, m2-k300, m3-second-proposer: ``analysis.m4_nongrid_gates.read_loops`` and
  ``build_table`` with no external results, as that module's reading does.

The PREREG guard is called with the current PREREG.md's sha256; the meta records it beside the original run's.
The code's sha256 (gates/*.py, analysis/m4_nongrid_gates.py) is recorded beside the original's.

    uv run python -m analysis.rederive.dump_original_edits --out DIR [--tables T ...] [--raw-root results/raw/loops]

Outputs DIR/<table>/edits.jsonl (one line per edit in the table's row order: table, loop_id, a, instance_id, n,
draw, resolved, label, dT, delta_rule, scores, accepts, costs; +-inf as Infinity, NaN as null), DIR/<table>/table.json
(gates, flags, the evaluated loops), DIR/meta.json. A table whose edits.jsonl exists is skipped (resumable by table).
The console shows counts, paths and sha256s only. Runs on the 285H, which holds the arrays; single-threaded.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GRID = {"scm": "results/gates/m4-eval-scm-all-20261129",
        "scm-would-accept": "results/gates/m4-eval-scm-wouldaccept-20261129",
        "real": "results/gates/m4-eval-real-all-20261129"}
NONGRID = {"nongrid-m2-d2": "m2-d2", "nongrid-m2-k300": "m2-k300",
           "nongrid-m3-second-proposer": "m3-second-proposer"}
NONGRID_META = "results/m4-nongrid-gates/m4-nongrid-gates-20261129/{run}/meta.json"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canon(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


def repo_path(p: str) -> Path:
    """A meta's stored path (Windows separators; some written from the parent folder as ..\\bottomless\\...) as a path
    under this repository."""
    s = p.replace("\\", "/")
    for pre in ("../bottomless/", "./"):
        if s.startswith(pre):
            s = s[len(pre):]
    return ROOT / s


def num(x: float):
    x = float(x)
    if math.isnan(x):
        return None
    return x  # +-inf kept; json writes Infinity / -Infinity


def write_table(tab, table: str, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / "edits.partial.jsonl"
    with open(part, "w", encoding="utf-8", newline="") as fh:
        for i in range(len(tab.a)):
            row = {"table": table, "loop_id": str(tab.loop[i]), "a": int(tab.a[i]), "instance_id": str(tab.instance[i]),
                   "n": int(tab.n[i]), "draw": None if tab.draw is None else int(tab.draw[i]),
                   "resolved": bool(tab.resolved[i]), "label": bool(tab.label[i]) if tab.resolved[i] else None,
                   "dT": num(tab.dT[i]) if tab.resolved[i] else None,
                   "delta_rule": None if tab.delta_rule is None else tab.delta_rule[i],
                   "scores": {g: num(tab.scores[g][i]) for g in tab.gates},
                   "accepts": {g: bool(tab.accepts[g][i]) for g in tab.gates},
                   "costs": {g: {c: num(v[i]) for c, v in tab.costs[g].items()} for g in tab.gates}}
            fh.write(json.dumps(row, allow_nan=True) + "\n")
    info = {"table": table, "gates": list(tab.gates), "flags": tab.flags, "loops": tab.loops, "n_edits": len(tab.a)}
    with open(folder / "table.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(info, fh, indent=1, default=str)
    part.replace(folder / "edits.jsonl")
    return {"n_edits": len(tab.a), "n_loops": len(tab.loops or []), "gates": list(tab.gates),
            "edits_sha256": sha(folder / "edits.jsonl"), "table_sha256": sha(folder / "table.json")}


def grid_table(table: str, raw_root: Path, prereg: str) -> tuple[object, dict]:
    from analysis.g3_runner import eval_settings
    from gates import evaluate as gev
    from gates.scores import GateSettings

    meta = json.loads((ROOT / GRID[table] / "meta.json").read_text(encoding="utf-8"))
    s = eval_settings(meta["settings"])
    gs = GateSettings()
    if canon(gs.to_json()) != canon(meta["gate_settings"]):
        raise SystemExit(f"{table}: the default gate settings differ from the original run's")
    paths, pins = [], {}
    for p in meta["gate_results"]:
        rp = repo_path(p)
        want = meta["gate_results_sha256"][p]
        got = sha(rp)
        pins[rp.relative_to(ROOT).as_posix()] = {"pin": want, "found": got, "match": got == want}
        if got != want:
            raise SystemExit(f"{table}: {rp.relative_to(ROOT).as_posix()} is not the original run's input")
        paths.append(rp)
    rep: dict = {}
    loops = gev.load_loops(meta["input_runs"], raw_root, prereg_version=prereg, check_git=False, settings=s,
                           gate_settings=gs, exploratory=bool(meta["exploratory"]), report=rep)
    tab = gev.build_table(loops, gs, gev.read_results(paths))
    info = {"source_meta": GRID[table] + "/meta.json", "source_meta_sha256": sha(ROOT / GRID[table] / "meta.json"),
            "input_runs": meta["input_runs"], "gate_results": pins, "original_prereg": meta["prereg_version"],
            "original_code_sha256": meta.get("code_sha256"), "original_git": meta.get("git"),
            "loops_read": rep.get("loops"), "skipped": dict(rep.get("skipped") or {})}
    return tab, info


def nongrid_table(table: str, raw_root: Path, prereg: str) -> tuple[object, dict]:
    from analysis import m4_nongrid_gates as ng
    from gates import evaluate as gev
    from gates.scores import GateSettings
    from gates.prereg import require_frozen_prereg

    run = NONGRID[table]
    mp = ROOT / NONGRID_META.format(run=run)
    meta = json.loads(mp.read_text(encoding="utf-8"))
    require_frozen_prereg(prereg, check_git=False)
    s = ng.frozen_settings(int(meta["settings"]["bootstrap"]))
    if canon(s.to_json()) != canon(meta["settings"]):
        raise SystemExit(f"{table}: the frozen settings differ from the original run's")
    gs = GateSettings()
    if canon(gs.to_json()) != canon(meta["gate_settings"]):
        raise SystemExit(f"{table}: the default gate settings differ from the original run's")
    report = ng.new_report()
    tab = gev.build_table(ng.read_loops(run, raw_root, s, gs, report), gs, ())
    info = {"source_meta": mp.relative_to(ROOT).as_posix(), "source_meta_sha256": sha(mp), "input_run": run,
            "original_prereg": meta["prereg_version"], "original_code_sha256": meta.get("code_sha256"),
            "original_git": meta.get("git"), "loops_used": len(report["used"]),
            "skipped": dict(report["skipped"]), "outside_grid": dict(report["outside_grid"])}
    return tab, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tables", nargs="*", default=[*GRID, *NONGRID])
    ap.add_argument("--raw-root", default=str(ROOT / "results" / "raw" / "loops"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prereg = sha(ROOT / "PREREG.md")
    code = {p.relative_to(ROOT).as_posix(): sha(p)
            for p in [*sorted((ROOT / "gates").glob("*.py")), ROOT / "analysis" / "m4_nongrid_gates.py",
                      ROOT / "analysis" / "g3_runner.py", Path(__file__)]}
    mpath = out / "meta.json"
    meta = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {"tables": {}, "sessions": []}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                    text=True, cwd=ROOT).stdout.strip())
    except OSError:
        commit, dirty = None, None
    import numpy

    session = {"started_utc": datetime.now(timezone.utc).isoformat(), "git_commit": commit, "git_dirty_tracked": dirty,
               "argv": sys.argv[1:], "numpy": numpy.__version__, "python": sys.version.split()[0],
               "prereg_sha256": prereg, "code_sha256": code, "tables": []}
    for t in a.tables:
        if t not in GRID and t not in NONGRID:
            print(f"refused: unknown table {t}", file=sys.stderr)
            return 2
        if (out / t / "edits.jsonl").exists():
            print(f"{t}: done already, skipped")
            continue
        c0, w0 = time.process_time(), time.time()
        tab, info = (grid_table if t in GRID else nongrid_table)(t, Path(a.raw_root), prereg)
        res = write_table(tab, t, out / t)
        res.update(info, cpu_seconds=round(time.process_time() - c0, 1), wall_seconds=round(time.time() - w0, 1))
        meta["tables"][t] = res
        session["tables"].append(t)
        print(f"{t}: {res['n_edits']} edits, {res['n_loops']} loops, {len(res['gates'])} gates; "
              f"edits.jsonl {res['edits_sha256'][:16]}; {res['wall_seconds']} s")
        session["finished_utc"] = datetime.now(timezone.utc).isoformat()
        meta["sessions"] = [x for x in meta["sessions"] if x.get("started_utc") != session["started_utc"]] + [session]
        with open(mpath, "w", encoding="utf-8", newline="") as fh:
            json.dump(meta, fh, indent=1, default=str)
    print(f"wrote {out.as_posix()}/meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
