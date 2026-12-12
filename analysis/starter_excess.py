"""The pilot's correlation between E1 and the starter's own validation excess, re-derived by a committed script
(``docs/prereg-freeze-list.md`` row 79 and Part 1 item 11, decided 2026-10-15; ``results/decisions.md`` 2026-10-14
(night), reading 2 and proposal 8).

    uv run python analysis/starter_excess.py --run-id starter-excess-<date> [--loops results/loops/<run>/loops.jsonl ...]
        [--raw-root results/raw/loops]

G1's verification found, with a script of its own that was not committed, that the pilot's 8 n = 200 V sets happened
to favour the starter (mean z −0.62) and that E1 correlated 0.62 with the starter's V excess. Row 79 asks for the
correlation to be re-derived by a committed script before it enters PREREG's text. This is that script.

- **Loops.** Done loops at n = 200 with a K = 100 read (truncated reads included, and counted), from the committed
  ``loops.jsonl`` of the runs named; by default ``pilot-luna-20261010`` and ``pilot-controls-20261010`` (luna,
  C3 random, C3 TPE, C5: 32 loops on 8 cells).
- **x** = (V_0 − T_0) / (σ0 / √n) of the loop's index-0 candidate and **E1** in SU at K = 100, both from
  ``analysis.inference.reads`` (the per-loop values of the adjusted secondary reading).
- **Reported:** Pearson's r of E1 and x over the loops, with a 95% percentile interval from the two-stage cluster
  bootstrap (instances, then (instance, draw) cells, each bringing every arm's loop; ``inference.weights``, 2,000
  replicates, seed 20261016; descriptive); the mean x over the distinct V sets (cells); the loops per arm; and, per
  cell, x and each arm's E1.
- **Check against the raw records** (``--raw-root``, the folder holding ``<run_id>/loops/<loop_id>/``): each loop's
  V_0 and T_0 against its index-0 record (the first line of ``proposals.jsonl``, nothing else of it) and σ0 against
  its ``loop.json``.
- **What it reads:** E1 and the starter's V and T, all seen at G1. No gate score, and neither the adjusted E1 nor its
  slope β̂ is computed. No Docker, no key, no master seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import inference as inf
from analysis.loop_summary import git_info
from bottomless.seeds import REPO_ROOT

OUT_ROOT = REPO_ROOT / "results" / "starter-excess"
DEFAULT_LOOPS = ("results/loops/pilot-luna-20261010/loops.jsonl", "results/loops/pilot-controls-20261010/loops.jsonl")
N, K = 200, 100
LF = chr(10)
RAW_TOL = 1e-12


def read_lines(paths: list[Path]) -> list[dict]:
    out, seen = [], set()
    for p in paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                key = (r["run_id"], r["loop_id"])
                if key in seen:
                    raise SystemExit(f"duplicate loop {key} across --loops files")
                seen.add(key)
                out.append(r)
    return out


def pearson(x: np.ndarray, y: np.ndarray, W: np.ndarray | None = None) -> np.ndarray:
    """Pearson's r, per row of the weights W (B, rows) when given."""
    W = np.ones((1, x.size)) if W is None else W
    sw = W.sum(1)
    mx, my = (W @ x) / sw, (W @ y) / sw
    cxy = (W @ (x * y)) / sw - mx * my
    vx, vy = (W @ (x * x)) / sw - mx * mx, (W @ (y * y)) / sw - my * my
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((vx > 0) & (vy > 0), cxy / np.sqrt(vx * vy), np.nan)


def raw_check(rs: list[dict], raw_root: Path) -> dict:
    """V_0, T_0 against each loop's index-0 record and σ0 against its loop.json."""
    worst, missing = 0.0, []
    for r in rs:
        d = raw_root / r["run_id"] / "loops" / r["loop_id"]
        try:
            with (d / "proposals.jsonl").open(encoding="utf-8") as f:
                rec0 = json.loads(next(line for line in f if line.strip()))
            info = json.loads((d / "loop.json").read_text(encoding="utf-8"))
        except (OSError, StopIteration, ValueError):
            missing.append(r["loop_id"])
            continue
        if rec0.get("a") != 0:
            missing.append(r["loop_id"])
            continue
        worst = max(worst, abs(rec0["V_ll"] - r["V_0"]), abs(rec0["T_ll"] - r["T_0"]),
                    abs(info["sigma0_ll"] - r["sigma0"]))
    return {"checked": len(rs) - len(missing), "missing": missing, "max_abs_diff": worst,
            "agree": not missing and worst <= RAW_TOL}


def analyse(lines: list[dict], B: int = inf.BOOTSTRAP) -> tuple[dict, list[dict]]:
    skipped: list = []
    rs = inf.reads([x for x in lines if int(x["n_val"]) == N], K, skipped=skipped)
    x = np.array([r["x"] for r in rs])
    e = np.array([r["O_SU"] for r in rs])
    u, inst = inf.units(rs, "cell")
    W = inf.weights(inst, B, "starter-excess")[:, u]
    boot = inf.Boot(float(pearson(x, e)[0]), pearson(x, e, W), undefined="drop")  # exploratory, descriptive
    cells: dict = {}
    for r in rs:
        c = cells.setdefault(inf.cell_of(r), {"instance_id": r["instance_id"], "draw": r["draw"], "x": set(), "E1": {}})
        c["x"].add(round(r["x"], 12))
        c["E1"][r["proposer_label"]] = r["O_SU"]
    for c in cells.values():
        if len(c["x"]) != 1:
            raise SystemExit(f"cell {c['instance_id']} d{c['draw']}: the arms' index-0 V excess differs ({c['x']})")
        c["x"] = c["x"].pop()
    rep = {"n_val": N, "K": K, "loops": len(rs), "cells": len(cells), "instances": len(set(inst)),
           "per_arm": dict(sorted(Counter(r["proposer_label"] for r in rs).items())),
           "index0_kinds": dict(Counter(r["index0_kind"] for r in rs)),
           "truncated_reads": sum(r["truncated"] for r in rs), "skipped": [list(s) for s in skipped],
           "r": boot.point, "r_ci95": inf._pair(boot.interval(0.95)), "bootstrap": B,
           "bootstrap_undefined": boot.n_undefined,
           "mean_x_over_cells": float(np.mean([c["x"] for c in cells.values()])),
           "cells_table": sorted(cells.values(), key=lambda c: (c["instance_id"], c["draw"]))}
    return rep, rs


def _f(v, d=2, sign=True) -> str:
    return "n/a" if v is None else f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def render(rep: dict, run_id: str, inputs: list[dict], rc: dict | None) -> str:
    arms = list(rep["per_arm"])
    lo, hi = rep["r_ci95"]
    L = [f"# The starter's own V excess and E1 at n = {rep['n_val']}, K = {rep['K']}: {run_id}", "",
         "Generated by `analysis/starter_excess.py`; do not edit by hand. A re-derivation of a G1 number "
         "(docs/prereg-freeze-list.md row 79; decisions.md 2026-10-14 (night), reading 2), descriptive.", "",
         f"- **Pearson's r(E1, x) = {rep['r']:.3f}** over {rep['loops']} loops ({rep['cells']} cells, "
         f"{rep['instances']} instances); two-stage bootstrap 95% interval [{_f(lo, 2, False)}, {_f(hi, 2, False)}] "
         f"({rep['bootstrap']} replicates; {rep['bootstrap_undefined']} undefined). G1's verifier: 0.62.",
         f"- **Mean x over the {rep['cells']} V sets = {rep['mean_x_over_cells']:+.2f} SU** (G1's verifier: "
         "mean z −0.62).",
         f"- x = (V_0 − T_0) / (σ0 / √n) of each loop's index-0 candidate (index 0: "
         f"{', '.join(f'{k} {v}' for k, v in rep['index0_kinds'].items())}); E1 in SU at K = {rep['K']}. Loops per "
         f"arm: {', '.join(f'{k} {v}' for k, v in rep['per_arm'].items())}. Truncated reads: "
         f"{rep['truncated_reads']}; loops skipped: {len(rep['skipped'])}.",
         "- Raw-record check: " + ("not run (no --raw-root)." if rc is None else
                                   f"{rc['checked']} loops' V_0, T_0 (index-0 record) and σ0 (loop.json) agree with "
                                   f"loops.jsonl: {rc['agree']} (largest difference {rc['max_abs_diff']:.1e}"
                                   f"{'; missing ' + ', '.join(rc['missing']) if rc['missing'] else ''})."), "",
         "## Inputs", "", "| file | SHA256 (12) | lines |", "|---|---|---:|"]
    L += [f"| `{i['path']}` | {i['sha256'][:12]} | {i['lines']} |" for i in inputs]
    L += ["", "## Per cell (the arms share index 0, so x is the cell's)", "",
          "| cell | x (SU) | " + " | ".join(f"E1 {a}" for a in arms) + " |",
          "|---|---:|" + "---:|" * len(arms)]
    for c in rep["cells_table"]:
        L.append(f"| {c['instance_id']} d{c['draw']} | {c['x']:+.2f} | " +
                 " | ".join(_f(c["E1"].get(a)) for a in arms) + " |")
    L += ["", "## What this does not show", "",
          "- The 32 loops sit on 8 V sets: the arms of a cell share x, so the correlation rests on 8 values of x, and "
          "the interval resamples cells, not loops.",
          "- It is the pilot's correlation, seen before PREREG. It says nothing about the size of the slope β̂ that the "
          "adjusted secondary reading will estimate on M2's loops (not computed here), nor about M2's V sets.",
          "- E[x] = 0 holds over fresh V sets; the mean x here is one draw of 8 sets.", ""]
    return LF.join(L)


def _rel(p: Path) -> str:
    """A path relative to the repository; a file outside it by its name only (no home path in a committed file)."""
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.name


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", action="append", type=Path, default=None, help="a loops.jsonl (repeatable)")
    ap.add_argument("--raw-root", type=Path, default=None, help="results/raw/loops (for the raw-record check)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    paths = [p if p.is_absolute() else REPO_ROOT / p for p in (a.loops or [Path(x) for x in DEFAULT_LOOPS])]
    lines = read_lines(paths)
    rep, rs = analyse(lines)
    rc = raw_check(rs, a.raw_root) if a.raw_root else None
    inputs = [{"path": _rel(p), "sha256": sha256(p),
               "lines": sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip())} for p in paths]
    out = a.out or OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(render(rep, a.run_id, inputs, rc), encoding="utf-8", newline=LF)
    meta = {"experiment": "starter-excess", "run_id": a.run_id, "generated_by": "analysis/starter_excess.py",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
            "prereg_version": None, "inputs": inputs, "raw_check": rc, "result": rep, "exploratory": False,
            "descriptive": True,
            "command": "uv run python analysis/starter_excess.py --run-id " + a.run_id + "".join(
                f" --loops {x['path']}" for x in inputs) + (" --raw-root <raw loops folder>" if a.raw_root else "")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
