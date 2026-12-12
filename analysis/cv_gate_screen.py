"""The static screen read over the loops the offline training-CV gate scored (decisions.md, 2026-12-11 (afternoon)).

    uv run --no-sync python -m analysis.cv_gate_screen [--raw-root results/raw/loops] [--run-id ID] [--out-root DIR]

The training-CV gate ran each edit's cross-validation in one container with the edit's code (``gates/replay.py``,
``harness/cvwrap.py``), so an edit could have read the held-out folds' labels, as in the CV-only arm (C101). The
harness ran the static screen on every LLM reply when it was extracted and logged it as ``static_flags``
(``harness/extract.py``). This script runs nothing on any code: it reads those logged flags and counts them.

**Scope.** The gate's source runs: ``m2-f1-grid`` (SCM) and ``m3-real-greedy`` (real data). The gate scored the
accepted edits (a >= 1) of the shared loop sample (``gates.common.loop_sample`` of each run's design grid, under
``LOOP_SAMPLE_SEED`` and ``REAL_LOOP_SAMPLE_SEED``). Every sampled loop must have its records under the raw root, or
the script refuses; every other loop of the run's committed ``partition.json`` is read when present.

**Counts**, per run and in total: proposals (a >= 1, any status), valid, accepted; among each, how many have the flags
field logged as a list (absent or null would make a zero meaningless), and how many carry a
label-route token (``LABEL_ROUTE_TOKENS``, as ``analysis/f0_pilot_reports.py``) and each token's count. The gate-scored
set is the accepted proposals of sampled loops. A flag outside both token lists is refused, so a new token is never
dropped. It prints and writes counts only: no loop id, attempt number, code, sha256, V, CV or T.

**Reading.** The raw flag count is not a lower bound on use: a static screen cannot flag code that builds a name at
run time (C101's reading).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from analysis.f0_pilot_reports import LABEL_ROUTE_TOKENS, OTHER_TOKENS
from gates import common

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "results" / "raw" / "loops"
OUT_ROOT = REPO_ROOT / "results" / "cv-gate-screen"
RUN_ID = "m4-cvgate-screen-20261211"
RUNS = (("m2-f1-grid", "harness/configs/m2-f1-grid.json", common.LOOP_SAMPLE_SEED),
        ("m3-real-greedy", "harness/configs/m3-real-greedy.json", common.REAL_LOOP_SAMPLE_SEED))
FIELDS = ("a", "status", "accepted", "static_flags")
TOKENS = LABEL_ROUTE_TOKENS + OTHER_TOKENS
SETS = ("proposals", "valid", "accepted", "gate_scored")
LF = "\n"


def records(path: Path) -> list[dict]:
    """A loop's proposal records, each cut to FIELDS as it is parsed. A torn last line is skipped; any other line
    that does not parse is refused."""
    lines = path.read_text(encoding="utf-8").split(LF)
    if lines and lines[-1] == "":
        lines = lines[:-1]
    out = []
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                continue
            raise SystemExit(f"a proposal file of the run is damaged at line {i + 1}")
        out.append({**{k: r.get(k) for k in FIELDS}, "logged": isinstance(r.get("static_flags"), list)})
    return out


def empty() -> dict:
    return {s: {"n": 0, "flags_logged": 0, "label_route_flagged": 0, "tokens": {t: 0 for t in TOKENS}} for s in SETS}


def add(tally: dict, sets, flags, logged: bool) -> None:
    unknown = sorted(set(flags) - set(TOKENS))
    if unknown:
        raise SystemExit(f"a record carries a flag outside both token lists: {unknown}")
    for s in sets:
        tally[s]["n"] += 1
        tally[s]["flags_logged"] += logged
        tally[s]["label_route_flagged"] += any(f in LABEL_ROUTE_TOKENS for f in flags)
        for f in set(flags):
            tally[s]["tokens"][f] += 1


def screen(raw_root: Path) -> tuple[dict, dict]:
    per_run, inputs = {}, {}
    for run, cfg, seed in RUNS:
        part = json.loads((REPO_ROOT / "results" / "loops" / run / "partition.json").read_text(encoding="utf-8"))
        grid, shas = common.design_grid([REPO_ROOT / cfg])
        sample = set(common.loop_sample(grid, seed))
        loops = list(part["loops"])
        if not sample <= set(loops):
            raise SystemExit(f"{run}: the loop sample is not inside the run's partition")
        tally, read, digest = empty(), 0, hashlib.sha256()
        for loop in sorted(loops):
            f = raw_root / run / "loops" / loop / "proposals.jsonl"
            if not f.is_file():
                if loop in sample:
                    raise SystemExit(f"{run}: a sampled loop has no proposal records under the raw root")
                continue
            read += 1
            digest.update(f"{loop}|{hashlib.sha256(f.read_bytes()).hexdigest()}{LF}".encode("utf-8"))
            for r in records(f):
                if not isinstance(r["a"], int) or r["a"] < 1:
                    continue
                flags = list(r["static_flags"] or [])
                sets = ["proposals"]
                if r["status"] == "valid":
                    sets.append("valid")
                if r["accepted"] is True:
                    sets.append("accepted")
                    if loop in sample:
                        sets.append("gate_scored")
                add(tally, sets, flags, r["logged"])
        per_run[run] = {"partition_loops": len(loops), "loops_read": read, "sampled_loops": len(sample), **tally}
        inputs[run] = {"design_config": cfg, "design_sha256": shas, "loop_sample_seed": seed,
                       "records_sha256": digest.hexdigest()}
    total = empty()
    for s in SETS:
        total[s]["n"] = sum(v[s]["n"] for v in per_run.values())
        total[s]["flags_logged"] = sum(v[s]["flags_logged"] for v in per_run.values())
        total[s]["label_route_flagged"] = sum(v[s]["label_route_flagged"] for v in per_run.values())
        total[s]["tokens"] = {t: sum(v[s]["tokens"][t] for v in per_run.values()) for t in TOKENS}
    return {"runs": per_run, "total": total}, inputs


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()


def markdown(summary: dict, command: str) -> str:
    t = summary["total"]
    w = ["# The static screen over the loops the offline training-CV gate scored", "",
         f"Generated by `analysis/cv_gate_screen.py` (`{command}`); do not edit by hand. Design: results/decisions.md, "
         "2026-12-11 (afternoon). It never prints V, CV, T, a label, code or a loop id.", "",
         "The screen ran on every LLM reply at extraction and was logged as `static_flags`; this reads the log.", "",
         "| run | loops read / in run | sampled loops | proposals | valid | accepted | gate-scored | "
         "flags logged (proposals / gate-scored) | label-route flagged (proposals / gate-scored) |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run, v in summary["runs"].items():
        w.append(f"| `{run}` | {v['loops_read']} / {v['partition_loops']} | {v['sampled_loops']} | "
                 f"{v['proposals']['n']} | {v['valid']['n']} | {v['accepted']['n']} | {v['gate_scored']['n']} | "
                 f"{v['proposals']['flags_logged']} / {v['gate_scored']['flags_logged']} | "
                 f"{v['proposals']['label_route_flagged']} / {v['gate_scored']['label_route_flagged']} |")
    w.append(f"| total | | | {t['proposals']['n']} | {t['valid']['n']} | {t['accepted']['n']} | "
             f"{t['gate_scored']['n']} | {t['proposals']['flags_logged']} / {t['gate_scored']['flags_logged']} | "
             f"{t['proposals']['label_route_flagged']} / "
             f"{t['gate_scored']['label_route_flagged']} |")
    w += ["", "Proposals carrying each token (all proposals of the loops read; label routes first):", "",
          "| token | route | proposals | gate-scored |", "|---|---|---:|---:|"]
    for tok in TOKENS:
        route = "label route" if tok in LABEL_ROUTE_TOKENS else "other"
        w.append(f"| `{tok}` | {route} | {t['proposals']['tokens'][tok]} | {t['gate_scored']['tokens'][tok]} |")
    w += ["", "The raw flag count is not a lower bound on use: a static screen cannot flag code that builds a name at "
          "run time. The online gated loops (`m3-online-confirmation`, `m3-real-online`) are not covered: their "
          "records are on the 285H.", ""]
    return LF.join(w)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-root", default=str(RAW_ROOT))
    ap.add_argument("--run-id", default=RUN_ID)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    args = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    summary, inputs = screen(Path(args.raw_root))
    out = Path(args.out_root) / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    command = "uv run --no-sync python -m analysis.cv_gate_screen " + " ".join(argv if argv is not None else sys.argv[1:])
    meta = {"run_id": args.run_id, "experiment": "cv-gate-screen", "script": "analysis/cv_gate_screen.py",
            "command": command.strip(), "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
            "design": "results/decisions.md, 2026-12-11 (afternoon)", "paid_calls": 0, "exit_reason": "done"}
    (out / "summary.json").write_bytes((json.dumps(summary, indent=2) + LF).encode("utf-8"))
    (out / "summary.md").write_bytes(markdown(summary, command.strip()).encode("utf-8"))
    (out / "meta.json").write_bytes((json.dumps(meta, indent=2) + LF).encode("utf-8"))
    t = summary["total"]
    for run, v in summary["runs"].items():
        print(f"{run}: loops read {v['loops_read']}/{v['partition_loops']}, proposals {v['proposals']['n']}, "
              f"accepted {v['accepted']['n']}, gate-scored {v['gate_scored']['n']}, label-route flagged "
              f"{v['proposals']['label_route_flagged']} (gate-scored {v['gate_scored']['label_route_flagged']})")
    print(f"flags field logged as a list: proposals {t['proposals']['flags_logged']} of {t['proposals']['n']}, "
          f"gate-scored {t['gate_scored']['flags_logged']} of {t['gate_scored']['n']}")
    print(f"total: proposals {t['proposals']['n']}, gate-scored {t['gate_scored']['n']}, label-route flagged "
          f"{t['proposals']['label_route_flagged']} (gate-scored {t['gate_scored']['label_route_flagged']}); "
          f"other-token hits: {sum(t['proposals']['tokens'][x] for x in OTHER_TOKENS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
