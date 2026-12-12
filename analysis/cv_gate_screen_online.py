"""The static screen read over the training-CV gate's loops inside loops (decisions.md, 2026-12-11 (evening)).

    uv run --no-sync python -B -I cv_gate_screen_online.py --repo-root DIR --out-dir DIR

Window 14 on the 285H runs this file as extracted from a commit (``git show``), not from the checkout: it imports
nothing from the repository (standard library only), so the 285H's ``HEAD`` need not move. A test pins its token
lists to the harness's static screen (``harness/extract.py``) and to ``analysis/f0_pilot_reports.py``.

The training-CV gate ran each edit's cross-validation in one container with the edit's code (``gates/replay.py``,
``harness/cvwrap.py``), so an edit could have read the held-out folds' labels. The harness ran the static screen on
every LLM reply when it was extracted and logged it as ``static_flags``. This script runs nothing on any code: it
reads the logged flags and counts them. ``analysis/cv_gate_screen.py`` does the same for the offline gate on the N100.

**Scope.** The training-CV gated loops (``spec.json`` arm ``F1-train-cv``) of the runs ``m3-online-confirmation``
(SCM) and ``m3-real-online`` (real data), every loop the committed ``partition.json`` lists. Every train-CV loop must
have its records (``spec.json``, ``loop.json`` and ``proposals.jsonl``) under the raw root, or the script refuses.
A loop of another arm is only counted as skipped.

**Counts**, per run and in total: train-CV loops and how many are done; proposals (a >= 1, any status); valid; the
records whose flags field is a list (absent or null would make a zero meaningless); the gate-scored edits, whose
record carries a gate verdict (``gate_accept`` true or false; ``harness/records.py``); the gate-accepted ones; and,
among the proposals and among the gate-scored edits, how many carry a label-route token and each token's count. A
flag outside both token lists is refused. It prints and writes counts only: no loop id, attempt number, code, sha256
of a record, V, CV or T.

**Output.** ``summary.json`` and ``meta.json`` in ``--out-dir``, which must not exist. It prints one line per run, a
total line and one ``wrote`` line per file with the file's sha256, never an absolute path.

**Reading.** The raw flag count is not a lower bound on use: a static screen cannot flag code that builds a name at
run time (C101's reading).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

RUNS = ("m3-online-confirmation", "m3-real-online")
ARM = "F1-train-cv"
LABEL_ROUTE_TOKENS = ("/data", "train.npz", "_getframe", "f_back", "f_locals", "f_globals", "inspect",
                      "gc.get_objects", "gc.get_referrers")
OTHER_TOKENS = ("os.listdir", "os.walk", "glob", "socket", "subprocess", "ctypes", "sys.modules", "inputs.npy",
                "/model", "/out", "/work", "proposal.py")
TOKENS = LABEL_ROUTE_TOKENS + OTHER_TOKENS
SETS = ("proposals", "gate_scored")
LF = "\n"


def refuse(msg: str):
    print(f"refused: {msg}", file=sys.stderr)
    raise SystemExit(2)


def records(path: Path) -> list[dict]:
    """A loop's proposal records, each cut to the fields read as it is parsed. A torn last line is skipped; any other
    line that does not parse is refused."""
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
            refuse(f"a proposal file is damaged at line {i + 1}")
        out.append({"a": r.get("a"), "status": r.get("status"), "flags": r.get("static_flags"),
                    "has_gate": "gate_accept" in r, "gate_accept": r.get("gate_accept")})
    return out


def empty() -> dict:
    return {s: {"n": 0, "label_route_flagged": 0, "tokens": {t: 0 for t in TOKENS}} for s in SETS}


def add(tally: dict, s: str, flags: list) -> None:
    tally[s]["n"] += 1
    tally[s]["label_route_flagged"] += any(f in LABEL_ROUTE_TOKENS for f in flags)
    for f in set(flags):
        tally[s]["tokens"][f] += 1


def screen(repo_root: Path, raw_root: Path) -> tuple[dict, dict]:
    per_run, inputs = {}, {}
    for run in RUNS:
        part_path = repo_root / "results" / "loops" / run / "partition.json"
        part_bytes = part_path.read_bytes()
        loops = json.loads(part_bytes.decode("utf-8"))["loops"]
        c = {"partition_loops": len(loops), "train_cv_loops": 0, "train_cv_loops_done": 0, "other_arm_loops": 0,
             "proposals": 0, "valid": 0, "flags_logged": 0, "gate_field_present": 0, "gate_scored": 0,
             "gate_accepted": 0}
        tally, digest = empty(), hashlib.sha256()
        for loop in sorted(loops):
            d = raw_root / run / "loops" / loop
            spec = d / "spec.json"
            if not spec.is_file():
                refuse(f"{run}: a listed loop has no spec.json under the raw root")
            arm = json.loads(spec.read_text(encoding="utf-8")).get("arm")
            if arm != ARM:
                c["other_arm_loops"] += 1
                continue
            lj, pj = d / "loop.json", d / "proposals.jsonl"
            if not (lj.is_file() and pj.is_file()):
                refuse(f"{run}: a train-CV loop lacks loop.json or proposals.jsonl")
            c["train_cv_loops"] += 1
            c["train_cv_loops_done"] += json.loads(lj.read_text(encoding="utf-8")).get("done") is True
            digest.update(f"{loop}|{hashlib.sha256(pj.read_bytes()).hexdigest()}{LF}".encode("utf-8"))
            for r in records(pj):
                if not isinstance(r["a"], int) or isinstance(r["a"], bool) or r["a"] < 1:
                    continue
                flags = r["flags"] if isinstance(r["flags"], list) else []
                unknown = sorted(set(flags) - set(TOKENS))
                if unknown:
                    refuse(f"a record carries a flag outside both token lists: {unknown}")
                c["proposals"] += 1
                c["valid"] += r["status"] == "valid"
                c["flags_logged"] += isinstance(r["flags"], list)
                c["gate_field_present"] += r["has_gate"]
                add(tally, "proposals", flags)
                if r["gate_accept"] is True or r["gate_accept"] is False:
                    c["gate_scored"] += 1
                    c["gate_accepted"] += r["gate_accept"] is True
                    add(tally, "gate_scored", flags)
        per_run[run] = {**c, "flagged": tally}
        inputs[run] = {"partition_sha256": hashlib.sha256(part_bytes).hexdigest(),
                       "records_sha256": digest.hexdigest()}
    keys = [k for k in per_run[RUNS[0]] if k != "flagged"]
    total = {k: sum(per_run[r][k] for r in RUNS) for k in keys}
    total["flagged"] = {s: {"n": sum(per_run[r]["flagged"][s]["n"] for r in RUNS),
                            "label_route_flagged": sum(per_run[r]["flagged"][s]["label_route_flagged"] for r in RUNS),
                            "tokens": {t: sum(per_run[r]["flagged"][s]["tokens"][t] for r in RUNS) for t in TOKENS}}
                        for s in SETS}
    return {"runs": per_run, "total": total}, inputs


def git(repo_root: Path, *args) -> str:
    return subprocess.run(["git", "--no-optional-locks", *args], cwd=repo_root, capture_output=True, text=True,
                          check=True).stdout.strip()


def line(name: str, v: dict) -> str:
    f = v["flagged"]
    return (f"{name}: train-CV loops {v['train_cv_loops']} (done {v['train_cv_loops_done']}), other-arm loops "
            f"{v['other_arm_loops']}, proposals {v['proposals']}, valid {v['valid']}, flags logged "
            f"{v['flags_logged']}, gate-scored {v['gate_scored']} (gate-accepted {v['gate_accepted']}), "
            f"label-route flagged {f['proposals']['label_route_flagged']} "
            f"(gate-scored {f['gate_scored']['label_route_flagged']}), other-token hits "
            f"{sum(f['proposals']['tokens'][t] for t in OTHER_TOKENS)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--raw-root", default=None, help="default: <repo-root>/results/raw/loops")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    raw_root = Path(args.raw_root) if args.raw_root else repo_root / "results" / "raw" / "loops"
    out = Path(args.out_dir)
    if out.exists():
        refuse("--out-dir exists")
    started = datetime.now(timezone.utc).isoformat()
    summary, inputs = screen(repo_root, raw_root)
    me = Path(__file__).resolve()
    meta = {"run_id": "m4-cvgate-screen-online-20261211", "experiment": "cv-gate-screen",
            "script": "analysis/cv_gate_screen_online.py", "script_sha256": hashlib.sha256(me.read_bytes()).hexdigest(),
            "run_as": "extracted from a commit by git show (decisions.md, 2026-12-11 (evening), window 14)",
            "checkout_head": git(repo_root, "rev-parse", "HEAD"),
            "checkout_dirty_tracked": bool(git(repo_root, "status", "--porcelain", "--untracked-files=no")),
            "python": platform.python_version(), "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "inputs": inputs,
            "design": "results/decisions.md, 2026-12-11 (evening)", "paid_calls": 0, "exit_reason": "done"}
    out.mkdir(parents=True)
    for name, obj in (("summary.json", summary), ("meta.json", meta)):
        (out / name).write_bytes((json.dumps(obj, indent=2) + LF).encode("utf-8"))
    for run in RUNS:
        print(line(run, summary["runs"][run]))
    print(line("total", summary["total"]))
    for name in ("summary.json", "meta.json"):
        print(f"wrote (outside the repository)/{name} sha256 {hashlib.sha256((out / name).read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
