"""Independent re-derivation of the 285H factor rule (issue #67; docs/prereg-open-items.md Part 1 item 1).

Written as a second implementation without reading analysis/h285_trials.py's code for the rule (by an independent
review agent, 2026-10-15, on synthetic data only; committed unchanged but for ``--out-dir``). It reads only the raw
loop files of one run and the N100 contention record, and prints one JSON object; with ``--out-dir`` it also writes
it there as ``verify.json`` with a ``meta.json``, never over an existing folder.

The rule, as the researcher confirmed it on 2026-10-15:
- threshold: 270/3,464 = 0.077945, a fixed constant with no sampling error of its own;
- trial side: every committed attempt (integer a >= 1) of the run's loops, whatever state each loop ended in; a
  predict time-out is failure_kind == "predict_timeout"; no exposure filter;
- estimator: total predict time-outs over total attempts;
- interval: two-sided 95% percentile bootstrap that resamples loops with replacement within each n, 10,000
  replicates, a fixed seed (this script's own seed, so endpoints differ from the main script's by Monte Carlo
  noise only);
- "excludes": the lower end above the threshold, or the upper end below it;
- read once, after all 12 loops have ended.
Reported beside it (none decides): Wilson 95% on attempts; the failure rate against 412/3,464; row 19's by-cell
differences against the N100's quiet attempts on the same cells (the quiet reading of analysis.contention_rules).

Usage (from the repository root, so that ``analysis`` imports):
    uv run python -m analysis.h285_rule_verify --raw-root results/raw --run h285-trial-luna12-20261015 \
        --contention results/contention/contention-20261014/attempts.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

# --- constants of the rule (from the rule's text, not from analysis/h285_trials.py) -------------------------------
THRESHOLD_K, THRESHOLD_N = 270, 3464  # the N100's quiet predict time-outs over its quiet attempts
FAILURE_REF_K, FAILURE_REF_N = 412, 3464  # the N100's quiet failures over its quiet attempts (reported only)
REPS = 10_000
SEED = 4_242_067  # this script's own seed (issue #67), deliberately not the main script's
ROW19_MARGIN = 0.05  # row 19's margin on failures (Claude's proposal; reported only)
Z = NormalDist().inv_cdf(0.975)
INSTANCES = ("pool-000", "pool-003", "pool-007", "pool-029")
NS = (200, 2000, 20000)
CELL_IDS = tuple(f"pilot-{i}-d0-n{n}-F1-D1-K100-luna-flex" for i in INSTANCES for n in NS)
ZERO_EXPOSURE = "no container (the reply failed before training)"


# Runs whose rule is read once, after all their loops end (#89, 2026-10-16): until then this script refuses them, so
# it never shows their rates early. Its own copy, so it stays independent of analysis/h285_trials.py.
GUARDED = {"h285-trial-luna24-20261016": 24}


def refuse_guarded(raw_root: Path, run: str) -> None:
    folder = (Path(raw_root) / "loops" / run).resolve()  # the folder actually read: "run/", "./run", "run/loops/.."
    # ... or the name as typed, in case the run folder is itself a link to a folder with another name
    keys = [k for k in (n.casefold().rstrip(". ") for n in (folder.name, Path(run.strip()).name)) if k in GUARDED]
    if not keys:
        return
    key = keys[0]
    rd = folder / "loops"
    dirs = sorted(p for p in rd.iterdir() if p.is_dir()) if rd.is_dir() else []
    done = 0
    for d in dirs:
        try:
            done += bool(json.loads((d / "loop.json").read_text(encoding="utf-8")).get("done"))
        except (OSError, ValueError):
            pass
    if len(dirs) < GUARDED[key] or done < len(dirs):
        raise SystemExit(f"{run}: {len(dirs) - done} of its {len(dirs)} loops have not ended ({GUARDED[key]} "
                         "expected); its rule is read once after all end, so this script does not report it before then")


def threshold() -> float:
    return THRESHOLD_K / THRESHOLD_N


# --- reading the run ---------------------------------------------------------------------------------------------
def parse_ts(s):
    if not isinstance(s, str) or not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def read_jsonl(path: Path) -> tuple[list[dict], int, list[str]]:
    """Records, torn last lines skipped (a live append), and errors (a bad line that is not the last)."""
    lines = path.read_bytes().decode("utf-8").splitlines()
    out, torn, errors = [], 0, []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                torn += 1
            else:
                errors.append(f"{path.name}: line {i + 1} is not JSON")
    return out, torn, errors


def is_committed_attempt(r: dict) -> bool:
    a = r.get("a")
    return isinstance(a, int) and not isinstance(a, bool) and a >= 1


def read_loop(d: Path) -> dict:
    recs, torn, errors = read_jsonl(d / "proposals.jsonl")
    spec = json.loads((d / "spec.json").read_text(encoding="utf-8")) if (d / "spec.json").is_file() else None
    lj = json.loads((d / "loop.json").read_text(encoding="utf-8")) if (d / "loop.json").is_file() else None
    n_spec = spec.get("n_val") if isinstance(spec, dict) else None
    m = re.search(r"-n(\d+)-", d.name)
    n_id = int(m.group(1)) if m else None
    n = n_spec if isinstance(n_spec, int) and not isinstance(n_spec, bool) else None
    att = [r for r in recs if is_committed_attempt(r)]
    index0 = sum(1 for r in recs if r.get("a") == 0 and not isinstance(r.get("a"), bool))
    other = len(recs) - len(att) - index0
    a_vals = [r["a"] for r in att]
    dup = len(a_vals) - len(set(a_vals))
    pto = sum(1 for r in att if r.get("failure_kind") == "predict_timeout")
    fail = sum(1 for r in att if r.get("status") != "valid")
    kinds: dict[str, int] = {}
    for r in att:
        if r.get("status") != "valid":
            k = r.get("failure_kind") or "failed"
            kinds[k] = kinds.get(k, 0) + 1
    reply_fail = sum(1 for r in att if r.get("status") != "valid" and r.get("failure_stage") == "reply")
    pto_valid = sum(1 for r in att if r.get("failure_kind") == "predict_timeout" and r.get("status") == "valid")
    other_loop_id = sum(1 for r in recs if r.get("loop_id") not in (None, d.name))
    last_commit = max((t for t in (parse_ts(r.get("committed_utc")) for r in recs) if t is not None), default=None)
    max_a = max(a_vals, default=0)
    ended = None
    if lj is not None:
        upd = parse_ts(lj.get("updated_utc"))
        ended = bool(isinstance(lj.get("attempts"), int) and lj["attempts"] >= max_a
                     and (last_commit is None or upd is None or upd >= last_commit))
    return {"loop_id": d.name, "n_val": n, "n_from_id": n_id, "n_mismatch": n is not None and n_id is not None
            and n != n_id, "attempts": len(att), "predict_timeouts": pto, "failures": fail,
            "failure_kinds": dict(sorted(kinds.items())), "reply_failures": reply_fail,
            "predict_timeout_marked_valid": pto_valid, "index0_records": index0, "other_records": other,
            "duplicate_a": dup, "records_with_other_loop_id": other_loop_id, "max_a": max_a, "torn_lines": torn,
            "errors": errors, "loop_json": None if lj is None else {
                "done": lj.get("done"), "exit_reason": lj.get("exit_reason"), "attempts": lj.get("attempts"),
                "updated_utc": lj.get("updated_utc")},
            "ended": bool(ended), "lock_present": (d / "lock.json").exists(),
            "sha256": hashlib.sha256((d / "proposals.jsonl").read_bytes()).hexdigest()}


def read_run(raw_root: Path, run: str) -> list[dict]:
    rd = Path(raw_root) / "loops" / run / "loops"
    if not rd.is_dir():
        raise SystemExit(f"no loops under {rd}")
    return [read_loop(d) for d in sorted(p for p in rd.iterdir() if p.is_dir()) if (d / "proposals.jsonl").is_file()]


# --- statistics --------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = Z) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = (z / den) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, centre - half), min(1.0, centre + half)]


def stratified_ratio_bootstrap(loops: list[dict], num: str, den: str, reps: int, seed: int) -> dict:
    """Percentile bootstrap of sum(num)/sum(den): loops resampled with replacement within each n."""
    rng = np.random.default_rng(seed)
    strata: dict[int, list[dict]] = {}
    for x in loops:
        strata.setdefault(x["n_val"], []).append(x)
    tot_num = np.zeros(reps)
    tot_den = np.zeros(reps)
    for n in sorted(strata, key=lambda v: (v is None, v)):
        xs = strata[n]
        nu = np.array([x[num] for x in xs], dtype=float)
        de = np.array([x[den] for x in xs], dtype=float)
        idx = rng.integers(0, len(xs), size=(reps, len(xs)))
        tot_num += nu[idx].sum(axis=1)
        tot_den += de[idx].sum(axis=1)
    ok = tot_den > 0
    r = tot_num[ok] / tot_den[ok]
    lo, hi = (float(v) for v in np.percentile(r, [2.5, 97.5])) if r.size else (None, None)
    return {"lo": lo, "hi": hi, "reps": reps, "seed": seed, "replicates_with_no_attempts": int((~ok).sum()),
            "strata": {str(k): len(v) for k, v in strata.items()}, "distinct_values": int(np.unique(r).size)}


def verdict(lo, hi, t: float) -> str:
    if lo is None or hi is None:
        return "no interval"
    if lo > t:
        return "fires: above"
    if hi < t:
        return "fires: below"
    return "0.303 stands"


# --- row 19 ------------------------------------------------------------------------------------------------------
def row19(loops: list[dict], contention: Path, reps: int, seed: int) -> dict:
    from analysis import contention_rules as cr  # the quiet reading as every script applies it

    rec = cr.read_record(contention)
    cls = cr.classes(rec.rows)
    by_loop: dict[str, dict] = {}
    for r in rec.rows:
        c = cls[(r["loop_id"], r["a"])]
        if not cr.in_reading(c, "quiet"):
            continue
        # own cross-check of the quiet class: no overlap, or no container phase at all
        own = (r["excluded"] == ZERO_EXPOSURE) or (r["excluded"] is None and not r["busy"] and not r["any_overlap"])
        if not own:
            raise SystemExit(f"quiet class disagrees with the own reading on {r['loop_id']} a={r['a']}")
        d = by_loop.setdefault(r["loop_id"], {"attempts": 0, "failures": 0, "predict_timeouts": 0})
        d["attempts"] += 1
        d["failures"] += r["status"] != "valid"
        d["predict_timeouts"] += r["outcome"] == "predict_timeout"
    cells, missing = [], []
    for x in loops:
        q = by_loop.get(x["loop_id"])
        if not q or q["attempts"] == 0 or x["attempts"] == 0:
            missing.append(x["loop_id"])
            continue
        cells.append({"loop_id": x["loop_id"], "n_val": x["n_val"],
                      "trial": {"attempts": x["attempts"], "failures": x["failures"],
                                "predict_timeouts": x["predict_timeouts"]},
                      "n100_quiet": q,
                      "d_failure": x["failures"] / x["attempts"] - q["failures"] / q["attempts"],
                      "d_predict_timeout": x["predict_timeouts"] / x["attempts"]
                      - q["predict_timeouts"] / q["attempts"]})
    out = {"contention_sha256": rec.sha256, "cells_paired": len(cells), "cells_unpaired": missing, "cells": cells,
           "margin_failure": ROW19_MARGIN}
    if not cells:
        return out
    rng = np.random.default_rng(seed + 19)
    strata: dict[int, list[dict]] = {}
    for c in cells:
        strata.setdefault(c["n_val"], []).append(c)
    for key in ("d_failure", "d_predict_timeout"):
        mean = float(np.mean([c[key] for c in cells]))
        tot = np.zeros(reps)
        for n, cs in strata.items():
            v = np.array([c[key] for c in cs])
            idx = rng.integers(0, len(cs), size=(reps, len(cs)))
            tot += v[idx].sum(axis=1)
        boot = tot / len(cells)
        lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
        excl = lo > 0 or hi < 0
        out[key] = {"mean": mean, "lo": lo, "hi": hi, "excludes_0": excl,
                    "material": bool(excl and abs(mean) > ROW19_MARGIN) if key == "d_failure" else None}
    return out


# --- main --------------------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--contention", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.out_dir is not None and a.out_dir.exists():
        raise SystemExit(f"{a.out_dir} exists; never overwritten")
    refuse_guarded(a.raw_root, a.run)
    repo = Path.cwd()
    if not (repo / "analysis" / "contention_rules.py").is_file():
        raise SystemExit("run from the repository root (analysis.contention_rules is imported)")
    sys.path.insert(0, str(repo))

    loops = read_run(a.raw_root, a.run)
    t = threshold()
    ids = [x["loop_id"] for x in loops]
    per_n: dict[str, int] = {}
    for x in loops:
        per_n[str(x["n_val"])] = per_n.get(str(x["n_val"]), 0) + 1
    checks = {
        "loops": len(loops), "loops_per_n": per_n,
        "missing_cells": [c for c in CELL_IDS if c not in ids], "extra_loops": [i for i in ids if i not in CELL_IDS],
        "all_ended": all(x["ended"] for x in loops), "not_ended": [x["loop_id"] for x in loops if not x["ended"]],
        "loops_not_done": [x["loop_id"] for x in loops if not (x["loop_json"] or {}).get("done")],
        "no_spec_n": [x["loop_id"] for x in loops if x["n_val"] is None],
        "n_mismatch": [x["loop_id"] for x in loops if x["n_mismatch"]],
        "duplicate_a": sum(x["duplicate_a"] for x in loops), "torn_lines": sum(x["torn_lines"] for x in loops),
        "errors": [e for x in loops for e in x["errors"]],
        "records_with_other_loop_id": sum(x["records_with_other_loop_id"] for x in loops),
    }
    checks["locks_present"] = [x["loop_id"] for x in loops if x["lock_present"]]
    # "ended" here is the rule's sense: the loop wrote loop.json after its last committed attempt, in whatever
    # state it ended (done, truncated, budget, stopped, paused); loops_not_done is reported, it does not gate
    checks["final"] = (not checks["missing_cells"] and not checks["extra_loops"] and checks["all_ended"]
                       and not checks["errors"] and not checks["no_spec_n"] and not checks["duplicate_a"]
                       and not checks["n_mismatch"])
    A = sum(x["attempts"] for x in loops)
    E = sum(x["predict_timeouts"] for x in loops)
    F = sum(x["failures"] for x in loops)
    boot = stratified_ratio_bootstrap(loops, "predict_timeouts", "attempts", a.reps, a.seed)
    fboot = stratified_ratio_bootstrap(loops, "failures", "attempts", a.reps, a.seed + 1)
    fref = FAILURE_REF_K / FAILURE_REF_N
    out = {
        "run": a.run,
        "threshold": {"k": THRESHOLD_K, "n": THRESHOLD_N, "value": t},
        "rule": {"predict_timeouts": E, "attempts": A, "rate": E / A if A else None,
                 "bootstrap": boot, "verdict": verdict(boot["lo"], boot["hi"], t),
                 "verdict_final": verdict(boot["lo"], boot["hi"], t) if checks["final"]
                 else "not final: see checks (missing or extra cells, a loop not ended, duplicates or errors)",
                 "wilson95": wilson(E, A), "z": Z},
        "failures": {"failures": F, "attempts": A, "rate": F / A if A else None, "wilson95": wilson(F, A),
                     "bootstrap": fboot, "reference": {"k": FAILURE_REF_K, "n": FAILURE_REF_N, "value": fref},
                     "difference": (F / A - fref) if A else None},
        "checks": checks,
        "loops": loops,
        "row19": row19(loops, a.contention, a.reps, a.seed),
    }
    text = json.dumps(out, indent=1, sort_keys=True)
    print(text)
    if a.out_dir is not None:
        import subprocess

        def git(*args):
            return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True).stdout.strip()

        a.out_dir.mkdir(parents=True)
        (a.out_dir / "verify.json").write_text(text + "\n", encoding="utf-8", newline="\n")
        meta = {"script": "analysis/h285_rule_verify.py", "run": a.run, "seed": a.seed, "reps": a.reps,
                "generated_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git("rev-parse", "HEAD"),
                "git_dirty_tracked": bool(git("status", "--porcelain", "--untracked-files=no")),
                "command": "uv run python -m analysis.h285_rule_verify " + " ".join(argv if argv is not None
                                                                                    else sys.argv[1:]),
                "versions": {"python": sys.version.split()[0], "numpy": np.__version__}}
        (a.out_dir / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                             newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
