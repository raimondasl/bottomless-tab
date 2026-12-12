"""What the 285H's other factor readings would have given (issue #67; post hoc and exploratory: decides nothing).

    uv run python -m analysis.h285_whatif --run-id h285-factor-whatif-20261015

Written 2026-10-15 after the factor rule was read once (``analysis/h285_trials.py``; results/h285-trials/
h285-factor-rule-20261015) and fired (below): 50 predict time-outs in 1,280 attempts, 95% interval 0.010450 to
0.075941 against 0.077945. The rule then asks Claude to propose another reading from docs/h285-support-design.md
section 4 (``harness.machines.FACTOR_READINGS``). This script gives the evidence for that proposal; the researcher
decides. It never re-reads the rule.

**The what-if.** Every limit scales with the factor (design section 3.3), so under a reading F the 12-loop run's
limits would have been its own times F / 0.303 (to within the harness's rounding of each predict-limit component to
0.1 s, under 0.4%). For each committed attempt with a container phase, its train and predict seconds, times a load
multiplier k, are compared with those limits: an attempt whose train seconds x k exceed the run's train limit x
F / 0.303 times out in training; otherwise one whose predict seconds x k exceed its ``predict_timeout_s`` x F / 0.303
times out in predict; any other attempt keeps its outcome. Only m = k x 0.303 / F >= 1 is computable: below 1 the
limits loosen, and the time-outs already recorded are censored (their true times are unknown; a recorded train
time-out might then train and time out in predict), so those cells are "not computable".
- **As run:** k = 1.
- **At 6 containers:** k = s(6) / s(c), with s the 285H's slowdown relative to 3 at once that
  ``analysis.h285_trials.slowdown`` interpolates from the committed figures (an assumption), and c the slots the run
  kept busy (container slot-seconds over wall time), while every loop still ran and over the whole run.
Each what-if count gets the rule's own statistic: total over total, with the loop bootstrap within n (10,000
replicates, the rule's seed), set against 0.077945 in neutral words (the interval contains it, or lies entirely
below or above it). That is description, not the rule's verdict for that reading.

**What it does not show.** Proposals adapt to their limits: the prompt states the budget, and the predict headroom
rule (0.8) blocks acceptance near the limit, so a loop run at another factor would have taken another path. The
what-if keeps every proposal as it was. The load multiplier stretches every container call alike, which the timing
suite's short calls support only on average. Containers the records do not time (the purity check's fresh predict,
whose floor limit also scales) are not modelled, so failures under tighter readings are understated. The trial ran
full-stream F1 only.

**Also here: whether the rule's verdict depends on its seed.** The rule fixes one seed. The script redraws the
rule's own interval, unchanged, with seeds 1 to ``SEEDS`` and reports the spread of its ends and the share of seeds
at which each end would cross the threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import h285_trials as ht
from harness import machines

SEEDS = 1000
LF = "\n"


def readings() -> list[dict]:
    """design section 4's readings, from harness.machines: name, the rounded factor and the exact product."""
    out = []
    for name in machines.FACTOR_READINGS:
        exact, rounded = machines.factor_reading(name)
        out.append({"name": name, "factor": float(rounded), "exact": float(exact)})
    return out


def outcome(r: dict, m: float, train_limit: float | None) -> str:
    """An attempt's outcome when its container times are m times larger relative to its limits (m >= 1)."""
    orig = ht.trial_kind(r)
    ts, ps, pl = ht._f(r.get("train_seconds")), ht._f(r.get("predict_seconds")), ht._f(r.get("predict_timeout_s"))
    if ts is None:  # no container phase (a reply failure before training): unchanged
        return orig
    if orig == "train_timeout" or (train_limit and ts * m > train_limit):
        return "train_timeout"
    if orig == "predict_timeout" or (ps is not None and pl and ps * m > pl):
        return "predict_timeout"
    return orig


def whatif_counts(loops: dict[str, list[dict]], specs: dict[str, dict], m: float) -> list[dict] | None:
    """Per loop (loop-id order): n, attempts, and the what-if's predict time-outs, train time-outs and failures; None
    when m < 1 (censored)."""
    if m < 1:
        return None
    out = []
    for folder in sorted(loops):
        tl = ht._f(((specs.get(folder) or {}).get("limits") or {}).get("train_seconds"))
        kinds = [outcome(r, m, tl) for r in loops[folder] if ht._is_attempt(r)]
        out.append({"loop": folder, "n_val": (specs.get(folder) or {}).get("n_val"), "attempts": len(kinds),
                    "predict_timeout": kinds.count("predict_timeout"), "train_timeout": kinds.count("train_timeout"),
                    "failed": sum(k != "valid" for k in kinds)})
    return out


def read_counts(counts: list[dict] | None) -> dict | None:
    if counts is None:
        return None
    c = ht.cluster_rate(counts, "predict_timeout")
    if c is None:
        return None
    att = c["attempts"]
    v = ht.rule_verdict(c["lo"], c["hi"])
    return {**c, "against_threshold": {"stands": "contains 0.077945", "fires (below)": "entirely below 0.077945",
                                       "fires (above)": "entirely above 0.077945"}[v],
            "train_timeout": sum(p["train_timeout"] for p in counts),
            "failed": sum(p["failed"] for p in counts), "failed_rate": sum(p["failed"] for p in counts) / att}


def seed_spread(counts: list[dict], seeds: int = SEEDS) -> dict:
    los, his = [], []
    for seed in range(1, seeds + 1):
        c = ht.cluster_rate(counts, "predict_timeout", seed=seed)
        los.append(c["lo"])
        his.append(c["hi"])
    lo, hi = np.asarray(los), np.asarray(his)
    rule = ht.cluster_rate(counts, "predict_timeout")  # the rule's own seed
    verdict = ht.rule_verdict(rule["lo"], rule["hi"])
    differ = sum(ht.rule_verdict(a, b) != verdict for a, b in zip(los, his))
    return {"seeds": seeds, "hi_min": float(hi.min()), "hi_max": float(hi.max()), "hi_mean": float(hi.mean()),
            "hi_sd": float(hi.std(ddof=1)) if seeds > 1 else None, "lo_min": float(lo.min()),
            "lo_max": float(lo.max()), "share_hi_at_or_above": float((hi >= ht.RULE_THRESHOLD).mean()),
            "share_lo_above": float((lo > ht.RULE_THRESHOLD).mean()), "rule_seed_verdict": verdict,
            "seeds_with_another_verdict": int(differ)}


def analyse(run: str = ht.RULE_RUN, raw_root: Path = ht.RAW_ROOT, seeds: int = SEEDS) -> dict:
    files: dict = {}
    loops, specs, ends = ht.read_run(raw_root, run, files)
    ht.refuse_before_the_end(run, loops, ends, ht.guarded_count(raw_root, run) or len(ht.RULE_CELLS))
    files.pop("_torn", None)
    rows = ht.attempts_of(loops)
    busy = ht.slots_busy(rows)
    loads = {"as run": {"c": None, "k": 1.0}}
    for key, label in (("slots_busy_full", "at 6 (c: slots busy while every loop ran)"),
                       ("slots_busy_run", "at 6 (c: slots busy over the run)")):
        c = busy.get(key)
        loads[label] = {"c": c, "k": ht.slowdown(6) / ht.slowdown(c) if c else None}
    table = []
    for rd in readings():
        row = {**rd, "loads": {}}
        for label, ld in loads.items():
            if ld["k"] is None:
                row["loads"][label] = None
                continue
            m = ld["k"] * ht.FACTOR / rd["factor"]
            row["loads"][label] = {"m": m, "read": read_counts(whatif_counts(loops, specs, m))}
        table.append(row)
    base = ht.per_loop_counts(loops, specs)
    for p in base:
        p["train_timeout"] = sum(ht.trial_kind(r) == "train_timeout" for r in loops[p["loop"]] if ht._is_attempt(r))
    recorded = read_counts(base)
    as_run = next(r for r in table if r["factor"] == ht.FACTOR)["loads"]["as run"]["read"]
    return {"run": run, "factor": ht.FACTOR, "threshold": ht.RULE_THRESHOLD, "loads": loads, "readings": table,
            "recorded": recorded, "as_run_equals_recorded": all(as_run[k] == recorded[k] for k in
                                                                ("events", "attempts", "train_timeout", "failed")),
            "seed_spread": seed_spread(base, seeds), "files": files}


def render(s: dict, run_id: str, command: str) -> str:
    def cell(x):
        if x is None:
            return "—"
        r = x["read"]
        if r is None:
            return "not computable (looser limits)"
        return f"{100 * r['rate']:.2f}% ({100 * r['lo']:.2f}-{100 * r['hi']:.2f}%): {r['against_threshold']}"

    labels = list(s["loads"])
    w = [f"# What the 285H's other factor readings would have given ({run_id})", "",
         f"Generated by `analysis/h285_whatif.py` ({command}); do not edit by hand. Post hoc and exploratory: it "
         "decides nothing (module docstring). Issue #67.", "",
         f"The run: `{s['run']}`; built at factor {s['factor']}. The rule's threshold: {s['threshold']:.6f}.", "",
         "## 1. The predict time-out rate under each reading", "",
         "Rate, and the rule's statistic (95% loop bootstrap within n) set against the threshold. This is "
         "description, not the rule's verdict for any reading: the what-if keeps every proposal as it was.", "",
         "Loads: " + "; ".join(f"{k}: k = {v['k']:.3f}" + (f" (c = {v['c']:.2f})" if v['c'] else "")
                               for k, v in s["loads"].items() if v["k"] is not None) + ".", "",
         "| reading | factor | " + " | ".join(labels) + " |", "|---|---:|" + "---|" * len(labels)]
    for r in s["readings"]:
        w.append(f"| {r['name']} | {r['factor']:.3f} | " + " | ".join(cell(r["loads"][k]) for k in labels) + " |")
    rec = s["recorded"]
    w += ["", f"Recorded at 0.303 (the rule's reading): {100 * rec['rate']:.2f}% ({100 * rec['lo']:.2f}-"
          f"{100 * rec['hi']:.2f}%). The as-run what-if at 0.303 gives the same counts: "
          f"{'yes' if s['as_run_equals_recorded'] else '**no**'}.", "",
          "## 2. Failures under each reading (every kind; the what-if changes only train and predict time-outs, "
          "not the purity check's containers, so tighter readings are understated)", "",
          "| reading | factor | " + " | ".join(labels) + " |", "|---|---:|" + "---|" * len(labels)]
    for r in s["readings"]:
        cells = []
        for k in labels:
            x = r["loads"][k]
            rr = (x or {}).get("read")
            cells.append("—" if x is None else ("not computable" if rr is None else
                         f"{100 * rr['failed_rate']:.2f}% (train time-outs {rr['train_timeout']})"))
        w.append(f"| {r['name']} | {r['factor']:.3f} | " + " | ".join(cells) + " |")
    sp = s["seed_spread"]
    w += ["", "## 3. Whether the rule's verdict depends on its seed (the rule fixes one seed)", "",
          f"Seeds 1 to {sp['seeds']}: the upper end ranges {sp['hi_min']:.6f} to {sp['hi_max']:.6f} (mean "
          f"{sp['hi_mean']:.6f}), at or above the threshold at a share {sp['share_hi_at_or_above']:.3f} of seeds; the "
          f"lower end ranges {sp['lo_min']:.6f} to {sp['lo_max']:.6f}, above it at a share {sp['share_lo_above']:.3f}. "
          f"At the rule's seed the verdict is \"{sp['rule_seed_verdict']}\"; {sp['seeds_with_another_verdict']} of the "
          f"{sp['seeds']} other seeds would give another.", "",
          "## What this does not show", "",
          "Proposals adapt to their limits (the stated budget, the 0.8 headroom rule), so a loop run at another factor "
          "would have taken another path; the what-if keeps every proposal as it was. The load multiplier stretches "
          "every container call alike, from the timing suite's short calls (an assumption). The purity check's "
          "containers are not modelled. Loosening the limits (m < 1) cannot be read, because recorded time-outs are "
          "censored. Full-stream F1 only; 12 loops."]
    return LF.join(w) + LF


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--run", default=ht.RULE_RUN)
    ap.add_argument("--raw-root", type=Path, default=ht.RAW_ROOT)
    ap.add_argument("--out-root", type=Path, default=ht.OUT_ROOT)
    ap.add_argument("--seeds", type=int, default=SEEDS)
    a = ap.parse_args(argv)
    if not ht.RUN_ID_RE.match(a.run_id):
        raise SystemExit(f"--run-id {a.run_id!r}: letters, digits, '.', '_' and '-' only")
    out = Path(a.out_root) / a.run_id
    if out.exists():
        raise SystemExit(f"{out} exists; this script never overwrites an output")
    s = analyse(a.run, a.raw_root, a.seeds)
    command = f"uv run python -m analysis.h285_whatif --run-id {a.run_id}" + (
        f" --run {a.run}" if a.run != ht.RULE_RUN else "")
    out.mkdir(parents=True)
    meta = {"run_id": a.run_id, "generated_utc": datetime.now(timezone.utc).isoformat(), "command": command,
            **ht.git_info(), "run": a.run, "inputs": s["files"], "post_hoc": True, "exploratory": True,
            "rule_seed": ht.RULE_SEED, "reps": ht.RULE_REPS, "seeds": a.seeds,
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__},
            "scripts": {f: hashlib.sha256((ht.REPO_ROOT / f).read_bytes()).hexdigest()
                        for f in ("analysis/h285_whatif.py", "analysis/h285_trials.py", "harness/machines.py")}}
    (out / "summary.json").write_text(json.dumps({k: v for k, v in s.items() if k != "files"}, indent=1,
                                                 sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s, a.run_id, command), encoding="utf-8", newline=LF)
    print(json.dumps({"out": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
