"""Combine the re-derivation's final comparisons into one summary: every token of docs/rederive/classes.json once.

    uv run python -m analysis.rederive.summarize --compare DIR [--compare DIR ...] --out OUTDIR

Each DIR holds a compare.jsonl written by analysis/rederive/compare.py. A token may appear in several files only if
it is "not computed" in all but one (a part run); the summary keeps its one judged line. It refuses when a token of
the class map is missing or judged twice. Writes OUTDIR/summary.json (totals, per group, per class, and every token
that did not pass on its printed text) and OUTDIR/summary.md, and prints the totals.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", default="docs/rederive/classes.json")
    a = ap.parse_args(argv)
    classes = json.loads((ROOT / a.classes).read_text(encoding="utf-8"))
    judged: dict[str, dict] = {}
    sources = []
    for d in a.compare:
        p = ROOT / d / "compare.jsonl"
        sources.append({"file": p.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        for line in p.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["verdict"] == "not computed":
                continue
            if r["id"] in judged:
                print(f"refused: {r['id']} judged twice", file=sys.stderr)
                return 2
            judged[r["id"]] = {**r, "source": p.relative_to(ROOT).as_posix()}
    missing = sorted(set(classes) - set(judged))
    extra = sorted(set(judged) - set(classes))
    if missing or extra:
        print(f"refused: missing {missing[:10]} ({len(missing)}), not in the class map {extra[:10]}", file=sys.stderr)
        return 2
    verdicts = Counter(r["verdict"] for r in judged.values())
    by_group: dict[str, Counter] = {}
    by_class: dict[str, Counter] = {}
    for t, r in judged.items():
        by_group.setdefault(classes[t]["group"], Counter())[r["verdict"]] += 1
        by_class.setdefault(classes[t]["class"], Counter())[r["verdict"]] += 1
    not_printed = [{k: r.get(k) for k in ("id", "group", "class", "verdict", "rule", "printed", "second_printed",
                                          "original", "second", "tolerance", "source")}
                   for t, r in sorted(judged.items()) if r["rule"] != "printed"]
    ok = {"pass", "boundary", "tolerance"}
    summary = {"tokens": len(judged), "groups": len(by_group), "verdicts": dict(verdicts),
               "printed_match": sum(1 for r in judged.values() if r["rule"] == "printed"),
               "within_tolerance": sum(1 for r in judged.values() if r["verdict"] in ok and r["rule"] != "printed"),
               "not_passed": sum(1 for r in judged.values() if r["verdict"] not in ok),
               "by_group": {g: dict(c) for g, c in sorted(by_group.items())},
               "by_class": {k: dict(c) for k, c in sorted(by_class.items())},
               "not_printed_match": not_printed, "sources": sources}
    try:
        summary["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                               cwd=ROOT).stdout.strip()
    except OSError:
        summary["git_commit"] = None
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    lines = ["# The re-derivation of the paper's numbers: the final comparison", "",
             f"Tokens: {summary['tokens']} in {summary['groups']} groups. On the printed text: "
             f"{summary['printed_match']}. Within an approved tolerance: {summary['within_tolerance']}. "
             f"Not passed: {summary['not_passed']}.", "", "| Group | Verdicts |", "|---|---|"]
    lines += [f"| {g} | {json.dumps(c, sort_keys=True)} |" for g, c in summary["by_group"].items()]
    lines += ["", "## Not matched on the printed text", ""]
    lines += [f"- `{r['id']}` ({r['group']}, class {r['class']}): {r['verdict']} by rule {r['rule']}; printed "
              f"{r['printed']}, second {r['second_printed']}; tolerance {r['tolerance']}" for r in not_printed]
    with open(out / "summary.md", "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"tokens {summary['tokens']}, groups {summary['groups']}, printed match {summary['printed_match']}, "
          f"within tolerance {summary['within_tolerance']}, not passed {summary['not_passed']}")
    return 0 if summary["not_passed"] == 0 else 3


if __name__ == "__main__":
    sys.exit(main())
