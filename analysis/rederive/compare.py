"""Compare the blind programs' values with the paper's numbers, by the match rules fixed in results/decisions.md
(2026-12-05 (later), "The match rules").

    uv run python -m analysis.rederive.compare --values DIR [--values DIR ...] --out OUTDIR
        [--numbers results/paper-numbers/m4-paper-numbers-20261205/numbers.json]
        [--classes docs/rederive/classes.json] [--spec-dir analysis/paper_numbers_spec]

Each --values DIR holds a blind program's values.json:
    {"unit": ..., "values": {id: value}, "notes": {...}, "not_computed": {id: reason},
     "seed_scheme": "reproduced" | "own" (optional; for class B), "se": {id: Monte Carlo SE} (optional; class S)}

The original value of each token is read unrounded from its source file through its spec entry (the spec's locator,
as analysis/paper_numbers.py reads it), and its printed text is the numbers build's. classes.json gives each token's
class and what its rule needs:
    {"<id>": {"group": "...", "class": "E" | "B" | "M" | "S" | "T",
              "interval": "<partner id>"      (B, an interval end: the other end),
              "share_of_B": <int>             (B, a share of replicates or a bootstrap p-value),
              "count_of_B": <int>             (B, a count of undefined replicates out of B),
              "se_of_B": <int>                (B, a bootstrap SE, or a fixed multiple of one, from B replicates),
              "model": "linear" | "h1", "stat": "beta" | "se" | "end"    (M; "end" also names "interval"),
              "orig_se": "<id>" | <number> | {"sd_of_R": <int>}   (S: the original's Monte Carlo SE)}}

Rules (a printed match always passes):
- E: the second value, formatted with the spec's format, equals the printed text; a rounding-boundary difference
  passes ("boundary") when |second - original| <= 1e-9 * max(1, |original|).
- B: with seed_scheme "reproduced", rule E. Otherwise an interval end passes within 0.1 * (printed width) + one
  printed unit, and a share of replicates within 4.5 * sqrt(2 p (1 - p) / B) + one printed unit, p the original.
  Fixed before first use for the cases those two do not cover (results/decisions.md, 2026-12-05 (evening)): a count
  of undefined replicates passes by the share rule on count / B, in counts; a bootstrap SE (or an MDD, a fixed
  multiple of one) within 4.5 * |original| / sqrt(B) + one printed unit.
- M: linear |d beta| <= 1e-5 + 1e-4 |beta|, |d se| <= 1e-3 se; h1 |d b| <= 1e-3, |d se| <= 0.05 se (unrounded).
  An interval end beta +- q se (stat "end") carries those through: the beta tolerance at the interval's midpoint plus
  the se tolerance's factor (1e-3 linear, 0.05 h1) times the half-width, both from the original's two ends.
- S: |d| <= 4.5 * sqrt(se_orig^2 + se_second^2) + one printed unit; {"sd_of_R": R} gives the SE of an SD over R runs
  as |original| / sqrt(2 (R - 1)).
- T: printed equality only.

It writes OUTDIR/compare.jsonl (one line per token in classes.json and in the values), summary.json, summary.md and
meta.json, and prints the verdict counts and each miss with both printed values (the printed values are the paper's).
Exit 0 when every token passes, 3 when any does not (a miss, a token not computed, or one with no class).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from analysis import paper_numbers as pn

ROOT = Path(__file__).resolve().parents[2]


def unit_of(fmt: str) -> float:
    kind, n = pn.parse_fmt(fmt)
    if kind in ("int", "int_commas"):
        return 1.0
    if kind == "raw" or n is None:
        return 0.0
    if kind == "pct":
        return 10.0 ** (-n) / 100.0
    return 10.0 ** (-n)


def num(x: object) -> float | None:
    try:
        return float(pn.to_number(x))
    except (pn.Refused, TypeError, ValueError):
        return None


def printed_num(text: str) -> float | None:
    """A printed text as a number in its printed units: '+1.20' -> 1.2, '12.5%' -> 12.5, '$3.10' -> 3.1."""
    s = text.strip().rstrip("%")
    s = s[1:] if s.startswith("+") else s
    s = s.replace("$", "", 1) if s.startswith(("$", "-$", pn.MINUS + "$")) else s
    return num(s)


def judge(tid: str, cls: dict, second: object, orig: object, printed: str, fmt: str, entries: dict, src, nb: dict,
          scheme: str | None, se2: float | None) -> tuple[str, str, float | None]:
    """(verdict, rule, tolerance): verdict is pass, boundary, tolerance or miss."""
    try:
        sp = pn.format_value(second, fmt)
    except pn.Refused as exc:
        return "miss", f"unformattable: {exc}", None
    if sp == printed:
        return "pass", "printed", 0.0
    c = cls.get("class")
    v1, v2 = num(orig), num(second)
    if c == "T" or v1 is None or v2 is None:
        return "miss", "printed", None
    u = unit_of(fmt)
    d = abs(v2 - v1)
    if c == "E" or (c == "B" and scheme == "reproduced"):
        tol = 1e-9 * max(1.0, abs(v1))
        return ("boundary" if d <= tol else "miss"), "E", tol
    if c == "B":
        if "interval" in cls:
            other = cls["interval"]
            a1, a2 = printed_num(nb[other]["text"]), printed_num(printed)
            if a1 is None or a2 is None:
                return "miss", "B interval end without a numeric partner", None
            w = abs(a1 - a2)  # printed width, in printed units
            if pn.parse_fmt(fmt)[0] == "pct":
                w = w / 100.0
            tol = 0.1 * w + u
        elif "share_of_B" in cls:
            p = min(max(v1, 0.0), 1.0)
            tol = 4.5 * math.sqrt(2 * p * (1 - p) / int(cls["share_of_B"])) + u
        elif "count_of_B" in cls:
            nb_ = int(cls["count_of_B"])
            p = min(max(v1 / nb_, 0.0), 1.0)
            tol = nb_ * 4.5 * math.sqrt(2 * p * (1 - p) / nb_) + u
        elif "se_of_B" in cls:
            tol = 4.5 * abs(v1) / math.sqrt(int(cls["se_of_B"])) + u
        else:
            return "miss", "B without interval, share_of_B, count_of_B or se_of_B", None
        return ("tolerance" if d <= tol else "miss"), "B", tol
    if c == "M":
        model, stat = cls.get("model"), cls.get("stat")
        if model not in ("linear", "h1"):
            return "miss", "M without model", None
        if stat == "end":
            other = cls.get("interval")
            o = num(pn.locate(entries[other], src)) if other in entries else None
            if o is None:
                return "miss", "M interval end without a numeric partner", None
            mid, half = (v1 + o) / 2.0, abs(v1 - o) / 2.0
            tol = (1e-5 + 1e-4 * abs(mid) + 1e-3 * half) if model == "linear" else (1e-3 + 0.05 * half)
        elif model == "linear":
            tol = 1e-5 + 1e-4 * abs(v1) if stat == "beta" else 1e-3 * abs(v1)
        else:
            tol = 1e-3 if stat == "beta" else 0.05 * abs(v1)
        return ("tolerance" if d <= tol else "miss"), "M", tol
    if c == "S":
        o = cls.get("orig_se")
        if isinstance(o, dict) and "sd_of_R" in o:
            se1 = abs(v1) / math.sqrt(2 * (int(o["sd_of_R"]) - 1))
        elif isinstance(o, str) and o in entries:
            se1 = num(pn.locate(entries[o], src))
        else:
            se1 = num(o)
        if se1 is None or se2 is None:
            return "miss", "S without both SEs", None
        tol = 4.5 * math.sqrt(se1 ** 2 + se2 ** 2) + u
        return ("tolerance" if d <= tol else "miss"), "S", tol
    return "miss", f"unknown class {c!r}", None


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--numbers", default="results/paper-numbers/m4-paper-numbers-20261205/numbers.json")
    ap.add_argument("--classes", default="docs/rederive/classes.json")
    ap.add_argument("--spec-dir", default="analysis/paper_numbers_spec")
    ap.add_argument("--only-groups", default=None, help="comma-separated groups to report (default: those given)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    t0 = time.time()
    nb = json.loads(Path(a.numbers).read_text(encoding="utf-8"))["numbers"]
    classes = json.loads(Path(a.classes).read_text(encoding="utf-8"))
    entries = {e.id: e for sf in pn.load_specs(ROOT / a.spec_dir) for e in sf.entries}
    src = pn.Sources(ROOT)
    given: dict[str, tuple[object, str, dict]] = {}
    groups_given = set()
    for d in a.values:
        doc = json.loads((Path(d) / "values.json").read_text(encoding="utf-8"))
        groups_given.add(doc.get("unit"))
        for tid, v in doc.get("values", {}).items():
            if tid in given:
                print(f"refused: {tid} given twice", file=sys.stderr)
                return 2
            given[tid] = (v, doc.get("unit"), doc)
        for tid, why in doc.get("not_computed", {}).items():
            given.setdefault(tid, (None, doc.get("unit"), doc))
    want = set(a.only_groups.split(",")) if a.only_groups else groups_given
    ids = sorted({t for t, c in classes.items() if c.get("group") in want} | set(given))
    rows, counts = [], Counter()
    for tid in ids:
        cls = classes.get(tid, {})
        e = entries.get(tid)
        row = {"id": tid, "group": cls.get("group"), "class": cls.get("class")}
        if e is None or tid not in nb:
            row["verdict"] = "no spec entry"
        elif not cls:
            row["verdict"] = "no class"
        elif tid not in given or given[tid][0] is None:
            doc = given.get(tid, (None, None, {}))[2]
            row["verdict"] = "not computed"
            row["reason"] = doc.get("not_computed", {}).get(tid, "absent from the values")
            row["printed"] = nb[tid]["text"]
        else:
            v2, unit, doc = given[tid]
            orig, printed = pn.resolve(e, src)
            if printed != nb[tid]["text"]:
                row["verdict"] = "source changed since the build"
            else:
                se2 = num(doc.get("se", {}).get(tid)) if doc.get("se", {}).get(tid) is not None else None
                verdict, rule, tol = judge(tid, cls, v2, orig, printed, e.fmt, entries, src, nb,
                                           doc.get("seed_scheme"), se2)
                try:
                    sp = pn.format_value(v2, e.fmt)
                except pn.Refused:
                    sp = None
                row.update(verdict=verdict, rule=rule, tolerance=tol, printed=printed, second_printed=sp,
                           original=orig, second=v2, note=doc.get("notes", {}).get(tid))
        counts[row["verdict"]] += 1
        rows.append(row)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "compare.jsonl", "w", encoding="utf-8", newline="") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_group: dict[str, Counter] = {}
    for r in rows:
        by_group.setdefault(str(r.get("group")), Counter())[r["verdict"]] += 1
    summary = {"tokens": len(rows), "verdicts": dict(counts),
               "by_group": {g: dict(c) for g, c in sorted(by_group.items())}}
    with open(out / "summary.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(summary, fh, indent=1)
    ok = {"pass", "boundary", "tolerance"}
    lines = ["# Re-derivation comparison", "", f"Tokens: {len(rows)}", ""]
    lines += ["| Group | " + " | ".join(sorted(counts)) + " |", "|---|" + "---|" * len(counts)]
    for g, c in sorted(by_group.items()):
        lines.append(f"| {g} | " + " | ".join(str(c.get(k, 0)) for k in sorted(counts)) + " |")
    lines += ["", "## Not passed", ""]
    for r in rows:
        if r["verdict"] not in ok:
            lines.append(f"- `{r['id']}` ({r.get('group')}, {r.get('class')}): {r['verdict']}; printed "
                         f"{r.get('printed')!s}, second {r.get('second_printed')!s}"
                         + (f"; {r['reason']}" if r.get("reason") else ""))
    with open(out / "summary.md", "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                                    text=True, cwd=ROOT).stdout.strip())
    except OSError:
        commit, dirty = None, None
    meta = {"script": "analysis/rederive/compare.py", "git_commit": commit, "git_dirty_tracked": dirty,
            "numbers": a.numbers, "numbers_sha256": sha(Path(a.numbers)), "classes": a.classes,
            "classes_sha256": sha(Path(a.classes)),
            "values": [{"dir": d, "sha256": sha(Path(d) / "values.json")} for d in a.values],
            "cpu_seconds": round(time.process_time(), 3), "wall_seconds": round(time.time() - t0, 3)}
    with open(out / "meta.json", "w", encoding="utf-8", newline="") as fh:
        json.dump(meta, fh, indent=1)
    print("verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    for r in rows:
        if r["verdict"] not in ok:
            print(f"not passed: {r['id']} {r['verdict']} printed={r.get('printed')} second={r.get('second_printed')}")
    print(f"wrote {out.as_posix()}/compare.jsonl, summary.json, summary.md, meta.json")
    return 0 if all(r["verdict"] in ok for r in rows) else 3


if __name__ == "__main__":
    sys.exit(main())
