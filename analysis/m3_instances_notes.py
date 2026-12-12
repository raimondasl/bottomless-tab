"""Descriptive notes on the 6 M3 instances, written after the draw. They are not part of the draw and decide nothing.

The draw (`analysis/m3_instances.py`) reads only the admission record. This script runs after it, on committed files
the draw never reads, and appends a labelled section to the run's `summary.md` plus `notes.json`:

- **The G1 pilot's P(dT > δ)** per instance (`results/loops/pilot-luna-20261010/summary.json`, `quality.per_instance`,
  luna-flex F1, improving / labelled; the rates of decisions 2026-10-14 (night), item 4):
  - which drawn instances are below 10%;
  - where the drawn set's mean rate sits among every stratified draw of the same sizes (C(7,3) × C(5,3) = 350 for
    the 6; C(7,2) × C(5,2) = 210 for descoping step 5's 4): the share whose mean is at or below it. The rates are
    exact fractions, so ties are exact.
- **`pass_multistep` is not the measured climb type** (`results/admission/admission-20261002/candidates.csv`):
  admission's `pass_multistep` also needs `pass_v3_rule2`, so it can differ from `measured_climb`.
- **When the seed string was fixed:** the commits that added the module (the seed string) and its tests (the expected
  draw), from git.

    uv run python analysis/m3_instances_notes.py --run-id m3-instances-<date>
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from analysis import m3_instances as m3

REPO = m3.REPO
LF = "\n"
PILOT = REPO / "results" / "loops" / "pilot-luna-20261010" / "summary.json"
CANDIDATES = REPO / "results" / "admission" / "admission-20261002" / "candidates.csv"
PILOT_VARIANT = ("luna-flex", "F1")
THRESHOLD = Fraction(1, 10)  # the 10% of PLAN §12's G1 row and admission criterion 3
SECTION = "## Descriptive notes, after the draw (they decide nothing)"
Refused = m3.Refused


def pilot_counts(summary: dict) -> dict[str, tuple[int, int]]:
    """Each instance's pilot (improving, labelled) for ``PILOT_VARIANT``; P(dT > δ) is their ratio."""
    out: dict[str, tuple[int, int]] = {}
    for r in summary["quality"]["per_instance"]:
        if (r["proposer_label"], r["arm"]) != PILOT_VARIANT:
            continue
        if r["instance_id"] in out:
            raise Refused(f"the pilot summary has two {PILOT_VARIANT} rows for {r['instance_id']}")
        out[r["instance_id"]] = (int(r["improving"]), int(r["labelled"]))
    return out


def pilot_rates(counts: dict[str, tuple[int, int]]) -> dict[str, Fraction]:
    return {i: Fraction(x, n) for i, (x, n) in counts.items()}


def standing(by_stratum: dict[str, list[str]], drawn: dict[str, list[str]], rates: dict[str, Fraction]) -> dict:
    """The drawn set's mean rate, and how many of all stratified draws of the same sizes have a mean at or below it."""
    missing = sorted({i for ids in by_stratum.values() for i in ids} - set(rates))
    if missing:
        raise Refused(f"no pilot rate for {missing}")

    def mean(ids):
        return sum((rates[i] for i in ids), Fraction(0)) / len(ids)

    mine = mean([i for ids in drawn.values() for i in ids])
    means = [mean([i for c in combo for i in c])
             for combo in product(*(combinations(by_stratum[s], len(drawn[s])) for s in drawn))]
    at_or_below = sum(m <= mine for m in means)
    return {"mean": mine, "draws": len(means), "at_or_below": at_or_below, "share": Fraction(at_or_below, len(means))}


def multistep(rows: list[dict], by_stratum: dict[str, list[str]]) -> dict:
    """``pass_multistep`` against the measured climb type, on the admitted instances."""
    two = set(by_stratum["two_step"])
    admitted = [r for r in rows if r["admitted"] == "True"]
    flag = {r["candidate_id"]: r["pass_multistep"] == "True" for r in admitted}
    return {"pass_multistep": sum(flag.values()), "measured_two_step": len(two), "admitted": len(admitted),
            "differ": sorted(i for i, f in flag.items() if f != (i in two))}


def _seed_commits() -> dict:
    def added(path):
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path], cwd=REPO,
                             capture_output=True, text=True).stdout.split()
        return out[-1] if out else None
    return {"module": added("analysis/m3_instances.py"), "tests": added("tests/test_m3_instances.py")}


def _f(x: Fraction) -> str:
    return f"{float(x):.3f}"


def lean(share: Fraction) -> str:
    """Plain words for where a drawn set's mean sits among all stratified draws (the share at or below it)."""
    if share <= Fraction(1, 4):
        return "it leans towards low pilot rates"
    if share <= Fraction(1, 2):
        return "it is not favourable: it does not lean towards high pilot rates"
    if share <= Fraction(3, 4):
        return "it leans somewhat towards high pilot rates"
    return "it leans towards high pilot rates"


def render(counts: dict, by_stratum: dict, drawn: dict, descoped: dict, st6: dict, st4: dict, ms: dict,
           commits: dict) -> str:
    rates = pilot_rates(counts)
    chosen = [i for s in m3.STRATA for i in drawn[s]]
    below = sorted((i for i in rates if rates[i] < THRESHOLD), key=lambda i: (rates[i], i))
    low = [i for i in below if i in chosen]
    L = [SECTION, "",
         "Written by `analysis/m3_instances_notes.py` after the draw, from committed files the draw does not read. "
         "Nothing here changes the draw, the seed string or the step-5 four.", "",
         f"- **The G1 pilot's P(dT > δ)** (`{m3._rel(PILOT)}`, {PILOT_VARIANT[0]} {PILOT_VARIANT[1]}, improving / "
         "labelled):",
         f"  - {len(low)} of the 6 drawn are among the {len(below)} instances below 10%: "
         + ", ".join(f"{i} ({_f(rates[i])})" for i in low) + ".",
         f"  - The 6's mean rate is {_f(st6['mean'])}. Of all {st6['draws']} stratified draws, {st6['at_or_below']} "
         f"({float(st6['share']):.0%}) have a mean at or below it, so {lean(st6['share'])}.",
         f"  - If descoping step 5 is taken, the 4's mean rate is {_f(st4['mean'])}. Of all {st4['draws']} stratified "
         f"draws of 2 + 2, {st4['at_or_below']} ({float(st4['share']):.0%}) have a mean at or below it, so "
         f"{lean(st4['share'])}. This is stated as a fact and decides nothing.", "",
         "  | Stratum (measured) | Instance | Pilot P(dT > δ) | Drawn | Step-5 four |", "  |---|---|---:|---|---|"]
    four = {i for ids in descoped.values() for i in ids}
    for s in m3.STRATA:
        for i in sorted(by_stratum[s], key=lambda i: (rates[i], i)):
            L.append(f"  | {s.replace('_', '-')} | {i} | {_f(rates[i])} ({counts[i][0]}/{counts[i][1]})"
                     f" | {'yes' if i in chosen else ''} | {'yes' if i in four else ''} |")
    same = commits["module"] and commits["module"] == commits["tests"]
    L += ["",
          "- **When the seed string was fixed.** "
          + (f"The seed string (the module), the code and the expected draw (its tests) were committed together in "
             f"`{commits['module'][:12]}`. " if same else
             f"The module (with the seed string) was added in `{str(commits['module'])[:12]}` and its tests (with "
             f"the expected draw) in `{str(commits['tests'])[:12]}`. ")
          + "The record cannot show that the seed string was fixed before the draw was seen. That rests on the "
          "statement that the string was new (used nowhere else in the repo) and was used once.",
          f"- **`pass_multistep` is not the measured climb type.** In `{m3._rel(CANDIDATES)}`, admission's "
          f"`pass_multistep` is true on {ms['pass_multistep']} of the {ms['admitted']} admitted instances, while "
          f"`measured_climb` is two-step on {ms['measured_two_step']}. `pass_multistep` also needs `pass_v3_rule2`; "
          f"the two differ on {', '.join(ms['differ']) or 'none'}. The strata use `measured_climb`.", ""]
    return LF.join(L)


def _git() -> dict:
    return m3._git()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    out = Path(m3.OUT) / a.run_id
    summary_md = out / "summary.md"
    if not (out / "meta.json").exists() or not summary_md.exists():
        raise Refused(f"{out} has no draw record (run analysis/m3_instances.py first)")
    if (out / "notes.json").exists() or SECTION in summary_md.read_text(encoding="utf-8"):
        raise Refused(f"{out} already has its notes")
    started = datetime.now(timezone.utc).isoformat()
    git = _git()
    record_raw = (out / "meta.json").read_bytes()
    record = json.loads(record_raw.decode("utf-8"))
    by_stratum, drawn = record["strata"], record["drawn"]
    descoped = record["if_descoping_step_5"]["drawn"]
    pilot_raw, cand_raw = Path(PILOT).read_bytes(), Path(CANDIDATES).read_bytes()
    counts = pilot_counts(json.loads(pilot_raw.decode("utf-8")))
    rates = pilot_rates(counts)
    st6, st4 = standing(by_stratum, drawn, rates), standing(by_stratum, descoped, rates)
    ms = multistep(list(csv.DictReader(io.StringIO(cand_raw.decode("utf-8")))), by_stratum)
    commits = _seed_commits()
    with summary_md.open("a", encoding="utf-8", newline=LF) as f:
        f.write(LF + render(counts, by_stratum, drawn, descoped, st6, st4, ms, commits))

    def num(st):
        return {"mean": str(st["mean"]), "mean_float": float(st["mean"]), "draws": st["draws"],
                "at_or_below": st["at_or_below"], "share": float(st["share"])}
    notes = {"experiment": "m3-instances-notes", "run_id": a.run_id, "script": "analysis/m3_instances_notes.py", **git,
             "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "descriptive": True,
             "inputs": {m3._rel(out / "meta.json"): hashlib.sha256(record_raw).hexdigest(),
                        m3._rel(PILOT): hashlib.sha256(pilot_raw).hexdigest(),
                        m3._rel(CANDIDATES): hashlib.sha256(cand_raw).hexdigest()},
             "pilot_variant": list(PILOT_VARIANT),
             "pilot_counts": {i: {"improving": x, "labelled": n} for i, (x, n) in sorted(counts.items())},
             "below_10pct": sorted(i for i in rates if rates[i] < THRESHOLD),
             "drawn_below_10pct": sorted(i for ids in drawn.values() for i in ids if rates[i] < THRESHOLD),
             "standing_6": num(st6), "standing_step5_4": num(st4), "multistep": ms, "seed_commits": commits}
    (out / "notes.json").write_text(json.dumps(notes, indent=1) + LF, encoding="utf-8", newline=LF)
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
