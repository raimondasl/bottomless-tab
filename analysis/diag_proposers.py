"""Proposers compared on the proposer diagnostic (EXPLORATORY): failure rate, real improvements and cost per call
for each variant, projected to a K = 100 loop and to the plan's loop counts.

    uv run python analysis/diag_proposers.py --run diag-20261007

Reads results/diag/<run>/units.jsonl, meta.json and summary.md (written by harness/diag.py) and the frozen δ headroom
terms (results/delta/delta-floor-20261004/delta_floor.csv, column ``delta_headroom_term`` per instance). Writes
results/diag/<run>/proposers.md and proposers.csv. Not pre-registered and not a gate input.

Definitions (per variant):
- units counted: units with status valid or failed (API-error units are left out, as in summary.md); failures and
  the failure rate with a 95% Wilson interval.
- real improvements: valid units whose dT (incumbent minus proposal, exact risk; positive is better) is above the
  instance's δ headroom term, as a share of all counted units (Wilson interval) and of the valid units.
- $ per call, as summary.md's "Cost, tokens and latency per call" table: one call per unit (the call it used), over
  every unit of the variant that has one, leaving out calls that reported no usage. The list cost is at the
  registry's undiscounted list prices; the billed estimate is the provider's own cost where the call reports one,
  else the list cost.
- projected attempts per K = 100 loop: 100 / (1 - failure rate), since failures do not count toward K (A13 in the
  pilot configs). A projection above the 150-attempt cap is flagged: such a loop ends at 150 attempts with
  150 x (1 - failure rate) valid proposals. Projected $ per loop: the attempts x the $ per call.

A check compares the failure rates, valid counts, mean dT and $ per call with summary.md's tables at the precision
summary.md prints them, and stops with an error if any differs or a variant is missing from either.

An operational-only run (``harness.diag --operational-only``, the second-proposer diagnostic of 2026-10-20) is refused:
its committed units hold no dT, and its outcome fields stay raw until after the PREREG amendment (D5).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from bottomless.seeds import REPO_ROOT

USAGE_MISSING = "usage missing: no input tokens reported; recorded at the call's hard bound"  # harness/llm.py
DIAG_ROOT = REPO_ROOT / "results" / "diag"
DELTA_CSV = REPO_ROOT / "results" / "delta" / "delta-floor-20261004" / "delta_floor.csv"
Z95 = 1.959963984540054
K, MAX_ATTEMPTS = 100, 150  # the pilot configs: K = 100, failures do not count, at most 150 attempts (A13)
# PLAN §13's loop counts (and §12's M1 pilot and smoke loops), with the variant that stands for each proposer
PRIMARY, SECOND, FRONTIER = "v8s", "v7s", "v4s"
GRID = (("M1", "pilot: 24 loops and 8 criterion-3 probes (PLAN §12)", PRIMARY, 32),
        ("M1", "second-proposer smoke test (PLAN §12)", SECOND, 6),
        ("M1", "frontier pilot (PLAN §6.5)", FRONTIER, 2),
        ("M2", "main grid: 712 loop-equivalents (PLAN §13)", PRIMARY, 712),
        ("M3", "online confirmation and Bottomless-real: 480 loops (PLAN §13)", PRIMARY, 480),
        ("M3", "second-proposer subset: 60 loops (PLAN §13)", SECOND, 60))
ROLES = {PRIMARY: "primary proposer from 2026-10-08", SECOND: "second proposer from 2026-10-08",
         FRONTIER: "frontier pilot"}


class CheckFailed(SystemExit):
    """The numbers differ from summary.md's: a bug here or there, never a result."""


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """The Wilson score interval of k successes in n (None for n = 0)."""
    if n <= 0:
        return None
    p, z2 = k / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rate_text(k: int, n: int) -> str:
    """k/n = rate [Wilson 95%], as summary.md prints a failure rate."""
    ci = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if n else "0/0"


def fmt(x, d: int) -> str:
    return "" if x is None else f"{x:.{d}f}"


@dataclass(frozen=True)
class Row:
    variant: str
    setting: str
    units: int
    failures: int
    valid: int
    real: int
    dT_missing: int  # valid units without a dT (never counted as a real improvement)
    mean_dT: float | None
    calls: int  # priced calls behind the $ per call
    list_per_call: float | None
    billed_per_call: float | None
    provider_per_call: float | None  # over the calls that report a provider cost (summary.md's column)
    provider_calls: int

    @property
    def failure_rate(self) -> float:
        return self.failures / self.units if self.units else math.nan

    @property
    def billed_source(self) -> str:
        return "provider" if self.provider_calls == self.calls else "list" if self.provider_calls == 0 else "mixed"

    @property
    def raw_attempts(self) -> float:
        return K / (1 - self.failure_rate) if self.failure_rate < 1 else math.inf

    @property
    def capped(self) -> bool:
        return self.raw_attempts > MAX_ATTEMPTS

    @property
    def attempts(self) -> float:
        return min(self.raw_attempts, MAX_ATTEMPTS)

    @property
    def valid_per_loop(self) -> float:
        return MAX_ATTEMPTS * (1 - self.failure_rate) if self.capped else float(K)

    def per_loop(self, per_call: float | None) -> float | None:
        return None if per_call is None else self.attempts * per_call


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_delta(path: Path = DELTA_CSV) -> dict[str, float]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {r["instance_id"]: float(r["delta_headroom_term"]) for r in rows}
    if len(out) != len(rows):
        raise CheckFailed(f"{path}: an instance appears twice")
    return out


def variant_order(meta: dict, units: list[dict]) -> list[str]:
    """meta.json's variant order (the diagnostic's), then any other variant in order of first appearance."""
    seen = [v for v in (meta.get("variants") or {}) if any(u["variant"] == v for u in units)]
    for u in units:
        if u["variant"] not in seen:
            seen.append(u["variant"])
    return seen


def rows(meta: dict, units: list[dict], delta: dict[str, float]) -> list[Row]:
    out = []
    for v in variant_order(meta, units):
        us = [u for u in units if u["variant"] == v]
        ev = [u for u in us if u["status"] in ("valid", "failed")]
        ok = [u for u in ev if u["status"] == "valid"]
        missing = sorted({u["instance_id"] for u in ok} - set(delta))
        if missing:
            raise CheckFailed(f"{v}: no δ headroom term for {missing} in {DELTA_CSV}")
        real = sum(u.get("dT_ll") is not None and u["dT_ll"] > delta[u["instance_id"]] for u in ok)
        calls = [u["call"] for u in us if u.get("call") and USAGE_MISSING not in (u["call"].get("flags") or [])]
        prov = [c["cost_usd_provider"] for c in calls if c.get("cost_usd_provider") is not None]
        billed = [c["cost_usd_provider"] if c.get("cost_usd_provider") is not None else c["cost_usd_list"]
                  for c in calls]
        setting = ((meta.get("variants") or {}).get(v) or {}).get("setting", "")
        out.append(Row(v, setting, len(ev), sum(u["status"] == "failed" for u in ev), len(ok), real,
                       sum(u.get("dT_ll") is None for u in ok), mean(u.get("dT_ll") for u in ok), len(calls),
                       mean(c["cost_usd_list"] for c in calls), mean(billed), mean(prov), len(prov)))
    return out


# the check against summary.md --------------------------------------------------------------------------------------
def _table(md: str, heading: str) -> dict[str, list[str]]:
    """The rows of the first table under ``## heading``, by their first cell."""
    i = md.find(f"\n## {heading}\n")
    if i < 0:
        raise CheckFailed(f"summary.md has no section {heading!r}")
    body = md[i + len(heading) + 5:]
    lines, started = [], False
    for line in body.split("\n"):
        if line.startswith("|"):
            started = True
            lines.append(line)
        elif started:
            break
    out = {}
    for line in lines[2:]:  # header and rule
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        out.setdefault(cells[0], cells)
    return out


def check(rs: list[Row], md: str) -> list[str]:
    """Compares with summary.md's failure-rate, cost and valid-proposal tables at their printed precision. Returns
    the comparisons made; raises CheckFailed on the first difference (all of them listed)."""
    rates = _table(md, "Failure rate by variant")
    costs = _table(md, "Cost, tokens and latency per call")
    valid = _table(md, "Valid proposals: scores against the prompt's incumbent")
    bad, done = [], []
    mine = {r.variant for r in rs}
    for name, t in (("failure-rate", rates), ("cost", costs), ("valid-proposal", valid)):
        theirs = {k for k in t if re.fullmatch(r"v\d+[a-z]*", k)}
        if theirs != mine:
            bad.append(f"{name} table: variants {sorted(theirs)} in summary.md, {sorted(mine)} here")
    for r in rs:
        want = {"units counted": (rates.get(r.variant, [""] * 7)[4], str(r.units)),
                "valid": (rates.get(r.variant, [""] * 7)[5], str(r.valid)),
                "failure rate": (rates.get(r.variant, [""] * 7)[6], rate_text(r.failures, r.units)),
                "mean list $/call": (costs.get(r.variant, [""] * 10)[4], fmt(r.list_per_call, 5)),
                "mean provider $/call": (costs.get(r.variant, [""] * 10)[5], fmt(r.provider_per_call, 5)),
                "valid (scores table)": (valid.get(r.variant, [""] * 7)[1], str(r.valid)),
                "mean dT": (valid.get(r.variant, [""] * 7)[5], fmt(r.mean_dT, 4))}
        for what, (theirs, ours) in want.items():
            if theirs != ours:
                bad.append(f"{r.variant} {what}: summary.md {theirs!r}, here {ours!r}")
            done.append(f"{r.variant} {what}")
        if r.billed_source == "mixed":
            bad.append(f"{r.variant}: some calls report a provider cost and some do not; the billed estimate "
                       f"cannot be checked against summary.md")
    if bad:
        raise CheckFailed("analysis/diag_proposers.py disagrees with summary.md:\n  " + "\n  ".join(bad))
    return done


# outputs ---------------------------------------------------------------------------------------------------------
CSV_COLUMNS = ("variant", "setting", "units", "failures", "failure_rate", "failure_rate_lo", "failure_rate_hi",
               "valid", "real_improvements", "real_share_of_units", "real_share_lo", "real_share_hi",
               "real_share_of_valid", "mean_dT_valid", "valid_without_dT", "priced_calls", "usd_per_call_billed_est",
               "usd_per_call_list", "billed_est_source", "attempts_per_loop", "over_attempt_cap", "valid_per_loop",
               "usd_per_loop_billed_est", "usd_per_loop_list")


def csv_rows(rs: list[Row]) -> list[dict]:
    out = []
    for r in rs:
        f, s = wilson(r.failures, r.units), wilson(r.real, r.units)
        out.append({"variant": r.variant, "setting": r.setting, "units": r.units, "failures": r.failures,
                    "failure_rate": r.failure_rate, "failure_rate_lo": f[0], "failure_rate_hi": f[1],
                    "valid": r.valid, "real_improvements": r.real, "real_share_of_units": r.real / r.units,
                    "real_share_lo": s[0], "real_share_hi": s[1],
                    "real_share_of_valid": r.real / r.valid if r.valid else None, "mean_dT_valid": r.mean_dT,
                    "valid_without_dT": r.dT_missing, "priced_calls": r.calls,
                    "usd_per_call_billed_est": r.billed_per_call, "usd_per_call_list": r.list_per_call,
                    "billed_est_source": r.billed_source, "attempts_per_loop": r.attempts,
                    "over_attempt_cap": r.capped, "valid_per_loop": r.valid_per_loop,
                    "usd_per_loop_billed_est": r.per_loop(r.billed_per_call),
                    "usd_per_loop_list": r.per_loop(r.list_per_call)})
    return out


def write_csv(path: Path, rs: list[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        w.writeheader()
        for row in csv_rows(rs):
            w.writerow({k: "" if v is None else repr(v) if isinstance(v, float) else v for k, v in row.items()})


def render(run: str, meta: dict, rs: list[Row], checked: int) -> str:
    by = {r.variant: r for r in rs}
    most = max(r.units for r in rs)
    fewer = ", ".join(f"{r.variant} {r.units}" for r in rs if r.units < most)
    front = (meta.get("args") or {}).get("frontier_prompts")
    if fewer:
        fewer = f"fewer for {fewer}" + (f"; v4 and v4s ran on the first {front} prompts in sample order only"
                                        if front else "")
    L = [f"# Proposers on the proposer diagnostic {run} (EXPLORATORY)", "",
         "Generated by `analysis/diag_proposers.py` from this folder's units.jsonl and the frozen δ headroom terms "
         "(`results/delta/delta-floor-20261004/delta_floor.csv`); do not edit by hand. Exploratory: not "
         "pre-registered, not a gate input.", "",
         "In plain words: for each model setting the diagnostic tried, how often a reply failed, how often it beat "
         "the prompt's current model by more than the instance's δ headroom term in exact risk, what a call costs, "
         "and what a K = 100 loop and the plan's loop counts would cost at those rates.", "",
         f"Check: the failure rates, valid counts, mean dT and $ per call below agree with `summary.md` at its "
         f"printed precision ({checked} comparisons; the script stops with an error if one differs).", "",
         "## Per variant", "",
         "Failure rate and real improvements: k/n = rate [95% Wilson]. Real improvement: a valid proposal whose dT "
         "(incumbent minus proposal, exact risk; positive is better) is above the instance's δ headroom term. $ per "
         "call: the call each unit used, as summary.md's cost table (billed estimate: the provider's own cost where "
         "the call reports one, else list).", "",
         "| variant | setting | units | failure rate | valid | real improvements, of all units | of valid | "
         "mean dT (valid) | billed est. $/call | list $/call |", "|---|---|---:|---|---:|---|---:|---:|---:|---:|"]
    for r in rs:
        tag = f" ({ROLES[r.variant]})" if r.variant in ROLES else ""
        L.append(f"| {r.variant}{tag} | {r.setting} | {r.units} | {rate_text(r.failures, r.units)} | {r.valid} | "
                 f"{rate_text(r.real, r.units)} | {r.real / r.valid if r.valid else 0:.2f} | {fmt(r.mean_dT, 4)} | "
                 f"{fmt(r.billed_per_call, 5)}{'' if r.billed_source == 'provider' else ' (list)'} | "
                 f"{fmt(r.list_per_call, 5)} |")
    missing = sum(r.dT_missing for r in rs)
    L += ["", "(list): the provider reports no cost of its own (OpenAI), so the billed estimate is the list cost "
              "at the requested tier's price (Flex for the OpenAI variants)."
          + (f" Valid units without a dT, never counted as a real improvement: {missing}." if missing else ""), "",
          "## Projected per K = 100 loop", "",
          f"Attempts: {K} / (1 - failure rate), since failures do not count toward K in the pilot configs (A13). A "
          f"projection above the {MAX_ATTEMPTS}-attempt cap is flagged: such a loop stops at {MAX_ATTEMPTS} attempts "
          f"with {MAX_ATTEMPTS} x (1 - failure rate) valid proposals instead of {K}. $ per loop: the attempts x the "
          "$ per call.", "",
          "| variant | attempts per loop | valid proposals per loop | billed est. $/loop | list $/loop |",
          "|---|---:|---:|---:|---:|"]
    for r in rs:
        att = (f"**over the cap: {fmt(r.raw_attempts, 1)}; stops at {MAX_ATTEMPTS}**" if r.capped
               else fmt(r.attempts, 1))
        L.append(f"| {r.variant} | {att} | {fmt(r.valid_per_loop, 1)} | {fmt(r.per_loop(r.billed_per_call), 4)} | "
                 f"{fmt(r.per_loop(r.list_per_call), 4)} |")
    L += ["", "## Grid projection", "",
          f"Per-loop cost x loop counts, for the primary proposer ({PRIMARY}), the second proposer ({SECOND}) and "
          f"the frontier pilot ({FRONTIER}). The M2 and M3 counts are PLAN §13's (M2: 712 loop-equivalents; M3: 480 "
          "primary loops and 60 second-proposer loops), the M1 counts PLAN §12's and §6.5's. The budget's recorded "
          "spend counts each call at the larger of its list and billed cost, so the list column is what the caps "
          "see.", "",
          "| milestone | item | variant | loops | billed est. $/loop | list $/loop | billed est. total $ | list total $ |",
          "|---|---|---|---:|---:|---:|---:|---:|"]
    for ms, item, v, n in GRID:
        r = by.get(v)
        if r is None:
            L.append(f"| {ms} | {item} | {v} (not in this run) | {n} | | | | |")
            continue
        b, li = r.per_loop(r.billed_per_call), r.per_loop(r.list_per_call)
        L.append(f"| {ms} | {item} | {v} | {n} | {fmt(b, 4)} | {fmt(li, 4)} | {fmt(None if b is None else n * b, 2)} "
                 f"| {fmt(None if li is None else n * li, 2)} |")
    L += ["", "## What this does not show", "",
          "- One-step replies to prompts taken from DeepSeek loops: every prompt's history and incumbent come from "
          "another model's loop. In a loop, where the incumbent keeps improving, the real-improvement rates will be "
          "lower; failure rates and cost per call can also differ once a model answers its own history.",
          f"- Small n: {most} prompts per variant"
          + (f" ({fewer})" if fewer else "") + "; the intervals are wide and prompts from one loop are not "
          "independent.",
          "- The δ headroom term is a lower bound on δ (δ = max(headroom term, 5 x the exact scorer's SE), definition "
          "5), so the real-improvement rate here is an upper bound.",
          "- DeepInfra's promotions (GLM-5.3 37.5% off, DeepSeek-V4.1-Flash 30% off; harness/providers.py) are in the "
          "billed estimate and may end; the list columns do not depend on them.",
          "- The projections assume every attempt of a loop fails at the variant's one-step rate and costs its mean "
          "$ per call; neither is measured in a loop yet. The M1 pilot measures both.",
          "- Exploratory: not pre-registered, not a gate input, and no model is chosen here."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a diagnostic run id, e.g. diag-20261007")
    ap.add_argument("--root", default=str(DIAG_ROOT), help=argparse.SUPPRESS)  # tests
    ap.add_argument("--delta", default=str(DELTA_CSV), help=argparse.SUPPRESS)  # tests
    a = ap.parse_args(argv)
    d = Path(a.root) / a.run
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("operational_only") or (meta.get("args") or {}).get("operational_only"):
        raise SystemExit(f"{a.run} is an operational-only run (results/decisions.md 2026-10-20, D5): its real "
                         f"improvements need dT, which stays in raw files until after the PREREG amendment; its own "
                         f"summary.md (harness.diag summary) has the choice rule's operational figures")
    rs = rows(meta, load_jsonl(d / "units.jsonl"), load_delta(Path(a.delta)))
    checked = check(rs, (d / "summary.md").read_text(encoding="utf-8"))
    (d / "proposers.md").write_text(render(a.run, meta, rs, len(checked)), encoding="utf-8", newline="\n")
    write_csv(d / "proposers.csv", rs)
    print(f"wrote {d / 'proposers.md'} and {d / 'proposers.csv'} ({len(rs)} variants, {len(checked)} checks "
          f"against summary.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
