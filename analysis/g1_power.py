"""G1's power re-estimate from the pilot's loops (PLAN §10 "Power", §12 G1 "Pilot SDs -> power").

    uv run python analysis/g1_power.py --run-id g1-power-<date> --loops results/loops/<run>/loops.jsonl [--loops ...]

Reads only committed ``loops.jsonl`` files written by ``analysis/loop_summary.py`` (one line per loop with its
nested reads); no raw file, no Docker, no key, no master seed. Writes ``results/power/<run_id>/summary.md``,
``summary.json`` and ``meta.json``. Numbers only: no design is proposed here.

- **Which loops.** Loops whose loop.json said ``done``. A read enters only if it is not truncated (§4.5), so a loop
  that stopped short of K = 100 gives its K = 10 and 30 reads only. Loops are grouped by proposer label, n and K.
- **Variance components** of E1 (optimism, SU) by the one-way ANOVA method, instances as groups and loops (draws) within
  them: ``loop_summary.variance_components``, the function that writes the summary's SD table, so the point values
  match it. A singleton instance (one loop, e.g. a criterion-3 probe) adds to the between-instance mean square only.
- **Uncertainty of the SDs.** The within SD's interval is the chi-square interval on N - G degrees of freedom. For
  the between SD only a conservative upper bound is given: sqrt(MSB / n0) at the chi-square bound on G - 1 degrees
  of freedom (MSW is not subtracted), because 4 instances cannot pin it. The "pessimistic" rows use both upper
  bounds at 80% (one-sided).
- **Designs.** For I instances and D draws per instance, the SE of a mean is sqrt(sd_b^2 / I + sd_w^2 / (I D)),
  given with its 95% half-width. A paired contrast (an agent against a control on the same cells: same instance,
  draw, n and setting, by ``cell_id``) has its own components, from the per-cell differences; under the plan's
  assumption (no instance term, independent loop noise in each arm) its SE is sqrt(2 sd_w^2 / (I D)). For a
  contrast, the minimum detectable difference is (z_0.975 + z_0.80) x SE = 2.80 SE (two-sided 5%, 80% power, the
  plan's convention); a t-based multiplier on I - 1 degrees of freedom is given beside it. "MDD <= 0.5 SU needs"
  solves the SE formula for D at I = 12 (PLAN §10: "add draws before cutting instances"); when the instance term
  alone exceeds the target, no D reaches it, and the instances needed at D = 10 are given instead.
- **What it does not show.** The pilot has 4 instances with 2 draws per n (plus single-loop probes at n = 2,000), so
  the between-instance SD is barely estimated; K = 300, F0, F3, D2 and C2 have no pilot loops; the H1 slope and the
  gate AUCs (PLAN §10: SE 0.015-0.02 from the design review) are not re-estimated here.
- **Sensitivity readings with loops left out** (decisions.md, 2026-10-12 (evening), item 2; not pre-registered):
  ``--exclude-loops FILE`` or ``--exclude-affected <contention attempts.csv>`` (``analysis/contention_rules.py``) drop
  the named loops' lines before anything is computed (a listed loop id from every run; a loop the rule names only
  from the record's pilot run, by (run_id, loop_id)); a paired cell then keeps its control loop alone, so it forms no
  pair. summary.md, summary.json and meta.json say which loops were left out and why. Such a run is refused into a
  folder that already holds a power summary without loops left out. A loops.jsonl that ``loop_summary`` itself wrote
  with loops left out (its lines carry ``sensitivity``) is reported as such. Without either option and with such
  inputs absent, nothing of this appears.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from scipy import stats

from analysis import contention_rules as cr
from analysis.loop_summary import git_info, variance_components
from bottomless.seeds import REPO_ROOT

OUT_ROOT = REPO_ROOT / "results" / "power"
LF = chr(10)
Z_ALPHA, Z_POWER = 1.959963984540054, 0.8416212335729143  # two-sided 5%; 80% power
MDD_TARGET = 0.5  # PLAN §10: "If the minimum detectable difference exceeds 0.5 SU, add draws"
PLAN_SD_B, PLAN_SD_W = 0.7, 1.0  # PLAN §10's design-review assumption
DESIGNS = ((12, 10), (12, 8), (12, 5), (4, 3))  # the grid, PLAN §13 descoping step 3, a smaller grid, the card's 4 x 3
UPPER_Q = 0.80  # one-sided level of the "pessimistic" SD bounds
AGENT_KINDS = ("llm", "scripted")


def read_loops(paths: list[Path]) -> list[dict]:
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


def e1_reads(r: dict) -> dict[int, float]:
    """K -> E1 in SU for the loop's non-truncated reads (done loops only)."""
    if not r.get("done"):
        return {}
    return {e["K"]: float(e["E1_SU"]) for e in r.get("reads") or []
            if e.get("E1_SU") is not None and not e.get("truncated")}


def components(groups: dict[str, list[float]]) -> dict:
    """variance_components plus the mean squares, n0 and the SD bounds described in the docstring."""
    vc = variance_components(groups)
    g = {k: [float(x) for x in v] for k, v in groups.items() if v}
    N, G = sum(map(len, g.values())), len(g)
    out = {**vc, "mean": statistics.fmean([x for v in g.values() for x in v]) if N else None,
           "msw": None, "msb": None, "n0": None, "sd_within_ci95": None, "sd_within_upper80": None,
           "sd_between_upper80": None}
    dfw = N - G
    if dfw > 0:
        msw = vc["sd_within"] ** 2
        out["msw"] = msw
        out["sd_within_ci95"] = (math.sqrt(dfw * msw / stats.chi2.ppf(0.975, dfw)),
                                 math.sqrt(dfw * msw / stats.chi2.ppf(0.025, dfw)))
        out["sd_within_upper80"] = math.sqrt(dfw * msw / stats.chi2.ppf(1 - UPPER_Q, dfw))
    if G > 1 and N > 0:
        grand = statistics.fmean([x for v in g.values() for x in v])
        msb = sum(len(v) * (statistics.fmean(v) - grand) ** 2 for v in g.values()) / (G - 1)
        n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (G - 1)
        out["msb"], out["n0"] = msb, n0
        out["sd_between_upper80"] = math.sqrt((G - 1) * msb / (n0 * stats.chi2.ppf(1 - UPPER_Q, G - 1)))
    return out


def se(sd_b: float | None, sd_w: float | None, i: int, d: int) -> float | None:
    if sd_w is None:
        return None
    return math.sqrt((sd_b or 0.0) ** 2 / i + sd_w ** 2 / (i * d))


def mdd(s: float | None, i: int | None = None) -> dict:
    """The minimum detectable difference at the plan's z multiplier, and at a t multiplier on i - 1 df."""
    if s is None:
        return {"z": None, "t": None}
    t = (stats.t.ppf(0.975, i - 1) + stats.t.ppf(0.80, i - 1)) * s if i and i > 1 else None
    return {"z": (Z_ALPHA + Z_POWER) * s, "t": t}


def draws_needed(sd_b: float | None, sd_w: float | None, i: int = 12, target: float = MDD_TARGET) -> dict:
    """The smallest D with MDD <= target at I = i; or, if the instance term alone is too large, the instances
    needed at D = 10."""
    if sd_w is None:
        return {"draws": None, "instances_at_10_draws": None}
    budget = (target / (Z_ALPHA + Z_POWER)) ** 2
    b = (sd_b or 0.0) ** 2
    if b / i < budget:
        return {"draws": max(1, math.ceil(sd_w ** 2 / (i * (budget - b / i)))), "instances_at_10_draws": None}
    return {"draws": None, "instances_at_10_draws": math.ceil((b + sd_w ** 2 / 10) / budget)}


def design_rows(c: dict, contrast: bool) -> list[dict]:
    """Per design: the SE (and, for a mean, the 95% half-width; for a contrast, the MDD), at the point SDs and at the
    pessimistic (80% upper) SDs; for a contrast also the draws (or instances) MDD <= 0.5 SU needs. A contrast whose
    cells are not replicated within any instance has no within SD; it gets a 'no instance term' row instead, with
    the SD of all its cell differences as loop noise (the plan's assumption)."""
    sets = [("point", c.get("sd_between"), c.get("sd_within")),
            ("pessimistic", c.get("sd_between_upper80"), c.get("sd_within_upper80"))]
    if contrast and c.get("sd_within") is None and c.get("sd_total") is not None:
        sets.append(("no instance term", 0.0, c["sd_total"]))
    rows = []
    for label, sb, sw in sets:
        for i, d in DESIGNS:
            s = se(sb, sw, i, d)
            rows.append({"sds": label, "instances": i, "draws": d, "se": s,
                         **({"mdd": mdd(s, i)} if contrast else {"half95": Z_ALPHA * s if s is not None else None})})
        if contrast:
            rows.append({"sds": label, "solve": draws_needed(sb, sw)})
    return rows


def plan_reference() -> dict:
    """PLAN §10's own table, recomputed from its assumed SDs (a check that the formulas match the plan)."""
    return {"se_mean_12x10": se(PLAN_SD_B, PLAN_SD_W, 12, 10),
            "se_paired_12x10": math.sqrt(2 * PLAN_SD_W ** 2 / 120),
            "mdd_paired_12x10": (Z_ALPHA + Z_POWER) * math.sqrt(2 * PLAN_SD_W ** 2 / 120),
            "se_mean_4x3": se(PLAN_SD_B, PLAN_SD_W, 4, 3)}


def upstream_sensitivity(loops: list[dict]) -> list[dict]:
    """The distinct ``sensitivity`` tags of input lines: loops.jsonl files that loop_summary wrote with loops left
    out."""
    return cr.upstream_tags(loops)


def analyse(loops: list[dict], exclude: cr.Exclusion | None = None) -> dict:
    """The power re-estimate; with ``exclude`` (a sensitivity reading) the named loops' lines are dropped first (by
    run and loop id: ``Exclusion.why``)."""
    upstream = upstream_sensitivity(loops)
    left_out = None
    if exclude is not None:
        tagged = [(r, exclude.why(r["run_id"], r["loop_id"])) for r in loops]
        left_out = [{"run_id": r["run_id"], "loop_id": r["loop_id"], "done": bool(r.get("done")), "why": w}
                    for r, w in tagged if w is not None]
        loops = [r for r, w in tagged if w is None]
    rep = _analyse(loops)
    if exclude is not None:
        found = {x["loop_id"] for x in left_out}
        rep["exclusion"] = {**exclude.meta(), "left_out": left_out,
                            "not_found": sorted(lid for lid in exclude.loops if lid not in found)}
    if upstream:
        rep["inputs_sensitivity"] = upstream
    return rep


def _analyse(loops: list[dict]) -> dict:
    by: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    cells: dict[tuple, dict[str, list[tuple[dict, float]]]] = defaultdict(lambda: defaultdict(list))
    for r in loops:
        for k, v in e1_reads(r).items():
            by[(r["proposer_label"], r["proposer_kind"], r["n_val"], k)][r["instance_id"]].append(v)
            cells[(r["cell_id"], k)][r["proposer_label"]].append((r, v))
    arms = []
    for (lab, kind, n, k), groups in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        c = components(groups)
        arms.append({"proposer_label": lab, "proposer_kind": kind, "n_val": n, "K": k,
                     "instances": sorted(groups), **c, "designs": design_rows(c, contrast=False)})
    # paired contrasts: every agent label against every control label on the cells both ran
    pair_groups: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (cid, k), labs in cells.items():
        agents = [(lab, rv) for lab, rv in labs.items() if rv[0][0]["proposer_kind"] in AGENT_KINDS]
        ctrls = [(lab, rv) for lab, rv in labs.items() if rv[0][0]["proposer_kind"] not in AGENT_KINDS]
        for alab, arv in agents:
            for clab, crv in ctrls:
                if len(arv) != 1 or len(crv) != 1:
                    raise SystemExit(f"cell {cid} K={k}: {len(arv)} {alab} and {len(crv)} {clab} loops; "
                                     "a pair needs exactly one of each")
                ar, av = arv[0]
                pair_groups[(alab, clab, ar["n_val"], k)][ar["instance_id"]].append(av - crv[0][1])
    pairs = []
    for (alab, clab, n, k), groups in sorted(pair_groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        c = components(groups)
        diffs = [x for v in groups.values() for x in v]
        c["sd_total"] = statistics.stdev(diffs) if len(diffs) > 1 else None
        pairs.append({"agent": alab, "control": clab, "n_val": n, "K": k, "instances": sorted(groups), **c,
                      "designs": design_rows(c, contrast=True)})
    return {"arms": arms, "pairs": pairs, "plan_reference": plan_reference(),
            "loops": {"read": len(loops), "done": sum(1 for r in loops if r.get("done")),
                      "not_done": sorted(r["loop_id"] for r in loops if not r.get("done"))}}


# output ---------------------------------------------------------------------------------------------------------------
def _f(v, d=2, sign=False) -> str:
    if v is None:
        return "—"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _ci(t) -> str:
    return "—" if not t else f"[{t[0]:.2f}, {t[1]:.2f}]"


def _design_table(rows: list[dict], contrast: bool) -> list[str]:
    if not contrast:
        L = ["| SDs | design (I x D) | SE | 95% half-width |", "|---|---|---:|---:|"]
        return L + [f"| {r['sds']} | {r['instances']} x {r['draws']} | {_f(r['se'])} | {_f(r['half95'])} |"
                    for r in rows]
    L = ["| SDs | design (I x D) | SE | MDD (z) | MDD (t, I - 1 df) |", "|---|---|---:|---:|---:|"]
    for r in rows:
        if "solve" in r:
            s = r["solve"]
            what = (f"D = {s['draws']} draws at I = 12" if s["draws"] is not None else
                    (f"no D at I = 12; I = {s['instances_at_10_draws']} instances at D = 10"
                     if s["instances_at_10_draws"] is not None else "—"))
            L.append(f"| {r['sds']} | MDD <= {MDD_TARGET} SU needs | {what} | | |")
        else:
            L.append(f"| {r['sds']} | {r['instances']} x {r['draws']} | {_f(r['se'])} | {_f(r['mdd']['z'])} | "
                     f"{_f(r['mdd']['t'])} |")
    return L


def sensitivity_lines(rep: dict) -> list[str]:
    """Which loops a sensitivity reading left out and why (this script's exclusion, and any the input loops.jsonl
    files were written with); nothing without either."""
    L = []
    x = rep.get("exclusion")
    if x is not None:
        L += [f"**Sensitivity reading: {len(x['left_out'])} loop(s) left out of every table below** ({cr.DECISION}; "
              "not pre-registered). Their loops.jsonl lines were dropped before anything was computed; a cell whose "
              "agent loop is left out keeps its control loop alone, which forms no pair."]
        L += cr.source_lines(x["sources"])
        L += [f"- Left out: `{y['run_id']}/{y['loop_id']}`" + ("" if y["done"] else " (not done)") + f": {y['why']}."
              for y in x["left_out"]]
        if x["not_found"]:
            L.append("- Named but left out of nothing (not in the input loops.jsonl files, or, for a loop the rule "
                     "names, not in the record's pilot run): " + ", ".join(f"`{lid}`" for lid in x["not_found"]) + ".")
        L.append("")
    for t in rep.get("inputs_sensitivity") or []:
        L += [f"**An input loops.jsonl was written by loop_summary with {len(t['left_out'])} loop(s) left out** "
              f"({t['what']}):"]
        L += [f"- `{y['run_id']}/{y['loop_id']}`: {y['why']}." for y in t["left_out"]] + [""]
    return L


def render(rep: dict, run_id: str, inputs: list[dict]) -> str:
    pr = rep["plan_reference"]
    L = [f"# G1 power re-estimate: {run_id}", "",
         "Generated by `analysis/g1_power.py` from committed loops.jsonl files; do not edit by hand. E1 is optimism "
         "in SU at the read K. SD between = instances, SD within = loops (draws) in an instance; one-way ANOVA "
         "(`loop_summary.variance_components`). MDD = minimum detectable difference at two-sided 5% and 80% power. "
         "Numbers only; no design is proposed here.", "",
         f"PLAN §10's table, recomputed from its assumed SDs ({PLAN_SD_B} between, {PLAN_SD_W} within): SE of mean "
         f"optimism at 12 x 10 = {pr['se_mean_12x10']:.3f}, SE of a paired contrast = {pr['se_paired_12x10']:.3f}, "
         f"MDD = {pr['mdd_paired_12x10']:.3f}; the card's 4 x 3: SE {pr['se_mean_4x3']:.3f} (the plan: 0.22, 0.13, "
         "0.36, 0.45).", "",
         f"Loops read: {rep['loops']['read']}, done: {rep['loops']['done']}; not done (reads not used): "
         f"{len(rep['loops']['not_done'])}.", ""] + sensitivity_lines(rep) + [
         "## Inputs", "", "| file | SHA256 (12) | loops |", "|---|---|---:|"]
    L += [f"| `{x['path']}` | {x['sha256'][:12]} | {x['loops']} |" for x in inputs]
    L += ["", "## Variance components of E1 (SU), per proposer, n and K", "",
          "| proposer | n | K | instances | loops | mean | SD between | SD between, 80% upper | SD within [95% CI] | "
          "SD within, 80% upper |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for a in rep["arms"]:
        L.append(f"| {a['proposer_label']} | {a['n_val']} | {a['K']} | {a['n_groups']} | {a['n_loops']} | "
                 f"{_f(a['mean'], 2, True)} | {_f(a['sd_between'])} | {_f(a['sd_between_upper80'])} | "
                 f"{_f(a['sd_within'])} {_ci(a['sd_within_ci95'])} | {_f(a['sd_within_upper80'])} |")
    L += ["", "## Precision of a mean (per proposer and n, at K = 100)", ""]
    for a in (a for a in rep["arms"] if a["K"] == 100):
        L += [f"### {a['proposer_label']}, n = {a['n_val']} ({a['n_groups']} instances, {a['n_loops']} loops)", ""]
        L += _design_table(a["designs"], contrast=False) + [""]
    L += ["## Paired contrasts (agent minus control on the same cells, K = 100)", "",
          "Per-cell differences of E1 (SU). The plan's 0.13 is the 12 x 10 SE with no instance term and SD within "
          "sqrt(2) x 1.0. 'No instance term' rows (only where no instance has two cells) treat the SD of all cell "
          "differences as loop noise.", ""]
    if not any(p["K"] == 100 for p in rep["pairs"]):
        L += ["No cell has both an agent loop and a control loop with a K = 100 read yet.", ""]
    for p in (p for p in rep["pairs"] if p["K"] == 100):
        L += [f"### {p['agent']} minus {p['control']}, n = {p['n_val']} ({p['n_groups']} instances, "
              f"{p['n_loops']} cells): mean {_f(p['mean'], 2, True)}, SD between {_f(p['sd_between'])} "
              f"(80% upper {_f(p['sd_between_upper80'])}), SD within {_f(p['sd_within'])} "
              f"{_ci(p['sd_within_ci95'])}; SD of all cell differences {_f(p['sd_total'])}", ""]
        L += _design_table(p["designs"], contrast=True) + [""]
    L += ["## What this does not show", "",
          "- The pilot has 4 instances with 2 draws per n (plus single-loop criterion-3 probes at n = 2,000), so the "
          "between-instance SD is barely estimated; its upper bound ignores the within mean square and is "
          "conservative.",
          "- The reads K = 10, 30 and 100 of one loop are nested, not independent (PLAN §10).",
          "- K = 300, F0, F3, D2 and C2 have no pilot loops; their power is not re-estimated here. Nor are the H1 "
          "slope and the gate AUCs.",
          "- The SE formulas assume a balanced design and normal errors; they are planning arithmetic, not the "
          "pre-registered analysis (cluster bootstrap and mixed model, PLAN §10).", ""]
    return LF.join(L)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_sensitivity_out(out: Path) -> None:
    """A run with loops left out never overwrites a power summary written without them."""
    mp = out / "meta.json"
    if mp.is_file() and "exclusion" not in json.loads(mp.read_text(encoding="utf-8")):
        raise SystemExit(f"refused: {out} holds a power summary without loops left out; a sensitivity reading "
                         "(--exclude-loops, --exclude-affected) needs a run id (or --out) of its own")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", action="append", required=True, type=Path, help="a loops.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, default=None)
    cr.add_args(ap)
    a = ap.parse_args(argv)
    try:
        exclude = cr.exclusion_from(a.exclude_loops, a.exclude_affected)
    except (cr.SelectionError, OSError) as e:
        raise SystemExit(f"refused: {e}") from None
    paths = [p if p.is_absolute() else REPO_ROOT / p for p in a.loops]
    loops = read_loops(paths)
    rep = analyse(loops, exclude)
    inputs = [{"path": p.relative_to(REPO_ROOT).as_posix(), "sha256": sha256(p),
               "loops": sum(1 for x in p.read_text(encoding="utf-8").splitlines() if x.strip())} for p in paths]
    out = a.out or OUT_ROOT / a.run_id
    if exclude is not None:
        check_sensitivity_out(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(render(rep, a.run_id, inputs), encoding="utf-8", newline=LF)
    (out / "summary.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    meta = {"experiment": "power", "run_id": a.run_id, "generated_by": "analysis/g1_power.py",
            "generated_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(), "inputs": inputs,
            "command": "uv run python analysis/g1_power.py --run-id " + a.run_id + "".join(
                f" --loops {x['path']}" for x in inputs) + cr.command_args(a)}
    if exclude is not None:
        meta["exclusion"] = rep["exclusion"]
    if rep.get("inputs_sensitivity"):
        meta["inputs_sensitivity"] = rep["inputs_sensitivity"]
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")


if __name__ == "__main__":
    main()
