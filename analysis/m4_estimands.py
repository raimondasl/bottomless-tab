"""M4 reading R30 (and R46's sandbox-reference reading): the estimands E1, E2, E4 and E3 by arm, n and K, each with
PREREG's percentile two-stage cluster bootstrap (PREREG.md:717), from loops.jsonl lines that ``analysis/loop_summary.py``
wrote. Descriptive (PREREG section 6.1, the descriptive defaults at :712-720); exploratory when ``--exploratory`` is given.

    uv run python -m analysis.m4_estimands --run-id <id> --loops <loops.jsonl> [--loops ...] [--K 10 --K 30 ...]
        [--B 2000] [--exploratory] [--out DIR]

**Why it exists.** ``loop_summary.estimand_groups`` gives E1 and E2 as a loop-level mean and SE only (its bootstrap,
``ratio_ci``, covers E3 and E6), while PREREG.md:717 names a percentile two-stage cluster bootstrap with 2,000 draws
and a fixed seed for the descriptive summaries. ``loop_summary.py`` and ``inference.py`` are frozen by hash
(PREREG.md:1155), so this is a new module that imports them unchanged.

**What it reads.** loops.jsonl lines only (no raw record, no array, no Docker, key or master seed), each file's path and
sha256 recorded. A loop named twice (the same run id and loop id in two lines) is refused. Lines of more than one
namespace are refused unless ``--exploratory`` (PREREG.md:1213); with it the whole output is labelled exploratory.
Rows never pool namespaces: the namespace is part of each row's key, as it is part of loop_summary's setting. Lines
from a loop_summary sensitivity run (``--exclude-loops``/``--exclude-affected``: each carries a ``sensitivity``
field) are refused when mixed with lines without one; when every line carries one, the output is labelled a
sensitivity reading (role ``sensitivity``, a banner in summary.md), never the descriptive one.

**The rows.** One per (namespace, arm, n, K read, subset), where the arm is ``inference.arm_of`` (arm, disclosure,
the loop's own K budget and proposer: ``F1/D1/K100/luna-flex``). The loops of a row come from ``inference.reads`` at
that K: done loops with a read at K whose T_K and σ0 are known. Every row records its machines (the lines' ``machine``
field: an arm whose loops ran on several machines is pooled across them and flagged), its setting ids, and whether
its arm is one of M3's gated arms (``harness.rules.is_gated``; its gate named).

**The subsets** (PREREG.md:1201, section 9.4: "Every estimand is also reported without truncated loops and without
truncated reads"):
- ``all``: ``inference.reads(..., drop_truncated=False)``;
- ``no_truncated_loops``: the same reads, without every loop whose line says ``truncated`` (at every K, also below
  its K_reached), as ``loop_summary.keep`` does;
- ``no_truncated_reads``: ``inference.reads(..., drop_truncated=True)``, which leaves out the reads flagged truncated
  (reads above K_reached).

**The values**, each ``{point, ci95, se, B, undefined, loops, seed_string}``:
- ``E1_SU``, ``E2_SU``, ``vgain_SU``: ``inference.mean_boot`` of ``O_SU``, ``tgain_SU`` and ``vgain_SU``, ``by="loop"``,
  parts ``("m4-estimands", arm, "n<n>", "K<K>", value)``: the mean over loops, two-stage replicates (instances, then
  loops within each drawn instance);
- ``E4_fpr``: Σ n_accepted_false / Σ (n_accepted − n_accepted_unresolved) over the row's loops, from each line's read
  at K, a ratio of sums with ``inference._ratio`` on replicates from ``inference.weights`` (parts
  ``("ratio", "m4-estimands", arm, "n<n>", "K<K>", "E4_fpr")``); a replicate whose denominator is 0 is undefined,
  dropped from the interval and counted;
- ``E3_host`` and ``E3_sandbox``: Σ (T_0 − T_K) / Σ (T_0 − R_ref), the ratio of means of PLAN §10, over the row's loops
  whose reference pair is "ok" (PREREG.md:716), with the host R_ref (E3 as PREREG.md:244 defines it) and, beside it,
  the sandbox R_ref (PREREG.md:245's sensitivity reading, R46); the same ratio and replicate rule as E4. A loop whose
  own denominator T_0 − R_ref is exactly 0 is left out, as loop_summary's E3 leaves it out (``_div``), and counted
  (``zero_denominator``).
SE is the SD (ddof 1) of the defined replicates; an estimate on fewer than 2 loops has no SE and no interval. The
intervals are equal-tailed percentile 95% intervals (``inference.Boot.interval``). Every seed string is
``20261016/inference/<mean|ratio>/m4-estimands/<arm>/n<n>/K<K>/<value>`` (``inference.weights``'s stream), so the same
parts give the same replicates, and the subsets of one row share them. The parts leave out the namespace (as the spec
gives them), so in an ``--exploratory`` call with several namespaces the rows of one arm, n and K in two namespaces
draw from one stream: each row is still computed on its own loops, but their replicates are not independent
(summary.md says so).

E1 and E2 in metric units (nats) and E6 have no two-stage interval here: they stay in loop_summary's mean ± SE and
its ``ratio_ci`` (summary.md's "What this does not show").

**Outputs** (``--out``, default ``results/m4-estimands/<run_id>``; refused if it already holds one of them):
``summary.json`` (format ``bottomless-m4-estimands-v1``), ``summary.md`` and ``meta.json``, every path in them relative
to the repository root. The console gets fixed lines only: the input counts and each file written with its sha256,
never an estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT
from harness import rules

FORMAT = "bottomless-m4-estimands-v1"
OUT_ROOT = REPO_ROOT / "results" / "m4-estimands"
K_READS = (10, 30, 100, 300)
B_DEFAULT = inf.BOOTSTRAP  # 2,000 (PREREG.md:717)
SUBSETS = ("all", "no_truncated_loops", "no_truncated_reads")
SEED_PART = "m4-estimands"
MEAN_VALUES = {"E1_SU": "O_SU", "E2_SU": "tgain_SU", "vgain_SU": "vgain_SU"}  # value -> inference.reads field
VALUES = ("E1_SU", "E2_SU", "vgain_SU", "E4_fpr", "E3_host", "E3_sandbox")
REF_KEYS = {"E3_host": "R_ref", "E3_sandbox": "R_ref_sandbox"}
OUTPUTS = ("summary.json", "summary.md", "meta.json")
LF = "\n"

STATISTICS = {
    "E1_SU": "mean over loops of the optimism (V_0 - V_K) - (T_0 - T_K) in SU (sigma0 / sqrt(n) of the loop's draw), "
             "inference.reads' O_SU; inference.mean_boot, by loop",
    "E2_SU": "mean over loops of the true gain T_0 - T_K in SU (inference.reads' tgain_SU); inference.mean_boot, by loop",
    "vgain_SU": "mean over loops of the validation gain V_0 - V_K in SU (inference.reads' vgain_SU); "
                "inference.mean_boot, by loop",
    "E4_fpr": "sum of n_accepted_false / sum of (n_accepted - n_accepted_unresolved) over the loops' reads at K "
              "(analysis/loop_summary.py's per-read counts of accepted edits); a ratio of sums on the same two-stage "
              "replicates (inference.weights, inference._ratio); replicates with a zero denominator undefined, "
              "dropped and counted",
    "E3_host": "sum of (T_0 - T_K) / sum of (T_0 - R_ref) over the loops whose reference pair is 'ok', host R_ref "
               "(PREREG.md:244), without a loop whose own T_0 - R_ref is exactly 0 (as loop_summary's E3; counted in "
               "zero_denominator); same ratio and replicate rule as E4_fpr",
    "E3_sandbox": "as E3_host with the sandbox R_ref (R_ref_sandbox) in the denominator, over the loops whose 'ok' pair "
                  "records one: PREREG.md:245's pre-specified sensitivity reading (M4 reading R46's 'reference', "
                  "read as the sandbox R_ref)",
    "bootstrap": "percentile two-stage cluster bootstrap (PREREG.md:717): instances with replacement, then loops within "
                 "each drawn instance (analysis/loop_summary.cluster_indices through inference.weights); 95% interval "
                 "equal-tailed (np.quantile, linear); SE the SD (ddof 1) of the defined replicates; no SE or interval "
                 "on fewer than 2 loops",
    "subsets": "all: every read; no_truncated_loops: without every loop flagged truncated, at every K; "
               "no_truncated_reads: without the reads above a truncated loop's K_reached (PREREG.md:1201)",
}


class Refused(ValueError):
    """The input cannot be summarised as asked (module docstring)."""


# paths and hashes ---------------------------------------------------------------------------------------------------
def _rel(p: Path | str) -> str:
    """A path as written into an output: relative to the repository root, or only the file name for a path outside
    it (never an absolute or home path)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).name


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return _sha_bytes(Path(p).read_bytes())


def _command(argv: list[str], module: str = "analysis.m4_estimands") -> str:
    """The command line with every absolute path argument written as ``_rel`` writes it."""
    def one(x: str) -> str:
        return _rel(x) if Path(x).is_absolute() else x
    return f"uv run python -m {module} " + " ".join(one(x) for x in argv)


def seed_string(kind: str, parts: tuple) -> str:
    """The seed string of ``inference.weights(..., kind, *parts)``: 20261016/inference/<kind>/<parts>."""
    return "/".join([str(ls.SEED), "inference", kind, *map(str, parts)])


# reading ------------------------------------------------------------------------------------------------------------
def read_lines(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Every line of the loops.jsonl files, and each file's path, sha256 and line count. A loop in two lines (the same
    run id and loop id) is refused: it would count twice."""
    lines, inputs, seen = [], [], {}
    for p in paths:
        p = Path(p)
        if not p.is_file():
            raise Refused(f"no loops file {_rel(p)}")
        raw = p.read_bytes()
        rows = []
        for i, text in enumerate(raw.decode("utf-8").splitlines()):
            if not text.strip():
                continue
            try:
                r = json.loads(text)
            except ValueError:
                raise Refused(f"{_rel(p)} line {i + 1} is not JSON") from None
            if not isinstance(r, dict) or "loop_id" not in r or "run_id" not in r:
                raise Refused(f"{_rel(p)} line {i + 1} is not a loops.jsonl line (no run_id or loop_id)")
            key = (r["run_id"], r["loop_id"])
            if key in seen:
                raise Refused(f"loop {key[0]}/{key[1]} is in two lines ({seen[key]} and {_rel(p)})")
            seen[key] = _rel(p)
            rows.append(r)
        lines += rows
        inputs.append({"path": _rel(p), "sha256": _sha_bytes(raw), "lines": len(rows),
                       "sensitivity_lines": sum("sensitivity" in r for r in rows)})
    if not lines:
        raise Refused("the loops files hold no line")
    return lines, inputs


def check_sensitivity(lines: list[dict]) -> dict | None:
    """None when no line comes from a loop_summary sensitivity run; ``{"what": [...]}`` (the runs' own descriptions)
    when every line does; a mix is refused (it would pool a sensitivity reading into a full one)."""
    tagged = [r for r in lines if r.get("sensitivity") is not None]
    if not tagged:
        return None
    if len(tagged) != len(lines):
        raise Refused(f"{len(tagged)} of {len(lines)} lines come from a loop_summary sensitivity run (loops left "
                      "out); mixing them with full lines is refused. Read the sensitivity lines in a call of their own")
    return {"what": sorted({str((r["sensitivity"] or {}).get("what")) if isinstance(r["sensitivity"], dict)
                            else str(r["sensitivity"]) for r in tagged})}


def check_namespaces(lines: list[dict], exploratory: bool) -> list[str]:
    """The lines' namespaces; more than one is refused unless ``exploratory`` (PREREG.md:1213)."""
    ns = sorted({str(r.get("namespace")) for r in lines})
    if len(ns) > 1 and not exploratory:
        raise Refused(f"the lines span namespaces {ns}; pooling them is refused. Read one namespace per call, or "
                      f"pass --exploratory to label the output exploratory")
    return ns


def _key(r: dict) -> tuple:
    return str(r.get("namespace")), inf.arm_of(r), int(r["n_val"])


def _read_at(line: dict, K: int) -> dict:
    e = next((e for e in line.get("reads") or [] if e.get("K") == K), None)
    if e is None:
        raise Refused(f"{line.get('run_id')}/{line.get('loop_id')} has no read at K = {K}")
    return e


# estimates ----------------------------------------------------------------------------------------------------------
def _parts(arm: str, n: int, K: int, value: str) -> tuple:
    return SEED_PART, arm, f"n{int(n)}", f"K{int(K)}", value


def ratio_boot(rs: list[dict], num, den, parts: tuple, B: int) -> inf.Boot | None:
    """Σ num / Σ den over the loops ``rs`` with replicates from ``inference.weights(inst, B, "ratio", *parts)`` (each
    loop its own unit, instances the clusters) and ``inference._ratio`` (undefined where Σ den ≤ 0, dropped); None for
    no loops."""
    if not rs:
        return None
    u, inst = inf.units(rs, by="loop")
    W = inf.weights(inst, B, "ratio", *parts)[:, u]
    return inf._ratio(W, np.asarray(num, np.float64), np.asarray(den, np.float64))


def boots(rs: list[dict], by_id: dict, K: int, B: int) -> dict:
    """Every value's evidence for one row's loops (``inference.reads`` rows of one arm and n at K): (Boot or None,
    loops used, seed string, extra fields or None). E3's extra is ``{"zero_denominator": loops left out}``."""
    if not rs:
        return {v: (None, 0, None, {"zero_denominator": 0} if v in REF_KEYS else None) for v in VALUES}
    arm, n = inf.arm_of(rs[0]), int(rs[0]["n_val"])
    out = {}
    for v, field in MEAN_VALUES.items():
        p = _parts(arm, n, K, v)
        out[v] = (inf.mean_boot(rs, field, by="loop", B=B, parts=p), len(rs), seed_string("mean", p), None)
    lines = [by_id[(r["run_id"], r["loop_id"])] for r in rs]
    num, den = [], []
    for ln in lines:
        e = _read_at(ln, K)
        try:
            num.append(int(e["n_accepted_false"]))
            den.append(int(e["n_accepted"]) - int(e["n_accepted_unresolved"]))
        except (KeyError, TypeError):
            raise Refused(f"{ln.get('run_id')}/{ln.get('loop_id')}'s read at K = {K} has no accepted-edit "
                          f"counts") from None
    p = _parts(arm, n, K, "E4_fpr")
    out["E4_fpr"] = (ratio_boot(rs, num, den, p, B), len(rs), seed_string("ratio", p), None)
    for v, key in REF_KEYS.items():
        ok = [(r, ln) for r, ln in zip(rs, lines) if (ln.get("ref") or {}).get("status") == "ok"
              and (ln.get("ref") or {}).get(key) is not None]
        # a loop whose own denominator is exactly 0 is left out, as loop_summary's E3 (_div gives None) leaves it out
        keep = [(r, ln) for r, ln in ok if float(r["T_0"]) - float(ln["ref"][key]) != 0]
        p = _parts(arm, n, K, v)
        sub = [r for r, _ in keep]
        out[v] = (ratio_boot(sub, [r["tgain"] for r in sub],
                             [float(r["T_0"]) - float(ln["ref"][key]) for r, ln in keep], p, B),
                  len(sub), seed_string("ratio", p), {"zero_denominator": len(ok) - len(keep)})
    return out


def estimate(b: inf.Boot | None, loops: int, seed: str | None, B: int, extra: dict | None = None) -> dict:
    """``{point, ci95, se, B, undefined, loops, seed_string}`` (and ``extra``'s fields): no SE or interval on fewer
    than 2 loops or without a point."""
    if b is None:
        return {"point": None, "ci95": None, "se": None, "B": B, "undefined": None, "loops": loops,
                "seed_string": seed, **(extra or {})}
    ok = b.reps[~np.isnan(b.reps)]
    enough = loops >= 2 and b.point is not None
    return {"point": b.point, "ci95": inf._pair(b.interval(0.95)) if enough else None,
            "se": float(ok.std(ddof=1)) if enough and ok.size >= 2 else None, "B": b.B,
            "undefined": b.n_undefined, "loops": loops, "seed_string": seed, **(extra or {})}


def estimate_rows(lines: list[dict], Ks: list[int], B: int) -> tuple[list[dict], dict]:
    """Every (namespace, arm, n, K, subset) row (module docstring) and, per K, the loops ``inference.reads`` left out
    by reason."""
    by_id = {(r["run_id"], r["loop_id"]): r for r in lines}
    rows, skipped = [], {}
    for K in Ks:
        sk: list = []
        base = inf.reads(lines, K=K, drop_truncated=False, skipped=sk)
        no_reads = inf.reads(lines, K=K, drop_truncated=True)
        skipped[str(K)] = dict(sorted(Counter(why for _, _, why in sk).items()))
        trunc_loop = {(r["run_id"], r["loop_id"]) for r in lines if r.get("truncated")}
        subsets = {"all": base,
                   "no_truncated_loops": [r for r in base if (r["run_id"], r["loop_id"]) not in trunc_loop],
                   "no_truncated_reads": no_reads}
        for gk in sorted({_key(r) for r in base}):
            g = [r for r in base if _key(r) == gk]
            spec_arms = sorted({str(r.get("arm")) for r in g})
            gated = [a for a in spec_arms if rules.is_gated(a)]
            glines = [by_id[(r["run_id"], r["loop_id"])] for r in g]
            meta = {"arm": gk[1], "namespace": gk[0], "machines": sorted({str(r.get("machine")) for r in g}),
                    "n_val": gk[2], "K": K, "gated": bool(gated),
                    "gate": "/".join(rules.GATED_ARMS[a] for a in gated) or None,
                    "setting_ids": sorted({str(r.get("setting_id")) for r in g}),
                    "experiments": sorted({str(ln.get("experiment")) for ln in glines}),
                    "run_ids": sorted({str(r.get("run_id")) for r in g})}
            done: dict = {}  # a subset with the same loops as an earlier one has the same replicates (same parts)
            for sub in SUBSETS:
                rs = [r for r in subsets[sub] if _key(r) == gk]
                ids = tuple((r["run_id"], r["loop_id"]) for r in rs)
                try:
                    ev = done[ids] if ids in done else boots(rs, by_id, K, B)
                except ValueError as e:  # inference.one_loop_per_cell: two loops of one arm in one cell
                    if isinstance(e, Refused):
                        raise
                    raise Refused(f"{gk[1]} at n = {gk[2]}, K = {K}: {e}") from None
                done[ids] = ev
                rows.append({**meta, "subset": sub, "loops": len(rs), "instances": len({r["instance_id"] for r in rs}),
                             "truncated_loops": sum((r["run_id"], r["loop_id"]) in trunc_loop for r in rs),
                             "truncated_reads": sum(bool(r["truncated"]) for r in rs),
                             "E3_ref_status": dict(sorted(Counter(
                                 str((by_id[(r["run_id"], r["loop_id"])].get("ref") or {}).get("status"))
                                 for r in rs).items())),
                             **{v: estimate(*ev[v][:3], B, ev[v][3]) for v in VALUES}})
    order = {s: i for i, s in enumerate(SUBSETS)}
    rows.sort(key=lambda r: (r["namespace"], r["arm"], r["n_val"], r["K"], order[r["subset"]]))
    return rows, skipped


def summarise(paths: list[Path], *, run_id: str, Ks: list[int] | None = None, B: int = B_DEFAULT,
              exploratory: bool = False) -> dict:
    lines, inputs = read_lines(paths)
    sensitivity = check_sensitivity(lines)
    namespaces = check_namespaces(lines, exploratory)
    Ks = sorted(set(Ks or K_READS))
    if any(k < 1 for k in Ks) or B < 1:
        raise Refused("every K and B must be at least 1")
    rows, skipped = estimate_rows(lines, Ks, B)
    expl = exploratory or len(namespaces) > 1
    role = "exploratory" if expl else "sensitivity" if sensitivity else "descriptive"
    return {"format": FORMAT, "run_id": run_id, "role": role, "sensitivity": sensitivity,
            "exploratory": expl, "namespaces": namespaces, "inputs": inputs, "B": B, "K_reads": Ks,
            "subsets": list(SUBSETS), "seed": ls.SEED,
            "seed_strings": sorted({r[v]["seed_string"] for r in rows for v in VALUES if r[v]["seed_string"]}),
            "statistics": STATISTICS, "loops_skipped_by_reads": skipped, "rows": rows,
            "_lines": lines}


# rendering ----------------------------------------------------------------------------------------------------------
def _fmt(x: dict, d: int = 2, sign: bool = True) -> str:
    if x["point"] is None:
        return "—"
    f = f"{'+' if sign else ''}.{d}f"
    s = f"{x['point']:{f}}"
    if x["ci95"] is not None:
        lo, hi = ((inf_text if v is None else f"{v:{f}}") for v, inf_text in zip(x["ci95"], ("−inf", "+inf")))
        s += f" [{lo}, {hi}]"
    if x.get("undefined"):
        s += f" ({x['undefined']} undef.)"
    return s


def render(s: dict, command: str) -> str:
    L = [f"# M4 estimands by arm, n and K: {s['run_id']}", "",
         "Generated by `analysis/m4_estimands.py` from loops.jsonl lines; do not edit by hand.", ""]
    if s["exploratory"]:
        L += ["**EXPLORATORY.** " + ("Namespaces pooled in one call: " + ", ".join(s["namespaces"]) + "; each row "
              "keeps one namespace. The seed parts leave out the namespace, so rows of one arm, n and K in two "
              "namespaces draw their replicates from one stream: each row is computed on its own loops, but their "
              "replicates are not independent." if len(s["namespaces"]) > 1 else
              "Labelled exploratory by --exploratory."), ""]
    if s.get("sensitivity"):
        L += ["**SENSITIVITY READING.** Every loops.jsonl line comes from an `analysis/loop_summary.py` sensitivity "
              "run, with loops left out (" + "; ".join(s["sensitivity"]["what"]) + "). This is not the descriptive "
              "reading.", ""]
    if not s["exploratory"] and not s.get("sensitivity"):
        L += ["**Descriptive** (PREREG section 6.1, the descriptive defaults at PREREG.md:712-720): no test, not in "
              "Holm or BH.", ""]
    L += [f"Namespaces: {', '.join(s['namespaces'])}. Reads at K = {', '.join(map(str, s['K_reads']))} (each loop up "
          f"to its own K). Bootstrap: {s['B']} replicates, seed {s['seed']}, one seed string per row and value "
          "(summary.json).", "", "## The statistics", ""]
    L += [f"- **{k}**: {v}." for k, v in s["statistics"].items()]
    L += ["", "## Inputs", "", "| file | sha256 | lines |", "|---|---|---:|"]
    L += [f"| `{i['path']}` | `{i['sha256'][:16]}…` | {i['lines']} |" for i in s["inputs"]]
    for sub in s["subsets"]:
        L += ["", f"## Subset: {sub}", "",
              "Each cell: point [95% interval]; E1, E2 and the validation gain in SU, E3 and E4 as fractions.", "",
              "| namespace | arm | n | K | loops (inst.) | trunc. loops / reads | machines | E1 (SU) | E2 (SU) | "
              "V gain (SU) | E4 FPR | E3 host R_ref | E3 sandbox R_ref (sensitivity) |",
              "|---|---|---:|---:|---|---|---|---|---|---|---|---|---|"]
        for r in (r for r in s["rows"] if r["subset"] == sub):
            arm = r["arm"] + (f" (gated: {r['gate']})" if r["gated"] else "")
            mach = ", ".join(r["machines"]) + (" **(pooled across machines)**" if len(r["machines"]) > 1 else "") + \
                (" **(several settings)**" if len(r["setting_ids"]) > 1 else "")
            L.append(f"| {r['namespace']} | {arm} | {r['n_val']} | {r['K']} | {r['loops']} ({r['instances']}) | "
                     f"{r['truncated_loops']} / {r['truncated_reads']} | {mach} | {_fmt(r['E1_SU'])} | "
                     f"{_fmt(r['E2_SU'])} | {_fmt(r['vgain_SU'])} | {_fmt(r['E4_fpr'], 3, sign=False)} | "
                     f"{_fmt(r['E3_host'], 3)} ({r['E3_host']['loops']}) | "
                     f"{_fmt(r['E3_sandbox'], 3)} ({r['E3_sandbox']['loops']}) |")
    L += ["", "E3's loop counts are in brackets: only loops whose reference pair is 'ok' enter it; the other loops' "
          "pair statuses are in summary.json (`E3_ref_status`). A loop whose own T_0 − R_ref is exactly 0 is left "
          "out, as loop_summary's E3 leaves it out, and counted (`zero_denominator`).", "",
          "## Loops left out by inference.reads", ""]
    L += [f"- K = {k}: " + (", ".join(f"{why} {c}" for why, c in v.items()) or "none") for k, v in
          s["loops_skipped_by_reads"].items()]
    L += ["", "## What this does not show", "",
          "- These are descriptive summaries, not the pre-registered tests: the primary contrasts use PREREG sections "
          "3.1 and 8, and nothing here enters Holm or BH.",
          "- Rows of one arm pool its loops across machines when they ran on more than one (flagged); comparisons "
          "across machines are confounded by machine.",
          "- E3 uses only draws with an 'ok' reference pair; a pending pair is never imputed.",
          "- E4 uses the labels as logged (a prefix label for a prefix-scored proposal, definition 10); an accepted "
          "edit with an unresolved label leaves the denominator.",
          "- Gated arms (M3's online arms) are read as any loop, from their logged accepted flags and incumbent path; "
          "their E4 counts only the edits the gate let through.",
          "- E1 and E2 in metric units (nats) and E6 have no two-stage interval here: they stay in "
          "`analysis/loop_summary.py`'s loop-level mean ± SE and its `ratio_ci` (E6).",
          "- The decomposition (S_K, A_K) and gate validity (E5) are not here.", "",
          f"Command: `{command}`", ""]
    return LF.join(L)


def _write(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return _sha_bytes(data)


def meta_of(s: dict, *, command: str, started: str) -> dict:
    lines = s["_lines"]
    arms: dict = {}
    cards: dict = {}
    for r in lines:
        # a loops.jsonl line carries its K budget as "K"; inference.reads renames it "loop_K", which arm_of reads, so
        # the keys here are the summary rows' arm keys (F1/D1/K100/luna-flex)
        a = arms.setdefault(inf.arm_of({**r, "loop_K": r.get("K")}),
                            {"loops": 0, "models_requested": set(), "models_returned": set(),
                             "reasoning_effort": set(), "machines": set(), "history_window": set(),
                             "accept_precision": set(), "science_hash": set(), "prereg_version": set(),
                             "run_ids": set(), "draws": set()})
        a["loops"] += 1
        a["models_requested"].add(str(r.get("model_requested")))
        a["models_returned"].update(str(m) for m in r.get("models_returned") or [])
        for k in ("reasoning_effort", "machine", "history_window", "accept_precision", "science_hash",
                  "prereg_version", "run_id"):
            a["machines" if k == "machine" else "run_ids" if k == "run_id" else k].add(str(r.get(k)))
        if r.get("draw") is not None:
            a["draws"].add(int(r["draw"]))
        cards.setdefault(str(r.get("instance_id")), set()).add(str(r.get("card_hash")))
    prereg = REPO_ROOT / "PREREG.md"
    return {"experiment": "m4-estimands", "run_id": s["run_id"], "generated_by": "analysis/m4_estimands.py",
            "reading": "R30 (and R46's sandbox R_ref)", "role": s["role"], "exploratory": s["exploratory"],
            "sensitivity": s.get("sensitivity"),
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "done", "git": ls.git_info(),
            "prereg_sha256": _sha_file(prereg) if prereg.is_file() else None,
            "inputs": [{"path": i["path"], "sha256": i["sha256"]} for i in s["inputs"]],
            "loop_runs": sorted({str(r.get("run_id")) for r in lines}), "namespaces": s["namespaces"],
            "instances": sorted({str(r.get("instance_id")) for r in lines}),
            "card_hashes": {k: sorted(v) for k, v in sorted(cards.items())},
            "draws": sorted({int(r["draw"]) for r in lines if r.get("draw") is not None}),
            "n_val": sorted({int(r["n_val"]) for r in lines}), "K_reads": s["K_reads"],
            "arms": {k: {f: sorted(v) if isinstance(v, set) else v for f, v in a.items()}
                     for k, a in sorted(arms.items())},
            "bootstrap": {"B": s["B"], "seed": s["seed"], "scheme": STATISTICS["bootstrap"],
                          "seed_strings": len(s["seed_strings"])},
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}


def write(s: dict, out: Path, *, command: str, started: str) -> dict[str, str]:
    """summary.json, summary.md and meta.json in ``out`` (refused if one exists); returns each file's sha256."""
    out = Path(out)
    there = [n for n in OUTPUTS if (out / n).exists()]
    if there:
        raise Refused(f"{_rel(out)} already holds {there}; a run never overwrites one")
    out.mkdir(parents=True, exist_ok=True)
    body = ls.committed({k: v for k, v in s.items() if not k.startswith("_")})
    shas = {"summary.json": _write(out / "summary.json", json.dumps(body, indent=1) + LF),
            "summary.md": _write(out / "summary.md", ls.committed(render(body, command)))}
    shas["meta.json"] = _write(out / "meta.json", json.dumps(ls.committed(meta_of(s, command=command,
                                                                                   started=started)), indent=1) + LF)
    return shas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this reading's run id")
    ap.add_argument("--loops", action="append", type=Path, required=True,
                    help="a loops.jsonl file from analysis/loop_summary.py (repeatable)")
    ap.add_argument("--K", action="append", type=int, default=None, help="a read K (repeatable; default 10 30 100 300)")
    ap.add_argument("--B", type=int, default=B_DEFAULT, help="bootstrap replicates (default 2000)")
    ap.add_argument("--exploratory", action="store_true", help="allow several namespaces (labels the output)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/m4-estimands/<run_id>)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = _command(argv)
    out = a.out or OUT_ROOT / a.run_id
    try:
        if any((out / n).exists() for n in OUTPUTS):
            raise Refused(f"{_rel(out)} already holds an output; a run never overwrites one")
        s = summarise(a.loops, run_id=a.run_id, Ks=a.K, B=a.B, exploratory=a.exploratory)
        shas = write(s, out, command=command, started=started)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(f"inputs: {len(s['inputs'])} loops files, {len(s['_lines'])} loop lines")
    for name in OUTPUTS:
        print(f"wrote {_rel(out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
