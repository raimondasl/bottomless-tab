"""C5's one retune before PREREG: its perturbation scale, judged on design §6.3's pre-stated calibration targets and
nothing else (decisions.md 2026-10-15 (later), item 7; docs/prereg-freeze-list.md, item 7 and row 32).

In plain words: at n = 200 the draft C5's edits move the validation loss about 40 times as much as luna's (median
sd_dV / σ0 0.391 against 0.0096) and keep less of the parent's per-row loss (median corr_v_parent 0.935 against
1.000), so A_K(LLM) − A_K(C5) would compare unlike edits. This module runs C5 with narrower perturbations
(``controls.c5``'s ``scale``) on the same 8 pilot cells and picks the scale whose edits look most like luna's, by the
rule below, written before any run. It never computes how well a scaled C5 does: no E1, A_K, S_K, O_K, gain,
optimism or adaptivity of a candidate is computed, written or printed.

**Pre-stated before any run** (this file as committed before the first session; meta.json records its sha256):
- the grid ``GRID``: the perturbation scales 0.3, 0.1, 0.03, 0.01 and 0.003, each with the draft mix "default"
  (0.6/0.3/0.1); the draft itself is scale 1.0;
- the cells: the 8 pilot cells at n = 200 (pool-000, pool-003, pool-007 and pool-029 x pilot draws 0-1), K = 100,
  F1's greedy rule, every other setting harness/configs/m1-controls.json's (``CONFIG``, 40 loops; ``check_config``
  compares each loop with m1-controls.json's C5 loop of its cell before every run and refuses any other difference
  than the experiment, the label and the scale);
- the targets (§6.3), pooled over the valid edits of a scale's 8 loops exactly as the pilot's calibration tables pool
  them (``analysis/loop_summary.py``; a test checks the two agree): (1) the acceptance rate; (2) the distribution of
  corr_v_parent and of sd_dV / σ0; (3) the distribution of dT per edit on the m_n rows; each over all valid edits and
  without null edits;
- the reference ``LUNA``: luna's targets on the same 8 cells (pilot-luna-20261010), with the draft's (``DRAFT``,
  pilot-controls-20261010) beside them for comparison only; both are read from their run's committed summary.json,
  must equal the medians written here, and are recomputed by this module from their raw records where those exist
  (on the N100), which must agree with summary.json: before the runner starts (``run``) and again at each summary;
- the rule (``choose``), on the pooled valid edits (subset "all"): a scale's distance is
  |ln(median sd_dV/σ0) − ln(luna's median)|, the log of the factor by which its median is off luna's. A scale is
  tied when its distance is at most the smallest distance + ln ``TIE_RATIO`` (ln 1.25): its median is off luna's by
  at most 1.25 times the factor the closest scale's median is off by. (This is not "a distance at most 1.25 times
  the smallest".) Among the tied, the scale whose median corr_v_parent is closest to luna's wins, and then the larger
  scale (the smaller change from the draft). A scale whose median sd_dV/σ0 is 0 is not eligible. No scale is chosen
  until all 40 loops are done. The acceptance rate and dT per edit are reported and not used (row 32: matching dT
  per edit may not be possible). The draft is shown beside the grid and is not a candidate; the summary says so if no
  candidate is closer to luna than the draft;
- the match (``match_to_luna``; Claude's separate proposal of 2026-10-15, made on review beside row 32's approved
  retune, for the researcher to decide before the first session): the rule always picks the closest scale, so the
  pick counts as calibrated to luna only if its median sd_dV/σ0 is off luna's by a factor of at most
  ``MATCH_SD_RATIO`` (2: 0.0048 to 0.019) and 1 − its median corr_v_parent is off luna's (1 − 0.99995) by a factor
  of at most ``MATCH_CORR_RATIO`` (4 = 2², since 1 − corr grows as the square of a small edit's size: a median
  corr_v_parent of 0.99981 to 0.99999). The grid's steps (a factor of about 3.2) put some scale within a factor 1.8
  of luna's median if the median scales with s; the unscaled swaps (40% of edits) and the 1-step floor of integer
  edits may stop it doing so. If the pick does not match, the summary says so, and row 32's alternative applies (the
  draft mix kept, A_K(LLM) − A_K(C5) labelled exploratory with the mismatch stated) unless the researcher approves a
  separate proposal.

**The guard** (decisions.md 2026-10-15 (later), item 7: no A_K or E1 of a retuned variant is computed):
- every record is read through ``project``, which keeps only ``RECORD_FIELDS`` (no V, V', T, training loss, dV,
  shadow set, label or shown value), and loop.json and spec.json through ``LOOP_FIELDS`` and ``SPEC_FIELDS``, so
  nothing a candidate's gain could be computed from is ever held;
- a unit (one loop's line in ``units.jsonl``) keeps the per-edit null flags and the three per-edit distributions,
  and only the count of accepted edits: no edit's acceptance is tied to its dT, so no chain's true gain can be rebuilt
  from the committed file;
- every object this module writes (``units.jsonl``, ``meta.json``, the rows behind ``summary.md``) passes ``guard``,
  which raises ``ForbiddenQuantity`` for any key that names an estimand or a score (``FORBIDDEN_CASE``,
  ``FORBIDDEN_WORDS``). The guard covers these outputs only. The runner's own committed provenance of the loops
  (results/c5-calibration/loops/<run_id>/: meta.json, sessions.jsonl, partition.json) is written as for every run:
  its meta.json's ``final.loops`` entries hold each loop's ``T_0`` (index 0's T, the draw's starter, the same at every
  scale and already committed in pilot-controls-20261010's meta.json), ``final_incumbent`` (an attempt index), its
  count of accepted edits and its end-of-loop sandbox check (host-sandbox prediction differences), and no
  candidate's V, T or gain. This module copies only that meta's start block, run totals and sessions into its own
  meta.json;
- reading and summarising call none of the decomposition code (analysis.loop_summary, analysis.loop_replay,
  rules.read_at_K, gates); the tests make those raise and poison every score field of the records, and the outputs do
  not change. (The runner's own end-of-loop sandbox check of each control loop, ``controls.sandbox_check``, finds the
  incumbents at K = 10, 30 and 100 to refit them and compares predictions; it computes no estimand either.)

**Runs.** The loops run through the harness runner (``harness.runner``: the machine's CPU slots, so at most 3
single-threaded workers on the N100; resumable per attempt; the real sandbox builds the starter caches and runs each
control loop's end-of-loop check, so Docker must be up). Their raw records go to results/raw/c5-calibration/<run_id>/
(gitignored, and apart from results/raw/loops, so no loop analysis finds them by run id), the runner's committed
provenance to results/c5-calibration/loops/<run_id>/. The runner runs the config's experiment (``m1-c5-calibration``)
under these roots only (``runner.SEPARATE_ROOTS``): a plain ``harness.runner run`` of the config is refused before
anything is made. The pilot draw streams the loops lease are kept when the run finishes (the runner's
``--keep-streams``, as in every earlier N100 run, so later pilot runs need not rebuild them); ``--delete-streams``
lets the finished run delete those no other lease holds. After each session every finished loop not yet in
results/c5-calibration/<run_id>/units.jsonl is appended to it (the unit; a rerun skips the units it has), and
summary.md and meta.json are rewritten; the choice is made once all 40 units are there. On a quiet N100, detached:

    uv run --frozen python -m bottomless.detach start --name c5cal-YYYYMMDD -- uv run --frozen python -m controls.c5_calibrate run --run-id c5cal-YYYYMMDD
    uv run --frozen python -m controls.c5_calibrate status --run-id c5cal-YYYYMMDD
    uv run --frozen python -m controls.c5_calibrate summarize --run-id c5cal-YYYYMMDD    # units, summary.md, meta.json only

Expected compute: the pilot's draft C5 took 0.49 CPU-hours per loop at n = 200 (pilot-controls-20261010
summary.md), so about 20 CPU-hours for the 40 loops, and 7-10 hours on the N100's 3 slots (that run's 24 control
loops took 19.1 CPU-hours in 9.5 hours), $0.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, fingerprint
from harness import config, records, runner

from . import c5

EXPERIMENT = "c5-calibration"
CONFIG = REPO_ROOT / "harness" / "configs" / "m1-c5-calibration.json"
BASE_CONFIG = REPO_ROOT / "harness" / "configs" / "m1-controls.json"
OUT = REPO_ROOT / "results" / "c5-calibration"
# results/raw/c5-calibration and results/c5-calibration/loops: the only roots the runner runs the config's experiment
# under (runner.SEPARATE_ROOTS, runner.refuse_shared_roots)
ROOTS = runner.Roots(*runner.SEPARATE_ROOTS["m1-c5-calibration"])

# the plan (pre-stated; see the module docstring) ----------------------------------------------------------------
GRID = (0.3, 0.1, 0.03, 0.01, 0.003)
MIX = "default"
INSTANCES = ("pool-000", "pool-003", "pool-007", "pool-029")
DRAWS = (0, 1)
N_VAL = 200
K = 100
SUBSET = "all"  # the rule reads the pooled valid edits, null edits included (the pilot tables' first row)
# tied: a distance at most the smallest + ln TIE_RATIO, i.e. a median off luna's by at most TIE_RATIO times the
# factor the closest scale's median is off by (not a distance at most TIE_RATIO times the smallest)
TIE_RATIO = 1.25
# the match criterion for the pick (Claude's separate proposal, 2026-10-15; the module docstring): its median
# sd_dV/σ0 off luna's by a factor of at most MATCH_SD_RATIO, and 1 − its median corr_v_parent off luna's by a
# factor of at most MATCH_CORR_RATIO (= MATCH_SD_RATIO², as 1 − corr grows as the square of a small edit's size)
MATCH_SD_RATIO = 2.0
MATCH_CORR_RATIO = 4.0
SUBSETS = ("all", "no_null")
DISTS = ("corr_v_parent", "sd_dV_over_sigma0", "dT_common")  # targets (2) and (3), per edit
TARGETS = ("edits", "acceptance_rate", "null_edits", *DISTS)  # what each pooled row holds: target (1) and counts


@dataclass(frozen=True)
class Reference:
    name: str
    run_id: str
    label: str
    sd: float  # its pooled median sd_dV/σ0 at n = 200, subset "all", as its committed summary.json has it
    corr: float  # the same for corr_v_parent


LUNA = Reference("luna", "pilot-luna-20261010", "luna-flex", sd=0.009553992542830063, corr=0.9999522505399345)
DRAFT = Reference("draft", "pilot-controls-20261010", "c5", sd=0.3911633577379018, corr=0.9353297501055398)


@dataclass(frozen=True)
class Plan:
    """What a run does and where it writes. ``PLAN`` is the pre-stated one, and the only one the command line runs;
    the tests build their own on the public test key."""
    config: Path = CONFIG
    base_config: Path | None = BASE_CONFIG
    grid: tuple = GRID
    mix: str = MIX
    instances: tuple = INSTANCES
    draws: tuple = DRAWS
    n_val: int = N_VAL
    K: int = K
    out: Path = OUT
    roots: runner.Roots = field(default_factory=lambda: ROOTS)
    luna: Reference = LUNA
    draft: Reference = DRAFT
    reference_raw: Path = runner.RAW_ROOT  # results/raw/loops: the pilot runs' raw records
    reference_committed: Path = runner.COMMITTED_ROOT  # results/loops

    @property
    def cells(self) -> list[tuple[str, int]]:
        return list(itertools.product(self.instances, self.draws))

    def n_units(self) -> int:
        return len(self.grid) * len(self.cells)


PLAN = Plan()


class CalibrationRefused(SystemExit):
    """The calibration refuses to run or to summarise (a clear message, no traceback)."""


class ForbiddenQuantity(RuntimeError):
    """An output would name an estimand or a score of a candidate (the guard)."""


def label(scale: float) -> str:
    """The proposer label of a scale: 0.03 is "c5-s0p03"."""
    return f"c5-s{format(scale, 'g').replace('.', 'p')}"


# the guard -------------------------------------------------------------------------------------------------------
# the record fields read; every other field of a record is dropped as the line is read
RECORD_FIELDS = ("a", "status", "accepted", "parent_attempt", "proposal_sha256", "corr_v_parent", "sd_dV", "dT_ll",
                 "dT_ll_prefix", "label_rows")
LOOP_FIELDS = ("done", "exit_reason", "truncated", "attempts", "valid", "failures", "cpu_seconds", "sigma0_ll")
SPEC_FIELDS = ("namespace", "instance_id", "draw", "n_val", "arm", "K", "prefix_rows", "shadow_R", "science_hash",
               "proposer")
# no key of anything written may name the decomposition's estimands (E1-E6, A_K, S_K, O_K), a loss or score of a
# candidate (V, V', T, training, R_ref; dV, dT_full), or a gain, optimism, adaptivity, tailoring or selection term
FORBIDDEN_CASE = re.compile(r"^(E[1-6]|[ASO]_?K|V|V2|TR|T|R|dV|dV2|dT_full)(_|$)")
FORBIDDEN_WORDS = re.compile(r"optimi|adaptiv|tailor|gain|selection|shadow_(ll|err)|feedback|incumbent|auc|fpr", re.I)
NEVER_COMPUTED = ("E1", "E2", "E3", "E4", "E5", "E6", "A_K", "S_K", "O_K", "any V, T or gain of a candidate")


def forbidden(key: str) -> bool:
    return bool(FORBIDDEN_CASE.search(key) or FORBIDDEN_WORDS.search(key))


def guard(obj, where: str = "") -> None:
    """Raise ``ForbiddenQuantity`` if any key of ``obj``, at any depth, is ``forbidden``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str) or forbidden(k):
                raise ForbiddenQuantity(f"{where}.{k}: the calibration never writes an estimand or a score")
            guard(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            guard(v, f"{where}[{i}]")


def project(obj: dict | None, fields: tuple[str, ...]) -> dict:
    return {k: (obj or {}).get(k) for k in fields}


# one loop (a unit) -----------------------------------------------------------------------------------------------
def m_rows(spec: dict) -> int:
    """The m_n prefix rows a prefix-scored dT uses (as ``loop_summary``: max(prefix_rows, R n))."""
    return max(int(spec["prefix_rows"]), int(spec["shadow_R"]) * int(spec["n_val"]))


def dT_common(rec: dict, m: int) -> float | None:
    """dT per edit on the m_n prefix rows (target 3), as ``analysis.loop_summary.dT_common``."""
    if rec.get("dT_ll_prefix") is not None:
        return rec["dT_ll_prefix"]
    return rec.get("dT_ll") if rec.get("label_rows") == m else None


def is_null(rec: dict, by_a: dict[int, dict]) -> bool:
    """A null edit: its train.py's sha256 equals its parent's (as ``analysis.loop_summary.null_edit``)."""
    p = rec.get("parent_attempt")
    return p is not None and rec.get("proposal_sha256") is not None and \
        by_a[p].get("proposal_sha256") == rec["proposal_sha256"]


def read_loop(d: Path) -> tuple[dict, dict, list[dict]] | None:
    """(spec, loop.json, records) of a started loop, each through its projection; None if it has not started."""
    d = Path(d)
    if not (d / "spec.json").exists():
        return None
    spec = project(records.read_json(d / "spec.json"), SPEC_FIELDS)
    spec["proposer"] = project(spec["proposer"], ("label", "kind", "params"))
    info = project(records.read_json(d / "loop.json"), LOOP_FIELDS) if (d / "loop.json").exists() else {}
    recs = sorted((project(r, RECORD_FIELDS) for r in records.read_jsonl(d / "proposals.jsonl")),
                  key=lambda r: r["a"])
    return spec, info, recs


def unit_row(d: Path) -> dict | None:
    """One finished loop's calibration line, or None while the loop is not done."""
    got = read_loop(d)
    if got is None or not got[1].get("done"):
        return None
    spec, info, recs = got
    by_a = {r["a"]: r for r in recs}
    if sorted(by_a) != list(range(len(recs))):
        raise CalibrationRefused(f"{d}: the attempts are not 0..{len(recs) - 1}")
    m, sig = m_rows(spec), info.get("sigma0_ll")
    valid = [r for r in recs if r["a"] > 0 and r["status"] == "valid"]
    null = [is_null(r, by_a) for r in valid]
    acc = [bool(r["accepted"]) for r in valid]
    p = spec["proposer"]
    row = {"loop_id": Path(d).name, "instance_id": spec["instance_id"], "draw": spec["draw"], "n_val": spec["n_val"],
           "namespace": spec["namespace"], "proposer_label": p["label"], "proposer_kind": p["kind"],
           "mix": (p["params"] or {}).get("mix"),
           "scale": float((p["params"] or {}).get("scale", c5.DEFAULT_SCALE)) if p["kind"] == "c5" else None,
           "science_hash": spec["science_hash"], "exit_reason": info.get("exit_reason"),
           "truncated": bool(info.get("truncated")), "attempts": info.get("attempts"),
           "failed": sum(r["status"] == "failed" for r in recs if r["a"] > 0), "cpu_seconds": info.get("cpu_seconds"),
           "sigma0_ll": sig, "m_rows": m, "accepted": sum(acc),
           "accepted_no_null": sum(a for a, n in zip(acc, null) if not n),
           "edits": {"null": null, "corr_v_parent": [r["corr_v_parent"] for r in valid],
                     "sd_dV_over_sigma0": [r["sd_dV"] / sig if r["sd_dV"] is not None and sig else None
                                           for r in valid],
                     "dT_common": [dT_common(r, m) for r in valid]}}
    guard(row, row["loop_id"])
    return row


# pooling and the rule ----------------------------------------------------------------------------------------------
def quartiles(xs) -> dict:
    """As ``analysis.loop_summary.quartiles``."""
    v = [float(x) for x in xs if x is not None]
    if not v:
        return {"n": 0, "mean": None, "q25": None, "median": None, "q75": None}
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": len(v), "mean": statistics.fmean(v), "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}


def pooled(units: list[dict], subset: str) -> dict:
    """The targets over the units' valid edits (``subset`` "all", or "no_null" without null edits), as
    ``analysis.loop_summary`` pools a variant's loops."""
    keep = [[i for i, n in enumerate(u["edits"]["null"]) if subset == "all" or not n] for u in units]
    edits = sum(len(k) for k in keep)
    acc = sum(u["accepted"] if subset == "all" else u["accepted_no_null"] for u in units)
    out = {"edits": edits, "acceptance_rate": acc / edits if edits else None,
           "null_edits": sum(sum(u["edits"]["null"][i] for i in k) for u, k in zip(units, keep)),
           **{t: quartiles([u["edits"][t][i] for u, k in zip(units, keep) for i in k]) for t in DISTS}}
    guard(out, subset)
    return out


def per_scale(units: list[dict], plan: Plan = PLAN) -> list[dict]:
    """One row per scale of the grid: its loops done and its pooled targets in both subsets."""
    out = []
    for s in plan.grid:
        us = [u for u in units if u["scale"] == s]
        out.append({"scale": s, "label": label(s), "loops": len(plan.cells), "loops_done": len(us),
                    **{sub: pooled(us, sub) for sub in SUBSETS}})
    return out


def _off_by(x: float, ref: float) -> float | None:
    """The factor by which ``x`` is off ``ref`` (at least 1); None where ``x`` is not positive."""
    return math.exp(abs(math.log(x) - math.log(ref))) if x > 0 else None


def match_to_luna(sd: float, corr: float, luna: Reference = LUNA) -> dict:
    """The pre-stated match criterion (the module docstring) for one scale's medians."""
    sd_f, corr_f = _off_by(sd, luna.sd), _off_by(1.0 - corr, 1.0 - luna.corr)
    ok = sd_f is not None and sd_f <= MATCH_SD_RATIO and corr_f is not None and corr_f <= MATCH_CORR_RATIO
    return {"sd_factor": sd_f, "sd_factor_max": MATCH_SD_RATIO, "one_minus_corr_factor": corr_f,
            "one_minus_corr_factor_max": MATCH_CORR_RATIO, "matched": ok}


def choose(rows: list[dict], luna: Reference = LUNA, draft: Reference = DRAFT) -> dict:
    """The pre-stated rule (the module docstring) over ``per_scale``'s rows, and the match criterion for its pick."""
    complete = all(r["loops_done"] == r["loops"] for r in rows)
    cands = []
    for r in rows:
        sd, corr = r[SUBSET]["sd_dV_over_sigma0"]["median"], r[SUBSET]["corr_v_parent"]["median"]
        ok = r["loops_done"] == r["loops"] and sd is not None and sd > 0 and corr is not None
        cands.append({"scale": r["scale"], "eligible": ok, "sd_median": sd, "corr_median": corr,
                      "log_distance_sd": abs(math.log(sd) - math.log(luna.sd)) if ok else None,
                      "corr_distance": abs(corr - luna.corr) if ok else None, "tied": False})
    out = {"rule": "closest median sd_dV/σ0 to luna's in log ratio; a scale whose distance is at most the smallest "
                   f"+ ln {TIE_RATIO} is tied, and the tied go to the closest median corr_v_parent, then the larger "
                   "scale",
           "complete": complete, "chosen_scale": None, "match": None, "candidates": cands,
           "draft_log_distance_sd": abs(math.log(draft.sd) - math.log(luna.sd))}
    elig = [c for c in cands if c["eligible"]]
    if not complete or not elig:
        return out
    best = min(c["log_distance_sd"] for c in elig)
    tied = [c for c in elig if c["log_distance_sd"] <= best + math.log(TIE_RATIO)]  # additive in log: see TIE_RATIO
    for c in tied:
        c["tied"] = True
    closest = min(c["corr_distance"] for c in tied)
    out["chosen_scale"] = max(c["scale"] for c in tied if c["corr_distance"] == closest)
    out["closer_than_draft"] = best < out["draft_log_distance_sd"]
    pick = next(c for c in tied if c["scale"] == out["chosen_scale"])
    out["match"] = match_to_luna(pick["sd_median"], pick["corr_median"], luna)
    return out


# the references (luna, the draft) ----------------------------------------------------------------------------------
def reference_targets(ref: Reference, plan: Plan = PLAN, recompute: bool = False) -> dict:
    """``ref``'s pooled targets at n = plan.n_val from its committed summary.json (the calibration block only), checked
    against the medians written in this module; with ``recompute``, recomputed from its raw records by this module's
    own code, which must agree (skipped, and said so, where the raw records are absent)."""
    path = Path(plan.reference_committed) / ref.run_id / "summary.json"
    try:
        pool = records.read_json(path)["calibration"]["pooled"]
    except (OSError, KeyError, ValueError) as e:
        raise CalibrationRefused(f"{ref.name}: no calibration block in {path} ({type(e).__name__})") from None
    by: dict[str, dict] = {}
    for p in pool:
        if p["proposer_label"] == ref.label and p["n_val"] == plan.n_val:
            if p["subset"] in by:
                raise CalibrationRefused(f"{ref.name}: {path} pools {ref.label} at n = {plan.n_val} in more than "
                                         f"one variant")
            by[p["subset"]] = {t: p[t] for t in TARGETS}
    if set(by) != set(SUBSETS):
        raise CalibrationRefused(f"{ref.name}: {path} has no pooled {ref.label} rows at n = {plan.n_val}")
    got = (by[SUBSET]["sd_dV_over_sigma0"]["median"], by[SUBSET]["corr_v_parent"]["median"])
    if got != (ref.sd, ref.corr):
        raise CalibrationRefused(f"{ref.name}: {path} gives medians {got}, not the pre-stated {(ref.sd, ref.corr)}")
    out = {"run_id": ref.run_id, "proposer_label": ref.label, "source": _rel(path), "targets": by}
    if recompute:
        out["recomputed"] = recompute_reference(ref, by, plan)
    guard(out, ref.name)
    return out


def _close(a, b, rel: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def recompute_reference(ref: Reference, by: dict, plan: Plan = PLAN) -> dict:
    """The reference's targets from its raw records (this module's reading), against its summary.json."""
    raw = Path(plan.reference_raw) / ref.run_id / "loops"
    part = Path(plan.reference_committed) / ref.run_id / "partition.json"
    if not raw.is_dir() or not part.exists():
        return {"status": "raw records absent", "raw": _rel(raw)}
    units = []
    for loop_id in records.read_json(part)["loops"]:
        sp = raw / loop_id / "spec.json"
        spec = project(records.read_json(sp), SPEC_FIELDS) if sp.exists() else None
        if spec is None or spec["proposer"]["label"] != ref.label or spec["n_val"] != plan.n_val:
            continue
        u = unit_row(raw / loop_id)
        if u is None:
            raise CalibrationRefused(f"{ref.name}: {loop_id} is not done")
        units.append(u)
    cells = sorted((u["instance_id"], u["draw"]) for u in units)
    if cells != sorted(plan.cells):
        raise CalibrationRefused(f"{ref.name}: its n = {plan.n_val} loops cover {cells}, not the plan's cells")
    worst = 0.0
    for sub in SUBSETS:
        mine = pooled(units, sub)
        for t in TARGETS:
            a, b = mine[t], by[sub][t]
            pairs = [(a[q], b[q]) for q in a] if isinstance(a, dict) else [(a, b)]
            for x, y in pairs:
                if not _close(x, y):
                    raise CalibrationRefused(f"{ref.name}: {sub} {t} recomputed from the raw records is {a}, its "
                                             f"summary.json has {b}: this module does not read the records as "
                                             f"analysis/loop_summary.py does")
                if x is not None and y:
                    worst = max(worst, abs(x - y) / abs(y))
    return {"status": "matches summary.json", "loops": len(units), "max_rel_diff": worst, "raw": _rel(raw)}


# the plan's config ---------------------------------------------------------------------------------------------------
def check_config(cfg: config.RunConfig, plan: Plan = PLAN) -> None:
    """Refuse a config that is not the plan: exactly the grid x cells of C5 loops with the plan's mix and K, and, with
    a base config, each loop equal to the base's C5 loop of its cell (mix ``plan.mix``) but for the experiment, the
    label and the scale."""
    want = {(iid, d, label(s)): s for (iid, d) in plan.cells for s in plan.grid}
    got = {}
    for s in cfg.loops:
        p = s.proposer
        key = (s.instance_id, s.draw, p.label)
        if key in got or key not in want or s.n_val != plan.n_val or s.K != plan.K or s.arm != "F1" or \
                s.namespace != "pilot" or p.kind != "c5" or p.params != {"mix": plan.mix, "scale": want[key]}:
            raise CalibrationRefused(f"{s.loop_id}: not a loop of the plan (grid {plan.grid}, cells {plan.cells}, "
                                     f"n = {plan.n_val}, K = {plan.K}, mix {plan.mix!r})")
        got[key] = s
    if set(got) != set(want):
        raise CalibrationRefused(f"the config lacks the plan's loops {sorted(set(want) - set(got))}")
    if plan.base_config is None:
        return
    base = {(s.instance_id, s.draw, s.n_val): s for s in config.load_config(plan.base_config).loops
            if s.proposer.kind == "c5" and s.proposer.params == {"mix": plan.mix}}
    for (iid, d, _), s in got.items():
        b = base.get((iid, d, plan.n_val))
        if b is None or replace(s, experiment=b.experiment, proposer=b.proposer) != b:
            raise CalibrationRefused(f"{s.loop_id}: its settings differ from {_rel(plan.base_config)}'s C5 loop of "
                                     f"its cell in more than the experiment, the label and the scale")


# outputs ----------------------------------------------------------------------------------------------------------
def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def units_path(run_id: str, plan: Plan = PLAN) -> Path:
    return Path(plan.out) / run_id / "units.jsonl"


def read_units(run_id: str, plan: Plan = PLAN) -> list[dict]:
    return records.read_jsonl(units_path(run_id, plan))


def collect(run_id: str, plan: Plan = PLAN) -> list[str]:
    """Append every finished loop of the plan's config that ``units.jsonl`` lacks; returns their loop ids."""
    path = units_path(run_id, plan)
    have = {u["loop_id"] for u in read_units(run_id, plan)}
    added = []
    records.open_jsonl(path)  # the owner's open: a torn last line (a crash mid-append) is cut
    try:
        for s in config.load_config(plan.config).loops:
            if s.loop_id in have:
                continue
            row = unit_row(Path(plan.roots.raw) / run_id / "loops" / s.loop_id)
            if row is None:
                continue
            if row["proposer_label"] != s.proposer.label or row["scale"] != s.proposer.params.get("scale"):
                raise CalibrationRefused(f"{s.loop_id}: its raw spec is not the config's loop")
            records.append_jsonl(path, row)
            added.append(s.loop_id)
    finally:
        records.close_jsonl(path)
    return added


def _runner_meta(run_id: str, plan: Plan) -> dict:
    """The provenance the runner committed for the calibration's loops (its meta.json), without the per-loop specs and
    infos."""
    path = Path(plan.roots.committed) / run_id / "meta.json"
    if not path.exists():
        return {"path": _rel(path), "missing": True}
    m = records.read_json(path)
    start = {k: (m.get("start") or {}).get(k) for k in (
        "config", "config_sha256", "git_commit", "git_dirty_tracked", "git_untracked_code", "evaluator",
        "key_fingerprint", "image_id", "host_packages", "sandbox_packages", "python", "limits", "template_version",
        "code_hashes", "card_hashes", "machine", "raw_log", "created_utc")}
    final = {k: (m.get("final") or {}).get(k) for k in (
        "exit_reason", "loops_done", "loops_pending", "loops_truncated", "cpu_core_hours", "sandbox_checks_pending",
        "first_utc", "last_utc")}
    sessions = [{k: s.get(k) for k in ("started_utc", "ended_utc", "exit_reason", "git_commit", "git_dirty_tracked",
                                       "infra_hash", "science_hash")}
                for s in ((m.get("final") or {}).get("sessions") or [])]
    return {"path": _rel(path), "start": start, "final": final, "sessions": sessions}


def summarize(run_id: str, plan: Plan = PLAN, session: dict | None = None) -> dict:
    """Collect the finished units, then (re)write summary.md and meta.json; returns the meta."""
    out = Path(plan.out) / run_id
    added = collect(run_id, plan)
    units = read_units(run_id, plan)
    rows = per_scale(units, plan)
    refs = {r.name: reference_targets(r, plan, recompute=True) for r in (plan.luna, plan.draft)}
    choice = choose(rows, plan.luna, plan.draft)
    rm = _runner_meta(run_id, plan)
    start = rm.get("start") or {}
    dry = start.get("evaluator") != "sandbox" or start.get("key_fingerprint") == fingerprint(PUBLIC_TEST_KEY)
    meta_path = out / "meta.json"
    old = records.read_json(meta_path) if meta_path.exists() else {}
    sessions = list(old.get("sessions") or [])
    if session is not None:
        sessions.append({**session, "units_added": len(added)})
    git = _git()
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "milestone": "M1",
            "decision": "decisions.md 2026-10-15 (later), item 7; docs/prereg-freeze-list.md row 32",
            "prereg_version": None, "generated_utc": records.utc_now(), **git,
            "module": {"path": "controls/c5_calibrate.py", "sha256": _sha(Path(__file__))},
            "c5": {"path": "controls/c5.py", "sha256": _sha(Path(c5.__file__)),
                   "science_hash": config.science_hash("c5")},
            "config": {"path": _rel(plan.config), "sha256": _sha(plan.config),
                       "base": _rel(plan.base_config) if plan.base_config else None},
            "plan": {"grid": list(plan.grid), "mix": plan.mix, "instances": list(plan.instances),
                     "draws": list(plan.draws), "n_val": plan.n_val, "K": plan.K, "arm": "F1", "namespace": "pilot",
                     "subset": SUBSET, "tie_ratio": TIE_RATIO, "match_sd_ratio": MATCH_SD_RATIO,
                     "match_corr_ratio": MATCH_CORR_RATIO, "luna_sd_median": plan.luna.sd,
                     "luna_corr_median": plan.luna.corr},
            "references": refs, "dry_run": dry, "never_computed": list(NEVER_COMPUTED),
            "runner": rm, "raw_log": _rel(Path(plan.roots.raw) / run_id), "units_path": _rel(units_path(run_id, plan)),
            "units": {"done": len(units), "expected": plan.n_units()},
            "complete": len(units) == plan.n_units(),
            "cpu_core_hours": sum(float(u["cpu_seconds"] or 0.0) for u in units) / 3600.0,
            "failed_attempts": sum(int(u["failed"]) for u in units),
            "truncated_loops": sum(bool(u["truncated"]) for u in units),
            "science_hashes": sorted({u["science_hash"] for u in units}),
            "per_scale": rows, "choice": choice, "sessions": sessions}
    guard(meta, "meta")
    records.write_atomic(out / "summary.md", render(meta), out / "tmp")
    records.write_json(meta_path, runner.scrub_all(meta), out / "tmp")
    try:
        (out / "tmp").rmdir()
    except OSError:
        pass
    return meta


def _git() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "git_error": str(e)}
    return {k: g.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}


def _f(x, d: int = 3, sign: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _row(name: str, scale: str, loops: str, sub: str, t: dict) -> str:
    cv, sd, dt = t["corr_v_parent"], t["sd_dV_over_sigma0"], t["dT_common"]
    return (f"| {name} | {scale} | {loops} | {sub} | {t['edits']} | {t['null_edits']} | {_f(t['acceptance_rate'])} | "
            f"{_f(cv['median'])} [{_f(cv['q25'])}, {_f(cv['q75'])}] | "
            f"{_f(sd['median'], 4)} [{_f(sd['q25'], 4)}, {_f(sd['q75'], 4)}] | "
            f"{_f(dt['mean'], 5, True)} / {_f(dt['median'], 5, True)} |")


def render(m: dict) -> str:
    p, ch, refs = m["plan"], m["choice"], m["references"]
    L = [f"# C5 calibration: {m['run_id']}", ""]
    if m["dry_run"]:
        L += ["**DRY RUN** (the fake sandbox or the public test key): not a calibration, and no scale is proposed from "
              "it.", ""]
    L += ["C5's one retune before PREREG (decisions.md 2026-10-15 (later), item 7; docs/prereg-freeze-list.md row 32): "
          "C5 with narrower perturbations on the 8 pilot cells at n = 200, judged only on design §6.3's pre-stated "
          "calibration targets against luna's. The grid, the cells and the rule were written in "
          "`controls/c5_calibrate.py` before any run. No E1, A_K, S_K, O_K, gain, optimism or adaptivity of any "
          "scaled C5 was computed. Claude proposes; the researcher decides.", "",
          f"- **Grid:** perturbation scales {', '.join(format(s, 'g') for s in p['grid'])} (the draft is 1.0), mix "
          f"\"{p['mix']}\", K = {p['K']}, arm F1, cells {', '.join(p['instances'])} x pilot draws "
          f"{', '.join(map(str, p['draws']))}.",
          f"- **Units:** {m['units']['done']} of {m['units']['expected']} loops done; "
          f"{m['cpu_core_hours']:.2f} CPU-hours; {m['failed_attempts']} failed attempts; "
          f"{m['truncated_loops']} truncated loops.", ""]
    if ch["chosen_scale"] is not None:
        mt = ch["match"]
        head = ("The rule's pick on this dry run" if m["dry_run"] else "Proposed scale" if mt["matched"] else
                "Closest scale, not a match to luna by the pre-stated criterion")
        L += [f"**{head}: {format(ch['chosen_scale'], 'g')}** (label `{label(ch['chosen_scale'])}`), by the "
              f"pre-stated rule."
              + ("" if ch.get("closer_than_draft") else " No candidate is closer to luna than the draft."), "",
              f"- **Match to luna** (pre-stated): its median sd_dV/σ0 is off luna's by a factor "
              f"{_f(mt['sd_factor'], 2)} (at most {p['match_sd_ratio']:g} allowed), and 1 − its median corr_v_parent "
              f"by a factor {_f(mt['one_minus_corr_factor'], 2)} (at most {p['match_corr_ratio']:g}): "
              f"{'matched' if mt['matched'] else 'not matched'}.", ""]
        if not mt["matched"] and not m["dry_run"]:
            L += ["The retune did not match luna's edits by the pre-stated criterion. Row 32's alternative then "
                  "applies: the draft mix is kept and A_K(LLM) − A_K(C5) is labelled exploratory, with the mismatch "
                  "stated, unless the researcher approves a separate proposal (for example this closest scale anyway, "
                  "or another mix).", ""]
    elif not ch["complete"]:
        L += ["**No scale is chosen yet:** the rule waits for every loop of the grid.", ""]
    else:
        L += ["**No scale is eligible** (every candidate's median sd_dV/σ0 is 0).", ""]
    cells = len(p["instances"]) * len(p["draws"])
    L += [f"## Calibration targets (§6.3; valid edits, pooled over the {cells} cells)", "",
          "| proposer | scale | loops | subset | edits | null | accept rate | corr_v_parent median [IQR] | "
          "sd_dV/σ0 median [IQR] | dT per edit (m_n rows) mean / median |",
          "|---|---:|---|---|---:|---:|---|---|---|---|"]
    for name, scale, r in (("luna (reference)", "—", refs["luna"]), ("C5 draft", "1", refs["draft"])):
        for sub in SUBSETS:
            L.append(_row(f"{name}, {r['run_id']}", scale, str(cells), sub, r["targets"][sub]))
    for r in m["per_scale"]:
        for sub in SUBSETS:
            L.append(_row(r["label"], format(r["scale"], "g"), f"{r['loops_done']} of {r['loops']}", sub, r[sub]))
    L += ["", "## The rule", "",
          f"Distance = abs(ln(median sd_dV/σ0) − ln({p['luna_sd_median']:.6g})) on subset \"{p['subset']}\". A scale "
          f"is tied when its distance is at most the smallest + ln {p['tie_ratio']} (its median is off luna's by at "
          f"most {p['tie_ratio']} times the factor the closest scale's is off by). The tied go to the median "
          f"corr_v_parent closest to luna's ({p['luna_corr_median']:.6g}), then the larger scale. The pick matches "
          f"luna if its median sd_dV/σ0 is off luna's by a factor of at most {p['match_sd_ratio']:g} and 1 − its "
          f"median corr_v_parent is off luna's by a factor of at most {p['match_corr_ratio']:g}. The draft's "
          f"distance is {ch['draft_log_distance_sd']:.3f}.", "",
          "| scale | eligible | median sd_dV/σ0 | distance | tied | median corr_v_parent | from luna's corr | chosen |",
          "|---:|---|---|---|---|---|---|---|"]
    for c in ch["candidates"]:
        L.append(f"| {format(c['scale'], 'g')} | {'yes' if c['eligible'] else 'no'} | {_f(c['sd_median'], 4)} | "
                 f"{_f(c['log_distance_sd'])} | {'yes' if c['tied'] else ''} | {_f(c['corr_median'], 5)} | "
                 f"{_f(c['corr_distance'], 5)} | {'**yes**' if c['scale'] == ch['chosen_scale'] else ''} |")
    rc = {k: v.get("recomputed", {}) for k, v in refs.items()}
    L += ["", "## What this does not show", "",
          "- How well any scaled C5 does: no gain, optimism, adaptivity or E1-E6 of a candidate was computed, and the "
          "committed units hold no edit's acceptance beside its dT.",
          "- Any n but 200: the scale is chosen on the 8 pilot cells at n = 200 (row 32), where luna's targets were "
          "measured.",
          "- The sensitivity mixes (local, global): only the draft mix was scaled here.",
          "- A match of the acceptance rate or of dT per edit: both are reported and not used by the rule.",
          "- A match beyond the two medians: the IQRs and tails of both distributions may still differ from luna's "
          "(the swaps and the 1-step floor of integer edits are not scaled).", "",
          "## Provenance", "",
          f"- git {str(m.get('git_commit'))[:12]} (tracked files modified: {m.get('git_dirty_tracked')}); module "
          f"sha256 {m['module']['sha256'][:12]}; controls/c5.py {m['c5']['sha256'][:12]}, C5 science hash "
          f"{m['c5']['science_hash'][:12]}; config `{m['config']['path']}` {m['config']['sha256'][:12]}.",
          f"- Runner: `{m['runner']['path']}` (evaluator {(m['runner'].get('start') or {}).get('evaluator')}); raw "
          f"records `{m['raw_log']}`; units `{m['units_path']}`.",
          f"- References: luna {rc['luna'].get('status')}; draft {rc['draft'].get('status')}.",
          f"- Science hashes of the loops: {', '.join(h[:12] for h in m['science_hashes']) or '—'}.", ""]
    return "\n".join(L)


# commands ---------------------------------------------------------------------------------------------------------
def _lock(run_id: str, plan: Plan) -> Path:
    lock = Path(plan.roots.raw) / run_id / "calibrate.lock"
    if not records.take_lock(lock, purpose="c5-calibrate", run_id=run_id):
        raise CalibrationRefused(f"{run_id} is held by {records.lock_holder(lock)}")
    return lock


def _check_run_id(run_id: str) -> None:
    if not runner.RUN_ID_RE.match(run_id) or run_id == "loops":
        raise CalibrationRefused(f"bad run id {run_id!r}")


def run(run_id: str, plan: Plan = PLAN, *, data=None, fake_sandbox: bool = False, max_minutes: float | None = None,
        loops_in_flight: int | None = None, keep_streams: bool = True) -> dict:
    """One session: the runner on the plan's config (resumable; with ``keep_streams``, the runner's
    ``--keep-streams``), then ``summarize``."""
    _check_run_id(run_id)
    check_config(config.load_config(plan.config), plan)
    for r in (plan.luna, plan.draft):  # before any loop runs: the pre-stated references, as their raw records give them
        reference_targets(r, plan, recompute=True)
    lock = _lock(run_id, plan)
    try:
        started = records.utc_now()
        try:
            cfg_arg = Path(plan.config).resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            cfg_arg = str(plan.config)
        argv = ["run", "--config", cfg_arg, "--run-id", run_id]
        argv += ["--max-minutes", str(max_minutes)] if max_minutes is not None else []
        argv += ["--loops-in-flight", str(loops_in_flight)] if loops_in_flight is not None else []
        argv += ["--keep-streams"] if keep_streams else []
        argv += ["--fake-sandbox"] if fake_sandbox else []
        code = runner.main(argv, roots=plan.roots, data=data)
        return summarize(run_id, plan, session={"started_utc": started, "ended_utc": records.utc_now(),
                                                "runner_exit_code": code, "keep_streams": keep_streams,
                                                "git": _git()})
    finally:
        records.release_lock(lock)


def summarize_command(run_id: str, plan: Plan = PLAN) -> dict:
    _check_run_id(run_id)
    lock = _lock(run_id, plan)
    try:
        return summarize(run_id, plan)
    finally:
        records.release_lock(lock)


def status(run_id: str, plan: Plan = PLAN) -> dict:
    _check_run_id(run_id)
    try:
        st = runner.status(run_id, plan.roots)
    except (OSError, ValueError, SystemExit) as e:
        st = {"error": f"{type(e).__name__}: {runner.scrub(str(e))}"}
    return {"run_id": run_id, "units_done": len(read_units(run_id, plan)), "units_expected": plan.n_units(),
            "runner": st}


def _line(meta: dict) -> dict:
    return {"run_id": meta["run_id"], "units": meta["units"], "complete": meta["complete"], "dry_run": meta["dry_run"],
            "chosen_scale": meta["choice"]["chosen_scale"],
            "summary": f"{meta['units_path'].rsplit('/', 1)[0]}/summary.md"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="a runner session on the plan's 40 loops (resumable), then summarize")
    p.add_argument("--run-id", required=True)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--loops-in-flight", type=int)
    p.add_argument("--delete-streams", action="store_true",
                   help="let the finished run delete the pilot draw streams no other lease holds (default: kept, the "
                        "runner's --keep-streams, as every earlier N100 run)")
    sub.add_parser("summarize", help="append finished units; rewrite summary.md and meta.json").add_argument(
        "--run-id", required=True)
    sub.add_parser("status").add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        print(json.dumps(status(a.run_id), indent=1))
        return 0
    if a.cmd == "summarize":
        print(json.dumps(_line(summarize_command(a.run_id))))
        return 0
    meta = run(a.run_id, max_minutes=a.max_minutes, loops_in_flight=a.loops_in_flight,
               keep_streams=not a.delete_streams)
    print(json.dumps(_line(meta)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
