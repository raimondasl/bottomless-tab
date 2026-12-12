"""Analysis C1 (M4): the accepted edits of R23's loops sorted into four classes by their true change and its own
standard error, and the false-promotion rate with δ's headroom term at 0, 0.1%, 0.5%, 1% and 2% of the admission
headroom (spec C105), on the loops and reads of R23 (``analysis/m4_fpr_slow.py``: the luna F1 grid, read at K = 100).

    uv run python -m analysis.m4_edit_classes --run-id <run_id> --loops FILE [--raw-root DIR] [--out DIR]
        [--fpr-summary FILE] [--gain-split-summary FILE]

For example (the N100, on the committed loops file and this machine's raw records of the grid): ``uv run python -m
analysis.m4_edit_classes --run-id m4-edit-classes-20261210 --loops results/loops/m2-f1-grid/loops.jsonl``.

**Role.** Exploratory and descriptive. Neither reading is pre-registered: Claude's plan for the two arXiv reviews
proposed them as C1 (part C), the researcher approved them on 2026-12-09, and the statistic below was recorded in
``results/decisions.md`` (2026-12-10 (early, later)) before it was first computed. Both are described, never tested,
and are outside Holm and BH.

**The statistic** (``STATISTIC``, verbatim from the decisions entry; ``summary.json`` records it). In short: each
accepted edit's logged full-set ΔT over its parent (``dT_ll``), set against its logged δ (``delta``) and its logged
paired standard error (``se_dT_ll``), puts it in one of four classes; and the FPR is recomputed with δ_c =
max(m_c × ``delta_headroom``, ``delta_se``) for m_c ∈ {0.0, 0.1, 0.5, 1.0, 2.0}.

**What is computed.**

- *Which loops and edits.* The loops file is selected and each loop's read is taken exactly as R23 takes them
  (``m4_fpr_slow.select`` and ``read_counts``: the setting ``F1/D1/K100/luna-flex``, namespace ``main``, n ∈ {200,
  2,000, 20,000}; a loop left out there is left out here, counted by reason). Each kept loop's raw folder is read with
  the gain split's ``load_loop`` and checked with its ``loop_split``. An accepted edit is a record in
  ``[r for r in loop_summary.upto(records, 100) if r["a"] > 0 and r["accepted"]]``: the edits behind Table 2's FPR
  column and the gain split.
- *Reading 1, four classes.* With Z the Python float 1.96, SE the logged ``se_dT_ll`` and each bound the float64
  product Z × SE: (a) ``improving``, ΔT > δ (the logged label); (b) ``small``, Z × SE < ΔT ≤ δ; (c) ``zero``,
  −(Z × SE) ≤ ΔT ≤ Z × SE; (d) ``worse``, ΔT < −(Z × SE). Per n and class: the count; the share of the accepted
  edits (Σ over loops of the class count / Σ over loops of the accepted count); the summed true gain in SU (per loop
  the ``math.fsum`` of the class's ``dT_ll`` over that loop's σ0_ll / √n, then the ``math.fsum`` over loops), with
  the nats sum beside it; and the mean true gain per edit in SU (none when the count is 0).
- *Reading 2, the FPR at other thresholds.* For c ∈ {0, 0.1%, 0.5%, 1%, 2%} of the admission headroom, with the
  multipliers the float literals 0.0, 0.1, 0.5, 1.0 and 2.0 (not c / 0.01): δ_c = max(m_c × ``delta_headroom``,
  ``delta_se``) from the logged fields. FPR_c = Σ over loops of #(ΔT ≤ δ_c) / Σ over loops of #accepted, with the
  count beside it, and the share of accepted edits on which the SE term binds (``delta_se`` > m_c ×
  ``delta_headroom``; the headroom term binds on a tie, ``harness/rules.py:423``). At c = 1% the multiplier is
  exactly 1.0, so δ_c is bit for bit the logged δ.
- *The bootstrap*, per n, over the loops sorted by (instance, namespace, draw, loop id) as R23 sorts them:
  ``inference.stream_weights`` (instances with replacement, then loops within each drawn instance). Reading 1 uses one
  matrix from ``SeedSequence([20261016, crc32("edit-classes"), crc32("n<n>")])`` for the four shares; Reading 2 uses
  R23's own matrix, from the parts ("fpr-slow", "n<n>"), for the five thresholds, so the c = 1% row's point, interval
  and SE are Table 2's exactly. Each ratio is ``inference._ratio``'s (a replicate whose Σ accepted ≤ 0 is undefined,
  dropped and counted). Interval: the equal-tailed 95% percentile interval of the defined replicates. SE: their SD,
  ddof 1.
- *Checks, each a refusal* (the entry's 1-9): the gain split's own checks on every kept loop and R23's selection
  refusals (1); the raw-record digest equals ``RAW_DIGEST`` over ``RAW_LOOPS`` loops, as the gain split's committed
  ``meta.json`` records it (2); every accepted edit's δ fields are ``rules.delta`` of its headroom term and SE,
  exactly (3); the headroom term is one per loop and equals the frozen ``delta_floor.csv``'s
  (``rules.load_delta_headroom``; its ``DeltaFloorMismatch`` refuses) (4); the band order and one class per edit, (a)
  exactly when the label is true (5); the c = 1% identity, per edit and per loop (6); per loop, the count at or below
  δ_c does not fall as c rises (7); R23's and the gain split's committed summaries and the gain split's ``meta.json``
  are tracked and unchanged against HEAD and agree with this reading (8); and the numbers the paper already prints
  (``PAPER``) come out (9). K = 100, B = 2,000, Z = 1.96, the c grid with its multipliers and the delta-floor path are
  fixed: a call with any other value refuses.

**What it prints** (stdout, fixed lines only, never an outcome): ``read <count> lines from <path>``, ``read the raw
records of <count> loops``, then ``wrote <path> sha256 <hex>`` for ``summary.json``, ``summary.md`` and ``meta.json``.
A refusal is one stderr line, ``refused: <reason>``, that names no count of edits or rate, with exit code 2; any other
error prints only its type, with exit code 3. An out folder that already holds an output refuses. Every path written
into an output is relative to the repository root.

No Docker, no key and no master seed are used. It reads one committed ``loops.jsonl``, the frozen ``delta_floor.csv``,
R23's and the gain split's committed summaries (and the gain split's ``meta.json``), and the grid's raw per-proposal
records (gitignored), whose digest ``meta.json`` records. It prints aggregates only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import m4_fpr_slow as fs
from analysis import m4_gain_split as gs
from bottomless.seeds import REPO_ROOT
from harness import rules

EXPERIMENT = "m4-edit-classes"
FORMAT = "bottomless-m4-edit-classes-v1"
READING = "analysis C1"
ROLE = "exploratory, descriptive (not pre-registered; no test; not in Holm or BH)"
K_READ = 100  # the read of R23 and the gain split
B_FIXED = 2000  # inference.BOOTSTRAP
Z = 1.96  # the rounded two-sided 95% normal point (the entry's "The multiplier")
# c (as the summary writes it) and its multiplier m_c of the logged 1%-of-headroom term: the float literals the entry
# fixes, never computed as c / 0.01
C_GRID = (("0", 0.0), ("0.1", 0.1), ("0.5", 0.5), ("1", 1.0), ("2", 2.0))
C_TABLE2 = "1"  # the row that is δ as registered (Table 2's FPR)
CLASSES = ("improving", "small", "zero", "worse")  # (a), (b), (c), (d)
FALSE_CLASSES = ("small", "zero", "worse")  # together, the false promotions
CLASS_LABELS = {"improving": "(a) truly improving", "small": "(b) small but clear gain",
                "zero": "(c) no detectable change", "worse": "(d) clearly worse"}
SEED_PART = "edit-classes"  # Reading 1's seed strings 20261016/edit-classes/n<n>; Reading 2 uses R23's
FPR_TOL = 1e-12  # the c = 1% FPR point, interval ends and SE against R23's committed summary
SU_TOL = 1e-9  # summed true gain in SU against the gain split's committed summary
NATS_TOL = 1e-12  # summed true gain in nats against the gain split's committed summary
DELTA_FLOOR = rules.DELTA_FLOOR_CSV  # the frozen headroom term; there is no option for another file
OUT_ROOT = REPO_ROOT / "results" / "m4-edit-classes"
RAW_ROOT = ls.RAW_ROOT
FPR_SUMMARY = REPO_ROOT / "results" / "m4-fpr-slow" / "m4-fpr-slow-20261129" / "summary.json"
GAIN_SPLIT_SUMMARY = REPO_ROOT / "results" / "m4-gain-split" / "m4-gain-split-20261204" / "summary.json"
PREREG_PATH = REPO_ROOT / "PREREG.md"
LF = "\n"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
CODE_FILES = ("analysis/m4_edit_classes.py", "analysis/m4_fpr_slow.py", "analysis/m4_gain_split.py",
              "analysis/loop_summary.py", "harness/rules.py", "analysis/inference.py")
# check 2: the gain split's raw-record digest over the grid's loops (its committed meta.json)
RAW_DIGEST = "20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8"
RAW_LOOPS = 360
DIGEST_FORM = ("sha256 of the sorted lines '<loop_id> <sha256 over spec.json, loop.json and proposals.jsonl>' "
               "(m4_gain_split.raw_digest), joined by LF, with a final LF")
# check 9: the numbers the paper already prints (accepted, false promotions, truly improving; FPR at c = 1% to 4
# decimals), checked by Claude against the two committed summaries on 2026-12-09
PAPER = {200: {"accepted": 4036, "false": 2834, "improving": 1202, "fpr_c1": "0.7022"},
         2000: {"accepted": 3809, "false": 2649, "improving": 1160, "fpr_c1": "0.6955"},
         20000: {"accepted": 4183, "false": 3030, "improving": 1153, "fpr_c1": "0.7244"}}

STATISTIC_SOURCE = ("results/decisions.md, 2026-12-10 (early, later): analysis C1, the edit classes and δ's "
                    "sensitivity (spec C105), recorded before first use")
# the decisions entry's statistic, verbatim
STATISTIC = (
    "Analysis C1 of the plan for the two arXiv reviews; exploratory: not pre-registered. At each n ∈ {200, 2,000, "
    "20,000}, the loops, reads and accepted edits are those of R23 (`analysis/m4_fpr_slow.py`): the luna F1 grid's "
    "loops in `results/loops/m2-f1-grid/loops.jsonl`, up to the read at K = 100. Each accepted edit falls in one of "
    "four classes. The class uses the edit's logged full-set ΔT over its parent (`dT_ll`, in nats), its logged δ "
    "(`delta`) and its logged paired standard error (`se_dT_ll`). The classes are: truly improving, ΔT > δ; small but "
    "clear gain, 1.96 · SE < ΔT ≤ δ; no detectable change, |ΔT| ≤ 1.96 · SE; and clearly worse, ΔT < −1.96 · SE. Each "
    "class's share of the accepted edits is a ratio of counts, pooled over the loops. Beside it are the class's count, "
    "its summed true gain in SU (each edit's ΔT over its loop's σ0_ll / √n) and its mean true gain per edit. Second, "
    "for c ∈ {0, 0.1%, 0.5%, 1%, 2%} of the admission headroom, δ_c = max((c / 1%) × `delta_headroom`, `delta_se`). "
    "FPR_c is the share of the same accepted edits with ΔT ≤ δ_c, pooled over the loops as Table 2's FPR is. At "
    "c = 1%, δ_c is Table 2's δ. Each share's 95% interval is the percentile interval of the two-stage cluster "
    "bootstrap (instances, then loops within each drawn instance) at B = 2,000, seed 20261016. The seed strings are "
    "`20261016/edit-classes/n<n>` for the classes and R23's own `20261016/fpr-slow/n<n>` for every threshold, so the "
    "threshold rows share Table 2's replicates and the 1% row is Table 2's FPR, interval included. The readings are "
    "described, never tested.")
CLASSES_TEXT = ("(a) truly improving (improving): ΔT > δ, the logged label; (b) small but clear gain (small): "
                "Z × SE < ΔT ≤ δ; (c) no detectable change (zero): −(Z × SE) ≤ ΔT ≤ Z × SE; (d) clearly worse "
                "(worse): ΔT < −(Z × SE). Z is the float 1.96, SE the logged se_dT_ll and each bound the float64 "
                "product Z × SE; (b), (c) and (d) together are the false promotions. share = Σ_loops #class ÷ "
                "Σ_loops #accepted; Σ true gain in SU = fsum over loops of (fsum of the class's dT_ll in the loop) / "
                "(σ0_ll / √n); mean per edit = Σ SU / count")
THRESHOLDS_TEXT = ("δ_c = max(m_c × delta_headroom, delta_se) from the logged fields, m_c the float literal 0.0, 0.1, "
                   "0.5, 1.0 or 2.0 for c = 0, 0.1%, 0.5%, 1% or 2% of the admission headroom; FPR_c = Σ_loops "
                   "#(ΔT ≤ δ_c) ÷ Σ_loops #accepted, pooled as Table 2 pools it; the SE term binds when delta_se > "
                   "m_c × delta_headroom (the headroom term on a tie)")
BOOTSTRAP_TEXT = ("two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops "
                  "with replacement within each drawn instance), B replicates; one weight matrix per n from the seed "
                  "string 20261016/edit-classes/n<n>, shared by the four class shares, and R23's own matrix from "
                  "20261016/fpr-slow/n<n>, shared by the five thresholds; each ratio on the replicates by "
                  "inference._ratio; a replicate whose Σ accepted is ≤ 0 is undefined, dropped and counted")
INTERVAL_TEXT = fs.INTERVAL_TEXT
SE_TEXT = fs.SE_TEXT
READINGS = (
    "Edits (Claude's reading): the edits are R23's and the gain split's, taken by their own functions "
    "(m4_fpr_slow.select and read_counts; m4_gain_split.load_loop and loop_split). So the counts equal Table 2's and "
    "the gain split's.",
    "Units (Claude's reading): gains are summed in SU, each loop's ΔT over its own σ0_ll / √n, as in the gain split. "
    "The nats sums are given beside them.",
    "δ never entered an acceptance decision (Claude's reading): greedy acceptance reads only V_ll "
    "(harness/rules.py:83-92, :144-145; harness/loopscore.py:197-204). So each threshold row relabels the same "
    "accepted edits. The rows do not say what the loops would have done under another δ, since δ also decided which "
    "proposals were rescored on the full set at once (harness/loop.py:801-802).",
    "What the SE is (Claude's reading): se_dT_ll is the scorer's paired Monte Carlo SE over the 10⁶ private inputs "
    "(PREREG.md:341, :355). \"No detectable change\" means the change is too small to resolve on those inputs, not "
    "that it is zero.",
    "Unit order (Claude's reading): within each n the loops are sorted as R23 sorts them, by (instance, namespace, "
    "draw, loop id), before resampling.",
)
DOES_NOT_SHOW = (
    "It is no test, and it changes no registered estimand. δ, E4 and Table 2 stand as registered.",
    "The classes rest on a per-edit 95% band with no correction for multiplicity. Over thousands of edits, an edit "
    "with no true change falls in (b) or (d) about 5% of the time.",
    "\"No detectable change\" is relative to the scorer's Monte Carlo error over 10⁶ inputs.",
    "The other thresholds are what-ifs on the same accepted edits. They do not say which δ is right, or what the "
    "loops would have done under another δ.",
    "The threshold rows share R23's replicates, but no difference between two rows is given an interval.",
    "It covers greedy acceptance under full-score feedback by one proposer (gpt-6-luna, D1, K = 100) on this design's "
    "SCM tasks. It says nothing about other arms, proposers or real data.",
    "Its intervals reflect resampling of these instances and loops at B = 2,000, not uncertainty about other instance "
    "families.",
)


class Refused(fs.Refused):
    """The records cannot be read as R23's accepted edits with their logged δ, the committed summaries disagree, or
    the call is not the fixed statistic. (Its messages are ASCII and name no count of edits or rate.)"""


def seed_parts(n: int) -> tuple[str, str]:
    return SEED_PART, f"n{int(n)}"


def seed_string(n: int) -> str:
    """Reading 1's ``20261016/edit-classes/n<n>``; Reading 2's is R23's ``m4_fpr_slow.seed_string``."""
    return "/".join([str(inf.SEED), *seed_parts(n)])


_finite = gs._finite


def check_fixed(K: int, B: int, z: float, c_grid, delta_floor) -> None:
    """K = 100, B = 2,000, Z = 1.96, the c grid with its multipliers and the delta-floor path are fixed constants: any
    other value refuses. ``delta_floor`` None is ``DELTA_FLOOR``."""
    if K != K_READ or B != B_FIXED or z != Z or isinstance(z, bool) or type(z) is not float:
        raise Refused(f"the statistic is fixed at K = {K_READ}, B = {B_FIXED:,} and Z = {Z} (results/decisions.md, "
                      f"2026-12-10 (early, later))")
    try:
        grid = [(c, m) for c, m in c_grid]
    except (TypeError, ValueError):
        grid = None
    if grid != [tuple(x) for x in C_GRID] or any(type(m) is not float or type(c) is not str for c, m in grid):
        raise Refused("the c grid and its multipliers are fixed at 0, 0.1, 0.5, 1 and 2 (float literals 0.0, 0.1, "
                      "0.5, 1.0 and 2.0)")
    if delta_floor is not None and Path(delta_floor).resolve() != Path(DELTA_FLOOR).resolve():
        raise Refused("the headroom term is read from the frozen delta_floor.csv at its fixed path only "
                      "(rules.DELTA_FLOOR_CSV)")


# one edit -------------------------------------------------------------------------------------------------------------
def edit_class(dT: float, se: float, dl: float, z: float = Z) -> str:
    """The class of one accepted edit (Reading 1) from its logged ΔT, SE and δ, with check 5: δ ≥ 5 × SE ≥ Z × SE and
    δ > Z × SE, and the edit in exactly one class. Each bound is the float64 product Z × SE."""
    b = z * se
    if not (dl >= rules.DELTA_SE_MULT * se >= b and dl > b):
        raise Refused("an accepted edit's delta is not above its Z x SE band (band order)")
    hits = (dT > dl, b < dT <= dl, -b <= dT <= b, dT < -b)
    if sum(hits) != 1:
        raise Refused("an accepted edit falls in no class or in two")
    return CLASSES[hits.index(True)]


def threshold(dh: float, dse: float, mult: float) -> tuple[float, str]:
    """δ_c = max(m_c × delta_headroom, delta_se) and the term that binds: "se" when delta_se > m_c × delta_headroom,
    else "headroom" (the headroom term binds on a tie, ``harness/rules.py:423``)."""
    h = mult * dh
    return max(h, dse), ("se" if dse > h else "headroom")


def frozen_term(line: dict, floor: Path | None = None) -> float:
    """The instance's frozen 1%-of-headroom term, ``rules.load_delta_headroom`` for the line's instance and card hash
    from ``DELTA_FLOOR`` (check 4). Its ``DeltaFloorMismatch`` refuses."""
    lid, iid, card = line.get("loop_id"), line.get("instance_id"), line.get("card_hash")
    if not isinstance(iid, str) or not isinstance(card, str):
        raise Refused(f"loop {lid}: its line has no instance id or card hash")
    try:
        return rules.load_delta_headroom(iid, card, DELTA_FLOOR if floor is None else Path(floor))
    except rules.DeltaFloorMismatch:
        raise Refused(f"loop {lid}: the frozen delta_floor.csv holds no headroom term for its instance and card "
                      f"(DeltaFloorMismatch)") from None


# one loop -------------------------------------------------------------------------------------------------------------
def loop_classes(line: dict, lg: ls.LoopLog, *, K: int = K_READ, z: float = Z, grid=C_GRID,
                 floor: Path | None = None) -> dict:
    """One loop's accepted edits up to the read at K in the four classes, and its counts at each threshold, with the
    gain split's checks (check 1) and checks 3 to 7 of the module docstring."""
    u = gs.loop_split(line, lg, K)  # check 1: the read, the chain, the labels, Σ ΔT, the line's counts, E2, E2_SU
    lid = u["loop_id"]
    e = next(x for x in line["reads"] if isinstance(x, dict) and x.get("K") == K)
    cs = [c for c, _ in grid]
    if C_TABLE2 not in cs:
        raise Refused("the c grid has no 1% row")
    j1 = cs.index(C_TABLE2)
    acc = [r for r in ls.upto(lg.records, K) if r["a"] > 0 and r["accepted"]]
    term = frozen_term(line, floor)
    dts: dict[str, list[float]] = {k: [] for k in CLASSES}
    below, se_binds, heads = [0] * len(grid), [0] * len(grid), set()
    for r in acc:
        dT, se, dh, dse, dl, bind = (r.get(k) for k in ("dT_ll", "se_dT_ll", "delta_headroom", "delta_se", "delta",
                                                         "delta_binding"))
        # check 3: δ as logged
        if not (_finite(se) and se >= 0):
            raise Refused(f"loop {lid}: an accepted edit's se_dT_ll is not finite and >= 0")
        if not (_finite(dh) and dh > 0):
            raise Refused(f"loop {lid}: an accepted edit's delta_headroom is not finite and > 0")
        if not (_finite(dse) and _finite(dl)):
            raise Refused(f"loop {lid}: an accepted edit's delta_se or delta is not finite")
        if rules.delta(dh, se) != {"delta_headroom": dh, "delta_se": dse, "delta": dl, "delta_binding": bind}:
            raise Refused(f"loop {lid}: an accepted edit's delta fields are not rules.delta of its headroom term "
                          f"and se_dT_ll")
        heads.add(dh)
        # check 5: the band order, one class per edit, (a) exactly when the label is true
        try:
            k = edit_class(dT, se, dl, z)
        except Refused as x:
            raise Refused(f"loop {lid}: {x}") from None
        if (k == "improving") != (r["label"] is True):
            raise Refused(f"loop {lid}: an accepted edit's class (a) and its logged label disagree")
        dts[k].append(float(dT))
        # Reading 2, with check 6 per edit: at c = 1%, δ_c and its binding term are the logged δ and delta_binding
        for j, (_, mult) in enumerate(grid):
            dc, b = threshold(dh, dse, mult)
            if j == j1 and (dc != dl or b != bind):
                raise Refused(f"loop {lid}: at c = 1% an accepted edit's delta_c or binding term is not its logged "
                              f"delta (the c = 1% identity)")
            below[j] += bool(dT <= dc)
            se_binds[j] += b == "se"
    # check 4: one headroom term per loop, the frozen one
    if len(heads) > 1:
        raise Refused(f"loop {lid}: its accepted edits' delta_headroom are not all the same")
    if heads and heads != {term}:
        raise Refused(f"loop {lid}: its accepted edits' delta_headroom is not the frozen term in delta_floor.csv")
    # check 6 per loop: the count at or below δ at c = 1% is the line's n_accepted_false and (b) + (c) + (d)
    false = sum(len(dts[k]) for k in FALSE_CLASSES)
    if not (below[j1] == e.get("n_accepted_false") == false):
        raise Refused(f"loop {lid}: at c = 1% its count at or below delta_c is not the line's n_accepted_false and "
                      f"its (b) + (c) + (d) (the c = 1% identity)")
    # check 7: the count at or below δ_c does not fall as c rises
    if any(hi < lo for lo, hi in zip(below, below[1:])):
        raise Refused(f"loop {lid}: its count at or below delta_c falls as c rises")
    su = u["su"]
    return {"loop_id": lid, "instance_id": u["instance_id"], "namespace": u["namespace"], "draw": u["draw"],
            "accepted": len(acc), "su": su, "counts": {k: len(v) for k, v in dts.items()},
            "gain_su": {k: math.fsum(v) / su for k, v in dts.items()},
            "gain_nats": {k: math.fsum(v) for k, v in dts.items()},
            "below": below, "se_binds": se_binds}


# per n ----------------------------------------------------------------------------------------------------------------
def _ratio_boot(W: np.ndarray | None, num: list, den: list, B: int) -> inf.Boot:
    if W is None:
        return inf.Boot(None, np.full(B, np.nan), undefined="drop")
    return inf._ratio(W, np.asarray(num, np.float64), np.asarray(den, np.float64))


def _share(b: inf.Boot) -> dict:
    return {"point": b.point, "ci95": inf._pair(b.interval(0.95)) if b.point is not None else [None, None],
            "se": fs.boot_se(b.reps), "undefined": b.n_undefined}


def row_at(units: list[dict], n: int, left: dict, B: int = B_FIXED, grid=C_GRID) -> dict:
    """One n's row of ``summary.json``: the four classes (one weight matrix, Reading 1's stream) and the thresholds
    (R23's matrix, ``m4_fpr_slow.seed_parts``), over the loops sorted as R23 sorts them."""
    units = sorted(units, key=lambda x: (x["instance_id"], x["namespace"], x["draw"], x["loop_id"]))
    inst = [u["instance_id"] for u in units]
    W1 = inf.stream_weights(inst, B, seed_parts(n)) if units else None
    W2 = inf.stream_weights(inst, B, fs.seed_parts(n)) if units else None
    den = [u["accepted"] for u in units]
    accepted = int(sum(den))
    classes = {}
    for k in CLASSES:
        cnt = int(sum(u["counts"][k] for u in units))
        g = math.fsum(u["gain_su"][k] for u in units)
        classes[k] = {"count": cnt, "share": _share(_ratio_boot(W1, [u["counts"][k] for u in units], den, B)),
                      "gain_su": g, "gain_nats": math.fsum(u["gain_nats"][k] for u in units),
                      "mean_gain_su_per_edit": g / cnt if cnt else None}
    thresholds = []
    for j, (c, mult) in enumerate(grid):
        sb = int(sum(u["se_binds"][j] for u in units))
        thresholds.append({"c": c, "multiplier": mult, "seed_string": fs.seed_string(n),
                           "at_or_below": int(sum(u["below"][j] for u in units)),
                           "fpr": _share(_ratio_boot(W2, [u["below"][j] for u in units], den, B)),
                           "se_binds": sb, "se_binds_share": sb / accepted if accepted else None})
    return {"n_val": n, "loops": len(units), "instances": len(set(inst)), "accepted": accepted,
            "false": int(sum(classes[k]["count"] for k in FALSE_CLASSES)), "left_out": left,
            "classes": classes, "thresholds": thresholds}


def analyse(lines: list[dict], loader, *, K: int = K_READ, B: int = B_FIXED, z: float = Z, c_grid=C_GRID,
            delta_floor: Path | None = None) -> tuple[dict, list[str]]:
    """The summary (without its cross-checks) and the raw digest lines of the loops read, from the loops.jsonl lines
    and ``loader(run_id, loop_id) -> LoopLog``."""
    check_fixed(K, B, z, c_grid, delta_floor)
    sel = fs.select(lines)
    rows, digests = [], []
    for n in fs.NS:
        units, left = [], Counter()
        for line in sel:
            if line["n_val"] != n:
                continue
            _, why = fs.read_counts(line, K)
            if why is not None:
                left[why] += 1
                continue
            lg = loader(str(line["run_id"]), str(line["loop_id"]))
            units.append(loop_classes(line, lg, K=K, z=z, grid=c_grid, floor=delta_floor))
            digests.append(f"{line['loop_id']} {gs.raw_digest(lg)}")
        rows.append(row_at(units, n, dict(sorted(left.items())), B, c_grid))
    return {"format": FORMAT, "reading": READING, "experiment": EXPERIMENT, "role": ROLE, "exploratory": True,
            "statistic": STATISTIC, "statistic_source": STATISTIC_SOURCE,
            "selection": {"setting": fs.ARM, "namespace": fs.NAMESPACE, "n_values": list(fs.NS), "K": K,
                          "as": "R23 (analysis/m4_fpr_slow.py select and read_counts); each kept loop's raw folder "
                                "read by m4_gain_split.load_loop and checked by its loop_split",
                          "accepted_edits": "[r for r in loop_summary.upto(records, 100) if r[\"a\"] > 0 and "
                                            "r[\"accepted\"]]"},
            "B": B, "seed": inf.SEED, "z": z, "c_grid": [c for c, _ in c_grid],
            "seed_strings": {str(n): seed_string(n) for n in fs.NS}, "rows": rows,
            "readings": list(READINGS), "does_not_show": list(DOES_NOT_SHOW)}, sorted(digests)


# the cross-checks (checks 2, 8 and 9) ---------------------------------------------------------------------------------
def read_committed(path: Path, role: str, *, check_git: bool = True) -> tuple[dict, dict]:
    """A committed JSON input and its input record. Absent, not tracked and unchanged against HEAD
    (``m4_fpr_slow._committed_unchanged``; skipped when ``check_git`` is False, the tests), or not a JSON object:
    refused."""
    path = Path(path)
    rel = fs._rel(path)
    if not path.is_file():
        raise Refused(f"the {role} {rel} is not in this checkout")
    raw = path.read_bytes()
    committed = fs._committed_unchanged(path)
    if check_git and committed is not True:
        raise Refused(f"the {role} {rel} is not tracked and unchanged against HEAD")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        data = None
    if not isinstance(data, dict):
        raise Refused(f"the {role} {rel} is not a readable JSON object")
    return data, {"role": role, "path": rel, "sha256": fs._sha(raw), "committed_unchanged": committed}


def raw_digest_of(digests: list[str]) -> str:
    """The gain split's raw-record digest form: sha256 of the sorted lines, joined by LF, with a final LF."""
    return fs._sha((LF.join(sorted(digests)) + LF).encode("utf-8"))


def check_raw(digest: str, loops: int, gs_meta: dict) -> dict:
    """Check 2: the records read are the gain split's (``RAW_DIGEST`` over ``RAW_LOOPS`` loops), and its committed
    meta.json records the same digest and loop count."""
    rr = gs_meta.get("raw_records") if isinstance(gs_meta, dict) else None
    if not isinstance(rr, dict):
        raise Refused("the gain split's meta.json has no raw_records")
    if digest != RAW_DIGEST or loops != RAW_LOOPS:
        raise Refused("the raw records read are not the ones the gain split read (their digest or number of loops is "
                      "not the one the module holds)")
    if rr.get("digest") != RAW_DIGEST or rr.get("loops") != RAW_LOOPS:
        raise Refused("the gain split's committed meta.json does not record the raw-record digest the module holds")
    return {"loops": loops, "digest": digest, "digest_form": DIGEST_FORM,
            "module": {"loops": RAW_LOOPS, "digest": RAW_DIGEST},
            "gain_split_meta": {"loops": rr["loops"], "digest": rr["digest"]}, "agree": True}


def _close(a, b, tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return _finite(a) and _finite(b) and abs(a - b) <= tol


def _pair_close(a, b, tol: float) -> bool:
    return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == 2 and \
        all(_close(x, y, tol) for x, y in zip(a, b))


def _theirs(data: dict, what: str) -> dict[int, dict]:
    try:
        out = {int(r["n_val"]): r for r in data["rows"]}
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{what} has no readable rows") from None
    if not all(isinstance(r, dict) for r in out.values()):
        raise Refused(f"{what} has no readable rows")
    return out


def _sub(d: dict, key: str) -> dict:
    v = d.get(key)
    return v if isinstance(v, dict) else {}


def c1_row(row: dict) -> dict:
    """A row's c = 1% threshold: δ as registered."""
    return next(t for t in row["thresholds"] if t["c"] == C_TABLE2)


def check_fpr(rows: list[dict], data: dict, source: str) -> dict:
    """Check 8 against R23's committed summary: loops and instances; the accepted total is accepted_resolved and
    accepted_unresolved is 0; (b) + (c) + (d) and the c = 1% count are its false; the c = 1% FPR point, interval ends
    and SE are its within ``FPR_TOL``."""
    theirs = _theirs(data, "R23's committed summary")
    out = []
    for r in rows:
        n = r["n_val"]
        t = theirs.get(n)
        if t is None:
            raise Refused(f"R23's committed summary has no row at n = {n:,}")
        c1, f = c1_row(r), _sub(t, "fpr")
        ok = {"loops": r["loops"] == t.get("loops"), "instances": r["instances"] == t.get("instances"),
              "accepted": r["accepted"] == t.get("accepted_resolved"),
              "accepted_unresolved": t.get("accepted_unresolved") == 0, "false": r["false"] == t.get("false"),
              "at_or_below_c1": c1["at_or_below"] == t.get("false"),
              "fpr_point": _close(c1["fpr"]["point"], f.get("point"), FPR_TOL),
              "fpr_ci95": _pair_close(c1["fpr"]["ci95"], f.get("ci95"), FPR_TOL),
              "fpr_se": _close(c1["fpr"]["se"], f.get("se"), FPR_TOL)}
        bad = [k for k, v in ok.items() if not v]
        if bad:
            raise Refused(f"at n = {n:,}, this reading's {', '.join(bad)} differ from R23's committed summary")
        out.append({"n_val": n, "loops": r["loops"], "instances": r["instances"], "accepted": r["accepted"],
                    "false": r["false"], "at_or_below_c1": c1["at_or_below"],
                    "fpr_c1": {k: c1["fpr"][k] for k in ("point", "ci95", "se")},
                    "r23": {"loops": t.get("loops"), "instances": t.get("instances"),
                            "accepted_resolved": t.get("accepted_resolved"),
                            "accepted_unresolved": t.get("accepted_unresolved"), "false": t.get("false"),
                            "fpr": {k: f.get(k) for k in ("point", "ci95", "se")}},
                    "agree": True})
    return {"source": source, "tolerance": FPR_TOL, "rows": out, "agree": True}


def check_gain(rows: list[dict], data: dict, source: str) -> dict:
    """Check 8 against the gain split's committed summary: loops, instances and left_out; the accepted total, (a) and
    (b) + (c) + (d) are its accepted, improving and false; (a)'s and (b) + (c) + (d)'s summed true gain are its
    gain_su (within ``SU_TOL``) and gain_nats (within ``NATS_TOL``)."""
    theirs = _theirs(data, "the gain split's committed summary")
    out = []
    for r in rows:
        n = r["n_val"]
        t = theirs.get(n)
        if t is None:
            raise Refused(f"the gain split's committed summary has no row at n = {n:,}")
        cl = r["classes"]
        su = {"improving": cl["improving"]["gain_su"], "false": math.fsum(cl[k]["gain_su"] for k in FALSE_CLASSES)}
        nats = {"improving": cl["improving"]["gain_nats"],
                "false": math.fsum(cl[k]["gain_nats"] for k in FALSE_CLASSES)}
        g, gn = _sub(t, "gain_su"), _sub(t, "gain_nats")
        ok = {"loops": r["loops"] == t.get("loops"), "instances": r["instances"] == t.get("instances"),
              "left_out": r["left_out"] == t.get("left_out"), "accepted": r["accepted"] == t.get("accepted"),
              "improving": cl["improving"]["count"] == t.get("improving"), "false": r["false"] == t.get("false"),
              "gain_su_improving": _close(su["improving"], g.get("improving"), SU_TOL),
              "gain_su_false": _close(su["false"], g.get("false"), SU_TOL),
              "gain_nats_improving": _close(nats["improving"], gn.get("improving"), NATS_TOL),
              "gain_nats_false": _close(nats["false"], gn.get("false"), NATS_TOL)}
        bad = [k for k, v in ok.items() if not v]
        if bad:
            raise Refused(f"at n = {n:,}, this reading's {', '.join(bad)} differ from the gain split's committed "
                          f"summary")
        out.append({"n_val": n, "loops": r["loops"], "instances": r["instances"], "left_out": r["left_out"],
                    "accepted": r["accepted"], "improving": cl["improving"]["count"], "false": r["false"],
                    "gain_su": su, "gain_nats": nats,
                    "gain_split": {"loops": t.get("loops"), "instances": t.get("instances"),
                                   "left_out": t.get("left_out"), "accepted": t.get("accepted"),
                                   "improving": t.get("improving"), "false": t.get("false"),
                                   "gain_su": {k: g.get(k) for k in ("improving", "false")},
                                   "gain_nats": {k: gn.get(k) for k in ("improving", "false")}},
                    "agree": True})
    return {"source": source, "tolerances": {"gain_su": SU_TOL, "gain_nats": NATS_TOL}, "rows": out, "agree": True}


def check_paper(rows: list[dict]) -> dict:
    """Check 9: the numbers the paper already prints (``PAPER``) at each n: accepted, false promotions, truly
    improving, and the c = 1% FPR to 4 decimals."""
    if sorted(r["n_val"] for r in rows) != sorted(PAPER):
        raise Refused("the rows are not at the n values whose numbers the paper prints")
    out = []
    for r in rows:
        n, p = r["n_val"], PAPER[r["n_val"]]
        pt = c1_row(r)["fpr"]["point"]
        here = {"accepted": r["accepted"], "false": r["false"], "improving": r["classes"]["improving"]["count"],
                "fpr_c1": None if pt is None else f"{pt:.4f}"}
        bad = [k for k in p if here.get(k) != p[k]]
        if bad:
            raise Refused(f"at n = {n:,}, this reading's {', '.join(bad)} are not the numbers the paper prints")
        out.append({"n_val": n, **here, "agree": True})
    return {"rows": out, "agree": True}


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 4) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def _left(rows: list[dict]) -> str:
    parts = [f"n = {r['n_val']:,}: " + ", ".join(f"{c} {w}" for w, c in r["left_out"].items())
             for r in rows if r["left_out"]]
    return "; ".join(parts) or "none"


def render(summary: dict, meta: dict) -> str:
    """summary.md."""
    B, rows, cc = summary["B"], summary["rows"], summary["cross_checks"]
    L = [f"# {READING}: the classes of accepted edits, and the FPR at other values of δ", "",
         f"**Role: {summary['role']}.** Claude's plan for the two arXiv reviews proposed it (part C), and the "
         f"researcher approved it on 2026-12-09. The statistic was recorded before it was first computed "
         f"({STATISTIC_SOURCE}).", "",
         f"Run `{meta['run_id']}`, from `{meta['inputs'][0]['path']}` (sha256 `{meta['inputs'][0]['sha256']}`) and "
         f"the raw records of {meta['raw_records']['loops']} loops (digest `{meta['raw_records']['digest']}`). The "
         f"loops, reads and edits are R23's; Z = {summary['z']}; B = {B:,}.", "",
         "## The statistic (verbatim)", "", f"> {STATISTIC}", "",
         f"- *Classes:* {CLASSES_TEXT}.", f"- *Thresholds:* {THRESHOLDS_TEXT}.",
         f"- *Interval:* {BOOTSTRAP_TEXT}; {INTERVAL_TEXT}.", f"- *SE:* {SE_TEXT}.", "",
         "## Reading 1: four classes of accepted edits", "",
         "| n | class | count | share | 95% interval | SE | undefined | Σ true gain, SU | Σ true gain, nats | "
         "mean true gain per edit, SU |",
         "|---:|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        for k in CLASSES:
            c, s = r["classes"][k], r["classes"][k]["share"]
            L.append(f"| {r['n_val']:,} | {CLASS_LABELS[k]} | {c['count']} | {_f(s['point'])} | {fs._ci(s['ci95'])} | "
                     f"{_f(s['se'])} | {s['undefined']} of {B:,} | {_f(c['gain_su'])} | {_f(c['gain_nats'], 6)} | "
                     f"{_f(c['mean_gain_su_per_edit'])} |")
    L += ["", "Accepted edits, false promotions ((b) + (c) + (d)), loops and instances: " + "; ".join(
        f"n = {r['n_val']:,}: {r['accepted']}, {r['false']}, {r['loops']}, {r['instances']}" for r in rows) + ".",
        f"Loops left out: {_left(rows)}.", "",
        "## Reading 2: the FPR with δ's headroom term at other shares of the headroom", "",
        "| n | c (of the headroom) | multiplier | at or below δ_c | FPR | 95% interval | SE | undefined | SE term "
        "binds | share where it binds | seed string |",
        "|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    for r in rows:
        for t in r["thresholds"]:
            fp = t["fpr"]
            L.append(f"| {r['n_val']:,} | {t['c']}% | {t['multiplier']} | {t['at_or_below']} | {_f(fp['point'])} | "
                     f"{fs._ci(fp['ci95'])} | {_f(fp['se'])} | {fp['undefined']} of {B:,} | {t['se_binds']} | "
                     f"{_f(t['se_binds_share'])} | `{t['seed_string']}` |")
    L += ["", "The c = 1% row is δ as registered: it is Table 2's FPR, interval included (R23's replicates). No "
          "difference between two rows is given an interval.", "",
          "## Cross-checks (each a refusal)", "",
          f"- *The same records:* the raw-record digest over {cc['raw_records']['loops']} loops is "
          f"`{cc['raw_records']['digest']}`; the module's constant and the gain split's committed meta.json hold the "
          f"same. Agree: yes."]
    fc, gc = cc["fpr_summary"], cc["gain_split_summary"]
    for x in fc["rows"]:
        t = x["r23"]
        L.append(f"- *Against R23* (`{fc['source']}`), n = {x['n_val']:,}: loops {x['loops']} here, {t['loops']} "
                 f"there; accepted {x['accepted']} here, {t['accepted_resolved']} resolved and "
                 f"{t['accepted_unresolved']} unresolved there; false {x['false']} here (c = 1%: "
                 f"{x['at_or_below_c1']}), {t['false']} there; FPR {_f(x['fpr_c1']['point'])} "
                 f"{fs._ci(x['fpr_c1']['ci95'])} SE {_f(x['fpr_c1']['se'])} here, {_f(t['fpr']['point'])} "
                 f"{fs._ci(t['fpr']['ci95'])} SE {_f(t['fpr']['se'])} there (within {fc['tolerance']:g}). Agree: yes.")
    for x in gc["rows"]:
        t = x["gain_split"]
        L.append(f"- *Against the gain split* (`{gc['source']}`), n = {x['n_val']:,}: accepted {x['accepted']}, "
                 f"truly improving {x['improving']}, false {x['false']} here; {t['accepted']}, {t['improving']}, "
                 f"{t['false']} there; Σ true gain in SU (a) {_f(x['gain_su']['improving'])} and (b) + (c) + (d) "
                 f"{_f(x['gain_su']['false'])} here, {_f(t['gain_su']['improving'])} and {_f(t['gain_su']['false'])} "
                 f"there; in nats {_f(x['gain_nats']['improving'], 6)} and {_f(x['gain_nats']['false'], 6)} here, "
                 f"{_f(t['gain_nats']['improving'], 6)} and {_f(t['gain_nats']['false'], 6)} there. Agree: yes.")
    for x in cc["paper_numbers"]["rows"]:
        L.append(f"- *The numbers the paper prints*, n = {x['n_val']:,}: accepted {x['accepted']}, false promotions "
                 f"{x['false']}, truly improving {x['improving']}, FPR at c = 1% {x['fpr_c1']}. Agree: yes.")
    L += ["", "## What this does not show", ""] + [f"- {x}" for x in DOES_NOT_SHOW]
    L += ["", "## Claude's readings", ""] + [f"{i}. {x}" for i, x in enumerate(READINGS, 1)]
    L += ["", "## Provenance", "",
          f"- git commit `{meta['git'].get('commit')}`, dirty (tracked) {meta['git'].get('dirty_tracked')}, "
          f"untracked code {meta['git'].get('untracked_code')}; PREREG.md sha256 `{meta['prereg']['sha256']}`.",
          *[f"- `{k}` sha256 `{v}`." for k, v in meta["code_sha256"].items()],
          *[f"- Input `{x['path']}` ({x['role']}) sha256 `{x['sha256']}`, committed unchanged: "
            f"{x['committed_unchanged']}." for x in meta["inputs"]],
          f"- Command (effective: rebuilt from the parsed arguments, defaults filled in): `{meta['command']}`.", ""]
    return LF.join(L)


def _command(run_id: str, loops: Path, raw_root: Path, out: Path, fpr: Path, gsum: Path) -> str:
    return (f"uv run python -m analysis.m4_edit_classes --run-id {run_id} --loops {fs._rel(loops)} --raw-root "
            f"{fs._rel(raw_root)} --out {fs._rel(out)} --fpr-summary {fs._rel(fpr)} --gain-split-summary "
            f"{fs._rel(gsum)}")


def run(run_id: str, loops: Path, *, raw_root: Path = RAW_ROOT, out: Path | None = None,
        fpr_summary: Path = FPR_SUMMARY, gain_split_summary: Path = GAIN_SPLIT_SUMMARY, K: int = K_READ,
        B: int = B_FIXED, z: float = Z, c_grid=C_GRID, delta_floor: Path | None = None, check_git: bool = True,
        argv: list[str] | None = None) -> dict:
    """Both readings: summary.json, summary.md and meta.json in ``out`` (default
    ``results/m4-edit-classes/<run_id>``). The gain split's meta.json is read from its summary's folder. ``check_git``
    False (the tests) skips check 8's committed test. Returns what ``main`` prints."""
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not fs.SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    check_fixed(K, B, z, c_grid, delta_floor)
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    loops, raw_root = Path(loops), Path(raw_root)
    try:
        raw = loops.read_bytes()
    except OSError as e:
        raise Refused(f"the loops file cannot be read ({type(e).__name__})") from None
    lines = fs.parse_lines(raw)
    fpr_path, gs_path = Path(fpr_summary), Path(gain_split_summary)
    fpr_data, fpr_in = read_committed(fpr_path, "fpr_summary", check_git=check_git)
    gs_data, gs_in = read_committed(gs_path, "gain_split_summary", check_git=check_git)
    gm_data, gm_in = read_committed(gs_path.parent / "meta.json", "gain_split_meta", check_git=check_git)
    s, digests = analyse(lines, lambda rid, lid: gs.load_loop(raw_root, rid, lid), K=K, B=B, z=z, c_grid=c_grid,
                         delta_floor=delta_floor)
    digest = raw_digest_of(digests)
    cc = {"raw_records": check_raw(digest, len(digests), gm_data),
          "fpr_summary": check_fpr(s["rows"], fpr_data, fpr_in["path"]),
          "gain_split_summary": check_gain(s["rows"], gs_data, gs_in["path"]),
          "paper_numbers": check_paper(s["rows"])}
    summary = {k: v for k, v in s.items() if k not in ("readings", "does_not_show")}
    summary.update(cross_checks=cc, readings=s["readings"], does_not_show=s["does_not_show"])
    floor = Path(DELTA_FLOOR)
    fb = floor.read_bytes()
    inputs = [{"role": "loops", "path": fs._rel(loops), "sha256": fs._sha(raw), "lines": len(lines),
               "committed_unchanged": fs._committed_unchanged(loops)},
              {"role": "delta_floor", "path": fs._rel(floor), "sha256": fs._sha(fb),
               "committed_unchanged": fs._committed_unchanged(floor)},
              fpr_in, gs_in, gm_in]
    code = {p: fs._sha((REPO_ROOT / p).read_bytes()) for p in CODE_FILES}
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "reading": READING, "format": FORMAT,
            "generated_by": "analysis/m4_edit_classes.py", "role": ROLE, "exploratory": True,
            "git": fs.git_record(), "prereg": {"path": "PREREG.md", "sha256": fs._sha(PREREG_PATH.read_bytes())},
            "code_sha256": code, "command": _command(run_id, loops, raw_root, out, fpr_path, gs_path),
            "command_form": fs.COMMAND_FORM,
            "argv": None if argv is None else fs.typed_args(argv, (loops, out, raw_root, fpr_path, gs_path)),
            "packages": fs._packages(), "inputs": inputs,
            "raw_records": {"root": fs._rel(raw_root), "loops": len(digests), "digest": digest,
                            "digest_form": DIGEST_FORM},
            "input_runs": sorted({str(x["run_id"]) for x in lines}),
            "settings": {"setting": fs.ARM, "namespace": fs.NAMESPACE, "n_values": list(fs.NS), "K": K, "B": B,
                         "seed": inf.SEED, "z": z, "c_grid": [{"c": c, "multiplier": m} for c, m in c_grid],
                         "delta_floor": fs._rel(floor),
                         "seed_strings": {"classes": {str(n): seed_string(n) for n in fs.NS},
                                          "thresholds": {str(n): fs.seed_string(n) for n in fs.NS}}},
            "out": fs._rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": fs._sha(sj), "summary.md": fs._sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((fs._rel(out / name), fs._sha(b)))
    return {"lines": len(lines), "loops": fs._rel(loops), "raw_loops": len(digests), "written": written}


def _say(text: str, stream) -> None:
    """One line on ``stream``; a character its encoding cannot show is escaped (a Windows pipe is cp1252), so a
    refusal naming a precedent's symbol never turns into an encoding error."""
    enc = getattr(stream, "encoding", None) or "utf-8"
    print(text.encode(enc, "backslashreplace").decode(enc), file=stream)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", type=Path, required=True, help="the committed loops.jsonl of the luna F1 grid")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT, help="default results/raw/loops")
    ap.add_argument("--out", type=Path, default=None, help="default results/m4-edit-classes/<run_id>")
    ap.add_argument("--fpr-summary", type=Path, default=FPR_SUMMARY, help="R23's committed summary.json")
    ap.add_argument("--gain-split-summary", type=Path, default=GAIN_SPLIT_SUMMARY,
                    help="the gain split's committed summary.json (its meta.json is read from the same folder)")
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        res = run(a.run_id, a.loops, raw_root=a.raw_root, out=a.out, fpr_summary=a.fpr_summary,
                  gain_split_summary=a.gain_split_summary, argv=typed)
    except fs.Refused as e:
        _say(f"refused: {e}", sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value
        _say(f"failed: {type(e).__name__}", sys.stderr)
        return 3
    _say(f"read {res['lines']} lines from {res['loops']}", sys.stdout)
    _say(f"read the raw records of {res['raw_loops']} loops", sys.stdout)
    for path, sha in res["written"]:
        _say(f"wrote {path} sha256 {sha}", sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
