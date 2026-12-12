"""G3's independent re-derivation (runbook section 1 item 3 and section 7; ``docs/g3-interface.md`` section 11).

    uv run python -m analysis.g3_rederive --run-id <id> --runlist FILE --runlist-sha256 HEX
        --real-eval FILE --real-eval-sha256 HEX --top2 FILE --top2-sha256 HEX
        --scm-eval-out DIR --scm-replicates DIR --real-eval-out DIR --real-replicates DIR
        --runner-output <g3.json> --runner-inputs <inputs.json> --h1h2-output <h1h2_g3.json>
        [--raw-root DIR] [--committed-root DIR] [--copies-root DIR]

**Who wrote it, from what.** A fresh session wrote this file from ``docs/g3-interface.md`` (sha256 ``b2a396cf…``;
its sections 15 and 16, added later, are followed as below), the runbook, PREREG and the files its brief allows
(``analysis/h1h2_check.py``'s record reader, ``tests/reference_mixed.py``, ``gates/``, ``harness/``). Its author read
none of the G3 runner's code (``analysis/g3_*.py``, ``analysis/h1h2*.py`` other than the G2 check) and none of the
frozen library the runner calls (``analysis/inference.py``, ``mixed_model.py``, ``loop_summary.py``,
``loop_replay.py``, ``post_freeze.py``, ``online_fpr.py``, ``b1_*.py``, ``vprime_*.py``, ``gated_summary.py``). Every
statistic is written here from the interface's words, so that this is a second path and not a copy. The evaluator's
export and its per-edit matched points are inputs to G3, frozen at G2, and are taken from ``gates.evaluate``
(interface 2.2, section 13 item 12).

**What it re-derives** (interface section 11), for the primary reading only: the loop rows from the raw records (3.2,
not the runner's chain), the 8 primary tests' points, bootstrap p-values and interval checks (to 1e-9), the mixed fits
against ``tests/reference_mixed.py`` (section 10's tolerances), Holm on both methods, the 17 BH members and BH. Then it
compares every field interface 5.3 lists with the runner's ``g3.json``.

**Console** (fixed lines only, in this order, nothing on stderr): ``same inputs as the runner: true|false``; one line
per test in family order, ``<name>: true|false`` (`` (mixed not re-derived)`` appended where the runner reports the
fit failed); ``holm bootstrap``, ``holm mixed``; one line per member; ``bh``; ``all agree``. Exit 0 when the last line
is true, 3 otherwise. A refusal (an input whose sha256 is not the one given, a non-standard B outside a dry run, an
output folder that exists) prints every line false. No value, count or loop id reaches the console.

**Inputs** besides the files named: the raw loop records (``--raw-root``), each run's committed ``partition.json``
(``--committed-root``, default ``results/loops``) and the copied gate result files (``--copies-root``).

**Files**, in ``results/raw/g3-rederive/<run_id>/`` (gitignored, made new, never overwritten): ``report.json`` (every
sub-check's result, a fixed reason code per false, the readings not re-derived; no value), ``errors.txt`` (exception
and warning texts, which may hold values) and ``meta.json``.

**Which line holds which sub-check** (Claude's choice: the interface names the lines, not how fields split among
them):
- a test's line: its row, name, claim, status, ``not_testable``; the bootstrap block's point, p, ``undefined_share``,
  ``multiplicity``, ``interval_check`` and ``point_ok``; the mixed fit (point and se within section 10's tolerances,
  df exactly) with its ``multiplicity`` and ``condition_point``; its compared ``extra`` fields; for H1's slope, H2's
  share and the TPE contrast, the H1/H2 file's primary replicate array element by element (to 1e-9); and the test's
  own internal checks (H3's per-loop mean against the export, H4's counts and resamples against the export, the
  rebuilt table's edit sets, the top 2's export fingerprint);
- ``holm bootstrap``: per test the bootstrap run's ``p_holm``, ``rank``, ``step_alpha``, ``interval_level``,
  ``interval``, ``holm_stopped``, ``rejected``, ``passed``, and the family's order;
- ``holm mixed``: per test the mixed run's ``rank``, ``step_alpha``, ``interval_level``, ``interval_check``,
  ``holm_stopped``, ``rejected``, ``point_ok``, ``passed`` (``p``, ``p_holm`` and the interval ends are not compared,
  interface section 11), and the family's order;
- a member's line: its row, name, claim, p, ``point_ok``, the evidence's point, ``ci95``, ``ci90`` and
  ``undefined_share``, its counts, and its seed label against interface section 9;
- ``bh``: per member ``p_bh``, ``rejected``, ``passed``, and ``members_order``.

**Where sections 2-11 left a point open**, this file follows the interface's section 15, "Clarifications
(2026-11-26)" (merged with PR #235; interface sha256 ``e3a3e5e4…``): ``inputs.json``'s keys and what "same inputs"
compares (15.1 item 1), where each B comes from (item 2), the claim's five keys (3), ranks from 0 (4), a row's
``not_testable`` as a list of methods (5), H3's ``extra.mixed.chosen`` (6), each member's counts (7), a Boot without a
point (8), intervals as lists (9), the export fingerprint (10), the table rebuilt from records under the amended PREREG
(11), the copies' root (12), H1's diagnostics (13), a selection's count (14, with ``partition.json`` under
``--committed-root``), member 2's usable read (15), index 0 (16), a not-testable H3 mixed side's multiplicity (17),
the dry run's paths (18), a selection's other keys (19) and H4's two points (20).

**Section 16**, "Clarification (2026-11-27)" (interface sha256 ``cdb28369…``, the one ``INTERFACE_SHA256`` holds, with
sections 15 and 16): for members m12-m17 only, the online FPR contrast's full-sample point and every replicate are
rounded with ``numpy.round(x, 12) + 0.0`` (``r12z``; NaN stays NaN, a missing point stays missing) before the p-value,
the 90% and 95% intervals, the undefined count and share, and BH are computed from them (``fpr_rounded``, applied in
``compute_member`` after ``online_fpr`` returns; ``online_fpr`` itself is unchanged). Every other test and member, and
section 11's 1e-9 comparison, are as before.

**This file's own choices** (none changes a statistic; each is in the hand-over report):
1. Which line holds which sub-check (above).
2. The two refusals of 15.1 item 15 inside ``h1_logk`` are read as: two loops in one (namespace, instance, draw, n)
   cell stop (``read_selection`` already refuses them); "loops of two settings" is not checked here, since no text
   says which spec fields make a setting, and the ``k300`` selection fixes namespace, arm, disclosure, K and proposer.
3. ``sd_draw`` null in H1's diagnostics (15.1 item 13: no draw term) leaves the draw intercept out of the reference
   model, as an SD at its boundary does.
4. In a dry run (both run ids start ``dry-``), "same inputs" also checks 15.1 item 2's A11 rule: the members' B is the
   smaller of the runner's B and 2,000, and both exports' B equal the runner's B.
5. ``seed_labels`` in ``inputs.json`` is compared as the object ``{"m04": "g3-m04", ...}`` that ``g3.json`` writes
   (confirmed by the main session's review, 2026-11-26: interface 5.3's form, in both files).
6. 15.1 item 11's "frozen settings of the export's recorded PREREG version" (B7's, in a file this author may not
   read) are taken as ``gates.evaluate.EvalSettings`` defaults in the export's seed namespace, checked equal to the
   index's settings on every field but the four that do not enter the table; the gate settings are
   ``gates.scores.GateSettings`` defaults, checked equal to the export meta's.
7. An SD the module holds flat (``held_flat``) and not at its boundary stays in the reference model and in its
   Nelder-Mead runs (section 10 drops only boundary SDs), and b's SE comes from the Hessian with that SD's row and
   column removed, i.e. conditional on it, with the positive-definite test on the remaining block only (PREREG's "the
   Hessian condition applies to the other parameters, so b's SE is conditional on the held SDs"; the main session's
   review, 2026-11-26, point 1).
8. Every ``bootstrap.replicates`` array in every reading of the H1/H2 file must have the runner's B (15.1 item 2).
9. A run's committed ``partition.json`` is ``<committed-root>/<run>/partition.json`` and its ``loops`` key lists the
   loop ids, as ``harness/runner.py`` writes it.
10. A failure on a test's mixed side (its fit, or the table rebuild it needs) marks only that side not computed: that
    test's line and ``holm mixed`` get a false ``not_computed`` sub-check, every test's ``status`` too (it needs both
    Holm runs), and the bootstrap Holm run is still made and compared (the review's point 2).
11. Report-only codes, never part of a line (the review's points 4 and 6): ``report.json``'s ``h1_reference`` says
    which start gave H1's kept optimum (``module_start`` or ``fixed_start``) and whether the fixed start ended with an
    SD on its plateau, read by PREREG's flat-row rule (some ln-SD row of the −ln L Hessian at its end below
    ``FLAT_CURV`` = 0.01 in absolute value; Claude's reading for this report); a false ``holm mixed`` sub-check gets
    the reason ``differs_within_fit_tolerance`` when this file's Holm on the runner's reported mixed points, SEs and
    df reproduces every Holm field the runner wrote.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"  # one thread for the numeric libraries, set before numpy loads (interface section 1)

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import zlib  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Sequence  # noqa: E402

import numpy as np  # noqa: E402
from scipy import optimize, stats  # noqa: E402

from analysis import h1h2_check as g2  # noqa: E402  (the G2 check's record reader, which the brief allows)
from bottomless.seeds import REPO_ROOT  # noqa: E402

INTERFACE_SHA256 = "cdb28369461a0d86efcf2a584a485c4b67998a7da468e4f9390c757aa8bc6974"  # with sections 15 and 16
PREREG_AMENDED = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"  # 15.1 items 1 and 11
SEED = 20261016
ALPHA, BH_Q = 0.05, 0.1
TOL = 1e-9  # "to 1e-9" (approved)
B_PRIMARY, B_MEMBERS = 20_000, 2_000  # interface section 1
LIN_ABS, LIN_REL, LIN_SE_REL = 1e-5, 1e-4, 1e-3  # section 10, the linear models
H1_B_ABS, H1_SE_REL = 1e-3, 0.05  # section 10, H1's log-link model
H1_POINTS = 201  # grid points per dimension (section 10)
HESS_STEP = 1e-4
FLAT_CURV = 0.01  # PREREG's flat-row rule; here only for the report's plateau code (own choice 11)
NM_OPTIONS = {"xatol": 1e-7, "fatol": 1e-9, "maxiter": 20000, "maxfev": 20000}  # loglink_fit_grid's options

FAMILY = ("h1_slope", "h2_share", "tpe_contrast", "h3_n200", "h3_n2000plus", "f0_f1", "tau", "h4_cut")
MEMBERS = tuple(f"m{i:02d}" for i in range(1, 18))
SEED_LABELS = {m: f"g3-{m}" for m in ("m04", "m08", "m09", "m10", "m11", "m12", "m13", "m14", "m15", "m16", "m17")}
READ_K = 100
LOGK_KS = (10, 30, 100, 300)
REFERENCE_GATE = "effect_size_k1"
H3_N200 = ("split_validation", "fresh_seed")
H3_POOLED = ("split_validation", "train_cv", "fresh_seed", "thresholdout", "reuse_sign", "bonferroni_mcnemar",
             "llm_judge", "fresh_agent_recovery", "occam_B32")
TAU_GATES = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar", "llm_judge")
OCCAM_PAIR = ("occam_B32", "fresh_seed")
FULL_SCORING = ("all", "near_delta", "accepted_or_near_delta")
INDEX0_KINDS = ("starter", "c2-base")  # harness/records.py:499

FORMAT_RUNLIST = "bottomless-g3-runlist-v1"
FORMAT_REAL_EVAL = "bottomless-g3-real-eval-v1"
FORMAT_G3 = "bottomless-g3-results-v1"
FORMAT_H1H2 = "bottomless-g3-h1h2-v1"
FORMAT_REPORT = "bottomless-g3-rederive-report-v1"

LINE_SAME = "same inputs as the runner"
LINE_HOLM_BOOT, LINE_HOLM_MIXED, LINE_BH, LINE_ALL = "holm bootstrap", "holm mixed", "bh", "all agree"
LINES = (LINE_SAME, *FAMILY, LINE_HOLM_BOOT, LINE_HOLM_MIXED, *MEMBERS, LINE_BH, LINE_ALL)
MIXED_SUFFIX = " (mixed not re-derived)"
EXIT_TRUE, EXIT_FALSE = 0, 3

# fixed reason codes (report.json): none carries a value
R_DIFFERS, R_ABSENT_RUNNER, R_ABSENT_HERE = "differs", "absent_in_runner", "absent_in_rederivation"
R_TOLERANCE, R_NOT_COMPUTED, R_CHECK = "outside_tolerance", "not_computed", "check_failed"
R_OUTPUT = "output_while_computing"
R_WITHIN_FIT = "differs_within_fit_tolerance"  # report-only (own choice 11)
NOT_REDERIVED_ALWAYS = ("the sensitivity readings", "E1 and E1 adjusted", "the per-n readings", "h4_routes_agree",
                        "a mixed fit the runner reports failed", "the evaluator's export and per-edit matched points",
                        "the mixed Holm run's p, p_holm and interval ends (compared only through its checks, ranks "
                        "and booleans)",
                        "the mixed points and SEs beyond section 10's tolerances")
H1_REFERENCE_TEXT = ("H1's reference fit confirms the module's optimum as a local optimum of an independently coded "
                     "likelihood, and its SE, conditional on the module's boundary holds (b's SE also on its flat "
                     "holds); it does not confirm global optimality or the module's boundary holds")
H1H2_TESTS = ("h1_slope", "h2_share", "tpe_contrast")  # the H1/H2 file's primary tests (interface 4.4)


class G3Error(Exception):
    """The inputs cannot be read as the interface states: the affected lines are false. Its text goes to errors.txt
    only (it may name loops or values)."""


class Refused(G3Error):
    """Refused before any statistic: every line is false. ``code`` is a fixed reason code."""

    def __init__(self, code: str, text: str = ""):
        super().__init__(text or code)
        self.code = code


class Unusable(G3Error):
    """A read with no value: T_K or σ0 unknown (member 2 leaves such a loop out; elsewhere it stops)."""


# ======================================================================================================== draws
def generator(parts: Sequence) -> np.random.Generator:
    """Interface 6.1: ``default_rng(SeedSequence([20261016, crc32(str(p_1)), ...]))``."""
    return np.random.default_rng(np.random.SeedSequence([SEED, *(zlib.crc32(str(p).encode("utf-8"))
                                                                for p in parts)]))


def seed_string(parts: Sequence) -> str:
    return "/".join([str(SEED), *(str(p) for p in parts)])


def multiplicities(unit_instances: Sequence, B: int, gen: np.random.Generator) -> np.ndarray:
    """Interface 6.2: the (B, U) two-stage multiplicities. Groups of units by instance label, in the order of the
    label's first appearance; per replicate, ``gen.integers(0, I, I)`` picks the groups (none with one group), then per
    drawn group of size s ``gen.integers(0, s, s)`` picks its units."""
    groups: dict = {}
    for j, lab in enumerate(unit_instances):
        groups.setdefault(lab, []).append(j)
    G = [np.asarray(v, np.int64) for v in groups.values()]
    W = np.zeros((int(B), len(unit_instances)), np.float64)
    if not G:
        return W
    for b in range(int(B)):
        drawn = G if len(G) == 1 else [G[k] for k in gen.integers(0, len(G), len(G))]
        for g in drawn:
            np.add.at(W[b], g[gen.integers(0, g.size, g.size)], 1.0)
    return W


def cell_units(keys: Sequence, instances: Sequence) -> tuple[np.ndarray, list]:
    """Interface 6.3, by cell: units numbered in order of first appearance of their key; each unit's instance is its
    first row's. Returns each row's unit index and the units' instances."""
    at: dict = {}
    unit_of, unit_inst = [], []
    for k, inst in zip(keys, instances):
        if k not in at:
            at[k] = len(unit_inst)
            unit_inst.append(inst)
        unit_of.append(at[k])
    return np.asarray(unit_of, np.int64), unit_inst


def wmean(W: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Interface 6.3: Σ w v / Σ w per replicate, NaN when Σ w = 0."""
    v = np.asarray(v, np.float64)
    s = W.sum(axis=1)
    num = W @ v
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, num / np.where(s > 0, s, 1.0), np.nan)


def boot_mean(values: Sequence[float], keys: Sequence, instances: Sequence, B: int, parts: Sequence
              ) -> tuple[float | None, np.ndarray]:
    """A mean's point and replicates with the given units (keys: one per value; a key per row is "by loop")."""
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return None, np.full(int(B), np.nan)
    unit_of, unit_inst = cell_units(keys, instances)
    W = multiplicities(unit_inst, B, generator(parts))[:, unit_of]
    return float(np.mean(v)), wmean(W, v)


# ===================================================================================================== evidence
@dataclass(frozen=True)
class Claim:
    kind: str  # band, at_least, at_most, nonzero
    lo: float | None = None
    hi: float | None = None
    point_at_least: float | None = None
    side: str | None = None  # "positive" for H4's cut only; null otherwise (a nonzero claim is then two-sided)

    def to_json(self) -> dict:
        return {"kind": self.kind, "lo": self.lo, "hi": self.hi, "point_at_least": self.point_at_least,
                "side": self.side}


def band(lo: float, hi: float) -> Claim:
    return Claim("band", lo=float(lo), hi=float(hi))


def at_least(x: float) -> Claim:
    return Claim("at_least", lo=float(x))


def at_most(x: float) -> Claim:
    return Claim("at_most", hi=float(x))


def nonzero(point_at_least: float | None = None, side: str | None = None) -> Claim:
    return Claim("nonzero", point_at_least=None if point_at_least is None else float(point_at_least), side=side)


@dataclass
class Evidence:
    method: str  # "boot", "wald", "failed", "not_testable"
    point: float | None = None
    reps: np.ndarray | None = None
    se: float | None = None
    df: float | None = None
    multiplicity: int = 1
    condition_point: float | None = None
    why: str | None = None


def _pt(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def Boot(point, reps, multiplicity: int = 1, condition_point: float | None = None) -> Evidence:
    r = np.asarray(reps, np.float64).copy()
    r[~np.isfinite(r)] = np.nan
    return Evidence("boot", point=_pt(point), reps=r, multiplicity=multiplicity, condition_point=condition_point)


def Wald(point, se, df, multiplicity: int = 1, condition_point: float | None = None) -> Evidence:
    return Evidence("wald", point=_pt(point), se=float(se), df=float(df), multiplicity=multiplicity,
                    condition_point=condition_point)


def MixedFailed(why: str) -> Evidence:
    return Evidence("failed", why=why)


def NotTestable(why: str) -> Evidence:
    return Evidence("not_testable", why=why)


def p_greater(ev: Evidence, x: float) -> float:
    if ev.method == "boot":
        r = ev.reps
        nan = np.isnan(r)
        return min(1.0, (1 + int((r[~nan] <= x).sum()) + int(nan.sum())) / (r.size + 1))
    if ev.method == "wald" and ev.point is not None:
        return float(1.0 - stats.t.cdf((ev.point - x) / ev.se, ev.df))
    return 1.0


def p_less(ev: Evidence, x: float) -> float:
    if ev.method == "boot":
        r = ev.reps
        nan = np.isnan(r)
        return min(1.0, (1 + int((r[~nan] >= x).sum()) + int(nan.sum())) / (r.size + 1))
    if ev.method == "wald" and ev.point is not None:
        return float(stats.t.cdf((ev.point - x) / ev.se, ev.df))
    return 1.0


def p_single(ev: Evidence, c: Claim) -> float:
    """Interface 6.6; 1 without a point (6.4)."""
    if ev.point is None:
        return 1.0
    if c.kind == "band":
        return max(p_greater(ev, c.lo), p_less(ev, c.hi))
    if c.kind == "at_least":
        return p_greater(ev, c.lo)
    if c.kind == "at_most":
        return p_less(ev, c.hi)
    if c.kind == "nonzero":
        if c.side == "positive":
            return min(1.0, 2 * p_greater(ev, 0.0))
        return min(1.0, 2 * min(p_greater(ev, 0.0), p_less(ev, 0.0)))
    raise ValueError(f"unknown claim kind {c.kind!r}")


def p_value(ev: Evidence, c: Claim) -> float:
    ps = p_single(ev, c)
    return ps if ev.multiplicity == 1 else min(1.0, ev.multiplicity * ps)


def check_level(c: Claim, alpha: float, m: int) -> float:
    return 1 - alpha / m if c.kind == "nonzero" else 1 - 2 * alpha / m


def quantile_sorted(s: np.ndarray, q: float) -> float:
    """Interface 6.4's linear quantile on sorted values that may hold ±inf."""
    n = s.size
    h = (n - 1) * q
    i = int(math.floor(h))
    f = h - i
    if i >= n - 1:
        return float(s[n - 1])
    a, b = float(s[i]), float(s[i + 1])
    if f == 0 or a == b:
        return a
    if math.isinf(a):
        return a
    if math.isinf(b):
        return b
    return a + f * (b - a)


def interval(ev: Evidence, level: float) -> tuple[float, float]:
    """Interface 6.4-6.5: the interval at ``level`` (±inf for an unbounded end)."""
    if ev.method == "boot":
        r = ev.reps
        if r.size == 0:
            return -math.inf, math.inf
        q = (1 - level) / 2
        lo = quantile_sorted(np.sort(np.where(np.isnan(r), -np.inf, r)), q)
        hi = quantile_sorted(np.sort(np.where(np.isnan(r), np.inf, r)), 1 - q)
        return lo, hi
    if ev.method == "wald" and ev.point is not None:
        c = float(stats.t.ppf(1 - (1 - level) / 2, ev.df))
        return ev.point - c * ev.se, ev.point + c * ev.se
    return -math.inf, math.inf


def interval_check(ev: Evidence, c: Claim, alpha: float) -> bool:
    """Interface 6.6's check at α with strict inequalities; false without a point (it never rejects)."""
    if ev.point is None:
        return False
    lo, hi = interval(ev, check_level(c, alpha, ev.multiplicity))
    if c.kind == "band":
        return c.lo < lo and hi < c.hi
    if c.kind == "at_least":
        return c.lo < lo
    if c.kind == "at_most":
        return hi < c.hi
    if c.side == "positive":
        return lo > 0
    return lo > 0 or hi < 0


def point_ok(ev: Evidence, c: Claim) -> bool:
    if ev.point is None:
        return False
    if c.point_at_least is None:
        return True
    v = ev.condition_point if ev.condition_point is not None else ev.point
    return v >= c.point_at_least


def ends(lo: float, hi: float) -> list:
    return [None if not math.isfinite(lo) else float(lo), None if not math.isfinite(hi) else float(hi)]


def summary(ev: Evidence, c: Claim) -> dict:
    """The evidence's summary as 5.3 lists its fields (the compared ones written only where 5.3 says)."""
    out = {"point": ev.point, "ci95": ends(*interval(ev, 0.95)), "ci90": ends(*interval(ev, 0.90)),
           "p": p_value(ev, c), "met_unadjusted": interval_check(ev, c, ALPHA)}
    if ev.method == "boot":
        B, U = int(ev.reps.size), int(np.isnan(ev.reps).sum())
        out.update(B=B, undefined=U, undefined_share=None if B == 0 else U / B, undefined_rule="against")
    if ev.method == "wald":
        out.update(se=ev.se, df=ev.df)
    if ev.condition_point is not None:
        out["condition_point"] = ev.condition_point
    if ev.multiplicity != 1:
        out.update(multiplicity=ev.multiplicity, p_single=p_single(ev, c))
    if ev.method == "failed":
        out["failed"] = ev.why
    if ev.method == "not_testable":
        out["not_testable"] = ev.why
    return out


def holm(evs: Sequence[Evidence], claims: Sequence[Claim], alpha: float = ALPHA) -> list[dict]:
    """Interface 6.7: one Holm run; rows in the family's order."""
    m = len(evs)
    ps = [p_value(e, c) for e, c in zip(evs, claims)]
    order = sorted(range(m), key=lambda i: ps[i])  # stable: equal p keep the family's order
    rows: list = [None] * m
    run_max, stopped = 0.0, False
    for j, i in enumerate(order):
        a_j = alpha / (m - j)
        run_max = max(run_max, min(1.0, (m - j) * ps[i]))
        level = check_level(claims[i], a_j, evs[i].multiplicity)
        chk = interval_check(evs[i], claims[i], a_j)
        ok = point_ok(evs[i], claims[i])
        rej = (not stopped) and chk
        rows[i] = {"p": ps[i], "p_holm": run_max, "rank": j, "step_alpha": a_j, "interval_level": level,
                   "interval": ends(*interval(evs[i], level)), "interval_check": chk, "holm_stopped": stopped,
                   "rejected": rej, "point_ok": ok, "passed": rej and ok}
        if not rej:
            stopped = True
    return rows


def no_point(ev: Evidence | None) -> bool:
    return ev is not None and ev.point is None and ev.method != "failed"


def status(boot: Evidence, mixed: Evidence | None, brow: dict, mrow: dict | None) -> str:
    """Interface 6.7's status, in its order of precedence (``mixed`` None: τ)."""
    if no_point(boot) or no_point(mixed):
        return "not supported (not testable)"
    if mixed is None:
        return "supported (bootstrap only)" if brow["passed"] else "not supported (bootstrap only)"
    if mixed.method == "failed":
        return "not supported (mixed model failed)"
    bp, mp = brow["passed"], mrow["passed"]
    if bp and mp:
        return "supported"
    if bp != mp:
        other = mrow if bp else brow
        if other["holm_stopped"] and other["interval_check"] and other["point_ok"]:
            return ("not supported (Holm stopped in the mixed-model run)" if bp else
                    "not supported (Holm stopped in the bootstrap run)")
        return "not supported (methods disagree)"
    return "not supported"


def bh(ps: Sequence[float], oks: Sequence[bool], q: float = BH_Q) -> list[dict]:
    """Interface 6.8."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    pbh: list = [None] * m
    run_min = 1.0
    for j in range(m - 1, -1, -1):
        i = order[j]
        run_min = min(run_min, min(1.0, m * ps[i] / (j + 1)))
        pbh[i] = run_min
    return [{"p_bh": pbh[i], "rejected": pbh[i] <= q, "passed": bool(pbh[i] <= q and oks[i])} for i in range(m)]


def r12(x):
    """B4's rounding: ``numpy.round(x, 12)``; NaN stays NaN, a missing value stays missing (interface 6.9)."""
    if x is None:
        return None
    if np.isscalar(x):
        return float(np.round(float(x), 12))
    return np.round(np.asarray(x, np.float64), 12)


def r12z(x):
    """Interface section 16's rounding: ``numpy.round(x, 12) + 0.0`` (6.9's rounding, −0.0 made 0.0); NaN stays
    NaN, a missing value stays missing."""
    if x is None:
        return None
    if np.isscalar(x):
        return float(np.round(float(x), 12) + 0.0)
    return np.round(np.asarray(x, np.float64), 12) + 0.0


def fpr_rounded(ev: Evidence) -> Evidence:
    """Interface section 16, members 12-17 only: the online FPR contrast's evidence rebuilt from its rounded
    full-sample point and replicates (``r12z``), so that the p-value, the 90% and 95% intervals, the undefined count
    and share, and BH are all computed from the rounded values; ties are exact equality of the rounded values, and an
    undefined replicate stays NaN and counts against the claim, as before."""
    if ev.method != "boot":
        raise G3Error("an online FPR member's evidence is not a bootstrap")
    return Boot(r12z(ev.point), r12z(ev.reps), multiplicity=ev.multiplicity, condition_point=ev.condition_point)


# ======================================================================================================== loops
def _fin(x) -> float | None:
    if type(x) in (int, float) and math.isfinite(x):
        return float(x)
    return None


def _is_int(x) -> bool:
    return type(x) is int


@dataclass(frozen=True)
class Row:
    """One loop read at K (interface 3.2)."""
    loop: str
    run: str
    namespace: str
    instance: str
    draw: int
    n: int
    V0: float
    VK: float
    T0: float
    TK: float
    sigma0: float
    truncated: bool

    @property
    def su(self) -> float:
        return self.sigma0 / math.sqrt(self.n)

    @property
    def vgain(self) -> float:
        return self.V0 - self.VK

    @property
    def tgain(self) -> float:
        return self.T0 - self.TK

    @property
    def O(self) -> float:  # noqa: E743
        return self.vgain - self.tgain

    @property
    def vgain_SU(self) -> float:
        return self.vgain / self.su

    @property
    def tgain_SU(self) -> float:
        return self.tgain / self.su

    @property
    def O_SU(self) -> float:
        return self.O / self.su

    @property
    def share(self) -> float:
        return 0.5 * self.vgain_SU - self.tgain_SU

    @property
    def cell(self) -> tuple:
        return (self.namespace, self.instance, self.draw)

    @property
    def cell4(self) -> tuple:
        return (self.namespace, self.instance, self.draw, self.n)


def row_order(namespace, instance, draw, n) -> tuple:
    """Interface 3.3's sort key."""
    return (str(namespace), str(instance), int(draw), int(n))


def sort_rows(rows: Sequence[Row]) -> list[Row]:
    return sorted(rows, key=lambda r: row_order(r.namespace, r.instance, r.draw, r.n))


@dataclass
class Loop:
    """One done loop's records, checked (interface 3.2; G2's reader's checks)."""
    run: str
    folder: Path
    spec: dict
    info: dict
    recs: list

    @property
    def key(self) -> str:
        return f"{self.run}/{self.folder.name}"

    @property
    def order(self) -> tuple:
        s = self.spec
        return row_order(s["namespace"], s["instance_id"], s["draw"], s["n_val"])

    @property
    def cell4(self) -> tuple:
        s = self.spec
        return (s["namespace"], s["instance_id"], s["draw"], s["n_val"])


def walk(recs: list, where: str) -> None:
    """The record sequence as the harness writes it (G2's ``walk``, with index 0 of either kind of
    ``INDEX0_KINDS``)."""
    if not recs:
        raise G3Error(f"{where}: no committed records")
    for i, r in enumerate(recs):
        if not _is_int(r.get("a")) or r["a"] != i:
            raise G3Error(f"{where}: attempt indices are not 0, 1, 2, ...")
        if not _is_int(r.get("k")):
            raise G3Error(f"{where}: a{i} has no counting index")
    r0 = recs[0]
    if not (r0.get("proposer_kind") in INDEX0_KINDS and r0.get("status") == "valid" and r0.get("accepted") is True
            and r0.get("parent_attempt") is None and r0.get("incumbent_after") == 0 and r0["k"] == 0):
        raise G3Error(f"{where}: index 0 is not the starting incumbent")
    inc = 0
    for prev, r in zip(recs, recs[1:]):
        a = r["a"]
        if not 0 <= r["k"] - prev["k"] <= 1:
            raise G3Error(f"{where}: a{a}'s counting index does not follow a{a - 1}'s")
        if r.get("parent_attempt") != inc:
            raise G3Error(f"{where}: a{a}'s parent is not the incumbent at its proposal")
        acc = r.get("accepted")
        if acc is True:
            if r.get("status") != "valid" or r.get("incumbent_after") != a:
                raise G3Error(f"{where}: a{a} is accepted but not a valid new incumbent")
            inc = a
        elif acc is False:
            if r.get("incumbent_after") != inc:
                raise G3Error(f"{where}: a{a} is not accepted but moves the incumbent")
        else:
            raise G3Error(f"{where}: a{a}'s accepted flag is not a boolean")


def load_loop(run: str, folder: Path) -> Loop:
    folder = Path(folder)
    where = f"{run}/{folder.name}"
    spec = g2._read_json(folder / "spec.json")
    g2.check_K_rule(spec.get("truncated_K_rule"), where)
    info = g2._read_json(folder / "loop.json")
    recs = g2.read_committed_jsonl(folder / "proposals.jsonl")
    if info.get("done") is not True:
        raise G3Error(f"{where}: not done")
    reason = info.get("exit_reason")
    if reason not in ("done", "truncated") or info.get("truncated") is not (reason == "truncated"):
        raise G3Error(f"{where}: loop.json's exit is not done or truncated")
    walk(recs, where)
    for r in recs:
        if r.get("loop_id") != folder.name or r.get("n_val") != spec.get("n_val"):
            raise G3Error(f"{where}: a{r['a']} is not this loop's record")
    if info.get("K_reached") != recs[-1]["k"] or info.get("final_incumbent") != recs[-1]["incumbent_after"]:
        raise G3Error(f"{where}: loop.json does not match the records")
    if reason == "done" and (not _is_int(spec.get("K")) or recs[-1]["k"] < spec["K"]):
        raise G3Error(f"{where}: loop.json says done below K")
    T0 = recs[0].get("T_ll")
    if info.get("T_0") is not None and info["T_0"] != T0:
        raise G3Error(f"{where}: loop.json's T_0 is not index 0's T_ll")
    if spec.get("full_scoring") not in FULL_SCORING:
        raise G3Error(f"{where}: unknown full_scoring")
    iid, draw, n = spec.get("instance_id"), spec.get("draw"), spec.get("n_val")
    if not isinstance(iid, str) or not _is_int(draw) or not _is_int(n) or n <= 0 \
            or not isinstance(spec.get("namespace"), str):
        raise G3Error(f"{where}: the spec's namespace, instance, draw or n is malformed")
    return Loop(run, folder, spec, info, recs)


def incumbent_at(lp: Loop, K: int) -> tuple[int, bool]:
    """The incumbent after K units of the counting index (carry-forward when the loop stopped below K: flagged
    truncated)."""
    recs = lp.recs
    if K <= recs[-1]["k"]:
        return [r for r in recs if r["k"] <= K][-1]["incumbent_after"], False
    if lp.info.get("exit_reason") != "truncated":  # no read at K: member 2 leaves the loop out, all else stops
        raise Unusable(f"{lp.key}: k reached is below K and the loop did not end truncated")
    return recs[-1]["incumbent_after"], True


def full_set_T(lp: Loop, inc: int) -> float:
    """T_K on the full private set (interface 3.2; PREREG :715)."""
    recs = lp.recs
    T0 = _fin(recs[0].get("T_ll"))
    if T0 is None:
        raise Unusable(f"{lp.key}: index 0 has no T_ll")
    if lp.spec["full_scoring"] == "all":
        if inc == 0:
            return T0
        v = _fin(recs[inc].get("T_ll"))
        if v is None:
            raise Unusable(f"{lp.key}: a{inc} has no T_ll")
        return v
    chain, a = [], inc
    while a != 0:
        r = recs[a]
        if r.get("accepted") is not True or not _is_int(r.get("parent_attempt")) or not 0 <= r["parent_attempt"] < a:
            raise G3Error(f"{lp.key}: the incumbent chain breaks at a{a}")
        chain.append(r)
        a = r["parent_attempt"]
    T, full_rows = T0, recs[0].get("T_rows")
    for r in reversed(chain):
        d = _fin(r.get("dT_full"))
        if d is None:
            raise Unusable(f"{lp.key}: a{r['a']} has no dT_full")
        T = T - d
        if full_rows is not None and r.get("T_rows") == full_rows and r.get("T_ll") is not None:
            t = _fin(r["T_ll"])
            if t is None or abs(t - T) > 1e-10:
                raise G3Error(f"{lp.key}: a{r['a']}'s full-set T_ll disagrees with its chained T")
    return T


def read_row(lp: Loop, K: int) -> Row:
    inc, trunc = incumbent_at(lp, K)
    recs, s = lp.recs, lp.spec
    V0, VK = _fin(recs[0].get("V_ll")), _fin(recs[inc].get("V_ll"))
    if V0 is None or VK is None:
        raise Unusable(f"{lp.key}: a V_ll is missing")
    T0 = _fin(recs[0].get("T_ll"))
    if T0 is None:
        raise Unusable(f"{lp.key}: index 0 has no T_ll")
    sigma0 = _fin(lp.info.get("sigma0_ll"))
    if sigma0 is None or sigma0 <= 0:
        raise Unusable(f"{lp.key}: no positive sigma0_ll")
    return Row(loop=lp.folder.name, run=lp.run, namespace=s["namespace"], instance=s["instance_id"], draw=s["draw"],
               n=s["n_val"], V0=V0, VK=VK, T0=T0, TK=full_set_T(lp, inc), sigma0=sigma0, truncated=trunc)


def online_counts(lp: Loop, K: int = READ_K) -> dict:
    """Interface 8: a loop's accepted edits by the read at K and its online FPR."""
    recs = sorted(lp.recs, key=lambda r: r["a"])
    if not recs or recs[0]["a"] != 0:
        raise G3Error(f"{lp.key}: the records do not start at a = 0")
    made = [r for r in recs if r["k"] <= K] if K <= recs[-1]["k"] else recs
    acc = [r for r in made if r["a"] > 0 and r.get("status") == "valid" and r.get("accepted") is True]
    resolved = [r for r in acc if r.get("label_status") == "resolved" and isinstance(r.get("label"), bool)]
    false = [r for r in resolved if r["label"] is False]
    return {"n_accepted": len(acc), "n_resolved": len(resolved), "n_false": len(false),
            "fpr": len(false) / len(resolved) if resolved else None}


def _same(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def canonical(obj) -> bytes:
    """15.1 item 10's canonical JSON: keys sorted at every level, separators ``,`` and ``:``, ``ensure_ascii`` false,
    UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def spec_matches(sel: dict, spec: dict) -> bool:
    """Interface 2.1's mapping on one spec.json, ``spec_fields`` apart (15.1 item 14 step 3); never raises. A
    ``proposer`` key absent or null constrains nothing (15.2 item 19)."""
    try:
        for key, f in (("namespace", "namespace"), ("arm", "arm"), ("disclosure", "disclosure"), ("K", "K")):
            v = sel.get(key)
            if v is not None and not _same(spec.get(f), v):
                return False
        for key, f in (("n", "n_val"), ("instances", "instance_id"), ("draws", "draw")):
            v = sel.get(key)
            if v is not None and not any(_same(spec.get(f), x) for x in v):
                return False
        p = sel.get("proposer")
        if p is not None:
            sp = spec.get("proposer") if isinstance(spec.get("proposer"), dict) else {}
            for f in ("label", "kind", "model"):
                if p.get(f) is not None and not _same(sp.get(f), p[f]):
                    return False
        return True
    except Exception:
        return False


def spec_fields_match(sel: dict, spec: dict) -> bool:
    """15.2 item 19: each ``spec_fields`` key is in spec.json with the same canonical JSON."""
    return all(f in spec and canonical(spec[f]) == canonical(v) for f, v in (sel.get("spec_fields") or {}).items())


def run_loop_ids(raw_root: Path, committed_root: Path | None, run: str) -> list[str]:
    """15.1 item 14 step 1: the loops the run's committed ``partition.json`` lists, else its raw loop folders."""
    part = None if committed_root is None else Path(committed_root) / run / "partition.json"
    if part is not None and part.is_file():
        loops = g2._read_json(part).get("loops")
        if not isinstance(loops, list) or not all(isinstance(x, str) for x in loops):
            raise G3Error(f"{run}: partition.json has no list of loop ids")
        return list(loops)
    folder = Path(raw_root) / run / "loops"
    if not folder.is_dir():
        raise G3Error(f"no loops folder for run {run}")
    return sorted(d.name for d in folder.iterdir() if d.is_dir())


def read_selection(raw_root: Path, committed_root: Path | None, runlist: dict, name: str) -> list[Loop]:
    """A selection's done loops, as 15.1 item 14 counts them: ``excluded`` dropped first; spec-matched loops (a
    ``spec_fields`` difference stops); the count of matched loops plus listed never-started ones equal to
    ``expected_loops``; a done loop enters; a not-done one is left out only if ``not_done`` lists it; a listed loop that
    is done, or not counted, stops; a replacement enters as any loop does."""
    sels = runlist.get("selections") or {}
    if name not in sels:
        raise G3Error(f"the run-id list has no selection {name!r}")
    sel = sels[name]
    runs = list(sel.get("runs") or [])
    excluded = set(runlist.get("excluded") or [])
    listed = {x.get("loop") for x in (sel.get("not_done") or []) if isinstance(x, dict)}
    matched: list[tuple[str, Path, dict]] = []
    for run in runs:
        for lid in run_loop_ids(raw_root, committed_root, run):
            if f"{run}/{lid}" in excluded:
                continue
            d = Path(raw_root) / run / "loops" / lid
            if not (d / "spec.json").is_file():
                continue
            spec = g2._read_json(d / "spec.json")
            if not spec_matches(sel, spec):
                continue
            if g2.loop_id(spec) != lid:
                raise G3Error(f"selection {name}: a folder is not its spec's loop id")
            if not spec_fields_match(sel, spec):
                raise G3Error(f"selection {name}: spec-fields")
            matched.append((run, d, spec))
    never_started = set()
    for key in listed:
        run, _, lid = str(key).partition("/")
        if run in runs and key not in excluded and lid and \
                not (Path(raw_root) / run / "loops" / lid / "spec.json").is_file():
            never_started.add(key)
    if len(matched) + len(never_started) != sel.get("expected_loops"):
        raise G3Error(f"selection {name}: selection-count")
    counted = {f"{run}/{d.name}" for run, d, _ in matched} | never_started
    if listed - counted:
        raise G3Error(f"selection {name}: not-done-list (a listed loop is not counted)")
    out = []
    for run, d, spec in matched:
        key = f"{run}/{d.name}"
        info = g2._read_json(d / "loop.json") if (d / "loop.json").is_file() else {}
        if info.get("done") is True:
            if key in listed:
                raise G3Error(f"selection {name}: not-done-list (a listed loop is done)")
            out.append(load_loop(run, d))
        elif key not in listed:
            raise G3Error(f"selection {name}: unlisted-not-done")
    cells = [lp.cell4 for lp in out]
    if len(set(cells)) != len(cells):
        raise G3Error(f"selection {name}: two loops share a (namespace, instance, draw, n) cell")
    return sorted(out, key=lambda lp: lp.order)


# ================================================================================================== statistics
def h1_slope(rows: Sequence[Row], B: int) -> Evidence:
    """Interface 7.1's bootstrap side."""
    rows = sort_rows(rows)
    if not rows:
        raise G3Error("h1_slope: no rows")
    ns = sorted({r.n for r in rows})
    if len(ns) < 2:
        raise G3Error("h1_slope: fewer than two n")
    x = np.log(np.asarray(ns, np.float64))
    c = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    O = np.asarray([r.O for r in rows], np.float64)
    masks = [np.asarray([r.n == n for r in rows]) for n in ns]
    M = [float(np.mean(O[mk])) for mk in masks]
    point = None if any(m <= 0 for m in M) else float(sum(ci * math.log(m) for ci, m in zip(c, M)))
    unit_of, unit_inst = cell_units([r.cell for r in rows], [r.instance for r in rows])
    W = multiplicities(unit_inst, B, generator(("inference", "h1-slope")))[:, unit_of]
    Mb = np.vstack([wmean(W[:, mk], O[mk]) for mk in masks])
    bad = np.isnan(Mb).any(axis=0) | (np.nan_to_num(Mb, nan=-1.0) <= 0).any(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = (c[:, None] * np.log(np.where(Mb > 0, Mb, 1.0))).sum(axis=0)
    reps[bad] = np.nan
    return Boot(point, reps)


def h2_share(rows: Sequence[Row], B: int) -> Evidence:
    rows = sort_rows(rows)
    point, reps = boot_mean([r.share for r in rows], list(range(len(rows))), [r.instance for r in rows], B,
                            ("inference", "h2-share"))
    return Boot(point, reps)


def paired(rows_a: Sequence[Row], rows_b: Sequence[Row], value: Callable[[Row], float], coef: float,
           parts: Sequence, B: int) -> tuple[Evidence, dict, list[tuple[Row, Row]]]:
    """A paired contrast (interface 7.3, 7.6, 8): shared (namespace, instance, draw, n) cells in side a's order,
    d = value(a) − coef·value(b), units by cell over the pairs."""
    rows_a, rows_b = sort_rows(rows_a), sort_rows(rows_b)
    for side in (rows_a, rows_b):
        if len({r.cell4 for r in side}) != len(side):
            raise G3Error("paired: two rows of one side share a cell")
    bmap = {r.cell4: r for r in rows_b}
    pairs = [(a, bmap[a.cell4]) for a in rows_a if a.cell4 in bmap]
    d = [value(a) - coef * value(b) for a, b in pairs]
    point, reps = boot_mean(d, [a.cell for a, _ in pairs], [a.instance for a, _ in pairs], B, parts)
    counts = {"n_pairs": len(pairs), "only_a": len(rows_a) - len(pairs), "only_b": len(rows_b) - len(pairs),
              "instances": len({a.instance for a, _ in pairs})}
    return Boot(point, reps), counts, pairs


def mean_boot_cell(rows: Sequence[Row], value: Callable[[Row], float], parts: Sequence, B: int
                   ) -> tuple[Evidence, dict]:
    rows = sort_rows(rows)
    point, reps = boot_mean([value(r) for r in rows], [r.cell for r in rows], [r.instance for r in rows], B, parts)
    return Boot(point, reps), {"n_loops": len(rows), "instances": len({r.instance for r in rows})}


def logk_slopes(loops: Sequence[Loop]) -> list[tuple[Loop, float]]:
    """Member 2: each loop's least-squares slope of O_SU on ln K over K = 10, 30, 100, 300; a loop without a usable
    read at every K is left out."""
    x = np.log(np.asarray(LOGK_KS, np.float64))
    c = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    out = []
    for lp in sorted(loops, key=lambda lp: lp.order):
        try:
            o = [read_row(lp, K).O_SU for K in LOGK_KS]
        except Unusable:
            continue
        out.append((lp, float(sum(ci * oi for ci, oi in zip(c, o)))))
    return out


def h1_logk(loops: Sequence[Loop], B: int) -> tuple[Evidence, dict]:
    used = logk_slopes(loops)
    counts = {"n_loops": len(used), "instances": len({lp.spec["instance_id"] for lp, _ in used}) if used else None,
              "status": "tested" if used else "untested"}  # 15.1 item 7
    if not used:
        return NotTestable("no data"), counts
    keys = [(lp.spec["namespace"], lp.spec["instance_id"], lp.spec["draw"]) for lp, _ in used]
    point, reps = boot_mean([s for _, s in used], keys, [lp.spec["instance_id"] for lp, _ in used], B,
                            ("inference", "h1-logk"))
    return Boot(point, reps), counts


def online_fpr(gated: Sequence[Loop], greedy: Sequence[Loop], parts: Sequence, B: int) -> tuple[Evidence, dict]:
    """Interface 8, the online FPR contrast."""
    g = {lp.cell4: online_counts(lp)["fpr"] for lp in gated}
    r = {lp.cell4: online_counts(lp)["fpr"] for lp in greedy}
    shared = sorted(set(g) & set(r), key=lambda c: (str(c[1]), str(c[0]), int(c[2]), int(c[3])))
    use = np.asarray([g[c] is not None and r[c] is not None for c in shared], bool)
    d = np.asarray([(g[c] - r[c]) if (g[c] is not None and r[c] is not None) else 0.0 for c in shared], np.float64)
    counts = {"shared_cells": len(shared), "usable_cells": int(use.sum()), "instances": len({c[1] for c in shared}),
              "only_a": len(set(g) - set(r)), "only_b": len(set(r) - set(g))}  # 15.1 item 7
    if not shared:
        return Boot(None, np.full(int(B), np.nan)), counts
    W = multiplicities([c[1] for c in shared], B, generator(parts))
    num, den = W @ (use * d), W @ use.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    point = float(np.mean(d[use])) if use.any() else None
    return Boot(point, reps), counts


# --------------------------------------------------------------------------------------------- export readings
def _exp_point(rp, st: str, g: str, metric: str) -> float:
    v = rp.point(st, g, metric)
    return math.nan if v is None else float(v)


def _lowest(vec: np.ndarray) -> int | None:
    """The index of the lowest defined value, a tie to the earlier; None when none is defined."""
    if np.isnan(vec).all():
        return None
    return int(np.argmin(np.where(np.isnan(vec), np.inf, vec)))


def h3_select(rp, stratum: str, candidates: Sequence[str]) -> tuple[Evidence, str | None, np.ndarray]:
    """Interface 7.4-7.5's bootstrap side: the rounded candidates re-selected per replicate."""
    if stratum not in rp.strata():
        raise G3Error(f"the export has no stratum {stratum}")
    gates = rp.gates(stratum)
    missing = [c for c in candidates if c not in gates]
    if missing:
        raise G3Error("a candidate the stratum does not hold (B3: stop and ask)")
    P = r12(np.asarray([_exp_point(rp, stratum, c, "matched_dfpr") for c in candidates], np.float64))
    M = r12(np.vstack([rp.reps(stratum, c, "matched_dfpr") for c in candidates]))
    i = _lowest(P)
    point = None if i is None else float(np.round(-P[i], 12) + 0.0)
    allnan = np.isnan(M).all(axis=0)
    F = np.where(np.isnan(M), np.inf, M)
    best = F[np.argmin(F, axis=0), np.arange(M.shape[1])]
    best = np.where(allnan, np.nan, best)
    reps = np.round(-best, 12) + 0.0
    return Boot(point, reps), (None if i is None else candidates[i]), P


def occam_member(rp) -> Evidence:
    st, pair = "pooled", "&".join(OCCAM_PAIR)
    if st not in rp.strata() or pair not in rp.pairs(st):
        raise G3Error("the SCM export has no occam_B32&fresh_seed pair in pooled")
    a1, a2 = (rp.pair_point(st, pair, g, "auc") for g in OCCAM_PAIR)
    point = None if a1 is None or a2 is None else float(a1) - float(a2)
    reps = rp.pair_reps(st, pair, OCCAM_PAIR[0], "auc") - rp.pair_reps(st, pair, OCCAM_PAIR[1], "auc")
    return Boot(point, reps)


def kendall_b(x: np.ndarray, y: np.ndarray) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = float(stats.kendalltau(x, y, variant="b").statistic)
    return v if math.isfinite(v) else math.nan


def tau_gates(scm, real, not_complete: Sequence[str]) -> list[str]:
    """Interface 7.7: τ's gates."""
    out = []
    for g in TAU_GATES:
        if g in not_complete:
            continue
        held = [(side, st) for side in (scm, real) for st in side.strata()]
        if any(g not in side.gates(st) for side, st in held):
            raise G3Error("a τ gate absent from a stratum and not in not_complete (stop and ask)")
        if all(side.index["strata"][st]["gates"][g].get("edit_set") == "all" for side, st in held):
            out.append(g)
    return out


def tau(scm, real, gates: Sequence[str]) -> Evidence:
    """Interface 7.7: τ's point and replicates."""
    for side in (scm, real):
        for st in ("n=200", "n=2000"):
            if st not in side.strata():
                raise G3Error(f"an export has no stratum {st}")
    if len(gates) < len(TAU_GATES):
        return NotTestable("fewer than 6 gates")
    pts = {(k, st): r12(np.asarray([_exp_point(side, st, g, "matched_dfpr") for g in gates], np.float64))
           for k, side in (("scm", scm), ("real", real)) for st in ("n=200", "n=2000")}
    if any(np.isnan(v).any() for v in pts.values()):
        return NotTestable("a gate's point is undefined")
    t = [kendall_b(pts["scm", st], pts["real", st]) for st in ("n=200", "n=2000")]
    if any(math.isnan(v) for v in t):
        return NotTestable("the full-sample tau-b has no value")
    point = float(np.round((t[0] + t[1]) / 2, 12) + 0.0)
    B = min(int(scm.index["B"]), int(real.index["B"]))
    reps_ = {(k, st): r12(np.vstack([side.reps(st, g, "matched_dfpr")[:B] for g in gates]))
             for k, side in (("scm", scm), ("real", real)) for st in ("n=200", "n=2000")}
    reps = np.full(B, np.nan)
    for b in range(B):
        vals = []
        for st in ("n=200", "n=2000"):
            x, y = reps_["scm", st][:, b], reps_["real", st][:, b]
            if np.isnan(x).any() or np.isnan(y).any():
                break
            v = kendall_b(x, y)
            if math.isnan(v):
                break
            vals.append(v)
        if len(vals) == 2:
            reps[b] = np.round((vals[0] + vals[1]) / 2, 12) + 0.0
    return Boot(point, reps)


def h4_gate(top2: dict, gates: Sequence[str]) -> str | None:
    rows = [r for r in top2.get("order") or [] if isinstance(r, dict) and r.get("rank") is not None
            and r.get("gate") in gates]
    if not rows:
        return None
    return min(rows, key=lambda r: r["rank"])["gate"]


def h4_boot(real, gate: str) -> Evidence:
    """Interface 7.8's export route."""
    st = "pooled"
    if st not in real.strata() or gate not in real.gates(st) or "greedy" not in real.gates(st):
        raise G3Error("the real export's pooled stratum lacks the gate or greedy")
    info = real.index["strata"][st]["gates"]
    if info[gate].get("edit_set") != "all" or info["greedy"].get("edit_set") != "all" \
            or not real.same_edits(st, gate, "greedy"):
        raise G3Error("the gate and greedy are not on the same edits")
    nr = real.point(st, "greedy", "native_rate")
    if nr is None or abs(float(nr) - 1.0) > 1e-12:
        raise G3Error("greedy's native rate is not 1")
    fg, fr = real.point(st, gate, "native_fpr"), real.point(st, "greedy", "native_fpr")
    point = 1 - float(fg) / float(fr) if fg is not None and fr is not None and float(fr) > 0 else None
    g, r = real.reps(st, gate, "native_fpr"), real.reps(st, "greedy", "native_fpr")
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = np.isfinite(g) & np.isfinite(r) & (np.nan_to_num(r, nan=0.0) > 0)
        cut = np.where(ok, 1 - g / np.where(ok, r, 1.0), np.nan)
    return Boot(point, cut)


# --------------------------------------------------------------------------------------------- mixed: reference
def reference_module():
    """``tests/reference_mixed.py`` by a plain import (the repository's own file, checked by path)."""
    from tests import reference_mixed as ref  # the repository root is on the path under ``python -m`` and pytest

    if Path(ref.__file__).resolve() != (REPO_ROOT / "tests" / "reference_mixed.py").resolve():
        raise G3Error("tests.reference_mixed is not this checkout's tests/reference_mixed.py")
    return ref


def _draw_key(namespace, draw, loop: str):
    return ("loop", str(loop)) if draw is None else (str(namespace), int(draw))


def lin_fit(y: Sequence[float], inst: Sequence, draw: Sequence) -> tuple[float, float, int]:
    """Section 10's linear reference: ``reml_dense(y, ones, instance, draw, draw_term)``, draw_term exactly when the
    (instance, draw) cells are fewer than the rows; β̂, se = √cov[0, 0], df = instances − 1."""
    ref = reference_module()
    y = np.asarray(y, np.float64)
    inst, draw = [str(i) for i in inst], list(draw)
    df = len(set(inst)) - 1
    if y.size < 2 or df < 1:
        raise G3Error("a linear fit on fewer than two rows or a t reference with fewer than 2 instances")
    draw_term = len(set(zip(inst, draw))) < y.size
    res = ref.reml_dense(y, np.ones((y.size, 1)), inst, draw, draw_term)
    beta, var = float(np.asarray(res["beta"]).ravel()[0]), float(np.asarray(res["cov"])[0, 0])
    if not math.isfinite(beta) or not var > 0:
        raise G3Error("the reference linear fit has no finite estimate")
    return beta, math.sqrt(var), df


def boundary_names(v) -> set[str]:
    """The SDs the module reports at their boundary: 15.1 item 13 writes a list of the names ``log_sd_instance`` and
    ``log_sd_draw``; a dict of flags or one name is read the same way."""
    if v is None or v is False:
        return set()
    if v is True:
        raise G3Error("at_boundary is true without naming an SD")
    if isinstance(v, str):
        v = [v]
    if isinstance(v, dict):
        v = [k for k, flag in v.items() if flag is True]
    if not isinstance(v, (list, tuple)):
        raise G3Error("at_boundary cannot be read")
    out = set()
    for k in v:
        if isinstance(k, str):
            out |= {name for name in ("instance", "draw") if name in k}
    return out


def hessian(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = HESS_STEP) -> np.ndarray:
    """A central-difference Hessian with step h."""
    k = x.size
    H = np.zeros((k, k))
    f0 = f(x)
    E = np.eye(k) * h
    for i in range(k):
        H[i, i] = (f(x + E[i]) - 2 * f0 + f(x - E[i])) / h ** 2
        for j in range(i + 1, k):
            H[i, j] = H[j, i] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j])
                                 + f(x - E[i] - E[j])) / (4 * h ** 2)
    return H


def h1_fit(rows: Sequence[Row], diag: dict | None, points: int = H1_POINTS, *, use_fixed: bool = True) -> dict:
    """Section 10's H1 reference: maximise ``loglink_grid`` with residual SD s·σ0_r/√n_r over (a, b, ln s, ln sd_u,
    ln sd_w) by Nelder-Mead, from the module's optimum and a fixed start, the better kept; an SD the module reports
    at its boundary left out; b's SE from a central-difference Hessian (step 1e-4), without the rows and columns of
    the SDs the module holds flat (own choice 7). ``use_fixed`` False (the tests' start spread only) drops the fixed
    start. ``kept_start`` and ``fixed_start`` are report-only codes (own choice 11)."""
    ref = reference_module()
    rows = sort_rows(rows)
    O = np.asarray([r.O for r in rows], np.float64)
    n = np.asarray([r.n for r in rows], np.float64)
    scale = np.asarray([r.sigma0 / math.sqrt(r.n) for r in rows], np.float64)
    inst = [str(r.instance) for r in rows]
    draw = [_draw_key(r.namespace, r.draw, r.loop) for r in rows]
    cells = [f"{i}|{d}" for i, d in zip(inst, draw)]
    bnd = boundary_names((diag or {}).get("at_boundary"))  # 15.1 item 13: "log_sd_instance", "log_sd_draw"
    if diag is not None and "sd_draw" in diag and diag["sd_draw"] is None:
        bnd.add("draw")  # no draw term in the module's fit (own choice 3)
    use_u, use_w = "instance" not in bnd, "draw" not in bnd

    def nll(t: np.ndarray) -> float:
        a, b, sig = float(t[0]), float(t[1]), math.exp(float(t[2])) * scale
        j = 3
        su = math.exp(float(t[j])) if use_u else None
        j += int(use_u)
        sw = math.exp(float(t[j])) if use_w else None
        with np.errstate(all="ignore"):
            if use_u and use_w:
                ll = ref.loglink_grid(O, n, inst, draw, a, b, sig, su, sw, points=points)
            elif use_u:
                ll = ref.loglink_grid(O, n, inst, None, a, b, sig, su, None, points=points)
            elif use_w:
                ll = ref.loglink_grid(O, n, cells, None, a, b, sig, sw, None, points=points)
            else:
                mu = np.exp(a + b * np.log(n))
                ll = float((-0.5 * ((O - mu) / sig) ** 2 - np.log(sig) - 0.5 * math.log(2 * math.pi)).sum())
        return -ll if math.isfinite(ll) else math.inf

    def vec(a, b, s, su, sw) -> np.ndarray | None:
        vals = [a, b, s] + ([su] if use_u else []) + ([sw] if use_w else [])
        if any(_fin(v) is None for v in vals) or any(v <= 0 for v in vals[2:]):
            return None
        return np.asarray([vals[0], vals[1], *(math.log(v) for v in vals[2:])], np.float64)

    # the parameters' names in the vector's order; an SD the module holds flat (and not at its boundary) stays in the
    # model and in the optimisation, and b's SE is conditional on it (own choice 7)
    names = ["a", "b", "log_s"] + (["instance"] if use_u else []) + (["draw"] if use_w else [])
    held = sorted(boundary_names((diag or {}).get("held_flat")) - bnd)
    keep = [i for i, nm in enumerate(names) if nm not in held]

    starts: list[tuple[str, np.ndarray]] = []
    if diag:
        sig = diag.get("sigma")  # 15.1 item 13: a list holding s = √φ
        sig = sig[0] if isinstance(sig, list) and len(sig) == 1 else None
        x0 = vec(diag.get("a"), diag.get("b"), sig, diag.get("sd_instance"), diag.get("sd_draw"))
        if x0 is not None:
            starts.append(("module_start", x0))
    m200 = [r.O for r in rows if r.n == 200]
    if use_fixed and m200 and float(np.mean(m200)) > 0:
        x0 = vec(math.log(float(np.mean(m200))) + 0.5 * math.log(200), -0.5, 1.0, 0.3, 0.1)
        if x0 is not None:
            starts.append(("fixed_start", x0))
    if not starts:
        raise G3Error("H1's reference fit has no start")
    ends_: list[tuple[str, Any]] = []
    for label, x0 in starts:
        ends_.append((label, optimize.minimize(nll, x0, method="Nelder-Mead", options=NM_OPTIONS)))
    kept, best = ends_[0]
    for label, res in ends_[1:]:
        if res.fun < best.fun:  # the better kept; a tie keeps the module's
            kept, best = label, res
    if not math.isfinite(best.fun):
        raise G3Error("H1's reference fit has no finite optimum")
    H = hessian(nll, np.asarray(best.x, np.float64))
    Hk = H[np.ix_(keep, keep)]
    if not np.isfinite(Hk).all() or np.linalg.eigvalsh((Hk + Hk.T) / 2).min() <= 0:
        raise G3Error("H1's reference Hessian is not positive definite")
    cov = np.linalg.inv(Hk)
    df = len(set(inst)) - 1
    if df < 1:
        raise G3Error("a t reference with fewer than 2 instances")
    # report-only (own choice 11): whether the fixed start ended with an SD on its plateau
    fixed = [res for label, res in ends_ if label == "fixed_start"]
    plateau = "fixed_start_not_run"
    if fixed:
        try:
            Hf = H if kept == "fixed_start" else hessian(nll, np.asarray(fixed[0].x, np.float64))
            sd_rows = range(3, len(names))
            if not np.isfinite(Hf).all():
                plateau = "fixed_start_unknown"
            elif any(bool(np.all(np.abs(Hf[i]) < FLAT_CURV)) for i in sd_rows):
                plateau = "fixed_start_sd_on_plateau"
            else:
                plateau = "fixed_start_no_sd_on_plateau"
        except Exception:
            plateau = "fixed_start_unknown"
    return {"b": float(best.x[1]), "se": math.sqrt(float(cov[keep.index(1), keep.index(1)])), "df": df,
            "x": [float(v) for v in best.x], "fun": float(best.fun), "starts": len(starts), "use_u": use_u,
            "use_w": use_w, "names": names, "held": held, "hessian": H, "kept_start": kept, "fixed_start": plateau}


# ========================================================================================================= inputs
def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_hashed(path, want: str | None, code: str) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if want is not None and sha != str(want).strip().lower():
        raise Refused(code)
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict):
        raise Refused(code)
    return obj, sha


@dataclass
class Export:
    namespace: str  # "scm" or "real"
    meta: dict
    rp: Any  # gates.evaluate.Replicates
    shas: dict  # file name -> sha256 of its bytes
    fingerprint: str  # 15.1 item 10
    copies: list | None = None  # the copied gate result files, in the copies map's order (None: not the recorded)
    copy_shas: dict | None = None  # copy key -> sha256 of the bytes read
    table: Any = None
    settings: Any = None
    masks: dict | None = None


def export_fingerprint(replicates_json: Path) -> str:
    """15.1 item 10: the sha256 of the index (``replicates.json`` read as JSON, unchanged) as canonical JSON."""
    return hashlib.sha256(canonical(json.loads(Path(replicates_json).read_bytes().decode("utf-8")))).hexdigest()


def read_export(out_dir, rep_dir, namespace: str) -> Export:
    from gates import evaluate as gev

    out_dir, rep_dir = Path(out_dir), Path(rep_dir)
    meta_raw = (out_dir / "meta.json").read_bytes()
    meta = json.loads(meta_raw.decode("utf-8"))
    rp = gev.read_replicates(rep_dir, json_sha256=(meta.get("replicates") or {}).get("json_sha256"))
    if rp.index.get("seed_namespace") != namespace or \
            (rp.index.get("seed") or {}).get("string") != seed_string(("bootstrap", namespace, "joint")):
        raise G3Error(f"the {namespace} export's seed is not {seed_string(('bootstrap', namespace, 'joint'))}")
    shas = {"meta.json": hashlib.sha256(meta_raw).hexdigest(),
            "replicates.json": sha256_file(rep_dir / "replicates.json")}
    if (out_dir / "summary.json").is_file():
        shas["summary.json"] = sha256_file(out_dir / "summary.json")
    return Export(namespace, meta, rp, shas, export_fingerprint(rep_dir / "replicates.json"))


def copy_paths(exp: Export, copies: dict, root: Path) -> tuple[list[Path], dict]:
    """The evaluation's ``*/results.jsonl`` copies in the order its copies map lists them (15.1 item 11 step 6), at
    ``root/<key>`` (item 12), each file's bytes checked against the recorded sha256 (15.3 item 1), and together the
    files whose sha256 the evaluation's meta records as its gate results (2.2)."""
    want = [(str(k), str(v).lower()) for k, v in (copies or {}).items() if str(k).endswith("/results.jsonl")]
    paths, shas = [], {}
    for k, v in want:
        f = Path(root) / k
        shas[k] = sha256_file(f)
        if shas[k] != v:
            raise G3Error("a copied gate result file's bytes do not have its recorded sha256")
        paths.append(f)
    read = sorted(str(v).lower() for v in (exp.meta.get("gate_results_sha256") or {}).values())
    if read != sorted(v for _, v in want):
        raise G3Error("the recorded copies are not the evaluation's gate result files")
    return paths, shas


SETTINGS_NOT_IN_TABLE = ("bootstrap", "primary_bootstrap", "ci", "chunk")  # 15.1 item 11 step 4


def build_table(exp: Export, raw_root: Path, input_runs: Sequence[str], dry: bool) -> None:
    """15.1 item 11's rebuild: ``load_loops`` on the evaluation's input runs under the amended PREREG (the git check
    off in a dry run only), the namespace's frozen evaluator settings (checked equal to the index's on every field the
    table reads), the default gate settings (checked equal to the export's), ``build_table`` with the copies in their
    map's order; then the export's every edit set checked against the rebuilt table."""
    from gates import evaluate as gev
    from gates.scores import GateSettings

    if exp.table is not None:
        return
    if exp.copies is None:
        raise G3Error("the copied gate result files are not the evaluation's")
    s = gev.EvalSettings(seed_namespace=exp.namespace)
    have = {k: v for k, v in (exp.rp.index.get("settings") or {}).items() if k not in SETTINGS_NOT_IN_TABLE}
    want = {k: v for k, v in json.loads(json.dumps(s.to_json())).items() if k not in SETTINGS_NOT_IN_TABLE}
    if have != want:
        raise G3Error("settings: the export's evaluator settings are not the frozen ones")
    gs = GateSettings()
    if exp.meta.get("gate_settings") != json.loads(json.dumps(gs.to_json())):
        raise G3Error("gate-settings: the export's gate settings are not the frozen defaults")
    external = gev.read_results(exp.copies)
    loops = gev.load_loops(list(input_runs), Path(raw_root), prereg_version=PREREG_AMENDED, check_git=not dry,
                           settings=s, gate_settings=gs)
    tab = gev.build_table(loops, gs, external)
    masks = gev.strata_masks(tab, s)
    ref = s.reference_gate
    for st, sd in exp.rp.index["strata"].items():
        if st not in masks:
            raise G3Error("the rebuilt table lacks a stratum of the export")
        for g, gi in sd["gates"].items():
            if g not in tab.scores:
                raise G3Error("the rebuilt table lacks a gate of the export")
            ii = np.flatnonzero(masks[st] & tab.resolved & tab.has(g) & tab.has(ref))
            if gev.edit_set_sha256(tab.loop[ii], tab.a[ii]) != gi.get("edit_set_sha256"):
                raise G3Error("the rebuilt table does not give the export's edit sets")
    exp.table, exp.settings, exp.masks = tab, s, masks


def per_loop(mp: dict) -> tuple[list[str], dict[str, list[int]]]:
    """The loops of per-edit points in order of first appearance, and each loop's edit positions."""
    order, at = [], {}
    for k, lid in enumerate(mp["loop"].tolist()):
        lid = str(lid)
        if lid not in at:
            at[lid] = []
            order.append(lid)
        at[lid].append(k)
    return order, at


def h3_mixed(exp: Export, stratum: str, chosen: str | None, P_point: float, multiplicity: int) -> tuple[Evidence,
                                                                                                         dict]:
    """Interface 7.4's mixed side on the chosen gate's per-edit matched points."""
    from gates.evaluate import matched_points

    if chosen is None:
        return NotTestable("every candidate undefined"), {}
    mp = matched_points(exp.table, exp.masks[stratum], chosen, exp.settings)
    checks = {"h3.edit_set": mp["edit_set_sha256"] ==
              exp.rp.index["strata"][stratum]["gates"][chosen].get("edit_set_sha256")}
    order, at = per_loop(mp)
    L, m = len(order), float(mp["m"])
    if m <= 0 or L == 0:
        raise G3Error("H3's chosen gate has no matched acceptance")
    contrib = (mp["w_gate"] - mp["w_ref"]) * (1.0 - mp["label"].astype(np.float64))
    d = np.asarray([(L / m) * float(contrib[at[lid]].sum()) for lid in order], np.float64)
    checks["h3.mean_matches_export"] = abs(float(d.mean()) - P_point) <= TOL
    first = [at[lid][0] for lid in order]
    inst = [str(mp["instance"][k]) for k in first]
    draw = [_draw_key(mp["namespace"][k], mp["draw"][k], order[j]) for j, k in enumerate(first)]
    beta, se, df = lin_fit(d, inst, draw)
    return Wald(-beta, se, df, multiplicity=multiplicity), checks


def h4_counts(exp: Export, gate: str, cut_point: float | None) -> tuple[Evidence, dict]:
    """Interface 7.8: the counts behind the cut, the resamples' check, and the mixed side."""
    from gates.evaluate import matched_points

    st = "pooled"
    mp = matched_points(exp.table, exp.masks[st], gate, exp.settings)
    idx = exp.rp.index["strata"][st]
    checks = {"h4.edit_set": mp["edit_set_sha256"] == idx["gates"][gate].get("edit_set_sha256")}
    order, at = per_loop(mp)
    lab = mp["label"].astype(np.float64)
    acc = np.asarray(mp["accept_gate"], np.float64)
    cnt = {lid: (len(at[lid]), float(acc[at[lid]].sum()), float((1 - lab[at[lid]]).sum()),
                 float((acc[at[lid]] * (1 - lab[at[lid]])).sum())) for lid in order}
    N_l, A_l, FPgr_l, FPg_l = (np.asarray([cnt[lid][j] for lid in order], np.float64) for j in range(4))
    A, N = float(A_l.sum()), float(N_l.sum())
    f_g = float(FPg_l.sum()) / A if A > 0 else None
    f_r = float(FPgr_l.sum()) / N if N > 0 else None
    eg, er = exp.rp.point(st, gate, "native_fpr"), exp.rp.point(st, "greedy", "native_fpr")
    checks["h4.counts_match_export"] = all(
        (x is None and y is None) or (x is not None and y is not None and math.isclose(x, float(y), rel_tol=1e-9,
                                                                                         abs_tol=1e-12))
        for x, y in ((f_g, eg), (f_r, er)))
    # the resamples: the export's cells and loops, the joint draw rebuilt from 20261016/bootstrap/real/joint
    cells = exp.rp.index["cells"]
    W = multiplicities([c["instance"] for c in cells], int(exp.rp.index["B"]),
                       generator(("bootstrap", exp.namespace, "joint")))
    loops = [str(x) for x in idx["loops"]]
    if set(order) - set(loops):
        raise G3Error("a loop of the per-edit points is not among the export's pooled loops")
    pos = {lid: j for j, lid in enumerate(order)}
    pick = lambda v: np.asarray([v[pos[lid]] if lid in pos else 0.0 for lid in loops], np.float64)  # noqa: E731
    Wl = W[:, idx["cells"]]
    with np.errstate(divide="ignore", invalid="ignore"):
        den_g, den_r = Wl @ pick(A_l), Wl @ pick(N_l)
        g_rep = np.where(den_g > 0, (Wl @ pick(FPg_l)) / np.where(den_g > 0, den_g, 1.0), np.nan)
        r_rep = np.where(den_r > 0, (Wl @ pick(FPgr_l)) / np.where(den_r > 0, den_r, 1.0), np.nan)
    checks["h4.resamples_match_export"] = bool(
        np.allclose(g_rep, exp.rp.reps(st, gate, "native_fpr"), rtol=1e-9, atol=1e-12, equal_nan=True)
        and np.allclose(r_rep, exp.rp.reps(st, "greedy", "native_fpr"), rtol=1e-9, atol=1e-12, equal_nan=True))
    if cut_point is None or f_g is None or f_r is None or not f_r > 0:
        return NotTestable("the cut is undefined"), checks
    L = len(order)
    d = (f_g - f_r) + L * ((FPg_l - f_g * A_l) / A - (FPgr_l - f_r * N_l) / N)
    first = [at[lid][0] for lid in order]
    inst = [str(mp["instance"][k]) for k in first]
    draw = [_draw_key(mp["namespace"][k], mp["draw"][k], order[j]) for j, k in enumerate(first)]
    beta, se, df = lin_fit(d, inst, draw)
    # 15.2 item 20: the mixed side's condition point is the cut from the counts, by its own route
    return Wald(-beta, se, df, condition_point=1 - f_g / f_r), checks


def top2_ok(top2: dict, scm: Export, runlist: dict) -> bool:
    """15.1 item 10: ``top2.json``'s ``export`` is the SCM export's fingerprint and its ``run_id`` the run-id list's
    ``b6.scm_evaluation_run_id``."""
    return top2.get("export") == scm.fingerprint and \
        top2.get("run_id") == (runlist.get("b6") or {}).get("scm_evaluation_run_id")


# ========================================================================================================= helpers
MISSING = object()


def get(d, path: str):
    for k in path.split("."):
        d = d.get(k, MISSING) if isinstance(d, dict) else MISSING
        if d is MISSING:
            return MISSING
    return d


def _number(x) -> bool:
    return type(x) in (int, float)


def agree_num(runner, mine, tol: float = TOL) -> tuple[bool, str | None]:
    """Interface 11: both null, or both finite with |a − b| ≤ tol; a field absent from both sides agrees."""
    if runner is MISSING and mine is MISSING:
        return True, None
    if runner is MISSING:
        return False, R_ABSENT_RUNNER
    if mine is MISSING:
        return False, R_ABSENT_HERE
    if runner is None or mine is None:
        return (runner is None and mine is None), (None if runner is None and mine is None else R_DIFFERS)
    if not _number(runner) or not _number(mine):
        return False, R_DIFFERS
    try:
        if not math.isfinite(runner) or not math.isfinite(mine):
            return False, R_DIFFERS
        return (abs(runner - mine) <= tol), (None if abs(runner - mine) <= tol else R_DIFFERS)
    except OverflowError:
        return False, R_DIFFERS


def agree_exact(runner, mine) -> tuple[bool, str | None]:
    """Booleans, ranks, strings and counts agree when equal (and of the same kind)."""
    if runner is MISSING and mine is MISSING:
        return True, None
    if runner is MISSING:
        return False, R_ABSENT_RUNNER
    if mine is MISSING:
        return False, R_ABSENT_HERE
    if isinstance(mine, bool) or isinstance(runner, bool):
        ok = type(runner) is type(mine) and runner == mine
    elif type(mine) is int:
        ok = type(runner) is int and runner == mine
    elif isinstance(mine, (list, tuple)):
        ok = isinstance(runner, list) and len(runner) == len(mine) and all(
            agree_exact(a, b)[0] for a, b in zip(runner, mine))
    else:
        ok = type(runner) is type(mine) and runner == mine
    return ok, (None if ok else R_DIFFERS)


def agree_interval(runner, mine) -> tuple[bool, str | None]:
    """15.1 item 9: a list ``[low, high]``, an unbounded end null; each end by the number rule."""
    if runner is MISSING or mine is MISSING:
        return agree_num(runner, mine)
    if not isinstance(runner, list) or len(runner) != 2:
        return False, R_DIFFERS
    oks = [agree_num(a, b)[0] for a, b in zip(runner, mine)]
    return all(oks), (None if all(oks) else R_DIFFERS)


CLAIM_KEYS = ("kind", "lo", "hi", "point_at_least", "side")


def agree_claim(runner, mine: Claim) -> tuple[bool, str | None]:
    """15.1 item 3: exactly the five keys; ``kind`` and ``side`` equal, the numbers to 1e-9."""
    if runner is MISSING:
        return False, R_ABSENT_RUNNER
    if not isinstance(runner, dict) or set(runner) != set(CLAIM_KEYS):
        return False, R_DIFFERS
    m = mine.to_json()
    ok = all(agree_exact(runner[k], m[k])[0] if k in ("kind", "side") else agree_num(runner[k], m[k])[0]
             for k in CLAIM_KEYS)
    return ok, (None if ok else R_DIFFERS)


def not_testable_methods(boot: Evidence, mixed: Evidence | None) -> list[str]:
    """15.1 item 5: the methods whose evidence has no point and is not a failed fit, in this order."""
    return [m for m, ev in (("bootstrap", boot), ("mixed", mixed)) if no_point(ev)]


MEMBER_COUNT_KEYS = {"m01": ("n_loops", "instances"), "m02": ("n_loops", "instances", "status"),
                     **{m: ("n_pairs", "only_a", "only_b", "instances") for m in ("m03", "m04", "m08", "m09", "m10",
                                                                                  "m11")},
                     **{f"m{i:02d}": ("shared_cells", "usable_cells", "instances", "only_a", "only_b")
                        for i in range(12, 18)},
                     "m05": (), "m06": (), "m07": ()}  # 15.1 item 7


# ========================================================================================================= pipeline
@dataclass
class TestResult:
    name: str
    claim: Claim
    boot: Evidence
    mixed: Evidence | None  # the reference evidence; None for τ
    extra: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)  # internal sub-checks (name -> bool)
    mixed_not_rederived: bool = False
    mixed_computed: bool = True  # False: the mixed side raised (own choice 10)
    info: dict = field(default_factory=dict)  # report-only fixed codes (own choice 11)
    work: dict = field(default_factory=dict)  # the bootstrap side's results the mixed side reuses


@dataclass
class MemberResult:
    name: str
    claim: Claim
    ev: Evidence
    counts: dict = field(default_factory=dict)


CLAIMS = {"h1_slope": band(-0.65, -0.35), "h2_share": at_least(0), "tpe_contrast": band(-0.5, 0.5),
          "h3_n200": at_least(0.05), "h3_n2000plus": at_most(0.05), "f0_f1": at_least(0), "tau": at_least(0.5),
          "h4_cut": nonzero(point_at_least=0.30, side="positive")}
MEMBER_CLAIMS = {"m01": band(1, 4), "m02": at_least(0), "m03": at_most(0), "m04": at_least(0),
                 "m05": at_most(0.05), "m06": at_most(0.05), "m07": band(-0.03, 0.03),
                 **{f"m{i:02d}": nonzero() for i in range(8, 18)}}
LOOP_TESTS = ("h1_slope", "h2_share", "tpe_contrast", "f0_f1")
LOOP_MEMBERS = ("m01", "m02", "m03", "m04", *(f"m{i:02d}" for i in range(8, 18)))


@dataclass
class World:
    """Everything read before any statistic."""
    run_id: str
    runlist: dict
    real_eval: dict
    top2: dict
    scm: Export
    real: Export
    g3: dict
    inputs: dict
    h1h2: dict
    raw_root: Path
    committed_root: Path | None
    dry: bool  # both run ids start with dry-
    B_primary: int
    B_members: int
    shas: dict  # what was read -> sha256 of its bytes
    design_shas: dict  # "scm" / "real" -> the design config's sha256 (MISSING when it cannot be found)
    _sel: dict = field(default_factory=dict)

    def loops(self, name: str) -> list[Loop]:
        if name not in self._sel:
            self._sel[name] = read_selection(self.raw_root, self.committed_root, self.runlist, name)
        return self._sel[name]

    def input_runs(self, exp: Export) -> list:
        """15.1 item 11 step 1: the SCM side's ``b6.input_runs``, the real side's real-evaluation ``input_runs``."""
        if exp.namespace == "scm":
            return list((self.runlist.get("b6") or {}).get("input_runs") or [])
        return list(self.real_eval.get("input_runs") or [])

    def rows(self, name: str, n: int | None = None, K: int = READ_K) -> list[Row]:
        return sort_rows([read_row(lp, K) for lp in self.loops(name) if n is None or lp.spec["n_val"] == n])

    def runner_test(self, name: str):
        rows = [r for r in get(self.g3, "primary.tests") or [] if isinstance(r, dict) and r.get("name") == name] \
            if isinstance(get(self.g3, "primary.tests"), list) else []
        return rows[0] if len(rows) == 1 else MISSING

    def runner_member(self, name: str):
        rows = [r for r in get(self.g3, "primary.members") or [] if isinstance(r, dict) and r.get("name") == name] \
            if isinstance(get(self.g3, "primary.members"), list) else []
        return rows[0] if len(rows) == 1 else MISSING


def runner_failed(world: World, name: str) -> bool:
    """Whether the runner reports the test's mixed fit failed (section 10: not re-derived)."""
    row = world.runner_test(name)
    if row is MISSING or not isinstance(row.get("mixed"), dict):
        return False
    return "failed" in row["mixed"] or row.get("status") == "not supported (mixed model failed)"


def h1_diag(world: World) -> dict | None:
    d = get(world.h1h2, "readings.primary.tests.h1_slope.mixed.diagnostics")
    return d if isinstance(d, dict) else None


def _paired_inputs(world: World, name: str) -> tuple:
    if name == "tpe_contrast":
        return (world.rows("luna", 200), world.rows("tpe", 200), lambda r: r.O_SU, 1.0,
                ("inference", "paired", "O_SU", 1.0, "h2-tpe"))
    return (world.rows("f0", 200), world.rows("luna", 200), lambda r: r.tgain, 0.7,
            ("inference", "paired", "tgain", 0.7, "f0-f1"))


def _h3_setting(name: str) -> tuple:
    return ("n=200", H3_N200, 2) if name == "h3_n200" else ("n>=2000", H3_POOLED, 1)


def compute_boot(world: World, name: str) -> TestResult:
    """A test's bootstrap side (with what does not need a fit: H3's choice, τ's gates, H4's gate and top 2)."""
    c = CLAIMS[name]
    t = TestResult(name, c, Boot(None, []), None, mixed_not_rederived=runner_failed(world, name))
    if name == "h1_slope":
        t.boot = h1_slope(world.rows("luna"), world.B_primary)
    elif name == "h2_share":
        t.boot = h2_share(world.rows("luna", 200), world.B_primary)
    elif name in ("tpe_contrast", "f0_f1"):
        a, b, val, coef, parts = _paired_inputs(world, name)
        t.boot, counts, pairs = paired(a, b, val, coef, parts, world.B_primary)
        t.extra.update(counts)
        t.work.update(pairs=pairs, value=val, coef=coef)
    elif name in ("h3_n200", "h3_n2000plus"):
        st, cands, _ = _h3_setting(name)
        t.boot, chosen, P = h3_select(world.scm.rp, st, cands)
        t.extra.update(chosen_at_point=chosen, mixed={"chosen": chosen})
        t.work["P"] = P
    elif name == "tau":
        gates = tau_gates(world.scm.rp, world.real.rp, list(world.real_eval.get("not_complete") or []))
        t.boot = tau(world.scm.rp, world.real.rp, gates)
        t.extra["tau_gates"] = list(gates)
    elif name == "h4_cut":
        gates = tau_gates(world.scm.rp, world.real.rp, list(world.real_eval.get("not_complete") or []))
        t.checks["h4.top2_export"] = top2_ok(world.top2, world.scm, world.runlist)
        gate = h4_gate(world.top2, gates)
        t.extra["gate"] = gate
        if gate is None:
            t.boot, t.mixed = NotTestable("no H4 gate"), NotTestable("no H4 gate")
        else:
            t.boot = h4_boot(world.real.rp, gate)
    else:
        raise KeyError(name)
    return t


def compute_mixed(world: World, t: TestResult, h1_points: int = H1_POINTS) -> None:
    """A test's mixed side: the reference fit (or the export's counts) and the table rebuild it needs. It raises on
    a failure; the caller then marks only this side not computed (own choice 10)."""
    name, failed = t.name, t.mixed_not_rederived
    if name == "tau" or (name == "h4_cut" and t.extra.get("gate") is None):
        return
    if name == "h1_slope":
        if not failed:
            fit = h1_fit(world.rows("luna"), h1_diag(world), points=h1_points)
            t.mixed = Wald(fit["b"], fit["se"], fit["df"])
            t.info["h1_reference"] = {"kept_start": fit["kept_start"], "fixed_start": fit["fixed_start"]}
    elif name == "h2_share":
        if not failed:
            rows = world.rows("luna", 200)
            t.mixed = Wald(*lin_fit([r.share for r in rows], [r.instance for r in rows],
                                    [_draw_key(r.namespace, r.draw, r.loop) for r in rows]))
    elif name in ("tpe_contrast", "f0_f1"):
        if not failed:
            pairs, val, coef = t.work["pairs"], t.work["value"], t.work["coef"]
            if not pairs:
                raise G3Error(f"{name}: no pairs for the mixed fit")
            t.mixed = Wald(*lin_fit([val(x) - coef * val(y) for x, y in pairs], [x.instance for x, _ in pairs],
                                    [_draw_key(x.namespace, x.draw, x.loop) for x, _ in pairs]))
    elif name in ("h3_n200", "h3_n2000plus"):
        if not failed:
            st, cands, mult = _h3_setting(name)
            chosen, P = t.extra["chosen_at_point"], t.work["P"]
            if chosen is not None:
                build_table(world.scm, world.raw_root, world.input_runs(world.scm), world.dry)
            t.mixed, checks = h3_mixed(world.scm, st, chosen, None if chosen is None else float(P[cands.index(chosen)]),
                                       mult)
            t.checks.update(checks)
    elif name == "h4_cut":
        gate = t.extra["gate"]
        build_table(world.real, world.raw_root, world.input_runs(world.real), world.dry)
        mixed, checks = h4_counts(world.real, gate, t.boot.point)
        t.checks.update(checks)
        if not failed:
            t.mixed = mixed
    else:
        raise KeyError(name)
    if failed:
        t.mixed = MixedFailed("the runner reports the fit failed")


def compute_test(world: World, name: str, h1_points: int = H1_POINTS) -> TestResult:
    """Both sides of a test (raises on either)."""
    t = compute_boot(world, name)
    compute_mixed(world, t, h1_points=h1_points)
    return t


def compute_member(world: World, name: str) -> MemberResult:
    c = MEMBER_CLAIMS[name]
    k = int(name[1:])
    B = world.B_members
    if name == "m01":
        ev, counts = mean_boot_cell(world.rows("luna"), lambda r: r.O_SU, ("inference", "mean"), B)
    elif name == "m02":
        ev, counts = h1_logk(world.loops("k300"), B)
    elif name == "m03":
        ev, counts, _ = paired(world.rows("luna", 200), world.rows("c2", 200), lambda r: r.O_SU, 1.0,
                               ("inference", "paired", "O_SU", 1.0), B)
    elif name == "m04":
        ev, counts, _ = paired(world.rows("luna", 200), world.rows("tpe", 200), lambda r: r.tgain_SU, 1.0,
                               ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS[name]), B)
    elif name in ("m05", "m06"):
        ev, _, _ = h3_select(world.scm.rp, "n=2000" if name == "m05" else "n=20000", H3_POOLED)
        counts = {}
    elif name == "m07":
        ev, counts = occam_member(world.scm.rp), {}
    elif 8 <= k <= 11:
        sel, n = {8: ("online_rank1", 200), 9: ("online_rank1", 2000), 10: ("online_rank2", 200),
                  11: ("online_rank2", 2000)}[k]
        ev, counts, _ = paired(world.rows(sel, n), world.rows("luna", n), lambda r: r.tgain_SU, 1.0,
                               ("inference", "paired", "tgain_SU", 1.0, SEED_LABELS[name]), B)
    elif 12 <= k <= 15:
        sel, n = {12: ("online_rank1", 200), 13: ("online_rank1", 2000), 14: ("online_rank2", 200),
                  15: ("online_rank2", 2000)}[k]
        gated = [lp for lp in world.loops(sel) if lp.spec["n_val"] == n]
        greedy = [lp for lp in world.loops("luna") if lp.spec["n_val"] == n]
        ev, counts = online_fpr(gated, greedy, ("inference", "online-fpr", "scm", SEED_LABELS[name]), B)
    else:
        sel = "real_online_rank1" if name == "m16" else "real_online_rank2"
        gated = [lp for lp in world.loops(sel) if lp.spec["n_val"] == 200]
        greedy = [lp for lp in world.loops("real_greedy") if lp.spec["n_val"] == 200]
        ev, counts = online_fpr(gated, greedy, ("inference", "online-fpr", "real", SEED_LABELS[name]), B)
    if 12 <= k <= 17:  # interface section 16: rounded before anything is computed from them
        ev = fpr_rounded(ev)
    return MemberResult(name, c, ev, counts)


def my_test_rows(tests: dict[str, TestResult]) -> tuple[list[dict], list[dict] | None, list[dict] | None]:
    """The two Holm runs on this program's evidence, and each computed test's row in 5.3's shape, in family order.
    A Holm run is None when one of its 8 evidences is missing (a test not computed, or for the mixed run a mixed side
    not computed); a row then has no ``status``, and a row whose mixed side was not computed has no ``mixed`` and no
    ``not_testable`` (own choice 10)."""
    tl = [tests[n] for n in FAMILY if n in tests]
    hb = holm([t.boot for t in tl], [t.claim for t in tl]) if len(tl) == len(FAMILY) else None
    hm = holm([t.mixed if t.mixed is not None else t.boot for t in tl], [t.claim for t in tl]) \
        if hb is not None and all(t.mixed_computed for t in tl) else None
    rows = []
    for k, t in enumerate(tl):
        mixed = t.mixed
        row = {"name": t.name, "claim": t.claim.to_json(),
               "bootstrap": {**summary(t.boot, t.claim), **(hb[k] if hb is not None else {})},
               "extra": dict(t.extra)}
        if hb is not None and hm is not None:
            row["status"] = status(t.boot, mixed, hb[k], None if mixed is None else hm[k])
        if t.mixed_computed:
            row["not_testable"] = not_testable_methods(t.boot, mixed)
            row["mixed"] = None if mixed is None else {**summary(mixed, t.claim), **(hm[k] if hm is not None else {})}
        rows.append(row)
    return rows, hb, hm


def my_member_rows(members: dict[str, MemberResult]) -> list[dict]:
    ml = [members[n] for n in MEMBERS]
    ps = [p_value(m.ev, m.claim) for m in ml]
    oks = [point_ok(m.ev, m.claim) for m in ml]
    out = []
    for i, (m, p, ok, b) in enumerate(zip(ml, ps, oks, bh(ps, oks))):
        out.append({"name": m.name, "role": "secondary", "claim": m.claim.to_json(), "p": p, "p_bh": b["p_bh"],
                    "q": BH_Q, "rejected": b["rejected"], "point_ok": ok, "passed": b["passed"],
                    "evidence": summary(m.ev, m.claim), "member": i + 1, "extra": dict(m.counts)})
    return out


def runner_document(run_id: str, test_rows: list[dict], member_rows: list[dict]) -> dict:
    """A ``g3.json``-shaped document from this program's rows (the tests write it as a runner file)."""
    return {"format": FORMAT_G3, "run_id": run_id, "synthetic": True, "family": list(FAMILY),
            "members_order": list(MEMBERS), "seed_labels": dict(SEED_LABELS),
            "primary": {"tests": test_rows, "members": member_rows}}


# ------------------------------------------------------------------------------------------------- comparisons
class Checks:
    def __init__(self):
        self.by_line: dict[str, dict] = {line: {} for line in LINES}

    def put(self, line: str, name: str, result) -> None:
        ok, reason = result if isinstance(result, tuple) else (bool(result), None if result else R_CHECK)
        self.by_line[line][name] = {"ok": bool(ok)} if ok else {"ok": False, "reason": reason or R_CHECK}

    def fail(self, line: str, name: str, reason: str) -> None:
        self.by_line[line][name] = {"ok": False, "reason": reason}

    def ok(self, line: str) -> bool:
        subs = self.by_line[line]
        return bool(subs) and all(v["ok"] for v in subs.values())


TEST_BOOT_FIELDS = ("point", "p", "undefined_share", "multiplicity", "interval_check", "point_ok")
HOLM_BOOT_FIELDS = ("p_holm", "rank", "step_alpha", "interval_level", "interval", "holm_stopped", "rejected",
                    "passed")
HOLM_MIXED_FIELDS = ("rank", "step_alpha", "interval_level", "interval_check", "holm_stopped", "rejected",
                     "point_ok", "passed")
EXACT_FIELDS = {"rank", "interval_check", "holm_stopped", "rejected", "point_ok", "passed"}


def agree_field(fieldname: str, runner, mine):
    if fieldname in ("interval", "ci95", "ci90"):
        return agree_interval(runner, mine)
    if fieldname in EXACT_FIELDS:
        return agree_exact(runner, mine)
    return agree_num(runner, mine)


HOLM_DEPENDENT = {"interval_check"}  # a test-line field that needs the Holm run (its step's α)


def compare_test(ch: Checks, t: TestResult, mine: dict, runner, *, holm_boot: bool = True,
                 holm_mixed: bool = True) -> None:
    """One test's sub-checks. ``holm_boot`` / ``holm_mixed``: whether that Holm run was made here (a run that was
    not leaves its fields on this line, and ``status``, as false ``not_computed`` sub-checks; own choice 10)."""
    line = t.name
    if runner is MISSING:
        ch.fail(line, "row", R_ABSENT_RUNNER)
        ch.fail(LINE_HOLM_BOOT, f"{line}.row", R_ABSENT_RUNNER)
        ch.fail(LINE_HOLM_MIXED, f"{line}.row", R_ABSENT_RUNNER)
        return
    ch.put(line, "name", agree_exact(runner.get("name", MISSING), t.name))
    ch.put(line, "claim", agree_claim(runner.get("claim", MISSING), t.claim))
    if "status" in mine:
        ch.put(line, "status", agree_exact(runner.get("status", MISSING), mine["status"]))
    else:
        ch.fail(line, "status", R_NOT_COMPUTED)
    if "not_testable" in mine:  # needs no Holm run, only both sides' evidence
        ch.put(line, "not_testable", agree_exact(runner.get("not_testable", MISSING), mine["not_testable"]))
    else:
        ch.fail(line, "not_testable", R_NOT_COMPUTED)
    rb = runner.get("bootstrap", MISSING)
    if mine["bootstrap"].get("point_ok", MISSING) is MISSING:  # no Holm row: the point condition is the claim's
        mine["bootstrap"]["point_ok"] = point_ok(t.boot, t.claim)
    for f in TEST_BOOT_FIELDS:
        if holm_boot or f not in HOLM_DEPENDENT:
            ch.put(line, f"bootstrap.{f}", agree_field(f, get(rb, f), mine["bootstrap"].get(f, MISSING)))
        else:
            ch.fail(line, f"bootstrap.{f}", R_NOT_COMPUTED)
    if holm_boot:
        for f in HOLM_BOOT_FIELDS:
            ch.put(LINE_HOLM_BOOT, f"{line}.{f}", agree_field(f, get(rb, f), mine["bootstrap"].get(f, MISSING)))
    rm = runner.get("mixed", MISSING)
    if not t.mixed_computed:
        ch.fail(line, "mixed", R_NOT_COMPUTED)
        ch.fail(LINE_HOLM_MIXED, f"{line}.mixed", R_NOT_COMPUTED)
    elif mine["mixed"] is None:  # τ: no mixed block
        ch.put(line, "mixed_is_null", (rm is None, None if rm is None else R_DIFFERS))
    else:
        if not t.mixed_not_rederived:
            ch.put(line, "mixed.fit", agree_fit(t, rm, mine["mixed"]))
            for f in ("multiplicity", "condition_point"):
                ch.put(line, f"mixed.{f}", agree_num(get(rm, f), mine["mixed"].get(f, MISSING)))
        if holm_mixed:
            for f in HOLM_MIXED_FIELDS:
                ch.put(LINE_HOLM_MIXED, f"{line}.{f}", agree_field(f, get(rm, f), mine["mixed"].get(f, MISSING)))
    ex = runner.get("extra", MISSING)
    if t.name in ("h3_n200", "h3_n2000plus"):
        ch.put(line, "extra.chosen_at_point", agree_exact(get(ex, "chosen_at_point"), t.extra["chosen_at_point"]))
        if not t.mixed_not_rederived:
            ch.put(line, "extra.mixed.chosen", agree_exact(get(ex, "mixed.chosen"), t.extra["mixed"]["chosen"]))
    if t.name == "tau":
        ch.put(line, "extra.tau_gates", agree_exact(get(ex, "tau_gates"), t.extra["tau_gates"]))
    if t.name == "h4_cut":
        ch.put(line, "extra.gate", agree_exact(get(ex, "gate"), t.extra["gate"]))
    for k, v in t.checks.items():
        ch.put(line, k, bool(v))


def agree_fit(t: TestResult, runner_mixed, mine_mixed: dict) -> tuple[bool, str | None]:
    """Section 10's tolerances on the oriented point and se, df exactly; a not-testable side by the plain rule."""
    if runner_mixed is MISSING or not isinstance(runner_mixed, dict):
        return False, R_ABSENT_RUNNER
    ev = t.mixed
    if ev.method != "wald":
        ok = all(agree_num(get(runner_mixed, f), mine_mixed.get(f, MISSING))[0] for f in ("point", "se", "df"))
        return ok, (None if ok else R_DIFFERS)
    rp_, rse, rdf = (runner_mixed.get(k) for k in ("point", "se", "df"))
    if not all(_number(v) and math.isfinite(v) for v in (rp_, rse, rdf)):
        return False, R_DIFFERS
    if t.name == "h1_slope":
        ok = abs(ev.point - rp_) <= H1_B_ABS and abs(ev.se - rse) <= H1_SE_REL * rse
    else:
        ok = abs(ev.point - rp_) <= LIN_ABS + LIN_REL * abs(rp_) and abs(ev.se - rse) <= LIN_SE_REL * rse
    ok = ok and float(rdf) == float(ev.df)
    return ok, (None if ok else R_TOLERANCE)


def agree_replicates(runner, mine: np.ndarray) -> tuple[bool, str | None]:
    """The review's point 3: the H1/H2 file's replicate array against this program's, element by element; null is
    NaN, two NaNs agree, otherwise |a − b| ≤ 1e-9."""
    if runner is MISSING:
        return False, R_ABSENT_RUNNER
    mine = np.asarray(mine, np.float64)
    if not isinstance(runner, list) or len(runner) != mine.size or \
            not all(v is None or (_number(v) and not isinstance(v, bool)) for v in runner):
        return False, R_DIFFERS
    r = np.asarray([math.nan if v is None else float(v) for v in runner], np.float64)
    nr, nm = np.isnan(r), np.isnan(mine)
    if not np.array_equal(nr, nm) or not np.isfinite(r[~nr]).all():
        return False, R_DIFFERS
    ok = bool(np.all(np.abs(r[~nr] - mine[~nm]) <= TOL))
    return ok, (None if ok else R_DIFFERS)


def runner_holm_reproduced(tests: dict[str, TestResult], runner_rows: dict) -> bool:
    """The review's point 6 (report-only): whether this file's Holm, run on the runner's reported mixed points, SEs
    and df (this program's multiplicity and condition point; τ's bootstrap; a not-testable or failed side as here),
    reproduces every mixed Holm field the runner wrote."""
    evs = []
    for n in FAMILY:
        t, rm = tests[n], get(runner_rows.get(n, MISSING), "mixed")
        ev = t.mixed if t.mixed is not None else t.boot
        if t.mixed is not None and t.mixed.method == "wald":
            vals = [get(rm, k) for k in ("point", "se", "df")]
            if not all(_number(v) and not isinstance(v, bool) and math.isfinite(v) for v in vals):
                return False
            ev = Wald(vals[0], vals[1], vals[2], multiplicity=t.mixed.multiplicity,
                      condition_point=t.mixed.condition_point)
        evs.append(ev)
    alt = holm(evs, [tests[n].claim for n in FAMILY])
    for n, ev, row in zip(FAMILY, evs, alt):
        if tests[n].mixed is None:
            continue
        rm, mine = get(runner_rows.get(n, MISSING), "mixed"), {**summary(ev, tests[n].claim), **row}
        if not all(agree_field(f, get(rm, f), mine.get(f, MISSING))[0] for f in HOLM_MIXED_FIELDS):
            return False
    return True


def mark_within_fit(ch: Checks, tests: dict[str, TestResult], runner_rows: dict) -> None:
    """Report-only (the review's point 6): the false holm-mixed field sub-checks get the reason
    ``differs_within_fit_tolerance`` when ``runner_holm_reproduced``; they stay false."""
    bad = [k for k, v in ch.by_line[LINE_HOLM_MIXED].items()
           if not v["ok"] and v.get("reason") == R_DIFFERS and k.rsplit(".", 1)[-1] in HOLM_MIXED_FIELDS]
    if bad and all(n in tests for n in FAMILY) and runner_holm_reproduced(tests, runner_rows):
        for k in bad:
            ch.by_line[LINE_HOLM_MIXED][k]["reason"] = R_WITHIN_FIT


def partial_member_row(m: MemberResult) -> dict:
    return {"p": p_value(m.ev, m.claim), "point_ok": point_ok(m.ev, m.claim), "evidence": summary(m.ev, m.claim)}


def compare_member(ch: Checks, m: MemberResult, mine: dict, runner, g3: dict, *, bh_ran: bool = True) -> None:
    line = m.name
    if runner is MISSING:
        ch.fail(line, "row", R_ABSENT_RUNNER)
        ch.fail(LINE_BH, f"{line}.row", R_ABSENT_RUNNER)
        return
    ch.put(line, "name", agree_exact(runner.get("name", MISSING), m.name))
    ch.put(line, "claim", agree_claim(runner.get("claim", MISSING), m.claim))
    ch.put(line, "p", agree_num(runner.get("p", MISSING), mine["p"]))
    ch.put(line, "point_ok", agree_exact(runner.get("point_ok", MISSING), mine["point_ok"]))
    re_ = runner.get("evidence", MISSING)
    for f in ("point", "ci95", "ci90", "undefined_share"):
        ch.put(line, f"evidence.{f}", agree_field(f, get(re_, f), mine["evidence"].get(f, MISSING)))
    ex = runner.get("extra", MISSING)
    for k in MEMBER_COUNT_KEYS[m.name]:  # 15.1 item 7: exactly these keys; the runner's other keys are not compared
        ch.put(line, f"extra.{k}", agree_exact(get(ex, k), m.counts.get(k, MISSING)))
    if m.name in SEED_LABELS:
        ch.put(line, "seed_label", agree_exact(get(g3, f"seed_labels.{m.name}"), SEED_LABELS[m.name]))
    if bh_ran:
        for f in ("p_bh", "rejected", "passed"):
            ch.put(LINE_BH, f"{line}.{f}", agree_field(f, runner.get(f, MISSING), mine[f]))


# ------------------------------------------------------------------------------------------------- reading
def b_values(inputs: dict, scm: Export, real: Export, dry: bool) -> tuple[int, int]:
    """15.1 item 2: the runner's B and its members' B from ``inputs.json``'s ``B``; a real run refuses unless they are
    20,000 and 2,000 and each export's B is 20,000 (a dry run is both run ids starting with dry-)."""
    Bp, Bm = get(inputs, "B.primary_tests"), get(inputs, "B.members_1_4_8_17")
    if not (_is_int(Bp) and _is_int(Bm) and Bp >= 1 and Bm >= 1):
        raise Refused("b_unreadable")
    standard = Bp == B_PRIMARY and Bm == B_MEMBERS and scm.rp.index.get("B") == B_PRIMARY \
        and real.rp.index.get("B") == B_PRIMARY
    if not standard and not dry:
        raise Refused("b_not_standard")
    return Bp, Bm


def design_config_sha(rel, runlist_path: Path, dry: bool):
    """15.2 item 18: a relative design config resolves under the folder holding ``--runlist`` first, then under the
    repository, in a dry run; under the repository only in a real run."""
    if not isinstance(rel, str) or not rel:
        return MISSING
    p = Path(rel)
    cands = [p] if p.is_absolute() else ([Path(runlist_path).parent / p] if dry else []) + [REPO_ROOT / p]
    for c in cands:
        if c.is_file():
            return sha256_file(c)
    return MISSING


def load_world(a: argparse.Namespace) -> World:
    runlist, sha_rl = read_hashed(a.runlist, a.runlist_sha256, "runlist_sha256")
    real_eval, sha_re = read_hashed(a.real_eval, a.real_eval_sha256, "real_eval_sha256")
    top2, sha_t2 = read_hashed(a.top2, a.top2_sha256, "top2_sha256")
    if runlist.get("format") != FORMAT_RUNLIST or real_eval.get("format") != FORMAT_REAL_EVAL:
        raise Refused("input_format")
    try:
        g3, _ = read_hashed(a.runner_output, None, "runner_output")
        inputs, _ = read_hashed(a.runner_inputs, None, "runner_inputs")
        h1h2, sha_h = read_hashed(a.h1h2_output, None, "h1h2_output")
    except (OSError, ValueError) as e:
        raise Refused("runner_files", str(e)) from None
    scm = read_export(a.scm_eval_out, a.scm_replicates, "scm")
    real = read_export(a.real_eval_out, a.real_replicates, "real")
    for exp, copies in ((scm, (runlist.get("b6") or {}).get("copies")), (real, real_eval.get("copies"))):
        root = Path(a.copies_root) if a.copies_root else REPO_ROOT / "results" / "raw" / "gates-eval" / str(
            exp.rp.index.get("run_id")) / "inputs"
        try:
            exp.copies, exp.copy_shas = copy_paths(exp, copies, root)
        except (G3Error, OSError):
            exp.copies, exp.copy_shas = None, None  # "same inputs" false; the table cannot be rebuilt
    runner_id = g3.get("run_id")
    dry = a.run_id.startswith("dry-") and isinstance(runner_id, str) and runner_id.startswith("dry-")
    Bp, Bm = b_values(inputs, scm, real, dry)
    shas = {"runlist": sha_rl, "real_eval": sha_re, "top2": sha_t2, "h1h2": sha_h,
            **{f"scm.{k}": v for k, v in scm.shas.items()}, **{f"real.{k}": v for k, v in real.shas.items()}}
    design = {"scm": design_config_sha((runlist.get("b6") or {}).get("design_config"), Path(a.runlist), dry),
              "real": design_config_sha(real_eval.get("design_config"), Path(a.runlist), dry)}
    return World(run_id=a.run_id, runlist=runlist, real_eval=real_eval, top2=top2, scm=scm, real=real, g3=g3,
                 inputs=inputs, h1h2=h1h2, raw_root=Path(a.raw_root),
                 committed_root=None if a.committed_root is None else Path(a.committed_root), dry=dry, B_primary=Bp,
                 B_members=Bm, shas=shas, design_shas=design)


def export_view(exp: Export) -> dict:
    """15.1 item 1's E, the compared keys only, from the export's own files."""
    idx = exp.rp.index
    return {"run_id": idx.get("run_id"), "meta_sha256": exp.shas["meta.json"],
            "summary_sha256": exp.shas.get("summary.json", MISSING),
            "replicates_json_sha256": exp.shas["replicates.json"], "fingerprint": exp.fingerprint, "B": idx.get("B"),
            "prereg_sha256": idx.get("prereg_sha256"), "input_runs": idx.get("input_runs"),
            "copies": MISSING if exp.copy_shas is None else {k: {"sha256": v} for k, v in exp.copy_shas.items()}}


def inputs_view(w: World) -> dict:
    """What 15.1 item 1 compares, as this program reads it (``B``'s first two entries are the runner's own)."""
    Bs, Br = w.scm.rp.index.get("B"), w.real.rp.index.get("B")
    return {"prereg_version": PREREG_AMENDED,
            **{k: {"sha256": w.shas[k]} for k in ("runlist", "real_eval", "top2", "h1h2")},
            "exports": {"scm": export_view(w.scm), "real": export_view(w.real)},
            "design_configs": {k: {"sha256": v} for k, v in w.design_shas.items()},
            "B": {"primary_tests": w.B_primary, "members_1_4_8_17": w.B_members, "members_5_7": Bs,
                  "tau": None if Bs is None or Br is None else min(Bs, Br), "h3_h4": {"scm": Bs, "real": Br}},
            "seed_labels": dict(SEED_LABELS)}


E_COMPARED = ("run_id", "meta_sha256", "summary_sha256", "replicates_json_sha256", "fingerprint", "B",
              "prereg_sha256", "input_runs", "copies")


def h1h2_replicate_lengths(h1h2: dict) -> list[int]:
    """The length of every bootstrap replicate array in the H1/H2 file's readings (15.1 item 2)."""
    out = []
    for reading in (get(h1h2, "readings") or {}).values() if isinstance(get(h1h2, "readings"), dict) else []:
        for test in (get(reading, "tests") or {}).values() if isinstance(get(reading, "tests"), dict) else []:
            reps = get(test, "bootstrap.replicates")
            if reps is not MISSING:
                out.append(len(reps) if isinstance(reps, list) else -1)
    return out


def same_inputs(ch: Checks, w: World) -> None:
    """15.1 item 1's comparison, exactly; then item 2's B rules and the files' own consistency."""
    mine, run = inputs_view(w), w.inputs
    for k in ("runlist", "real_eval", "top2", "h1h2"):
        ch.put(LINE_SAME, f"{k}.sha256", agree_exact(get(run, f"{k}.sha256"), mine[k]["sha256"]))
    for side in ("scm", "real"):
        for k in E_COMPARED:
            rv, mv = get(run, f"exports.{side}.{k}"), mine["exports"][side][k]
            if k == "copies":
                if isinstance(rv, dict) and mv is not MISSING:
                    rv = {ck: get(cv, "sha256") for ck, cv in rv.items()}
                    mv = {ck: cv["sha256"] for ck, cv in mv.items()}
                    ok = rv == mv
                    ch.put(LINE_SAME, f"exports.{side}.copies", (ok, None if ok else R_DIFFERS))
                    continue
                ch.put(LINE_SAME, f"exports.{side}.copies", (False, R_ABSENT_HERE if mv is MISSING else R_DIFFERS))
                continue
            ch.put(LINE_SAME, f"exports.{side}.{k}", agree_exact(rv, mv))
        ch.put(LINE_SAME, f"design_configs.{side}.sha256",
               agree_exact(get(run, f"design_configs.{side}.sha256"), mine["design_configs"][side]["sha256"]))
    for k in ("prereg_version", "B", "seed_labels"):
        ch.put(LINE_SAME, k, agree_exact(run.get(k, MISSING), mine[k]))
    # item 2: the H1/H2 file's B and its arrays' length are the runner's B; A11's rule in a dry run (own choice 4)
    ch.put(LINE_SAME, "h1h2.B", agree_exact(w.h1h2.get("B", MISSING), w.B_primary))
    lengths = h1h2_replicate_lengths(w.h1h2)
    ch.put(LINE_SAME, "h1h2.replicate_lengths", bool(lengths) and all(n == w.B_primary for n in lengths))
    if w.dry:
        Bs, Br = w.scm.rp.index.get("B"), w.real.rp.index.get("B")
        ch.put(LINE_SAME, "dry_run_b_rule", w.B_members == min(w.B_primary, B_MEMBERS) and Bs == w.B_primary
               and Br == w.B_primary)
    # the files' own consistency
    ch.put(LINE_SAME, "g3.format", agree_exact(w.g3.get("format", MISSING), FORMAT_G3))
    ch.put(LINE_SAME, "h1h2.format", agree_exact(w.h1h2.get("format", MISSING), FORMAT_H1H2))
    ch.put(LINE_SAME, "h1h2.run_id", agree_exact(w.h1h2.get("run_id", MISSING), w.g3.get("run_id")))
    ch.put(LINE_SAME, "real_eval.runlist_sha256", agree_exact(w.real_eval.get("runlist_sha256", MISSING),
                                                               w.shas["runlist"]))
    ch.put(LINE_SAME, "real_eval.input_runs",  # 15.3 item 2
           agree_exact(w.real_eval.get("input_runs", MISSING), w.real.rp.index.get("input_runs")))


def rederive(a: argparse.Namespace, errors: list[str], h1_points: int = H1_POINTS) -> tuple[Checks, dict]:
    """Everything after the arguments; returns the sub-checks and the report's other fields."""
    w = load_world(a)
    ch = Checks()
    same_inputs(ch, w)
    tests: dict[str, TestResult] = {}
    for name in FAMILY:
        try:
            t = compute_boot(w, name)
        except Exception:
            errors.append(f"[{name}]\n{traceback.format_exc()}")
            ch.fail(name, "computed", R_NOT_COMPUTED)
            continue
        tests[name] = t
        try:
            compute_mixed(w, t, h1_points=h1_points)
        except Exception:  # only this test's mixed side is not computed (own choice 10)
            errors.append(f"[{name} mixed side]\n{traceback.format_exc()}")
            t.mixed, t.mixed_computed = None, False
    rows, hb, hm = my_test_rows(tests)
    for t, row in zip([tests[n] for n in FAMILY if n in tests], rows):
        compare_test(ch, t, row, w.runner_test(t.name), holm_boot=hb is not None, holm_mixed=hm is not None)
    if hb is None:  # Holm needs all 8 bootstrap evidences
        ch.fail(LINE_HOLM_BOOT, "computed", R_NOT_COMPUTED)
    if hm is None:  # and all 8 mixed sides
        ch.fail(LINE_HOLM_MIXED, "computed", R_NOT_COMPUTED)
    for name in H1H2_TESTS:  # the review's point 3
        if name in tests:
            ch.put(name, "h1h2.replicates", agree_replicates(
                get(w.h1h2, f"readings.primary.tests.{name}.bootstrap.replicates"), tests[name].boot.reps))
    if hm is not None:  # the review's point 6, report-only: the line's rule is unchanged
        mark_within_fit(ch, tests, {n: w.runner_test(n) for n in FAMILY})
    fam = (agree_exact(w.g3.get("family", MISSING), list(FAMILY)))
    order = [r.get("name") if isinstance(r, dict) else None for r in (get(w.g3, "primary.tests") or [])] \
        if isinstance(get(w.g3, "primary.tests"), list) else MISSING
    for line in (LINE_HOLM_BOOT, LINE_HOLM_MIXED):
        ch.put(line, "family", fam)
        ch.put(line, "tests_order", agree_exact(order, list(FAMILY)))
    members: dict[str, MemberResult] = {}
    for name in MEMBERS:
        try:
            members[name] = compute_member(w, name)
        except Exception:
            errors.append(f"[{name}]\n{traceback.format_exc()}")
            ch.fail(name, "computed", R_NOT_COMPUTED)
    if len(members) == len(MEMBERS):
        for m, row in zip([members[n] for n in MEMBERS], my_member_rows(members)):
            compare_member(ch, m, row, w.runner_member(m.name), w.g3)
    else:  # BH needs all 17: the computed members are compared on their own fields only
        for m in members.values():
            compare_member(ch, m, partial_member_row(m), w.runner_member(m.name), w.g3, bh_ran=False)
        ch.fail(LINE_BH, "computed", R_NOT_COMPUTED)
    morder = [r.get("name") if isinstance(r, dict) else None for r in (get(w.g3, "primary.members") or [])] \
        if isinstance(get(w.g3, "primary.members"), list) else MISSING
    ch.put(LINE_BH, "members_order", agree_exact(w.g3.get("members_order", MISSING), list(MEMBERS)))
    ch.put(LINE_BH, "members_rows_order", agree_exact(morder, list(MEMBERS)))
    h1 = tests.get("h1_slope")
    h1_codes = (h1.info.get("h1_reference") if h1 is not None else None) or \
        {"kept_start": "not_rederived" if h1 is not None and h1.mixed_not_rederived else "not_computed"}
    extra = {"runner_run_id": w.g3.get("run_id") if isinstance(w.g3.get("run_id"), str) else None,
             "mixed_not_rederived": {n: "not supported (mixed model failed)" for n, t in tests.items()
                                     if t.mixed_not_rederived},
             "h1_reference": dict(h1_codes), "inputs_sha256": w.shas}
    return ch, extra


# ============================================================================================== command line
class _ArgError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise _ArgError(message)

    def exit(self, status=0, message=None):
        raise _ArgError(message or f"exit {status}")


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = _Parser(prog="analysis.g3_rederive", add_help=False, allow_abbrev=False)
    for name in ("--run-id", "--runlist", "--runlist-sha256", "--real-eval", "--real-eval-sha256", "--top2",
                 "--top2-sha256", "--scm-eval-out", "--scm-replicates", "--real-eval-out", "--real-replicates",
                 "--runner-output", "--runner-inputs", "--h1h2-output"):
        p.add_argument(name, required=True)
    p.add_argument("--raw-root", default=str(REPO_ROOT / "results" / "raw" / "loops"))
    p.add_argument("--committed-root", default=str(REPO_ROOT / "results" / "loops"))  # partition.json (15.1 item 14)
    p.add_argument("--copies-root", default=None)
    return p.parse_args(list(argv))


def out_root() -> Path:
    """This checkout's ``results/raw/g3-rederive/`` (gitignored), from this file's location."""
    return Path(__file__).resolve().parent.parent / "results" / "raw" / "g3-rederive"


# harness.runner.RUN_ID_RE (harness/runner.py:133), held as a copy so that the command does not import the whole
# harness (machines, slots, sandbox); a test checks the two are the same pattern
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")


def run_id_ok(run_id: str) -> bool:
    return isinstance(run_id, str) and bool(RUN_ID_RE.fullmatch(run_id))


def console(values: dict, suffixes: dict) -> list[str]:
    return [f"{line}: {'true' if values.get(line) else 'false'}{suffixes.get(line, '')}" for line in LINES]


def _emit(lines: list[str], stream) -> None:
    try:
        stream.write("\n".join(lines) + "\n")
        stream.flush()
    except Exception:
        pass


def _write_json(path: Path, obj) -> None:
    path.write_bytes((json.dumps(obj, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def _meta(run_id: str, started: str, t0: float, c0: float, exit_reason: str, shas: dict) -> dict:
    meta = {"experiment": "g3-rederive", "run_id": run_id, "generated_by": "analysis/g3_rederive.py",
            "interface_sha256": INTERFACE_SHA256, "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "wall_seconds": time.monotonic() - t0,
            "cpu_seconds": time.process_time() - c0, "exit_reason": exit_reason, "tokens": 0, "cost_usd": 0,
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
            "packages": {"numpy": np.__version__, "scipy": _pkg_version("scipy")},
            "script_sha256": sha256_file(Path(__file__)), "inputs_sha256": shas}
    try:
        from harness.gitstate import git_state

        g = git_state(REPO_ROOT)
        meta["git"] = {"commit": g.get("git_commit"), "dirty_tracked": g.get("git_dirty_tracked")}
    except Exception as e:  # recorded, never fatal
        meta["git"] = {"error": type(e).__name__}
    return meta


def _pkg_version(mod: str) -> str | None:
    try:
        return getattr(sys.modules.get(mod), "__version__", None)
    except Exception:
        return None


def main(argv: Sequence[str] | None = None, *, h1_points: int = H1_POINTS) -> int:
    out = sys.stdout
    try:
        a = parse_args(sys.argv[1:] if argv is None else argv)
        if not run_id_ok(a.run_id):
            raise _ArgError("run id")
        out_dir = out_root() / a.run_id
        out_dir.mkdir(parents=True, exist_ok=False)
    except BaseException:
        _emit(console({}, {}), out)
        return EXIT_FALSE
    started, t0, c0 = datetime.now(timezone.utc).isoformat(), time.monotonic(), time.process_time()
    errors: list[str] = []
    values: dict = {}
    suffixes: dict = {}
    report: dict = {"format": FORMAT_REPORT, "run_id": a.run_id, "interface_sha256": INTERFACE_SHA256,
                    "not_rederived": {"always": list(NOT_REDERIVED_ALWAYS), "h1_reference": H1_REFERENCE_TEXT},
                    "reasons": []}
    exit_reason, shas = "done", {}
    buf_out, buf_err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")  # every warning to errors.txt, once per place
        try:
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                ch, extra = rederive(a, errors, h1_points=h1_points)
            values = {line: ch.ok(line) for line in LINES if line != LINE_ALL}
            values[LINE_ALL] = all(values.values())
            suffixes = {n: MIXED_SUFFIX for n in extra["mixed_not_rederived"]}
            shas = extra["inputs_sha256"]
            report.update(checks=ch.by_line, runner_run_id=extra["runner_run_id"],
                          h1_reference=extra["h1_reference"])
            report["not_rederived"]["mixed"] = extra["mixed_not_rederived"]
        except Refused as e:
            exit_reason = f"refused: {e.code}"
            report["reasons"].append(e.code)
            errors.append(traceback.format_exc())
        except BaseException:
            exit_reason = "exception"
            report["reasons"].append("exception")
            errors.append(traceback.format_exc())
    if buf_out.getvalue() or buf_err.getvalue():  # printed while computing: kept off the console, never written
        values[LINE_ALL] = False
        report["reasons"].append(R_OUTPUT)
    report["lines"] = {line: bool(values.get(line)) for line in LINES}
    report["verdict"] = bool(values.get(LINE_ALL))
    text = ["g3_rederive: errors.txt (gitignored; it may hold values or loop ids)",
            f"verdict: {'true' if report['verdict'] else 'false'}"]
    for e in errors:
        text += ["exception:", e.rstrip()]
    for wmsg in caught:
        text += ["warning:", f"{wmsg.category.__name__}: {wmsg.message}"]
    try:
        _write_json(out_dir / "report.json", report)
        (out_dir / "errors.txt").write_bytes(("\n".join(text) + "\n").encode("utf-8"))
        _write_json(out_dir / "meta.json", _meta(a.run_id, started, t0, c0, exit_reason, shas))
    except BaseException:
        values = {}
    _emit(console(values, suffixes), out)
    return EXIT_TRUE if values.get(LINE_ALL) else EXIT_FALSE


if __name__ == "__main__":
    raise SystemExit(main())
