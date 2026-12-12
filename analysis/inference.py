"""Inference for PREREG's decision rule: bootstrap p-values and intervals, TOST bands, Holm, and the estimators of the
primary contrasts that need code of their own (PLAN §10 "Inference" and "Multiplicity"; ``docs/prereg-freeze-list.md``
Part 1 items 3, 9 and 11, Part 3 rows 2, 7 and 49, and the new rows 79 "E1's pre-loop noise", 84 "Estimators for the
ratio-type primary predictions" and 85 "The H1 slope estimator"; all decided by the researcher on 2026-10-15,
``results/decisions.md`` "2026-10-15 (later)").

A library: nothing here reads a file. ``reads`` turns loops.jsonl lines (``analysis/loop_summary.py``) into per-loop
values, and every estimator takes those. No Docker, no key, no master seed, and no gate score: a gate contrast's
bootstrap replicates come from the gate evaluator, and this module only turns replicates into p-values and decisions.

- **Resampling.** ``analysis/loop_summary.py``'s two-stage cluster bootstrap (``cluster_indices``, seeded by its
  ``_rng`` from 20261016): instances with replacement, then units with replacement within each drawn instance. A unit
  is a loop for a statistic of one arm at one n, and an (instance, draw) cell for a statistic that combines arms or n
  (the H1 slope, paired contrasts, E1's adjustment): a drawn cell brings every loop of that draw, so the common random
  numbers that arms and n share stay together (PLAN §10: "Arms share draws"). A replicate is held as unit
  multiplicities (``weights``), so every statistic is a weighted sum. ``BOOTSTRAP`` (2,000) replicates for descriptive
  and secondary readings, ``PRIMARY_BOOTSTRAP`` (20,000) for the primary contrasts (row 2 (ii)).
- **Intervals.** Equal-tailed percentile intervals (``np.quantile``'s default, as in loop_summary and
  ``gates/evaluate.py``): 95% and 90% (``LEVELS``), and the level of any Holm step.
- **p-values** (``Boot.p``): the inversion of that percentile interval. One-sided, against the alternative θ > θ0,
  p = (1 + #{θ* ≤ θ0}) / (B + 1), and with ≥ against θ < θ0; two-sided, p = min(1, 2 × the smaller one-sided p). So
  p < α when the equal-tailed (1 − α) interval excludes θ0 (two-sided), up to the 1 / (B + 1) granularity and the
  quantile's interpolation; the + 1 keeps p above 0. The other standard choice, a null-centred ("shift") p-value from
  the replicates' spread around the point estimate, is not used, because it does not match the percentile intervals
  the decisions read. (Claude's choice, flagged for PREREG's text.)
- **Claims** (row 2 (i)): ``band`` (lo < θ < hi; TOST, p = the larger of the two one-sided p-values), ``at_least``
  (θ > X), ``at_most`` (θ < X), ``nonzero`` (θ ≠ 0, two-sided; with ``point_at_least`` the point must also reach it,
  H4's FPR cut; with ``side`` the interval must exclude 0 on that side, p = 2 × that side's one-sided p). At level α
  a band claim is met when the (1 − 2α) interval lies inside the band (α = 0.05: item 3's 90% interval), an at-least
  claim when that interval's lower end is above X, an at-most claim when its upper end is below X, and a nonzero
  claim when the (1 − α) interval excludes 0 (on its ``side``, if given). H4's cut (``H4_CUT``; open-items item 6) is
  ``nonzero(point_at_least=0.30, side="positive")``: both methods' evidence is oriented so that a positive value
  means the gate promotes fewer false edits than greedy, and the 30% point is read on row 86's ratio
  (``Evidence.condition_point``).
- **Holm** (rows 2 and 7; ``holm_decide``): the tests are ordered by p-value, test j of m (from 0) is judged at
  α / (m − j) on its own interval check, and the first test whose interval check fails (its null is not rejected)
  stops the procedure (every later test fails). A point condition (H4's FPR cut: the point must also reach 30%) is
  not part of that check: it decides only whether its own test passes, and Holm goes on past a test that rejects its
  null but misses its point, since missing a point threshold is not a failure to reject a null. Holm-adjusted p-values
  (``holm``) are given beside it; secondary statements use Benjamini-Hochberg at q = 0.1 (``bh``, ``bh_decide``,
  row 2 (iii)): a secondary claim passes when its BH-adjusted p is at most q and its point condition holds.
- **Roles** (``PRIMARY``, ``SECONDARY``, ``DESCRIPTIVE``): every statement a function here returns carries its role.
  The 8 primary tests go to ``decide`` (Holm); secondary claims to ``bh_decide`` (BH at q = 0.1, PLAN §10's
  "secondary contrasts", labelled as PLAN labels them: "Secondary contrasts use Benjamini-Hochberg at q = 0.1 and are
  labelled exploratory"; the researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 7: labelled
  exploratory while pre-specified, so ``SECONDARY`` says "secondary, exploratory, pre-specified"); descriptive
  readings are in no test and no BH family. H3's Occam statement (open-items item 3): the pooled TOST is secondary,
  each n descriptive (``occam_statement``); judged by BH at q = 0.1, it passes at best on an 80% interval. H1's log-K
  statement (open-items item 4): the mean per-loop slope is secondary, the per-K means descriptive (``h1_logk``).
  Row 79's adjusted E1 (``e1_adjusted``) is ``DESCRIPTIVE``: reported with its interval beside E1, as a pre-specified
  estimate with no test, outside BH (docs/prereg-open-items-2.md item 6, decided 2026-10-15).
- **Undefined replicates count against the claim** (docs/prereg-open-items-2.md item 5, decided 2026-10-15): in every
  statistic that a claim is judged on (primary or secondary), a replicate where the statistic has no value (H4's
  ratio when greedy's FPR is 0, H1's slope when a per-n mean is ≤ 0, a gate quantity the export marks NaN) counts
  against the claim (``Boot(undefined="against")``: in both tails of every p-value and at both ends of every
  interval) and its share is reported (``Boot.summary``'s ``undefined_share``). Descriptive readings (the share and
  F0/F1 ratios beside their contrasts) leave them out and count them (``undefined="drop"``). Item 5 says "every
  confirmatory statistic"; applying it to the BH secondaries too (exploratory by item 7: H1's log-K slope, the pooled
  Occam TOST) is Claude's reading, the conservative one, flagged for PREREG.
- **The primary settings are checked, not assumed** (``require_setting``): H2's share and TPE comparison and H3's F0
  against F1 take reads at n = 200, K = 100 only (``CONTRAST_N``, ``CONTRAST_K``), and H1's slope reads at K = 100
  (``H1_K``); rows of another n or read K are refused, never pooled.
- **Bootstrap and mixed model** (item 3; PLAN §10 "agree in sign and significance"; ``decide``): Holm runs once on
  the bootstrap's evidence and once on the mixed model's (Wald, ``Wald``, from ``analysis/mixed_model.py``). A claim
  is "supported" when it passes both, "not supported (methods disagree)" when it passes one, and "not supported" when
  it passes neither. A claim that passes one run and fails the other only because that run's Holm had stopped before
  reaching it, its own interval check passing there, is "not supported (Holm stopped in the bootstrap run)" or "not
  supported (Holm stopped in the mixed-model run)" instead (PREREG section 3.1, Claude's choice 57: each method's own
  interval check is reported beside its Holm outcome, ``holm_decide``'s ``interval_check`` and ``holm_stopped``). A
  test with no mixed-model analogue (H4's τ, item 9) keeps its place in the mixed-model run with its bootstrap
  evidence, so both runs hold the same family, and is judged on its bootstrap run alone ("bootstrap only"). A mixed
  model that failed (``MixedFailed``; one rule for every mixed model, docs/prereg-open-items-2.md item 4: no
  convergence, a Hessian that is not positive definite, or the log-link model's quadrature check above tolerance at
  the most nodes; ``mixed_model.apply_failure_rule``) makes the claim "not supported (mixed model failed)" whatever
  the bootstrap shows, with no refit; in the mixed-model Holm run it holds its place with p = 1 (it ranks last and
  rejects nothing), so it removes only its own claim. A mixed-model estimate that is present but fails its interval
  check is another matter: like any failed check it stops that Holm run for every test ranked after it, so it can
  remove other claims too. A test that cannot be computed for a method (``NotTestable``, or evidence with no
  full-sample point: H4's cut undefined, every H3 best-gate candidate undefined on the mixed-model side, τ on fewer
  than 6 gates; PREREG section 3.1, Claude's choice there) holds its place in that run with p = 1 in the same way and
  is "not supported (not testable)".
- **The mixed models' reference distribution** (the researcher's decision of 2026-10-17 on
  docs/prereg-open-items-3.md item 3): every mixed model's Wald test uses a t reference on instances − 1 degrees of
  freedom, instances being the number of distinct instances (clusters) in that fit (11 with 12 instances; ``Wald``
  with ``df``, set by ``analysis/mixed_model.py``, which refuses a t reference with fewer than 2 instances), as H4's
  already uses one on datasets − 1 (5 with 6 datasets; docs/prereg-open-items-2.md item 2). The reason: with 12
  instances (6 datasets for H4) the two-stage percentile cluster bootstrap is itself mildly anti-conservative at the
  small Holm levels, and a normal-reference mixed model is lenient in the same direction, so requiring both methods
  does not restore the level; the family-wise error does not rest on the bootstrap side alone, as the earlier rule
  said. That earlier rule was row 49's normal reference (``df`` None, as statsmodels' MixedLM reports), kept by
  docs/prereg-open-items-2.md item 3, whose declined alternative, this t reference, was taken on 2026-10-17. It costs
  some power: the multiplier of a minimum detectable difference goes from 2.80 to about 3.04 (t at 97.5% on 11 df,
  2.20, plus 0.84).
- **H3's best gate at n = 200** (the researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1): the
  mixed-model side tests the full-sample best of H3's two named gates at α_j / 2 (``Evidence.multiplicity`` 2:
  p = min(1, 2p), the interval check on the equal-tailed (1 − α_j) interval for its "at least 5 pp" claim), a
  Bonferroni over the two gates, so that side holds the level on its own; the bootstrap keeps its re-selection in
  every replicate. The pooled n ≥ 2,000 stratum is unchanged (``mixed_model.h3_best_gate_contrast``).
- **Estimators.** ``h1_slope`` (row 85), ``h1_logk`` (open-items item 4), ``h2_share`` and ``paired`` / ``f0_f1``
  (row 84), ``h4_loop_counts`` / ``h4_cut_boot`` (row 86; open-items item 6), ``e1_adjusted`` (row 79, item 11; its
  estimator ``adjusted_by_n`` also gives the V′ placebo's adjusted reading, row 78, ``analysis/vprime_placebo.py``),
  and ``mean_boot`` for any per-loop contrast; each docstring states its definition.
- **Replicates from elsewhere** (``replicate_evidence``, ``h4_cut_from_replicates``, ``occam_statement``): p-values,
  intervals and claims from a point and a 1-D array of bootstrap replicates, whatever produced them.
- **The evaluator's export** (open-items item 12; ``gates.evaluate.Replicates``, format
  ``bottomless-gate-replicates-v2`` of ``m1/prefreeze-gates``: one joint draw of (instance, draw) cells per
  evaluation, docs/prereg-open-items-2.md item 1; ``check_export``, ``export_evidence``, ``export_multiplicities``,
  ``h4_cut_from_export``, ``occam_from_export``): the reader side, written against that object's interface
  (``index``, ``reps``, ``point``, ``strata``, ``same_edits``, ``pairs``, ``pair_reps``, ``pair_point``) without
  importing it, since this branch does not carry it. A primary contrast needs B >= 20,000, and every read a claim is
  judged on (primary, or the BH-secondary pooled Occam TOST) an export of loop records of one data namespace from a
  run that is not exploratory (one loop per cell and n), evaluated under the frozen settings and the frozen PREREG,
  both passed in (``check_export``; the review of 2026-10-16). H4's
  reader takes the chosen gate's and greedy's ``native_fpr`` from the export, on the same resamples
  (``h4_cut_from_export``); with the per-loop counts (required) it also rebuilds the resamples by the export's
  documented rule (step 5 of its docstring: ``export_multiplicities``, the generator and draw order of
  ``gates.evaluate.cluster_multiplicities`` over the index's cells) and checks that they reproduce both arrays
  replicate by replicate. H3's Occam statement reads the export's pair arrays on the edits both gates carry
  (``occam_from_export``; docs/prereg-open-items-2.md item 7).
- **H4's two bootstrap routes give the same replicates.** ``h4_cut_boot`` (from per-loop counts with each loop's draw)
  resamples exactly as the evaluator's real-data export does (``H4_SEED_PARTS``: the seed string
  ``20261016/bootstrap/real/joint``; the (dataset, draw) cells in the export's order, datasets as the clusters, each
  loop taking its cell's multiplicity), so on the same edits and cells (``h4_cut_boot`` requires the evaluation's
  cells, the export's ``index["cells"]``: a loop with no accepted edit is drawn there as an empty unit of its
  dataset) the two routes agree replicate by replicate and cannot give two verdicts.
  docs/prereg-open-items-2.md item 7 has the primary contrasts come from a 20,000-replicate evaluator run, which
  Claude reads as naming the export as H4's evidence, with ``h4_cut_boot`` as the independent check (flagged for
  PREREG's text).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from analysis import loop_summary as ls

BOOTSTRAP, SEED = ls.BOOTSTRAP, ls.SEED  # 2,000 replicates from seed 20261016 (descriptive and secondary readings)
PRIMARY_BOOTSTRAP = 20_000  # row 2 (ii): the primary contrasts
ALPHA = 0.05  # family-wise, Holm over the 8 primary tests (item 3; rows 2, 7)
BH_Q = 0.10  # secondary statements (row 2 (iii))
LEVELS = (0.95, 0.90)
H1_K, H1_NS = 100, (200, 2_000, 20_000)
H1_BAND = (-0.65, -0.35)  # PLAN §4 H1: the slope is −0.5 ± 0.15
SHARE = 0.5  # PLAN §4 H2: at least 50% of the validation gain is optimism (n = 200)
TPE_BAND = (-0.5, 0.5)  # H2: LLM optimism within ±0.5 SU of TPE (n = 200; item 4)
F0_FACTOR = 0.7  # H3: F0 reaches at least 70% of F1's true gain
H4_CUT_POINT = 0.30  # H4: the chosen gate cuts real-data FPR vs greedy by at least 30% relative (row 86's ratio)
OCCAM_BAND = (-0.03, 0.03)  # H3: Occam's edit-level AUC within ±0.03 of fresh-seed replay at matched cost
SXX_REL_TOL = 1e-12  # adjusted_by_n: a centred sum of squares this small against the uncentred one is rounding
LOGK_KS = (10, 30, 100, 300)  # H1's log-K statement: the nested reads of the K = 300 loops (open-items item 4)
CONTRAST_N, CONTRAST_K = 200, 100  # H2's share and TPE comparison, H3's F0 against F1: n = 200, K = 100 (PLAN §4)
# H4's bootstrap: the evaluator's one documented seed string for the real-data evaluation's joint draw,
# "<seed>/bootstrap/<seed_namespace>/joint" = 20261016/bootstrap/real/joint (gates.evaluate.bootstrap_seed; the
# researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 1)
H4_SEED_PARTS = ("bootstrap", "real", "joint")

PRIMARY = "primary (Holm over the 8 tests; row 2)"
# docs/prereg-open-items-2.md item 7 (decided 2026-10-15): the secondary claims judged by BH are labelled exploratory,
# as PLAN §10 labels them, while being pre-specified
SECONDARY = "secondary, exploratory, pre-specified (BH at q = 0.1; PLAN §10; row 2 (iii))"
DESCRIPTIVE = "descriptive (no test; not in Holm or BH)"


# claims ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Claim:
    """What a test must show (row 2 (i); module docstring). Build one with ``band``, ``at_least``, ``at_most`` or
    ``nonzero``."""
    kind: str
    lo: float | None = None
    hi: float | None = None
    point_at_least: float | None = None
    side: str | None = None

    def __post_init__(self) -> None:
        need = {"band": (True, True), "at_least": (True, False), "at_most": (False, True), "nonzero": (False, False)}
        if self.kind not in need:
            raise ValueError(f"claim kind must be one of {tuple(need)}, not {self.kind!r}")
        if need[self.kind] != (self.lo is not None, self.hi is not None):
            raise ValueError(f"a {self.kind} claim takes (lo, hi) = {need[self.kind]} (True: given)")
        if self.kind == "band" and not self.lo < self.hi:
            raise ValueError("a band needs lo < hi")
        if self.point_at_least is not None and self.kind != "nonzero":
            raise ValueError("point_at_least goes with a nonzero claim only (H4's FPR cut)")
        if self.side is not None and (self.kind != "nonzero" or self.side not in ("positive", "negative")):
            raise ValueError("side ('positive' or 'negative') goes with a nonzero claim only")


def band(lo: float, hi: float) -> Claim:
    return Claim("band", lo=float(lo), hi=float(hi))


def at_least(x: float) -> Claim:
    return Claim("at_least", lo=float(x))


def at_most(x: float) -> Claim:
    return Claim("at_most", hi=float(x))


def nonzero(point_at_least: float | None = None, side: str | None = None) -> Claim:
    return Claim("nonzero", point_at_least=None if point_at_least is None else float(point_at_least), side=side)


# H4's FPR cut (rows 2, 86; open-items item 6): the interval excludes 0 on the side where the gate is better, and the
# point (row 86's ratio, 1 − FPR_gate / FPR_greedy) is at least 30%
H4_CUT = nonzero(point_at_least=H4_CUT_POINT, side="positive")


# evidence: the bootstrap's replicates or a Wald estimate -------------------------------------------------------------
class Evidence:
    """p-values, intervals and the level-α check of a claim, from ``p_greater`` (one-sided p for θ > x),
    ``p_less`` (for θ < x) and ``interval``. ``condition_point``: where a claim's point condition is read when it is
    not the evidence's own point (H4's mixed model: its Wald estimate is a difference in FPR, its 30% point is read on
    row 86's ratio); None reads it on ``point``. ``multiplicity`` (an integer m ≥ 1; 1 by default, no adjustment): a
    Bonferroni over m candidates of which this evidence is the one chosen, so its test is made at α / m: p is
    min(1, m p) and ``check_level`` judges the claim at α / m (H3's mixed-model side at n = 200, m = 2: the
    researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1,
    ``mixed_model.h3_best_gate_contrast``). ``summary``'s ``met_unadjusted`` (no Holm adjustment) is judged at α / m
    when m > 1, so it is Bonferroni-adjusted though Holm-unadjusted."""
    point: float | None
    condition_point: float | None = None
    multiplicity: int = 1

    def p_greater(self, x: float) -> float:
        raise NotImplementedError

    def p_less(self, x: float) -> float:
        raise NotImplementedError

    def interval(self, level: float) -> tuple[float, float]:
        raise NotImplementedError

    def p(self, claim: Claim) -> float:
        """The claim's p-value, times ``multiplicity`` (at most 1) when that is above 1."""
        raw = self.p_single(claim)
        return raw if self.multiplicity == 1 else min(1.0, self.multiplicity * raw)

    def p_single(self, claim: Claim) -> float:
        """The claim's p-value before ``multiplicity``: TOST for a band, one-sided for at least / at most, two-sided
        (or twice the given side's one-sided p) for nonzero; 1 without a full-sample point."""
        if self.point is None:
            return 1.0
        if claim.kind == "band":
            return max(self.p_greater(claim.lo), self.p_less(claim.hi))
        if claim.kind == "at_least":
            return self.p_greater(claim.lo)
        if claim.kind == "at_most":
            return self.p_less(claim.hi)
        if claim.side == "positive":
            return min(1.0, 2.0 * self.p_greater(0.0))
        if claim.side == "negative":
            return min(1.0, 2.0 * self.p_less(0.0))
        return min(1.0, 2.0 * min(self.p_greater(0.0), self.p_less(0.0)))

    def check_level(self, claim: Claim, alpha: float) -> float:
        """The interval level a claim is judged on at α: 1 − 2α for one-sided and band claims, 1 − α for nonzero; with
        a ``multiplicity`` m above 1, at α / m (1 − 2α / m, or 1 − α / m), so that the check and p ≤ α agree."""
        if self.multiplicity != 1:
            alpha = alpha / self.multiplicity
        return 1.0 - alpha if claim.kind == "nonzero" else 1.0 - 2.0 * alpha

    def rejects(self, claim: Claim, alpha: float) -> bool:
        """The statistical check at α: the claim's null is rejected on its interval (``check_level``). This alone
        decides whether Holm goes on (``holm_decide``)."""
        if self.point is None:
            return False
        lo, hi = self.interval(self.check_level(claim, alpha))
        if claim.kind == "band":
            return claim.lo < lo and hi < claim.hi
        if claim.kind == "at_least":
            return claim.lo < lo
        if claim.kind == "at_most":
            return hi < claim.hi
        if claim.side == "positive":
            return lo > 0.0
        if claim.side == "negative":
            return hi < 0.0
        return lo > 0.0 or hi < 0.0

    def point_ok(self, claim: Claim) -> bool:
        """The claim's point condition (H4's FPR cut: point ≥ ``point_at_least``, read on ``condition_point`` when it
        is set); True for a claim without one."""
        if self.point is None:
            return False
        v = self.point if self.condition_point is None else self.condition_point
        return claim.point_at_least is None or v >= claim.point_at_least

    def passes(self, claim: Claim, alpha: float) -> bool:
        return self.rejects(claim, alpha) and self.point_ok(claim)

    def summary(self, claim: Claim | None = None, alpha: float = ALPHA) -> dict:
        out = {"point": self.point, **{f"ci{round(100 * lv)}": _pair(self.interval(lv)) for lv in LEVELS}}
        if self.condition_point is not None:
            out["condition_point"] = self.condition_point
        if self.multiplicity != 1:
            out["multiplicity"] = self.multiplicity
        if claim is not None:
            out.update(p=self.p(claim), met_unadjusted=self.passes(claim, alpha))
            if self.multiplicity != 1:
                out["p_single"] = self.p_single(claim)
        return out


def _pair(iv: tuple[float, float]) -> list[float | None]:
    """JSON-safe interval ends: an unbounded end is None."""
    return [float(v) if math.isfinite(v) else None for v in iv]


def _quantile(x: np.ndarray, q: float) -> float:
    """``np.quantile``'s default (linear) on an array that may hold ±inf; an infinite neighbour wins."""
    if np.isfinite(x).all():
        return float(np.quantile(x, q))
    s = np.sort(x)
    h = (s.size - 1) * q
    i = int(math.floor(h))
    lo, hi, f = s[i], s[min(i + 1, s.size - 1)], h - i
    if f == 0 or lo == hi:
        return float(lo)
    if not math.isfinite(lo):
        return float(lo)
    if not math.isfinite(hi):
        return float(hi)
    return float(lo + f * (hi - lo))


@dataclass
class Boot(Evidence):
    """A point estimate and its bootstrap replicates (module docstring: p-values, intervals). A NaN replicate is
    undefined: ``"against"`` (the default: docs/prereg-open-items-2.md item 5) counts it against the claim on both
    sides, in both tails of every p-value and at both ends of every interval (H1's slope, row 85: a replicate with a
    per-n mean ≤ 0 counts as outside the band); ``undefined="drop"`` leaves it out (counted in ``n_undefined``), for
    descriptive readings only, which pass it explicitly."""
    point: float | None
    reps: np.ndarray
    undefined: str = "against"

    def __post_init__(self) -> None:
        if self.undefined not in ("drop", "against"):
            raise ValueError("undefined must be 'drop' or 'against'")
        self.reps = np.asarray(self.reps, np.float64)
        self.point = None if self.point is None or not math.isfinite(self.point) else float(self.point)

    B = property(lambda self: int(self.reps.size))
    n_undefined = property(lambda self: int(np.isnan(self.reps).sum()))

    def _tails(self, x: float) -> tuple[int, int, int]:
        ok = self.reps[~np.isnan(self.reps)]
        u = self.reps.size - ok.size if self.undefined == "against" else 0
        return int((ok <= x).sum()) + u, int((ok >= x).sum()) + u, ok.size + u

    def p_greater(self, x: float) -> float:
        le, _, b = self._tails(x)
        return min(1.0, (1 + le) / (b + 1))

    def p_less(self, x: float) -> float:
        _, ge, b = self._tails(x)
        return min(1.0, (1 + ge) / (b + 1))

    def interval(self, level: float) -> tuple[float, float]:
        q = (1.0 - level) / 2.0
        nan = np.isnan(self.reps)
        if self.undefined == "drop":
            ok = self.reps[~nan]
            if ok.size == 0:
                return -math.inf, math.inf
            return _quantile(ok, q), _quantile(ok, 1.0 - q)
        if self.reps.size == 0:
            return -math.inf, math.inf
        return (_quantile(np.where(nan, -np.inf, self.reps), q),
                _quantile(np.where(nan, np.inf, self.reps), 1.0 - q))

    def summary(self, claim: Claim | None = None, alpha: float = ALPHA) -> dict:
        return {**super().summary(claim, alpha), "B": self.B, "undefined": self.n_undefined,
                "undefined_share": self.n_undefined / self.B if self.B else None, "undefined_rule": self.undefined}


@dataclass
class Wald(Evidence):
    """A mixed model's estimate and its standard error: a t reference on ``df`` degrees of freedom, or the normal
    reference (``df`` None, as statsmodels' MixedLM reports). Every mixed model of the decision rule passes a t
    reference: instances − 1 df (``mixed_model``; the researcher's decision of 2026-10-17 on
    docs/prereg-open-items-3.md item 3), H4's datasets − 1; the normal reference stays for the exploratory
    simulations. ``condition_point`` and ``multiplicity``: ``Evidence``'s."""
    point: float | None
    se: float
    df: float | None = None
    condition_point: float | None = None
    multiplicity: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.multiplicity, bool) or not isinstance(self.multiplicity, int) or self.multiplicity < 1:
            raise ValueError(f"multiplicity is an integer >= 1, not {self.multiplicity!r}")

    def _cdf(self, z: float) -> float:
        return float(stats.norm.cdf(z) if self.df is None else stats.t.cdf(z, self.df))

    def _ppf(self, q: float) -> float:
        return float(stats.norm.ppf(q) if self.df is None else stats.t.ppf(q, self.df))

    def p_greater(self, x: float) -> float:
        return 1.0 - self._cdf((self.point - x) / self.se)

    def p_less(self, x: float) -> float:
        return self._cdf((self.point - x) / self.se)

    def interval(self, level: float) -> tuple[float, float]:
        if self.point is None:
            return -math.inf, math.inf
        h = self._ppf(1.0 - (1.0 - level) / 2.0) * self.se
        return self.point - h, self.point + h

    def summary(self, claim: Claim | None = None, alpha: float = ALPHA) -> dict:
        return {**super().summary(claim, alpha), "se": self.se, "df": self.df}


@dataclass
class MixedFailed(Evidence):
    """A mixed model that failed (the one failure rule of docs/prereg-open-items-2.md item 4, extending open-items
    item 5's for H1 to every mixed model: the fit did not converge, its Hessian was not positive definite, or the
    log-link model's quadrature check stayed above tolerance at the most nodes; ``mixed_model.apply_failure_rule``).
    Its evidence is not available: no point, p = 1,
    an unbounded interval, so it never rejects; ``decide`` labels the claim "not supported (mixed model failed)".
    ``why`` says what failed. No refit with another specification is made."""
    why: str
    point: float | None = None

    def __post_init__(self) -> None:
        self.point = None

    def interval(self, level: float) -> tuple[float, float]:
        return -math.inf, math.inf

    def summary(self, claim: Claim | None = None, alpha: float = ALPHA) -> dict:
        return {**super().summary(claim, alpha), "failed": self.why}


@dataclass
class NotTestable(Evidence):
    """A primary test that cannot be computed for one method (PREREG section 3.1's "a test that cannot be computed",
    Claude's choice there): H4's cut undefined on the full sample (the gate accepts none of the real accepted edits,
    or greedy promotes no false edit), every H3 best-gate candidate undefined on the full sample (the mixed-model
    side, ``mixed_model.best_gate`` in ``mixed_model.h3_best_gate_contrast``), τ on fewer than 6 gates. No point,
    p = 1, an unbounded interval, so it never rejects and ranks last in its Holm run; ``decide`` labels the claim
    "not supported (not testable)". ``why`` says what is undefined. Evidence of any other kind without a full-sample
    point (``point`` None, e.g. the bootstrap's cut when FPR_greedy is 0) is read the same way by ``decide``."""
    why: str
    point: float | None = None

    def __post_init__(self) -> None:
        self.point = None

    def interval(self, level: float) -> tuple[float, float]:
        return -math.inf, math.inf

    def summary(self, claim: Claim | None = None, alpha: float = ALPHA) -> dict:
        return {**super().summary(claim, alpha), "not_testable": self.why}


def not_testable(ev: Evidence | None) -> bool:
    """Whether a method's evidence makes its test "not testable" (``NotTestable``): no full-sample point, and not a
    failed mixed model (``MixedFailed``, which has its own status)."""
    return ev is not None and not isinstance(ev, MixedFailed) and ev.point is None


# multiplicity ---------------------------------------------------------------------------------------------------------
def holm(p: Sequence[float], alpha: float = ALPHA) -> dict:
    """Holm's step-down adjustment: in increasing order of p (rank j from 0 of m), adjusted p_(j) =
    max over i ≤ j of min(1, (m − i) p_(i)); rejected when the adjusted p ≤ alpha. ``step_alpha``: each test's own
    step level α / (m − j)."""
    p = np.asarray(p, np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (m - j) * p[i]))
        adj[i] = run
    step = np.empty(m)
    step[order] = alpha / (m - np.arange(m))
    return {"adjusted": adj.tolist(), "reject": (adj <= alpha).tolist(), "step_alpha": step.tolist(),
            "rank": np.argsort(order, kind="stable").tolist()}


def bh(p: Sequence[float], q: float = BH_Q) -> dict:
    """Benjamini-Hochberg: in increasing order of p (rank j from 0 of m), adjusted p_(j) = min over i ≥ j of
    min(1, m p_(i) / (i + 1)); rejected when the adjusted p ≤ q."""
    p = np.asarray(p, np.float64)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 1.0
    for j in range(m - 1, -1, -1):
        i = order[j]
        run = min(run, min(1.0, m * p[i] / (j + 1)))
        adj[i] = run
    return {"adjusted": adj.tolist(), "reject": (adj <= q).tolist()}


def holm_decide(tests: Sequence[tuple[Claim, Evidence]], alpha: float = ALPHA) -> list[dict]:
    """Row 2 (i): Holm over the family, each test judged at its step's level on its own interval check
    (``Evidence.rejects``), in the order of its p-value; the first test that does not reject stops it. A test passes
    when Holm reaches it, it rejects, and its point condition holds (``Evidence.point_ok``); a missed point condition
    fails that test only (module docstring). Per test: p, Holm-adjusted p, rank, step level, the interval it was judged
    on, its own interval check at its step's level whether or not Holm reached it (``interval_check``), whether Holm
    had stopped before reaching it (``holm_stopped``), whether it rejected (Holm reached it and its interval check
    passed), whether its point condition held and whether it passed."""
    p = [ev.p(c) for c, ev in tests]
    h = holm(p, alpha)
    order = np.argsort(np.asarray(p, np.float64), kind="stable")
    out: list[dict] = [{} for _ in tests]
    stopped = False
    for j, i in enumerate(order):
        c, ev = tests[i]
        a = alpha / (len(tests) - j)
        check = ev.rejects(c, a)
        rej = not stopped and check
        out[i] = {"p": p[i], "p_holm": h["adjusted"][i], "rank": j, "step_alpha": a,
                  "interval_level": ev.check_level(c, a), "interval": _pair(ev.interval(ev.check_level(c, a))),
                  "interval_check": check, "holm_stopped": stopped,
                  "rejected": rej, "point_ok": ev.point_ok(c), "passed": rej and ev.point_ok(c)}
        stopped = stopped or not rej
    return out


def bh_decide(tests: Sequence[tuple[str, Claim, Evidence]], q: float = BH_Q) -> list[dict]:
    """Row 2 (iii): the secondary claims as one Benjamini-Hochberg family at q (the family is what the caller passes;
    its membership is PREREG's list of secondary claims). A claim passes when its BH-adjusted p (``bh``, on the same
    p-values as Holm's: TOST, one-sided, or sided nonzero) is at most q and its point condition holds. Per claim: its
    name, role, p, BH-adjusted p, whether it rejected, whether its point condition held and whether it passed."""
    names = [n for n, _, _ in tests]
    if len(set(names)) != len(names):
        raise ValueError("secondary claim names must be distinct")
    p = [ev.p(c) for _, c, ev in tests]
    adj = bh(p, q)["adjusted"] if tests else []
    return [{"name": n, "role": SECONDARY, "claim": c.__dict__, "p": pv, "p_bh": a, "q": q, "rejected": a <= q,
             "point_ok": ev.point_ok(c), "passed": a <= q and ev.point_ok(c), "evidence": ev.summary(c)}
            for (n, c, ev), pv, a in zip(tests, p, adj)]


@dataclass
class Test:
    """One primary test: its claim, the bootstrap's evidence and the mixed model's (None: no mixed-model analogue,
    judged on the bootstrap alone, H4's τ, item 9; ``MixedFailed``: the mixed model failed, the failure rule of
    docs/prereg-open-items-2.md item 4; ``NotTestable``: the test cannot be computed for that method)."""
    name: str
    claim: Claim
    boot: Evidence
    mixed: Evidence | None = None


def holm_stopped_in(r: dict) -> bool:
    """Whether a test's result in one Holm run (``holm_decide``) failed only because that run had stopped before
    reaching it: Holm had stopped (``holm_stopped``), and its own interval check at its step's level and its point
    condition both held, so it would have passed had the run reached it."""
    return bool(r["holm_stopped"] and r["interval_check"] and r["point_ok"])


def decide(tests: Sequence[Test], alpha: float = ALPHA) -> list[dict]:
    """Item 3 and row 2: Holm on the bootstrap's and on the mixed model's evidence, and the claim's status (module
    docstring). The family is what the caller passes: PREREG's 8 primary tests (row 7). A test that cannot be
    computed for either method (``not_testable``: ``NotTestable``, or evidence without a full-sample point) stays in
    both Holm runs with p = 1 and is "not supported (not testable)"; ``not_testable`` lists the methods concerned.

    **The "Holm stopped" status** (PREREG section 3.1, Claude's choice 57; no rule changes): each method's own
    interval check is reported beside its Holm outcome (``interval_check`` and ``holm_stopped`` in its result, from
    ``holm_decide``). A claim that passes one method's run, and fails the other's only because that run's Holm had
    stopped before reaching it, its own interval check (and point condition) passing there (``holm_stopped_in``), is
    "not supported (Holm stopped in the bootstrap run)" or "not supported (Holm stopped in the mixed-model run)", not
    "not supported (methods disagree)", so the label does not put the cause on the claim's own evidence. Only that
    case changes its label: a claim that passes neither run stays "not supported", whatever stopped, and the
    bootstrap-only, failed and not-testable statuses are as before."""
    if len({t.name for t in tests}) != len(tests):
        raise ValueError("test names must be distinct")
    b = holm_decide([(t.claim, t.boot) for t in tests], alpha)
    m = holm_decide([(t.claim, t.mixed if t.mixed is not None else t.boot) for t in tests], alpha)
    out = []
    for t, rb, rm in zip(tests, b, m):
        untestable = [k for k, ev in (("bootstrap", t.boot), ("mixed", t.mixed)) if not_testable(ev)]
        if untestable:
            status = "not supported (not testable)"
        elif t.mixed is None:
            status = ("supported" if rb["passed"] else "not supported") + " (bootstrap only)"
        elif isinstance(t.mixed, MixedFailed):
            status = "not supported (mixed model failed)"
        elif rb["passed"] and rm["passed"]:
            status = "supported"
        elif rb["passed"] or rm["passed"]:
            other, run = (rm, "mixed-model") if rb["passed"] else (rb, "bootstrap")
            status = (f"not supported (Holm stopped in the {run} run)" if holm_stopped_in(other) else
                      "not supported (methods disagree)")
        else:
            status = "not supported"
        out.append({"name": t.name, "role": PRIMARY, "claim": t.claim.__dict__, "status": status,
                    "bootstrap_only": t.mixed is None, "not_testable": untestable,
                    "bootstrap": {**t.boot.summary(t.claim, alpha), **rb},
                    "mixed": None if t.mixed is None else {**t.mixed.summary(t.claim, alpha), **rm}})
    return out


# per-loop values ------------------------------------------------------------------------------------------------------
def reads(rows: Iterable[dict], K: int = H1_K, *, drop_truncated: bool = False,
          skipped: list | None = None) -> list[dict]:
    """Per done loop with a read at K whose T_K is known (loops.jsonl lines): its keys and, in metric units (nats)
    and in SU (σ0 / √n of its draw), the validation gain ``vgain`` = V_0 − V_K, the true gain ``tgain`` = T_0 − T_K
    (E2) and the optimism ``O`` = vgain − tgain (E1), plus ``x`` = (V_0 − T_0) / (σ0 / √n), the index-0 candidate's
    own validation excess in SU (row 79). The keys include the loop's setting: its disclosure, its own K budget
    (``loop_K``; ``K`` is the read's), §5.9's ``setting_id`` and ``variant_id``, and its machine, so that a caller can
    still tell D1 from D2 loops, or K = 100 from K = 300 loops, of one arm on the same cells (``arm_of``).
    ``drop_truncated`` leaves out reads flagged truncated (§4.5). A loop left out is appended to ``skipped`` as
    (run_id, loop_id, why)."""
    out = []
    for r in rows:
        e = next((e for e in r.get("reads") or [] if e.get("K") == K), None)
        why = ("not done" if not r.get("done") else f"no read at K = {K}" if e is None else
               "T_K unknown" if e.get("T_K") is None else "no sigma0" if not r.get("sigma0_ll") else
               "truncated" if drop_truncated and e.get("truncated") else None)
        if why is not None:
            if skipped is not None:
                skipped.append((r.get("run_id"), r.get("loop_id"), why))
            continue
        n = int(r["n_val"])
        su = float(r["sigma0_ll"]) / math.sqrt(n)
        V0, T0, VK, TK = (float(v) for v in (r["V_0"], r["T_0"], e["V_K"], e["T_K"]))
        vgain, tgain = V0 - VK, T0 - TK
        out.append({"run_id": r.get("run_id"), "loop_id": r.get("loop_id"), "namespace": r.get("namespace"),
                    "instance_id": r["instance_id"], "draw": int(r["draw"]), "n_val": n, "arm": r.get("arm"),
                    "proposer_label": r.get("proposer_label"), "disclosure": r.get("disclosure"),
                    "loop_K": r.get("K"), "setting_id": r.get("setting_id"), "variant_id": r.get("variant_id"),
                    "machine": r.get("machine"), "index0_kind": r.get("index0_kind"), "K": K,
                    "truncated": bool(e.get("truncated")), "sigma0": float(r["sigma0_ll"]), "su": su,
                    "V_0": V0, "T_0": T0, "V_K": VK, "T_K": TK, "vgain": vgain, "tgain": tgain,
                    "O": vgain - tgain, "vgain_SU": vgain / su, "tgain_SU": tgain / su, "O_SU": (vgain - tgain) / su,
                    "x": (V0 - T0) / su})
    return out


def arm_of(r: dict) -> str:
    """A loop's setting as the estimators group it: arm, disclosure, the loop's own K budget and proposer, e.g.
    ``F1/D1/K100/luna-flex`` (a field the row does not have is left out: ``F1/luna-flex``). §5.9's ``setting_id``
    is carried by ``reads`` but not used here: it also holds a non-N100 loop's machine, and whether the 285H's loops
    of one setting pool with the N100's is the caller's choice (filter on ``machine``)."""
    k = r.get("loop_K")
    mid = [str(v) for v in (r.get("disclosure"), None if k is None else f"K{k}") if v is not None]
    return "/".join([str(r.get("arm")), *mid, str(r.get("proposer_label"))])


def cell_of(r: dict) -> tuple:
    """A loop's (namespace, instance, draw) cell: the loops that share a training draw (and a starter)."""
    return r.get("namespace"), r["instance_id"], int(r["draw"])


def one_arm(rs: Sequence[dict], what: str) -> None:
    """Refuse rows of more than one setting (``arm_of``): D1 and D2 loops, or K = 100 and K = 300 loops, of one arm
    are never pooled silently."""
    arms = sorted({arm_of(r) for r in rs})
    if len(arms) > 1:
        raise ValueError(f"{what} takes the loops of one arm, not {arms}")


def require_setting(rs: Sequence[dict], what: str, *, n: int | None = None, K: int | None = None) -> None:
    """Refuse rows at another validation size ``n`` or read ``K`` (``reads``' ``K``) than a primary test's: the primary
    contrasts are pinned to one setting (module docstring), and a caller's filter is checked here, never assumed. A
    row without a read K is refused when ``K`` is given."""
    bad = sorted({(r.get("n_val"), r.get("K")) for r in rs
                  if (n is not None and r.get("n_val") != n) or (K is not None and r.get("K") != K)}, key=str)
    if bad:
        raise ValueError(f"{what} takes reads at n = {n if n is not None else 'any'}, K = "
                         f"{K if K is not None else 'any'}, not (n, K) {bad}")


def one_loop_per_cell(rs: Sequence[dict], what: str) -> None:
    """Refuse two rows of one setting in one (namespace, instance, draw, n) cell (as ``paired`` does): such a cell
    would count twice, and a resample would split its common random numbers."""
    seen: set = set()
    for r in rs:
        k = (arm_of(r), *cell_of(r), r["n_val"])
        if k in seen:
            raise ValueError(f"{what}: two loops of {k[0]} in cell {k[1:]}")
        seen.add(k)


# resampling -----------------------------------------------------------------------------------------------------------
def stream_weights(unit_instance: Sequence, B: int, parts: Sequence) -> np.ndarray:
    """(B, U) multiplicities of U units in B two-stage resamples (``ls.cluster_indices``: instances, then units within
    each drawn instance; one instance: units only) from the stream of seed 20261016 and the seed-string ``parts``
    (``ls._rng``: ``SeedSequence([20261016, *crc32(parts)])``). That generator and draw order are
    ``gates.evaluate._rng`` and ``cluster_multiplicities``' (instances in first-seen order, then each drawn instance's
    units), so with the evaluator's parts (``H4_SEED_PARTS``) and its cells as the units these are its joint draw (a
    test checks this)."""
    U = len(unit_instance)
    idx = ls.cluster_indices(list(unit_instance), ls._rng(*parts), B)
    return np.stack([np.bincount(i, minlength=U) for i in idx]).astype(np.float64) if B else np.zeros((0, U))


def weights(unit_instance: Sequence, B: int, *parts) -> np.ndarray:
    """``stream_weights`` in this module's own streams: seed 20261016 and ("inference", *parts)."""
    return stream_weights(unit_instance, B, ("inference", *parts))


def units(rs: Sequence[dict], by: str = "loop") -> tuple[np.ndarray, list]:
    """Each row's unit index and each unit's instance: ``by="loop"``, every row its own unit; ``by="cell"``, the rows
    of one (namespace, instance, draw) cell form one unit."""
    if by not in ("loop", "cell"):
        raise ValueError("by must be 'loop' or 'cell'")
    keys = [(i,) for i in range(len(rs))] if by == "loop" else [cell_of(r) for r in rs]
    first: dict = {}
    for k, r in zip(keys, rs):
        first.setdefault(k, (len(first), r["instance_id"]))
    return np.array([first[k][0] for k in keys], np.int64), [v[1] for v in sorted(first.values())]


def _wmean(W: np.ndarray, v: np.ndarray) -> np.ndarray:
    tot = W.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(tot > 0, (W @ v) / np.where(tot > 0, tot, 1.0), np.nan)


def mean_boot(rs: Sequence[dict], value: str | Callable[[dict], float], *, by: str = "loop", B: int = BOOTSTRAP,
              parts: tuple = (), pool_arms: bool = False) -> Boot:
    """The mean over the rows of a per-loop value (a field name or a function of the row), with its two-stage
    bootstrap (module docstring; an undefined replicate, none of the rows drawn, counts against a claim). The rows are
    of one setting (``one_arm``) unless ``pool_arms``, and a setting has at most one loop per cell and n
    (``one_loop_per_cell``)."""
    if not pool_arms:
        one_arm(rs, "mean_boot")
    one_loop_per_cell(rs, "mean_boot")
    f = value if callable(value) else (lambda r: r[value])
    v = np.array([float(f(r)) for r in rs], np.float64)
    if v.size == 0:
        return Boot(None, np.full(B, np.nan))
    u, inst = units(rs, by)
    W = weights(inst, B, "mean", *parts)[:, u]
    return Boot(float(v.mean()), _wmean(W, v), undefined="against")


def _one_setting(rs: Sequence[dict], what: str) -> None:
    if len({(arm_of(r), r["n_val"]) for r in rs}) > 1:
        raise ValueError(f"{what} takes the loops of one arm at one n")
    one_loop_per_cell(rs, what)


# H2's optimism share (row 84) -----------------------------------------------------------------------------------------
def h2_share(rs: Sequence[dict], *, share: float = SHARE, B: int = PRIMARY_BOOTSTRAP) -> dict:
    """Row 84, H2's "at least 50% of the validation gain is optimism" (n = 200, K = 100; the caller selects the F1
    loops of the LLM arm; rows at another n or read K are refused, ``require_setting``) as a linear contrast in SU, so
    no ratio is inverted: per loop c = (1 − share) (V_0 − V_K) − (T_0 − T_K), which at share 0.5 is row 84's
    0.5 (V_0 − V_K) − (T_0 − T_K). Its mean is ≥ 0 exactly when mean optimism / mean validation gain ≥ share (for a
    positive mean validation gain). The claim is ``at_least(0)``. The share itself, mean E1 / mean validation gain (a
    ratio of means in SU; PLAN §10 E6 is 1 − it), is reported with its intervals as descriptive; its replicates with a
    validation gain ≤ 0 are undefined and counted."""
    _one_setting(rs, "h2_share")
    require_setting(rs, "h2_share", n=CONTRAST_N, K=CONTRAST_K)
    o = np.array([r["O_SU"] for r in rs], np.float64)
    g = np.array([r["vgain_SU"] for r in rs], np.float64)
    c = (1.0 - share) * g - np.array([r["tgain_SU"] for r in rs], np.float64)
    u, inst = units(rs)
    W = weights(inst, B, "h2-share")[:, u] if rs else np.zeros((B, 0))
    return {"role": PRIMARY, "n_loops": len(rs), "instances": len(set(inst)), "share": share, "claim": at_least(0.0),
            "contrast": Boot(float(c.mean()) if rs else None, _wmean(W, c), undefined="against"),
            "ratio": _ratio(W, o, g),
            "mean_O_SU": float(o.mean()) if rs else None, "mean_vgain_SU": float(g.mean()) if rs else None}


def _ratio(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> Boot:
    """Σ num / Σ den with the replicates of W (the same as the linear contrast's, so the two agree replicate by
    replicate); undefined where Σ den ≤ 0."""
    d = W @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = np.where(d > 0, (W @ num) / np.where(d > 0, d, 1.0), np.nan)
    return Boot(float(num.sum() / den.sum()) if den.size and den.sum() > 0 else None, reps, undefined="drop")


# paired contrasts (H2's TPE comparison; H3's F0 against F1, row 84) ---------------------------------------------------
def shared_cells(rs_a: Sequence[dict], rs_b: Sequence[dict]) -> tuple[list[dict], list[dict], int, int]:
    """Row 84's pairing, for the bootstrap (``paired``) and the mixed model (``mixed_model.paired_fit``) alike: the
    loops of side a and of side b on the (namespace, instance, draw, n) cells both sides have, aligned (the i-th of
    each share a cell, in a's order), and the numbers of cells of side a only and of side b only, which are left out
    (F0's draws 0-7 against F1's 0-9: only the F1 draws that F0 also has). Each side is one setting (``arm_of``);
    a cell with two loops on one side is refused."""
    def by_cell(rs, side):
        one_arm(rs, f"side {side}")
        out: dict = {}
        for r in rs:
            k = (*cell_of(r), r["n_val"])
            if k in out:
                raise ValueError(f"two loops of side {side} in cell {k}")
            out[k] = r
        return out

    a, b = by_cell(rs_a, "a"), by_cell(rs_b, "b")
    shared = [k for k in a if k in b]
    return [a[k] for k in shared], [b[k] for k in shared], len(a) - len(shared), len(b) - len(shared)


def paired(rs_a: Sequence[dict], rs_b: Sequence[dict], value: str, *, coef_b: float = 1.0, B: int = BOOTSTRAP,
           parts: tuple = ()) -> dict:
    """Per shared cell (``shared_cells``): value(a) − coef_b × value(b), and their mean with the two-stage bootstrap
    over cells. ``_W``: the replicates' cell multiplicities (for a ratio on the same replicates)."""
    sa, sb, only_a, only_b = shared_cells(rs_a, rs_b)
    d = [{"namespace": ra.get("namespace"), "instance_id": ra["instance_id"], "draw": int(ra["draw"]),
          "n_val": ra["n_val"], "d": ra[value] - coef_b * rb[value], "a": ra[value], "b": rb[value]}
         for ra, rb in zip(sa, sb)]
    u, inst = units(d, "cell")
    W = weights(inst, B, "paired", value, coef_b, *parts)[:, u] if d else np.zeros((B, 0))
    dv = np.array([x["d"] for x in d], np.float64)
    return {"value": value, "coef_b": coef_b, "n_pairs": len(d), "instances": len(set(inst)),
            "only_a": only_a, "only_b": only_b, "pairs": d,
            "contrast": Boot(float(dv.mean()) if d else None, _wmean(W, dv), undefined="against"), "_W": W}


def tpe_contrast(rs_llm: Sequence[dict], rs_tpe: Sequence[dict], *, B: int = PRIMARY_BOOTSTRAP) -> dict:
    """H2's primary TPE comparison (item 4): LLM − TPE optimism in SU (E1, K = 100, n = 200; both sides' rows are
    checked, ``require_setting``), paired by cell; the claim is ``band(−0.5, 0.5)``. Its mixed-model side,
    ``mixed_model.tpe_contrast``, fits the same per-cell differences (open-items item 6: intercept only, random
    instance intercepts)."""
    require_setting(rs_llm, "tpe_contrast (LLM side)", n=CONTRAST_N, K=CONTRAST_K)
    require_setting(rs_tpe, "tpe_contrast (TPE side)", n=CONTRAST_N, K=CONTRAST_K)
    out = paired(rs_llm, rs_tpe, "O_SU", B=B, parts=("h2-tpe",))
    out.update(role=PRIMARY, claim=band(*TPE_BAND))
    return out


def f0_f1(rs_f0: Sequence[dict], rs_f1: Sequence[dict], *, factor: float = F0_FACTOR,
          B: int = PRIMARY_BOOTSTRAP) -> dict:
    """Row 84, H3's "F0 reaches at least 70% of F1's true gain" (n = 200, in nats) as a paired linear contrast: per
    shared (instance, draw) cell, (T_0 − T_K) of F0 minus 0.7 × (T_0 − T_K) of F1, on the F1 draws that F0 also has
    only; the claim is ``at_least(0)``. The ratio of mean true gains on those cells is reported with its intervals as
    descriptive (replicates with an F1 mean gain ≤ 0 undefined and counted). Its mixed-model side,
    ``mixed_model.f0_f1``, fits the same per-cell contrasts on the same shared cells (``shared_cells``; open-items
    item 6: intercept only, random instance intercepts). Both sides' rows must be reads at n = 200, K = 100
    (``require_setting``)."""
    require_setting(rs_f0, "f0_f1 (F0 side)", n=CONTRAST_N, K=CONTRAST_K)
    require_setting(rs_f1, "f0_f1 (F1 side)", n=CONTRAST_N, K=CONTRAST_K)
    out = paired(rs_f0, rs_f1, "tgain", coef_b=factor, B=B, parts=("f0-f1",))
    ga = np.array([x["a"] for x in out["pairs"]], np.float64)
    gb = np.array([x["b"] for x in out["pairs"]], np.float64)
    out.update(role=PRIMARY, claim=at_least(0.0), factor=factor, ratio=_ratio(out["_W"], ga, gb))
    return out


# H4's FPR cut (row 86; open-items item 6) -----------------------------------------------------------------------------
def h4_loop_counts(loop: Sequence, dataset: Sequence, label: Sequence[bool], accept_gate: Sequence[float],
                   draw: Sequence | None = None) -> dict:
    """Row 86's inputs per real-data loop, from per-edit arrays over the accepted edits of the real-data F1 greedy loops
    pooled over n (``label``: 1[ΔT > δ] with the real-data δ; ``accept_gate``: the chosen gate at its own
    pre-registered rule, 1 or 0, or a weight in [0, 1]; ``draw``: each edit's loop's draw index, as
    ``gates.evaluate.matched_points`` gives it). Greedy accepts every one of these edits. Per loop (first-seen
    order): its dataset, its draw (``draw``; None when not given), its edits ``N_l``, the gate's acceptances ``A_l``,
    greedy's false promotions ``FPgr_l`` (edits with label 0) and the gate's ``FPg_l`` (accepted edits with label 0).
    Totals ``N``, ``A``, and row 86's point: FPR_gate = Σ FPg / A, FPR_greedy = Σ FPgr / N, ``cut`` = 1 −
    FPR_gate / FPR_greedy (None when either FPR is undefined). The draws make each loop's (dataset, draw) cell, the
    joint bootstrap's unit (``h4_cut_boot``) and the mixed model's draw-within-dataset intercept
    (``mixed_model.h4_fpr_cut``), which both refuse counts without them. A loop with no accepted edit is not in the
    arrays, so it is not in these counts; the evaluator's joint draw still draws its (dataset, draw) cell, where it
    contributes nothing (an empty unit), which is why ``h4_cut_boot`` takes the evaluation's cells. A loop listed under
    two datasets or two draws is refused."""
    lab = np.asarray(label, bool)
    acc = np.asarray(accept_gate, np.float64)
    if not (len(loop) == len(dataset) == lab.size == acc.size) or (draw is not None and len(draw) != lab.size):
        raise ValueError("loop, dataset, label, accept_gate (and draw) must be aligned per edit")
    if np.any(~np.isfinite(acc)) or np.any(acc < 0) or np.any(acc > 1):
        raise ValueError("accept_gate holds acceptance weights in [0, 1]")
    order = list(dict.fromkeys(loop))
    pos = {k: i for i, k in enumerate(order)}
    ds: dict = {}
    for k, d in zip(loop, dataset):
        if ds.setdefault(k, d) != d:
            raise ValueError(f"loop {k!r} is listed under two datasets")
    dr: dict = {}
    if draw is not None:
        for k, d in zip(loop, draw):
            if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 0:
                raise ValueError(f"loop {k!r}: a draw index is a non-negative integer, not {d!r}")
            if dr.setdefault(k, int(d)) != int(d):
                raise ValueError(f"loop {k!r} is listed under two draws")
    ix = np.array([pos[k] for k in loop], np.int64)
    L = len(order)
    N_l = np.bincount(ix, minlength=L).astype(np.float64)
    A_l = np.bincount(ix, acc, L)
    FPgr_l = np.bincount(ix, (~lab).astype(np.float64), L)
    FPg_l = np.bincount(ix, acc * ~lab, L)
    N, A = float(N_l.sum()), float(A_l.sum())
    fpr_g = float(FPg_l.sum() / A) if A > 0 else None
    fpr_r = float(FPgr_l.sum() / N) if N > 0 else None
    cut = 1.0 - fpr_g / fpr_r if fpr_g is not None and fpr_r else None
    return {"loops": order, "dataset": [ds[k] for k in order], "draw": [dr[k] for k in order] if draw is not None
            else None, "N_l": N_l, "A_l": A_l, "FPgr_l": FPgr_l, "FPg_l": FPg_l, "L": L, "N": N, "A": A,
            "fpr_gate": fpr_g, "fpr_greedy": fpr_r, "cut": cut, "acceptance_share": A / N if N > 0 else None,
            "datasets": len(set(ds.values()))}


def export_loop_order(loops: Sequence) -> list[int]:
    """The evaluator's order of a stratum's loops (``np.unique`` of their ids, as strings), as indices into
    ``loops``; ids that coincide as strings are refused."""
    keys = [str(k) for k in loops]
    if len(set(keys)) != len(keys):
        raise ValueError("loop ids must be distinct as strings (the evaluator orders them as strings)")
    return sorted(range(len(keys)), key=keys.__getitem__)


def export_cells(counts: dict, cells: Sequence) -> tuple[list[tuple[str, int]], np.ndarray]:
    """The evaluator's (instance, draw) cells, in its resampling order (``gates.evaluate.joint_cells``: by the instance
    as a string, then the draw index; one data namespace), and each loop's cell index (in ``counts``' loop order).
    ``cells``: the evaluation's cells, which are every evaluated loop's (``joint_cells``), so a loop with no accepted
    edit, absent from ``counts``, still has its cell drawn: (dataset, draw) pairs (repeats allowed), or the export's
    ``index["cells"]`` as they are (dicts; one data namespace, each with a draw index). They must hold every loop's
    cell. Needs ``counts["draw"]``."""
    if counts.get("draw") is None or len(counts["draw"]) != len(counts["loops"]):
        raise ValueError("the joint draw's (dataset, draw) cells need each loop's draw (h4_loop_counts' draw=)")
    if cells is None:
        raise ValueError("the joint draw's cells are the evaluation's (every evaluated loop's, the export's "
                         "index['cells']), not only those of the loops with an accepted edit: pass them")
    keys = [(str(d), int(k)) for d, k in zip(counts["dataset"], counts["draw"])]
    given, namespaces = [], set()
    for c in cells:
        if isinstance(c, dict):
            if c.get("draw") is None:
                raise ValueError(f"a cell without a draw index ({c!r}): H4's joint draw needs each loop's draw")
            namespaces.add(c.get("namespace"))
            given.append((str(c["instance"]), int(c["draw"])))
        else:
            d, k = c
            given.append((str(d), int(k)))
    if len(namespaces) > 1:
        raise ValueError(f"the cells are of more than one data namespace ({sorted(map(str, namespaces))})")
    if not set(keys) <= set(given):
        raise ValueError("the cells given do not hold every loop's (dataset, draw) cell")
    out = sorted(set(given))
    at = {c: i for i, c in enumerate(out)}
    return out, np.array([at[k] for k in keys], np.int64)


def h4_cut_boot(counts: dict, *, cells: Sequence, B: int = PRIMARY_BOOTSTRAP) -> dict:
    """Row 86's cut with the joint two-stage bootstrap (datasets, then (dataset, draw) cells within each drawn
    dataset; each loop takes its cell's multiplicity, so a draw's loops at n = 200 and 2,000 stay one unit:
    docs/prereg-open-items-2.md item 1), computed here from ``h4_loop_counts`` with draws: in each replicate the cut is
    1 − (Σ w FPg / Σ w A) / (Σ w FPgr / Σ w N). The resamples are the evaluator's real-data export's, replicate by
    replicate (module docstring): the stream of ``H4_SEED_PARTS`` (seed string 20261016/bootstrap/real/joint,
    distinct from every SCM bootstrap's, open-items item 12 condition 1), the cells in the export's order
    (``export_cells``) with their datasets as the clusters. So on the same edits and the same cells (``cells``) this
    route and ``h4_cut_from_export`` give the same replicates, and the choice of route cannot change the verdict
    (module docstring). A replicate in which the gate accepts nothing or greedy promotes no false edit has no
    cut; it counts against the claim and its share is reported (``Boot(undefined="against")``; the researcher's
    decision of 2026-10-15 on docs/prereg-open-items-2.md item 5). The claim is ``H4_CUT``. ``cells`` (required): the
    real-data evaluation's (dataset, draw) cells, every evaluated loop's (``export_cells``; the export's
    ``index["cells"]``), since a loop with no accepted edit is drawn as an empty unit of its dataset there and the
    cells of ``counts``' loops alone would give other resamples (the review of 2026-10-16). ``cells_without_edits``:
    how many of them hold no loop of ``counts``. ``multiplicities``: the (B, loops) resamples used, in
    ``export_loops`` order."""
    cells, loop_cell = export_cells(counts, cells)
    order = export_loop_order(counts["loops"])
    ix = np.array(order, np.int64)
    Wc = stream_weights([c[0] for c in cells], B, H4_SEED_PARTS)
    W = Wc[:, loop_cell[ix]]
    with np.errstate(divide="ignore", invalid="ignore"):
        fg = _ratio_reps(W @ counts["FPg_l"][ix], W @ counts["A_l"][ix])
        fr = _ratio_reps(W @ counts["FPgr_l"][ix], W @ counts["N_l"][ix])
        reps = np.where(np.isfinite(fg) & np.isfinite(fr) & (fr > 0), 1.0 - fg / np.where(fr > 0, fr, 1.0), np.nan)
    return {"role": PRIMARY, "claim": H4_CUT, "cut": Boot(counts["cut"], reps, undefined="against"),
            "acceptance_share": counts["acceptance_share"], "n_loops": counts["L"], "datasets": counts["datasets"],
            "cells": len(cells), "cells_without_edits": len(cells) - len(set(loop_cell.tolist())),
            "seed_string": "/".join([str(SEED), *H4_SEED_PARTS]),
            "export_loops": [str(counts["loops"][j]) for j in order], "multiplicities": W}


def _ratio_reps(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


# the H1 slope (row 85) ------------------------------------------------------------------------------------------------
def _ls_slope(x: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Least-squares slopes of each row of Y on x."""
    c = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return Y @ c


def h1_slope(rs: Sequence[dict], *, ns: Sequence[int] = H1_NS, claim: Claim = band(*H1_BAND),
             B: int = PRIMARY_BOOTSTRAP) -> dict:
    """Row 85: H1's slope b from per-n means. O is optimism in metric units (nats) at K = 100 (the caller passes the
    F1 loops of the LLM arm, ``reads(K=100)``); E[O_n] is the mean over those loops at n; b is the least-squares
    slope of log E[O_n] on log n over ``ns``. The point is undefined when a per-n mean is ≤ 0. The bootstrap
    resamples instances, then (instance, draw) cells (a cell brings its loops at every n); a replicate with a per-n
    mean ≤ 0 (or a missing n) is undefined and counts as outside the band (``Boot(undefined="against")``), and its
    share is reported. The claim is ``band(−0.65, −0.35)``.

    Row 85 also states b = −0.5 + the slope of log E[SU]. On means over loops that is exact when every loop has the
    same σ0, and, more generally, for the σ0-weighted mean of SU (Σ σ0 O_SU / Σ σ0 = √n Σ O / Σ σ0) when the loops
    at every n come from the same cells (Σ σ0 then does not change with n). For the unweighted mean of SU over draws
    with different σ0 it holds only approximately; ``identity`` reports both slopes and their gaps. Rows read at
    another K than 100 are refused (``require_setting``)."""
    ns = sorted(int(n) for n in ns)
    rs = [r for r in rs if r["n_val"] in ns]
    require_setting(rs, "h1_slope", K=H1_K)
    one_arm(rs, "h1_slope")
    one_loop_per_cell(rs, "h1_slope")
    x = np.log(np.array(ns, np.float64))
    O = np.array([r["O"] for r in rs], np.float64)
    nv = np.array([r["n_val"] for r in rs])
    masks = [nv == n for n in ns]
    per_n = [{"n_val": n, "loops": int(m.sum()), "mean_O": float(O[m].mean()) if m.any() else None,
              "mean_O_SU": float(np.mean([r["O_SU"] for r, k in zip(rs, m) if k])) if m.any() else None}
             for n, m in zip(ns, masks)]
    means = np.array([p["mean_O"] if p["mean_O"] is not None else np.nan for p in per_n])
    ok = bool(np.all(np.isfinite(means)) and np.all(means > 0))
    point = float(_ls_slope(x, np.log(means)[None, :])[0]) if ok else None
    u, inst = units(rs, "cell")
    W = weights(inst, B, "h1-slope")[:, u] if rs else np.zeros((B, 0))
    M = np.column_stack([_wmean(W[:, m], O[m]) if m.any() else np.full(B, np.nan) for m in masks])
    valid = np.all(np.isfinite(M), axis=1) & np.all(M > 0, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        reps = np.where(valid, _ls_slope(x, np.log(np.where(valid[:, None], M, 1.0))), np.nan)
    sig = np.array([r["sigma0"] for r in rs], np.float64)
    su = np.array([r["O_SU"] for r in rs], np.float64)
    unw = np.array([su[m].mean() if m.any() else np.nan for m in masks])
    wtd = np.array([(sig[m] * su[m]).sum() / sig[m].sum() if m.any() else np.nan for m in masks])
    ident = {}
    for name, v in (("unweighted", unw), ("sigma0_weighted", wtd)):
        s = float(_ls_slope(x, np.log(v)[None, :])[0]) if np.all(np.isfinite(v)) and np.all(v > 0) else None
        ident[name] = {"su_slope": s, "gap": None if s is None or point is None else s - 0.5 - point}
    return {"role": PRIMARY, "ns": ns, "per_n": per_n, "n_loops": len(rs), "instances": len(set(inst)),
            "cells": len(inst), "claim": claim, "slope": Boot(point, reps, undefined="against"),
            "undefined_share": float(np.mean(~valid)) if B else None, "identity": ident}


# H1's log-K statement (open-items item 4) -----------------------------------------------------------------------------
def h1_logk(rows: Iterable[dict], *, ks: Sequence[int] = LOGK_KS, drop_truncated: bool = False, B: int = BOOTSTRAP,
            skipped: list | None = None) -> dict:
    """Open-items item 4 (decided 2026-10-15), H1's "standardised optimism ... grows roughly with log K between
    K = 10 and K = 300", tested by the sign that "grows" fixes. Takes loops.jsonl lines; only the K = 300 loops (the
    loop's own budget ``K`` equal to the largest of ``ks``) are used, one setting (``arm_of``), at most one loop per
    cell and n. Per loop: its optimism in SU (``O_SU``, E1) at each K of ``ks`` = 10, 30, 100, 300 (``reads``), and
    the least-squares slope of those four values on log K (natural log; SU per unit of log K). A loop without a usable
    read at every K is left out (``skipped``: (run_id, loop_id, why)).

    - **The claim** (``role`` SECONDARY, BH at q = 0.1, row 2 (iii)): the mean slope over the loops, pooled over n, is
      at least 0 (``at_least(0)``), with the two-stage cluster bootstrap (instances, then (instance, draw) cells, so a
      draw's loops at every n stay together; ``BOOTSTRAP`` replicates, as for every secondary reading). The mean of the
      per-loop slopes equals the slope of the per-K means (the slope is linear in the values and every loop has the
      same K grid).
    - **The shape** ("roughly"; ``per_k``, role DESCRIPTIVE): the mean O_SU at each K, per n (loops resampled within
      instances) and pooled over n (cells, on the slope's own replicates), with their intervals; every K of one
      reading on the same replicates, since the four reads are nested reads of one trajectory (PLAN §10: curves, not
      independent tests).
    - **Untested**: with no K = 300 loop (or none with a read at every K) the status is "untested" and nothing is
      estimated (freeze-list item 1: a dropped K = 300 leaves the statement untested, never rewritten).
    - **A started K = 300 block runs to its end** (the researcher's decision of 2026-10-15 on
      docs/prereg-open-items-2.md item 7, with open-items item 11), so "K = 300 dropped partway" cannot happen except
      through abandoned loops (rows 51 and 55): the test uses the completed K = 300 loops. A loop that misses a read
      is left out and listed in ``skipped``."""
    ks = sorted(int(k) for k in ks)
    rows = list(rows)
    skipped = [] if skipped is None else skipped
    loops = []
    for r in rows:
        if r.get("K") != ks[-1]:
            skipped.append((r.get("run_id"), r.get("loop_id"), f"not a K = {ks[-1]} loop"))
            continue
        per_k, why = {}, None
        for k in ks:
            sk: list = []
            got = reads([r], k, drop_truncated=drop_truncated, skipped=sk)
            if not got:
                why = sk[0][2] if sk else f"no read at K = {k}"
                break
            per_k[k] = got[0]
        if why is not None:
            skipped.append((r.get("run_id"), r.get("loop_id"), why))
            continue
        base = dict(per_k[ks[-1]])
        base.update({f"O_SU_K{k}": per_k[k]["O_SU"] for k in ks})
        loops.append(base)
    out: dict = {"role": SECONDARY, "claim": at_least(0.0), "ks": ks, "skipped": skipped, "n_loops": len(loops)}
    if not loops:
        return {**out, "status": "untested", "why": f"no K = {ks[-1]} loop with a read at every K of {ks}",
                "slope": None, "per_k": None}
    one_arm(loops, "h1_logk")
    one_loop_per_cell(loops, "h1_logk")
    x = np.log(np.array(ks, np.float64))
    Y = np.array([[r[f"O_SU_K{k}"] for k in ks] for r in loops], np.float64)
    for r, s in zip(loops, _ls_slope(x, Y)):
        r["logk_slope"] = float(s)
    u, inst = units(loops, "cell")
    W = weights(inst, B, "h1-logk")[:, u]
    s = np.array([r["logk_slope"] for r in loops])
    slope = Boot(float(s.mean()), _wmean(W, s), undefined="against")
    ns = sorted({r["n_val"] for r in loops})

    def curve(rs: list[dict], Wc: np.ndarray) -> dict:  # every K's mean on the same replicates: a curve
        return {k: Boot(float(np.mean([r[f"O_SU_K{k}"] for r in rs])),
                        _wmean(Wc, np.array([r[f"O_SU_K{k}"] for r in rs])), undefined="drop") for k in ks}

    by_n = {}
    for n in ns:
        sub = [r for r in loops if r["n_val"] == n]
        un, inn = units(sub)
        by_n[n] = curve(sub, weights(inn, B, "h1-logk-mean", n)[:, un])
    per_k = {"role": DESCRIPTIVE, "by_n": by_n, "pooled": curve(loops, W)}
    return {**out, "status": "tested", "slope": slope, "per_k": per_k, "instances": len(set(inst)),
            "cells": len(inst), "ns": ns,
            "per_loop": [{"loop_id": r["loop_id"], "instance_id": r["instance_id"], "draw": r["draw"],
                          "n_val": r["n_val"], "slope": r["logk_slope"]} for r in loops]}


# E1's pre-loop noise (row 79, item 11) --------------------------------------------------------------------------------
def e1_adjusted(rs: Sequence[dict], *, pairs: Sequence[tuple[str, str]] = (), B: int = BOOTSTRAP) -> dict:
    """Row 79 / item 11, the pre-specified secondary reading of E1 (SU): per arm and n, mean(E1) − β̂_n mean(x), with
    x = (V_0 − T_0) / (σ0 / √n) of the loop's index-0 candidate (``reads``). β̂_n is pooled within each n over arms:
    the common slope of E1 on x with an intercept per arm (Σ over arms of the within-arm cross-products of x and E1,
    over Σ of the within-arm sums of squares of x). The bootstrap resamples instances, then (instance, draw) cells
    (each brings every arm and n of its draw), and re-estimates β̂_n in every replicate. The unadjusted mean (PLAN's
    estimator, the primary reading) is given beside it. ``pairs``: (arm a, arm b) labels (``arm_of``) whose adjusted
    difference a − b is reported at every n where both have loops; on arms that cover the same cells it is the paired
    contrast's adjustment, and x, common to arms that share index 0, mostly cancels there. The pooled slope is Claude's
    reading of "pooled within each n over arms" (an intercept per arm), flagged for PREREG's text. An arm is a setting
    (``arm_of``: D1 and D2 loops are separate arms), with at most one loop per cell and n. ``role`` is
    ``DESCRIPTIVE`` (the researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 6): the adjusted
    reading is reported with its interval beside E1, as a pre-specified estimate with no test of its own, outside BH
    (``prespecified`` True); it makes no prediction, so it has no claim. **Starter arms only** (the researcher's
    decision of 2026-10-17 on C2, results/decisions.md 2026-10-17, which reads row 79's adjustment as one for the
    starter's own excess): β̂_n is pooled over the arms whose every loop has the starter as index 0 (``index0_kind``
    "starter"); any other arm (C2, whose index 0 is its own base model, or a mixed arm) is left out of the fit, listed
    under ``unadjusted_only`` (its E1 is reported unadjusted, by the primary estimator), and a pair involving it is not
    reported."""
    rs = list(rs)
    one_loop_per_cell(rs, "e1_adjusted")
    labels = sorted({arm_of(r) for r in rs})
    starter = {a for a in labels if all(r.get("index0_kind") == "starter" for r in rs if arm_of(r) == a)}
    rs = [r for r in rs if arm_of(r) in starter]
    u, inst = units(rs, "cell")
    W = weights(inst, B, "e1-adjusted")[:, u] if rs else np.zeros((B, 0))
    return {"role": DESCRIPTIVE, "prespecified": True, "n_loops": len(rs), "instances": len(set(inst)),
            "cells": len(inst), "unadjusted_only": [a for a in labels if a not in starter],
            "by_n": adjusted_by_n(rs, W, pairs=pairs)}


def adjusted_by_n(rs: Sequence[dict], W: np.ndarray, *, value: str = "O_SU", covariate: str = "x",
                  pairs: Sequence[tuple[str, str]] = ()) -> dict:
    """``e1_adjusted``'s estimator on rows ``rs`` with bootstrap multiplicities ``W`` given per row (B, len(rs)): per
    n, β̂_n of ``value`` on ``covariate`` pooled within n over arms (an intercept per arm, ``arm_of``), and per arm the
    unadjusted mean, the mean covariate and the adjusted mean (unadjusted − β̂_n × mean covariate), β̂_n re-estimated
    in every replicate; ``pairs`` as in ``e1_adjusted``. ``e1_adjusted`` passes E1 and x with its cell resamples;
    ``analysis/vprime_placebo.py`` passes the V′ placebo and the index-0 candidate's own V′ excess with its V′-set
    resamples (freeze list row 78). β̂_n has no value (NaN) where the covariate does not vary within arms: its
    centred sum of squares is at most ``SXX_REL_TOL`` times the uncentred one (rounding of a constant)."""
    W = np.asarray(W, np.float64)
    if W.ndim != 2 or W.shape[1] != len(rs):
        raise ValueError(f"W must hold (B, {len(rs)}) multiplicities, one column per row, not {W.shape}")
    e = np.array([r[value] for r in rs], np.float64)
    x = np.array([r[covariate] for r in rs], np.float64)
    arms = [arm_of(r) for r in rs]
    out: dict = {}
    for n in sorted({r["n_val"] for r in rs}):
        groups = {g: np.array([i for i, (r, a) in enumerate(zip(rs, arms)) if r["n_val"] == n and a == g])
                  for g in sorted({a for r, a in zip(rs, arms) if r["n_val"] == n})}
        Wp = np.ones((1, len(rs)))
        res = {}
        for tag, Wm in (("point", Wp), ("reps", W)):
            sxx = np.zeros(Wm.shape[0])
            sxx_raw = np.zeros(Wm.shape[0])
            sxe = np.zeros(Wm.shape[0])
            st = {}
            for g, ix in groups.items():
                w = Wm[:, ix]
                sw, sx, se_ = w.sum(1), w @ x[ix], w @ e[ix]
                with np.errstate(divide="ignore", invalid="ignore"):
                    cx = np.where(sw > 0, sx / np.where(sw > 0, sw, 1.0), np.nan)
                    ce = np.where(sw > 0, se_ / np.where(sw > 0, sw, 1.0), np.nan)
                sxx += np.where(sw > 0, w @ x[ix] ** 2 - sw * cx ** 2, 0.0)
                sxx_raw += w @ x[ix] ** 2
                sxe += np.where(sw > 0, w @ (x[ix] * e[ix]) - sw * cx * ce, 0.0)
                st[g] = (cx, ce)
            with np.errstate(divide="ignore", invalid="ignore"):
                varies = sxx > SXX_REL_TOL * sxx_raw
                beta = np.where(varies, sxe / np.where(varies, sxx, 1.0), np.nan)
            res[tag] = (beta, {g: (ce, cx, ce - beta * cx) for g, (cx, ce) in st.items()})
        (bp, gp), (br, gr) = res["point"], res["reps"]
        arms_n = {g: {"loops": int(ix.size), "mean_x": float(gp[g][1][0]),
                      "unadjusted": Boot(float(gp[g][0][0]), gr[g][0], undefined="drop"),
                      "adjusted": Boot(float(gp[g][2][0]) if np.isfinite(gp[g][2][0]) else None, gr[g][2],
                                       undefined="drop")}
                  for g, ix in groups.items()}
        prs = {f"{a} - {b}": Boot(float(gp[a][2][0] - gp[b][2][0]) if np.isfinite(bp[0]) else None,
                                  gr[a][2] - gr[b][2], undefined="drop") for a, b in pairs if a in groups and b in groups}
        out[n] = {"beta": Boot(float(bp[0]) if np.isfinite(bp[0]) else None, br, undefined="drop"),
                  "arms": arms_n,
                  "pairs": prs}
    return out


# replicates from elsewhere (the gate evaluator's export; open-items item 12) ------------------------------------------
def replicate_evidence(point: float | None, reps: Sequence[float], *, undefined: str = "against") -> Boot:
    """A point estimate and a 1-D array of its bootstrap replicates (NaN: undefined, ``Boot``'s ``undefined`` rule;
    by default against the claim, docs/prereg-open-items-2.md item 5, with its share in ``Boot.summary``) as
    evidence: p-values (``Boot.p``) and percentile intervals (``Boot.interval``) at any level. Format-agnostic: the
    export's reader (``export_evidence``) passes the replicates of one contrast in one stratum here. A descriptive
    reading passes ``undefined="drop"``."""
    r = np.asarray(reps, np.float64)
    if r.ndim != 1:
        raise ValueError(f"replicates must be a 1-D array, not shape {r.shape}")
    if np.isinf(r).any():
        raise ValueError("replicates must be finite or NaN (undefined)")
    return Boot(point, r, undefined=undefined)


def h4_cut_from_replicates(fpr_gate: float | None, fpr_gate_reps: Sequence[float], fpr_greedy: float | None,
                           fpr_greedy_reps: Sequence[float]) -> dict:
    """Row 86's cut from replicates made elsewhere (the evaluator's export): the chosen gate's FPR at its own rule
    and greedy's FPR on the same edits, point and replicates, the replicates aligned (row b of each from the same
    resample). Cut = 1 − FPR_gate / FPR_greedy; a replicate with either FPR undefined, or greedy's ≤ 0, counts
    against the claim, as in ``h4_cut_boot``. The claim is ``H4_CUT``."""
    g, r = np.asarray(fpr_gate_reps, np.float64), np.asarray(fpr_greedy_reps, np.float64)
    if g.ndim != 1 or g.shape != r.shape:
        raise ValueError("the gate's and greedy's replicates must be aligned 1-D arrays")
    ok = np.isfinite(g) & np.isfinite(r) & (r > 0)
    reps = np.where(ok, 1.0 - g / np.where(ok, r, 1.0), np.nan)
    point = (1.0 - fpr_gate / fpr_greedy if fpr_gate is not None and fpr_greedy is not None and fpr_greedy > 0
             and math.isfinite(fpr_gate) else None)
    return {"role": PRIMARY, "claim": H4_CUT, "cut": Boot(point, reps, undefined="against")}


def occam_statement(pooled: tuple[float | None, Sequence[float]],
                    per_n: dict[int, tuple[float | None, Sequence[float]]] | None = None) -> dict:
    """H3's Occam statement (open-items item 3, decided 2026-10-15): Occam's edit-level AUC minus fresh-seed replay's,
    at matched cost, on the edits that carry both (row 3), within ±0.03. ``pooled``: (point, replicates) on all n
    pooled: the pre-specified test, a TOST on the band (``band(−0.03, 0.03)``), a SECONDARY claim judged in BH at
    q = 0.1 (``bh_decide``), outside the 8 Holm tests, so labelled exploratory (docs/prereg-open-items-2.md item 7)
    and passing at best on an 80% interval; an undefined replicate counts against it (item 5). ``per_n``:
    {n: (point, replicates)}: DESCRIPTIVE readings, in no test and not in BH (undefined replicates left out and
    counted). Item 2's "confirmatory" is recorded as having meant "pooled, not per n"."""
    return {"pooled": {"role": SECONDARY, "claim": band(*OCCAM_BAND),
                       "evidence": replicate_evidence(*pooled, undefined="against")},
            "per_n": {int(n): {"role": DESCRIPTIVE, "band": OCCAM_BAND,
                               "evidence": replicate_evidence(*v, undefined="drop")}
                      for n, v in sorted((per_n or {}).items())}}


# the reader of the evaluator's export (gates.evaluate.Replicates, m1/prefreeze-gates, format v2) ---------------------
EXPORT_FORMAT = "bottomless-gate-replicates-v2"  # gates.evaluate.REPLICATES_FORMAT (the joint draw, item 1)
OCCAM_GATE, REPLAY_GATE = "occam_B32", "fresh_seed"  # the evaluator's names (gates.occam.result_gate, RESULT_GATE)
GREEDY_GATE = "greedy"  # the evaluator's name for greedy (gates.scores.gate_names)
# the EvalSettings fields a confirmatory read does not compare with the frozen ones (``check_export``): B and its
# primary count (checked on their own), the descriptive interval's level and the scoring chunk (no effect on a value)
EXPORT_FREE_SETTINGS = ("bootstrap", "primary_bootstrap", "ci", "chunk")
PRIMARY_EDIT_FLAG = "accepted"  # gates.EDIT_FLAG: the primary edit set (the researcher's decision of 2026-10-13)
_MISSING = object()


def export_seed_parts(seed_namespace: str) -> list[str]:
    """The documented parts of the evaluation's one seed string, "20261016/bootstrap/<seed_namespace>/joint"."""
    return ["bootstrap", seed_namespace, "joint"]


def _as_json(x):
    """A settings dict as its JSON form (tuples as lists), so that an ``EvalSettings.to_json()`` and an index read
    from disk compare equal."""
    return json.loads(json.dumps(x.to_json() if hasattr(x, "to_json") else x, sort_keys=True))


def check_export(rp, *, seed_namespace: str, primary: bool, confirmatory: bool | None = None,
                 expected_settings=None, prereg_sha256: str | None = None) -> None:
    """Step 1 of the evaluator's ``Replicates`` docstring, after ``gates.evaluate.read_replicates`` (which checks the
    files' sha256, the format and the arrays' lengths): the export is of this format (v2: one joint draw per
    evaluation), of the expected seed namespace ("scm" for Bottomless, "real" for Bottomless-real), its seed is
    20261016 with the parts of "20261016/bootstrap/<seed_namespace>/joint", and, for a primary contrast, it has the
    primary count of replicates: B >= 20,000 (row 2 (ii); docs/prereg-open-items-2.md item 7: the primary contrasts
    come from a 20,000-replicate evaluator run). The index's own ``primary`` flag is not trusted alone: a primary
    contrast also needs B at least this module's ``PRIMARY_BOOTSTRAP`` and ``primary_bootstrap`` equal to it.

    ``confirmatory`` (default: ``primary``; a primary read is always confirmatory): a read that a claim is judged on,
    primary (Holm) or secondary (BH: the pooled Occam TOST), as opposed to a descriptive one. It also needs (the review
    of 2026-10-16):
    - loop records, not generated edits: ``synthetic`` False, and exactly one data namespace in ``loop_namespaces``,
      which fits ``seed_namespace`` (an SCM one for "scm", none of them for "real"); more than one is possible only in
      an exploratory run (the loader refuses to pool namespaces otherwise);
    - not an exploratory run: the index's ``exploratory`` is False (written by ``gates.evaluate.run``; an index that
      does not record it is refused), and ``max_loops_per_cell_and_n`` is 1 (more is possible only with --exploratory);
    - the frozen settings: ``index["settings"]`` equals ``expected_settings`` (the frozen ``EvalSettings``, or its
      ``to_json()``) on every field except ``EXPORT_FREE_SETTINGS`` (B, its primary count and the descriptive
      interval's level and chunking, which are checked above or decide nothing), so a sensitivity analysis
      (``edit_flag`` "would_accept"), another reference gate, scope, pooled_from or gain field is refused; and its
      ``edit_flag`` is the primary one, "accepted" (``PRIMARY_EDIT_FLAG``, the researcher's decision of 2026-10-13),
      whatever is expected;
    - the frozen PREREG: ``index["prereg_sha256"]`` equals ``prereg_sha256`` (the frozen PREREG.md's sha256).
    ``rp`` is a ``gates.evaluate.Replicates`` (only its ``index`` is read here)."""
    ix = rp.index
    confirmatory = primary if confirmatory is None else bool(confirmatory)
    if primary and not confirmatory:
        raise ValueError("a primary contrast's read is confirmatory")
    if ix.get("format") != EXPORT_FORMAT:
        raise ValueError(f"not a {EXPORT_FORMAT} export (format {ix.get('format')!r})")
    if ix.get("seed_namespace") != seed_namespace:
        raise ValueError(f"the export's seed namespace is {ix.get('seed_namespace')!r}, not {seed_namespace!r}")
    seed = ix.get("seed") or {}
    if seed.get("seed") != SEED or list(seed.get("parts") or []) != export_seed_parts(seed_namespace):
        raise ValueError(f"the export's seed {seed!r} is not {SEED} with parts {export_seed_parts(seed_namespace)}")
    if primary and not (ix.get("primary") and ix.get("primary_bootstrap") == PRIMARY_BOOTSTRAP
                        and isinstance(ix.get("B"), int) and ix["B"] >= PRIMARY_BOOTSTRAP):
        raise ValueError(f"a primary contrast needs the primary count of replicates ({PRIMARY_BOOTSTRAP}); this "
                         f"export has B = {ix.get('B')}, primary_bootstrap = {ix.get('primary_bootstrap')}, "
                         f"primary = {ix.get('primary')}")
    if not confirmatory:
        return
    from bottomless.draws import NAMESPACES as SCM_DATA_NAMESPACES  # loop records of the right data

    ns = ix.get("loop_namespaces")
    if ix.get("synthetic") is not False or not isinstance(ns, list) or not ns or "synthetic" in ns:
        raise ValueError("a confirmatory read takes an export of loop records (synthetic False, its loops' data "
                         f"namespaces listed), not of generated edits: synthetic = {ix.get('synthetic')!r}, "
                         f"loop_namespaces = {ns!r}")
    if any((n in SCM_DATA_NAMESPACES) != (seed_namespace == "scm") for n in ns):
        raise ValueError(f"the export's loop namespaces {ns} are not {seed_namespace!r} data")
    if len(ns) != 1:
        raise ValueError(f"a confirmatory read takes the loops of one data namespace, not {ns} (pooled namespaces "
                         "are an exploratory run's)")
    if ix.get("exploratory") is not False:
        raise ValueError(f"a confirmatory read takes an export of a run that is not exploratory (the index's "
                         f"exploratory is {ix.get('exploratory')!r}; it must be recorded as False)")
    if ix.get("max_loops_per_cell_and_n") != 1:
        raise ValueError(f"a confirmatory read takes one loop per (instance, draw) cell and n, not "
                         f"{ix.get('max_loops_per_cell_and_n')!r} (more is an exploratory run's)")
    if expected_settings is None or prereg_sha256 is None:
        raise ValueError("a confirmatory read checks the export against the frozen settings and PREREG: pass "
                         "expected_settings (the frozen EvalSettings) and prereg_sha256")
    got, want = _as_json(ix.get("settings") or {}), _as_json(expected_settings)
    diff = sorted(k for k in set(got) | set(want) if k not in EXPORT_FREE_SETTINGS and got.get(k, _MISSING)
                  != want.get(k, _MISSING))
    if diff:
        raise ValueError(f"the export's settings differ from the frozen ones in {diff}: "
                         f"{ {k: got.get(k) for k in diff} } against { {k: want.get(k) for k in diff} }")
    if got.get("edit_flag") != PRIMARY_EDIT_FLAG:
        raise ValueError(f"a confirmatory read takes the primary edit set (edit_flag {PRIMARY_EDIT_FLAG!r}), not "
                         f"{got.get('edit_flag')!r} (a sensitivity analysis)")
    if not (isinstance(prereg_sha256, str) and len(prereg_sha256) == 64) or ix.get("prereg_sha256") != prereg_sha256:
        raise ValueError(f"the export's PREREG sha256 {ix.get('prereg_sha256')!r} is not the frozen PREREG's "
                         f"{prereg_sha256!r}")


def export_evidence(rp, stratum: str, gate: str, metric: str, *, seed_namespace: str, primary: bool,
                    undefined: str = "against", expected_settings=None, prereg_sha256: str | None = None) -> Boot:
    """Step 2: one gate's evidence for one metric in one stratum, ``Boot(point, replicates)``, after ``check_export``
    (``seed_namespace``; ``primary``: a primary contrast's evidence needs B >= 20,000). An undefined replicate counts
    against the claim by default (docs/prereg-open-items-2.md item 5), and such a read is confirmatory, primary or
    secondary: ``check_export``'s checks of loop records, one namespace, a run that is not exploratory, the frozen
    settings (``expected_settings``) and the frozen PREREG (``prereg_sha256``) apply. A descriptive reading passes
    ``undefined="drop"``, as the evaluator's own intervals do, and is not checked for those; a primary contrast never
    is descriptive."""
    if undefined == "drop" and primary:
        raise ValueError("a primary contrast's evidence counts undefined replicates against the claim")
    check_export(rp, seed_namespace=seed_namespace, primary=primary, confirmatory=undefined != "drop",
                 expected_settings=expected_settings, prereg_sha256=prereg_sha256)
    return replicate_evidence(rp.point(stratum, gate, metric), rp.reps(stratum, gate, metric), undefined=undefined)


def export_multiplicities(rp, stratum: str) -> np.ndarray:
    """Step 5 of the evaluator's ``Replicates`` docstring: the stratum's (B, loops) resamples, in its ``loops`` order,
    rebuilt from the index's joint seed and cells (``stream_weights`` over the cells, the generator and draw order of
    ``gates.evaluate.bootstrap_rng`` and ``cluster_multiplicities``; each loop takes its cell's column,
    ``strata[stratum]["cells"]``). Refused unless the recorded seed is this module's 20261016 with the documented
    parts ["bootstrap", <seed_namespace>, "joint"] and the stratum's loops map onto the cells."""
    ix = rp.index
    seed = ix.get("seed") or {}
    want = export_seed_parts(ix.get("seed_namespace"))
    if seed.get("seed") != SEED or list(seed.get("parts") or []) != want:
        raise ValueError(f"the export's recorded seed {seed!r} is not {SEED} with parts {want}")
    cells = ix.get("cells") or []
    st = ix["strata"][stratum]
    sc = st.get("cells")
    if not cells or not isinstance(sc, list) or len(sc) != len(st["loops"]) or len(st["instances"]) != len(sc) \
            or any(not 0 <= int(j) < len(cells) or str(cells[int(j)]["instance"]) != str(i)
                   for j, i in zip(sc, st["instances"])):
        raise ValueError(f"{stratum}: the loops do not map onto the export's cells")
    Wc = stream_weights([c["instance"] for c in cells], int(ix["B"]), want)
    return Wc[:, np.asarray(sc, np.int64)]


def _export_index(counts: dict, export_loops: Sequence[str]) -> np.ndarray:
    """Positions in ``counts``' loops of the export's loops, in the export's order (refused unless the sets agree)."""
    pos = {str(k): i for i, k in enumerate(counts["loops"])}
    if set(pos) != {str(k) for k in export_loops} or len(export_loops) != len(pos):
        raise ValueError("the export's loops are not the loops of these counts")
    return np.array([pos[str(k)] for k in export_loops], np.int64)


def greedy_fpr_reps(counts: dict, export_loops: Sequence[str], multiplicities: np.ndarray) -> np.ndarray:
    """Greedy's FPR in each of the given resamples, from per-loop counts: ``multiplicities`` (B, loops), its columns in
    ``export_loops`` order (the stratum's ``loops``); ``counts`` from ``h4_loop_counts`` on the same edits.
    Σ w FPgr / Σ w N per replicate. ``h4_cut_from_export`` uses it to check the export's greedy arrays."""
    ix = _export_index(counts, export_loops)
    W = np.asarray(multiplicities, np.float64)
    if W.ndim != 2 or W.shape[1] != ix.size:
        raise ValueError(f"multiplicities must be (B, {ix.size})")
    return _ratio_reps(W @ counts["FPgr_l"][ix], W @ counts["N_l"][ix])


def h4_cut_from_export(rp, gate: str, counts: dict, multiplicities: np.ndarray | None = None, *,
                       expected_settings, prereg_sha256: str, stratum: str = "pooled") -> dict:
    """H4's cut (row 86) from the real-data export: the chosen gate's ``native_fpr`` (its own rule) against greedy's
    ``native_fpr`` in the all-n stratum, both read from the export (one joint draw, so replicate b of each comes from
    the same resample), with the primary count of replicates and the "real" seed namespace, after every confirmatory
    check of ``check_export`` (loop records of one namespace, not an exploratory run, the frozen settings
    ``expected_settings`` and the frozen PREREG's ``prereg_sha256``). Refused unless
    - the gate and greedy both scored every edit of the stratum, on the same edits (row 48, open-items item 10 (a));
    - greedy accepted every edit (its ``native_rate`` point is 1), so its native FPR is row 86's FPR_greedy, the share
      of the accepted edits with ΔT ≤ δ (what follows when it is not, a refusal here, is for PREREG to state:
      flagged; the counts route still computes row 86's FPR_greedy).
    ``counts`` (``h4_loop_counts`` with draws, on the same edits; required, as H4's mixed model needs them too) is an
    independent check: the export's points are
    the counts' FPR_gate and FPR_greedy, each loop's instance and draw are its dataset and draw in ``counts``, and the
    resamples (``multiplicities``, or None: rebuilt from the export, ``export_multiplicities``) reproduce both of the
    export's arrays replicate by replicate (Σ w FPg / Σ w A and Σ w FPgr / Σ w N; NaN where both are undefined). The
    result's replicates then equal ``h4_cut_boot``'s on the same edits (module docstring). An undefined replicate
    counts against the claim (``h4_cut_from_replicates``)."""
    check_export(rp, seed_namespace="real", primary=True, expected_settings=expected_settings,
                 prereg_sha256=prereg_sha256)
    st = rp.index["strata"][stratum]
    for g in (gate, GREEDY_GATE):
        if g not in st["gates"]:
            raise ValueError(f"{g} is not in {stratum} of the export")
        if st["gates"][g]["edit_set"] != "all":
            raise ValueError(f"{g} did not score every edit of {stratum}: H4's cut is on all real accepted edits")
    if not rp.same_edits(stratum, gate, GREEDY_GATE):
        raise ValueError(f"{gate} and greedy were not scored on the same edits of {stratum}")
    rate = rp.point(stratum, GREEDY_GATE, "native_rate")
    if rate is None or not math.isclose(rate, 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"greedy accepted a share {rate} of the edits, not all: its FPR is not row 86's FPR_greedy")
    pt_g, pt_r = rp.point(stratum, gate, "native_fpr"), rp.point(stratum, GREEDY_GATE, "native_fpr")
    gate_reps = np.asarray(rp.reps(stratum, gate, "native_fpr"), np.float64)
    greedy_reps = np.asarray(rp.reps(stratum, GREEDY_GATE, "native_fpr"), np.float64)
    for name, pt, mine in (("FPR_gate", pt_g, counts["fpr_gate"]), ("FPR_greedy", pt_r, counts["fpr_greedy"])):
        if pt is None or mine is None or not math.isclose(pt, mine, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"the export's {name} does not match these counts")
    ix = _export_index(counts, st["loops"])
    if [str(counts["dataset"][j]) for j in ix] != [str(v) for v in st["instances"]]:
        raise ValueError(f"{stratum}'s loop instances in the export are not these counts' datasets")
    cells = rp.index.get("cells") or []
    if counts.get("draw") is None or [counts["draw"][j] for j in ix] != \
            [cells[int(c)].get("draw") for c in st.get("cells", [])]:
        raise ValueError(f"{stratum}'s loop draws in the export are not these counts' draws")
    W = export_multiplicities(rp, stratum) if multiplicities is None else np.asarray(multiplicities, np.float64)
    B = int(rp.index["B"])
    if W.shape != (B, ix.size):
        raise ValueError(f"multiplicities must be the export's (B, loops) = ({B}, {ix.size}), not {W.shape}")
    mine_g = _ratio_reps(W @ counts["FPg_l"][ix], W @ counts["A_l"][ix])
    mine_r = greedy_fpr_reps(counts, st["loops"], W)
    for mine, theirs in ((mine_g, gate_reps), (mine_r, greedy_reps)):
        if mine.shape != theirs.shape or not np.allclose(mine, theirs, rtol=1e-9, atol=1e-12, equal_nan=True):
            raise ValueError("the multiplicities are not the export's resamples: they do not reproduce its FPR "
                             "arrays replicate by replicate")
    return {**h4_cut_from_replicates(pt_g, gate_reps, pt_r, greedy_reps),
            "seed_string": (rp.index.get("seed") or {}).get("string"), "rebuilt": multiplicities is None}


def occam_from_export(rp, *, expected_settings, prereg_sha256: str, occam: str = OCCAM_GATE,
                      replay: str = REPLAY_GATE, pooled: str = "pooled") -> dict:
    """H3's Occam statement (``occam_statement``) from the SCM export, on the edits both gates carry (rows 3 and 43;
    docs/prereg-open-items-2.md item 7): the export's pair arrays (``rp.pair_reps`` and ``rp.pair_point`` of the pair
    (occam, replay), the evaluator's ``pairs``), Occam B = 32's AUC minus fresh-seed replay's, replicate by replicate
    (the paired bootstrap), in the all-n stratum (secondary) and in each single-n stratum (descriptive). The pooled
    TOST is a pre-specified secondary claim (BH), so the export gets every confirmatory check of ``check_export``
    (loop records of one namespace, not an exploratory run, the frozen settings ``expected_settings`` and the frozen
    PREREG's ``prereg_sha256``; the review of 2026-10-16), though not the primary count of replicates. Whether the
    two gates scored the same edits does not matter: the pair is always evaluated on the edits that carry both
    (``same_edits`` is reported). Refused where the pair is not exported (a gate not computed, or no edit carrying
    both)."""
    check_export(rp, seed_namespace="scm", primary=False, confirmatory=True, expected_settings=expected_settings,
                 prereg_sha256=prereg_sha256)
    pair = f"{occam}&{replay}"

    def diff(st: str) -> tuple[float | None, np.ndarray]:
        if pair not in rp.pairs(st):
            raise ValueError(f"the pair {pair} is not exported in {st} (a gate not computed, or no edit carries both)")
        a, b = rp.pair_point(st, pair, occam, "auc"), rp.pair_point(st, pair, replay, "auc")
        return (None if a is None or b is None else a - b), \
            np.asarray(rp.pair_reps(st, pair, occam, "auc"), np.float64) - \
            np.asarray(rp.pair_reps(st, pair, replay, "auc"), np.float64)

    per_n = {int(st.split("=", 1)[1]): diff(st) for st in rp.strata() if st.startswith("n=")}
    out = occam_statement(diff(pooled), per_n)
    out["same_edits"] = {st: bool(rp.same_edits(st, occam, replay)) for st in rp.strata()
                         if st == pooled or st.startswith("n=")}
    out["pair"] = pair
    return out
