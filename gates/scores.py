"""The score-only gates (PLAN §8.2; PREREG draft §7.2): pure functions of the logged data of one edit, or of one
loop's logged sequence for the stateful gates, each giving a continuous score (for the AUC and the matched-acceptance
threshold; larger means "more likely a true improvement") and the decision at the gate's own default rule.

No gate reads a label, a true risk or anything from the private rows: the inputs (``EditData``, ``LoopContext``) hold
only validation and training quantities and the loop's design constants. The labels live with the evaluator. One
optional exception: Thresholdout's unit "su" reads the draw's sigma0, which ``harness.loopscore.sigma0`` computes
exactly from the true P on the private rows (one constant per draw, no per-edit information, but a truth-side
quantity that Bottomless-real does not have). The default unit, "starter", estimates the same spread from the
starter's logged validation losses instead (the researcher's decision of 2026-10-13).

Conventions as in ``harness.rules``: losses are risks; every difference is parent minus child, so positive means the
child is better; the parent is the incumbent the edit was compared with in the loop (its logged parent). Every
rule parameter is a field of ``GateSettings`` with its default; ``SETTING_NOTES`` says where each default comes from.
The researcher approved the defaults as implemented on 2026-10-15 (the PREREG freeze list's Part 2 bundle, rows 61-69
and 72, with McNemar's z = 0 and the parity split named), and PREREG freezes them at one commit (row 44: "the exact
rule of each gate").

The gates and exactly what is implemented:

- **greedy** (F1's rule, design §4.1): score dV; accept iff dV > 0.
- **effect_size_k{k}**, k in ``effect_size_ks`` (PLAN §8.2, k in {0.5, 1, 2}): score z = dV / SE(dV), with
  SE(dV) = sd(d) / sqrt(n) from the per-row validation log-loss differences d (the record's ``sd_dV``, ddof = 1);
  accept iff dV > k SE(dV). With SE = 0, z is +inf, -inf or 0 by the sign of dV.
- **split_validation** ("select on half A of the validation set; accept only if half B agrees", PLAN §8.2): a
  fixed split of the n validation rows (``split``: "parity", rows 0, 2, 4, ... are A and rows 1, 3, 5, ... are B;
  the split needs no key, is the same for every edit, and is nested across n because the validation sets are nested
  prefixes); accept iff dV_A > 0 and dV_B > ``split_margin``; score min(dV_A, dV_B) (``split_score``).
- **thresholdout** (Dwork, Feldman, Hardt, Pitassi, Reingold, Roth, "Generalization in Adaptive Data Analysis and
  Holdout Reuse", https://arxiv.org/abs/1506.02629 v2, §4.1, Figure 1). Training set S_t = the 3,000 training rows
  (the in-sample per-row losses ``tr_ll`` of child and parent, design §5.9 and AMB-25); holdout S_h = the n validation
  rows; the query of an edit is the per-row loss difference parent minus child, so E_{S_t} = dTR (the in-sample
  improvement) and E_{S_h} = dV. Figure 1 as written: draw gamma ~ Lap(2 sigma), T_hat = T + gamma; per query, if the
  budget is spent the answer is "bottom" (``thresholdout_exhausted``: rejected); else eta ~ Lap(4 sigma), and if
  |E_{S_h} - E_{S_t}| > T_hat + eta the answer is E_{S_h} + xi with xi ~ Lap(sigma), the budget falls by 1 and T_hat
  is redrawn; otherwise the answer is E_{S_t}. Accept iff the answer > 0; score = the answer (nats). The queries are
  the loop's edits in attempt order (``thresholdout_queries``). Noise comes from a stream seeded by (``seed``,
  loop id), so a loop's answers are reproducible. Parameters: the paper's experiment (§5) used T = 0.04 and
  tau = 0.01 at n = 10,000 (§5 states no range for its queries, which are attribute-label correlations, and does not
  say that tau is Figure 1's sigma); reading them as T = 4 / sqrt(n) and sigma = 1 / sqrt(n) is this module's
  choice, not the paper's. Here T and sigma are ``thresholdout_threshold`` and ``thresholdout_noise`` times the unit
  s / sqrt(n), with s the sd (ddof = 1) of the starter's per-row validation log-loss on the loop's n rows
  (``thresholdout_unit`` "starter": fixed per loop, known after index 0, before any query, and computable on real
  data alike); "su" takes s = sigma0 (one SU of the draw, definition 3) and "se" the edit's own paired SE. That
  experiment used
  Gaussian noise and stated no budget; Figure 1 uses Laplace noise (``thresholdout_distribution``) and the default
  budget is unlimited (``thresholdout_budget`` None). Not as analysed: the paper's guarantees are for queries with
  values in [0, 1]; per-row log-loss differences are bounded only by the probability clip (``L_MAX``).
- **reuse** and **reuse_sign** (REUSE, "Which Self-Improvements Should We Trust?", https://arxiv.org/abs/2609.33180
  v2, §2.2, Algorithm 1, Eqs. 3-7, 9-10, Table 2; no code released; read from https://arxiv.org/html/2609.33180v2 on
  2026-10-12). Each valid proposal is one round with one candidate tested on the reused validation set (K = 1 per
  round, which §2.2 says Theorem 1 covers), the round index is the record's valid-proposal index t, and p is the
  number of promotions so far. The round budget is Eq. 4,
  delta_{t,p} = alpha w_t v_p / (C(t-1, p) K^(p+1)) with w_t = 1 / (t (t + 1)), v_p = 1 / ((p + 1)(p + 2)),
  alpha = 0.05 (Table 2), K = 1. p counts the gate's own promotions among the loop's earlier edits
  (``reuse_history`` "gate"; "greedy" counts the loop's acceptances instead).
  - *reuse* (the bounded-score route, Lemma A1 and Remark A1): Z_i = d_i / L_MAX in [-1, 1], with d_i the per-row
    validation log-loss difference and L_MAX the largest per-row log-loss the probability clip allows; with
    L = ln(2 / delta), s+ = max{q in [mean Z^2, 1]: n kl(mean Z^2 || q) <= L} (Eq. 5, kl the Bernoulli divergence),
    eps(v, L) = 2L / (3n) + sqrt((2L / (3n))^2 + 2 v L / n) (Eq. 6), lcb = mean Z - eps(s+, L) (Eq. 7). Accept iff
    lcb > gamma (Remark A1; gamma = 0, Table 2); score = lcb in nats. With one candidate per round there is no
    screening step, so the whole round budget goes to the bound (``reuse_lcb_share`` = 1).
  - *reuse_sign* (the pass/fail route the paper's experiments use, on the per-row 0/1 validation errors): n+ = rows
    the child gets right and the parent wrong, n- the reverse, M = n+ + n-; pi = P(Bin(M, 1/2) >= n+) (Eq. 3,
    pi = 1 when M = 0); accept iff pi <= rho delta_{t,p} (Algorithm 1 line 4, rho = 1/2, Table 2); score
    ln(rho delta) - ln(pi). The certificate (lines 8 and 10) does not enter the decision and is not computed.
  - *Not implemented:* the multi-candidate rounds and the argmax over passing candidates (one candidate per round
    here), and the development-set draft threshold z_dev >= 1.645 of Table 2 (the loop has no development set).
  - *At its own rule the bounded route almost never accepts at n <= 2,000*: with per-row differences normalised by
    L_MAX (about 13.8 nats at CLIP_EPS = 1e-6) and a per-row SD of 0.3, the smallest dV it accepts at round t = 1
    is about 0.89 nats at n = 200 and 0.09 at n = 2,000 (0.013 at n = 20,000), and more in later rounds (the
    adversarial review of 2026-10-12). That is Lemma A1 as written; its matched-acceptance score is still
    informative. The sign route is the one the paper's experiments use.
  - *History:* p counts the gate's promotions among the loop's greedy-accepted edits only. For the bounded route
    that is exact (dV <= 0 gives lcb < 0 <= gamma); for the sign route a proposal with dV <= 0 could pass the sign
    test on 0/1 errors, so p, and delta_{t,p}, can differ from REUSE run on every valid proposal.
- **bonferroni** and **bonferroni_mcnemar** ("Bonferroni-style" in REUSE §3.1 and Appendix B.3: the PACE-style
  one-sided McNemar test at level 0.05 / (T K), "splitting the error budget evenly over all potential comparisons of
  a run"). Here the potential comparisons of a loop are its budget K of valid proposals, one candidate each, so the
  level is ``bonferroni_alpha`` / K. *bonferroni_mcnemar* is the paper's statistic on the per-row 0/1 errors,
  z = (n+ - n-) / sqrt(n+ + n-), p = 1 - Phi(z); when no row flips (n+ + n- = 0), z = 0 and p = 1 (the researcher's
  decision of 2026-10-15, PREREG freeze list row 66; it was -inf): ``z_score``'s value for a zero difference with zero
  SE and the limit at n+ = n-, so such an edit ranks with those that flip rows evenly, above any that flips rows only
  the wrong way, and is never accepted. *bonferroni* is the same one-sided test on the per-row log-loss differences,
  z = dV / SE(dV) (the metric the loop selects on). Accept iff p <= level; score z. *bonferroni* has effect-size's
  score, so at matched acceptance the two are the same gate.

The evaluator compares gates on the greedy-accepted edits (``gates.EDIT_FLAG``), each against its logged parent:
PLAN §10's per-edit approximation. A gate that would have rejected an earlier edit would have changed later parents,
proposals and feedback; split-validation's half B and Thresholdout's holdout were also shown to the proposer through
F1's feedback, which an online gate would hold back. The online confirmation (PLAN §8.1) is what tests that.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

from bottomless.risk import CLIP_EPS, ROW_SUM_TOL

MAX_CLASSES = 3  # definition 1: binary tasks and a few 3-class ones
# The largest per-row log-loss the scorer can give: rows are clipped at CLIP_EPS and renormalised, and accepted rows
# sum to within ROW_SUM_TOL of 1 (``bottomless.risk.check_proba``, ``clip_renorm``), so the true-class probability is
# at least CLIP_EPS / (1 + ROW_SUM_TOL + MAX_CLASSES CLIP_EPS). The smallest is 0. CLIP_EPS = 1e-6 as built is decided
# (the researcher's decision of 2026-10-15, freeze-list row 10).
L_MAX = -math.log(CLIP_EPS) + math.log(1.0 + ROW_SUM_TOL + MAX_CLASSES * CLIP_EPS)

SPLITS = ("parity", "halves")
SPLIT_SCORES = ("min", "min_z", "B")
THRESHOLDOUT_UNITS = ("starter", "su", "se")
THRESHOLDOUT_QUERIES = ("edits", "valid")
DISTRIBUTIONS = ("laplace", "gaussian")
REUSE_HISTORIES = ("gate", "greedy")


@dataclass(frozen=True)
class GateSettings:
    """Every rule parameter of the score-only gates, at its default (approved 2026-10-15, frozen with PREREG;
    ``SETTING_NOTES``)."""
    effect_size_ks: tuple[float, ...] = (0.5, 1.0, 2.0)
    split: str = "parity"
    split_score: str = "min"
    split_margin: float = 0.0
    thresholdout_threshold: float = 4.0
    thresholdout_noise: float = 1.0
    thresholdout_unit: str = "starter"
    thresholdout_budget: int | None = None
    thresholdout_distribution: str = "laplace"
    thresholdout_queries: str = "edits"
    thresholdout_exhausted: str = "reject"
    reuse_alpha: float = 0.05
    reuse_rho: float = 0.5
    reuse_gamma: float = 0.0
    reuse_lcb_share: float = 1.0
    reuse_history: str = "gate"
    reuse_candidates_per_round: int = 1
    reuse_score_range: float = L_MAX
    bonferroni_alpha: float = 0.05
    seed: int = 20261016

    def __post_init__(self) -> None:
        checks = [(self.split, SPLITS), (self.split_score, SPLIT_SCORES), (self.thresholdout_unit, THRESHOLDOUT_UNITS),
                  (self.thresholdout_queries, THRESHOLDOUT_QUERIES), (self.thresholdout_distribution, DISTRIBUTIONS),
                  (self.thresholdout_exhausted, ("reject",)), (self.reuse_history, REUSE_HISTORIES)]
        for value, allowed in checks:
            if value not in allowed:
                raise ValueError(f"{value!r} is not one of {allowed}")
        if not self.effect_size_ks or any(not (k >= 0) for k in self.effect_size_ks):
            raise ValueError("effect_size_ks must be non-negative multipliers")
        if len({_k_name(k) for k in self.effect_size_ks}) != len(self.effect_size_ks):
            raise ValueError("effect_size_ks repeat a multiplier")
        if not (self.thresholdout_threshold >= 0 and self.thresholdout_noise > 0):
            raise ValueError("Thresholdout needs a threshold >= 0 and a noise scale > 0")
        if self.thresholdout_budget is not None and self.thresholdout_budget < 0:
            raise ValueError("the Thresholdout budget is a count >= 0, or None (unlimited)")
        for name in ("reuse_alpha", "reuse_rho", "bonferroni_alpha"):
            if not 0 < getattr(self, name) < 1:
                raise ValueError(f"{name} must lie in (0, 1)")
        if not 0 < self.reuse_lcb_share <= 1 or self.reuse_candidates_per_round < 1 or not self.reuse_score_range > 0:
            raise ValueError("reuse_lcb_share in (0, 1], reuse_candidates_per_round >= 1, reuse_score_range > 0")

    def to_json(self) -> dict:
        d = asdict(self)
        d["effect_size_ks"] = list(self.effect_size_ks)
        return d


# Where each default comes from, and what was decided: the researcher approved every default as implemented on
# 2026-10-15 (the freeze list's Part 2 bundle, rows 62-66, and row 10); PREREG freezes the rules at one commit (row 44).
SETTING_NOTES: dict[str, dict] = {
    "effect_size_ks": {"source": "PLAN §8.2: k in {0.5, 1, 2}", "open": "decided (the researcher's decision of "
                       "2026-10-15, freeze-list row 62): SE(dV) as sd/sqrt(n) with ddof = 1 (the record's sd_dV) and "
                       "a strict '>'; k = 1 is the reference, and k = 0.5 and 2 share its score, so they are reported "
                       "at their own rules only (row 70)"},
    "split": {"source": "Claude's proposal, approved by name on 2026-10-15 (freeze-list row 63)", "open": "decided: "
              "the parity split (rows 0, 2, 4, ... in half A), random in distribution because the validation rows "
              "are independent draws (SCM) or a keyed permutation (real data), exactly 50/50 and nested across n; it "
              "departs from the design's wording 'halves from a named stream offline' (design §5.9), which the "
              "approval names"},
    "split_score": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 63)", "open": "decided: the "
                    "smaller of the two halves' dV (min), above 0 exactly when the rule accepts at margin 0"},
    "split_margin": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 63)", "open": "decided: "
                     "'half B agrees' means dV_B > 0"},
    "thresholdout_threshold": {"source": "Dwork et al. §5: T = 0.04 at n = 10,000 (read as 4/sqrt(n) here; §5 "
                               "states no query range)", "open": "decided (the researcher's decision of 2026-10-15, "
                               "freeze-list row 64): 4 times the unit decided on 2026-10-13 (thresholdout_unit "
                               "'starter': the starter's per-row validation log-loss sd / sqrt(n)), so T = 4 s / "
                               "sqrt(n); the multiple is the code's reading of §5, not a rule the paper states"},
    "thresholdout_noise": {"source": "Dwork et al. §5: tau = 0.01 at n = 10,000 (read as sigma = 1/sqrt(n) here)",
                           "open": "decided (row 64): 1 times the decided unit (as above), so sigma = s / sqrt(n)"},
    "thresholdout_unit": {"source": "the researcher's decision of 2026-10-13 (Claude's option c): the starter's "
                          "per-row validation log-loss sd / sqrt(n), fixed per loop and available on real data",
                          "open": "decided; the alternatives were sigma0 / sqrt(n) (SU of the draw, computed from the "
                          "true P, absent on real data) and the edit's own paired SE (data-dependent)"},
    "thresholdout_budget": {"source": "none stated in Dwork et al. §5; unlimited here", "open": "decided (row 64): "
                            "unlimited (about 34 queries per loop, its accepted edits)"},
    "thresholdout_distribution": {"source": "Dwork et al. Figure 1 (Laplace); their §5 experiment used Gaussian",
                                  "open": "decided (row 64): Laplace"},
    "thresholdout_queries": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 64)", "open":
                             "decided: the greedy-accepted edits (the edits the gate is asked about), in attempt "
                             "order, not every valid proposal; the choice changes only the noise realisations"},
    "thresholdout_exhausted": {"source": "Dwork et al. Figure 1 outputs 'bottom'", "open": "decided (row 64): bottom "
                               "reads as a rejection (never reached while the budget is unlimited)"},
    "reuse_alpha": {"source": "REUSE Table 2: alpha = 0.05", "open": "decided (the researcher's decision of "
                    "2026-10-15, freeze-list row 65)"},
    "reuse_rho": {"source": "REUSE Table 2: rho = 1/2", "open": "decided (row 65); only the sign-test route uses it"},
    "reuse_gamma": {"source": "REUSE Table 2: gamma = 0", "open": "decided (row 65): no practical margin (the "
                    "study's delta is a truth-side threshold and is not used by any gate)"},
    "reuse_lcb_share": {"source": "Claude's reading, approved 2026-10-15 (freeze-list row 65)", "open": "decided: "
                        "the bounded route with one candidate per round has no screening step, so the whole round "
                        "budget goes to the bound (1); Algorithm 1 splits rho / (1 - rho) between the screen and the "
                        "bound"},
    "reuse_history": {"source": "Claude's reading of Eq. 4 offline, approved 2026-10-15 (freeze-list row 65)",
                      "open": "decided: p as the gate's own promotions among the loop's earlier edits ('gate'); "
                      "offline every edit was accepted by the loop, so its real acceptances ('greedy') would raise p "
                      "at every edit"},
    "reuse_candidates_per_round": {"source": "REUSE §2.2: K = 1 when one candidate is tested per round", "open":
                                   "decided (row 65)"},
    "reuse_score_range": {"source": "the probability clip (bottomless.risk.CLIP_EPS = 1e-6, decided 2026-10-15, "
                          "freeze-list row 10)", "open": "decided (row 65): log-loss differences normalised to "
                          "[-1, 1] by the largest possible loss"},
    "bonferroni_alpha": {"source": "REUSE §3.1 / Appendix B.3: 0.05 split over all potential comparisons", "open":
                         "decided (the researcher's decision of 2026-10-15, freeze-list row 66): the number of "
                         "potential comparisons is the loop's own K (100, or 300 for the K = 300 subset if its edits "
                         "are evaluated); both statistics are computed and bonferroni_mcnemar is the Bonferroni gate "
                         "(row 70: the log-loss z variant has effect-size's score). McNemar's score when no row flips "
                         "(n+ = n- = 0) is z = 0 with p = 1 (named in the approval; it was -inf), z_score's convention "
                         "and the limit at n+ = n-, above an edit that only flips rows the wrong way (common for "
                         "log-loss edits at small n, so it shapes the AUC; reuse_sign ties every n+ = 0 edit)"},
    "seed": {"source": "Claude's choice, approved 2026-10-15 (freeze-list row 64)", "open": "decided: Thresholdout's "
             "noise stream (one realisation per loop)"},
}


# inputs ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EditData:
    """What the score-only gates read of one valid proposal and its logged parent (parent minus child per row).

    ``v_diff``, ``err_diff`` and ``tr_diff`` are the per-row validation log-loss, validation 0/1 error and in-sample
    training log-loss differences; ``dV`` and ``sd_dV`` are the record's (the same quantities as float64 means).
    ``edit`` marks the edit set (``gates.is_edit``); other proposals are passed only to a mechanism that queries
    every valid proposal (Thresholdout with ``thresholdout_queries`` "valid")."""
    a: int
    t: int
    dV: float
    sd_dV: float | None
    v_diff: np.ndarray | None = None
    err_diff: np.ndarray | None = None
    tr_diff: np.ndarray | None = None
    prior_accepts: int | None = None  # the loop's acceptances before this attempt (REUSE's history "greedy")
    edit: bool = True


@dataclass(frozen=True)
class LoopContext:
    """A loop's design constants the gates may read: never a label, a true risk or a private row."""
    loop_id: str
    n: int
    K: int  # the loop's budget of valid proposals (Bonferroni's number of potential comparisons)
    sigma0: float | None = None  # sigma0_ll of the draw (loop.json): Thresholdout's unit "su" (truth-side)
    starter_sd: float | None = None  # sd (ddof = 1) of the starter's per-row V log-loss: Thresholdout's unit "starter"


@dataclass(frozen=True)
class GateOutput:
    score: float  # larger = more likely a true improvement; may be +-inf
    accept: bool  # the decision at the gate's own rule
    info: dict = field(default_factory=dict)


def _k_name(k: float) -> str:
    return f"effect_size_k{float(k):g}"


def gate_names(settings: GateSettings = GateSettings()) -> tuple[str, ...]:
    return ("greedy", *(_k_name(k) for k in settings.effect_size_ks), "split_validation", "thresholdout", "reuse",
            "reuse_sign", "bonferroni", "bonferroni_mcnemar")


def _need(x, what: str, e: EditData) -> np.ndarray:
    if x is None:
        raise ValueError(f"a{e.a}: this gate needs {what}, which the edit's data do not hold")
    return np.asarray(x)


# per-edit gates -------------------------------------------------------------------------------------------------------
def z_score(dV: float, se: float) -> float:
    if se > 0:
        return float(dV) / float(se)
    return math.inf if dV > 0 else (-math.inf if dV < 0 else 0.0)


def paired_se(e: EditData, n: int) -> float:
    """SE(dV) = sd(d) / sqrt(n): the record's ``sd_dV`` (ddof = 1), else from the per-row differences."""
    sd = e.sd_dV
    if sd is None or not math.isfinite(sd):
        d = _need(e.v_diff, "per-row validation losses (for SE(dV))", e).astype(np.float64)
        sd = float(d.std(ddof=1)) if d.size > 1 else 0.0
    return float(sd) / math.sqrt(n)


def greedy(e: EditData) -> GateOutput:
    return GateOutput(float(e.dV), bool(e.dV > 0))


def effect_size(e: EditData, ctx: LoopContext, k: float) -> GateOutput:
    se = paired_se(e, ctx.n)
    return GateOutput(z_score(e.dV, se), bool(e.dV > k * se))


def split_masks(n: int, split: str = "parity") -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks of halves A and B of n validation rows (fixed; no key)."""
    if n < 2:
        raise ValueError("a split needs at least 2 validation rows")
    idx = np.arange(n)
    if split == "parity":
        a = idx % 2 == 0
    elif split == "halves":
        a = idx < (n + 1) // 2
    else:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    return a, ~a


def split_validation(e: EditData, ctx: LoopContext, s: GateSettings) -> GateOutput:
    d = _need(e.v_diff, "per-row validation losses of child and parent", e).astype(np.float64)
    if d.size != ctx.n:
        raise ValueError(f"a{e.a}: {d.size} validation rows, not n = {ctx.n}")
    A, B = split_masks(ctx.n, s.split)
    dA, dB = float(d[A].mean()), float(d[B].mean())
    accept = bool(dA > 0 and dB > s.split_margin)
    if s.split_score == "min":
        score = min(dA, dB)
    elif s.split_score == "B":
        score = dB
    else:  # "min_z"
        score = min(z_score(dA, _sd(d[A]) / math.sqrt(A.sum())), z_score(dB, _sd(d[B]) / math.sqrt(B.sum())))
    return GateOutput(score, accept, {"dV_A": dA, "dV_B": dB})


def _sd(x: np.ndarray) -> float:
    return float(x.std(ddof=1)) if x.size > 1 else 0.0


def bonferroni_level(ctx: LoopContext, s: GateSettings) -> float:
    return s.bonferroni_alpha / (ctx.K * s.reuse_candidates_per_round)


def bonferroni(e: EditData, ctx: LoopContext, s: GateSettings) -> GateOutput:
    z = z_score(e.dV, paired_se(e, ctx.n))
    return GateOutput(z, bool(norm.sf(z) <= bonferroni_level(ctx, s)))


def discordant(e: EditData) -> tuple[int, int]:
    """(n+, n-): rows the child gets right and the parent wrong, and the reverse (per-row 0/1 errors)."""
    d = _need(e.err_diff, "per-row 0/1 validation errors of child and parent", e)
    return int(np.count_nonzero(d > 0)), int(np.count_nonzero(d < 0))


def bonferroni_mcnemar(e: EditData, ctx: LoopContext, s: GateSettings) -> GateOutput:
    up, down = discordant(e)
    if up + down == 0:  # no row flips: z = 0 and p = 1 (module docstring; the decision of 2026-10-15)
        return GateOutput(0.0, False, {"n_plus": 0, "n_minus": 0})
    z = (up - down) / math.sqrt(up + down)
    return GateOutput(z, bool(norm.sf(z) <= bonferroni_level(ctx, s)), {"n_plus": up, "n_minus": down})


# REUSE ----------------------------------------------------------------------------------------------------------------
def log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        raise ValueError(f"C({n}, {k}) is not defined")
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def reuse_log_delta(t: int, p: int, alpha: float, candidates: int = 1) -> float:
    """ln delta_{t,p} of REUSE Eq. 4: alpha w_t v_p / (C(t-1, p) K^(p+1)), w_t = 1/(t(t+1)), v_p = 1/((p+1)(p+2))."""
    if t < 1 or p < 0 or p > t - 1:
        raise ValueError(f"round t = {t} with p = {p} promotions is not a REUSE state")
    return (math.log(alpha) - math.log(t) - math.log(t + 1) - math.log(p + 1) - math.log(p + 2)
            - log_comb(t - 1, p) - (p + 1) * math.log(candidates))


def _kl(a: float, b: float) -> float:
    """Bernoulli divergence kl(a || b), b in (0, 1)."""
    out = 0.0 if a <= 0 else a * math.log(a / b)
    return out + (0.0 if a >= 1 else (1 - a) * math.log((1 - a) / (1 - b)))


def second_moment_ucb(m2: float, n: int, L: float, iters: int = 200) -> float:
    """s+ of REUSE Eq. 5: max{q in [m2, 1]: n kl(m2 || q) <= L}, by bisection (the upper end, so never smaller)."""
    m2 = min(max(float(m2), 0.0), 1.0)
    if m2 >= 1.0:
        return 1.0
    lo, hi = m2, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if n * _kl(m2, mid) <= L:
            lo = mid
        else:
            hi = mid
    return hi


def bernstein_eps(v: float, L: float, n: int) -> float:
    """REUSE Eq. 6: eps(v, L) = 2L/(3n) + sqrt((2L/(3n))^2 + 2 v L / n)."""
    c = 2.0 * L / (3.0 * n)
    return c + math.sqrt(c * c + 2.0 * v * L / n)


def reuse_lcb(z: np.ndarray, L: float) -> float:
    """REUSE Eq. 7: lcb(z, L) = mean z - eps(s+(z; L), L) for z in [-1, 1] (Lemma A1)."""
    z = np.asarray(z, np.float64)
    if z.size < 1 or np.any(np.abs(z) > 1.0 + 1e-12):
        raise ValueError("REUSE's bounded route needs at least one paired difference in [-1, 1]")
    n = int(z.size)
    return float(z.mean()) - bernstein_eps(second_moment_ucb(float(np.mean(z * z)), n, L), L, n)


def log_sign_pvalue(up: int, down: int) -> float:
    """ln pi(n+, M) of REUSE Eq. 3: ln P(Bin(M, 1/2) >= n+), M = n+ + n-, exact (no underflow); 0 when M = 0."""
    M = up + down
    if M == 0 or up == 0:
        return 0.0
    j = np.arange(up, M + 1, dtype=np.float64)
    terms = gammaln(M + 1) - gammaln(j + 1) - gammaln(M - j + 1)
    return float(min(0.0, logsumexp(terms) - M * math.log(2.0)))


def reuse(edits: Sequence[EditData], ctx: LoopContext, s: GateSettings, route: str = "bounded") -> list[GateOutput]:
    """REUSE (module docstring) over one loop's edits in attempt order: one output per edit."""
    out, p = [], 0
    for e in edits:
        hist = p if s.reuse_history == "gate" else int(_need(e.prior_accepts, "the loop's earlier acceptances", e))
        ld = reuse_log_delta(int(e.t), hist, s.reuse_alpha, s.reuse_candidates_per_round)
        if route == "bounded":
            d = _need(e.v_diff, "per-row validation losses of child and parent", e).astype(np.float64)
            if np.any(np.abs(d) > s.reuse_score_range):
                raise ValueError(f"a{e.a}: a per-row loss difference exceeds the score range {s.reuse_score_range}")
            L = math.log(2.0) - math.log(s.reuse_lcb_share) - ld  # ln(2 / (share delta))
            lcb = reuse_lcb(d / s.reuse_score_range, L) * s.reuse_score_range
            ok = lcb > s.reuse_gamma * s.reuse_score_range
            o = GateOutput(lcb, bool(ok), {"log_delta": ld, "p": hist})
        elif route == "sign":
            up, down = discordant(e)
            lp = log_sign_pvalue(up, down)
            level = math.log(s.reuse_rho) + ld
            o = GateOutput(level - lp, bool(lp <= level), {"log_delta": ld, "p": hist, "n_plus": up, "n_minus": down})
        else:
            raise ValueError(f"route must be 'bounded' or 'sign', not {route!r}")
        p += int(o.accept)
        out.append(o)
    return out


# Thresholdout ---------------------------------------------------------------------------------------------------------
def loop_rng(seed: int, *parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *(zlib.crc32(str(x).encode()) for x in parts)]))


def thresholdout(queries: Sequence[EditData], ctx: LoopContext, s: GateSettings) -> list[GateOutput]:
    """Thresholdout (module docstring) over one loop's queries in attempt order: one output per query."""
    rng = loop_rng(s.seed, ctx.loop_id, "thresholdout")
    noise = rng.laplace if s.thresholdout_distribution == "laplace" else rng.normal

    def unit(e: EditData) -> float:
        if s.thresholdout_unit in ("starter", "su"):
            sd = ctx.starter_sd if s.thresholdout_unit == "starter" else ctx.sigma0
            if sd is None or not sd > 0:
                need = "the starter's validation losses" if s.thresholdout_unit == "starter" else "the draw's sigma0"
                raise ValueError(f"{ctx.loop_id}: Thresholdout's unit {s.thresholdout_unit!r} needs {need}")
            return float(sd) / math.sqrt(ctx.n)
        return paired_se(e, ctx.n)

    budget = s.thresholdout_budget
    gamma = noise(0.0, 2.0)  # in units: scaled per query (the unit is fixed per loop under "starter" and "su")
    out = []
    for e in queries:
        u = unit(e)
        sigma, T = s.thresholdout_noise * u, s.thresholdout_threshold * u
        if budget is not None and budget < 1:
            out.append(GateOutput(-math.inf, False, {"holdout": False, "exhausted": True}))
            continue
        tr = _need(e.tr_diff, "in-sample training losses of child and parent", e).astype(np.float64)
        E_t, E_h = float(tr.mean()), float(e.dV)
        eta = noise(0.0, 4.0) * sigma
        if abs(E_h - E_t) > T + gamma * sigma + eta:
            ans = E_h + noise(0.0, 1.0) * sigma
            gamma = noise(0.0, 2.0)
            budget = None if budget is None else budget - 1
            used = True
        else:
            ans, used = E_t, False
        out.append(GateOutput(ans, bool(ans > 0), {"holdout": used, "exhausted": False}))
    return out


# one loop -------------------------------------------------------------------------------------------------------------
def score_loop(ctx: LoopContext, proposals: Sequence[EditData], s: GateSettings = GateSettings()
               ) -> dict[int, dict[str, GateOutput]]:
    """Every score-only gate on one loop: {attempt a of each edit: {gate: output}}. ``proposals`` are the loop's
    edits (and, for Thresholdout's "valid" queries, its other valid proposals) in attempt order."""
    props = sorted(proposals, key=lambda e: e.a)
    if len({e.a for e in props}) != len(props):
        raise ValueError(f"{ctx.loop_id}: an attempt appears twice")
    edits = [e for e in props if e.edit]
    out: dict[int, dict[str, GateOutput]] = {e.a: {} for e in edits}
    for e in edits:
        g = out[e.a]
        g["greedy"] = greedy(e)
        for k in s.effect_size_ks:
            g[_k_name(k)] = effect_size(e, ctx, k)
        g["split_validation"] = split_validation(e, ctx, s)
        g["bonferroni"] = bonferroni(e, ctx, s)
        g["bonferroni_mcnemar"] = bonferroni_mcnemar(e, ctx, s)
    queries = edits if s.thresholdout_queries == "edits" else props
    for e, o in zip(queries, thresholdout(queries, ctx, s)):
        if e.edit:
            out[e.a]["thresholdout"] = o
    for route, name in (("bounded", "reuse"), ("sign", "reuse_sign")):
        for e, o in zip(edits, reuse(edits, ctx, s, route)):
            out[e.a][name] = o
    names = gate_names(s)
    for a, g in out.items():
        if tuple(sorted(g)) != tuple(sorted(names)):
            raise AssertionError(f"a{a}: gates {sorted(g)} != {sorted(names)}")
    return out


def iter_names(outputs: Iterable[dict[str, GateOutput]]) -> list[str]:
    names: list[str] = []
    for g in outputs:
        for k in g:
            if k not in names:
                names.append(k)
    return names
