"""The mixed models of PREREG's decision rule (``docs/prereg-freeze-list.md`` row 49 and Part 1 item 9, decided by the
researcher on 2026-10-15; PLAN §10 "Inference": the bootstrap and a mixed model must agree in sign and significance
for primary claims). scipy only: statsmodels is not installed, and its MixedLM has no log link. A library; nothing here
reads a file. Their Wald estimates go into ``analysis.inference.decide`` beside the bootstrap's.

- **Linear mixed model** (``lmm``): y = X β + u_instance + v_(instance, draw) + ε, with independent normal random
  intercepts for the instance and for the draw within it (row 49: random instance intercepts as PLAN says, plus
  Claude's draw-within-instance intercept, labelled as a proposal), and normal residuals of one variance. Fitted by
  REML (statsmodels' default; ``reml=False`` gives ML): the residual variance is profiled out, β is the GLS estimate,
  and the logs of the two variance ratios (to the residual's) are found by bounded quasi-Newton search (L-BFGS-B) from
  three starts, then polished by Nelder-Mead; a ratio at its lower bound is a variance of zero. ``converged``: some
  run that reported success reached the chosen optimum's criterion (the failure rule reads it, below). **The
  reference distribution** (the researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 3): the Wald
  test of every mixed model of the decision rule uses a t reference on instances − 1 degrees of freedom, instances
  being the number of distinct instances (clusters) in that fit (``instance_df``: 11 with 12 instances; a t reference
  with fewer than 2 instances is refused, ValueError, before the fit), as H4's uses one on datasets − 1 (below):
  ``paired_fit`` (H2's TPE comparison, F0 against F1), ``h2_share``, ``gate_contrast`` and so
  ``h3_best_gate_contrast`` (H3), and H1's log-link model (``h1_mixed``, ``LogLinkFit.wald_b``). The reason: with 12
  instances (6 datasets for H4) the two-stage percentile cluster bootstrap is itself mildly anti-conservative at the
  small Holm levels, and a normal-reference Wald test is lenient in the same direction (the instance-level spread is
  estimated from 12 groups), so requiring both methods (``inference.decide``) does not restore the level and the
  family-wise error cannot rest on the bootstrap side alone. The earlier rule was row 49's normal reference, as
  statsmodels' MixedLM reports, which docs/prereg-open-items-2.md item 3 kept on 2026-10-15; its declined alternative,
  this t reference, was taken on 2026-10-17. The fits' own ``LMMFit.wald`` and ``LogLinkFit.wald_b`` keep the normal
  reference when no ``df`` is passed, for the exploratory simulations. Row 49's uses, with open-items item 6 (decided
  2026-10-15):
  - H2's optimism share: the per-loop contrast of ``inference.h2_share``, intercept only (``h2_share``);
  - H2's TPE comparison and H3's F0 against F1 (open-items item 6 (a), (b), a named change of form within row 49's
    class): per shared (instance, draw) cell, the difference E1_LLM − E1_TPE in SU, or the linear contrast
    (T_0 − T_K)_F0 − 0.7 (T_0 − T_K)_F1 in nats, fitted intercept-only with random instance intercepts
    (``paired_fit``, ``tpe_contrast``, ``f0_f1``). The cells are the bootstrap's shared cells only
    (``inference.shared_cells``; row 84: "only the F1 draws that F0 also has"), so both methods estimate the same
    contrast: on cells balanced over instances the two points are equal. The instance intercept carries the
    contrast's spread between instances, as the bootstrap's resampling of instances does; the stacked fit first
    built (one mean per arm, a shared cell intercept) understated the SE when the contrast varies by instance;
  - H3's gate contrasts (primary contrast 3): per loop, the false promotions under the gate minus those under
    effect-size k = 1, at the stratum's matched threshold fixed from the full sample (``gate_loop_differences``),
    intercept only, with random instance and draw-within-instance intercepts (``gate_contrast``; a pooled stratum
    holds a draw's loops at two n, the joint bootstrap's unit, docs/prereg-open-items-2.md item 1). H3's best gate is
    the one chosen on the full sample (``best_gate``) among the stratum's candidates (``H3_CANDIDATES``, open-items
    item 7: at n = 200 split-validation and fresh-seed replay, in the pooled n ≥ 2,000 stratum every ranked gate but
    the reference itself, Claude's reading; a tie goes to the earlier gate in PREREG section 7.2's order).
    ``h3_best_gate_contrast`` makes that choice once and fits the chosen gate's contrast, or gives
    ``inference.NotTestable`` when every candidate is undefined. **At n = 200 the choice is adjusted for** (the
    researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1, ``H3_MULTIPLICITY``): the chosen gate
    is tested at α_j / 2, p = min(1, 2p), a Bonferroni over H3's two named gates (``inference.Evidence``'s
    ``multiplicity`` 2), so the interval check of its "at least 5 pp" claim is made on the equal-tailed (1 − α_j)
    interval instead of the (1 − 2α_j) one, on the end the claim reads (the upper end of gate − k = 1's interval for
    at_most(−0.05); the lower end in PREREG's reduction orientation). Without it, when the two gates are close the mixed side tests
    whichever looks better by chance, and since a claim passes only if both methods pass, its error rate reaches about
    twice its Holm level at a tie (1 − (1 − a)² ≈ 2a): the bootstrap's re-selection in every replicate (item 6) does
    not cover it, being the more lenient of the two methods at a tie. In the pooled n ≥ 2,000 stratum there is no
    adjustment: the claim there is "no more than 5 pp", for which the bootstrap's re-selection of the best gate in every replicate is conservative for that claim, and a claim needs both methods (docs/prereg-open-items-3.md item 1); the full-sample choice alone is conservative only when the candidates' standard errors are similar;
  - H4's FPR cut (open-items item 6 (c), correcting row 49's comparator): the chosen gate at its own rule against
    greedy, which accepts every real-data edit (``h4_fpr_cut``). The claim is judged on the two-sided (1 − α_i) Wald
    interval excluding 0 on the side where the gate is better, and the 30% point on row 86's ratio. **Decided by the
    researcher on 2026-10-15** (docs/prereg-open-items-2.md items 1 and 2; a named change to row 49's normal
    reference, made then for H4 only; since 2026-10-17 every mixed model takes a t reference, above): the per-loop
    value is the delta method's (``H4_PER_LOOP = "delta"``), the reference distribution is t on datasets − 1 degrees
    of freedom (``H4_REFERENCE = "t"``; 5 df with 6 datasets), and the model is intercept only with random dataset
    intercepts and, to match the joint bootstrap's (dataset, draw) unit,
    random draw-within-dataset intercepts (a draw's real-data loops at n = 200 and 2,000 share their rows). The
    per-loop values (``gate_greedy_loop_differences``; both have mean FPR_gate − FPR_greedy exactly):
    - ``"delta"`` (decided): the ratio estimators' linearisation, FPR_gate − FPR_greedy + L [(FP_gate,l − FPR_gate
      A_l) / A − (FP_greedy,l − FPR_greedy N_l) / N]. Its SE is 0.92-1.00 times the estimate's spread
      (``results/h4-mixed-sim/h4-mixed-sim-20261015``, exploratory: 6 datasets x 20 loops, dataset SD 0 to 0.10,
      300 replicates each); with dataset effects its normal-reference interval under-covers (95%: 0.92 and 0.89 at
      dataset SD 0.05 and 0.10), and with the t reference on 5 df it covers 0.95-1.00 in every setting;
    - ``"fixed"`` (not chosen; kept for that simulation): (FP_gate,l N / A − FP_greedy,l) L / N, with N (edits) and A
      (the gate's acceptances) fixed from the full pooled sample. It ignores that FPR_gate is a ratio whose numerator
      and denominator move together, so its Wald SE is about 1.7-1.9 times the spread there.
    The limits PREREG states (item 2): one data-generating process with balanced datasets, only 6 datasets, and the
    ratio estimator's small bias; the simulation had one loop per (dataset, draw) cell, so no draw term.

  When every (instance, draw) cell holds one row, a draw intercept cannot be told from the residual (only the sum of
  the two variances enters the likelihood); the fit then leaves it out and says so (``draw_term`` False). The model
  and β's estimate are the same.
- **H1's log-link model** (``loglink``; row 49 (1)): loop optimism in metric units at K = 100,
  O ~ N(μ, σ²) with log μ = a + u_instance + w_(instance, draw) + b log n, u and w independent normal random
  intercepts (w is the draw-within-instance proposal, as above; ``draw_term=False`` gives PLAN's instance-only model).
  Maximum likelihood, with the random intercepts integrated out by adaptive Gauss-Hermite quadrature (``nodes`` per
  dimension, placed at the posterior mode; for the draw term, nested: an inner integral per draw inside the
  instance's; ``_LogLink``). Plain Gauss-Hermite nodes, placed for the prior, were tried first and are not accurate
  here (20 nodes moved −2 log L by about 3 on a 360-loop simulation), because each instance's loops pin its
  intercept far more tightly than the prior does. O is scaled by its SD inside the fit (b does not change; a and σ
  are reported in O's own units); BFGS from two starts. The standard errors come from a numerical Hessian of the
  log-likelihood at the optimum: a random-effect SD at its lower bound (log SD ≤ −11.5, an SD of zero in practice)
  is held there and left out (``at_boundary``), and one whose log leaves the likelihood flat, so that the Hessian is
  not positive definite, is held at its estimate (``held_flat``). The fit re-evaluates the likelihood at the optimum
  with twice the nodes and reports the change in −2 log L (``quadrature_check``); above ``QC_TOL`` it doubles the
  nodes and refits from that optimum, up to ``NODES_MAX``. The Wald test is on b (``LogLinkFit.wald_b``), for the
  band −0.5 ± 0.15, with the t reference on instances − 1 df (``h1_mixed``; as above).
  - *The residual variance* (open-items item 5, decided 2026-10-15, a change to row 49): one SD in SU,
    Var(O) = φ σ0² / n with each loop's own σ0 (``residual="su"``, the default; ``su``: each row's σ0 / √n). It
    is "about one SU of loop noise" with a single parameter, and follows σ0 from draw to draw. It was chosen on the
    exploratory ``results/loglink-sim/loglink-sim-20261015b``, whose simulated noise is constant in SU, which is
    exactly this model's assumption. Row 49's one σ for every n (``residual="common"``) and one σ per n
    (``residual="per_n"``) stay available for that simulation and for tests; neither is a fallback.
- **The failure rule, one for every mixed model** (the researcher's decision of 2026-10-15 on
  docs/prereg-open-items-2.md item 4, extending open-items item 5's rule for H1 to the LMMs of H2's share, H2's TPE
  contrast, F0 against F1, H3's gate contrasts and H4's cut): a fit that does not converge, whose Hessian is not
  positive definite, or (the log-link model) whose quadrature check stays above ``QC_TOL`` at ``NODES_MAX`` makes the
  claim "not supported (mixed model failed)" (``inference.MixedFailed``; ``LMMFit.failure``, ``LogLinkFit.failure``,
  ``apply_failure_rule``). There is no refit under another specification. The input is checked first and a wrong
  input still raises (ValueError: no rows, more than one setting, two loops in a cell, another n or read K, a design
  not of full rank, a non-finite value, σ0 not > 0), never a fit outcome; an error raised inside the fit itself (a
  numerical error, or scipy's ValueError on a non-finite value) is raised as ``FitError`` and counts as a fit that
  did not converge. In operational terms, for PREREG's text (flagged):
  - **LMM, "converged"**: some optimiser run that reported success reached the chosen optimum's criterion (to 1e-8
    relative; ``lmm``);
  - **LMM, "the Hessian"**: the numerical Hessian (step 1e-4) of the profiled −log (RE)ML likelihood (half the −2 log
    criterion) over the log variance ratios, as H1's below: a log ratio at or below ``LMM_BOUNDARY`` (a variance of zero in practice) is held
    there and left out (``at_boundary``), and while the rest is not positive definite the flattest flat log ratio
    (|curvature| < ``FLAT_CURV``, the smallest |curvature| first) is held at its estimate (``held_flat``); what
    remains, and the fixed effects' information X'V⁻¹X, must be positive definite (``hessian_pd``). A variance with
    clearly negative curvature (a saddle) is never held, so it fails. β's covariance is conditional on the variance
    estimates, as statsmodels' is. **For the researcher (flagged):** no approved text says which parameters "the
    Hessian" covers or that a variance at zero or a flat one is held. Without the holds, a variance estimated at
    zero has a curvature of about zero in its log ratio, so whether such a fit passes would depend on a numerical
    tolerance that no approved text gives; the holds make the outcome definite. Fits with the dataset variance at
    zero occur in the committed H4 simulation replicates (``results/h4-mixed-sim/h4-mixed-sim-20261015/reps.jsonl``,
    field ``delta.sd_dataset``). ``LMM_BOUNDARY``, ``FLAT_CURV`` and the holds are Claude's reading, for the
    researcher to approve by name or decline (then the code needs another stated reading of "positive definite" at a
    variance of zero). Either way the LMMs have a Hessian condition: PREREG section 8's draft wording that "neither
    a Hessian nor a quadrature arises" for them is not this code and is owed a rewrite (the review of 2026-10-16);
  - **log-link, "converged"**: some run (one of the two BFGS starts, or the refit after node doubling) whose largest
    absolute central-difference gradient (step 1e-6) of the −log-likelihood on the scaled data (O over its SD), over
    the free parameters, is below 1e-3 reached the chosen optimum's criterion (to 1e-8 relative), and that run's point
    is reported; BFGS's own success flag is not used;
  - **log-link, "the Hessian"**: b's SE comes from the numerical Hessian with the SDs at their lower bound
    (``at_boundary``) and the flat ones (``held_flat``: |curvature| < ``FLAT_CURV``, the same rule as the LMM's) held
    fixed, so it is conditional on those SDs; no positive definite Hessian for b is a failure (an SD with clearly
    negative curvature is not held, as it once could be by the flattest-first rule; flagged);
  - **log-link, "the quadrature check"**: the change in −2 log L at twice the nodes, after the node doubling up to
    ``NODES_MAX`` (``quadrature_ok`` False: still above ``QC_TOL``) is a failure.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize
from scipy.special import logsumexp

from analysis import inference as inf

STARTS = ((0.5, 0.5), (0.02, 0.02), (5.0, 5.0))  # LMM: starting variance ratios (instance, draw) / residual
LOG_RATIO = (-25.0, 14.0)  # LMM: the log variance ratios searched; the lower bound is a variance of zero
NODES, NODES_MAX = 10, 40  # log-link model: adaptive Gauss-Hermite nodes per dimension (first, at most)
QC_TOL = 0.01  # log-link model: the largest change in −2 log L at twice the nodes before the nodes are doubled
LOG_SD_MIN, LOG_SD_MAX = -12.0, 3.0  # log-link model: bounds on a random intercept's log SD
BOUNDARY = -11.5  # log-link model: a log SD at or below this is an SD of zero (held, left out of the Hessian)
GRAD_TOL = 1e-3  # log-link model: "converged" when the largest |gradient| of the scaled −log L is below this
LMM_BOUNDARY = 2.0 * BOUNDARY  # LMM: a log variance ratio at or below this (an SD ratio below e^-11.5) is held at 0
HESS_STEP = 1e-4  # the numerical Hessians' step (log-link: on θ; LMM: on the log variance ratios)
# a variance parameter is "flat" (held at its estimate when the Hessian is not positive definite) when the curvature of
# −log L (both models on this one scale; the LMM's −2 log REML criterion is halved) in its log is below this in absolute
# value: identified ones measure 0.25 or more on the test data, flat ones (an SD near zero) 1e-6 to 5e-3, and the
# numerical noise about 1e-5; a clearly negative curvature is never held, so it fails the rule
# (docs/prereg-open-items-2.md item 4; the operational reading is flagged for the researcher)
FLAT_CURV = 1e-2
# H4's mixed model (open-items item 6 (c)), decided by the researcher on 2026-10-15 (docs/prereg-open-items-2.md items 1
# and 2): the delta method's per-loop value, a t reference on datasets − 1 df, random dataset and draw-within-dataset
# intercepts. The other options stay for the exploratory simulation (analysis/h4_mixed_sim.py) only
H4_PER_LOOP_OPTIONS, H4_REFERENCE_OPTIONS = ("fixed", "delta"), ("normal", "t")
H4_PER_LOOP = "delta"
H4_REFERENCE = "t"
EXPLORATORY_SPEC = "exploratory: not H4's decided specification (the simulation's options only)"
# H3's best gate on the mixed-model side (open-items item 7, decided 2026-10-15; PREREG sections 3.1 and 8). The gates
# go by the evaluator's result names (gates.scores.gate_names, gates.replay.RESULT_GATE, gates.judge.RESULT_GATE,
# gates.occam.result_gate; a test checks them). H3_REFERENCE is the comparator, effect-size k = 1
# (gates.evaluate.EvalSettings.reference_gate). H3_RANKED: the ten ranked gates in PREREG section 7.2's order (freeze
# list item 5, row 70): effect-size k = 1, split-validation, training CV, fresh-seed replay, Thresholdout, REUSE as
# reuse_sign, Bonferroni as bonferroni_mcnemar, the LLM judge, fresh-agent recovery (Occam B = 0) and Occam B = 32.
# H3_CANDIDATES, per stratum (the evaluator's stratum labels, gates.evaluate), in that order, so best_gate's tie
# rule (the first candidate) is section 7.2's order: at n = 200 the two gates H3 names; in the pooled n >= 2,000
# stratum every ranked gate other than the reference itself (Claude's reading, flagged: compared with itself, k = 1's
# matched FPR difference is 0 identically and its per-loop differences are all 0, so it is no contrast)
H3_REFERENCE = "effect_size_k1"
H3_RANKED = (H3_REFERENCE, "split_validation", "train_cv", inf.REPLAY_GATE, "thresholdout", "reuse_sign",
             "bonferroni_mcnemar", "llm_judge", "fresh_agent_recovery", inf.OCCAM_GATE)
H3_CANDIDATES = {"n=200": ("split_validation", inf.REPLAY_GATE),
                 "n>=2000": tuple(g for g in H3_RANKED if g != H3_REFERENCE)}
# H3's mixed-model side, per stratum: the Bonferroni over the candidates the chosen gate was picked from (the
# researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1): at n = 200 the chosen gate is tested at
# α_j / 2 (p = min(1, 2p); inference.Evidence's multiplicity), the two gates H3 names; in the pooled n >= 2,000
# stratum, 1 (no adjustment): there the claim is "no more than 5 pp", for which the bootstrap's re-selection in every
# replicate is conservative and a claim needs both methods (item 1); the full-sample choice alone is conservative only
# when the candidates' standard errors are similar
H3_MULTIPLICITY = {"n=200": len(H3_CANDIDATES["n=200"]), "n>=2000": 1}
H3_SELECTION = {
    "n=200": ("chosen once on the full sample by best_gate, never re-selected per replicate, and tested at alpha_j / 2 "
              "(p = min(1, 2p)), a Bonferroni over H3's two named gates, so the mixed side holds the level on its own "
              "(the researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1: at a near-tie the "
              "bootstrap's re-selection in every replicate is the more lenient method, so it does not cover the "
              "choice)"),
    "n>=2000": ("chosen once on the full sample by best_gate, never re-selected per replicate, with no adjustment "
                "for the choice: the claim is 'no more than 5 pp', for which the bootstrap's re-selection in every "
                "replicate is conservative, and a claim needs both methods (docs/prereg-open-items-3.md item 1); the "
                "full-sample choice alone is conservative only when the candidates' standard errors are similar"),
}


class FitError(RuntimeError):
    """An error raised inside a mixed-model fit (numerical, or scipy's ValueError on a non-finite value), as opposed to
    a wrong input (ValueError, raised before the fit). Under the failure rule (module docstring) it is a fit that did
    not converge."""


def apply_failure_rule(fit_thunk: Callable[[], object]) -> tuple[object | None, str | None]:
    """The failure rule (module docstring) around one fit: (the fit, None) when it may be used; (the fit or None, why)
    when the claim is "not supported (mixed model failed)". A ``FitError`` is a failure; any other exception (a wrong
    input) propagates. No refit is made."""
    try:
        fit = fit_thunk()
    except FitError as e:
        return None, f"the fit stopped on an error ({e})"
    return fit, fit.failure


def _hold_flat(H: np.ndarray, keep: list[int], holdable: Callable[[int], bool]) -> tuple[list[int], list[int]]:
    """While H over ``keep`` is not positive definite, hold the flattest flat coordinate at its estimate: a
    random-effect SD or variance (``holdable``) whose log leaves the criterion flat, its whole row of H (over the
    coordinates kept) below ``FLAT_CURV`` in absolute value. A coordinate with clearly negative or positive curvature,
    or coupled to another (a saddle along a mixed direction: at a minimum H_jk² ≤ H_jj H_kk), is never held, so a
    saddle is not hidden: the Hessian then stays not positive definite and the failure rule applies. Returns (kept,
    held)."""
    keep, held = list(keep), []
    while keep and not np.all(np.linalg.eigvalsh(H[np.ix_(keep, keep)]) > 0):
        flat = [j for j in keep if holdable(j) and float(np.abs(H[j, keep]).max()) < FLAT_CURV]
        if not flat:
            break
        j = min(flat, key=lambda j: abs(H[j, j]))
        keep.remove(j)
        held.append(j)
    return keep, held


# the linear mixed model -----------------------------------------------------------------------------------------------
@dataclass
class LMMFit:
    names: list[str]
    beta: np.ndarray
    cov: np.ndarray
    sd_instance: float
    sd_draw: float | None
    sd_resid: float
    draw_term: bool
    n_obs: int
    n_instances: int
    n_cells: int
    neg2ll: float
    method: str
    converged: bool
    hessian_pd: bool = True  # the failure rule's Hessian condition (module docstring)
    at_boundary: list[str] = field(default_factory=list)  # log variance ratios held at a variance of zero
    held_flat: list[str] = field(default_factory=list)  # log variance ratios held at their estimate (flat)

    @property
    def failure(self) -> str | None:
        """Why the failure rule (module docstring) makes the claim "not supported (mixed model failed)", or None."""
        if not self.converged:
            return "the fit did not converge (no successful optimiser run reached the optimum)"
        if not self.hessian_pd:
            return "the Hessian is not positive definite"
        return None

    def wald(self, c: Sequence[float] | dict[str, float], df: float | None = None) -> inf.Wald:
        """The Wald estimate of c'β (a vector, or {name: coefficient}), with a t reference on ``df`` degrees of
        freedom, or the normal reference when ``df`` is None (the exploratory simulations'; the decision rule's callers
        pass instances − 1, ``instance_df``, or H4's datasets − 1)."""
        if isinstance(c, dict):
            unknown = set(c) - set(self.names)
            if unknown:
                raise ValueError(f"no fixed effect {sorted(unknown)} in {self.names}")
            c = [c.get(n, 0.0) for n in self.names]
        c = np.asarray(c, np.float64)
        return inf.Wald(float(c @ self.beta), float(math.sqrt(max(0.0, c @ self.cov @ c))), df)

    def evidence(self, c: Sequence[float] | dict[str, float], df: float | None = None) -> inf.Evidence:
        """``wald``'s estimate under the failure rule: ``inference.MixedFailed`` when the fit failed."""
        return inf.MixedFailed(self.failure) if self.failure is not None else self.wald(c, df)

    def summary(self) -> dict:
        return {"names": self.names, "beta": self.beta.tolist(), "se": np.sqrt(np.diag(self.cov)).tolist(),
                "sd_instance": self.sd_instance, "sd_draw": self.sd_draw, "sd_resid": self.sd_resid,
                "draw_term": self.draw_term, "n_obs": self.n_obs, "n_instances": self.n_instances,
                "n_cells": self.n_cells, "neg2ll": self.neg2ll, "method": self.method, "converged": self.converged,
                "hessian_pd": self.hessian_pd, "at_boundary": self.at_boundary, "held_flat": self.held_flat,
                "failure": self.failure}


def _groups(instance: Sequence, draw: Sequence) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Row indices per instance (first-seen order), each instance's draw codes, and the number of cells."""
    by: dict = {}
    for i, k in enumerate(instance):
        by.setdefault(k, []).append(i)
    rows, codes, cells = [], [], 0
    for ix in by.values():
        keys: dict = {}
        cs = [keys.setdefault(draw[i], len(keys)) for i in ix]
        rows.append(np.asarray(ix))
        codes.append(np.asarray(cs))
        cells += len(keys)
    return rows, codes, cells


class _LMM:
    """The instances' blocks, stacked by block size so that each size is one batched factorisation."""

    def __init__(self, y: np.ndarray, X: np.ndarray, instance: Sequence, draw: Sequence, draw_term: bool):
        rows, codes, self.cells = _groups(instance, draw)
        self.N, self.p = X.shape
        self.draw_term = draw_term
        by: dict[int, list] = {}
        for ix, cs in zip(rows, codes):
            Z = np.eye(int(cs.max()) + 1)[cs]
            by.setdefault(ix.size, []).append((np.column_stack([X[ix], y[ix]]), Z @ Z.T))
        self.stacks = [(np.stack([r for r, _ in v]), np.stack([d for _, d in v])) for v in by.values()]

    def profile(self, g: tuple[float, float], reml: bool) -> tuple[float, np.ndarray, float, np.ndarray]:
        """(−2 log-likelihood with σ² profiled out, GLS β, σ², X'H⁻¹X) at variance ratios g = (σ_u², σ_v²) / σ²."""
        p = self.p
        M, logdet = np.zeros((p + 1, p + 1)), 0.0
        for R, D in self.stacks:  # R: (blocks, size, p + 1) = [X y]; D: the blocks' draw indicator products
            s = R.shape[1]
            H = np.broadcast_to(np.eye(s)[None] + g[0] * np.ones((s, s))[None] + (g[1] * D if self.draw_term else 0.0),
                                D.shape)
            logdet += 2.0 * float(np.log(np.diagonal(np.linalg.cholesky(H), axis1=1, axis2=2)).sum())
            M += np.einsum("gsi,gsj->ij", R, np.linalg.solve(H, R))
        A, bv, yy = M[:p, :p], M[:p, p], float(M[p, p])
        beta = np.linalg.solve(A, bv)
        rss = max(yy - float(bv @ beta), 1e-300)
        dof = self.N - self.p if reml else self.N
        s2 = rss / dof
        m2 = dof * math.log(2 * math.pi * s2) + logdet + dof + (float(np.linalg.slogdet(A)[1]) if reml else 0.0)
        return m2, beta, s2, A


def lmm(y: Sequence[float], X: np.ndarray, instance: Sequence, draw: Sequence, *, names: Sequence[str] | None = None,
        reml: bool = True) -> LMMFit:
    """The linear mixed model of the module docstring, fitted to y with fixed-effect design X (rows aligned with y,
    ``instance`` and ``draw``; a draw label need only be unique within its instance)."""
    y = np.asarray(y, np.float64)
    X = np.asarray(X, np.float64).reshape(y.size, -1)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(X))):
        raise ValueError("y and X must be finite")
    if len(instance) != y.size or len(draw) != y.size:
        raise ValueError("instance and draw must be aligned with y")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("the fixed-effect design is not of full column rank")
    if y.size <= X.shape[1]:
        raise ValueError("need more rows than fixed effects")
    if len(set(instance)) < 2:  # an instance variance from one instance is not identified (the review of 2026-10-16)
        raise ValueError("a random instance intercept needs at least 2 instances")
    _, _, cells = _groups(instance, draw)
    draw_term = cells < y.size
    try:
        return _lmm_fit(y, X, instance, draw, draw_term, cells, names, reml)
    except (np.linalg.LinAlgError, ArithmeticError, ValueError) as e:  # inside the fit: the failure rule's
        raise FitError(f"{type(e).__name__}: {e}") from e


def _lmm_fit(y: np.ndarray, X: np.ndarray, instance: Sequence, draw: Sequence, draw_term: bool, cells: int,
             names: Sequence[str] | None, reml: bool) -> LMMFit:
    m = _LMM(y, X, instance, draw, draw_term)
    nfree = 2 if draw_term else 1

    def ratios(lg):
        g = np.where(lg <= LOG_RATIO[0] + 1e-9, 0.0, np.exp(lg))  # the lower bound is a variance of zero
        return float(g[0]), float(g[1]) if draw_term else 0.0

    def f(lg):
        return m.profile(ratios(lg), reml)[0]

    best, runs = None, []
    for s in STARTS:
        r = optimize.minimize(f, np.log(np.asarray(s[:nfree])), method="L-BFGS-B", bounds=[LOG_RATIO] * nfree,
                              options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 1000})
        runs.append(r)
        if best is None or r.fun < best.fun:
            best = r
    # a derivative-free polish: the criterion is flat in a small variance's log, where finite-difference gradients stop
    # short of the optimum
    pol = optimize.minimize(f, best.x, method="Nelder-Mead", bounds=[LOG_RATIO] * nfree,
                            options={"xatol": 1e-8, "fatol": 1e-12, "maxiter": 2000})
    runs.append(pol)
    if pol.fun <= best.fun:
        best = pol
    # converged: some run that reported success reached the chosen optimum's criterion (to 1e-8 relative). The chosen
    # run's own flag is not enough: L-BFGS-B at ftol 1e-14 can end "ABNORMAL" in its line search at the optimum, a
    # hair below the successful runs (review of 2026-10-15, h4-mixed-sim)
    done = [r.fun for r in runs if r.success]
    converged = bool(done) and bool(min(done) - best.fun <= 1e-8 * max(1.0, abs(float(best.fun))))
    g = ratios(best.x)
    m2, beta, s2, A = m.profile(g, reml)
    # the failure rule's Hessian (module docstring): over the log ratios not at a variance of zero, the flat ones held
    vnames = ["log_ratio_instance", "log_ratio_draw"][:nfree]
    x = np.asarray(best.x, np.float64)
    free = [i for i in range(nfree) if x[i] > LMM_BOUNDARY]

    def fx(xf):
        t = x.copy()
        t[free] = xf
        return f(t)

    H = 0.5 * _hessian(fx, x[free], HESS_STEP) if free else np.zeros((0, 0))  # on −log L, as the log-link's
    keep, held = _hold_flat(H, list(range(len(free))), lambda j: True)
    var_pd = not keep or bool(np.all(np.isfinite(H)) and np.all(np.linalg.eigvalsh(H[np.ix_(keep, keep)]) > 0))
    cov = s2 * np.linalg.inv(A)
    info_pd = bool(np.all(np.isfinite(A)) and np.all(np.linalg.eigvalsh(A) > 0) and np.all(np.isfinite(cov)))
    return LMMFit(names=list(names) if names is not None else [f"b{i}" for i in range(X.shape[1])], beta=beta,
                  cov=cov, sd_instance=math.sqrt(g[0] * s2),
                  sd_draw=math.sqrt(g[1] * s2) if draw_term else None, sd_resid=math.sqrt(s2), draw_term=draw_term,
                  n_obs=int(y.size), n_instances=len(set(instance)), n_cells=cells, neg2ll=m2,
                  method="REML" if reml else "ML", converged=converged, hessian_pd=var_pd and info_pd,
                  at_boundary=[vnames[i] for i in range(nfree) if i not in free],
                  held_flat=[vnames[free[j]] for j in held])


def fit_rows(rs: Sequence[dict], value: str | Callable[[dict], float], *, by_arm: bool = False,
             reml: bool = True) -> LMMFit:
    """``lmm`` on per-loop rows (``inference.reads``, or ``inference.paired``'s pairs): the instance and the
    (namespace, instance, draw) cell as random intercepts; an intercept only (the rows of one setting,
    ``inference.one_arm``), or with ``by_arm`` one mean per arm (``inference.arm_of``), named by arm. A setting has at
    most one loop per cell and n. For a paired contrast of two arms use ``paired_fit``, which keeps the shared cells
    only."""
    if not by_arm:
        inf.one_arm(rs, "fit_rows")
    inf.one_loop_per_cell(rs, "fit_rows")
    f = value if callable(value) else (lambda r: r[value])
    y = [float(f(r)) for r in rs]
    inst = [r["instance_id"] for r in rs]
    cell = [inf.cell_of(r) for r in rs]
    if not by_arm:
        return lmm(y, np.ones((len(rs), 1)), inst, cell, names=["mean"], reml=reml)
    arms = sorted({inf.arm_of(r) for r in rs})
    X = np.array([[float(inf.arm_of(r) == a) for a in arms] for r in rs])
    return lmm(y, X, inst, cell, names=arms, reml=reml)


def arm_contrast(fit: LMMFit, a: str, b: str, coef_b: float = 1.0) -> inf.Wald:
    """β_a − coef_b β_b (H2's LLM − TPE at 1; H3's F0 − 0.7 F1): the stacked fit's contrast with the normal reference
    (df None), for tests and comparison only; the decision rule's H2 TPE and F0/F1 contrasts are ``paired_fit``'s, with
    a t reference on instances − 1 df (docs/prereg-open-items-3.md item 3)."""
    return fit.wald({a: 1.0, b: -coef_b})


def instance_df(instances: Sequence, what: str) -> float:
    """The degrees of freedom of a mixed model's t reference (module docstring; the researcher's decision of 2026-10-17
    on docs/prereg-open-items-3.md item 3): the number of distinct instances (clusters) in the fit, less 1, from the
    fit's instance labels (one per row). Fewer than 2 instances is refused (ValueError, an input error, before any
    fit): a t reference on 0 df has no value."""
    k = len(set(instances))
    if k < 2:
        raise ValueError(f"{what}: a t reference on instances − 1 df needs at least 2 instances, not {k}")
    return float(k - 1)


def _ruled(fit_thunk: Callable[[], LMMFit], c: Sequence[float], df: float | None = None) -> dict:
    """An LMM under the failure rule (module docstring): its fit (None if it stopped on an error), whether it failed
    and why, and the evidence for c'β (``inference.MixedFailed`` when it failed)."""
    fit, why = apply_failure_rule(fit_thunk)
    return {"fit": fit, "failed": why is not None, "why": why,
            "contrast": inf.MixedFailed(why) if why is not None else fit.wald(c, df)}


def paired_fit(rs_a: Sequence[dict], rs_b: Sequence[dict], value: str, *, coef_b: float = 1.0,
               reml: bool = True) -> dict:
    """The mixed-model side of ``inference.paired`` (open-items item 6): per shared (namespace, instance, draw, n)
    cell (``inference.shared_cells``), the contrast d = value(a) − coef_b × value(b), fitted intercept-only with
    random instance intercepts (each cell is its own unit, so no draw term: ``lmm``'s ``draw_term`` is False); the
    Wald estimate of the intercept is the contrast's, with a t reference on instances − 1 df, the instances of the
    shared cells (``instance_df``; docs/prereg-open-items-3.md item 3, module docstring), under the failure rule
    (``contrast`` is ``inference.MixedFailed`` when the fit failed). The input is checked first: no shared cell, or
    fewer than 2 instances among them, is refused (ValueError)."""
    sa, sb, only_a, only_b = inf.shared_cells(rs_a, rs_b)
    if not sa:
        raise ValueError("paired_fit: no shared cell")
    inst = [r["instance_id"] for r in sa]
    df = instance_df(inst, "paired_fit")
    d = [float(ra[value]) - coef_b * float(rb[value]) for ra, rb in zip(sa, sb)]
    out = _ruled(lambda: lmm(d, np.ones((len(d), 1)), inst, [(*inf.cell_of(r), r["n_val"]) for r in sa],
                             names=["contrast"], reml=reml), [1.0], df)
    return {"value": value, "coef_b": coef_b, "n_pairs": len(sa), "only_a": only_a, "only_b": only_b,
            "instances": len(set(inst)), "df": df, **out}


def tpe_contrast(rs_llm: Sequence[dict], rs_tpe: Sequence[dict], *, reml: bool = True) -> dict:
    """Open-items item 6 (a) for H2's TPE comparison (``inference.tpe_contrast``): per (instance, draw) cell at
    n = 200, K = 100 (both sides' rows are checked, ``inference.require_setting``), d = E1_LLM − E1_TPE in SU,
    intercept-only with random instance intercepts; its Wald (1 − 2α_i) interval is judged against the ±0.5 SU
    band. A t reference on instances − 1 df (docs/prereg-open-items-3.md item 3; ``paired_fit``). Under the failure
    rule (``paired_fit``)."""
    inf.require_setting(rs_llm, "tpe_contrast (LLM side)", n=inf.CONTRAST_N, K=inf.CONTRAST_K)
    inf.require_setting(rs_tpe, "tpe_contrast (TPE side)", n=inf.CONTRAST_N, K=inf.CONTRAST_K)
    return {**paired_fit(rs_llm, rs_tpe, "O_SU", reml=reml), "role": inf.PRIMARY, "claim": inf.band(*inf.TPE_BAND)}


def f0_f1(rs_f0: Sequence[dict], rs_f1: Sequence[dict], *, factor: float = inf.F0_FACTOR, reml: bool = True) -> dict:
    """Open-items item 6 (b) for H3's F0 statement (``inference.f0_f1``): per shared cell, the linear contrast
    (T_0 − T_K)_F0 − 0.7 (T_0 − T_K)_F1 in nats (row 84), on the F1 draws that F0 also has, intercept-only with
    random instance intercepts; the claim is ``at_least(0)``. Both sides' rows must be reads at n = 200, K = 100.
    A t reference on instances − 1 df (docs/prereg-open-items-3.md item 3; ``paired_fit``). Under the failure rule
    (``paired_fit``)."""
    inf.require_setting(rs_f0, "f0_f1 (F0 side)", n=inf.CONTRAST_N, K=inf.CONTRAST_K)
    inf.require_setting(rs_f1, "f0_f1 (F1 side)", n=inf.CONTRAST_N, K=inf.CONTRAST_K)
    return {**paired_fit(rs_f0, rs_f1, "tgain", coef_b=factor, reml=reml), "role": inf.PRIMARY,
            "claim": inf.at_least(0.0), "factor": factor}


def h2_share(rs: Sequence[dict], *, share: float = inf.SHARE, reml: bool = True) -> dict:
    """Row 49 for H2's optimism share (``inference.h2_share``): the per-loop contrast (1 − share) (V_0 − V_K) −
    (T_0 − T_K) in SU, intercept only, over the loops of one arm at n = 200, read at K = 100, with random instance
    intercepts (one loop per cell at one n, so no draw term). A t reference on instances − 1 df (``instance_df``;
    docs/prereg-open-items-3.md item 3, module docstring). Under the failure rule (module docstring): ``contrast`` is
    ``inference.MixedFailed`` when the fit failed; the input is checked first (no loops, another n or K, two
    settings, two loops in a cell, fewer than 2 instances: ValueError)."""
    if not rs:
        raise ValueError("h2_share: no loops")
    if len({r["n_val"] for r in rs}) > 1:
        raise ValueError("h2_share takes the loops of one arm at one n")
    inf.require_setting(rs, "h2_share", n=inf.CONTRAST_N, K=inf.CONTRAST_K)
    inf.one_arm(rs, "h2_share")
    inf.one_loop_per_cell(rs, "h2_share")
    df = instance_df([r["instance_id"] for r in rs], "h2_share")
    out = _ruled(lambda: fit_rows(rs, lambda r: (1.0 - share) * r["vgain_SU"] - r["tgain_SU"], reml=reml), [1.0],
                 df)
    return {"role": inf.PRIMARY, "n_loops": len(rs), "share": share, "claim": inf.at_least(0.0),
            "instances": int(df) + 1, "df": df, **out}


def gate_loop_differences(loop: Sequence, label: Sequence[bool], w_gate: Sequence[float],
                          w_ref: Sequence[float]) -> tuple[list, np.ndarray]:
    """Row 49 (2) for H3's gate contrasts (primary contrast 3): per loop of one stratum, the false promotions
    (accepted weight on edits with label 0, i.e. dT ≤ δ) under the gate minus those under effect-size k = 1, from
    per-edit acceptance weights at the stratum's matched threshold fixed from the full sample
    (``gates.evaluate.matched_weights``'s point weights; both sum to the same m). Scaled by L / m (L loops), so that
    their mean is the stratum's matched FPR difference (gate − k = 1) and an intercept-only ``lmm`` on them estimates
    it. Returns (loops in first-seen order, differences). It refuses unequal acceptance; H4's comparator (the gate at
    its own rule against greedy) is ``gate_greedy_loop_differences``."""
    label = np.asarray(label, bool)
    wg, wr = np.asarray(w_gate, np.float64), np.asarray(w_ref, np.float64)
    m = float(wr.sum())
    if m <= 0 or not math.isclose(float(wg.sum()), m, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("the gate's and the reference's weights must sum to the same matched acceptance m > 0")
    order = list(dict.fromkeys(loop))
    pos = {k: i for i, k in enumerate(order)}
    d = np.zeros(len(order))
    np.add.at(d, [pos[k] for k in loop], (wg - wr) * (~label))
    return order, d * len(order) / m


def gate_contrast(loop: Sequence, instance: Sequence, draw: Sequence, label: Sequence[bool], w_gate: Sequence[float],
                  w_ref: Sequence[float], *, reml: bool = True) -> dict:
    """Row 49 (2), H3's gate contrast in one stratum (primary contrast 3), as a fit under the failure rule: per loop
    the scaled difference in false promotions of ``gate_loop_differences`` (from the per-edit arrays of
    ``gates.evaluate.matched_points``: each edit's loop, instance, draw, label and the two matched weights), fitted
    intercept-only with random instance intercepts and random (instance, draw) intercepts (a pooled stratum holds a
    draw's loops at two n; at one n each cell holds one loop and the draw term drops out, ``lmm``; Claude's reading of
    row 49's draw-within-instance term with item 1's joint unit, which names it for H4 only: flagged for PREREG). The
    intercept's Wald estimate, with a t reference on instances − 1 df, the instances of the stratum's loops
    (``instance_df``; docs/prereg-open-items-3.md item 3, module docstring), is the stratum's matched FPR difference,
    gate − k = 1 (``contrast``; ``inference.MixedFailed`` when the fit failed); the claim's orientation is the
    caller's. A loop listed under two instances or two draws, or fewer than 2 instances, is refused (ValueError)."""
    if not (len(loop) == len(instance) == len(draw) == len(label)):
        raise ValueError("loop, instance, draw and label must be aligned per edit")
    cell: dict = {}
    for k, i, d in zip(loop, instance, draw):
        d = ("loop", str(k)) if d is None else d  # no draw index: a cell of its own, as in the evaluator
        if cell.setdefault(k, (i, d)) != (i, d):
            raise ValueError(f"loop {k!r} is listed under two (instance, draw) cells")
    order, d = gate_loop_differences(loop, label, w_gate, w_ref)
    inst = [cell[k][0] for k in order]
    df = instance_df(inst, "gate_contrast")
    out = _ruled(lambda: lmm(d, np.ones((d.size, 1)), inst, [cell[k][1] for k in order],
                             names=["fpr_gate_minus_ref"], reml=reml), [1.0], df)
    return {"role": inf.PRIMARY, "loops": order, "d": d, "mean_d": float(d.mean()), "instances": len(set(inst)),
            "df": df, **out}


def gate_greedy_loop_differences(counts: dict, per_loop: str) -> np.ndarray:
    """Open-items item 6 (c), H4's comparator: per real-data loop of ``inference.h4_loop_counts`` (the edits of the
    real-data F1 greedy loops pooled over n; greedy accepts every one, the gate accepts A of the N at its own rule),
    with FPR_gate = Σ FP_gate,l / A and FPR_greedy = Σ FP_greedy,l / N:
    - ``per_loop="fixed"``: d_l = (FP_gate,l × N / A − FP_greedy,l) × L / N, with N / A fixed from the full pooled
      sample;
    - ``per_loop="delta"``: d_l = FPR_gate − FPR_greedy + L [(FP_gate,l − FPR_gate A_l) / A −
      (FP_greedy,l − FPR_greedy N_l) / N], the linearisation (delta method) of the two ratio estimators.
    Either way their mean over the L loops is FPR_gate − FPR_greedy exactly, so an intercept-only ``lmm`` on them
    estimates the pooled FPR difference (exactly so on balanced datasets and cells; otherwise its GLS estimate is a
    weighted mean of them, ``h4_fpr_cut``); they differ in their spread, so in the
    Wald SE (module docstring). H4 uses "delta" (``H4_PER_LOOP``; the researcher's decision of 2026-10-15 on
    docs/prereg-open-items-2.md item 2). Refuses a gate that accepts nothing."""
    if per_loop not in H4_PER_LOOP_OPTIONS:
        raise ValueError(f"per_loop must be one of {H4_PER_LOOP_OPTIONS}, not {per_loop!r}")
    N, A, L = counts["N"], counts["A"], counts["L"]
    if not A > 0 or not N > 0:
        raise ValueError("the gate accepts no edit (or there are none): FPR_gate is undefined")
    FPg, FPgr = np.asarray(counts["FPg_l"], np.float64), np.asarray(counts["FPgr_l"], np.float64)
    if per_loop == "fixed":
        return (FPg * (N / A) - FPgr) * (L / N)
    fg, fr = float(FPg.sum()) / A, float(FPgr.sum()) / N
    A_l, N_l = np.asarray(counts["A_l"], np.float64), np.asarray(counts["N_l"], np.float64)
    return (fg - fr) + L * ((FPg - fg * A_l) / A - (FPgr - fr * N_l) / N)


def h4_fpr_cut(counts: dict, *, per_loop: str = H4_PER_LOOP, reference: str = H4_REFERENCE,
               reml: bool = True) -> dict:
    """Open-items item 6 (c), with docs/prereg-open-items-2.md items 1, 2 and 4 (decided 2026-10-15): H4's
    mixed-model evidence. The delta method's per-loop values (``gate_greedy_loop_differences``, ``H4_PER_LOOP``)
    fitted intercept-only with random dataset intercepts and random draw-within-dataset intercepts (``counts["draw"]``:
    each loop's draw index, so a draw's loops at n = 200 and 2,000 share an intercept, as they share a unit in the
    joint bootstrap; with one loop per (dataset, draw) cell the draw term drops out, ``lmm``), the intercept β
    estimating FPR_gate − FPR_greedy, with a t reference on datasets − 1 degrees of freedom (``H4_REFERENCE``; 5 df
    with 6 datasets). The evidence handed to ``inference.decide`` is oriented as the bootstrap's cut, a positive value
    meaning the gate is better: the Wald estimate of −β (FPR_greedy − FPR_gate, the same SE and df), judged with
    ``inference.H4_CUT`` (the two-sided (1 − α_i) interval excludes 0 on the positive side, i.e. β's interval lies
    below 0), with the 30% point read on row 86's ratio (``condition_point`` = ``counts["cut"]``). ``beta``: the Wald
    estimate of β itself, on the stated scale, for the report. **The failure rule** (module docstring): when the fit
    does not converge or its Hessian is not positive definite, or it stops on an error of its own, ``evidence`` is
    ``inference.MixedFailed`` and H4 is "not supported (mixed model failed)", with no refit. The input is checked
    first (ValueError): the draw indices, at least 2 datasets. When row 86's cut is undefined on the full sample (the
    gate accepts no real edit, so FPR_gate is undefined, or greedy promotes no false edit, so FPR_greedy is 0), a data
    outcome, no model is fitted: the evidence is ``inference.NotTestable`` (p = 1, never passes; ``decide`` reports
    "not supported (not testable)", PREREG section 3.1) and ``undefined`` says why, as the bootstrap's cut has no
    point either. **β is the GLS-weighted mean of the per-loop values**, which is exactly FPR_gate − FPR_greedy (their
    plain mean) only when the datasets and the (dataset, draw) cells are balanced; with unbalanced ones (a real loop
    with no accepted edit drops out of the counts, a draw with one loop, datasets with different numbers of loops) the
    interval's centre can differ from the ratio difference, while the 30% point is still read on row 86's ratio. A
    limit for PREREG's text beside "balanced datasets" (flagged: the draft does not state it yet; the review of
    2026-10-16).

    ``per_loop`` and ``reference`` are the decided ones by default; the other options ("fixed"; "normal") are only
    for the exploratory simulation (``analysis/h4_mixed_sim.py``), and the result says whether the decided
    specification was used (``decided``)."""
    if per_loop not in H4_PER_LOOP_OPTIONS:
        raise ValueError(f"per_loop must be one of {H4_PER_LOOP_OPTIONS}, not {per_loop!r}")
    if reference not in H4_REFERENCE_OPTIONS:
        raise ValueError(f"reference must be one of {H4_REFERENCE_OPTIONS}, not {reference!r}")
    draws = counts.get("draw")
    if draws is None or len(draws) != len(counts["loops"]):
        raise ValueError("H4's mixed model needs each loop's draw index (counts['draw'], from h4_loop_counts' draw=): "
                         "its draw-within-dataset intercept (docs/prereg-open-items-2.md item 1)")
    df = None if reference == "normal" else float(counts["datasets"] - 1)
    if df is not None and not df >= 1:
        raise ValueError("a t reference on datasets − 1 df needs at least 2 datasets")
    decided = per_loop == H4_PER_LOOP and reference == H4_REFERENCE
    if counts["cut"] is None or not counts["A"] > 0:  # a data outcome, not an input error: not testable, no fit
        why = ("the gate accepts no real edit: FPR_gate and the cut are undefined" if not counts["A"] > 0 else
               "greedy promotes no false edit (FPR_greedy is 0): the cut is undefined" if not counts["fpr_greedy"]
               else "the cut is undefined")
        return {"role": inf.PRIMARY if decided else EXPLORATORY_SPEC, "claim": inf.H4_CUT,
                "evidence": inf.NotTestable(why), "beta": None, "fit": None, "d": None, "failed": False,
                "undefined": why, "why": None, "per_loop": per_loop, "reference": reference, "df": df,
                "decided": decided, "mean_d": None, "fpr_gate": counts["fpr_gate"],
                "fpr_greedy": counts["fpr_greedy"], "cut": None, "acceptance_share": counts["acceptance_share"],
                "n_loops": counts["L"], "datasets": counts["datasets"]}
    d = gate_greedy_loop_differences(counts, per_loop)
    fit, why = apply_failure_rule(lambda: lmm(d, np.ones((d.size, 1)), counts["dataset"], list(draws),
                                              names=["fpr_gate_minus_greedy"], reml=reml))
    if why is None:
        beta = fit.wald([1.0], df=df)
        ev: inf.Evidence = inf.Wald(-beta.point, beta.se, df=df, condition_point=counts["cut"])
    else:
        beta, ev = None, inf.MixedFailed(why)
    return {"role": inf.PRIMARY if decided else EXPLORATORY_SPEC, "claim": inf.H4_CUT, "evidence": ev, "beta": beta,
            "fit": fit, "d": d, "failed": why is not None, "undefined": None, "why": why, "per_loop": per_loop,
            "reference": reference, "df": df, "decided": decided,
            "mean_d": float(d.mean()), "fpr_gate": counts["fpr_gate"], "fpr_greedy": counts["fpr_greedy"],
            "cut": counts["cut"], "acceptance_share": counts["acceptance_share"], "n_loops": counts["L"],
            "datasets": counts["datasets"]}


def best_gate(matched_dfpr: dict[str, float | None], candidates: Sequence[str]) -> str | None:
    """H3's best gate on the mixed-model side (item 6, row 5): among ``candidates`` (H3's: ``H3_CANDIDATES``; at
    n = 200 the two gates it names, in the pooled n >= 2,000 stratum every ranked gate but the reference, Claude's
    reading), the one whose full-sample matched FPR difference against effect-size
    k = 1 (gate − k = 1, ``gates.evaluate``'s matched_dfpr point) is lowest, i.e. the largest reduction; a tie goes to
    the first in ``candidates``. The mixed model's Wald test then uses that gate's ``gate_loop_differences``, at
    n = 200 at α_j / 2 for the choice between H3's two named gates, and with no adjustment in the pooled n ≥ 2,000
    stratum (``H3_MULTIPLICITY``, applied by ``h3_best_gate_contrast``; docs/prereg-open-items-3.md item 1). A
    candidate whose value is undefined (None or not finite) is skipped (docs/prereg-open-items-2.md item 5, as the
    bootstrap's selection skips it in a replicate). When every candidate is undefined the result is None, a data
    outcome: the mixed-model side of that test cannot be computed, and its evidence is ``inference.NotTestable``
    (p = 1; "not supported (not testable)", PREREG sections 3.1 and 8). A candidate not computed at all (missing from
    ``matched_dfpr``), or no candidate, is the caller's error and is refused (ValueError)."""
    if not candidates or any(g not in matched_dfpr for g in candidates):
        raise ValueError(f"best_gate: candidates {list(candidates)} are not all computed")
    ok = [g for g in candidates if matched_dfpr[g] is not None and math.isfinite(matched_dfpr[g])]
    return min(ok, key=lambda g: matched_dfpr[g]) if ok else None


def h3_best_gate_contrast(stratum: str, matched_dfpr: Mapping[str, float | None],
                          points: Mapping[str, dict] | Callable[[str], dict], *, reml: bool = True) -> dict:
    """H3's mixed-model evidence in one stratum (primary contrast 3; PREREG section 8, Claude's choices there): the
    best gate chosen once on the full sample, then its contrast against effect-size k = 1.

    1. The candidates are the stratum's ``H3_CANDIDATES`` (open-items item 7): at ``"n=200"`` split-validation and
       fresh-seed replay only; at ``"n>=2000"`` (the pooled stratum) every ranked gate other than the reference. Any
       other stratum is refused (ValueError).
    2. ``best_gate`` picks the one with the lowest full-sample ``matched_dfpr`` (the evaluator's point, gate − k = 1
       on the gate's own edits; rows 5, 43), a tie going to the earlier gate in section 7.2's order, and an undefined
       candidate (None or not finite) skipped. A candidate missing from ``matched_dfpr`` is the caller's error
       (ValueError, from ``best_gate``).
    3. Its evidence is ``gate_contrast`` on that gate's per-edit points (``points[gate]``, or ``points(gate)``: the
       dict of ``gates.evaluate.matched_points`` for the stratum, keys ``gate``, ``reference_gate``, ``loop``,
       ``instance``, ``draw``, ``label``, ``w_gate``, ``w_ref``), the intercept's Wald estimate of gate − k = 1
       (``inference.Wald``, with ``gate_contrast``'s t reference on instances − 1 df; ``inference.MixedFailed`` under
       the failure rule), as ``gate_contrast`` gives it; the claim's orientation is the caller's, and a caller that
       re-orients the evidence keeps its multiplicity (``dataclasses.replace(ev, point=-ev.point)``), never a new
       ``inf.Wald``. Only the chosen
       gate's points are read. They are checked first (ValueError): they must name the chosen gate and effect-size
       k = 1, hold one data namespace (when they say), and reproduce its ``matched_dfpr`` (the per-loop differences'
       mean, to 1e-9), so they are the same evaluation and stratum.
    4. **The choice's multiplicity** (``H3_MULTIPLICITY``; the researcher's decision of 2026-10-17 on
       docs/prereg-open-items-3.md item 1): at ``"n=200"`` that Wald estimate is tested at α_j / 2, a Bonferroni over
       H3's two named gates (``inference.Evidence``'s ``multiplicity`` 2: p = min(1, 2p), and the interval check of
       its "at least 5 pp" claim on the equal-tailed (1 − α_j) interval instead of the (1 − 2α_j) one, on the end the
       claim reads: the upper end of gate − k = 1's interval for at_most(−0.05), the lower end in PREREG's reduction
       orientation), so the mixed side holds the level on its own; at ``"n>=2000"`` it is not adjusted (multiplicity
       1), since there the claim is "no more than 5 pp", for which the bootstrap's re-selection in every replicate is
       conservative and a claim needs both methods; the full-sample choice alone is conservative only when the
       candidates' standard errors are similar. The reason
       (``H3_SELECTION``): when the two n = 200 gates are close, the full-sample choice tests whichever looks better
       by chance, and the bootstrap's re-selection in every replicate does not cover it, being the more lenient of the
       two methods at a tie. Only ``evidence`` carries the multiplicity; ``contrast`` is ``gate_contrast``'s own
       result, unadjusted. A failed fit's evidence (``inference.MixedFailed``) has p = 1 either way.
    When every candidate is undefined (``best_gate`` returns None), a data outcome: nothing is fitted and the evidence
    is ``inference.NotTestable`` (p = 1; ``inference.decide`` reports "not supported (not testable)", PREREG section
    3.1). The selection uses no replicate: the bootstrap side re-selects in every replicate (open-items item 6), which
    is its own code and may follow the freeze (item 12).

    Returns ``evidence``, ``chosen`` (None when not testable), ``ties`` (the candidates sharing the lowest value, in
    section 7.2's order; more than one when the order decided), the candidates and their ``matched_dfpr``,
    ``multiplicity`` (the stratum's ``H3_MULTIPLICITY``), ``selection`` (the stratum's ``H3_SELECTION``), ``df`` (the
    t reference's, None when not testable), ``contrast`` (``gate_contrast``'s whole result, None when not testable),
    ``fit``, ``failed``, ``why`` and ``undefined`` (why it is not testable)."""
    if stratum not in H3_CANDIDATES:
        raise ValueError(f"H3's strata are {tuple(H3_CANDIDATES)}, not {stratum!r}")
    cands = H3_CANDIDATES[stratum]
    chosen = best_gate(matched_dfpr, cands)
    values = {g: matched_dfpr[g] for g in cands}
    mult = H3_MULTIPLICITY[stratum]
    out = {"role": inf.PRIMARY, "stratum": stratum, "reference_gate": H3_REFERENCE, "candidates": list(cands),
           "matched_dfpr": values, "multiplicity": mult, "selection": H3_SELECTION[stratum]}
    if chosen is None:
        why = f"{stratum}: every H3 best-gate candidate's full-sample matched_dfpr is undefined ({', '.join(cands)})"
        return {**out, "chosen": None, "ties": [], "evidence": inf.NotTestable(why), "df": None, "contrast": None,
                "fit": None, "failed": False, "why": None, "undefined": why}
    ties = [g for g in cands if values[g] == values[chosen]]
    p = points(chosen) if callable(points) else points.get(chosen)
    if p is None:
        raise ValueError(f"{stratum}: no per-edit points for the chosen gate {chosen!r}")
    if p.get("gate") != chosen or p.get("reference_gate") != H3_REFERENCE:
        raise ValueError(f"{stratum}: the points are of {p.get('gate')!r} against {p.get('reference_gate')!r}, not "
                         f"{chosen!r} against {H3_REFERENCE!r}")
    if p.get("namespace") is not None and len({str(x) for x in p["namespace"]}) > 1:
        raise ValueError(f"{stratum}: the points pool data namespaces")
    _, d = gate_loop_differences(p["loop"], p["label"], p["w_gate"], p["w_ref"])
    if not math.isclose(float(d.mean()), float(values[chosen]), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"{stratum}: {chosen}'s points give a matched FPR difference of {float(d.mean())!r}, not its "
                         f"matched_dfpr {values[chosen]!r}: not the same evaluation and stratum")
    gc = gate_contrast(p["loop"], p["instance"], p["draw"], p["label"], p["w_gate"], p["w_ref"], reml=reml)
    ev = gc["contrast"]
    if mult != 1 and isinstance(ev, inf.Wald):  # a failed fit (MixedFailed) has p = 1 either way
        ev = dataclasses.replace(ev, multiplicity=mult)
    return {**out, "chosen": chosen, "ties": ties, "evidence": ev, "df": gc["df"], "contrast": gc, "fit": gc["fit"],
            "failed": gc["failed"], "why": gc["why"], "undefined": None}


# H1's log-link model --------------------------------------------------------------------------------------------------
@dataclass
class LogLinkFit:
    a: float
    b: float
    sigma: list[float]
    sigma_ns: list[int] | None
    sd_instance: float
    sd_draw: float | None
    se_b: float | None
    cov: np.ndarray | None
    names: list[str]
    neg2ll: float
    n_obs: int
    n_instances: int
    n_cells: int
    nodes: int
    converged: bool
    at_boundary: list[str] = field(default_factory=list)
    held_flat: list[str] = field(default_factory=list)
    quadrature_check: float | None = None
    residual: str = "su"  # "su": one SD in SU, √φ (the default); "common": σ in O's units; "per_n": one per n

    def wald_b(self, df: float | None = None) -> inf.Wald:
        """b's Wald estimate, with a t reference on ``df`` degrees of freedom (``h1_mixed`` passes instances − 1), or
        the normal reference when ``df`` is None."""
        return inf.Wald(self.b if self.se_b is not None else None, self.se_b if self.se_b is not None else math.nan,
                        df)

    @property
    def quadrature_ok(self) -> bool:
        """The quadrature check met ``QC_TOL`` (False: still above it at ``NODES_MAX``, which the failure rule counts
        as a failure; docs/prereg-open-items-2.md item 4)."""
        return self.quadrature_check is not None and self.quadrature_check <= QC_TOL

    @property
    def failure(self) -> str | None:
        """Why the failure rule (module docstring) makes the claim "not supported (mixed model failed)", or None."""
        if self.se_b is None or not math.isfinite(self.se_b):
            return "no positive definite Hessian for b"
        if not self.converged:
            return "the fit did not converge (the gradient at the optimum is not small)"
        if not self.quadrature_ok:
            return (f"the quadrature check ({self.quadrature_check}) stayed above QC_TOL = {QC_TOL} at "
                    f"{self.nodes} nodes (NODES_MAX = {NODES_MAX})")
        return None

    def summary(self) -> dict:
        return {"a": self.a, "b": self.b, "se_b": self.se_b, "residual": self.residual, "sigma": self.sigma,
                "sigma_ns": self.sigma_ns,
                "sd_instance": self.sd_instance, "sd_draw": self.sd_draw, "neg2ll": self.neg2ll,
                "n_obs": self.n_obs, "n_instances": self.n_instances, "n_cells": self.n_cells, "nodes": self.nodes,
                "converged": self.converged, "at_boundary": self.at_boundary, "held_flat": self.held_flat,
                "quadrature_check": self.quadrature_check, "quadrature_ok": self.quadrature_ok,
                "failure": self.failure}


def _codes(keys: Sequence) -> tuple[np.ndarray, list]:
    first: dict = {}
    return np.array([first.setdefault(k, len(first)) for k in keys], np.int64), list(first)


class _LogLink:
    """−log-likelihood of the log-link model on scaled data, θ = [a_c, b, log σ (one, or one per n), log SD instance,
    (log SD draw)], log n centred; row i's residual SD is σ of its code times ``rsd[i]`` (1, or its SU on a fixed
    scale for ``residual="su"``). Adaptive Gauss-Hermite quadrature (lme4's nAGQ, extended to the nested term): the
    instance's nodes sit at the joint posterior mode of (u, w) and are scaled by u's marginal curvature (the Schur
    complement of the Fisher information), and each draw's inner nodes, for each outer node, at w's conditional mode
    (three scoring steps from the mode's linear prediction) scaled by its curvature. Any centre and scale give a valid
    quadrature; they only decide how many nodes it needs (``quadrature_check``)."""

    MODE_STEPS, COND_STEPS, STEP_MAX, E_MAX = 60, 3, 2.0, 50.0

    def __init__(self, O: np.ndarray, logn: np.ndarray, sig_code: np.ndarray, instance: Sequence,
                 draw: Sequence, draw_term: bool, rsd: np.ndarray | None = None):
        self.O, self.c, self.sc, self.draw_term = O, logn, sig_code, draw_term
        self.rsd = np.ones(O.size) if rsd is None else np.asarray(rsd, np.float64)
        self.k = int(sig_code.max()) + 1
        self.inst, insts = _codes(instance)
        self.cell, cells = _codes(list(zip(instance, draw)))
        self.I, self.C, self.cells = len(insts), len(cells), len(cells)
        self.cell_inst = np.zeros(self.C, np.int64)
        self.cell_inst[self.cell] = self.inst
        self.Zc = np.eye(self.C)[self.cell]  # rows -> cells
        self.Zci = np.eye(self.I)[self.cell_inst]  # cells -> instances
        self.Zn = np.eye(self.I)[self.inst]  # rows -> instances

    def _info(self, eta, s2, tu2, tw2, u, w):
        """Fisher information terms at (u, w): u's marginal precision S (the Schur complement, in the stable form
        1/τ_u² + Σ_d B_d / (1 + τ_w² B_d)), each cell's B_d = Σ m²/σ² and C_d = B_d + 1/τ_w², the scores and m."""
        m = np.exp(np.minimum(eta + u[self.inst] + (w[self.cell] if self.draw_term else 0.0), self.E_MAX))
        r, f = (self.O - m) * m / s2, m * m / s2
        gu = np.bincount(self.inst, r, self.I) - u / tu2
        if not self.draw_term:
            return np.bincount(self.inst, f, self.I) + 1.0 / tu2, None, None, gu, None
        Bw = np.bincount(self.cell, f, self.C)
        S = 1.0 / tu2 + np.bincount(self.cell_inst, Bw / (1.0 + tw2 * Bw), self.I)
        return S, Bw, Bw + 1.0 / tw2, gu, np.bincount(self.cell, r, self.C) - w / tw2

    def _mode(self, eta, s2, tu2, tw2):
        """The joint posterior mode of (u per instance, w per cell) by Fisher scoring, and the information there."""
        u, w = np.zeros(self.I), np.zeros(self.C)
        for _ in range(self.MODE_STEPS):
            S, Bw, Cw, gu, gw = self._info(eta, s2, tu2, tw2, u, w)
            if self.draw_term:
                du = np.clip((gu - np.bincount(self.cell_inst, Bw * gw / Cw, self.I)) / S, -self.STEP_MAX,
                             self.STEP_MAX)
                dw = np.clip((gw - Bw * du[self.cell_inst]) / Cw, -self.STEP_MAX, self.STEP_MAX)
                w = w + dw
            else:
                du, dw = np.clip(gu / S, -self.STEP_MAX, self.STEP_MAX), np.zeros(1)
            u = u + du
            if max(np.abs(du).max(), np.abs(dw).max()) < 1e-12:
                break
        S, Bw, Cw, _, _ = self._info(eta, s2, tu2, tw2, u, w)
        return u, w, S, Bw, Cw

    def nll(self, th: np.ndarray, nodes: int) -> float:
        z, wt = np.polynomial.hermite.hermgauss(nodes)
        lw = np.log(wt) + z * z  # adaptive Gauss-Hermite: the weights times e^{z^2}
        r2 = math.sqrt(2.0)
        sig = np.exp(th[2:2 + self.k])
        s2 = (sig[self.sc] * self.rsd) ** 2
        eta = th[0] + th[1] * self.c
        tu2 = math.exp(2.0 * th[2 + self.k])
        tw2 = math.exp(2.0 * th[3 + self.k]) if self.draw_term else None
        lnorm = -0.5 * np.log(2.0 * math.pi * s2)
        u, w, S, Bw, Cw = self._mode(eta, s2, tu2, tw2)
        su = 1.0 / np.sqrt(S)
        uq = u[None, :] + r2 * su[None, :] * z[:, None]  # (nodes, instances)
        if self.draw_term:
            ci = self.cell_inst
            c = w[None, :] - (Bw / Cw)[None, :] * (uq[:, ci] - u[None, ci])  # (nodes, cells)
            for step in range(self.COND_STEPS + 1):
                m = np.exp(np.minimum(eta[None, :] + uq[:, self.inst] + c[:, self.cell], self.E_MAX))
                Cq = (m * m / s2) @ self.Zc + 1.0 / tw2
                if step == self.COND_STEPS:
                    break
                g = ((self.O - m) * m / s2) @ self.Zc - c / tw2
                c = c + np.clip(g / Cq, -self.STEP_MAX, self.STEP_MAX)
            sw = 1.0 / np.sqrt(Cq)
            Wv = c[:, None, :] + r2 * sw[:, None, :] * z[None, :, None]  # (nodes, nodes, cells)
            E = np.minimum(eta[None, None, :] + uq[:, None, self.inst] + Wv[:, :, self.cell], self.E_MAX)
            lp = -0.5 * (self.O - np.exp(E)) ** 2 / s2 + lnorm
            Sc = lp @ self.Zc - 0.5 * Wv * Wv / tw2 - 0.5 * math.log(2.0 * math.pi * tw2) + lw[None, :, None]
            per_inst = (logsumexp(Sc, axis=1) + np.log(r2 * sw)) @ self.Zci  # (nodes, instances)
        else:
            E = np.minimum(eta[None, :] + uq[:, self.inst], self.E_MAX)
            per_inst = (-0.5 * (self.O - np.exp(E)) ** 2 / s2 + lnorm) @ self.Zn
        outer = per_inst - 0.5 * uq * uq / tu2 - 0.5 * math.log(2.0 * math.pi * tu2) + lw[:, None] + \
            np.log(r2 * su)[None, :]
        return float(-logsumexp(outer, axis=0).sum())


def _hessian(f: Callable[[np.ndarray], float], x: np.ndarray, h: float = 1e-4) -> np.ndarray:
    k = x.size
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            e_i, e_j = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


def loglink(O: Sequence[float], n: Sequence[int], instance: Sequence, draw: Sequence | None = None, *,
            draw_term: bool = True, residual: str = "su", su: Sequence[float] | None = None,
            nodes: int = NODES) -> LogLinkFit:
    """H1's log-link mixed model (module docstring) on per-loop optimism O (metric units, K = 100) at validation size
    n; ``draw`` labels need only be unique within their instance. ``residual="su"`` (the decided default, open-items
    item 5) needs ``su``, each row's σ0 / √n in O's units, and reports ``sigma`` as the one residual SD in SU
    (√φ); ``"common"`` and ``"per_n"`` are the alternatives the exploratory simulation compared."""
    if residual not in ("common", "per_n", "su"):
        raise ValueError("residual must be 'common', 'per_n' or 'su'")
    O = np.asarray(O, np.float64)
    n = np.asarray(n, np.float64)
    if draw_term and draw is None:
        raise ValueError("the draw term needs draw labels")
    draw = list(draw) if draw is not None else list(range(O.size))
    if O.size == 0 or n.shape != O.shape or len(instance) != O.size or len(draw) != O.size:
        raise ValueError("O, n, instance and draw must be aligned and non-empty")
    if not (np.all(np.isfinite(O)) and np.all(np.isfinite(n)) and np.all(n > 0)):
        raise ValueError("O must be finite and n positive")
    if residual == "su":
        sv = np.asarray(su if su is not None else [], np.float64)
        if sv.shape != O.shape or not np.all(np.isfinite(sv) & (sv > 0)):
            raise ValueError("residual='su' needs each row's σ0 / √n (> 0), aligned with O")
    elif su is not None:
        raise ValueError("su goes with residual='su' only")
    try:
        return _loglink_fit(O, n, instance, draw, draw_term, residual, su, nodes)
    except (np.linalg.LinAlgError, ArithmeticError, ValueError) as e:  # inside the fit: the failure rule's
        raise FitError(f"{type(e).__name__}: {e}") from e


def _loglink_fit(O: np.ndarray, n: np.ndarray, instance: Sequence, draw: list, draw_term: bool, residual: str,
                 su: Sequence[float] | None, nodes: int) -> LogLinkFit:
    scale = float(O.std()) or 1.0
    Os = O / scale
    ln = np.log(n)
    c = float(ln.mean())
    ns = sorted(set(n.tolist()))
    sig_code = np.array([ns.index(v) for v in n.tolist()]) if residual == "per_n" else np.zeros(O.size, np.int64)
    rsd, su_ref = None, 1.0
    if residual == "su":
        sv = np.asarray(su, np.float64)
        su_ref = float(np.exp(np.log(sv).mean()))  # the SU of a typical row: rsd stays near 1 in the fit
        rsd = sv / su_ref
    model = _LogLink(Os, ln - c, sig_code, instance, draw, draw_term, rsd)
    k = model.k
    means = np.array([Os[n == v].mean() for v in ns])
    if len(ns) > 1 and np.all(means > 0):
        xs = np.log(np.array(ns)) - c
        b0 = float(np.polyfit(xs, np.log(means), 1)[0])
        a0 = float(np.log(means).mean() - b0 * xs.mean())
    else:
        a0, b0 = math.log(abs(float(Os.mean())) + 1e-3), -0.5
    resid = (Os - np.exp(a0 + b0 * (ln - c))) / model.rsd
    s0 = [math.log(float(resid[sig_code == j].std()) or 1.0) for j in range(k)]
    names = ["a_c", "b"] + ([f"log_sigma_n{v:g}" for v in ns] if residual == "per_n" else
                            ["log_sigma_su"] if residual == "su" else ["log_sigma"]) + \
        ["log_sd_instance"] + (["log_sd_draw"] if draw_term else [])
    lo, hi = np.array([(-60.0, 60.0), (-10.0, 10.0)] + [(-30.0, 10.0)] * k +
                      [(LOG_SD_MIN, LOG_SD_MAX)] * (1 + draw_term)).T

    q = [nodes]

    def f(th):  # BFGS on the box: a parameter beyond a bound is held at it (L-BFGS-B's first step overshot to the box)
        v = model.nll(np.clip(th, lo, hi), q[0])
        return v if math.isfinite(v) else 1e12

    def check(th, fun):
        return 2.0 * abs(model.nll(th, 2 * q[0]) - fun)

    starts = []
    for lsd in (math.log(0.3), math.log(0.05)):
        x0 = np.array([a0, b0, *s0] + [lsd] * (1 + draw_term))
        starts.append(np.clip(optimize.minimize(f, x0, method="BFGS", options={"gtol": 1e-6, "maxiter": 2000}).x,
                              lo, hi))
    th = min(starts, key=f)
    fun = f(th)
    qc = check(th, fun)
    doubled = False
    while qc > QC_TOL and 2 * q[0] <= NODES_MAX:  # not accurate enough: twice the nodes, from the optimum found
        q[0] *= 2
        doubled = True
        th = np.clip(optimize.minimize(f, th, method="BFGS", options={"gtol": 1e-6, "maxiter": 2000}).x, lo, hi)
        fun = f(th)
        qc = check(th, fun)

    def free_of(x):
        return [i for i, nm in enumerate(names) if not (nm.startswith("log_sd") and x[i] <= BOUNDARY)]

    def grad_max(x):
        fr = free_of(x)

        def gx(xf):
            t = x.copy()
            t[fr] = xf
            return f(t)

        return float(np.abs([(gx(x[fr] + 1e-6 * e) - gx(x[fr] - 1e-6 * e)) / 2e-6 for e in np.eye(len(fr))]).max())

    # converged (as the LMM's rule): some run that passes the gradient test reached the chosen optimum's criterion
    # (to 1e-8 relative), so a BFGS start that ends on "precision loss" a hair from the optimum another start reached
    # cleanly does not fail the fit (the review of 2026-10-16: 2 of 60 small simulated fits did before)
    cands = [th] if doubled else starts
    fmin = min(f(x) for x in cands)
    passing = [x for x in cands if f(x) - fmin <= 1e-8 * max(1.0, abs(fmin)) and grad_max(x) < GRAD_TOL]
    ok = bool(passing)
    if passing:
        th = min(passing, key=f)
        fun = f(th)
        qc = check(th, fun)
    free = free_of(th)
    at_boundary = [names[i] for i in range(len(names)) if i not in free]

    def g(xf):
        t = th.copy()
        t[free] = xf
        return f(t)

    se_b, cov = None, None
    H = _hessian(g, th[free], HESS_STEP)
    # a random-effect SD near zero leaves the likelihood flat in its log; when the Hessian is not positive definite,
    # such a parameter (the flattest first) is held at its estimate for the SEs and listed in held_flat
    keep, held_j = _hold_flat(H, list(range(len(free))), lambda j: names[free[j]].startswith("log_sd"))
    held = [names[free[j]] for j in held_j]
    Hk = H[np.ix_(keep, keep)]
    if np.all(np.linalg.eigvalsh(Hk) > 0):
        cov = np.linalg.inv(Hk)
        se_b = float(math.sqrt(cov[1, 1]))
    else:
        ok = False
    sig = (np.exp(th[2:2 + k]) * scale / su_ref).tolist()
    return LogLinkFit(a=float(th[0] + math.log(scale) - th[1] * c), b=float(th[1]), sigma=sig,
                      sigma_ns=[int(v) for v in ns] if residual == "per_n" else None,
                      sd_instance=float(math.exp(th[2 + k])) if th[2 + k] > BOUNDARY else 0.0,
                      sd_draw=(float(math.exp(th[3 + k])) if th[3 + k] > BOUNDARY else 0.0) if draw_term else None,
                      se_b=se_b, cov=cov, names=[names[free[j]] for j in keep],
                      neg2ll=float(2.0 * fun + 2.0 * O.size * math.log(scale)), n_obs=int(O.size),
                      n_instances=len(set(instance)), n_cells=model.cells, nodes=q[0], converged=ok,
                      at_boundary=at_boundary, held_flat=held, quadrature_check=qc, residual=residual)


def loglink_loglik(O: Sequence[float], n: Sequence[int], instance: Sequence, draw: Sequence | None, *, a: float,
                   b: float, sigma: float | Sequence[float], sd_instance: float, sd_draw: float | None = None,
                   su: Sequence[float] | None = None, nodes: int = NODES) -> float:
    """The log-link model's marginal log-likelihood (O's own units) at given parameters: a at log n = 0; ``sigma``
    one value, or one per distinct n in increasing order, or with ``su`` (each row's σ0 / √n) the one SD in SU
    (row i's SD is sigma × su[i]); ``sd_draw`` None for the instance-only model. SDs > 0."""
    O = np.asarray(O, np.float64)
    n = np.asarray(n, np.float64)
    ns = sorted(set(n.tolist()))
    sig = np.atleast_1d(np.asarray(sigma, np.float64))
    if su is not None and sig.size > 1:
        raise ValueError("with su, sigma is the one SD in SU")
    code = np.array([ns.index(v) for v in n.tolist()]) if sig.size > 1 else np.zeros(O.size, np.int64)
    draw_term = sd_draw is not None
    model = _LogLink(O, np.log(n), code, instance, list(draw) if draw is not None else list(range(O.size)),
                     draw_term, None if su is None else np.asarray(su, np.float64))
    th = np.array([a, b, *np.log(sig), math.log(sd_instance)] + ([math.log(sd_draw)] if draw_term else []))
    return -model.nll(th, nodes)


def loglink_rows(rs: Sequence[dict], **kw) -> LogLinkFit:
    """``loglink`` on ``inference.reads`` rows of one setting (O in nats at their K; at most one loop per cell and
    n), the cell as the draw; ``residual="su"`` takes each row's σ0 / √n from its ``sigma0`` and ``n_val``."""
    inf.one_arm(rs, "loglink_rows")
    inf.one_loop_per_cell(rs, "loglink_rows")
    if kw.get("residual", "su") == "su" and kw.get("su") is None:
        kw["su"] = [float(r["sigma0"]) / math.sqrt(r["n_val"]) for r in rs]
    return loglink([r["O"] for r in rs], [r["n_val"] for r in rs], [r["instance_id"] for r in rs],
                   [inf.cell_of(r) for r in rs], **kw)


def h1_mixed(rs: Sequence[dict], *, ns: Sequence[int] = inf.H1_NS) -> dict:
    """Open-items item 5 (decided 2026-10-15): H1's mixed-model evidence for the slope b, on the loops
    ``inference.h1_slope`` takes (the F1 loops of the LLM arm at K = 100, ``reads(K=100)``, at ``ns``). One fit of the
    decided specification and no other: the log-link model with random instance and draw-within-instance intercepts
    and the residual in SU (``residual="su"``), with the node doubling and the two BFGS starts that ``loglink``
    documents. **The failure rule** (one for every mixed model; docs/prereg-open-items-2.md item 4): if the fit does
    not converge (``converged`` False), b has no standard error (no positive definite Hessian for b), the quadrature
    check stays above ``QC_TOL`` at ``NODES_MAX`` (``quadrature_ok`` False), or the fit stops on an error of its own
    (``FitError``: numerical, or scipy's ValueError on a non-finite value), the evidence is not available
    (``inference.MixedFailed``, with ``why``) and ``inference.decide`` makes H1 "not supported (mixed model failed)".
    Nothing is refitted with another specification. Otherwise the evidence is b's Wald estimate with a t reference on
    instances − 1 df, the distinct instances of the loops fitted (``instance_df``; the researcher's decision of
    2026-10-17 on docs/prereg-open-items-3.md item 3, module docstring), judged on the band −0.5 ± 0.15. The
    operational definitions are in the module docstring. The input is checked first, and a wrong input (no loops,
    more than one setting, two loops in a cell, a read at another K than 100, a non-finite O, σ0 not > 0, fewer than 2
    instances) is refused with a ValueError: it is the caller's error, not a fit outcome."""
    ns = sorted(int(n) for n in ns)
    rs = [r for r in rs if r["n_val"] in ns]
    if not rs:
        raise ValueError(f"h1_mixed: no loops at n in {ns}")
    inf.require_setting(rs, "h1_mixed", K=inf.H1_K)
    inf.one_arm(rs, "h1_mixed")
    inf.one_loop_per_cell(rs, "h1_mixed")
    for r in rs:
        o, s0 = float(r["O"]), float(r["sigma0"])
        if not math.isfinite(o) or not (math.isfinite(s0) and s0 > 0):
            raise ValueError(f"h1_mixed: loop {r.get('loop_id')!r} has O = {o} or sigma0 = {s0}")
    df = instance_df([r["instance_id"] for r in rs], "h1_mixed")
    out = {"role": inf.PRIMARY, "claim": inf.band(*inf.H1_BAND), "n_loops": len(rs), "residual": "su",
           "instances": int(df) + 1, "df": df}
    fit, why = apply_failure_rule(lambda: loglink_rows(rs, residual="su"))
    if why is not None:
        return {**out, "failed": True, "why": why, "fit": fit, "evidence": inf.MixedFailed(why)}
    return {**out, "failed": False, "why": None, "fit": fit, "evidence": fit.wald_b(df)}
