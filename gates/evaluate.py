"""The offline gate evaluator at matched acceptance (PLAN §8.1, §10 E4/E5 and "Inference"; PREREG draft §7.1, §8).

    uv run python -m gates.evaluate --run-id <id> --synthetic [--out DIR]
    uv run python -m gates.evaluate --run-id <id> --input-run <loop run id> [--input-run ...] --prereg-version <v>
        [--gate-results <jsonl> ...] [--raw-root DIR] [--exploratory] [--out DIR] [--seed-namespace scm|real]
        [--primary] [--replicates [--replicates-dir DIR]]
    uv run python -m gates.evaluate --structure --input-run <loop run id> [--raw-root DIR] [--out FILE]

**Refusal before PREREG.** Real loop records are read only through ``load_loops``, which first calls
``gates.prereg.require_frozen_prereg``: ``--prereg-version`` must name the sha256 (or a prefix of at least 12 hex
digits) of a committed, unchanged ``PREREG.md`` that is not a draft. That sha256 is the version string (the
researcher's decision of 2026-10-15, freeze-list row 59). Without that, nothing is scored. ``--synthetic`` evaluates
generated edits (for the tests and a smoke run), and ``--structure`` counts edits and fields in a run's records
without computing any gate input, score or label value.

**What is evaluated.** The edits are the greedy-accepted F1 edits (``gates.is_edit`` with ``EvalSettings.edit_flag``:
``"accepted"`` is primary, the researcher's decision of 2026-10-13, and ``"would_accept"`` the sensitivity analysis)
of done loops, each with its exact label 1[dT > delta] and its true gain dT as logged
(definition 5; ``gain_field``). **Which loops:** the luna F1 grid only (arms F1, proposer kind llm, disclosure D1,
K = 100, proposer model exactly ``gpt-6-luna``; freeze-list rows 41 and 47), by the same filter and defaults as the
replay, Occam and judge runners (``gates.common.in_scope`` on ``EvalSettings``' ``arms``, ``proposer_kinds``,
``disclosures``, ``Ks`` and ``proposer_models``; the researcher's decision of 2026-10-15 on
docs/prereg-open-items.md item 14), so every gate, the score-only ones computed here included, scores the same edit
set. Other loops of the input runs (D2, K = 300, GLM-5.3, F0/F3, controls) are skipped and counted by reason in the
meta's ``loops.skipped``. Edits whose label is not resolved are counted and left out. Every score-only gate
(``gates.scores``) is computed on every edit; gates computed elsewhere join through ``--gate-results`` (one JSON line
per (gate, edit), ``gates.RESULT_FIELDS``: the ``results.jsonl`` their ``decide`` commands write) and may cover only
some edits (the shared loop sample of Occam and the replays, ``gates.common.loop_sample``; Occam B = 16 and 64 on
its subsample). A null score (no bound, an unparsable judge reply) ranks below every
scored edit (-inf).

Per stratum (each n, every n >= 2,000 pooled for PLAN §10's "n >= 2k" contrast, and all n pooled) and per gate, on
the edits the gate scored (``S_g``):
- **AUC** of the gate's score for the label (Mann-Whitney; tied scores count one half);
- **matched acceptance** (PLAN §8.1, primary level): the target is the share of ``S_g`` that the reference gate
  (effect-size k = 1) accepts at its own rule; the gate accepts its highest-scoring edits up to exactly that share.
  **Ties:** when the threshold falls inside a group of equal scores, every edit of that group is accepted with the
  same fractional weight, so the matched share is exact and no random tie-break is drawn (the randomised threshold of
  a Neyman-Pearson test, in expectation). At this level: FPR = P(dT <= delta | accepted) (weighted), the true gain
  retained (accepted dT over all dT in ``S_g``), and the reference's own FPR and gain on ``S_g`` beside the
  gate's (the contrasts are paired on the same edits);
- the gate at **its own rule** (``native``): acceptance share, FPR and gain retained;
- **extra cost per decision**: the mean logged extra fits, LLM calls, dollars and CPU seconds per edit (zero by
  construction for the score-only gates; from the result rows for the others; null where not logged).

**Pairs** (``EvalSettings.pairs``; freeze-list rows 3 and 43): each pair of gates (Occam B = 32 and fresh-seed replay
by default, for H3's Occam statement) is also evaluated on the edits that carry both gates, each gate with every
quantity above on that set and the AUC difference beside them, on the evaluation's joint draw.

**Intervals: one joint draw per evaluation** (the researcher's decision of 2026-10-15 on
docs/prereg-open-items-2.md item 1; PLAN §10). A two-stage cluster bootstrap whose units are (instance, draw) cells
(``joint_cells``): each replicate draws the evaluation's instances (datasets on real data) with replacement, then,
within each drawn instance, its cells with replacement (``cluster_multiplicities``; with one instance, the one-stage
bootstrap over its cells). Every stratum (each n, the n >= 2,000 pool, all n) then takes all of its loops of the drawn
cells, each with its cell's multiplicity, and each loop brings all its edits: edits are clustered by loop and loops by
cell, so no edit is resampled alone, a stateful gate's history stays intact, and a draw's loops at different n (which
share training rows and nested validation rows) stay together as one unit, as ``analysis/inference.py`` resamples
them. The cells are those of every evaluated loop (done, in scope, with or without an edit), keyed by instance, data
namespace and draw index (``LoopInput.draw``, from the loop's spec.json; a loop without one is its own cell), in
that order (``joint_cells``); a cell holds at most one loop per n outside an exploratory run (``run`` refuses more,
and a confirmatory ``read_replicates`` refuses an exploratory export or one with more).
At a single n this is the former per-stratum two-stage draw (instances, then loops) in distribution only when every
evaluated cell has, at that n, one done F1 loop with at least one resolved edit. A cell whose loop at that n has no
resolved edit or is not done (abandoned: rows 51 and 55), and an instance with no edit there, are each drawn with no
weight in that stratum (the former draw left them out), so the stratum's instance and within-instance resample
sizes differ from the former draw's, its number of contributing loops varies from replicate to replicate, and a
replicate with none of its loops drawn is undefined there. This qualifies docs/prereg-open-items-2.md item 1's
sentence "At a single n nothing changes in distribution" (``EVAL_NOTES["bootstrap"]``'s stated readings). The strata
are resampled together, so replicate b of every stratum comes from the same cell draw. Every quantity, the matched
target included, is recomputed in each replicate; the intervals are percentile intervals (``ci``, default
95%) over ``bootstrap`` replicates (default 2,000; ``primary_bootstrap``, 20,000, for the primary contrasts, row 2
(ii)), so a rerun gives identical numbers. Replicates where a quantity is undefined (no positive or no negative edit,
no accepted edit, no positive total gain, or none of the stratum's loops drawn) are counted and left out of these
descriptive intervals; a confirmatory reader counts them against the claim instead (``Replicates``, step 2).
**Seeds** (``bootstrap_seed``): the joint draw comes from ``numpy``'s ``SeedSequence`` of the integer ``seed``
(20261016) and the CRC-32 of each part of the documented seed string ``"<seed>/bootstrap/<seed_namespace>/joint"``,
one per evaluation: ``20261016/bootstrap/scm/joint`` or ``20261016/bootstrap/real/joint``. ``seed_namespace`` is
``"scm"`` for Bottomless (the SCM loops) and ``"real"`` for Bottomless-real (``SEED_NAMESPACES``; open-items item 12
and the A3 review), so the two evaluations never share a stream. The loader ties the label to the data: ``"scm"`` takes
only loops of the SCM data namespaces (``bottomless.draws.NAMESPACES``: main, pilot) and ``"real"`` refuses them.
Every gate of every stratum is computed on the same cell multiplicities, replicate by replicate (each gate on its own
edits), so a contrast between two gates of one stratum is a paired bootstrap, and a statistic that combines strata
(H4's τ, a mean over n = 200 and 2,000) is read replicate by replicate (``Replicates``, step 4). A larger B extends a
smaller one: the first 2,000 of 20,000 replicates are the 2,000.

**Replicates** (``evaluate_replicates``, ``write_replicates``, ``read_replicates``; open-items items 2, 6, 7 and 12's
condition 3, and docs/prereg-open-items-2.md items 1, 5 and 7): the bootstrap replicates of the quantities the
decision rules read (``REPLICATE_METRICS``) are exported per stratum and gate, beside each point estimate, so
``analysis/inference.py`` computes the percentile-inversion p-values of gate contrasts (primary contrast 3, H4) and
re-selects H3's best gate inside each replicate without re-running the evaluator. ``--replicates`` writes them to
``results/raw/gates-eval/<run_id>/`` (gitignored, as every per-proposal record; the committed meta.json records the
files' sha256): ``replicates.json`` (the index: settings, B, whether B is the primary count, whether the run is
exploratory, the metrics, the loops' data namespaces, the joint seed string, the cells in resampling order and the
most loops one cell holds at one n, and per stratum its loops, their instances
and their cells, per gate its edit count, the sha256 of its edit set and its point estimates, and per pair the same on
the edits both gates carry) and ``replicates.npz`` (one float64 array of length B per stratum, gate and metric, keyed
``"<stratum>/<gate>/<metric>"``, and per pair ``"<stratum>/<g1>&<g2>/<gate>/<metric>"``; NaN marks a replicate where
the quantity is undefined, and stays NaN in the file). What a reader does is in ``Replicates``' docstring; the mixed
models' per-edit point inputs come from ``matched_points``.

Each matched-acceptance comparison is PLAN §10's per-edit offline approximation: a gated loop would have had other
incumbents, proposals and feedback (``gates.scores`` docstring). The online confirmation tests the top 2 gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from bottomless.seeds import REPO_ROOT
from gates import EDIT_ARM, EDIT_FLAG, EDIT_FLAGS, RESULT_FIELDS, is_edit
from gates.common import (GRID_DISCLOSURES, GRID_KS, GRID_MODELS, is_real_namespace, loop_filter, real_delta_rule,
                          scope_miss)
from gates.prereg import PREREG_PATH, PreregRefused, require_frozen_prereg
from gates.scores import EditData, GateOutput, GateSettings, LoopContext, SETTING_NOTES, gate_names, score_loop

RAW_ROOT = REPO_ROOT / "results" / "raw" / "loops"
OUT_ROOT = REPO_ROOT / "results" / "gates"
REPLICATES_ROOT = REPO_ROOT / "results" / "raw" / "gates-eval"  # gitignored (results/raw/), as per-proposal records
COST_FIELDS = ("extra_fits", "extra_llm_calls", "extra_usd", "extra_cpu_seconds")
GAIN_FIELDS = ("dT_ll", "dT_full_else_ll")
LF = "\n"
# The evaluator's seed namespaces (open-items item 12; the A3 review): one documented seed string per evaluation kind,
# so the SCM evaluation and the real-data evaluation never share a bootstrap stream (``bootstrap_seed``).
SEED_NAMESPACES = {"scm": "Bottomless: the SCM loops (M2's luna F1 grid)",
                   "real": "Bottomless-real: the real-data loops (M3)"}
# The last part of the one seed string per evaluation (docs/prereg-open-items-2.md item 1, decided 2026-10-15): every
# stratum takes its loops of one joint cell draw, "<seed>/bootstrap/<seed_namespace>/joint"
JOINT_SEED_PART = "joint"
# The export's format (``Replicates``). v2 (docs/prereg-open-items-2.md item 1): one joint cell draw per evaluation,
# so the seed and the cells are recorded once in the index and each stratum lists its loops' cells; a reader of v1 (a
# seed per stratum, independent strata) must not read a v2 file, nor a v2 reader a v1 file
REPLICATES_FORMAT = "bottomless-gate-replicates-v2"
RESAMPLING = ("joint two-stage cluster bootstrap: instances with replacement, then (instance, draw) cells with "
              "replacement within each drawn instance; every stratum takes all its loops of the drawn cells, with "
              "multiplicity (docs/prereg-open-items-2.md item 1)")
PRIMARY_BOOTSTRAP = 20_000  # row 2 (ii): the replicates behind every primary contrast's p-value
# The quantities exported per replicate (``Replicates``): what the decision rules read. matched_rate is the matched
# target (k = 1's share on the gate's edits, recomputed per replicate); matched_fpr, matched_fpr_ref and matched_dfpr
# (the gate's FPR minus k = 1's at that target, on the gate's own edits: rows 5, 43 and 48) serve H3's best gate,
# primary contrast 3, the top-2 rank statistic and H4's τ; auc, auc_ref and dauc serve H3's Occam statement and row
# 48's tie-break; native_rate and native_fpr (the gate at its own rule) serve H4's FPR cut against greedy (open-items
# item 6).
REPLICATE_METRICS = ("matched_rate", "matched_fpr", "matched_fpr_ref", "matched_dfpr", "auc", "auc_ref", "dauc",
                     "native_rate", "native_fpr")
SCOPE_FIELDS = ("arms", "proposer_kinds", "disclosures", "Ks", "proposer_models")
# The gate pairs evaluated on the edits that carry both (``EvalSettings.pairs``): H3's Occam statement compares Occam
# B = 32 with fresh-seed replay "on the edits that carry both gates" (freeze-list rows 3 and 43). The names are the
# result rows' (``gates.occam.result_gate(32)``, ``gates.replay.RESULT_GATE["fresh-seed"]``; a test checks them).
OCCAM_FRESH_SEED = ("occam_B32", "fresh_seed")


class EvalRefused(ValueError):
    """The inputs cannot be evaluated as asked."""


@dataclass(frozen=True)
class EvalSettings:
    """The evaluator's choices, at their defaults (``EVAL_NOTES``; approved 2026-10-15, frozen with PREREG)."""
    reference_gate: str = "effect_size_k1"
    extra_rates: tuple[float, ...] = ()
    match_within: str = "stratum"
    ties: str = "fractional"
    edit_flag: str = EDIT_FLAG
    gain_field: str = "dT_ll"
    done_only: bool = True
    bootstrap: int = 2000
    ci: float = 0.95
    seed: int = 20261016
    chunk: int = 100
    pooled_from: tuple[int, ...] = (2000,)
    # the loops read (open-items item 14): the luna F1 grid, as the replay, Occam and judge runners' defaults
    arms: tuple = (EDIT_ARM,)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = GRID_DISCLOSURES
    Ks: tuple | None = GRID_KS
    proposer_models: tuple | None = GRID_MODELS
    seed_namespace: str = "scm"  # SEED_NAMESPACES: "real" for the real-data evaluation (open-items item 12)
    primary_bootstrap: int = PRIMARY_BOOTSTRAP  # row 2 (ii); a run with --primary uses it as ``bootstrap``
    # gate pairs also evaluated on the edits that carry both, on the evaluation's joint draw (rows 3 and 43)
    pairs: tuple = (OCCAM_FRESH_SEED,)

    def __post_init__(self) -> None:
        if self.edit_flag not in EDIT_FLAGS or self.gain_field not in GAIN_FIELDS:
            raise ValueError(f"edit_flag one of {EDIT_FLAGS}, gain_field one of {GAIN_FIELDS}")
        if self.match_within != "stratum" or self.ties != "fractional":
            raise ValueError("only match_within 'stratum' and ties 'fractional' are implemented")
        if any(not isinstance(k, int) or k < 1 for k in self.pooled_from):
            raise ValueError("pooled_from holds n values (positive integers)")
        if any(not 0 < r < 1 for r in self.extra_rates) or self.bootstrap < 0 or not 0 < self.ci < 1:
            raise ValueError("extra rates in (0, 1), bootstrap >= 0, ci in (0, 1)")
        if self.seed_namespace not in SEED_NAMESPACES:
            raise ValueError(f"seed_namespace one of {tuple(SEED_NAMESPACES)}, not {self.seed_namespace!r}")
        if not isinstance(self.primary_bootstrap, int) or self.primary_bootstrap < 1:
            raise ValueError("primary_bootstrap is a positive integer")
        if not isinstance(self.pairs, tuple) or any(
                not (isinstance(p, tuple) and len(p) == 2 and all(isinstance(g, str) and g for g in p)
                     and p[0] != p[1] and not any(c in g for g in p for c in "/&")) for p in self.pairs) \
                or len(set(self.pairs)) != len(self.pairs):
            raise ValueError("pairs is a tuple of distinct (gate, gate) tuples of two different names without '/' "
                             "or '&'")
        for f in SCOPE_FIELDS:
            v = getattr(self, f)
            if not (isinstance(v, tuple) and v) and not (v is None and f not in ("arms", "proposer_kinds")):
                raise ValueError(f"{f} is a non-empty tuple" + ("" if f in ("arms", "proposer_kinds") else " or None"))

    def to_json(self) -> dict:
        d = asdict(self)
        d["extra_rates"] = list(self.extra_rates)
        d["pooled_from"] = list(self.pooled_from)
        d["pairs"] = [list(p) for p in self.pairs]
        for f in SCOPE_FIELDS:
            d[f] = None if d[f] is None else list(d[f])
        return d

    @property
    def scope(self) -> dict:
        """The loop filter (``gates.common.loop_filter``'s keywords for ``in_scope`` / ``scope_miss``)."""
        return loop_filter(self)


# Where each default comes from, and what was decided: the researcher approved the defaults as implemented on
# 2026-10-15 (the freeze list's rows 40, 43, 55 and 61, and Part 2's bundle); PREREG freezes them at one commit.
EVAL_NOTES: dict[str, dict] = {
    "reference_gate": {"source": "PLAN §8.1: the primary matched level is effect-size k = 1's acceptance rate",
                       "open": "decided (the researcher's decision of 2026-10-15, freeze-list row 40): effect-size "
                       "k = 1; a gate without a free threshold is matched through its continuous score (the LCB of "
                       "the re-running gates, the judge's stated probability)"},
    "extra_rates": {"source": "none (no source names secondary levels)", "open": "decided (row 40): none, so no "
                    "extra test joins the Holm family"},
    "match_within": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 40)", "open": "decided: each "
                     "stratum (each n, the n >= 2,000 pool and the all-n pool) gets its own target share and "
                     "threshold, so H3's n = 200 and n >= 2k statements each get their own matched rate"},
    "ties": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 40)", "open": "decided: fractional "
             "acceptance of the tied group at the threshold"},
    "edit_flag": {"source": "the researcher's decision of 2026-10-13 (PREREG draft flag 41)", "open": "decided: 'accepted' is primary; "
                  "'would_accept' (adding the edits the predict headroom rule kept from acceptance) is a "
                  "sensitivity analysis (--edit-flag would_accept)"},
    "gain_field": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 61)", "open": "decided: true "
                   "gain from the label's own dT (dT_ll); on the gate edit set it equals the full-set dT under full "
                   "or prefix F1 scoring alike (dT_full matters only under near_delta F1 scoring)"},
    "done_only": {"source": "as analysis/loop_summary.py's estimands", "open": "decided (the researcher's decision "
                  "of 2026-10-15, freeze-list row 55): done loops, truncated ones included; loops not done are "
                  "counted and left out of the gate analysis"},
    "bootstrap": {"source": "design §2.6: 2,000 draws, fixed seed; docs/prereg-open-items-2.md item 1 (the joint "
                  "draw)", "open": "decided: the decision rule (2026-10-15, freeze-list item 3 and row 2, and "
                  "docs/prereg-open-items.md item 2: Holm over the 8 primary tests at 0.05/(8 − j), (1 − 2α) "
                  "intervals for band and directional claims, the bootstrap and the mixed model (row 49) both "
                  "needed); the resampling (the researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md "
                  "item 1): one joint draw per evaluation, the instances (datasets on real data) with replacement, "
                  "then within each drawn instance its (instance, draw) cells with replacement, and every stratum "
                  "(each n, the n >= 2,000 pool, all n) takes all its loops of the drawn cells with multiplicity, so "
                  "a draw's loops at different n are one unit and a statistic across strata (H4's τ) is read "
                  "replicate by replicate; at one n it is the former per-stratum draw in distribution only when every "
                  "evaluated cell has, at that n, one done F1 loop with at least one resolved edit. Stated readings "
                  "(Claude's, for PREREG's text and the researcher's approval): the cells are those of every "
                  "evaluated loop (done and in scope, with or without an edit), keyed by instance, data namespace and "
                  "draw; a cell whose loop at some n has no resolved edit or is not done (abandoned), and an instance "
                  "with no edit at that n, are each drawn with no weight in that stratum (the former draw left them "
                  "out), so "
                  "the stratum's number of contributing loops varies from replicate to replicate and a replicate "
                  "with none drawn is undefined: this departs from item 1's approved sentence 'At a single n nothing "
                  "changes in distribution', which holds only in the case above, and PREREG states the qualified "
                  "sentence; more than one loop per cell and n is refused outside an exploratory run, and a "
                  "confirmatory reader refuses an exploratory export or one with more (read_replicates). 2,000 "
                  "replicates give the descriptive intervals, and a primary contrast's p-value comes from "
                  "primary_bootstrap's replicates"},
    "primary_bootstrap": {"source": "freeze-list row 2 (ii): 'with 20,000 replicates for the primary contrasts' "
                          "(decided 2026-10-15; restated by the researcher's decision on docs/prereg-open-items-2.md "
                          "item 7: the primary contrasts come from a 20,000-replicate evaluator run)",
                          "open": "decided: a run with --primary resamples 20,000 times and "
                          "its replicates file says so ('primary': true, set from B against the module's fixed "
                          "20,000 (PRIMARY_BOOTSTRAP), never from this setting); a reader of a primary contrast "
                          "refuses a file with fewer"},
    "ci": {"source": "95% percentile interval", "open": "descriptive; the decision rule's intervals and "
           "percentile-inversion p-values are computed from the exported replicates (analysis/inference.py)"},
    "seed": {"source": "analysis/loop_summary.py's SEED", "open": "decided (2026-10-15, freeze-list row 61; the "
             "construction by the researcher's decision on docs/prereg-open-items-2.md items 1 and 7): numpy's "
             "SeedSequence of the seed 20261016 followed by the CRC-32 of each named part of the seed string, one "
             "string per evaluation, '20261016/bootstrap/<seed_namespace>/joint' (bootstrap_seed), in place of the "
             "former per-stratum strings ('.../n=200')"},
    "seed_namespace": {"source": "docs/prereg-open-items.md item 12 (condition 1: 'distinct seed strings for the SCM "
                       "and real bootstraps') and the A3 review; decided 2026-10-15", "open": "decided: 'scm' for "
                       "Bottomless and 'real' for Bottomless-real; the evaluation's one seed string is "
                       "'<seed>/bootstrap/<seed_namespace>/joint' (20261016/bootstrap/scm/joint and "
                       "20261016/bootstrap/real/joint), so the two evaluations never share a stream; 'scm' takes only "
                       "the SCM data namespaces and 'real' refuses them, and since no real-data loop exists yet the "
                       "real-data run names 'real' itself"},
    "replicates": {"source": "docs/prereg-open-items.md item 12, condition 3 ('the evaluator must export its "
                   "bootstrap replicates'), with items 2, 6 and 7; docs/prereg-open-items-2.md items 1, 5 and 7; all "
                   "decided 2026-10-15", "open": "decided: per stratum and gate, the replicates of REPLICATE_METRICS "
                   "beside the point estimates and the edit set's sha256, with the evaluation's one seed string, its "
                   "(instance, draw) cells and each stratum's loops and cells (--replicates; format "
                   f"{REPLICATES_FORMAT}). The files go to results/raw/gates-eval/<run_id>/ (gitignored) and "
                   "their sha256 into the run's committed meta.json. Every gate of every stratum shares the one cell "
                   "draw, so a contrast within a stratum is a paired bootstrap and a statistic across strata (H4's "
                   "τ, a mean over n = 200 and 2,000) is computed replicate by replicate (Replicates, step 4). An "
                   "undefined replicate stays NaN in the file; a confirmatory reader counts it against the claim and "
                   "reports its share (docs/prereg-open-items-2.md item 5; Replicates, step 2)"},
    "pairs": {"source": "freeze-list rows 3 and 43 ('the AUC difference is computed on the edits that carry both "
              "gates'), decided 2026-10-15; docs/prereg-open-items-2.md item 7 (decided 2026-10-15)", "open": "decided: "
              "each pair (Occam B = 32 and fresh-seed replay by default) is also evaluated on the edits that carry "
              "both gates and the reference, on the evaluation's joint draw, so H3's Occam statement is read on the "
              "edits both gates carry, from the export's paired arrays (Replicates.pair_reps and pair_point), "
              "whether or not the two gates scored the same edits (an Occam edit left pending or a stopped run "
              "leaves them different)"},
    "best_gate": {"source": "docs/prereg-open-items.md item 7 (rows 5 and 43), decided 2026-10-15", "open": "decided: "
                  "at n = 200 the candidates are the two gates H3 names, split-validation and fresh-seed replay; at "
                  "n >= 2,000 every ranked gate of row 70 but the reference, effect-size k = 1, itself (Claude's "
                  "choice 27; H3_CANDIDATES in analysis/mixed_model.py); 'lowest' is read on each gate's "
                  "matched_dfpr (its paired "
                  "difference against k = 1 on its own edits), re-selected inside every bootstrap replicate from the "
                  "exported replicates; a candidate whose value is undefined (NaN) in a replicate is skipped there, "
                  "and a replicate where every candidate is undefined counts against the claim (the researcher's "
                  "decision of 2026-10-15 on docs/prereg-open-items-2.md item 5). The selection code, τ, the top-2 "
                  "ranking and the clock-reading count are not built here: item 12 lets them follow the freeze on "
                  "its four conditions. The mixed-model side picks the best gate once on the full sample and, at n = "
                  "200, tests it at alpha_j / 2, a Bonferroni over the two named gates (the researcher's decision of "
                  "2026-10-17 on docs/prereg-open-items-3.md item 1; analysis/mixed_model.py h3_best_gate_contrast)"},
    "undefined_replicates": {"source": "docs/prereg-open-items-2.md item 5, decided 2026-10-15", "open": "decided: "
                             "a replicate where a quantity has no value is NaN in the export; in every confirmatory "
                             "statistic it counts against the claim (analysis/inference.py's Boot with "
                             "undefined='against'), and its share of the replicates is reported; the evaluator's own "
                             "descriptive intervals leave such replicates out and count them ('undefined')"},
    "scope": {"source": "freeze-list row 47 and docs/prereg-open-items.md item 14, decided 2026-10-15",
              "open": "decided: the luna F1 grid only (arms F1, proposer_kinds llm, disclosures D1, Ks 100, "
              "proposer_models exactly gpt-6-luna), the same filter and defaults as the replay, Occam and judge "
              "runners (gates.common.in_scope), so every gate scores the same edit set; other loops of the input "
              "runs are skipped and counted by "
              "reason. The M2 luna F1 grid has its own run config and run id, and the M2 configs name the proposer "
              "model exactly 'gpt-6-luna'. Synthetic tests and exploratory runs set other values"},
    "pooled_from": {"source": "PLAN §10 primary contrast 3: 'at n = 200 and at n >= 2k'", "open": "decided (the "
                    "researcher's decision of 2026-10-15, freeze-list row 61): the strata beyond each n and all n are "
                    "every n >= 2,000 pooled (a stratum 'n>=2000', added when at least two n values qualify), with "
                    "its own matched target; it is the single test of contrast 3's n >= 2k half, and 2k and 20k "
                    "apart are secondary"},
    "subsets": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 43)", "open": "decided: a gate "
                "scored on part of the edits (the shared loop sample of Occam and the replays, decided 2026-10-15) "
                "is compared with k = 1 on its own edits, with the reference's matched rate and metrics recomputed "
                "there; every cross-gate statement uses each gate's paired difference against k = 1 on its own edits "
                "(rows 5 and 48), and H3's Occam vs fresh-seed statement the edits that carry both (row 3)"},
    "gain_retained": {"source": "Claude's reading of PLAN §8.1 'the true gain retained', approved 2026-10-15 "
                      "(freeze-list row 61)", "open": "decided: the sum of dT over the accepted edits divided by the "
                      "sum of dT over all edits the gate scored (edits with dT <= 0 count with their sign; undefined "
                      "when that total is not positive), not a share of the positive gain only"},
    "auc_ties": {"source": "Mann-Whitney convention", "open": "decided (row 61): tied scores count one half (a gate "
                 "with a discrete score, such as a rule that gives no bound, gets ties)"},
    "no_score": {"source": "Claude's proposal, approved 2026-10-15 (freeze-list row 61)", "open": "decided: a gate "
                 "result with no score (fewer than two usable replicates, an unparsable judge reply) ranks below "
                 "every scored edit (-inf)"},
}


# inputs --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Truth:
    """The exact label and true gain of one edit: read by the evaluator only, never by a gate. ``delta_rule``: on a
    Bottomless-real record, the δ rule that labelled it (``gates.common.real_delta_rule``: "definition5", or
    "se_only_fallback"); None on SCM, and wherever the label is not resolved."""
    label: bool | None
    dT: float | None
    label_status: str | None = "resolved"
    delta_rule: str | None = None


@dataclass
class LoopInput:
    """One loop's gate inputs. ``draw``: the loop's draw index (spec.json's ``draw``), which with ``instance_id`` makes
    the loop's (instance, draw) cell, the joint bootstrap's unit (module docstring, "Intervals"); None (generated
    edits only) makes the loop a cell of its own."""
    instance_id: str
    ctx: LoopContext
    proposals: list[EditData]
    truth: dict[int, Truth]
    namespace: str = "synthetic"
    draw: int | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.draw is not None and (isinstance(self.draw, bool) or not isinstance(self.draw, (int, np.integer))
                                      or self.draw < 0):
            raise EvalRefused(f"loop {self.ctx.loop_id}: the draw index is a non-negative integer or None, not "
                              f"{self.draw!r}")
        if self.draw is not None:
            self.draw = int(self.draw)


@dataclass
class EditTable:
    """One row per edit (labels resolved or not), with every gate's score, decision and costs."""
    instance: np.ndarray
    loop: np.ndarray
    n: np.ndarray
    a: np.ndarray
    resolved: np.ndarray
    label: np.ndarray
    dT: np.ndarray
    scores: dict[str, np.ndarray]
    accepts: dict[str, np.ndarray]
    costs: dict[str, dict[str, np.ndarray]]
    gates: list[str]
    flags: dict = field(default_factory=dict)
    # each edit's loop's draw index (``LoopInput.draw``); NO_DRAW where the loop has none (a cell of its own). None:
    # a table built without draws (every loop its own cell)
    draw: np.ndarray | None = None
    # every evaluated loop, edits or not, in input order: {"loop", "instance", "namespace", "draw", "n"} (the joint
    # draw's cells are theirs, ``joint_cells``); None: a table built without it (the cells of the rows' loops)
    loops: list[dict] | None = None
    # each edit's δ rule (``Truth.delta_rule``) when any edit has one (Bottomless-real records); None otherwise (SCM)
    delta_rule: np.ndarray | None = None

    def has(self, gate: str) -> np.ndarray:
        return ~np.isnan(self.scores[gate])


NO_DRAW = -1  # ``EditTable.draw`` of a loop without a draw index (a cell of its own)


def _score_costs() -> dict:
    return {"extra_fits": 0.0, "extra_llm_calls": 0.0, "extra_usd": 0.0, "extra_cpu_seconds": None}


def build_table(loops: Iterable[LoopInput], gate_settings: GateSettings = GateSettings(),
                external: Sequence[dict] = ()) -> EditTable:
    """Score every loop (one at a time, so only one loop's per-row arrays are held) and join external results."""
    rows: list[dict] = []
    outputs: list[dict[str, GateOutput]] = []
    seen = set()
    loop_info: list[dict] = []
    for lp in loops:
        if lp.ctx.loop_id in seen:
            raise EvalRefused(f"loop {lp.ctx.loop_id} appears twice")
        seen.add(lp.ctx.loop_id)
        loop_info.append({"loop": str(lp.ctx.loop_id), "instance": str(lp.instance_id), "namespace": str(lp.namespace),
                          "draw": lp.draw, "n": int(lp.ctx.n)})
        scored = score_loop(lp.ctx, lp.proposals, gate_settings)
        for a in sorted(scored):
            tr = lp.truth.get(a)
            if tr is None:
                raise EvalRefused(f"{lp.ctx.loop_id} a{a}: an edit without its truth record")
            ok = tr.label_status == "resolved" and tr.label is not None and tr.dT is not None
            rows.append({"instance": lp.instance_id, "loop": lp.ctx.loop_id, "n": lp.ctx.n, "a": a, "resolved": ok,
                         "label": bool(tr.label) if ok else False, "dT": float(tr.dT) if ok else math.nan,
                         "draw": NO_DRAW if lp.draw is None else lp.draw, "delta_rule": tr.delta_rule})
            outputs.append(scored[a])
    if not rows:
        raise EvalRefused("no edits to evaluate")
    names = list(gate_names(gate_settings))
    N = len(rows)
    scores = {g: np.array([o[g].score for o in outputs], np.float64) for g in names}
    bad = [g for g in names if np.isnan(scores[g]).any()]
    if bad:
        raise EvalRefused(f"score-only gates {bad} gave a NaN score")
    accepts = {g: np.array([o[g].accept for o in outputs], bool) for g in names}
    costs = {g: {c: np.full(N, math.nan if _score_costs()[c] is None else _score_costs()[c]) for c in COST_FIELDS}
             for g in names}
    flags = {"external_rows_unmatched": 0}
    if external:
        pos = {(r["loop"], r["a"]): i for i, r in enumerate(rows)}
        seen_rows = set()
        for x in external:
            missing = [k for k in ("gate", "loop_id", "a", "score", "accept") if k not in x]
            if missing:
                raise EvalRefused(f"a gate result row lacks {missing}")
            g = str(x["gate"])
            if g in gate_names(gate_settings):
                raise EvalRefused(f"external gate {g!r} has the name of a score-only gate")
            key = (g, str(x["loop_id"]), int(x["a"]))
            if key in seen_rows:
                raise EvalRefused(f"gate result {key} appears twice")
            seen_rows.add(key)
            i = pos.get(key[1:])
            if i is None:
                flags["external_rows_unmatched"] += 1
                continue
            if g not in scores:
                names.append(g)
                scores[g] = np.full(N, math.nan)
                accepts[g] = np.zeros(N, bool)
                costs[g] = {c: np.full(N, math.nan) for c in COST_FIELDS}
            s = -math.inf if x["score"] is None else float(x["score"])  # no score: below every scored edit
            if math.isnan(s):
                raise EvalRefused(f"gate result {key} has a NaN score")
            scores[g][i], accepts[g][i] = s, bool(x["accept"])
            for c in COST_FIELDS:
                if x.get(c) is not None:
                    costs[g][c][i] = float(x[c])
    return EditTable(np.array([r["instance"] for r in rows]), np.array([r["loop"] for r in rows]),
                     np.array([r["n"] for r in rows], int), np.array([r["a"] for r in rows], int),
                     np.array([r["resolved"] for r in rows], bool), np.array([r["label"] for r in rows], bool),
                     np.array([r["dT"] for r in rows], np.float64), scores, accepts, costs, names, flags,
                     draw=np.array([r["draw"] for r in rows], np.int64), loops=loop_info,
                     delta_rule=np.array([r["delta_rule"] for r in rows], dtype=object)
                     if any(r["delta_rule"] is not None for r in rows) else None)


# weighted metrics (one row per bootstrap replicate) ------------------------------------------------------------------
class Ranked:
    """One gate's scores on a fixed set of edits, grouped by distinct value (ascending; +-inf allowed)."""

    def __init__(self, score: np.ndarray):
        s = np.asarray(score, np.float64)
        if np.isnan(s).any():
            raise ValueError("scores must not be NaN")
        self.uniq, self.inv = np.unique(s, return_inverse=True)
        self.G = int(self.uniq.size)

    def sums(self, W: np.ndarray, vals: np.ndarray | None = None) -> np.ndarray:
        """(R, G) sums of W (times ``vals``) per score group; W is (R, N)."""
        R = W.shape[0]
        x = W if vals is None else W * vals[None, :]
        flat = (self.inv[None, :] + self.G * np.arange(R)[:, None]).ravel()
        return np.bincount(flat, weights=x.ravel(), minlength=R * self.G).reshape(R, self.G)


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def auc_w(rk: Ranked, y: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted Mann-Whitney AUC per replicate: P(score of a positive > a negative) + ties / 2."""
    yf = y.astype(np.float64)
    Wp, Wn = rk.sums(W, yf), rk.sums(W, 1.0 - yf)
    below = np.cumsum(Wn, axis=1) - Wn
    return _div((Wp * (below + 0.5 * Wn)).sum(axis=1), Wp.sum(axis=1) * Wn.sum(axis=1))


def matched_w(rk: Ranked, y: np.ndarray, dT: np.ndarray, W: np.ndarray, m: np.ndarray) -> dict[str, np.ndarray]:
    """Accept the highest scores up to weight m per replicate, the tied group at the threshold fractionally:
    {"accepted": weight accepted (= m), "fp": false-positive weight, "gain": accepted sum of w dT}."""
    Wg = rk.sums(W)[:, ::-1]
    FPg = rk.sums(W, 1.0 - y.astype(np.float64))[:, ::-1]
    Dg = rk.sums(W, dT)[:, ::-1]
    cw = np.cumsum(Wg, axis=1)
    m = np.minimum(np.asarray(m, np.float64), cw[:, -1])
    tol = 1e-9 * np.maximum(1.0, cw[:, -1])
    j = np.argmax(cw >= (m - tol)[:, None], axis=1)
    rows = np.arange(W.shape[0])
    wj = Wg[rows, j]
    above_w = cw[rows, j] - wj
    f = np.where(wj > 0, np.clip((m - above_w) / np.where(wj > 0, wj, 1.0), 0.0, 1.0), 0.0)
    fp = np.cumsum(FPg, axis=1)[rows, j] - FPg[rows, j] + f * FPg[rows, j]
    gain = np.cumsum(Dg, axis=1)[rows, j] - Dg[rows, j] + f * Dg[rows, j]
    zero = m <= tol
    return {"accepted": m, "fp": np.where(zero, 0.0, fp), "gain": np.where(zero, 0.0, gain)}


def matched_weights(score: np.ndarray, m: float) -> np.ndarray:
    """Per-edit acceptance weights of the matched rule (point estimate, unit weights): 1 above the threshold, the
    same fraction for every edit tied at it, 0 below; they sum to m exactly."""
    s = np.asarray(score, np.float64)
    if not 0 <= m <= s.size:
        raise ValueError(f"cannot accept {m} of {s.size} edits")
    w = np.zeros(s.size)
    if m <= 0:
        return w
    c = np.sort(s)[::-1][int(math.ceil(m - 1e-9)) - 1]
    above, tied = s > c, s == c
    w[above] = 1.0
    w[tied] = (m - above.sum()) / tied.sum()
    return w


# the bootstrap --------------------------------------------------------------------------------------------------------
def _rng(seed: int, *parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *(zlib.crc32(str(p).encode()) for p in parts)]))


def bootstrap_seed(s: EvalSettings) -> dict:
    """The evaluation's documented seed (module docstring, "Seeds"; docs/prereg-open-items-2.md item 1): the integer
    seed, the string parts whose CRC-32s follow it in the ``SeedSequence``, and the seed string
    ``"<seed>/bootstrap/<seed_namespace>/joint"``, one per evaluation (every stratum takes its loops of one draw)."""
    parts = ["bootstrap", s.seed_namespace, JOINT_SEED_PART]
    return {"seed": int(s.seed), "parts": parts, "string": "/".join([str(int(s.seed)), *parts])}


def bootstrap_rng(seed: dict) -> np.random.Generator:
    """The generator of the joint cell draw from its ``bootstrap_seed`` (as recorded in a replicates index)."""
    return _rng(seed["seed"], *seed["parts"])


def edit_set_sha256(loop_ids: Sequence, attempts: Sequence) -> str:
    """The sha256 of an edit set: its sorted "<loop_id>\\t<a>" lines, each ending in a newline (UTF-8)."""
    lines = sorted(f"{lid}\t{int(a)}" for lid, a in zip(loop_ids, attempts))
    return hashlib.sha256("".join(x + LF for x in lines).encode("utf-8")).hexdigest()


def cluster_multiplicities(unit_instance: Sequence, B: int, rng: np.random.Generator) -> np.ndarray:
    """(B, U) multiplicities of U units in B two-stage cluster resamples: the instances with replacement, then the
    units with replacement within each drawn instance (one instance: units only). The instances are grouped in the
    order of their first unit; replicate by replicate, the draw takes ``rng.integers(0, I, I)`` for the I instances
    (none with one instance), then for each drawn instance in that order ``rng.integers(0, u, u)`` for its u units.
    The evaluator's units are (instance, draw) cells (``joint_cells``)."""
    by_inst: dict = defaultdict(list)
    for j, i in enumerate(unit_instance):
        by_inst[i].append(j)
    groups = [np.asarray(v) for v in by_inst.values()]
    out = np.zeros((B, len(unit_instance)), np.float64)
    for b in range(B):
        picks = groups if len(groups) == 1 else [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        for g in picks:
            np.add.at(out[b], g[rng.integers(0, g.size, g.size)], 1.0)
    return out


def _loop_info(tab: EditTable) -> list[dict]:
    """``tab.loops``, or for a table built without it the rows' loops (namespace unknown)."""
    if tab.loops is not None:
        return tab.loops
    draw = tab.draw if tab.draw is not None else np.full(tab.n.size, NO_DRAW, np.int64)
    return [{"loop": str(lid), "instance": str(i), "namespace": None, "draw": int(d), "n": int(n)}
            for lid, i, d, n in dict.fromkeys(zip(tab.loop.tolist(), tab.instance.tolist(), draw.tolist(),
                                                  tab.n.tolist()))]


def _cell_key(instance, namespace, draw, loop) -> tuple:
    """A loop's cell's sort key: by instance (as a string), then data namespace, then draw index; a loop without a
    draw index is a cell of its own, after the draws, by loop id. The instances stay grouped, in sorted order."""
    if draw is None or draw == NO_DRAW:
        return str(instance), str(namespace), 1, 0, str(loop)
    return str(instance), str(namespace), 0, int(draw), ""


def joint_cells(tab: EditTable) -> tuple[list[dict], np.ndarray]:
    """The evaluation's (instance, draw) cells (module docstring, "Intervals") and each table row's cell index. The
    cells are those of every evaluated loop (``EditTable.loops``: done loops in scope, with or without an edit), as
    ``analysis/inference.py`` takes every loop of a cell, so a loop with no edit at one n still makes its cell a unit;
    keyed by the instance, the data namespace and the draw index (pilot draw d and main draw d are different data)
    and ordered by ``_cell_key``. A cell is ``{"instance", "namespace", "draw"}``; a loop without a draw index is a
    cell of its own, ``{"instance", "namespace", "draw": None, "loop"}``. A table without ``loops`` takes the cells of
    its rows' loops."""
    info = _loop_info(tab)
    key_of = {x["loop"]: _cell_key(x["instance"], x["namespace"], x["draw"], x["loop"]) for x in info}
    keys = sorted(set(key_of.values()))
    at = {k: j for j, k in enumerate(keys)}
    cells = [{"instance": k[0], "namespace": None if k[1] == "None" else k[1], "draw": k[3]} if k[2] == 0 else
             {"instance": k[0], "namespace": None if k[1] == "None" else k[1], "draw": None, "loop": k[4]} for k in keys]
    row_cell = np.array([at[key_of[str(lid)]] if str(lid) in key_of else -1 for lid in tab.loop.tolist()], np.int64)
    if (row_cell < 0).any():
        raise EvalRefused("an edit's loop is not among the evaluated loops")
    return cells, row_cell


@dataclass
class JointDraw:
    """One evaluation's joint bootstrap (module docstring, "Intervals"): its seed (``bootstrap_seed``), its cells and
    each table row's cell (``joint_cells``), and the (B, cells) multiplicities ``W`` from ``cluster_multiplicities``."""
    seed: dict
    cells: list[dict]
    row_cell: np.ndarray
    W: np.ndarray

    def loops(self, idx: np.ndarray, tab: EditTable) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For the table rows ``idx`` (a stratum's resolved edits): the stratum's loops (sorted), each row's loop
        position, and each loop's cell index (a loop's edits all lie in one cell; checked)."""
        loops, loop_pos = np.unique(tab.loop[idx], return_inverse=True)
        cell = np.full(loops.size, -1, np.int64)
        rc = self.row_cell[idx]
        cell[loop_pos] = rc
        if (rc != cell[loop_pos]).any() or (cell < 0).any():
            raise EvalRefused("a loop's edits lie in more than one (instance, draw) cell")
        return loops, loop_pos, cell

    def check(self, tab: EditTable, s: EvalSettings) -> None:
        """Refuse a joint draw that is not this evaluation's (another B, seed or table)."""
        if self.W.shape[0] != s.bootstrap or self.seed != bootstrap_seed(s) or self.row_cell.size != tab.n.size \
                or self.W.shape[1] != len(self.cells):
            raise EvalRefused("the joint draw passed is not this evaluation's (its B, seed or table differs)")


def max_loops_per_cell_and_n(tab: EditTable) -> int:
    """The most evaluated loops one cell holds at one n (1 in the luna F1 grid, where a cell has at most one F1 loop
    per n; ``run`` refuses more outside an exploratory run, and a confirmatory ``read_replicates`` refuses an export
    whose index records more). One loop per cell and n is necessary, not sufficient, for an n's draw to be the former
    per-stratum draw in distribution: that also needs every evaluated cell to have, at that n, a done loop with at
    least one resolved edit (module docstring, "Intervals")."""
    per: Counter = Counter((_cell_key(x["instance"], x["namespace"], x["draw"], x["loop"]), x["n"])
                           for x in _loop_info(tab))
    return max(per.values(), default=0)


def joint_draw(tab: EditTable, s: EvalSettings) -> JointDraw | None:
    """The evaluation's one joint draw (None without a bootstrap): ``s.bootstrap`` replicates of the cells' two-stage
    multiplicities, from the seed string ``"<seed>/bootstrap/<seed_namespace>/joint"``."""
    if not s.bootstrap:
        return None
    seed = bootstrap_seed(s)
    cells, row_cell = joint_cells(tab)
    W = cluster_multiplicities([c["instance"] for c in cells], s.bootstrap, bootstrap_rng(seed))
    return JointDraw(seed, cells, row_cell, W)


def _interval(x: np.ndarray, ci: float) -> dict:
    x = np.asarray(x, np.float64)
    ok = x[np.isfinite(x)]
    if ok.size == 0:
        return {"lo": None, "hi": None, "se": None, "undefined": int(x.size)}
    q = (1 - ci) / 2
    return {"lo": float(np.quantile(ok, q)), "hi": float(np.quantile(ok, 1 - q)),
            "se": float(ok.std(ddof=1)) if ok.size > 1 else None, "undefined": int(x.size - ok.size)}


def _num(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _gate_metrics(rk: Ranked, rk_ref: Ranked, y, dT, acc, acc_ref, W, rates: Sequence[tuple[str, float | None]]
                  ) -> dict[str, np.ndarray]:
    """Every per-gate quantity for each row of W (R replicates)."""
    tot = W.sum(axis=1)
    gain_all = (W * dT[None, :]).sum(axis=1)
    out = {"auc": auc_w(rk, y, W), "auc_ref": auc_w(rk_ref, y, W)}
    nat_w = (W * acc[None, :]).sum(axis=1)
    out["native_rate"] = _div(nat_w, tot)
    out["native_fpr"] = _div((W * (acc & ~y)[None, :]).sum(axis=1), nat_w)
    out["native_gain"] = _div((W * (acc * dT)[None, :]).sum(axis=1), gain_all)
    m_ref = (W * acc_ref[None, :]).sum(axis=1)
    for name, rate in rates:
        m = m_ref if rate is None else rate * tot
        g, r = matched_w(rk, y, dT, W, m), matched_w(rk_ref, y, dT, W, m)
        out[f"{name}_rate"] = _div(m, tot)
        out[f"{name}_fpr"] = _div(g["fp"], g["accepted"])
        out[f"{name}_fpr_ref"] = _div(r["fp"], r["accepted"])
        out[f"{name}_gain"] = _div(g["gain"], gain_all)
        out[f"{name}_gain_ref"] = _div(r["gain"], gain_all)
        out[f"{name}_dfpr"] = out[f"{name}_fpr"] - out[f"{name}_fpr_ref"]
        out[f"{name}_dgain"] = out[f"{name}_gain"] - out[f"{name}_gain_ref"]
    out["dauc"] = out["auc"] - out["auc_ref"]
    return out


def evaluate_stratum(tab: EditTable, mask: np.ndarray, label: str, s: EvalSettings,
                     sink: "Replicates | None" = None, joint: JointDraw | None = None) -> dict:
    """Every gate on the stratum's resolved edits (module docstring), with bootstrap intervals from the evaluation's
    joint draw (``joint``; built from the whole table when not given, as ``evaluate`` builds it once for every
    stratum). With ``sink``, the replicates of ``REPLICATE_METRICS`` are kept there (``Replicates``)."""
    idx = np.flatnonzero(mask & tab.resolved)
    out = {"stratum": label, "n_edits": int(mask.sum()), "n_resolved": int(idx.size),
           "n_unresolved": int(mask.sum() - idx.size), "gates": {}}
    if idx.size == 0:
        return out
    if joint is None and s.bootstrap:
        joint = joint_draw(tab, s)
    if joint is not None:
        joint.check(tab, s)
        loops, loop_pos, loop_cell = joint.loops(idx, tab)
        Wl = joint.W[:, loop_cell]  # each loop takes its cell's multiplicity (the strata share one draw)
    else:
        loops, loop_pos = np.unique(tab.loop[idx], return_inverse=True)
        loop_cell, Wl = None, None
    loop_inst = [tab.instance[idx][loop_pos == j][0] for j in range(loops.size)]
    out.update(n_loops=int(loops.size), n_instances=len(set(loop_inst)),
               positive_share=float(tab.label[idx].mean()))
    if loop_cell is not None:
        out["n_cells"] = int(np.unique(loop_cell).size)
    ref = s.reference_gate
    if ref not in tab.scores:
        raise EvalRefused(f"the reference gate {ref!r} was not computed")
    rates = [("matched", None)] + [(f"rate{r:g}", float(r)) for r in s.extra_rates]
    if sink is not None and Wl is not None:
        dr = dict(zip(tab.loop[idx].tolist(), (tab.draw[idx] if tab.draw is not None else
                                                np.full(idx.size, NO_DRAW)).tolist()))
        sink.add_stratum(label, [str(x) for x in loops], [str(x) for x in loop_inst], [int(c) for c in loop_cell],
                         [None if dr[x] == NO_DRAW else int(dr[x]) for x in loops.tolist()])
    for g in tab.gates:
        sub = tab.has(g)[idx] & tab.has(ref)[idx]
        ii, lp = idx[sub], loop_pos[sub]
        e, boot = _gate_entry(tab, g, ref, ii, lp, idx.size, rates, Wl, s)
        out["gates"][g] = e
        if sink is not None and boot is not None:
            sink.add_gate(label, g, {"n_edits": e["n_edits"], "n_loops": e["n_loops"], "edit_set": e["edit_set"],
                                     "edit_set_sha256": edit_set_sha256(tab.loop[ii], tab.a[ii]),
                                     "point": {m: e[m] for m in REPLICATE_METRICS}},
                          {m: boot[m] for m in REPLICATE_METRICS})
    out["pairs"] = {}
    for g1, g2 in s.pairs:  # rows 3 and 43: both gates on the edits that carry both, on the joint draw
        name = pair_name(g1, g2)
        p: dict = {"gates": [g1, g2]}
        missing = [g for g in (g1, g2) if g not in tab.scores]
        if missing:
            out["pairs"][name] = {**p, "n_edits": 0, "missing": missing}
            continue
        sub = tab.has(g1)[idx] & tab.has(g2)[idx] & tab.has(ref)[idx]
        ii, lp = idx[sub], loop_pos[sub]
        p.update(n_edits=int(ii.size), n_loops=int(np.unique(lp).size))
        if ii.size == 0:
            out["pairs"][name] = p
            continue
        ents, boots = {}, {}
        for g in (g1, g2):
            ents[g], boots[g] = _gate_entry(tab, g, ref, ii, lp, idx.size, rates, Wl, s)
        a1, a2 = ents[g1]["auc"], ents[g2]["auc"]
        p["auc_diff"] = None if a1 is None or a2 is None else a1 - a2
        if Wl is not None:
            p["auc_diff_ci"] = _interval(boots[g1]["auc"] - boots[g2]["auc"], s.ci)
        p["per_gate"] = ents
        out["pairs"][name] = p
        if sink is not None and Wl is not None:
            sink.add_pair(label, name, [g1, g2], {"n_edits": p["n_edits"], "n_loops": p["n_loops"],
                                                  "edit_set_sha256": edit_set_sha256(tab.loop[ii], tab.a[ii]),
                                                  "point": {g: {m: ents[g][m] for m in REPLICATE_METRICS}
                                                            for g in (g1, g2)}},
                          {g: {m: boots[g][m] for m in REPLICATE_METRICS} for g in (g1, g2)})
    return out


def pair_name(g1: str, g2: str) -> str:
    """A gate pair's name in the summary and the replicates (``EvalSettings.pairs``): ``"<g1>&<g2>"``."""
    return f"{g1}&{g2}"


def _gate_entry(tab: EditTable, g: str, ref: str, ii: np.ndarray, lp: np.ndarray, n_stratum: int,
                rates: Sequence[tuple[str, float | None]], Wl: np.ndarray | None, s: EvalSettings
                ) -> tuple[dict, dict[str, np.ndarray] | None]:
    """Gate ``g`` (against ``ref``) on the edits ``ii`` (their loops' columns ``lp`` in ``Wl``): the summary entry
    and, with a bootstrap, every quantity's replicates."""
    e = {"n_edits": int(ii.size), "edit_set": "all" if ii.size == n_stratum else "subset"}
    if ii.size == 0:
        return e, None
    y, dT, acc, acc_ref = tab.label[ii], tab.dT[ii], tab.accepts[g][ii], tab.accepts[ref][ii]
    rk, rk_ref = Ranked(tab.scores[g][ii]), Ranked(tab.scores[ref][ii])
    point = _gate_metrics(rk, rk_ref, y, dT, acc, acc_ref, np.ones((1, ii.size)), rates)
    e["positive_share"] = float(y.mean())
    e["n_loops"] = int(np.unique(lp).size)
    boot = None
    if Wl is not None:
        parts = []
        for c0 in range(0, s.bootstrap, s.chunk):
            parts.append(_gate_metrics(rk, rk_ref, y, dT, acc, acc_ref, Wl[c0:c0 + s.chunk][:, lp], rates))
        boot = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for k, v in point.items():
        e[k] = _num(v[0])
        if boot is not None:
            e[f"{k}_ci"] = _interval(boot[k], s.ci)
    e["cost"] = {c: (_num(np.mean(tab.costs[g][c][ii])) if not np.isnan(tab.costs[g][c][ii]).any() else None)
                 for c in COST_FIELDS}
    e["cost_logged_share"] = {c: float(np.mean(~np.isnan(tab.costs[g][c][ii]))) for c in COST_FIELDS}
    return e, boot


def matched_points(tab: EditTable, mask: np.ndarray, gate: str, s: EvalSettings = EvalSettings()) -> dict:
    """The per-edit point inputs of the mixed models (freeze-list row 49 (2), open-items item 6), with no bootstrap:
    on the stratum's resolved edits that carry ``gate`` and the reference (the gate's own edits, as
    ``evaluate_stratum``), each edit's loop, instance, data namespace, draw index (None for a loop without one: the
    mixed models' draw-within-instance intercept, docs/prereg-open-items-2.md item 1), attempt, label and dT; the
    stratum's full-sample matched
    target ``m`` (the reference's acceptances there); the matched acceptance weights of the gate and of the reference
    at ``m`` (``matched_weights``: ties at the threshold fractional; each sums to ``m``); and both gates' acceptances
    at their own rules. ``Σ (w_gate − w_ref)·(1 − label) / m`` is the evaluator's ``matched_dfpr`` point, and
    ``Σ accept_gate·(1 − label) / Σ accept_gate`` its ``native_fpr`` (a test checks both), so a per-loop sum of
    either is the loop's difference in false promotions (``analysis/mixed_model.py``'s ``gate_loop_differences``).
    The real-data path is ``load_loops`` (after the PREREG guard), ``build_table``, ``strata_masks``, then this; on
    Bottomless-real records it also gives each edit's δ rule (``delta_rule``, ``Truth.delta_rule``)."""
    ref = s.reference_gate
    for g in (gate, ref):
        if g not in tab.scores:
            raise EvalRefused(f"gate {g!r} was not computed")
    ii = np.flatnonzero(np.asarray(mask, bool) & tab.resolved & tab.has(gate) & tab.has(ref))
    m = float(tab.accepts[ref][ii].sum())
    ns = {x["loop"]: x["namespace"] for x in _loop_info(tab)}
    dr = tab.draw[ii] if tab.draw is not None else np.full(ii.size, NO_DRAW, np.int64)
    out = {"gate": gate, "reference_gate": ref, "loop": tab.loop[ii], "instance": tab.instance[ii], "a": tab.a[ii],
           "draw": np.array([None if d == NO_DRAW else int(d) for d in dr.tolist()], dtype=object),
           "namespace": np.array([ns.get(str(x)) for x in tab.loop[ii].tolist()], dtype=object),
           "label": tab.label[ii], "dT": tab.dT[ii], "m": m,
           "w_gate": matched_weights(tab.scores[gate][ii], m), "w_ref": matched_weights(tab.scores[ref][ii], m),
           "accept_gate": tab.accepts[gate][ii].copy(), "accept_ref": tab.accepts[ref][ii].copy(),
           "edit_set_sha256": edit_set_sha256(tab.loop[ii], tab.a[ii])}
    if tab.delta_rule is not None:  # Bottomless-real records only (SCM points are as before)
        out["delta_rule"] = tab.delta_rule[ii].copy()
    return out


def strata_masks(tab: EditTable, s: EvalSettings) -> dict[str, np.ndarray]:
    """The strata (module docstring): each n, every n >= k pooled (``pooled_from``, when two n values qualify), and
    all n."""
    ns = sorted(set(tab.n.tolist()))
    strata = {f"n={n}": tab.n == n for n in ns}
    for k in s.pooled_from:
        if sum(n >= k for n in ns) >= 2:
            strata[f"n>={k}"] = tab.n >= k
    strata["pooled"] = np.ones(tab.n.size, bool)
    return strata


def evaluate(tab: EditTable, s: EvalSettings = EvalSettings(), *, sink: "Replicates | None" = None) -> dict:
    """Every stratum (``strata_masks``) on one joint draw (``joint_draw``, module docstring "Intervals")."""
    joint = joint_draw(tab, s)
    if sink is not None and joint is not None:
        sink.set_joint(joint, tab)
    return {"strata": {k: evaluate_stratum(tab, m, k, s, sink, joint) for k, m in strata_masks(tab, s).items()},
            "gates": list(tab.gates), "reference_gate": s.reference_gate, "flags": dict(tab.flags),
            "bootstrap_seed": None if joint is None else joint.seed["string"],
            "n_cells": None if joint is None else len(joint.cells)}


def evaluate_replicates(tab: EditTable, s: EvalSettings = EvalSettings(), *, exploratory: bool = False
                        ) -> tuple[dict, "Replicates"]:
    """``evaluate`` and the bootstrap replicates behind its intervals (``Replicates``); refused without a bootstrap.
    ``exploratory`` is recorded in the index (``run`` passes its own), and a confirmatory reader refuses an export
    that has it (``read_replicates``)."""
    if s.bootstrap < 1:
        raise EvalRefused("replicates need bootstrap >= 1")
    rep = Replicates.start(s, exploratory=exploratory)
    return evaluate(tab, s, sink=rep), rep


# the replicates' export ----------------------------------------------------------------------------------------------


@dataclass
class Replicates:
    """The evaluator's bootstrap replicates (module docstring, "Replicates"): ``index`` (JSON: ``format``,
    ``settings``, ``seed_namespace``, ``exploratory`` (the run's flag: True for an --exploratory run, which a
    confirmatory reader refuses), ``B``, ``primary_bootstrap`` (the setting), ``primary_minimum``
    (``PRIMARY_BOOTSTRAP``, 20,000), ``primary`` (B >= ``PRIMARY_BOOTSTRAP``: the module's fixed count, not the
    setting), ``ci``, ``metrics``, the run's ``run_id``, ``synthetic``, ``input_runs``, ``loop_namespaces`` (the data
    namespaces of the loops evaluated: "main"/"pilot" for SCM loops, "synthetic" for generated edits) and PREREG
    version; ``resampling`` (``RESAMPLING``), ``seed`` (``bootstrap_seed``: the one seed string of the evaluation,
    "<seed>/bootstrap/<seed_namespace>/joint"), ``cells`` (the (instance, draw) cells of every evaluated loop in
    resampling order, ``joint_cells``: ``{"instance", "namespace", "draw"}``, or ``{"instance", "namespace", "draw":
    None, "loop"}`` for a loop without a draw index) and ``max_loops_per_cell_and_n`` (1 in the luna F1 grid); and
    ``strata``: per stratum ``loops``, ``instances``, ``cells`` and ``draws`` (the loops with a resolved edit there, in
    their arrays' column order, each one's instance, index into ``cells`` and draw index),
    ``gates``: per gate ``n_edits``, ``n_loops``, ``edit_set`` ("all" or "subset"), ``edit_set_sha256`` and ``point``
    (each metric's point estimate, None when undefined), and ``pairs``: per pair of ``EvalSettings.pairs``
    (``pair_name``, "<g1>&<g2>") its ``gates``, ``n_edits``, ``n_loops`` and ``edit_set_sha256`` on the edits that
    carry both, and ``point`` per gate and metric) and ``arrays`` (one float64 array of length B per
    "<stratum>/<gate>/<metric>", and per "<stratum>/<g1>&<g2>/<gate>/<metric>" for a pair; NaN: undefined in that
    replicate, kept as NaN in the file). Every gate the evaluator computed is exported, greedy (the score dV)
    included.

    **What a reader does** (``analysis/inference.py``):
    1. ``read_replicates(dir, json_sha256=meta["replicates"]["json_sha256"])`` (it checks the index's sha256 against
       the run's committed meta.json, the npz's against the index, the format, every array's length, the joint seed,
       and the strata's loops against the cells; by default, ``confirmatory=True``, it also refuses an export that is
       exploratory or records more than one loop per cell and n, ``max_loops_per_cell_and_n`` != 1). For a primary
       contrast, refuse unless ``index["primary"]`` and ``index["B"] >= 20000`` (row 2 (ii); the primary contrasts
       come from a 20,000-replicate run, docs/prereg-open-items-2.md item 7), and check ``index["seed_namespace"]``
       ("scm" for Bottomless, "real" for Bottomless-real), ``index["seed"]["string"]``
       ("20261016/bootstrap/<seed_namespace>/joint"), ``index["loop_namespaces"]`` and ``index["settings"]``
       (reference gate, edit flag, scope) against the frozen text.
    2. **Undefined replicates** (docs/prereg-open-items-2.md item 5, decided 2026-10-15). A NaN replicate is one where
       the quantity has no value (greedy's FPR is 0, so H4's ratio has none; no accepted edit; no positive or no
       negative edit; none of the stratum's loops drawn). In every confirmatory statistic it **counts against the
       claim**, and its share of the B replicates is reported beside the result: ``Boot(rp.point(st, g, m), reps,
       undefined="against")``. A statistic built from several arrays (a contrast, the best gate, τ, a mean over n) is
       undefined in a replicate where any array it needs is (NaN propagates), except in the best-gate selection
       below. The evaluator's own descriptive intervals (``ci``, ``_interval``) leave them out and count them
       (``undefined``); a descriptive reading may do the same (``undefined="drop"``), saying so.
    3. A contrast between gates combines their arrays **of one stratum** element by element: replicate b of every
       gate comes from the same cell multiplicities (each gate on its own edits), so this is the paired bootstrap.
       - **H3's best gate** (open-items item 7; docs/prereg-open-items-2.md item 5) is re-selected per replicate:
         e.g. at n = 200, ``np.vstack([rp.reps("n=200", g, "matched_dfpr") for g in ("split_validation",
         "fresh_seed")])``; in each column the candidate with the **lowest** paired difference is chosen, a
         candidate whose value is NaN in that column is **skipped there**, and a column where every candidate is
         NaN is undefined (so it counts against the claim, step 2). The same rule on the points gives the point
         estimate. The selection code may follow the freeze (open-items item 12).
       - **H3's Occam statement** (row 3: on the edits that carry both gates; pooled over n; docs/prereg-open-items-2
         .md item 7) reads the pair, not the gates' own arrays: ``rp.pair_reps(st, ("occam_B32", "fresh_seed"), g,
         "auc")`` for each of the two gates, differenced replicate by replicate, with ``rp.pair_point`` for the
         points, whether or not ``rp.same_edits(st, "occam_B32", "fresh_seed")`` (an Occam edit left pending or a
         stopped run makes the two sets differ; the pair is always on the edits both carry). Its replicates come
         from the evaluation's joint draw.
       - **H4's cut** (open-items item 6: the chosen gate at its own rule against greedy) reads
         ``rp.reps(st, gate, "native_fpr")`` against ``rp.reps(st, "greedy", "native_fpr")``: greedy accepts iff
         dV > 0, which every greedy-accepted edit has, so its native_fpr is the share of edits with dT <= delta, on
         the same resamples. The two are paired on the same edits when ``rp.same_edits(st, gate, "greedy")``, which
         holds for every gate of row 8's set (scored on every edit), and H4's gate is always one of them (row 48);
         the reader checks it rather than rebuilding greedy's FPR.
    4. **Strata combine replicate by replicate** (docs/prereg-open-items-2.md item 1, decided 2026-10-15): replicate
       b of every stratum of one file comes from the same joint draw of (instance, draw) cells, so a statistic that
       combines strata is computed inside each replicate from column b of each stratum's arrays, and its interval
       and p-value come from those B values. A mean of a metric over n = 200 and 2,000 is
       ``(rp.reps("n=200", g, m) + rp.reps("n=2000", g, m)) / 2``, element by element. H4's τ (rows 2, 8 and 48;
       open-items item 12's notes: τ-b on the paired differences) is, in replicate b, Kendall's τ-b between the
       gates' ``matched_dfpr`` of column b in the SCM file and of column b in the real-data file at n = 200, the
       same at n = 2,000, and their mean; the same on the points gives its point. Pairing column b of the SCM file
       with column b of the real-data file is the bootstrap of two independent samples, valid because the two data
       sets and their seed strings are independent; the two files must have the same B (a file with a larger B may
       be read on its first B replicates, since a larger B extends a smaller one). Whether τ is undefined in a
       replicate where one gate's value is (step 2's reading) or is computed over the gates defined there is not
       settled by an approved text (flagged for PREREG). Never pair two files of the same data (two run ids of one
       grid) as if they were one resample, and never combine the arrays of a v1 file (per-stratum streams) across
       strata.
    5. The resamples themselves can be rebuilt (``multiplicities``): ``cluster_multiplicities([c["instance"] for c in
       index["cells"]], B, bootstrap_rng(index["seed"]))`` gives the (B, cells) multiplicities, and its columns
       ``st["cells"]`` the (B, loops) multiplicities in ``st["loops"]`` order (a test checks this).
    6. The mixed models' per-edit inputs (row 49 (2); item 6) are point values, not replicates: ``matched_points``
       on the stratum's mask (``strata_masks``) of the same table gives each edit's loop, instance, draw, label and
       matched weights at the full-sample target, and its acceptances at the gate's own rule (a test checks that
       they reproduce ``matched_dfpr`` and ``native_fpr``); the draw gives the models their draw-within-instance
       intercept (docs/prereg-open-items-2.md item 1)."""
    index: dict
    arrays: dict[str, np.ndarray]

    @classmethod
    def start(cls, s: EvalSettings, *, exploratory: bool = False) -> "Replicates":
        # "primary" compares B with the module's fixed count, never with the settable primary_bootstrap, so a call
        # with a small primary_bootstrap cannot label its export primary (the review of 2026-10-15). "exploratory" is
        # always recorded, so a confirmatory reader can refuse an exploratory export (the review of 2026-10-16)
        if not isinstance(exploratory, bool):
            raise EvalRefused("exploratory is True or False")
        return cls({"format": REPLICATES_FORMAT, "settings": s.to_json(), "seed_namespace": s.seed_namespace,
                    "exploratory": exploratory,
                    "B": int(s.bootstrap), "primary_bootstrap": int(s.primary_bootstrap),
                    "primary_minimum": PRIMARY_BOOTSTRAP, "primary": int(s.bootstrap) >= PRIMARY_BOOTSTRAP,
                    "ci": s.ci, "metrics": list(REPLICATE_METRICS), "resampling": RESAMPLING,
                    "seed": bootstrap_seed(s), "cells": None, "strata": {}}, {})

    def set_joint(self, joint: JointDraw, tab: EditTable) -> None:
        """Record the evaluation's joint draw (its seed and cells) before any stratum."""
        if self.index["cells"] is not None or self.index["strata"]:
            raise EvalRefused("the joint draw is recorded once, before the strata")
        if joint.seed != self.index["seed"] or joint.W.shape[0] != self.index["B"]:
            raise EvalRefused("the joint draw does not match the export's settings")
        self.index["cells"] = [dict(c) for c in joint.cells]
        self.index["max_loops_per_cell_and_n"] = max_loops_per_cell_and_n(tab)

    def multiplicities(self, stratum: str | None = None) -> np.ndarray:
        """The (B, cells) multiplicities of the joint draw, rebuilt from the index (step 5); with ``stratum``, the
        (B, loops) multiplicities of its loops in ``strata[stratum]["loops"]`` order."""
        W = cluster_multiplicities([c["instance"] for c in self.index["cells"]], self.index["B"],
                                   bootstrap_rng(self.index["seed"]))
        return W if stratum is None else W[:, self.index["strata"][stratum]["cells"]]

    @staticmethod
    def key(stratum: str, gate: str, metric: str) -> str:
        return f"{stratum}/{gate}/{metric}"

    @staticmethod
    def pair_key(stratum: str, pair: str, gate: str, metric: str) -> str:
        return f"{stratum}/{pair}/{gate}/{metric}"

    def _put(self, key: str, a) -> None:
        a = np.asarray(a, np.float64)
        if a.shape != (self.index["B"],):
            raise EvalRefused(f"{key}: {a.shape} replicates, not ({self.index['B']},)")
        self.arrays[key] = np.where(np.isfinite(a), a, np.nan)

    def add_stratum(self, stratum: str, loops: list[str], instances: list[str], cells: list[int],
                    draws: list[int | None]) -> None:
        if stratum in self.index["strata"]:
            raise EvalRefused(f"stratum {stratum!r} twice in one replicates export")
        if self.index["cells"] is None:
            raise EvalRefused("the joint draw is recorded before the strata (set_joint)")
        self.index["strata"][stratum] = {"loops": loops, "instances": instances, "cells": cells, "draws": draws,
                                         "gates": {}, "pairs": {}}

    def add_gate(self, stratum: str, gate: str, info: dict, arrays: dict[str, np.ndarray]) -> None:
        self.index["strata"][stratum]["gates"][gate] = _clean(info)
        for m in REPLICATE_METRICS:
            self._put(self.key(stratum, gate, m), arrays[m])

    def add_pair(self, stratum: str, pair: str, gates: list[str], info: dict,
                 arrays: dict[str, dict[str, np.ndarray]]) -> None:
        self.index["strata"][stratum]["pairs"][pair] = _clean({"gates": list(gates), **info})
        for g in gates:
            for m in REPLICATE_METRICS:
                self._put(self.pair_key(stratum, pair, g, m), arrays[g][m])

    def strata(self) -> list[str]:
        return list(self.index["strata"])

    def gates(self, stratum: str) -> list[str]:
        return list(self.index["strata"][stratum]["gates"])

    def reps(self, stratum: str, gate: str, metric: str) -> np.ndarray:
        """Gate ``gate``'s replicates of ``metric`` in ``stratum`` (length B; NaN where undefined)."""
        if metric not in REPLICATE_METRICS:
            raise KeyError(f"{metric!r} is not exported (REPLICATE_METRICS)")
        return self.arrays[self.key(stratum, gate, metric)]

    def point(self, stratum: str, gate: str, metric: str) -> float | None:
        return self.index["strata"][stratum]["gates"][gate]["point"][metric]

    def same_edits(self, stratum: str, *gates: str) -> bool:
        """Whether the gates were scored on exactly the same edits in ``stratum`` (their edit sets' sha256)."""
        g = self.index["strata"][stratum]["gates"]
        return len({g[x]["edit_set_sha256"] for x in gates}) == 1

    def pairs(self, stratum: str) -> list[str]:
        """The pairs exported in ``stratum`` (``pair_name``; a pair whose gates were not both computed, or that
        shares no edit, is absent)."""
        return list(self.index["strata"][stratum].get("pairs", {}))

    @staticmethod
    def _pair(pair) -> str:
        return pair if isinstance(pair, str) else pair_name(*pair)

    def pair_reps(self, stratum: str, pair, gate: str, metric: str) -> np.ndarray:
        """Gate ``gate``'s replicates of ``metric`` on the edits that carry both gates of ``pair`` (a name or a
        (gate, gate) tuple), on the evaluation's joint draw (length B; NaN where undefined)."""
        if metric not in REPLICATE_METRICS:
            raise KeyError(f"{metric!r} is not exported (REPLICATE_METRICS)")
        return self.arrays[self.pair_key(stratum, self._pair(pair), gate, metric)]

    def pair_point(self, stratum: str, pair, gate: str, metric: str) -> float | None:
        return self.index["strata"][stratum]["pairs"][self._pair(pair)]["point"][gate][metric]


def write_replicates(folder: Path, rep: Replicates) -> dict:
    """``replicates.npz`` (the arrays) and ``replicates.json`` (the index, with the npz's sha256) in ``folder``, which
    must not hold them already. Returns their paths and sha256 (for the run's meta)."""
    folder = Path(folder)
    npz, js = folder / "replicates.npz", folder / "replicates.json"
    if npz.exists() or js.exists():
        raise EvalRefused(f"{folder} already holds replicates; choose a new run id or --replicates-dir")
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "replicates.tmp.npz"
    np.savez_compressed(tmp, **rep.arrays)
    tmp.replace(npz)
    index = {**_clean(rep.index), "npz": npz.name, "npz_sha256": _sha_file(npz), "arrays": len(rep.arrays)}
    js.write_text(json.dumps(index, indent=1) + LF, encoding="utf-8", newline=LF)
    return {"dir": str(folder), "npz_sha256": index["npz_sha256"], "json_sha256": _sha_file(js), "B": index["B"],
            "primary": index["primary"], "seed_namespace": index["seed_namespace"], "arrays": len(rep.arrays)}


def read_replicates(folder: Path, *, json_sha256: str | None = None, confirmatory: bool = True) -> Replicates:
    """Read and check an export (``Replicates``): the format; the index's own sha256 when ``json_sha256`` is given (the
    run's committed meta.json records it as ``replicates.json_sha256``); the npz's sha256 (recorded in the index);
    every listed array's length; the joint draw's seed (20261016's settings seed, the parts ["bootstrap",
    <seed_namespace>, "joint"] and its string); distinct cells; every stratum's loops mapped onto cells of their
    instance and draw; and, where the index records one loop per cell and n, distinct cells within each single-n
    stratum. **Confirmatory by default** (the review of 2026-10-16): an export whose index does not record
    ``exploratory`` False (an exploratory run, or an export written before the flag), or whose
    ``max_loops_per_cell_and_n`` is missing or not 1 (two loops of one cell and n would be weighted as one unit, which
    is not the approved design), is refused; an exploratory reading passes ``confirmatory=False`` and says so."""
    folder = Path(folder)
    if json_sha256 is not None and _sha_file(folder / "replicates.json") != json_sha256:
        raise EvalRefused(f"{folder}: replicates.json does not match the sha256 given (the run's meta.json)")
    index = json.loads((folder / "replicates.json").read_text(encoding="utf-8"))
    if index.get("format") != REPLICATES_FORMAT:
        raise EvalRefused(f"{folder}: not a {REPLICATES_FORMAT} export")
    npz = folder / index["npz"]
    if _sha_file(npz) != index["npz_sha256"]:
        raise EvalRefused(f"{npz} does not match the sha256 its index records")
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: np.asarray(z[k], np.float64) for k in z.files}
    want = {Replicates.key(st, g, m) for st, sd in index["strata"].items() for g in sd["gates"]
            for m in index["metrics"]}
    want |= {Replicates.pair_key(st, p, g, m) for st, sd in index["strata"].items()
             for p, pd in sd.get("pairs", {}).items() for g in pd["gates"] for m in index["metrics"]}
    if set(arrays) != want or len(arrays) != index["arrays"]:
        raise EvalRefused(f"{folder}: the arrays do not match the index")
    if any(a.shape != (index["B"],) for a in arrays.values()):
        raise EvalRefused(f"{folder}: an array's length is not B = {index['B']}")
    cells, seed = index.get("cells"), index.get("seed") or {}
    want = ["bootstrap", index.get("seed_namespace"), JOINT_SEED_PART]
    sv = (index.get("settings") or {}).get("seed")
    if not isinstance(cells, list) or not cells or seed.get("seed") != sv or list(seed.get("parts") or []) != want \
            or seed.get("string") != "/".join([str(sv), *want]):
        raise EvalRefused(f"{folder}: the index lacks the joint draw's cells or its seed is not "
                          f"{sv}/{'/'.join(map(str, want))}")
    keys = [_cell_key(c.get("instance"), c.get("namespace"), c.get("draw"), c.get("loop")) for c in cells]
    if len(set(keys)) != len(keys) or keys != sorted(keys):
        raise EvalRefused(f"{folder}: the joint draw's cells are not distinct and in their resampling order")
    for st, sd in index["strata"].items():
        c, dr = sd.get("cells"), sd.get("draws")
        if not isinstance(c, list) or not isinstance(dr, list) or not len(c) == len(dr) == len(sd["loops"]) == \
                len(sd["instances"]) or any(not isinstance(j, int) or not 0 <= j < len(cells)
                                            or cells[j]["instance"] != i or cells[j]["draw"] != d
                                            for j, i, d in zip(c, sd["instances"], dr)):
            raise EvalRefused(f"{folder}: stratum {st!r}'s loops do not map onto the joint draw's cells")
    per_cell = index.get("max_loops_per_cell_and_n")
    if confirmatory and index.get("exploratory") is not False:
        raise EvalRefused(f"{folder}: an exploratory export (exploratory = {index.get('exploratory')!r}) is not "
                          f"confirmatory evidence; read it with confirmatory=False and label the reading exploratory")
    if confirmatory and (isinstance(per_cell, bool) or per_cell != 1):
        raise EvalRefused(f"{folder}: the export records {per_cell!r} loops per (instance, draw) cell and n, not 1; "
                          f"it is not confirmatory evidence")
    if per_cell == 1 and not isinstance(per_cell, bool):  # cross-check: one loop per cell at each single n
        for st, sd in index["strata"].items():
            if st.startswith("n=") and st[2:].isdigit() and len(set(sd["cells"])) != len(sd["cells"]):
                raise EvalRefused(f"{folder}: stratum {st!r} has two loops in one cell, although the index records "
                                  f"one loop per cell and n")
    return Replicates(index, arrays)


# synthetic edits (tests and the --synthetic smoke run) ---------------------------------------------------------------
def synthetic_loops(seed: int = 7, instances: int = 4, loops_per_instance: int = 3, ns: Sequence[int] = (200, 2000),
                    proposals_per_loop: int = 40, K: int = 100) -> list[LoopInput]:
    """Generated loops with a known structure: loop j of instance i at each n is draw j (one loop per cell and n,
    as in the luna F1 grid); proposal t has true gain dT_t ~ N(mu_i, 0.01) (mu_i per instance);
    its per-row validation differences are dT_t + noise of SD 0.3; the in-sample training differences add an
    overfitting term; the 0/1 error differences follow the sign of the row's loss difference; the edits are the
    proposals with dV > 0 (greedy), the label is dT > delta = 0.002. No real record is read."""
    rng = _rng(seed, "synthetic")
    out = []
    for i in range(instances):
        mu = 0.002 * (i - (instances - 1) / 2)
        for n in ns:
            for j in range(loops_per_instance):
                lid = f"syn-i{i}-n{n}-l{j}"
                props, truth, a, prior = [], {}, 0, 0
                for t in range(1, proposals_per_loop + 1):
                    a += 1 + int(rng.random() < 0.2)  # some failed attempts in between
                    dT = float(mu + 0.01 * rng.standard_normal())
                    d = dT + 0.3 * rng.standard_normal(n)
                    dV = float(d.mean())
                    if dV <= 0:
                        continue
                    sd = float(d.std(ddof=1))
                    over = abs(0.02 * rng.standard_normal())
                    tr = dT + over + 0.05 * rng.standard_normal(3000)
                    flip = rng.random(n) < 0.1
                    err = np.where(flip, np.sign(d), 0).astype(np.int8)
                    props.append(EditData(a=a, t=t, dV=dV, sd_dV=sd, v_diff=d, err_diff=err, tr_diff=tr,
                                          prior_accepts=prior))
                    truth[a] = Truth(dT > 0.002, dT)
                    prior += 1
                out.append(LoopInput(f"syn-{i}", LoopContext(lid, n, K, sigma0=0.6, starter_sd=0.6), props, truth,
                                     draw=j))
    return out


# real records --------------------------------------------------------------------------------------------------------
def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _loop_dirs(run_id: str, raw_root: Path) -> list[Path]:
    d = Path(raw_root) / run_id / "loops"
    if not d.is_dir():
        raise EvalRefused(f"no raw loop records for run {run_id!r} under {raw_root}")
    return sorted(p for p in d.iterdir() if p.is_dir())


def _records(loop_dir: Path) -> list[dict]:
    from harness import records

    return sorted(records.read_jsonl(loop_dir / "proposals.jsonl"), key=lambda r: r["a"])


def load_loops(run_ids: Sequence[str], raw_root: Path = RAW_ROOT, *, prereg_version: str | None,
               prereg_path: Path = PREREG_PATH, check_git: bool = True, settings: EvalSettings = EvalSettings(),
               gate_settings: GateSettings = GateSettings(), exploratory: bool = False,
               report: dict | None = None) -> Iterator[LoopInput]:
    """The loops of the runs that the settings' filter takes (the luna F1 grid by default: ``EvalSettings.scope``,
    open-items item 14), one at a time, as gate inputs. The PREREG check runs here, before any record is opened (this
    is not a generator function, so a call that is never iterated has still been checked)."""
    guard = require_frozen_prereg(prereg_version, prereg_path, check_git=check_git)
    if len(set(run_ids)) != len(run_ids):
        raise EvalRefused("a run id is named twice")
    rep = report if report is not None else {}
    rep.update(prereg=guard, skipped=Counter(), namespaces=set(), science_hashes=set(), spec_prereg_versions=set(),
               headroom=set(), full_scoring=set(), loops=0, scope=settings.scope)
    if settings.seed_namespace == "real":  # Bottomless-real: the δ rule of each resolved label (``Truth.delta_rule``)
        rep["delta_rules"] = Counter()
    return _iter_loops(list(run_ids), Path(raw_root), settings, gate_settings, exploratory, rep)


def _iter_loops(run_ids: list[str], raw_root: Path, settings: EvalSettings, gate_settings: GateSettings,
                exploratory: bool, rep: dict) -> Iterator[LoopInput]:
    from harness.config import LoopSpec

    for run_id in run_ids:
        for d in _loop_dirs(run_id, raw_root):
            spec, info = _read_json(d / "spec.json"), _read_json(d / "loop.json")
            if spec is None:
                rep["skipped"]["not started"] += 1
                continue
            miss = scope_miss(LoopSpec.from_json(spec), **settings.scope)  # the runners' own filter (item 14)
            if miss is not None:
                rep["skipped"][miss] += 1
                continue
            if settings.done_only and not (info and info.get("done")):
                rep["skipped"]["not done"] += 1
                continue
            check_seed_namespace(settings.seed_namespace, spec["namespace"], d.name)
            rep["namespaces"].add(spec["namespace"])
            if len(rep["namespaces"]) > 1 and not exploratory:
                raise EvalRefused(f"loops of namespaces {sorted(rep['namespaces'])} would be pooled; pass "
                                  f"--exploratory to pool them (LG-10)")
            rep["science_hashes"].add(json.dumps(spec.get("science_hash"), sort_keys=True))
            rep["spec_prereg_versions"].add(spec.get("prereg_version"))
            rep["headroom"].add(spec.get("accept_predict_headroom"))
            rep["full_scoring"].add(json.dumps(spec.get("full_scoring"), sort_keys=True))
            rep["loops"] += 1
            lp = loop_input(d, spec, info, _records(d), settings, gate_settings)
            if "delta_rules" in rep:
                rep["delta_rules"].update(t.delta_rule for t in lp.truth.values() if t.delta_rule is not None)
            yield lp


def check_seed_namespace(seed_namespace: str, data_namespace: str, what: str = "a loop") -> None:
    """The seed namespace must match the data (module docstring, "Seeds"; the review of 2026-10-15): "scm" takes only
    loops of the SCM data namespaces (``bottomless.draws.NAMESPACES``), and "real" refuses them."""
    from bottomless.draws import NAMESPACES as SCM_DATA_NAMESPACES

    if (data_namespace in SCM_DATA_NAMESPACES) != (seed_namespace == "scm"):
        raise EvalRefused(f"{what}: data namespace {data_namespace!r} under seed namespace {seed_namespace!r} (the SCM "
                          f"data namespaces {SCM_DATA_NAMESPACES} take 'scm' and only those do)")


def _arrays(loop_dir: Path, rec: dict) -> dict[str, np.ndarray]:
    if not rec.get("arrays_path"):
        raise EvalRefused(f"{loop_dir.name} a{rec['a']} has no arrays")
    with np.load(loop_dir / rec["arrays_path"], allow_pickle=False) as z:
        missing = [k for k in ("v_ll", "v_err", "tr_ll") if k not in z.files]
        if missing:
            raise EvalRefused(f"{loop_dir.name} a{rec['a']}: arrays lack {missing}")
        return {k: np.asarray(z[k], np.float64) for k in ("v_ll", "v_err", "tr_ll")}


def loop_input(loop_dir: Path, spec: dict, info: dict | None, recs: list[dict], s: EvalSettings,
               gs: GateSettings) -> LoopInput:
    """One loop's edits (and, for Thresholdout's "valid" queries, its other valid proposals) as gate inputs."""
    if not recs or recs[0]["a"] != 0:
        raise EvalRefused(f"{loop_dir.name}: the records do not start with index 0")
    by_a = {r["a"]: r for r in recs}
    n, arm = int(spec["n_val"]), spec["arm"]
    cache: dict[int, dict] = {}

    def arr(a: int) -> dict:
        if a not in cache:
            cache[a] = _arrays(loop_dir, by_a[a])
        return cache[a]

    props, truth, prior = [], {}, 0
    for r in recs:
        if r["a"] == 0:
            continue
        edit = is_edit(r, arm, s.edit_flag)
        if edit or (gs.thresholdout_queries == "valid" and r["status"] == "valid"):
            c, p = arr(r["a"]), arr(int(r["parent_attempt"]))
            v = p["v_ll"] - c["v_ll"]
            if v.size != n or abs(float(v.mean()) - float(r["dV"])) > 1e-9 * max(1.0, abs(float(r["dV"]))):
                raise EvalRefused(f"{loop_dir.name} a{r['a']}: the arrays do not reproduce the record's dV")
            props.append(EditData(a=r["a"], t=int(r["t"]), dV=float(r["dV"]), sd_dV=r.get("sd_dV"), v_diff=v,
                                  err_diff=np.rint(p["v_err"] - c["v_err"]).astype(np.int8),
                                  tr_diff=p["tr_ll"] - c["tr_ll"], prior_accepts=prior, edit=edit))
            if edit:
                dT = r.get("dT_ll")
                if s.gain_field == "dT_full_else_ll" and r.get("dT_full") is not None:
                    dT = r["dT_full"]
                if is_real_namespace(spec["namespace"]):  # Bottomless-real: the δ rule that labelled it, checked
                    try:  # the pool: the starter's T rows (scored on the whole stream)
                        rule = real_delta_rule(r, spec, by_a[0].get("T_rows"))
                    except (ValueError, TypeError) as e:
                        raise EvalRefused(f"{loop_dir.name}: {e}") from None
                    truth[r["a"]] = Truth(r.get("label"), dT, r.get("label_status"), rule)
                else:
                    truth[r["a"]] = Truth(r.get("label"), dT, r.get("label_status"))
        if r["accepted"]:
            prior += 1
    loop_id = recs[0].get("loop_id") or loop_dir.name
    if loop_id != loop_dir.name:
        raise EvalRefused(f"{loop_dir}: the records describe loop {loop_id}")
    ctx = LoopContext(loop_id, n, int(spec["K"]), (info or {}).get("sigma0_ll"), starter_sd(arr(0)["v_ll"], n))
    return LoopInput(spec["instance_id"], ctx, props, truth, spec["namespace"], draw=int(spec["draw"]))


def starter_sd(v_ll: np.ndarray, n: int) -> float | None:
    """Thresholdout's default unit's spread: the sd (ddof = 1) of the starter's per-row validation log-loss on the
    loop's n rows (None when fewer than two rows)."""
    v = np.asarray(v_ll, np.float64)[:n]
    return float(v.std(ddof=1)) if v.size == n and n > 1 else None


def read_results(paths: Sequence[Path]) -> list[dict]:
    out = []
    for p in paths:
        for i, line in enumerate(Path(p).read_text(encoding="utf-8").splitlines()):
            if line.strip():
                row = json.loads(line)
                unknown = sorted(set(row) - set(RESULT_FIELDS))
                if unknown:
                    raise EvalRefused(f"{Path(p).name} line {i + 1}: unknown fields {unknown}")
                out.append(row)
    return out


# the structural dry run (counts only) ---------------------------------------------------------------------------------
RECORD_FIELDS_NEEDED = ("t", "parent_attempt", "dV", "sd_dV", "arrays_path", "dT_ll", "delta", "label",
                        "label_status", "accepted", "would_accept")
ARRAY_KEYS_NEEDED = ("v_ll", "v_err", "tr_ll")


def npz_shapes(path: Path) -> dict[str, tuple]:
    """The shape of every member of an .npz from its headers only (no array data is read)."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            with zf.open(name) as f:
                version = np.lib.format.read_magic(f)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else                     np.lib.format.read_array_header_2_0
                shape, _, _ = read(f)
            out[name[:-4] if name.endswith(".npy") else name] = tuple(shape)
    return out


def structure(run_id: str, raw_root: Path = RAW_ROOT, settings: EvalSettings = EvalSettings()) -> dict:
    """Counts of loops, valid proposals and greedy-accepted edits per n, and which fields the gates need are present
    in the records, loop.json and arrays; ``loops_in_scope`` counts the loops the settings' filter takes (the luna
    F1 grid by default, item 14). It reads no score, loss or label value and computes no gate input."""
    from harness.config import LoopSpec

    per_n: dict[int, Counter] = defaultdict(Counter)
    for d in _loop_dirs(run_id, raw_root):
        spec, info = _read_json(d / "spec.json"), _read_json(d / "loop.json")
        if spec is None:
            continue
        n, c = int(spec["n_val"]), per_n[int(spec["n_val"])]
        c["loops"] += 1
        c[f"loops_arm_{spec['arm']}"] += 1
        c["loops_in_scope"] += scope_miss(LoopSpec.from_json(spec), **settings.scope) is None
        done = bool(info and info.get("done"))
        c["loops_done"] += done
        c["loops_with_loop_json"] += info is not None
        c["loops_with_sigma0"] += bool(info and info.get("sigma0_ll") is not None)
        c["loops_with_K"] += spec.get("K") is not None
        c["loops_with_headroom_rule"] += spec.get("accept_predict_headroom") is not None
        recs = _records(d)
        by_a = {r["a"]: r for r in recs}
        shapes: dict[int, dict | None] = {}

        def shp(a: int) -> dict | None:
            if a not in shapes:
                r = by_a.get(a)
                p = d / r["arrays_path"] if r and r.get("arrays_path") else None
                shapes[a] = npz_shapes(p) if p is not None and p.is_file() else None
            return shapes[a]

        starter = shp(0)  # Thresholdout's unit: the starter's per-row V losses on the loop's n rows
        c["loops_with_starter_v_ll"] += bool(starter and starter.get("v_ll") == (n,))
        for r in recs:
            if r["a"] == 0:
                continue
            c["attempts"] += 1
            c["valid"] += r["status"] == "valid"
            for flag in EDIT_FLAGS:
                c[f"edits_{flag}"] += is_edit(r, spec["arm"], flag)
                c[f"done_loops_edits_{flag}"] += done and is_edit(r, spec["arm"], flag)
            c["edits_blocked_by_headroom"] += bool(is_edit(r, spec["arm"], "would_accept") and not r["accepted"])
            if not is_edit(r, spec["arm"], "would_accept"):
                continue
            for f in RECORD_FIELDS_NEEDED:
                c[f"field_{f}"] += r.get(f) is not None
            c["label_status_resolved"] += r.get("label_status") == "resolved"
            c["field_dT_full"] += r.get("dT_full") is not None
            child = shp(r["a"])
            parent = shp(int(r["parent_attempt"])) if r.get("parent_attempt") is not None else None
            for who, z in (("child", child), ("parent", parent)):
                c[f"{who}_arrays_file"] += z is not None
                for k in ARRAY_KEYS_NEEDED:
                    c[f"{who}_array_{k}"] += bool(z and k in z)
                c[f"{who}_v_rows_equal_n"] += bool(z and "v_ll" in z and z["v_ll"] == (n,) and z.get("v_err") == (n,))
            c["child_parent_tr_rows_equal"] += bool(child and parent and "tr_ll" in child and
                                                    child.get("tr_ll") == parent.get("tr_ll"))
    return {"run_id": run_id, "per_n": {str(n): dict(sorted(per_n[n].items())) for n in sorted(per_n)},
            "note": "counts only: no score, loss, label value or gate decision was read or computed"}


# output ---------------------------------------------------------------------------------------------------------------
def _git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": str(e)}
    return {"commit": g["git_commit"], "dirty_tracked": g["git_dirty_tracked"],
            "untracked_code": g["git_untracked_code"]}


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_clean(v) for v in (sorted(obj, key=str) if isinstance(obj, set) else obj)]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Counter):
        return dict(obj)
    return obj


def _committed(obj):
    from harness.runner import scrub_all

    return scrub_all(_clean(obj))


def unfrozen() -> list[dict]:
    """Every rule parameter and evaluator choice not yet frozen, with its default and source."""
    gs, es = GateSettings().to_json(), EvalSettings().to_json()
    out = [{"where": "gates.scores.GateSettings", "setting": k, "default": gs[k], **v} for k, v in SETTING_NOTES.items()]
    es["scope"] = {f: es[f] for f in SCOPE_FIELDS}
    es["replicates"] = {"metrics": list(REPLICATE_METRICS), "root": "results/raw/gates-eval",
                        "format": REPLICATES_FORMAT, "seed_string": bootstrap_seed(EvalSettings())["string"]}
    es["undefined_replicates"] = "NaN in the export; against the claim in a confirmatory statistic"
    out += [{"where": "gates.evaluate.EvalSettings", "setting": k, "default": es.get(k), **v}
            for k, v in EVAL_NOTES.items()]
    return out


def _f(x, d: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def _ci(e: dict, k: str, d: int = 3) -> str:
    c = e.get(f"{k}_ci")
    if not c or c.get("lo") is None:
        return _f(e.get(k), d)
    return f"{_f(e.get(k), d)} [{_f(c['lo'], d)}, {_f(c['hi'], d)}]"


def render(summary: dict, meta: dict) -> str:
    L = [f"# Gate evaluation `{meta['run_id']}`", ""]
    if meta.get("synthetic"):
        L += ["**SYNTHETIC.** Generated edits (`gates.evaluate.synthetic_loops`), not loop records: these numbers "
              "test the code and say nothing about any gate.", ""]
    st_ = meta["settings"]
    scope = ", ".join(f"{f} {'any' if st_.get(f) is None else '/'.join(map(str, st_[f]))}" for f in SCOPE_FIELDS)
    L += [f"- PREREG: `{meta.get('prereg_version')}`; reference gate `{summary['reference_gate']}`; "
          f"bootstrap {st_['bootstrap']} replicates, {int(100 * st_['ci'])}% percentile "
          f"intervals, one joint two-stage draw for every stratum (instances, then (instance, draw) cells); seed "
          f"string `{st_['seed']}/bootstrap/{st_['seed_namespace']}/{JOINT_SEED_PART}`.",
          f"- Edit set: greedy-accepted F1 edits by `{st_['edit_flag']}` of the loops in scope ({scope}); "
          f"matched acceptance: each stratum's share accepted by the reference gate, ties at the threshold accepted "
          f"fractionally.",
          "- Each comparison is per edit against the logged parent (PLAN §10's offline approximation); it does not "
          "show what a gated loop would have done.", ""]
    for name, st in summary["strata"].items():
        L += [f"## {name}", "",
              f"{st['n_resolved']} edits with resolved labels ({st['n_unresolved']} unresolved), "
              f"{st.get('n_loops', 0)} loops, {st.get('n_cells', 'n/a')} (instance, draw) cells, "
              f"{st.get('n_instances', 0)} instances; share with dT > delta "
              f"{_f(st.get('positive_share'))}.", "",
              "| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | "
              "Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |",
              "|---|---:|---|---:|---|---|---|---:|---:|---|"]
        for g, e in st["gates"].items():
            if not e.get("n_edits"):
                L.append(f"| {g} | 0 | | | | | | | | |")
                continue
            cost = e["cost"]
            L.append(f"| {g}{' (subset)' if e['edit_set'] == 'subset' else ''} | {e['n_edits']} | {_ci(e, 'auc')} | "
                     f"{_f(e.get('matched_rate'))} | {_ci(e, 'matched_fpr')} | {_ci(e, 'matched_dfpr')} | "
                     f"{_ci(e, 'matched_gain')} | {_f(e.get('native_rate'))} | {_f(e.get('native_fpr'))} | "
                     f"{_f(cost['extra_fits'], 1)} / {_f(cost['extra_llm_calls'], 1)} / {_f(cost['extra_usd'], 4)} |")
        L.append("")
        for name, p in st.get("pairs", {}).items():
            g1, g2 = p["gates"]
            if p.get("missing"):
                L.append(f"- Pair `{name}` (rows 3, 43): not evaluated; {', '.join(p['missing'])} not computed.")
            elif not p.get("n_edits"):
                L.append(f"- Pair `{name}` (rows 3, 43): no edit carries both gates.")
            else:
                pg = p["per_gate"]
                c = p.get("auc_diff_ci")
                diff = _f(p.get("auc_diff")) + (f" [{_f(c['lo'])}, {_f(c['hi'])}]" if c and c.get("lo") is not None
                                                 else "")
                L.append(f"- Pair `{name}` on the {p['n_edits']} edits ({p['n_loops']} loops) that carry both (rows "
                         f"3, 43): AUC {g1} {_ci(pg[g1], 'auc')}, {g2} {_ci(pg[g2], 'auc')}; difference {diff}.")
        if st.get("pairs"):
            L.append("")
    L += ["## Not frozen", "", "Every rule parameter below, with its default, its source and what was decided (PREREG "
          "draft §7, §14; the freeze list approved 2026-10-15).", "",
          "| Setting | Default | Source | Open |", "|---|---|---|---|"]
    for u in meta["unfrozen"]:
        L.append(f"| `{u['setting']}` | `{json.dumps(u['default'])}` | {u['source']} | {u['open']} |")
    return LF.join(L) + LF


def write(out: Path, summary: dict, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(_committed(summary), indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(json.dumps(_committed(meta), indent=1) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(_committed(summary), _committed(meta)), encoding="utf-8", newline=LF)


def run(run_id: str, *, synthetic: bool, input_runs: Sequence[str] = (), prereg_version: str | None = None,
        raw_root: Path = RAW_ROOT, gate_results: Sequence[Path] = (), out: Path | None = None,
        exploratory: bool = False, settings: EvalSettings = EvalSettings(),
        gate_settings: GateSettings = GateSettings(), prereg_path: Path = PREREG_PATH,
        check_git: bool = True, replicates_dir: Path | None = None) -> tuple[dict, dict]:
    """One evaluation; with ``replicates_dir``, its bootstrap replicates are exported there too (``Replicates``,
    ``write_replicates``; the folder must not hold an export yet), and the meta records the files' sha256."""
    started = datetime.now(timezone.utc).isoformat()
    report: dict = {}
    if replicates_dir is not None:
        if settings.bootstrap < 1:
            raise EvalRefused("--replicates needs bootstrap >= 1")
        if (Path(replicates_dir) / "replicates.json").exists() or (Path(replicates_dir) / "replicates.npz").exists():
            raise EvalRefused(f"{replicates_dir} already holds replicates; choose a new run id or --replicates-dir")
    if synthetic:
        if input_runs or gate_results:
            raise EvalRefused("--synthetic reads no loop run and no gate results")
        loops: Iterable[LoopInput] = synthetic_loops()
        guard = {"prereg_version": None, "prereg_sha256": None}
    else:
        if not input_runs:
            raise EvalRefused("name at least one --input-run (or --synthetic)")
        loops = load_loops(input_runs, raw_root, prereg_version=prereg_version, prereg_path=prereg_path,
                           check_git=check_git, settings=settings, gate_settings=gate_settings,
                           exploratory=exploratory, report=report)
        guard = None
    tab = build_table(loops, gate_settings, read_results(gate_results))
    if guard is None:
        guard = report["prereg"]
    per_cell = max_loops_per_cell_and_n(tab)
    if per_cell > 1 and not exploratory:  # the joint draw's unit holds one loop per n (inference.one_loop_per_cell)
        raise EvalRefused(f"a (instance, draw) cell holds {per_cell} loops at one n; pass --exploratory to evaluate "
                          f"such loops together")
    if replicates_dir is None:
        summary, written = evaluate(tab, settings), None
    else:
        summary, rep = evaluate_replicates(tab, settings, exploratory=exploratory)
        rep.index.update(run_id=run_id, synthetic=synthetic, exploratory=exploratory, input_runs=list(input_runs),
                         loop_namespaces=["synthetic"] if synthetic else sorted(report["namespaces"]), **guard)
        written = write_replicates(Path(replicates_dir), rep)
    meta = {"experiment": "gates", "run_id": run_id, "generated_by": "gates/evaluate.py", "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "git": _git_info(), **guard,
            "synthetic": synthetic, "exploratory": exploratory, "input_runs": list(input_runs),
            "raw_root": None if synthetic else str(raw_root), "gate_results": [str(p) for p in gate_results],
            "gate_results_sha256": {str(p): _sha_file(p) for p in gate_results},
            "code_sha256": {f"gates/{p.name}": _sha_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "settings": settings.to_json(), "gate_settings": gate_settings.to_json(),
            "bootstrap_seed": bootstrap_seed(settings)["string"], "resampling": RESAMPLING,
            "replicates": written,
            "loops": {k: v for k, v in report.items() if k != "prereg"}, "unfrozen": unfrozen()}
    if out is not None:
        write(out, summary, meta)
    return summary, meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id")
    ap.add_argument("--synthetic", action="store_true", help="evaluate generated edits (no records are read)")
    ap.add_argument("--structure", action="store_true", help="counts of edits and fields only (no scores)")
    ap.add_argument("--input-run", action="append", default=[], help="a loop run id (repeatable)")
    ap.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--gate-results", action="append", type=Path, default=[], help="JSONL of external gates")
    ap.add_argument("--exploratory", action="store_true", help="allow pooling namespaces (labelled exploratory)")
    ap.add_argument("--bootstrap", type=int, default=None,
                    help=f"replicates (default {EvalSettings.bootstrap}; --primary: {EvalSettings.primary_bootstrap})")
    ap.add_argument("--primary", action="store_true",
                    help="resample primary_bootstrap times (row 2 (ii): 20,000), for the primary contrasts")
    ap.add_argument("--seed-namespace", choices=tuple(SEED_NAMESPACES), default=EvalSettings.seed_namespace,
                    help="'scm' (Bottomless) or 'real' (Bottomless-real): the bootstrap's seed string")
    ap.add_argument("--replicates", action="store_true",
                    help="also export the bootstrap replicates (results/raw/gates-eval/<run_id>/ by default)")
    ap.add_argument("--replicates-dir", type=Path, default=None)
    ap.add_argument("--edit-flag", choices=EDIT_FLAGS, default=EDIT_FLAG,
                    help="the edit set: 'accepted' (primary) or 'would_accept' (the sensitivity analysis)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        if a.structure:
            if len(a.input_run) != 1 or a.synthetic:
                raise EvalRefused("--structure takes exactly one --input-run")
            res = structure(a.input_run[0], a.raw_root)
            text = json.dumps(res, indent=1) + LF
            if a.out is not None:
                Path(a.out).write_text(text, encoding="utf-8", newline=LF)
            sys.stdout.write(text)
            return 0
        if not a.run_id:
            raise EvalRefused("--run-id is required")
        if a.primary and a.bootstrap is not None:
            raise EvalRefused("--primary sets the replicates (primary_bootstrap); do not pass --bootstrap with it")
        if a.replicates_dir is not None and not a.replicates:
            raise EvalRefused("--replicates-dir goes with --replicates")
        out = a.out if a.out is not None else OUT_ROOT / a.run_id
        if (out / "summary.json").exists():
            raise EvalRefused(f"{out} already holds a summary; choose a new run id or --out")
        base = EvalSettings(edit_flag=a.edit_flag, seed_namespace=a.seed_namespace)
        B = base.primary_bootstrap if a.primary else (base.bootstrap if a.bootstrap is None else a.bootstrap)
        rdir = (a.replicates_dir or REPLICATES_ROOT / a.run_id) if a.replicates else None
        run(a.run_id, synthetic=a.synthetic, input_runs=a.input_run, prereg_version=a.prereg_version,
            raw_root=a.raw_root, gate_results=a.gate_results, out=out, exploratory=a.exploratory,
            settings=EvalSettings(bootstrap=B, edit_flag=a.edit_flag, seed_namespace=a.seed_namespace),
            replicates_dir=rdir)
        sys.stdout.write(f"wrote {out}" + (f" and {rdir}" if rdir is not None else "") + LF)
        return 0
    except (PreregRefused, EvalRefused) as e:
        sys.stderr.write(f"refused: {e}{LF}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
