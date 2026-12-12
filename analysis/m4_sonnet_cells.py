"""M4 reading R1 (exploratory): the Sonnet 5.5 arm's shared cells, and its paired per-cell differences against luna
and GLM-5.3 (plan section 1, "What it reports"; decisions 2026-11-30 and 2026-11-30 (night), whose run ids are
``m4-sonnet-cells-20261130`` for this module and ``m4-sonnet-estimands-20261130`` for ``analysis.m4_estimands`` on the
filtered files).

    uv run python -m analysis.m4_sonnet_cells filter --run-id <id> --sonnet <loops.jsonl> [--sonnet ...]
        --luna <loops.jsonl> --glm <loops.jsonl> [--out DIR]
    uv run python -m analysis.m4_sonnet_cells paired --run-id <id> --sonnet <loops.jsonl> [--sonnet ...]
        --luna <loops.jsonl> --glm <loops.jsonl> [--K 10 --K 30 ...] [--B 2000] [--out DIR]
    uv run python -m analysis.m4_sonnet_cells decomp --run-id <id> --sonnet <loops.jsonl> [--sonnet ...]
        --luna <loops.jsonl> --glm <loops.jsonl> --sonnet-replay <replay_loops.jsonl> [--sonnet-replay ...]
        --luna-replay <replay_loops.jsonl> --glm-replay <replay_loops.jsonl> [--B 2000] [--out DIR]

Every output is labelled "Exploratory, not part of the pre-registered analysis, outside Holm and BH".

**What it reads.** loops.jsonl lines that ``analysis/loop_summary.py`` wrote (no raw record, no array, no Docker, key
or master seed), given per arm: ``--sonnet`` (the Sonnet runs' joint summary), ``--luna`` (the F1 grid's) and
``--glm`` (the GLM-5.3 block's). Every input must lie in the repository, be tracked by git and equal HEAD's blob
(``analysis.paper_numbers.require_committed``); otherwise the run is refused. Each file's path, sha256 and line count
are recorded. A loop in two lines (the same run id and loop id), a file given twice, a line from a loop_summary
sensitivity run (a ``sensitivity`` field) and a line that is not a loops.jsonl line are refused.

**The selection** (``select``) reads only these fields of a line: ``run_id`` and ``loop_id``; the arm's proposer
(``proposer_label``, ``model_requested``); the cell's design factors (``CELL_FIELDS``: ``harness.config``'s
``design_factors`` without the proposer: namespace, instance, draw, n, arm, disclosure, K); ``done``; and
``machine``. It never reads an outcome field (``SELECTION_FIELDS``; a test mutates every other field).
- **The arms.** A line belongs to an arm when its ``proposer_label`` is the arm's (``ARMS``: ``sonnet-medium``,
  ``luna-flex``, ``glm-low``); a line of another proposer in an arm's file is dropped and counted. A line with the
  arm's label and another ``model_requested`` is refused.
- **A cell** is the design-factor tuple ``CELL_FIELDS``. Two lines of one arm in one cell are refused ("a cell named
  twice").
- **Completed loops only** (the night entry's rule): a Sonnet line counts when its ``done`` is true, which loop.json
  sets for the exits ``done`` and ``truncated`` (the 150-attempt cap), so a truncated loop is a completed loop and its
  reads carry forward (``truncated_K_rule`` ``carry_forward``, PREREG.md section 9.4). A Sonnet loop outside the
  arm's planned cells (``INSTANCES`` x ``PLANNED``: the 60 cells of ``harness/configs/m4-sonnet-pilot.json`` and
  ``m4-sonnet-opt2.json``) is refused.
- **The unit rule** (decisions 2026-11-30 (night)): a unit is the six instances (``INSTANCES``) at one n and one draw.
  A unit is complete when each of its six cells has a completed Sonnet loop; the pilot's 2 loops (pool-004 and
  pool-013, n = 200, draw 0) belong to the n = 200, draw 0 unit like any other loop of it. The **balanced** set is
  every cell of the complete units: the comparison set. The **other** set is the completed loops of the incomplete
  units, reported separately. The planned cells with no completed Sonnet loop are named (loops.jsonl holds done loops
  only, so a started loop that did not finish and a loop never started both appear there).
- **Unfinished loops are not counted here.** ``loop_summary`` writes only done loops to loops.jsonl, so the count of
  Sonnet input lines not done (``sonnet_input_lines_not_done``) covers the input lines only and is 0 on loop_summary's
  files. The number of started loops that did not finish, which the night entry's rule says the readings report,
  comes from the Sonnet runs' loop_summary ``summary.json`` (their planned loops with ``done`` false) or their
  sessions, not from this module.
- **The other arms' lines** are those of the balanced and other cells. A cell of either set where luna or GLM-5.3 has
  no completed loop is refused ("a missing cell"), as is a cell whose three loops ran on more than one ``machine``
  ("mixed machines").
- **Mixed settings are flagged, never refused** (PREREG.md:1212): per cell, the fields of ``FLAG_FIELDS`` (the
  headroom rule, the science hash, the template, PREREG version and the other settings a loop line carries) whose
  values differ between Sonnet's loop and the other arm's; per arm, the fields with more than one value (the
  instance card's hash left out there, since it differs between instances by design).

**filter** writes, to ``--out`` (default ``results/m4-sonnet-cells/<run id>/filter``): ``balanced-<arm>.jsonl`` and
``other-<arm>.jsonl`` for the three arms (each line an input line, unchanged, in input order; an empty set gives an
empty file), and ``meta.json`` (the inputs' paths and sha256s, the selection: units, cells, loop ids, flags, counts;
the written files' sha256s; git state). ``analysis.m4_estimands --exploratory`` reads the per-arm files unchanged.

**paired** makes the same selection from the same inputs (so it needs no earlier output) and writes, to ``--out``
(default ``results/m4-sonnet-cells/<run id>/paired``), ``summary.json`` (format ``bottomless-m4-sonnet-paired-v1``),
``summary.md`` and ``meta.json``. For each set (balanced, other), comparison (Sonnet - luna, Sonnet - GLM-5.3), n, read
K (default ``analysis.m4_estimands.K_READS``, each loop up to its own K) and subset (``SUBSETS``, as m4_estimands):
- the per-loop estimand inputs are ``analysis.m4_estimands``' own, from ``inference.reads`` at K and the line's read at
  K: ``O_SU`` (E1), ``tgain_SU`` (E2), ``vgain_SU``; for E4, ``n_accepted_false`` and ``n_accepted`` -
  ``n_accepted_unresolved``; for E3, ``tgain`` and ``T_0`` - the ``ref``'s ``R_ref`` (host) or ``R_ref_sandbox``
  (sandbox), over cells whose reference pair is "ok" on both sides and neither own denominator is 0;
- **E1, E2, vgain:** per cell, Sonnet's value minus the other arm's; their mean over cells with
  ``inference.paired`` (row 84's pairing: the two-stage bootstrap over cells, instances then cells within each drawn
  instance);
- **E4, E3:** Sonnet's ratio of sums minus the other arm's, over the same cells, both ratios computed on the same
  cell multiplicities (``inference.weights`` with cells as units, ``inference._ratio``); a replicate where either
  denominator is 0 is undefined, dropped and counted (m4_estimands' rule for its ratios);
- the seed string of every value is ``20261016/inference/paired/<value>/1.0/m4-sonnet-cells/<set>/n<n>/K<K>``
  (``inference.paired``'s stream layout). It leaves out the comparison and the subset, so Sonnet - luna and
  Sonnet - GLM-5.3 on the same cells draw the same cells in every replicate: the arms are resampled jointly by cell.
  B = 2,000 by default (``inference.BOOTSTRAP``);
- each value: ``{point, ci95, se, B, undefined, loops (cells), seed_string, point_a, point_b}``, the equal-tailed
  percentile 95% interval and the SD (ddof 1) of the defined replicates, none on fewer than 2 cells
  (``analysis.m4_estimands.estimate``). Descriptive only: no p-value is computed and no claim is judged;
- the ``all`` rows list each cell's inputs on both sides; the other subsets list the cells they leave out;
- ``point_a`` and ``point_b`` (each arm's own value) are on the paired cells only (for E3, the cells where both sides'
  reference pair is "ok"; in ``no_truncated_loops``, without a cell where either loop is truncated), so they can differ
  from the per-arm rows ``analysis.m4_estimands`` writes from the filtered files (run
  ``m4-sonnet-estimands-20261130``), which use each arm's own loops; summary.md says so.

**decomp** (the researcher's yes of 2026-12-02: the plan's per-arm "logged-replay decomposition O_K, S_K and A_K" and
"Operations: cost per loop, failure share and cut replies", on the shared cells only) makes the same selection from the
same loops.jsonl inputs and also reads each arm's ``replay_loops.jsonl`` (``analysis/loop_replay.py``'s per-loop
output): ``--sonnet-replay`` (the Sonnet runs' joint replay), ``--luna-replay`` and ``--glm-replay``, committed as the
loops files are, each with its path, sha256 and line count recorded. It writes, to ``--out`` (default
``results/m4-sonnet-cells/<run id>/decomp``), ``summary.json`` (format ``bottomless-m4-sonnet-decomp-v1``),
``summary.md`` and ``meta.json``.
- **The replay lines of the selected cells** (``match_replays``, which reads only ``REPLAY_SELECTION_FIELDS``: run id,
  loop id, ``proposer_label`` and the cell's design factors; a test mutates every other field). A replay line belongs to
  an arm by its ``proposer_label``; other proposers' lines are dropped and counted. Every loop the selection kept
  (either set) must have its replay line, joined on the loop's run id and loop id ("a missing cell in <arm>'s replay"
  otherwise), and the design factors that line carries (``REPLAY_CARRIED``: instance, draw, n, arm, K) must equal its
  loops.jsonl line's. A replay line carries no namespace or disclosure: the cell's are its loops.jsonl line's, and the
  kept line is given that line's namespace, as ``m4_decomposition.read_replay`` gives it replay.json's; no disclosure is
  added, so the arm label names the experiment, as in m4_decomposition's own runs. Refused: an arm's replay line whose
  loop its loops.jsonl files do not hold, with the design factors of a selected cell ("a cell named twice"); a Sonnet
  replay line outside the arm's planned cells, or one whose loop the ``--sonnet`` files do not hold (the replay and the
  loop summary must be of the same loops); a loop in two replay lines; a file given twice; a line that is not a replay
  line (no ``reads`` by candidate set); B below 2. luna's and GLM-5.3's other replay lines are dropped and counted.
- **Each arm's decomposition** (``decomposition``): ``analysis.m4_decomposition.boot_report``, unchanged, on each set's
  and arm's kept replay lines (one call per set and arm), candidate set ``valid`` only (decisions 2026-11-29), B = 2,000
  by default: per arm label (``m4_decomposition.arm_label``), n, pooled over n (``n_val`` "all") and read K (the loops'
  nested reads: K = 10, 30 and 100), O_K, O_K_common, S_K, A_K, O'_K and A'_K in SU, each the mean over loops with
  m4_decomposition's two-stage bootstrap (instances, then loops, one loop per cell here; pooled over n, instances then
  (namespace, instance, draw) cells), SE and percentile 95% interval, in each subset (all, no_truncated_loops,
  no_truncated_reads). The seed strings are m4_decomposition's own (``20261016/m4-decomp/<arm label>/n<n>/K<K>/
  <quantity>``), as ``analysis.m4_estimands``' are its own on the filtered files. ``m4_decomposition.read_replay`` is
  not called (it reads a whole replay folder with its replay.json; the lines here are filtered first). boot_report's H5
  readings (S_K - A_K, the adaptive share) are not written: the fixed reading names O_K, S_K and A_K. Refused: an
  arm's kept lines with more than one arm label (its rows would split), or without the ``valid`` candidate set, the
  ``experiment`` field the arm label reads or the loop's ``truncated`` flag (true or false); a ``valid`` read without
  an integer ``K``, a ``truncated`` flag or an ``incumbent`` (``loop_replay._reads`` reads them); and any other error
  boot_report raises on the kept lines (a quantity that is not a number, say), named in the refusal.
- **Each arm's operations** (``ops_rows``; per set, arm and n, and pooled over n), from the kept loops.jsonl lines'
  own fields (``analysis/loop_summary.py``'s ``loop_row``), as ``loop_summary._ops_row`` computes them: cost per loop,
  the mean (and SE) over loops of ``cost_usd_billed_est`` and of ``cost_usd_list`` (the run ledger's calls of the loop);
  the failure share, Σ (``failures.attempts`` - ``failures.valid``) / Σ ``failures.attempts``; the cut-reply share,
  Σ ``failures.cut_replies`` / Σ ``failures.replies``, with Σ cut replies / Σ attempts beside it. A field that a line
  lacks or holds as null makes that number "not available" for its row (``not_available`` counts the lines); it is
  never computed from another source. Descriptive only.

Only the selected cells enter any number: luna's and GLM-5.3's lines outside them are dropped at the selection, so no
full-grid figure of theirs is written.

**The console** gets fixed lines only: counts and each written file with its sha256, never an estimate. A refusal
prints ``refused: <reason>`` to stderr, exits 2 and writes nothing; an existing ``--out`` is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import m4_decomposition as m4d
from analysis import m4_estimands as m4e
from analysis import paper_numbers as pn
from bottomless.seeds import REPO_ROOT

MODULE = "analysis.m4_sonnet_cells"
FILTER_FORMAT = "bottomless-m4-sonnet-cells-filter-v1"
PAIRED_FORMAT = "bottomless-m4-sonnet-paired-v1"
OUT_DIR = ("results", "m4-sonnet-cells")  # under the repository root
LABEL = "Exploratory, not part of the pre-registered analysis, outside Holm and BH"
LF = "\n"
RUN_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")

# The arms (decisions 2026-11-30: the Sonnet arm at effort medium, label sonnet-medium; luna's F1 grid; GLM-5.3's block)
ARMS = {"sonnet": {"proposer_label": "sonnet-medium", "model_requested": "claude-sonnet-5-5"},
        "luna": {"proposer_label": "luna-flex", "model_requested": "gpt-6-luna"},
        "glm": {"proposer_label": "glm-low", "model_requested": "zai-org/GLM-5.3"}}
ARM_NAMES = {"sonnet": "Sonnet 5.5", "luna": "gpt-6-luna", "glm": "GLM-5.3"}
OTHERS = ("luna", "glm")
# harness.config.LoopSpec.design_factors without the proposer fields
CELL_FIELDS = ("namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K")
# The unit rule's six instances, in the night entry's unit order, and the arm's planned cells (option 2: the 60 cells of
# harness/configs/m4-sonnet-pilot.json and m4-sonnet-opt2.json; a test checks both against those configs)
INSTANCES = ("pool-002", "pool-004", "pool-006", "pool-013", "pool-029", "pool-035")
PLANNED = {"namespace": "main", "arm": "F1", "disclosure": "D1", "K": 100, "n_val": (200, 2000),
           "draws": (0, 1, 2, 3, 4)}
SETS = ("balanced", "other")
# Every field the selection reads (module docstring); nothing else of a line decides which lines are kept
SELECTION_FIELDS = ("run_id", "loop_id", "proposer_label", "model_requested", *CELL_FIELDS, "done", "machine",
                    "sensitivity")
# Settings compared between the arms' loops of a cell: a difference is flagged, never refused (PREREG.md:1212)
FLAG_FIELDS = ("machine_time_factor", "accept_predict_headroom", "science_hash", "template_version",
               "prereg_version", "setting_id", "history_window", "accept_precision", "feedback_digits", "counting",
               "truncated_K_rule", "max_attempts", "full_scoring", "prefix_rows", "shadow_R", "eval_mode",
               "max_tokens", "card_hash", "image_id", "limits", "host_packages")
PER_INSTANCE_FIELDS = ("card_hash",)  # differs between instances by design: compared across the arms of a cell only
SUBSETS = m4e.SUBSETS  # ("all", "no_truncated_loops", "no_truncated_reads")
K_READS = m4e.K_READS
B_DEFAULT = inf.BOOTSTRAP  # 2,000 (PREREG.md:717)
SEED_PART = "m4-sonnet-cells"
ESTIMANDS_RUN_ID = "m4-sonnet-estimands-20261130"  # analysis.m4_estimands on the filtered files (2026-11-30 (night))
NOT_DONE_NOTE = ("loops.jsonl holds done loops only (analysis/loop_summary.py), so this counts the input lines only; "
                 "the number of started Sonnet loops that did not finish comes from the Sonnet runs' loop_summary "
                 "summary.json (planned loops with done false) or their sessions, not from this module")
PER_ARM_NOTE = ("The per-arm values in parentheses are on the paired cells only (for E3, the cells where both sides' "
                "reference pair is 'ok'; in no_truncated_loops, without a cell where either loop is truncated), so "
                "they can differ from the per-arm rows of analysis.m4_estimands on the filtered files (run "
                f"`{ESTIMANDS_RUN_ID}`), which use each arm's own loops.")
MEAN_VALUES = m4e.MEAN_VALUES  # {"E1_SU": "O_SU", "E2_SU": "tgain_SU", "vgain_SU": "vgain_SU"}
REF_KEYS = m4e.REF_KEYS  # {"E3_host": "R_ref", "E3_sandbox": "R_ref_sandbox"}
VALUES = ("E1_SU", "E2_SU", "vgain_SU", "E4_fpr", "E3_host", "E3_sandbox")
FILTER_OUTPUTS = tuple(f"{s}-{a}.jsonl" for s in SETS for a in ARMS) + ("meta.json",)
PAIRED_OUTPUTS = ("summary.json", "summary.md", "meta.json")
# decomp: each arm's decomposition and operations on the shared cells (the researcher's yes of 2026-12-02)
DECOMP_FORMAT = "bottomless-m4-sonnet-decomp-v1"
DECOMP_OUTPUTS = ("summary.json", "summary.md", "meta.json")
CANDIDATES = "valid"  # the decomposition and tailoring readings stay on the valid candidates (decisions 2026-11-29)
REPLAY_CARRIED = ("instance_id", "draw", "n_val", "arm", "K")  # the CELL_FIELDS a loop_replay line carries
# Every field match_replays reads of a replay line (namespace and disclosure only if a line carries them)
REPLAY_SELECTION_FIELDS = ("run_id", "loop_id", "proposer_label", *CELL_FIELDS)
INT_FIELDS = ("draw", "n_val", "K")
NOT_AVAILABLE = "not available"
OPS_COSTS = {"cost_usd_billed_est": "billed_est", "cost_usd_list": "list"}  # loops.jsonl field -> row suffix
OPS_FAILURES = ("attempts", "valid", "replies", "cut_replies")  # loops.jsonl failures.<field>
B_DECOMP_MIN = 2  # as m4_decomposition's CLI
DECOMP_STATISTICS = {
    "replay_lines": "each loop the selection kept (balanced or other set) joined to its replay_loops.jsonl line on run "
                    "id and loop id; the design factors the replay line carries (instance, draw, n, arm, K) equal its "
                    "loops.jsonl line's, and its namespace (which a replay line does not carry) is that line's, as "
                    "m4_decomposition.read_replay gives it from replay.json",
    "decomposition": "analysis.m4_decomposition.boot_report, unchanged, on one set's and one arm's kept replay lines "
                     "(candidate set 'valid'): per arm label (<arm>/<experiment>/K<loop K>/<proposer label>), n (and "
                     "pooled over n, n_val 'all') and read K, the mean over loops of O_K_SU, O_K_common_SU, S_K_SU, "
                     "A_K_SU, Op_K_SU and Ap_K_SU (loop_replay's per-loop values in SU; A_K = O_K_common - S_K), a "
                     "loop with a null value left out of that quantity; m4_decomposition's two-stage bootstrap: "
                     "instances with replacement, then loops (per n; each kept loop is one cell here) or (namespace, "
                     "instance, draw) cells (pooled over n) within each drawn instance; replicate inference._wmean; SE "
                     "the SD of the defined replicates (vprime_placebo.boot_se), the equal-tailed percentile 95% "
                     "interval; both null on fewer than 2 units or replicates that do not vary. Descriptive only: no "
                     "p-value is computed and no claim is judged",
    "seeds": "seed 20261016, m4_decomposition's parts ('m4-decomp', arm label, 'n<n>' or 'nall', 'K<K>', quantity): "
             "seed string 20261016/m4-decomp/<arm label>/n<n>/K<K>/<quantity> (each row's seed_strings). They are "
             "m4_decomposition's own, as analysis.m4_estimands' are its own on the filtered files, so they name "
             "neither this reading nor the set: the balanced and other rows of one arm label, n and K draw from the "
             "same stream, each on its own loops",
    "subsets": "all: truncated loops carried forward; no_truncated_loops: without every read of a truncated loop; "
               "no_truncated_reads: without the reads above K_reached (loop_replay._reads, PREREG.md section 9.4)",
    "not_written": "boot_report's H5 readings (S_K - A_K at K <= 30, the adaptive share) are computed by it but not "
                   "written: the fixed reading names O_K, S_K and A_K",
    "operations": "per set, arm and n (and pooled over n), from the kept loops.jsonl lines (loop_summary.loop_row), "
                  "as loop_summary._ops_row computes them: cost per loop, the mean (and SE, loop_summary.mean_se) over "
                  "loops of cost_usd_billed_est and of cost_usd_list (loop_summary.ledger_costs: the run ledger's "
                  "calls of the loop, billed estimate and list price; USD); failure share = sum of (failures.attempts "
                  "- failures.valid) / sum of failures.attempts (_ops_row's failure_rate); cut-reply share = sum of "
                  "failures.cut_replies / sum of failures.replies (_ops_row's truncated_reply_rate: cut replies over "
                  "the attempts with a reply), and beside it sum of cut_replies / sum of attempts (the attempts are "
                  "the denominator of the M3 bars' cut-reply share, which analysis/m3_ops.py counts from the records' "
                  "finish_reason). A field a line lacks or holds as null makes that number 'not available' for its "
                  "row (not_available: the lines without it); it is never computed from another source. Descriptive",
}

STATISTICS = {
    "pairing": "the cells of the selection's set (balanced or other) at one n; per cell, Sonnet's loop and the other "
               "arm's loop; a cell where one side has no read at K (inference.reads) is left out and counted "
               "(only_a, only_b)",
    "E1_SU": "per cell, Sonnet's O_SU minus the other arm's (inference.reads, as analysis/m4_estimands.py's E1_SU); "
             "the mean over cells with inference.paired",
    "E2_SU": "per cell, Sonnet's tgain_SU minus the other arm's (as m4_estimands' E2_SU); the mean over cells with "
             "inference.paired",
    "vgain_SU": "per cell, Sonnet's vgain_SU minus the other arm's (as m4_estimands' vgain_SU); the mean over cells "
                "with inference.paired",
    "E4_fpr": "Sonnet's sum of n_accepted_false / sum of (n_accepted - n_accepted_unresolved) minus the other arm's, "
              "over the same cells (each line's read at K, as m4_estimands' E4_fpr); both ratios on the same cell "
              "multiplicities; a replicate where either denominator is 0 is undefined, dropped and counted",
    "E3_host": "Sonnet's sum of (T_0 - T_K) / sum of (T_0 - R_ref) minus the other arm's (host R_ref, as m4_estimands' "
               "E3_host), over the cells where both arms' reference pair is 'ok' and neither own denominator is 0 "
               "(counted: no_ok_ref, zero_denominator); same replicate rule as E4_fpr",
    "E3_sandbox": "as E3_host with the sandbox R_ref (R_ref_sandbox), over the cells where both 'ok' pairs record one",
    "bootstrap": "two-stage cluster bootstrap over cells (inference.paired's: instances with replacement, then cells "
                 "within each drawn instance; analysis/loop_summary.cluster_indices); seed 20261016, one stream per "
                 "value, set, n and K: 20261016/inference/paired/<value>/1.0/m4-sonnet-cells/<set>/n<n>/K<K>. The "
                 "stream leaves out the comparison and the subset, so both comparisons on the same cells draw the "
                 "same cells: the arms are resampled jointly by cell",
    "interval": "equal-tailed percentile 95% interval (inference.Boot.interval, np.quantile linear); SE the SD "
                "(ddof 1) of the defined replicates; no SE or interval on fewer than 2 cells. Descriptive only: no "
                "p-value is computed and no claim is judged",
    "subsets": "all: truncated loops carried forward (their reads above K_reached use the final incumbent); "
               "no_truncated_loops: without every cell where either arm's loop is truncated; no_truncated_reads: "
               "without the reads flagged truncated, on either side (PREREG.md section 9.4)",
}

DOES_NOT_SHOW = (
    "It is not a confirmatory reading: the arm was added after the confirmatory results were read, and it is outside "
    "Holm and BH. Its loops have no power for a contrast; the intervals describe, they decide nothing.",
    "It covers one model at one effort, one token limit and one prompt: model, vendor, tokenizer and effort scale "
    "change together, so it does not show what a stronger proposer does.",
    "Sonnet ran 2 loops in flight (1 in the last sessions, once pairs no longer fit) against GLM-5.3's 8 and "
    "luna's 24, so failures and acceptances are not load-matched; luna's grid ran on earlier code (another science "
    "hash and PREREG version), flagged per cell.",
    "Only the cells selected enter these numbers; luna's and GLM-5.3's full-grid figures are elsewhere and are not "
    "comparable with these.",
    "The decomposition (O_K, S_K, A_K) and gate readings are not here.",
)
DECOMP_DOES_NOT_SHOW = (
    DOES_NOT_SHOW[0],
    "A_K is loop adaptivity, not the proposer's own tailoring: a non-reading edit chain shows A > 0 through the "
    "greedy ratchet (analysis/m4_decomposition.py); the tailoring contrast against C5 is not made here.",
    "The replay re-runs the acceptance rule on the logged candidates; it cannot say what a proposer would have "
    "proposed after a different decision. Only the valid candidates enter (decisions 2026-11-29): the readings with "
    "scored failures included are not here.",
    DOES_NOT_SHOW[2],
    "Cost per loop comes from each run's ledger, at its provider's prices and tier on the run's dates; it does not "
    "measure a proposer's efficiency.",
    DOES_NOT_SHOW[3],
    "Gate readings are not here.",
)


class Refused(ValueError):
    """The inputs cannot be read as asked (module docstring); the message is one line for stderr."""


# paths, hashes, git ---------------------------------------------------------------------------------------------------
def _root() -> Path:
    return Path(REPO_ROOT)


def _inside(p: Path, root: Path) -> str | None:
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def _rel(p: Path, root: Path) -> str:
    """A path as written: relative to the repository root, or only its name outside it (never a home path)."""
    r = _inside(p, root)
    return r if r is not None else Path(p).name


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _command(argv: list[str], root: Path) -> str:
    def one(x: str) -> str:
        return _rel(Path(x), root) if Path(x).is_absolute() else x
    return f"uv run python -m {MODULE} " + " ".join(one(x) for x in argv)


def require_committed(files: dict[str, bytes], root: Path) -> None:
    """Every input is tracked by git and the bytes read are HEAD's blob (``paper_numbers.require_committed``)."""
    try:
        pn.require_committed(root, files)
    except pn.Refused as e:
        raise Refused(f"an input is not committed: {e}") from None


def git_state(root: Path) -> dict:
    try:
        return pn.git_state(root)
    except pn.Refused as e:
        raise Refused(f"the git state cannot be read: {e}") from None


def seed_string(value: str, parts: tuple) -> str:
    """The seed string of ``inference.weights(..., "paired", value, 1.0, *parts)``, as ``inference.paired`` uses it."""
    return "/".join([str(ls.SEED), "inference", "paired", str(value), "1.0", *map(str, parts)])


# reading ------------------------------------------------------------------------------------------------------------
class Line:
    """One input line: its parsed fields, its text as read, and where it came from."""

    __slots__ = ("arm", "data", "text", "order")

    def __init__(self, arm: str, data: dict, text: str, order: tuple[int, int]):
        self.arm, self.data, self.text, self.order = arm, data, text, order

    @property
    def loop(self) -> str:
        return f"{self.data['run_id']}/{self.data['loop_id']}"


def _read_file(p: Path, root: Path, files: dict[str, bytes], what: str) -> tuple[str, bytes, list[str]]:
    """One input file's repository-relative path, bytes and text lines; its bytes go into ``files`` (every input's,
    by path, for the git check). Refused: a file outside the repository or given twice, a missing file, not UTF-8."""
    rel = _inside(p, root)
    if rel is None:
        raise Refused(f"{Path(p).name} is not in the repository (inputs must be committed files)")
    if rel in files:
        raise Refused(f"{rel} is given twice")
    if not Path(p).is_file():
        raise Refused(f"no {what} file {rel}")
    raw = Path(p).read_bytes()
    files[rel] = raw
    try:
        return rel, raw, raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise Refused(f"{rel} is not UTF-8 text") from None


def _json_line(text: str, rel: str, i: int):
    try:
        return json.loads(text)
    except ValueError:
        raise Refused(f"{rel} line {i + 1} is not JSON") from None


def read_inputs(paths: dict[str, list[Path]], root: Path) -> tuple[dict[str, list[Line]], list[dict], dict]:
    """Every line of every arm's files (``paths``: arm -> files), each file's record (arm, path, sha256, lines), and
    the bytes read by repository-relative path (for the git check). Refused: a file outside the repository or given
    twice, a missing file, a line that is not JSON or not a loops.jsonl line, a sensitivity line, a loop in two
    lines."""
    lines: dict[str, list[Line]] = {a: [] for a in ARMS}
    inputs, files, seen = [], {}, {}
    order = 0
    for arm in ARMS:
        for p in paths.get(arm) or []:
            rel, raw, texts = _read_file(p, root, files, "loops")
            n = 0
            for i, text in enumerate(texts):
                if not text.strip():
                    continue
                r = _json_line(text, rel, i)
                if not isinstance(r, dict) or not all(k in r for k in ("run_id", "loop_id", "proposer_label")):
                    raise Refused(f"{rel} line {i + 1} is not a loops.jsonl line (no run_id, loop_id or "
                                  "proposer_label)")
                if r.get("sensitivity") is not None:
                    raise Refused(f"{rel} line {i + 1} comes from a loop_summary sensitivity run (loops left out); "
                                  "pass the full loops.jsonl")
                key = (r["run_id"], r["loop_id"])
                if key in seen:
                    raise Refused(f"loop {key[0]}/{key[1]} is in two lines ({seen[key]} and {rel})")
                seen[key] = rel
                lines[arm].append(Line(arm, r, text, (order, i)))
                n += 1
            inputs.append({"arm": arm, "path": rel, "sha256": _sha(raw), "lines": n})
            order += 1
    return lines, inputs, files


# the selection ------------------------------------------------------------------------------------------------------
def cell_of(d: dict, where: str) -> tuple:
    try:
        return (str(d["namespace"]), str(d["instance_id"]), int(d["draw"]), int(d["n_val"]), str(d["arm"]),
                str(d["disclosure"]), int(d["K"]))
    except (KeyError, TypeError, ValueError):
        raise Refused(f"{where} lacks a design factor of the cell ({', '.join(CELL_FIELDS)})") from None


def cell_dict(c: tuple) -> dict:
    return dict(zip(CELL_FIELDS, c))


def _cell_text(c: tuple) -> str:
    return f"{c[1]} draw {c[2]} n {c[3]} ({c[0]}, {c[4]}/{c[5]}/K{c[6]})"


def _order(c: tuple) -> tuple:
    """Units first (n, then draw), then the unit's instances in ``INSTANCES``' order."""
    return c[3], c[2], INSTANCES.index(c[1]) if c[1] in INSTANCES else len(INSTANCES), c[1], c


def planned_cells() -> list[tuple]:
    P = PLANNED
    return sorted(((P["namespace"], i, d, n, P["arm"], P["disclosure"], P["K"]) for n in P["n_val"]
                   for d in P["draws"] for i in INSTANCES), key=_order)


def _short(v) -> str:
    s = json.dumps(v, sort_keys=True, separators=(",", ":"))
    return s if len(s) <= 80 else "sha256:" + _sha(s.encode())[:16]


def _differ(a: dict, b: dict) -> list[str]:
    return [f for f in FLAG_FIELDS if _short(a.get(f)) != _short(b.get(f))]


def select(lines: dict[str, list[Line]]) -> dict:
    """The shared cells (module docstring), from the selection fields only."""
    by_arm: dict[str, dict[tuple, Line]] = {}
    dropped = {}
    for arm, want in ARMS.items():
        cells: dict[tuple, Line] = {}
        dropped[arm] = 0
        for ln in lines[arm]:
            d = ln.data
            if d.get("proposer_label") != want["proposer_label"]:
                dropped[arm] += 1
                continue
            if d.get("model_requested") != want["model_requested"]:
                raise Refused(f"loop {ln.loop} has {arm}'s label {want['proposer_label']!r} but model "
                              f"{d.get('model_requested')!r}, not {want['model_requested']!r}")
            c = cell_of(d, f"loop {ln.loop}")
            if "done" not in d or "machine" not in d:
                raise Refused(f"loop {ln.loop} has no done or machine field")
            if c in cells:
                raise Refused(f"a cell named twice: {ARM_NAMES[arm]} has loops {cells[c].loop} and {ln.loop} in "
                              f"{_cell_text(c)}")
            cells[c] = ln
        by_arm[arm] = cells
    sonnet = by_arm["sonnet"]
    completed = {c: ln for c, ln in sonnet.items() if ln.data.get("done") is True}
    # loops.jsonl holds done loops only, so on loop_summary's files this is empty (NOT_DONE_NOTE)
    not_done = sorted(ln.loop for c, ln in sonnet.items() if ln.data.get("done") is not True)
    if not completed:
        raise Refused("no completed Sonnet loop (proposer_label sonnet-medium, done) in the --sonnet files")
    planned = planned_cells()
    planned_set = set(planned)
    outside = sorted((c for c in completed if c not in planned_set), key=_order)
    if outside:
        raise Refused(f"{len(outside)} Sonnet loop(s) outside the arm's planned cells, e.g. "
                      f"{completed[outside[0]].loop} in {_cell_text(outside[0])}")
    units, balanced, other = [], [], []
    for n in PLANNED["n_val"]:
        for d in PLANNED["draws"]:
            unit = [c for c in planned if c[3] == n and c[2] == d]
            done_here = [c for c in unit if c in completed]
            complete = len(done_here) == len(INSTANCES)
            units.append({"n_val": n, "draw": d, "complete": complete, "completed": len(done_here),
                          "missing_instances": [c[1] for c in unit if c not in completed]})
            (balanced if complete else other).extend(done_here)
    sets = {"balanced": sorted(balanced, key=_order), "other": sorted(other, key=_order)}
    records: dict[str, list[dict]] = {}
    for st, cells in sets.items():
        records[st] = []
        for c in cells:
            row = {arm: by_arm[arm].get(c) for arm in ARMS}
            for arm in OTHERS:
                if row[arm] is None or row[arm].data.get("done") is not True:
                    raise Refused(f"a missing cell: {ARM_NAMES[arm]} has no completed loop in {_cell_text(c)}, "
                                  f"where Sonnet has {row['sonnet'].loop}")
            machines = {arm: str(row[arm].data.get("machine")) for arm in ARMS}
            if len(set(machines.values())) > 1:
                raise Refused(f"a cell with mixed machines: {_cell_text(c)} ran on "
                              + ", ".join(f"{ARM_NAMES[a]} {m}" for a, m in machines.items()))
            records[st].append({**cell_dict(c), "machine": machines["sonnet"],
                                "loops": {arm: row[arm].loop for arm in ARMS},
                                "mixed_settings": {arm: _differ(row["sonnet"].data, row[arm].data)
                                                   for arm in OTHERS}})
    chosen = {st: {arm: sorted((by_arm[arm][c] for c in cells), key=lambda ln: ln.order) for arm in ARMS}
              for st, cells in sets.items()}
    used = [ln for st in SETS for arm in ARMS for ln in chosen[st][arm]]
    # an instance's card differs from another's by design: card_hash is compared within a cell only
    settings = {arm: {f: sorted({_short(ln.data.get(f)) for ln in used if ln.arm == arm}) for f in FLAG_FIELDS
                      if f not in PER_INSTANCE_FIELDS} for arm in ARMS}
    mixed_cells = {arm: dict(sorted(Counter(f for st in SETS for r in records[st]
                                            for f in r["mixed_settings"][arm]).items())) for arm in OTHERS}
    counts = {"input_lines": {arm: len(lines[arm]) for arm in ARMS},
              "other_proposer_lines_dropped": dropped,
              "arm_lines": {arm: len(by_arm[arm]) for arm in ARMS},
              "sonnet_completed": len(completed), "sonnet_input_lines_not_done": len(not_done),
              "planned_cells": len(planned), "planned_units": len(units),
              "complete_units": sum(u["complete"] for u in units),
              "balanced_cells": len(sets["balanced"]), "other_cells": len(sets["other"]),
              "planned_without_completed": len(planned) - len(completed),
              "kept_lines": {st: {arm: len(chosen[st][arm]) for arm in ARMS} for st in SETS},
              "cells_with_mixed_settings": {arm: sum(bool(r["mixed_settings"][arm]) for st in SETS
                                                     for r in records[st]) for arm in OTHERS}}
    return {"arms": ARMS, "cell_fields": list(CELL_FIELDS), "selection_fields": list(SELECTION_FIELDS),
            "flag_fields": list(FLAG_FIELDS), "instances": list(INSTANCES),
            "planned": {k: list(v) if isinstance(v, tuple) else v for k, v in PLANNED.items()},
            "unit_rule": "a unit is the six instances at one n and one draw; balanced: the cells of the units where "
                         "all six have a completed Sonnet loop (done: exit done or truncated); other: the completed "
                         "loops of the other units (decisions 2026-11-30 (night))",
            "units": units, "balanced": records["balanced"], "other": records["other"],
            "planned_without_completed": [{k: v for k, v in cell_dict(c).items()
                                           if k in ("instance_id", "draw", "n_val")}
                                          for c in planned if c not in completed],
            "sonnet_input_lines_not_done": not_done, "not_done_note": NOT_DONE_NOTE,
            "settings_by_arm": settings,
            "mixed_within_arm": {arm: [f for f, v in settings[arm].items() if len(v) > 1] for arm in ARMS},
            "mixed_settings_cells": mixed_cells, "counts": counts, "_lines": chosen}


def filtered_texts(sel: dict) -> dict[str, str]:
    """Each set's and arm's file: its lines' texts, unchanged, in input order."""
    return {f"{st}-{arm}.jsonl": "".join(ln.text + LF for ln in sel["_lines"][st][arm]) for st in SETS for arm in ARMS}


# paired differences -------------------------------------------------------------------------------------------------
def _ckey(r: dict) -> tuple:
    return str(r.get("namespace")), str(r["instance_id"]), int(r["draw"]), int(r["n_val"])


def _rorder(k: tuple) -> tuple:
    return k[3], k[2], INSTANCES.index(k[1]) if k[1] in INSTANCES else len(INSTANCES), k


def aligned(a_lines: list[dict], b_lines: list[dict], K: int, drop_reads: bool) -> tuple[list[tuple], dict]:
    """(Sonnet read, other read, Sonnet line, other line) per cell where both have an ``inference.reads`` row at K,
    in unit order; and the counts of cells with one side only and the reads' skip reasons."""
    ska: list = []
    skb: list = []
    ra = {_ckey(r): r for r in inf.reads(a_lines, K=K, drop_truncated=drop_reads, skipped=ska)}
    rb = {_ckey(r): r for r in inf.reads(b_lines, K=K, drop_truncated=drop_reads, skipped=skb)}
    la = {_ckey(r): r for r in a_lines}
    lb = {_ckey(r): r for r in b_lines}
    keys = sorted(set(ra) & set(rb), key=_rorder)
    info = {"only_a": len(set(ra) - set(rb)), "only_b": len(set(rb) - set(ra)),
            "skipped_a": dict(sorted(Counter(w for _, _, w in ska).items())),
            "skipped_b": dict(sorted(Counter(w for _, _, w in skb).items()))}
    return [(ra[k], rb[k], la[k], lb[k]) for k in keys], info


def _read_at(line: dict, K: int) -> dict:
    try:
        return m4e._read_at(line, K)
    except m4e.Refused as e:
        raise Refused(str(e)) from None


def _counts(line: dict, K: int) -> tuple[int, int]:
    e = _read_at(line, K)
    try:
        return int(e["n_accepted_false"]), int(e["n_accepted"]) - int(e["n_accepted_unresolved"])
    except (KeyError, TypeError):
        raise Refused(f"{line.get('run_id')}/{line.get('loop_id')}'s read at K = {K} has no accepted-edit "
                      "counts") from None


def _cell_units(pairs: list[tuple]) -> tuple[np.ndarray, list]:
    return inf.units([{"namespace": a["namespace"], "instance_id": a["instance_id"], "draw": a["draw"]}
                      for a, *_ in pairs], "cell")


def ratio_difference(pairs: list[tuple], num_a, den_a, num_b, den_b, value: str, parts: tuple,
                     B: int) -> tuple[inf.Boot | None, float | None, float | None]:
    """Sonnet's Σ num / Σ den minus the other arm's over the cells of ``pairs``, both on the same replicates
    (``inference.weights`` with cells as units, the stream ``seed_string(value, parts)``); a replicate with either
    denominator ≤ 0 is undefined (dropped). Returns (Boot, Sonnet's ratio, the other arm's ratio)."""
    if not pairs:
        return None, None, None
    u, inst = _cell_units(pairs)
    W = inf.weights(inst, B, "paired", value, 1.0, *parts)[:, u]
    ra = inf._ratio(W, np.asarray(num_a, np.float64), np.asarray(den_a, np.float64))
    rb = inf._ratio(W, np.asarray(num_b, np.float64), np.asarray(den_b, np.float64))
    point = None if ra.point is None or rb.point is None else ra.point - rb.point
    return inf.Boot(point, ra.reps - rb.reps, undefined="drop"), ra.point, rb.point


def values_of(pairs: list[tuple], K: int, parts: tuple, B: int) -> tuple[dict, list[dict]]:
    """Every value's estimate for one row's cells, and each cell's inputs on both sides."""
    out, per = {}, [{"instance_id": a["instance_id"], "draw": a["draw"], "n_val": a["n_val"],
                     "loop_a": f"{a['run_id']}/{a['loop_id']}", "loop_b": f"{b['run_id']}/{b['loop_id']}",
                     "truncated_a": bool(la.get("truncated")), "truncated_b": bool(lb.get("truncated"))}
                    for a, b, la, lb in pairs]
    sa, sb = [p[0] for p in pairs], [p[1] for p in pairs]
    for v, field in MEAN_VALUES.items():
        try:
            pr = inf.paired(sa, sb, field, B=B, parts=parts)
        except ValueError as e:
            raise Refused(f"{v} at {parts[2]}, K = {K}: {e}") from None
        n = pr["n_pairs"]
        out[v] = {**m4e.estimate(pr["contrast"], n, seed_string(field, parts), B),
                  "point_a": float(np.mean([x["a"] for x in pr["pairs"]])) if n else None,
                  "point_b": float(np.mean([x["b"] for x in pr["pairs"]])) if n else None}
        for x, c in zip(pr["pairs"], per):
            c[v] = {"a": x["a"], "b": x["b"], "d": x["d"]}
    num_a, den_a, num_b, den_b = [], [], [], []
    for (_, _, la, lb), c in zip(pairs, per):
        fa, da = _counts(la, K)
        fb, db = _counts(lb, K)
        num_a.append(fa)
        den_a.append(da)
        num_b.append(fb)
        den_b.append(db)
        c["E4_fpr"] = {"num_a": fa, "den_a": da, "num_b": fb, "den_b": db}
    b, pa, pb = ratio_difference(pairs, num_a, den_a, num_b, den_b, "E4_fpr", parts, B)
    out["E4_fpr"] = {**m4e.estimate(b, len(pairs), seed_string("E4_fpr", parts), B), "point_a": pa, "point_b": pb}
    for v, key in REF_KEYS.items():
        ok, zero = [], 0
        for i, (a, bb, la, lb) in enumerate(pairs):
            refs = [(ln.get("ref") or {}) for ln in (la, lb)]
            if not all(r.get("status") == "ok" and r.get(key) is not None for r in refs):
                per[i][v] = None
                continue
            dens = [float(x["T_0"]) - float(r[key]) for x, r in zip((a, bb), refs)]
            if any(d == 0 for d in dens):
                zero += 1
                per[i][v] = None
                continue
            ok.append((i, a, bb, dens))
            per[i][v] = {"num_a": a["tgain"], "den_a": dens[0], "num_b": bb["tgain"], "den_b": dens[1]}
        sub = [pairs[i] for i, *_ in ok]
        b, pa, pb = ratio_difference(sub, [a["tgain"] for _, a, _, _ in ok], [d[0] for *_, d in ok],
                                     [bb["tgain"] for _, _, bb, _ in ok], [d[1] for *_, d in ok], v, parts, B)
        out[v] = {**m4e.estimate(b, len(sub), seed_string(v, parts), B,
                                 {"no_ok_ref": len(pairs) - len(ok) - zero, "zero_denominator": zero}),
                  "point_a": pa, "point_b": pb}
    return out, per


def paired_rows(sel: dict, Ks: list[int], B: int) -> list[dict]:
    """Every (set, comparison, n, K, subset) row (module docstring) with at least one cell in its ``all`` subset."""
    rows = []
    for st in SETS:
        a_all = [ln.data for ln in sel["_lines"][st]["sonnet"]]
        cells = {(r["instance_id"], r["draw"], r["n_val"]): r for r in sel[st]}
        for other in OTHERS:
            b_all = [ln.data for ln in sel["_lines"][st][other]]
            for n in sorted({int(d["n_val"]) for d in a_all}):
                an = [d for d in a_all if int(d["n_val"]) == n]
                bn = [d for d in b_all if int(d["n_val"]) == n]
                for K in Ks:
                    base, info = aligned(an, bn, K, drop_reads=False)
                    if not base:
                        continue
                    parts = (SEED_PART, st, f"n{n}", f"K{K}")
                    nored, info_r = aligned(an, bn, K, drop_reads=True)
                    subsets = {"all": (base, info),
                               "no_truncated_loops": ([p for p in base if not p[2].get("truncated")
                                                       and not p[3].get("truncated")], info),
                               "no_truncated_reads": (nored, info_r)}
                    all_keys = [_ckey(p[0]) for p in base]
                    for sub in SUBSETS:
                        pairs, inf_ = subsets[sub]
                        vals, per = values_of(pairs, K, parts, B)
                        keys = {_ckey(p[0]) for p in pairs}
                        mixed = Counter(f for p in pairs for f in cells[(p[0]["instance_id"], p[0]["draw"],
                                                                         p[0]["n_val"])]["mixed_settings"][other])
                        row = {"set": st, "comparison": f"sonnet-minus-{other}", "a": "sonnet", "b": other,
                               "a_label": ARMS["sonnet"]["proposer_label"], "b_label": ARMS[other]["proposer_label"],
                               "n_val": n, "K": K, "subset": sub, "cells": len(pairs),
                               "instances": len({p[0]["instance_id"] for p in pairs}),
                               "only_a": inf_["only_a"], "only_b": inf_["only_b"],
                               "skipped_a": inf_["skipped_a"], "skipped_b": inf_["skipped_b"],
                               "truncated_loops_a": sum(bool(p[2].get("truncated")) for p in pairs),
                               "truncated_loops_b": sum(bool(p[3].get("truncated")) for p in pairs),
                               "truncated_reads_a": sum(bool(p[0]["truncated"]) for p in pairs),
                               "truncated_reads_b": sum(bool(p[1]["truncated"]) for p in pairs),
                               "machines": sorted({str(p[2].get("machine")) for p in pairs}),
                               "mixed_settings": dict(sorted(mixed.items())), "values": vals}
                        if sub == "all":
                            row["per_cell"] = per
                        else:
                            row["cells_left_out"] = [{"instance_id": k[1], "draw": k[2], "n_val": k[3]}
                                                     for k in all_keys if k not in keys]
                        rows.append(row)
    return rows


# decomp: the replay lines, each arm's decomposition and operations ----------------------------------------------------
def read_replays(paths: dict[str, list[Path]], root: Path,
                 files: dict[str, bytes]) -> tuple[dict[str, list[dict]], list[dict]]:
    """Every line of every arm's replay_loops.jsonl files (``paths``: arm -> files) and each file's record (arm, path,
    sha256, lines); the bytes go into ``files`` beside the loops files'. Refused: a file outside the repository or
    given twice (as a loops file too), a missing file, a line that is not JSON or not a replay line (no run_id,
    loop_id, proposer_label or ``reads`` by candidate set), a loop in two replay lines."""
    out: dict[str, list[dict]] = {a: [] for a in ARMS}
    inputs, seen = [], {}
    for arm in ARMS:
        for p in paths.get(arm) or []:
            rel, raw, texts = _read_file(p, root, files, "replay")
            n = 0
            for i, text in enumerate(texts):
                if not text.strip():
                    continue
                r = _json_line(text, rel, i)
                if not isinstance(r, dict) or not all(k in r for k in ("run_id", "loop_id", "proposer_label")) \
                        or not isinstance(r.get("reads"), dict):
                    raise Refused(f"{rel} line {i + 1} is not a replay_loops.jsonl line (no run_id, loop_id, "
                                  "proposer_label or reads by candidate set)")
                key = (r["run_id"], r["loop_id"])
                if key in seen:
                    raise Refused(f"loop {key[0]}/{key[1]} is in two replay lines ({seen[key]} and {rel})")
                seen[key] = rel
                out[arm].append(r)
                n += 1
            inputs.append({"arm": arm, "path": rel, "sha256": _sha(raw), "lines": n})
    return out, inputs


def replay_factors(r: dict, where: str) -> dict:
    """The design factors (``CELL_FIELDS``) a replay line carries, as ``cell_of`` reads them; those of
    ``REPLAY_CARRIED`` must be there."""
    out = {}
    for f in CELL_FIELDS:
        v = r.get(f)
        if v is None:
            if f in REPLAY_CARRIED:
                raise Refused(f"{where} lacks a design factor of the cell ({f})")
            continue
        try:
            out[f] = int(v) if f in INT_FIELDS else str(v)
        except (TypeError, ValueError):
            raise Refused(f"{where} has a design factor {f} that is not one") from None
    return out


def _within(f: dict, c: tuple) -> bool:
    d = cell_dict(c)
    return all(d[k] == v for k, v in f.items())


def match_replays(sel: dict, lines: dict[str, list[Line]], replays: dict[str, list[dict]]) -> dict:
    """Each arm's replay lines of the selection's cells (module docstring), from ``REPLAY_SELECTION_FIELDS`` only:
    ``kept`` (set -> arm -> the kept lines, each a copy given its loop's namespace, in the selection's order) and the
    counts per arm."""
    planned = planned_cells()
    kept: dict[str, dict[str, list[dict]]] = {st: {arm: [] for arm in ARMS} for st in SETS}
    counts = {}
    for arm, want in ARMS.items():
        name = ARM_NAMES[arm]
        mine = [r for r in replays[arm] if r.get("proposer_label") == want["proposer_label"]]
        by_loop = {(r.get("run_id"), r.get("loop_id")): r for r in mine}
        summary_loops = {(ln.data.get("run_id"), ln.data.get("loop_id")) for ln in lines[arm]
                         if ln.data.get("proposer_label") == want["proposer_label"]}
        selected: dict[tuple, tuple] = {}  # loop -> its cell
        for st in SETS:
            for ln in sel["_lines"][st][arm]:
                key = (ln.data.get("run_id"), ln.data.get("loop_id"))
                c = cell_of(ln.data, f"loop {ln.loop}")
                selected[key] = c
                r = by_loop.get(key)
                if r is None:
                    raise Refused(f"a missing cell in {name}'s replay: no replay line for loop {ln.loop} in "
                                  f"{_cell_text(c)}")
                f = replay_factors(r, f"{name}'s replay line of loop {ln.loop}")
                bad = [k for k in f if f[k] != cell_dict(c)[k]]
                if bad:
                    raise Refused(f"{name}'s replay line of loop {ln.loop} is not in that loop's cell "
                                  f"({_cell_text(c)}): {', '.join(bad)} differ")
                kept[st][arm].append({**r, "namespace": c[0]})
        cells = {c: key for key, c in selected.items()}
        outside = alone = 0
        for r in mine:
            key = (r.get("run_id"), r.get("loop_id"))
            if key in selected:
                continue
            f = replay_factors(r, f"{name}'s replay line of loop {key[0]}/{key[1]}")
            if arm == "sonnet" and not any(_within(f, c) for c in planned):
                raise Refused(f"a Sonnet replay line outside the arm's planned cells: loop {key[0]}/{key[1]}")
            if key in summary_loops:  # a loop of the arm's loops.jsonl lines outside the selected cells
                outside += 1
                continue
            twin = next((c for c in sorted(cells, key=_order) if _within(f, c)), None)
            if twin is not None:
                raise Refused(f"a cell named twice: {name}'s replay has loop {key[0]}/{key[1]}, which its loops.jsonl "
                              f"files do not hold, with the design factors of {_cell_text(twin)}, where the selection "
                              f"has loop {cells[twin][0]}/{cells[twin][1]}")
            if arm == "sonnet":
                raise Refused(f"Sonnet's replay has loop {key[0]}/{key[1]}, which the --sonnet loops.jsonl files do "
                              "not hold: the replay and the loop summary must be of the same loops")
            alone += 1
        counts[arm] = {"replay_lines": len(replays[arm]), "other_proposer_lines_dropped": len(replays[arm]) - len(mine),
                       "kept": {st: len(kept[st][arm]) for st in SETS},
                       "summary_loops_outside_the_cells_dropped": outside,
                       "loops_without_a_loops_line_dropped": alone}
    return {"kept": kept, "counts": counts}


def decomposition(kept: dict, B: int) -> tuple[list[dict], dict]:
    """Each set's and arm's rows from ``m4_decomposition.boot_report`` (module docstring), each with its set, arm and
    each quantity's seed string added; and, per set and arm, the kept loops where the rule replayed on V does not
    reproduce the logged path (``loop_replay``'s ``real_path_reproduced`` not true). Refused (module docstring),
    before boot_report runs: a kept line without the ``valid`` candidate set, the ``experiment`` field, or its
    ``truncated`` flag (true or false), or with a ``valid`` read that is not a read (no integer ``K``, no
    ``truncated`` flag or no ``incumbent``); and any other error boot_report raises on the lines (a quantity that is
    not a number, say), named, so the console gets a refusal and not a traceback."""
    rows, not_reproduced = [], {}
    for st in SETS:
        not_reproduced[st] = {}
        for arm in ARMS:
            loops = kept[st][arm]
            not_reproduced[st][arm] = [f"{lp['run_id']}/{lp['loop_id']}" for lp in loops
                                       if lp.get("real_path_reproduced") is not True]
            if not loops:
                continue
            for lp in loops:
                where = f"{ARM_NAMES[arm]}'s replay line of loop {lp['run_id']}/{lp['loop_id']}"
                reads = lp["reads"].get(CANDIDATES)
                if not isinstance(reads, list):
                    raise Refused(f"{where} has no {CANDIDATES!r} candidate set")
                if not lp.get("disclosure") and lp.get("experiment") is None:
                    raise Refused(f"{where} has no experiment field (m4_decomposition.arm_label reads it)")
                if not isinstance(lp.get("truncated"), bool):
                    raise Refused(f"{where} has no truncated flag (true or false; loop_replay._reads reads it)")
                for e in reads:
                    if not (isinstance(e, dict) and isinstance(e.get("K"), int) and not isinstance(e["K"], bool)
                            and isinstance(e.get("truncated"), bool) and "incumbent" in e):
                        raise Refused(f"{where} has a {CANDIDATES!r} read without an integer K, a truncated flag "
                                      "(true or false) or an incumbent (loop_replay._reads reads them)")
            labels = sorted({m4d.arm_label(lp) for lp in loops})
            if len(labels) != 1:
                raise Refused(f"{ARM_NAMES[arm]}'s replay lines in the {st} set carry {len(labels)} arm labels "
                              f"({', '.join(labels)}), not one: its decomposition would split")
            try:
                rep = m4d.boot_report([{"loops": loops, "json": {}, "path": f"{st}/{arm}"}], CANDIDATES, B)
            except (KeyError, TypeError, ValueError) as e:  # m4d.Refused is a ValueError
                raise Refused(f"{ARM_NAMES[arm]}'s replay lines in the {st} set: m4_decomposition.boot_report "
                              f"cannot read them ({type(e).__name__}: {e})") from None
            for r in rep["rows"]:
                seeds = {q: m4d.seed_string((m4d.BOOT_PART, r["arm"], f"n{r['n_val']}", f"K{r['K']}", q))
                         for q in m4d.QUANTITIES}
                rows.append({"set": st, "arm_key": arm, "label": ARMS[arm]["proposer_label"], **r,
                             "seed_strings": seeds})
    return rows, not_reproduced


def _number(v, where: str) -> float | None:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise Refused(f"{where} is not a number")
    return float(v)


def _failure(d: dict, k: str):
    f = d.get("failures")
    return f.get(k) if isinstance(f, dict) else None


def ops_of(ds: list[dict]) -> dict:
    """One operations row (module docstring) from the loops.jsonl lines ``ds``; a number is ``NOT_AVAILABLE`` when a
    line lacks a field it reads (``not_available``: the lines without each field)."""
    missing: dict[str, int] = {}

    def column(field: str, get) -> list[float] | None:
        vals = []
        for d in ds:
            v = _number(get(d), f"loop {d.get('run_id')}/{d.get('loop_id')}'s {field}")
            if v is None:
                missing[field] = missing.get(field, 0) + 1
            else:
                vals.append(v)
        return None if field in missing else vals

    def share(num, den):
        if num is None or den is None:
            return NOT_AVAILABLE
        return num / den if den > 0 else None

    out: dict = {"loops": len(ds), "truncated_loops": sum(bool(d.get("truncated")) for d in ds)}
    for field, suffix in OPS_COSTS.items():
        v = column(field, lambda d, f=field: d.get(f))
        out[f"cost_per_loop_{suffix}"] = NOT_AVAILABLE if v is None else ls.mean_se(v)
        out[f"cost_total_{suffix}"] = NOT_AVAILABLE if v is None else float(sum(v))
    tot = {}
    for k in OPS_FAILURES:
        v = column(f"failures.{k}", lambda d, k=k: _failure(d, k))
        tot[k] = None if v is None else int(round(sum(v)))
    att, val, rep, cut = (tot[k] for k in OPS_FAILURES)
    failed = None if att is None or val is None else att - val
    out.update({"attempts": NOT_AVAILABLE if att is None else att,
                "failed": NOT_AVAILABLE if failed is None else failed, "failure_share": share(failed, att),
                "replies": NOT_AVAILABLE if rep is None else rep, "cut_replies": NOT_AVAILABLE if cut is None else cut,
                "cut_reply_share": share(cut, rep), "cut_replies_per_attempt": share(cut, att),
                "not_available": dict(sorted(missing.items()))})
    return out


def ops_rows(sel: dict) -> list[dict]:
    """Every (set, arm, n) operations row, and each set's and arm's row pooled over n (``n_val`` "all")."""
    rows = []
    for st in SETS:
        for arm in ARMS:
            ds = [ln.data for ln in sel["_lines"][st][arm]]
            for n in ([*sorted({int(d["n_val"]) for d in ds}), m4d.ALL_N] if ds else []):
                rs = ds if n == m4d.ALL_N else [d for d in ds if int(d["n_val"]) == n]
                rows.append({"set": st, "arm_key": arm, "label": ARMS[arm]["proposer_label"], "n_val": n,
                             **ops_of(rs)})
    return rows


# rendering ----------------------------------------------------------------------------------------------------------
def _f(x, d: int, sign: bool) -> str:
    return "—" if x is None else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}").replace("-", "−")


def _cell(v: dict, d: int) -> str:
    s = _f(v["point"], d, True)
    if v["ci95"] is not None:
        lo, hi = (("−inf" if i == 0 else "+inf") if x is None else _f(x, d, True) for i, x in enumerate(v["ci95"]))
        s += f" [{lo}, {hi}]"
    if v.get("undefined"):
        s += f" ({v['undefined']} undef.)"
    return s + f" ({_f(v['point_a'], d, False)} / {_f(v['point_b'], d, False)})"


def _cells_md(c: dict) -> list[str]:
    """The selection's counts (``select``'s ``counts``), as summary.md lists them."""
    return ["", "## The cells", "",
            f"- Units (six instances at one n and one draw): {c['complete_units']} complete of {c['planned_units']} "
            f"planned.",
            f"- Balanced set: {c['balanced_cells']} cells. Other completed loops (incomplete units, reported "
            f"separately): {c['other_cells']} cells.",
            f"- Planned cells without a completed Sonnet loop: {c['planned_without_completed']} "
            "(summary.json's `planned_without_completed`; loops.jsonl holds done loops only).",
            f"- Sonnet input lines not done: {c['sonnet_input_lines_not_done']}. This is not the number of unfinished "
            "loops: loops.jsonl holds done loops only, so that number comes from the Sonnet runs' loop_summary "
            "summary.json (planned loops with done false) or their sessions, not from this module.",
            f"- Cells whose Sonnet and other-arm loops differ in a setting (flagged, never refused): luna "
            f"{c['cells_with_mixed_settings']['luna']}, GLM-5.3 {c['cells_with_mixed_settings']['glm']} "
            "(the fields: `mixed_settings_cells`)."]


def render(s: dict, command: str) -> str:
    sel = s["selection"]
    L = [f"# The Sonnet 5.5 arm's paired per-cell differences: {s['run_id']}", "",
         "Generated by `analysis/m4_sonnet_cells.py paired` from loops.jsonl lines; do not edit by hand.", "",
         f"**{LABEL}.** Descriptive only: each value is a point and a 95% percentile interval; no p-value is "
         "computed and no claim is judged.", "",
         f"Bootstrap: {s['B']} replicates, seed {s['seed']}, resampled jointly by cell (summary.json's "
         f"`statistics`). Reads at K = {', '.join(map(str, s['K_reads']))}, each loop up to its own K.", "",
         PER_ARM_NOTE, "",
         "## Inputs", "", "| arm | file | sha256 | lines |", "|---|---|---|---:|"]
    L += [f"| {ARM_NAMES[i['arm']]} | `{i['path']}` | `{i['sha256'][:16]}…` | {i['lines']} |" for i in s["inputs"]]
    L += _cells_md(sel["counts"])
    for st in SETS:
        for other in OTHERS:
            rows = [r for r in s["rows"] if r["set"] == st and r["b"] == other]
            L += ["", f"## {st.capitalize()} set: Sonnet 5.5 − {ARM_NAMES[other]}", ""]
            if not rows:
                L += ["No cell."]
                continue
            L += ["Each value: the difference, point [95% interval], then (Sonnet / "
                  f"{ARM_NAMES[other]}) on the same cells. E1, E2 and the validation gain in SU; E3 and E4 as "
                  "fractions.", "",
                  "| n | K | subset | cells (inst.) | trunc. loops S / O | E1 (SU) | E2 (SU) | V gain (SU) | E4 FPR | "
                  "E3 host R_ref | E3 sandbox R_ref | settings differing (cells) |",
                  "|---:|---:|---|---|---|---|---|---|---|---|---|---|"]
            for r in rows:
                v = r["values"]
                flags = ", ".join(f"{k} ({n})" for k, n in r["mixed_settings"].items()) or "none"
                L.append(f"| {r['n_val']} | {r['K']} | {r['subset']} | {r['cells']} ({r['instances']}) | "
                         f"{r['truncated_loops_a']} / {r['truncated_loops_b']} | {_cell(v['E1_SU'], 2)} | "
                         f"{_cell(v['E2_SU'], 2)} | {_cell(v['vgain_SU'], 2)} | {_cell(v['E4_fpr'], 3)} | "
                         f"{_cell(v['E3_host'], 3)} ({v['E3_host']['loops']}) | "
                         f"{_cell(v['E3_sandbox'], 3)} ({v['E3_sandbox']['loops']}) | {flags} |")
    L += ["", "## What this does not show", ""] + [f"- {x}" for x in DOES_NOT_SHOW] + ["", f"Command: `{command}`", ""]
    return LF.join(L)


def _money(x) -> str:
    if x == NOT_AVAILABLE:
        return NOT_AVAILABLE
    if x.get("mean") is None:
        return "—"
    return f"{x['mean']:.2f}" + (f" ± {x['se']:.2f}" if x.get("se") is not None else "")


def _share(x, num, den) -> str:
    if x == NOT_AVAILABLE:
        return NOT_AVAILABLE
    return f"{_f(x, 3, False)} ({num}/{den})"


def render_decomp(s: dict, command: str) -> str:
    sel, Q = s["selection"], m4d.QUANTITIES
    L = [f"# The Sonnet 5.5 arm's shared cells: each arm's decomposition and operations: {s['run_id']}", "",
         "Generated by `analysis/m4_sonnet_cells.py decomp` from loops.jsonl and replay_loops.jsonl lines; do not edit "
         "by hand.", "",
         f"**{LABEL}.** Descriptive only: each value is a point and a 95% percentile interval; no p-value is "
         "computed and no claim is judged.", "",
         f"The decomposition is `analysis.m4_decomposition.boot_report`, unchanged, on each arm's replay lines of the "
         f"set's cells (candidate set `{s['candidates']}`): {s['B']:,} bootstrap replicates, seed {s['seed']}, "
         "m4_decomposition's seed strings (summary.json's `statistics`). All values in SU (σ0 / √n of the draw): the "
         "mean over loops with its percentile 95% interval. O_K is E1 on the full set; O_K_common, S_K and A_K = "
         "O_K_common − S_K use the common T rows with leave-set-out T for the shadow sets (`analysis/loop_replay.py`); "
         "O'_K and A'_K are the V' placebo. summary.json holds every subset, each quantity's SE, loop count, "
         "undefined replicates and seed string.", "",
         "## Inputs", "", "| arm | kind | file | sha256 | lines |", "|---|---|---|---|---:|"]
    L += [f"| {ARM_NAMES[i['arm']]} | {kind} | `{i['path']}` | `{i['sha256'][:16]}…` | {i['lines']} |"
          for kind, key in (("loops", "inputs"), ("replay", "replay_inputs")) for i in s[key]]
    L += _cells_md(sel["counts"])
    m = s["replay_match"]
    L += [f"- Replay lines kept, balanced / other: "
          + ", ".join(f"{ARM_NAMES[a]} {m[a]['kept']['balanced']} / {m[a]['kept']['other']}" for a in ARMS)
          + ". Dropped: other proposers' lines "
          + ", ".join(f"{ARM_NAMES[a]} {m[a]['other_proposer_lines_dropped']}" for a in ARMS)
          + "; the arm's loops outside the cells "
          + ", ".join(f"{ARM_NAMES[a]} {m[a]['summary_loops_outside_the_cells_dropped']}" for a in ARMS)
          + "; replay loops without a loops.jsonl line "
          + ", ".join(f"{ARM_NAMES[a]} {m[a]['loops_without_a_loops_line_dropped']}" for a in ARMS) + ".",
          "- Kept loops where the rule replayed on V does not reproduce the logged path: "
          + "; ".join(f"{st} " + ", ".join(f"{ARM_NAMES[a]} {len(s['real_path_not_reproduced'][st][a])}" for a in ARMS)
                      for st in SETS) + " (summary.json's `real_path_not_reproduced` names them)."]
    for st in SETS:
        rows = [r for r in s["decomposition"] if r["set"] == st]
        L += ["", f"## {st.capitalize()} set: the decomposition (valid candidates, all reads)", ""]
        if not rows:
            L += ["No cell."]
        else:
            L += ["| arm | n | K | loops | O_K | O_K common | S_K | A_K | O'_K | A'_K | settings pooled |",
                  "|---|---|---:|---:|---|---|---|---|---|---|---|"]
            L += [f"| {ARM_NAMES[r['arm_key']]} | {r['n_val']} | {r['K']} | {r['loops']} | "
                  + " | ".join(m4d._ci(r[q]) for q in Q) + f" | {'yes' if r['settings_pooled'] else 'no'} |"
                  for r in rows if r["subset"] == "all"]
            L += ["", f"## {st.capitalize()} set: S_K and A_K without truncated loops (§4.5)", "",
                  "| arm | n | K | loops | S_K | A_K |", "|---|---|---:|---:|---|---|"]
            L += [f"| {ARM_NAMES[r['arm_key']]} | {r['n_val']} | {r['K']} | {r['loops']} | {m4d._ci(r['S_K_SU'])} | "
                  f"{m4d._ci(r['A_K_SU'])} |" for r in rows if r["subset"] == "no_truncated_loops"]
        ops = [r for r in s["operations"] if r["set"] == st]
        L += ["", f"## {st.capitalize()} set: operations", ""]
        if not ops:
            L += ["No cell."]
            continue
        L += ["Cost per loop: the mean ± SE over loops (USD, each run's ledger). Failure share: failed / attempts. "
              "Cut replies: of the replies, then per attempt.", "",
              "| arm | n | loops | truncated | cost per loop, billed est. | cost per loop, list | failure share | "
              "cut replies (of replies) | cut replies per attempt |", "|---|---|---:|---:|---|---|---|---|---|"]
        L += [f"| {ARM_NAMES[r['arm_key']]} | {r['n_val']} | {r['loops']} | {r['truncated_loops']} | "
              f"{_money(r['cost_per_loop_billed_est'])} | {_money(r['cost_per_loop_list'])} | "
              f"{_share(r['failure_share'], r['failed'], r['attempts'])} | "
              f"{_share(r['cut_reply_share'], r['cut_replies'], r['replies'])} | "
              f"{_share(r['cut_replies_per_attempt'], r['cut_replies'], r['attempts'])} |" for r in ops]
        na = [f"{ARM_NAMES[r['arm_key']]} n {r['n_val']}: " + ", ".join(f"{k} (lines without it: {v})" for k, v in
                                                                     r["not_available"].items())
              for r in ops if r["not_available"]]
        if na:
            L += ["", f"Not available (a line lacks the field; nothing is computed from another source): "
                      f"{'; '.join(na)}."]
    L += ["", "## What this does not show", ""] + [f"- {x}" for x in DECOMP_DOES_NOT_SHOW]
    L += ["", f"Command: `{command}`", ""]
    return LF.join(L)


# outputs ------------------------------------------------------------------------------------------------------------
def _selection_out(sel: dict) -> dict:
    return {k: v for k, v in sel.items() if not k.startswith("_")}


def _meta(sub: str, run_id: str, root: Path, inputs: list[dict], sel: dict, command: str, started: str,
          written: dict[str, str], extra: dict | None = None) -> dict:
    prereg = root / "PREREG.md"
    return {"experiment": "m4-sonnet-cells", "run_id": run_id, "subcommand": sub,
            "generated_by": "analysis/m4_sonnet_cells.py", "reading": "R1, the Sonnet arm's shared cells",
            "role": "exploratory", "exploratory": True, "label": LABEL,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "git": git_state(root), "prereg_sha256": _sha(prereg.read_bytes()) if prereg.is_file() else None,
            "inputs": inputs, "selection": _selection_out(sel), "outputs_sha256": written, **(extra or {}),
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}


def _write_new(path: Path, data: bytes) -> str:
    with open(path, "xb") as f:  # never overwrites
        f.write(data)
    return _sha(data)


def _json(obj) -> bytes:
    return (json.dumps(ls.committed(obj), indent=1) + LF).encode("utf-8")


def run(sub: str, a: argparse.Namespace, argv: list[str], root: Path) -> tuple[Path, dict[str, str], dict]:
    """Every check first, then the writes (so a refusal writes nothing); returns the folder, each file's sha256 and
    the selection's counts."""
    started = datetime.now(timezone.utc).isoformat()
    if not RUN_ID_RE.fullmatch(a.run_id or ""):
        raise Refused(f"{a.run_id!r} is not a run id (lower-case letters, digits and hyphens)")
    out = Path(a.out) if a.out is not None else root.joinpath(*OUT_DIR, a.run_id, sub)
    if out.exists():
        raise Refused(f"{_rel(out, root)} exists; a run never writes into an existing folder")
    command = _command(argv, root)
    lines, inputs, files = read_inputs({"sonnet": a.sonnet, "luna": a.luna, "glm": a.glm}, root)
    replays, rinputs = (read_replays({"sonnet": a.sonnet_replay, "luna": a.luna_replay, "glm": a.glm_replay}, root,
                                     files) if sub == "decomp" else (None, []))
    require_committed(files, root)
    sel = select(lines)
    texts = filtered_texts(sel)
    if sub == "decomp":
        if a.B < B_DECOMP_MIN:
            raise Refused(f"B must be at least {B_DECOMP_MIN}")
        match = match_replays(sel, lines, replays)
        rows, not_reproduced = decomposition(match["kept"], a.B)
        ops = ops_rows(sel)
        filtered = {name: _sha(t.encode("utf-8")) for name, t in texts.items()}
        Ks = sorted({r["K"] for r in rows})
        summary = {"format": DECOMP_FORMAT, "run_id": a.run_id, "role": "exploratory", "exploratory": True,
                   "label": LABEL, "inputs": inputs, "replay_inputs": rinputs, "selection": _selection_out(sel),
                   "replay_match": match["counts"], "filtered_sha256": filtered, "B": a.B, "seed": ls.SEED,
                   "candidates": CANDIDATES, "K_reads": Ks, "subsets": list(ls.SUBSETS),
                   "quantities": list(m4d.QUANTITIES), "statistics": DECOMP_STATISTICS,
                   "seed_strings": sorted({x for r in rows for x in r["seed_strings"].values()}),
                   "does_not_show": list(DECOMP_DOES_NOT_SHOW), "decomposition": rows,
                   "real_path_not_reproduced": not_reproduced, "operations": ops}
        blobs = {"summary.json": _json(summary),
                 "summary.md": ls.committed(render_decomp(ls.committed(summary), command)).encode("utf-8")}
        written = {name: _sha(b) for name, b in blobs.items()}
        meta = _meta(sub, a.run_id, root, inputs, sel, command, started, written,
                     {"format": DECOMP_FORMAT, "replay_inputs": rinputs, "replay_match": match["counts"],
                      "B": a.B, "seed": ls.SEED, "candidates": CANDIDATES, "K_reads": Ks,
                      "filtered_sha256": filtered, "rows": len(rows), "operations_rows": len(ops),
                      "reused_code_sha256": {"analysis/m4_decomposition.py": _sha(Path(m4d.__file__).read_bytes())}})
        blobs["meta.json"] = _json(meta)
        names = DECOMP_OUTPUTS
    elif sub == "filter":
        blobs = {name: t.encode("utf-8") for name, t in texts.items()}
        written = {name: _sha(b) for name, b in blobs.items()}
        meta = _meta(sub, a.run_id, root, inputs, sel, command, started, written,
                     {"format": FILTER_FORMAT, "files": {st: {arm: f"{st}-{arm}.jsonl" for arm in ARMS}
                                                         for st in SETS}})
        blobs["meta.json"] = _json(meta)
        names = FILTER_OUTPUTS
    else:
        Ks = sorted(set(a.K or K_READS))
        if any(k < 1 for k in Ks) or a.B < 1:
            raise Refused("every K and B must be at least 1")
        rows = paired_rows(sel, Ks, a.B)
        summary = {"format": PAIRED_FORMAT, "run_id": a.run_id, "role": "exploratory", "exploratory": True,
                   "label": LABEL, "inputs": inputs, "selection": _selection_out(sel),
                   "filtered_sha256": {name: _sha(t.encode("utf-8")) for name, t in texts.items()},
                   "B": a.B, "seed": ls.SEED, "K_reads": Ks, "subsets": list(SUBSETS), "values": list(VALUES),
                   "statistics": STATISTICS,
                   "seed_strings": sorted({r["values"][v]["seed_string"] for r in rows for v in VALUES}),
                   "does_not_show": list(DOES_NOT_SHOW), "rows": rows}
        blobs = {"summary.json": _json(summary),
                 "summary.md": ls.committed(render(ls.committed(summary), command)).encode("utf-8")}
        written = {name: _sha(b) for name, b in blobs.items()}
        meta = _meta(sub, a.run_id, root, inputs, sel, command, started, written,
                     {"format": PAIRED_FORMAT, "B": a.B, "seed": ls.SEED, "K_reads": Ks,
                      "filtered_sha256": summary["filtered_sha256"], "rows": len(rows)})
        blobs["meta.json"] = _json(meta)
        names = PAIRED_OUTPUTS
    out.mkdir(parents=True, exist_ok=False)
    shas = {name: _write_new(out / name, blobs[name]) for name in names}
    return out, shas, {"inputs": inputs, "replay_inputs": rinputs, "counts": sel["counts"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    subs = ap.add_subparsers(dest="sub", required=True)
    for name, text in (("filter", "write the shared cells' lines, one file per arm and set, and meta.json"),
                       ("paired", "write the paired per-cell differences (summary.json, summary.md, meta.json)"),
                       ("decomp", "write each arm's decomposition and operations on the shared cells (summary.json, "
                                  "summary.md, meta.json)")):
        p = subs.add_parser(name, help=text)
        p.add_argument("--run-id", required=True, help="this reading's run id")
        for arm in ARMS:
            p.add_argument(f"--{arm}", action="append", type=Path, required=True,
                           help=f"a committed loops.jsonl with {ARM_NAMES[arm]}'s loops (repeatable)")
        if name == "decomp":
            for arm in ARMS:
                p.add_argument(f"--{arm}-replay", action="append", type=Path, required=True,
                               help=f"a committed replay_loops.jsonl (analysis/loop_replay.py) with {ARM_NAMES[arm]}'s "
                                    "loops (repeatable)")
        p.add_argument("--out", type=Path, default=None,
                       help=f"output folder (default results/m4-sonnet-cells/<run id>/{name}); refused if it exists")
        if name == "paired":
            p.add_argument("--K", action="append", type=int, default=None,
                           help="a read K (repeatable; default 10 30 100 300)")
        if name in ("paired", "decomp"):
            p.add_argument("--B", type=int, default=B_DEFAULT, help="bootstrap replicates (default 2000)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    root = _root()
    try:
        out, shas, info = run(a.sub, a, argv, root)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    c = info["counts"]
    print("inputs: " + ", ".join(f"{arm} {sum(i['lines'] for i in info['inputs'] if i['arm'] == arm)} lines"
                                 for arm in ARMS))
    if a.sub == "decomp":
        print("replays: " + ", ".join(f"{arm} {sum(i['lines'] for i in info['replay_inputs'] if i['arm'] == arm)} "
                                      "lines" for arm in ARMS))
    print(f"sonnet: {c['sonnet_completed']} completed loops, {c['sonnet_input_lines_not_done']} input lines not done "
          "(loops.jsonl lists done loops only; unfinished loops are counted from loop_summary's summary.json, not "
          "here)")
    print(f"units: {c['complete_units']} complete of {c['planned_units']}; balanced {c['balanced_cells']} cells, "
          f"other {c['other_cells']} cells, planned without a completed loop {c['planned_without_completed']}")
    for name, sha in shas.items():
        print(f"wrote {_rel(out / name, root)} sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
