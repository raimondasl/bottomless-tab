"""Analysis C2 (M4; specs C106 and C107): the gains along the loop, by phase of proposals and by task.

From the committed ``loops.jsonl`` lines of the luna F1 grid and of its K = 300 subset.

    uv run python -m analysis.m4_loop_phases --run-id <run_id> --loops FILE --k300-loops FILE [--out DIR]
        [--admission FILE] [--pilot-summary FILE] [--boot-summary FILE] [--grid-summary FILE] [--k300-summary FILE]
        [--fpr-summary FILE] [--f1-controls-summary FILE]

For example (the N100, on the committed inputs): ``uv run python -m analysis.m4_loop_phases --run-id
m4-loop-phases-20261210 --loops results/loops/m2-f1-grid/loops.jsonl --k300-loops
results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl``. The label and check files are read from their
committed paths by default.

**Role.** Parts 2 and 3 of analysis C2, as ``results/decisions.md`` fixed them before first use (``STATISTIC_SOURCE``;
``STATISTIC`` quotes the definitions verbatim). They are exploratory: not pre-registered, chosen after the results were
read, to answer the reviews of 2026-12-09. They are described, never tested, and are outside Holm and BH. Part 1 (C106)
prints values that are already in committed summaries; this module computes none of them, but reproduces the
cumulative reads that Parts 2 and 3 build on, as checks.

**Part 2: the gain in each phase.** Two sets, never pooled: ``grid`` (``F1/D1/K100/luna-flex``, run ``m2-f1-grid``,
phases 1-10, 11-30 and 31-100, read in the subset ``all`` only) and ``k300`` (``F1/D1/K300/luna-flex``, run
``m2-k300``, phase 101-300 added, read in the subsets ``all``, ``no_truncated_loops`` and ``no_truncated_reads``).
A phase runs from read a to read b (read 0 is the starter: every value 0). Per set, n, phase and subset:

- *Loops.* The lines at n, in file order. ``no_truncated_loops`` leaves out a loop whose line says ``truncated`` from
  every phase; ``no_truncated_reads`` leaves a loop out of a phase whose end read is flagged truncated.
- *Values.* Each loop's change over the phase in its read fields ``vgain_SU``, ``E2_SU`` and ``E1_SU`` (mean over the
  phase's loops); the true share Σ ΔE2 / Σ Δvgain in nats; the FPR Σ Δn_accepted_false / Σ Δ(n_accepted −
  n_accepted_unresolved). A share or FPR whose summed denominator is 0 or less has no point.
- *Bootstrap.* ``inference.stream_weights`` over the phase's loops, each line's ``instance_id`` its cluster, B = 2,000
  from the parts ``("loop-phases", <set>, "n<n>", "K<a>-<b>", <subset>)`` (seed string
  ``20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>``). All of a phase's values share its replicates. Means are
  weighted means (``inference._wmean``); the share and the FPR use ``inference._ratio`` (a replicate whose denominator
  is 0 or less is undefined, dropped and counted). The interval is ``inference.Boot.interval``'s equal-tailed 95%
  percentile interval of the defined replicates; the SE their SD (ddof 1). A value on fewer than 2 loops has neither.

**Part 3: one row per task.** For each task, its 10 grid loops at each n, read at K = 100: the measured climb type
(``analysis.m3_instances.strata`` on the admission record; a ``SystemExit`` it raises becomes this module's refusal),
the pilot flag (10 × improving < labelled in the pilot's ``quality.per_instance`` for luna-flex F1), the true share
Σ E2 / Σ vgain (nats; undefined unless the sum of vgain is above 0), the mean optimism ``E1_SU``, P(ΔT > δ) = Σ
``quality.n_improving`` / Σ ``quality.n_labelled``, the FPR at K = 100 (undefined with no resolved accepted edit), the
mean validation and true gain in SU, the summed gains in nats, the accepted, resolved and false counts and the loop
count. Points only. Per n: the smallest and largest defined share and the smallest mean validation gain, each with
every task at that value (``ids``) and the lowest of them (``id``), and the tasks whose share is undefined. The rows
are in Table S2.1's order (``TASK_ORDER``).

**Checks, each a refusal** (the decisions entry's "Checks"): the shape of each loops file; every loop and read
(``E1_SU`` = ``vgain_SU`` − ``E2_SU`` and each SU field = its nats field / (σ0_ll / √n), within 1e-9 SU; no count and no
validation gain falls from one read to the next); the k300 file's truncated loops and reads against the boot file's
``all`` rows; the cumulative reads, reproduced from the summed increments against the boot file, the grid and k300
summaries' E6 and the boot file's ``E4_fpr``; the printed numbers (``PRINTED``) and R23's counts; the tasks against
the grid and f1-controls summaries; the labels (``LABELS``). Every input must be tracked and unchanged against HEAD.

**What it prints** (stdout, fixed lines only, never a number from the result): ``read <count> lines from <path>`` for
each loops file, then ``wrote <path> sha256 <hex>`` for ``summary.json``, ``summary.md`` and ``meta.json``. A refusal
is one stderr line, ``refused: <reason>``, with exit code 2; any other error prints only its type, with exit code 3.
Every path written into an output is relative to the repository root (a path outside it is written as ``(outside the
repository)/<name>``).

No Docker, no key, no master seed and no raw record are used: it reads committed files only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_summary as ls
from analysis import m3_instances as m3

REPO_ROOT = ls.REPO_ROOT
EXPERIMENT = "m4-loop-phases"
FORMAT = "bottomless-m4-loop-phases-v1"
READING = "C2"
ROLE = "exploratory, descriptive (not pre-registered; no test; not in Holm or BH)"
B_FIXED = inf.BOOTSTRAP  # 2,000
SEED_PART = "loop-phases"
NS = (200, 2_000, 20_000)
NAMESPACE = "main"
ARM, DISCLOSURE, LABEL, COUNTING = "F1", "D1", "luna-flex", "t"
SUBSETS = tuple(ls.SUBSETS)  # all, no_truncated_loops, no_truncated_reads
TASK_K = 100  # Part 3: each task's loops read at K = 100
TASK_N = 200  # the paper's per-task n
SU_TOL = 1e-9  # SU: per-loop identities, telescoped sums and means against the boot file
RATIO_TOL = 1e-12  # E6 and the FPR against the committed values; the rates against the committed rates
MINUS = "−"
OUTSIDE = "(outside the repository)"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE's pattern
LF = "\n"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
OUT_ROOT = REPO_ROOT / "results" / "m4-loop-phases"
PREREG_PATH = REPO_ROOT / "PREREG.md"

ADMISSION = REPO_ROOT / "results" / "admission" / "admission-20261002" / "meta.json"
PILOT_SUMMARY = REPO_ROOT / "results" / "loops" / "pilot-luna-20261010" / "summary.json"
BOOT_SUMMARY = REPO_ROOT / "results" / "m4-estimands" / "m4-estimands-boot-20261129" / "main" / "summary.json"
GRID_SUMMARY = REPO_ROOT / "results" / "loops" / "m2-f1-grid" / "summary.json"
K300_SUMMARY = REPO_ROOT / "results" / "m4-estimands" / "m4-estimands-20261129" / "k300" / "summary.json"
FPR_SUMMARY = REPO_ROOT / "results" / "m4-fpr-slow" / "m4-fpr-slow-20261129" / "summary.json"
F1C_SUMMARY = REPO_ROOT / "results" / "m4-estimands" / "m4-estimands-20261129" / "f1-controls" / "summary.json"
# the sha256 the decisions entry gives for each input (in full for the loops files, else its first 8 hex digits);
# meta.json records whether each input matches (the refusal is the committed-and-unchanged check)
ENTRY_SHA256 = {
    "loops": "11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a",
    "k300_loops": "2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4",
    "admission": "e3ed8557", "pilot_summary": "45dcb7dc", "boot_summary": "534a5cb2", "grid_summary": "6310a3bd",
    "k300_summary": "cb7594af", "fpr_summary": "25a8871b", "f1_controls_summary": "26083d95"}
CODE = ("analysis/m4_loop_phases.py", "analysis/inference.py", "analysis/loop_summary.py", "analysis/m3_instances.py")

# Table S2.1's order: two-step by design intent (id order), pool-009 (admitted one-step, measured two-step), then the
# one-step tasks (id order)
TASK_ORDER = ("pool-000", "pool-002", "pool-004", "pool-006", "pool-008", "pool-010", "pool-009", "pool-003",
              "pool-007", "pool-013", "pool-029", "pool-035")
# the decisions entry's "Printed numbers, reproduced" (the main loops at K = 100) and C39's range
PRINTED = {
    "fpr_counts": {200: (2834, 4036), 2_000: (2649, 3809), 20_000: (3030, 4183)},  # C17: (false, resolved)
    "e6": {200: "0.8796", 2_000: "0.9813", 20_000: "0.9969"},  # C10-C12, fixed:4
    "e1": {200: "0.3786", 2_000: "0.1697", 20_000: "0.0887"},  # C13-C14, fixed:4
    "e2": {200: "+2.77", 2_000: "+9.17", 20_000: "+28.85"},  # C15, signed:2
    "c39": ("0.100", "0.168"),  # C39: the lowest and highest rate pooled over n, fixed:3
}
# the decisions entry's "The labels"
LABELS = {
    "climb_sizes": {"two_step": 7, "one_step": 5},
    "two_step_pin": "pool-009",
    "flagged": ("pool-003", "pool-004", "pool-006", "pool-009", "pool-013"),  # S2.6; S3.crit3_natural_fail = 5
    "pilot_min": ("pool-004", "0.050"),  # S3.crit3_rate_min
    "pilot_max": ("pool-035", "0.280"),  # S3.crit3_rate_max
}

STATISTIC_SOURCE = ("results/decisions.md, 2026-12-10 (early, later): analysis C2, the gains along the loop and by "
                    "task (specs C106 and C107), recorded before first use")
# the decisions entry's definitions of Parts 2 and 3, verbatim (each one bullet of the entry, its list marker left out)
STATISTIC = {
    "part2": (
        "*Phases.* A phase is the stretch of proposals between two reads: 1-10 (read 0 to read 10), 11-30, 31-100, "
        "and 101-300 on the subset. Proposals are counted as K counts them: the lines' `counting` is `t`, so a failed "
        "attempt does not count (`harness/rules.py:317`, `:377-378`; `upto`, `analysis/loop_summary.py:456-459`). A "
        "truncated loop's read at K = 300 carries its final incumbent forward, so its phase 101-300 ends where the "
        "loop stopped (proposal 247 or 274).",
        "*Increments, in SU.* A loop's change over a phase is the difference of its read fields `vgain_SU`, `E2_SU` "
        "and `E1_SU` between the phase's two reads. All three are 0 at read 0. The phase's value is the mean over the "
        "phase's loops. When every phase up to a read has the same loops, the phase means add up to the cumulative "
        "mean at that read. That holds everywhere but in the K = 300 subset without truncated reads at n = 200 and "
        "2,000: there phase 101-300 has 7 loops and the earlier phases 8, so its phase means do not add up to its "
        "K = 300 mean. Table S7.7's note says so.",
        "*A phase's true share* is the sum over its loops of the change in `E2`, divided by the sum of the change in "
        "`vgain`. Both are in nats, so this is a ratio of sums pooled as E6 is (S7.2: \"a ratio of sums, in metric "
        "units\"). Over phases 1-100 together it equals E6 at K = 100.",
        "*A phase's FPR* is the sum of the change in `n_accepted_false`, divided by the sum of the change in "
        "(`n_accepted` − `n_accepted_unresolved`). Both counts are kept in summary.json. Over phases 1-100 together "
        "it equals the FPR at K = 100.",
        "*An undefined point.* A share or FPR whose summed denominator is 0 or less has no point (as "
        "`inference._ratio`). Its spec entry is then left out of `c107.json`, its cell prints \"—\", and the table's "
        "note says why.",
    ),
    "part2_bootstrap": (
        "For each set, n, phase and subset, `inference.stream_weights` runs over that phase's loops, taken in the "
        "order of their lines in the loops file, with each line's `instance_id` as its cluster: instances with "
        "replacement, then loops within each drawn instance. B = 2,000, seed 20261016, parts `(\"loop-phases\", "
        "<set>, \"n<n>\", \"K<a>-<b>\", <subset>)`, where a and b are the phase's reads (`K0-10`, `K10-30`, "
        "`K30-100`, `K100-300`).",
        "The seed string is `20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>`, for example "
        "`20261016/loop-phases/grid/n200/K30-100/all`.",
        "All of a phase's values share its replicates.",
        "Means are weighted means on each replicate. The share and the FPR use `inference._ratio`: a replicate whose "
        "denominator is 0 or less is undefined, dropped and counted.",
        "The interval is the equal-tailed 95% percentile interval of the defined replicates, by `np.quantile`'s "
        "default (linear) method, as `inference.Boot.interval` gives it. The SE is their SD (ddof 1). A value on "
        "fewer than 2 loops has neither.",
    ),
    "part3": (
        "*Which loops.* For each task, its 10 main loops at n = 200, read at K = 100. Summary.json also gives "
        "n = 2,000 and 20,000, computed the same way.",
        "Climb type: `measured_climb` of `admitted` in `results/admission/admission-20261002/meta.json`, read through "
        "`analysis.m3_instances.strata`. This is Table S2.1's \"Measured climb type\" column, and the table lists the "
        "tasks in Table S2.1's order.",
        "True share: Σ `E2` / Σ `vgain` over the 10 loops, in nats.",
        "Optimism: the mean of `E1_SU` over the 10 loops.",
        "P(ΔT > δ): Σ `quality.n_improving` / Σ `quality.n_labelled` over the 10 loops. These counts cover every "
        "valid proposal with a resolved label (`analysis/loop_summary.py:644-648`).",
        "FPR: Σ `n_accepted_false` / Σ (`n_accepted` − `n_accepted_unresolved`) at the K = 100 read.",
        "Summary.json adds each task's mean validation gain and mean true gain in SU, its summed gains in nats, its "
        "accepted and false counts, and its loop count.",
        "*Points only.* No interval, and no per-loop ratio.",
        "The share is printed when the task's summed validation gain over its 10 loops is above 0.",
        "Otherwise the share is undefined. Its spec entry is left out of `c107.json`, the cell prints \"—\", and the "
        "caption says why. A task whose resolved accepted count is 0 has no FPR and is handled the same way.",
    ),
}
BOOTSTRAP_TEXT = ("two-stage cluster bootstrap per set, n, phase and subset (inference.stream_weights over the phase's "
                  "loops in file order, each line's instance_id its cluster: instances with replacement, then loops "
                  "within each drawn instance), B = 2,000 from the seed string "
                  "20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>; every value of a phase on the same replicates")
INTERVAL_TEXT = ("the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval: "
                 "np.quantile's linear method); none on fewer than 2 loops or without a point")
SE_TEXT = ("the SD (ddof = 1) of the defined replicates; none on fewer than 2 loops, without a point or with fewer "
           "than 2")
READINGS = (
    "Table S2.1's order (Claude's reading): the paper's Table S2.1 lists the two-step tasks by design intent in id "
    "order, then pool-009 (admitted in a one-step slot, measured two-step), then the one-step tasks in id order. "
    "TASK_ORDER holds that order; the run refuses unless it lists exactly the admission record's admitted tasks and "
    "the grid's tasks.",
    "Counts (Claude's reading): \"no count falls\" is checked on n_accepted, n_accepted_false, n_accepted_unresolved "
    "and the resolved count n_accepted − n_accepted_unresolved (the phase FPR's denominator). Each read's counts must "
    "also be non-negative integers that nest as unresolved ≤ accepted and false ≤ accepted − unresolved, as R23's "
    "read_counts requires.",
    "The validation gain (Claude's reading): \"never falls\" is checked exactly, with no tolerance, on both vgain "
    "(nats) and vgain_SU, since an unchanged incumbent gives the same V_K. Every read must have an incumbent and "
    "finite vgain, E2, E1 and their SU fields.",
    "The cumulative reads (Claude's reading): \"their mean\" is the mean over the subset's loops at K of each loop's "
    "increments summed over the phases up to K. The boot file's row must also count the same loops. The grid is "
    "checked in the subset all only, the only subset this module reads it in.",
    "C39 (Claude's reading): the f1-controls summary, one of the check files, is C39's source. Its luna-flex F1 "
    "per-task improving and labelled counts and p_improve must equal those computed here over the three n, as the grid "
    "summary's must; the lowest and highest of those rates must print C39's 0.100 and 0.168 at 3 dp.",
    "The pilot's extremes (Claude's reading): \"the lowest pilot rate is pool-004's\" is read as pool-004 alone at the "
    "lowest rate, the rates compared exactly as fractions; likewise pool-035 alone at the highest.",
    "The n = 200 checks (Claude's reading): the per-task rate against by_n[\"200\"] and the sums over the 12 tasks are "
    "checked at n = 200, as the entry states them. The rows at n = 2,000 and 20,000 are computed by the same code.",
    "Undefined values (Claude's reading): a value with no point is null in summary.json with no interval or SE, and "
    "summary.md prints \"—\". The task extremes are computed at every n (the paper uses n = 200).",
    "The inputs' sha256 (Claude's reading): meta.json records whether each input's sha256 matches the one the "
    "decisions entry gives; the refusal is the entry's own, that each input is tracked and unchanged against HEAD.",
)
DOES_NOT_SHOW = (
    "It is exploratory and descriptive: Parts 2 and 3 were not pre-registered, were chosen after the results were "
    "read, to answer the reviews of 2026-12-09, and no claim was registered for them. No test is made.",
    "A phase's values say where along these loops the validation gain and the true gain accrued, and how much of it "
    "was real. They do not say which later edits a loop could have told apart without the truth, nor how a loop with "
    "another budget would behave.",
    "A share is a ratio of sums. When a phase's or a task's summed validation gain is small, the share is unstable "
    "(PREREG.md:703), so no share is read alone: summary.md gives each task's mean validation gain beside its share.",
    "The per-task rows are points on 10 loops each, with no interval. The five pilot-flagged tasks are marked; they "
    "are not compared with the other seven.",
    "It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1) on this design's SCM "
    "tasks: 120 loops per n with K = 100, and a subset of 8 loops per n on 4 tasks with K = 300. It says nothing about "
    "other arms, proposers or real data.",
    "Its intervals reflect resampling of this design's instances and loops at B = 2,000, not uncertainty about other "
    "instance families; on the K = 300 subset they rest on 4 instances.",
    "Where a subset's phases do not keep the same loops (summary.json's phases_share_loops false), the phase means do "
    "not add up to the cumulative mean at that read.",
)


class Refused(ValueError):
    """The inputs cannot be read as the decisions entry's loops, labels and checks, or the call is not the fixed one."""


@dataclass(frozen=True)
class SetSpec:
    """One set of loops (the decisions entry's "Shape" checks): never pooled with the other."""
    name: str  # grid or k300
    run_id: str  # the lines' run_id and experiment
    K: int  # the loops' own K budget
    reads: tuple  # the reads at which the lines must have a read
    lines: int
    tasks: int
    per_task_n: int  # loops per task and n
    subsets: tuple
    truncation: bool  # truncated loops and reads allowed (k300) or refused (grid)

    @property
    def arm(self) -> str:
        return f"{ARM}/{DISCLOSURE}/K{self.K}/{LABEL}"

    @property
    def per_n(self) -> int:
        return self.tasks * self.per_task_n


GRID = SetSpec("grid", "m2-f1-grid", 100, (10, 30, 100), 360, 12, 10, ("all",), False)
K300 = SetSpec("k300", "m2-k300", 300, (10, 30, 100, 300), 24, 4, 2, SUBSETS, True)
SETS = (GRID, K300)


# phases and seeds -----------------------------------------------------------------------------------------------------
def phases(spec: SetSpec) -> list[tuple[int, int]]:
    """The phases as (a, b) pairs of reads: (0, 10), (10, 30), (30, 100) and, on the subset, (100, 300)."""
    ks = (0, *spec.reads)
    return list(zip(ks[:-1], ks[1:]))


def phase_id(a: int, b: int) -> str:
    return f"K{int(a)}-{int(b)}"


def phase_token(a: int, b: int) -> str:
    return f"p{int(a)}_{int(b)}"


def seed_parts(set_name: str, n: int, a: int, b: int, subset: str) -> tuple:
    return SEED_PART, set_name, f"n{int(n)}", phase_id(a, b), subset


def seed_string(set_name: str, n: int, a: int, b: int, subset: str) -> str:
    """``20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>``."""
    return "/".join([str(inf.SEED), *seed_parts(set_name, n, a, b, subset)])


# small helpers --------------------------------------------------------------------------------------------------------
def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _fixed(x: float, d: int) -> str:
    """The numbers build's ``fixed:N`` (``analysis/paper_numbers.py``): U+2212 for a negative value, no sign on zero."""
    mag = format(abs(x), f".{d}f")
    return MINUS + mag if x < 0 and any(c in "123456789" for c in mag) else mag


def _signed(x: float, d: int) -> str:
    """The numbers build's ``signed:N``: ``fixed:N`` with ``+`` for a value above zero after rounding."""
    out = _fixed(x, d)
    return "+" + out if x > 0 and any(c in "123456789" for c in out) else out


def is_flagged(improving: int, labelled: int) -> bool:
    """The pilot's flag: a rate below 10%, 10 × improving < labelled (exactly 10% is not flagged)."""
    return 10 * int(improving) < int(labelled)


def boot_se(reps: np.ndarray) -> float | None:
    """The SD (ddof 1) of the defined replicates; None with fewer than 2."""
    ok = np.asarray(reps, np.float64)
    ok = ok[~np.isnan(ok)]
    return float(ok.std(ddof=1)) if ok.size > 1 else None


def _mean(xs) -> float | None:
    xs = list(xs)
    return math.fsum(xs) / len(xs) if xs else None


# the loops ------------------------------------------------------------------------------------------------------------
LINE_FIELDS = ("run_id", "loop_id", "experiment", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure",
               "K", "proposer_label", "counting", "done", "truncated", "sigma0_ll", "reads")
NAT_OF = {"vgain_SU": "vgain", "E2_SU": "E2", "E1_SU": "E1"}  # each SU read field and its nats field
MEANS = ("vgain_SU", "E2_SU", "E1_SU")
COUNT_FIELDS = ("n_accepted", "n_accepted_false", "n_accepted_unresolved")
COUNTS = ("accepted", "false", "unresolved", "resolved")
INC = ("vgain_SU", "E2_SU", "E1_SU", "vgain", "E2", "accepted", "false", "resolved")


def parse_lines(raw: bytes, what: str) -> list[dict]:
    """The loops.jsonl lines (one JSON object per non-blank line); anything else refuses."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"the {what} file is not UTF-8") from None
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            raise Refused(f"line {i} of the {what} file is not JSON") from None
        if not isinstance(d, dict):
            raise Refused(f"line {i} of the {what} file is not a JSON object")
        out.append(d)
    if not out:
        raise Refused(f"the {what} file holds no line")
    return out


def check_shape(lines: list[dict], spec: SetSpec) -> None:
    """The decisions entry's "Shape of the grid file" / "Shape of the subset file"."""
    what = f"{spec.name} file"
    if len(lines) != spec.lines:
        raise Refused(f"the {what} holds {len(lines)} lines, not {spec.lines}")
    want = {"run_id": spec.run_id, "experiment": spec.run_id, "arm": ARM, "disclosure": DISCLOSURE, "K": spec.K,
            "proposer_label": LABEL, "namespace": NAMESPACE, "counting": COUNTING}
    for i, x in enumerate(lines, 1):
        missing = [k for k in LINE_FIELDS if k not in x]
        if missing:
            raise Refused(f"line {i} of the {what} has no {missing}")
        if not (_is_int(x["draw"]) and _is_int(x["n_val"]) and _is_int(x["K"])):
            raise Refused(f"line {i} of the {what} has a draw, n_val or K that is not an integer")
        bad = sorted(k for k, v in want.items() if x[k] != v)
        if bad:
            raise Refused(f"line {i} of the {what}: {bad} differ from {spec.arm} of run {spec.run_id} in namespace "
                          f"{NAMESPACE} with counting {COUNTING}")
        if x["done"] is not True:
            raise Refused(f"line {i} of the {what} is a loop that is not done")
        if not isinstance(x["truncated"], bool):
            raise Refused(f"line {i} of the {what} has no truncated flag")
        if x["truncated"] and not spec.truncation:
            raise Refused(f"line {i} of the {what} is a truncated loop")
        if x["n_val"] not in NS:
            raise Refused(f"line {i} of the {what} is at an n outside {list(NS)}")
        reads = x["reads"]
        if not isinstance(reads, list) or not all(isinstance(e, dict) and _is_int(e.get("K")) for e in reads) or \
                sorted(e["K"] for e in reads) != list(spec.reads):
            raise Refused(f"line {i} of the {what} does not have reads at exactly K = {list(spec.reads)}")
        if not spec.truncation and any(e.get("truncated") is not False for e in reads):
            raise Refused(f"line {i} of the {what} has a truncated read")
    dup = sorted(k for k, c in Counter(str(x["loop_id"]) for x in lines).items() if c > 1)
    if dup:
        raise Refused(f"the {what} has loop ids on more than one line: {dup}")
    if any(c > 1 for c in Counter((str(x["instance_id"]), x["draw"], x["n_val"]) for x in lines).values()):
        raise Refused(f"the {what} has two loops in one (task, draw, n) cell")
    per_n = Counter(x["n_val"] for x in lines)
    if any(per_n[n] != spec.per_n for n in NS):
        raise Refused(f"the {what} does not have {spec.per_n} loops at each n")
    tasks = sorted({str(x["instance_id"]) for x in lines})
    if len(tasks) != spec.tasks:
        raise Refused(f"the {what} is not on {spec.tasks} tasks")
    per = Counter((str(x["instance_id"]), x["n_val"]) for x in lines)
    if any(per[(t, n)] != spec.per_task_n for t in tasks for n in NS):
        raise Refused(f"the {what} does not have {spec.per_task_n} loops per task and n")


def loop_unit(line: dict, spec: SetSpec) -> dict:
    """One loop's cumulative values at read 0 (all 0) and at each read, after the decisions entry's "Each loop and
    read" checks (and READINGS 2-3)."""
    lid = str(line["loop_id"])
    sig = line["sigma0_ll"]
    if not (_finite(sig) and sig > 0):
        raise Refused(f"loop {lid}: its σ0_ll is not a positive number")
    su = float(sig) / math.sqrt(int(line["n_val"]))
    prev = {**{k: 0.0 for k in ("vgain_SU", "E2_SU", "E1_SU", "vgain", "E2", "E1")}, **{k: 0 for k in COUNTS}}
    cum, trunc = {0: prev}, {0: False}
    by_k = {e["K"]: e for e in line["reads"]}
    for K in spec.reads:
        e = by_k[K]
        if e.get("incumbent") is None or e.get("K_read") is None:
            raise Refused(f"loop {lid}: its read at K = {K} has no incumbent")
        if not isinstance(e.get("truncated"), bool):
            raise Refused(f"loop {lid}: its read at K = {K} has no truncated flag")
        v = {}
        for f in ("vgain", "E2", "E1", *MEANS):
            if not _finite(e.get(f)):
                raise Refused(f"loop {lid}: its read at K = {K} has no finite {f}")
            v[f] = float(e[f])
        if abs(v["E1_SU"] - (v["vgain_SU"] - v["E2_SU"])) > SU_TOL:
            raise Refused(f"loop {lid}: at K = {K}, E1_SU is not vgain_SU − E2_SU")
        for s, nat in NAT_OF.items():
            if abs(v[s] - v[nat] / su) > SU_TOL:
                raise Refused(f"loop {lid}: at K = {K}, {s} is not {nat} / (σ0_ll / √n)")
        a, f_, u = (e.get(k) for k in COUNT_FIELDS)
        if not all(_is_int(x) and x >= 0 for x in (a, f_, u)) or u > a or f_ > a - u:
            raise Refused(f"loop {lid}: its read at K = {K} has accepted-edit counts that are not non-negative "
                          f"integers that nest")
        c = {**v, "accepted": a, "false": f_, "unresolved": u, "resolved": a - u}
        if any(c[k] < prev[k] for k in COUNTS):
            raise Refused(f"loop {lid}: a count falls from one read to the next (at K = {K})")
        if c["vgain"] < prev["vgain"] or c["vgain_SU"] < prev["vgain_SU"]:
            raise Refused(f"loop {lid}: the validation gain falls from one read to the next (at K = {K})")
        cum[K], trunc[K], prev = c, e["truncated"], c
    return {"loop_id": lid, "instance_id": str(line["instance_id"]), "draw": int(line["draw"]),
            "n_val": int(line["n_val"]), "truncated": bool(line["truncated"]), "su": su, "cum": cum,
            "trunc_read": trunc, "quality": line.get("quality")}


def keeps(u: dict, subset: str, K: int) -> bool:
    """Whether a subset keeps a loop at the read K (as ``loop_summary.keep``): every loop; not a truncated loop; not a
    loop whose read at K is flagged truncated. A phase keeps a loop by its end read."""
    if subset == "all":
        return True
    if subset == "no_truncated_loops":
        return not u["truncated"]
    if subset == "no_truncated_reads":
        return not u["trunc_read"][K]
    raise Refused(f"no subset {subset!r}")


def increment(u: dict, a: int, b: int) -> dict:
    """A loop's change from read a to read b in every value a phase uses."""
    return {k: u["cum"][b][k] - u["cum"][a][k] for k in INC}


# Part 2: the phases ---------------------------------------------------------------------------------------------------
def estimate(b: inf.Boot, loops: int) -> dict:
    """``{point, ci95, se, B, undefined}``: no interval or SE on fewer than 2 loops or without a point."""
    enough = loops >= 2 and b.point is not None
    return {"point": b.point, "ci95": inf._pair(b.interval(0.95)) if enough else None,
            "se": boot_se(b.reps) if enough else None, "B": b.B, "undefined": b.n_undefined}


def phase_boots(incs: list[dict], instance_ids: list[str], B: int, parts: tuple) -> dict[str, inf.Boot]:
    """Every value of one phase on the same replicates: the three means (``inference._wmean``) and the share and the
    FPR (``inference._ratio``)."""
    U = len(incs)
    W = inf.stream_weights(instance_ids, B, parts) if U else np.zeros((B, 0))

    def col(k: str) -> np.ndarray:
        return np.array([d[k] for d in incs], np.float64)

    out = {v: inf.Boot(float(col(v).mean()) if U else None, inf._wmean(W, col(v)), undefined="drop") for v in MEANS}
    out["E6"] = inf._ratio(W, col("E2"), col("vgain"))
    out["E4_fpr"] = inf._ratio(W, col("false"), col("resolved"))
    return out


def phase_row(units: list[dict], spec: SetSpec, n: int, a: int, b: int, subset: str, B: int) -> dict:
    us = [u for u in units if u["n_val"] == n and keeps(u, subset, b)]
    incs = [increment(u, a, b) for u in us]
    bs = phase_boots(incs, [u["instance_id"] for u in us], B, seed_parts(spec.name, n, a, b, subset))
    return {"set": spec.name, "arm": spec.arm, "n_val": n, "subset": subset, "phase": phase_id(a, b),
            "ph": phase_token(a, b), "proposals": f"{a + 1}-{b}", "from_K": a, "to_K": b, "loops": len(us),
            "instances": len({u["instance_id"] for u in us}), "seed_string": seed_string(spec.name, n, a, b, subset),
            **{v: estimate(bs[v], len(us)) for v in MEANS},
            "E6": {**estimate(bs["E6"], len(us)), "num_E2_nats": math.fsum(d["E2"] for d in incs),
                   "den_vgain_nats": math.fsum(d["vgain"] for d in incs)},
            "E4_fpr": {**estimate(bs["E4_fpr"], len(us)), "false": int(sum(d["false"] for d in incs)),
                       "resolved": int(sum(d["resolved"] for d in incs))}}


def phase_rows(units: list[dict], spec: SetSpec, B: int) -> list[dict]:
    return [phase_row(units, spec, n, a, b, sub, B) for n in NS for sub in spec.subsets for a, b in phases(spec)]


# the committed check files --------------------------------------------------------------------------------------------
def _boot_row(boot: dict, spec: SetSpec, n: int, K: int, subset: str) -> dict:
    rows = boot.get("rows") if isinstance(boot, dict) else None
    hit = [r for r in rows or [] if isinstance(r, dict) and r.get("namespace") == NAMESPACE and r.get("arm") == spec.arm
           and r.get("n_val") == n and r.get("K") == K and r.get("subset") == subset]
    if len(hit) != 1:
        raise Refused(f"the boot file has no single row for {spec.arm} at n = {n}, K = {K}, subset {subset}")
    return hit[0]


def _boot_point(row: dict, value: str, where: str) -> float:
    p = (row.get(value) or {}).get("point") if isinstance(row.get(value), dict) else None
    if not _finite(p):
        raise Refused(f"the boot file's {value} point {where} is not a number")
    return float(p)


def _e6_committed(summary: dict, experiment: str, n: int, K: int, subset: str, what: str) -> float:
    es = summary.get("estimands") if isinstance(summary, dict) else None
    hit = [e for e in es or [] if isinstance(e, dict) and e.get("experiment") == experiment
           and e.get("proposer_label") == LABEL and e.get("arm") == ARM and e.get("n_val") == n and e.get("K") == K]
    if len(hit) != 1:
        raise Refused(f"the {what} has no single estimand group for {experiment} at n = {n}, K = {K}")
    r = ((hit[0].get(subset) or {}).get("E6") or {}).get("ratio") if isinstance(hit[0].get(subset), dict) else None
    if not _finite(r):
        raise Refused(f"the {what}'s E6 ratio at n = {n}, K = {K}, subset {subset} is not a number")
    return float(r)


def _quality_blocks(summary: dict, what: str) -> dict[str, dict]:
    """The luna-flex F1 entries of a summary's ``quality.per_instance``, one per task."""
    try:
        pi = summary["quality"]["per_instance"]
        if not isinstance(pi, list):
            raise TypeError
    except (KeyError, TypeError):
        raise Refused(f"the {what} has no quality.per_instance list") from None
    ent = [e for e in pi if isinstance(e, dict) and e.get("proposer_label") == LABEL and e.get("arm") == ARM]
    ids = Counter(str(e.get("instance_id")) for e in ent)
    if any(c > 1 for c in ids.values()) or len({str(e.get("variant_id")) for e in ent}) != 1:
        raise Refused(f"the {what}'s quality.per_instance does not hold one luna-flex F1 variant, one entry per task")
    return {str(e["instance_id"]): e for e in ent}


def check_truncation(units: list[dict], boot: dict) -> list[dict]:
    """Per n and K, the subset file's truncated loops and reads against the boot file's ``all`` rows."""
    out = []
    for n in NS:
        for K in K300.reads:
            us = [u for u in units if u["n_val"] == n]
            tl, tr = sum(u["truncated"] for u in us), sum(u["trunc_read"][K] for u in us)
            row = _boot_row(boot, K300, n, K, "all")
            if (row.get("truncated_loops"), row.get("truncated_reads")) != (tl, tr):
                raise Refused(f"the k300 file's truncated loops or reads at n = {n}, K = {K} are not the boot file's")
            out.append({"n_val": n, "K": K, "truncated_loops": tl, "truncated_reads": tr})
    return out


def check_cumulative(units: list[dict], spec: SetSpec, rows: list[dict], boot: dict, e6_summary: dict,
                     e6_what: str) -> list[dict]:
    """The decisions entry's "The cumulative reads, reproduced", for one set, every n, subset and read."""
    out = []
    for n in NS:
        for sub in spec.subsets:
            for K in spec.reads:
                where = f"for {spec.name} at n = {n}, K = {K}, subset {sub}"
                us = [u for u in units if u["n_val"] == n and keeps(u, sub, K)]
                ph = [(a, b) for a, b in phases(spec) if b <= K]
                sums = []
                for u in us:
                    inc = [increment(u, a, b) for a, b in ph]
                    s = {k: math.fsum(d[k] for d in inc) for k in ("vgain_SU", "E2_SU", "E1_SU", "vgain", "E2")}
                    s.update({k: sum(d[k] for d in inc) for k in ("false", "resolved")})
                    if any(abs(s[v] - u["cum"][K][v]) > SU_TOL for v in MEANS):
                        raise Refused(f"loop {u['loop_id']}: its increments do not sum to its read {where}")
                    sums.append(s)
                row = _boot_row(boot, spec, n, K, sub)
                if row.get("loops") != len(us):
                    raise Refused(f"the boot file's row {where} counts other loops than this subset keeps")
                mean = {v: _mean(s[v] for s in sums) for v in MEANS}
                bp = {v: _boot_point(row, v, where) for v in MEANS}
                if any(mean[v] is None or abs(mean[v] - bp[v]) > SU_TOL for v in MEANS):
                    raise Refused(f"the summed increments' mean {where} is not the boot file's point")
                num, den = math.fsum(s["E2"] for s in sums), math.fsum(s["vgain"] for s in sums)
                e6 = num / den if den > 0 else None
                ce6 = _e6_committed(e6_summary, spec.run_id, n, K, sub, e6_what)
                if e6 is None or abs(e6 - ce6) > RATIO_TOL:
                    raise Refused(f"the summed increments' true share {where} is not the {e6_what}'s E6")
                fal, res = sum(s["false"] for s in sums), sum(s["resolved"] for s in sums)
                e4 = fal / res if res > 0 else None
                be4 = _boot_point(row, "E4_fpr", where)
                if e4 is None or abs(e4 - be4) > RATIO_TOL:
                    raise Refused(f"the summed increments' FPR {where} is not the boot file's point")
                prs = [r for r in rows if r["n_val"] == n and r["subset"] == sub and r["to_K"] <= K]
                keep_k = {u["loop_id"] for u in us}
                same = all({u["loop_id"] for u in units if u["n_val"] == n and keeps(u, sub, b)} == keep_k
                           for _, b in ph)
                psum = {v: None if any(r[v]["point"] is None for r in prs) else
                        math.fsum(r[v]["point"] for r in prs) for v in MEANS}
                out.append({"set": spec.name, "n_val": n, "subset": sub, "K": K, "loops": len(us),
                            "mean": mean, "boot_point": bp, "E6": e6, "E6_committed": ce6, "E4_fpr": e4,
                            "E4_fpr_boot": be4, "false": fal, "resolved": res, "E2_nats_sum": num,
                            "vgain_nats_sum": den, "phases_share_loops": same, "phase_means_sum": psum})
    return out


def check_printed(cum: list[dict], fpr_summary: dict, printed: dict) -> list[dict]:
    """The decisions entry's "Printed numbers, reproduced": the main loops at K = 100."""
    try:
        r23 = {int(r["n_val"]): r for r in fpr_summary["rows"]}
    except (KeyError, TypeError, ValueError):
        raise Refused("R23's summary has no readable rows") from None
    out = []
    for n in NS:
        c = next(x for x in cum if x["set"] == "grid" and x["n_val"] == n and x["subset"] == "all" and x["K"] == 100)
        t = r23.get(n) or {}
        if (t.get("false"), t.get("accepted_resolved")) != (c["false"], c["resolved"]):
            raise Refused(f"the main loops' false and resolved accepted counts at n = {n}, K = 100 are not R23's")
        if (c["false"], c["resolved"]) != tuple(printed["fpr_counts"][n]):
            raise Refused(f"the main loops' false and resolved accepted counts at n = {n}, K = 100 are not C17's")
        texts = {"e6": _fixed(c["E6"], 4), "e1": _fixed(c["mean"]["E1_SU"], 4), "e2": _signed(c["mean"]["E2_SU"], 2)}
        for k, txt in texts.items():
            if txt != printed[k][n]:
                raise Refused(f"the main loops' {k} at n = {n}, K = 100 does not print as the paper prints it")
        out.append({"n_val": n, "false": c["false"], "resolved": c["resolved"], **{f"{k}_text": v for k, v in
                                                                                   texts.items()}})
    return out


# the labels -----------------------------------------------------------------------------------------------------------
def labels(admission: dict, pilot: dict, tasks: list[str], expected: dict | None = None) -> tuple[dict, dict, dict]:
    """Each task's measured climb type and pilot flag, with the decisions entry's "The labels" checks."""
    exp = LABELS if expected is None else expected
    if not isinstance(admission, dict):
        raise Refused("the admission record is not a JSON object")
    try:
        st = m3.strata(admission)
    except SystemExit:
        raise Refused("the admission record's admitted list cannot be read as climb types "
                      "(analysis.m3_instances.strata refused)") from None
    climb = {i: s for s, ids in st.items() for i in ids}
    if {s: len(ids) for s, ids in st.items()} != dict(exp["climb_sizes"]) or \
            climb.get(exp["two_step_pin"]) != "two_step":
        raise Refused(f"the climb types are not {dict(exp['climb_sizes'])} with {exp['two_step_pin']} two-step")
    if sorted(climb) != sorted(tasks):
        raise Refused("the admission record's admitted tasks are not the grid's tasks")
    if sorted(TASK_ORDER) != sorted(tasks) or len(set(TASK_ORDER)) != len(TASK_ORDER):
        raise Refused("Table S2.1's order does not list exactly the grid's tasks")
    blocks = _quality_blocks(pilot, "pilot summary")
    if sorted(blocks) != sorted(tasks):
        raise Refused("the pilot summary's luna-flex F1 tasks are not the grid's tasks")
    rate = {}
    for t, e in blocks.items():
        x, N = e.get("improving"), e.get("labelled")
        if not (_is_int(x) and _is_int(N) and 0 <= x <= N and N > 0):
            raise Refused(f"the pilot summary's counts for {t} are not 0 ≤ improving ≤ labelled with labelled > 0")
        rate[t] = Fraction(x, N)
    flagged = {t: is_flagged(blocks[t]["improving"], blocks[t]["labelled"]) for t in blocks}
    fl = sorted(t for t, f in flagged.items() if f)
    if fl != sorted(exp["flagged"]):
        raise Refused(f"the pilot-flagged tasks are not S2.6's {len(exp['flagged'])}")
    lo, hi = min(rate.values()), max(rate.values())
    lo_ids, hi_ids = sorted(t for t in rate if rate[t] == lo), sorted(t for t in rate if rate[t] == hi)
    if lo_ids != [exp["pilot_min"][0]] or _fixed(float(lo), 3) != exp["pilot_min"][1]:
        raise Refused(f"the lowest pilot rate is not {exp['pilot_min'][0]}'s alone at {exp['pilot_min'][1]}")
    if hi_ids != [exp["pilot_max"][0]] or _fixed(float(hi), 3) != exp["pilot_max"][1]:
        raise Refused(f"the highest pilot rate is not {exp['pilot_max'][0]}'s alone at {exp['pilot_max'][1]}")
    rec = {"climb_sizes": {s: len(ids) for s, ids in st.items()}, "flagged": fl, "flagged_count": len(fl),
           "pilot_min": {"id": lo_ids[0], "text": _fixed(float(lo), 3)},
           "pilot_max": {"id": hi_ids[0], "text": _fixed(float(hi), 3)},
           "pilot_counts": {t: [blocks[t]["improving"], blocks[t]["labelled"]] for t in sorted(blocks)}}
    return climb, flagged, rec


# Part 3: the tasks ----------------------------------------------------------------------------------------------------
def _quality(u: dict) -> tuple[int, int]:
    q = u["quality"]
    x, N = (q.get("n_improving"), q.get("n_labelled")) if isinstance(q, dict) else (None, None)
    if not (_is_int(x) and _is_int(N) and 0 <= x <= N):
        raise Refused(f"loop {u['loop_id']}: its quality counts are not 0 ≤ n_improving ≤ n_labelled")
    return x, N


def task_rows(units: list[dict], climb: dict, flagged: dict) -> list[dict]:
    """One row per task and n (Table S2.1's order within each n), from the grid's loops read at K = 100."""
    rows = []
    for n in NS:
        for t in TASK_ORDER:
            us = [u for u in units if u["n_val"] == n and u["instance_id"] == t]
            c = [u["cum"][TASK_K] for u in us]
            q = [_quality(u) for u in us]
            num, den = math.fsum(x["E2"] for x in c), math.fsum(x["vgain"] for x in c)
            imp, lab = sum(x for x, _ in q), sum(N for _, N in q)
            fal, res, acc = (sum(x[k] for x in c) for k in ("false", "resolved", "accepted"))
            rows.append({"n_val": n, "instance_id": t, "climb_type": climb[t], "pilot_flagged": flagged[t],
                         "loops": len(us), "e6": num / den if den > 0 else None,
                         "e1_mean_SU": _mean(x["E1_SU"] for x in c), "p_improve": imp / lab if lab > 0 else None,
                         "improving": imp, "labelled": lab, "e4_fpr": fal / res if res > 0 else None,
                         "accepted": acc, "resolved": res, "false": fal,
                         "vgain_mean_SU": _mean(x["vgain_SU"] for x in c), "e2_mean_SU": _mean(x["E2_SU"] for x in c),
                         "vgain_nats_sum": den, "e2_nats_sum": num})
    return rows


def _extreme(rows: list[dict], key: str, pick) -> dict | None:
    vals = [r[key] for r in rows if r[key] is not None]
    if not vals:
        return None
    v = pick(vals)
    ids = sorted(r["instance_id"] for r in rows if r[key] == v)
    return {"value": v, "ids": ids, "id": ids[0]}


def extremes(rows: list[dict]) -> list[dict]:
    """Per n: the smallest and largest defined share and the smallest mean validation gain, each with every task at
    that value and the lowest of their ids; the tasks whose share or FPR is undefined."""
    out = []
    for n in NS:
        rs = [r for r in rows if r["n_val"] == n]
        und = sorted(r["instance_id"] for r in rs if r["e6"] is None)
        out.append({"n_val": n, "e6_min": _extreme(rs, "e6", min), "e6_max": _extreme(rs, "e6", max),
                    "vg_min": _extreme(rs, "vgain_mean_SU", min), "undefined": len(und), "undefined_ids": und,
                    "e4_undefined_ids": sorted(r["instance_id"] for r in rs if r["e4_fpr"] is None)})
    return out


def check_tasks(rows: list[dict], units: list[dict], grid_summary: dict, f1c_summary: dict, boot: dict,
                cum: list[dict], printed: dict) -> dict:
    """The decisions entry's "The tasks" checks."""
    pooled = {}
    for t in TASK_ORDER:
        q = [_quality(u) for u in units if u["instance_id"] == t]
        pooled[t] = (sum(x for x, _ in q), sum(N for _, N in q))
    gb, fb = _quality_blocks(grid_summary, "grid summary"), _quality_blocks(f1c_summary, "f1-controls summary")
    for t in TASK_ORDER:
        r = next(x for x in rows if x["n_val"] == TASK_N and x["instance_id"] == t)
        g, f = gb.get(t), fb.get(t)
        if g is None or f is None:
            raise Refused(f"the grid or f1-controls summary has no luna-flex F1 entry for {t}")
        there = (g.get("by_n") or {}).get(str(TASK_N)) if isinstance(g.get("by_n"), dict) else None
        if (r["p_improve"] is None) != (there is None) or \
                (there is not None and (not _finite(there) or abs(r["p_improve"] - there) > RATIO_TOL)):
            raise Refused(f"{t}'s rate at n = {TASK_N} is not the grid summary's by_n")
        for what, b in (("grid", g), ("f1-controls", f)):
            if (b.get("improving"), b.get("labelled")) != pooled[t]:
                raise Refused(f"{t}'s improving and labelled counts over the three n are not the {what} summary's")
        p, x, N = f.get("p_improve"), *pooled[t]
        if not _finite(p) or N == 0 or abs(x / N - p) > RATIO_TOL:
            raise Refused(f"{t}'s rate over the three n is not the f1-controls summary's p_improve")
    rates = {t: x / N for t, (x, N) in pooled.items() if N > 0}
    lo, hi = _fixed(min(rates.values()), 3), _fixed(max(rates.values()), 3)
    if (lo, hi) != tuple(printed["c39"]):
        raise Refused("the lowest and highest rates over the three n do not print as C39's")
    rs = [r for r in rows if r["n_val"] == TASK_N]
    c = next(x for x in cum if x["set"] == "grid" and x["n_val"] == TASK_N and x["subset"] == "all"
             and x["K"] == TASK_K)
    num, den = math.fsum(r["e2_nats_sum"] for r in rs), math.fsum(r["vgain_nats_sum"] for r in rs)
    if den <= 0 or abs(num / den - c["E6_committed"]) > RATIO_TOL:
        raise Refused(f"the tasks' summed gains at n = {TASK_N} do not give back the pooled share")
    if (sum(r["false"] for r in rs), sum(r["resolved"] for r in rs)) != (c["false"], c["resolved"]):
        raise Refused(f"the tasks' summed counts at n = {TASK_N} do not give back the pooled FPR counts")
    e1 = _mean(r["e1_mean_SU"] for r in rs)
    bp = _boot_point(_boot_row(boot, GRID, TASK_N, TASK_K, "all"), "E1_SU", f"at n = {TASK_N}, K = {TASK_K}")
    if abs(e1 - bp) > SU_TOL:
        raise Refused(f"the mean of the tasks' optimism at n = {TASK_N} is not the boot file's point")
    return {"n_val": TASK_N, "rates_by_n_match": True, "counts_match": ["grid summary", "f1-controls summary"],
            "pooled_counts": {t: list(pooled[t]) for t in TASK_ORDER}, "c39_texts": [lo, hi],
            "share_from_tasks": num / den, "share_committed": c["E6_committed"], "false": c["false"],
            "resolved": c["resolved"], "mean_task_optimism": e1, "boot_E1_SU": bp}


# the whole reading ----------------------------------------------------------------------------------------------------
def analyse(grid_lines: list[dict], k300_lines: list[dict], *, admission: dict, pilot: dict, boot: dict,
            grid_summary: dict, k300_summary: dict, fpr_summary: dict, f1c_summary: dict, B: int = B_FIXED,
            printed: dict | None = None, expected_labels: dict | None = None) -> dict:
    """The summary from the two loops files' lines and the parsed label and check files. ``printed`` and
    ``expected_labels`` default to ``PRINTED`` and ``LABELS`` (the tests pass their own)."""
    printed = PRINTED if printed is None else printed
    check_shape(grid_lines, GRID)
    check_shape(k300_lines, K300)
    both = {str(x["loop_id"]) for x in grid_lines} & {str(x["loop_id"]) for x in k300_lines}
    if both:
        raise Refused(f"loops in both files: {sorted(both)}")
    units = {"grid": [loop_unit(x, GRID) for x in grid_lines], "k300": [loop_unit(x, K300) for x in k300_lines]}
    trunc = check_truncation(units["k300"], boot)
    tasks = sorted({u["instance_id"] for u in units["grid"]})
    climb, flagged, label_rec = labels(admission, pilot, tasks, expected_labels)
    rows = {s.name: phase_rows(units[s.name], s, B) for s in SETS}
    cum = (check_cumulative(units["grid"], GRID, rows["grid"], boot, grid_summary, "grid summary")
           + check_cumulative(units["k300"], K300, rows["k300"], boot, k300_summary, "k300 summary"))
    pr = check_printed(cum, fpr_summary, printed)
    trows = task_rows(units["grid"], climb, flagged)
    tcheck = check_tasks(trows, units["grid"], grid_summary, f1c_summary, boot, cum, printed)
    sets = {s.name: {"arm": s.arm, "run_id": s.run_id, "K": s.K, "reads": list(s.reads),
                     "phases": [phase_id(a, b) for a, b in phases(s)], "subsets": list(s.subsets),
                     "loops": s.lines, "tasks": sorted({u["instance_id"] for u in units[s.name]}),
                     "loops_per_n": s.per_n, "loops_per_task_and_n": s.per_task_n} for s in SETS}
    phase_list = rows["grid"] + rows["k300"]
    return {"format": FORMAT, "reading": READING, "experiment": EXPERIMENT, "role": ROLE, "exploratory": True,
            "statistic": STATISTIC, "statistic_source": STATISTIC_SOURCE, "bootstrap": BOOTSTRAP_TEXT,
            "interval": INTERVAL_TEXT, "se": SE_TEXT, "B": B, "seed": inf.SEED,
            "seed_strings": [r["seed_string"] for r in phase_list], "sets": sets, "phases": phase_list,
            "task_order": list(TASK_ORDER), "task_K": TASK_K, "tasks": trows, "task_extremes": extremes(trows),
            "checks": {"status": "passed", "tolerances": {"SU": SU_TOL, "ratio": RATIO_TOL},
                       "loops_and_reads": {"loops": len(units["grid"]) + len(units["k300"]),
                                           "reads": sum(len(s.reads) * s.lines for s in SETS)},
                       "k300_truncation": trunc, "cumulative": cum, "printed": pr, "tasks": tcheck,
                       "labels": label_rec},
            "readings": list(READINGS), "does_not_show": list(DOES_NOT_SHOW)}


# files and git --------------------------------------------------------------------------------------------------------
def _rel(p) -> str:
    """A path relative to the repository root (POSIX); outside it, only its name (no absolute or home path)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"{OUTSIDE}/{Path(p).name}"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _committed_unchanged(path: Path) -> bool | None:
    """Whether a file of this checkout is tracked by git and unchanged against HEAD; None outside the repository."""
    try:
        rel = Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None
    try:
        tracked = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "--error-unmatch", "--", rel],
                                 capture_output=True, timeout=60)
        clean = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--quiet", "HEAD", "--", rel],
                               capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return tracked.returncode == 0 and clean.returncode == 0


GIT_ERROR_TEXT = "GitStateError (its message is left out: it can hold git's stderr and a path)"


def git_record() -> dict:
    """``loop_summary.git_info``, its error message (which can hold a path) replaced by its type only."""
    g = dict(ls.git_info())
    if g.get("error") is not None:
        g["error"] = GIT_ERROR_TEXT
    return g


def _packages() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def _read_input(role: str, path: Path, check_git: bool) -> tuple[bytes, dict]:
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise Refused(f"the {role} file cannot be read ({type(e).__name__})") from None
    committed = _committed_unchanged(path)
    if check_git and committed is not True:
        raise Refused(f"the {role} file is not tracked and unchanged against HEAD")
    sha = _sha(raw)
    return raw, {"role": role, "path": _rel(path), "sha256": sha, "committed_unchanged": committed,
                 "sha256_in_entry": ENTRY_SHA256[role], "matches_entry": sha.startswith(ENTRY_SHA256[role])}


def _json(raw: bytes, role: str) -> dict:
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Refused(f"the {role} file is not UTF-8 JSON") from None
    if not isinstance(d, dict):
        raise Refused(f"the {role} file is not a JSON object")
    return d


COMMAND_FORM = ("effective: rebuilt from the parsed arguments, with defaults filled in and paths relative to the "
                "repository root; argv holds the arguments as typed, each path value relative to the repository root")


def typed_args(argv: list[str], paths: tuple = ()) -> list[str]:
    """The arguments as typed, for ``meta.json``: a value that is one of the parsed ``paths`` or looks absolute is
    written by ``_rel`` (also in the ``--flag=value`` form); other tokens are kept as typed."""
    def safe(v: str) -> str:
        p = Path(v)
        if p.is_absolute() or p.drive or v.startswith(("/", "\\", "~")) or \
                any(q is not None and p == Path(q) for q in paths):
            return _rel(p.expanduser()) if v.startswith("~") else _rel(p)
        return v

    out = []
    for t in argv:
        t = str(t)
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
            out.append(f"{k}={safe(v)}")
        else:
            out.append(t if t.startswith("-") else safe(t))
    return out


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 4) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def _s(x, d: int = 4) -> str:
    return "—" if x is None else f"{x:+.{d}f}"


def _ci(e: dict, d: int = 4) -> str:
    iv = e.get("ci95")
    return "—" if not iv or iv[0] is None or iv[1] is None else f"[{iv[0]:.{d}f}, {iv[1]:.{d}f}]"


def _climb(c: str) -> str:
    return c.replace("_", "-")


def _ext(e: dict | None, sign: bool = False) -> str:
    if e is None:
        return "none defined"
    return f"{(_s if sign else _f)(e['value'])} ({', '.join(e['ids'])})"


def render(summary: dict, meta: dict) -> str:
    """summary.md."""
    ins = {x["role"]: x for x in meta["inputs"]}
    L = [f"# {READING}: the gains along the loop, by phase and by task (exploratory)", "",
         f"**Role: {summary['role']}.** Parts 2 and 3 of analysis C2 were not pre-registered: they were chosen after "
         f"the results were read, to answer the reviews of 2026-12-09, and were defined before first use "
         f"({STATISTIC_SOURCE}). They are described, never tested. Part 1 (C106) is read from committed summaries by "
         f"the numbers build; this run reproduces those cumulative reads only as checks.", "",
         f"Run `{meta['run_id']}`, from `{ins['loops']['path']}` (sha256 `{ins['loops']['sha256']}`) and "
         f"`{ins['k300_loops']['path']}` (sha256 `{ins['k300_loops']['sha256']}`); B = {summary['B']:,}.", "",
         "## The definitions (verbatim from the decisions entry)", ""]
    L += [f"> {x}" + ("" if i == len(summary["statistic"]["part2"]) - 1 else LF + ">")
          for i, x in enumerate(summary["statistic"]["part2"])]
    L += ["", "Bootstrap:", ""] + [f"> {x}" + ("" if i == len(summary["statistic"]["part2_bootstrap"]) - 1 else
                                              LF + ">") for i, x in enumerate(summary["statistic"]["part2_bootstrap"])]
    L += ["", "Part 3:", ""] + [f"> {x}" + ("" if i == len(summary["statistic"]["part3"]) - 1 else LF + ">")
                                for i, x in enumerate(summary["statistic"]["part3"])]
    L += ["", f"- *Bootstrap:* {BOOTSTRAP_TEXT}.", f"- *Interval:* {INTERVAL_TEXT}.", f"- *SE:* {SE_TEXT}.", "",
          "## Part 2: the gain in each phase", "",
          "Each value is the change over the phase's proposals (counted as K counts them): the mean over the "
          "phase's loops in SU, and the true share and FPR as ratios of sums. \"—\": no point (the summed "
          "denominator is 0 or less) or, for an interval, fewer than 2 loops.", ""]
    for s in SETS:
        for sub in s.subsets:
            L += [f"### `{s.name}` ({s.arm}), subset `{sub}`", "",
                  "| n | proposals | loops | validation gain, SU | 95% interval | true gain, SU | 95% interval | "
                  "optimism, SU | 95% interval | true share | 95% interval | FPR | 95% interval | false / resolved | "
                  "undefined replicates (share, FPR) |",
                  "|---:|---|---:|---:|---|---:|---|---:|---|---:|---|---:|---|---:|---:|"]
            for r in summary["phases"]:
                if r["set"] != s.name or r["subset"] != sub:
                    continue
                L.append(f"| {r['n_val']:,} | {r['proposals']} | {r['loops']} | {_s(r['vgain_SU']['point'])} | "
                         f"{_ci(r['vgain_SU'])} | {_s(r['E2_SU']['point'])} | {_ci(r['E2_SU'])} | "
                         f"{_s(r['E1_SU']['point'])} | {_ci(r['E1_SU'])} | {_f(r['E6']['point'])} | {_ci(r['E6'])} | "
                         f"{_f(r['E4_fpr']['point'])} | {_ci(r['E4_fpr'])} | {r['E4_fpr']['false']} / "
                         f"{r['E4_fpr']['resolved']} | {r['E6']['undefined']}, {r['E4_fpr']['undefined']} of "
                         f"{summary['B']:,} |")
            L.append("")
    notes = []
    for c in summary["checks"]["cumulative"]:
        if not c["phases_share_loops"]:
            loops = [r["loops"] for r in summary["phases"] if r["set"] == c["set"] and r["n_val"] == c["n_val"]
                     and r["subset"] == c["subset"] and r["to_K"] <= c["K"]]
            notes.append(f"- `{c['set']}`, subset `{c['subset']}`, n = {c['n_val']:,}: the phases up to K = {c['K']} "
                         f"have {', '.join(map(str, loops))} loops, so their phase means do not add up to the "
                         f"K = {c['K']} mean.")
    L += ["Phase means against the cumulative mean: " + ("every phase up to each read keeps the same loops, so the "
                                                         "phase means add up to the cumulative mean." if not notes
                                                         else "where the phases do not keep the same loops:"), ""]
    L += notes + ([""] if notes else [])
    L += ["## Part 3: one row per task (read at K = 100)", "",
          f"Tasks in Table S2.1's order; \"flagged\" marks the tasks whose pilot rate was below 10%. The rates are "
          f"at the row's n, while S2.6 and S7.5 pool over n. Points only; \"—\": undefined (a summed validation gain, "
          f"or a resolved accepted count, of 0 or less).", ""]
    for n in NS:
        L += [f"### n = {n:,}", "",
              "| Task | Measured climb type | Pilot-flagged | loops | true share | mean validation gain, SU | "
              "optimism, SU | P(ΔT > δ) | FPR | mean true gain, SU | accepted | false / resolved |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in summary["tasks"]:
            if r["n_val"] != n:
                continue
            L.append(f"| {r['instance_id']} | {_climb(r['climb_type'])} | {'flagged' if r['pilot_flagged'] else ''} | "
                     f"{r['loops']} | {_f(r['e6'])} | {_s(r['vgain_mean_SU'])} | {_s(r['e1_mean_SU'])} | "
                     f"{_f(r['p_improve'])} | {_f(r['e4_fpr'])} | {_s(r['e2_mean_SU'])} | {r['accepted']} | "
                     f"{r['false']} / {r['resolved']} |")
        x = next(e for e in summary["task_extremes"] if e["n_val"] == n)
        L += ["", f"Smallest mean validation gain: {_ext(x['vg_min'], True)} SU. Smallest and largest share: "
                  f"{_ext(x['e6_min'])}; {_ext(x['e6_max'])}. Shares undefined: "
                  f"{', '.join(x['undefined_ids']) or 'none'}. FPRs undefined: "
                  f"{', '.join(x['e4_undefined_ids']) or 'none'}.", ""]
    ck = summary["checks"]
    L += ["## Checks (each passed; a failed check refuses the run)", "",
          f"- Shapes: `grid` {GRID.lines} lines ({GRID.per_n} per n, {GRID.per_task_n} per task and n, {GRID.tasks} "
          f"tasks, no truncation); `k300` {K300.lines} lines ({K300.per_n} per n, {K300.per_task_n} per task and n, "
          f"{K300.tasks} tasks); no loop in both files.",
          f"- Every loop and read ({ck['loops_and_reads']['loops']} loops, {ck['loops_and_reads']['reads']} reads): "
          f"E1_SU = vgain_SU − E2_SU and each SU field = its nats field / (σ0_ll / √n) within {SU_TOL:g} SU; no count "
          f"and no validation gain falls.",
          "- The k300 file's truncated loops and reads per n and K equal the boot file's `all` rows: " + "; ".join(
              f"n = {t['n_val']:,}, K = {t['K']}: {t['truncated_loops']} and {t['truncated_reads']}"
              for t in ck["k300_truncation"]) + ".",
          f"- The cumulative reads ({len(ck['cumulative'])} set, n, subset and read cells): each loop's increments sum "
          f"to its read; their mean equals the boot file's point within {SU_TOL:g} SU; their true share equals the "
          f"committed E6 and their FPR the boot file's within {RATIO_TOL:g}.",
          "- Printed numbers (the main loops at K = 100): " + "; ".join(
              f"n = {p['n_val']:,}: {p['false']:,} of {p['resolved']:,} (R23, C17), share {p['e6_text']}, optimism "
              f"{p['e1_text']}, true gain {p['e2_text']}" for p in ck["printed"]) + ".",
          f"- Tasks: each rate at n = {TASK_N:,} equals the grid summary's by_n; the counts over the three n equal "
          f"the grid and f1-controls summaries' (C39's range prints {ck['tasks']['c39_texts'][0]} to "
          f"{ck['tasks']['c39_texts'][1]}); the tasks' sums give back the pooled share and FPR counts, and their "
          f"mean optimism the boot file's point.",
          f"- Labels: climb types {ck['labels']['climb_sizes']}; flagged {', '.join(ck['labels']['flagged'])} "
          f"({ck['labels']['flagged_count']}); pilot rates from {ck['labels']['pilot_min']['text']} "
          f"({ck['labels']['pilot_min']['id']}) to {ck['labels']['pilot_max']['text']} "
          f"({ck['labels']['pilot_max']['id']}).", ""]
    L += ["## What this does not show", ""] + [f"- {x}" for x in DOES_NOT_SHOW]
    L += ["", "## Claude's readings", ""] + [f"{i}. {x}" for i, x in enumerate(READINGS, 1)]
    L += ["", "## Provenance", "",
          f"- git commit `{meta['git'].get('commit')}`, dirty (tracked) {meta['git'].get('dirty_tracked')}, "
          f"untracked code {meta['git'].get('untracked_code')}; PREREG.md sha256 `{meta['prereg']['sha256']}`.",
          *[f"- Input `{x['role']}`: `{x['path']}` sha256 `{x['sha256']}` (committed unchanged: "
            f"{x['committed_unchanged']}; matches the entry's: {x['matches_entry']})." for x in meta["inputs"]],
          *[f"- `{k}` sha256 `{v}`." for k, v in meta["code_sha256"].items()],
          f"- Command (effective: rebuilt from the parsed arguments, defaults filled in): `{meta['command']}`.", ""]
    return LF.join(L)


def _command(run_id: str, paths: dict, out: Path) -> str:
    flags = {"loops": "--loops", "k300_loops": "--k300-loops", "admission": "--admission",
             "pilot_summary": "--pilot-summary", "boot_summary": "--boot-summary", "grid_summary": "--grid-summary",
             "k300_summary": "--k300-summary", "fpr_summary": "--fpr-summary",
             "f1_controls_summary": "--f1-controls-summary"}
    return (f"uv run python -m analysis.m4_loop_phases --run-id {run_id} "
            + " ".join(f"{flags[k]} {_rel(p)}" for k, p in paths.items()) + f" --out {_rel(out)}")


def run(run_id: str, loops: Path, k300_loops: Path, *, out: Path | None = None, admission: Path = ADMISSION,
        pilot_summary: Path = PILOT_SUMMARY, boot_summary: Path = BOOT_SUMMARY, grid_summary: Path = GRID_SUMMARY,
        k300_summary: Path = K300_SUMMARY, fpr_summary: Path = FPR_SUMMARY, f1_controls_summary: Path = F1C_SUMMARY,
        check_git: bool = True, argv: list[str] | None = None) -> dict:
    """One reading: summary.json, summary.md and meta.json in ``out`` (default ``results/m4-loop-phases/<run_id>``).
    Returns the loops files' line counts and paths, and each written file's repository-relative path and sha256 (what
    ``main`` prints). ``check_git`` False skips the committed-and-unchanged refusal (``argv``: as typed, for
    meta.json)."""
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    paths = {"loops": Path(loops), "k300_loops": Path(k300_loops), "admission": Path(admission),
             "pilot_summary": Path(pilot_summary), "boot_summary": Path(boot_summary),
             "grid_summary": Path(grid_summary), "k300_summary": Path(k300_summary), "fpr_summary": Path(fpr_summary),
             "f1_controls_summary": Path(f1_controls_summary)}
    raws, inputs = {}, []
    for role, p in paths.items():
        raws[role], rec = _read_input(role, p, check_git)
        inputs.append(rec)
    grid_lines, k300_lines = parse_lines(raws["loops"], "loops"), parse_lines(raws["k300_loops"], "k300 loops")
    inputs[0]["lines"], inputs[1]["lines"] = len(grid_lines), len(k300_lines)
    js = {role: _json(raws[role], role) for role in list(paths)[2:]}
    summary = analyse(grid_lines, k300_lines, admission=js["admission"], pilot=js["pilot_summary"],
                      boot=js["boot_summary"], grid_summary=js["grid_summary"], k300_summary=js["k300_summary"],
                      fpr_summary=js["fpr_summary"], f1c_summary=js["f1_controls_summary"], B=B_FIXED)
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "reading": READING, "format": FORMAT,
            "generated_by": "analysis/m4_loop_phases.py", "role": ROLE, "exploratory": True,
            "statistic_source": STATISTIC_SOURCE, "git": git_record(),
            "prereg": {"path": "PREREG.md", "sha256": _sha(PREREG_PATH.read_bytes())},
            "code_sha256": {c: _sha((REPO_ROOT / c).read_bytes()) for c in CODE},
            "command": _command(run_id, paths, out), "command_form": COMMAND_FORM,
            "argv": None if argv is None else typed_args(argv, (*paths.values(), out)),
            "packages": _packages(), "inputs": inputs,
            "input_runs": sorted({str(x["run_id"]) for x in grid_lines + k300_lines}),
            "settings": {"sets": {s.name: {"arm": s.arm, "reads": list(s.reads), "subsets": list(s.subsets)}
                                  for s in SETS}, "B": B_FIXED, "seed": inf.SEED, "seed_part": SEED_PART,
                         "task_K": TASK_K, "task_n": TASK_N, "tolerances": {"SU": SU_TOL, "ratio": RATIO_TOL}},
            "out": _rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": _sha(sj), "summary.md": _sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((_rel(out / name), _sha(b)))
    return {"read": [(len(grid_lines), inputs[0]["path"]), (len(k300_lines), inputs[1]["path"])], "written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", type=Path, required=True, help="the committed loops.jsonl of the luna F1 grid")
    ap.add_argument("--k300-loops", type=Path, required=True, help="the committed loops.jsonl of the K = 300 subset")
    ap.add_argument("--out", type=Path, default=None, help="default results/m4-loop-phases/<run_id>")
    ap.add_argument("--admission", type=Path, default=ADMISSION, help="the admission record (climb types)")
    ap.add_argument("--pilot-summary", type=Path, default=PILOT_SUMMARY, help="the pilot's summary (the flags)")
    ap.add_argument("--boot-summary", type=Path, default=BOOT_SUMMARY, help="R30's bootstrap summary (checks)")
    ap.add_argument("--grid-summary", type=Path, default=GRID_SUMMARY, help="the grid's summary (checks)")
    ap.add_argument("--k300-summary", type=Path, default=K300_SUMMARY, help="the K = 300 subset's summary (checks)")
    ap.add_argument("--fpr-summary", type=Path, default=FPR_SUMMARY, help="R23's summary (checks)")
    ap.add_argument("--f1-controls-summary", type=Path, default=F1C_SUMMARY, help="C39's source (checks)")
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        res = run(a.run_id, a.loops, a.k300_loops, out=a.out, admission=a.admission, pilot_summary=a.pilot_summary,
                  boot_summary=a.boot_summary, grid_summary=a.grid_summary, k300_summary=a.k300_summary,
                  fpr_summary=a.fpr_summary, f1_controls_summary=a.f1_controls_summary, argv=typed)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value
        print(f"failed: {type(e).__name__}", file=sys.stderr)
        return 3
    for count, path in res["read"]:
        print(f"read {count} lines from {path}")
    for path, sha in res["written"]:
        print(f"wrote {path} sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
