"""The G3 runner: every confirmatory claim of the project judged once (runbook section 3, gap 1; section 6.1;
``docs/g3-interface.md``, sha256 ``cdb28369461a0d86efcf2a584a485c4b67998a7da468e4f9390c757aa8bc6974``, with its
sections 15 and 16)::

    uv run python -m analysis.g3_runner run --run-id <id> --prereg-version <64-hex> --commit <40-hex>
        --runlist FILE --runlist-sha256 HEX --real-eval FILE --real-eval-sha256 HEX --top2 FILE --top2-sha256 HEX
        --h1h2 FILE --h1h2-sha256 HEX [--h1h2-commit <40-hex>]
        --scm-eval-out DIR --scm-replicates DIR --real-eval-out DIR --real-replicates DIR
        --current RUN=FILE [--current RUN=FILE ...] [--raw-root DIR] [--committed-root DIR] [--copies-root DIR]
    uv run python -m analysis.g3_runner b6-check --runlist FILE --runlist-sha256 HEX --scm-eval-out DIR
        --scm-replicates DIR --current RUN=FILE [--current RUN=FILE ...] [--raw-root DIR] --err FILE
    uv run python -m analysis.g3_runner run --run-id dry-<id> --synthetic-root DIR --h1h2 FILE --h1h2-sha256 HEX
        [--bootstrap B]
    uv run python -m analysis.g3_runner register --err FILE

**What it computes** (interface sections 5-8, 12.2): one Holm run over the 8 primary tests on each of two methods,
the bootstrap and the mixed model (``inference.decide``), and one Benjamini-Hochberg run over the 17 secondary members
(``inference.bh_decide``), in the family order of interface section 7. Every statistic is a frozen function's
(``analysis/inference.py``, ``analysis/mixed_model.py``) or a post-freeze reader's (``analysis/post_freeze.py``,
``analysis/online_fpr.py``); this module adds no statistic beyond interface section 16's rounding of members 12-17's
point and replicates (``fpr_member``). H1's slope, H2's share and luna against C3-TPE come from the H1/H2 module's
output file (interface section 4.4), read, never imported (runbook S7): its bootstrap replicates
(their sha256 recomputed) and its mixed fits become ``inference.Boot`` and ``inference.Wald`` / ``MixedFailed``.
H3 and member 5-7 read B6's confirmatory SCM evaluation, τ and H4 read it and A7's real evaluation, each after B7's
version check and B1's completeness check; H3's mixed side and H4's counts take the per-edit points of
``gates.evaluate.matched_points`` on the same inputs (the loop records and the copied result files). F0 against F1
and the members built from loop rows take the run-id list's selections (interface 2.1) through interface 3.1's chain.

**The order** (interface 5.4): checks before any loop record is read (each a refusal, exit 2: the arguments, the
output folder not existing yet, the PREREG version, the clean checkout at ``--commit``, the four frozen files, the
input files' sha256, the run-id list's form, ``--current``); the output folder is made only once all of them pass, so
a refusal leaves the run id free (its ``errors.txt`` goes to ``<run_id>.refused-<UTC stamp>/`` beside it); then B6's
stop conditions (``analysis/g3_b6.py``), three true-or-false lines, stopping on any false; then the H1/H2 file's
content, the run-id list's H1/H2 runs, the real-evaluation file, ``top2.json``'s export, the families' sizes (each a
stop and ask, exit 3); then the readings.

**Refusals inside the readings** (runbook S6): only PREREG section 3.1's not-testable cases (``PREREG.md:142-145``),
which the frozen functions give as ``NotTestable`` or as evidence without a point, enter Holm at p = 1, and a member
with no data enters BH at p = 1 (``inference.NotTestable("no data")`` only for member 2 when ``h1_logk`` is
"untested"; every other member keeps its function's own evidence). Every other refusal (``post_freeze.Refused``,
``Incomplete``, a ``ValueError`` from a frozen function) is ``stop and ask: <code>``, its text in ``errors.txt``.

**Outputs** (interface 5.2-5.3), in a new ``results/raw/g3/<run_id>/`` (gitignored, never overwritten): ``g3.json``,
``inputs.json``, ``meta.json`` and ``errors.txt``. ``g3.json`` and ``inputs.json`` are written on "done" and on
"stop and ask: h4-routes" only; ``meta.json`` (the exit reason, the times, the git state, the outputs written) on every
exit once the folder exists; ``errors.txt`` and ``--err`` pass through ``harness.runner.scrub`` (the home path and key
values), as the JSON outputs pass through ``loop_summary.committed``. The console carries fixed lines only: the three
B6 lines,
``h1h2 checks true: true|false``, ``h4 routes agree: true|false``, each output file's ``<name> sha256: <hex>``, then
``done``, ``refused: <code>`` or ``stop and ask: <code>``; no value, count or loop id. Exit 0 done, 2 refused (before
any loop record is read), 3 stop and ask (after). stderr stays empty: run as ``python -m``, stdout and stderr are
redirected before the imports, and every exception and warning goes to ``errors.txt``. One thread for the numeric
libraries, set before numpy loads and by ``threadpool_limits``, recorded in ``meta.json`` with the CPU and wall time.

**The dry run** (interface 5.1; runbook A11): a ``dry-`` id and ``--synthetic-root``, the folder ``analysis/g3_synth.py``
writes, read under its fixed names. It skips the PREREG version, the commit and the clean-tree checks and the H1/H2
file's commit and PREREG route (the git state and PREREG checks cannot pass on generated data, and the H1/H2 module's
own dry run skips them too); reads the loop records through ``gates.evaluate.load_loops`` with ``check_git`` false;
and with a ``--bootstrap`` below 20,000 sets ``inference.PRIMARY_BOOTSTRAP`` to that B for the run (the equivalent
``tests/test_post_freeze.py`` uses, its ``_primary_count`` fixture). Each replacement is listed in ``meta.json``'s
``dry_replacements``. Every other check runs as in a real run.

**Claude's choices** (beyond the interface's own, its section 13), each marked "Claude's choice" where the code makes
it:

1. The order of the checks: the input files' sha256 and the run-id list's form are refusals before B6 (they read no
   loop record); the H1/H2 file's content, the H1/H2 runs' replacements, the real-evaluation file's form and
   ``runlist_sha256``, ``top2.json``'s export and the families' sizes are stops after B6's lines, in interface 5.4's
   order.
2. A false B6 line is ``stop and ask: b6-stop-conditions`` (exit 3): the check reads loop states, so it comes after a
   loop record is read (interface section 1's exit codes); the interface's "refusing" is read as that.
3. The B6 lines' words (``analysis/g3_b6.py`` ``LINES``); ``h1h2 checks true`` prints ``null`` in a dry run whose
   H1/H2 file has no G2 folder (both checks null); ``h4 routes agree`` prints ``null`` when H4 has no gate or its
   gate accepts no real edit (no cut on either route).
4. ``h4_routes_agree``: the two routes' replicate arrays have the same shape and undefined replicates, and agree to
   ``rtol`` 1e-9 and ``atol`` 1e-12 elsewhere (the tolerance ``inference.h4_cut_from_export`` checks the export's
   arrays with; the two routes compute the same ratio by different float paths, so bit equality is not expected).
   A false agreement writes every output (held) and ends ``stop and ask: h4-routes`` (exit 3), as the H1/H2 module's
   false check line does (interface 4.2).
5. A selection's ``expected_loops`` is compared after ``excluded`` loops are left out, and counts its listed not-done
   loops, those never started included (a listed loop with no spec.json); a ``spec_fields`` mismatch on a loop that
   matches every other key is ``stop and ask: spec-fields``, not a silent leave-out; a listed not-done loop that is
   done, or not among the selection's loops, is ``stop and ask: not-done-list``.
6. A relative ``design_config`` in the run-id list or the real-evaluation file is read under the repository (in a
   dry run, under the folder that holds the run-id list first: interface 15.2 item 18); the copied result files are
   read under ``--copies-root`` by their keys,
   by default each evaluation's ``results/raw/gates-eval/<run_id>/inputs/`` (``b6-check`` takes the default only, as
   interface 5.1 gives it no ``--copies-root``).
7. In a dry run the members' B is the smaller of ``--bootstrap`` and 2,000.
8. Member rows' ``extra`` counts take the interface's names: for members 12-17, ``only_a`` and ``only_b`` are
   ``online_fpr.contrast``'s ``only_gated`` and ``only_greedy`` (gated is side a); member 1 reports its rows' loops
   and instances (``mean_boot`` returns none).
9. The sensitivity readings (interface 12.2): a test or member whose frozen function refuses its input there is
   ``{"computed": false, "refused": "<type>"}`` (as the H1/H2 module does, 12.1); "without approved replacements"
   reuses a test's primary evidence when none of its inputs holds a replacement and recomputes the loop-row ones
   otherwise; with any test (member) not computed, each available one is reported with its claim and its evidence's
   ``summary(claim)`` alone.
10. The descriptive block: ``e1_adjusted`` on every arm of the H1/H2 run list, ``m2-f1-grid`` and ``m2-controls``
    (the approved text: "E1-adjusted's arm set: at each n, every arm of the H1/H2 run list (m2-f1-grid and
    m2-controls) whose every loop has the starter as index 0. e1_adjusted's own rule leaves any other arm, C2 among
    them, out of β̂'s fit, and reports it unadjusted (PREREG.md:711)"): the done loops of the two runs, less the
    run-id list's ``excluded``, through interface 3.1's chain and ``inference.reads`` at K = 100, every arm passed and
    ``e1_adjusted``'s rule deciding; loops ``reads`` skips are counted, not stopped on. Its pairs are the ``luna``
    selection's arm against each other arm (Claude's choice), recorded as ``pairs_given`` beside the arms passed,
    ``arms_given``. E1 beside it: per arm (``inference.arm_of``) and n, the
    plain mean of E1 in SU by ``mean_boot`` over loops, seed parts ``("g3-e1", <arm>, <n>)``. Per n: member 1 at each
    n (``mean_boot``, parts ``("g3-m01-per-n", <n>)``), ``h1_logk``'s ``per_k``, ``occam_from_export``'s per-n and
    ``h4_cut_from_export(stratum=...)`` at n = 200 and n = 2,000. A descriptive reading that a function refuses is
    ``{"computed": false, "refused": "<type>"}``, not a stop (it decides nothing).

**Interface section 15's changes** (15.3): ``inputs.json`` records each copy's sha256 from its bytes, and a real copy
whose bytes are not the real-evaluation file's value is ``stop and ask: real-evaluation``; the real-evaluation file's
``input_runs`` must be the real export's (``stop and ask: real-eval``); each export's B must be the runner's B (20,000
in a real run; ``stop and ask: scm-evaluation`` or ``real-evaluation``); and the H1/H2 file's reading
``without_truncated_loops`` may be written whole as ``{"computed": false, "refused": …}``, its three tests then counted
as refused in that reading.

**Interface section 16** (2026-11-27): members 12-17 only (``fpr_member``): after ``online_fpr.contrast`` returns,
the member's evidence is rebuilt from its point and replicates rounded with section 6.9's rounding,
``numpy.round(x, 12) + 0.0`` (``r12_zero``: NaN stays NaN, a missing point stays missing), with the same undefined
rule, "against", so that the p-value, the 90% and 95% intervals, the undefined count and share and BH all read the
rounded values. The sensitivity readings, which take these members through the same function, get the same rounding;
every other test and member is unchanged.

**The main session's review (2026-11-26)**: H4 whose gate accepts no real edit (A = 0) enters Holm as not testable on
both methods (``PREREG.md:142``; interface 7.8), after ``post_freeze.h4_cut``'s B7 and B1 checks; ``errors.txt`` and
``--err`` are scrubbed; the output folder is made after every check before any record; the online members' partners
are interface 2.1's and 8's (``PARTNERS``); ``b6.copies``' ``*/results.jsonl`` keys are exactly the gate runs'; a
fitted H1/H2 mixed block's df is a number of at least 1 (outside the sensitivity reading); ``meta.json`` is written on
every exit once the folder exists.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")
# run as a script: one thread, set before numpy loads; stdout and stderr redirected before the imports, so any
# import-time text is captured (main() writes it to errors.txt) and only main()'s fixed lines reach the console
if __name__ == "__main__":
    import io as _io

    for _v in THREAD_ENV:
        os.environ[_v] = "1"
    _EARLY_CONSOLE = sys.stdout
    sys.stdout, sys.stderr = _EARLY_STDOUT, _EARLY_STDERR = _io.StringIO(), _io.StringIO()

    def _early_failure(*_exc):  # an import that fails before main(): a fixed line, no traceback, exit 2
        _EARLY_CONSOLE.write("refused: error\n")
        _EARLY_CONSOLE.flush()
        os._exit(2)

    sys.excepthook = _early_failure

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis import g3_b6  # noqa: E402
from analysis import inference as inf  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import mixed_model as mm  # noqa: E402
from analysis import online_fpr as ofpr  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SCRIPT = "analysis/g3_runner.py"
EXPERIMENT = "g3"

# roots (interface section 1; tests point these at a temporary folder)
OUT_ROOT = REPO / "results" / "raw" / "g3"
REPLICATES_ROOT = REPO / "results" / "raw" / "gates-eval"
PREREG_PATH = REPO / "PREREG.md"
REGISTER_ROOT = REPO

# versions (interface 4.2, 5.4)
FROZEN_PREREG = pf.FROZEN_PREREG_SHA256  # e15508966955…, the freeze
AMENDED_PREREG = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"  # the before-M3 amendment
ROUTE_AMENDED, ROUTE_FROZEN = "amended-with-statement", "frozen"

# formats (interface 2.1, 4.4, 5.3)
RUNLIST_FORMAT = "bottomless-g3-runlist-v1"
REAL_EVAL_FORMAT = "bottomless-g3-real-eval-v1"
H1H2_FORMAT = "bottomless-g3-h1h2-v1"
RESULTS_FORMAT = "bottomless-g3-results-v1"

# B values (interface section 1): a real run takes exactly these; a dry run may take a smaller B
REAL_PRIMARY_B, REAL_MEMBER_B = 20_000, 2_000

# the families (interface sections 7-9)
FAMILY = ("h1_slope", "h2_share", "tpe_contrast", "h3_n200", "h3_n2000plus", "f0_f1", "tau", "h4_cut")
MEMBERS = tuple(f"m{i:02d}" for i in range(1, 18))
SEED_LABELS = {m: f"g3-{m}" for m in ("m04", "m08", "m09", "m10", "m11", "m12", "m13", "m14", "m15", "m16", "m17")}
SELECTIONS = ("luna", "tpe", "c2", "f0", "k300", "online_rank1", "online_rank2", "real_greedy", "real_online_rank1",
              "real_online_rank2")
H1H2_TESTS = ("h1_slope", "h2_share", "tpe_contrast")
H1H2_CLAIMS = {"h1_slope": inf.band(*inf.H1_BAND), "h2_share": inf.at_least(0.0),
               "tpe_contrast": inf.band(*inf.TPE_BAND)}
H1H2_RUNS = ("m2-f1-grid", "m2-controls")  # the H1/H2 module's input runs (interface 4.1, 5.4)
H3_TESTS = {"h3_n200": "n=200", "h3_n2000plus": "n>=2000"}
EXPORT_TESTS = ("h3_n200", "h3_n2000plus", "tau", "h4_cut")
EXPORT_MEMBERS = ("m05", "m06", "m07")
READ_K = 100
N200, N2000 = 200, 2000
# the online members (interface section 8): (selection, n, seed namespace)
PAIRED_ONLINE = {"m08": ("online_rank1", N200), "m09": ("online_rank1", N2000), "m10": ("online_rank2", N200),
                 "m11": ("online_rank2", N2000)}
# each online selection's greedy side (interface 2.1 and 8); every other selection's partner is null
PARTNERS = {"online_rank1": "luna", "online_rank2": "luna", "real_online_rank1": "real_greedy",
            "real_online_rank2": "real_greedy"}
FPR_ONLINE ={"m12": ("online_rank1", N200, "scm"), "m13": ("online_rank1", N2000, "scm"),
              "m14": ("online_rank2", N200, "scm"), "m15": ("online_rank2", N2000, "scm"),
              "m16": ("real_online_rank1", N200, "real"), "m17": ("real_online_rank2", N200, "real")}
ROUTES_RTOL, ROUTES_ATOL = 1e-9, 1e-12  # Claude's choice 4

# the four frozen files' sha256 as PREREG.md:1155 records them (register, and the real run's check)
FROZEN_FILES_SHA256 = {
    "analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
    "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
    "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
    "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0"}
# register (interface 5.1): the G3 code files, in this order, hashed by their bytes, never imported
REGISTER_FILES = ("analysis/g3_h1h2.py", "analysis/g3_fixture_check.py", "analysis/g3_runner.py", "analysis/g3_b6.py",
                  "analysis/g3_synth.py", "analysis/b1_real.py", "analysis/run_unread.py", "analysis/g3_runlist.py")
POST_FREEZE = "analysis/post_freeze.py"
# the scripts whose sha256 meta.json records
SCRIPTS = ("analysis/g3_runner.py", "analysis/g3_b6.py", "analysis/g3_synth.py", "analysis/post_freeze.py",
           "analysis/online_fpr.py", *FROZEN_FILES_SHA256)

# the dry run's fixed names under --synthetic-root (interface 5.1)
SYN = {"runlist": "runlist.json", "real_eval": "real_eval.json", "top2": "top2.json", "raw": "raw",
       "committed": "committed", "copies": "copies", "current": "current", "scm_out": "eval-scm/out",
       "scm_replicates": "eval-scm/replicates", "real_out": "eval-real/out", "real_replicates": "eval-real/replicates"}

SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE, matched whole
DRY_PREFIX = "dry-"
G3_FILE, INPUTS_FILE, META_FILE, ERRORS_FILE = "g3.json", "inputs.json", "meta.json", "errors.txt"
REFUSED_INFIX = ".refused-"  # a refusal's folder: <run_id>.refused-<UTC stamp>, beside the run id's (review point 3)
H4_NO_ACCEPTANCE = "the gate accepts no real edit: FPR_gate and the cut are undefined"  # mixed_model.h4_fpr_cut's words
DECIDES_NOTHING = ("a sensitivity reading that decides nothing: no Holm or BH run, since not every test (member) of "
                   "the family is computed in it (interface 12.2)")
NOT_RECOMPUTED_EXPORT = ("an export-based reading cannot be recomputed from the confirmatory exports; whether it is "
                         "owed (computed at M4) or read at G3 from a non-confirmatory evaluator run named before the "
                         "go is the researcher's open decision (interface 14.3)")
NOT_RECOMPUTED_REPLACEMENT = ("its export holds a replacement loop and cannot be recomputed from the confirmatory "
                              "export (interface 12.2)")

REFUSALS = {"arguments": "the command line does not parse, or a mode's argument is missing or extra",
            "run-id": "--run-id is not a run id, or a dry run's does not start with \"dry-\", or a real run's does",
            "bootstrap": "B is not 20,000 in a real run (or below 1 in a dry run)",
            "output-exists": "the output folder exists already", "output-folder": "the output folder could not be made",
            "prereg": "--prereg-version is not the amended PREREG, or PREREG.md is not that committed file",
            "commit": "--commit is not a 40-hex commit, or the checkout is not at it",
            "dirty-tree": "the checkout has tracked edits (harness.gitstate)",
            "untracked-code": "the checkout has untracked code (harness.gitstate)",
            "git": "git could not report the checkout's state",
            "frozen-files": "the four frozen analysis files are not PREREG.md:1155's",
            "runlist-sha256": "the run-id list's sha256 is not --runlist-sha256",
            "runlist": "the run-id list is not a bottomless-g3-runlist-v1 file of the interface's form",
            "real-eval-sha256": "the real-evaluation file's sha256 is not --real-eval-sha256",
            "top2-sha256": "top2.json's sha256 is not --top2-sha256",
            "h1h2-sha256": "the H1/H2 file's sha256 is not --h1h2-sha256",
            "current": "--current does not name each run of b6.gate_runs once, and no other, with a file",
            "synthetic-root": "the synthetic root lacks one of its fixed names",
            "missing-file": "a file register hashes is missing",
            "error": "an error before any loop record was read (errors.txt)"}
STOPS = {"b6-stop-conditions": "a B6 line is false", "b6-error": "B6's check could not be made",
         "scm-evaluation": "the SCM evaluation could not be read as one run with B6's copies, or its B is not the "
                           "runner's",
         "real-evaluation": "the real evaluation could not be read as one run with its copies, a copy's bytes are not "
                            "the recorded ones, or its B is not the runner's",
         "h1h2-file": "the H1/H2 file fails interface 5.4's checks",
         "h1h2-replacement": "the run-id list holds a replacement or an exclusion in m2-f1-grid or m2-controls",
         "real-eval": "the real-evaluation file's form or runlist_sha256 is wrong, or its input_runs are not the "
                      "real export's",
         "top2-export": "top2.json is not of the SCM export (its fingerprint or run id)",
         "family-size": "the families do not hold exactly 8 tests and 17 members",
         "selection": "a selection's runs cannot be read", "selection-count": "a selection's count is not expected_loops",
         "spec-fields": "a selected loop's spec_fields differ", "not-done-list": "a listed not-done loop is done or absent",
         "unlisted-not-done": "a selected loop is not done and not listed", "no-row": "a selected loop gives no row",
         "gate-settings": "the frozen gate settings are not the evaluator's",
         "b1-incomplete": "B1's check found a gate not read on its designed edit set",
         "h1h2": "an H1/H2 test could not be built", "h3": "H3 refused", "tau": "τ refused", "h4": "H4 refused",
         "f0-f1": "F0 against F1 refused", "member": "a member's function refused its input",
         "h4-routes": "H4's two bootstrap routes do not agree (outputs written, held)",
         "interrupted": "the run was interrupted", "error": "an error after loop records were read (errors.txt)"}
ERRORS_NOT_WRITTEN = "errors.txt could not be written"


class Refused(Exception):
    """A check before any loop record is read failed: exit 2. ``codes``: ``REFUSALS`` keys."""

    def __init__(self, *codes: str, detail: str = ""):
        super().__init__(f"{', '.join(codes)}: {detail}")
        self.codes = codes


class StopAndAsk(Exception):
    """A check or a reading after loop records were read failed: exit 3. ``codes``: ``STOPS`` keys."""

    def __init__(self, *codes: str, detail: str = ""):
        super().__init__(f"{', '.join(codes)}: {detail}")
        self.codes = codes


# small helpers ----------------------------------------------------------------------------------------------------------
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return g3_b6.sha_file(Path(p))


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def array_sha256(a) -> str:
    """Interface section 1: an array's sha256 is that of its float64, little-endian, C-order bytes."""
    x = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
    return _sha_bytes(x.tobytes())


def array_from_json(values) -> np.ndarray:
    """A replicate array read back from JSON: ``null`` is an undefined replicate, ``numpy.nan`` (interface 1)."""
    return np.array([np.nan if v is None else float(v) for v in values], np.float64)


def _json_text(obj) -> str:
    """Interface section 1: JSON-safe (``loop_summary.committed``: non-finite floats null, scrubbed), indent 1, sorted
    keys, LF."""
    return json.dumps(ls.committed(obj), indent=1, sort_keys=True) + LF


def _write_json(path: Path, obj) -> str:
    Path(path).write_text(_json_text(obj), encoding="utf-8", newline=LF)
    return _sha_file(path)


def _rel(p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _read_json(path: Path) -> dict:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"{Path(path).name} is not a JSON object")
    return obj


def plain(obj):
    """A result as JSON-safe values: evidence as its ``summary()``, a claim as its dict, numpy scalars as Python ones;
    arrays and keys starting with "_" are withheld (no replicate or weight array is written beside the evidence)."""
    if isinstance(obj, inf.Evidence):
        return obj.summary()
    if isinstance(obj, inf.Claim):
        return dict(obj.__dict__)
    if isinstance(obj, Mapping):
        return {str(k): plain(v) for k, v in obj.items() if not str(k).startswith("_")
                and not isinstance(v, np.ndarray)}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return None
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def order(rows: Sequence[dict]) -> list[dict]:
    """Interface 3.3: rows sorted by (str(namespace), str(instance_id), int(draw), int(n_val))."""
    return sorted(rows, key=lambda r: (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"])))


def _tf(v) -> str:
    return "true" if v is True else "false" if v is False else "null"


# the run-id list and the other input files (interface 2.1-2.4) --------------------------------------------------------
SELECTION_KEYS = ("runs", "namespace", "arm", "disclosure", "K", "proposer", "n", "instances", "draws",
                  "spec_fields", "expected_loops", "partner", "not_done")
RUNLIST_KEYS = ("format", "prereg_sha256", "b6", "selections", "replacements", "excluded", "vprime_real_exclusions",
                "gated_arms", "descriptive_runs")
B6_KEYS = ("scm_evaluation_run_id", "input_runs", "design_config", "loop_list_sha256", "gate_runs", "copies")
REAL_EVAL_KEYS = ("format", "runlist_sha256", "run_id", "input_runs", "design_config", "gate_results", "copies",
                  "not_complete")


def _loop_key_ok(s) -> bool:
    run, sep, loop = str(s).partition("/")
    return bool(sep) and bool(RUN_ID_RE.fullmatch(run)) and bool(loop) and "/" not in loop


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def runlist_problems(obj) -> list[str]:
    """The run-id list's form (interface 2.1), every problem named; an empty list when it passes."""
    bad = []
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    if sorted(obj) != sorted(RUNLIST_KEYS):
        bad.append(f"keys {sorted(obj)}, not {sorted(RUNLIST_KEYS)}")
        return bad
    if obj["format"] != RUNLIST_FORMAT:
        bad.append(f"format {obj['format']!r}")
    if not (isinstance(obj["prereg_sha256"], str) and SHA_RE.match(obj["prereg_sha256"])):
        bad.append("prereg_sha256 is not a sha256")
    b6 = obj["b6"]
    if not isinstance(b6, dict) or sorted(b6) != sorted(B6_KEYS):
        bad.append(f"b6's keys are not {sorted(B6_KEYS)}")
    else:
        if not (isinstance(b6["scm_evaluation_run_id"], str) and RUN_ID_RE.fullmatch(b6["scm_evaluation_run_id"])):
            bad.append("b6.scm_evaluation_run_id is not a run id")
        if not (isinstance(b6["input_runs"], list) and all(isinstance(r, str) for r in b6["input_runs"])):
            bad.append("b6.input_runs is not a list of run ids")
        if not isinstance(b6["design_config"], str) or not b6["design_config"]:
            bad.append("b6.design_config is not a path")
        if not (isinstance(b6["loop_list_sha256"], str) and SHA_RE.match(b6["loop_list_sha256"])):
            bad.append("b6.loop_list_sha256 is not a sha256")
        gr = b6["gate_runs"]
        if not (isinstance(gr, dict) and gr and all(isinstance(k, str) and RUN_ID_RE.fullmatch(k) and isinstance(v, str)
                                                   for k, v in gr.items())):
            bad.append("b6.gate_runs is not a map of run ids to gate names")
        cp = b6["copies"]
        if not (isinstance(cp, dict) and all(isinstance(k, str) and isinstance(v, str) and SHA_RE.match(v)
                                             for k, v in cp.items())):
            bad.append("b6.copies is not a map of paths to sha256")
        elif isinstance(gr, dict) and set(results_copies(cp)) != {g3_b6.copy_key(r) for r in gr}:
            # review point 5: every SCM result file read is one whose bytes B6's condition 3 checks
            bad.append("b6.copies' */results.jsonl keys are not exactly the gate runs' results.jsonl")
    sels = obj["selections"]
    if not isinstance(sels, dict) or sorted(sels) != sorted(SELECTIONS):
        bad.append(f"selections are not exactly {sorted(SELECTIONS)}")
    else:
        for name, s in sels.items():
            bad += [f"selection {name}: {p}" for p in selection_problems(s, sels)]
            if isinstance(s, dict) and s.get("partner") != PARTNERS.get(name):  # review point 4
                bad.append(f"selection {name}: partner {s.get('partner')!r}, not {PARTNERS.get(name)!r} "
                           f"(interface 2.1 and 8)")
    for r in obj["replacements"] if isinstance(obj["replacements"], list) else [None]:
        if not (isinstance(r, dict) and sorted(r) == ["loop_id", "replaces", "run_id"]
                and RUN_ID_RE.fullmatch(str(r.get("run_id"))) and isinstance(r.get("loop_id"), str)
                and _loop_key_ok(r.get("replaces"))):
            bad.append(f"a replacement is not {{run_id, loop_id, replaces}}: {r!r}")
    for k in ("excluded", "vprime_real_exclusions"):
        if not (isinstance(obj[k], list) and all(_loop_key_ok(x) for x in obj[k])):
            bad.append(f"{k} is not a list of <run_id>/<loop_id>")
    ga = obj["gated_arms"]
    if not (isinstance(ga, list) and len(ga) == 2 and len(set(ga)) == 2 and all(isinstance(a, str) and a for a in ga)):
        bad.append("gated_arms is not two distinct arm names")
    if not (isinstance(obj["descriptive_runs"], list) and all(isinstance(d, dict) for d in obj["descriptive_runs"])):
        bad.append("descriptive_runs is not a list of objects")
    return bad


def selection_problems(s, sels: Mapping) -> list[str]:
    """One selection's form (interface 2.1)."""
    if not isinstance(s, dict) or sorted(s) != sorted(SELECTION_KEYS):
        return [f"keys are not {sorted(SELECTION_KEYS)}"]
    bad = []
    if not (isinstance(s["runs"], list) and all(isinstance(r, str) and RUN_ID_RE.fullmatch(r) for r in s["runs"])
            and len(set(s["runs"])) == len(s["runs"])):
        bad.append("runs is not a list of distinct run ids")
    if s["namespace"] not in (None, "main", "real") and not isinstance(s["namespace"], str):
        bad.append("namespace")
    for k in ("arm", "disclosure"):
        if s[k] is not None and not isinstance(s[k], str):
            bad.append(k)
    if s["K"] is not None and not _is_int(s["K"]):
        bad.append("K")
    p = s["proposer"]
    if p is not None and not (isinstance(p, dict) and set(p) <= {"label", "kind", "model"}):
        bad.append("proposer is not {label, kind, model}")
    for k in ("n", "draws"):
        if s[k] is not None and not (isinstance(s[k], list) and all(_is_int(v) for v in s[k])):
            bad.append(f"{k} is not null or a list of integers")
    if s["instances"] is not None and not (isinstance(s["instances"], list)
                                          and all(isinstance(v, str) for v in s["instances"])):
        bad.append("instances is not null or a list of ids")
    if not isinstance(s["spec_fields"], dict):
        bad.append("spec_fields is not an object")
    if not (_is_int(s["expected_loops"]) and s["expected_loops"] >= 0):
        bad.append("expected_loops is not a count")
    if s["partner"] is not None and s["partner"] not in sels:
        bad.append(f"partner {s['partner']!r} is not a selection")
    nd = s["not_done"]
    if not isinstance(nd, list):
        bad.append("not_done is not a list")
    else:
        for e in nd:
            if not (isinstance(e, dict) and sorted(e) == ["loop", "state", "why"] and _loop_key_ok(e["loop"])
                    and e["state"] in ("pending", "abandoned") and isinstance(e["why"], str)):
                bad.append(f"a not_done entry is not {{loop, state, why}}: {e!r}")
        if len({str(e.get("loop")) for e in nd if isinstance(e, dict)}) != len(nd):
            bad.append("a not_done loop is listed twice")
    return bad


def real_eval_problems(obj, runlist_sha256: str) -> list[str]:
    """The real-evaluation file's form and its ``runlist_sha256`` (interface 2.1)."""
    if not isinstance(obj, dict) or sorted(obj) != sorted(REAL_EVAL_KEYS):
        return [f"keys are not {sorted(REAL_EVAL_KEYS)}"]
    bad = []
    if obj["format"] != REAL_EVAL_FORMAT:
        bad.append(f"format {obj['format']!r}")
    if obj["runlist_sha256"] != runlist_sha256:
        bad.append("runlist_sha256 is not the run-id list's sha256")
    if not (isinstance(obj["run_id"], str) and RUN_ID_RE.fullmatch(obj["run_id"])):
        bad.append("run_id")
    if not (isinstance(obj["input_runs"], list) and obj["input_runs"]
            and all(isinstance(r, str) and RUN_ID_RE.fullmatch(r) for r in obj["input_runs"])):
        bad.append("input_runs")
    if not isinstance(obj["design_config"], str) or not obj["design_config"]:
        bad.append("design_config")
    if obj["gate_results"] not in ("all", "judge-only"):
        bad.append("gate_results")
    if not (isinstance(obj["copies"], dict) and obj["copies"] and all(
            isinstance(k, str) and k.endswith("/" + g3_b6.RESULTS_FILE) and isinstance(v, str) and SHA_RE.match(v)
            for k, v in obj["copies"].items())):
        bad.append("copies is not a map of <run>/results.jsonl to sha256")
    if not (isinstance(obj["not_complete"], list) and all(isinstance(g, str) for g in obj["not_complete"])):
        bad.append("not_complete")
    return bad


# the H1/H2 module's file (interface 4.4, 5.4) ---------------------------------------------------------------------------
@dataclasses.dataclass
class H1H2Test:
    """One H1/H2 test as the runner takes it from the module's file: the bootstrap's evidence, the mixed model's,
    and the module's own fields; ``refused`` names a method whose frozen function refused its input (the
    sensitivity reading only)."""
    boot: inf.Evidence | None
    mixed: inf.Evidence | None
    fields: dict
    refused: dict


def h1h2_checks_flag(obj: Mapping, dry: bool) -> str:
    """The console's ``h1h2 checks true`` value: true when both checks are true; null in a dry run whose checks are
    both null (no G2 folder); else false (Claude's choice 3)."""
    c = (obj or {}).get("checks") or {}
    vals = [c.get("replicates_match_g2"), c.get("points_match_g2")]
    if all(v is True for v in vals):
        return "true"
    if dry and all(v is None for v in vals):
        return "null"
    return "false"


def h1h2_file_problems(obj, *, run_id: str, B: int, dry: bool, prereg_version: str | None, commit: str | None,
                       h1h2_commit: str | None) -> list[str]:
    """Interface 5.4's checks of the H1/H2 file, every problem named: its format, run id (the runner's), ``synthetic``
    (true exactly in a dry run), B (the runner's primary B), its checks (both true in a real run; true or null in a dry
    run), each test's arrays (B values, their recomputed sha256 the recorded one, the rule "against") and blocks; in a
    real run its commit and PREREG route: the runner's HEAD (``commit``) with route "amended-with-statement" and
    prereg_sha256 the runner's ``--prereg-version``, or, under the approved fallback only (``h1h2_commit`` given), that
    commit with route "frozen" and the frozen PREREG. A dry run does not check the commit and route (its listed
    replacement)."""
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    bad = []
    if obj.get("format") != H1H2_FORMAT:
        bad.append(f"format {obj.get('format')!r}")
    if obj.get("run_id") != run_id:
        bad.append(f"run_id {obj.get('run_id')!r} is not the runner's {run_id!r}")
    if obj.get("synthetic") is not dry:
        bad.append(f"synthetic is {obj.get('synthetic')!r} in a {'dry' if dry else 'real'} run")
    if obj.get("B") != B or isinstance(obj.get("B"), bool):
        bad.append(f"B {obj.get('B')!r} is not the runner's {B}")
    checks = obj.get("checks") or {}
    for k in ("replicates_match_g2", "points_match_g2"):
        v = checks.get(k)
        if v is not True and not (dry and v is None):
            bad.append(f"checks.{k} is {v!r}")
    if not dry:
        if h1h2_commit is None:
            if obj.get("commit") != commit:
                bad.append(f"commit {obj.get('commit')!r} is not the runner's HEAD {commit!r}")
            if obj.get("prereg_route") != ROUTE_AMENDED or obj.get("prereg_sha256") != prereg_version:
                bad.append(f"PREREG route {obj.get('prereg_route')!r} with {obj.get('prereg_sha256')!r}, not "
                           f"{ROUTE_AMENDED!r} with --prereg-version")
        else:
            if obj.get("commit") != h1h2_commit:
                bad.append(f"commit {obj.get('commit')!r} is not --h1h2-commit {h1h2_commit!r}")
            if obj.get("prereg_route") != ROUTE_FROZEN or obj.get("prereg_sha256") != FROZEN_PREREG:
                bad.append(f"PREREG route {obj.get('prereg_route')!r} with {obj.get('prereg_sha256')!r} under the "
                           f"fallback, not {ROUTE_FROZEN!r} with the frozen PREREG")
    readings = obj.get("readings") or {}
    for reading, guarded in (("primary", False), ("without_truncated_loops", True)):
        if guarded and _refused_block(readings.get(reading)):  # interface 4.4, 15.3 item 4: a whole refused reading
            continue
        tests = ((readings.get(reading) or {}).get("tests")) if isinstance(readings.get(reading), dict) else None
        if not isinstance(tests, dict) or sorted(tests) != sorted(H1H2_TESTS):
            bad.append(f"readings.{reading}.tests are not {list(H1H2_TESTS)}")
            continue
        for t in H1H2_TESTS:
            bad += [f"{reading} {t}: {p}" for p in _test_block_problems(tests[t], B, guarded)]
    return bad


def _refused_block(b) -> bool:
    return isinstance(b, dict) and b.get("computed") is False and isinstance(b.get("refused"), str)


def _test_block_problems(block, B: int, guarded: bool) -> list[str]:
    if guarded and _refused_block(block):
        return []
    if not isinstance(block, dict):
        return ["not an object"]
    bad = []
    b, m = block.get("bootstrap"), block.get("mixed")
    if guarded and _refused_block(b):
        pass
    elif not isinstance(b, dict) or b.get("computed") is not True:
        bad.append("its bootstrap block is not computed")
    else:
        reps = b.get("replicates")
        if not isinstance(reps, list) or len(reps) != B:
            bad.append(f"its replicates are not {B} values")
        elif array_sha256(array_from_json(reps)) != b.get("replicates_sha256"):
            bad.append("its replicates' sha256 is not replicates_sha256")
        if b.get("B") != B:
            bad.append(f"its bootstrap B is {b.get('B')!r}")
        if b.get("undefined_rule") != "against":
            bad.append(f"its undefined_rule is {b.get('undefined_rule')!r}")
        if b.get("point") is not None and not isinstance(b.get("point"), (int, float)):
            bad.append("its point is not a number or null")
    if guarded and _refused_block(m):
        pass
    elif not isinstance(m, dict) or m.get("computed") is not True:
        bad.append("its mixed block is not computed")
    elif m.get("status") == "fitted":
        if not all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) for k in ("point", "se")):
            bad.append("a fitted mixed block without a point and se")
        df = m.get("df")
        is_num = isinstance(df, (int, float)) and not isinstance(df, bool)
        if guarded:
            if df is not None and not is_num:
                bad.append("its df is not a number or null")
        elif not (is_num and math.isfinite(df) and df >= 1):
            # review point 6: every mixed model's t reference on instances − 1 df (interface 6.5, PREREG.md:1143)
            bad.append(f"its df {df!r} is not a number of at least 1")
    elif m.get("status") != "mixed fit failed":
        bad.append(f"its mixed status is {m.get('status')!r}")
    return bad


def h1h2_test(block: Mapping) -> H1H2Test:
    """``inference.Boot(point, replicates, undefined="against")`` and ``inference.Wald(point, se, df)`` or
    ``inference.MixedFailed(why)`` from one test of the file (interface 4.4), after ``h1h2_file_problems``."""
    if _refused_block(block):
        return H1H2Test(None, None, {}, {"test": block["refused"]})
    b, m = block["bootstrap"], block["mixed"]
    refused = {}
    boot = mixed = None
    if _refused_block(b):
        refused["bootstrap"] = b["refused"]
    else:
        boot = inf.Boot(b.get("point"), array_from_json(b["replicates"]), undefined="against")
    if _refused_block(m):
        refused["mixed"] = m["refused"]
    elif m["status"] == "fitted":
        mixed = inf.Wald(float(m["point"]), float(m["se"]), None if m.get("df") is None else float(m["df"]))
    else:
        mixed = inf.MixedFailed(str(m.get("why") or "mixed fit failed"))
    fields = {"bootstrap": (b or {}).get("fields") if isinstance(b, dict) else None,
              "mixed": (m or {}).get("fields") if isinstance(m, dict) else None}
    return H1H2Test(boot, mixed, fields, refused)


# loop rows (interface 3.1, 3.3) -----------------------------------------------------------------------------------------
def spec_matches(spec: Mapping, sel: Mapping) -> bool:
    """Interface 2.1's key mapping: a scalar equal, ``n``, ``instances`` and ``draws`` sets the spec's value must be in,
    a null key constraining nothing (``spec_fields`` is checked apart: ``Loops.select``)."""
    for key, f in (("namespace", "namespace"), ("arm", "arm"), ("disclosure", "disclosure"), ("K", "K")):
        if sel.get(key) is not None and spec.get(f) != sel[key]:
            return False
    sp = spec.get("proposer") or {}
    for k, v in (sel.get("proposer") or {}).items():
        if v is not None and sp.get(k) != v:
            return False
    for key, f in (("n", "n_val"), ("instances", "instance_id"), ("draws", "draw")):
        if sel.get(key) is not None and spec.get(f) not in sel[key]:
            return False
    return True


def spec_fields_match(spec: Mapping, fields: Mapping) -> bool:
    return all(k in spec and _canon(spec[k]) == _canon(v) for k, v in (fields or {}).items())


@dataclasses.dataclass
class Selected:
    """One selection's loops: the done lines kept (interface 3.1 step 3), each loop's log (for the online FPR's
    records) and the listed not-done loops left out (g3.json's ``not_done``)."""
    name: str
    sel: dict
    lines: list
    logs: dict
    not_done: list


class Loops:
    """Interface 3.1's chain over the run-id list's selections: ``loop_summary.load_run`` once per run, the selected
    loops kept on spec fields before any value is computed, each kept loop's line as loops.jsonl would hold it."""

    def __init__(self, raw_root: Path, committed_root: Path, excluded: Sequence[str]):
        self.raw_root, self.committed_root = Path(raw_root), Path(committed_root)
        self.excluded = set(excluded)
        self._runs: dict = {}
        self._lines: dict = {}

    def line(self, rl, lg) -> dict:
        """A loop's line as loops.jsonl would hold it (interface 3.1 step 3), built once."""
        key = (rl.run_id, lg.loop_id)
        if key not in self._lines:
            self._lines[key] = ls.loop_line(ls.committed(ls.loop_row(lg, rl, {})))
        return self._lines[key]

    def run_lines(self, run_ids: Sequence[str]) -> list[dict]:
        """Every started loop's line of the runs (their partition's loops with a spec.json, or their folders), the
        run-id list's ``excluded`` left out: the descriptive E1 readings' input (Claude's choice 10)."""
        out = []
        for run_id in run_ids:
            rl = self.run(run_id)
            out += [self.line(rl, lg) for lg in rl.loops if f"{run_id}/{lg.loop_id}" not in self.excluded]
        return out

    def run(self, run_id: str):
        if run_id not in self._runs:
            try:
                self._runs[run_id] = ls.load_run(run_id, self.raw_root, self.committed_root)
            except (ls.SummaryRefused, OSError, ValueError) as e:
                raise StopAndAsk("selection", detail=f"run {run_id}: {type(e).__name__}: {e}") from e
        return self._runs[run_id]

    def select(self, name: str, sel: Mapping) -> Selected:
        nd = {str(e["loop"]): e for e in sel["not_done"]}
        found, bad_fields, unstarted = [], [], []
        for run_id in sel["runs"]:
            rl = self.run(run_id)
            for lg in rl.loops:
                if not spec_matches(lg.spec, sel):
                    continue
                key = f"{run_id}/{lg.loop_id}"
                if key in self.excluded:
                    continue
                if not spec_fields_match(lg.spec, sel["spec_fields"]):
                    bad_fields.append(key)
                    continue
                found.append((rl, lg, key))
            unstarted += [k for k in (f"{run_id}/{lid}" for lid in rl.not_started)
                          if k in nd and k not in self.excluded]
        if bad_fields:
            raise StopAndAsk("spec-fields", detail=f"{name}: {bad_fields}")
        if len(found) + len(unstarted) != sel["expected_loops"]:
            raise StopAndAsk("selection-count", detail=f"{name}: {len(found)} selected loops and {len(unstarted)} "
                                                       f"listed loops never started, not {sel['expected_loops']}")
        lines, logs, left, seen = [], {}, [], set(unstarted)
        for rl, lg, key in found:
            line = self.line(rl, lg)
            if line.get("done") is True:
                if key in nd:
                    raise StopAndAsk("not-done-list", detail=f"{name}: {key} is listed not done but is done")
                lines.append(line)
                logs[(str(line["run_id"]), str(line["loop_id"]))] = lg
                continue
            if key not in nd:
                raise StopAndAsk("unlisted-not-done", detail=f"{name}: {key} is not done and not listed")
            seen.add(key)
            left.append({"cell": [line.get("namespace"), line.get("instance_id"), line.get("draw"), line.get("n_val")],
                         "loop": key, "state": nd[key]["state"], "why": nd[key]["why"]})
        left += [{"cell": None, "loop": k, "state": nd[k]["state"], "why": nd[k]["why"]} for k in unstarted]
        missing = sorted(set(nd) - seen)
        if missing:
            raise StopAndAsk("not-done-list", detail=f"{name}: listed not-done loops not among its loops: {missing}")
        left.sort(key=lambda e: (e["cell"] is None, [str(x) for x in (e["cell"] or [])], e["loop"]))
        return Selected(name, dict(sel), lines, logs, left)


def rows_of(lines: Sequence[dict], K: int = READ_K, what: str = "") -> list[dict]:
    """Interface 3.1 steps 4-5: ``inference.reads`` at K on done lines, sorted (3.3); a loop it skips (no read at K,
    T_K unknown, no σ0) is a stop and ask."""
    skipped: list = []
    try:
        rs = inf.reads(list(lines), K=K, skipped=skipped)
    except (TypeError, ValueError, KeyError) as e:
        raise StopAndAsk("no-row", detail=f"{what}: inference.reads raised {type(e).__name__}: {e}") from e
    if skipped:
        raise StopAndAsk("no-row", detail=f"{what}: skipped {skipped}")
    return order(rs)


# the evaluations (interface 2.2) ----------------------------------------------------------------------------------------
def results_copies(copies: Mapping[str, str]) -> dict:
    """The ``*/results.jsonl`` entries of a copies map: the evaluator's ``--gate-results`` (interface 2.2)."""
    return {k: v for k, v in copies.items() if k.endswith("/" + g3_b6.RESULTS_FILE)}


def eval_settings(d: Mapping):
    """``gates.evaluate.EvalSettings`` from a frozen command's settings (its ``to_json``), lists back to tuples; refused
    unless every field the record holds comes back the same (a field the record does not hold keeps its default, as
    ``inference.check_export`` compares the fields the record and the export hold), and the record holds no field
    ``EvalSettings`` does not have."""
    from gates import evaluate as gev

    names = {f.name for f in dataclasses.fields(gev.EvalSettings)}
    unknown = sorted(set(d) - names)
    if unknown:
        raise ValueError(f"the frozen evaluator settings hold fields EvalSettings does not: {unknown}")
    kw = {}
    for k, v in d.items():
        if k == "pairs":
            v = tuple(tuple(p) for p in v)
        elif isinstance(v, list):
            v = tuple(v)
        kw[k] = v
    s = gev.EvalSettings(**kw)
    back = s.to_json()
    bad = sorted(k for k in d if _canon(back.get(k)) != _canon(d[k]))
    if bad:
        raise ValueError(f"the frozen evaluator settings do not round-trip through EvalSettings: {bad}")
    return s


def edit_table(input_runs: Sequence[str], raw_root: Path, results: Sequence[Path], version: Mapping, *,
               prereg_version: str, check_git: bool):
    """The evaluator's table on the same inputs as the export (interface 2.2): ``gates.evaluate.load_loops`` on the
    evaluation's input runs under the frozen settings of the export's version, ``build_table`` with the frozen gate
    settings and the copied result files. Returns (table, settings)."""
    from gates import evaluate as gev
    from gates.scores import GateSettings

    s = eval_settings(version["expected_settings"])
    gs = GateSettings()
    if _canon(gs.to_json()) != _canon(version["gate_settings"]):
        raise StopAndAsk("gate-settings", detail="GateSettings() is not the version's frozen gate settings")
    loops = gev.load_loops(list(input_runs), Path(raw_root), prereg_version=prereg_version, prereg_path=PREREG_PATH,
                           check_git=check_git, settings=s, gate_settings=gs)
    return gev.build_table(loops, gs, gev.read_results([Path(p) for p in results])), s


def _stage(code: str, fn: Callable, *a, **kw):
    """A reading under runbook S6: a refusal of a frozen or post-freeze function is a stop and ask with ``code``
    (``Incomplete``: ``b1-incomplete``); the evidence a function returns is never caught."""
    from gates.prereg import PreregRefused

    try:
        return fn(*a, **kw)
    except StopAndAsk:
        raise
    except pf.Incomplete as e:
        raise StopAndAsk("b1-incomplete", detail=f"{code}: {e}") from e
    except (pf.Refused, PreregRefused, ValueError, KeyError, TypeError, IndexError) as e:
        raise StopAndAsk(code, detail=f"{type(e).__name__}: {e}") from e


def routes_agree(a: np.ndarray, b: np.ndarray) -> bool:
    """Claude's choice 4: the same shape and undefined replicates, and equal to ``ROUTES_RTOL``/``ROUTES_ATOL``."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return bool(a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
                and np.allclose(a, b, rtol=ROUTES_RTOL, atol=ROUTES_ATOL, equal_nan=True))


# the context of one run ------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class Ctx:
    run_id: str
    dry: bool
    B: int
    MB: int
    out: Path
    runlist: dict
    runlist_sha256: str
    runlist_path: Path
    real_eval: dict | None
    real_eval_path: Path
    real_eval_sha256: str
    top2: dict | None
    top2_path: Path
    top2_sha256: str
    h1h2: dict | None
    h1h2_path: Path
    h1h2_sha256: str
    h1h2_commit: str | None
    prereg_version: str
    commit: str | None
    raw_root: Path
    committed_root: Path
    scm_out: Path
    scm_replicates: Path
    real_out: Path
    real_replicates: Path
    scm_copies_root: Path
    real_copies_root: Path | None
    current: dict
    config_roots: tuple
    frozen: dict
    tree: dict | None
    replacements: list = dataclasses.field(default_factory=list)


# the 8 tests ------------------------------------------------------------------------------------------------------------
def h1h2_tests(obj: Mapping, reading: str) -> dict:
    """The three H1/H2 tests of one reading of the module's file; a reading written whole as refused (4.4, 15.3 item
    4) counts all three as refused in it."""
    block = obj["readings"][reading]
    if _refused_block(block):
        return {t: H1H2Test(None, None, {}, {"reading": block["refused"]}) for t in H1H2_TESTS}
    return {t: h1h2_test(block["tests"][t]) for t in H1H2_TESTS}


def h3_test(ev_scm, stratum: str, completeness, points, run_id: str) -> tuple[inf.Test, dict, dict]:
    boot = _stage("h3", pf.h3_bootstrap, ev_scm, stratum, completeness=completeness, run_id=run_id)
    mixed = _stage("h3", pf.h3_mixed, ev_scm, stratum, points, completeness=completeness, run_id=run_id)
    extra = {"chosen_at_point": boot["chosen_at_point"], "ties_at_point": boot["ties_at_point"],
             "selected_share": boot["selected_share"], "mixed": {"chosen": mixed.get("chosen"),
                                                                 "ties": mixed.get("ties")}}
    return inf.Test("", boot["claim"], boot["evidence"], mixed["evidence"]), extra, boot


def f0_f1_test(f0: Sequence[dict], luna: Sequence[dict], B: int) -> tuple[inf.Test, dict]:
    f0_200 = [r for r in f0 if r["n_val"] == N200]
    luna200 = [r for r in luna if r["n_val"] == N200]
    boot = inf.f0_f1(f0_200, luna200, B=B)
    mixed = mm.f0_f1(f0_200, luna200)
    extra = {k: boot[k] for k in ("n_pairs", "only_a", "only_b", "instances")}
    return inf.Test("f0_f1", boot["claim"], boot["contrast"], mixed["contrast"]), extra


# the 17 members ---------------------------------------------------------------------------------------------------------
def _at(rows: Sequence[dict], n: int) -> list[dict]:
    return [r for r in rows if r["n_val"] == n]


def _paired_counts(res: Mapping) -> dict:
    return {k: res[k] for k in ("n_pairs", "only_a", "only_b", "instances")}


def counts_rows(rows: Sequence[dict], logs: Mapping) -> list[dict]:
    """Each row with its loop's online-FPR counts by the read at K = 100 (``online_fpr.loop_row`` on its records)."""
    return [ofpr.loop_row(r, logs[(str(r["run_id"]), str(r["loop_id"]))].records, READ_K) for r in rows]


def r12_zero(x):
    """Interface sections 6.9 and 16: ``numpy.round(x, 12) + 0.0`` (``post_freeze.r12``, then ``+ 0.0`` so that −0.0
    becomes 0.0): an array stays an array, NaN staying NaN; a number becomes a float; None (a missing point) stays
    None."""
    if x is None:
        return None
    return pf.r12(x) + 0.0


def fpr_member(rs_gated: Sequence[dict], rs_greedy: Sequence[dict], seed_namespace: str, MB: int,
               label: str) -> tuple[inf.Claim, inf.Boot, dict, dict]:
    """One of members 12-17 (interface section 8) on its per-loop count rows (``counts_rows``): the claim, the
    evidence, the member row's extra counts and ``online_fpr.contrast``'s result. The evidence is interface section
    16's: rebuilt from the contrast's point and replicates rounded by ``r12_zero``, with the same undefined rule
    ("against"), so its p-value, intervals and undefined count and share (and BH) read the rounded values."""
    res = ofpr.contrast(rs_gated, rs_greedy, seed_namespace=seed_namespace, B=MB, parts=(label,))
    ev = res["contrast"]
    rounded = inf.Boot(r12_zero(ev.point), r12_zero(ev.reps), undefined="against")
    return res["claim"], rounded, {"shared_cells": res["shared_cells"], "usable_cells": res["usable_cells"],
                                   "instances": res["instances"], "only_a": res["only_gated"],
                                   "only_b": res["only_greedy"]}, res


def loop_members(S: Mapping[str, Selected], keep: Callable[[dict], bool], MB: int, *, guarded: bool,
                 errors: list | None = None) -> dict:
    """Members 1-4 and 8-17 (interface section 8) on the selections' lines that ``keep`` takes: {name: (claim,
    evidence, extra[, the function's result])}; ``guarded`` (a sensitivity reading): a function's refusal gives
    {"computed": false, "refused": <type>} there instead of a stop and ask, its text in ``errors``."""
    def lines(name):
        return [ln for ln in S[name].lines if keep(ln)]

    rows = {name: rows_of(lines(name), READ_K, name) for name in SELECTIONS if name != "k300"}
    logs = {k: v for s in S.values() for k, v in s.logs.items()}
    luna, luna200 = rows["luna"], _at(rows["luna"], N200)
    out: dict = {}

    def m01():
        ev = inf.mean_boot(luna, "O_SU", by="cell", B=MB)
        return inf.band(1, 4), ev, {"n_loops": len(luna), "instances": len({r["instance_id"] for r in luna})}

    def m02():  # loops.jsonl lines, sorted as rows are (interface 3.3)
        res = inf.h1_logk(order(lines("k300")), B=MB)
        ev = inf.NotTestable("no data") if res["status"] == "untested" else res["slope"]
        return res["claim"], ev, {"n_loops": res["n_loops"], "instances": res.get("instances"),
                                  "status": res["status"]}, res

    def m03():
        res = inf.paired(luna200, _at(rows["c2"], N200), "O_SU", B=MB)
        return inf.at_most(0.0), res["contrast"], _paired_counts(res)

    def m04():
        res = inf.paired(luna200, _at(rows["tpe"], N200), "tgain_SU", B=MB, parts=(SEED_LABELS["m04"],))
        return inf.at_least(0.0), res["contrast"], _paired_counts(res)

    def paired_online(m):
        sel, n = PAIRED_ONLINE[m]
        partner = PARTNERS[sel]  # the run-id list's partner, checked equal (runlist_problems)
        res = inf.paired(_at(rows[sel], n), _at(rows[partner], n), "tgain_SU", B=MB, parts=(SEED_LABELS[m],))
        return inf.nonzero(), res["contrast"], _paired_counts(res)

    def fpr_online(m):  # interface section 16: the evidence rounded (fpr_member)
        sel, n, ns = FPR_ONLINE[m]
        partner = PARTNERS[sel]
        return fpr_member(counts_rows(_at(rows[sel], n), logs), counts_rows(_at(rows[partner], n), logs), ns, MB,
                          SEED_LABELS[m])[:3]

    fns: dict = {"m01": m01, "m02": m02, "m03": m03, "m04": m04}
    fns.update({m: (lambda m=m: paired_online(m)) for m in PAIRED_ONLINE})
    fns.update({m: (lambda m=m: fpr_online(m)) for m in FPR_ONLINE})
    for m in MEMBERS:
        if m not in fns:
            continue
        if guarded:
            try:
                out[m] = fns[m]()
            except ValueError as e:
                out[m] = {"computed": False, "refused": type(e).__name__}
                if errors is not None:
                    errors.append(f"sensitivity reading, {m}: the function refused its input:{LF}{_format(e)}")
        else:
            out[m] = _stage("member", fns[m])
    return out


def export_members(ev_scm, completeness, run_id: str) -> dict:
    """Members 5-7 (interface section 8): H3's bootstrap at n = 2,000 and 20,000, and the Occam statement, from B6's
    export."""
    out = {}
    for m, st in (("m05", "n=2000"), ("m06", "n=20000")):
        res = _stage("member", pf.h3_bootstrap, ev_scm, st, completeness=completeness, run_id=run_id)
        out[m] = (res["claim"], res["evidence"], {"B": res["B"]}, res)
    res = _stage("member", pf.occam_member7, ev_scm, completeness=completeness, run_id=run_id)
    out["m07"] = (res["pooled"]["claim"], res["pooled"]["evidence"], {"same_edits": res.get("same_edits")}, res)
    return out


# rows of g3.json --------------------------------------------------------------------------------------------------------
def test_rows(decided: Sequence[dict], extras: Mapping[str, dict]) -> list[dict]:
    """Interface 5.3's test rows: ``decide``'s row plus ``extra``."""
    return [{**r, "extra": extras.get(r["name"])} for r in decided]


def member_rows(decided: Sequence[dict], extras: Mapping[str, dict]) -> list[dict]:
    return [{**r, "member": MEMBERS.index(r["name"]) + 1, "extra": extras.get(r["name"])} for r in decided]


def evidence_row(name: str, claim: inf.Claim, boot: inf.Evidence | None, mixed: inf.Evidence | None = None,
                 extra: dict | None = None, refused: dict | None = None) -> dict:
    """A sensitivity row with no Holm or BH run: the claim and each method's ``summary(claim)`` alone."""
    row = {"name": name, "claim": dict(claim.__dict__), "decides": "nothing",
           "bootstrap": None if boot is None else boot.summary(claim),
           "mixed": None if mixed is None else mixed.summary(claim), "extra": extra}
    if refused:
        row.update(computed=False, refused=refused)
    return row


def check_family(tests: Sequence[inf.Test], members: Sequence) -> None:
    names = [t.name for t in tests]
    if names != list(FAMILY) or len(names) != 8:
        raise StopAndAsk("family-size", detail=f"tests {names}")
    mnames = [m[0] for m in members]
    if mnames != list(MEMBERS) or len(mnames) != 17:
        raise StopAndAsk("family-size", detail=f"members {mnames}")


# the readings -----------------------------------------------------------------------------------------------------------
def readings(c: Ctx, run: "_Run") -> dict:
    """Everything after the checks before any loop record (module docstring, "The order"); returns g3.json's body,
    the inputs' record and the H4 routes' agreement."""
    from gates import common
    from gates import evaluate as gev

    rl, b6 = c.runlist, c.runlist["b6"]
    scm_id = b6["scm_evaluation_run_id"]
    scm_copies = results_copies(b6["copies"])
    run.phase = "reading"

    # B6's stop conditions: the first step (interface 5.4)
    ev_scm = _stage("scm-evaluation", pf.load_evaluation, c.scm_out, c.scm_replicates, copies=scm_copies)
    try:
        b6r = g3_b6.check(b6, rl["replacements"], export_input_runs=ev_scm.rp.index.get("input_runs"),
                          raw_root=c.raw_root, current=c.current, copies_root=c.scm_copies_root,
                          config_roots=c.config_roots)
    except (g3_b6.B6Refused, pf.Refused, ValueError, KeyError, OSError) as e:
        raise StopAndAsk("b6-error", detail=f"{type(e).__name__}: {e}") from e
    for line in g3_b6.lines(b6r):
        run.say(line)
    if not b6r.ok:
        raise StopAndAsk("b6-stop-conditions", detail="; ".join(b6r.detail))
    if int(ev_scm.rp.index.get("B") or 0) != c.B:  # interface 15.3 item 3 (and 15.1 item 2 in a dry run)
        raise StopAndAsk("scm-evaluation", detail=f"the SCM export's B is {ev_scm.rp.index.get('B')}, not {c.B}")

    # the H1/H2 file, the run-id list, the real-evaluation file, top2.json, the families (interface 5.4)
    run.say(f"h1h2 checks true: {h1h2_checks_flag(c.h1h2, c.dry)}")
    bad = h1h2_file_problems(c.h1h2, run_id=c.run_id, B=c.B, dry=c.dry, prereg_version=c.prereg_version,
                             commit=c.commit, h1h2_commit=c.h1h2_commit)
    if bad:
        raise StopAndAsk("h1h2-file", detail="; ".join(bad))
    touched = [r for r in rl["replacements"] if r["run_id"] in H1H2_RUNS or r["replaces"].split("/")[0] in H1H2_RUNS]
    touched += [x for x in rl["excluded"] if x.split("/")[0] in H1H2_RUNS]
    if touched:
        raise StopAndAsk("h1h2-replacement", detail=f"{touched}")
    bad = real_eval_problems(c.real_eval, c.runlist_sha256)
    if bad:
        raise StopAndAsk("real-eval", detail="; ".join(bad))
    fp = pf.export_fingerprint(ev_scm.rp)
    if not isinstance(c.top2, dict) or c.top2.get("export") != fp or c.top2.get("run_id") != scm_id:
        raise StopAndAsk("top2-export", detail=f"top2.json's export {(c.top2 or {}).get('export')!r} and run id "
                                               f"{(c.top2 or {}).get('run_id')!r}, the SCM export's {fp} of {scm_id}")
    if len(FAMILY) != 8 or len(MEMBERS) != 17:
        raise StopAndAsk("family-size")
    re_ = c.real_eval
    nc = list(re_["not_complete"])
    real_id = re_["run_id"]

    # the selections' loops (interface 2.1, 3.1)
    loops = Loops(c.raw_root, c.committed_root, rl["excluded"])
    S = {name: loops.select(name, rl["selections"][name]) for name in SELECTIONS}

    def keep_all(_line):
        return True

    # H1/H2 (interface 4.4)
    h1h2 = h1h2_tests(c.h1h2, "primary")
    tests: dict[str, inf.Test] = {}
    extras: dict[str, dict] = {}
    for t in H1H2_TESTS:
        ht = h1h2[t]
        if ht.boot is None or ht.mixed is None:
            raise StopAndAsk("h1h2", detail=f"{t}: the primary reading has no evidence")
        tests[t] = inf.Test(t, H1H2_CLAIMS[t], ht.boot, ht.mixed)
        extras[t] = ht.fields

    # H3 (interface 7.4-7.5)
    c_scm = _stage("h3", pf.check_export_complete, ev_scm, b6r.designed)
    v_scm = _stage("scm-evaluation", pf.check_export_version, ev_scm, seed_namespace="scm", primary=True)
    tab_scm, s_scm = _stage("h3", edit_table, b6["input_runs"], c.raw_root,
                            [c.scm_copies_root / k for k in scm_copies], v_scm,
                            prereg_version=AMENDED_PREREG if c.dry else c.prereg_version, check_git=not c.dry)
    masks_scm = gev.strata_masks(tab_scm, s_scm)
    h3_boot = {}
    for t, st in H3_TESTS.items():
        def points(g, st=st):
            return gev.matched_points(tab_scm, masks_scm[st], g, s_scm)

        test, extras[t], h3_boot[t] = h3_test(ev_scm, st, c_scm, points, scm_id)
        tests[t] = dataclasses.replace(test, name=t)

    # F0 against F1 (interface 7.6)
    luna_rows = rows_of(S["luna"].lines, READ_K, "luna")
    f0_rows = rows_of(S["f0"].lines, READ_K, "f0")
    tests["f0_f1"], extras["f0_f1"] = _stage("f0-f1", f0_f1_test, f0_rows, luna_rows, c.B)

    # τ (interface 7.7)
    real_copies = results_copies(re_["copies"])
    real_root = c.real_copies_root
    for k, v in real_copies.items():  # interface 15.3 item 1: each real copy's bytes are the recorded ones
        p = None if real_root is None else Path(real_root) / k
        if p is None or not p.is_file() or _sha_file(p) != v:
            raise StopAndAsk("real-evaluation", detail=f"the real copy {k} is missing or its bytes are not the "
                                                       f"real-evaluation file's sha256")
    ev_real = _stage("real-evaluation", pf.load_evaluation, c.real_out, c.real_replicates, copies=real_copies)
    if int(ev_real.rp.index.get("B") or 0) != c.B:  # interface 15.3 item 3
        raise StopAndAsk("real-evaluation", detail=f"the real export's B is {ev_real.rp.index.get('B')}, not {c.B}")
    if list(re_["input_runs"]) != list(ev_real.rp.index.get("input_runs") or []):  # interface 15.3 item 2
        raise StopAndAsk("real-eval", detail=f"the real-evaluation file's input_runs {re_['input_runs']} are not the "
                                             f"real export's {ev_real.rp.index.get('input_runs')}")
    v_real = _stage("real-evaluation", pf.check_export_version, ev_real, seed_namespace="real", primary=True)
    s_real = _stage("real-evaluation", eval_settings, v_real["expected_settings"])
    real_config = g3_b6.resolve_config(re_["design_config"], roots=c.config_roots)
    designed_real = _stage("tau", pf.designed_edit_sets, c.raw_root, re_["input_runs"], [real_config],
                           settings=s_real, sample_seed=common.REAL_LOOP_SAMPLE_SEED)
    real_gates = [g for g in (pf.RANKED if re_["gate_results"] == "all" else pf.TAU_GATES) if g not in nc]
    c_real = _stage("tau", pf.check_export_complete, ev_real, designed_real, gates=real_gates)
    tau = _stage("tau", pf.tau, ev_scm, ev_real, completeness={"scm": c_scm, "real": c_real}, not_complete=nc,
                 run_ids={"scm": scm_id, "real": real_id})
    tests["tau"] = inf.Test("tau", tau["claim"], tau["evidence"], None)
    extras["tau"] = {"tau_gates": tau["tau_gates"], "left_out": tau["left_out"], "per_stratum": tau["per_stratum"],
                     "B": tau["B"]}

    # H4 (interface 7.8)
    h4g = _stage("h4", pf.h4_gate, c.top2, tau)
    tab_r = s_r = counts = None
    routes = None
    if h4g["gate"] is None:
        _stage("h4", pf.h4_cut, ev_real, None, {}, completeness=c_real, not_complete=nc, run_id=real_id)
        tests["h4_cut"] = inf.Test("h4_cut", inf.H4_CUT, inf.NotTestable(h4g["why"]), inf.NotTestable(h4g["why"]))
        extras["h4_cut"] = {"gate": None, "rank": None, "acceptance_share": None, "fpr_gate": None,
                            "fpr_greedy": None}
    else:
        gate = h4g["gate"]
        tab_r, s_r = _stage("h4", edit_table, re_["input_runs"], c.raw_root, [real_root / k for k in real_copies],
                            v_real, prereg_version=AMENDED_PREREG if c.dry else c.prereg_version,
                            check_git=not c.dry)
        counts = _stage("h4", h4_counts, tab_r, s_r, "pooled", gate)
        if not counts["A"] > 0:
            # review point 1: the gate accepts no real accepted edit, one of PREREG.md:142's not-testable cases
            # (interface 7.8 "else none"): FPR_gate and the cut are undefined, so the export route has no point to
            # check against these counts. B7's and B1's checks still run (post_freeze.h4_cut with no gate); the
            # bootstrap's evidence is not testable, the mixed side mixed_model.h4_fpr_cut's own NotTestable, and
            # neither route has a cut to compare (h4_routes_agree null).
            _stage("h4", pf.h4_cut, ev_real, None, {}, completeness=c_real, not_complete=nc, run_id=real_id)
            boot_ev = inf.NotTestable(H4_NO_ACCEPTANCE)
        else:
            cut = _stage("h4", pf.h4_cut, ev_real, gate, counts, completeness=c_real, not_complete=nc,
                         run_id=real_id)
            alt = _stage("h4", inf.h4_cut_boot, counts, cells=ev_real.rp.index["cells"],
                         B=int(ev_real.rp.index["B"]))
            routes = routes_agree(cut["cut"].reps, alt["cut"].reps)
            boot_ev = cut["cut"]
        mixed = _stage("h4", mm.h4_fpr_cut, counts)  # after B7's and B1's checks, as before
        tests["h4_cut"] = inf.Test("h4_cut", inf.H4_CUT, boot_ev, mixed["evidence"])
        extras["h4_cut"] = {"gate": gate, "rank": h4g["rank"], "acceptance_share": counts["acceptance_share"],
                            "fpr_gate": counts["fpr_gate"], "fpr_greedy": counts["fpr_greedy"]}

    # the family and Holm (interface 6.7, 7)
    family = [dataclasses.replace(tests[t], name=t) for t in FAMILY]
    lm = loop_members(S, keep_all, c.MB, guarded=False)
    em = export_members(ev_scm, c_scm, scm_id)
    members = [(m, *(lm.get(m) or em[m])[:3]) for m in MEMBERS]
    check_family(family, members)
    decided = inf.decide(family)
    bh = inf.bh_decide([(m, claim, ev) for m, claim, ev, _ in members])
    m_extras = {m: extra for m, _, _, extra in members}

    # sensitivity readings (interface 12.2)
    sens_trunc = sensitivity_reading(
        S, lambda ln: not ln.get("truncated"), c.MB, c.B,
        h1h2=h1h2_tests(c.h1h2, "without_truncated_loops"), primary_tests=None, primary_members=None,
        export_reasons={t: NOT_RECOMPUTED_EXPORT for t in EXPORT_TESTS},
        export_member_reasons={m: NOT_RECOMPUTED_EXPORT for m in EXPORT_MEMBERS}, errors=run.errors)
    reps_set = {(r["run_id"], r["loop_id"]) for r in rl["replacements"]}
    if not reps_set:
        sens_reps: dict = {"same_as_primary": True}
    else:
        rep_runs = {r["run_id"] for r in rl["replacements"]}
        scm_touched = bool(rep_runs & set(ev_scm.rp.index.get("input_runs") or []))
        real_touched = bool(rep_runs & set(ev_real.rp.index.get("input_runs") or []))
        t_reasons = {t: NOT_RECOMPUTED_REPLACEMENT for t, hit in (
            ("h3_n200", scm_touched), ("h3_n2000plus", scm_touched), ("tau", scm_touched or real_touched),
            ("h4_cut", scm_touched or real_touched)) if hit}
        m_reasons = {m: NOT_RECOMPUTED_REPLACEMENT for m in EXPORT_MEMBERS if scm_touched}
        sens_reps = sensitivity_reading(
            S, lambda ln: (str(ln.get("run_id")), str(ln.get("loop_id"))) not in reps_set, c.MB, c.B,
            h1h2=h1h2, primary_tests={t: tests[t] for t in FAMILY},
            primary_members={m: (claim, ev, extra) for m, claim, ev, extra in members},
            export_reasons=t_reasons, export_member_reasons=m_reasons, extras=extras, m_extras=m_extras,
            errors=run.errors)

    # descriptive readings (interface 12.2; runbook R24)
    descriptive = descriptive_readings(S, loops, c.MB, lm, em, ev_real, v_real, tab_r, s_r, h4g.get("gate"), run)

    body = {"format": RESULTS_FORMAT, "run_id": c.run_id, "synthetic": c.dry, "prereg_sha256": c.prereg_version,
            "b6_stop_conditions": dict(b6r.lines),
            "h1h2_checks": {k: (c.h1h2.get("checks") or {}).get(k) for k in ("replicates_match_g2", "points_match_g2")},
            "h4_routes_agree": routes, "family": list(FAMILY), "members_order": list(MEMBERS),
            "seed_labels": dict(SEED_LABELS),
            "not_done": {name: S[name].not_done for name in SELECTIONS},
            "primary": {"tests": test_rows(decided, extras), "members": member_rows(bh, m_extras)},
            "sensitivity": {"without_truncated_loops": sens_trunc, "without_replacements": sens_reps},
            "descriptive": descriptive}
    exports = {"scm": export_record(c.scm_out, c.scm_replicates, ev_scm, scm_copies, c.scm_copies_root),
               "real": export_record(c.real_out, c.real_replicates, ev_real, real_copies, real_root)}
    configs = {"scm": {"path": _rel(g3_b6.resolve_config(b6["design_config"], roots=c.config_roots)),
                       "sha256": _sha_file(g3_b6.resolve_config(b6["design_config"], roots=c.config_roots))},
               "real": {"path": _rel(real_config), "sha256": _sha_file(real_config)}}
    return {"body": body, "routes": routes, "exports": exports, "configs": configs,
            "loop_list_sha256": b6r.loop_list_sha256}


def h4_counts(tab, s, stratum: str, gate: str) -> dict:
    """Interface 7.8's counts: the gate's per-edit points on the real table's stratum (``matched_points``), then
    ``inference.h4_loop_counts`` with each edit's loop, dataset, label, the gate's acceptance at its own rule and the
    loop's draw."""
    from gates import evaluate as gev

    p = gev.matched_points(tab, gev.strata_masks(tab, s)[stratum], gate, s)
    draws = list(p["draw"])
    if any(d is None for d in draws):
        raise ValueError("a real loop without a draw index: H4's joint draw needs each loop's draw")
    return inf.h4_loop_counts([str(x) for x in p["loop"]], [str(x) for x in p["instance"]], np.asarray(p["label"], bool),
                              np.asarray(p["accept_gate"], np.float64), draw=[int(d) for d in draws])


def export_record(out_dir: Path, reps_dir: Path, ev, copies: Mapping[str, str], copies_root: Path) -> dict:
    """inputs.json's record of one evaluation (interface 15.1 item 1): its files' sha256, its export's fingerprint, B,
    PREREG and input runs, and each ``*/results.jsonl`` copy's path and the sha256 of its bytes as read (15.3 item 1),
    not the value the run-id list or the real-evaluation file records."""
    return {"out_dir": _rel(out_dir), "replicates_dir": _rel(reps_dir), "run_id": ev.rp.index.get("run_id"),
            "meta_sha256": _sha_file(Path(out_dir) / "meta.json"),
            "summary_sha256": _sha_file(Path(out_dir) / "summary.json"),
            "replicates_json_sha256": _sha_file(Path(reps_dir) / "replicates.json"),
            "fingerprint": pf.export_fingerprint(ev.rp), "B": int(ev.rp.index["B"]),
            "prereg_sha256": ev.rp.index.get("prereg_sha256"), "input_runs": ev.rp.index.get("input_runs"),
            "copies": {k: {"path": _rel(Path(copies_root) / k), "sha256": _sha_file(Path(copies_root) / k)}
                       for k in copies}}


def sensitivity_reading(S: Mapping[str, Selected], keep: Callable[[dict], bool], MB: int, B: int, *, h1h2: Mapping,
                        primary_tests: Mapping | None, primary_members: Mapping | None, export_reasons: Mapping,
                        export_member_reasons: Mapping, extras: Mapping | None = None,
                        m_extras: Mapping | None = None, errors: list | None = None) -> dict:
    """One sensitivity reading (interface 12.2; Claude's choice 9): F0 against F1 and the loop-row members recomputed
    on the lines ``keep`` takes; the H1/H2 tests from ``h1h2`` (the module's reading "without truncated loops", or the
    primary's for "without approved replacements", whose runs hold none); the export-based tests and members either
    ``export_reasons``' not-computed ones or, with ``primary_tests``/``primary_members``, the primary's evidence. Holm
    (BH) runs only over a full family; otherwise each available test (member) is reported with its claim and evidence
    alone. A refusal's text goes to ``errors``."""
    not_computed: dict = {}
    tests: dict = {}
    t_extra: dict = {}
    refused_tests: dict = {}
    for t in H1H2_TESTS:
        ht = h1h2[t]
        if ht.refused:
            refused_tests[t] = ht.refused
        else:
            tests[t] = inf.Test(t, H1H2_CLAIMS[t], ht.boot, ht.mixed)
            t_extra[t] = ht.fields
    try:
        luna = rows_of([ln for ln in S["luna"].lines if keep(ln)], READ_K, "luna")
        f0 = rows_of([ln for ln in S["f0"].lines if keep(ln)], READ_K, "f0")
        tests["f0_f1"], t_extra["f0_f1"] = f0_f1_test(f0, luna, B)
    except ValueError as e:
        refused_tests["f0_f1"] = {"test": type(e).__name__}
        if errors is not None:
            errors.append(f"sensitivity reading, f0_f1: a frozen function refused its input:{LF}{_format(e)}")
    for t in EXPORT_TESTS:
        if t in export_reasons:
            not_computed[t] = export_reasons[t]
        elif primary_tests is not None:
            tests[t] = primary_tests[t]
            t_extra[t] = (extras or {}).get(t)
    members: dict = {}
    m_extra: dict = {}
    refused_members: dict = {}
    for m, v in loop_members(S, keep, MB, guarded=True, errors=errors).items():
        if isinstance(v, dict):
            refused_members[m] = {"member": v["refused"]}
        else:
            members[m] = (v[0], v[1])
            m_extra[m] = v[2]
    for m in EXPORT_MEMBERS:
        if m in export_member_reasons:
            not_computed[m] = export_member_reasons[m]
        elif primary_members is not None:
            members[m] = primary_members[m][:2]
            m_extra[m] = (m_extras or {}).get(m)
    full_tests = all(t in tests for t in FAMILY)
    full_members = all(m in members for m in MEMBERS)
    out: dict = {"not_computed": not_computed, "holm_run": full_tests, "bh_run": full_members}
    if full_tests:
        out["tests"] = test_rows(inf.decide([dataclasses.replace(tests[t], name=t) for t in FAMILY]), t_extra)
    else:
        out["note_tests"] = DECIDES_NOTHING
        out["tests"] = ([evidence_row(t, tests[t].claim, tests[t].boot, tests[t].mixed, t_extra.get(t))
                         for t in FAMILY if t in tests]
                        + [{"name": t, "computed": False, "refused": refused_tests[t]} for t in FAMILY
                           if t in refused_tests])
    if full_members:
        out["members"] = member_rows(inf.bh_decide([(m, *members[m]) for m in MEMBERS]), m_extra)
    else:
        out["note_members"] = DECIDES_NOTHING
        out["members"] = ([evidence_row(m, members[m][0], members[m][1], None, m_extra.get(m)) for m in MEMBERS
                           if m in members]
                          + [{"name": m, "computed": False, "refused": refused_members[m]} for m in MEMBERS
                             if m in refused_members])
    return out


def _guarded(fn: Callable, run: "_Run", what: str):
    """A descriptive reading: a refusal gives {"computed": false, "refused": <type>} (Claude's choice 10), its text in
    errors.txt."""
    try:
        return fn()
    except (ValueError, KeyError, TypeError, pf.Refused) as e:
        run.errors.append(f"descriptive reading {what} not computed: {''.join(traceback.format_exception(e))}")
        return {"computed": False, "refused": type(e).__name__}


def h1h2_run_rows(loops: Loops) -> tuple[list[dict], dict]:
    """Every arm's rows of the H1/H2 run list (m2-f1-grid and m2-controls): their done loops' lines (``excluded`` left
    out), ``inference.reads`` at K = 100, sorted (3.3); and the loops ``reads`` skipped, counted by reason (descriptive:
    not a stop)."""
    skipped: list = []
    rows = order(inf.reads(loops.run_lines(H1H2_RUNS), K=READ_K, skipped=skipped))
    counts: dict = {}
    for _, _, why in skipped:
        counts[why] = counts.get(why, 0) + 1
    return rows, counts


def descriptive_readings(S: Mapping[str, Selected], loops: Loops, MB: int, lm: Mapping, em: Mapping, ev_real, v_real,
                         tab_r, s_r, gate: str | None, run: "_Run") -> dict:
    """Interface 12.2's descriptive block (Claude's choice 10): E1 and E1 adjusted on every arm of the H1/H2 run list,
    ``e1_adjusted``'s own rule keeping the starter arms in β̂'s fit and reporting the others unadjusted (the approved
    arm set), and the per-n readings."""
    luna = rows_of(S["luna"].lines, READ_K, "luna")
    arm_rows: dict = {}

    def h1h2_rows():
        if "rows" not in arm_rows:
            arm_rows["rows"], arm_rows["skipped"] = h1h2_run_rows(loops)
        return arm_rows["rows"]

    def e1():
        rs = h1h2_rows()
        out: dict = {"skipped": dict(arm_rows["skipped"]), "arms": {}}
        for arm in sorted({inf.arm_of(r) for r in rs}):
            ra = [r for r in rs if inf.arm_of(r) == arm]
            out["arms"][arm] = {str(n): inf.mean_boot(_at(ra, n), "O_SU", by="loop", B=MB,
                                                      parts=("g3-e1", arm, n)).summary()
                                for n in sorted({r["n_val"] for r in ra})}
        return out

    def e1_adj():
        rs = h1h2_rows()
        arms = sorted({inf.arm_of(r) for r in rs})
        base = inf.arm_of(luna[0]) if luna else None
        pairs = [(base, a) for a in arms if base is not None and a != base and base in arms]
        return {**plain(inf.e1_adjusted(rs, pairs=pairs, B=MB)), "arms_given": arms,
                "pairs_given": [list(p) for p in pairs]}

    def member1_per_n():
        return {str(n): inf.mean_boot(_at(luna, n), "O_SU", by="loop", B=MB,
                                      parts=("g3-m01-per-n", n)).summary()
                for n in sorted({r["n_val"] for r in luna})}

    def logk_per_k():
        res = lm["m02"][3] if isinstance(lm.get("m02"), tuple) and len(lm["m02"]) > 3 else None
        return None if res is None or res.get("per_k") is None else plain(res["per_k"])

    def occam_per_n():
        return plain(em["m07"][3]["per_n"])

    def h4_per_n():
        if gate is None or tab_r is None:
            return None
        out = {}
        for n in (N200, N2000):
            st = f"n={n}"

            def one(st=st):
                counts = h4_counts(tab_r, s_r, st, gate)
                res = inf.h4_cut_from_export(ev_real.rp, gate, counts, stratum=st,
                                             expected_settings=v_real["expected_settings"],
                                             prereg_sha256=v_real["prereg_sha256"])
                return {"cut": res["cut"].summary(inf.H4_CUT), "acceptance_share": counts["acceptance_share"]}

            out[st] = _guarded(one, run, f"h4 cut at {st}")
        return out

    return {"e1": _guarded(e1, run, "e1"), "e1_adjusted": _guarded(e1_adj, run, "e1_adjusted"),
            "per_n": {"member1": _guarded(member1_per_n, run, "member 1 per n"),
                      "h1_logk_per_k": _guarded(logk_per_k, run, "h1_logk per K"),
                      "occam_per_n": _guarded(occam_per_n, run, "occam per n"),
                      "h4_cut_per_n": _guarded(h4_per_n, run, "h4 cut per n")}}


# checks before any loop record is read ------------------------------------------------------------------------------------
def check_prereg(version: str) -> dict:
    """The amended PREREG by its full sha256 (B7: the rules in force when the claim is read): ``version`` is the chain's
    last version and ``gates.prereg.require_frozen_prereg`` accepts it (a committed, unchanged PREREG.md)."""
    from gates.prereg import PreregRefused, require_frozen_prereg

    if not (isinstance(version, str) and SHA_RE.match(version)) or version != AMENDED_PREREG \
            or version != pf.PREREG_CHAIN[-1]["sha256"]:
        raise Refused("prereg", detail="--prereg-version is not the amended PREREG's full sha256")
    try:
        got = require_frozen_prereg(version, PREREG_PATH, check_git=True)
    except PreregRefused as e:
        raise Refused("prereg", detail=str(e)) from None
    return got


def git_state(run_inputs: Sequence[Path] = ()) -> dict:
    from harness.gitstate import git_state as gs

    return gs(REPO, run_inputs=list(run_inputs))


def check_tree(commit: str, run_inputs: Sequence[Path]) -> dict:
    """A clean checkout at exactly ``commit`` (``harness.gitstate``'s rule, the design configs as run inputs)."""
    from harness.gitstate import GitStateError

    try:
        g = git_state(run_inputs)
    except GitStateError as e:
        raise Refused("git", detail=str(e)) from None
    codes = [c for c, bad in (("commit", g.get("git_commit") != commit), ("dirty-tree", g.get("git_dirty_tracked")),
                              ("untracked-code", g.get("git_untracked_code"))) if bad]
    if codes:
        raise Refused(*codes, detail=f"HEAD {g.get('git_commit')}, --commit {commit}; {g.get('dirty_reasons')}; "
                                     f"{g.get('untracked_code')}")
    return g


def frozen_files(root: Path = REPO) -> dict:
    return {p: _sha_file(Path(root) / p) for p in FROZEN_FILES_SHA256}


def check_frozen_files() -> dict:
    have = frozen_files()
    if have != FROZEN_FILES_SHA256:
        raise Refused("frozen-files", detail=f"files {have}")
    return have


def parse_current(items: Sequence[str]) -> dict:
    out = {}
    for it in items:
        run, sep, f = str(it).partition("=")
        if not sep or not RUN_ID_RE.fullmatch(run) or not f or run in out:
            raise Refused("current", detail=f"--current {it!r}")
        out[run] = Path(f)
    return out


def _load_sha(path: Path | None, want: str | None, code: str, *, dry: bool) -> tuple[dict | None, str]:
    """A JSON input file and its sha256, refused unless the sha256 is ``want`` (a real run; a dry run's files are
    taken as they are, ``want`` None)."""
    if path is None or not Path(path).is_file():
        raise Refused(code, detail=f"{path} is not a file")
    sha = _sha_file(path)
    if not dry and sha != want:
        raise Refused(code, detail=f"{Path(path).name}: sha256 {sha}, not {want}")
    try:
        return _read_json(path), sha
    except ValueError as e:
        if code == "runlist-sha256":
            raise Refused("runlist", detail=f"{type(e).__name__}: {e}") from None
        return None, sha


REAL_ARGS = ("prereg_version", "commit", "runlist", "runlist_sha256", "real_eval", "real_eval_sha256", "top2",
             "top2_sha256", "h1h2", "h1h2_sha256", "scm_eval_out", "scm_replicates", "real_eval_out",
             "real_replicates")
DRY_FORBIDDEN = ("prereg_version", "commit", "runlist", "runlist_sha256", "real_eval", "real_eval_sha256", "top2",
                 "top2_sha256", "h1h2_commit", "scm_eval_out", "scm_replicates", "real_eval_out", "real_replicates",
                 "raw_root", "committed_root", "copies_root")


def before_records(a, run: "_Run") -> Ctx:
    """Every check made before a loop record is read, each a refusal (exit 2): the arguments, the run id and B, the
    output folder not existing yet, the PREREG version, the clean checkout and the frozen files (the first two not in a
    dry run), the input files' sha256 and the run-id list's form, ``--current``. No folder is made here (review point
    3): ``cmd_run`` makes it once all of these pass; until then a refusal's ``errors.txt`` goes to
    ``<run_id>.refused-<UTC stamp>/`` (``run.refused_id``), so a refusal leaves the run id free."""
    dry = a.synthetic_root is not None
    if not RUN_ID_RE.fullmatch(a.run_id or ""):
        raise Refused("run-id", detail=f"{a.run_id!r}")
    if a.run_id.startswith(DRY_PREFIX) != dry:
        raise Refused("run-id", detail=f"{'a dry' if dry else 'a real'} run's id {a.run_id!r}")
    run.refused_id, run.phase = a.run_id, "checks"
    if dry:
        given = [n for n in DRY_FORBIDDEN if getattr(a, n) is not None] + (["current"] if a.current else [])
        if given or a.h1h2 is None or a.h1h2_sha256 is None:
            raise Refused("arguments", detail=f"a dry run takes no {given}, and needs --h1h2 and --h1h2-sha256")
        B = REAL_PRIMARY_B if a.bootstrap is None else int(a.bootstrap)
        if B < 1:
            raise Refused("bootstrap", detail=f"B = {B}")
        MB = min(B, REAL_MEMBER_B)
    else:
        missing = [n for n in REAL_ARGS if getattr(a, n) is None] + ([] if a.current else ["current"])
        if missing or a.bootstrap is not None:
            raise Refused("arguments", detail=f"a real run needs {missing} and takes no --bootstrap or "
                                              f"--synthetic-root")
        if not COMMIT_RE.match(a.commit) or (a.h1h2_commit is not None and not COMMIT_RE.match(a.h1h2_commit)):
            raise Refused("commit", detail="--commit or --h1h2-commit is not a 40-hex commit")
        B, MB = REAL_PRIMARY_B, REAL_MEMBER_B
    out = Path(OUT_ROOT) / a.run_id
    if out.exists():
        raise Refused("output-exists", detail=str(out))

    if dry:
        root = Path(a.synthetic_root)
        paths = {k: root / v for k, v in SYN.items()}
        if not all(p.exists() for p in paths.values()):
            raise Refused("synthetic-root", detail=f"{[str(p) for p in paths.values() if not p.exists()]}")
        prereg_version, commit, tree = AMENDED_PREREG, None, None
        frozen = check_frozen_files()
        raw_root, committed_root = paths["raw"], paths["committed"]
        scm_out, scm_reps, real_out, real_reps = (paths["scm_out"], paths["scm_replicates"], paths["real_out"],
                                                  paths["real_replicates"])
        config_roots = (paths["runlist"].parent,)  # interface 15.2 item 18: the folder that holds the run-id list
    else:
        prereg_version, commit = a.prereg_version, a.commit
        check_prereg(prereg_version)
        frozen = check_frozen_files()
        raw_root = Path(a.raw_root) if a.raw_root is not None else ls.RAW_ROOT
        committed_root = Path(a.committed_root) if a.committed_root is not None else ls.COMMITTED_ROOT
        scm_out, scm_reps, real_out, real_reps = (Path(a.scm_eval_out), Path(a.scm_replicates),
                                                  Path(a.real_eval_out), Path(a.real_replicates))
        config_roots = ()
        paths = {"runlist": Path(a.runlist), "real_eval": Path(a.real_eval), "top2": Path(a.top2)}
        tree = None  # checked below, once the design configs are known (as run inputs)

    runlist, runlist_sha = _load_sha(paths["runlist"], a.runlist_sha256, "runlist-sha256", dry=dry)
    bad = runlist_problems(runlist)
    if bad:
        raise Refused("runlist", detail="; ".join(bad))
    if runlist["prereg_sha256"] != prereg_version:
        raise Refused("runlist", detail="the run-id list's prereg_sha256 is not the runner's PREREG version")
    real_eval, real_sha = _load_sha(paths["real_eval"], a.real_eval_sha256, "real-eval-sha256", dry=dry)
    top2, top2_sha = _load_sha(paths["top2"], a.top2_sha256, "top2-sha256", dry=dry)
    h1h2, h1h2_sha = _load_sha(Path(a.h1h2), a.h1h2_sha256, "h1h2-sha256", dry=False)
    b6 = runlist["b6"]
    if dry:
        current = {r: paths["current"] / r / g3_b6.RESULTS_FILE for r in b6["gate_runs"]}
        scm_copies_root = real_copies_root = paths["copies"]
    else:
        current = parse_current(a.current)
        if a.copies_root is not None:
            scm_copies_root = real_copies_root = Path(a.copies_root)
        else:
            scm_copies_root = REPLICATES_ROOT / b6["scm_evaluation_run_id"] / "inputs"
            real_copies_root = (REPLICATES_ROOT / real_eval["run_id"] / "inputs"
                                if isinstance(real_eval, dict) and isinstance(real_eval.get("run_id"), str) else None)
    try:
        g3_b6.check_current(b6["gate_runs"], current)
    except g3_b6.B6Refused as e:
        raise Refused("current", detail=str(e)) from None
    if not all(Path(f).is_file() for f in current.values()):
        raise Refused("current", detail="a --current file is missing")
    if not dry:
        configs = [g3_b6.resolve_config(b6["design_config"])]
        if isinstance(real_eval, dict) and isinstance(real_eval.get("design_config"), str):
            configs.append(g3_b6.resolve_config(real_eval["design_config"]))
        tree = check_tree(commit, configs)
    return Ctx(run_id=a.run_id, dry=dry, B=B, MB=MB, out=out, runlist=runlist, runlist_sha256=runlist_sha,
               runlist_path=paths["runlist"], real_eval=real_eval, real_eval_path=paths["real_eval"],
               real_eval_sha256=real_sha, top2=top2, top2_path=paths["top2"], top2_sha256=top2_sha, h1h2=h1h2,
               h1h2_path=Path(a.h1h2), h1h2_sha256=h1h2_sha, h1h2_commit=a.h1h2_commit,
               prereg_version=prereg_version, commit=commit, raw_root=Path(raw_root),
               committed_root=Path(committed_root), scm_out=scm_out, scm_replicates=scm_reps, real_out=real_out,
               real_replicates=real_reps, scm_copies_root=Path(scm_copies_root),
               real_copies_root=None if real_copies_root is None else Path(real_copies_root), current=current,
               config_roots=config_roots, frozen=frozen, tree=tree)


def make_out(out: Path) -> None:
    """The run's output folder, made once every check before any record has passed (review point 3); a folder made
    meanwhile is ``output-exists``."""
    try:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).mkdir(exist_ok=False)
    except FileExistsError:
        raise Refused("output-exists", detail=str(out)) from None
    except OSError as e:
        raise Refused("output-folder", detail=type(e).__name__) from None


def dry_replacements(c: Ctx) -> list[str]:
    """What a dry run replaces (module docstring, "The dry run"), for meta.json."""
    out = ["the PREREG version check (gates.prereg.require_frozen_prereg on --prereg-version): skipped; the amended "
           "PREREG's sha256 is taken as the runner's version",
           "the clean checkout at --commit (harness.gitstate): skipped; the git state is recorded only",
           "the H1/H2 file's commit and PREREG route (interface 5.4): not checked",
           "gates.evaluate.load_loops' PREREG guard: check_git false (PREREG.md's sha256 and its not being a draft "
           "are still checked)"]
    if c.B != REAL_PRIMARY_B:
        out.append(f"inference.PRIMARY_BOOTSTRAP set to the dry run's B = {c.B} for the run (tests/test_post_freeze.py"
                   f"'s _primary_count fixture, lines 54-56), so the synthetic exports' B counts as the primary count")
    return out


# outputs -----------------------------------------------------------------------------------------------------------------
def _threads() -> dict:
    from threadpoolctl import threadpool_info

    return {"env": {v: os.environ.get(v) for v in THREAD_ENV},
            "threadpoolctl": sorted(({k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                                     for p in threadpool_info()), key=lambda p: json.dumps(p, sort_keys=True))}


def _packages() -> dict:
    import scipy
    import threadpoolctl

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def inputs_record(c: Ctx, res: Mapping) -> dict:
    return {"experiment": EXPERIMENT, "run_id": c.run_id, "synthetic": c.dry, "prereg_version": c.prereg_version,
            "runlist": {"path": _rel(c.runlist_path), "sha256": c.runlist_sha256},
            "real_eval": {"path": _rel(c.real_eval_path), "sha256": c.real_eval_sha256},
            "top2": {"path": _rel(c.top2_path), "sha256": c.top2_sha256},
            "h1h2": {"path": _rel(c.h1h2_path), "sha256": c.h1h2_sha256, "h1h2_commit": c.h1h2_commit},
            "exports": res["exports"], "design_configs": res["configs"],
            "b6_loop_list_sha256": res["loop_list_sha256"],
            "current": {r: {"path": _rel(p), "sha256": _sha_file(p)} for r, p in sorted(c.current.items())},
            "raw_root": _rel(c.raw_root), "committed_root": _rel(c.committed_root),
            "B": {"primary_tests": c.B, "members_1_4_8_17": c.MB,
                  "members_5_7": res["exports"]["scm"]["B"], "tau": min(res["exports"]["scm"]["B"],
                                                                        res["exports"]["real"]["B"]),
                  "h3_h4": {"scm": res["exports"]["scm"]["B"], "real": res["exports"]["real"]["B"]}},
            "seed_labels": dict(SEED_LABELS)}


def meta_record(run: "_Run", exit_reason: str) -> dict:
    """meta.json (interface 5.2; review point 7): the run's command, scripts, PREREG version, git state, B, threads,
    packages, times and exit reason, and ``outputs_sha256`` holding only the files written before it (none on a stop
    but h4-routes; errors.txt, appended after, is not among them)."""
    c = run.ctx
    try:
        git = c.tree if c.tree is not None else git_state()
    except Exception as e:  # noqa: BLE001 - the dry run only records the state
        git = {"error": type(e).__name__}
    return {"experiment": EXPERIMENT, "run_id": c.run_id, "script": SCRIPT, "command": run.command,
            "scripts_sha256": {p: _sha_file(REPO / p) for p in SCRIPTS if (REPO / p).is_file()},
            "synthetic": c.dry, "prereg_version": c.prereg_version, "commit": c.commit,
            "git_commit": git.get("git_commit"), "git_dirty": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "git_checked": not c.dry,
            "frozen_files_sha256": c.frozen, "dry_replacements": dry_replacements(c) if c.dry else [],
            "B": {"primary_tests": c.B, "members": c.MB}, "threads": _threads(), "packages": _packages(),
            "started_utc": run.started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "cpu_seconds": time.process_time() - run.cpu0, "wall_seconds": time.perf_counter() - run.wall0,
            "exit_reason": exit_reason, "tokens": 0, "cost_usd": 0.0, "paid_calls": 0,
            "outputs_sha256": dict(run.shas)}


def write_meta(run: "_Run", exit_reason: str) -> str:
    """Write meta.json (``run.meta_written`` once written); its sha256."""
    sha = _write_json(run.ctx.out / META_FILE, meta_record(run, exit_reason))
    run.meta_written = True
    return sha


def meta_on_exit(run: "_Run", exit_reason: str) -> None:
    """Review point 7: on an exit other than "done" and "stop and ask: h4-routes" (which ``cmd_run`` records itself),
    meta.json once the output folder exists, its fixed sha line printed before the exit line (Claude's choice); a
    failure to write it goes to errors.txt."""
    if run.out_dir is None or run.ctx is None or run.meta_written:
        return
    try:
        sha = write_meta(run, exit_reason)
    except BaseException as e:  # noqa: BLE001 - recorded in errors.txt; the exit line follows as it would
        run.errors.append(f"meta.json could not be written: {_format(e)}")
        return
    run.say(f"{META_FILE} sha256: {sha}")


def cmd_run(a, argv: Sequence[str], run: "_Run") -> int:
    run.started, run.cpu0, run.wall0 = datetime.now(timezone.utc).isoformat(), time.process_time(), time.perf_counter()
    run.command = "uv run python -m analysis.g3_runner " + " ".join(argv)
    c = before_records(a, run)
    make_out(c.out)  # review point 3: only now, every check before any record passed
    run.out_dir, run.ctx = c.out, c
    saved = inf.PRIMARY_BOOTSTRAP
    if c.dry:
        inf.PRIMARY_BOOTSTRAP = c.B  # a listed replacement (dry_replacements)
    try:
        res = readings(c, run)
    finally:
        inf.PRIMARY_BOOTSTRAP = saved
    run.say(f"h4 routes agree: {_tf(res['routes'])}")
    run.shas[G3_FILE] = _write_json(c.out / G3_FILE, res["body"])
    run.shas[INPUTS_FILE] = _write_json(c.out / INPUTS_FILE, inputs_record(c, res))
    shas = dict(run.shas)
    shas[META_FILE] = write_meta(run, "done" if res["routes"] is not False else "stop and ask: h4-routes")
    for name in (G3_FILE, INPUTS_FILE, META_FILE):
        run.say(f"{name} sha256: {shas[name]}")
    if res["routes"] is False:
        raise StopAndAsk("h4-routes", detail="the export route and the counts route give other replicates")
    run.say("done")
    return 0


def cmd_b6_check(a, run: "_Run") -> int:
    """Gap 4's check alone, for A3 (interface 5.1): the three lines, then "done", or "stop and ask:
    b6-stop-conditions" on any false."""
    err = Path(a.err)
    if err.exists():
        raise Refused("arguments", detail="--err exists already")
    run.err_path = err
    runlist, sha = _load_sha(Path(a.runlist), a.runlist_sha256, "runlist-sha256", dry=False)
    bad = runlist_problems(runlist)
    if bad:
        raise Refused("runlist", detail="; ".join(bad))
    b6 = runlist["b6"]
    current = parse_current(a.current)
    try:
        g3_b6.check_current(b6["gate_runs"], current)
    except g3_b6.B6Refused as e:
        raise Refused("current", detail=str(e)) from None
    if not all(Path(f).is_file() for f in current.values()):
        raise Refused("current", detail="a --current file is missing")
    run.phase = "reading"
    raw_root = Path(a.raw_root) if a.raw_root is not None else ls.RAW_ROOT
    ev = _stage("scm-evaluation", pf.load_evaluation, Path(a.scm_eval_out), Path(a.scm_replicates),
                copies=results_copies(b6["copies"]))
    try:
        res = g3_b6.check(b6, runlist["replacements"], export_input_runs=ev.rp.index.get("input_runs"),
                          raw_root=raw_root, current=current,
                          copies_root=REPLICATES_ROOT / b6["scm_evaluation_run_id"] / "inputs")
    except (g3_b6.B6Refused, pf.Refused, ValueError, KeyError, OSError) as e:
        raise StopAndAsk("b6-error", detail=f"{type(e).__name__}: {e}") from e
    for line in g3_b6.lines(res):
        run.say(line)
    if not res.ok:
        raise StopAndAsk("b6-stop-conditions", detail="; ".join(res.detail))
    run.say("done")
    return 0


def register_lines(root: Path = REPO) -> list[str]:
    """``register`` (interface 5.1): each G3 code file's sha256 from its bytes (never imported), in
    ``REGISTER_FILES``' order; whether the four frozen files match PREREG.md:1155; post_freeze.py's sha256. A missing
    file is refused."""
    root = Path(root)
    missing = [p for p in (*REGISTER_FILES, *FROZEN_FILES_SHA256, POST_FREEZE) if not (root / p).is_file()]
    if missing:
        raise Refused("missing-file", detail=f"{missing}")
    out = [f"{p} sha256: {_sha_file(root / p)}" for p in REGISTER_FILES]
    out.append(f"four frozen files match PREREG.md:1155: {_tf(frozen_files(root) == FROZEN_FILES_SHA256)}")
    out.append(f"post_freeze.py sha256: {_sha_file(root / POST_FREEZE)}")
    return out


def cmd_register(a, run: "_Run") -> int:
    err = Path(a.err)
    if err.exists():
        raise Refused("arguments", detail="--err exists already")
    run.err_path = err
    for line in register_lines(REGISTER_ROOT):
        run.say(line)
    run.say("done")
    return 0


# the command line ----------------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    """argparse without its own printing: an error, or anything that would exit, is a refusal (fixed lines only; no
    ``--help``: the module docstring is the usage)."""

    def error(self, message):
        raise Refused("arguments", detail=message)

    def exit(self, status=0, message=None):
        raise Refused("arguments", detail=f"argparse exit {status}: {message}")


def _parser() -> _Parser:
    ap = _Parser(prog="analysis.g3_runner", allow_abbrev=False, add_help=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    r = sub.add_parser("run", allow_abbrev=False, add_help=False)
    r.add_argument("--run-id", required=True)
    r.add_argument("--prereg-version", default=None)
    r.add_argument("--commit", default=None)
    for f in ("runlist", "real-eval", "top2", "h1h2"):
        r.add_argument(f"--{f}", type=Path, default=None)
        r.add_argument(f"--{f}-sha256", default=None)
    r.add_argument("--h1h2-commit", default=None)
    for f in ("scm-eval-out", "scm-replicates", "real-eval-out", "real-replicates", "raw-root", "committed-root",
              "copies-root", "synthetic-root"):
        r.add_argument(f"--{f}", type=Path, default=None)
    r.add_argument("--current", action="append", default=[])
    r.add_argument("--bootstrap", type=int, default=None)
    b = sub.add_parser("b6-check", allow_abbrev=False, add_help=False)
    b.add_argument("--runlist", type=Path, required=True)
    b.add_argument("--runlist-sha256", required=True)
    b.add_argument("--scm-eval-out", type=Path, required=True)
    b.add_argument("--scm-replicates", type=Path, required=True)
    b.add_argument("--current", action="append", default=[])
    b.add_argument("--raw-root", type=Path, default=None)
    b.add_argument("--err", type=Path, required=True)
    g = sub.add_parser("register", allow_abbrev=False, add_help=False)
    g.add_argument("--err", type=Path, required=True)
    return ap


@dataclasses.dataclass
class _Run:
    """One invocation's state: where its errors go, what phase it is in, and what meta.json records."""
    say: Callable
    out_dir: Path | None = None
    err_path: Path | None = None
    refused_id: str | None = None  # a valid run id before its folder exists: a refusal's errors.txt goes beside it
    refused_dir: Path | None = None
    phase: str = "arguments"  # "arguments", "checks" (exit 2 on an error), "reading" (exit 3 on an error)
    errors: list = dataclasses.field(default_factory=list)
    ctx: Ctx | None = None
    command: str = ""
    started: str | None = None
    cpu0: float = 0.0
    wall0: float = 0.0
    shas: dict = dataclasses.field(default_factory=dict)  # the outputs written so far (meta.json's outputs_sha256)
    meta_written: bool = False


def dispatch(argv: Sequence[str], run: _Run) -> int:
    a = _parser().parse_args(list(argv))
    if a.cmd == "run":
        return cmd_run(a, argv, run)
    if a.cmd == "b6-check":
        return cmd_b6_check(a, run)
    return cmd_register(a, run)


def _format(e: BaseException) -> str:
    return "".join(traceback.format_exception(e))


def _refused_folder(run: _Run) -> Path | None:
    """Review point 3: before the output folder exists, a refusal's errors.txt goes to a new
    ``<run_id>.refused-<UTC stamp>/`` beside it (``-2``, ``-3``, … on a clash), never to ``<run_id>/``."""
    if run.refused_dir is None and run.refused_id is not None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        base = Path(OUT_ROOT) / f"{run.refused_id}{REFUSED_INFIX}{stamp}"
        p, i = base, 1
        while True:
            try:
                p.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                i += 1
                p = base.with_name(f"{base.name}-{i}")
        run.refused_dir = p
    return run.refused_dir


def _flush_errors(run: _Run) -> bool:
    """Append the collected errors and warnings to errors.txt (the output folder's, ``--err``, or before the output
    folder exists the refusal's folder), scrubbed by ``harness.runner.scrub`` (the home path and key values: review
    point 2), forgetting them once written; False if that failed or there is nowhere to write while something is
    collected."""
    if not run.errors:
        return True
    try:
        from harness.runner import scrub

        text = scrub((LF + "-" * 80 + LF).join(run.errors) + LF)
        if run.err_path is not None:
            target = run.err_path
        elif run.out_dir is not None:
            target = Path(run.out_dir) / ERRORS_FILE
        else:
            folder = _refused_folder(run)
            if folder is None:
                return False
            target = folder / ERRORS_FILE
        with open(target, "a", encoding="utf-8", newline=LF) as f:
            f.write(text)
        run.errors.clear()
        return True
    except BaseException:  # noqa: BLE001 - a failed write prints a fixed line only
        return False


def _collect_text(run: _Run, buffers) -> None:
    for what, buf in buffers:
        text = buf.getvalue() if buf is not None else ""
        if text:
            run.errors.append(f"text written to {what}:{LF}{text}")
            buf.seek(0)
            buf.truncate()


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring). Prints fixed lines only; exit 0 done, 2 refused, 3 stop and ask."""
    from threadpoolctl import threadpool_limits

    argv = list(sys.argv[1:] if argv is None else argv)
    console = globals().get("_EARLY_CONSOLE") or sys.stdout
    prev = (sys.stdout, sys.stderr)
    cap_out, cap_err = io.StringIO(), io.StringIO()
    buffers = (("stdout during the run", cap_out), ("stderr during the run", cap_err),
               ("stdout before main", globals().get("_EARLY_STDOUT")),
               ("stderr before main", globals().get("_EARLY_STDERR")))

    def say(line: str) -> None:
        console.write(line + LF)
        console.flush()

    run = _Run(say=say)
    code = 3
    try:
        try:
            sys.stdout, sys.stderr = cap_out, cap_err
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    with threadpool_limits(limits=1):
                        code = dispatch(argv, run)
                except Refused as e:
                    code = 2
                    run.errors.append(f"refused: {_format(e)}")
                    meta_on_exit(run, "refused: " + ", ".join(e.codes))
                    for c in e.codes:
                        say(f"refused: {c}")
                except StopAndAsk as e:
                    code = 3
                    run.errors.append(f"stop and ask: {_format(e)}")
                    meta_on_exit(run, "stop and ask: " + ", ".join(e.codes))
                    for c in e.codes:
                        say(f"stop and ask: {c}")
                except KeyboardInterrupt as e:
                    code = 3
                    run.errors.append(f"interrupted: {_format(e)}")
                    meta_on_exit(run, "stop and ask: interrupted")
                    say("stop and ask: interrupted")
                except BaseException as e:  # noqa: BLE001 - every exception goes to errors.txt
                    run.errors.append(f"error in phase {run.phase}: {_format(e)}")
                    if run.phase == "reading":
                        code = 3
                        meta_on_exit(run, "stop and ask: error")
                        say("stop and ask: error")
                    else:
                        code = 2
                        meta_on_exit(run, "refused: error")
                        say("refused: error")
                for w in caught:
                    run.errors.append(f"warning: {warnings.formatwarning(w.message, w.category, w.filename, w.lineno)}")
        finally:
            sys.stdout, sys.stderr = prev
        _collect_text(run, buffers)
        if not _flush_errors(run) and (run.out_dir is not None or run.err_path is not None
                                       or run.refused_id is not None):
            say(ERRORS_NOT_WRITTEN)
    except BaseException as e:  # noqa: BLE001 - the clean-up itself failed: a fixed line and code
        try:
            sys.stdout, sys.stderr = prev
            run.errors.append(f"error in main's clean-up: {_format(e)}")
            _flush_errors(run)
            code = 3 if run.phase == "reading" or isinstance(e, KeyboardInterrupt) else 2
            say("stop and ask: error" if code == 3 else "refused: error")
        except BaseException:  # noqa: BLE001
            pass
    return code


if __name__ == "__main__":
    raise SystemExit(main())
