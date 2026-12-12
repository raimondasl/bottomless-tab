"""H1 and H2 at G2: the interim runner (decisions 2026-11-01, section 11 item H; the approval page's section 13,
approved by the researcher on 2026-11-02, items A, C, D and 1-10; its section 15, approved on 2026-11-03, items 1-5
and 13; and its section 16, item 4, approved later that day)::

    uv run python -m analysis.h1h2 states --input-run m2-f1-grid --input-run m2-controls \\
        --prereg-version <the frozen PREREG's full sha256> --run-id <id, not starting "dry-"> \\
        --commit <40-hex commit> [--raw-root DIR]
    uv run python -m analysis.h1h2 interim --input-run m2-f1-grid --input-run m2-controls \\
        --prereg-version <the frozen PREREG's full sha256> --run-id <id, not starting "dry-"> \\
        --commit <40-hex commit> [--raw-root DIR] [--committed-root DIR]
    uv run python -m analysis.h1h2 interim --synthetic --run-id dry-<throwaway id> [--bootstrap B]
    uv run python -m analysis.h1h2_launch interim --commit <40-hex commit> --status-dir DIR
    uv run python -m analysis.h1h2_launch dry-run --commit <40-hex commit> --run-id dry-<id> --status-dir DIR

``states`` runs first, in the foreground; the real ``interim`` and the dry run are started detached through the
launcher, ``analysis/h1h2_launch.py`` (section 15 item 1), which builds their commands from constants (the real run's
id ``m2-h1h2-interim`` included).

**What it computes** (item A, item 1). H1's slope, and H2's two tests at n = 200, the optimism share and luna against
C3-TPE, each by both methods PREREG uses for a primary test: the frozen ``inference.h1_slope``, ``h2_share`` and
``tpe_contrast`` (the bootstrap, every call given B explicitly) and ``mixed_model.h1_mixed``, ``h2_share`` and
``tpe_contrast`` (the mixed model). For each it writes the estimate with its 95% and 90% intervals (the evidence's
summary without a claim), the frozen function's own counts and summary fields, and for a mixed fit its diagnostics, or
"mixed fit failed" with the reason (no refit). Never computed: p-values, pass flags and Holm levels
(``Evidence.summary`` is never given a claim, and ``decide``, ``holm_decide`` and ``bh_decide`` are never called).
Computed in memory, never written or printed: the TPE test's per-cell values (``pairs``) and every replicate or weight
array, which are kept only as sha256 values. Every output says "interim" and "decides no claim" (PREREG section 3.1).
Left out (item 6): secondary members 1, 3 and 4, E1 adjusted, the descriptive false-promotion rate and H1's K = 300
member. Coming with the frozen functions' own fields: H1's per-n means, H2's share itself, and luna's mean true gain at
n = 200, which is ``h2_share``'s ``mean_vgain_SU`` minus its ``mean_O_SU`` (the true gain is the validation gain minus
the optimism; the runner writes both fields and computes no difference).

**Which loops** (item 3). Luna: run ``m2-f1-grid``, namespace main, F1, D1, K = 100, proposer label ``luna-flex``
(kind llm) with each spec's requested model exactly ``gpt-6-luna``, at n = 200, 2,000 and 20,000: 360 loops. TPE:
run ``m2-controls``, namespace main, F1, D1, K = 100, proposer kind ``c3-tpe``, at n = 200: 120 loops. C2 at n = 200
(120 loops of ``m2-controls``) enters item D's check only. The designed sets are rebuilt from the committed run configs
(``CONFIGS``) with one predicate (``side_of``) that also selects the loops, and their sha256 are recorded.

**Before any loop record is read**, each a refusal (exit 2, "refused: <code>", nothing computed): the arguments
(the run id: the whole id matching ``RUN_ID_RE``, a trailing newline included; a dry run's starts with "dry-" and a real
run's does not, ``DRY_PREFIX``, so a dry run never takes item 7's real folder; exactly the two run ids, none twice; B =
20,000 unless ``--synthetic``; the full frozen PREREG sha256 and a 40-hex ``--commit``; under ``--synthetic``, no
input-run, record-folder, PREREG or commit argument given at all, an empty value included); the output folder new;
then, logged to ``errors.txt`` in it: the frozen PREREG (``gates.prereg.require_frozen_prereg`` on
``post_freeze.FROZEN_PREREG_SHA256``); the checkout at exactly ``--commit`` with no tracked edits and no untracked code
(``harness.gitstate``'s rule, the two configs as run inputs); the four frozen analysis files' sha256 equal to the
freeze record's and to the values PREREG.md states on its line 1155 (``PREREG_FROZEN_SHA256``, section 15 item 2:
PREREG.md is checked by its full sha256 just before, so they cannot change without that check refusing; either
mismatch is "refused: frozen-files"); the designed loop sets (360, 120 and 120); and no live ``run.lock`` holder in
either run. These checks, then item D below, are one code for ``interim`` and ``states`` (``before_records``,
``item_d``), so the two cannot drift.

**states** (section 15 item 1, step 1). Every check ``interim`` makes before a loop record is read, in the same order,
with the same refusal codes and exit codes (save that its output-folder check is on its own folder, not the run's:
Claude's reading, below), then item D's four lines exactly as ``interim`` prints them: on any false line "stop and ask:
loop-states" (exit 3); with all four true, the loop list's sha256 line as ``interim`` prints it, then "done" (exit 0).
Of the loop records it reads only what item D reads; it never calls ``load_run`` and computes nothing else. It writes
nothing but ``errors.txt``, in its own new folder ``results/raw/h1h2-states/<run_id>/``
(``STATES_ROOT``: its own root, so it can never take the run's folder), and no states.json, meta.json or results file;
its run id follows the real run's rule. Its command line is ``interim``'s real-run arguments without
``--committed-root``, ``--bootstrap`` and ``--synthetic``, each of which is "refused: arguments", as any other form
error is; ``--raw-root`` is taken as ``interim`` takes it (the pre-run entry passes none, so ``states`` and the run read
the same records). Its console discipline is ``interim``'s (item 7, below). The run repeats every one of these checks,
item D's included, and stops if any of them differs.

**Item D: the first step.** Four true-or-false lines, reading only each designed loop's spec.json, its loop.json
``done`` flag and, for the C3-TPE loops, the end-of-loop sandbox check's status and agree flag (the check's commit
point, ``sandbox_check.json``, read as ``loop_summary.sandbox_check`` reads it): all 360 luna loops done; all 120
C3-TPE loops at n = 200 done; all 120 C2 loops at n = 200 done; no sandbox check pending or disagreeing on the 120
C3-TPE loops. Any false: "stop and ask: loop-states" (exit 3), nothing computed. Only when all four are true, the
sha256 of the loop list (``loop_list_text``: loop id and done flag of the 600 loops, a fixed form) is printed.

**The chain** (item 2), in memory, writing nothing beside its outputs: ``loop_summary.load_run`` on each run (it parses
every started loop's records and each run's meta.json, partition.json, sessions.jsonl and ledger); the selected loops
kept (on spec fields, before ``loop_row``); each kept loop's line as loops.jsonl would hold it
(``loop_line(committed(loop_row(lg, run, {})))``); the rows of ``inference.reads`` at K = 100. Each of these stops and
asks (exit 3, item 3), with no estimate computed and nothing written but ``errors.txt``: a started loop not in its
run's config, a designed loop missing, a recorded PREREG version that is not the frozen one, an index-0 program that is
not the starter, a machine other than the 285H at 0.292, more than one returned luna model string, the two done flags
disagreeing (loop.json's and ``LoopLog.done``), a selected loop with no row, or an n = 200 cell without its partner.
Mixed headroom rules, science hashes, machines and factors are recorded (``loop_summary``'s flags, computed from the
selected loops' own specs only), never refused. Nothing is computed, counted or recorded from the loops not selected
(item 2): ``meta.json`` says only that they were loaded and parsed.

**Row order** (item 4): rows sorted by (namespace, instance, draw, n) before the frozen functions see them.

**Sensitivity** (item 5): the same six calls on ``reads(..., drop_truncated=True)``, with the truncation count per
cell (side and n). For K = 100 loops read at K = 100, "without truncated loops" and "without truncated reads" should be
one reading (a truncated loop stopped below k = K, so its read at K is above K_reached), but ``sensitivity.json`` says
so only when a check shows it (``truncated_loops_equal_truncated_reads``: the loops loop.json marks truncated are
exactly the loops whose read at K = 100 is truncated); otherwise it says the reading is without truncated reads only,
and the reading without truncated loops is not computed. With no truncated read it says the readings coincide. Loops
left out and the cells they leave unpaired are counted, not stopped on. The not-done reading cannot arise (item D
stops first).

**Outputs** (item 7), in ``results/raw/h1h2/<run_id>/`` (gitignored), never overwritten: ``h1h2.json`` (primary),
``sensitivity.json``, ``states.json`` (per loop; its sha256 is neither printed nor recorded) and ``meta.json``, as
``analysis/post_freeze.py`` writes JSON (``loop_summary.committed``, indent 1, sorted keys, LF); ``errors.txt`` holds
every exception and warning, unopened until the researcher decides. ``states`` writes only an ``errors.txt``, in
``results/raw/h1h2-states/<run_id>/``, held as the run's is: never opened, listed or hashed until the researcher decides
(its text can name the loops item D found false, with their states, or a tree's dirty and untracked paths; item 7 allows
that because it stays unopened). The launcher writes only its status folder (``analysis/h1h2_launch.py``: the child's
started, stdout.txt, stderr.txt and status.json, as #158's ``run_child`` writes them). **The console** carries fixed
lines only: item D's, the loop list's sha256 when allowed, each results file's sha256 (``h1h2.json``,
``sensitivity.json``; ``interim`` only), and "done", "refused: <code>" or "stop and ask: <code>". Exit 0, 2 or 3;
stderr stays empty (any text a library writes to stdout or stderr is captured into ``errors.txt``: run as ``python -m
analysis.h1h2``, both are redirected before the imports, so import-time output is captured too); no value, count, loop
id or exception text reaches the console, and a failed ``errors.txt`` write prints only a fixed line. One thread for
the numeric libraries (``threadpool_limits`` and, run as a script, the thread variables before numpy loads), recorded
in ``meta.json``.

**The dry run** (item 8): ``--synthetic`` generates its own loops (``synthetic_runs``, deterministic, shaped as the
harness writes them: section 15 item 4) into a new folder, ``results/raw/h1h2-synthetic/<run_id>/``, from the
committed configs' designs, reads only those (each loaded spec must carry ``SYNTHETIC_FINGERPRINT``), and writes its
outputs under its throwaway id, which starts with "dry-"; it refuses ``--input-run``, ``--raw-root``,
``--committed-root``, ``--prereg-version`` and ``--commit`` whenever one is given, an empty value included. Following
``gates/evaluate.py``'s ``--synthetic`` (no PREREG guard, the PREREG fields null), it checks neither the PREREG, the
commit, the tree nor the frozen files, and records the git state (the launcher checks the commit and the tree before it
starts a dry run, as it does before the real run). Its loops are the records ``analysis.h1h2_check`` reads, so the
check can be run on exactly those loops and that dry run's h1h2.json, and must print true.

**Limits** (section 15 item 13). ``harness.gitstate``'s clean-tree rule, which ``check_tree`` applies, counts as code
neither a ``.pyc`` file outside ``__pycache__`` nor a ``.pyw`` file that lies outside the code folders (at the root, or
as a root folder's ``__init__``) or that git ignores inside them. Either can stand in for a module of the same name: at
the root, which ``python -m`` searches first, or as a package folder's ``__init__``, which wins over the module file of
that name. A root package folder whose ``__init__`` git ignores (for example one that ``.git/info/exclude`` hides) is
unseen too. A hand-made ``__pycache__`` file that matches its source's date and size cannot be seen by any file-name
rule; only ``-X pycache_prefix`` would close that, and it is not proposed. The pre-run entry's read-only probe checks
for the first two before the H1/H2 run's first step.

Nor do that rule and that probe see a program file in the checkout's root folder (section 16 item 4). When ``cmd.exe``
or Python starts a program by name, Windows looks in the current folder before the system path, unless the environment
sets ``NoDefaultCurrentDirectoryInExePath``. The launcher starts from the root as
``cmd.exe /c "cd /d <checkout> && ... uv run ..."``, in a job that ``bottomless.detach`` starts through WMI, and the run
starts from there as its child. So a file there named ``uv.exe``, ``uv.bat`` or ``git.exe``, say, would run in place of
``uv`` or of ``git`` (the tree checks', among others), and a fake ``git`` could make a changed tree look clean. Such a
job takes its environment from Windows' stored settings, not from the launching shell, and neither the 285H nor the N100
stores the variable there, so the job searches the root even when that shell sets it. ``states``, run in the foreground
from the root, looks up ``git`` by name too, and searches the root only when its shell does not set the variable. The
same holds for ``bottomless.detach`` itself, run in the foreground from the root: it starts ``powershell`` (for
``start`` and ``alive()``, which ``stop`` and ``status`` also call) and ``taskkill`` (for ``stop``) by name. The pre-run
entry's second read-only line, right after the probe, checks the root for such a file before the H1/H2 run's first step;
a file placed after the check is not seen.

The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git ignores. Everything
else is trusted, not checked, for example: the venv (its ``Scripts`` folder, first on ``PATH`` under ``uv run``, and
its packages), uv's Python folder, every folder on ``PATH`` up to and including those that hold ``git``, ``uv``,
``docker`` and ``powershell``, and PowerShell's module folders. A program, script or module placed in any of them
can run in place of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package
there can change the code that runs (section 17 item 1).

**Claude's readings** (choices section 13 does not pin, for the pre-run entry), marked "Claude's reading" where the code
makes them below, and these about the run as a whole:

- the output folder is made right after the checks on the command line alone, so that a later refusal's detail can go
  to its ``errors.txt``; such a refused run leaves the folder holding only ``errors.txt``, and a rerun takes a new run
  id, on the researcher's word. The launcher (``analysis/h1h2_launch.py``) holds the real run's id, ``m2-h1h2-interim``,
  as a constant, so a rerun after a refusal needs a launcher change, a new commit and a new pre-run entry, under section
  13 item 8's rule for changes after the top 2; ``states`` and the launcher's checks make that unlikely. This module
  only keeps the real run's id apart from the dry run's: a dry run's id must start with "dry-" (``DRY_PREFIX``,
  compared exactly as written) and a real run's (and ``states``') must not, each refused as "refused: run-id";
- ``states``' output-folder check is on its own folder, ``results/raw/h1h2-states/<run_id>/``, not on the run's: with
  the run's folder ``results/raw/h1h2/<run_id>/`` already there, ``states`` still prints "done" (exit 0) while the
  run would refuse "output-exists". The launcher checks the run's folder before the child starts (its "the run's
  output folder exists already" refusal), so a mistaken launch still uses up no run id, but an all-true ``states``
  does not show that the run's id is unused;
- an exception before item D is "refused: error" (exit 2); from item D on it is "stop and ask: error" (exit 3), a
  frozen function refusing the primary reading's input "stop and ask: frozen-refused", an interruption "stop and ask:
  interrupted"; when one stage finds several failing checks, each prints its own code; ``meta.json`` is written only
  when the run is done;
- an exception or interruption in ``main``'s own clean-up (after the run's handlers: collecting warnings and captured
  text, writing ``errors.txt``, printing its last lines) still ends in a fixed line and code, with no traceback: it
  prints "stop and ask: interrupted" (exit 3) for an interruption, otherwise "stop and ask: error" (exit 3) from item D
  on and "refused: error" (exit 2) before it, after whatever the run had printed ("done" included), and its text goes
  to ``errors.txt`` with what was collected;
- item 3's recorded flags (``joint_hash_flags``, ``headroom_mix``, ``machine_mix``) are computed from the selected
  loops' own specs only: ``joint_hash_flags`` is given the selected loops without their runs' records, so the science
  hashes in meta.json's sessions, of every kind (the selected kinds' included), are not read, which is narrower than
  the frozen flag's "loops (or sessions)"; ``meta.json``'s ``not_selected`` is a fixed sentence, with no count;
- ``sensitivity.json``'s check that the two truncation readings coincide compares, side by side, the set of loops
  loop.json marks truncated with the set whose read at K = 100 is truncated (loop ids, not counts per cell);
- in the sensitivity reading a frozen function refusing its input (a ValueError, e.g. no shared cell left) gives
  ``{"computed": false, "refused": "ValueError"}`` there, its text in ``errors.txt``, and the run goes on (item 5:
  "not stopped on");
- no argparse text reaches the console, ``--help`` included (it is refused): the usage is this docstring;
- the dry run's loops are shaped as the harness writes them (section 15 item 4, ``dense_loop_factory``): one record
  per attempt (failures, rejections, acceptances and, under the predict headroom rule, blocked proposals), each
  record's counting index the one ``rules.counting_index`` gives, each loop stopping by ``rules.stop_reason`` at k = K
  (done) or at ``max_attempts`` below K (truncated, read by carry-forward; about 3% of the loops fail that often,
  ``SYNTHETIC_TRUNCATED``), and ``dT_full`` wherever ``harness/loop.py`` writes it (a prefix-scored proposal near δ or
  one the rule would accept, the label on the full set where ``rules.label_on_full_set`` says so); σ0 and T_0 are one
  value per (instance, draw) and V_0 one per (instance, draw, n); they are deterministic in ``SYNTHETIC_SEED`` and
  marked with ``SYNTHETIC_FINGERPRINT``; its default B is the real run's 20,000, and any B of at least 1 is accepted.

This module adds no statistics: every estimate, interval, row and read is a frozen function's.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")
# item 7, run as a script: one thread, set before numpy loads; and stdout and stderr redirected before the imports, so
# any import-time text is captured (main() writes it to errors.txt) and only main()'s fixed lines reach the console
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
import platform  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis import inference as inf  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import mixed_model as mm  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402
from controls import sandbox_check as scheck  # noqa: E402
from harness import config, records, rules  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SCRIPT = "analysis/h1h2.py"
EXPERIMENT = "h1h2"

# the loops (item 3; section 11 item 8's run-id list) ------------------------------------------------------------------
LUNA_RUN, CONTROLS_RUN = "m2-f1-grid", "m2-controls"
INPUT_RUNS = (LUNA_RUN, CONTROLS_RUN)
CONFIGS = {LUNA_RUN: REPO / "harness" / "configs" / "m2-f1-grid.json",
           CONTROLS_RUN: REPO / "harness" / "configs" / "m2-controls.json"}
SIDES = ("luna", "tpe", "c2")
COMPUTED = ("luna", "tpe")  # C2 enters item D's check only
SIDE_RUN = {"luna": LUNA_RUN, "tpe": CONTROLS_RUN, "c2": CONTROLS_RUN}
DESIGN_COUNTS = {"luna": 360, "tpe": 120, "c2": 120}
NAMESPACE, ARM, DISCLOSURE, LOOP_K = "main", "F1", "D1", 100
LUNA_LABEL, LUNA_KIND, LUNA_MODEL = "luna-flex", "llm", "gpt-6-luna"
TPE_KIND, C2_KIND = "c3-tpe", "c2"
NS = tuple(int(n) for n in inf.H1_NS)  # 200, 2,000, 20,000
N200 = int(inf.CONTRAST_N)
READ_K = int(inf.H1_K)  # every read at K = 100, carry-forward by the loops' own rule
MACHINE, FACTOR = "h285", 0.292  # the 285H at the grid's factor (item 3: a guard; PREREG takes the machine as recorded)
STARTER = "starter"

# the frozen pieces this run is checked against (item 8) ---------------------------------------------------------------
PRIMARY_B = int(inf.PRIMARY_BOOTSTRAP)  # 20,000, read when this module loads
FROZEN_PREREG = pf.FROZEN_PREREG_SHA256
PREREG_PATH = REPO / "PREREG.md"
PREREG_CHECK_GIT = True
FREEZE_RECORD_FILE = pf.FREEZE_RECORD / "record.json"
FROZEN_FILES = ("analysis/inference.py", "analysis/mixed_model.py", "analysis/loop_summary.py",
                "analysis/loop_replay.py")
# section 15 item 2: the four frozen files' sha256 as PREREG.md states them on its line 1155 (the values that bind;
# check_frozen_files compares each file with these and with the freeze record)
PREREG_FROZEN_SHA256 = {"analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
                        "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
                        "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
                        "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0"}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
VERSION_RE = re.compile(r"^[0-9a-f]{12,64}$")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE, matched whole
DRY_PREFIX = "dry-"  # a dry run's id starts with it, a real run's does not (items 7 and 8)

# outputs (item 7) -----------------------------------------------------------------------------------------------------
OUT_ROOT = REPO / "results" / "raw" / "h1h2"
SYNTHETIC_ROOT = REPO / "results" / "raw" / "h1h2-synthetic"
STATES_ROOT = REPO / "results" / "raw" / "h1h2-states"  # states' own root (section 15 item 1): never the run's folder
PRIMARY_FILE, SENSITIVITY_FILE, STATES_FILE, META_FILE = "h1h2.json", "sensitivity.json", "states.json", "meta.json"
RESULTS_FILES = (PRIMARY_FILE, SENSITIVITY_FILE)  # the files whose sha256 is printed
ERRORS_FILE = "errors.txt"
INTERIM = ("interim (PREREG section 3.1): H1 and H2 at G2 are estimates with their intervals, labelled interim, and "
           "decide no claim; no Holm run over fewer than 8 tests is reported, and no p-value, pass flag or Holm level "
           "is computed")
# meta.json's word on the loops not selected (item 2): a fixed sentence, no count
NOT_SELECTED = ("the loops not selected were loaded and parsed with the rest (loop_summary.load_run, item 2 step 1); "
                "nothing is computed, counted or recorded from them (C2's done flags at n = 200 are item D's)")
# sensitivity.json's reading, by item 5's check (``truncation_readings_coincide``)
SENS_READING = {True: ("without truncated reads (inference.reads(drop_truncated=True)); a check shows the loops "
                       "loop.json marks truncated are exactly the loops whose read at K = 100 is truncated, so this is "
                       "also the reading without truncated loops (PREREG section 9.4)"),
                False: ("without truncated reads (inference.reads(drop_truncated=True)) only: the check finds the "
                        "loops loop.json marks truncated are not exactly the loops whose read at K = 100 is truncated, "
                        "so this is not the reading without truncated loops, which is not computed here (PREREG "
                        "section 9.4)")}
ROW_ORDER = ("namespace", "instance_id", "draw", "n_val")
# the bootstrap's units and seed strings, as the frozen functions draw them (inference.weights: seed 20261016 and
# ("inference", *parts)); recorded in meta.json, never used to compute
BOOT = {"h1_slope": {"unit": "(instance, draw) cell", "seed_parts": ["inference", "h1-slope"]},
        "h2_share": {"unit": "loop", "seed_parts": ["inference", "h2-share"]},
        "tpe_contrast": {"unit": "(instance, draw) cell", "seed_parts": ["inference", "paired", "O_SU", 1.0, "h2-tpe"]}}
TESTS = ("h1_slope", "h2_share", "tpe_contrast")
# what each frozen function returns, as shown (item A): the evidence, the fields shown, and the fields withheld (the
# per-cell pairs and the weight array, item A); a key outside these refuses (``_check_keys``), so nothing is dropped or
# shown silently
BOOT_FIELDS = {"h1_slope": ("slope", ("role", "ns", "per_n", "n_loops", "instances", "cells", "claim",
                                      "undefined_share", "identity"), ()),
               "h2_share": ("contrast", ("role", "n_loops", "instances", "share", "claim", "ratio", "mean_O_SU",
                                         "mean_vgain_SU"), ()),
               "tpe_contrast": ("contrast", ("role", "value", "coef_b", "n_pairs", "instances", "only_a", "only_b",
                                             "claim"), ("pairs", "_W"))}
MIXED_FIELDS = {"h1_slope": ("evidence", ("role", "claim", "n_loops", "residual", "instances", "df")),
                "h2_share": ("contrast", ("role", "n_loops", "share", "claim", "instances", "df")),
                "tpe_contrast": ("contrast", ("role", "value", "coef_b", "n_pairs", "only_a", "only_b", "instances",
                                              "df", "claim"))}
MIXED_STATUS = ("fitted", "mixed fit failed")

# the dry run (item 8) -------------------------------------------------------------------------------------------------
SYNTHETIC_FINGERPRINT = "h1h2-synthetic"  # every generated spec's key_fingerprint; a real spec holds the key's
SYNTHETIC_SEED = 20261102
SYNTHETIC_ROWS, SYNTHETIC_PREFIX_ROWS = 4000, 1000  # T_rows of a generated full-set T and of a prefix-scored T
SYNTHETIC_TRUNCATED = 0.03  # the share of generated loops that fail so often they stop below k = K (truncated)
SYNTHETIC_OPTIONS: dict = {}  # dense_loop_factory's options in the dry run: none (the cross test sets its cases here)

# fixed console lines (item 7) -----------------------------------------------------------------------------------------
STATE_LINES = ("all {luna} luna grid loops done in m2-f1-grid",
               "all {tpe} C3-TPE loops at n = 200 done in m2-controls",
               "all {c2} C2 loops at n = 200 done in m2-controls",
               "no end-of-loop sandbox check pending or disagreeing on the {tpe} C3-TPE loops")
REFUSALS = {"arguments": "the command line does not parse",
            "run-id": "--run-id is not a run id (harness.runner.RUN_ID_RE), or a dry run's does not start with "
                      "\"dry-\", or a real run's does",
            "synthetic-arguments": "--synthetic takes no --input-run, --raw-root, --committed-root, --prereg-version "
                                   "or --commit, not even an empty one",
            "run-ids": "--input-run is not exactly m2-f1-grid and m2-controls, each once",
            "bootstrap": "B is not 20,000 (or, under --synthetic, below 1)",
            "prereg": "the frozen PREREG is not named by its full sha256, or PREREG.md is not that frozen file",
            "commit": "--commit is not a 40-hex commit, or the checkout is not at it",
            "output-exists": "the output folder (or the dry run's loop folder) exists already",
            "output-folder": "the output folder could not be made",
            "dirty-tree": "the checkout has tracked edits (harness.gitstate)",
            "untracked-code": "the checkout has untracked code (harness.gitstate)",
            "git": "git could not report the checkout's state",
            "frozen-files": "the four frozen analysis files are not the freeze record's, or not PREREG.md's line 1155",
            "design": "the committed configs do not give 360 luna, 120 C3-TPE and 120 C2 loops",
            "lock": "a run's run.lock has a live (or unreadable) holder",
            "error": "an error before any loop record was read (errors.txt)"}
STOPS = {"loop-states": "an item D line is false",
         "loop-not-in-config": "a started loop is not in its run's committed config",
         "designed-loop-missing": "a designed loop is not among the loaded, selected loops",
         "synthetic-guard": "the dry run loaded a loop it did not generate",
         "prereg-version": "a loop's recorded PREREG version is not the frozen one",
         "index0": "a loop's index-0 program is not the starter",
         "machine": "a loop's machine is not the 285H at 0.292",
         "models-returned": "the luna loops' returned model strings hold more than one value",
         "done-flags": "loop.json's done flag and LoopLog.done disagree",
         "no-row": "a selected loop gives no row",
         "unpaired-cell": "an n = 200 cell lacks its partner on either side",
         "frozen-refused": "a frozen function refused the primary reading's input",
         "interrupted": "the run was interrupted",
         "error": "an error after loop records were read (errors.txt)"}
ERRORS_NOT_WRITTEN = "errors.txt could not be written"


class Refused(Exception):
    """A check before any loop record is read failed: exit 2, nothing computed. ``codes``: ``REFUSALS`` keys."""

    def __init__(self, *codes: str, detail: str = ""):
        super().__init__(f"{', '.join(codes)}: {detail}")
        self.codes = codes


class StopAndAsk(Exception):
    """A check on the loop records failed: exit 3, nothing computed or written but errors.txt. ``codes``: ``STOPS``
    keys."""

    def __init__(self, *codes: str, detail: str = ""):
        super().__init__(f"{', '.join(codes)}: {detail}")
        self.codes = codes


# small helpers --------------------------------------------------------------------------------------------------------
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    return pf._sha_file(Path(p))


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return Path(p).as_posix()


def _json_text(obj) -> str:
    """JSON as the analysis precedents commit it (post_freeze.write_top2): JSON-safe and scrubbed
    (``loop_summary.committed``), indent 1, sorted keys, LF."""
    return json.dumps(ls.committed(obj), indent=1, sort_keys=True) + LF


def _write_json(path: Path, obj) -> str:
    text = _json_text(obj)
    Path(path).write_text(text, encoding="utf-8", newline=LF)
    return _sha_file(path)


def _read_json(path: Path) -> dict | None:
    """A JSON file, or None if it does not exist (a damaged file raises)."""
    try:
        return records.read_json(Path(path))
    except FileNotFoundError:
        return None


def _spec_loop_id(spec: Mapping) -> str:
    return config.LoopSpec.from_json(dict(spec)).loop_id


def _frozen_version(v) -> bool:
    """A loop's recorded PREREG version names the frozen PREREG: the sha256 or a prefix of at least 12 hex digits of
    it (Claude's reading: the rule ``gates.prereg`` and ``analysis/m2_progress.py`` apply; the runner records the full
    sha256, ``harness.runner.check_prereg``)."""
    return isinstance(v, str) and bool(VERSION_RE.match(v)) and FROZEN_PREREG.startswith(v)


# the loops (item 3) ---------------------------------------------------------------------------------------------------
def side_of(spec: Mapping) -> str | None:
    """Which side a loop's spec (spec.json, or a config spec's ``to_json``) is on: "luna" (namespace main, F1, D1,
    K = 100, proposer label luna-flex of kind llm with the requested model exactly "gpt-6-luna", n in 200, 2,000,
    20,000), "tpe" (main, F1, D1, K = 100, proposer kind c3-tpe, n = 200), "c2" (the same with kind c2: item D only),
    or None. One predicate for the design, item D and the selection (Claude's reading: the design is rebuilt with it
    from ``config.load_config`` rather than ``gates.common.design_grid``, which has no n filter)."""
    p = spec.get("proposer") or {}
    if (spec.get("namespace"), spec.get("arm"), spec.get("disclosure"), spec.get("K")) != \
            (NAMESPACE, ARM, DISCLOSURE, LOOP_K):
        return None
    n = spec.get("n_val")
    if p.get("kind") == LUNA_KIND and p.get("label") == LUNA_LABEL and p.get("model") == LUNA_MODEL and n in NS:
        return "luna"
    if p.get("kind") == TPE_KIND and n == N200:
        return "tpe"
    if p.get("kind") == C2_KIND and n == N200:
        return "c2"
    return None


@dataclasses.dataclass
class Design:
    """The designed loop sets from the committed configs: per side its loop ids in config order; per run every loop
    id of its config; per run its config's path and sha256."""
    loops: dict[str, list[str]]
    run_loops: dict[str, set[str]]
    configs: dict[str, dict]


def design() -> Design:
    """Item 8's design check: ``CONFIGS`` (the committed run configs) give exactly ``DESIGN_COUNTS`` loops per side,
    each side's loops in its own run's config. Refused otherwise."""
    loops: dict[str, list[str]] = {s: [] for s in SIDES}
    run_loops, configs = {}, {}
    for run in INPUT_RUNS:
        try:
            cfg = config.load_config(CONFIGS[run])
        except (OSError, config.ConfigError) as e:
            raise Refused("design", detail=f"{CONFIGS[run]}: {e}") from None
        configs[run] = {"path": _rel(CONFIGS[run]), "sha256": cfg.sha256}
        run_loops[run] = {s.loop_id for s in cfg.loops}
        for s in cfg.loops:
            side = side_of(s.to_json())
            if side is not None and SIDE_RUN[side] == run:
                loops[side].append(s.loop_id)
    got = {s: len(set(v)) for s, v in loops.items()}
    if got != DESIGN_COUNTS or any(len(v) != len(set(v)) for v in loops.values()):
        raise Refused("design", detail=f"designed loops {got}, not {DESIGN_COUNTS}")
    return Design(loops, run_loops, configs)


def loop_list_text(states: Sequence[Mapping]) -> str:
    """The loop list whose sha256 is printed (item 7; section 11 item 6's form): one line per designed loop,
    "<run_id>\\t<loop_id>\\t<true|false>\\n" (the loop.json done flag item D reads), sorted by (run id, loop id), UTF-8
    (Claude's reading of "a fixed form")."""
    rows = sorted((str(s["run_id"]), str(s["loop_id"]), bool(s["done"])) for s in states)
    return "".join(f"{r}\t{lid}\t{'true' if d else 'false'}{LF}" for r, lid, d in rows)


def loop_list_sha256(states: Sequence[Mapping]) -> str:
    return _sha_bytes(loop_list_text(states).encode("utf-8"))


def check_state(loop_dir: Path) -> dict:
    """A done control loop's end-of-loop sandbox check as item D reads it: its status at the commit point
    (``sandbox_check.json``; "pending" whenever ``controls.sandbox_check.pending`` says the runner would run it again,
    as ``loop_summary.sandbox_check`` reads it) and its agree flag; no other field is used."""
    pending = scheck.pending(loop_dir)
    try:
        f = records.read_json(Path(loop_dir) / scheck.CHECK)
    except (OSError, ValueError):
        f = {}
    f = f if isinstance(f, dict) else {}
    return {"status": "pending" if pending else f.get("status"), "agree": f.get("agree")}


def loop_states(raw_root: Path, dz: Design) -> tuple[list[bool], list[dict]]:
    """Item D: the four lines, from each designed loop's spec.json, loop.json ``done`` flag and, for the C3-TPE loops,
    its sandbox check's status and agree flag. A designed loop is done when its folder (the config's loop id) holds a
    spec.json of that loop id that the side's predicate takes and its loop.json says done (Claude's reading). The
    sandbox line is true when every C3-TPE loop's check has status "complete" and agree true; pending, skipped, a
    missing check or an agree flag that is not true make it false (Claude's reading of "pending or disagreeing")."""
    states = []
    for side in SIDES:
        run = SIDE_RUN[side]
        for lid in dz.loops[side]:
            d = Path(raw_root) / run / "loops" / lid
            spec = _read_json(d / "spec.json")
            ok = spec is not None and _spec_loop_id(spec) == lid and side_of(spec) == side
            info = _read_json(d / "loop.json") if ok else None
            st = {"run_id": run, "loop_id": lid, "side": side, "started": spec is not None, "spec_matches": ok,
                  "done": bool(ok and isinstance(info, dict) and info.get("done"))}
            if side == "tpe":
                st["sandbox_check"] = check_state(d) if st["done"] else {"status": "loop not done", "agree": None}
            states.append(st)
    lines = [all(s["done"] for s in states if s["side"] == side) for side in SIDES]
    lines.append(all(s["sandbox_check"]["status"] == "complete" and s["sandbox_check"]["agree"] is True
                     for s in states if s["side"] == "tpe"))
    return lines, states


def state_lines(flags: Sequence[bool]) -> list[str]:
    return [f"{t.format(**DESIGN_COUNTS)}: {'true' if f else 'false'}" for t, f in zip(STATE_LINES, flags)]


def check_structure(raw_root: Path, dz: Design) -> None:
    """Item 3: every started loop (a folder of ``<raw>/<run>/loops`` holding a spec.json) is a loop of its run's
    committed config, with the spec's loop id its folder's (Claude's reading: listed from the folders, since
    ``load_run`` reads only partition.json's loops when the run has one). The other controls in m2-controls are
    expected, and simply not selected."""
    out = []
    for run in INPUT_RUNS:
        base = Path(raw_root) / run / "loops"
        for d in (sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []):
            spec = _read_json(d / "spec.json")
            if spec is None:
                continue
            if d.name not in dz.run_loops[run] or _spec_loop_id(spec) != d.name:
                out.append(f"{run}/{d.name}")
    if out:
        raise StopAndAsk("loop-not-in-config", detail=f"{len(out)} started loop(s) not in their run's config: {out}")


def select(runs: Sequence[ls.RunLog], dz: Design) -> tuple[dict, list[ls.RunLog]]:
    """Item 2 step 2: the selected loops of each side, on spec fields, before any value is computed; and, for
    ``loop_summary``'s flags, each run holding only its selected loops and none of its run-level records (no meta.json,
    partition, sessions or ledger), so that the flags read the selected loops' own specs only. Nothing is computed or
    counted from the loops not selected (item 2). Stops if a designed loop is not among the selected ones."""
    kept: dict[str, list[tuple[ls.LoopLog, ls.RunLog]]] = {s: [] for s in COMPUTED}
    out_runs = []
    for run in runs:
        keep = []
        for lg in run.loops:
            side = side_of(lg.spec)
            if side in COMPUTED and SIDE_RUN[side] == run.run_id:
                kept[side].append((lg, run))
                keep.append(lg)
        out_runs.append(dataclasses.replace(run, loops=keep, meta=None, partition=None, sessions=[], ledger=[],
                                            not_started=[]))
    missing = {s: sorted(set(dz.loops[s]) - {lg.loop_id for lg, _ in kept[s]}) for s in COMPUTED}
    extra = {s: sorted({lg.loop_id for lg, _ in kept[s]} - set(dz.loops[s])) for s in COMPUTED}
    dup = {s: [k for k, c in Counter(lg.loop_id for lg, _ in kept[s]).items() if c > 1] for s in COMPUTED}
    if any(missing.values()) or any(extra.values()) or any(dup.values()):
        raise StopAndAsk("designed-loop-missing", detail=f"missing {missing}; outside the design {extra}; twice {dup}")
    return kept, out_runs


def lines_of(kept: Mapping[str, Sequence[tuple]]) -> dict[str, list[dict]]:
    """Item 2 step 3: each kept loop's line exactly as loops.jsonl would hold it (``loop_summary.write``: ``committed``,
    then ``loop_line``; no reference pairs, as ``loop_replay`` calls ``loop_row``)."""
    return {side: [ls.loop_line(ls.committed(ls.loop_row(lg, run, {}))) for lg, run in kept[side]]
            for side in COMPUTED}


def check_lines(lines: Mapping[str, Sequence[dict]], states: Sequence[Mapping]) -> dict:
    """Item 3's stops on the selected loops' lines (Claude's reading: luna and C3-TPE; C2 enters item D only): the
    recorded PREREG version (``_frozen_version``), the index-0 program (the starter), the machine and factor (the
    285H at 0.292), the luna loops' returned model strings (at most one distinct value; their set is recorded) and
    the two done flags. Returns the models returned per side."""
    done_json = {(s["run_id"], s["loop_id"]): s["done"] for s in states}
    bad: dict[str, list[str]] = defaultdict(list)
    for side in COMPUTED:
        for ln in lines[side]:
            key = f"{ln.get('run_id')}/{ln.get('loop_id')}"
            if not _frozen_version(ln.get("prereg_version")):
                bad["prereg-version"].append(key)
            if ln.get("index0_kind") != STARTER:
                bad["index0"].append(key)
            if (ln.get("machine"), ln.get("machine_time_factor")) != (MACHINE, FACTOR):
                bad["machine"].append(key)
            if ln.get("done") is not True or done_json.get((ln.get("run_id"), ln.get("loop_id"))) is not True:
                bad["done-flags"].append(key)
    models = {side: sorted({str(m) for ln in lines[side] for m in ln.get("models_returned") or []})
              for side in COMPUTED}
    if len(models["luna"]) > 1:
        bad["models-returned"] = models["luna"]
    codes = [c for c in ("prereg-version", "index0", "machine", "models-returned", "done-flags") if bad.get(c)]
    if codes:
        raise StopAndAsk(*codes, detail="; ".join(f"{c}: {bad[c]}" for c in codes))
    return models


# rows and the six calls (items 2, 4, A) -------------------------------------------------------------------------------
def order(rows: Sequence[dict]) -> list[dict]:
    """Item 4: rows sorted by (namespace, instance, draw, n) before the frozen functions see them."""
    return sorted(rows, key=lambda r: (str(r["namespace"]), str(r["instance_id"]), int(r["draw"]), int(r["n_val"])))


def rows_of(lines: Sequence[dict], *, drop_truncated: bool = False) -> tuple[list[dict], list[tuple]]:
    """``inference.reads`` at K = 100 (``drop_truncated``: item 5's reading), in item 4's order, with what it
    skipped."""
    skipped: list[tuple] = []
    rs = inf.reads(lines, K=READ_K, drop_truncated=drop_truncated, skipped=skipped)
    return order(rs), skipped


def primary_rows(lines: Mapping[str, Sequence[dict]]) -> dict[str, list[dict]]:
    """The primary reading's rows; item 3 stops if a selected loop gives no row (``reads`` skipped it, or raised on a
    missing value) or an n = 200 cell lacks its partner on either side."""
    rows, skipped = {}, {}
    for side in COMPUTED:
        try:
            rows[side], skipped[side] = rows_of(lines[side])
        except (TypeError, ValueError, KeyError) as e:
            raise StopAndAsk("no-row", detail=f"{side}: inference.reads raised {type(e).__name__}: {e}") from e
    if any(skipped.values()):
        raise StopAndAsk("no-row", detail=f"skipped {skipped}")
    luna200 = [r for r in rows["luna"] if r["n_val"] == N200]
    try:
        _, _, only_a, only_b = inf.shared_cells(luna200, rows["tpe"])
    except ValueError as e:
        raise StopAndAsk("unpaired-cell", detail=f"shared_cells refused: {e}") from e
    if only_a or only_b:
        raise StopAndAsk("unpaired-cell", detail=f"{only_a} luna-only and {only_b} TPE-only cells at n = {N200}")
    return rows


def six_calls(luna: Sequence[dict], tpe: Sequence[dict], B: int, *, guard: bool = False,
              errors: list | None = None) -> dict:
    """Item A: the six frozen calls, B passed explicitly to each bootstrap. ``guard`` (item 5's reading): a frozen
    function that refuses its input (ValueError) gives {"refused": its type} there, its text into ``errors``,
    instead of raising."""
    luna200 = [r for r in luna if r["n_val"] == N200]
    calls = {"h1_slope": (lambda: inf.h1_slope(luna, B=B), lambda: mm.h1_mixed(luna)),
             "h2_share": (lambda: inf.h2_share(luna200, B=B), lambda: mm.h2_share(luna200)),
             "tpe_contrast": (lambda: inf.tpe_contrast(luna200, tpe, B=B), lambda: mm.tpe_contrast(luna200, tpe))}
    out = {}
    for test, (boot, mixed) in calls.items():
        out[test] = {}
        for method, fn in (("bootstrap", boot), ("mixed", mixed)):
            if not guard:
                out[test][method] = fn()
                continue
            try:
                out[test][method] = fn()
            except ValueError as e:
                out[test][method] = {"refused": type(e).__name__}
                if errors is not None:
                    errors.append(f"sensitivity reading, {test} ({method}): the frozen function refused its input:"
                                  f"{LF}{''.join(traceback.format_exception(e))}")
    return out


def _check_keys(res: Mapping, allowed: Sequence[str], what: str) -> None:
    extra = sorted(set(res) - set(allowed))
    if extra:
        raise ValueError(f"{what} returned keys this runner does not show or withhold: {extra}")


def _field(v):
    if isinstance(v, inf.Claim):
        return dict(v.__dict__)
    if isinstance(v, inf.Evidence):  # h2_share's ratio, descriptive: its summary without a claim
        return v.summary()
    if isinstance(v, np.ndarray):
        raise ValueError("an array is never shown")
    return v


def boot_block(test: str, res: Mapping) -> dict:
    """A bootstrap result as item A shows it: the evidence's summary without a claim (point, 95% and 90% intervals,
    B, undefined replicates and their rule) and the function's own fields (``BOOT_FIELDS``)."""
    if "refused" in res:
        return {"function": f"analysis.inference.{test}", "computed": False, "refused": res["refused"]}
    ev_key, fields, withheld = BOOT_FIELDS[test]
    _check_keys(res, (ev_key, *fields, *withheld), f"inference.{test}")
    return {"function": f"analysis.inference.{test}", "computed": True, "evidence": ev_key,
            **res[ev_key].summary(), "fields": {k: _field(res[k]) for k in fields if k in res}}


def mixed_block(test: str, res: Mapping) -> dict:
    """A mixed-model result as item A shows it: fitted, the Wald evidence's summary without a claim (point, 95% and
    90% intervals, se, df), the function's own fields and the fit's diagnostics (its ``summary``); or "mixed fit
    failed" with the reason and the function's own fields (no refit; Claude's reading: no diagnostics then)."""
    fn = "h1_mixed" if test == "h1_slope" else test
    if "refused" in res:
        return {"function": f"analysis.mixed_model.{fn}", "computed": False, "refused": res["refused"]}
    ev_key, fields = MIXED_FIELDS[test]
    _check_keys(res, (ev_key, *fields, "fit", "failed", "why"), f"mixed_model.{fn}")
    out = {"function": f"analysis.mixed_model.{fn}", "computed": True, "failed": bool(res["failed"]),
           "fields": {k: _field(res[k]) for k in fields if k in res}}
    if res["failed"]:
        return {**out, "status": MIXED_STATUS[1], "why": res["why"]}
    return {**out, "status": MIXED_STATUS[0], **res[ev_key].summary(), "diagnostics": res["fit"].summary()}


def tests_block(results: Mapping) -> dict:
    return {t: {"bootstrap": boot_block(t, results[t]["bootstrap"]), "mixed": mixed_block(t, results[t]["mixed"])}
            for t in TESTS}


def _array_sha(a) -> dict:
    x = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
    return {"sha256": _sha_bytes(x.tobytes()), "shape": list(x.shape), "dtype": "<f8"}


def replicate_hashes(results: Mapping) -> dict:
    """Item 7: each replicate or weight array's sha256 (float64 little-endian, C order), never the array."""
    out = {}
    for test, (ev_key, _, withheld) in BOOT_FIELDS.items():
        res = results[test]["bootstrap"]
        if "refused" in res:
            continue
        out[f"{test}.{ev_key}"] = _array_sha(res[ev_key].reps)
        if test == "h2_share":
            out[f"{test}.ratio"] = _array_sha(res["ratio"].reps)
        if "_W" in withheld:
            out[f"{test}._W"] = _array_sha(res["_W"])
    return out


# the sensitivity reading (item 5) -------------------------------------------------------------------------------------
def _read_at(line: Mapping) -> dict:
    return next((e for e in line.get("reads") or [] if e.get("K") == READ_K), {})


def truncation(lines: Mapping[str, Sequence[dict]], skipped: Mapping[str, Sequence[tuple]]) -> dict:
    """The truncation count per cell (Claude's reading: per estimand cell, side and n, as ``loop_summary``'s estimand
    groups count them): loops, truncated loops (loop.json), truncated reads at K = 100, and reads the sensitivity
    reading leaves out."""
    out: dict = {}
    n_of = {}
    for side in COMPUTED:
        for ln in lines[side]:
            n = int(ln["n_val"])
            n_of[(side, ln.get("loop_id"))] = n
            c = out.setdefault(side, {}).setdefault(str(n), {"loops": 0, "truncated_loops": 0, "truncated_reads": 0,
                                                             "left_out": 0})
            c["loops"] += 1
            c["truncated_loops"] += bool(ln.get("truncated"))
            c["truncated_reads"] += bool(_read_at(ln).get("truncated"))
    for side in COMPUTED:
        for _, lid, _why in skipped[side]:
            out[side][str(n_of[(side, lid)])]["left_out"] += 1
    return out


def truncation_readings_coincide(lines: Mapping[str, Sequence[dict]]) -> bool:
    """Item 5's check: whether "without truncated reads" is also "without truncated loops", that is whether the loops
    loop.json marks truncated (the line's ``truncated``) are exactly the loops whose read at K = 100 is truncated, side
    by side (Claude's reading: compared as sets of loop ids, not as counts per cell). True with no truncated loop or
    read."""
    loops = {(side, ln.get("loop_id")) for side in COMPUTED for ln in lines[side] if ln.get("truncated")}
    reads = {(side, ln.get("loop_id")) for side in COMPUTED for ln in lines[side] if _read_at(ln).get("truncated")}
    return loops == reads


def sensitivity(lines: Mapping[str, Sequence[dict]], B: int, errors: list) -> tuple[dict, dict, dict, dict]:
    """Item 5: the same six calls without truncated reads; (its tests, the truncation counts, what it left out, and
    the n = 200 cells it leaves unpaired, by ``inference.shared_cells``)."""
    rows, skipped = {}, {}
    for side in COMPUTED:
        rows[side], skipped[side] = rows_of(lines[side], drop_truncated=True)
    results = six_calls(rows["luna"], rows["tpe"], B, guard=True, errors=errors)
    counts = truncation(lines, skipped)
    left = {s: [{"run_id": r, "loop_id": lid, "why": why} for r, lid, why in skipped[s]] for s in COMPUTED}
    _, _, only_luna, only_tpe = inf.shared_cells([r for r in rows["luna"] if r["n_val"] == N200], rows["tpe"])
    return results, counts, left, {"luna_only": only_luna, "tpe_only": only_tpe}


# the dry run's generated loops (item 8; section 15 item 4) ------------------------------------------------------------
def _pin(spec: config.LoopSpec) -> config.LoopSpec:
    rule = spec.accept_predict_headroom is not None
    return config.pin(spec, card_hash=_sha_bytes(f"synthetic/{spec.instance_id}".encode()), delta_headroom=0.002,
                      key_fingerprint=SYNTHETIC_FINGERPRINT, limits={"train_seconds": 87.6},
                      template_version="synthetic-headroom" if rule else "synthetic",
                      base_template_version="synthetic" if rule else None,
                      science_hash=f"synthetic-{spec.proposer.kind}", host_packages={"python": "synthetic"},
                      prereg_version=FROZEN_PREREG)


def dense_loop_factory(*, truncated_cell: tuple | None = None, no_accept: tuple | None = None,
                       h1_negative: bool = False, per_loop: bool = False):
    """The dry run's per-loop generator (section 15 item 4: the cross test's, moved here), ``make(spec, seed) ->
    (records, loop.json, sandbox check)``, which writes each loop in the shape ``harness/loop.py`` gives it: one record
    per attempt, each record's counting index ``rules.counting_index``'s (t, or a when failures count toward K), the
    loop stopping by ``rules.stop_reason`` at k = K (done) or at ``max_attempts`` below K (truncated, read by
    carry-forward), and, in a prefix-scored loop, ``dT_full`` on every proposal near δ or that the rule would accept
    (the near-δ rescore or the completion before acceptance), its label on the full set where
    ``rules.label_on_full_set`` says so; a fully scored loop has no ``dT_full``. σ0 and T_0 are one value per
    (instance, draw), as one starter cache per draw gives them, and V_0 one per (instance, draw, n), so luna and C3-TPE
    share it at n = 200. Attempts are failures, rejections (some near δ), acceptances (V falling, the full-set T moving
    by part of V's fall plus noise) and, for loops with the predict headroom rule, a few blocked ones; a share
    ``SYNTHETIC_TRUNCATED`` of the loops fails so often that it reaches ``max_attempts`` below K. Deterministic in the
    seed. The options are the cross test's cases (the dry run takes none, ``SYNTHETIC_OPTIONS``): ``truncated_cell``
    (instance, draw): every loop of that cell fails that often too; ``no_accept`` (instance, draw, n, proposer kind):
    that loop accepts nothing, so its incumbent at K is index 0; ``h1_negative``: the luna loops at n = 20,000 gain more
    on T than on V, so their mean optimism is below zero and H1's slope is undefined; ``per_loop``: σ0 and T_0 each
    loop's own."""

    def make(spec: config.LoopSpec, seed: int) -> tuple[list[dict], dict, dict | None]:
        j = spec.to_json()
        n, K, kind, fs = int(spec.n_val), int(spec.K), spec.proposer.kind, spec.full_scoring
        prefix = fs != "all"
        cell = random.Random(f"{seed}/cell/{spec.instance_id}/{spec.draw}")
        s0, T0 = cell.uniform(0.2, 0.8), cell.uniform(0.35, 0.65)
        V0 = T0 + random.Random(f"{seed}/V0/{spec.instance_id}/{spec.draw}/{n}").uniform(-0.05, 0.05)
        rng = random.Random(f"{seed}/loop/{spec.loop_id}")
        if per_loop:
            s0, T0 = rng.uniform(0.2, 0.8), rng.uniform(0.35, 0.65)
        truncating = rng.random() < SYNTHETIC_TRUNCATED or (spec.instance_id, spec.draw) == truncated_cell
        p_fail, p_accept = (0.6, 0.05) if truncating else (0.08, 0.06)
        if (spec.instance_id, spec.draw, n, kind) == no_accept:
            p_accept = 0.0
        scale = {200: 1.0, 2000: 0.5, 20000: 0.25}.get(n, 0.5)
        sink = h1_negative and kind == LUNA_KIND and n == 20000
        headroom = spec.accept_predict_headroom is not None
        ident = dict(run_id="synthetic", loop_id=spec.loop_id, namespace=spec.namespace, instance_id=spec.instance_id,
                     card_hash=j["card_hash"], draw=spec.draw, n_val=n, arm=spec.arm, disclosure=spec.disclosure, K=K,
                     proposer_label=spec.proposer.label, eval_mode=spec.proposer.eval_mode)
        model = LUNA_MODEL if kind == LUNA_KIND else None

        def rec(a, k, t, **f):
            return records.check_record(records.new_record(
                **ident, a=a, k=k, t=t, proposal_sha256=f"synthetic-{a}", cpu_seconds=1.0, llm_cost_usd=0.0,
                created_utc="2026-11-02T00:00:00+00:00", committed_utc="2026-11-02T00:00:01+00:00",
                model_returned=model if a else None, **f))

        def rows(full: bool) -> int:
            return SYNTHETIC_ROWS if full or not prefix else SYNTHETIC_PREFIX_ROWS

        recs = [rec(0, 0, 0, proposer_kind="c2-base" if kind == C2_KIND else STARTER, parent_attempt=None,
                    incumbent_after=0, status="valid", accepted=True, V_ll=V0, V_err=V0 / 2, T_ll=T0, T_err=T0 / 2,
                    T_rows=SYNTHETIC_ROWS)]
        inc, incV, incT, a, t, k, n_acc, n_fail = 0, V0, T0, 0, 0, 0, 0, 0
        while (reason := rules.stop_reason(k, a, K, spec.max_attempts)) is None:
            a += 1
            u = rng.random()
            common = dict(proposer_kind=kind, parent_attempt=inc)
            if u < p_fail:
                n_fail += 1
                k = rules.counting_index(a, t, spec.failures_count_toward_K)
                recs.append(rec(a, k, None, **common, incumbent_after=inc, status="failed", failure_stage="reply",
                                failure_kind="no_code", accepted=False))
                continue
            t += 1
            k = rules.counting_index(a, t, spec.failures_count_toward_K)
            if u < p_fail + p_accept:  # an accepted proposal: the new incumbent
                dv = rng.uniform(0.001, 0.02) * scale
                V = incV - dv
                T = incT - (1.5 * dv + 0.003 if sink else rng.uniform(0.0, 0.8) * dv) \
                    + rng.uniform(-0.002, 0.002) * scale
                near = rng.random() < 0.3
                full = rules.label_on_full_set(near, True, fs)
                T_logged = T if full or not prefix else T + rng.uniform(-0.03, 0.03)  # a prefix T: prefix rows only
                recs.append(rec(a, k, t, **common, incumbent_after=a, status="valid", would_accept=True,
                                accepted=True, V_ll=V, V_err=V / 2, T_ll=T_logged, T_err=T_logged / 2,
                                T_rows=rows(full), dT_ll=incT - T_logged, dT_full=(incT - T) if prefix else None,
                                near_delta=near, label_status="resolved"))
                inc, incV, incT, n_acc = a, V, T, n_acc + 1
                continue
            blocked = headroom and rng.random() < 0.05  # the rule would accept it; the headroom rule does not
            near = rng.random() < 0.15
            full = rules.label_on_full_set(near, blocked, fs)
            V = incV - rng.uniform(0.0, 0.01) if blocked else incV + rng.uniform(0.0, 0.02) * scale
            T = incT + rng.uniform(-0.02, 0.02)
            recs.append(rec(a, k, t, **common, incumbent_after=inc, status="valid", would_accept=blocked,
                            accepted=False, accept_blocked="predict_headroom" if blocked else None, V_ll=V,
                            V_err=V / 2, T_ll=T, T_err=T / 2, T_rows=rows(full), dT_ll=incT - T,
                            dT_full=(incT - T) if prefix and (near or blocked) else None, near_delta=near,
                            label_status="resolved"))
        info = {"loop_id": spec.loop_id, "exit_reason": reason, "done": True, "truncated": reason == "truncated",
                "K_reached": k, "attempts": a, "valid": t, "accepted": n_acc, "failures": n_fail,
                "final_incumbent": inc, "sigma0_ll": s0, "sigma0_err": s0 / 2, "T_0": T0, "tier_mismatches": 0}
        check = None
        if kind in config.CONTROL_KINDS:
            check = {"loop_id": spec.loop_id, "status": "complete", "agree": True, "n_checked": 2,
                     "evaluator": "synthetic"}
            info["sandbox_check"] = {"status": "complete", "agree": True, "n_checked": 2, "evaluator": "synthetic"}
        return recs, info, check

    return make


def synthetic_runs(base: Path, *, seed: int = SYNTHETIC_SEED, options: Mapping | None = None) -> tuple[Path, Path]:
    """Item 8: the dry run's own loops, generated into ``base`` (a new folder): for each input run, from its committed
    config (``CONFIGS``), every loop the sides need (luna, C3-TPE and C2 at n = 200) and one loop of each other
    (proposer, n) of the config, which is started, done and not selected, each by ``dense_loop_factory`` under
    ``options`` (default ``SYNTHETIC_OPTIONS``); partition.json listing the config's loops, meta.json and
    sessions.jsonl as the runner leaves them. Deterministic in ``seed``. Returns (raw root, committed root)."""
    base = Path(base)
    base.mkdir(parents=True, exist_ok=False)
    raw, com = base / "raw", base / "committed"
    make = dense_loop_factory(**dict(SYNTHETIC_OPTIONS if options is None else options))
    for run in INPUT_RUNS:
        cfg = config.load_config(CONFIGS[run])
        other: set = set()
        kinds = set()
        for spec in cfg.loops:
            side = side_of(spec.to_json())
            if side is None or SIDE_RUN[side] != run:
                key = (spec.proposer.label, int(spec.n_val))
                if key in other:
                    continue
                other.add(key)
            spec = _pin(spec)
            kinds.add(spec.proposer.kind)
            recs, info, check = make(spec, seed)
            d = raw / run / "loops" / spec.loop_id
            d.mkdir(parents=True)
            (d / "spec.json").write_text(json.dumps(spec.to_json(), indent=1), encoding="utf-8")
            (d / "proposals.jsonl").write_text("".join(records.dumps(x, separators=(",", ":")) + LF for x in recs),
                                               encoding="utf-8")
            (d / "loop.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            if check is not None:
                (d / scheck.CHECK).write_text(json.dumps(check, indent=1), encoding="utf-8")
        c = com / run
        c.mkdir(parents=True)
        (c / "partition.json").write_text(json.dumps({"loops": [s.loop_id for s in cfg.loops],
                                                      "config_sha256": cfg.sha256}), encoding="utf-8")
        sessions = [{"science_hash": {k: f"synthetic-{k}" for k in sorted(kinds)}, "infra_hash": "synthetic"}]
        (c / "meta.json").write_text(json.dumps({"start": {"run_id": run, "evaluator": "synthetic"},
                                                 "final": {"sessions": sessions}}), encoding="utf-8")
        (c / "sessions.jsonl").write_text(json.dumps({"type": "start"}) + LF, encoding="utf-8")
    return raw, com


# checks before any loop record is read (item 8) -----------------------------------------------------------------------
def _git_state() -> dict:
    """``harness.gitstate.git_state`` of this checkout, the two configs as run inputs (so a change to either is a
    tracked edit even if git's status missed it)."""
    from harness.gitstate import git_state

    return git_state(REPO, run_inputs=[CONFIGS[r] for r in INPUT_RUNS])


def check_prereg(version: str) -> dict:
    """The frozen PREREG by its full sha256 (section 11 item 7's rule for the evaluator, by analogy): ``version`` is
    exactly ``FROZEN_PREREG`` and ``gates.prereg.require_frozen_prereg`` accepts it (a committed, unchanged, not draft
    PREREG.md of that sha256)."""
    from gates.prereg import PreregRefused, require_frozen_prereg

    if version != FROZEN_PREREG:
        raise Refused("prereg", detail="--prereg-version is not the frozen PREREG's full sha256")
    try:
        got = require_frozen_prereg(version, PREREG_PATH, check_git=PREREG_CHECK_GIT)
    except PreregRefused as e:
        raise Refused("prereg", detail=str(e)) from None
    if got["prereg_sha256"] != FROZEN_PREREG:
        raise Refused("prereg", detail="PREREG.md's sha256 is not the frozen one")
    return got


def check_tree(commit: str) -> dict:
    """A clean checkout at exactly ``commit`` (section 12 item 3's pattern for the evaluator, applied by analogy):
    HEAD is ``commit``, no tracked edits and no untracked code by ``harness.gitstate``'s rule (Claude's reading of "no
    tracked edits": that rule's, under which changes under results/, such as the held run records and appended cost
    rows, do not count). Refused otherwise; every failing check is named."""
    from harness.gitstate import GitStateError

    try:
        g = _git_state()
    except GitStateError as e:
        raise Refused("git", detail=str(e)) from None
    codes = [c for c, bad in (("commit", g.get("git_commit") != commit), ("dirty-tree", g.get("git_dirty_tracked")),
                              ("untracked-code", g.get("git_untracked_code"))) if bad]
    if codes:
        raise Refused(*codes, detail=f"HEAD {g.get('git_commit')}, --commit {commit}; tracked edits "
                                     f"{g.get('dirty_reasons')}; untracked code {g.get('untracked_code')}")
    return g


def frozen_files() -> dict[str, str]:
    """The four frozen analysis files' sha256 now."""
    return {p: _sha_file(REPO / p) for p in FROZEN_FILES}


def check_frozen_files() -> dict:
    """Item 8: the four frozen analysis files' sha256 equal to the freeze record's (``FREEZE_RECORD_FILE``, its
    ``analysis.sha256``), exactly these four; and (section 15 item 2) equal to the values PREREG.md states on its line
    1155 (``PREREG_FROZEN_SHA256``), since the record sits under results/, which the clean-tree check ignores, and is
    not checked by its own sha256. Either mismatch refuses with the code frozen-files."""
    try:
        rec = json.loads(Path(FREEZE_RECORD_FILE).read_text(encoding="utf-8"))
        want = dict(rec["analysis"]["sha256"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused("frozen-files", detail=f"the freeze record could not be read: {type(e).__name__}: {e}") from None
    have, stated = frozen_files(), dict(PREREG_FROZEN_SHA256)
    if want != have or have != stated:
        raise Refused("frozen-files", detail=f"freeze record {want}, PREREG.md line 1155 {stated}, files {have}")
    return {"files": have, "freeze_record": {"path": _rel(FREEZE_RECORD_FILE),
                                             "sha256": _sha_file(FREEZE_RECORD_FILE)}}


def check_locks(raw_root: Path) -> dict:
    """No live holder of either run's ``run.lock`` (``harness.records.lock_holder``; the runner holds it while a
    session is live). An unreadable lock file counts as held (fail closed, as ``harness.diag`` reads it); a dead
    holder's lock is recorded "stale", not refused (Claude's reading)."""
    out, held = {}, []
    for run in INPUT_RUNS:
        path = Path(raw_root) / run / "run.lock"
        rec = records.lock_holder(path)
        if rec is None:
            out[run] = "held (unreadable)" if path.exists() else "free"
        else:
            out[run] = "held" if records.holder_alive(rec) else "stale (dead holder)"
        if out[run].startswith("held"):
            held.append(run)
    if held:
        raise Refused("lock", detail=f"run.lock held: {[(r, out[r]) for r in held]}")
    return out


# the command line -----------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    """argparse without its own printing: an error, or anything that would exit, is a refusal (item 7: fixed lines
    only; Claude's reading: no ``--help`` either, the module docstring is the usage)."""

    def error(self, message):
        raise Refused("arguments", detail=message)

    def exit(self, status=0, message=None):
        raise Refused("arguments", detail=f"argparse exit {status}: {message}")


def _parser() -> _Parser:
    ap = _Parser(prog="analysis.h1h2", allow_abbrev=False, add_help=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    i = sub.add_parser("interim", allow_abbrev=False, add_help=False)
    i.add_argument("--input-run", action="append", default=[])  # m2-f1-grid and m2-controls, each once
    i.add_argument("--prereg-version", default=None)  # the frozen PREREG's full sha256
    i.add_argument("--run-id", required=True)  # the output folder's name under results/raw/h1h2/
    i.add_argument("--commit", default=None)  # the 40-hex commit the checkout must be at
    i.add_argument("--raw-root", type=Path, default=None)  # default loop_summary.RAW_ROOT
    i.add_argument("--committed-root", type=Path, default=None)  # default loop_summary.COMMITTED_ROOT
    i.add_argument("--bootstrap", type=int, default=None)  # B: 20,000 (another B only with --synthetic)
    i.add_argument("--synthetic", action="store_true")  # the dry run: generated loops only (item 8)
    # section 15 item 1: interim's real-run arguments without --committed-root, --bootstrap and --synthetic, so that
    # any of those three is "refused: arguments", as any other form error is
    s = sub.add_parser("states", allow_abbrev=False, add_help=False)
    s.add_argument("--input-run", action="append", default=[])
    s.add_argument("--prereg-version", default=None)
    s.add_argument("--run-id", required=True)  # the folder's name under results/raw/h1h2-states/
    s.add_argument("--commit", default=None)
    s.add_argument("--raw-root", type=Path, default=None)  # taken as interim takes it: default loop_summary.RAW_ROOT
    return ap


@dataclasses.dataclass
class _Run:
    """One invocation's state: where its errors go, what it printed and what it found."""
    say: callable
    out_dir: Path | None = None
    phase: str = "arguments"  # "arguments", "checks" (exit 2 on an error), "reading" (exit 3 on an error)
    errors: list = dataclasses.field(default_factory=list)


def _synthetic(a) -> bool:
    return bool(getattr(a, "synthetic", False))  # states has no --synthetic: it is a real-run command


def _check_arguments(a) -> tuple[int | None, Path]:
    """The checks on the command line alone, before any folder is made or anything is read (exit 2), for ``interim``
    and ``states`` alike (``states`` by the real run's rules, with no B); returns (B, the output folder): under
    ``OUT_ROOT`` for ``interim``, under ``STATES_ROOT`` for ``states``."""
    synthetic = _synthetic(a)
    if not RUN_ID_RE.fullmatch(a.run_id or ""):  # fullmatch: with match, ``$`` lets a trailing newline through
        raise Refused("run-id", detail=f"{a.run_id!r}")
    if a.run_id.startswith(DRY_PREFIX) != synthetic:  # items 7 and 8: dry and real ids kept apart
        raise Refused("run-id", detail=f"{'a dry' if synthetic else 'a real'} run's id {a.run_id!r}: a dry run's "
                                       f"starts with {DRY_PREFIX!r}, a real run's does not")
    B = None
    if synthetic:  # presence, not truthiness: an empty value is given too
        given = [n for n, present in (("--input-run", len(a.input_run) > 0), ("--raw-root", a.raw_root is not None),
                                      ("--committed-root", a.committed_root is not None),
                                      ("--prereg-version", a.prereg_version is not None),
                                      ("--commit", a.commit is not None)) if present]
        if given:
            raise Refused("synthetic-arguments", detail=f"{given}")
        B = PRIMARY_B if a.bootstrap is None else a.bootstrap
        if B < 1:
            raise Refused("bootstrap", detail=f"B = {B}")
    else:
        if len(a.input_run) != len(INPUT_RUNS) or set(a.input_run) != set(INPUT_RUNS):
            raise Refused("run-ids", detail=f"{a.input_run}")
        if a.cmd == "interim":
            B = PRIMARY_B if a.bootstrap is None else a.bootstrap
            if B != PRIMARY_B:
                raise Refused("bootstrap", detail=f"B = {B}")
        if not (isinstance(a.prereg_version, str) and SHA_RE.match(a.prereg_version)
                and a.prereg_version == FROZEN_PREREG):
            raise Refused("prereg", detail="--prereg-version is not the frozen PREREG's full sha256")
        if not (isinstance(a.commit, str) and COMMIT_RE.match(a.commit)):
            raise Refused("commit", detail="--commit is not a 40-hex commit")
    out = Path(STATES_ROOT if a.cmd == "states" else OUT_ROOT) / a.run_id
    if out.exists() or (synthetic and (Path(SYNTHETIC_ROOT) / a.run_id).exists()):
        raise Refused("output-exists", detail=str(out))
    return B, out


@dataclasses.dataclass
class Checked:
    """What the checks before any loop record is read give (``before_records``)."""
    B: int | None
    out: Path
    prereg: dict | None
    tree: dict | None
    frozen: dict
    dz: Design
    raw_root: Path
    committed_root: Path | None
    locks: dict


def before_records(a, run: _Run) -> Checked:
    """Every check made before a loop record is read, in order, one code for ``interim`` and ``states`` (section 15
    item 1, so that the two cannot drift; each a refusal, exit 2): the command line (``_check_arguments``); the new
    output folder, made right after it so that a later refusal's detail goes to its ``errors.txt``; then the frozen
    PREREG, the commit and a clean tree, and the frozen files (none of these three for the dry run); the designed loop
    sets; the dry run's generated loops; and no live run.lock holder."""
    B, out = _check_arguments(a)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=False)
    except OSError as e:
        raise Refused("output-folder", detail=f"{type(e).__name__}") from None
    run.out_dir, run.phase = out, "checks"
    synthetic = _synthetic(a)
    if synthetic:
        prereg, frozen, tree = None, {"files": frozen_files(), "freeze_record": None}, None
    else:
        prereg = check_prereg(a.prereg_version)
        tree = check_tree(a.commit)
        frozen = check_frozen_files()
    dz = design()
    if synthetic:
        raw_root, committed_root = synthetic_runs(Path(SYNTHETIC_ROOT) / a.run_id)
    else:
        raw_root = Path(a.raw_root) if a.raw_root is not None else ls.RAW_ROOT
        committed_root = None
        if a.cmd == "interim":
            committed_root = Path(a.committed_root) if a.committed_root is not None else ls.COMMITTED_ROOT
    locks = check_locks(raw_root)
    return Checked(B, out, prereg, tree, frozen, dz, raw_root, committed_root, locks)


def item_d(raw_root: Path, dz: Design, run: _Run) -> tuple[list[dict], str]:
    """Item D, the first step, one code for ``interim`` and ``states``: the four lines printed; on any false line
    "stop and ask: loop-states" (exit 3); with all four true, the loop list's sha256 line. Returns (the states, the
    loop list's sha256). From here on an error is a stop and ask."""
    run.phase = "reading"
    flags, states = loop_states(raw_root, dz)
    for line in state_lines(flags):
        run.say(line)
    if not all(flags):
        bad = [s for s in states if not s["done"] or (s["side"] == "tpe" and not (
            s["sandbox_check"]["status"] == "complete" and s["sandbox_check"]["agree"] is True))]
        raise StopAndAsk("loop-states", detail=f"loops not done or with their check pending or disagreeing: {bad}")
    list_sha = loop_list_sha256(states)
    run.say(f"loop list sha256: {list_sha}")
    return states, list_sha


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


def states(a, run: _Run) -> int:
    """``states`` (section 15 item 1, step 1; module docstring): ``interim``'s checks before any loop record is read
    and item D, through the same code, then "done"; it reads nothing more, computes nothing more, and writes nothing
    but its folder's ``errors.txt`` (main's)."""
    c = before_records(a, run)
    item_d(c.raw_root, c.dz, run)
    run.say("done")
    return 0


def dispatch(argv: Sequence[str], run: _Run) -> int:
    """The command line parsed (a refusal on any form error), then ``states`` or ``interim``."""
    a = _parser().parse_args(list(argv))
    return states(a, run) if a.cmd == "states" else interim(a, argv, run)


def interim(a, argv: Sequence[str], run: _Run) -> int:
    """The run (module docstring), printing through ``run.say``; returns the exit code or raises Refused or
    StopAndAsk."""
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    command = "uv run python -m analysis.h1h2 " + " ".join(argv)

    # checks before any loop record is read (item 8), then item D: the first step (one code with states)
    c = before_records(a, run)
    B, out, prereg, tree, frozen, dz = c.B, c.out, c.prereg, c.tree, c.frozen, c.dz
    raw_root, committed_root, locks = c.raw_root, c.committed_root, c.locks
    states, list_sha = item_d(raw_root, dz, run)

    # item 3's structure, item 2's chain
    check_structure(raw_root, dz)
    runs = [ls.load_run(r, raw_root, committed_root) for r in INPUT_RUNS]
    if a.synthetic:
        alien = [f"{lg.run_id}/{lg.loop_id}" for r in runs for lg in r.loops
                 if lg.spec.get("key_fingerprint") != SYNTHETIC_FINGERPRINT]
        if alien:
            raise StopAndAsk("synthetic-guard", detail=f"{alien}")
    kept, sel_runs = select(runs, dz)
    ls.check_pooling(sel_runs, exploratory=False)
    lines = lines_of(kept)
    models = check_lines(lines, states)
    rows = primary_rows(lines)

    # the six calls (item A), then item 5's reading
    try:
        results = six_calls(rows["luna"], rows["tpe"], B)
    except ValueError as e:
        raise StopAndAsk("frozen-refused", detail=f"{type(e).__name__}") from e
    sens_results, counts, left, unpaired = sensitivity(lines, B, run.errors)
    coincide = not any(left[s] for s in COMPUTED)

    # outputs (item 7)
    head = {"experiment": EXPERIMENT, "interim": True, "decides": "no claim", "note": INTERIM,
            "synthetic": bool(a.synthetic), "prereg_version": None if a.synthetic else FROZEN_PREREG,
            "input_runs": list(INPUT_RUNS), "read_K": READ_K}
    primary = {**head, "reading": "primary: done loops, truncated loops included, each read at K = 100 with its "
                                  "carry-forward rule (PREREG sections 9.4, 9.5)", "tests": tests_block(results)}
    same = truncation_readings_coincide(lines)
    sens = {**head, "reading": SENS_READING[same], "truncated_loops_equal_truncated_reads": same,
            "coincides_with_primary": coincide,
            "truncation_per_cell": counts,
            "unpaired_cells_n200": unpaired,
            "not_done_reading": "not computed: every loop is done (item D); a not-done reading would need new code "
                                "(item 5)",
            "tests": tests_block(sens_results)}
    used = {s: {r["loop_id"] for r in rows[s]} for s in COMPUTED}
    sens_out = {(s, x["loop_id"]) for s in COMPUTED for x in left[s]}
    line_of = {(s, ln["loop_id"]): ln for s in COMPUTED for ln in lines[s]}
    state_rows = []
    for st in states:
        row = dict(st)
        ln = line_of.get((st["side"], st["loop_id"]))
        if ln is not None:
            row.update(n_val=ln.get("n_val"), instance_id=ln.get("instance_id"), draw=ln.get("draw"),
                       done_records=ln.get("done"), truncated=bool(ln.get("truncated")),
                       read_truncated=bool(_read_at(ln).get("truncated")), in_primary=st["loop_id"] in used[st["side"]],
                       in_sensitivity=(st["loop_id"] in used[st["side"]]
                                       and (st["side"], st["loop_id"]) not in sens_out))
        state_rows.append(row)
    state_rows.sort(key=lambda r: (r["run_id"], r["loop_id"]))
    shas = {PRIMARY_FILE: _write_json(out / PRIMARY_FILE, primary),
            SENSITIVITY_FILE: _write_json(out / SENSITIVITY_FILE, sens)}
    _write_json(out / STATES_FILE, {"experiment": EXPERIMENT, "synthetic": bool(a.synthetic),
                                    "note": "per-loop states; this file's sha256 is neither printed nor recorded "
                                            "(item 7)", "loops": state_rows})
    sel_lgs = [lg for r in sel_runs for lg in r.loops]
    specs = [lg.spec for lg in sel_lgs]
    try:
        git = tree if tree is not None else _git_state()
    except Exception as e:  # the dry run only records the state
        git = {"error": f"{type(e).__name__}"}
    meta = {"experiment": EXPERIMENT, "run_id": out.name, "script": SCRIPT, "command": command,
            "script_sha256": _sha_file(REPO / SCRIPT), "synthetic": bool(a.synthetic), "interim": True,
            "decides": "no claim",
            "prereg_version": None if a.synthetic else FROZEN_PREREG,
            "prereg_sha256": None if prereg is None else prereg["prereg_sha256"],
            "commit": a.commit, "git_commit": git.get("git_commit"), "git_dirty": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "git_checked": not a.synthetic,
            "frozen_files_sha256": frozen["files"], "freeze_record": frozen["freeze_record"],
            "configs": dz.configs, "input_runs": list(INPUT_RUNS), "raw_root": _rel(raw_root),
            "committed_root": None if committed_root is None else _rel(committed_root),
            "raw_logs": [_rel(Path(raw_root) / r) for r in INPUT_RUNS],
            "locks": locks, "loop_list_sha256": list_sha,
            "states_file": f"{STATES_FILE} (its sha256 is recorded nowhere, item 7)",
            "design": {s: len(dz.loops[s]) for s in SIDES},
            "sides": {s: {"run_id": SIDE_RUN[s], "designed": len(dz.loops[s]), "used_primary": len(used[s]),
                          "used_sensitivity": len(used[s]) - len(left[s]), "loops_used": sorted(used[s]),
                          "left_out": {"primary": [], "sensitivity": left[s]}} for s in COMPUTED},
            "c2": {"run_id": CONTROLS_RUN, "designed": len(dz.loops["c2"]),
                   "done": sum(st["done"] for st in states if st["side"] == "c2"),
                   "use": "item D's done flags only; no value computed"},
            "not_selected": NOT_SELECTED,
            "instances": {i: sorted({str(sp.get("card_hash")) for sp in specs if sp.get("instance_id") == i})
                          for i in sorted({sp.get("instance_id") for sp in specs})},
            "n_val": sorted({int(sp["n_val"]) for sp in specs}), "draws": sorted({int(sp["draw"]) for sp in specs}),
            "arms": {s: sorted({inf.arm_of(r) for r in rows[s]}) for s in COMPUTED},
            "models_requested": {s: sorted({(lg.spec.get("proposer") or {}).get("model") for lg, _ in kept[s]},
                                           key=str) for s in COMPUTED},
            "models_returned": models,
            "reasoning_effort": {s: sorted({(lg.spec.get("proposer") or {}).get("reasoning_effort")
                                            for lg, _ in kept[s]}, key=str) for s in COMPUTED},
            "image_ids": sorted({str(sp.get("image_id")) for sp in specs}),
            "K": sorted({int(sp["K"]) for sp in specs}), "read_K": READ_K,
            "truncated_K_rule": sorted({str(sp.get("truncated_K_rule")) for sp in specs}),
            "history_window": sorted({json.dumps(sp.get("history_window"), sort_keys=True) for sp in specs}),
            "accept_precision": sorted({str(sp.get("accept_precision")) for sp in specs}),
            "flags": {"science_hashes": ls.joint_hash_flags(sel_runs), "headroom_mix": ls.headroom_mix(sel_lgs),
                      "machine_mix": ls.machine_mix(sel_lgs)},  # the selected loops' own specs only (select)
            "bootstrap": {"B": B, "seed": inf.SEED, "scheme": "two-stage cluster: instances, then units within each "
                                                              "drawn instance (loop_summary.cluster_indices)",
                          "tests": BOOT, "row_order": f"rows sorted by {ROW_ORDER} before the frozen functions see "
                                                      "them (item 4)",
                          "replicates_sha256": {"primary": replicate_hashes(results),
                                                "sensitivity": replicate_hashes(sens_results)}},
            "mixed": "mixed_model.h1_mixed (log-link, residual in SU), h2_share and tpe_contrast (linear, intercept "
                     "only), each under the failure rule with a t reference on instances - 1 df, no refit",
            "threads": _threads(), "packages": _packages(),
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "cpu_seconds": time.process_time() - cpu0, "tokens": 0, "cost_usd": 0.0, "paid_calls": 0,
            "containers": 0, "outputs_sha256": shas}
    _write_json(out / META_FILE, meta)
    for name in RESULTS_FILES:
        run.say(f"{name} sha256: {shas[name]}")
    run.say("done")
    return 0


def _format(e: BaseException) -> str:
    return "".join(traceback.format_exception(e))


def _flush_errors(run: _Run) -> bool:
    """Append the collected errors and warnings to errors.txt in the output folder, and forget them once written (so a
    second flush appends only what came after); False if that failed (or there is no folder to write to while
    something is collected)."""
    if not run.errors:
        return True
    if run.out_dir is None:
        return False
    try:
        with open(Path(run.out_dir) / ERRORS_FILE, "a", encoding="utf-8", newline=LF) as f:
            f.write((LF + "-" * 80 + LF).join(run.errors) + LF)
        run.errors.clear()
        return True
    except BaseException:  # noqa: BLE001 - a failed write prints a fixed line only (item 7)
        return False


def _collect_text(run: _Run, buffers: Sequence[tuple[str, io.StringIO | None]]) -> None:
    """Move the text captured from stdout and stderr (during the run, and on the ``-m`` route before ``main``) into
    the errors, emptying each buffer so nothing is collected twice."""
    for what, buf in buffers:
        text = buf.getvalue() if buf is not None else ""
        if text:
            run.errors.append(f"text written to {what}:{LF}{text}")
            buf.seek(0)
            buf.truncate()


def _cleanup_failed(run: _Run, e: BaseException, say, buffers, prev: tuple) -> int:
    """An exception or interruption in ``main``'s own clean-up (module docstring, Claude's readings): the console
    restored, the text to errors.txt with whatever was collected, one fixed line and its exit code, no traceback. A
    second failure in here prints nothing more and keeps the code."""
    interrupted = isinstance(e, KeyboardInterrupt)
    code = 3 if interrupted or run.phase == "reading" else 2
    try:
        sys.stdout, sys.stderr = prev
        run.errors.append(f"{'interrupted' if interrupted else 'error'} in main's clean-up: {_format(e)}")
        _collect_text(run, buffers)
        written = _flush_errors(run)
        say("stop and ask: interrupted" if interrupted else "stop and ask: error" if code == 3 else "refused: error")
        if not written and run.out_dir is not None:
            say(ERRORS_NOT_WRITTEN)
    except BaseException:  # noqa: BLE001 - nothing more reaches the console (item 7)
        pass
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring). Prints fixed lines only; exit 0 done, 2 refused, 3 stop and ask."""
    from threadpoolctl import threadpool_limits

    argv = list(sys.argv[1:] if argv is None else argv)
    console = globals().get("_EARLY_CONSOLE") or sys.stdout  # run as a script, sys.stdout is already redirected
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
    try:  # main's own clean-up below is inside this too (_cleanup_failed)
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
                    for c in e.codes:
                        say(f"refused: {c}")
                except StopAndAsk as e:
                    code = 3
                    run.errors.append(f"stop and ask: {_format(e)}")
                    for c in e.codes:
                        say(f"stop and ask: {c}")
                except KeyboardInterrupt as e:
                    code = 3
                    run.errors.append(f"interrupted: {_format(e)}")
                    say("stop and ask: interrupted")
                except BaseException as e:  # noqa: BLE001 - every exception goes to errors.txt (item 7)
                    run.errors.append(f"error in phase {run.phase}: {_format(e)}")
                    if run.phase == "reading":
                        code = 3
                        say("stop and ask: error")
                    else:
                        code = 2
                        say("refused: error")
                for w in caught:
                    run.errors.append(
                        f"warning: {warnings.formatwarning(w.message, w.category, w.filename, w.lineno)}")
        finally:
            sys.stdout, sys.stderr = prev
        _collect_text(run, buffers)
        if not _flush_errors(run) and run.out_dir is not None:
            say(ERRORS_NOT_WRITTEN)
    except BaseException as e:  # noqa: BLE001 - main's own clean-up failed: a fixed line and code (item 7)
        code = _cleanup_failed(run, e, say, buffers, prev)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
