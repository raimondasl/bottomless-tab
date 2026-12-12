r"""The B6 checks before and after the confirmatory SCM evaluation, as one small committed script whose every command
prints only pass or fail, true or false, or a sha256 the decisions entry carries (the researcher's answer 3 of
2026-11-01 on #67, and section 11's items 1, 3, 4, 6, 7 and 9 of 2026-11-02; the N100 session's review of #158 at
2026-11-01 23:17 UTC: its points 1-4 on this script and 1-3 on the entry text; its review of 2026-11-02 05:50 UTC:
points 1-4 on this script; the researcher's answer to section 12's item 3 of 2026-11-02; and section 14's items 3-6
(approved 2026-11-02 15:46 UTC)).

    uv run python analysis/b1_check.py b1 --result FILE [--result FILE ...] --err FILE --raw-root DIR
        [--input-run m2-f1-grid ...] [--design-config harness/configs/m2-f1-grid.json ...]
    uv run python analysis/b1_check.py step1 --run DIR --gate NAME [--run DIR --gate NAME ...] --err FILE
    uv run python analysis/b1_check.py loop-states --out FILE --err FILE --raw-root DIR
    uv run python analysis/b1_check.py pre-eval --sums FILE [--sums FILE ...] --err FILE --b1-err FILE
    uv run python analysis/b1_check.py post-eval --commit HEX --err FILE [--eval-out DIR] [--replicates-dir DIR]
    uv run python analysis/b1_check.py evaluate (--confirmatory --commit HEX | --dry-run --run-id ID) --status-dir DIR

Every command is run from this checkout's root folder, ``REPO``.

**Exit codes.** 0 on pass or true, 1 on fail or false, 2 when refused. A refusal comes before any record is read and,
with three exceptions, before anything is computed: ``loop-states`` refuses an all-done list that cannot be rebuilt, or
is not 360 loops, after making its two files and rebuilding the list from the committed config alone (a rebuild's
exception text then stays in its ``--err``); ``evaluate --confirmatory`` refuses when its checks of HEAD, the git state
and the code (git, the code files' sha256 and, for the git state, results/costs.csv's bytes against HEAD's only) do not
hold; and ``evaluate`` refuses a child that cannot start after making its status folder. ``post-eval`` refuses a
missing or malformed ``--commit`` before anything is made. Each refusal is one fixed line on stderr, ``refused:
<reason>``, that names no path (argparse's own usage errors are one fixed line too, ``_Parser``, which echoes no
argument, and exit 2).

**What is printed.** Each command prints only the lines listed under it below, on stdout, after it has computed them.
Nothing else reaches stdout or stderr: the computations run with Python's stdout, stderr and warnings captured and
dropped (``_quiet``), and every exception (the gates' ``Refused`` is a ``SystemExit``, so ``BaseException`` is caught)
makes its check false or its B1 a fail, its type and text going only to the command's ``--err`` file (``_note``, whose
formatting and write are themselves guarded, so a failed write leaks nothing), which nobody reads until the researcher
says: a false or a fail means stop and ask. Those texts can hold counts, loop ids, edit keys, times or paths, and
Occam's units are reproductions of accepted edits, so any count of them is a blinded number. An unexpected error in
this script itself exits 2 with a fixed line, its text unprinted.

**The files a command writes** (``private_files``, the one rule for ``--err``, ``--b1-err``, ``--out`` and
``--status-dir``). Before anything is computed and before any folder is made, each path is refused unless its folder
is one git ignores and that holds no tracked file (``ignored`` on the folder itself, so a ``*.pkl`` pattern does not
make a tracked folder do), no part of it is a reserved Windows device name (NUL, CON, PRN, AUX, CONIN$, CONOUT$,
COM1-9, LPT1-9, in any case, with or without an extension) or holds ':', it is none of the command's input files (after
resolve), and no two outputs name one path. Then its missing folders are made one level at a time and the file created
with ``open(path, "x")`` (a status folder with ``mkdir``), so an existing path (a file, a folder) or an unwritable one
is refused too. An ``--err`` or ``--b1-err`` file still empty at the end is removed; on a fail it holds the texts. A
command refused, or stopped by an unexpected error, removes the files it made while they are empty and then the
folders it made while they are empty (``_unmake``). A missing git refuses.

**This checkout's code, from this checkout.** The script puts its own checkout (``REPO``) first on ``sys.path`` before
importing ``analysis`` or ``gates``, so ``python analysis/b1_check.py`` imports this checkout's code rather than another
checkout's through the venv's editable .pth (the main venv's points at C:/Users/raimo/bottomless). Every command refuses
unless the working folder is ``REPO`` (``_own_folder``, normcase, first after the command line is parsed), so that a
relative path on the command line resolves under ``REPO`` and the checkout the operator is working in is ``REPO``, the
checkout whose defaults (the evaluator's ``RAW_ROOT`` among them) and code the command uses; and then unless
``analysis.post_freeze``, ``gates.evaluate`` and ``bottomless.seeds`` (whose ``REPO_ROOT`` gives the gates' record
roots) were imported from under ``REPO`` (``_own_code``).

**b1**: B1's check (amendment B1, decisions 2026-10-23), unchanged: ``analysis.post_freeze``'s designed edit sets from
the loop records of the confirmatory run-id list (``designed_edit_sets``), the keys of the result files' rows
(``result_keys``) and ``check_inputs_complete``, which compares sets, not counts; like them, it reads no score, label
value or outcome. The defaults are the run-id list (``m2-f1-grid``, no replacements) and the F1 grid's design config.
``--raw-root`` is required, so that the recorded command names the records it read: the loops folder itself (the
evaluator's ``RAW_ROOT``, results/raw/loops, not results/raw). ``--err`` may not be a ``--result`` or a
``--design-config``. Prints ``B1: pass`` or ``B1: fail``.

**step1**: G2 step 1's true-or-false checks (item 1) on gate runs that have decided. Each ``--run DIR`` (a gate run
folder) is paired, in order, with a ``--gate NAME``, its module's ``GATE``: ``judge`` (``gates.judge``), ``occam``
(``gates.occam``), ``fresh-seed`` or ``train-cv`` (``gates.replay.GATES``); the run id is DIR's folder name. From
DIR/decisions.meta.json, as each decide writes it (``gates.common.write_decisions``): ``pending`` is exactly 0
(``nothing pending``; Occam's counts its exploratory B = 16 and 64 units too, and a false there still means stop and
ask); ``prereg_sha256`` is the frozen PREREG's (``frozen PREREG in decisions``); ``settings_sha256`` is the gate's
frozen settings sha256, ``FROZEN_SETTINGS_SHA256`` (``frozen settings in decisions``); ``gate`` is NAME (``gate
name``); ``run_id`` is the folder name (``run id``); and for Occam, whose decide records the loop sample's state
(``loop_sample``: ``gates.common.sample_status``), its ``not_done`` and ``not_started`` lists are present and empty
(``no sampled loop not done or not started``). From DIR/meta.json (``gates.common.GateRun``): ``params.source_runs``
is exactly ``["m2-f1-grid"]`` (``source runs exactly m2-f1-grid``), and the run has at least one session and every
session's ``prereg_sha256`` (``frozen PREREG in every session``) and ``settings_sha256`` (``frozen settings in every
session``) are the frozen ones. The judge gets eight of these checks and Occam all nine. The replays (``fresh-seed``
and ``train-cv``, ``SETTINGS_ONLY``) get only the settings check that section 11's item 1 approved for them: ``frozen
settings in decisions`` and ``frozen settings in every session``, and nothing else of theirs is read. Only those
fields are read; the files' counts, times and loop ids are never printed. Prints ``<run id>: <check>: true|false`` per
check, in that order, then ``step1: pass|fail``, a pass needing every printed line true.

**loop-states**: each grid loop's state for the B6 entry (item 6). ``designed_edit_sets`` on ``m2-f1-grid`` with its
design config (b1's defaults) and the required ``--raw-root`` (the loops folder itself, as for b1) gives each grid
loop's ``LoopState``. The per-loop list (``state_lines``) is one canonical JSON object per loop (``json.dumps`` with
``sort_keys`` and separators ``(",", ":")``, ``ensure_ascii`` at its default, UTF-8, an LF after each line), sorted by
loop_id, holding ``STATE_FIELDS`` (``LoopState`` without ``runs``); the observed list is written to ``--out``. The
all-done list is rebuilt from the committed config and the loop sample alone, reading no record (``rebuilt_states``:
``gates.common.design_grid`` with the evaluator's loop filter, ``check_cells`` and ``loop_sample`` under
``LOOP_SAMPLE_SEED``), every loop done in ``m2-f1-grid``; its length must be ``GRID_LOOPS`` (360), from the committed
config and never a count from records, or the command refuses. Prints ``all 360 done in m2-f1-grid: true`` and
``per-loop list sha256: <hex>`` only when every grid loop is done in ``m2-f1-grid`` and the observed list equals the
rebuilt one byte for byte (so the hash is the rebuilt list's, which anyone can recompute: tests/test_b1_check.py pins
it); otherwise only ``all 360 done in m2-f1-grid: false``. The line's head is fixed text (``LOOP_STATES_HEAD``), not
built from a count. No state or count is printed: the code's "not done" cannot tell B6's "pending" from "abandoned", so
a false means stop and ask.

**pre-eval**: the checks after the merge and before the evaluator (items 3 and 9; the review's entry point 3), from
``REPO``. (a) Per ``--sums FILE`` (sha256sum's lines, ``<sha256>  <path>`` or ``<sha256> *<path>``, the sha256 in
either case, and sha256sum's escaped form too, a line starting with '\' whose path writes '\' as '\\' and a newline or
carriage return as '\n' or '\r', which Git Bash's sha256sum writes for a Windows path; UTF-8 with or without a BOM, or
UTF-16 with a BOM; LF or CRLF; blank lines skipped; each path absolute or relative to ``REPO``, and none rooted with no
drive, such as an MSYS /c/... path, or with a drive and no root; at least one line): every listed file's sha256 is
its line's: ``decide outputs equal their local hashes (<FILE's label>): true|false``; those hashes stay local and are
never printed. FILE's label (``sums_label``) is the nearest parent folder of the resolved FILE whose name is not
``hold`` (in any case): for the entry's .../decide-judge/hold/SHA256SUMS and .../decide-occam/hold/SHA256SUMS,
``decide-judge`` and ``decide-occam``. Since it is printed, each label must be a run id (``SAFE_ID``), and no two
FILEs may have one label (normcase), or the command refuses before any sha256 is computed. A sums file that cannot be
read or is in another form refuses (``read_sums``), before any sha256 is computed. (b) The five B6 copies under
results/raw/gates-eval/m2-eval-scm/inputs/ have the entry's sha256 (``COPIES_SHA256``): ``the five input copies equal
the entry's sha256: true|false``. (c) The code the evaluator will run, against the entry's sha256 (those at
``CODE_COMMIT``, a7d9a06), one line per group:
``gates/*.py equal the entry's sha256`` (the set of gates/*.py files is exactly ``GATES_SHA256``'s keys, each with its
sha256; four of them changed after the freeze under B13 and decision C, approved 2026-10-27), ``analysis/post_freeze.py
equals the entry's sha256``, ``the four frozen analysis files equal the entry's sha256`` (inference, mixed_model,
loop_summary, loop_replay: ``FROZEN_ANALYSIS_SHA256``), ``PREREG.md equals the entry's sha256`` and
``harness/configs/m2-f1-grid.json equals the entry's sha256``; ``gates/ tree at HEAD is 43d0e361...`` (``git rev-parse
HEAD:gates`` is ``GATES_TREE``; the frozen tree was 76ab565e…); ``those paths unmodified against HEAD, no untracked
file in gates/`` (``git diff --quiet HEAD --`` on gates/, this script and the pinned files, and ``git ls-files --others
--exclude-standard -- gates`` empty); each ``true|false``; and ``commit: <the 40-hex HEAD>`` (``unknown``, and a fail,
if git cannot tell it). (d) ``B1 on the copies: pass|fail``: ``b1``'s code path (``check``, its defaults) on the four
results.jsonl copies, its texts going to ``--b1-err``. Last line ``pre-eval: pass|fail``; ``--err`` takes (a)-(c)'s
texts.

**post-eval**: after the run and before ``top2`` (items 7 and 9; the review's entry point 3; section 14's item 5).
``--commit``, pre-eval's printed commit, is required: a missing one is a usage error, and one that is not 40 lower-case
hex refuses, before anything is made. The evaluator's meta.json (``--eval-out``, by default
``REPO``/results/gates/m2-eval-scm) records the frozen PREREG sha256 (``prereg_sha256``): ``the evaluator's meta.json
records the frozen PREREG``; the replicates export (``--replicates-dir``, by default
``REPO``/results/raw/gates-eval/m2-eval-scm) is the one that meta records (its replicates.json's sha256 is the meta's
``replicates.json_sha256``) and its index records the frozen PREREG sha256 (``prereg_sha256``, which
``gates.evaluate.run`` puts in the index from the evaluator's PREREG guard, ``gates.prereg.require_frozen_prereg``):
``that run's replicates export records the frozen PREREG``; and the meta's ``code_sha256`` is exactly ``GATES_SHA256``
(the same keys and values): ``the evaluator's code_sha256 equals the entry's gates/*.py sha256``. Then pre-eval's (c)
lines on ``REPO`` (``code_checks``: the same text, in the same order); then ``the evaluator's recorded commit is
--commit's commit`` (``RECORDED_COMMIT``), true only when the meta's ``git`` is a dict whose ``commit`` is ``--commit``
(string equality); and last ``the checkout is at the evaluator's recorded commit, with no tracked edits``
(``AT_COMMIT``), true only when the meta's ``git`` is a dict whose ``commit`` is ``git rev-parse HEAD`` of ``REPO``
(string equality) and whose ``dirty_tracked`` is exactly false (``gates.evaluate._git_info`` writes both from
``harness.gitstate.git_state`` at the end of the run, as the **evaluate** paragraph says; its ``dirty_tracked`` ignores
changes under results/, other than to its frozen run input (delta_floor.csv), and appends to results/costs.csv). Each
line is ``true|false`` (an exception makes it false, its text going to ``--err``), then ``post-eval: pass|fail``, a pass
needing every line true. Only those fields of the meta and the index are read; these files hold results.

**evaluate**: the evaluator's wrapper (item 4), which the operator starts detached through ``bottomless.detach`` and
checks only through ``bottomless.detach.alive()`` on its launch.json and the status folder's files (never ``detach
status``). ``--confirmatory --commit HEX`` runs exactly ``CONFIRMATORY``, the command the B6 entry records; ``--dry-run
--run-id ID`` (letters, digits, '.', '_' and '-', as ``harness.runner.RUN_ID_RE``; not ``m2-eval-scm`` in any case; not
used before; ``--commit`` refused) runs ``dry_run_command(ID)``: ``--synthetic --primary --replicates`` under the
throwaway id, every output under results/raw/gates-dry/ID/ (gitignored, which it checks). Both, run from ``REPO`` as
every command is (the commands' paths are relative), need ``--status-dir DIR``, a folder under results/raw/ that does
not exist yet (so that every output is under results/raw/, item 4). ``--confirmatory`` needs ``--commit``, pre-eval's
printed commit (40 lower-case hex, as ``git rev-parse HEAD`` prints it), and refuses before DIR is made unless, in this
order (``confirmatory_guard``): ``git rev-parse HEAD`` of ``REPO`` is that commit (a git failure refuses); this script,
gates/ and the pinned files are unmodified against HEAD and gates/ holds no untracked file (``_unmodified``);
``harness.gitstate.git_state`` of ``REPO`` (this checkout's harness, imported when the guard runs and called once for
both flags; an exception refuses with the first flag's text) gives ``git_dirty_tracked`` exactly false, so that no
tracked file differs from HEAD outside results/, the frozen run input results/delta/delta-floor-20261004/delta_floor.csv
is tracked and unchanged, and results/costs.csv differs from HEAD's by appended bytes at most (section 14's item 3); it
gives ``git_untracked_code`` exactly false, so that no untracked code is present as ``harness.gitstate`` defines it,
such as an untracked analysis/inference/ package, which would shadow the frozen analysis/inference.py, or a root
numpy.py (item 4); and every line of pre-eval's (c) (``code_checks``) is true, run quietly, an exception counting as
false. Each refusal is one fixed line, and nothing of an exception is printed or written (``evaluate`` has no
``--err``). So the guard passes only at the commit given, which the operator copies from pre-eval's ``commit:`` line
(the entry's step-3 command records it), with the pinned paths unmodified, no tracked change outside results/, no
untracked code and every code line true. It checks the checkout once, at the start: HEAD is not checked again, so the
window it leaves open is the whole run, not only the moment before the child starts. The evaluator writes its
meta.json's ``git`` (``commit``, ``dirty_tracked`` and ``untracked_code``, from ``harness.gitstate.git_state``) and its
``code_sha256`` only at the end of its run, after ``evaluate_replicates`` and ``write_replicates``
(``gates.evaluate.run``); it does not record the commit it started at. So post-eval's ``RECORDED_COMMIT`` line is false
if HEAD at the run's end differs from ``--commit`` (a commit or checkout during the run that was not undone), and its
``AT_COMMIT`` line is false if HEAD moved after the run's end or a tracked edit is present at the run's end
(``dirty_tracked``). Still caught by nothing: a commit, checkout or tracked edit made during the run and undone before
its end; and an untracked file added during the run, other than a gates/*.py file still there at the run's end or at
post-eval, or another gates/ file git does not ignore still there at post-eval (post-eval does not read the meta's
``git.untracked_code``; ``top2`` records it but refuses on neither flag); after the run's end and before post-eval, a
tracked edit outside gates/, this script and the pinned files (``AT_COMMIT`` takes ``dirty_tracked`` from the meta,
written at the run's end, not from the checkout), and an untracked file other than the gates/ cases above; and after
post-eval, any change before ``top2`` that ``top2``'s own checks miss: it checks neither the git state nor any code
file's sha256 (it checks the sha256 of the replicates export's index against the evaluator's meta.json, of the export's
npz against that index and of the freeze record's settings.json, and the result files' sha256 that the evaluator's
meta.json records (``gate_results_sha256``) against ``--copy-sha256``; of the code and the git state it only records
``git_commit``, ``git_dirty``, ``git_untracked_code`` and its own ``script_sha256`` in its meta.json). Post-eval's
code lines compare with the entry's sha256 only the files that have their own sha256 in the entry (gates/*.py,
analysis/post_freeze.py, the four frozen analysis files, PREREG.md and the grid config), and ``_unmodified`` compares
this script and those files only with HEAD, so after a commit HEAD holds the new version. So a commit during the run
passes them unless it changes gates/ or a file with its own sha256 in the entry; ``RECORDED_COMMIT`` catches one not
undone by the run's end. The B6 entry's procedure rule, not this script, covers these: from pre-eval until ``top2``
has written, nothing moves HEAD, edits tracked files or adds a file in the evaluator's checkout, and merges made on
GitHub are not pulled until ``top2`` is done. ``git update-index --assume-unchanged`` or ``--skip-worktree`` on a
tracked file, or a sparse checkout, hides an edit from git, and so from ``_unmodified``, the guard's
``git_dirty_tracked`` check (item 3) and post-eval's lines alike, anywhere in the checkout, save the lines that compare
a file's bytes with its own sha256 in the entry and the git state's results/costs.csv check, which compares bytes too
(section 14's item 6). Not seen by the git-state checks (section 15, item 13): ``harness.gitstate``'s clean-tree rule
counts as code neither a .pyc file outside __pycache__ nor a .pyw file that lies outside the code folders (at the root,
or as a root folder's __init__) or that git ignores inside them. Either can stand in for a module of the same name: at
the root, which ``python -m`` searches first, or as a package folder's __init__, which wins over the module file of that
name; and a .pyc, or an ignored .pyw, in analysis/ can, since ``python analysis/b1_check.py`` searches that folder
before the standard library. The rule also misses a root package folder whose __init__ git ignores, and a hand-made
__pycache__ file that matches its source's date and size; only ``-X pycache_prefix`` would close that one, and it is not
proposed. The B6 entry's read-only probe checks for the stray .pyc and .pyw files just before pre-eval. Nor do that rule
and that probe see a program file in the checkout's root folder (section 16, item 4). When ``cmd.exe`` or Python starts
a program by name, Windows looks in the current folder before the system path, unless the environment sets
``NoDefaultCurrentDirectoryInExePath``. Every command here runs from ``REPO``'s root. ``cmd.exe`` tries each extension
in ``PATHEXT``; Python's own start (``subprocess`` without a shell) adds only .exe. So a root git.exe would run in place
of every git this script runs by name (``GIT`` is the bare ``git``, in ``_git_out``, ``_unmodified``'s ``diff --quiet``
and the gitignore checks), of the one ``harness.gitstate.git_state`` runs (for the guard and for the git state the
evaluator and ``top2`` record) and of ``gates.prereg``'s (``require_frozen_prereg``, which the evaluator runs), among
others; a fake git could make a changed tree look clean. A root uv.exe would run in place of the child's uv
(``run_child``) and of any uv that ``cmd.exe`` starts; a root uv.bat only in place of the latter, such as the uv that
starts this script's ``evaluate`` in its job, which ``bottomless.detach`` starts through WMI as
``cmd.exe /c "cd /d <checkout> && ... uv run ..."``. Such a job takes its environment from Windows' stored settings, not
from the launching shell, and neither the 285H nor the N100 stores the variable there, so the job searches the root even
when that shell sets it; a foreground command searches the root only when its shell does not set the variable. The same
holds for ``bottomless.detach`` itself, run in the foreground from the root: it starts ``powershell`` (for ``start`` and
``alive()``, which ``stop`` and ``status`` also call) and ``taskkill`` (for ``stop``) by name. The B6 entry's second
read-only line, right after the probe, checks the root for such a file; a file placed after the check is not seen. The
checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git ignores. Everything else is
trusted, not checked, for example: the venv (its ``Scripts`` folder, first on ``PATH`` under ``uv run``, and its
packages), uv's Python folder, every folder on ``PATH`` up to and including those that hold ``git``, ``uv``, ``docker``
and ``powershell``, and PowerShell's module folders. A program, script or module placed in any of them can run in place
of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package there can change the code
that runs (section 17, item 1). This script has no sha256 of its own in the entry:
tying the run to pre-eval's commit (the guard's HEAD check, and post-eval's ``RECORDED_COMMIT`` line) is what covers it
and its ``CONFIRMATORY``. The wrapper makes DIR, writes DIR/started (``STARTED``) just before the child starts, runs
the child with stdin from the null device and its stdout and stderr to DIR/stdout.txt and DIR/stderr.txt (bytes),
waits, and writes DIR/status.json atomically holding only ``{"exit_code": <int>, "stderr_empty": <bool>}``
(``run_child``). It prints nothing, never reads stdout.txt or stderr.txt (stderr only through its size being zero),
builds its commands from constants only (no command is taken from the command line) and leaves the process priority
as it is. It exits 0 when the child exited 0 with an empty stderr, else 1; a child that cannot start leaves
DIR/started without a status.json (stop and ask, item 5).
"""
from __future__ import annotations

import argparse
import codecs
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))  # this checkout first, before analysis or gates is imported

GIT = "git"
INPUT_RUNS = ("m2-f1-grid",)
DESIGN_CONFIGS = (REPO / "harness" / "configs" / "m2-f1-grid.json",)
EVAL_RUN_ID = "m2-eval-scm"
GRID_LOOPS = 360  # the luna F1 grid's loops (12 instances x 3 n x 10 main draws), from its committed config

# the frozen PREREG (decisions 2026-10-18) and each gate's frozen settings sha256, as the freeze record
# (results/prereg-freeze/prereg-freeze-record-20261018/record.json, "settings") records them; the tests check both
FROZEN_PREREG_SHA256 = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"
FROZEN_SETTINGS_SHA256 = {
    "judge": "4b6c7f6747b67c476c8a2f73baf2fed72818c63f0ddcb430bebd6d182d1e836c",
    "occam": "0b9e75b3205855b7bb6837ce642c532ecf4984615e6b9fe160dfd833a597c809",
    "fresh-seed": "7309372a6baa5af124d0eb4e4b325b6011e61dc8d9f99a267845af8611239749",
    "train-cv": "bed6a2980650530143ad1e3f84c4b5f033fc01419ed25df27e7689b08666e638",
}
SAMPLED = ("occam", "fresh-seed", "train-cv")  # the gates whose decides record the loop sample's state
# the replays: section 11's item 1 approved for them only "the same settings check" (the N100 session's review of
# 2026-11-02 05:50 UTC, point 4), so step1 gives them its two settings lines and nothing else
SETTINGS_ONLY = ("fresh-seed", "train-cv")

# the code the evaluator runs, as the B6 entry lists it (sha256 of each file's bytes at CODE_COMMIT; the tests check
# each against git show); gates/common.py, judge.py, occam.py and paid.py changed after the freeze (B13 and decision C,
# approved 2026-10-27, #145)
CODE_COMMIT = "a7d9a06"
GATES_SHA256 = {
    "gates/__init__.py": "7fbf8c99987e45801be417111cf8892fb1b32d5cacca92e765eb073f4f5c9668",
    "gates/common.py": "f61434a0e6b0750b9c97d29a2127cd7a1948f52b9ba6a770efd4694fcc35f48f",
    "gates/evaluate.py": "fa248ae44d23abd615bf6f452a8b15cd66e0c19351fb3735b90e549855da912e",
    "gates/judge.py": "7d165704e60f902bbd93ce8d94357159e390577abaa74459954ffe8930989053",
    "gates/occam.py": "499b41bf40bbc81d507f25a82cd805b37c6d978ae08db44a5a65ec0a2e139681",
    "gates/paid.py": "f977c3f520d2b73c78e4169c0e4bf75fdd8f709659c4898d80718b0a6f6612ca",
    "gates/prereg.py": "ecfe0612f924495e0f377eb33e1a7157156b0113a3a70449ddb67a2950fb4ed7",
    "gates/prompts.py": "81d4712d8d878dd35b03d9e3999ae8f615e9fde953f9211e4c091b27ad6f4f84",
    "gates/replay.py": "996a6d3c1bafb5fdc7bda33a0ce5bd2781bd3b7b8c31d7e8ad77d62304deddf0",
    "gates/scores.py": "cec64d91f1e3446f7c943d98325cfe7c95bc3d5054ce02fc7673c2dff24ab544",
    "gates/unfrozen.py": "28377cb6bae88c873d0ea6b46092be2659dadfd414415bad19858ea846098e54",
}
POST_FREEZE_SHA256 = {"analysis/post_freeze.py": "e81f78cfdc90497477c968b064c220858758fe9850e68814662d92be7ca3c70a"}
FROZEN_ANALYSIS_SHA256 = {
    "analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
    "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
    "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
    "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0",
}
PREREG_FILE_SHA256 = {"PREREG.md": FROZEN_PREREG_SHA256}
GRID_CONFIG_SHA256 = {
    "harness/configs/m2-f1-grid.json": "046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353"}
GATES_TREE = "43d0e3613239aa3aa8ef27c6b864ef9fa43993b0"  # git rev-parse a7d9a06:gates (the frozen tree: 76ab565e…)

# B6's copies of the evaluator's inputs (post_freeze.copy_inputs), under results/raw/gates-eval/m2-eval-scm/inputs/
COPIES_SHA256 = {
    "m2-judge/results.jsonl": "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2",
    "m2-occam/results.jsonl": "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb",
    "m2-occam/decisions.jsonl": "10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd",
    "m2-fresh-seed/results.jsonl": "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66",
    "m2-train-cv/results.jsonl": "7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c",
}
_INPUTS = "results/raw/gates-eval/m2-eval-scm/inputs"
# the confirmatory evaluation, run once (B6), from REPO, as the B6 entry records it
CONFIRMATORY = ("uv", "run", "python", "-m", "gates.evaluate", "--run-id", EVAL_RUN_ID, "--input-run", "m2-f1-grid",
                "--prereg-version", FROZEN_PREREG_SHA256, "--seed-namespace", "scm", "--primary", "--replicates",
                "--gate-results", f"{_INPUTS}/m2-judge/results.jsonl",
                "--gate-results", f"{_INPUTS}/m2-occam/results.jsonl",
                "--gate-results", f"{_INPUTS}/m2-fresh-seed/results.jsonl",
                "--gate-results", f"{_INPUTS}/m2-train-cv/results.jsonl")
STARTED = "started\n"  # DIR/started's fixed content
STATE_FIELDS = ("loop_id", "run_id", "instance_id", "namespace", "draw", "n", "in_sample", "state")
LOOP_STATES_HEAD = "all 360 done in m2-f1-grid"  # loop-states' printed head, fixed text (tested against GRID_LOOPS)
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE's pattern
COMMIT_RE = re.compile(r"[0-9a-f]{40}")  # fullmatch: a commit as git rev-parse HEAD and pre-eval's line print it
RECORDED_COMMIT = "the evaluator's recorded commit is --commit's commit"  # post-eval's line before AT_COMMIT
AT_COMMIT = "the checkout is at the evaluator's recorded commit, with no tracked edits"  # post-eval's last line
SUMS_LINE = re.compile(r"(\\?)([0-9a-fA-F]{64}) [ *](.+)")  # sha256sum's line (fullmatch); a leading '\': escaped
SUMS_ESCAPES = {"\\": "\\", "n": "\n", "r": "\r"}  # sha256sum's escapes in an escaped line's path
RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
                      *(f"LPT{i}" for i in range(1, 10))})
LF = "\n"


class Refusal(Exception):
    """A command refuses before it computes anything (exit 2); its message is fixed text that names no path."""


def dry_run_command(run_id: str) -> tuple[str, ...]:
    """The dry run of the evaluator's path (item 4): generated edits, no record read, every output under
    results/raw/gates-dry/<run_id>/ (gitignored)."""
    return ("uv", "run", "python", "-m", "gates.evaluate", "--run-id", run_id, "--synthetic", "--primary",
            "--replicates", "--seed-namespace", "scm", "--out", f"results/raw/gates-dry/{run_id}/out",
            "--replicates-dir", f"results/raw/gates-dry/{run_id}/replicates")


# printing nothing but the listed lines -----------------------------------------------------------------------------
@contextlib.contextmanager
def _quiet():
    """Python's stdout, stderr and warnings while a check computes: captured and dropped, so nothing the code it calls
    might print (a count, a loop id) reaches the terminal."""
    sink = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        warnings.simplefilter("ignore")
        yield


def _note(err: Path, what: str, e: BaseException) -> None:
    """Append an exception's type and text to ``err``; the formatting and the write are guarded too, so a failed
    write leaks nothing."""
    try:
        text = f"{what}{type(e).__name__}: {e}{LF}"
        with open(err, "a", encoding="utf-8", newline=LF) as f:
            f.write(text)
    except BaseException:  # noqa: BLE001 - nothing of a failure may print
        pass


def _truth(fn: Callable[[], bool], err: Path, what: str) -> bool:
    """Whether ``fn()`` is exactly True; any exception makes it False, its type and text going only to ``err``."""
    try:
        with _quiet():
            return fn() is True
    except BaseException as e:  # noqa: BLE001 - the gates' Refused is a SystemExit; nothing of it may print
        _note(err, what, e)
        return False


def _tf(v: bool) -> str:
    return "true" if v else "false"


def _say(lines: Sequence[str]) -> None:
    sys.stdout.write("".join(line + LF for line in lines))


# the files a command writes -------------------------------------------------------------------------------------------
def ignored(path: Path, *, folder: bool | None = None) -> bool:
    """Whether git ignores ``path`` and tracks nothing at or under it, so a file written there stays out of the
    repository: ``git check-ignore`` on the resolved path (a folder with a trailing separator, so a folder pattern
    such as results/raw/ matches it before it exists; ``folder`` None: whether it is a folder now), run from its
    nearest existing folder, and ``git ls-files --error-unmatch`` finding no tracked file there. A path outside any
    repository, or leaving an ignored folder with '..', is not ignored. Raises ``Refusal`` when git cannot be run."""
    p = Path(path).resolve()
    if folder is None:
        folder = p.is_dir()
    here = p if p.is_dir() else p.parent
    while not here.is_dir():
        if here.parent == here:
            return False
        here = here.parent
    arg = str(p) + (os.sep if folder else "")
    try:
        hit = subprocess.run([GIT, "-C", str(here), "check-ignore", "-q", "--", arg], capture_output=True, timeout=60)
        if hit.returncode != 0:
            return False
        tracked = subprocess.run([GIT, "-C", str(here), "ls-files", "--error-unmatch", "--", arg],
                                 capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise Refusal("git could not be run, so no output path can be shown to be gitignored; nothing ran") from None
    return tracked.returncode != 0


def _reserved(p: Path) -> bool:
    """A part of ``p`` (after its drive or root) is a reserved Windows device name, with or without an extension, or
    holds ':' (a drive letter or an alternate data stream)."""
    return any(":" in part or part.split(".")[0].rstrip(" ").upper() in RESERVED for part in p.parts[1:])


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))


def _vet(path: Path, inputs: Sequence[Path]) -> Path:
    p = Path(path)
    p = p if p.is_absolute() else Path.cwd() / p
    names = "an output path has a reserved device name or ':' in a name; nothing ran"
    if _reserved(p):
        raise Refusal(names)
    try:
        r = p.resolve()
    except OSError:
        raise Refusal(names) from None
    if _reserved(r) or str(r).startswith(("\\\\.\\", "\\\\?\\")):
        raise Refusal(names)
    if any(_same(r, q) for q in inputs):
        raise Refusal("an output path is one of the command's input files; nothing ran")
    if not ignored(r.parent, folder=True):
        raise Refusal("an output path is not in a gitignored folder that holds no tracked file; nothing ran")
    return r


def private_files(specs: Sequence[tuple[Path, bool]], *, inputs: Iterable[Path] = (), made: list[Path]) -> list[Path]:
    """The one rule for every file or folder a command writes (``specs``: (path, is a folder); the module docstring):
    every path is vetted first (names, inputs, the gitignored folder), then each missing folder is made, one level at a
    time, and each file created with ``open(path, "x")`` (a status folder with ``mkdir``), so an existing or unwritable
    path is refused before anything is computed. Each folder and file made is appended to ``made``, in the order made
    (a later refusal removes each while it is empty, the last made first)."""
    inputs = list(inputs)
    vetted = [(_vet(p, inputs), folder) for p, folder in specs]
    if len({os.path.normcase(str(r)) for r, _ in vetted}) != len(vetted):
        raise Refusal("two outputs name one path; nothing ran")
    out = []
    for r, folder in vetted:
        try:
            missing, f = [], r.parent
            while not f.exists() and f.parent != f:
                missing.append(f)
                f = f.parent
            for f in reversed(missing):
                f.mkdir()
                made.append(f)
            if folder:
                r.mkdir()
            else:
                with open(r, "x", encoding="utf-8"):
                    pass
        except OSError:
            raise Refusal("an output path exists already or cannot be created; nothing ran") from None
        made.append(r)
        out.append(r)
    return out


def _drop_if_empty(p: Path) -> None:
    try:
        if p.is_file() and p.stat().st_size == 0:
            p.unlink()
    except OSError:
        pass


def _unmake(made: Sequence[Path]) -> None:
    """Remove what a refused or stopped command made, the last made first: a file while it is empty, a folder while
    it is empty (a file holding a failure's text, and its folders, stay)."""
    for p in reversed(made):
        try:
            if p.is_dir():
                p.rmdir()  # only an empty folder
            else:
                _drop_if_empty(p)
        except OSError:
            pass


def _own_folder() -> None:
    """Refuses unless the working folder is this checkout's root, ``REPO`` (normcase), for every command."""
    if os.path.normcase(str(Path.cwd().resolve())) != os.path.normcase(str(REPO)):
        raise Refusal("run it from this checkout's root folder (the commands' paths are relative); nothing ran")


def _own_code() -> None:
    """Refuses unless ``analysis.post_freeze``, ``gates.evaluate`` and ``bottomless.seeds`` come from this checkout."""
    try:
        with _quiet():
            import bottomless.seeds as seeds
            from analysis import post_freeze as pf
            from gates import evaluate as gev
        mine = all(Path(m.__file__).resolve().is_relative_to(REPO) for m in (pf, gev, seeds))
    except BaseException:  # noqa: BLE001 - an import error's text is not printed
        mine = False
    if not mine:
        raise Refusal("analysis.post_freeze, gates.evaluate or bottomless.seeds is not this checkout's code; nothing "
                      "ran")


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _cached(fn: Callable[[], object]) -> Callable[[], object]:
    """``fn``'s value, computed once (an exception is raised again on each call, so each check records its own)."""
    box: dict = {}

    def get():
        if "v" not in box:
            box["v"] = fn()
        return box["v"]

    return get


# b1 ---------------------------------------------------------------------------------------------------------------
def check(results: list[Path], err: Path, *, input_runs: Sequence[str] | None = None,
          design_configs: Sequence[Path] | None = None, raw_root: Path | None = None) -> bool:
    """True if B1's check passes; on any exception, its type and text go to ``err`` (guarded, ``_note``) and the
    answer is False. The defaults (None) are ``INPUT_RUNS``, ``DESIGN_CONFIGS`` and the evaluator's ``RAW_ROOT``, read
    when it is called."""
    try:
        with _quiet():
            from analysis import post_freeze as pf
            from gates.evaluate import RAW_ROOT

            designed = pf.designed_edit_sets(raw_root or RAW_ROOT, list(input_runs or INPUT_RUNS),
                                             list(design_configs or DESIGN_CONFIGS))
            pf.check_inputs_complete(designed, pf.result_keys(results))
        return True
    except BaseException as e:  # noqa: BLE001 - the gates' Refused is a SystemExit; nothing of it may print
        _note(err, "", e)
        return False


def cmd_b1(a, made: list[Path]) -> int:
    configs = list(a.design_config or DESIGN_CONFIGS)
    err, = private_files([(a.err, False)], inputs=[*a.result, *configs], made=made)
    ok = check(a.result, err, input_runs=a.input_run or INPUT_RUNS, design_configs=configs, raw_root=a.raw_root)
    _drop_if_empty(err)
    _say([f"B1: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# step1 ------------------------------------------------------------------------------------------------------------
def _exactly_zero(v) -> bool:
    return type(v) is int and v == 0


def _sample_all_done(ls) -> bool:
    return type(ls) is dict and all(k in ls and type(ls[k]) is list and not ls[k] for k in ("not_done", "not_started"))


def _every_session(meta, key: str, want: str) -> bool:
    s = meta["sessions"]
    return type(s) is list and len(s) > 0 and all(type(x) is dict and x.get(key) == want for x in s)


def step1_checks(run_dir: Path, gate: str, run_id: str) -> list[tuple[str, Callable[[], bool]]]:
    """Item 1's checks of one decided gate run (the module docstring), each a (name, true-or-false function): the
    judge's eight, Occam's nine, and for the replays (``SETTINGS_ONLY``) the two settings checks alone."""
    frozen = FROZEN_SETTINGS_SHA256[gate]
    dm = _cached(lambda: _read_json(Path(run_dir) / "decisions.meta.json"))
    mm = _cached(lambda: _read_json(Path(run_dir) / "meta.json"))
    in_decisions = ("frozen settings in decisions", lambda: dm()["settings_sha256"] == frozen)
    in_sessions = ("frozen settings in every session", lambda: _every_session(mm(), "settings_sha256", frozen))
    if gate in SETTINGS_ONLY:
        return [in_decisions, in_sessions]
    out = [("nothing pending", lambda: _exactly_zero(dm()["pending"])),
           ("frozen PREREG in decisions", lambda: dm()["prereg_sha256"] == FROZEN_PREREG_SHA256),
           in_decisions,
           ("gate name", lambda: dm()["gate"] == gate),
           ("run id", lambda: dm()["run_id"] == run_id)]
    if gate in SAMPLED:  # of the gates step1 checks in full, Occam's
        out.append(("no sampled loop not done or not started", lambda: _sample_all_done(dm()["loop_sample"])))
    out += [("source runs exactly m2-f1-grid",
             lambda: type(mm()["params"]["source_runs"]) is list and mm()["params"]["source_runs"] == list(INPUT_RUNS)),
            ("frozen PREREG in every session", lambda: _every_session(mm(), "prereg_sha256", FROZEN_PREREG_SHA256)),
            in_sessions]
    return out


def cmd_step1(a, made: list[Path]) -> int:
    runs, gates = list(a.run or []), list(a.gate or [])
    if not runs or len(runs) != len(gates):
        raise Refusal("each --run needs its --gate, in order; nothing ran")
    pairs = []
    for d, g in zip(runs, gates):
        if g not in FROZEN_SETTINGS_SHA256:
            raise Refusal("a --gate is not judge, occam, fresh-seed or train-cv; nothing ran")
        rid = Path(d).resolve().name
        if not SAFE_ID.match(rid):
            raise Refusal("a --run folder's name is not a run id; nothing ran")
        pairs.append((Path(d), g, rid))
    if len({os.path.normcase(rid) for _, _, rid in pairs}) != len(pairs):
        raise Refusal("a run id is named twice; nothing ran")
    err, = private_files([(a.err, False)], made=made,
                         inputs=[d / f for d, _, _ in pairs for f in ("decisions.meta.json", "meta.json")])
    lines, ok = [], True
    for d, g, rid in pairs:
        for name, fn in step1_checks(d, g, rid):
            v = _truth(fn, err, f"{rid} {name}: ")
            ok = ok and v
            lines.append(f"{rid}: {name}: {_tf(v)}")
    _drop_if_empty(err)
    _say(lines + [f"step1: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# loop-states ------------------------------------------------------------------------------------------------------
def rebuilt_states(design_configs: Sequence[Path], run_id: str, *, settings=None,
                   sample_seed: str | None = None) -> list[dict]:
    """The all-done per-loop list from the design configs and the loop sample alone, reading no record: every loop of
    the design grid (``gates.common.design_grid`` with the evaluator's loop filter, ``settings``: its defaults, the
    luna F1 grid; every cell with all its draws, ``check_cells``), done in ``run_id``, with whether the shared loop
    sample holds it (``gates.common.loop_sample`` under ``sample_seed``, by default ``LOOP_SAMPLE_SEED``), as
    ``designed_edit_sets`` builds each ``LoopState``; sorted by loop_id."""
    from gates import common
    from gates import evaluate as gev

    flt = common.loop_filter(settings or gev.EvalSettings())
    grid, _ = common.design_grid(list(design_configs), **flt)
    common.check_cells(grid)
    sampled = set(common.loop_sample(grid, sample_seed or common.LOOP_SAMPLE_SEED))
    rows = [{"loop_id": g.loop_id, "run_id": run_id, "instance_id": g.instance_id, "namespace": g.namespace,
             "draw": int(g.draw), "n": int(g.n_val), "in_sample": g.loop_id in sampled, "state": "done"}
            for g in {g.loop_id: g for g in grid}.values()]
    return sorted(rows, key=lambda r: r["loop_id"])


def observed_states(raw_root: Path | None, run_id: str, design_configs: Sequence[Path], *, settings=None,
                    sample_seed: str | None = None) -> list[dict]:
    """Each grid loop's ``LoopState`` from the loop records (``post_freeze.designed_edit_sets`` on ``run_id`` alone),
    as ``STATE_FIELDS`` rows sorted by loop_id."""
    from analysis import post_freeze as pf
    from gates.evaluate import RAW_ROOT

    d = pf.designed_edit_sets(raw_root or RAW_ROOT, [run_id], list(design_configs), settings=settings,
                              sample_seed=sample_seed)
    return sorted(({f: getattr(lp, f) for f in STATE_FIELDS} for lp in d["loops"]), key=lambda r: r["loop_id"])


def state_lines(rows: Iterable[dict]) -> bytes:
    """The per-loop list's fixed form: one canonical JSON object per row, in the given order, UTF-8, LF."""
    return b"".join((json.dumps(r, sort_keys=True, separators=(",", ":")) + LF).encode("utf-8") for r in rows)


def cmd_loop_states(a, made: list[Path]) -> int:
    run_id, configs = INPUT_RUNS[0], list(DESIGN_CONFIGS)
    out, err = private_files([(a.out, False), (a.err, False)], inputs=configs, made=made)
    try:
        with _quiet():
            want = rebuilt_states(configs, run_id)
    except BaseException as e:  # noqa: BLE001
        _note(err, "the rebuilt list: ", e)
        raise Refusal("the all-done list could not be rebuilt from the committed config; no record was read") from None
    if len(want) != GRID_LOOPS:
        raise Refusal("the committed config's grid is not 360 loops; no record was read")
    expected = state_lines(want)

    def observed() -> bytes:
        rows = observed_states(a.raw_root, run_id, configs)
        data = state_lines(rows)
        out.write_bytes(data)
        if not all(r["state"] == "done" and r["run_id"] == run_id for r in rows):
            return b""
        return data

    data = None
    try:
        with _quiet():
            data = observed()
    except BaseException as e:  # noqa: BLE001 - nothing of it may print
        _note(err, "", e)
    _drop_if_empty(out)
    _drop_if_empty(err)
    if data is not None and data == expected:
        _say([f"{LOOP_STATES_HEAD}: true", f"per-loop list sha256: {hashlib.sha256(data).hexdigest()}"])
        return 0
    _say([f"{LOOP_STATES_HEAD}: false"])
    return 1


# pre-eval ---------------------------------------------------------------------------------------------------------
def inputs_dir() -> Path:
    """B6's copies of the evaluator's inputs: results/raw/gates-eval/m2-eval-scm/inputs/ of ``REPO``."""
    return REPO / _INPUTS


def _matches(base: Path, sha: dict[str, str]) -> bool:
    return all(_sha_file(Path(base) / rel) == want for rel, want in sha.items())


SUMS_FORM = ("a --sums file is not sha256sum's lines ('<sha256>  <path>', '<sha256> *<path>' or their escaped form) "
             "in UTF-8 or UTF-16 with a BOM; nothing ran")


def _unescape(name: str) -> str:
    """An escaped sha256sum line's path: '\\\\' is '\\', '\\n' a newline and '\\r' a carriage return (GNU
    coreutils' escapes); any other '\\' refuses."""
    out, i = [], 0
    while i < len(name):
        if name[i] != "\\":
            out.append(name[i])
            i += 1
            continue
        nxt = name[i + 1:i + 2]
        if nxt not in SUMS_ESCAPES:
            raise Refusal(SUMS_FORM)
        out.append(SUMS_ESCAPES[nxt])
        i += 2
    return "".join(out)


def read_sums(path: Path) -> list[tuple[str, Path]]:
    """A sha256sum file's (sha256 in lower case, file) entries, read before any sha256 is computed (the module
    docstring's forms; a relative path is ``REPO``'s). Raises ``Refusal`` (fixed text, naming no path or hash) when the
    file cannot be read, is in another form, lists no file, or holds a path rooted with no drive or with a drive and
    no root (on Windows, an MSYS /c/... path would otherwise land on the current drive)."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        raise Refusal("a --sums file cannot be read; nothing ran") from None
    try:
        utf16 = data[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
        text = data.decode("utf-16") if utf16 else data.decode("utf-8-sig")
    except UnicodeError:
        raise Refusal(SUMS_FORM) from None
    entries = []
    for line in text.split("\n"):
        line = line[:-1] if line.endswith("\r") else line
        if not line.strip():
            continue
        m = SUMS_LINE.fullmatch(line)
        if m is None:
            raise Refusal(SUMS_FORM)
        p = Path(_unescape(m.group(3)) if m.group(1) else m.group(3))
        if p.anchor and not p.is_absolute():
            raise Refusal("a --sums path is rooted with no drive (an MSYS path such as /c/...: write C:/...) or has a "
                          "drive and no root; nothing ran")
        entries.append((m.group(2).lower(), p if p.is_absolute() else REPO / p))
    if not entries:
        raise Refusal("a --sums file lists no file; nothing ran")
    return entries


def sums_match(entries: Sequence[tuple[str, Path]]) -> bool:
    """Every file ``read_sums`` listed has the sha256 its line gives (a missing or unreadable one raises)."""
    return all(_sha_file(p) == want for want, p in entries)


def _git_out(repo: Path, *args: str) -> str:
    p = subprocess.run([GIT, "-C", str(repo), *args], capture_output=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"git {args[0]} exited {p.returncode}")
    return p.stdout.decode("utf-8", errors="replace").strip()


PINNED = ("gates", "analysis/b1_check.py", *POST_FREEZE_SHA256, *FROZEN_ANALYSIS_SHA256, *PREREG_FILE_SHA256,
          *GRID_CONFIG_SHA256)  # this script too: its CONFIRMATORY is the command the evaluator runs


def _unmodified(repo: Path) -> bool:
    d = subprocess.run([GIT, "-C", str(repo), "diff", "--quiet", "HEAD", "--", *PINNED], capture_output=True,
                       timeout=120)
    return d.returncode == 0 and _git_out(repo, "ls-files", "--others", "--exclude-standard", "--", "gates") == ""


def code_checks(repo: Path) -> list[tuple[str, Callable[[], bool]]]:
    """(c)'s groups (the module docstring), each a (line, true-or-false function), on the checkout ``repo``."""
    def gates_files() -> bool:
        have = sorted(f"gates/{p.name}" for p in (Path(repo) / "gates").glob("*.py"))
        return have == sorted(GATES_SHA256) and _matches(repo, GATES_SHA256)

    return [("gates/*.py equal the entry's sha256", gates_files),
            ("analysis/post_freeze.py equals the entry's sha256", lambda: _matches(repo, POST_FREEZE_SHA256)),
            ("the four frozen analysis files equal the entry's sha256", lambda: _matches(repo, FROZEN_ANALYSIS_SHA256)),
            ("PREREG.md equals the entry's sha256", lambda: _matches(repo, PREREG_FILE_SHA256)),
            ("harness/configs/m2-f1-grid.json equals the entry's sha256", lambda: _matches(repo, GRID_CONFIG_SHA256)),
            (f"gates/ tree at HEAD is {GATES_TREE}", lambda: _git_out(repo, "rev-parse", "HEAD:gates") == GATES_TREE),
            ("those paths unmodified against HEAD, no untracked file in gates/", lambda: _unmodified(repo))]


def sums_label(path: Path) -> str:
    """The label pre-eval prints for a ``--sums`` file: the nearest parent folder of the resolved file whose name is
    not ``hold`` (in any case), so that .../decide-judge/hold/SHA256SUMS is ``decide-judge``; '' when there is none."""
    return next((f.name for f in Path(path).resolve().parents if f.name.lower() != "hold"), "")


def cmd_pre_eval(a, made: list[Path]) -> int:
    names = [sums_label(Path(s)) for s in a.sums]
    if not all(SAFE_ID.match(n) for n in names):
        raise Refusal("a --sums file's folder name (its nearest folder not named hold) is not a run id (it is "
                      "printed); nothing ran")
    if len({os.path.normcase(n) for n in names}) != len(names):
        raise Refusal("two --sums files have one folder name (their nearest folder not named hold); nothing ran")
    listed = [read_sums(Path(s)) for s in a.sums]
    copies = [inputs_dir() / rel for rel in COPIES_SHA256]
    err, b1_err = private_files([(a.err, False), (a.b1_err, False)], made=made,
                                inputs=[*a.sums, *(p for e in listed for _, p in e), *copies, *DESIGN_CONFIGS])
    checks = [(f"decide outputs equal their local hashes ({n})", lambda e=e: sums_match(e))
              for e, n in zip(listed, names)]
    checks.append(("the five input copies equal the entry's sha256", lambda: _matches(inputs_dir(), COPIES_SHA256)))
    checks += code_checks(REPO)
    results = [(line, _truth(fn, err, f"{line}: ")) for line, fn in checks]
    commit = None
    try:
        with _quiet():
            c = _git_out(REPO, "rev-parse", "HEAD")
        commit = c if COMMIT_RE.fullmatch(c) else None
    except BaseException as e:  # noqa: BLE001
        _note(err, "commit: ", e)
    b1_ok = check([p for p in copies if p.name == "results.jsonl"], b1_err)
    ok = all(v for _, v in results) and commit is not None and b1_ok
    _drop_if_empty(err)
    _drop_if_empty(b1_err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"commit: {commit or 'unknown'}",
                                                         f"B1 on the copies: {'pass' if b1_ok else 'fail'}",
                                                         f"pre-eval: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# post-eval --------------------------------------------------------------------------------------------------------
def post_eval_checks(eval_out: Path, replicates_dir: Path, repo: Path | None = None, *,
                     commit: str) -> list[tuple[str, Callable[[], bool]]]:
    """Items 7 and 9's checks after the run (the module docstring), each a (line, true-or-false function): the three
    on the evaluator's files, then pre-eval's code lines on the checkout ``repo`` (None: ``REPO``), then
    ``RECORDED_COMMIT`` (the meta's ``git.commit`` is ``commit``, pre-eval's: section 14's item 5), then
    ``AT_COMMIT``."""
    repo = REPO if repo is None else Path(repo)
    meta = _cached(lambda: _read_json(Path(eval_out) / "meta.json"))

    def export() -> bool:
        js = Path(replicates_dir) / "replicates.json"
        rec = meta()["replicates"]
        return type(rec) is dict and _sha_file(js) == rec["json_sha256"] and \
            _read_json(js)["prereg_sha256"] == FROZEN_PREREG_SHA256

    def recorded() -> bool:
        g = meta()["git"]
        return type(g) is dict and g["commit"] == commit

    def at_commit() -> bool:
        g = meta()["git"]
        return type(g) is dict and g["commit"] == _git_out(repo, "rev-parse", "HEAD") and g["dirty_tracked"] is False

    return [("the evaluator's meta.json records the frozen PREREG",
             lambda: meta()["prereg_sha256"] == FROZEN_PREREG_SHA256),
            ("that run's replicates export records the frozen PREREG", export),
            ("the evaluator's code_sha256 equals the entry's gates/*.py sha256",
             lambda: type(meta()["code_sha256"]) is dict and meta()["code_sha256"] == GATES_SHA256),
            *code_checks(repo),
            (RECORDED_COMMIT, recorded),
            (AT_COMMIT, at_commit)]


def cmd_post_eval(a, made: list[Path]) -> int:
    if a.commit is None or not COMMIT_RE.fullmatch(a.commit):  # before anything is vetted, made or computed
        raise Refusal("post-eval needs --commit, pre-eval's 40-hex commit line; nothing ran")
    eval_out = Path(a.eval_out) if a.eval_out else REPO / "results" / "gates" / EVAL_RUN_ID
    rep = Path(a.replicates_dir) if a.replicates_dir else REPO / "results" / "raw" / "gates-eval" / EVAL_RUN_ID
    err, = private_files([(a.err, False)], inputs=[eval_out / "meta.json", rep / "replicates.json"], made=made)
    results = [(line, _truth(fn, err, f"{line}: "))
               for line, fn in post_eval_checks(eval_out, rep, REPO, commit=a.commit)]
    ok = all(v for _, v in results)
    _drop_if_empty(err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"post-eval: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# evaluate ---------------------------------------------------------------------------------------------------------
def run_child(cmd: Sequence[str], status_dir: Path, *, cwd: Path | None = None) -> tuple[int, bool]:
    """Run ``cmd`` (a list built from constants) in ``cwd`` (``REPO``): DIR/started just before it starts; stdin from
    the null device; its stdout and stderr to DIR/stdout.txt and DIR/stderr.txt (bytes, never read here); then
    DIR/status.json written atomically with only its exit code and whether stderr is empty. Returns both. Raises
    ``Refusal`` when the child cannot be started (DIR/started then has no status.json beside it)."""
    d = Path(status_dir)
    with open(d / "stdout.txt", "xb") as out, open(d / "stderr.txt", "xb") as errf:
        with open(d / "started", "x", encoding="utf-8", newline=LF) as f:
            f.write(STARTED)
        try:
            p = subprocess.Popen(list(cmd), cwd=str(cwd or REPO), stdin=subprocess.DEVNULL, stdout=out, stderr=errf)
        except OSError:
            raise Refusal("the evaluator's command could not be started; the status folder holds no status.json") \
                from None
        code = p.wait()
    empty = (d / "stderr.txt").stat().st_size == 0
    tmp = d / "status.json.tmp"
    with open(tmp, "x", encoding="utf-8", newline=LF) as f:
        f.write(json.dumps({"exit_code": int(code), "stderr_empty": bool(empty)}, sort_keys=True) + LF)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, d / "status.json")
    return int(code), bool(empty)


def _holds(fn: Callable[[], bool]) -> bool:
    """Whether ``fn()`` is exactly True, computed under ``_quiet``; any exception makes it False, and nothing of the
    exception is printed or kept (``evaluate`` has no ``--err``)."""
    try:
        with _quiet():
            return fn() is True
    except BaseException:  # noqa: BLE001 - the gates' Refused is a SystemExit; nothing of it may print
        return False


NOT_HEAD = "HEAD is not --commit's commit (or git cannot tell HEAD); nothing ran"
NOT_CLEAN = ("a tracked file differs from HEAD outside results/, or a run input or results/costs.csv breaks the "
             "git-state rule (harness.gitstate); nothing ran")  # section 14's item 3
UNTRACKED_CODE = "untracked importable code is present (harness.gitstate's git_untracked_code); nothing ran"  # item 4


def _head_is(repo: Path, commit: str) -> bool:
    """Whether ``git rev-parse HEAD`` of ``repo`` is ``commit`` (``_holds``: a git failure is False)."""
    return _holds(lambda: _git_out(repo, "rev-parse", "HEAD") == commit)


def confirmatory_guard(repo: Path, commit: str) -> None:
    """``--confirmatory``'s conditions, in order (the module docstring): HEAD of ``repo`` is ``commit``; the pinned
    paths are unmodified with no untracked gates/ file (``_unmodified``); ``harness.gitstate.git_state(repo)``, called
    once, gives ``git_dirty_tracked`` exactly False (section 14's item 3) and then ``git_untracked_code`` exactly
    False (item 4), an exception in it refusing with the first's text; every ``code_checks`` line is true. Raises
    ``Refusal`` (fixed text naming no path, hash or value) at the first that does not hold, before any status folder
    is vetted or made."""
    if not _head_is(repo, commit):
        raise Refusal(NOT_HEAD)
    if not _holds(lambda: _unmodified(repo)):
        raise Refusal("this script, gates/ or a pinned file differs from HEAD, or gates/ holds an untracked file; "
                      "nothing ran")

    def state() -> dict:
        from harness.gitstate import git_state  # this checkout's harness (sys.path), imported only here

        return git_state(repo)

    git = _cached(state)  # one call for both flags: computed under the first _holds, an exception refusing there
    if not _holds(lambda: git()["git_dirty_tracked"] is False):
        raise Refusal(NOT_CLEAN)
    if not _holds(lambda: git()["git_untracked_code"] is False):
        raise Refusal(UNTRACKED_CODE)
    if not _holds(lambda: all(_holds(fn) for _, fn in code_checks(repo))):
        raise Refusal("the code differs from the entry's sha256 (pre-eval's code lines); nothing ran")


def cmd_evaluate(a, made: list[Path]) -> int:
    raw = (REPO / "results" / "raw").resolve()
    if raw not in Path(a.status_dir).resolve().parents:  # item 4: every output under results/raw/
        raise Refusal("--status-dir must be a folder under results/raw/; nothing ran")
    if a.confirmatory:
        if a.run_id is not None:
            raise Refusal("--run-id goes with --dry-run only; nothing ran")
        if a.commit is None or not COMMIT_RE.fullmatch(a.commit):
            raise Refusal("--confirmatory needs --commit, pre-eval's 40-hex commit line; nothing ran")
        confirmatory_guard(REPO, a.commit)  # pre-eval's commit, unmodified and clean, code lines true: or refused
        cmd = CONFIRMATORY
    else:
        if a.commit is not None:
            raise Refusal("--commit goes with --confirmatory only; nothing ran")
        if a.run_id is None or not SAFE_ID.match(a.run_id) or a.run_id.lower() == EVAL_RUN_ID:
            raise Refusal("--dry-run needs a --run-id of letters, digits, '.', '_' and '-' that is not m2-eval-scm; "
                          "nothing ran")
        dry = REPO / "results" / "raw" / "gates-dry"
        if not ignored(dry, folder=True):
            raise Refusal("results/raw/gates-dry/ is not gitignored; nothing ran")
        if (dry / a.run_id).exists():
            raise Refusal("that dry-run id has been used; nothing ran")
        cmd = dry_run_command(a.run_id)
    if shutil.which(cmd[0]) is None:
        raise Refusal("the command's program cannot be found; nothing ran")
    status, = private_files([(a.status_dir, True)], made=made)
    code, empty = run_child(cmd, status)
    return 0 if code == 0 and empty else 1


# the command line -------------------------------------------------------------------------------------------------
COMMANDS = {"b1": cmd_b1, "step1": cmd_step1, "loop-states": cmd_loop_states, "pre-eval": cmd_pre_eval,
            "post-eval": cmd_post_eval, "evaluate": cmd_evaluate}


class _Parser(argparse.ArgumentParser):
    """argparse with its usage errors as one fixed line: its own messages can echo a typed path or value (an
    unrecognised argument, a value given to a flag). Its subparsers are of this class too."""

    def error(self, message: str):
        sys.stderr.write(f"refused: the command line is not this script's form (no argument is echoed); nothing "
                         f"ran{LF}")
        raise SystemExit(2)


def parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="b1_check.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("b1", help="B1's check: prints 'B1: pass' or 'B1: fail'")
    b.add_argument("--result", action="append", type=Path, required=True, help="a result file (repeatable)")
    b.add_argument("--err", type=Path, required=True, help="where a failure's text goes, in a gitignored folder")
    b.add_argument("--input-run", action="append", default=None, help="the confirmatory run-id list (repeatable)")
    b.add_argument("--design-config", action="append", type=Path, default=None)
    b.add_argument("--raw-root", type=Path, required=True, help="the loops folder itself (results/raw/loops)")
    s = sub.add_parser("step1", help="G2 step 1's checks on decided gate runs (item 1)")
    s.add_argument("--run", action="append", type=Path, help="a gate run folder (repeatable, each with its --gate)")
    s.add_argument("--gate", action="append", help="judge, occam, fresh-seed or train-cv (the i-th --run's)")
    s.add_argument("--err", type=Path, required=True)
    ls_ = sub.add_parser("loop-states", help="each grid loop's state (item 6)")
    ls_.add_argument("--out", type=Path, required=True, help="the per-loop list, in a gitignored folder")
    ls_.add_argument("--err", type=Path, required=True)
    ls_.add_argument("--raw-root", type=Path, required=True, help="the loops folder itself (results/raw/loops)")
    p = sub.add_parser("pre-eval", help="the checks after the merge, before the evaluator")
    p.add_argument("--sums", action="append", type=Path, required=True, help="a sha256sum file (repeatable)")
    p.add_argument("--err", type=Path, required=True)
    p.add_argument("--b1-err", type=Path, required=True)
    q = sub.add_parser("post-eval", help="the checks after the run, before top2 (items 7, 9)")
    q.add_argument("--commit", required=True, help="pre-eval's printed commit (40 hex)")
    q.add_argument("--err", type=Path, required=True)
    q.add_argument("--eval-out", type=Path, default=None, help="default results/gates/m2-eval-scm")
    q.add_argument("--replicates-dir", type=Path, default=None, help="default results/raw/gates-eval/m2-eval-scm")
    e = sub.add_parser("evaluate", help="the evaluator's wrapper (item 4)")
    how = e.add_mutually_exclusive_group(required=True)
    how.add_argument("--confirmatory", action="store_true")
    how.add_argument("--dry-run", action="store_true")
    e.add_argument("--commit", default=None, help="with --confirmatory: pre-eval's printed commit (40 hex)")
    e.add_argument("--run-id", default=None, help="the dry run's throwaway id")
    e.add_argument("--status-dir", type=Path, required=True, help="a new folder, in a gitignored folder")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    made: list[Path] = []
    try:
        _own_folder()
        _own_code()
        return COMMANDS[a.cmd](a, made)
    except Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text may hold what must not print
        reason = "the command stopped on an unexpected error, whose text is not printed"
    # Outside the handlers, so that an error here (an interrupt during the cleanup) carries no context: a chained
    # traceback would print the first error's text.
    try:
        _unmake(made)
    except BaseException:  # noqa: BLE001
        pass
    try:
        sys.stderr.write(f"refused: {reason}{LF}")
    except BaseException:  # noqa: BLE001
        pass
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
