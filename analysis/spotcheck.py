"""The spot check of PREREG section 5.3 (freeze list row 89), as the researcher approved it on 2026-11-02 (approval
page section 11, items S1-S3; results/decisions.md, the 2026-11-01 entry, "section 11"), run on the 285H:

    uv run python -m analysis.spotcheck check-kept --prereg-version <sha256>      # prints true or false
    uv run python -m bottomless.pcache build --instances <ids> --set spotcheck [--max-minutes M]   # until done
    uv run python -m analysis.spotcheck run --prereg-version <sha256> [--run-id m2-spotcheck] [--workers 1-3]
        [--max-minutes M]

On the 285H, ``run`` and the cache build start only through ``bottomless.detach start``, as the spot check's
decisions entry gives them ("How the 285H runs it", steps 2-3): the cache build with ``--max-minutes 240``, and
``run`` without ``--max-minutes`` (see "What the masking does not cover"). The Claude desktop app redirects a
session's %LOCALAPPDATA% writes into a private store that detached jobs cannot see (docs/handoff.md), so a ``run``
started from a Claude session would take its CPU slots (LOCAL/slots) outside the detached jobs' pool, and a background
shell can be killed after about 30 minutes. ``check-kept`` takes no slot and uses nothing under LOCAL, so it runs in
the foreground, as step 1 gives it.

**What it checks.** Per instance of the luna F1 grid (``harness/configs/m2-f1-grid.json``, run ``m2-f1-grid``), two
programs: the starter and the final incumbent of the loop ``main-<instance>-d0-n2000-F1-D1-K100-luna-flex`` (the id
format of ``config.LoopSpec.loop_id``). Each program's one model is scored on two input sets: set 1, the draw's own
stream (its V, V', training and 10^6 private inputs, in the stream's permutation), and set 2, the same stream with the
10^6 spot-check inputs (``bottomless.draws``' "spotcheck" set, P from ``bottomless.pcache``) in place of the private
block (same layout, same permutation: the hashes are asserted equal). Each set gets its own stream root under MOUNT
with an opaque name (never the grid's ``MOUNT/s``), deleted at the end. Scores are ``loopscore.score_stream``'s: T the
exact log-loss on a set's private rows and SE its Monte Carlo SE (``risk.mean_and_se``); T_err is held beside it,
outside pass or fail. A program passes when |T2 - T1| <= 3 × sqrt(SE1² + SE2²) and its set-1 T equals the T its
record holds exactly (float64; the starter's also loop.json's ``T_0``). An instance passes when both its programs
pass and its loop's records hold together.

**The programs.** The final incumbent is loop.json's ``final_incumbent``, cross-checked against the last record with
``accepted`` true, the last record's ``incumbent_after`` and the ``parent_attempt``/``incumbent_after`` walk
(``analysis/compute_g1.py``, ``accepted_edits``). Its kept folder, ``MOUNT/a/<opaque run+loop>/<opaque run+loop+a>``
holding exactly ``work/train.py`` and ``model/model.pkl``, is copied (never moved) into a fresh evaluator work folder
per set, the copies re-hashed, and predicted with the container plan the grid used for its recorded full-set T: stage
A at m_n, then stage B (the loop's prefix scoring; chunk 20,000), merged. The starter is fitted once in the sandbox
(``starter.STARTER_CODE`` at its per-draw seed, which must be record 0's), predicted on the full set-1 stream, and its
fitted files are copied into a second work folder for set 2. A final incumbent that is the starter (attempt 0) is
re-fitted exactly so, so both programs always run, and nothing printed or committed says which instances that holds
for. Units are ordered by their opaque id alone (rule 4), never by program or instance, so an instance's stream in
each set stays open until its second unit finishes: up to every instance's at once, on disk under MOUNT, removed at the
end. The host never unpickles a model.

**Output.** stdout: one line per instance, ``<instance>: pass``, ``fail`` or ``incomplete``, and nothing else: no
value, duration, count, attempt index or time. ``check-kept`` prints one line, ``true`` or ``false`` (on a refusal or
an error too: ``false``, with its own exit code and a stderr line saying the false is no answer). Every exception's
full text, a refusal's included, goes to the gitignored error file (``errors.log``; not written into a folder the
repository does not ignore); stderr gets a fixed line: a refusal's names the check from a fixed list (``REFUSALS``),
never its detail (a lock holder's record carries times). Exit codes, both commands: 0 every instance passes (true), 1
not (false), 2 refused, 3 an error.
- Held (gitignored), ``results/raw/spotcheck/<run_id>/``: the run folder of ``gates.common.GateRun`` (meta.json with
  its sessions, units.jsonl, status.json, events.jsonl, the run lock), each unit's float64 per-row losses
  (``arrays/<unit>.npz``), ``values.json`` (a random 128-bit salt, new each session, T1, SE1, T2, SE2, the recorded T,
  T_err, the per-row max differences, unit seconds and CPU totals, and the units that did not finish, with why) with
  its sha256 (``values.json.sha256``), ``check-kept.json`` (why a loop failed the check) and ``errors.log``. Held until
  after the readings, as the gate cost rows are.
- Committed, ``results/spotcheck/<run_id>/``: ``summary.md`` (the status lines, the rule, the false-alarm disclosure,
  what the check does not show) and ``meta.json`` (CLAUDE.md's fields, without any time, duration or CPU total, with
  the held values' sha256; its git commit, tree flags, script sha256 and command are the last session's, since a later
  session resumes the run whatever the script's hash, and the held meta.json names every session's commit, tree flags
  and script sha256), both with LF line endings.

**States.** "fail": a loop that is not found under the run-id list (or under more than one run of the list: a
replacement), whose spec.json is not the config's, whose records do not hold together or whose final incumbent does
not cross-check, a loop not done or held by a live lock, records not scored on every private row, a starter not at
its seed, a kept folder that is missing or not exactly the recorded model and train.py, a pinned field that differs
from the current one, a set-1 T that is not its record's, or a failed test. "incomplete": a unit that did not finish.
A container's own failure (a time-out, an error, invalid output or probabilities) is recorded as a "failed" unit
record and the session goes on with the other units: only that unit's instance is incomplete, and the unit stays
pending (a later session runs it again). Infrastructure after ``MAX_INFRA_RETRIES`` fresh launches, Docker or disk,
the session's time limit or a STOP file end the session (every unit not yet run stays pending). On any failure the
script only reports: stop and ask is the operator's rule; nothing is excluded.

**Safety.** Before any loop record is read: the run id (``runner.RUN_ID_RE``, and no loop run's), the frozen PREREG
(``gates.prereg.require_frozen_prereg``, equal to ``analysis.post_freeze.FROZEN_PREREG_SHA256``; no test-key
exemption), a clean tree (``harness.gitstate.git_state``, fail closed), the machine (``gates.common.running_machine``:
the config's ``h285``), ``gates.common.sandbox_checks(llm_code=True)`` (the pinned image, a current red-team record of
this machine) and a held folder that git ignores, in both commands; ``run`` also checks that git does not ignore the
committed one, that no host path a container sees names the study, a namespace, the user or the run
(``mounts.path_leaks``), and then, reading only the instance cards and the spot-check P caches
(``check_spot_caches``), that every card matches its admission record and every spot-check P cache loads with an
oracle error at most ``loopscore.ORACLE_MAX_ERR``. After the loop records and kept folders are read (the reads
``check-kept`` makes) and before any unit or container, ``run`` refuses unless no live session holds the run and it
was not first started with other params (``gates.common.GateRun.start``). Those reads are read only, and each of
these refusals prints only its fixed line (the lock holder's record goes to the held error file). The kept artifacts,
the grid's streams and the starter caches are read only; a unit's artifact folder is a throwaway one
(``gates.common.artifact_dir``) and every work folder ends with ``keep_artifact=False``. At most 3 workers, each
holding a CPU slot for its containers. This module imports from ``gates/``, ``harness/`` and
``analysis/post_freeze.py`` and edits nothing there.

**What the clean-tree check does not see** (approval page section 15, item 13). ``harness.gitstate``'s clean-tree rule,
which both commands use, counts as code neither a ``.pyc`` file outside ``__pycache__`` nor a ``.pyw`` file that lies
outside the code folders (at the root, or as a root folder's ``__init__``) or that git ignores inside them. On Python
3.12 on Windows, either can stand in for a module of the same name when Python finds it first: at the root, which
``python -m`` searches first (a root ``numpy.pyc`` replaces numpy), or as a package folder's ``__init__``, which wins
over the module file of that name (``gates/scores/__init__.pyc`` replaces ``gates/scores.py``). A package folder at the
root, named like a module the run imports, whose ``__init__`` file git ignores and is not a ``.pyc`` or ``.pyw`` (an
``__init__.py`` in a folder that ``.git/info/exclude`` hides, say) is also unseen. A hand-made ``__pycache__`` file that
matches its source's date and size can be seen by no file-name rule; only ``-X pycache_prefix`` in the launch commands
would close it, and that is not proposed. Step 0 of the spot check's decisions entry runs a read-only probe for the
first two, a stray ``.pyc`` or ``.pyw``; it does not see the other two.

Nor do that rule and that probe see a program file in the checkout's root folder (approval page section 16, item 4).
When ``cmd.exe`` or Python starts a program by name, Windows looks in the current folder before the system path, unless
the environment sets ``NoDefaultCurrentDirectoryInExePath``. ``cmd.exe`` tries each extension in ``PATHEXT``; Python's
own start (``subprocess`` without a shell) adds only ``.exe``. The cache build and ``run`` start from the root, as
``cmd.exe /c "cd /d <checkout> && ... uv run ..."``, each in a job that ``bottomless.detach`` starts through WMI. So a
file there named ``uv.exe`` or ``uv.bat``, say, would run in place of the ``uv`` in that ``cmd.exe`` line, a ``git.exe``
in place of the ``git`` started by name (the clean-tree check's, ``_ignored``'s ``check-ignore`` and ``gates.prereg``'s,
among others), and a ``docker.exe`` in place of ``docker`` (the sandboxes', among others); a fake ``git`` could make a
changed tree look clean. Such a job takes its environment from Windows' stored settings, not from the launching shell,
and neither the 285H nor the N100 stores the variable there, so the job searches the root even when that shell sets it.
``check-kept``, run in the foreground from the root, looks up ``git`` and ``docker`` by name too, and searches the root
only when its shell does not set the variable. The same holds for ``bottomless.detach`` itself, run in the foreground
from the root: it starts ``powershell`` (for ``start`` and ``alive()``, which ``stop`` and ``status`` also call) and
``taskkill`` (for ``stop``) by name. Step 0's second read-only line, right after the probe, checks the root for such a
file; a file placed after the check is not seen.

The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git ignores. Everything
else is trusted, not checked, for example: the venv (its ``Scripts`` folder, first on ``PATH`` under ``uv run``, and
its packages), uv's Python folder, every folder on ``PATH`` up to and including those that hold ``git``, ``uv``,
``docker`` and ``powershell``, and PowerShell's module folders. A program, script or module placed in any of them
can run in place of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package
there can change the code that runs (approval page section 17, item 1).

**Claude's readings** (for the researcher, in the PR): a set-1 T that is not bitwise its record's makes its instance
"fail" (a model that does not reproduce its recorded score cannot vouch for its set-2 score); a kept-folder or pinned
mismatch found by ``run`` is "fail" too; "incomplete" dominates a finished unit's failed test (rule 10's wording: a
known failed test then shows only once the other unit finishes), and a loop-state "fail" dominates both; a container's
own failure leaves its unit pending and the session goes on; "a replacement" is the loop id under more than one run of
the run-id list (with the approved list of one run this never fires; a replacement under a run outside the list is
not looked for, and its abandoned original is not done, so it fails anyway).

**Checks beyond the approved rules** (each a "fail" or "false", or a refusal, for the PR's list): spec.json against
the config's design factors and ``PLAN_FIELDS``; attempt indices 0..N-1; every record naming its run and loop;
loop.json's accepted count against the records'; spec.json's pinned limits and machine factor (``common.unit_limits``,
which ``plan_units`` needs); record 0 and the final incumbent's record "valid", accepted and with a float T_ll; a live
lock on the source run (``run.lock``) as well as the loop's; a record that cannot be read or checked (any shape error)
failing its own instance only; set 2's inputs differing from set 1's (else an error).
``check-kept`` applies ``run``'s refusals (a clean tree, the frozen PREREG, the machine, the sandbox checks with the
image and red-team record), so on the N100 or with Docker down it refuses (exit 2). Both commands also refuse a loop
run's run id and a held folder git does not ignore; ``run`` also refuses a committed folder git ignores, and a
container-visible path that names the study (``mounts.path_leaks``). Held beside rule 8's diff: set 1's predictions
against the record's ``pred.npy`` and the starter cache's (read with ``allow_pickle=False``).

**What the masking does not cover** (apart from its ``--max-minutes`` and last sentences, nothing below reaches stdout,
the summary or the committed meta.json): while a session runs, ``docker ps`` and the slot files show which instances
have a == 0 (that incumbent unit runs a train and two full predicts, an a > 0 one four predicts; only the latter takes
the ``-stages`` slot; an a == 0 unit's id, and so its containers' name tags, can be computed from the committed config
and ``STARTER_CODE``), as do the sets' stream roots under MOUNT (only an a > 0 instance's hold stage folders) and, after
the session too, the held folder's file names (``arrays/<unit>.npz``, one per finished unit, so that a == 0 id
shows); the same machine's loop.json and loop folder (its ``incumbent-a####.npz``) already hold the final incumbent.
With ``--max-minutes``, the committed exit reason "time limit" and which instances finished show roughly how many
units ran, and units of the two kinds take different times. A hard-killed session (no ``finally``) leaves the sets'
roots, ``MOUNT/<opaque run+set>``, with copies of the open draws' streams; no clean-up tool of the harness looks there
(``clean_streams`` reads ``MOUNT/s``, ``remove_orphans`` ``MOUNT/w``): running ``run`` again with the same
``--run-id`` removes them at its end. A normal finish can also leave files there, when another process holds one of
them open: each stream's delete retries for about 4 s, and the root's removal tries once more at the end. Then only
the files still held open are left. A held ``set_root_left`` event records it, and the root check after the job
(approval page section 15, item 12; the decisions entry's step 3) shows it if it is still there then. The exit code,
stdout, stderr and the committed exit reason ("completed") do not show it. The status lines themselves hint weakly: an
a == 0 instance runs one program twice (one test), an a > 0 one adds the kept model's own failure routes and a second
test, so a non-pass line is somewhat more likely for a > 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import stats

from analysis.post_freeze import FROZEN_PREREG_SHA256
from bottomless.seeds import REPO_ROOT, fingerprint
from gates import common
from gates.common import CodeRef, EditDamaged, GatePaused, Refused
from gates.prereg import PREREG_PATH, PreregRefused, require_frozen_prereg
from harness import config, loopscore, mounts, records, runner, sandbox, streams
from harness.config import APPROVED_IMAGE_ID, LoopSpec
from harness.evaluator import MAX_INFRA_RETRIES
from harness.loop import WAIT_REASONS
from harness.seeds import fit_seed
from harness.slots import SlotPool, docker_rm, slots_root
from harness.starter import STARTER_CODE, STARTER_SEED_POLICY

SCRIPT = "analysis/spotcheck.py"
RAW_ROOT = REPO_ROOT / "results" / "raw" / "spotcheck"  # gitignored (results/raw/)
OUT_ROOT = REPO_ROOT / "results" / "spotcheck"  # committed
DEFAULT_RUN_ID = "m2-spotcheck"
MAX_WORKERS = 3
PROGRAMS = ("starter", "incumbent")
SETS = ("set1", "set2")
KEPT_FILES = (("work", "train.py"), ("model", "model.pkl"))
# the spec fields that decide a program's container plan and draw, compared between spec.json and the config
PLAN_FIELDS = ("full_scoring", "prefix_rows", "shadow_R", "epilogue", "machine")
LF = "\n"
EXIT_PASS, EXIT_FAIL, EXIT_REFUSED, EXIT_ERROR = 0, 1, 2, 3  # both commands (check-kept: true, false)


@dataclass(frozen=True)
class SpotSettings:
    """Which loop of each instance, and the rule. The defaults are the approved ones (the luna F1 grid's run and
    config; the confirmatory run-id list of decisions 2026-11-01, item 8, which holds no replacement); the tests name
    their fixture's loops."""
    config: str = "harness/configs/m2-f1-grid.json"  # relative to the repository, or absolute
    run_ids: tuple = ("m2-f1-grid",)
    namespace: str = "main"
    draw: int = 0
    n_val: int = 2000
    arm: str = "F1"
    disclosure: str = "D1"
    K: int = 100
    proposer_label: str = "luna-flex"
    proposer_kinds: tuple = ("llm",)
    proposer_models: tuple | None = common.GRID_MODELS
    machine: str = "h285"
    se_multiple: float = 3.0

    def loop_id(self, instance_id: str) -> str:
        """``config.LoopSpec.loop_id``'s format (harness/config.py)."""
        return (f"{self.namespace}-{instance_id}-d{self.draw}-n{self.n_val}-{self.arm}-{self.disclosure}-K{self.K}"
                f"-{self.proposer_label}")


def false_alarm(n_checks: int, se_multiple: float = 3.0) -> float:
    """The chance of at least one false alarm in ``n_checks`` independent checks with a correct oracle and normal
    errors: 1 − (1 − 2Φ(−k))^n (k = 3, n = 24: 6.3%)."""
    return 1.0 - (1.0 - 2.0 * float(stats.norm.cdf(-float(se_multiple)))) ** int(n_checks)


def within_bound(T1: float, SE1: float, T2: float, SE2: float, se_multiple: float = 3.0) -> bool:
    """The approved test (S3): |T2 − T1| <= k × sqrt(SE1² + SE2²)."""
    return bool(abs(T2 - T1) <= se_multiple * math.sqrt(SE1 ** 2 + SE2 ** 2))


class SpotError(RuntimeError):
    """Something the spot check cannot explain (a copy that differs from its source): recorded, the session stops."""


# what stderr says of a refusal: the check, never its detail (that goes to the held error file)
REFUSALS = {
    "run_id": "the run id is not a valid new spot-check run id",
    "workers": f"--workers must be 1-{MAX_WORKERS}",
    "prereg": "PREREG.md is not the frozen, committed version that --prereg-version names",
    "git": "the tree is not clean, or its git state cannot be read",
    "machine": "this is not the machine the spot check runs on",
    "sandbox": "the sandbox checks did not pass (the pinned image, a current red-team record of this machine)",
    "outputs": "the held folder is not gitignored, or the committed folder is",
    "mount": "a host path a container would see names the study, a namespace, the user or the run",
    "config": "the run config does not load or does not hold the spot check's loops",
    "spot_cache": ("a spot-check P cache does not load, or its oracle error is above the limit: build them with "
                   "uv run python -m bottomless.pcache build --instances <ids> --set spotcheck --max-minutes 20"),
    "lock": "the run is held by a live session",
    "params": "the run was started with other settings or sources; use a new run id",
    "other": "a check refused",
}


class SpotRefused(Refused):
    """A refusal whose ``what`` (a key of ``REFUSALS``) names the check for stderr; its text is the full detail, which
    goes to the held error file only."""

    def __init__(self, what: str, detail: str):
        super().__init__(detail)
        self.what = what


def refusal_line(e: BaseException) -> str:
    return REFUSALS.get(getattr(e, "what", None) or "other", REFUSALS["other"])


class SpotData:
    """``data`` with the spot-check set in place of the private set (``runner.CardData.private`` reads the private
    set only): set 2's draws read ``pcache.load(inst, key, "spotcheck")`` through this."""

    def __init__(self, data, root: Path | None = None):
        from bottomless import pcache

        self.data, self.root = data, Path(root) if root is not None else pcache.ROOT
        self.key, self.layout = data.key, data.layout

    def instance(self, instance_id: str):
        return self.data.instance(instance_id)

    def private(self, inst):
        from bottomless import pcache

        return pcache.load(inst, self.key, "spotcheck", rows=self.layout.priv, root=self.root)


# refusals ---------------------------------------------------------------------------------------------------------
def check_prereg(version: str | None, path: Path = PREREG_PATH) -> str:
    """The frozen PREREG (the hard rule of 2026-10-12, for every key: no test-data exemption here): a committed,
    unchanged, non-draft PREREG.md that ``version`` names, whose sha256 is the frozen one."""
    try:
        sha = require_frozen_prereg(version, path)["prereg_sha256"]
    except PreregRefused as e:
        raise SpotRefused("prereg", f"the spot check reads loop records only under the frozen PREREG: {e}") from None
    if sha != FROZEN_PREREG_SHA256:
        raise SpotRefused("prereg", f"PREREG.md is not the frozen version {FROZEN_PREREG_SHA256[:16]}... (an amended "
                                    f"PREREG needs this script's review first)")
    return sha


def git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        return git_state(REPO_ROOT)
    except GitStateError as e:
        raise SpotRefused("git", f"the git state cannot be read ({e}), so the tree cannot be shown clean") from None


def check_clean(git: dict) -> dict:
    """Both flags false (``gates/paid.py``'s fail-closed idiom: None refuses too)."""
    if git.get("git_dirty_tracked") is not False or git.get("git_untracked_code") is not False:
        raise SpotRefused("git", f"the tree is not clean (changed or untracked code: {git.get('dirty_reasons') or ''} "
                                 f"{git.get('untracked_code') or ''}); commit or remove it first")
    return git


def check_machine(roots, settings: SpotSettings) -> dict:
    try:
        host = common.running_machine(roots)
    except (Refused, runner.RunRefused) as e:
        raise SpotRefused("machine", str(e)) from None
    if host.get("profile") != settings.machine:
        raise SpotRefused("machine", f"the spot check runs on the {settings.machine}, which holds the grid's records "
                                     f"and kept models; this machine is the {host.get('profile')}")
    return host


def check_sandbox(roots) -> dict:
    """``gates.common.sandbox_checks`` for LLM code: the pinned image and the paid-run gate's red-team record."""
    try:
        return common.sandbox_checks(True, roots, fake=False)
    except (Refused, runner.RunRefused) as e:
        raise SpotRefused("sandbox", f"sandbox: {e}") from None


def refusals(prereg_version: str | None, run_id: str, settings: SpotSettings, roots, git: dict | None,
             prereg_path: Path) -> dict:
    """What both commands refuse before they read a loop record, in order."""
    if not runner.RUN_ID_RE.match(run_id):
        raise SpotRefused("run_id", f"run id {run_id!r}: letters, digits, '-', '_' and '.' only (at most 81 "
                                    f"characters)")
    if (Path(roots.raw) / run_id / "loops").exists():
        raise SpotRefused("run_id", f"run id {run_id!r} is a loop run's; use a new one")
    prereg = check_prereg(prereg_version, prereg_path)
    git = check_clean(git if git is not None else git_info())
    host = check_machine(roots, settings)
    return {"prereg_sha256": prereg, "git": git, "host": host, "checks": check_sandbox(roots)}


def _ignored(p: Path) -> int:
    """``git check-ignore``'s exit code for ``p``: 0 ignored, 1 not, else git cannot tell."""
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), "check-ignore", "-q", str(p)], capture_output=True,
                              timeout=60).returncode
    except (OSError, subprocess.SubprocessError):
        return 128


def held_ok(folder: Path) -> bool:
    """``folder`` may hold held files: outside the repository (never committed), or gitignored in it."""
    folder = Path(folder).resolve()
    return REPO_ROOT not in folder.parents or _ignored(folder) == 0


def check_outputs(raw_dir: Path, out_dir: Path | None) -> None:
    """The held folder is gitignored and the committed one is not (``analysis/n100_carryovers.py``'s idiom), for
    folders inside the repository (a folder outside it is never committed)."""
    raw_dir = Path(raw_dir).resolve()
    if not held_ok(raw_dir):
        raise SpotRefused("outputs", f"the held folder {runner.scrub(str(raw_dir))} is not gitignored")
    out_dir = Path(out_dir).resolve() if out_dir is not None else None
    if out_dir is not None and REPO_ROOT in out_dir.parents and _ignored(out_dir / "summary.md") != 1:
        raise SpotRefused("outputs", f"the committed folder {runner.scrub(str(out_dir))} is gitignored (or git cannot "
                                     f"tell)")


def set_roots(roots, run_id: str) -> dict[str, Path]:
    """Each set's own stream root, ``MOUNT/<opaque run+set>/s``: a sibling of the grid's ``s/``, ``w/`` and ``a/``,
    so neither the grid's stream folders nor ``clean_streams`` and ``remove_orphans`` ever meet it."""
    mnt = mounts.mount_root(roots.mount, roots.local)
    return {w: mounts.streams_dir(mnt / mounts.opaque_id(run_id, "spotcheck", w)) for w in SETS}


def check_leaks(roots, run_id: str) -> dict[str, Path]:
    """No root a container is given a folder under names the study, a namespace, the user or the run (B2; the
    red-team's host-side ``mount_paths`` check); returns the sets' roots."""
    try:
        mnt = mounts.mount_root(roots.mount, roots.local)
        sets = set_roots(roots, run_id)
    except mounts.MountError as e:
        raise SpotRefused("mount", f"mount: {e}") from None
    paths = (mnt, mounts.work_root(mnt), mounts.artifacts_root(mnt), *sets.values())
    bad = sorted({w for p in paths for w in mounts.path_leaks(str(p), extra=(run_id,))})
    if bad:
        raise SpotRefused("mount", f"a host path a container would see names {bad} (B2); use a MOUNT whose path names "
                                   f"none")
    return sets


# the loops --------------------------------------------------------------------------------------------------------
def load_loops(settings: SpotSettings) -> tuple[config.RunConfig, list[LoopSpec]]:
    """The config's loop of every instance (one each, by ``settings.loop_id``), in the config's order."""
    path = Path(settings.config)
    path = path if path.is_absolute() else REPO_ROOT / path
    try:
        cfg = config.load_config(path)
    except (OSError, ValueError, config.ConfigError) as e:
        raise SpotRefused("config", f"config {settings.config}: {e}") from None
    if cfg.machine != settings.machine:
        raise SpotRefused("config", f"config {settings.config} is for machine {cfg.machine!r}, not "
                                    f"{settings.machine!r}")
    instances = list(dict.fromkeys(s.instance_id for s in cfg.loops))
    try:
        specs = cfg.select([settings.loop_id(i) for i in instances])
    except config.ConfigError as e:
        raise SpotRefused("config", f"config {settings.config}: {e}") from None
    scope = ((settings.arm,), tuple(settings.proposer_kinds), (settings.disclosure,), (settings.K,),
             settings.proposer_models)
    for s in specs:
        if not common.in_scope(s, *scope):
            raise SpotRefused("config", f"{s.loop_id}: {common.scope_miss(s, *scope)} is not the spot check's")
    return cfg, specs


@dataclass
class LoopState:
    """What one instance's loop records say (read only), and why the instance fails before any unit: problems by kind
    (fixed texts, held, never printed). ``check-kept`` reads the "loop", "kept" and "pinned" kinds."""
    spec: LoopSpec  # the config's
    run_id: str | None = None
    dir: Path | None = None
    ran: LoopSpec | None = None  # the spec.json the loop ran under
    recs: list = field(default_factory=list)
    info: dict = field(default_factory=dict)
    a: int | None = None  # the final incumbent, cross-checked
    kept: Path | None = None
    kept_sha256: dict = field(default_factory=dict)
    executed_text: str | None = None
    starter_seed: int | None = None
    problems: dict = field(default_factory=lambda: {"loop": [], "state": [], "kept": [], "pinned": []})

    @property
    def instance_id(self) -> str:
        return self.spec.instance_id

    @property
    def loop_id(self) -> str:
        return self.spec.loop_id

    def flag(self, kind: str, why: str) -> None:
        self.problems[kind].append(why)

    @property
    def kept_ok(self) -> bool:
        """``check-kept``'s reading: the final incumbent is known, its kept model (if any) is the recorded one, and
        the pinned fields are the current ones."""
        return not (self.problems["loop"] or self.problems["kept"] or self.problems["pinned"])

    @property
    def ok(self) -> bool:
        return not any(self.problems.values())


def final_incumbent(recs: list[dict], info: dict) -> int | None:
    """loop.json's ``final_incumbent`` when it agrees with the last record with ``accepted`` true, the last record's
    ``incumbent_after`` and the walk of ``parent_attempt`` and ``incumbent_after`` from index 0 (each attempt's parent
    is the incumbent before it; its incumbent_after is itself if accepted, else the parent), and loop.json's accepted
    count is the records' (``analysis/compute_g1.py``, ``accepted_edits``); else None."""
    a = info.get("final_incumbent")
    if not recs or not isinstance(a, int) or isinstance(a, bool) or recs[0].get("incumbent_after") != 0:
        return None
    inc, path_ok = 0, True
    for r in recs[1:]:
        after = int(r["a"]) if r.get("accepted") else inc
        if r.get("parent_attempt") != inc or r.get("incumbent_after") != after:
            path_ok = False
        inc = after
    accepted = [int(r["a"]) for r in recs if r.get("accepted")]
    n_acc = sum(1 for r in recs[1:] if r.get("accepted"))
    if not (path_ok and accepted and a == accepted[-1] == recs[-1].get("incumbent_after") == inc
            and info.get("accepted") == n_acc):
        return None
    return a


def _reparse(st: os.stat_result) -> bool:
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _holds_exactly(folder: Path, names: set, dirs: bool = False) -> bool:
    """``folder`` is a real folder holding exactly ``names``, each a real folder (``dirs``) or a regular file: no
    link or reparse point."""
    try:
        st = os.lstat(folder)
        if not stat.S_ISDIR(st.st_mode) or _reparse(st) or set(os.listdir(folder)) != set(names):
            return False
        for n in names:
            s = os.lstat(Path(folder) / n)
            if _reparse(s) or not (stat.S_ISDIR(s.st_mode) if dirs else stat.S_ISREG(s.st_mode)):
                return False
    except OSError:
        return False
    return True


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _live_lock(path: Path) -> bool:
    """A live process holds the lock file (an unreadable one counts as held, as ``records.take_lock`` reads it)."""
    if not os.path.lexists(path):
        return False
    rec = records.lock_holder(path)
    return rec is None or records.holder_alive(rec)


def kept_folder(roots, run_id: str, loop_id: str, a: int) -> Path:
    """Where the loop kept attempt ``a``'s artifact (``Loop.art_root / Loop.art_name(a)``, harness/loop.py)."""
    return (mounts.artifacts_root(mounts.mount_root(roots.mount, roots.local)) / mounts.opaque_id(run_id, loop_id)
            / mounts.opaque_id(run_id, loop_id, f"a{a:04d}"))


def _check_kept(st: LoopState, roots) -> None:
    r = st.recs[st.a]
    want = kept_folder(roots, st.run_id, st.loop_id, st.a)
    p = r.get("artifact_path")
    try:
        same = isinstance(p, str) and bool(p) and Path(p).resolve() == want.resolve()
    except (OSError, ValueError):
        same = False
    if not same:
        st.flag("kept", "the record's artifact_path is not the kept folder")
    if not (_holds_exactly(want, {"work", "model"}, dirs=True)
            and all(_holds_exactly(want / sub, {name}) for sub, name in KEPT_FILES)):
        st.flag("kept", "the kept folder is missing or does not hold exactly work/train.py and model/model.pkl")
        return
    try:
        sha = {name: _sha_file(want / sub / name) for sub, name in KEPT_FILES}
    except OSError:
        st.flag("kept", "the kept files cannot be read")
        return
    st.kept, st.kept_sha256 = want, sha
    if st.kept_sha256["model.pkl"] != r.get("artifact_sha256"):
        st.flag("kept", "model.pkl's sha256 is not the record's artifact_sha256")
    try:
        text = CodeRef(int(r["a"]), r["proposer_kind"], st.dir / r["code_path"], r["executed_sha256"],
                       r.get("fit_seed"), r.get("summary")).executed_text(st.ran.epilogue)
    except (EditDamaged, OSError, KeyError, TypeError, ValueError):
        st.flag("kept", "the executed train.py cannot be rebuilt from the attempt's records")
        return
    st.executed_text = text
    try:
        got = (want / "work" / "train.py").read_bytes()
    except OSError:
        st.flag("kept", "the kept files cannot be read")
        return
    # the sandbox wrote it with Path.write_text (harness/sandbox.py): LF, or CRLF on Windows
    if got not in (text.encode("utf-8"), text.replace("\n", "\r\n").encode("utf-8")):
        st.flag("kept", "work/train.py is not the rebuilt executed train.py")


def _check_pinned(st: LoopState, data) -> None:
    ran = st.ran
    if ran.science_hash != config.science_hash(ran.proposer.kind):
        st.flag("pinned", "the science hash differs from the current one")
    if ran.image_id != APPROVED_IMAGE_ID:
        st.flag("pinned", "the image id is not the approved one")
    if ran.key_fingerprint != fingerprint(data.key):
        st.flag("pinned", "the key fingerprint is not this session's")
    try:
        card = data.instance(ran.instance_id).card_hash()
    except (OSError, ValueError, KeyError, runner.RunRefused):
        card = None
    if card is None or ran.card_hash != card:
        st.flag("pinned", "the card hash differs from the current card")


def inspect_loop(spec: LoopSpec, settings: SpotSettings, roots, data) -> LoopState:
    """Read one loop's spec.json, records and loop.json (only this loop's folder), find its final incumbent and check
    what ``run`` and ``check-kept`` rely on (``LoopState``). A record of an unexpected shape fails this loop only."""
    st = LoopState(spec)
    try:
        _inspect(st, settings, roots, data)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as e:
        st.flag("loop", f"the records cannot be checked ({type(e).__name__})")
    return st


def _inspect(st: LoopState, settings: SpotSettings, roots, data) -> None:
    spec = st.spec
    where = [r for r in settings.run_ids if (Path(roots.raw) / r / "loops" / spec.loop_id).is_dir()]
    if not where:
        st.flag("loop", "not a loop of the run-id list")
        return
    if len(where) > 1:
        st.flag("loop", "a loop of more than one run of the run-id list (a replacement)")
        return
    st.run_id = where[0]
    st.dir = d = Path(roots.raw) / st.run_id / "loops" / spec.loop_id
    try:
        st.ran = LoopSpec.from_json(records.read_json(d / "spec.json"))
        st.recs = sorted(records.read_jsonl(d / "proposals.jsonl"), key=lambda r: r["a"])
        st.info = records.read_json(d / "loop.json")
    except (OSError, ValueError, KeyError, TypeError) as e:  # records.RecordsDamaged is a ValueError
        st.flag("loop", f"the records cannot be read ({type(e).__name__})")
        return
    ran = st.ran
    if (ran.loop_id != spec.loop_id or ran.design_factors() != spec.design_factors()
            or any(getattr(ran, k) != getattr(spec, k) for k in PLAN_FIELDS)):
        st.flag("loop", "spec.json is not the config's loop")
    else:  # the config's machine, so unit_limits' own-machine path, as plan_units calls it
        try:
            common.unit_limits(ran, settings.machine)
        except Refused:
            st.flag("loop", "spec.json does not pin the limits or machine factor its units run under")
    if not st.recs or [r.get("a") for r in st.recs] != list(range(len(st.recs))):
        st.flag("loop", "the attempt indices are not 0..N-1")
        return
    if any(r.get("run_id") != st.run_id or r.get("loop_id") != spec.loop_id for r in st.recs):
        st.flag("loop", "a record names another run or loop")
    st.a = final_incumbent(st.recs, st.info)
    if st.a is None:
        st.flag("loop", "the final incumbent does not cross-check")
        return
    if not st.info.get("done"):
        st.flag("state", "the loop is not done")
    if _live_lock(d / "lock.json") or _live_lock(Path(roots.raw) / st.run_id / "run.lock"):
        st.flag("state", "a live process holds the loop or its run")
    r0 = st.recs[0]
    st.starter_seed = fit_seed(data.key, ran.namespace, ran.instance_id, int(ran.draw), STARTER_SEED_POLICY)
    if (r0.get("proposer_kind") != "starter" or r0.get("executed_sha256") != common.sha256_text(STARTER_CODE)
            or r0.get("fit_seed") != st.starter_seed):
        st.flag("state", "index 0 is not the starter at its per-draw fit seed")
    if any(r.get("status") != "valid" or not r.get("accepted") or r.get("T_rows") != data.layout.priv
           or not isinstance(r.get("T_ll"), float) for r in (r0, st.recs[st.a])):
        st.flag("state", "a program's record is not a valid accepted one scored on every private row")
    if st.a > 0:
        _check_kept(st, roots)
    _check_pinned(st, data)


def check_spot_caches(spot: SpotData, specs: list[LoopSpec]) -> None:
    """Every instance's card matches its admission record (``runner.CardData.instance``) and its spot-check P cache
    loads (``pcache.load``: complete, every chunk's inputs and P hashes) with an oracle error estimate at most
    ``loopscore.ORACLE_MAX_ERR``; refused otherwise, before any loop record is read (``run`` calls it before
    ``inspect_loop``) and so before any unit. No value is shown. The card and the cache are read in one call, so a card
    file that is missing or does not load (an ``OSError``, ``ValueError``, ``KeyError`` or ``TypeError``) is refused
    with the P cache's fixed line (``spot_cache``); a card that loads but does not match its admission record is
    ``runner.RunRefused``'s refusal (``other``)."""
    from bottomless import pcache

    for s in specs:
        try:
            _, _, err = spot.private(spot.instance(s.instance_id))
        except (pcache.CacheError, OSError, ValueError, KeyError, TypeError) as e:  # a damaged manifest included
            raise SpotRefused("spot_cache", f"{s.instance_id}: the spot-check P cache does not load "
                                            f"({type(e).__name__}); build it: uv run python -m bottomless.pcache build "
                                            f"--instances {s.instance_id} --set spotcheck --max-minutes 20") from None
        if not err <= loopscore.ORACLE_MAX_ERR:
            raise SpotRefused("spot_cache", f"{s.instance_id}: the spot-check P cache's oracle error estimate is above "
                                            f"{loopscore.ORACLE_MAX_ERR:g}")


# units ------------------------------------------------------------------------------------------------------------
@dataclass(eq=False)
class Unit:
    id: str  # opaque (common.short_id)
    program: str  # "starter" or "incumbent"
    a: int  # the attempt it scores; 0: the starter, re-fitted
    st: LoopState
    lim: common.UnitLimits  # the source spec's own limits on its machine (common.unit_limits)


def plan_units(states: list[LoopState], machine: str) -> list[Unit]:
    """Two units per instance whose loop holds together: the starter and the final incumbent (the starter again,
    re-fitted, when the final incumbent is attempt 0)."""
    out = []
    for st in states:
        if not st.ok:
            continue
        lim = common.unit_limits(st.ran, machine)
        for program in PROGRAMS:
            a = 0 if program == "starter" else int(st.a)
            what = st.kept_sha256["model.pkl"] if a > 0 else common.sha256_text(STARTER_CODE)
            out.append(Unit(common.short_id("spotcheck", st.run_id, st.loop_id, program, a, what, lim.id), program, a,
                            st, lim))
    return out


def job_label(unit_id: str, which: str) -> str:
    """A unit's job label on one set (its work folder's owner.json and its containers' names hold its hash)."""
    return f"spot-{unit_id[:12]}-{which}"


def plan_m(spec: LoopSpec, layout: streams.StreamLayout) -> int | None:
    """Stage A's private rows in the loop's plan (harness/loop.py: m_n under prefix scoring, None under full)."""
    return None if spec.full_scoring == "all" else layout.m_n(spec.prefix_rows, spec.shadow_R, spec.n_val)


class _Infra(Exception):
    def __init__(self, r):
        super().__init__(f"{r.op}: {r.kind}")
        self.result = r


class _Failed(Exception):
    """A container's own failure (time-out, error, invalid output): the unit did not finish."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def _check(r, acc: dict):
    acc["cpu"] += float(r.seconds or 0.0)
    acc["containers"].append({"op": r.op, "status": r.status, "seconds": r.seconds})
    if r.status == "infra":
        raise _Infra(r)
    if r.status != "ok":
        raise _Failed(str(r.kind or r.op))
    return r


class Session:
    """One ``run`` session's units on the worker threads: the evaluator, the CPU slots and each set's draws."""

    def __init__(self, gr: common.GateRun, ev, slots, d1: common.Draws, d2: common.Draws, roots, todo: list[Unit],
                 se_multiple: float):
        self.gr, self.ev, self.slots, self.d1, self.d2, self.roots = gr, ev, slots, d1, d2, roots
        self.se_multiple = se_multiple
        self.left = Counter(u.st.instance_id for u in todo)
        self._lock = threading.Lock()

    def _job(self, u: Unit, which: str, ctx, code: str, seed: int):
        art = common.artifact_dir(self.roots.local, self.roots.mount, self.gr.run_id, f"{u.id}-{which}")
        return common.make_job(job_label(u.id, which), seed, code, ctx, u.lim, art)  # a throwaway artifact folder

    def _predict(self, h, ctx, m: int | None, acc: dict) -> np.ndarray:
        if m is None:
            return _check(self.ev.predict(h, "full", None), acc).pred
        pa = _check(self.ev.predict(h, "A", m), acc).pred
        pb = _check(self.ev.predict(h, "B", m), acc).pred
        pos_a, pos_b = ctx.stream.positions(m)
        return streams.merge_stages(pa, pos_a, pb, pos_b)

    def _kept(self, u: Unit, ctxs, m: int | None, slot, acc: dict) -> list[np.ndarray]:
        """The kept model on each set: its files copied into a fresh work folder, re-hashed, predicted, the folder
        removed."""
        st, out = u.st, []
        for which, ctx in zip(SETS, ctxs):
            h = self.ev.begin(self._job(u, which, ctx, st.executed_text, int(st.recs[u.a].get("fit_seed") or 0)),
                              slot)
            try:
                for sub, name in KEPT_FILES:
                    shutil.copyfile(st.kept / sub / name, h.root / sub / name)
                    if _sha_file(h.root / sub / name) != st.kept_sha256[name]:
                        raise SpotError("a copy of the kept model differs from the kept file")
                out.append(self._predict(h, ctx, m, acc))
            finally:
                self.ev.end(h, keep_artifact=False)
        return out

    def _refit(self, u: Unit, ctxs, slot, acc: dict) -> list[np.ndarray]:
        """The starter fitted once on set 1's training rows and predicted on set 1's full stream; its fitted files
        copied into a second work folder and predicted on set 2's."""
        seed = int(u.st.starter_seed)
        h1 = self.ev.begin(self._job(u, SETS[0], ctxs[0], STARTER_CODE, seed), slot)
        try:
            _check(self.ev.fit(h1), acc)
            F1 = _check(self.ev.predict(h1, "full", None), acc).pred
            h2 = self.ev.begin(self._job(u, SETS[1], ctxs[1], STARTER_CODE, seed), slot)
            try:
                for sub, name in KEPT_FILES:
                    shutil.copyfile(h1.root / sub / name, h2.root / sub / name)
                F2 = _check(self.ev.predict(h2, "full", None), acc).pred
            finally:
                self.ev.end(h2, keep_artifact=False)
        finally:
            self.ev.end(h1, keep_artifact=False)
        return [F1, F2]

    def _retried(self, fn, u: Unit):
        """``fn`` under the loop's infrastructure rule (as ``gates.common.evaluate``): a Docker or host condition is
        retried with fresh launches up to ``MAX_INFRA_RETRIES`` times, then the session pauses; ``docker_down`` and
        ``disk_low`` pause it at once."""
        retries = 0
        while True:
            try:
                return fn(), retries
            except _Infra as e:
                r = e.result
                self.gr.event({"event": "infra", "unit": u.id, "op": r.op, "kind": r.kind,
                               "detail": str(r.detail)[:300]})
                if r.kind in WAIT_REASONS:
                    raise GatePaused(WAIT_REASONS[r.kind], str(e)) from None
                retries += 1
                if retries > MAX_INFRA_RETRIES:
                    raise GatePaused("infrastructure", str(e)) from None

    def work(self, u: Unit) -> dict:
        """One unit: its "ok" record, or a "failed" one when a container of its own failed (the unit did not finish
        and stays pending; the session goes on). Infrastructure and waits pause the session (``GatePaused``)."""
        t0 = time.perf_counter()
        st, spec = u.st, u.st.ran
        ctxs = [self.d1.get(spec), self.d2.get(spec)]  # before the unit's slot: each takes one itself
        if streams.perm_hash(ctxs[0].stream.perm) != streams.perm_hash(ctxs[1].stream.perm):
            raise SpotError(f"{st.loop_id}: the two sets' streams have different permutations")
        if ctxs[0].dd.inputs_sha256 == ctxs[1].dd.inputs_sha256:
            raise SpotError(f"{st.loop_id}: set 2's inputs are set 1's")
        m = plan_m(spec, ctxs[0].dd.layout)
        if u.a > 0:
            for d, ctx in zip((self.d1, self.d2), ctxs):
                d.stage(ctx, m)
        acc: dict = {"cpu": 0.0, "containers": []}
        with self.slots.acquire(holder=f"spot-{self.gr.run_id}/{u.id[:12]}") as slot:
            try:  # the record too is built inside the slot: its host work holds one (as the loop's scoring does)
                F, retries = self._retried(lambda: self._refit(u, ctxs, slot, acc) if u.a == 0
                                           else self._kept(u, ctxs, m, slot, acc), u)
                sc = [loopscore.score_stream(f, c.dd.layout, c.stream.perm, c.dd.scoring, int(spec.n_val))
                      for f, c in zip(F, ctxs)]
            except (_Failed, loopscore.ScoreFailure) as e:
                rec = self._failure(u, e.kind, acc, slot.wait_seconds, time.perf_counter() - t0)
            else:
                rec = self._record(u, F, sc, ctxs, acc, retries, slot.wait_seconds, time.perf_counter() - t0)
        self._finished(u)
        return rec

    def _failure(self, u: Unit, kind: str, acc: dict, wait: float, seconds: float) -> dict:
        """A unit that did not finish (a container's own failure): held, and run again by a later session."""
        st = u.st
        return {"unit": u.id, "status": "failed", "failure_kind": kind, "instance_id": st.instance_id,
                "loop_id": st.loop_id, "source_run": st.run_id, "program": u.program, "a": u.a,
                "unit_seconds": round(seconds, 3), "container_seconds": acc["containers"],
                "cpu_seconds": round(acc["cpu"], 3), "slot_wait_seconds": round(wait, 3), **u.lim.record()}

    def _record(self, u: Unit, F, sc, ctxs, acc: dict, retries: int, wait: float, seconds: float) -> dict:
        st = u.st
        f1, f2 = sc[0].fields, sc[1].fields
        T1, SE1, T2, SE2 = f1["T_ll"], f1["T_ll_se"], f2["T_ll"], f2["T_ll_se"]
        rec_a = st.recs[u.a]
        set1_equal = bool(T1 == rec_a["T_ll"] and (u.a > 0 or T1 == st.info.get("T_0")))
        passed_test = within_bound(T1, SE1, T2, SE2, self.se_multiple)
        path = self.gr.dir / "arrays" / f"{u.id}.npz"
        rows = {f"t_ll_{w}": np.ascontiguousarray(s.rows["t_ll"], dtype=np.float64) for w, s in zip(SETS, sc)}
        records.write_atomic(path, lambda f: np.savez(f, **rows), self.gr.tmp)
        return {"unit": u.id, "status": "ok", "instance_id": st.instance_id, "loop_id": st.loop_id,
                "source_run": st.run_id, "program": u.program, "a": u.a,
                "T1": T1, "SE1": SE1, "T2": T2, "SE2": SE2, "T_err1": f1["T_err"], "T_err_se1": f1["T_err_se"],
                "T_err2": f2["T_err"], "T_err_se2": f2["T_err_se"], "T_rows1": f1["T_rows"], "T_rows2": f2["T_rows"],
                "recorded_T_ll": rec_a["T_ll"], "recorded_T_ll_se": rec_a.get("T_ll_se"), "T_0": st.info.get("T_0"),
                "set1_equal": set1_equal, "dT": T2 - T1,
                "bound": self.se_multiple * math.sqrt(SE1 ** 2 + SE2 ** 2), "test_pass": passed_test,
                "pass": bool(set1_equal and passed_test), **self._held_diffs(u, sc[0], F[0], ctxs[0]),
                "unit_seconds": round(seconds, 3), "container_seconds": acc["containers"],
                "cpu_seconds": round(acc["cpu"], 3), "launch_retries": retries, "slot_wait_seconds": round(wait, 3),
                **u.lim.record(), "arrays": path.relative_to(self.gr.dir).as_posix()}

    def _held_diffs(self, u: Unit, sc1, F1: np.ndarray, ctx1) -> dict:
        """Held beside the exact check: set 1's per-row losses against the kept ``incumbent-a####.npz`` (float64;
        it exists for the final incumbent only), the incumbent's set-1 predictions against the record's stored
        ``pred.npy`` (original row order) and the starter's against its cache's (stream order)."""
        out = {"t_ll_max_abs_diff_incumbent_npz": None, "pred_max_abs_diff_record": None,
               "pred_max_abs_diff_starter_cache": None}
        st = u.st
        try:
            npz = st.dir / f"incumbent-a{u.a:04d}.npz"
            if npz.is_file():
                t = np.asarray(records.read_arrays(npz)["t_ll"], dtype=np.float64)
                if t.shape == sc1.rows["t_ll"].shape:
                    out["t_ll_max_abs_diff_incumbent_npz"] = float(np.max(np.abs(sc1.rows["t_ll"] - t)))
            pp = st.recs[u.a].get("pred_path")
            if u.a > 0 and isinstance(pp, str) and pp and (st.dir / pp).resolve().is_relative_to(st.dir.resolve()):
                if (st.dir / pp).is_file():
                    pred = np.load(st.dir / pp, allow_pickle=False)
                    F = streams.unpermute(F1, ctx1.stream.perm)
                    if pred.shape == F.shape:
                        out["pred_max_abs_diff_record"] = float(np.max(np.abs(F - pred)))
            name = st.info.get("starter_cache")
            if u.a == 0 and isinstance(name, str) and name and Path(name).name == name:
                d = Path(self.roots.raw) / "draws" / name
                meta = records.read_json(d / "starter.json")
                if (meta.get("perm_sha256") == streams.perm_hash(ctx1.stream.perm)
                        and _sha_file(d / "pred.npy") == meta.get("pred_sha256")):
                    pred = np.load(d / "pred.npy", allow_pickle=False)
                    if pred.shape == F1.shape:
                        out["pred_max_abs_diff_starter_cache"] = float(np.max(np.abs(F1 - pred)))
        except (OSError, ValueError, KeyError):
            pass
        return out

    def _finished(self, u: Unit) -> None:
        """Release an instance's two streams once both its units have finished in this session."""
        with self._lock:
            self.left[u.st.instance_id] -= 1
            last = self.left[u.st.instance_id] == 0
        if last:
            k = (u.st.ran.namespace, u.st.instance_id, int(u.st.ran.draw))
            for d in (self.d1, self.d2):
                ctx = d.contexts.pop(k, None)
                if ctx is not None:
                    try:
                        streams.release(ctx.stream, d.label, delete=True)
                    except Exception as e:  # noqa: BLE001 - the root is removed at the end anyway
                        self.gr.event({"event": "stream_release_failed", "error": type(e).__name__})


def finished_units(run_dir: Path) -> tuple[dict[str, dict], list[dict]]:
    """The units that finished, by id (a unit's first "ok" record), and every "failed" record (a unit whose own
    container failed: it did not finish, so it stays pending and a later session runs it again)."""
    done, failed = {}, []
    for r in records.read_jsonl(Path(run_dir) / "units.jsonl"):
        if r.get("status") == "ok":
            done.setdefault(r["unit"], r)
        else:
            failed.append(r)
    return done, failed


def statuses(states: list[LoopState], units: list[Unit], finished: dict[str, dict]) -> dict[str, str]:
    """Per instance: "fail" when its loop does not hold together; else "incomplete" when a unit has not finished;
    else "pass" when both units pass, "fail" otherwise (``finished``: "ok" records only)."""
    out = {}
    for st in states:
        if not st.ok:
            out[st.instance_id] = "fail"
            continue
        recs = [finished.get(u.id) for u in units if u.st is st]
        if len(recs) != len(PROGRAMS) or any(r is None for r in recs):
            out[st.instance_id] = "incomplete"
        else:
            out[st.instance_id] = "pass" if all(r.get("pass") for r in recs) else "fail"
    return out


# outputs ----------------------------------------------------------------------------------------------------------
def script_sha256() -> str:
    """The module's sha256 over its bytes with LF line endings (as git stores it)."""
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_values(gr: common.GateRun, states: list[LoopState], units: list[Unit], finished: dict, status: dict,
                 failed: list[dict] = ()) -> str:
    """The held ``values.json`` (every finished unit's values, the units that did not finish and why, and the
    instances' states), its sha256 taken at once."""
    mine = {u.id for u in units}
    every = [*finished.values(), *failed]
    # a fresh 128-bit salt, never the session token and never printed or committed: with no unit finished or failed,
    # the body would hold only public fields and the final incumbents' attempt indices, and the committed sha256
    # would confirm a guess of them
    body = {"run_id": gr.run_id, "salt": secrets.token_hex(16), "statuses": status,
            "instances": {st.instance_id: {"loop_id": st.loop_id, "source_run": st.run_id, "final_incumbent": st.a,
                                           "problems": st.problems} for st in states},
            "units": [finished[i] for i in sorted(finished) if i in mine],
            "failed_units": [r for r in failed if r.get("unit") in mine],
            "unit_seconds_total": round(sum(float(r.get("unit_seconds") or 0.0) for r in every), 3),
            "cpu_seconds_total": round(sum(float(r.get("cpu_seconds") or 0.0) for r in every), 3)}
    text = records.dumps(body, indent=1, sort_keys=True) + LF
    records.write_atomic(gr.dir / "values.json", text, gr.tmp)
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    records.write_atomic(gr.dir / "values.json.sha256", f"{sha}  values.json{LF}", gr.tmp)
    return sha


def _shown_path(p: Path) -> str:
    p = Path(p).resolve()
    return p.relative_to(REPO_ROOT).as_posix() if REPO_ROOT in p.parents else runner.scrub(str(p))


def render_summary(run_id: str, settings: SpotSettings, status: dict[str, str], raw_dir: Path) -> str:
    n = len(PROGRAMS) * len(status)
    p, p1 = false_alarm(n, settings.se_multiple), false_alarm(1, settings.se_multiple)
    k = f"{settings.se_multiple:g}"
    L = [f"# Spot check {run_id}", "",
         f"PREREG section 5.3 (freeze list row 89), by the rules approved on 2026-11-02 (results/decisions.md, "
         f"2026-11-01, section 11, S1-S3). Per instance, the starter and the final incumbent of the loop "
         f"`{settings.loop_id('<instance>')}` (run {', '.join(settings.run_ids)}) are each scored from one model on "
         f"the draw's own private inputs (set 1) and on a second, independent input set of the same size (set 2), in "
         f"the predict sandbox.", "", "## Result", ""]
    L += [f"    {iid}: {s}" for iid, s in status.items()]
    L += ["", "## The rule", "",
          f"- A program passes when |T2 − T1| <= {k} × sqrt(SE1² + SE2²): T is the exact log-loss on a set's "
          f"private rows (the oracle's P in place of labels), SE its Monte Carlo SE (`risk.mean_and_se`). Its set-1 "
          f"T must also equal the T its record holds, exactly (float64). Error rate is computed and held, outside "
          f"pass or fail.",
          "- An instance passes when both its programs pass and its loop's records hold together (found under the "
          "run-id list, done, not held by a live process, its final incumbent cross-checked against its records, "
          "its kept model and train.py the recorded ones, its pinned fields the current ones).",
          "- \"incomplete\": a unit did not finish (a container's time-out, error or invalid output, infrastructure "
          "after the usual retries, a pause or the session's time limit); a later session runs it again.",
          "- A failure triggers an oracle-side investigation, never an exclusion. This script only reports; stop "
          "and ask is the operator's rule.", "", "## False alarms", "",
          f"With a correct oracle, one check fails with probability 2Φ(−{k}) = {p1:.2%}. Across the {n} checks "
          f"here ({len(status)} instances × {len(PROGRAMS)} programs), the chance of at least one false alarm is "
          f"1 − (1 − 2Φ(−{k}))^{n} = {p:.1%}, up to about {round(100 * p)}%, if the checks were independent with "
          f"normal errors; it is higher if the LLM models' per-row log-losses are heavy-tailed.", "",
          "## What this does not show", "",
          "- It cannot catch an oracle error that both sets share (the same instance, the same oracle code): G0's "
          "tests checked the oracle itself.",
          "- It checks two programs per instance, on one draw at one n; it shows nothing directly about other "
          "loops, draws or n values, or about any gate.",
          "- A pass is agreement within Monte Carlo error at this size, not exact agreement.",
          f"- The values, unit times and CPU totals are held (`{_shown_path(raw_dir)}`, gitignored) until after the "
          f"readings; no start or end time is posted.", ""]
    return LF.join(L)


def write_committed(out_dir: Path, *, run_id: str, settings: SpotSettings, cfg, specs: list[LoopSpec], data,
                    status: dict, start: dict, exit_reason: str, values_sha256: str, raw_dir: Path,
                    command: str) -> dict:
    """``summary.md`` and ``meta.json`` (CLAUDE.md's fields, without times, durations or CPU totals: S3)."""
    from harness import prompt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = render_summary(run_id, settings, status, raw_dir)
    (out_dir / "summary.md").write_text(summary, encoding="utf-8", newline=LF)
    cards = {}
    for s in specs:
        try:
            cards[s.instance_id] = data.instance(s.instance_id).card_hash()
        except (OSError, ValueError, KeyError, runner.RunRefused):
            cards[s.instance_id] = None
    s0, git, checks = specs[0], start["git"], start["checks"]
    n = len(PROGRAMS) * len(status)
    meta = {"experiment": "spotcheck", "run_id": run_id, "script": SCRIPT, "script_sha256": script_sha256(),
            "script_sha256_basis": "the script's bytes with LF line endings (as git stores it)", "command": command,
            "git_commit": git.get("git_commit"), "git_dirty": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "prereg_version": start["prereg_sha256"],
            "config": settings.config, "config_sha256": cfg.sha256, "source_runs": list(settings.run_ids),
            "instances": [{"instance_id": iid, "card_hash": cards.get(iid), "status": st}
                          for iid, st in status.items()],
            "loops": [s.loop_id for s in specs], "namespace": s0.namespace, "draw": int(s0.draw),
            "n_val": int(s0.n_val), "arm": s0.arm, "disclosure": s0.disclosure,
            "loop_settings": {"K": s0.K, "history_window": s0.history_window, "accept_precision": s0.accept_precision,
                              "feedback_digits": s0.feedback_digits, "full_scoring": s0.full_scoring,
                              "prefix_rows": s0.prefix_rows, "shadow_R": s0.shadow_R,
                              "fit_seed_policy": s0.fit_seed_policy, "epilogue": s0.epilogue},
            "proposer": {k: getattr(s0.proposer, k) for k in ("label", "kind", "provider", "model",
                                                               "reasoning_effort", "tier")},
            "model_calls": 0, "tokens": 0, "cost_usd": 0.0,
            "evaluator": checks.get("evaluator"), "image_id": checks.get("image_id"),
            "approved_image": APPROVED_IMAGE_ID,
            "redteam": checks.get("redteam"), "machine": common.machine_params(start["host"]),
            "host_packages": config.host_package_versions(), "sandbox_packages": prompt.sandbox_packages(),
            "key_fingerprint": fingerprint(data.key), "draw_cache_hash": config.draw_cache_hash(),
            "settings": common.settings_dict(settings), "settings_sha256": common.settings_hash(settings),
            "rule": {"metric": "log_loss", "se_multiple": settings.se_multiple, "checks": n,
                     "false_alarm_probability": round(false_alarm(n, settings.se_multiple), 4)},
            "exit_reason": exit_reason, "values_sha256": values_sha256,
            "values": f"{_shown_path(raw_dir)}/values.json (held, gitignored)", "raw_log": _shown_path(raw_dir),
            "outputs_sha256": {"summary.md": _sha_file(out_dir / "summary.md")}}
    meta = runner.scrub_all(meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    return meta


def record_error(raw_root: Path, run_id: str, where: str) -> Path | None:
    """The current exception's full text, appended to the held error file (nobody reads it until the researcher
    says); None when it cannot be written, or the folder would be one the repository does not ignore."""
    d = Path(raw_root) / (run_id if runner.RUN_ID_RE.match(run_id) else "invalid-run-id")
    try:
        if not held_ok(d):
            return None
        d.mkdir(parents=True, exist_ok=True)
        path = d / "errors.log"
        with open(path, "a", encoding="utf-8", newline=LF) as f:
            f.write(f"--- {records.utc_now()} {where}{LF}{runner.scrub_keys(traceback.format_exc())}{LF}")
    except OSError:
        return None
    return path


def _held_line(path: Path | None) -> str:
    return "the full text is in the held error file" if path is not None else \
        "the full text could not be held (the held folder is not gitignored, or cannot be written)"


# the commands -----------------------------------------------------------------------------------------------------
def check_kept(prereg_version: str | None, *, run_id: str = DEFAULT_RUN_ID, settings: SpotSettings | None = None,
               roots=None, data=None, git: dict | None = None, prereg_path: Path = PREREG_PATH,
               raw_root: Path = RAW_ROOT) -> bool:
    """True when every instance's final incumbent is known and, when it is not the starter, its kept folder exists at
    the expected path, is the record's ``artifact_path``, holds exactly work/train.py and model/model.pkl, the
    model's sha256 is the record's and train.py is the rebuilt executed text (LF or CRLF); and every loop's pinned
    science hash, image id, key fingerprint and card hash are the current ones. Why a loop fails is held in
    ``check-kept.json``."""
    settings = settings or SpotSettings()
    roots = roots or runner.Roots()
    refusals(prereg_version, run_id, settings, roots, git, prereg_path)
    d = Path(raw_root) / run_id
    check_outputs(d, None)
    data = data if data is not None else runner.CardData()
    _, specs = load_loops(settings)
    states = [inspect_loop(s, settings, roots, data) for s in specs]
    ok = all(st.kept_ok for st in states)
    d.mkdir(parents=True, exist_ok=True)
    records.write_json(d / "check-kept.json", {"run_id": run_id, "true": ok, "loops": {
        st.loop_id: {k: v for k, v in st.problems.items() if k != "state"} for st in states}}, d / "tmp")
    return ok


def run(prereg_version: str | None, *, run_id: str = DEFAULT_RUN_ID, settings: SpotSettings | None = None, roots=None,
        data=None, git: dict | None = None, prereg_path: Path = PREREG_PATH, raw_root: Path = RAW_ROOT,
        out_root: Path = OUT_ROOT, pcache_root: Path | None = None, workers: int = 1,
        max_minutes: float | None = None, command: str = "") -> dict:
    """One session of the spot check (see the module docstring). ``data``: ``runner.CardData`` by default (the
    master key); tests pass the public test key's data, their own roots and a fake docker CLI. Returns the instances'
    statuses, the exit reason, whether an exception ended the session and the held error file it went to."""
    settings = settings or SpotSettings()
    roots = roots or runner.Roots()
    try:
        common.check_workers(workers, MAX_WORKERS, "the spot check")
    except Refused as e:
        raise SpotRefused("workers", str(e)) from None
    start = refusals(prereg_version, run_id, settings, roots, git, prereg_path)
    raw_dir, out_dir = Path(raw_root) / run_id, Path(out_root) / run_id
    check_outputs(raw_dir, out_dir)
    sets = check_leaks(roots, run_id)
    data = data if data is not None else runner.CardData()
    spot = SpotData(data, pcache_root)
    cfg, specs = load_loops(settings)
    check_spot_caches(spot, specs)  # the cards and the spot-check P caches, before any loop record is read
    states = [inspect_loop(s, settings, roots, data) for s in specs]
    host, checks = start["host"], start["checks"]
    units = plan_units(states, host["profile"])
    params = {"settings": common.settings_dict(settings), "config_sha256": cfg.sha256,
              "source_root": str(Path(roots.raw)), "loops": [s.loop_id for s in specs],
              "spot_cache_root": str(spot.root), "machine": common.machine_params(host),
              **common.run_identity(data, checks)}
    gr = common.GateRun(raw_root, run_id, "spotcheck", params, max_minutes=max_minutes)
    token = secrets.token_hex(4)
    try:
        gr.start({"token": token, "git_commit": start["git"].get("git_commit"),
                  "git_dirty_tracked": start["git"].get("git_dirty_tracked"),
                  "git_untracked_code": start["git"].get("git_untracked_code"),
                  "prereg_sha256": start["prereg_sha256"], "code_sha256": script_sha256(),
                  "approved_image": APPROVED_IMAGE_ID, "settings_sha256": common.settings_hash(settings),
                  "units": len(units), "machine_check": host, "workers": workers, **checks})
    except Refused as e:  # its text names the lock holder's record (times): held only
        raise SpotRefused("lock" if _live_lock(gr.lock_path) else "params", str(e)) from None
    d1 = d2 = None
    exit_reason, error, error_log = "error", False, None
    try:
        try:
            done, _ = finished_units(gr.dir)  # a "failed" record leaves its unit pending
            todo = sorted((u for u in units if u.id not in done), key=lambda u: u.id)  # by opaque id alone (rule 4)
            ev = _evaluator(roots, token, gr.event)
            slots = SlotPool(slots_root(roots.local), token=token, runs_dirs=roots.runs_dirs,
                             remove_container=docker_rm, on_event=gr.event)
            label = f"spot-{run_id}"
            d1 = common.Draws(data, slots, label, sets["set1"], label)
            d2 = common.Draws(spot, slots, label, sets["set2"], label)
            session = Session(gr, ev, slots, d1, d2, roots, todo, settings.se_multiple)
            exit_reason = common.run_units(gr, todo, session.work, workers, max_workers=MAX_WORKERS)
        except (Exception, Refused, runner.RunRefused):  # noqa: BLE001 - its full text goes to the held error file
            error_log = record_error(raw_root, run_id, "run")
            exit_reason, error = "error", True
        finally:
            for d in (d1, d2):
                if d is not None:
                    d.release_all(delete=True)
            _remove_set_roots(sets, gr.event)
        finished, failed = finished_units(gr.dir)
        status = statuses(states, units, finished)
        values_sha = write_values(gr, states, units, finished, status, failed)
        write_committed(out_dir, run_id=run_id, settings=settings, cfg=cfg, specs=specs, data=data, status=status,
                        start=start, exit_reason=exit_reason, values_sha256=values_sha, raw_dir=raw_dir,
                        command=command)
    finally:
        gr.finish(exit_reason)
    return {"statuses": status, "exit_reason": exit_reason, "error": error, "error_log": error_log}


def _evaluator(roots, token: str, on_event):
    """The real sandbox evaluator on MOUNT/w, after the start-up clean-up of dead runners' containers and folders
    (``gates/replay.py``'s)."""
    from harness.evaluator import SandboxEvaluator, remove_orphans

    work = mounts.work_root(mounts.mount_root(roots.mount, roots.local))
    remove_orphans(work, on_event=on_event)
    return SandboxEvaluator(token, work, disk_floor_gb=roots.disk_floor_gb, on_event=on_event)


def _remove_set_roots(sets: dict[str, Path], on_event) -> None:
    """Each set's own root (``MOUNT/<opaque run+set>``), whatever its released streams left (their lock files)."""
    for which, root in sets.items():
        top = root.parent
        if os.path.lexists(top) and not sandbox.remove_hard(top):
            on_event({"event": "set_root_left", "set": which})


def main(argv: list[str] | None = None, **kw) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check-kept", "run"):
        p = sub.add_parser(name)
        p.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
        p.add_argument("--run-id", default=DEFAULT_RUN_ID)
        if name == "run":
            p.add_argument("--workers", type=int, default=1, help=f"1-{MAX_WORKERS} worker threads")
            p.add_argument("--max-minutes", type=float, default=None, help="end the session after this long")
    a = ap.parse_args(argv)
    raw_root = Path(kw.get("raw_root") or RAW_ROOT)
    if a.cmd == "check-kept":
        kw = {k: v for k, v in kw.items() if k in ("settings", "roots", "data", "git", "prereg_path", "raw_root")}
        no_answer = "check-kept did not check, so its false is no answer"
        try:
            ok = check_kept(a.prereg_version, run_id=a.run_id, **kw)
        except (Refused, runner.RunRefused) as e:  # stderr names the check only; the full text is held
            held = record_error(raw_root, a.run_id, "check-kept refused")
            sys.stderr.write(f"refused: {refusal_line(e)} ({no_answer}; {_held_line(held)}){LF}")
            sys.stdout.write(f"false{LF}")
            return EXIT_REFUSED
        except Exception:  # noqa: BLE001 - the full text is held; stdout gets the fixed line only
            held = record_error(raw_root, a.run_id, "check-kept")
            sys.stderr.write(f"error: {_held_line(held)} ({no_answer}){LF}")
            sys.stdout.write(f"false{LF}")
            return EXIT_ERROR
        sys.stdout.write(f"{'true' if ok else 'false'}{LF}")
        return EXIT_PASS if ok else EXIT_FAIL
    command = "uv run python -m analysis.spotcheck " + " ".join(argv if argv is not None else sys.argv[1:])
    try:
        res = run(a.prereg_version, run_id=a.run_id, workers=a.workers, max_minutes=a.max_minutes, command=command,
                  **kw)
    except (Refused, runner.RunRefused) as e:  # stderr names the check only; the full text is held
        held = record_error(raw_root, a.run_id, "run refused")
        sys.stderr.write(f"refused: {refusal_line(e)} ({_held_line(held)}){LF}")
        return EXIT_REFUSED
    except Exception:  # noqa: BLE001 - the full text is held; stdout stays empty
        held = record_error(raw_root, a.run_id, "run")
        sys.stderr.write(f"error: {_held_line(held)}{LF}")
        return EXIT_ERROR
    for iid, s in res["statuses"].items():
        sys.stdout.write(f"{iid}: {s}{LF}")
    if res["error"]:
        sys.stderr.write(f"error: {_held_line(res.get('error_log'))}{LF}")
        return EXIT_ERROR
    return EXIT_PASS if all(s == "pass" for s in res["statuses"].values()) else EXIT_FAIL


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        sys.exit(main())
