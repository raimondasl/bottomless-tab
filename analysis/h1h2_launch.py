"""The H1/H2 run's launcher (the approval page's section 15, item 1, step 2, approved by the researcher on 2026-11-03,
and its section 16, items 2-4, approved later that day):
section 13 item 8's extension of section 11's item 4 form, #158's wrapper of the evaluator (``analysis/b1_check.py``'s
``evaluate``), to the H1/H2 interim runner (``analysis/h1h2.py``)::

    uv run python -m analysis.h1h2_launch interim --commit <40-hex commit> --status-dir DIR
    uv run python -m analysis.h1h2_launch dry-run --commit <40-hex commit> --run-id dry-<id> --status-dir DIR

Each is run from this checkout's root. The 285H runs ``analysis.h1h2 states`` first, in the foreground, and then
launches the run detached, watching it only through ``bottomless.detach.alive()`` and DIR's files (section 11's item
4)::

    uv run python -m bottomless.detach start --name h1h2-interim -- uv run python -m analysis.h1h2_launch interim \\
        --commit <hex> --status-dir results/raw/h1h2-launch/m2-h1h2-interim

It imports #158's ``analysis/b1_check.py`` (``run_child``, ``private_files``, ``Refusal``, ``_unmake``, ``_quiet``,
and for section 16 item 3 ``_own_folder`` and ``REPO``), so it lands after #158 merges.

**The child's command, from constants only** (``interim_command``, ``dry_run_command``). Nothing from the command line
reaches the child but the checked ``--commit`` (interim) or the checked ``--run-id`` (dry-run):

- interim: ``uv run python -m analysis.h1h2 interim --input-run m2-f1-grid --input-run m2-controls --prereg-version
  <analysis.post_freeze.FROZEN_PREREG_SHA256> --run-id m2-h1h2-interim --commit <--commit>``;
- dry-run: ``uv run python -m analysis.h1h2 interim --synthetic --run-id <--run-id>``.

``INTERIM_RUN_ID`` is the real run's id, item 7's ``m2-h1h2-interim``. A rerun after a refusal of the run itself
therefore needs a change here, a new commit and a new pre-run entry, under section 13 item 8's rule for changes after
the top 2; ``states`` and the checks below make that unlikely.

**Checks before the child starts**, in this order. Any that fails refuses (exit 2): one fixed line on stderr,
"refused: ...", that names no path from the command line or the machine, no hash and no value (``STATUS_DIR`` names
only the fixed folder results/raw/h1h2-launch/), with nothing started. It refuses unless:

- four folders are the same (section 16 item 3, before the other checks, the command line's form among them): the
  working folder, this launcher's checkout, and the checkouts that #158's script and the runner module were loaded
  from (``own_checkout``: #158's ``_own_folder``, the working folder against #158's script's checkout, and then the
  other two against that checkout). The ``analysis/`` folder has no ``__init__.py``, so Python merges every
  ``analysis/`` folder on its path, and a launcher started by hand from another folder could otherwise take its checks
  from another copy and start a run that then refuses, using up the run id;
- the command line is this launcher's form (argparse's own text is never printed, and ``--help`` is refused too);
- ``--commit`` is 40 lower-case hex; for dry-run, ``--run-id`` matches the runner's ``RUN_ID_RE`` (the whole id) and
  starts with "dry-";
- DIR is a new folder directly under this checkout's results/raw/h1h2-launch/, for the real run and the dry run alike
  (section 16 item 2; the folder of the example above), so that a slip can name neither the run's own output folder
  (results/raw/h1h2/m2-h1h2-interim, one word from the entry's DIR), which would use up the run id, nor a folder
  inside a loops folder. DIR's resolved parent is compared with results/raw/, resolved, then h1h2-launch, so a link
  made at results/raw/h1h2-launch itself is refused too (Claude's reading of "directly under
  results/raw/h1h2-launch/": under the folder of that name itself, not under a folder that a link of that name points
  to). A link made at results/raw/h1h2 into results/raw/h1h2-launch, which would make the entry's DIR the run's own
  output folder, is not seen;
- HEAD is ``--commit`` and the tree is clean by the runner's own rule, through the function the interim run calls
  (``analysis.h1h2.check_tree``: no tracked edits outside results/, results/costs.csv only appended, and no untracked
  code, by ``harness.gitstate`` with the two configs as run inputs);
- for interim, the run's output folder, results/raw/h1h2/m2-h1h2-interim/ (``analysis.h1h2.OUT_ROOT``), does not
  exist; for dry-run, neither results/raw/h1h2/<id>/ nor results/raw/h1h2-synthetic/<id>/ exists;
- the child's program, ``uv``, can be found;
- DIR is a new folder in a folder git ignores that holds no tracked file (#158's ``private_files``, which then makes
  it, and any missing folder above it, one level at a time).

Claude's reading: the dry run is checked for the commit and the tree too, so that the rehearsal runs the launcher's
real path; the commit is not passed to the dry child (the runner's dry run refuses ``--commit``).

**Priority and the child.** After those checks, and before the child starts, it sets its own process's priority class
to Idle (``set_idle``: kernel32's ``SetPriorityClass`` on the current process with ``IDLE_PRIORITY_CLASS``, read back
with ``GetPriorityClass``), so the child, started next, inherits it, and so does the runner that ``uv run`` starts. If
that fails, or off Windows, it refuses before the child starts. It then calls #158's ``analysis.b1_check.run_child``,
unchanged, on the command and DIR, from this checkout's root: DIR/started just before the child starts; the child's
stdin from the null device and its stdout and stderr to DIR/stdout.txt and DIR/stderr.txt (bytes, never read here);
then DIR/status.json, written atomically, holding only ``{"exit_code": <int>, "stderr_empty": <bool>}``.

**What it prints and writes.** Nothing on stdout, ever; on stderr only a refusal's one line. It exits 0 when the child
exited 0 with an empty stderr, 1 otherwise, and 2 when refused. An unexpected error is "refused: the command stopped on
an unexpected error, whose text is not printed" (exit 2), as in #158's ``main``. A refused or stopped launch removes
what it made while it is empty, the last made first (#158's ``_unmake``). It writes nothing but DIR's files. Run as
``python -m analysis.h1h2_launch``, its stdout and stderr are replaced before the imports, so nothing an import prints
reaches the console.

**After the launch.** The interim run repeats every check of ``states`` (``analysis.h1h2.before_records`` and
``item_d``, one code for both), item D's included, and stops if any of them differs. A launch refused here uses up no
run id: it refuses before the child starts, so the run's output folder is never made.

**Limits** (section 15 item 13). ``harness.gitstate``'s clean-tree rule, which ``check_tree`` applies here and in the
run, counts as code neither a ``.pyc`` file outside ``__pycache__`` nor a ``.pyw`` file that lies outside the code
folders (at the root, or as a root folder's ``__init__``) or that git ignores inside them. Either can stand in for a
module of the same name: at the root, which ``python -m`` searches first, or as a package folder's ``__init__``, which
wins over the module file of that name. A root package folder whose ``__init__`` git ignores (for example one that
``.git/info/exclude`` hides) is unseen too. A hand-made ``__pycache__`` file that matches its source's date and size
cannot be seen by any file-name rule; only ``-X pycache_prefix`` would close that, and it is not proposed. The pre-run
entry's read-only probe checks for the first two before the H1/H2 run's first step.

Nor do that rule and that probe see a program file in the checkout's root folder (section 16 item 4). When ``cmd.exe``
or Python starts a program by name, Windows looks in the current folder before the system path, unless the environment
sets ``NoDefaultCurrentDirectoryInExePath``. A detached run starts from the root, as
``cmd.exe /c "cd /d <checkout> && ... uv run ..."``, in a job that ``bottomless.detach`` starts through WMI. So a file
there named ``uv.exe``, ``uv.bat`` or ``git.exe``, say, would run in place of ``uv`` (the detached command's; a
``uv.exe`` also in place of this launcher's child) or of ``git`` (the tree checks', among others), and a fake ``git``
could make a changed tree look clean. Such a job takes its environment from Windows' stored settings, not from the
launching shell, and neither the 285H nor the N100 stores the variable there, so the job searches the root even when
that shell sets it. ``states``, run in the foreground from the root, looks up ``git`` by name too, and searches the root
only when its shell does not set the variable. The same holds for ``bottomless.detach`` itself, run in the foreground
from the root: it starts ``powershell`` (for ``start`` and ``alive()``, which ``stop`` and ``status`` also call) and
``taskkill`` (for ``stop``) by name. The pre-run entry's second read-only line, right after the probe, checks the root
for such a file before the H1/H2 run's first step; a file placed after the check is not seen.

The checks cover the checkout's own files only, not the ``.venv`` folder inside it, which git ignores. Everything
else is trusted, not checked, for example: the venv (its ``Scripts`` folder, first on ``PATH`` under ``uv run``, and
its packages), uv's Python folder, every folder on ``PATH`` up to and including those that hold ``git``, ``uv``,
``docker`` and ``powershell``, and PowerShell's module folders. A program, script or module placed in any of them
can run in place of the one the code means, whatever ``NoDefaultCurrentDirectoryInExePath`` says, and a package
there can change the code that runs (section 17 item 1).
"""

from __future__ import annotations

import sys

# run as a script: stdout and stderr replaced before the imports (nothing an import prints reaches the console), the
# real stderr kept for the one refusal line, and an import that fails ends in a fixed line, exit 2
if __name__ == "__main__":
    import io as _io
    import os as _os

    _EARLY_STDERR = sys.stderr
    sys.stdout, sys.stderr = _io.StringIO(), _io.StringIO()

    def _early_failure(*_exc):
        _EARLY_STDERR.write("refused: the command stopped on an unexpected error, whose text is not printed\n")
        _EARLY_STDERR.flush()
        _os._exit(2)

    sys.excepthook = _early_failure

import argparse  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

from analysis import b1_check as b1  # noqa: E402  (#158's wrapper)
from analysis import h1h2 as H  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
INTERIM_RUN_ID = "m2-h1h2-interim"  # item 7's id for the real run; a rerun needs a change here (module docstring)
COMMIT_RE = re.compile(r"[0-9a-f]{40}")  # fullmatch: 40 lower-case hex, as git rev-parse HEAD prints it
IDLE_PRIORITY_CLASS = 0x00000040  # kernel32's value

# the fixed refusal lines (each names no path from the command line or the machine, no hash and no value)
FORM = "the command line is not this launcher's form (no argument is echoed); nothing ran"
BAD_COMMIT = "--commit is not 40 lower-case hex; nothing ran"
BAD_DRY_ID = "--run-id is not a dry run's id (the runner's run-id rule, and starting \"dry-\"); nothing ran"
NOT_OWN = ("the working folder and the checkouts of the launcher, #158's script and the runner are not one folder; "
           "nothing ran")
STATUS_DIR = "--status-dir must be a new folder directly under results/raw/h1h2-launch/; nothing ran"
TREE = {"commit": "HEAD is not --commit's commit; nothing ran",
        "dirty-tree": "a tracked file differs from HEAD outside results/, or a run input or results/costs.csv breaks "
                      "the git-state rule (harness.gitstate); nothing ran",
        "untracked-code": "untracked importable code is present (harness.gitstate's git_untracked_code); nothing ran",
        "git": "git could not report the checkout's state; nothing ran"}
RUN_USED = "the run's output folder exists already; nothing ran"
DRY_USED = "that dry-run id has been used; nothing ran"
NO_PROGRAM = "the command's program cannot be found; nothing ran"
NOT_IDLE = "the process priority could not be set to Idle; nothing ran"
NOT_STARTED = "the run's command could not be started; the status folder holds no status.json"
UNEXPECTED = "the command stopped on an unexpected error, whose text is not printed"


def interim_command(commit: str) -> tuple[str, ...]:
    """The real run's command (section 15 item 1): constants, and the checked ``--commit``."""
    return ("uv", "run", "python", "-m", "analysis.h1h2", "interim", "--input-run", "m2-f1-grid", "--input-run",
            "m2-controls", "--prereg-version", pf.FROZEN_PREREG_SHA256, "--run-id", INTERIM_RUN_ID, "--commit", commit)


def dry_run_command(run_id: str) -> tuple[str, ...]:
    """The dry run's command: constants, and the checked ``--run-id`` (no commit: the dry run refuses one)."""
    return ("uv", "run", "python", "-m", "analysis.h1h2", "interim", "--synthetic", "--run-id", run_id)


def _kernel32():
    """kernel32, loaded afresh (so the argument types set here touch no shared ``ctypes.windll`` object)."""
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.argtypes, k.GetCurrentProcess.restype = (), wintypes.HANDLE
    k.SetPriorityClass.argtypes, k.SetPriorityClass.restype = (wintypes.HANDLE, wintypes.DWORD), wintypes.BOOL
    k.GetPriorityClass.argtypes, k.GetPriorityClass.restype = (wintypes.HANDLE,), wintypes.DWORD
    return k


def set_idle() -> None:
    """This process's priority class set to Idle, which the child started after it inherits: ``SetPriorityClass``
    on the current process with ``IDLE_PRIORITY_CLASS``, read back with ``GetPriorityClass``. Refuses if either
    fails, or off Windows."""
    if sys.platform != "win32":
        raise b1.Refusal(NOT_IDLE)
    try:
        k = _kernel32()
        h = k.GetCurrentProcess()
        ok = bool(k.SetPriorityClass(h, IDLE_PRIORITY_CLASS)) and k.GetPriorityClass(h) == IDLE_PRIORITY_CLASS
    except (OSError, AttributeError, TypeError, ValueError):
        ok = False
    if not ok:
        raise b1.Refusal(NOT_IDLE)


def _checkout(module_file: str) -> str:
    """The checkout a module of ``analysis/`` was loaded from (its folder's parent), resolved, normcase."""
    return os.path.normcase(str(Path(module_file).resolve().parent.parent))


def own_checkout() -> None:
    """Section 16 item 3: refuses, with one fixed line, unless the working folder, this launcher's checkout, and the
    checkouts that #158's script and the runner module were loaded from are one folder: #158's ``_own_folder`` (the
    working folder against #158's script's checkout), then the other two against that checkout."""
    try:
        b1._own_folder()
    except b1.Refusal:
        raise b1.Refusal(NOT_OWN) from None
    theirs = os.path.normcase(str(b1.REPO))
    if _checkout(__file__) != theirs or _checkout(H.__file__) != theirs:
        raise b1.Refusal(NOT_OWN)


class _Parser(argparse.ArgumentParser):
    """argparse with no text of its own: any form error, or anything that would exit (``--help`` included), is the
    one fixed refusal, which echoes no argument."""

    def error(self, message):
        raise b1.Refusal(FORM)

    def exit(self, status=0, message=None):
        raise b1.Refusal(FORM)


def _parser() -> _Parser:
    ap = _Parser(prog="analysis.h1h2_launch", allow_abbrev=False, add_help=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    i = sub.add_parser("interim", allow_abbrev=False, add_help=False)
    i.add_argument("--commit", required=True)
    i.add_argument("--status-dir", type=Path, required=True)
    d = sub.add_parser("dry-run", allow_abbrev=False, add_help=False)
    d.add_argument("--commit", required=True)
    d.add_argument("--run-id", required=True)
    d.add_argument("--status-dir", type=Path, required=True)
    return ap


def launch(a, made: list[Path]) -> int:
    """The checks (module docstring), Idle, then the child through #158's ``run_child``; returns 0 when the child
    exited 0 with an empty stderr, else 1, or raises ``Refusal``. ``made`` collects what ``private_files`` made."""
    if not COMMIT_RE.fullmatch(a.commit):
        raise b1.Refusal(BAD_COMMIT)
    if a.cmd == "dry-run" and not (H.RUN_ID_RE.fullmatch(a.run_id) and a.run_id.startswith(H.DRY_PREFIX)):
        raise b1.Refusal(BAD_DRY_ID)
    # section 16 item 2; only results/raw is resolved, so a link made at h1h2-launch makes the resolved parent differ
    # (Claude's reading, module docstring)
    launch_root = (REPO / "results" / "raw").resolve() / "h1h2-launch"
    status_dir = Path(a.status_dir)
    if (os.path.normcase(str(status_dir.resolve().parent)) != os.path.normcase(str(launch_root))
            or os.path.lexists(status_dir)):
        raise b1.Refusal(STATUS_DIR)
    try:
        H.check_tree(a.commit)  # the runner's own rule: HEAD, tracked edits, untracked code
    except H.Refused as e:
        raise b1.Refusal(TREE.get(e.codes[0], UNEXPECTED)) from None
    if a.cmd == "interim":
        if os.path.lexists(Path(H.OUT_ROOT) / INTERIM_RUN_ID):
            raise b1.Refusal(RUN_USED)
        cmd = interim_command(a.commit)
    else:
        if any(os.path.lexists(Path(root) / a.run_id) for root in (H.OUT_ROOT, H.SYNTHETIC_ROOT)):
            raise b1.Refusal(DRY_USED)
        cmd = dry_run_command(a.run_id)
    if shutil.which(cmd[0]) is None:
        raise b1.Refusal(NO_PROGRAM)
    status, = b1.private_files([(a.status_dir, True)], made=made)
    set_idle()
    try:
        code, empty = b1.run_child(cmd, status, cwd=REPO)
    except b1.Refusal:
        raise b1.Refusal(NOT_STARTED) from None
    return 0 if code == 0 and empty else 1


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring): prints nothing but a refusal's one line on stderr; exit 0, 1 or 2."""
    err = globals().get("_EARLY_STDERR") or sys.stderr
    made: list[Path] = []
    try:
        with b1._quiet():
            own_checkout()  # section 16 item 3: before the other checks
            a = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
            return launch(a, made)
    except b1.Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text may hold what must not print
        reason = UNEXPECTED
    # outside the handlers, as in #158's main, so that an error here carries no chained context
    try:
        b1._unmake(made)
    except BaseException:  # noqa: BLE001
        pass
    try:
        err.write(f"refused: {reason}{LF}")
        err.flush()
    except BaseException:  # noqa: BLE001
        pass
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
