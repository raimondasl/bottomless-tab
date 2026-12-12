r"""G3's held cost-row check (docs/g3-runbook.md section 3, Gap 6; step A9; section 8's K6 line): whether the recorded
spend in this checkout's working ``results/costs.csv``, the held real judge and Occam rows included, fits the approved
$431, M3's $250 and K6's $500, printed as pass or fail only.

    uv run python analysis/g3_cost_check.py --raw-root DIR --err FILE

Run from this checkout's root folder, ``REPO``, and refused otherwise. ``DIR`` is this checkout's loops' raw folder,
results/raw/loops (the runner's raw root, ``budget.RAW_ROOT``), where every paid run's ledger sits (``gates/paid.py``:
"A ledger at ``<loops raw>/<run_id>/ledger.jsonl``"); any other folder refuses.

**The approved texts.**
- Gap 6 (runbook section 3): "**The cost-row check** for the held real judge and Occam rows, whose sum gives the
  accepted-edit count (runbook section 5). It runs on the 285H against its working copy. *By:* step A9."
- A9: "The real judge's and Occam's rows, pilots included, stay in the 285H's working copy, uncommitted ... The 285H
  runs the pass-or-fail check on its working copy (Gap 6) and posts only: whether recorded spend fits the approved $431
  and M3's $250; whether projected MVP spend after descoping stays under $500 (K6); "fits: pass"."
- Section 1, item 7: "In A9 the 285H posts only a pass-or-fail line for the $431, $250 and K6 limits, computed from
  that copy." And: "Committing the cost rows to ``main`` before the go would let any "spend to date" line, either
  machine's spend check or the sol-arm question show the accepted-edit count."
- The M3 runbook, section 5: "Summed, they give the count of accepted edits ... Meanwhile the 285H's guard counts
  them, and each post says only "fits: pass", never a spend."
- PLAN section 14 (``PREREG.md:1232``): "K6 | any time | Projected MVP spend > $500 after descoping | Stop and ask the
  researcher". Runbook section 8: "Before the K6 line, the spend caps are checked: the approved pieces ($431), M3's
  $250 and the MVP's $500."

**What it reads.** ``REPO``/results/costs.csv (the working copy) and its base, ``git cat-file blob
HEAD:results/costs.csv`` in ``REPO``; and, through ``harness.budget.spend_summary`` (the function behind ``python -m
harness.runner budget``'s spend line), every ledger under ``--raw-root``, read-only (``budget.Ledger`` with
``owner=False``: no paid.lock or other file lock, no write, no repair of a torn tail; only the in-process lock each
``Ledger`` object holds for its own reads). Nothing else: no record, no score, no outcome.

**What it computes** (each step a refusal when it does not hold; every computation inside ``b1_check._quiet``).
1. *The working copy and its base* (Claude's choice, from ``harness.gitstate``'s rule: the working copy differs from
   HEAD inside results/ by the held cost rows appended to results/costs.csv): the working copy ends in a line feed (a
   torn last line refuses; ``analysis.m3_budget.parse_costs`` would drop it); HEAD's bytes are a prefix of it; the
   appended part holds a row; and the header is exactly ``harness.llm.COLUMNS``, the cost-row columns its writer
   (``llm.append_rows``, which ``budget.append_rows`` calls) writes, the 24 names CLAUDE.md lists. The whole working
   copy is parsed with ``m3_budget.parse_costs``, the appended part with that header.
2. *The held rows are exactly the real gate runs'* (Claude's choice): every appended row has run id
   ``m3-real-judge-pilot`` or ``m3-real-judge`` with experiment ``gate-judge`` and role (``arm``) ``llm-judge``, or
   ``m3-real-occam-pilot`` or ``m3-real-occam`` with experiment ``gate-occam`` and role ``occam-describer`` or
   ``occam-reproducer`` (``gates.judge.ROLE``, ``gates.occam.ROLES``); milestone ``M3``
   (``gates.common.REAL_SETTINGS``); and all 24 columns (no ragged row). Each of the four run ids has at least one
   appended row ("pilots included").
3. *The cost values* (Claude's choice): every row of the working copy at ``m3_budget.spend(row)`` (``budget.row_spend``,
   the larger of list and billed per row, PLAN section 13), whose value must be a finite number at least 0; a field
   ``row_spend`` cannot read refuses too. Only the row's value is checked, not each field on its own (amendment B): a
   field below 0, for example, passes beside a larger valid one, and the row counts the larger.
4. *The ledgers* (Claude's choice): ``--raw-root`` is this checkout's results/raw/loops, the runner's raw root
   (compared resolved and normcased; so a copy or backup of some run folders, which would leave another run's
   unbatched spend or lost batch unseen, cannot pass), and holds a ledger for each of the four real gate runs (so a
   folder with no ledger read cannot pass), and ``budget.spend_summary(raw_root, "M3", results/costs.csv)`` gives
   unbatched ledger spend exactly 0 and no batch missing from costs.csv (the fields ``harness.runner budget`` prints as
   ``spent_unbatched_ledgers_usd`` and ``batches_missing_from_costs_csv``). Both are every ledger's, whatever the
   milestone argument (``budget.unbatched_spend`` adds every ledger's unbatched calls and lost batches to them, and
   only its milestone figure, which is not read here, filters by the ledger's header), so one call covers every
   milestone.
5. *The limits* (Claude's choice: from the code, refused unless they are the approved texts' values):
   ``llm.APPROVED_USD`` and ``m3_budget.PIECES_BEFORE_4_USD + m3_budget.PIECE4_USD`` are $431, ``budget.MILESTONE_CAPS
   ["M3"]`` is $250 and ``m3_budget.MVP_CAP_USD`` is $500.
6. *The three readings*, each summed with ``math.fsum``: recorded spend over every row; M3's recorded spend over the
   rows of milestone M3 (as ``m3_budget``'s recorded M3 figure); and the projected MVP spend, recorded spend plus
   ``TAGGING_PENDING_USD`` ($33.02, the strategy tagging's pending spend held back in the room: runbook "about $30-33,
   with $33.02 held back in the room"; section 1, item 13, "Its paid run (about $30-33, inside the approved spend)
   comes after the G3 decision").

*Why no descoping term* (Claude's reading). PLAN section 13's descoping steps 1-5 (``m3_budget.DROP_STEPS``) all cut
blocks that have run (M2 is complete, K = 300 is done, M3's four loop blocks are done), so none can lower the
projection, and "after descoping" is the projection itself. The gpt-6.1-sol arm (about $115, "its own spend piece",
asked "only after the go") is not approved and is not counted, nor are phase 2 or the optional arms (PLAN section 13,
"separate approval"). Compute is $0 ("no CPU is rented", ``PREREG.md:1266``). ``m3_budget``'s projection is not
called: it projects M3's blocks from M2's bases as unspent while the recorded rows already hold M3, so it would count
M3 twice; nor is its command, which writes the totals to a summary file.

**The pass rules.** Recorded spend at most $431; M3's recorded spend at most $250; K6 passes unless the projection is
above $500 (Claude's reading: K6 fires on "> $500", so exactly $500 passes). With the tagging at $33.02, K6 can fail
only when recorded spend passes $466.98, so never while the $431 line passes.

**What it prints** (stdout, exactly; Claude's wording of the three approved items, the first split in two):

    recorded spend fits the approved $431: pass|fail
    recorded M3 spend fits M3's $250: pass|fail
    projected MVP spend after descoping stays under $500 (K6): pass|fail
    fits: pass|fail

``fits: pass`` only if all three pass. Never a total, sum, room, margin or difference; no row, session, run or batch
count; no field of a row; no size or sha256 of costs.csv or of a ledger; no exception text. It writes no file but
``--err``.

**Exit codes.** 0 on ``fits: pass``, 1 on ``fits: fail``, 2 when refused. A refusal comes before any line is printed:
one fixed stderr line, ``refused: <reason>``, that names no path and echoes no value (``b1_check._Parser`` for usage
errors). An unexpected error refuses with a fixed line too; only its type name and a fixed stage label go to the
``--err`` file (Claude's choice, stricter than ``b1_check._note``, which writes the text: a ``ValueError`` from
``float()`` echoes the field it failed on).

**The shared house rules** (``analysis/b1_real.py``'s form, ``analysis/b1_check.py``'s helpers unchanged): this
checkout first on ``sys.path``; refused unless the working folder is ``REPO`` (``_own_folder``) and the library
modules it uses come from ``REPO`` (``_own_code``); ``--err`` through ``b1_check.private_files`` (a new file in a
gitignored folder that holds no tracked file, no reserved Windows name, not results/costs.csv), removed at the end if
empty, and everything made removed on a refusal (``b1_check._unmake``).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import math
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))  # this checkout first, before analysis or harness is imported

from analysis import b1_check as b1c  # noqa: E402 - after this checkout is first on sys.path

Refusal = b1c.Refusal
LF = "\n"
COSTS = "results/costs.csv"
MILESTONE = "M3"
# the four real gate runs (the M3 runbook, section 5) and each one's experiment (gates.paid: "gate-<gate>")
GATE_RUNS = {"m3-real-judge-pilot": "gate-judge", "m3-real-judge": "gate-judge",
             "m3-real-occam-pilot": "gate-occam", "m3-real-occam": "gate-occam"}
# each experiment's roles, the rows' arm (gates.judge.ROLE, gates.occam.ROLES; the tests pin both)
ROLES = {"gate-judge": ("llm-judge",), "gate-occam": ("occam-describer", "occam-reproducer")}
# the approved texts' limits: the approved pieces (decisions 2026-11-11, "piece 4 $181 ... $431 in all"), M3's cap and
# the MVP's cap (PLAN section 13)
APPROVED_USD, M3_CAP_USD, MVP_CAP_USD = 431.0, 250.0, 500.0
TAGGING_PENDING_USD = 33.02  # the strategy tagging's pending spend, held back in the room (runbook, "Paid items")
LINES = ("recorded spend fits the approved $431", "recorded M3 spend fits M3's $250",
         "projected MVP spend after descoping stays under $500 (K6)")

TORN = "results/costs.csv is missing or does not end in a line feed (a torn last line); nothing printed"
HEADER = "results/costs.csv's header is not the cost-row columns; nothing printed"
NOT_PREFIX = "HEAD's results/costs.csv is not a prefix of the working copy; nothing printed"
NO_ROW = "the working copy appends no row to HEAD's results/costs.csv; nothing printed"
NOT_GATE_ROW = ("an appended row is not a real judge or Occam row (run id, milestone, experiment, role or columns); "
                "nothing printed")
MISSING_RUN = "one of the four real gate runs has no appended row; nothing printed"
COST = "a row's cost (the larger of list and billed) does not read as a finite non-negative number; nothing printed"
NOT_RAW_ROOT = "--raw-root is not this checkout's results/raw/loops; nothing printed"
NO_LEDGERS ="--raw-root does not hold a ledger for each of the four real gate runs; nothing printed"
LEDGER = "a ledger holds unbatched spend, or a batch missing from costs.csv; nothing printed"
LIMITS = "the code's limits are not the approved $431, $250 and $500; nothing printed"
NOT_HERE = "run it from this checkout's root folder (the commands' paths are relative); nothing ran"
NOT_MINE = ("analysis.b1_check, analysis.m3_budget, harness.budget, harness.llm or bottomless.seeds is not this "
            "checkout's code; nothing ran")
UNEXPECTED = "the command stopped on an unexpected error, whose text is not printed"


class _Stopped(Exception):
    """An exception inside a stage, its type name and the stage's label already in the err file."""


# the shared house rules ------------------------------------------------------------------------------------------
def _own_folder() -> None:
    """Refuses unless the working folder is this checkout's root, ``REPO`` (normcase)."""
    if os.path.normcase(str(Path.cwd().resolve())) != os.path.normcase(str(REPO)):
        raise Refusal(NOT_HERE)


def _own_code() -> None:
    """Refuses unless the library modules this script uses come from this checkout."""
    try:
        with b1c._quiet():
            import bottomless.seeds as seeds
            from analysis import m3_budget
            from harness import budget, llm
        mine = all(Path(m.__file__).resolve().is_relative_to(REPO) for m in (b1c, m3_budget, budget, llm, seeds))
    except BaseException:  # noqa: BLE001 - an import error's text is not printed
        mine = False
    if not mine:
        raise Refusal(NOT_MINE)


def note_type(err: Path, label: str, e: BaseException) -> None:
    """Append ``<label>: <the exception's type name>`` to ``err``: never its text (stricter than ``b1_check._note``).
    The write is guarded, so a failed write leaks nothing."""
    try:
        with open(err, "a", encoding="utf-8", newline=LF) as f:
            f.write(f"{label}: {type(e).__name__}{LF}")
    except BaseException:  # noqa: BLE001 - nothing of a failure may print
        pass


@contextlib.contextmanager
def stage(err: Path, label: str):
    """A computation, quiet (``b1_check._quiet``): a ``Refusal`` passes on; any other exception has its type name and
    ``label`` noted in ``err`` and stops the command (``_Stopped``, no text carried)."""
    try:
        with b1c._quiet():
            yield
    except Refusal:
        raise
    except BaseException as e:  # noqa: BLE001 - nothing of it may print
        note_type(err, label, e)
        raise _Stopped() from None


# the working copy and its base -----------------------------------------------------------------------------------
def _head_blob(repo: Path) -> bytes:
    p = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"HEAD:{COSTS}"], capture_output=True,
                       timeout=120)
    if p.returncode != 0:
        raise RuntimeError("git cat-file did not give HEAD's costs file")
    return p.stdout


def held_part(repo: Path) -> tuple[bytes, bytes]:
    """(the working copy's bytes, the part it appends to HEAD's): refused unless the working copy exists and ends in a
    line feed, HEAD's bytes are its prefix and the appended part holds a non-blank line."""
    path = Path(repo) / COSTS
    if not path.is_file():
        raise Refusal(TORN)
    work = path.read_bytes()
    if not work.endswith(b"\n"):
        raise Refusal(TORN)
    head = _head_blob(Path(repo))
    if not work.startswith(head):
        raise Refusal(NOT_PREFIX)
    appended = work[len(head):]
    if not appended.strip():
        raise Refusal(NO_ROW)
    return work, appended


def header_of(work: bytes) -> list[str]:
    """The working copy's first line as csv fields (a CRLF header keeps its carriage return, so it does not match)."""
    return next(csv.reader([work.split(b"\n", 1)[0].decode("utf-8")]), [])


def held_rows(appended: bytes, columns: Sequence[str]) -> list[dict]:
    """The appended part's rows, read with the cost-row header."""
    return list(csv.DictReader(io.StringIO(appended.decode("utf-8"), newline=""), fieldnames=list(columns)))


def check_held(rows: list[dict]) -> None:
    """Every appended row is a real judge or Occam row of milestone M3, with all its columns; each of the four runs has
    one (the module docstring, step 2)."""
    if not rows:
        raise Refusal(NO_ROW)
    for r in rows:
        exp = GATE_RUNS.get(r.get("run_id"))
        if (exp is None or None in r or any(v is None for v in r.values()) or r.get("milestone") != MILESTONE
                or r.get("experiment") != exp or r.get("arm") not in ROLES[exp]):
            raise Refusal(NOT_GATE_ROW)
    if set(GATE_RUNS) - {r["run_id"] for r in rows}:
        raise Refusal(MISSING_RUN)


# the readings ----------------------------------------------------------------------------------------------------
def row_value(row: dict) -> float:
    """A row's spend, ``m3_budget.spend`` (the larger of list and billed): a finite number at least 0, or refused."""
    from analysis import m3_budget

    try:
        v = m3_budget.spend(row)
        ok = math.isfinite(v) and v >= 0
    except (ValueError, TypeError, OverflowError):
        ok = False
    if not ok:
        raise Refusal(COST)
    return v


def readings(rows: list[dict]) -> tuple[float, float, float]:
    """(recorded spend, M3's recorded spend, the projected MVP spend) over every row (the module docstring, step 6)."""
    vals = [(r.get("milestone"), row_value(r)) for r in rows]
    recorded = math.fsum(v for _, v in vals)
    return recorded, math.fsum(v for m, v in vals if m == MILESTONE), recorded + TAGGING_PENDING_USD


def check_raw_root(raw_root: Path) -> None:
    """``--raw-root`` is this checkout's results/raw/loops (the runner's raw root under ``REPO``, compared resolved and
    normcased), so that a copy holding only some runs' ledgers cannot pass, and it holds a ledger for each of the four
    real gate runs (Claude's choice)."""
    from harness import budget

    root = Path(raw_root)
    loops = REPO / "results" / "raw" / "loops"
    if os.path.normcase(str(root.resolve())) != os.path.normcase(str(loops.resolve())):
        raise Refusal(NOT_RAW_ROOT)
    if not root.is_dir() or not all((root / run / budget.LEDGER).is_file() for run in GATE_RUNS):
        raise Refusal(NO_LEDGERS)


def check_ledgers(raw_root: Path, costs: Path) -> None:
    """``budget.spend_summary``, read-only: no unbatched ledger spend and no batch missing from costs.csv (both every
    ledger's, whatever the milestone)."""
    from harness import budget

    sp = budget.spend_summary(Path(raw_root), MILESTONE, Path(costs))
    if sp.unbatched != 0 or tuple(sp.lost_batches):
        raise Refusal(LEDGER)


def limits_hold() -> bool:
    """The code's limits are the approved texts' values (the module docstring, step 5)."""
    from analysis import m3_budget
    from harness import budget, llm

    return (llm.APPROVED_USD == APPROVED_USD and m3_budget.PIECES_BEFORE_4_USD + m3_budget.PIECE4_USD == APPROVED_USD
            and budget.MILESTONE_CAPS.get(MILESTONE) == M3_CAP_USD and m3_budget.MVP_CAP_USD == MVP_CAP_USD)


def verdicts(recorded: float, recorded_m3: float, projected: float) -> list[bool]:
    """The three pass rules, at the code's limits (checked equal to the approved ones first)."""
    from analysis import m3_budget
    from harness import budget, llm

    return [recorded <= llm.APPROVED_USD, recorded_m3 <= budget.MILESTONE_CAPS[MILESTONE],
            not projected > m3_budget.MVP_CAP_USD]


def _pf(v: bool) -> str:
    return "pass" if v else "fail"


def run(a, made: list[Path]) -> int:
    with b1c._quiet():
        limits = limits_hold()
    if not limits:
        raise Refusal(LIMITS)
    with b1c._quiet():
        check_raw_root(a.raw_root)
    from analysis import m3_budget
    from harness import llm

    costs = REPO / COSTS
    err, = b1c.private_files([(a.err, False)], inputs=[costs], made=made)
    with stage(err, "reading results/costs.csv"):
        work, appended = held_part(REPO)
        if header_of(work) != list(llm.COLUMNS):
            raise Refusal(HEADER)
        rows = m3_budget.parse_costs(work)
        held = held_rows(appended, llm.COLUMNS)
    with stage(err, "the held rows"):
        check_held(held)
    with stage(err, "the cost values"):
        recorded, recorded_m3, projected = readings(rows)
    with stage(err, "the ledgers"):
        check_ledgers(a.raw_root, costs)
    with stage(err, "the pass rules"):
        passes = verdicts(recorded, recorded_m3, projected)
    ok = all(passes)
    b1c._drop_if_empty(err)
    b1c._say([f"{line}: {_pf(v)}" for line, v in zip(LINES, passes)] + [f"fits: {_pf(ok)}"])
    return 0 if ok else 1


# the command line -------------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    ap = b1c._Parser(prog="g3_cost_check.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-root", type=Path, required=True, help="the loops' raw folder (results/raw/loops)")
    ap.add_argument("--err", type=Path, required=True, help="a new file in a gitignored folder")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    made: list[Path] = []
    try:
        _own_folder()
        _own_code()
        return run(a, made)
    except Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text may hold what must not print
        reason = UNEXPECTED
    # outside the handlers, so that an error here carries no context (a chained traceback would print the first's text)
    try:
        b1c._unmake(made)
    except BaseException:  # noqa: BLE001
        pass
    try:
        sys.stderr.write(f"refused: {reason}{LF}")
    except BaseException:  # noqa: BLE001
        pass
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
