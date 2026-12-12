r"""M4 readings R29, R47 (B9), the time-out reading and B6-ALL's prefix check (the M4 map's build task "filtered"):
the clock-reading count per arm, fresh-seed replay and training CV read again without the clock-reading edits or
without their time-out edits, and the check that the shared 2,000-replicate all-edits run is a prefix of the
confirmatory SCM evaluation.

    uv run python -m analysis.m4_filtered clock-count --run-id ID --loops-run RUN [--loops-run ...]
        [--raw-root results/raw/loops] [--exploratory] [--out results/clock-count/<id>]
    uv run python -m analysis.m4_filtered b9-prepare --run-id ID [--input-run m2-f1-grid]
        [--copies-root results/raw/gates-eval/m2-eval-scm/inputs] [--raw-root results/raw/loops]
        [--out-dir results/raw/m4/<id>/inputs]
    uv run python -m analysis.m4_filtered timeout-flags --run-id ID --replay-dir fresh_seed=DIR
        --replay-dir train_cv=DIR --out FILE
    uv run python -m analysis.m4_filtered timeout-prepare --run-id ID --flags FILE --flags-sha256 HEX
        [--copies-root results/raw/gates-eval/m2-eval-scm/inputs] [--out-dir results/raw/m4/<id>/inputs]
    uv run python -m analysis.m4_filtered read --kind b9|timeout --run-id ID --all RUN --without RUN
        --without-json FILE [--out results/clock-sensitivity/<id> | results/timeout-sensitivity/<id>]
    uv run python -m analysis.m4_filtered prefix-check --b6 RUN --new RUN

**What each subcommand is** (every statistic is computed by the existing library, imported as it is; this module only
wraps it, writes its outputs and prints fixed lines):
- ``clock-count`` (R29; B8, PREREG.md:1536-1537; section 5.4, PREREG.md:493-498, "a lower bound"): the count per arm and
  machine of ``analysis.post_freeze.clock_count`` on the loop runs named, one seed namespace per call unless
  ``--exploratory`` labels the pooled output exploratory. **Descriptive.**
- ``b9-prepare`` (R47; B9, PREREG.md:1538-1539): B6's four ``results.jsonl`` copies checked against
  ``analysis.b1_check.COPIES_SHA256``; the accepted luna F1 grid edits of done loops (``gates.common.load_edits`` with
  the grid's scope, ``B9_SCOPE``); section 7.4's child-or-parent rule (``post_freeze.clock_edits``); and the filtered
  inputs (``post_freeze.write_without_clock`` on all four copies, so its "every copy used" check holds). It writes
  ``without.json`` beside the ``--out-dir`` folder (gitignored under results/raw/): the function's record, its paths
  written relative to the repository root, plus ``flagged`` (sorted ``[loop_id, a, n, child, parent]`` lists) and that
  list's sha256 (``flagged_sha256``: the sha256 of the list's compact JSON, ``separators=(",", ":")``).
- ``timeout-flags`` (the time-out reading, step 1; analysis/timeout_sensitivity.py, approved 2026-11-01): per replay
  gate, ``timeout_sensitivity.timeout_edits`` on its N100 run folder against B6's copy's sha256; ``--out`` FILE holds,
  per gate, ``flagged`` (sorted ``[loop_id, a, n, kinds, sides]``), ``scanned`` (sorted ``[loop_id, a, n]``),
  ``other_failures``, ``results_sha256`` and ``units_sha256``, with ``timeout_sensitivity.flag_list_sha256`` and the
  module's sha256 beside them (the decisions entry the module's docstring asks for records both before the evaluator
  runs).
- ``timeout-prepare`` (step 3): the flags file checked against ``--flags-sha256``, its tuple-keyed mapping rebuilt and
  its flag list's sha256 recomputed and checked, B6's four copies checked, and
  ``timeout_sensitivity.write_without_timeouts``; ``without.json`` beside ``--out-dir`` as for ``b9-prepare``.
- ``read --kind b9`` (R47) and ``read --kind timeout``: both evaluator runs loaded as one run each
  (``post_freeze.load_evaluation`` on results/gates/<run>/ and results/raw/gates-eval/<run>/, so both need
  ``--replicates``), ``without.json`` read back, and ``post_freeze.clock_sensitivity`` (B9: a pre-specified
  sensitivity analysis, outside Holm and BH) or ``timeout_sensitivity.timeout_sensitivity`` (**exploratory**, not part
  of the pre-registered analysis) with ``copies_sha256`` the four ``results.jsonl`` values of ``COPIES_SHA256`` (not
  the Occam decide's decisions.jsonl, which is no evaluator input). Both check the frozen settings, B = 2,000, the scm
  seed string and the exact input files.
- ``prefix-check`` (B6-ALL; Claude's addition): both exports read with ``gates.evaluate.read_replicates`` against the
  index sha256 their meta.json records; every stratum/gate/metric array of the new export must equal the first B
  entries of B6's (``numpy.array_equal`` with ``equal_nan``; a larger B extends a smaller one, gates/evaluate.py's
  docstring), with the same strata, gates and metrics; and each gate's ``point`` and ``edit_set_sha256`` in the index
  must equal B6's.

**Outputs.** ``clock-count`` and ``read`` write ``summary.json``, ``summary.md`` and ``meta.json`` to ``--out``, which
must not exist; the reading's dict is kept whole under ``count`` or ``reading``. ``b9-prepare`` and
``timeout-prepare`` write ``without.json`` and ``without.meta.json`` beside ``--out-dir``, and the filtered copies in
``--out-dir`` (made as ``<out-dir>.staging`` and renamed once complete; a copy with no row removed is used as it is,
so ``--out-dir`` is not made when nothing is removed); ``timeout-flags`` writes FILE and ``<FILE stem>.meta.json``;
none of these may exist beforehand.
``prefix-check`` writes nothing. Every path written is relative to the repository root, or ``{outside the
repository}/<name>``, so ``analysis/g3_screen.py`` passes. Each meta.json holds the git commit and both dirty flags
(``harness.gitstate.git_state``), PREREG.md's sha256, every input file's path and sha256 (for a loop run, a digest of
its loops' ``spec.json``, ``loop.json`` and ``proposals.jsonl``, whose ``executed_sha256`` pins every train.py the scan
reads), the runs read and their meta.json sha256, this script's and the library's sha256, the command, package
versions and uv.lock's sha256, UTC start and finish, the exit reason and CPU seconds.

**What it prints** (stdout, fixed lines, never an outcome): ``clock-count`` and ``read``: ``wrote <out>``;
``b9-prepare``: ``gate results: <path> sha256 <hex>`` for each of the four ``--gate-results`` files, then ``flagged
list sha256: <hex>`` and ``done``; ``timeout-flags``: ``wrote <FILE> sha256 <hex>``, ``flag_list_sha256: <hex>``,
``timeout_sensitivity.py sha256: <hex>`` and ``done``; ``timeout-prepare``: the four ``gate results`` lines,
``flag_list_sha256: <hex>``, ``timeout_sensitivity.py sha256: <hex>`` (this checkout's module), ``the flags file's
timeout_sensitivity.py sha256: <hex>`` (the module ``timeout-flags`` ran with; the decisions entry compares the two)
and ``done``; ``prefix-check``: ``replicates equal <b6>'s first <B>: true|false`` and
``points and edit sets equal <b6>'s: true|false`` (exit 0 when both are true, 1 otherwise). The ``gate results``
paths are relative to the repository root of the checkout the prepare step ran in (``$M``): an evaluator run from
another checkout (the 626bd5a worktree ``$W``) takes each with the relative path to ``$M`` in front (e.g.
``../<main folder>/results/raw/m4/...``), and an ``--out-dir`` outside the repository prints as ``{outside the
repository}/<name>``, which cannot be passed on, so keep ``--out-dir`` inside the repository. A refusal prints one
stderr line ``refused: <reason>`` (exit 2) with the home path scrubbed and every standalone number masked as ``#``,
since a library refusal can quote an edit count (e.g. B9's "N edits on all, M without, but K removed"); an unexpected
error prints ``error: <type>: <reason>``, masked the same way, with no traceback (exit 3). Nothing is written on a
refusal.

**Claude's readings and choices** (recorded in each summary.json's ``statistics`` and ``notes``):
- the clock count counts every committed attempt of the runs passed, done loops or not, with the done-loops split
  beside it (``clock_count``'s docstring); which runs to count is the caller's: the M4 map's list is Claude's proposal
  (the run list's descriptive loop runs, decisions.md:8634-8638);
- the all-edits run beside B9's and the time-out reading's without runs is the shared 2,000-replicate run named by
  ``--all`` (B9 and the time-out docstring each ask only for "a 2,000-replicate run on the same inputs"; sharing one
  run across readings is Claude's choice);
- the prefix check is Claude's addition; it reads no outcome, only whether two exports agree.

**What it does not show.** The count is a lower bound (names built at run time are missed; a name in a comment or a
string counts). The sensitivity readings condition on a code feature (B9) or on the replays' own outcome (the time-out
reading, exploratory); neither estimates the gates under adequate limits, and neither recomputes any other gate, H3's
best gate, the top-2 rule or H3's Occam statement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from analysis import b1_check
from analysis import post_freeze as pf
from analysis import timeout_sensitivity as ts
from bottomless.seeds import REPO_ROOT
from gates import common
from gates import evaluate as gev

SCRIPT = "analysis/m4_filtered.py"
MODULE = "analysis.m4_filtered"
LF = "\n"
FORMAT = {"clock-count": "bottomless-m4-clock-count-v1", "read": "bottomless-m4-filtered-reading-v1",
          "without": "bottomless-m4-without-v1", "flags": "bottomless-m4-timeout-flags-v1"}

# where things live (read at call time, so a test can point them at its own folders)
RAW_LOOPS = REPO_ROOT / "results" / "raw" / "loops"
COPIES_ROOT = REPO_ROOT / "results" / "raw" / "gates-eval" / "m2-eval-scm" / "inputs"
GATES_ROOT = REPO_ROOT / "results" / "gates"  # gates.evaluate's --out root
REPLICATES_ROOT = REPO_ROOT / "results" / "raw" / "gates-eval"  # gates.evaluate's --replicates-dir root
M4_RAW = REPO_ROOT / "results" / "raw" / "m4"
OUT_ROOT = {"clock-count": REPO_ROOT / "results" / "clock-count",
            "b9": REPO_ROOT / "results" / "clock-sensitivity", "timeout": REPO_ROOT / "results" / "timeout-sensitivity"}

# B6's four results.jsonl copies (analysis/b1_check.py COPIES_SHA256, in the confirmatory command's order); the Occam
# decide's decisions.jsonl is not an evaluator input (b1_check.CONFIRMATORY)
COPY_KEYS = ("m2-judge/results.jsonl", "m2-occam/results.jsonl", "m2-fresh-seed/results.jsonl",
             "m2-train-cv/results.jsonl")
REPLAY_COPY = {"fresh_seed": "m2-fresh-seed/results.jsonl", "train_cv": "m2-train-cv/results.jsonl"}
assert tuple(REPLAY_COPY) == tuple(pf.CLOCK_GATES) == tuple(ts.GATES)
# B9's edits: the accepted F1 edits of done loops of the luna F1 grid (D1, K = 100, gpt-6-luna), as the evaluator
# scores them (gates/common.py GRID_*; gates.evaluate.EvalSettings' defaults)
B9_SCOPE = {"arms": ("F1",), "kinds": ("llm",), "disclosures": common.GRID_DISCLOSURES, "Ks": common.GRID_KS,
            "models": common.GRID_MODELS}
LIBRARY = ("analysis/post_freeze.py", "analysis/timeout_sensitivity.py", "analysis/b1_check.py", "gates/common.py",
           "gates/evaluate.py")

CLOCK_ROLE = "descriptive; B8 (PREREG.md:1537); a lower bound (PREREG.md:496)"
CLOCK_STATISTIC = ("B8 (PREREG.md:1537): per arm (post_freeze.arm_of_spec) and machine (loop_summary.machine_of), "
                   "every committed attempt after index 0 whose record holds code, valid or failed, scanned by section "
                   "7.4's regular expression on its own executed train.py (a host-evaluated control's on its recorded "
                   "train.py); the clock-reading attempts and the attempts scanned, each split valid/failed, overall "
                   "and in done loops only, with the reply failures (no code) and the loops beside them; a lower "
                   "bound (PREREG.md:496)")
CLOCK_NOTES = ("Claude's reading (post_freeze.clock_count): every committed attempt of the runs passed is counted, "
               "done loops or not, since B8 names attempts; the done-loops split gives section 9.5's convention beside "
               "it",
               "the runs counted are the caller's (--loops-run); the M4 map's list is Claude's proposal: the run "
               "list's descriptive runs that are loop runs (decisions.md:8634-8638); whether the gated runs count as "
               "arms is Claude's reading, since B8 says 'per arm' without a run list")
READ_STATISTIC = {
    "b9": ("B9 (PREREG.md:1538-1539): fresh-seed replay's and training CV's own readings from the run without the "
           "clock-reading edits beside their readings on all edits from a 2,000-replicate run on the same inputs, both "
           "at the frozen settings (B = 2,000, the scm seed string), in every stratum, with the evaluator's 95% "
           "intervals, the extra cost and the edits removed per stratum (post_freeze.clock_sensitivity); a "
           "pre-specified sensitivity analysis outside Holm and BH (section 7.4)"),
    "timeout": ("the time-out reading (analysis/timeout_sensitivity.py's docstring, approved 2026-11-01): each replay "
                "gate's readings from the run without its time-out edits beside its readings on all edits from a "
                "2,000-replicate run on the same copies, at B9's settings, in every stratum, with the evaluator's 95% "
                "intervals, the extra cost and the edits removed per stratum (timeout_sensitivity.timeout_sensitivity);"
                " exploratory, not part of the pre-registered analysis"),
}
READ_NOTES = ("the all-edits run is the one named by --all; B9 and the time-out docstring each ask only for 'a "
              "2,000-replicate run on the same inputs', and sharing one all-edits run across readings is Claude's "
              "choice", "no other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed")
READING = {"b9": "R47", "timeout": "TIMEOUT"}


class Refused(pf.Refused):
    """This module refuses its inputs or its output places (Claude stops and asks)."""


# --------------------------------------------------------------------------------------------------------- helpers
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _abs(p) -> Path:
    # no symlink or junction resolution: results/raw may be a link
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def _bases() -> list[Path]:
    out = [_abs(REPO_ROOT)]
    cwd = _abs(os.getcwd())
    try:
        if cwd not in out and cwd.resolve() == Path(REPO_ROOT).resolve():
            out.append(cwd)  # the checkout reached through a link
    except OSError:
        pass
    return out


def shown(p) -> str:
    """A path as outputs and printed lines write it: relative to the repository root (POSIX separators), else
    ``{outside the repository}/<name>``; never absolute."""
    a = _abs(p)
    for base in _bases():
        try:
            return a.relative_to(base).as_posix()
        except ValueError:
            continue
    return "{outside the repository}/" + a.name


def _pathlike(x: str) -> bool:
    return Path(x).is_absolute() or x.startswith(("/", "\\", "~"))


def shown_command(argv: list[str]) -> str:
    """The command as typed, with every absolute argument (the value of an ``--opt=value`` or ``GATE=DIR`` item too)
    written as ``shown`` writes a path."""
    def one(x: str) -> str:
        if _pathlike(x):
            return shown(x)
        if "=" in x:
            opt, val = x.split("=", 1)
            if _pathlike(val):
                return f"{opt}={shown(val)}"
        return x

    return " ".join(["uv run python -m " + MODULE, *(one(x) for x in argv)])


# a standalone number: not inside a word or a dotted name, and allowed a sentence's full stop after it ("removed 12.")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?!\w)(?!\.\d)")


def masked(msg: str) -> str:
    """A refusal's reason as printed: the home path and key values scrubbed (``harness.runner.scrub``) and every
    standalone number masked as ``#`` (a library refusal can quote an edit count)."""
    from harness.runner import scrub

    return _NUMBER.sub("#", scrub(str(msg)))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dump(obj) -> str:
    try:
        return json.dumps(obj, indent=1, allow_nan=False) + LF
    except ValueError:
        raise Refused("an output holds a value JSON cannot hold (NaN or infinity)") from None


def _write(p: Path, text: str) -> str:
    data = text.encode("utf-8")
    Path(p).write_bytes(data)  # LF line ends on every machine
    return _sha(data)


def _read_json(p: Path, what: str) -> dict:
    try:
        d = json.loads(Path(p).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refused(f"{what}: no file {shown(p)}") from None
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{what}: {shown(p)} is not JSON") from None
    if not isinstance(d, dict):
        raise Refused(f"{what}: {shown(p)} is not a JSON object")
    return d


def _check_run_id(x: str, what: str) -> str:
    from harness.runner import RUN_ID_RE

    if not isinstance(x, str) or not RUN_ID_RE.match(x):
        raise Refused(f"{what} {x!r} is not a run id")
    return x


def _new_folder(out: Path, what: str) -> Path:
    out = Path(out)
    if out.exists():
        raise Refused(f"{what} {shown(out)} exists already; give a new one")
    return out


def _new_file(p: Path, what: str) -> Path:
    p = Path(p)
    if p.exists():
        raise Refused(f"{what} {shown(p)} exists already; give a new one")
    return p


def git_fields() -> dict:
    """The commit and both dirty flags (``harness.gitstate.git_state``); None when git cannot answer."""
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None,
                "git_error": type(e).__name__}
    return {k: g[k] for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}


def packages() -> dict:
    """Python's and the numeric packages' versions, with uv.lock's sha256 (CLAUDE.md's Pinning: the environment is
    pinned by uv.lock)."""
    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    lock = REPO_ROOT / "uv.lock"
    out["uv_lock_sha256"] = _sha_file(lock) if lock.is_file() else None
    return out


def scripts_sha256() -> dict:
    return {f: _sha_file(REPO_ROOT / f) for f in (SCRIPT, *LIBRARY)}


def prereg_sha256() -> str | None:
    p = REPO_ROOT / "PREREG.md"
    return _sha_file(p) if p.is_file() else None


def _file_input(p: Path) -> dict:
    return {"path": shown(p), "sha256": _sha_file(p)}


def loop_run_digest(raw_root: Path, run_id: str) -> dict:
    """A loop run's records as an input: the sha256 of the sorted list of (loop folder, sha256 of spec.json, of
    loop.json or None, of proposals.jsonl or None) of every loop folder holding a spec.json. Each record's
    ``executed_sha256`` pins the train.py the scan reads, so this pins the scan's input too."""
    base = Path(raw_root) / run_id / "loops"
    if not base.is_dir():
        raise Refused(f"no raw loop records for run {run_id!r} under {shown(base)}")
    rows = []
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        if not (d / "spec.json").is_file():
            continue
        rows.append([d.name, _sha_file(d / "spec.json"),
                     *(_sha_file(d / f) if (d / f).is_file() else None for f in ("loop.json", "proposals.jsonl"))])
    return {"run_id": run_id, "path": shown(base), "loop_folders": len(rows),
            "records_sha256": _sha(json.dumps(rows, separators=(",", ":")).encode("utf-8"))}


def base_meta(*, experiment: str, reading: str, run_id: str, argv: list[str], started: str, cpu0: float,
              inputs: list[dict], **extra) -> dict:
    return {"experiment": experiment, "reading": reading, "run_id": run_id, "script": SCRIPT,
            "command": shown_command(argv), **git_fields(), "prereg_sha256": prereg_sha256(),
            "inputs": inputs, "scripts_sha256": scripts_sha256(), "packages": packages(), **extra,
            "started_utc": started, "finished_utc": _now(), "exit_reason": "done",
            "cpu_seconds": round(time.process_time() - cpu0, 3), "paid_calls": 0, "tokens": 0, "cost_usd": 0.0,
            "containers": 0}


def write_reading(out: Path, summary: dict, md: str, meta: dict) -> None:
    """summary.json, summary.md and meta.json (with the two summaries' sha256 and its finish time) in ``out``."""
    text = _dump(summary)  # before the folder is made, so a refusal here leaves nothing
    out.mkdir(parents=True, exist_ok=False)
    sj, sm = _write(out / "summary.json", text), _write(out / "summary.md", md)
    meta = {**meta, "finished_utc": _now(), "outputs_sha256": {"summary.json": sj, "summary.md": sm}}
    _write(out / "meta.json", _dump(meta))


def _f(x, d: int = 4) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, (int, float)):
        return f"{x:.{d}f}" if isinstance(x, float) else str(x)
    return str(x)


# ------------------------------------------------------------------------------------------------- B6's copies
def check_copies(copies_root: Path) -> list[tuple[str, Path, str]]:
    """B6's four results.jsonl copies under ``copies_root`` (``COPY_KEYS``), each refused unless its sha256 is
    ``analysis.b1_check.COPIES_SHA256``'s (read at call time)."""
    out = []
    for k in COPY_KEYS:
        p = Path(copies_root) / k
        if not p.is_file():
            raise Refused(f"B6's copy {k} is not under {shown(copies_root)}")
        sha = _sha_file(p)
        if sha != b1_check.COPIES_SHA256[k]:
            raise Refused(f"the copy {k} is not B6's: its sha256 is not analysis.b1_check.COPIES_SHA256's")
        out.append((k, p, sha))
    return out


def copies_sha256() -> list[str]:
    """The four results.jsonl values of ``COPIES_SHA256`` (the ``copies_sha256`` both readings take)."""
    return [b1_check.COPIES_SHA256[k] for k in COPY_KEYS]


def without_record(kind: str, run_id: str, w: dict, copies: dict[str, str], **extra) -> dict:
    """without.json's body: ``write_without_clock``'s or ``write_without_timeouts``' record ``w`` whole, with its
    paths written as ``shown`` writes them, after the kind, the run id, ``extra`` and B6's copies' sha256."""
    return {"format": FORMAT["without"], "kind": kind, "run_id": run_id, **extra, "copies": dict(copies),
            **w, "files": [{**f, "path": shown(f["path"]), "source": shown(f["source"])} for f in w["files"]]}


def _without_places(out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir = _new_folder(Path(out_dir), "the --out-dir folder")
    _new_folder(_stage_of(out_dir), "the --out-dir folder's staging folder")
    wj = _new_file(out_dir.parent / "without.json", "without.json")
    wm = _new_file(out_dir.parent / "without.meta.json", "without.meta.json")
    return out_dir, wj, wm


def _stage_of(out_dir: Path) -> Path:
    return out_dir.parent / (out_dir.name + ".staging")


def staged(write, out_dir: Path) -> dict:
    """``write`` (a prepare function taking its output folder) run on a staging folder beside ``out_dir``, which is
    renamed to ``out_dir`` only when it returns, so a refusal midway leaves no filtered file behind; the record's paths
    are then ``out_dir``'s."""
    stage = _stage_of(out_dir)
    try:
        w = write(stage)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    if stage.exists():
        stage.rename(out_dir)
    files = [{**f, "path": str(out_dir / Path(f["path"]).name) if Path(f["path"]).parent == stage else f["path"]}
             for f in w["files"]]
    return {**w, "files": files}


def _gate_lines(w: dict) -> list[str]:
    return [f"gate results: {shown(f['path'])} sha256 {f['sha256']}" for f in w["files"]]


# -------------------------------------------------------------------------------------------- R29: clock-count
def clock_count(run_id: str, runs: list[str], raw_root: Path, out: Path | None, argv: list[str], *,
                exploratory: bool = False) -> Path:
    """R29: ``post_freeze.clock_count`` on the runs, written to ``out`` (default results/clock-count/<run_id>)."""
    cpu0, started = time.process_time(), _now()
    _check_run_id(run_id, "--run-id")
    for r in runs:
        _check_run_id(r, "--loops-run")
    out = _new_folder(OUT_ROOT["clock-count"] / run_id if out is None else Path(out), "the --out folder")
    count = pf.clock_count(Path(raw_root), list(runs), exploratory=exploratory)
    inputs = [loop_run_digest(raw_root, r) for r in runs]
    role = CLOCK_ROLE + ("; exploratory: loops of more than one seed namespace pooled (section 9.5)"
                         if exploratory else "")
    summary = {"format": FORMAT["clock-count"], "reading": "R29", "role": role, "exploratory": bool(exploratory),
               "run_id": run_id, "loops_runs": list(runs), "statistics": CLOCK_STATISTIC, "notes": list(CLOCK_NOTES),
               "count": count}
    meta = base_meta(experiment="clock-count", reading="R29", run_id=run_id, argv=argv, started=started, cpu0=cpu0,
                     inputs=inputs, raw_root=shown(raw_root), loops_runs=list(runs), exploratory=bool(exploratory))
    write_reading(out, summary, render_clock(summary), meta)
    return out


def render_clock(s: dict) -> str:
    c = s["count"]
    L = [f"# Clock-reading count per arm (R29, B8): `{s['run_id']}`", ""]
    if s["exploratory"]:
        L += ["**Exploratory.** The loops span more than one seed namespace and are pooled (section 9.5 refuses "
              "pooling in a summary that is not labelled exploratory).", ""]
    L += [f"- Role: {s['role']}.",
          f"- Loop runs: {', '.join(f'`{r}`' for r in s['loops_runs'])}; seed namespaces: "
          f"{', '.join(f'`{n}`' for n in c['namespaces'])}.",
          f"- Scan (PREREG section 7.4): `{c['pattern']}` on each attempt's executed train.py.",
          f"- {c['note']}.", f"- Statistic: {s['statistics']}.", ""]
    L += ["| Arm [machine] | Loops | Done | No code | Scanned valid | Scanned failed | Scanned all | Clock valid | "
          "Clock failed | Clock all | Done loops: scanned valid / failed / all | Done loops: clock valid / failed / "
          "all |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for key, r in c["per_arm"].items():
        sd, cd = r["scanned_done"], r["clock_done"]
        L.append(f"| {key} | {r['loops']} | {r['loops_done']} | {r['no_code']} | {r['scanned']['valid']} | "
                 f"{r['scanned']['failed']} | {r['scanned']['all']} | {r['clock']['valid']} | {r['clock']['failed']} | "
                 f"{r['clock']['all']} | {sd['valid']} / {sd['failed']} / {sd['all']} | "
                 f"{cd['valid']} / {cd['failed']} / {cd['all']} |")
    L += ["", "## Loops started in more than one run", ""]
    several = c["loops_in_several_runs"]
    L += [f"- `{lid}`: {', '.join(f'`{r}`' for r in rs)}" for lid, rs in several.items()] if several else ["- none"]
    L += ["", "## Notes", "", *(f"- {n}." for n in s["notes"]), "",
          "## What this does not show", "",
          "- The count is a lower bound: names built at run time are missed, and so are spellings Python reads as the "
          "same name (`time . time()`); a name in a comment or a string counts.",
          "- It says how often code read the clock, not whether a result depended on machine speed.", ""]
    return LF.join(L)


# --------------------------------------------------------------------------------------------- R47: b9-prepare
def flagged_list(clock: dict) -> list[list]:
    """``clock_edits``' flagged edits as sorted ``[loop_id, a, n, child, parent]`` lists."""
    return sorted([str(k[0]), int(k[1]), int(v["n"]), bool(v["child"]), bool(v["parent"])]
                  for k, v in clock["flagged"].items())


def list_sha256(rows: list) -> str:
    return _sha(json.dumps(rows, separators=(",", ":")).encode("utf-8"))


def b9_prepare(run_id: str, input_run: str, copies_root: Path, raw_root: Path, out_dir: Path | None,
               argv: list[str]) -> list[str]:
    """R47's inputs: the filtered copies (``write_without_clock``) and without.json; returns the printed lines."""
    cpu0, started = time.process_time(), _now()
    _check_run_id(run_id, "--run-id")
    _check_run_id(input_run, "--input-run")
    out_dir, wj, wm = _without_places(M4_RAW / run_id / "inputs" if out_dir is None else out_dir)
    copies = check_copies(copies_root)
    try:
        edits = common.load_edits(Path(raw_root), [input_run], edit_set="accepted", only_done_loops=True, **B9_SCOPE)
    except common.EditDamaged as e:
        raise Refused(str(e)) from None
    clock = pf.clock_edits(edits)
    w = staged(lambda d: pf.write_without_clock([p for _, p, _ in copies], clock, d), out_dir)
    flagged = flagged_list(clock)
    body = {**without_record("b9", run_id, w, {k: s for k, _, s in copies}, input_run=input_run),
            "flagged": flagged, "flagged_sha256": list_sha256(flagged)}
    wj.parent.mkdir(parents=True, exist_ok=True)
    w_sha = _write(wj, _dump(body))
    inputs = [*(_file_input(p) for _, p, _ in copies), loop_run_digest(raw_root, input_run)]
    meta = base_meta(experiment="m4-without", reading="R47", run_id=run_id, argv=argv, started=started, cpu0=cpu0,
                     inputs=inputs, kind="b9", raw_root=shown(raw_root), copies_root=shown(copies_root),
                     out_dir=shown(out_dir), input_run=input_run,
                     outputs_sha256={"without.json": w_sha, **{shown(f["path"]): f["sha256"] for f in w["files"]
                                                              if f["rows_removed"]}})
    _write(wm, _dump(meta))
    return [*_gate_lines(w), f"flagged list sha256: {body['flagged_sha256']}", "done"]


# ---------------------------------------------------------------------------------------- TIMEOUT: the flags
def flags_to_json(t: dict) -> dict:
    """One gate's ``timeout_edits`` record as JSON (tuple keys as sorted lists)."""
    return {"gate": t["gate"],
            "flagged": sorted([str(k[0]), int(k[1]), int(v["n"]), list(v["kinds"]), list(v["sides"])]
                              for k, v in t["flagged"].items()),
            "scanned": sorted([str(k[0]), int(k[1]), int(n)] for k, n in t["scanned"].items()),
            "other_failures": dict(t["other_failures"]), "results_sha256": t["results_sha256"],
            "units_sha256": t["units_sha256"]}


def flags_from_json(d: dict, gate: str) -> dict:
    """``flags_to_json``'s inverse: the tuple-keyed mapping ``write_without_timeouts`` takes; a key twice is refused."""
    if not isinstance(d, dict) or d.get("gate") != gate:
        raise Refused(f"the flags file's {gate} entry is not {gate}'s")
    flagged, scanned = {}, {}
    for lo, a, n, kinds, sides in d["flagged"]:
        k = (str(lo), int(a))
        if k in flagged:
            raise Refused(f"the flags file lists a {gate} edit twice")
        flagged[k] = {"n": int(n), "kinds": list(kinds), "sides": list(sides)}
    for lo, a, n in d["scanned"]:
        k = (str(lo), int(a))
        if k in scanned:
            raise Refused(f"the flags file lists a scanned {gate} edit twice")
        scanned[k] = int(n)
    if not set(flagged) <= set(scanned):
        raise Refused(f"the flags file flags a {gate} edit it did not scan")
    return {"gate": gate, "flagged": flagged, "scanned": scanned, "other_failures": dict(d["other_failures"]),
            "results_sha256": d["results_sha256"], "units_sha256": d["units_sha256"]}


def _replay_dirs(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for x in items:
        gate, sep, d = x.partition("=")
        if not sep or not d or gate not in REPLAY_COPY:
            raise Refused(f"--replay-dir takes GATE=DIR with GATE one of {list(REPLAY_COPY)}")
        if gate in out:
            raise Refused(f"--replay-dir names {gate} twice")
        out[gate] = Path(d)
    if sorted(out) != sorted(REPLAY_COPY):
        raise Refused(f"--replay-dir must name both gates {list(REPLAY_COPY)}")
    return {g: out[g] for g in REPLAY_COPY}


def timeout_flags(run_id: str, replay_dirs: dict[str, Path], out_file: Path, argv: list[str]) -> list[str]:
    """The time-out reading's step 1: each replay gate's time-out edits, written to ``out_file``."""
    cpu0, started = time.process_time(), _now()
    _check_run_id(run_id, "--run-id")
    out_file = _new_file(Path(out_file), "the --out file")
    meta_file = _new_file(out_file.with_name(out_file.stem + ".meta.json"), "the flags file's meta")
    timeouts = {g: ts.timeout_edits(d, g, results_copy_sha256=b1_check.COPIES_SHA256[REPLAY_COPY[g]])
                for g, d in replay_dirs.items()}
    module_sha = _sha_file(REPO_ROOT / "analysis" / "timeout_sensitivity.py")
    body = {"format": FORMAT["flags"], "run_id": run_id, "gates": {g: flags_to_json(t) for g, t in timeouts.items()},
            "flag_list_sha256": ts.flag_list_sha256(timeouts), "timeout_sensitivity_sha256": module_sha}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    f_sha = _write(out_file, _dump(body))
    inputs = [_file_input(Path(d) / f) for d in replay_dirs.values()
              for f in ("results.jsonl", "decisions.jsonl", "units.jsonl")]
    meta = base_meta(experiment="m4-timeout-flags", reading="TIMEOUT", run_id=run_id, argv=argv, started=started,
                     cpu0=cpu0, inputs=inputs, role=ts.ROLE, exploratory=True,
                     replay_dirs={g: shown(d) for g, d in replay_dirs.items()},
                     outputs_sha256={out_file.name: f_sha}, flag_list_sha256=body["flag_list_sha256"])
    _write(meta_file, _dump(meta))
    return [f"wrote {shown(out_file)} sha256 {f_sha}", f"flag_list_sha256: {body['flag_list_sha256']}",
            f"timeout_sensitivity.py sha256: {module_sha}", "done"]


def load_flags(path: Path, flags_sha256: str, run_id: str) -> tuple[dict, dict]:
    """The flags file, checked: its sha256 is ``flags_sha256``, it is this run's, both gates are there, and the flag
    list's sha256 recomputed on the rebuilt mapping is the one it records. Returns (the mapping, the file's body)."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"no flags file {shown(path)}")
    if _sha_file(path) != str(flags_sha256).lower():
        raise Refused("the flags file's sha256 is not --flags-sha256's (a changed or another file)")
    body = _read_json(path, "the flags file")
    if body.get("format") != FORMAT["flags"]:
        raise Refused(f"the flags file is not a {FORMAT['flags']} file")
    if body.get("run_id") != run_id:
        raise Refused(f"the flags file is of run {body.get('run_id')!r}, not {run_id!r}")
    gates = body.get("gates") or {}
    if sorted(gates) != sorted(REPLAY_COPY):
        raise Refused(f"the flags file holds gates {sorted(gates)}, not {sorted(REPLAY_COPY)}")
    try:
        timeouts = {g: flags_from_json(gates[g], g) for g in REPLAY_COPY}
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, Refused):
            raise
        raise Refused(f"the flags file's entries are not in the flags format ({type(e).__name__})") from None
    if ts.flag_list_sha256(timeouts) != body.get("flag_list_sha256"):
        raise Refused("the flag list's sha256 recomputed from the flags file is not the one it records")
    if not re.fullmatch(r"[0-9a-f]{64}", str(body.get("timeout_sensitivity_sha256"))):
        raise Refused("the flags file records no timeout_sensitivity.py sha256")
    for g, t in timeouts.items():
        if t["results_sha256"] != b1_check.COPIES_SHA256[REPLAY_COPY[g]]:
            raise Refused(f"the {g} flags were not checked on B6's copy (results_sha256 is not COPIES_SHA256's)")
    return timeouts, body


def timeout_prepare(run_id: str, flags: Path, flags_sha256: str, copies_root: Path, out_dir: Path | None,
                    argv: list[str]) -> list[str]:
    """The time-out reading's step 3: the filtered copies (``write_without_timeouts``) and without.json."""
    cpu0, started = time.process_time(), _now()
    _check_run_id(run_id, "--run-id")
    out_dir, wj, wm = _without_places(M4_RAW / run_id / "inputs" if out_dir is None else out_dir)
    timeouts, body = load_flags(flags, flags_sha256, run_id)
    copies = check_copies(copies_root)
    w = staged(lambda d: ts.write_without_timeouts([p for _, p, _ in copies], timeouts, d), out_dir)
    rec = without_record("timeout", run_id, w, {k: s for k, _, s in copies}, flags_sha256=_sha_file(flags),
                         timeout_sensitivity_sha256=body.get("timeout_sensitivity_sha256"))
    wj.parent.mkdir(parents=True, exist_ok=True)
    w_sha = _write(wj, _dump(rec))
    inputs = [_file_input(flags), *(_file_input(p) for _, p, _ in copies)]
    meta = base_meta(experiment="m4-without", reading="TIMEOUT", run_id=run_id, argv=argv, started=started,
                     cpu0=cpu0, inputs=inputs, kind="timeout", role=ts.ROLE, exploratory=True,
                     copies_root=shown(copies_root), out_dir=shown(out_dir),
                     outputs_sha256={"without.json": w_sha, **{shown(f["path"]): f["sha256"] for f in w["files"]
                                                              if f["rows_removed"]}})
    _write(wm, _dump(meta))
    # both module sha256s, so the operator and the decisions entry can compare the module here with the one the
    # flags were made with (recorded too in without.meta.json's scripts_sha256 and without.json)
    return [*_gate_lines(w), f"flag_list_sha256: {w['flag_list_sha256']}",
            f"timeout_sensitivity.py sha256: {meta['scripts_sha256']['analysis/timeout_sensitivity.py']}",
            f"the flags file's timeout_sensitivity.py sha256: {body['timeout_sensitivity_sha256']}", "done"]


# ------------------------------------------------------------------------------------------ read: b9 | timeout
def load_run(run: str, gates_root: Path | None = None, replicates_root: Path | None = None
             ) -> tuple[pf.Evaluation, list[dict]]:
    """An evaluator run as one run (``post_freeze.load_evaluation`` on <gates_root>/<run> and
    <replicates_root>/<run>), its meta's run id checked against ``run``, and its four files as inputs."""
    out_dir = Path(GATES_ROOT if gates_root is None else gates_root) / run
    rep_dir = Path(REPLICATES_ROOT if replicates_root is None else replicates_root) / run
    for p in (out_dir / "meta.json", out_dir / "summary.json", rep_dir / "replicates.json"):
        if not p.is_file():
            raise Refused(f"evaluator run {run!r}: no {shown(p)}")
    ev = pf.load_evaluation(out_dir, rep_dir)
    if ev.meta.get("run_id") != run:
        raise Refused(f"the evaluator run under {run!r} records the run id {ev.meta.get('run_id')!r}")
    idx = _read_json(rep_dir / "replicates.json", f"evaluator run {run!r}")
    files = [out_dir / "meta.json", out_dir / "summary.json", rep_dir / "replicates.json", rep_dir / idx["npz"]]
    return ev, [_file_input(p) for p in files]


def load_without(path: Path, kind: str, run_id: str) -> dict:
    """without.json as a prepare subcommand wrote it, checked to be of this kind and run."""
    w = _read_json(Path(path), "--without-json")
    if w.get("format") != FORMAT["without"]:
        raise Refused(f"--without-json is not a {FORMAT['without']} file")
    if w.get("kind") != kind:
        raise Refused(f"--without-json was written for the {w.get('kind')!r} reading, not {kind!r}")
    if w.get("run_id") != run_id:
        raise Refused(f"--without-json is of run {w.get('run_id')!r}, not {run_id!r}")
    if not isinstance(w.get("files"), list) or not isinstance(w.get("removed_per_stratum"), dict):
        raise Refused("--without-json holds no files or no removed_per_stratum")
    return w


def read(kind: str, run_id: str, all_run: str, without_run: str, without_json: Path, out: Path | None,
         argv: list[str], *, gates_root: Path | None = None, replicates_root: Path | None = None) -> Path:
    """R47 (``kind`` "b9") or the time-out reading (``kind`` "timeout"), written to ``out``."""
    cpu0, started = time.process_time(), _now()
    if kind not in READING:
        raise Refused(f"--kind is one of {sorted(READING)}")
    for x, what in ((run_id, "--run-id"), (all_run, "--all"), (without_run, "--without")):
        _check_run_id(x, what)
    if all_run == without_run:
        raise Refused("--all and --without name the same run")
    out = _new_folder(OUT_ROOT[kind] / run_id if out is None else Path(out), "the --out folder")
    ev_all, in_all = load_run(all_run, gates_root, replicates_root)
    ev_wo, in_wo = load_run(without_run, gates_root, replicates_root)
    w = load_without(without_json, kind, run_id)
    fn = pf.clock_sensitivity if kind == "b9" else ts.timeout_sensitivity
    reading = fn(ev_all, ev_wo, copies_sha256=copies_sha256(), without=w)
    exploratory = kind == "timeout"
    summary = {"format": FORMAT["read"], "kind": kind, "reading_id": READING[kind], "role": reading["role"],
               "exploratory": exploratory, "run_id": run_id, "all_run": all_run, "without_run": without_run,
               "without_json_sha256": _sha_file(without_json), "copies_sha256": copies_sha256(),
               "bootstrap_seed": {"all": ev_all.meta.get("bootstrap_seed"),
                                  "without": ev_wo.meta.get("bootstrap_seed")},  # the evaluator's; none drawn here
               "statistics": READ_STATISTIC[kind], "notes": list(READ_NOTES), "reading": reading}
    meta = base_meta(experiment="clock-sensitivity" if kind == "b9" else "timeout-sensitivity",
                     reading=READING[kind], run_id=run_id, argv=argv, started=started, cpu0=cpu0,
                     inputs=[*in_all, *in_wo, _file_input(without_json)], kind=kind, exploratory=exploratory,
                     evaluator_runs={"all": {"run_id": all_run, "meta_sha256": in_all[0]["sha256"]},
                                     "without": {"run_id": without_run, "meta_sha256": in_wo[0]["sha256"]}},
                     prereg_sha256_runs=ev_all.meta.get("prereg_sha256"), input_runs=ev_all.meta.get("input_runs"),
                     raw_logs=[x["path"] for x in (*in_all, *in_wo)])
    write_reading(out, summary, render_reading(summary), meta)
    return out


def _ci(c) -> str:
    if isinstance(c, dict):
        lo, hi = c.get("lo"), c.get("hi")
    elif isinstance(c, (list, tuple)) and len(c) == 2:
        lo, hi = c
    else:
        return ""
    return "" if lo is None or hi is None else f" [{_f(lo)}, {_f(hi)}]"


def _cell(x) -> str:
    if x is None:
        return "not computed"
    return _f(x.get("point")) + _ci(x.get("ci95"))


def _cost(c) -> str:
    if not isinstance(c, dict):
        return "n/a"
    return ", ".join(f"{k} {_f(v)}" for k, v in c.items())


def render_reading(s: dict) -> str:
    r = s["reading"]
    title = ("Replay gates without the clock-reading edits (R47, B9)" if s["kind"] == "b9"
             else "Replay gates without their time-out edits (exploratory)")
    L = [f"# {title}: `{s['run_id']}`", ""]
    if s["exploratory"]:
        L += ["**Exploratory, not part of the pre-registered analysis** (analysis/timeout_sensitivity.py's "
              "docstring). It sits outside Holm and BH and decides no claim.", ""]
    L += [f"- Role: {s['role']}.", f"- All edits: evaluator run `{s['all_run']}`; without: `{s['without_run']}`.",
          f"- Statistic: {s['statistics']}.", *(f"- {n}." for n in s["notes"])]
    if s["kind"] == "timeout":
        L += [f"- Flag list sha256: `{r.get('flag_list_sha256')}`; edits flagged by both gates: "
              f"{_f(r.get('flagged_by_both'))}; failed units of other kinds: "
              f"{json.dumps(r.get('other_failures'), sort_keys=True)}."]
    L.append("")
    for row in r["rows"]:
        n = row["n_edits"]
        L += [f"## {row['stratum']}, {row['gate']}", "",
              f"Edits removed: {row['edits_removed']}; edits on all: {_f(n['all'])}, without: {_f(n['without'])}.", "",
              "| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |", "|---|---|---|"]
        L += [f"| {m} | {_cell(row[m]['all'])} | {_cell(row[m]['without'])} |" for m in pf.B9_METRICS]
        L += ["", f"Extra cost per decision: all: {_cost(row['cost']['all'])}; without: "
                  f"{_cost(row['cost']['without'])}.", ""]
    L += ["## What this does not show", ""]
    if s["kind"] == "b9":
        L += ["- The reading without the edits is on a subset chosen by a code feature (the child's or the parent's "
              "train.py reads the clock), so it is not H3's claim, which is about all edits (section 7.4); the scan is "
              "a lower bound, so some clock-reading edits stay in."]
    else:
        L += ["- It conditions on the replays' own outcome (for training CV, the gate's decision), so it does not "
              "estimate the gates under adequate limits, and it cannot separate load from the machines' known train "
              "mismatch (PREREG.md:1059; analysis/timeout_sensitivity.py's docstring)."]
    L += ["- No other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed.", ""]
    return LF.join(L)


# --------------------------------------------------------------------------------------- B6-ALL: prefix-check
def load_export(run: str, gates_root: Path | None = None, replicates_root: Path | None = None):
    """An export read with ``gates.evaluate.read_replicates`` against the index sha256 its run's meta.json records."""
    meta_p = Path(GATES_ROOT if gates_root is None else gates_root) / run / "meta.json"
    meta = _read_json(meta_p, f"evaluator run {run!r}")
    rec = meta.get("replicates") or {}
    if not rec.get("json_sha256"):
        raise Refused(f"evaluator run {run!r}: its meta records no replicates export")
    try:
        rp = gev.read_replicates(Path(REPLICATES_ROOT if replicates_root is None else replicates_root) / run,
                                 json_sha256=rec["json_sha256"])
    except gev.EvalRefused as e:
        raise Refused(str(e)) from None
    if meta.get("run_id") != run or rp.index.get("run_id") != run:
        raise Refused(f"evaluator run {run!r}: its meta or export records another run id")
    return rp


def prefix_equal(b6, new) -> dict:
    """Whether ``new``'s replicates are the first B of ``b6``'s (every stratum/gate/metric array, the same strata,
    gates and metrics) and whether each gate's point and edit set in the index are ``b6``'s."""
    B, B6 = int(new.index["B"]), int(b6.index["B"])
    if B > B6:
        raise Refused(f"the new export has more replicates than B6's ({B} > {B6})")
    same = (set(new.strata()) == set(b6.strata()) and list(new.index["metrics"]) == list(b6.index["metrics"])
            and all(set(new.gates(st)) == set(b6.gates(st)) for st in new.strata()))
    reps_ok = points_ok = same
    if same:
        for st in new.strata():
            for g in new.gates(st):
                try:
                    a, b = pf._gate_entry(new, st, g, "prefix check"), pf._gate_entry(b6, st, g, "prefix check")
                    points_ok &= a.get("point") == b.get("point") and a.get("edit_set_sha256") == b.get(
                        "edit_set_sha256")
                    for m in new.index["metrics"]:
                        reps_ok &= bool(np.array_equal(pf._reps(new, st, g, m), pf._reps(b6, st, g, m)[:B],
                                                       equal_nan=True))
                except pf.Refused:
                    reps_ok = points_ok = False
    return {"B": B, "replicates": bool(reps_ok), "points": bool(points_ok)}


def prefix_check(b6: str, new: str, *, gates_root: Path | None = None, replicates_root: Path | None = None
                 ) -> tuple[list[str], int]:
    _check_run_id(b6, "--b6")
    _check_run_id(new, "--new")
    if b6 == new:
        raise Refused("--b6 and --new name the same run")
    res = prefix_equal(load_export(b6, gates_root, replicates_root), load_export(new, gates_root, replicates_root))
    lines = [f"replicates equal {b6}'s first {res['B']:,}: {str(res['replicates']).lower()}",
             f"points and edit sets equal {b6}'s: {str(res['points']).lower()}"]
    return lines, 0 if res["replicates"] and res["points"] else 1


# ----------------------------------------------------------------------------------------------------------- CLI
def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=MODULE, description=__doc__.split(LF)[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clock-count", help="R29: the clock-reading count per arm (B8)")
    c.add_argument("--run-id", required=True)
    c.add_argument("--loops-run", action="append", required=True, help="a loop run id (repeatable)")
    c.add_argument("--raw-root", type=Path, default=RAW_LOOPS)
    c.add_argument("--exploratory", action="store_true", help="allow loops of several seed namespaces, labelled")
    c.add_argument("--out", type=Path, default=None)
    b = sub.add_parser("b9-prepare", help="R47: B9's filtered inputs and without.json")
    b.add_argument("--run-id", required=True)
    b.add_argument("--input-run", default="m2-f1-grid")
    b.add_argument("--copies-root", type=Path, default=COPIES_ROOT)
    b.add_argument("--raw-root", type=Path, default=RAW_LOOPS)
    b.add_argument("--out-dir", type=Path, default=None)
    f = sub.add_parser("timeout-flags", help="the time-out reading, step 1: the flagged edits")
    f.add_argument("--run-id", required=True)
    f.add_argument("--replay-dir", action="append", required=True, help="GATE=DIR (fresh_seed and train_cv)")
    f.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("timeout-prepare", help="the time-out reading, step 3: the filtered inputs and without.json")
    t.add_argument("--run-id", required=True)
    t.add_argument("--flags", type=Path, required=True)
    t.add_argument("--flags-sha256", required=True)
    t.add_argument("--copies-root", type=Path, default=COPIES_ROOT)
    t.add_argument("--out-dir", type=Path, default=None)
    r = sub.add_parser("read", help="R47 (b9) or the time-out reading (timeout)")
    r.add_argument("--kind", choices=("b9", "timeout"), required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--all", dest="all_run", required=True)
    r.add_argument("--without", dest="without_run", required=True)
    r.add_argument("--without-json", type=Path, required=True)
    r.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("prefix-check", help="B6-ALL: the new export is the first B of B6's")
    p.add_argument("--b6", required=True)
    p.add_argument("--new", required=True)
    return ap


def run(argv: list[str]) -> tuple[list[str], int]:
    a = _parser().parse_args(argv)
    if a.cmd == "clock-count":
        return [f"wrote {shown(clock_count(a.run_id, a.loops_run, a.raw_root, a.out, argv, exploratory=a.exploratory))}"
                ], 0
    if a.cmd == "b9-prepare":
        return b9_prepare(a.run_id, a.input_run, a.copies_root, a.raw_root, a.out_dir, argv), 0
    if a.cmd == "timeout-flags":
        return timeout_flags(a.run_id, _replay_dirs(a.replay_dir), a.out, argv), 0
    if a.cmd == "timeout-prepare":
        return timeout_prepare(a.run_id, a.flags, a.flags_sha256, a.copies_root, a.out_dir, argv), 0
    if a.cmd == "read":
        return [f"wrote {shown(read(a.kind, a.run_id, a.all_run, a.without_run, a.without_json, a.out, argv))}"], 0
    return prefix_check(a.b6, a.new)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        lines, code = run(argv)
    except (pf.Refused, gev.EvalRefused, common.EditDamaged) as e:
        print(f"refused: {masked(e)}", file=sys.stderr)
        return 2
    except common.Refused as e:  # gates.common's refusal is a SystemExit
        print(f"refused: {masked(e.code if isinstance(e.code, str) else e)}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"refused: {type(e).__name__}: {masked(e.strerror or '')}", file=sys.stderr)
        return 2
    except Exception as e:  # no traceback: it could quote a record's values
        print(f"error: {type(e).__name__}: {masked(e)}", file=sys.stderr)
        return 3
    print(LF.join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
