"""R36 (M4, exploratory): the Occam projection's reading, read once from B6's copies of the confirmatory Occam decide
output (PREREG.md:877, section 7.2's projection scoring; :1012, the roughly 500-edit subsample; :1540-1545, B10-B12)::

    uv run python -m analysis.occam_projection run --run-id <id> --runlist FILE --runlist-sha256 HEX
        --scm-eval-out DIR --scm-replicates DIR --copies-root DIR --occam-run-dir DIR --design-config FILE
        --raw-root DIR --out DIR --err FILE [--also-B 0,16,64]

**What it computes.** Nothing of its own: per n, T(child) − T(projection) in nats of exact log-loss on the label rows
(positive when the projection is better), its mean over the projected subsample edits and B11's two-stage bootstrap
interval, all by ``analysis/post_freeze.py``'s piece 5 (``load_occam_decide``, ``projection_subsample``,
``projection_scores``, ``projection_t_pair`` and ``projection_reading``), called as they are. ``read_projection`` is
the wrapper the runbook's Gap 15 asks for (docs/g3-runbook.md:1039-1041, :524): in order, each failure a refusal
``refused: <code>``,

1. the run-id list, its sha256 (``--runlist-sha256``), its ``b6`` block (the evaluation ``m2-eval-scm``, the input
   runs ``["m2-f1-grid"]``) and its ``b6.copies`` equal to ``analysis/b1_check.py``'s ``COPIES_SHA256`` (lines
   304-310), each copy under ``--copies-root`` holding exactly its recorded bytes (Claude's reading of "each copy's
   sha256": all five copies are checked, not only the two Occam files B12 reads);
2. the evaluation as one run (``post_freeze.load_evaluation`` on the ``*/results.jsonl`` copies, as
   ``g3_runner.results_copies`` filters them; ``_check_run`` on ``m2-eval-scm``; B7's ``check_export_version``, scm,
   primary);
3. the design config, whose sha256 must be ``b1_check.GRID_CONFIG_SHA256``'s, and the designed sets
   (``g3_b6.designed_sets``, which is ``post_freeze.designed_edit_sets`` with the evaluator's defaults);
4. B12's decide output (``load_occam_decide`` on B6's two copies and the m2-occam run folder, at the confirmatory
   Occam settings and the frozen PREREG);
5. the subsample (``projection_subsample``);
6. per B, the scores and the reading (``projection_scores`` with ``projection_t_pair``, ``projection_reading`` with
   the run-id list's replacements and the evaluation's run id). B = 32 is the projection's reading (B10); ``--also-B``
   adds the exploratory readings at B = 0 (fresh-agent recovery's), 16 and 64, each its own block under
   ``exploratory_by_B``, labelled by ``post_freeze.projection_label``, never pooled across B (B10), each with its own
   seed string ``20261016/inference/occam-projection/n<n>/B<B>`` (B11).

**Outputs**, in a new ``--out`` folder named by ``--run-id`` (``results/occam-projection/<run_id>``; refused if its
name is not the run id or if it exists; made only after every step has passed, so a refusal leaves the run id free):
``summary.json`` (the B = 32 reading as ``projection_reading`` returns it, JSON-safe, with ``exploratory_by_B`` when
``--also-B`` is given), ``summary.md`` (a table per B and "What this does not show") and ``meta.json`` (the git state,
or why it could not be read, the PREREG versions, every input file's path and sha256, the times, the command, the
packages). Paths in them are relative to the repository root; a path outside it is written as
``(outside the repository)/<name>``. The console prints fixed lines only: ``wrote <out>`` (relative to the repository
root, as ``rel`` writes it), each output file's ``<name> sha256: <hex>`` and ``done``; on a refusal
``refused: <code>``, its detail (scrubbed: the home path and key values) in ``--err``, which must not exist yet.
Anything the libraries print or warn goes to ``--err`` too, never to the console. Single-threaded
(``threadpool_limits(limits=1)``, as ``anchor/run_anchor.py`` runs).

**Disclosed:** this wrapper was written after G3 (2026-11-28). The scoring functions it calls were committed before
first use (``analysis/post_freeze.py``, recorded at decisions :3662-3666; its sha256 now ``6586f922…``, decisions
:8535), and this module changes none of them.

**What is read.** The run-id list, the evaluation's summary, meta and export, B6's copies, the m2-occam run folder's
meta.json, units.jsonl, decisions.jsonl and reproduction arrays, and the grid loops' records and the children's stored
per-row arrays (through ``projection_t_pair``). No master seed, ``private/`` or key; no model call, no container.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import re
import sys
import time
import traceback
import warnings
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from analysis import b1_check
from analysis import g3_b6
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SCRIPT = "analysis/occam_projection.py"
POST_FREEZE = "analysis/post_freeze.py"
EXPERIMENT = "occam-projection"
OUTSIDE = "(outside the repository)"

# the confirmatory values the CLI passes (each checked against its source by the tests)
EVAL_RUN_ID = b1_check.EVAL_RUN_ID  # "m2-eval-scm", the confirmatory SCM evaluation (B6)
INPUT_RUNS = tuple(b1_check.INPUT_RUNS)  # ("m2-f1-grid",)
COPIES_SHA256 = dict(b1_check.COPIES_SHA256)  # B6's five copies (analysis/b1_check.py:304-310)
DESIGN_CONFIG_SHA256 = b1_check.GRID_CONFIG_SHA256["harness/configs/m2-f1-grid.json"]  # :299-300
OCCAM_DECISIONS, OCCAM_RESULTS = "m2-occam/decisions.jsonl", "m2-occam/results.jsonl"
OCCAM_SETTINGS_SHA256 = pf.OCCAM_SETTINGS_SHA256  # 0b9e75b3…, PREREG section 7.2
SESSIONS_PREREG_SHA256 = pf.FROZEN_PREREG_SHA256  # e15508966955…: every Occam session ran under it (B12)
ALSO_B = (0, 16, 64)  # B10: the other B values decide records, each exploratory
WHAT = "the Occam projection's reading (R36)"

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE's pattern, matched whole
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
REFUSALS = {
    "arguments": "the command line does not parse, or --run-id, --runlist-sha256 or --also-B is malformed",
    "err-exists": "--err exists already",
    "output-name": "the --out folder's name is not --run-id (outputs go to results/occam-projection/<run_id>)",
    "output-exists": "the output folder exists already",
    "runlist-sha256": "the run-id list is missing, or its sha256 is not --runlist-sha256",
    "runlist": "the run-id list is not a JSON object with b6 for m2-eval-scm on m2-f1-grid and a replacements list",
    "copies": "b6.copies is not B6's recorded copies, or a copy's bytes are not its recorded sha256",
    "design-config": "the design config is missing, or its sha256 is not the grid config's",
    "evaluation": "the SCM evaluation is not one run on B6's copies, not m2-eval-scm, or fails B7's version check",
    "designed-sets": "the designed edit sets could not be built from the loop records",
    "occam-decide": "B12's decide output could not be read from B6's copies and the m2-occam run folder",
    "projection": "the projection's scores or reading refused their inputs",
    "output-folder": "the output files could not be written",
    "error": "an unexpected error (detail in --err)",
}


class Refused(Exception):
    """A step refused (``REFUSALS``' ``code``); ``detail`` goes to --err only."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@contextlib.contextmanager
def _stage(code: str):
    """Any failure inside becomes ``Refused(code)`` (``post_freeze.Refused``, the evaluator's and the gates'
    refusals, ``gates.common.Refused`` being a ``SystemExit``, and errors reading the records)."""
    from gates import common

    try:
        yield
    except Refused:
        raise
    except (Exception, common.Refused) as e:  # noqa: BLE001 - the code says which step; the detail goes to --err
        raise Refused(code, f"{type(e).__name__}: {e}") from e


# small helpers --------------------------------------------------------------------------------------------------------
def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path | str | None) -> str | None:
    """A path relative to the repository root, POSIX style (the link itself, not its target, so a registered link
    under results/raw stays relative); one outside it is ``(outside the repository)/<name>``, so no absolute or home
    path is written (``analysis/g3_screen.py``)."""
    if p is None:
        return None
    p = Path(p)
    for cand in (os.path.abspath(p), str(p.resolve())):
        try:
            r = os.path.relpath(cand, REPO)
        except ValueError:  # another drive
            continue
        if r != ".." and not r.startswith(".." + os.sep) and not os.path.isabs(r):
            return Path(r).as_posix()
    return f"{OUTSIDE}/{p.name}"


def _plain_path(p):
    """A path given as text (the command line, the run-id list): kept as given when relative, else ``rel``."""
    if not isinstance(p, str) or not p:
        return p
    return rel(p) if os.path.isabs(p) or p.startswith("~") else Path(p).as_posix()


PATH_OPTIONS = ("--runlist", "--scm-eval-out", "--scm-replicates", "--copies-root", "--occam-run-dir",
                "--design-config", "--raw-root", "--out", "--err")


def recorded_command(argv: Sequence[str]) -> str:
    """The command as meta.json records it: each path option's value through ``_plain_path`` (the approved command
    passes relative paths, recorded as given; an absolute one is written relative to the repository, or as outside
    it), so no absolute or home path is written."""
    out, prev = [], None
    for tok in argv:
        opt, eq, val = tok.partition("=")
        if prev in PATH_OPTIONS:
            tok = _plain_path(tok)
        elif eq and opt in PATH_OPTIONS:
            tok = f"{opt}={_plain_path(val)}"
        out.append(str(tok))
        prev = tok if str(tok).startswith("--") else None
    return "uv run python -m analysis.occam_projection " + " ".join(out)


def _file(p: Path) -> dict:
    return {"path": rel(p), "sha256": sha_file(p)}


def parse_also_b(text: str | None) -> tuple[int, ...]:
    """``--also-B``: distinct comma-separated values from ``ALSO_B`` (B = 0, 16, 64; B = 32 is the reading itself)."""
    if text is None or text == "":
        return ()
    try:
        bs = tuple(int(x) for x in text.split(","))
    except ValueError:
        raise Refused("arguments", f"--also-B {text!r} is not a comma-separated list of integers") from None
    if len(set(bs)) != len(bs) or any(b not in ALSO_B for b in bs):
        raise Refused("arguments", f"--also-B {text!r}: distinct values from {ALSO_B} only")
    return bs


def _arrays_read(rows: Sequence[Mapping], raw_root: Path) -> list[Path]:
    """The files ``post_freeze.projection_t_pair`` read for the scored rows, resolved as it resolves them: each loop's
    proposals.jsonl, the child's ``arrays_path`` and the projection unit's ``arrays`` in the row's Occam run folder
    (for meta.json's input list only)."""
    from gates.common import read_units
    from harness import records

    out: dict[str, Path] = {}
    recs: dict[tuple[str, str], dict] = {}
    units: dict[str, dict] = {}
    for row in rows:
        key = (str(row["source_run"]), str(row["loop_id"]))
        d = Path(raw_root) / key[0] / "loops" / key[1]
        if key not in recs:
            recs[key] = {int(r["a"]): r for r in records.read_jsonl(d / "proposals.jsonl")}
        rec = recs[key][int(row["a"])]
        run_dir = Path(row["_run_dir"])
        if str(run_dir) not in units:
            units[str(run_dir)] = read_units(run_dir)
        for p in (d / "proposals.jsonl", d / rec["arrays_path"],
                  run_dir / units[str(run_dir)][row["projection_unit"]]["arrays"]):
            out.setdefault(os.path.abspath(p), p)
    return [out[k] for k in sorted(out)]


# the reading ----------------------------------------------------------------------------------------------------------
def read_projection(runlist: Path, *, runlist_sha256: str, scm_out: Path, scm_reps: Path, copies_root: Path,
                    occam_run_dir: Path, design_config: Path, raw_root: Path, B: int = pf.PROJECTION_B,
                    also_B: Sequence[int] = (), settings_sha256: str = pf.OCCAM_SETTINGS_SHA256,
                    prereg_sha256: str | None = pf.FROZEN_PREREG_SHA256, settings=None,
                    sample_seed: str | None = None) -> dict:
    """The projection's reading at ``B`` (B = 32, B10's) and, for each of ``also_B``, its exploratory reading (module
    docstring, steps 1-6). Returns ``summary`` (summary.json's body) and ``provenance`` (meta.json's inputs).
    ``settings_sha256``, ``prereg_sha256``, ``settings`` and ``sample_seed`` are for tests only (the CLI passes the
    confirmatory values; ``settings`` and ``sample_seed`` None build the designed sets with ``g3_b6.designed_sets``)."""
    if not isinstance(B, int) or any(not isinstance(b, int) for b in also_B) or B in also_B \
            or len(set(also_B)) != len(also_B):
        raise Refused("arguments", f"B {B!r} and also_B {list(also_B)!r}: distinct integers")
    # (1) the run-id list, B6's block and its copies
    runlist = Path(runlist)
    if not runlist.is_file():
        raise Refused("runlist-sha256", f"{runlist.name} is not a file")
    rl_sha = sha_file(runlist)
    if rl_sha != runlist_sha256:
        raise Refused("runlist-sha256", f"{runlist.name}: sha256 {rl_sha}, not {runlist_sha256}")
    try:
        rl = json.loads(runlist.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Refused("runlist", f"{type(e).__name__}: {e}") from None
    if not isinstance(rl, dict) or not isinstance(rl.get("b6"), dict):
        raise Refused("runlist", "not a JSON object with a b6 block")
    b6 = rl["b6"]
    if b6.get("scm_evaluation_run_id") != EVAL_RUN_ID:
        raise Refused("runlist", f"b6.scm_evaluation_run_id is {b6.get('scm_evaluation_run_id')!r}, not "
                                 f"{EVAL_RUN_ID!r}")
    if b6.get("input_runs") != list(INPUT_RUNS):
        raise Refused("runlist", f"b6.input_runs are {b6.get('input_runs')!r}, not {list(INPUT_RUNS)!r}")
    reps = rl.get("replacements")
    if not isinstance(reps, list) or any(not isinstance(r, dict) or not isinstance(r.get("run_id"), str) for r in reps):
        raise Refused("runlist", "replacements is not a list of objects with a run_id")
    copies = b6.get("copies")
    if not isinstance(copies, dict) or copies != COPIES_SHA256:
        raise Refused("copies", f"b6.copies {copies!r} is not B6's recorded copies {COPIES_SHA256!r}")
    copy_files = {}
    for key in sorted(copies):
        f = Path(copies_root) / key
        if not f.is_file():
            raise Refused("copies", f"{key}: no copy under the copies root")
        got = sha_file(f)
        if got != copies[key]:
            raise Refused("copies", f"{key}: sha256 {got}, not the recorded {copies[key]}")
        copy_files[key] = f
    design_config = Path(design_config)
    if not design_config.is_file():
        raise Refused("design-config", f"{design_config.name} is not a file")
    dc_sha = sha_file(design_config)
    if dc_sha != DESIGN_CONFIG_SHA256:
        raise Refused("design-config", f"{design_config.name}: sha256 {dc_sha}, not {DESIGN_CONFIG_SHA256}")

    # (2) the evaluation as one run, B6's, after B7's version check
    with _stage("evaluation"):
        from analysis.g3_runner import results_copies

        ev = pf.load_evaluation(Path(scm_out), Path(scm_reps), copies=results_copies(copies))
        run = pf._check_run(ev, EVAL_RUN_ID, WHAT)
        version = pf.check_export_version(ev, seed_namespace="scm", primary=True)

    # (3) the designed sets on B6's input runs and the grid's design config
    with _stage("designed-sets"):
        if settings is None and sample_seed is None:
            designed = g3_b6.designed_sets(Path(raw_root), b6["input_runs"], design_config)
        else:
            designed = pf.designed_edit_sets(Path(raw_root), list(b6["input_runs"]), [design_config],
                                             settings=settings, sample_seed=sample_seed)
        loop_list_now = g3_b6.loop_list_sha256(designed)

    # (4) B12: the confirmatory decide output, from B6's copies
    with _stage("occam-decide"):
        decisions = pf.load_occam_decide([{
            "decisions": copy_files[OCCAM_DECISIONS], "decisions_sha256": copies[OCCAM_DECISIONS],
            "results": copy_files[OCCAM_RESULTS], "results_sha256": copies[OCCAM_RESULTS],
            "run_dir": Path(occam_run_dir)}], ev, settings_sha256=settings_sha256, prereg_sha256=prereg_sha256)

    # (5)-(6) the subsample, then per B its scores and reading, never pooled across B (B10)
    readings: dict[int, dict] = {}
    scored_rows: list[Mapping] = []
    with _stage("projection"):
        sub = pf.projection_subsample(designed)
        pair = pf.projection_t_pair(Path(raw_root))
        for b in (B, *also_B):
            scores = pf.projection_scores(decisions, sub, pair, B=b)
            readings[b] = pf.projection_reading(scores, designed, ev, replacements=[r["run_id"] for r in reps],
                                                run_id=EVAL_RUN_ID)
            scored_rows += [v["row"] for v in scores["scored"].values()]
    with _stage("projection"):
        loop_files = _arrays_read(scored_rows, Path(raw_root))

    summary = dict(readings[B])
    if also_B:
        summary["exploratory_by_B"] = {b: readings[b] for b in also_B}
    occam_dir = Path(occam_run_dir)
    named = [runlist, design_config, *(copy_files[k] for k in sorted(copy_files)),
             Path(scm_out) / "summary.json", Path(scm_out) / "meta.json",
             Path(scm_reps) / "replicates.json", Path(scm_reps) / "replicates.npz",
             occam_dir / "meta.json", occam_dir / "units.jsonl", occam_dir / "decisions.jsonl"]
    provenance = {
        "runlist": {"path": rel(runlist), "sha256": rl_sha},
        "prereg": {"export": ev.rp.index.get("prereg_sha256"), "export_chain_position": version["chain_position"],
                   "checkout": sha_file(REPO / "PREREG.md") if (REPO / "PREREG.md").is_file() else None},
        "evaluation": {"run_id": run["run_id"], "export_fingerprint": run["export"],
                       "replicates_json_sha256": (ev.meta.get("replicates") or {}).get("json_sha256"),
                       "B": ev.rp.index.get("B"), "out": rel(scm_out), "replicates": rel(scm_reps)},
        "copies": {k: {"path": rel(copy_files[k]), "sha256": copies[k]} for k in sorted(copies)},
        "occam": {"run_dir": rel(occam_dir), "settings_sha256": settings_sha256,
                  "sessions_prereg_sha256": prereg_sha256},
        "design_config": {"path": rel(design_config), "sha256": dc_sha,
                          "runlist_names": _plain_path(b6.get("design_config"))},
        "designed": {"input_runs": list(designed["run_ids"]), "design_sha256": designed["design_sha256"],
                     "loop_sample_seed": designed["loop_sample_seed"], "loop_states": dict(designed["loop_states"]),
                     "loop_list_sha256": {"runlist": b6.get("loop_list_sha256"), "now": loop_list_now}},
        "replacements": [r["run_id"] for r in reps],
        "raw_root": rel(raw_root),
        "B": B, "also_B": list(also_B), "bootstrap_replicates": pf.PROJECTION_BOOTSTRAP,
        "inputs": [_file(p) for p in named if p.is_file()],
        "loop_files": [_file(p) for p in loop_files],
    }
    return {"summary": summary, "provenance": provenance}


# the outputs ----------------------------------------------------------------------------------------------------------
NOT_SHOWN = (
    "It is exploratory and descriptive (PREREG sections 7.2, 7.3 and 8; B10-B12): it tests no claim, enters no Holm "
    "or Benjamini-Hochberg family, and the projection is not one of section 7.2's ten ranked gates.",
    "It covers only Occam's subsample of the shared loop sample's accepted edits (planned at about 500 edits) of the "
    "luna F1 grid on the SCM instances: nothing about real data, other arms, other proposers or the edits outside the "
    "subsample.",
    "The mean is over the edits with a projection. An edit whose reproductions all failed has no projection and is "
    "counted, not scored, and pending edits are counted, not scored, so the mean is conditional on a reproduction "
    "having run.",
    "It compares the projection with the child only, not with the parent, and no loop ever deployed a projection: it "
    "does not show what an agent loop that deployed projections would have reached.",
    "Each n is read on its own, and each B on its own (B10): no reading pools n values or B values, and the B = 0, 16 "
    "and 64 readings, when shown, are exploratory beside B = 32's.",
    "The interval is a two-stage bootstrap over the frame's instances and loops at one n (B11); it is not a test, and "
    "intervals at different n or B are not adjusted for being read together.",
    "This command-line wrapper was written after G3 (2026-11-28); the scoring functions it calls were committed "
    "before first use (analysis/post_freeze.py, decisions :3662-3666).",
)


def _f(x, d: int = 6) -> str:
    return "—" if x is None else f"{x:+.{d}f}"


def _table(per_n: Mapping) -> list[str]:
    L = ["| n | Subsample edits | With a projection | No projection | Pending | Frame loops | Frame instances | "
         "Mean (nats) | 95% interval | Replicates | Dropped | Seed string |",
         "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for n in sorted(per_n, key=int):
        r = per_n[n]
        lo, hi = (r["ci95"] or [None, None])[:2]
        L.append(f"| {n} | {r['subsample_edits']} | {r['with_projection']} | {r['no_projection']} | {r['pending']} | "
                 f"{r['frame_loops']} | {r['frame_instances']} | {_f(r['mean'])} | [{_f(lo)}, {_f(hi)}] | "
                 f"{r['replicates']} | {r['dropped']} | `{r['seed_string']}` |")
    return L


def _block(title: str, reading: Mapping) -> list[str]:
    L = [f"## {title}", "", f"- Label: {reading['label']}.", f"- Role: {reading['role']}.", ""]
    L += _table(reading["per_n"])
    if "without_replacements" in reading:
        L += ["", "Without the approved replacements' loops (B12, as section 9.1 does for the primary analysis):", ""]
        L += _table(reading["without_replacements"])
    return L + [""]


def render_md(summary: Mapping, *, run_id: str, provenance: Mapping) -> str:
    """summary.md: a table per B (B = 32 first, then each exploratory B), then "What this does not show"."""
    ev = provenance["evaluation"]
    L = ["# The Occam projection (R36): exploratory", "",
         f"Run `{run_id}`. Exploratory and descriptive (PREREG section 7.3; B10-B12): T(child) − T(projection) per n, "
         "read once from B6's copies of the confirmatory Occam decide output.", "",
         f"- Unit: {summary['unit']}.",
         f"- The evaluation read: `{ev['run_id']}` (export fingerprint `{ev['export_fingerprint']}`); its frame is "
         "every done loop of the shared loop sample it evaluated (B11).",
         f"- Bootstrap (B11): instances, then loops within each drawn instance; {pf.PROJECTION_BOOTSTRAP:,} replicates "
         "from `analysis.inference.weights`' stream; 95% equal-tailed percentile interval; a replicate that draws no "
         "projected edit is dropped and counted.",
         "- Inputs and their sha256: `meta.json`.", ""]
    L += _block(f"B = {summary['B']}", summary)
    for b, reading in (summary.get("exploratory_by_B") or {}).items():
        L += _block(f"Exploratory: B = {b} (not pooled with any other B)", reading)
    L += ["## What this does not show", ""] + [f"- {t}" for t in NOT_SHOWN]
    return LF.join(L) + LF


def _json_text(obj) -> str:
    from analysis import loop_summary as ls

    return json.dumps(ls.committed(obj), indent=1, sort_keys=True) + LF


def _threads() -> dict:
    from threadpoolctl import threadpool_info

    return {"threadpoolctl": sorted(({k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                                     for p in threadpool_info()), key=lambda p: json.dumps(p, sort_keys=True))}


def _packages() -> dict:
    import numpy
    import scipy
    import threadpoolctl

    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def write_outputs(out: Path, res: Mapping, *, run_id: str, command: str, started: str, err: Path, cpu0: float,
                  wall0: float) -> dict:
    """summary.json, summary.md and meta.json in ``out``, which must not exist; returns each file's sha256."""
    from gates.common import git_info

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    shas = {}
    (out / "summary.json").write_text(_json_text(res["summary"]), encoding="utf-8", newline=LF)
    shas["summary.json"] = sha_file(out / "summary.json")
    md = render_md(json.loads(_json_text(res["summary"])), run_id=run_id, provenance=res["provenance"])
    (out / "summary.md").write_text(md, encoding="utf-8", newline=LF)
    shas["summary.md"] = sha_file(out / "summary.md")
    g = git_info()
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "readings": ["R36"], "role": "exploratory",
            "script": SCRIPT, "script_sha256": sha_file(REPO / SCRIPT),
            "post_freeze_sha256": sha_file(REPO / POST_FREEZE),
            "written_after_g3": NOT_SHOWN[-1], "command": command,
            "git_commit": g.get("git_commit"), "git_dirty": g.get("git_dirty_tracked"),
            "git_untracked_code": g.get("git_untracked_code"),
            **({"git_error": g["error"]} if g.get("error") else {}),  # why the git state is None, if unreadable
            **res["provenance"],
            "threads": _threads(), "packages": _packages(), "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "cpu_seconds": time.process_time() - cpu0,
            "wall_seconds": time.perf_counter() - wall0, "exit_reason": "done", "tokens": 0, "cost_usd": 0.0,
            "paid_calls": 0, "raw_log": rel(err), "outputs_sha256": dict(shas)}
    (out / "meta.json").write_text(_json_text(meta), encoding="utf-8", newline=LF)
    shas["meta.json"] = sha_file(out / "meta.json")
    return shas


# the command line -----------------------------------------------------------------------------------------------------
class _ArgumentError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # a fixed console line instead of argparse's usage text
        raise _ArgumentError(message)


def _write_err(err: Path, text: str) -> None:
    from harness.runner import scrub

    try:
        err.parent.mkdir(parents=True, exist_ok=True)
        with open(err, "a", encoding="utf-8", newline=LF) as f:
            f.write(scrub(text))
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    """``run``: the projection's reading (module docstring)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    console = sys.stdout
    started, cpu0, wall0 = datetime.now(timezone.utc).isoformat(), time.process_time(), time.perf_counter()

    def say(line: str) -> None:
        console.write(line + LF)
        console.flush()

    ap = _Parser(description=__doc__.split(LF)[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_Parser)
    r = sub.add_parser("run", help="the projection's reading at B = 32 (and, with --also-B, exploratory B values)")
    r.add_argument("--run-id", required=True)
    r.add_argument("--runlist", type=Path, required=True)
    r.add_argument("--runlist-sha256", required=True)
    r.add_argument("--scm-eval-out", type=Path, required=True, help="results/gates/m2-eval-scm")
    r.add_argument("--scm-replicates", type=Path, required=True, help="results/raw/gates-eval/m2-eval-scm")
    r.add_argument("--copies-root", type=Path, required=True, help="results/raw/gates-eval/m2-eval-scm/inputs")
    r.add_argument("--occam-run-dir", type=Path, required=True, help="results/raw/gates/m2-occam")
    r.add_argument("--design-config", type=Path, required=True, help="harness/configs/m2-f1-grid.json")
    r.add_argument("--raw-root", type=Path, required=True, help="results/raw/loops")
    r.add_argument("--out", type=Path, required=True, help="results/occam-projection/<run_id> (must not exist)")
    r.add_argument("--err", type=Path, required=True, help="the refusal's detail (must not exist)")
    r.add_argument("--also-B", default=None, help="exploratory B values from 0,16,64 (B10: labelled, never pooled)")
    try:
        a = ap.parse_args(argv)
    except _ArgumentError:
        say("refused: arguments")
        return 2
    err = Path(a.err)
    if err.exists():
        say("refused: err-exists")
        return 2
    command = recorded_command(argv)
    captured_out, captured_err = io.StringIO(), io.StringIO()
    caught: list = []

    def library_output() -> str:  # what the libraries printed or warned: --err only, never the console
        return captured_out.getvalue() + captured_err.getvalue() + "".join(
            f"{w.category.__name__}: {w.message}{LF}" for w in caught)

    try:
        if not RUN_ID_RE.fullmatch(a.run_id):
            raise Refused("arguments", f"--run-id {a.run_id!r} is not a run id")
        if not SHA_RE.fullmatch(a.runlist_sha256):
            raise Refused("arguments", "--runlist-sha256 is not 64 lower-case hex")
        also = parse_also_b(a.also_B)
        if Path(a.out).name != a.run_id:
            raise Refused("output-name", f"--out's folder name {Path(a.out).name!r} is not --run-id {a.run_id!r}")
        if Path(a.out).exists():
            raise Refused("output-exists", f"{rel(a.out)} exists already")
        with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err), \
                warnings.catch_warnings(record=True) as recorded:
            caught = recorded
            warnings.simplefilter("always")
            res = read_projection(a.runlist, runlist_sha256=a.runlist_sha256, scm_out=a.scm_eval_out,
                                  scm_reps=a.scm_replicates, copies_root=a.copies_root, occam_run_dir=a.occam_run_dir,
                                  design_config=a.design_config, raw_root=a.raw_root, B=pf.PROJECTION_B, also_B=also,
                                  settings_sha256=OCCAM_SETTINGS_SHA256, prereg_sha256=SESSIONS_PREREG_SHA256)
            try:
                shas = write_outputs(Path(a.out), res, run_id=a.run_id, command=command, started=started, err=err,
                                     cpu0=cpu0, wall0=wall0)
            except Exception as e:  # noqa: BLE001
                raise Refused("output-folder", f"{type(e).__name__}: {e}") from e
    except Refused as e:
        _write_err(err, f"refused: {e.code}{LF}{e.detail}{LF}{traceback.format_exc()}{library_output()}")
        say(f"refused: {e.code}")
        return 2
    except Exception:  # noqa: BLE001 - a fixed line; the traceback goes to --err
        _write_err(err, f"refused: error{LF}{traceback.format_exc()}{library_output()}")
        say("refused: error")
        return 2
    extra = library_output()
    if extra:
        _write_err(err, f"done, with library output:{LF}{extra}")
    say(f"wrote {rel(a.out)}")  # relative to the repository root, so no absolute or home path reaches the console
    for name in ("summary.json", "summary.md", "meta.json"):
        say(f"{name} sha256: {shas[name]}")
    say("done")
    return 0


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):  # single-threaded (CLAUDE.md: single-threaded workers), as anchor/run_anchor.py
        raise SystemExit(main())
