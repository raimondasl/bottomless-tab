"""R42's gate readings on non-grid edits (docs/g3-runbook.md, R42 and Gap 19): the score-only gates on the accepted
edits of the F1-arm loops that the gate evaluation leaves out, one input run per call. **Exploratory.**

    uv run python -m analysis.m4_nongrid_gates --run-id <id> --input-run <loop run id> --prereg-version <sha256>
        [--raw-root DIR] [--bootstrap 2000] --out DIR

**Why it is exploratory and why new code.** The gate evaluation's input runs are the luna F1 grid only, and "D2,
K = 300, GLM-5.3, F0, F3 and control loops stay outside the gate evaluation, exploratory at most" (PREREG.md:803,
:1048); "any gate reading on D2, K = 300, GLM-5.3, F0, F3 or control edits" carries the exploratory label
(PREREG.md:1159). ``gates.evaluate`` has no path to these edits: its one scope check skips them
(``gates.common.scope_miss`` inside ``_iter_loops``, gates/evaluate.py:1281), and ``EvalSettings`` refuses other values
of its frozen choices (PREREG.md:835). This module reads the loops itself and hands them to the evaluator's own
functions, unchanged. It decides no claim, sits outside Holm and BH, and is labelled exploratory in every output.

**Steps** (the frozen functions imported as they are):
1. ``gates.evaluate.require_frozen_prereg`` on ``--prereg-version``, as ``load_loops`` calls it
   (gates/evaluate.py:1260), before any loop record is opened; an ``--out`` that already holds a ``summary.json`` is refused before it.
2. The settings: ``EvalSettings(bootstrap=B, seed_namespace="scm")``, B = 2,000 by default; every other field at its
   frozen value, checked, and round-tripped through ``analysis.g3_runner.eval_settings`` (``frozen_settings``). Its
   scope fields keep the grid's frozen values and are not applied here (they act in ``load_loops`` only, which this
   module does not call); ``GateSettings()`` at its frozen values.
3. Every started loop of the one input run, by ``gates.common.iter_loops`` (gates/common.py:279), is checked before
   anything else is done with it (``check_loop``). Refused, so the call ends with nothing written:
   - a loop of a gated arm (``harness.rules.is_gated``: M3's online gated arms);
   - a loop of any arm other than F1: the edit set is F1-only (``gates.is_edit``, gates/__init__.py:38-42), so F0 and
     F3 edits are out of scope;
   - a loop whose proposer is not an LLM (proposer kind other than "llm"). The control loops (C2, C3 and C5) are
     F1-arm loops with host proposers (harness/configs/m2-controls.json, m2-c5-mixes.json), so the arm check alone
     would not keep their edits out; this check does, and it is the one check here that the task spec did not name
     (its premise "control edits ... not F1 arm" does not hold for these configs);
   - a loop of the luna F1 grid, the loops ``scope_miss`` takes under the frozen scope (gates/common.py:324): those go
     through ``gates.evaluate``.
   So F0, F3 and control edits are out of scope here; a reading of them needs the researcher's definition of their
   edit set.
4. Done loops only (``done_only``, PREREG.md:806); a loop not done is skipped and counted. The data namespace must
   match the seed namespace ("scm": ``gates.evaluate.check_seed_namespace``). Each kept loop becomes gate inputs by
   ``gates.evaluate.loop_input`` (gates/evaluate.py:1324), the evaluator's own record reader.
5. ``gates.evaluate.build_table`` (:435) with an empty results list, so only the score-only gates are computed
   (``gates.scores``: greedy, effect-size k = 0.5, 1 and 2, split-validation, Thresholdout, REUSE and its sign route,
   Bonferroni and its McNemar route). The judge, replay and Occam gates never ran on these edits, so their rows and
   the Occam-fresh-seed pair are absent (the pair is reported as not evaluated).
6. ``gates.evaluate.evaluate`` (:901): every stratum on one joint two-stage cluster bootstrap. The seed string is the
   frozen ``20261016/bootstrap/scm/joint`` of the grid's evaluation, reused here (disclosed in every output; for an
   exploratory reading this is acceptable). Several loops in one (instance, draw) cell and n are not refused
   (``gates.evaluate.run`` allows them in an exploratory run); their most is recorded.

**Outputs** (in ``--out``): ``summary.json``, the evaluator's summary plus ``exploratory``, ``role``, ``input_run``,
``loops_used``, ``settings`` and ``bootstrap_seed`` (and the counts and notes beside them); ``summary.md``; and
``meta.json``, with the git state, the PREREG version and sha256, every input file's path and sha256 (each loop's
spec.json, loop.json, proposals.jsonl and the arrays.npz files ``loop_input`` reads), the per-loop fields of CLAUDE.md
"Results files", the settings, the code's and uv.lock's sha256, package versions, times, the command and the exit
reason. Paths are relative to the repository root, compared as given before any junction or link is resolved (each
loop folder both relative to the raw root, ``dir``, and to the repository root, ``path``; whether the raw root was the
default ``gates.evaluate.RAW_ROOT``, ``raw_root_default``); a path outside the repository is written as ``<outside the
repository>/<name>``, never in full.

**What it prints:** fixed lines only: the count of loops used and of loops skipped, and for each file ``wrote <path>``
and ``<name> sha256: <hex>``. Never an estimate, interval, rate, edit count or gain. A refusal prints ``refused:
<reason>`` on stderr and exits 2; the reason passes through ``scrub``, so the raw root, ``--out`` and the repository
root appear as ``rel`` writes them and any other absolute path as ``<path>``.

**What it does not show** (``DOES_NOT_SHOW``): each comparison is the per-edit offline approximation against the
logged parent (PLAN §10), not what a gated loop would have done; K = 300 loops' edits run to K = 300, so their AUC and
FPR are not comparable with the grid's K = 100 edit set; GLM-5.3 against luna is a model comparison, for the
publication only (CLAUDE.md, "Employer sensitivity").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from bottomless.seeds import REPO_ROOT
from gates import EDIT_ARM, is_edit
from gates import common as gc
from gates import evaluate as gev
from gates.prereg import PREREG_PATH, PreregRefused
from gates.scores import GateSettings, gate_names
from harness.config import LoopSpec

EXPERIMENT = "m4-nongrid-gates"
SCRIPT = "analysis/m4_nongrid_gates.py"
MODULE = "analysis.m4_nongrid_gates"
RAW_ROOT = gev.RAW_ROOT
LF = "\n"
OUTSIDE = "<outside the repository>"
DEFAULT_BOOTSTRAP = 2000
SEED_NAMESPACE = "scm"
FREE_FIELDS = ("bootstrap",)  # the one EvalSettings field a call may set; every other stays at its frozen value
PROPOSER_KINDS = ("llm",)  # the proposer kinds read (step 3: the controls' host proposers are refused)
ROLE = "exploratory gate reading on non-grid edits (PREREG.md:1159)"
LABEL = "exploratory"
SUMMARY, SUMMARY_MD, META = "summary.json", "summary.md", "meta.json"
SCOPE_TEXT = ("every done loop of the input run whose arm is F1 and whose proposer is an LLM, and which the frozen "
              "scope of the gate evaluation (the luna F1 grid: D1, K = 100, proposer model exactly gpt-6-luna; "
              "gates.common.scope_miss) leaves out; a loop of a gated arm, of any other arm, with a non-LLM proposer "
              "(the controls) or of the grid is refused. EvalSettings' scope fields keep the grid's frozen values "
              "and are not applied here (they act only in gates.evaluate.load_loops, which this module does not "
              "call).")
SEED_NOTE = ("the joint draw reuses the frozen 'scm' seed string of the grid's evaluation "
             "(20261016/bootstrap/scm/joint); acceptable for an exploratory reading, and disclosed")
DOES_NOT_SHOW = (
    "Exploratory: these edits are outside the gate evaluation (PREREG.md:803, :1048, :1159); the reading decides no "
    "claim, sits outside Holm and BH, and is no test of any hypothesis.",
    "Each comparison is per edit against the logged parent (PLAN §10's offline approximation); it does not show what "
    "a gated loop would have done.",
    "Only the score-only gates are read: the judge, fresh-seed replay, training-CV and Occam gates never ran on these "
    "edits, and the Occam-fresh-seed pair is not evaluated.",
    "K = 300 loops' edits run to K = 300, so their AUC and FPR are not comparable with the grid's K = 100 edit set.",
    "F0, F3 and control edits are not read: F0 and F3 loops are not of the F1 arm, the controls' proposers are not "
    "LLMs, and their edit sets are for the researcher to define.",
    "A comparison of GLM-5.3 with luna is a model comparison, for the publication only (CLAUDE.md, \"Employer "
    "sensitivity\").",
    "The bootstrap draws from the same seeded stream as the grid's evaluation: " + SEED_NOTE + ".",
)


class NonGridRefused(gev.EvalRefused):
    """The input cannot be read as a non-grid gate reading."""


# paths and hashes -----------------------------------------------------------------------------------------------------
def rel(p: Path | str | None) -> str | None:
    """A path relative to the repository root (POSIX form); a path outside it as ``<outside the repository>/<name>``,
    so no absolute or home path is written. The path as given (made absolute, ``..`` folded, nothing resolved) is
    compared first, so a folder under the checkout that is a junction or link to elsewhere (e.g. ``results/raw``)
    keeps its place in the checkout; only then the resolved path."""
    if p is None:
        return None
    p = Path(p)
    for q in (lambda: Path(os.path.abspath(p)), p.resolve):
        try:
            return q().relative_to(REPO_ROOT).as_posix()
        except (ValueError, OSError):
            continue
    return f"{OUTSIDE}/{p.name}"


# an absolute path's start, as analysis/g3_screen.py's PATH_RES finds it (drive, UNC, POSIX), to the next space or quote
ABS_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\s'\"]*"
                      r"|(?<![A-Za-z0-9._~\\-])\\\\[^\s'\"]+"
                      r"|(?<![A-Za-z0-9._~:-])/(?:home|Users|root|mnt|media|tmp|var|etc|opt|srv|usr|run|proc|private|"
                      r"Volumes|cygdrive|[A-Za-z])/[^\s'\"]*")


def scrub(msg: str, *paths: Path | str | None) -> str:
    """A refusal's text for stderr: each of ``paths`` and the repository root (as given, absolute and resolved, in
    either separator) replaced by its ``rel`` form, longest first; then any other absolute path by ``<path>``. The
    library's messages may name absolute folders (``gates.common.iter_loops``, ``gates.evaluate.loop_input``)."""
    subs: dict[str, str] = {}
    for p in (*paths, REPO_ROOT):
        if p is None:
            continue
        p = Path(p)
        forms = [Path(os.path.abspath(p))]
        try:
            forms.append(p.resolve())
        except OSError:
            pass
        for q in forms:
            for s in (str(q), q.as_posix()):
                subs.setdefault(s, str(rel(q)))
    for s in sorted(subs, key=len, reverse=True):
        msg = msg.replace(s, subs[s])
    return ABS_PATH.sub("<path>", msg)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


# settings -------------------------------------------------------------------------------------------------------------
def frozen_settings(bootstrap: int = DEFAULT_BOOTSTRAP) -> gev.EvalSettings:
    """``EvalSettings(bootstrap=B, seed_namespace="scm")`` with every other field at its frozen value (the defaults,
    approved 2026-10-15 and frozen with PREREG), checked field by field and round-tripped through
    ``analysis.g3_runner.eval_settings`` (analysis/g3_runner.py:826-849)."""
    if isinstance(bootstrap, bool) or not isinstance(bootstrap, int) or bootstrap < 1:
        raise NonGridRefused(f"--bootstrap is a positive integer, not {bootstrap!r}")
    from analysis.g3_runner import eval_settings

    s = gev.EvalSettings(bootstrap=bootstrap, seed_namespace=SEED_NAMESPACE)
    d, frozen = s.to_json(), gev.EvalSettings().to_json()
    moved = sorted(k for k in d if k not in FREE_FIELDS and _canon(d[k]) != _canon(frozen.get(k)))
    if moved or set(d) != set(frozen):
        raise NonGridRefused(f"the evaluator settings differ from the frozen ones beyond {FREE_FIELDS}: {moved}")
    try:
        back = eval_settings(d)
    except ValueError as e:
        raise NonGridRefused(f"the evaluator settings do not round-trip: {e}") from None
    if back != s:
        raise NonGridRefused("the evaluator settings do not round-trip through EvalSettings")
    return s


def grid_scope() -> dict:
    """The gate evaluation's frozen loop filter (the luna F1 grid): ``scope_miss``'s keywords."""
    return gev.EvalSettings().scope


# the loops ------------------------------------------------------------------------------------------------------------
def check_loop(spec: LoopSpec, what: str) -> str:
    """Refuse a loop this reading does not take (module docstring, step 3); for one it takes, why the grid's scope
    leaves it out (``scope_miss``'s reason, e.g. "disclosure D2", "K 300", "proposer_model zai-org/GLM-5.3")."""
    from harness.rules import is_gated

    if is_gated(spec.arm):
        raise NonGridRefused(f"{what}: arm {spec.arm} is a gated arm; its edits are not read here")
    if spec.arm != EDIT_ARM:
        raise NonGridRefused(f"{what}: arm {spec.arm}: the edit set is F1-only (gates.is_edit); F0 and F3 edits are "
                             f"out of scope")
    if spec.proposer.kind not in PROPOSER_KINDS:
        raise NonGridRefused(f"{what}: proposer kind {spec.proposer.kind}: only LLM loops are read; control edits are "
                             f"out of scope")
    why = gc.scope_miss(spec, **grid_scope())
    if why is None:
        raise NonGridRefused(f"{what} is a loop of the luna F1 grid (gates.common.scope_miss takes it); grid loops are "
                             f"read by gates.evaluate")
    return why


def arrays_read(recs: Sequence[dict], arm: str, s: gev.EvalSettings, gs: GateSettings) -> list[str]:
    """The arrays files ``gates.evaluate.loop_input`` opens for one loop (its starter's, each edit's and each edit's
    parent's; with Thresholdout's "valid" queries every valid proposal's and its parent's), as paths relative to the
    loop folder, in attempt order."""
    by_a = {r["a"]: r for r in recs}
    used = {0}
    for r in recs:
        if r["a"] == 0:
            continue
        if is_edit(r, arm, s.edit_flag) or (gs.thresholdout_queries == "valid" and r["status"] == "valid"):
            used |= {int(r["a"]), int(r["parent_attempt"])}
    return [str(by_a[a]["arrays_path"]) for a in sorted(used)]


def new_report() -> dict:
    return {"used": [], "skipped": Counter(), "skipped_loops": [], "outside_grid": Counter(), "namespaces": set(),
            "science_hashes": set(), "spec_prereg_versions": set(), "headroom": set(), "full_scoring": set(),
            "not_started": 0}


def _loop_files(d: Path) -> dict:
    files = {name: sha_file(d / name) for name in ("spec.json", "loop.json", "proposals.jsonl") if (d / name).is_file()}
    return dict(sorted(files.items()))


def read_loops(input_run: str, raw_root: Path, s: gev.EvalSettings, gs: GateSettings,
               report: dict) -> Iterator[gev.LoopInput]:
    """The input run's loops this reading takes, one at a time, as gate inputs (module docstring, steps 3-4). Call it
    only after the PREREG guard (``reading`` does)."""
    raw_root = Path(raw_root)
    for d, spec_json, info, recs in gc.iter_loops(raw_root, input_run):
        spec = LoopSpec.from_json(spec_json)
        why = check_loop(spec, d.name)
        entry = {"loop": d.name, "dir": Path(d).relative_to(raw_root).as_posix(), "path": rel(d),
                 "files": _loop_files(d)}
        if s.done_only and not (info and info.get("done")):
            report["skipped"]["not done"] += 1
            report["skipped_loops"].append(entry)
            continue
        gev.check_seed_namespace(s.seed_namespace, spec_json["namespace"], d.name)
        report["namespaces"].add(spec_json["namespace"])
        report["science_hashes"].add(json.dumps(spec_json.get("science_hash"), sort_keys=True))
        report["spec_prereg_versions"].add(spec_json.get("prereg_version"))
        report["headroom"].add(spec_json.get("accept_predict_headroom"))
        report["full_scoring"].add(json.dumps(spec_json.get("full_scoring"), sort_keys=True))
        lp = gev.loop_input(d, spec_json, info, recs, s, gs)
        for p in arrays_read(recs, spec_json["arm"], s, gs):
            entry["files"][p] = sha_file(d / p)
        pr = spec_json.get("proposer") or {}
        entry.update(instance_id=spec_json["instance_id"], card_hash=spec_json.get("card_hash"),
                     namespace=spec_json["namespace"], n_val=int(spec_json["n_val"]), draw=spec_json.get("draw"),
                     arm=spec_json["arm"], disclosure=spec_json.get("disclosure"), K=int(spec_json["K"]),
                     max_attempts=spec_json.get("max_attempts"), proposer_label=pr.get("label"),
                     proposer_kind=pr.get("kind"), model_requested=pr.get("model"),
                     models_returned=sorted({r["model_returned"] for r in recs if r.get("model_returned")}),
                     reasoning_effort=pr.get("reasoning_effort"), history_window=spec_json.get("history_window"),
                     accept_precision=spec_json.get("accept_precision"),
                     feedback_digits=spec_json.get("feedback_digits"), outside_grid=why)
        report["used"].append(entry)
        report["outside_grid"][why] += 1
        yield lp
    base = raw_root / input_run / "loops"
    report["not_started"] = sum(1 for p in base.iterdir() if p.is_dir() and not (p / "spec.json").is_file())


# the reading ----------------------------------------------------------------------------------------------------------
def git_info() -> dict:
    """The commit and the git-state rule's flags (``harness.gitstate.git_state``: results/ changes are not dirty)."""
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": type(e).__name__}
    return {"commit": g["git_commit"], "dirty_tracked": g["git_dirty_tracked"],
            "untracked_code": g["git_untracked_code"]}


def packages() -> dict:
    import numpy
    import scipy

    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


def code_sha256() -> dict:
    files = [Path(__file__), REPO_ROOT / "analysis" / "g3_runner.py",
             *sorted((REPO_ROOT / "gates").glob("*.py"))]
    return {rel(p): sha_file(p) for p in files if p.is_file()}


def reading(run_id: str, input_run: str, *, prereg_version: str | None, raw_root: Path = RAW_ROOT,
            bootstrap: int = DEFAULT_BOOTSTRAP, prereg_path: Path = PREREG_PATH, check_git: bool = True,
            command: str | None = None) -> tuple[dict, dict]:
    """The reading (module docstring): (summary, meta). The PREREG guard runs first, before any record is opened."""
    started, cpu0, wall0 = datetime.now(timezone.utc).isoformat(), time.process_time(), time.perf_counter()
    guard = gev.require_frozen_prereg(prereg_version, prereg_path, check_git=check_git)  # as load_loops calls it
    if not isinstance(input_run, str) or not input_run:
        raise NonGridRefused("name exactly one --input-run")
    if not isinstance(run_id, str) or not run_id:
        raise NonGridRefused("--run-id is required")
    s = frozen_settings(bootstrap)
    gs = GateSettings()
    report = new_report()
    try:
        tab = gev.build_table(read_loops(input_run, Path(raw_root), s, gs, report), gs, ())
    except gc.Refused as e:  # iter_loops' refusal (no records for the run) is a SystemExit; made a plain refusal
        raise NonGridRefused(str(e)) from None
    ev = gev.evaluate(tab, s)
    seed = gev.bootstrap_seed(s)
    if ev["bootstrap_seed"] != seed["string"]:
        raise NonGridRefused("the evaluation's seed string is not the settings' (gates.evaluate.bootstrap_seed)")
    used = [e["loop"] for e in report["used"]]
    summary = {**ev, "exploratory": True, "label": LABEL, "role": ROLE, "input_run": input_run,
               "loops_used": used, "n_loops_used": len(used), "loops_skipped": dict(report["skipped"]),
               "loops_not_started": report["not_started"], "outside_grid": dict(sorted(report["outside_grid"].items())),
               "max_loops_per_cell_and_n": gev.max_loops_per_cell_and_n(tab), "score_only_gates": list(gate_names(gs)),
               "settings": s.to_json(), "gate_settings": gs.to_json(), "scope": SCOPE_TEXT,
               "bootstrap_seed": seed["string"],
               "bootstrap": {"B": s.bootstrap, "ci": s.ci, "seed": seed, "resampling": gev.RESAMPLING,
                             "note": SEED_NOTE},
               "does_not_show": list(DOES_NOT_SHOW)}
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "script": SCRIPT, "generated_by": SCRIPT,
            "command": command, "exploratory": True, "label": LABEL, "role": ROLE,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "git": git_info(),
            "prereg_version": guard["prereg_version"], "prereg_sha256": guard["prereg_sha256"],
            "prereg_path": rel(prereg_path), "input_run": input_run, "raw_root": rel(raw_root),
            "raw_root_default": os.path.abspath(raw_root) == os.path.abspath(RAW_ROOT),
            "raw_log": rel(Path(raw_root) / input_run),
            "inputs": {"loops": report["used"], "skipped_loops": report["skipped_loops"], "gate_results": [],
                       "note": "each loop's folder is given relative to raw_root (dir) and to the repository root "
                               "(path); its files are relative to the folder"},
            "loops": {"used": len(used), "skipped": dict(report["skipped"]), "not_started": report["not_started"],
                      "outside_grid": dict(sorted(report["outside_grid"].items())),
                      "namespaces": sorted(report["namespaces"]),
                      "science_hashes": sorted(report["science_hashes"]),
                      "spec_prereg_versions": sorted(report["spec_prereg_versions"], key=str),
                      "headroom": sorted(report["headroom"], key=str),
                      "full_scoring": sorted(report["full_scoring"])},
            "settings": s.to_json(), "gate_settings": gs.to_json(), "bootstrap_seed": seed["string"],
            "resampling": gev.RESAMPLING, "scope": SCOPE_TEXT, "code_sha256": code_sha256(),
            "uv_lock_sha256": sha_file(REPO_ROOT / "uv.lock") if (REPO_ROOT / "uv.lock").is_file() else None,
            "packages": packages(), "docker_image": None,
            "cpu_seconds": time.process_time() - cpu0, "wall_seconds": time.perf_counter() - wall0,
            "exit_reason": "done", "tokens": 0, "cost_usd": 0.0, "paid_calls": 0}
    return summary, meta


# output ---------------------------------------------------------------------------------------------------------------
def render(summary: Mapping, meta: Mapping) -> str:
    """summary.md: the label, what was read, what it does not show, and each stratum's gates as the evaluator's
    summary.md shows them."""
    st_ = summary["settings"]
    out = [f"# Non-grid gate reading `{meta['run_id']}` (exploratory)", "",
           f"**Exploratory.** Role: {ROLE}. A gate reading on edits outside the gate evaluation (PREREG.md:803, "
           ":1048); it decides no claim and sits outside Holm and BH.", "",
           f"- Input run: `{summary['input_run']}`; {summary['n_loops_used']} loops used, skipped "
           f"{json.dumps(summary['loops_skipped'])}, outside the grid by {json.dumps(summary['outside_grid'])}.",
           f"- PREREG: `{meta.get('prereg_version')}` (sha256 `{meta.get('prereg_sha256')}`).",
           f"- Loops read: {summary['scope']}",
           f"- Gates: the score-only gates ({', '.join(summary['score_only_gates'])}) on every edit by "
           f"`{st_['edit_flag']}` (gates.evaluate.build_table, no external results); reference gate "
           f"`{summary['reference_gate']}`; matched acceptance: each stratum's share accepted by the reference gate, "
           "ties at the threshold accepted fractionally.",
           f"- Bootstrap: {st_['bootstrap']} replicates, {int(round(100 * st_['ci']))}% percentile intervals, one "
           f"joint two-stage draw for every stratum (instances, then (instance, draw) cells); seed string "
           f"`{summary['bootstrap_seed']}`, the grid evaluation's frozen string, reused (disclosed).", "",
           "## What this does not show", ""]
    out += [f"- {x}" for x in summary["does_not_show"]]
    out.append("")
    for name, st in summary["strata"].items():
        out += [f"## {name}", "",
                f"{st['n_resolved']} edits with resolved labels ({st['n_unresolved']} unresolved), "
                f"{st.get('n_loops', 0)} loops, {st.get('n_cells', 'n/a')} (instance, draw) cells, "
                f"{st.get('n_instances', 0)} instances; share with dT > delta {gev._f(st.get('positive_share'))}.", "",
                "| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | "
                "Own-rule share | Own-rule FPR |",
                "|---|---:|---|---:|---|---|---|---:|---:|"]
        for g, e in st["gates"].items():
            if not e.get("n_edits"):
                out.append(f"| {g} | 0 | | | | | | | |")
                continue
            out.append(f"| {g}{' (subset)' if e['edit_set'] == 'subset' else ''} | {e['n_edits']} | "
                       f"{gev._ci(e, 'auc')} | {gev._f(e.get('matched_rate'))} | {gev._ci(e, 'matched_fpr')} | "
                       f"{gev._ci(e, 'matched_dfpr')} | {gev._ci(e, 'matched_gain')} | "
                       f"{gev._f(e.get('native_rate'))} | {gev._f(e.get('native_fpr'))} |")
        out.append("")
        for pname, p in st.get("pairs", {}).items():
            if p.get("missing"):
                out.append(f"- Pair `{pname}`: not evaluated; {', '.join(p['missing'])} never ran on these edits.")
        if st.get("pairs"):
            out.append("")
    return LF.join(out) + LF


def _write_json(path: Path, obj) -> str:
    Path(path).write_text(json.dumps(gev._committed(obj), indent=1) + LF, encoding="utf-8", newline=LF)
    return sha_file(path)


def write(out: Path, summary: dict, meta: dict) -> dict:
    """summary.json, summary.md, then meta.json (with the first two's sha256) in ``out``; their sha256."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shas = {SUMMARY: _write_json(out / SUMMARY, summary)}
    (out / SUMMARY_MD).write_text(render(gev._committed(summary), gev._committed(meta)), encoding="utf-8", newline=LF)
    shas[SUMMARY_MD] = sha_file(out / SUMMARY_MD)
    meta = {**meta, "outputs_sha256": dict(shas)}
    shas[META] = _write_json(out / META, meta)
    return shas


def run(run_id: str, input_run: str, *, prereg_version: str | None, out: Path, raw_root: Path = RAW_ROOT,
        bootstrap: int = DEFAULT_BOOTSTRAP, prereg_path: Path = PREREG_PATH, check_git: bool = True,
        command: str | None = None) -> tuple[dict, dict, dict]:
    """``reading`` then ``write``: (summary, meta, the files' sha256). An ``out`` that already holds a summary is
    refused before anything is read."""
    if (Path(out) / SUMMARY).exists():
        raise NonGridRefused(f"{rel(out)} already holds a summary; choose a new run id or --out")
    summary, meta = reading(run_id, input_run, prereg_version=prereg_version, raw_root=raw_root, bootstrap=bootstrap,
                            prereg_path=prereg_path, check_git=check_git, command=command)
    return summary, meta, write(Path(out), summary, meta)


def command_line(a: argparse.Namespace) -> str:
    """The command as run, its paths relative to the repository root (``rel``)."""
    return " ".join(["uv run python -m", MODULE, "--run-id", str(a.run_id), *[f"--input-run {r}" for r in a.input_run],
                     "--prereg-version", str(a.prereg_version), "--raw-root", str(rel(a.raw_root)), "--bootstrap",
                     str(a.bootstrap), "--out", str(rel(a.out))])


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"python -m {MODULE}", description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--input-run", action="append", default=[], help="the one loop run id (exactly one)")
    ap.add_argument("--prereg-version", required=True, help="sha256 of the frozen, committed PREREG.md")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if len(a.input_run) != 1:
            raise NonGridRefused("name exactly one --input-run")
        summary, meta, shas = run(a.run_id, a.input_run[0], prereg_version=a.prereg_version, out=a.out,
                                  raw_root=a.raw_root, bootstrap=a.bootstrap, command=command_line(a))
    except (PreregRefused, gev.EvalRefused, gc.Refused) as e:
        sys.stderr.write(f"refused: {scrub(str(e), a.raw_root, a.out)}{LF}")
        return 2
    sys.stdout.write(f"loops used: {meta['loops']['used']}; loops skipped (not done): "
                     f"{meta['loops']['skipped'].get('not done', 0)}{LF}")
    for name in (SUMMARY, SUMMARY_MD, META):
        sys.stdout.write(f"wrote {rel(Path(a.out) / name)}{LF}")
        sys.stdout.write(f"{name} sha256: {shas[name]}{LF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
