"""The PREREG freeze record: every value the PREREG freeze commit records, computed from the repository itself.

**What PREREG says the freeze commit records** (PREREG.md on ``m1/prereg-draft`` at ``f3620ae``, approved by the
researcher on 2026-10-18):

- section 5.4, "The template version": the template versions recomputed at the freeze commit, per machine and headroom
  setting as the grid pins them, with science_hash for each M2 proposer kind (``llm``, ``c2``, ``c3-random``,
  ``c3-tpe``, ``c5``) and the red-team hash beside them;
- section 7.2, "The rules freeze as implemented": the commit, the hash of ``gates/`` as its git tree id
  (``git rev-parse <commit>:gates``) with each runner's recorded ``code_sha256`` beside it, prompt version
  ``f90abca04714c88a…``, and the settings JSON of ``gates.evaluate`` for both seed namespaces (``scm``, ``real``) and of
  the replay, training-CV, Occam and judge commands, in a committed file whose sha256 the text records (here
  ``settings.json``);
- section 8, "The analysis code freezes by hash": the commit and the sha256 of ``analysis/inference.py``,
  ``analysis/mixed_model.py``, ``analysis/loop_summary.py`` and ``analysis/loop_replay.py``.

**The code state recorded** is ``CODE_COMMIT``, ``origin/main`` at ``fa669f0`` (the merge of PR #104: every pre-freeze
``gates/`` change is in). The script runs on a later commit that adds only this script, its test and its output, and
it refuses unless ``harness/``, ``gates/``, ``bottomless/``, ``controls/`` and the four analysis files are byte-identical
to ``CODE_COMMIT`` (``git diff --quiet``; ``bottomless/`` and ``controls/`` because the science hashes read files
there), so every value computed from the working tree is the value at ``CODE_COMMIT``.

**How each value is computed**, each by the code's own function, never re-implemented:

- template versions: ``harness.prompt.spec_template_version`` and ``harness.config.base_template_version``, the two
  functions ``harness.runner.pin_specs`` pins a spec with, for the N100 (no factor) without and with the predict
  headroom rule at 0.8, and for a 285H spec at the grid's factor 0.292 without and with it; each is also checked
  against ``harness.prompt.template_version`` and the module's four named constants, and the 285H values are compared
  with those at 0.303 (PREREG section 5.4: the factor's value is not hashed);
- science hashes, the red-team hash and, for reference only (not frozen), the infra hash, the draw-cache hash and the
  test-only ``scripted`` kind's science hash: ``harness.config``'s functions, with the manifest of every file they read;
- the gates: the tree id from git; each runner's ``code_sha256`` as its ``run`` records it (``gates.evaluate``: the
  sha256 of every ``gates/*.py``; ``gates.replay``, ``gates.occam`` and ``gates.judge``: ``gates.common.code_hash`` of
  the modules each names); ``gates.prompts.PROMPT_VERSION``; and the sha256 of the list ``gates.unfrozen`` prints;
- the settings: each command's settings as its CLI builds them, by the code's own constructors and readers
  (``gates.evaluate.EvalSettings`` and ``GateSettings``; ``settings_from_json`` of ``gates.replay``, ``gates.occam``
  and ``gates.judge``), with ``gates.common.settings_hash`` where the runner records one. A settings object read back
  through its command's ``settings_from_json`` must give the same settings (checked);
- the analysis files: sha256 of their bytes at ``CODE_COMMIT`` (``git cat-file``), equal to the working tree's.

**Refusals:** a tracked change anywhere (``git status --porcelain --untracked-files=no`` not empty), untracked code (the
git-state rule of ``harness.gitstate``), ``CODE_COMMIT`` not an ancestor of HEAD, any of the paths above not identical
to ``CODE_COMMIT``, and an existing output folder.

    uv run python -m analysis.prereg_freeze_record --run-id prereg-freeze-record-20261018

Writes ``results/prereg-freeze/<run_id>/record.json`` (every value), ``settings.json`` (the gate settings, one object
per command and seed namespace, canonical JSON), ``summary.md`` (readable tables, with settings.json's sha256) and
``meta.json``. Reads no loop record, makes no call and starts no container. It reads neither ``private/`` nor the master
seed: ``BLL_MACHINE`` is set to ``n100`` for this process when unset, so ``harness.machines`` (read by
``harness.slots`` at import) never opens ``private/machine_id``; no value recorded depends on the host's machine.
The only result files read are the red-team records' meta.json, for a descriptive cross-check in summary.md and
meta.json (not in record.json, so a later red-team run does not change the record).
"""

from __future__ import annotations

import os

os.environ.setdefault("BLL_MACHINE", "n100")  # before any harness import: harness.slots reads the declaration

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "prereg-freeze"
LF = "\n"
FORMAT = "bottomless-prereg-freeze-record-v1"
EXPERIMENT = "prereg-freeze"
SCRIPT = "analysis/prereg_freeze_record.py"
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

CODE_COMMIT = "fa669f026c5f17e903ceb2043462ace73833a013"
CODE_COMMIT_NOTE = ("origin/main at fa669f0, the merge of PR #104 (m1/gates-notes at 818a06f): every pre-freeze "
                    "gates/ change is in")
PREREG_SOURCE = ("PREREG.md on m1/prereg-draft at f3620ae (approved by the researcher on 2026-10-18): section 5.4 "
                 "'The template version', section 7.2 'The rules freeze as implemented', section 8 'The analysis "
                 "code freezes by hash'")
ANALYSIS_FILES = ("analysis/inference.py", "analysis/mixed_model.py", "analysis/loop_summary.py",
                  "analysis/loop_replay.py")
IDENTITY_PATHS = ("harness", "gates", "bottomless", "controls", *ANALYSIS_FILES)
M2_PROPOSER_KINDS = ("llm", "c2", "c3-random", "c3-tpe", "c5")  # PREREG section 5.4
HEADROOM = 0.8  # the grid's predict headroom rule (m1-pilot-luna-h80's 0.8)
GRID_FACTOR = 0.292  # the 285H grid's factor (the researcher's decision of 2026-10-17, item 1)
TRIAL_FACTOR = 0.303  # the factor set at G1, at which the 285H trial loops ran
# (label, machine, machine_time_factor, accept_predict_headroom): per machine and headroom setting, as the grid pins
TEMPLATE_ROWS = (
    ("N100 without the headroom rule", "n100", None, None),
    ("N100 with the headroom rule at 0.8", "n100", None, HEADROOM),
    ("285H at 0.292 without the headroom rule", "h285", GRID_FACTOR, None),
    ("285H at 0.292 with the headroom rule at 0.8", "h285", GRID_FACTOR, HEADROOM),
)
TEMPLATE_CONSTANTS = ("TEMPLATE_VERSION", "HEADROOM_TEMPLATE_VERSION", "SCALED_TEMPLATE_VERSION",
                      "SCALED_HEADROOM_TEMPLATE_VERSION")
# the prefixes PREREG's draft text cites for the same four (section 5.4), compared, never used as inputs
DRAFT_CITED_TEMPLATE = {"N100 without the headroom rule": "ca5ae763", "N100 with the headroom rule at 0.8": "d2c15dcf",
                        "285H at 0.292 without the headroom rule": "344ba880",
                        "285H at 0.292 with the headroom rule at 0.8": "66abc33e"}
DRAFT_CITED_PROMPT_VERSION = "f90abca04714c88a"  # section 7.2
# each runner's recorded code_sha256: the gate modules its run() hashes with gates.common.code_hash (the test checks
# that each runner's source still names exactly these)
RUNNER_CODE = {"gates.replay (fresh-seed and train-cv)": ("common.py", "replay.py"),
               "gates.occam": ("common.py", "occam.py", "paid.py", "prompts.py"),
               "gates.judge": ("common.py", "judge.py", "paid.py", "prompts.py")}
GAPS = (
    "gates.occam run and gates.judge run require a --settings file, and no committed settings file for the "
    "confirmatory Occam or judge runs exists at fa669f0. Recorded: the settings their code builds from an empty "
    "object (settings_from_json({})), which are the dataclass defaults, with the models the code pins (gates.paid.LUNA "
    "as describer and reproducer, gates.paid.HAIKU as judge: the researcher's choices of 2026-10-13, judge max_tokens "
    "of 2026-10-15). A confirmatory run's settings file must give these settings: its meta.json's settings_sha256 must "
    "equal the one recorded here.",
)
NOTES = (
    "gates.replay run takes an optional --settings file; none is committed, so the recorded settings are the "
    "defaults it uses without one (settings_from_json(gate, None)). This is the command's own default, not a gap in "
    "the values, but no file pins it.",
    "The grid's factor 0.292 is not in the code at fa669f0: harness.machines' h285 profile still holds 0.303, and "
    "the M2 configs at 0.292 come in their own PR (PREREG section 5.4, a [CODE] marker). The 285H template versions are "
    "computed at 0.292 by spec_template_version and are equal at 0.303, so that PR moves no template version unless it "
    "changes a template text (harness/prompt.py, the feedback texts in harness/rules.py, or the package versions in "
    "harness/sandbox-requirements.txt that the package line names).",
)


class Refused(SystemExit):
    """The record refuses (a clear message, no traceback)."""


# small helpers ------------------------------------------------------------------------------------------------------
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_run(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Refused(f"git {args[0]} failed: {type(e).__name__}") from None


def _git(*args: str) -> str:
    p = _git_run(*args)
    if p.returncode != 0:
        raise Refused(f"git {' '.join(args)} exited {p.returncode}: {p.stderr.decode(errors='replace')[:300]}")
    return p.stdout.decode("utf-8").strip()


def _git_bytes(*args: str) -> bytes:
    p = _git_run(*args)
    if p.returncode != 0:
        raise Refused(f"git {' '.join(args)} exited {p.returncode}: {p.stderr.decode(errors='replace')[:300]}")
    return p.stdout


def _git_yes(*args: str) -> bool:
    """A git command whose exit code is the answer: 0 yes, 1 no (``diff --quiet``, ``merge-base --is-ancestor``)."""
    p = _git_run(*args)
    if p.returncode not in (0, 1):
        raise Refused(f"git {' '.join(args)} exited {p.returncode}: {p.stderr.decode(errors='replace')[:300]}")
    return p.returncode == 0


def canonical(obj) -> bytes:
    """Canonical JSON: sorted keys, separators ',' and ':', UTF-8, one trailing LF."""
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + LF).encode("utf-8")


# git state ----------------------------------------------------------------------------------------------------------
def git_checks() -> dict:
    """The generating commit's state: what the refusals read, recorded in ``record["generated_at"]``."""
    from harness.gitstate import git_state

    status = [ln for ln in _git("status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip()]
    gs = git_state(REPO)
    return {"git_commit": _git("rev-parse", "HEAD"), "git_dirty_tracked": bool(status), "tracked_changes": status,
            "git_untracked_code": bool(gs["git_untracked_code"]), "untracked_code": list(gs["untracked_code"]),
            "code_commit": CODE_COMMIT,
            "code_commit_is_ancestor": _git_yes("merge-base", "--is-ancestor", CODE_COMMIT, "HEAD"),
            "identical_to_code_commit": {p: _git_yes("diff", "--quiet", CODE_COMMIT, "--", p) for p in IDENTITY_PATHS},
            "identity_command": f"git diff --quiet {CODE_COMMIT} -- <path>",
            "gates_tree_id_at_head": _git("rev-parse", "HEAD:gates")}


def refusals(state: dict) -> list[str]:
    bad = []
    if state["git_dirty_tracked"]:
        bad.append(f"tracked changes: {state['tracked_changes'][:5]}")
    if state["git_untracked_code"]:
        bad.append(f"untracked code: {state['untracked_code'][:5]}")
    if not state["code_commit_is_ancestor"]:
        bad.append(f"{CODE_COMMIT[:12]} is not an ancestor of HEAD")
    differ = [p for p, same in state["identical_to_code_commit"].items() if not same]
    if differ:
        bad.append(f"not byte-identical to {CODE_COMMIT[:12]}: {differ}")
    return bad


# the values ---------------------------------------------------------------------------------------------------------
def template_versions() -> dict:
    from harness import machines, prompt
    from harness.config import base_template_version

    constants = {name: getattr(prompt, name) for name in TEMPLATE_CONSTANTS}
    fresh = {"TEMPLATE_VERSION": prompt.template_version(),
             "HEADROOM_TEMPLATE_VERSION": prompt.template_version(headroom_rule=True),
             "SCALED_TEMPLATE_VERSION": prompt.template_version(scaled=True),
             "SCALED_HEADROOM_TEMPLATE_VERSION": prompt.template_version(headroom_rule=True, scaled=True)}
    name_of = {v: k for k, v in constants.items()}
    rows = []
    for label, machine, factor, headroom in TEMPLATE_ROWS:
        tv = prompt.spec_template_version(headroom, factor)
        base = base_template_version(headroom, factor)
        rows.append({"label": label, "machine": machine, "machine_time_factor": factor,
                     "accept_predict_headroom": headroom, "template_version": tv, "base_template_version": base,
                     "template_constant": name_of.get(tv), "base_constant": name_of.get(base) if base else None,
                     "prereg_draft_prefix": DRAFT_CITED_TEMPLATE[label],
                     "matches_prereg_draft_prefix": tv.startswith(DRAFT_CITED_TEMPLATE[label])})
    factor_check = {}
    for headroom in (None, HEADROOM):
        key = "without the headroom rule" if headroom is None else "with the headroom rule at 0.8"
        a = (prompt.spec_template_version(headroom, GRID_FACTOR), base_template_version(headroom, GRID_FACTOR))
        b = (prompt.spec_template_version(headroom, TRIAL_FACTOR), base_template_version(headroom, TRIAL_FACTOR))
        factor_check[key] = {"at_0.292": {"template_version": a[0], "base_template_version": a[1]},
                             "at_0.303": {"template_version": b[0], "base_template_version": b[1]},
                             "equal": a == b}
    parts = {"plain": sorted(prompt.template_parts()), "headroom_rule": sorted(prompt.template_parts(True)),
             "scaled": sorted(prompt.template_parts(scaled=True)),
             "scaled_headroom_rule": sorted(prompt.template_parts(True, scaled=True))}
    return {"how": "harness.prompt.spec_template_version(accept_predict_headroom, machine_time_factor) and "
                   "harness.config.base_template_version(accept_predict_headroom, machine_time_factor), as "
                   "harness.runner.pin_specs pins a spec",
            "rows": rows, "constants": constants,
            "constants_equal_fresh_template_version": constants == fresh,
            "factor_not_hashed_285h_0292_vs_0303": factor_check,
            "h285_profile_factor_at_code_commit": machines.PROFILES["h285"].time_factor,
            "template_parts": parts}


def code_hashes() -> dict:
    from harness import config

    missing = [k for k in M2_PROPOSER_KINDS if k not in config.PROPOSER_KINDS]
    if missing:
        raise Refused(f"M2 proposer kinds {missing} are not in harness.config.PROPOSER_KINDS {config.PROPOSER_KINDS}")
    files = set(config.REDTEAM_FILES) | set(config.INFRA_FILES) | set(config.SCIENCE_FILES)
    for k in config.PROPOSER_KINDS:
        files |= set(config.science_files(k))
    manifest = config.code_manifest(files)
    absent = sorted(p for p, d in manifest.items() if d is None)
    if absent:
        raise Refused(f"files the hashes list do not exist: {absent}")
    return {"proposer_kinds": list(config.PROPOSER_KINDS), "m2_proposer_kinds": list(M2_PROPOSER_KINDS),
            "science_hash": {k: config.science_hash(k) for k in M2_PROPOSER_KINDS},
            "redteam_hash": config.redteam_hash(),
            "for_reference_not_frozen": {"infra_hash": config.infra_hash(), "draw_cache_hash": config.draw_cache_hash(),
                                         "science_hash_scripted": config.science_hash("scripted")},
            "file_lists": {"science": list(config.SCIENCE_FILES),
                           "proposer": {k: list(config.science_files(k)[len(config.SCIENCE_FILES):])
                                        for k in config.PROPOSER_KINDS},
                           "redteam": list(config.REDTEAM_FILES), "infra": list(config.INFRA_FILES)},
            "code_manifest": manifest}


def gates_values() -> dict:
    from gates import common, prompts, unfrozen

    gates_py = sorted((REPO / "gates").glob("*.py"))
    files = {f"gates/{p.name}": _sha(p.read_bytes()) for p in gates_py}
    runners = {"gates.evaluate": dict(files)}
    runners.update({name: common.code_hash(*mods) for name, mods in RUNNER_CODE.items()})
    return {"code_commit": CODE_COMMIT, "tree_id": _git("rev-parse", f"{CODE_COMMIT}:gates"),
            "tree_id_command": f"git rev-parse {CODE_COMMIT}:gates",
            "files_sha256": files,
            "runner_code_sha256": runners,
            "runner_code_sha256_how": {"gates.evaluate": "{gates/<name>: sha256} of every gates/*.py, as "
                                                         "gates.evaluate.run records code_sha256",
                                       **{name: f"gates.common.code_hash{mods}" for name, mods in RUNNER_CODE.items()}},
            "prompt_version": {"PROMPT_VERSION": prompts.PROMPT_VERSION, "APPROVED_VERSION": prompts.APPROVED_VERSION,
                               "APPROVED": prompts.APPROVED, "APPROVED_ON": prompts.APPROVED_ON,
                               "equals_approved": prompts.PROMPT_VERSION == prompts.APPROVED_VERSION,
                               "prereg_draft_prefix": DRAFT_CITED_PROMPT_VERSION,
                               "matches_prereg_draft_prefix": prompts.PROMPT_VERSION.startswith(
                                   DRAFT_CITED_PROMPT_VERSION)},
            "unfrozen_list_sha256": _sha(unfrozen.render().encode("utf-8")),
            "unfrozen_list_how": "sha256 of the UTF-8 text `uv run python -m gates.unfrozen` prints (render())"}


def gate_settings() -> tuple[dict, dict]:
    """(settings.json's object, the round-trip checks): one object per command and seed namespace."""
    from gates import EDIT_FLAG, evaluate, judge, occam, replay
    from gates.common import settings_dict, settings_hash

    out: dict = {}
    for ns in evaluate.SEED_NAMESPACES:
        base = evaluate.EvalSettings(edit_flag=EDIT_FLAG, seed_namespace=ns)
        primary = evaluate.EvalSettings(bootstrap=base.primary_bootstrap, edit_flag=EDIT_FLAG, seed_namespace=ns)
        out[f"gates.evaluate --seed-namespace {ns}"] = {
            "command": f"uv run python -m gates.evaluate --run-id <id> --input-run <run> ... --prereg-version <v> "
                       f"--seed-namespace {ns} [--primary] [--replicates]",
            "settings": base.to_json(), "settings_with_primary": primary.to_json(),
            "gate_settings": evaluate.GateSettings().to_json(),
            "bootstrap_seed": evaluate.bootstrap_seed(base)["string"],
            "how": "EvalSettings(bootstrap=B, edit_flag='accepted', seed_namespace=ns) as gates.evaluate.main builds "
                   "it (B: bootstrap, or primary_bootstrap with --primary) and GateSettings() as gates.evaluate.run "
                   "takes it; meta.json records them as settings and gate_settings"}
    checks: dict = {}
    for gate in replay.GATES:
        s = replay.settings_from_json(gate, None)
        out[f"gates.replay run --gate {gate}"] = {
            "command": f"uv run python -m gates.replay run --gate {gate} --run-id <id> --source-run <run> ... "
                       f"--design-config <config> ... --prereg-version <v>",
            "settings": settings_dict(s), "settings_sha256": settings_hash(s),
            "how": f"settings_from_json({gate!r}, None): the defaults, without --settings"}
        checks[f"gates.replay --gate {gate}"] = replay.settings_from_json(gate, settings_dict(s)) == s
    for name, mod, role in (("gates.occam run", occam, "describer and reproducer"), ("gates.judge run", judge, "judge")):
        s = mod.settings_from_json({})
        out[name] = {"command": f"uv run python -m {name.split()[0]} run --run-id <id> --source-run <run> ... "
                                f"--settings <json> --paid --prereg-version <v>",
                     "settings": settings_dict(s), "settings_sha256": settings_hash(s),
                     "how": f"settings_from_json({{}}): the defaults, with the {role} model(s) the code pins "
                            "(gates.paid); no committed --settings file (see gaps)"}
        checks[name.split()[0]] = mod.settings_from_json(settings_dict(s)) == s
    return out, checks


def analysis_values() -> dict:
    blobs = {p: _sha(_git_bytes("cat-file", "blob", f"{CODE_COMMIT}:{p}")) for p in ANALYSIS_FILES}
    work = {p: _sha((REPO / p).read_bytes()) for p in ANALYSIS_FILES}
    return {"commit": CODE_COMMIT, "sha256": blobs, "working_tree_equal": blobs == work,
            "how": "sha256 of each file's bytes at the commit (git cat-file blob <commit>:<path>)"}


def compute() -> tuple[dict, bytes]:
    """(record.json without ``generated_at``, settings.json's bytes). Refuses on a failed internal check."""
    tv, hashes, gates, analysis = template_versions(), code_hashes(), gates_values(), analysis_values()
    settings, round_trip = gate_settings()
    hashed = set(hashes["code_manifest"]) | set(gates["files_sha256"]) | set(ANALYSIS_FILES)
    outside = sorted(p for p in hashed if not any(p == q or p.startswith(q + "/") for q in IDENTITY_PATHS))
    failed = [name for name, ok in (
        ("files hashed outside the identity check's paths: " + ", ".join(outside), not outside),
        ("template constants differ from template_version()", tv["constants_equal_fresh_template_version"]),
        ("a 285H template version differs between 0.292 and 0.303",
         all(v["equal"] for v in tv["factor_not_hashed_285h_0292_vs_0303"].values())),
        ("a settings object does not read back to the same settings", all(round_trip.values())),
        ("an analysis file differs from its bytes at the code commit", analysis["working_tree_equal"]),
        ("PROMPT_VERSION is not APPROVED_VERSION", gates["prompt_version"]["equals_approved"]),
    ) if not ok]
    if failed:
        raise Refused("internal checks failed: " + "; ".join(failed))
    sbytes = canonical(settings)
    record = {"format": FORMAT, "prereg_source": PREREG_SOURCE,
              "code_commit": {"commit": CODE_COMMIT, "note": CODE_COMMIT_NOTE,
                              "subject": _git("log", "-1", "--format=%s", CODE_COMMIT)},
              "template_versions": tv, "code_hashes": hashes, "gates": gates,
              "settings": settings, "settings_round_trip": round_trip,
              "settings_json_sha256": _sha(sbytes),
              "settings_json_format": "canonical JSON: sorted keys, separators ',' and ':', UTF-8, one trailing LF",
              "analysis": analysis, "gaps": list(GAPS), "notes": list(NOTES)}
    return record, sbytes


def redteam_records(redteam_hash: str) -> list[dict]:
    """The committed red-team records at this red-team hash (descriptive; summary.md and meta.json only)."""
    from harness.config import APPROVED_IMAGE_ID

    rows = []
    for p in sorted((REPO / "results" / "redteam").glob("*/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("redteam_hash") == redteam_hash:
            rows.append({"run_id": m.get("run_id", p.parent.name), "machine": m.get("machine", "n100"),
                         "passed": m.get("passed"), "real_engine": m.get("real_engine"),
                         "image_approved": m.get("image_id") == APPROVED_IMAGE_ID,
                         "clean_tree": m.get("git_dirty_tracked") is False and m.get("git_untracked_code") is False,
                         "git_commit": m.get("git_commit")})
    return rows


# outputs ------------------------------------------------------------------------------------------------------------
def render(record: dict, run_id: str, redteam: list[dict]) -> str:
    g, tv, h, st = record["gates"], record["template_versions"], record["code_hashes"], record["generated_at"]
    yes = {True: "yes", False: "NO"}
    L = [f"# PREREG freeze record ({run_id})", "",
         "## In plain words", "",
         f"PREREG says its freeze commit writes down a set of fingerprints of the code: which prompt texts the loops "
         f"use (template versions), which code decides scores and acceptance (science hashes) and which code the "
         f"red-team checked (red-team hash), what the gates code and its settings are, and the four analysis files. "
         f"This record computes every one of them from the code at `{CODE_COMMIT[:7]}` (`origin/main` after #104), by "
         f"the code's own functions. The first M2 specs must pin these values; a difference later is a dated "
         f"amendment. The gate settings are in `settings.json`, whose sha256 is "
         f"`{record['settings_json_sha256']}`.", "",
         f"- Code commit: `{CODE_COMMIT}` ({CODE_COMMIT_NOTE}).",
         f"- Generated at `{st['git_commit']}`; tracked tree clean: {yes[not st['git_dirty_tracked']]}; no untracked "
         f"code: {yes[not st['git_untracked_code']]}; `{CODE_COMMIT[:7]}` an ancestor: "
         f"{yes[st['code_commit_is_ancestor']]}.",
         "- Byte-identical to the code commit (`git diff --quiet`): " + ", ".join(
             f"`{p}` {yes[v]}" for p, v in st["identical_to_code_commit"].items()) + ".",
         f"- Source of the list: {PREREG_SOURCE}.", "",
         "## Template versions (PREREG section 5.4)", "",
         "| Machine and setting | Factor | Headroom | template_version | base_template_version | Constant | Draft's "
         "prefix matches |", "|---|---:|---:|---|---|---|---|"]
    for r in tv["rows"]:
        L.append(f"| {r['label']} | {r['machine_time_factor'] if r['machine_time_factor'] is not None else '-'} | "
                 f"{r['accept_predict_headroom'] if r['accept_predict_headroom'] is not None else '-'} | "
                 f"`{r['template_version']}` | "
                 f"{'`' + r['base_template_version'] + '`' if r['base_template_version'] else '(none)'} | "
                 f"`{r['template_constant']}` | {yes[r['matches_prereg_draft_prefix']]} (`{r['prereg_draft_prefix']}`) |")
    fc = tv["factor_not_hashed_285h_0292_vs_0303"]
    L += ["", f"- **0.292 against 0.303:** the 285H values at 0.292 equal those at 0.303 without the rule: "
              f"{yes[fc['without the headroom rule']['equal']]}; with it: {yes[fc['with the headroom rule at 0.8']['equal']]}. "
              f"The factor's value is not hashed, as PREREG section 5.4 says, so the grid's 0.292 moves no template "
              f"version.",
          f"- The named constants equal a fresh `template_version()`: {yes[tv['constants_equal_fresh_template_version']]}.",
          f"- At the code commit the h285 machine profile's factor is {tv['h285_profile_factor_at_code_commit']}; "
          f"0.292 comes with the M2 configs (notes, below).", "",
          "## Science hashes and the red-team hash (PREREG section 5.4)", "",
          "| Proposer kind | science_hash |", "|---|---|"]
    L += [f"| `{k}` | `{v}` |" for k, v in h["science_hash"].items()]
    ref = h["for_reference_not_frozen"]
    L += ["", f"- **Red-team hash:** `{h['redteam_hash']}`.",
          "- `c3-random` and `c3-tpe` read the same files (`controls/c3.py`, `bottomless/tuning.py`), so their science "
          "hashes are equal." if h["science_hash"]["c3-random"] == h["science_hash"]["c3-tpe"] else
          "- `c3-random` and `c3-tpe` differ.",
          f"- For reference, not frozen by PREREG: infra hash `{ref['infra_hash']}` (recorded per session, not in the "
          f"spec), draw-cache hash `{ref['draw_cache_hash']}`, and the test-only `scripted` kind's science hash "
          f"`{ref['science_hash_scripted']}`.",
          f"- record.json holds the sha256 of every file these hashes read ({len(h['code_manifest'])} files).", ""]
    if redteam:
        L += ["Committed red-team records at this red-team hash (descriptive; the paid-run gate also checks the "
              "attack set):", "", "| Run | Machine | Passed | Real engine | Approved image | Clean tree |",
              "|---|---|---|---|---|---|"]
        L += [f"| `{r['run_id']}` | {r['machine']} | {r['passed']} | {r['real_engine']} | {r['image_approved']} | "
              f"{r['clean_tree']} |" for r in redteam]
        L.append("")
    else:
        L += ["No committed red-team record is at this red-team hash.", ""]
    L += ["## The gates (PREREG section 7.2)", "",
          f"- **Tree id of `gates/`** at the code commit (`{g['tree_id_command']}`): `{g['tree_id']}`; at the "
          f"generating commit: `{st['gates_tree_id_at_head']}`.",
          f"- **Prompt version:** `{g['prompt_version']['PROMPT_VERSION']}`, equal to `APPROVED_VERSION`: "
          f"{yes[g['prompt_version']['equals_approved']]} (approved {g['prompt_version']['APPROVED_ON']}); the "
          f"draft's `{DRAFT_CITED_PROMPT_VERSION}…` matches: {yes[g['prompt_version']['matches_prereg_draft_prefix']]}.",
          f"- **`gates.unfrozen`'s list** (the settings and defaults it prints): sha256 `{g['unfrozen_list_sha256']}`.",
          "", "Each runner's recorded `code_sha256`:", "", "| Runner | code_sha256 |", "|---|---|"]
    for name, v in g["runner_code_sha256"].items():
        if isinstance(v, dict):
            L.append(f"| `{name}` | one sha256 per `gates/*.py` (below) |")
        else:
            L.append(f"| `{name}` | `{v}` |")
    L += ["", "| gates/ file | sha256 |", "|---|---|"]
    L += [f"| `{p}` | `{v}` |" for p, v in g["files_sha256"].items()]
    L += ["", "## The gate settings (PREREG section 7.2)", "",
          f"`settings.json` ({record['settings_json_format']}) holds one object per command and seed namespace. "
          f"**Its sha256: `{record['settings_json_sha256']}`.**", "",
          "| Command | What is recorded | settings_sha256 (as the runner records it) |", "|---|---|---|"]
    for name, v in record["settings"].items():
        if name.startswith("gates.evaluate"):
            what = (f"settings (B = {v['settings']['bootstrap']}; with --primary B = "
                    f"{v['settings_with_primary']['bootstrap']}), gate_settings, seed string `{v['bootstrap_seed']}`")
            L.append(f"| `{name}` | {what} | (the evaluator records the settings, not a hash) |")
        else:
            s = v["settings"]
            models = [f"{r} `{s[r]['model']}` ({s[r]['provider']}, {s[r]['tier']}, effort {s[r]['reasoning_effort']}, "
                      f"max_tokens {s[r]['max_tokens']})" for r in ("describer", "reproducer", "model") if r in s]
            L.append(f"| `{name}` | settings{'; ' + '; '.join(models) if models else ''} | `{v['settings_sha256']}` |")
    L += ["", "Every replay, Occam and judge settings object reads back through its command's `settings_from_json` "
              "to the same settings: " + yes[all(record["settings_round_trip"].values())] + ".", "",
          "## The analysis files (PREREG section 8)", "",
          f"Commit `{record['analysis']['commit']}`.", "", "| File | sha256 |", "|---|---|"]
    L += [f"| `{p}` | `{v}` |" for p, v in record["analysis"]["sha256"].items()]
    L += ["", "## Gaps", ""] + [f"- {x}" for x in record["gaps"]]
    L += ["", "## Notes", ""] + [f"- {x}" for x in record["notes"]]
    L += ["", "## What this record does not show", "",
          "- That the code is correct: it records what the code is, not whether it does what PREREG says.",
          "- PREREG.md's own version string: the sha256 of the frozen file is recorded at registration and in "
          "`results/decisions.md` (PREREG section 12), since a file cannot hold its own hash.",
          "- That any M2 spec pins these values: the first M2 specs must, and any difference is a dated amendment.",
          "- The M2 configs at 0.292, their limits or their prompt figures (their own PR).", ""]
    return LF.join(L)


def build(out: Path, *, run_id: str, state: dict, command: str, started: str | None = None) -> dict:
    """Compute the record and write the four files to ``out`` (which must not exist). Returns record.json's object."""
    started = started or datetime.now(timezone.utc).isoformat()
    record, sbytes = compute()
    record["generated_at"] = state
    redteam = redteam_records(record["code_hashes"]["redteam_hash"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rbytes = (json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + LF).encode("utf-8")
    summary = render(record, run_id, redteam).encode("utf-8")
    (out / "record.json").write_bytes(rbytes)
    (out / "settings.json").write_bytes(sbytes)
    (out / "summary.md").write_bytes(summary)
    from harness.config import APPROVED_IMAGE_ID, host_package_versions

    meta = {"experiment": EXPERIMENT, "run_id": run_id, "script": SCRIPT, "command": command,
            "git_commit": state["git_commit"], "git_dirty": state["git_dirty_tracked"],
            "git_untracked_code": state["git_untracked_code"], "code_commit": CODE_COMMIT,
            "prereg_version": None,
            "prereg_note": "PREREG.md is not frozen yet; this record lists what its freeze commit records ("
                           + PREREG_SOURCE + ")",
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "python": platform.python_version(), "host_packages": host_package_versions(),
            "uv_lock_sha256": _sha((REPO / "uv.lock").read_bytes()),
            "image_id_pinned": APPROVED_IMAGE_ID, "docker_used": False,
            "tokens": 0, "cost_usd": 0.0, "cpu_core_hours": None, "raw_log": None,
            "loop_records_read": False, "private_read_by_design": False,
            "bll_machine_for_this_process": os.environ.get("BLL_MACHINE"),
            "outputs_sha256": {"record.json": _sha(rbytes), "settings.json": _sha(sbytes),
                               "summary.md": _sha(summary)},
            "redteam_records_at_this_hash": redteam}
    (out / "meta.json").write_bytes((json.dumps(meta, indent=1, ensure_ascii=False) + LF).encode("utf-8"))
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    if not ID_RE.match(a.run_id):
        raise Refused(f"run id {a.run_id!r}: lowercase letters, digits and single hyphens only")
    started = datetime.now(timezone.utc).isoformat()
    out = Path(OUT) / a.run_id
    if out.exists():
        raise Refused(f"{out} exists; the record is written once per run id (use a new run id)")
    state = git_checks()
    bad = refusals(state)
    if bad:
        raise Refused("refused: " + "; ".join(bad))
    command = "uv run python -m analysis.prereg_freeze_record " + " ".join(argv if argv is not None else sys.argv[1:])
    record = build(out, run_id=a.run_id, state=state, command=command, started=started)
    sys.stdout.write(f"wrote {out} (settings.json sha256 {record['settings_json_sha256']}){LF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
