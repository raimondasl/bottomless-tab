r"""G3's real side of B1 and of the confirmatory real evaluation (docs/g3-runbook.md section 3, gap 2; Phase A's steps
A4-A8; section 1 item 4 and S8), as one small committed script whose every command prints only fixed lines: true or
false, pass or fail, and sha256s. It is ``analysis/b1_check.py``'s form for the real-data path: that script is pinned
to the SCM grid (``m2-f1-grid``, ``m2-eval-scm``) and to the M2 ``gates/`` tree by design (``PREREG.md:1676``), so it
cannot take the real settings, and it stays unchanged.

    uv run python analysis/b1_real.py step1 --run DIR --gate NAME [--run DIR --gate NAME ...] --err FILE
    uv run python analysis/b1_real.py b1 --result FILE [--result FILE ...] --raw-root DIR --design-config FILE
        [--judge-only] --err FILE
    uv run python analysis/b1_real.py loop-states --raw-root DIR --design-config FILE --out FILE --err FILE
    uv run python analysis/b1_real.py pre-eval --sums FILE [--sums FILE ...] --err FILE
    uv run python analysis/b1_real.py evaluate --commit HEX --status-dir DIR [--judge-only] -- <gates.evaluate args>
    uv run python analysis/b1_real.py post-eval --commit HEX --eval-out DIR --replicates-dir DIR --raw-root DIR
        --design-config FILE --real-eval FILE --real-eval-sha256 HEX [--judge-only] --err FILE

Every command is run from this checkout's root folder, ``REPO``, and refuses otherwise.

**What it shares with b1_check.py.** The helpers are imported from ``analysis/b1_check.py`` unchanged, so that both
sides follow one rule for what they print and write: the output-path rule (``private_files``: each ``--err``,
``--out`` and ``--status-dir`` in a gitignored folder that holds no tracked file, with no reserved Windows name, none of
the command's input files, created new), the quiet computation (``_quiet``, ``_truth``: an exception makes its line
false, its type and text going only to the ``--err`` file), sha256sum's file forms (``read_sums``, ``sums_label``),
the per-loop list (``rebuilt_states``, ``observed_states``, ``state_lines``), the child runner (``run_child``) and the
fixed usage-error line (``_Parser``). So A2's registration names b1_check.py's sha256 beside this script's.

**Exit codes.** 0 on pass or true, 1 on fail or false, 2 when refused. A refusal is one fixed line on stderr,
``refused: <reason>``, that names no path and echoes no value, before any record is read (``loop-states`` refuses a
design grid that is not ``REAL_GRID_LOOPS`` loops after building it from the config alone; ``evaluate`` refuses before
its status folder is made). An unexpected error exits 2 with a fixed line, its text unprinted.

**step1** (runbook A4, after the real decides and before A5): the four real gate runs, each once, each ``--run DIR``
paired in order with its ``--gate`` (the module's ``GATE``: ``judge``, ``occam``, ``fresh-seed`` or ``train-cv``) and
DIR's folder name that gate's real run (``REAL_GATE_RUNS``: m3-real-judge, m3-real-occam, m3-real-fresh-seed,
m3-real-train-cv), or it refuses. For each, from DIR/decisions.meta.json (``gates.common.write_decisions``) and
DIR/meta.json (``gates.common.GateRun``): ``nothing pending`` (``pending`` exactly 0); ``amended PREREG in
decisions`` (``prereg_sha256`` is ``AMENDED_PREREG_SHA256``, df9d9b61…); ``committed settings in decisions``
(``settings_sha256`` is the committed settings' hash, below); ``gate name`` and ``run id`` (``gate`` is NAME and
``run_id`` DIR's folder name); for the sampled gates (``SAMPLED``: Occam and both replays), ``no sampled loop not done
or not started`` (the decide's ``loop_sample`` state, ``gates.common.sample_status``, with both lists present and
empty); ``source runs exactly m3-real-greedy`` (``params.source_runs``); ``amended PREREG in every session``,
``committed settings in every session`` and ``amendment 33's code in every session`` (at least one session, each
recording the PREREG, the settings' hash and the runner's ``code_sha256``: ``RUNNER_CODE`` of ``RUNNER_OF[gate]``,
``PREREG.md:1667``). Prints ``<run id>: <check>: true|false`` per check, then ``step1: pass|fail``. The committed
settings' hash is computed here as the gates compute what they record (``committed_settings_sha256``:
``gates.common.settings_hash`` of ``<gate module>.settings_from_json`` of the committed
harness/configs/gates/m3-real-<gate>-settings.json, which ``tests/test_m3_gate_settings.py`` pins to M2's settings
with ``gates.common.REAL_SETTINGS`` applied); a file that cannot be read makes those lines false.

**b1** (A5): B1's check before the real evaluator (amendment B1, ``PREREG.md:1522``), on the real path:
``post_freeze.designed_edit_sets`` on the input run ``m3-real-greedy`` and ``--design-config``, with the evaluator's
real settings (``EvalSettings(seed_namespace="real")``) and the real loop sample's seed string
(``gates.common.REAL_LOOP_SAMPLE_SEED``); the rows' keys (``post_freeze.result_keys``); and
``post_freeze.check_inputs_complete`` covering every gate result passed (runbook S8): the judge and the sampled gates
(fresh-seed replay, training CV and Occam B ∈ {0, 32}, whose result names are ``post_freeze.EXTERNAL``'s), or under
``--judge-only`` (the approved fallback, runbook section 1 item 4) the judge alone. A result row of a gate the check
does not cover fails it (Claude's choice: every row passed to the evaluator is covered). It reads no score, label
value or outcome. Prints ``B1: pass`` or ``B1: fail``.

**loop-states** (A6's "each real loop's state"): each loop of the real design grid in ``b1_check``'s fixed per-loop
form (one canonical JSON object per loop, sorted by loop id, ``b1_check.STATE_FIELDS``), from the records of
``m3-real-greedy`` under the real settings and sample seed, written to ``--out``. The all-done list is first rebuilt
from the design config alone (no record read); it must be ``REAL_GRID_LOOPS`` (120) loops, or the command refuses.
Prints ``all 120 done in m3-real-greedy: true|false`` (fixed text; true when the observed list equals the rebuilt
one byte for byte) and then, whenever the list was built, ``per-loop list sha256: <hex>`` of the ``--out`` file
(Claude's choice: A6's entry records the list whether or not every loop is done, and a sha256 carries no count).

**pre-eval** (A6): from ``REPO``, each a ``true|false`` line: per ``--sums FILE``, ``listed files equal their sums
file's sha256 (<label>)`` (``b1_check.read_sums``' forms; the label is the nearest folder not named ``hold``, a run
id); then the code lines (``code_checks``): ``gates/ tree at HEAD is 65338f17…`` (``GATES_TREE``, amendment 33's
tree at the merge, ``PREREG.md:1665``); ``gates/*.py equal amendment 33's sha256`` (exactly ``GATES_SHA256``'s files,
``PREREG.md:1667``); ``each runner's code_sha256 equals amendment 33's`` (``RUNNER_CODE``: the sha256 of the named
gates files' bytes in order, as ``gates.common.code_hash`` computes it; ``PREREG.md:1667``); ``the four frozen
analysis files equal PREREG's sha256`` (``PREREG.md:1155``); ``PREREG.md is the amended PREREG`` (df9d9b61…);
``those paths unmodified against HEAD, no untracked file in gates/`` (``PINNED``); then the settings check (runbook gap
2): ``the real evaluator's settings under A7's form are the freeze record's frozen settings``, true when section 11's
chain ends at the amended PREREG, ``post_freeze.frozen_command(PREREG_CHAIN[-1], "real")`` returns the
``gates.evaluate --seed-namespace real`` entry (its file's sha256 checked) that ``check_export_version`` will read,
and the settings A7's form runs with match it as B7 will compare them after the run (``settings_check``: the
evaluator settings on every field outside ``inference.EXPORT_FREE_SETTINGS``, the gate settings as canonical JSON);
then ``commit: <the 40-hex HEAD>``; last ``pre-eval: pass|fail``. The PREREG and tree lines, the unmodified line and
the commit line are Claude's choices beside the brief's list, as b1_check's pre-eval has them; the commit line is
what ``evaluate`` and ``post-eval`` take as ``--commit``.

**evaluate** (A7): the evaluator's wrapper, started detached through ``bottomless.detach`` and watched only through
``alive()`` and the status folder's files. After ``--`` come the evaluator's arguments, which must be exactly A7's
form (``evaluator_args``): ``--run-id`` (a run id, not ``dry-…``), ``--input-run m3-real-greedy``, ``--prereg-version``
the amended PREREG's full sha256, ``--seed-namespace real``, ``--primary`` and ``--replicates`` each once, an optional
``--replicates-dir`` under results/raw/, and the ``--gate-results`` copies: four ``results.jsonl`` files of the four
real gate runs (``REAL_GATE_RUNS``), or under ``--judge-only`` the judge's alone, each at
results/raw/gates-eval/<--run-id>/inputs/<its run>/results.jsonl (``post_freeze.copy_inputs``' default layout, which
is where the G3 runner reads a real evaluation's copies: docs/g3-interface.md section 15 item 12); no other flag.
``--status-dir`` is a new folder under results/raw/. It refuses,
before the status folder is made, unless (``confirmatory_guard``, b1_check's order): HEAD is ``--commit`` (pre-eval's
commit line); ``PINNED`` is unmodified with no untracked gates/ file; ``harness.gitstate.git_state`` gives
``git_dirty_tracked`` and then ``git_untracked_code`` exactly false; and every code line is true. Then it runs
``uv run python -m gates.evaluate <the arguments>`` with stdin from the null device and its stdout and stderr to
DIR/stdout.txt and DIR/stderr.txt (the evaluator's ``wrote <out> and <rdir>`` goes there, unread), and writes
DIR/status.json holding only the exit code and whether stderr is empty (``b1_check.run_child``). It prints nothing.
It exits 0 when the child exited 0 with an empty stderr, else 1.

**post-eval** (A8): after the run, each a ``true|false`` line: ``the evaluator's recorded commit is --commit's commit``
(the meta's ``git.commit``); ``the real-evaluation file is --real-eval-sha256's`` (the file A6's entry commits, by
its bytes' sha256; ``--real-eval-sha256`` malformed refuses); ``the evaluation reads as one run, on the
real-evaluation file's copies`` (``post_freeze.load_evaluation`` on ``--eval-out`` and ``--replicates-dir`` with
``copies=`` the file's copies map, so the result files the run read are exactly those copies, by sha256); ``the
export's run id is the real-evaluation file's``; ``the evaluator read the four real gate runs' results (gate_results
all)``, or under ``--judge-only`` ``the evaluator read the judge's results alone (gate_results judge-only)`` (the
folders of the meta's ``gate_results`` are exactly those runs' and the file's ``gate_results`` is that form, so the
flag is tied to what the export read); ``the evaluator's meta.json and its export record the amended PREREG``; ``B7
accepts the export`` (``post_freeze.check_export_version(seed_namespace="real", primary=True)``); ``the export's B
is 20,000`` (``REAL_B``; interface section 15.3 item 3: B7 alone accepts any B of at least 20,000); B1 on the export
(``post_freeze.check_export_complete`` against the real designed sets, as ``b1``'s): ``B1 on the export: tau's six
gates and the sampled gates complete`` (``post_freeze.EVERY_EDIT`` and ``SAMPLED``), or under ``--judge-only`` ``B1
on the export (judge-only): tau's six gates complete``; ``the evaluator's code_sha256 equals amendment 33's gates/*.py
sha256``; the code lines on ``REPO``; and last ``the checkout is at the evaluator's recorded commit, with no tracked
edits`` (the meta's ``git.commit`` is HEAD and its ``dirty_tracked`` exactly false). Then ``post-eval: pass|fail``.
The PREREG and code lines are Claude's choices beside the brief's list, as b1_check's post-eval has them; the
real-evaluation file's lines, the gate-results line and the B line follow the main session's review of 2026-11-26.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path, PurePath

REPO = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))  # this checkout first, before analysis or gates is imported

from analysis import b1_check as b1c  # noqa: E402 - after this checkout is first on sys.path

Refusal = b1c.Refusal
LF = "\n"
INPUT_RUNS = ("m3-real-greedy",)  # the real F1 greedy grid, H4's input (runbook section 1 item 4)
SEED_NAMESPACE = "real"
REAL_GRID_LOOPS = 120  # 6 datasets x 2 n x 10 draws (harness/configs/m3-real-greedy.json; the tests rebuild it)
LOOP_STATES_HEAD = "all 120 done in m3-real-greedy"  # loop-states' printed head, fixed text
# the amended PREREG (section 11's chain, the before-M3 amendment adopted 2026-11-16), which every real decide and the
# real evaluator take (B7; PREREG.md:1680)
AMENDED_PREREG_SHA256 = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
GATES = ("judge", "occam", "fresh-seed", "train-cv")  # gates.judge.GATE, gates.occam.GATE, gates.replay.GATES
SAMPLED = ("occam", "fresh-seed", "train-cv")  # the gates whose decides record the real loop sample's state
# the real gate runs (runbook A4's run ids); the evaluator's --gate-results copies sit in folders of these names
REAL_GATE_RUNS = {"judge": "m3-real-judge", "occam": "m3-real-occam", "fresh-seed": "m3-real-fresh-seed",
                  "train-cv": "m3-real-train-cv"}
# each real gate run's committed settings file (entry 33's choice 3: a real-data run names its settings; pinned by
# tests/test_m3_gate_settings.py), whose settings_hash every decide and session records
REAL_SETTINGS_FILE = "harness/configs/gates/m3-real-{gate}-settings.json"
RUNNER_OF = {"judge": "gates.judge", "occam": "gates.occam", "fresh-seed": "gates.replay", "train-cv": "gates.replay"}
REAL_B = 20_000  # an export's B in a real run (docs/g3-interface.md section 15.3 item 3; inference.PRIMARY_BOOTSTRAP)

# amendment 33's code (PREREG.md:1660-1667): the gates/ tree at the merge, each gates/*.py file's sha256, and each
# runner's code_sha256 (gates.common.code_hash: the sha256 of the named gates files' bytes, in this order)
GATES_TREE = "65338f175052908fcf617a193630d37fba3a1f8b"
GATES_SHA256 = {
    "gates/__init__.py": "7fbf8c99987e45801be417111cf8892fb1b32d5cacca92e765eb073f4f5c9668",
    "gates/common.py": "92e70320a337b9eee37d98c6f826b4883ca8cfa27f416e80a3a36aa2a20c8feb",
    "gates/evaluate.py": "a29db78f7cb861cb93f86e3df9e348b951e9ffba7001081c59c6035ddd609e46",
    "gates/judge.py": "c32b4fa9f58d3870aa02c7294e493adad5f1d84784deac011ba6c5aa534375bd",
    "gates/occam.py": "43265c3714e53d14f89b5f397c4834d0115eecf77c9398a9e0f9ea2ce19842b2",
    "gates/paid.py": "f977c3f520d2b73c78e4169c0e4bf75fdd8f709659c4898d80718b0a6f6612ca",
    "gates/prereg.py": "ecfe0612f924495e0f377eb33e1a7157156b0113a3a70449ddb67a2950fb4ed7",
    "gates/prompts.py": "81d4712d8d878dd35b03d9e3999ae8f615e9fde953f9211e4c091b27ad6f4f84",
    "gates/replay.py": "ab939e997dbfe96fb77eb34894ae9f701159d9fb65ab55435da7e46360fada41",
    "gates/scores.py": "cec64d91f1e3446f7c943d98325cfe7c95bc3d5054ce02fc7673c2dff24ab544",
    "gates/unfrozen.py": "28377cb6bae88c873d0ea6b46092be2659dadfd414415bad19858ea846098e54",
}
RUNNER_CODE = {
    "gates.replay": (("common.py", "replay.py"), "1d73b4753c03c7453d66e5db3abc8014de9e3fa1872d366ea0e70673269874be"),
    "gates.occam": (("common.py", "occam.py", "paid.py", "prompts.py"),
                    "c7077953c9a781ab56c824cb485faa5e2959e4593440de25f2a9d75b5d9d044b"),
    "gates.judge": (("common.py", "judge.py", "paid.py", "prompts.py"),
                    "ad633f1c19d9b60c604b4a2dbf43a621686f56f739b3314152a44c9f4dfa50d6"),
}
# the four hash-frozen analysis files (PREREG.md:1155)
FROZEN_ANALYSIS_SHA256 = {
    "analysis/inference.py": "a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40",
    "analysis/mixed_model.py": "0f36ff6bca05e76c451f092ad1d3be07ae67278fadc283550b61dc07da8f2c7b",
    "analysis/loop_summary.py": "7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac",
    "analysis/loop_replay.py": "844640cd49417795a9720d3e3ccd1e87d55a73156a117e7cd3b89440c7d7ccb0",
}
PREREG_FILE_SHA256 = {"PREREG.md": AMENDED_PREREG_SHA256}
# the paths the unmodified line and the guard compare with HEAD: gates/, this script and the helpers it imports, the
# B1 library and the frozen files
PINNED = ("gates", "analysis/b1_real.py", "analysis/b1_check.py", "analysis/post_freeze.py", *FROZEN_ANALYSIS_SHA256,
          *PREREG_FILE_SHA256)
# the evaluator the wrapper runs; its arguments come after "--" and must be A7's form (evaluator_args)
EVALUATOR = ("uv", "run", "python", "-m", "gates.evaluate")

SAFE_ID = b1c.SAFE_ID  # harness.runner.RUN_ID_RE's pattern
COMMIT_RE = b1c.COMMIT_RE  # fullmatch: 40 lower-case hex, as git rev-parse HEAD prints it
SHA256_RE = re.compile(r"[0-9a-f]{64}")  # fullmatch
RECORDED_COMMIT = b1c.RECORDED_COMMIT  # "the evaluator's recorded commit is --commit's commit"
AT_COMMIT = b1c.AT_COMMIT  # "the checkout is at the evaluator's recorded commit, with no tracked edits"
SETTINGS_LINE = "the real evaluator's settings under A7's form are the freeze record's frozen settings"
B1_EXPORT = {False: "B1 on the export: tau's six gates and the sampled gates complete",
             True: "B1 on the export (judge-only): tau's six gates complete"}
REAL_EVAL_LINE = "the real-evaluation file is --real-eval-sha256's"
ONE_RUN_LINE = "the evaluation reads as one run, on the real-evaluation file's copies"
RUN_ID_LINE = "the export's run id is the real-evaluation file's"
READ_RUNS_LINE = {False: "the evaluator read the four real gate runs' results (gate_results all)",
                  True: "the evaluator read the judge's results alone (gate_results judge-only)"}
B_LINE = "the export's B is 20,000"

NOT_HEAD = "HEAD is not --commit's commit (or git cannot tell HEAD); nothing ran"
NOT_UNMODIFIED = ("this script, gates/ or a pinned file differs from HEAD, or gates/ holds an untracked file; nothing "
                  "ran")
NOT_CLEAN = b1c.NOT_CLEAN
UNTRACKED_CODE = b1c.UNTRACKED_CODE
CODE_DIFFERS = "the code differs from amendment 33's sha256 (pre-eval's code lines); nothing ran"
NEEDS_COMMIT = "this command needs --commit, pre-eval's 40-hex commit line; nothing ran"
EVAL_FORM = ("the evaluator's arguments are not A7's form (--run-id, --input-run m3-real-greedy, --prereg-version "
             "<the amended PREREG's sha256>, --seed-namespace real, --primary and --replicates once each, an optional "
             "--replicates-dir under results/raw/, and the --gate-results copies); nothing ran")
COPIES_FORM = ("the --gate-results copies are not the four real gate runs' results.jsonl files (the judge's alone "
               "with --judge-only), each an existing file at results/raw/gates-eval/<--run-id>/inputs/<its run>/"
               "results.jsonl; nothing ran")


# small helpers -----------------------------------------------------------------------------------------------------
def _tf(v: bool) -> str:
    return "true" if v else "false"


def _say(lines: Sequence[str]) -> None:
    sys.stdout.write("".join(line + LF for line in lines))


def _cached(fn: Callable[[], object]) -> Callable[[], object]:
    """``fn``'s value, computed once (an exception is raised again on each call, so each check records its own)."""
    box: dict = {}

    def get():
        if "v" not in box:
            box["v"] = fn()
        return box["v"]

    return get


def _read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _own_folder() -> None:
    """Refuses unless the working folder is this checkout's root, ``REPO`` (normcase), for every command."""
    if os.path.normcase(str(Path.cwd().resolve())) != os.path.normcase(str(REPO)):
        raise Refusal("run it from this checkout's root folder (the commands' paths are relative); nothing ran")


def _own_code() -> None:
    """Refuses unless ``analysis.post_freeze``, ``gates.evaluate``, ``bottomless.seeds`` and ``analysis.b1_check``
    come from this checkout."""
    try:
        with b1c._quiet():
            import bottomless.seeds as seeds
            from analysis import post_freeze as pf
            from gates import evaluate as gev
        mine = all(Path(m.__file__).resolve().is_relative_to(REPO) for m in (pf, gev, seeds, b1c))
    except BaseException:  # noqa: BLE001 - an import error's text is not printed
        mine = False
    if not mine:
        raise Refusal("analysis.post_freeze, gates.evaluate, bottomless.seeds or analysis.b1_check is not this "
                      "checkout's code; nothing ran")


# the real path ------------------------------------------------------------------------------------------------------
def real_settings():
    """The evaluator's settings for the real-data evaluation: its frozen defaults with ``seed_namespace`` "real" (the
    loop filter is the luna F1 grid's: arm F1, D1, K = 100, gpt-6-luna)."""
    from gates import evaluate as gev

    return gev.EvalSettings(seed_namespace=SEED_NAMESPACE)


def real_sample_seed() -> str:
    from gates import common

    return common.REAL_LOOP_SAMPLE_SEED


def real_designed(raw_root: Path, design_config: Path) -> dict:
    """B1's designed sets on the real path (runbook gap 2): ``post_freeze.designed_edit_sets`` on ``INPUT_RUNS`` and
    the one design config, under ``real_settings`` and the real loop sample's seed string."""
    from analysis import post_freeze as pf

    return pf.designed_edit_sets(Path(raw_root), list(INPUT_RUNS), [Path(design_config)], settings=real_settings(),
                                 sample_seed=real_sample_seed())


def input_gates(judge_only: bool) -> tuple[str, ...]:
    """The gates B1's check before the evaluator covers: every external ranked gate (the judge and the sampled
    gates, ``post_freeze.EXTERNAL``), or the judge alone under the fallback."""
    from analysis import post_freeze as pf

    return (pf.JUDGE,) if judge_only else tuple(pf.EXTERNAL)


def export_gates(judge_only: bool) -> tuple[str, ...]:
    """The gates B1's check on the export covers: τ's six (``post_freeze.TAU_GATES``: the five score-only gates and
    the judge) and the sampled gates, or τ's six alone under the fallback."""
    from analysis import post_freeze as pf

    return tuple(pf.TAU_GATES) if judge_only else tuple(pf.EVERY_EDIT) + tuple(pf.SAMPLED)


# step1 ------------------------------------------------------------------------------------------------------------
def _exactly_zero(v) -> bool:
    return type(v) is int and v == 0


def _sample_all_done(ls) -> bool:
    return type(ls) is dict and all(k in ls and type(ls[k]) is list and not ls[k] for k in ("not_done", "not_started"))


def _every_session(meta, key: str, want: str) -> bool:
    s = meta["sessions"]
    return type(s) is list and len(s) > 0 and all(type(x) is dict and x.get(key) == want for x in s)


def committed_settings_sha256(gate: str) -> str:
    """The settings sha256 a real gate run's decide and sessions record, computed as the gates compute it
    (``gates.common.settings_hash`` of ``<gate module>.settings_from_json``, which fills in every default) from the
    gate's committed settings file under ``REPO`` (``REAL_SETTINGS_FILE``)."""
    from gates import common, judge, occam, replay

    obj = json.loads((REPO / REAL_SETTINGS_FILE.format(gate=gate)).read_text(encoding="utf-8"))
    if gate == "judge":
        s = judge.settings_from_json(obj)
    elif gate == "occam":
        s = occam.settings_from_json(obj)
    else:
        s = replay.settings_from_json(gate, obj)
    return common.settings_hash(s)


def step1_checks(run_dir: Path, gate: str, run_id: str) -> list[tuple[str, Callable[[], bool]]]:
    """The real-side step 1's checks of one decided gate run (the module docstring), each a (name, true-or-false
    function): nine for the judge, ten for each sampled gate."""
    dm = _cached(lambda: _read_json(Path(run_dir) / "decisions.meta.json"))
    mm = _cached(lambda: _read_json(Path(run_dir) / "meta.json"))
    settings = _cached(lambda: committed_settings_sha256(gate))
    code = RUNNER_CODE[RUNNER_OF[gate]][1]
    out = [("nothing pending", lambda: _exactly_zero(dm()["pending"])),
           ("amended PREREG in decisions", lambda: dm()["prereg_sha256"] == AMENDED_PREREG_SHA256),
           ("committed settings in decisions", lambda: dm()["settings_sha256"] == settings()),
           ("gate name", lambda: dm()["gate"] == gate),
           ("run id", lambda: dm()["run_id"] == run_id)]
    if gate in SAMPLED:
        out.append(("no sampled loop not done or not started", lambda: _sample_all_done(dm()["loop_sample"])))
    out += [("source runs exactly m3-real-greedy",
             lambda: type(mm()["params"]["source_runs"]) is list and mm()["params"]["source_runs"] == list(INPUT_RUNS)),
            ("amended PREREG in every session", lambda: _every_session(mm(), "prereg_sha256", AMENDED_PREREG_SHA256)),
            ("committed settings in every session", lambda: _every_session(mm(), "settings_sha256", settings())),
            ("amendment 33's code in every session", lambda: _every_session(mm(), "code_sha256", code))]
    return out


def cmd_step1(a, made: list[Path]) -> int:
    runs, gates = list(a.run or []), list(a.gate or [])
    if not runs or len(runs) != len(gates):
        raise Refusal("each --run needs its --gate, in order; nothing ran")
    pairs = []
    for d, g in zip(runs, gates):
        if g not in GATES:
            raise Refusal("a --gate is not judge, occam, fresh-seed or train-cv; nothing ran")
        rid = Path(d).resolve().name
        if rid != REAL_GATE_RUNS[g]:
            raise Refusal("a --run folder is not its gate's real run (m3-real-judge, m3-real-occam, m3-real-fresh-seed, "
                          "m3-real-train-cv); nothing ran")
        pairs.append((Path(d), g, rid))
    if sorted(g for _, g, _ in pairs) != sorted(GATES):
        raise Refusal("step1 takes the four real gate runs, each once; nothing ran")
    err, = b1c.private_files([(a.err, False)], made=made,
                             inputs=[d / f for d, _, _ in pairs for f in ("decisions.meta.json", "meta.json")])
    lines, ok = [], True
    for d, g, rid in pairs:
        for name, fn in step1_checks(d, g, rid):
            v = b1c._truth(fn, err, f"{rid} {name}: ")
            ok = ok and v
            lines.append(f"{rid}: {name}: {_tf(v)}")
    b1c._drop_if_empty(err)
    _say(lines + [f"step1: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# b1 ---------------------------------------------------------------------------------------------------------------
def check(results: Sequence[Path], err: Path, *, raw_root: Path, design_config: Path, judge_only: bool) -> bool:
    """True if B1's check on the real path passes (the module docstring); on any exception, its type and text go to
    ``err`` (guarded) and the answer is False."""
    try:
        with b1c._quiet():
            from analysis import post_freeze as pf

            gates = input_gates(judge_only)
            designed = real_designed(raw_root, design_config)
            keys = pf.result_keys(list(results))
            other = sorted({g for g, _, _ in keys} - set(gates))
            if other:
                raise pf.Incomplete(f"B1 (real): result rows of gates this check does not cover: {other}")
            pf.check_inputs_complete(designed, keys, gates=gates)
        return True
    except BaseException as e:  # noqa: BLE001 - the gates' Refused is a SystemExit; nothing of it may print
        b1c._note(err, "", e)
        return False


def cmd_b1(a, made: list[Path]) -> int:
    err, = b1c.private_files([(a.err, False)], inputs=[*a.result, a.design_config], made=made)
    ok = check(a.result, err, raw_root=a.raw_root, design_config=a.design_config, judge_only=a.judge_only)
    b1c._drop_if_empty(err)
    _say([f"B1: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# loop-states ------------------------------------------------------------------------------------------------------
def cmd_loop_states(a, made: list[Path]) -> int:
    run_id, configs = INPUT_RUNS[0], [Path(a.design_config)]
    out, err = b1c.private_files([(a.out, False), (a.err, False)], inputs=configs, made=made)
    try:
        with b1c._quiet():
            want = b1c.rebuilt_states(configs, run_id, settings=real_settings(), sample_seed=real_sample_seed())
    except BaseException as e:  # noqa: BLE001
        b1c._note(err, "the rebuilt list: ", e)
        raise Refusal("the all-done list could not be rebuilt from the design config; no record was read") from None
    if len(want) != REAL_GRID_LOOPS:
        raise Refusal("the design config's grid is not 120 loops; no record was read")
    expected = b1c.state_lines(want)

    def observed() -> bytes:
        rows = b1c.observed_states(a.raw_root, run_id, configs, settings=real_settings(),
                                   sample_seed=real_sample_seed())
        data = b1c.state_lines(rows)
        out.write_bytes(data)
        return data

    data = None
    try:
        with b1c._quiet():
            data = observed()
    except BaseException as e:  # noqa: BLE001 - nothing of it may print
        b1c._note(err, "", e)
    b1c._drop_if_empty(out)
    b1c._drop_if_empty(err)
    if data is None:
        _say([f"{LOOP_STATES_HEAD}: false"])
        return 1
    ok = data == expected
    _say([f"{LOOP_STATES_HEAD}: {_tf(ok)}", f"per-loop list sha256: {_sha_bytes(data)}"])
    return 0 if ok else 1


# the code lines (pre-eval, post-eval, the guard) ------------------------------------------------------------------
def _matches(base: Path, sha: dict[str, str]) -> bool:
    return all(b1c._sha_file(Path(base) / rel) == want for rel, want in sha.items())


def runner_code_sha256(repo: Path, files: Sequence[str]) -> str:
    """A runner's code_sha256 as ``gates.common.code_hash`` computes it: the sha256 of the named gates/ files' bytes,
    in order, read from ``repo``."""
    h = hashlib.sha256()
    for n in files:
        h.update((Path(repo) / "gates" / n).read_bytes())
    return h.hexdigest()


def _unmodified(repo: Path) -> bool:
    d = subprocess.run([b1c.GIT, "-C", str(repo), "diff", "--quiet", "HEAD", "--", *PINNED], capture_output=True,
                       timeout=120)
    return d.returncode == 0 and b1c._git_out(repo, "ls-files", "--others", "--exclude-standard", "--", "gates") == ""


def code_checks(repo: Path) -> list[tuple[str, Callable[[], bool]]]:
    """The code lines (the module docstring), each a (line, true-or-false function), on the checkout ``repo``."""
    def gates_files() -> bool:
        have = sorted(f"gates/{p.name}" for p in (Path(repo) / "gates").glob("*.py"))
        return have == sorted(GATES_SHA256) and _matches(repo, GATES_SHA256)

    def runners() -> bool:
        return all(runner_code_sha256(repo, files) == want for files, want in RUNNER_CODE.values())

    def tree() -> bool:
        return b1c._git_out(repo, "rev-parse", "HEAD:gates") == GATES_TREE

    return [(f"gates/ tree at HEAD is {GATES_TREE}", tree),
            ("gates/*.py equal amendment 33's sha256", gates_files),
            ("each runner's code_sha256 equals amendment 33's", runners),
            ("the four frozen analysis files equal PREREG's sha256", lambda: _matches(repo, FROZEN_ANALYSIS_SHA256)),
            ("PREREG.md is the amended PREREG", lambda: _matches(repo, PREREG_FILE_SHA256)),
            ("those paths unmodified against HEAD, no untracked file in gates/", lambda: _unmodified(repo))]


def a7_settings() -> dict:
    """The evaluator settings A7's form runs with, as ``gates.evaluate.main`` builds them for ``--primary
    --seed-namespace real`` (B the primary count; every other field the default), as JSON."""
    from gates import evaluate as gev

    base = gev.EvalSettings(seed_namespace=SEED_NAMESPACE)
    return json.loads(json.dumps(gev.EvalSettings(bootstrap=base.primary_bootstrap, edit_flag=base.edit_flag,
                                                  seed_namespace=SEED_NAMESPACE).to_json()))


def settings_check() -> bool:
    """Runbook gap 2's settings check: section 11's chain ends at the amended PREREG; its entry's settings file (the
    freeze record's settings.json, its sha256 checked by ``frozen_command``) holds the ``gates.evaluate
    --seed-namespace real`` entry that ``post_freeze.check_export_version`` reads for a real export; and the settings
    the evaluator will run with under A7's form are that entry's, as B7 compares them after the run: the evaluator
    settings (``a7_settings``) on every field outside ``inference.EXPORT_FREE_SETTINGS``, and the default gate
    settings (``GateSettings().to_json()``) as canonical JSON."""
    from analysis import inference as inf
    from analysis import post_freeze as pf
    from gates.scores import GateSettings

    last = pf.PREREG_CHAIN[-1]
    if last["sha256"] != AMENDED_PREREG_SHA256:
        raise pf.Refused("section 11's chain does not end at the amended PREREG")
    cmd = pf.frozen_command(last, SEED_NAMESPACE)
    if not (type(cmd) is dict and type(cmd.get("settings")) is dict and type(cmd.get("gate_settings")) is dict):
        raise pf.Refused("the freeze record's real entry does not hold settings and gate settings")
    run, want, missing = a7_settings(), json.loads(json.dumps(cmd["settings"])), object()
    diff = sorted(k for k in set(run) | set(want)
                  if k not in inf.EXPORT_FREE_SETTINGS and run.get(k, missing) != want.get(k, missing))
    if diff:
        raise pf.Refused(f"the evaluator's settings under A7's form differ from the freeze record's in {diff}")
    if pf._canon(GateSettings().to_json()) != pf._canon(cmd["gate_settings"]):
        raise pf.Refused("the evaluator's default gate settings are not the freeze record's")
    return run["seed_namespace"] == want.get("seed_namespace") == SEED_NAMESPACE


# pre-eval ---------------------------------------------------------------------------------------------------------
def cmd_pre_eval(a, made: list[Path]) -> int:
    names = [b1c.sums_label(Path(s)) for s in a.sums]
    if not all(SAFE_ID.match(n) for n in names):
        raise Refusal("a --sums file's folder name (its nearest folder not named hold) is not a run id (it is "
                      "printed); nothing ran")
    if len({os.path.normcase(n) for n in names}) != len(names):
        raise Refusal("two --sums files have one folder name (their nearest folder not named hold); nothing ran")
    listed = [b1c.read_sums(Path(s)) for s in a.sums]
    err, = b1c.private_files([(a.err, False)], made=made, inputs=[*a.sums, *(p for e in listed for _, p in e)])
    checks = [(f"listed files equal their sums file's sha256 ({n})", lambda e=e: b1c.sums_match(e))
              for e, n in zip(listed, names)]
    checks += code_checks(REPO)
    checks.append((SETTINGS_LINE, settings_check))
    results = [(line, b1c._truth(fn, err, f"{line}: ")) for line, fn in checks]
    commit = None
    try:
        with b1c._quiet():
            c = b1c._git_out(REPO, "rev-parse", "HEAD")
        commit = c if COMMIT_RE.fullmatch(c) else None
    except BaseException as e:  # noqa: BLE001
        b1c._note(err, "commit: ", e)
    ok = all(v for _, v in results) and commit is not None
    b1c._drop_if_empty(err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"commit: {commit or 'unknown'}",
                                                         f"pre-eval: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# evaluate ---------------------------------------------------------------------------------------------------------
_VALUED = ("--run-id", "--input-run", "--prereg-version", "--seed-namespace", "--replicates-dir", "--gate-results")
_BARE = ("--primary", "--replicates")


def evaluator_args(args: Sequence[str], *, judge_only: bool) -> tuple[str, ...]:
    """The evaluator's arguments, unchanged, when they are exactly A7's form (the module docstring); else
    ``Refusal`` with a fixed line that echoes nothing. Relative paths are read from the working folder, ``REPO``."""
    seen: dict[str, list] = {}
    i = 0
    while i < len(args):
        t = args[i]
        if t in _BARE:
            seen.setdefault(t, []).append(True)
            i += 1
        elif t in _VALUED and i + 1 < len(args):
            seen.setdefault(t, []).append(args[i + 1])
            i += 2
        else:
            raise Refusal(EVAL_FORM)
    if any(len(seen.get(f, [])) != 1 for f in ("--run-id", "--input-run", "--prereg-version", "--seed-namespace",
                                               *_BARE)) or len(seen.get("--replicates-dir", [])) > 1:
        raise Refusal(EVAL_FORM)
    rid = seen["--run-id"][0]
    if not SAFE_ID.match(rid) or rid.lower().startswith("dry-") or rid.lower() == b1c.EVAL_RUN_ID:
        raise Refusal(EVAL_FORM)
    if seen["--input-run"] != list(INPUT_RUNS) or seen["--prereg-version"] != [AMENDED_PREREG_SHA256] \
            or seen["--seed-namespace"] != [SEED_NAMESPACE]:
        raise Refusal(EVAL_FORM)
    raw = (REPO / "results" / "raw").resolve()
    if any(raw not in Path(d).resolve().parents for d in seen.get("--replicates-dir", [])):
        raise Refusal(EVAL_FORM)
    copies = [Path(c) for c in seen.get("--gate-results", [])]
    want = sorted([REAL_GATE_RUNS["judge"]] if judge_only else REAL_GATE_RUNS.values())
    base = REPO / "results" / "raw" / "gates-eval" / rid / "inputs"  # where the runner reads them (section 15 item 12)

    def at_base(c: Path) -> bool:
        return os.path.normcase(str(c.resolve())) == os.path.normcase(str((base / c.parent.name / c.name).resolve()))

    if sorted(c.parent.name for c in copies) != want or any(c.name != "results.jsonl" or not c.is_file()
                                                            or not at_base(c) for c in copies):
        raise Refusal(COPIES_FORM)
    return tuple(args)


def _head_is(repo: Path, commit: str) -> bool:
    return b1c._holds(lambda: b1c._git_out(repo, "rev-parse", "HEAD") == commit)


def confirmatory_guard(repo: Path, commit: str) -> None:
    """The wrapper's conditions, in b1_check's order: HEAD of ``repo`` is ``commit``; ``PINNED`` unmodified with no
    untracked gates/ file; ``harness.gitstate.git_state(repo)``, called once, gives ``git_dirty_tracked`` and then
    ``git_untracked_code`` exactly False; every code line is true. Raises ``Refusal`` (fixed text) at the first that
    does not hold, before any status folder is vetted or made."""
    if not _head_is(repo, commit):
        raise Refusal(NOT_HEAD)
    if not b1c._holds(lambda: _unmodified(repo)):
        raise Refusal(NOT_UNMODIFIED)

    def state() -> dict:
        from harness.gitstate import git_state  # this checkout's harness (sys.path), imported only here

        return git_state(repo)

    git = _cached(state)
    if not b1c._holds(lambda: git()["git_dirty_tracked"] is False):
        raise Refusal(NOT_CLEAN)
    if not b1c._holds(lambda: git()["git_untracked_code"] is False):
        raise Refusal(UNTRACKED_CODE)
    if not b1c._holds(lambda: all(b1c._holds(fn) for _, fn in code_checks(repo))):
        raise Refusal(CODE_DIFFERS)


def cmd_evaluate(a, made: list[Path]) -> int:
    if a.evaluator_args is None:
        raise Refusal("evaluate takes the evaluator's arguments after '--'; nothing ran")
    raw = (REPO / "results" / "raw").resolve()
    if raw not in Path(a.status_dir).resolve().parents:
        raise Refusal("--status-dir must be a folder under results/raw/; nothing ran")
    if a.commit is None or not COMMIT_RE.fullmatch(a.commit):
        raise Refusal(NEEDS_COMMIT)
    args = evaluator_args(a.evaluator_args, judge_only=a.judge_only)
    confirmatory_guard(REPO, a.commit)
    cmd = (*EVALUATOR, *args)
    if shutil.which(cmd[0]) is None:
        raise Refusal("the command's program cannot be found; nothing ran")
    status, = b1c.private_files([(a.status_dir, True)], made=made)
    code, empty = b1c.run_child(cmd, status, cwd=REPO)
    return 0 if code == 0 and empty else 1


# post-eval --------------------------------------------------------------------------------------------------------
def post_eval_checks(eval_out: Path, replicates_dir: Path, raw_root: Path, design_config: Path, *, judge_only: bool,
                     commit: str, real_eval: Path, real_eval_sha256: str,
                     repo: Path | None = None) -> list[tuple[str, Callable[[], bool]]]:
    """A8's checks after the run (the module docstring), each a (line, true-or-false function)."""
    repo = REPO if repo is None else Path(repo)
    meta = _cached(lambda: _read_json(Path(eval_out) / "meta.json"))
    real = _cached(lambda: json.loads(Path(real_eval).read_bytes().decode("utf-8")))

    def load():
        from analysis import post_freeze as pf

        copies = real()["copies"]
        if type(copies) is not dict:
            raise pf.Refused("the real-evaluation file's copies are not an object")
        return pf.load_evaluation(Path(eval_out), Path(replicates_dir), copies=copies)

    ev = _cached(load)

    def recorded() -> bool:
        g = meta()["git"]
        return type(g) is dict and g["commit"] == commit

    def real_file() -> bool:
        return b1c._sha_file(Path(real_eval)) == real_eval_sha256

    def one_run() -> bool:
        from analysis import post_freeze as pf

        return isinstance(ev(), pf.Evaluation)

    def run_id() -> bool:
        rid = ev().rp.index["run_id"]
        return isinstance(rid, str) and rid == real()["run_id"]

    def read_runs() -> bool:
        gr = meta()["gate_results"]
        if type(gr) is not list or not all(isinstance(p, str) for p in gr):
            return False
        paths = [PurePath(p) for p in gr]
        want = sorted([REAL_GATE_RUNS["judge"]] if judge_only else REAL_GATE_RUNS.values())
        return (sorted(p.parent.name for p in paths) == want and all(p.name == "results.jsonl" for p in paths)
                and real()["gate_results"] == ("judge-only" if judge_only else "all"))

    def b_is_real() -> bool:
        b = ev().rp.index["B"]
        return type(b) is int and b == REAL_B

    def prereg() -> bool:
        return meta()["prereg_sha256"] == AMENDED_PREREG_SHA256 and \
            ev().rp.index["prereg_sha256"] == AMENDED_PREREG_SHA256

    def b7() -> bool:
        from analysis import post_freeze as pf

        v = pf.check_export_version(ev(), seed_namespace=SEED_NAMESPACE, primary=True)
        return v["prereg_sha256"] == AMENDED_PREREG_SHA256

    def b1() -> bool:
        from analysis import post_freeze as pf

        c = pf.check_export_complete(ev(), real_designed(raw_root, design_config), gates=export_gates(judge_only))
        return isinstance(c, pf.Completeness)

    def at_commit() -> bool:
        g = meta()["git"]
        return (type(g) is dict and g["commit"] == b1c._git_out(repo, "rev-parse", "HEAD")
                and g["dirty_tracked"] is False)

    return [(RECORDED_COMMIT, recorded),
            (REAL_EVAL_LINE, real_file),
            (ONE_RUN_LINE, one_run),
            (RUN_ID_LINE, run_id),
            (READ_RUNS_LINE[bool(judge_only)], read_runs),
            ("the evaluator's meta.json and its export record the amended PREREG", prereg),
            ("B7 accepts the export", b7),
            (B_LINE, b_is_real),
            (B1_EXPORT[bool(judge_only)], b1),
            ("the evaluator's code_sha256 equals amendment 33's gates/*.py sha256",
             lambda: type(meta()["code_sha256"]) is dict and meta()["code_sha256"] == GATES_SHA256),
            *code_checks(repo),
            (AT_COMMIT, at_commit)]


def cmd_post_eval(a, made: list[Path]) -> int:
    if a.commit is None or not COMMIT_RE.fullmatch(a.commit):  # before anything is vetted, made or computed
        raise Refusal(NEEDS_COMMIT)
    if not SHA256_RE.fullmatch(a.real_eval_sha256):
        raise Refusal("--real-eval-sha256 is not 64 lower-case hex (A6's entry's value); nothing ran")
    eval_out, rep = Path(a.eval_out), Path(a.replicates_dir)
    err, = b1c.private_files([(a.err, False)], made=made,
                             inputs=[eval_out / "meta.json", eval_out / "summary.json", rep / "replicates.json",
                                     a.design_config, a.real_eval])
    results = [(line, b1c._truth(fn, err, f"{line}: "))
               for line, fn in post_eval_checks(eval_out, rep, a.raw_root, a.design_config, judge_only=a.judge_only,
                                                commit=a.commit, real_eval=a.real_eval,
                                                real_eval_sha256=a.real_eval_sha256, repo=REPO)]
    ok = all(v for _, v in results)
    b1c._drop_if_empty(err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"post-eval: {'pass' if ok else 'fail'}"])
    return 0 if ok else 1


# the command line -------------------------------------------------------------------------------------------------
COMMANDS = {"step1": cmd_step1, "b1": cmd_b1, "loop-states": cmd_loop_states, "pre-eval": cmd_pre_eval,
            "evaluate": cmd_evaluate, "post-eval": cmd_post_eval}


def parser() -> argparse.ArgumentParser:
    ap = b1c._Parser(prog="b1_real.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("step1", help="the real-side step 1 on decided real gate runs (A4)")
    s.add_argument("--run", action="append", type=Path, help="a gate run folder (repeatable, each with its --gate)")
    s.add_argument("--gate", action="append", help="judge, occam, fresh-seed or train-cv (the i-th --run's)")
    s.add_argument("--err", type=Path, required=True)
    b = sub.add_parser("b1", help="B1's check before the real evaluator (A5): prints 'B1: pass' or 'B1: fail'")
    b.add_argument("--result", action="append", type=Path, required=True, help="a result file (repeatable)")
    b.add_argument("--raw-root", type=Path, required=True, help="the loops folder itself (results/raw/loops)")
    b.add_argument("--design-config", type=Path, required=True, help="the real grid's committed run config")
    b.add_argument("--judge-only", action="store_true", help="the approved fallback: the judge's results alone")
    b.add_argument("--err", type=Path, required=True)
    ls_ = sub.add_parser("loop-states", help="each real grid loop's state (A6)")
    ls_.add_argument("--raw-root", type=Path, required=True)
    ls_.add_argument("--design-config", type=Path, required=True)
    ls_.add_argument("--out", type=Path, required=True, help="the per-loop list, in a gitignored folder")
    ls_.add_argument("--err", type=Path, required=True)
    p = sub.add_parser("pre-eval", help="the checks before the real evaluator (A6)")
    p.add_argument("--sums", action="append", type=Path, required=True, help="a sha256sum file (repeatable)")
    p.add_argument("--err", type=Path, required=True)
    e = sub.add_parser("evaluate", help="the real evaluator's wrapper (A7); the evaluator's arguments after '--'")
    e.add_argument("--commit", default=None, help="pre-eval's printed commit (40 hex)")
    e.add_argument("--status-dir", type=Path, required=True, help="a new folder under results/raw/")
    e.add_argument("--judge-only", action="store_true")
    q = sub.add_parser("post-eval", help="the checks after the real evaluator (A8)")
    q.add_argument("--commit", required=True, help="pre-eval's printed commit (40 hex)")
    q.add_argument("--eval-out", type=Path, required=True)
    q.add_argument("--replicates-dir", type=Path, required=True)
    q.add_argument("--raw-root", type=Path, required=True)
    q.add_argument("--design-config", type=Path, required=True)
    q.add_argument("--real-eval", type=Path, required=True, help="the real-evaluation file A6's entry commits")
    q.add_argument("--real-eval-sha256", required=True, help="its sha256, as A6's entry records it")
    q.add_argument("--judge-only", action="store_true")
    q.add_argument("--err", type=Path, required=True)
    return ap


def _split(argv: list[str]) -> tuple[list[str], list[str] | None]:
    """``evaluate``'s own arguments and the evaluator's (after the first ``--``); other commands take no ``--``."""
    if argv[:1] == ["evaluate"] and "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, None


def main(argv: list[str] | None = None) -> int:
    head, tail = _split(list(sys.argv[1:] if argv is None else argv))
    a = parser().parse_args(head)
    a.evaluator_args = tail
    made: list[Path] = []
    try:
        _own_folder()
        _own_code()
        return COMMANDS[a.cmd](a, made)
    except Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text may hold what must not print
        reason = "the command stopped on an unexpected error, whose text is not printed"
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
