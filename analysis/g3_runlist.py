r"""G3's run-id list and real-evaluation file, validated (docs/g3-runbook.md section 3, gap 5; steps A3 and A6): each
command checks one JSON file against its schema in docs/g3-interface.md section 2.1, with section 15's clarifications
of 2026-11-26 (sha256 e3a3e5e4…; items 14 and 19 touch this schema), and prints only
true-or-false lines and the file's sha256, which the decisions entry that commits the file records and every G3 program
then takes as ``--runlist-sha256`` (or ``--real-eval-sha256``). What the files list is the main session's; this
program checks their form and the few rules the interface states, and reads nothing else (no loop record, no outcome).

    uv run python analysis/g3_runlist.py validate --runlist FILE [--raw-root DIR] --err FILE
    uv run python analysis/g3_runlist.py validate-real-eval --real-eval FILE --runlist FILE --runlist-sha256 HEX
        --err FILE

Every command is run from this checkout's root folder and refuses otherwise. Exit 0 when every line is true, 1 when one
is false, 2 when refused (one fixed line on stderr that names no path and echoes no value: an unreadable file, a
malformed ``--runlist-sha256``, an ``--err`` outside a gitignored folder; ``analysis/b1_check.py``'s output-path rule,
``private_files``, whose helpers this script imports unchanged). Each reason a line is false goes to ``--err``, naming
the field, never its value.

**validate** prints, in order:

- ``schema valid: true|false``: interface 2.1's fields and types (``runlist_problems``). The top level has exactly its
  nine keys; ``format`` is ``bottomless-g3-runlist-v1``; ``prereg_sha256`` the amended PREREG's (df9d9b61…); ``b6``
  exactly its six keys (run ids, a relative design-config path, 64-hex sha256s, ``gate_runs`` mapping each gate run to
  a distinct gate of judge, occam, fresh-seed and train-cv, and ``copies`` keyed ``<gate run>/results.jsonl`` or
  ``<gate run>/decisions.jsonl``); ``selections`` holds at least the ten names the runner and the re-derivation read
  (``READ_SELECTIONS``), each with exactly a selection's thirteen keys: ``runs`` a non-empty list of distinct run ids
  (no run id twice in one selection), ``namespace`` main or real, ``arm`` a name, ``disclosure`` a name or null, ``K``
  a positive integer or null, ``proposer`` null or an object holding any of label, kind and model, each a name or
  null (section 15 item 19: an absent or null key constrains nothing), ``n`` a non-empty set
  of positive integers, ``instances`` and ``draws`` null or non-empty sets, ``spec_fields`` an object,
  ``expected_loops`` a positive integer at least the number of ``not_done`` loops, ``partner`` null or another
  selection's name (``online_rankN``'s is ``luna`` and ``real_online_rankN``'s ``real_greedy``, as 2.1 states), and
  ``not_done`` a list of distinct ``{loop, state, why}`` whose loop is ``<run_id>/<loop_id>`` of a run in the
  selection's ``runs`` and whose state is pending or abandoned; ``replacements`` each exactly ``{run_id, loop_id,
  replaces}``, ``replaces`` naming the abandoned loop in another run with the same loop id (Claude's reading: an
  abandoned loop and its approved replacement share a loop id, ``post_freeze.LoopState``); ``excluded`` and
  ``vprime_real_exclusions`` lists of distinct ``<run_id>/<loop_id>``; no loop both replaced and excluded, and no
  ``not_done`` loop excluded (section 15 item 14, step 6: the runner stops on it);
  ``gated_arms`` a list of names; ``descriptive_runs`` each exactly ``{run_id, arms, use}``. Unknown keys are refused
  (Claude's choice), and a duplicate key or a NaN/Infinity token makes the file invalid.
- ``b6 is the B6 entry's: true|false``: ``b6``'s values are those B6's entry recorded (interface 2.1), as
  ``analysis/b1_check.py`` pins them (``b6_ok``): ``EVAL_RUN_ID``, ``INPUT_RUNS``, the grid config's path, the four gate
  runs and ``COPIES_SHA256`` (the five copies, the Occam decisions.jsonl included). ``loop_list_sha256`` is not pinned
  in code and is checked for its form only (the main session's review of 2026-11-26, point 8).
- ``every run has a folder: true|false``, only with ``--raw-root`` (the loops folder itself, results/raw/loops): every
  loop run the list names (``b6.input_runs``, each selection's ``runs``, each replacement's run and the runs of the
  loops it names in ``replaces``, ``excluded``, ``vprime_real_exclusions`` and ``not_done``) is a folder there. Only
  the folders' names are listed; no file inside them is read. The gate runs (``b6.gate_runs``, under another root) and
  ``descriptive_runs`` (some, such as H0's, live outside the loops folder) are not looked for (Claude's choice).
- ``vprime exclusions are amendment 30's: true|false``: ``vprime_real_exclusions`` holds exactly the ``excluded``
  loops in namespace ``real``, each once (``PREREG.md:1741``: "exactly the loops entry 30 lists as replaced";
  reading it as the real-namespace ones, since ``vprime_real`` refuses a listed loop not among its runs, is Claude's
  reading, for the main session). A loop's namespace is its loop id's first part (``harness.config.LoopSpec.loop_id``
  begins ``<namespace>-``), so no record is read.
- ``gated arms named: true|false``: ``gated_arms`` holds two distinct names, each a gated arm of
  ``harness.rules.GATED_ARMS`` (Claude's choice, beside the brief's rule), and every ``online_rank*`` and
  ``real_online_rank*`` selection's arm is one of them.
- ``runlist sha256: <64-hex>``: the file's bytes' sha256.

**validate-real-eval** prints, in order:

- ``schema valid: true|false``: interface 2.1's real-evaluation file (``real_eval_problems``): exactly its eight
  keys; ``format`` ``bottomless-g3-real-eval-v1``; ``runlist_sha256`` 64-hex; ``run_id`` a run id that does not start
  ``dry-``; ``input_runs`` exactly ``["m3-real-greedy"]``; ``design_config`` a relative path; ``gate_results`` "all"
  or "judge-only"; ``copies`` each ``<run>/results.jsonl`` with a 64-hex sha256, of exactly the four real gate runs
  (m3-real-judge, m3-real-occam, m3-real-fresh-seed, m3-real-train-cv) for "all" and of m3-real-judge alone for
  "judge-only" (``GATE_RESULTS``; runbook A4's run ids; the main session's review, point 7); ``not_complete`` a
  list of distinct ranked-gate result names (``RANKED_GATES``).
- ``names the run-id list: true|false``: the ``--runlist`` file's sha256 is ``--runlist-sha256``, and the file's
  ``runlist_sha256`` is that value.
- ``real-eval sha256: <64-hex>``: the file's bytes' sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))  # this checkout first, before analysis or harness is imported

from analysis import b1_check as b1c  # noqa: E402 - after this checkout is first on sys.path

Refusal = b1c.Refusal
LF = "\n"
RUNLIST_FORMAT = "bottomless-g3-runlist-v1"
REAL_EVAL_FORMAT = "bottomless-g3-real-eval-v1"
AMENDED_PREREG_SHA256 = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
RUNLIST_KEYS = ("format", "prereg_sha256", "b6", "selections", "replacements", "excluded", "vprime_real_exclusions",
                "gated_arms", "descriptive_runs")
B6_KEYS = ("scm_evaluation_run_id", "input_runs", "design_config", "loop_list_sha256", "gate_runs", "copies")
SELECTION_KEYS = ("runs", "namespace", "arm", "disclosure", "K", "proposer", "n", "instances", "draws", "spec_fields",
                  "expected_loops", "partner", "not_done")
PROPOSER_KEYS = ("label", "kind", "model")
NOT_DONE_KEYS = ("loop", "state", "why")
REPLACEMENT_KEYS = ("run_id", "loop_id", "replaces")
DESCRIPTIVE_KEYS = ("run_id", "arms", "use")
# the selections the runner and the re-derivation read (interface 2.1)
READ_SELECTIONS = ("luna", "tpe", "c2", "f0", "k300", "online_rank1", "online_rank2", "real_greedy",
                   "real_online_rank1", "real_online_rank2")
PARTNERS = {"online_rank1": "luna", "online_rank2": "luna", "real_online_rank1": "real_greedy",
            "real_online_rank2": "real_greedy"}
ONLINE_PREFIXES = ("online_rank", "real_online_rank")
NAMESPACES = ("main", "real")
NOT_DONE_STATES = ("pending", "abandoned")
GATE_NAMES = ("judge", "occam", "fresh-seed", "train-cv")
COPY_NAMES = ("results.jsonl", "decisions.jsonl")
REAL_EVAL_KEYS = ("format", "runlist_sha256", "run_id", "input_runs", "design_config", "gate_results", "copies",
                  "not_complete")
# the runs whose results.jsonl copies each form takes: the four real gate runs (runbook A4's run ids), or the judge's
GATE_RESULTS = {"all": ("m3-real-judge", "m3-real-occam", "m3-real-fresh-seed", "m3-real-train-cv"),
                "judge-only": ("m3-real-judge",)}
# B6's gate runs (the B6 entry; analysis/b1_check.py's COPIES_SHA256 names their copies)
B6_GATE_RUNS = {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed", "m2-train-cv": "train-cv"}
REAL_INPUT_RUNS = ["m3-real-greedy"]
# the ten ranked gates by the evaluator's result names (post_freeze.RANKED; the tests check the set)
RANKED_GATES = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar", "llm_judge",
                "train_cv", "fresh_seed", "fresh_agent_recovery", "occam_B32")
SAFE_ID = b1c.SAFE_ID  # harness.runner.RUN_ID_RE's pattern
SHA256_RE = re.compile(r"[0-9a-f]{64}")  # fullmatch
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")  # a selection's name (fullmatch)
LOOP_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}")  # a loop id (fullmatch): LoopSpec.loop_id's characters


class SchemaError(ValueError):
    """A file is not its schema's form; the text names the fields, never their values."""


# small helpers -----------------------------------------------------------------------------------------------------
def _tf(v: bool) -> str:
    return "true" if v else "false"


def _say(lines: Sequence[str]) -> None:
    sys.stdout.write("".join(line + LF for line in lines))


def _cached(fn: Callable[[], object]) -> Callable[[], object]:
    box: dict = {}

    def get():
        if "v" not in box:
            box["v"] = fn()
        return box["v"]

    return get


def _own_folder() -> None:
    if os.path.normcase(str(Path.cwd().resolve())) != os.path.normcase(str(REPO)):
        raise Refusal("run it from this checkout's root folder (the commands' paths are relative); nothing ran")


def _no_constant(name: str):
    raise SchemaError(f"the file holds {name}, which the interface never writes")


def _unique(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise SchemaError("an object holds a key twice")
    return dict(pairs)


def loads(data: bytes):
    """The file's JSON: UTF-8 (no BOM), no NaN or Infinity token, no key twice in an object."""
    return json.loads(data.decode("utf-8"), parse_constant=_no_constant, object_pairs_hook=_unique)


def _name(x) -> bool:
    return isinstance(x, str) and x != "" and x.strip() == x


def _id(x) -> bool:
    return isinstance(x, str) and SAFE_ID.fullmatch(x) is not None


def _hex64(x) -> bool:
    return isinstance(x, str) and SHA256_RE.fullmatch(x) is not None


def _int(x, lo: int) -> bool:
    return type(x) is int and x >= lo


def _distinct(xs: list) -> bool:
    return len({json.dumps(x, sort_keys=True) for x in xs}) == len(xs)


def split_ref(ref) -> tuple[str, str] | None:
    """``<run_id>/<loop_id>`` as (run id, loop id), or None when it is not that form."""
    if not isinstance(ref, str) or ref.count("/") != 1:
        return None
    run, loop = ref.split("/")
    return (run, loop) if _id(run) and LOOP_ID_RE.fullmatch(loop) else None


def loop_namespace(ref: str) -> str:
    """A loop's data namespace, its loop id's first part (``LoopSpec.loop_id`` begins ``<namespace>-``)."""
    return split_ref(ref)[1].split("-", 1)[0]


def _rel_path(x) -> bool:
    """A relative, forward-slash path inside the checkout (no '..', no drive, no backslash)."""
    if not _name(x) or "\\" in x or ":" in x or x.startswith("/"):
        return False
    return all(p not in ("", ".", "..") for p in x.split("/"))


def _keys(obj, keys: Sequence[str], where: str, bad: list[str]) -> bool:
    if not isinstance(obj, dict):
        bad.append(f"{where}: not an object")
        return False
    if sorted(obj) != sorted(keys):
        bad.append(f"{where}: its keys are not exactly {', '.join(keys)}")
        return False
    return True


def _ref_list(x, where: str, bad: list[str]) -> list[str]:
    """A list of distinct ``<run_id>/<loop_id>``; its well-formed entries."""
    if not isinstance(x, list):
        bad.append(f"{where}: not a list")
        return []
    if not _distinct(x):
        bad.append(f"{where}: a loop is listed twice")
    good = [r for r in x if split_ref(r) is not None]
    if len(good) != len(x):
        bad.append(f"{where}: an entry is not <run_id>/<loop_id>")
    return good


# the run-id list ---------------------------------------------------------------------------------------------------
def _b6_problems(b6, bad: list[str]) -> None:
    if not _keys(b6, B6_KEYS, "b6", bad):
        return
    if not _id(b6["scm_evaluation_run_id"]):
        bad.append("b6.scm_evaluation_run_id: not a run id")
    ir = b6["input_runs"]
    if not (isinstance(ir, list) and ir and all(_id(r) for r in ir) and _distinct(ir)):
        bad.append("b6.input_runs: not a non-empty list of distinct run ids")
    if not _rel_path(b6["design_config"]):
        bad.append("b6.design_config: not a relative path")
    if not _hex64(b6["loop_list_sha256"]):
        bad.append("b6.loop_list_sha256: not 64 lower-case hex")
    gr = b6["gate_runs"]
    if not (isinstance(gr, dict) and gr and all(_id(k) for k in gr) and all(v in GATE_NAMES for v in gr.values())
            and len(set(gr.values())) == len(gr)):
        bad.append("b6.gate_runs: not an object of gate runs, each a distinct gate (judge, occam, fresh-seed, "
                   "train-cv)")
        gr = {}
    cp = b6["copies"]
    if not (isinstance(cp, dict) and cp):
        bad.append("b6.copies: not a non-empty object")
        return
    for k, v in cp.items():
        parts = k.split("/")
        if not (len(parts) == 2 and parts[0] in gr and parts[1] in COPY_NAMES and _hex64(v)):
            bad.append("b6.copies: a key is not <gate run>/results.jsonl or <gate run>/decisions.jsonl of a gate run "
                       "in b6.gate_runs, or its sha256 is not 64 lower-case hex")
            break


def _selection_problems(name: str, s, names: set[str], bad: list[str]) -> None:
    w = f"selections.{name}"
    if not _keys(s, SELECTION_KEYS, w, bad):
        return
    runs = s["runs"]
    if not (isinstance(runs, list) and runs and all(_id(r) for r in runs)):
        bad.append(f"{w}.runs: not a non-empty list of run ids")
        runs = []
    elif not _distinct(runs):
        bad.append(f"{w}.runs: a run id is named twice")
    if s["namespace"] not in NAMESPACES:
        bad.append(f"{w}.namespace: not main or real")
    if not _name(s["arm"]):
        bad.append(f"{w}.arm: not a name")
    if not (s["disclosure"] is None or _name(s["disclosure"])):
        bad.append(f"{w}.disclosure: not a name or null")
    if not (s["K"] is None or _int(s["K"], 1)):
        bad.append(f"{w}.K: not a positive integer or null")
    p = s["proposer"]  # null, or any of label, kind and model (section 15 item 19)
    if not (p is None or (isinstance(p, dict) and set(p) <= set(PROPOSER_KEYS)
                          and all(v is None or _name(v) for v in p.values()))):
        bad.append(f"{w}.proposer: not null or an object of label, kind and model, each a name or null")
    n = s["n"]
    if not (isinstance(n, list) and n and all(_int(x, 1) for x in n) and _distinct(n)):
        bad.append(f"{w}.n: not a non-empty set of positive integers")
    inst = s["instances"]
    if not (inst is None or (isinstance(inst, list) and inst and all(_name(x) for x in inst) and _distinct(inst))):
        bad.append(f"{w}.instances: not null or a non-empty set of names")
    dr = s["draws"]
    if not (dr is None or (isinstance(dr, list) and dr and all(_int(x, 0) for x in dr) and _distinct(dr))):
        bad.append(f"{w}.draws: not null or a non-empty set of draw indices")
    if not (isinstance(s["spec_fields"], dict) and all(_name(k) for k in s["spec_fields"])):
        bad.append(f"{w}.spec_fields: not an object of named fields")
    partner = s["partner"]
    if name in PARTNERS:
        if partner != PARTNERS[name]:
            bad.append(f"{w}.partner: not {PARTNERS[name]}")
    elif not (partner is None or (partner in names and partner != name)):
        bad.append(f"{w}.partner: not null or another selection's name")
    nd = s["not_done"]
    if not isinstance(nd, list):
        bad.append(f"{w}.not_done: not a list")
        nd = []
    loops = []
    for x in nd:
        if not _keys(x, NOT_DONE_KEYS, f"{w}.not_done[]", bad):
            continue
        ref = split_ref(x["loop"])
        if ref is None or ref[0] not in runs:
            bad.append(f"{w}.not_done[].loop: not <run_id>/<loop_id> of a run in the selection's runs")
        if x["state"] not in NOT_DONE_STATES:
            bad.append(f"{w}.not_done[].state: not pending or abandoned")
        if not _name(x["why"]):
            bad.append(f"{w}.not_done[].why: not a reason")
        loops.append(x["loop"])
    if not _distinct(loops):
        bad.append(f"{w}.not_done: a loop is listed twice")
    if not (_int(s["expected_loops"], 1) and s["expected_loops"] >= len(nd)):
        bad.append(f"{w}.expected_loops: not a positive integer at least the number of not-done loops")


def runlist_problems(obj) -> list[str]:
    """Every way ``obj`` is not interface 2.1's run-id list (the module docstring), naming fields, not values."""
    bad: list[str] = []
    if not _keys(obj, RUNLIST_KEYS, "the run-id list", bad):
        return bad
    if obj["format"] != RUNLIST_FORMAT:
        bad.append(f"format: not {RUNLIST_FORMAT}")
    if obj["prereg_sha256"] != AMENDED_PREREG_SHA256:
        bad.append("prereg_sha256: not the amended PREREG's sha256")
    _b6_problems(obj["b6"], bad)
    sels = obj["selections"]
    if not isinstance(sels, dict):
        bad.append("selections: not an object")
    else:
        if not all(isinstance(k, str) and NAME_RE.fullmatch(k) for k in sels):
            bad.append("selections: a name is not a lower-case name")
        missing = [k for k in READ_SELECTIONS if k not in sels]
        if missing:
            bad.append(f"selections: lacks {', '.join(missing)}")
        for name, s in sels.items():
            _selection_problems(str(name), s, set(sels), bad)
    reps = obj["replacements"]
    replaced = []
    if not isinstance(reps, list):
        bad.append("replacements: not a list")
    else:
        for r in reps:
            if not _keys(r, REPLACEMENT_KEYS, "replacements[]", bad):
                continue
            ref = split_ref(r["replaces"])
            if not (_id(r["run_id"]) and isinstance(r["loop_id"], str) and LOOP_ID_RE.fullmatch(r["loop_id"])
                    and ref is not None and ref[1] == r["loop_id"] and ref[0] != r["run_id"]):
                bad.append("replacements[]: not a run id and loop id replacing that loop id in another run")
            replaced.append(r["replaces"])
        if not _distinct(replaced):
            bad.append("replacements: a loop is replaced twice")
    excluded = _ref_list(obj["excluded"], "excluded", bad)
    _ref_list(obj["vprime_real_exclusions"], "vprime_real_exclusions", bad)
    if set(map(str, replaced)) & set(excluded):
        bad.append("a loop is both replaced and excluded")
    not_done = [x.get("loop") for s in (sels.values() if isinstance(sels, dict) else [])
                if isinstance(s, dict) and isinstance(s.get("not_done"), list)
                for x in s["not_done"] if isinstance(x, dict)]
    if set(map(str, not_done)) & set(excluded):  # section 15 item 14, step 6: the runner stops on it
        bad.append("a loop is both not done and excluded")
    ga = obj["gated_arms"]
    if not (isinstance(ga, list) and all(_name(a) for a in ga)):
        bad.append("gated_arms: not a list of names")
    dr = obj["descriptive_runs"]
    if not isinstance(dr, list):
        bad.append("descriptive_runs: not a list")
    else:
        for d in dr:
            if _keys(d, DESCRIPTIVE_KEYS, "descriptive_runs[]", bad) and not (
                    _id(d["run_id"]) and isinstance(d["arms"], list) and d["arms"]
                    and all(_name(a) for a in d["arms"]) and _distinct(d["arms"]) and _name(d["use"])):
                bad.append("descriptive_runs[]: not a run id, a non-empty set of arms and a use")
    return bad


def _schema(problems: Callable[[object], list[str]], obj) -> bool:
    bad = problems(obj)
    if bad:
        raise SchemaError("; ".join(bad))
    return True


def loop_runs(obj) -> list[str]:
    """Every loop run the list names (the module docstring's ``every run has a folder``), in first-seen order."""
    out = list(obj["b6"]["input_runs"])
    for s in obj["selections"].values():
        out += list(s["runs"])
        out += [split_ref(x["loop"])[0] for x in s["not_done"]]
    for r in obj["replacements"]:
        out += [r["run_id"], split_ref(r["replaces"])[0]]
    out += [split_ref(x)[0] for x in [*obj["excluded"], *obj["vprime_real_exclusions"]]]
    return list(dict.fromkeys(out))


def b6_ok(obj) -> bool:
    """``b6`` holds the values B6's entry recorded, as ``analysis/b1_check.py`` pins them: the evaluation's run id
    (``EVAL_RUN_ID``), its input runs (``INPUT_RUNS``), the grid's design config (``GRID_CONFIG_SHA256``'s path), the
    four gate runs (``B6_GATE_RUNS``) and the five copies with their sha256 (``COPIES_SHA256``). The per-loop list's
    sha256 is not pinned in code, so it is the schema's form only."""
    b6 = obj["b6"]
    want = {"scm_evaluation_run_id": b1c.EVAL_RUN_ID, "input_runs": list(b1c.INPUT_RUNS),
            "design_config": next(iter(b1c.GRID_CONFIG_SHA256)), "gate_runs": B6_GATE_RUNS,
            "copies": dict(b1c.COPIES_SHA256)}
    bad = [f"b6.{k}" for k, v in want.items() if b6[k] != v]
    if bad:
        raise SchemaError(f"not the B6 entry's values (analysis/b1_check.py's constants): {', '.join(bad)}")
    return True


def runs_have_folders(obj, raw_root: Path) -> bool:
    root = Path(raw_root)
    if not root.is_dir():
        raise SchemaError("--raw-root is not a folder")
    names = {p.name for p in root.iterdir() if p.is_dir()}
    missing = [r for r in loop_runs(obj) if r not in names]
    if missing:
        raise SchemaError(f"{len(missing)} run(s) named in the list have no folder under --raw-root")
    return True


def vprime_ok(obj) -> bool:
    """``vprime_real_exclusions`` is exactly ``excluded``'s loops in namespace real, each once."""
    vp, exc = obj["vprime_real_exclusions"], obj["excluded"]
    if not (isinstance(vp, list) and isinstance(exc, list)) or any(split_ref(x) is None for x in [*vp, *exc]):
        raise SchemaError("excluded or vprime_real_exclusions is not a list of <run_id>/<loop_id>")
    return _distinct(vp) and set(vp) == {x for x in exc if loop_namespace(x) == "real"}


def gated_ok(obj) -> bool:
    """``gated_arms`` holds two distinct gated arms, and each online selection's arm is one of them."""
    from harness.rules import is_gated

    arms, sels = obj["gated_arms"], obj["selections"]
    if not (isinstance(arms, list) and len(arms) == 2 and all(isinstance(a, str) for a in arms)
            and arms[0] != arms[1] and all(is_gated(a) for a in arms)):
        return False
    online = [k for k in sels if str(k).startswith(ONLINE_PREFIXES)]
    return all(isinstance(sels[k], dict) and sels[k].get("arm") in arms for k in online)


# the real-evaluation file ------------------------------------------------------------------------------------------
def real_eval_problems(obj) -> list[str]:
    """Every way ``obj`` is not interface 2.1's real-evaluation file (the module docstring)."""
    bad: list[str] = []
    if not _keys(obj, REAL_EVAL_KEYS, "the real-evaluation file", bad):
        return bad
    if obj["format"] != REAL_EVAL_FORMAT:
        bad.append(f"format: not {REAL_EVAL_FORMAT}")
    if not _hex64(obj["runlist_sha256"]):
        bad.append("runlist_sha256: not 64 lower-case hex")
    if not (_id(obj["run_id"]) and not obj["run_id"].lower().startswith("dry-")):
        bad.append("run_id: not a run id of a real run")
    if obj["input_runs"] != REAL_INPUT_RUNS:
        bad.append("input_runs: not exactly m3-real-greedy")
    if not _rel_path(obj["design_config"]):
        bad.append("design_config: not a relative path")
    form = obj["gate_results"]
    if form not in GATE_RESULTS:
        bad.append("gate_results: not all or judge-only")
    cp = obj["copies"]
    if not isinstance(cp, dict):
        bad.append("copies: not an object")
    else:
        runs = [k.split("/")[0] for k in cp if isinstance(k, str) and k.count("/") == 1]
        if len(runs) != len(cp) or not all(_id(r) for r in runs) or not all(
                k.endswith("/results.jsonl") for k in cp) or not all(_hex64(v) for v in cp.values()):
            bad.append("copies: a key is not <run>/results.jsonl, or its sha256 is not 64 lower-case hex")
        elif form in GATE_RESULTS and sorted(runs) != sorted(GATE_RESULTS[form]):
            bad.append("copies: not the four real gate runs' results (all), or the judge's alone (judge-only)")
    nc = obj["not_complete"]
    if not (isinstance(nc, list) and all(g in RANKED_GATES for g in nc) and _distinct(nc)):
        bad.append("not_complete: not a list of distinct ranked-gate result names")
    return bad


# the commands ------------------------------------------------------------------------------------------------------
def _read_bytes(p: Path, what: str) -> bytes:
    try:
        return Path(p).read_bytes()
    except OSError:
        raise Refusal(f"a {what} file cannot be read; nothing ran") from None


def cmd_validate(a, made: list[Path]) -> int:
    data = _read_bytes(a.runlist, "--runlist")
    err, = b1c.private_files([(a.err, False)], inputs=[a.runlist], made=made)
    obj = _cached(lambda: loads(data))
    checks = [("schema valid", lambda: _schema(runlist_problems, obj())), ("b6 is the B6 entry's", lambda: b6_ok(obj()))]
    if a.raw_root is not None:
        checks.append(("every run has a folder", lambda: runs_have_folders(obj(), a.raw_root)))
    checks += [("vprime exclusions are amendment 30's", lambda: vprime_ok(obj())),
               ("gated arms named", lambda: gated_ok(obj()))]
    results = [(line, b1c._truth(fn, err, f"{line}: ")) for line, fn in checks]
    b1c._drop_if_empty(err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"runlist sha256: {hashlib.sha256(data).hexdigest()}"])
    return 0 if all(v for _, v in results) else 1


def cmd_validate_real_eval(a, made: list[Path]) -> int:
    if not SHA256_RE.fullmatch(a.runlist_sha256):
        raise Refusal("--runlist-sha256 is not 64 lower-case hex; nothing ran")
    data = _read_bytes(a.real_eval, "--real-eval")
    runlist = _read_bytes(a.runlist, "--runlist")
    err, = b1c.private_files([(a.err, False)], inputs=[a.real_eval, a.runlist], made=made)
    obj = _cached(lambda: loads(data))

    def names() -> bool:
        return hashlib.sha256(runlist).hexdigest() == a.runlist_sha256 and obj()["runlist_sha256"] == a.runlist_sha256

    checks = [("schema valid", lambda: _schema(real_eval_problems, obj())), ("names the run-id list", names)]
    results = [(line, b1c._truth(fn, err, f"{line}: ")) for line, fn in checks]
    b1c._drop_if_empty(err)
    _say([f"{line}: {_tf(v)}" for line, v in results] + [f"real-eval sha256: {hashlib.sha256(data).hexdigest()}"])
    return 0 if all(v for _, v in results) else 1


COMMANDS = {"validate": cmd_validate, "validate-real-eval": cmd_validate_real_eval}


def parser() -> argparse.ArgumentParser:
    ap = b1c._Parser(prog="g3_runlist.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="the run-id list against interface 2.1 (A3)")
    v.add_argument("--runlist", type=Path, required=True)
    v.add_argument("--raw-root", type=Path, default=None, help="the loops folder itself (results/raw/loops)")
    v.add_argument("--err", type=Path, required=True)
    r = sub.add_parser("validate-real-eval", help="the real-evaluation file against interface 2.1 (A6)")
    r.add_argument("--real-eval", type=Path, required=True)
    r.add_argument("--runlist", type=Path, required=True)
    r.add_argument("--runlist-sha256", required=True, help="the run-id list's sha256, as A3's entry records it")
    r.add_argument("--err", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    made: list[Path] = []
    try:
        _own_folder()
        return COMMANDS[a.cmd](a, made)
    except Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text is not printed
        reason = "the command stopped on an unexpected error, whose text is not printed"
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
