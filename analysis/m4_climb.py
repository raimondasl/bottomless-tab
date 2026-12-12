"""R39: optimism, the decomposition and the gate rankings stratified by measured climb type, two-step against
one-step. Exploratory throughout (PREREG.md:764, :1159; PLAN.md:453; the M4 map's R39, runbook Gap 16).

    uv run python -m analysis.m4_climb loops --run-id <id> [--admission FILE] [--loops FILE ...] [--replay DIR ...]
        [--out DIR]
    uv run python -m analysis.m4_climb gates --run-id <id> [--admission FILE] --input-run <run id> [--input-run ...]
        --prereg-version <64-hex> --copies DIR [--bootstrap 2000] [--raw-root DIR] [--out DIR]

**The strata** (PREREG.md:296-298, the table at :280-293). ``analysis.m3_instances.strata`` on the admission record
(``--admission``; default ``m3_instances.SOURCE``, results/admission/admission-20261002/meta.json, list ``admitted``,
field ``measured_climb``), refused unless the sizes are ``m3_instances.EXPECTED_SIZES`` (7 two-step, 5 one-step,
PREREG.md:297). SCM only: real datasets have no climb type, so a loop of a real-data namespace
(``gates.common.is_real_namespace``) is left out and counted. A loop of an SCM instance the admission record does not
list is also left out, counted and named (Claude's choice: the readings are of admitted instances only).

**``loops``: optimism, and with ``--replay`` the decomposition** (exploratory).
- *Optimism* from the committed ``loops.jsonl`` files (``--loops``, repeatable; the same (run, loop) in two lines is
  refused): ``inference.reads`` at each K any line has a read at (the nested reads and each loop's own K). Per
  stratum × arm (``inference.arm_of``: arm, disclosure, the loop's own K, proposer label) × n × read K,
  ``inference.mean_boot(rows, q, by='loop', parts=('m4-climb', stratum, arm, 'n<n>', 'K<K>'))`` for q in ``O_SU``
  (E1 in SU) and ``tgain_SU`` (E2 in SU): the plain mean over loops with the two-stage bootstrap (instances, then
  loops; 2,000 replicates, seed 20261016, seed string ``20261016/inference/mean/m4-climb/<stratum>/<arm>/n<n>/K<K>``;
  PREREG.md:717). The rows are first sorted by (namespace, instance, draw, n, run, loop), so the draw does not depend
  on the order of the input files (Claude's choice).
- *The difference* (Claude's choice, stated in the build spec): two-step minus one-step, the difference of the two
  strata's means, from independent stratum bootstraps: replicate b is replicate b of the two-step reading minus
  replicate b of the one-step reading, whose seed strings differ in the stratum (so the streams are independent); an
  undefined replicate counts against, as ``mean_boot``'s do (``STATISTICS["difference"]``).
- *The decomposition* (``--replay DIR``, repeatable; a ``loop_replay --out`` folder holding ``replay.json`` and
  ``replay_loops.jsonl``, both hashed): the same readings for ``S_K_SU`` and ``A_K_SU`` (PREREG.md:723-735), from
  each loop's reads in the main candidate set ``valid`` with every read (``loop_replay._reads(loop, 'valid',
  'all')``; Claude's choice: PREREG.md:719 names ``valid`` the main set). Every read K the replay holds is read, as
  for optimism: the nested reads at 10, 30, 100 and 300 up to the loop's K, plus the loop's own K (PREREG.md:714,
  design §2.6). R37's module keeps only K in (10, 30, 100, 300); for the grid (K = 100) the two sets are the same,
  and for a loop whose K is none of those four this reads one K more than R37's. The replay's loop lines carry the
  experiment, not the disclosure, so the experiment stands in for it in the arm label, as R37's module does
  (``<arm>/<experiment>/K<loop K>/<proposer label>``); the namespace comes from the replay's ``replay.json``, and a
  replay pooling namespaces is refused. A replay of a gated arm is refused (PREREG.md:1644: a gated run never goes to
  the frozen replay), as is a ``replay.json`` whose loops are not its ``replay_loops.jsonl``'s.

**``gates``: the gate readings and rankings per stratum** (exploratory). ``g3_runner.edit_table`` on the input runs
(``m2-f1-grid``), the raw root, the B6 copies' ``results.jsonl`` files (``--copies DIR``: every
``DIR/<gate run>/results.jsonl``, sorted; ``post_freeze.copy_inputs``' layout; refused unless their names relative
to ``DIR`` and their sha256s are exactly the ``results.jsonl`` entries of ``b1_check.COPIES_SHA256``, B6's recorded
copies, so no other result file is read without notice; Occam's ``decisions.jsonl``, which ``edit_table`` does not
need, is neither compared nor read) and ``version = {'expected_settings': <the frozen settings with
'bootstrap' set to --bootstrap>, 'gate_settings': <the frozen gate settings>}`` from
``post_freeze.frozen_command(PREREG_CHAIN[0], 'scm')``, with ``--prereg-version`` and ``check_git=True``.
``--prereg-version`` must be a version in ``post_freeze.PREREG_CHAIN`` with no entry after the first one up to it
changing what the SCM evaluator computes, so the first entry's settings are that version's (Claude's choice: a guard
on reading the frozen settings from ``PREREG_CHAIN[0]``); ``edit_table``'s loader then checks that the checkout's
PREREG.md is that version, committed and unchanged. Then, for each stratum s and each n-stratum of
``N_STRATA`` (n = 200, 2,000, 20,000 and the pooled n >= 2,000) that ``gates.evaluate.strata_masks`` gives,
``gates.evaluate.evaluate_stratum(tab, strata_masks(tab, settings)[n] & isin(tab.instance, S[s]), '<s>/<n>',
settings, joint=<the evaluation's joint draw>)``. The joint draw (``gates.evaluate.joint_draw``) is the evaluation's
one draw over all instances, built once, so the two strata and every n-stratum read the same replicates (Claude's
choice, stated in the build spec: a replicate drawing no instance of the stratum is undefined there, counted in each
interval's ``undefined`` and left out of the evaluator's descriptive interval). The ten ranked gates
(``post_freeze.RANKED``) are reported: AUC, ``matched_dfpr``, ``matched_fpr`` and ``native_rate`` with the
evaluator's 95% percentile intervals.
- *The ranking per stratum* by the top-2 statistic (PREREG.md:1081-1082 with B2, B4 and B5, PREREG.md:1524-1530):
  the unweighted mean of the n = 200 and n = 2,000 ``matched_dfpr`` points, rounded by ``numpy.round(x, 12)``
  (``post_freeze.r12``), lower first; ties, level by level, to the higher mean AUC, the lower mean extra dollars per
  decision, the lower mean extra CPU seconds per decision (a score-only gate's null CPU seconds count as 0, B5), then
  the earlier gate in section 7.2's order; a level at which a tied gate's value is undefined does not decide
  (``post_freeze._top2_order``, the G2 rule's own code, on values built as ``post_freeze.top2`` builds them from the
  stratum's ``evaluate_stratum`` results). A gate whose ``matched_dfpr`` is undefined in either stratum is not ranked
  and is listed with that stratum (B2). A ranked gate absent from the table is refused (B2: absence is not
  undefined); a gate present in the table but with no edit in a climb stratum's n-stratum is undefined there
  (Claude's reading). The ranking decides nothing: the G2 top 2 and H4's gate stay B6's (PREREG.md:1532).

**Writes** ``summary.json`` (format ``bottomless-m4-climb-v1``: the strata; ``optimism`` and ``decomposition``, lists
of (arm, n, K) rows each holding per quantity the two strata's readings and their difference, with their input counts
in ``optimism_inputs`` and ``decomposition_inputs``; ``gates`` as {stratum: {n-stratum: {gate: {auc, matched_dfpr,
matched_fpr, native_rate, each with its ci95}}}} with the counts in ``gates_meta``, which also holds the table's
flags (``EditTable.flags``, e.g. ``external_rows_unmatched``, counts only) and the whole table's edit-set sha256
(``gates.evaluate.edit_set_sha256(tab.loop, tab.a)``); ``ranking`` as {stratum: [the
ranked gates in order]} with ``ranking_detail``; ``statistics``, each statistic's text; and the label ``exploratory
(PREREG.md:764, :1159)``; a part the subcommand does not compute is null), ``summary.md`` and ``meta.json`` (git
commit and dirty flags from ``loop_summary.git_info``, PREREG sha256, every input file's path and sha256, the UTC
times, the command, the package versions and ``uv.lock``'s sha256; the raw loop records the gates subcommand reads
are named by run id and raw root, as ``gates.evaluate``'s own meta names them, not file by file, with the table's
edit-set sha256 so the edit set read can be compared later) in ``--out`` (default
``results/m4-climb/<run id>``; refused if it already holds a ``summary.json``). Every path written is relative to the
repository root (``outside-repo/<folder>/<name>`` outside it, with no part naming the home folder), and the files
pass through ``loop_summary.committed``. The console carries fixed lines only: the counts of inputs, then ``wrote
<path>`` and ``sha256 <hex> <path>`` per file, or ``refused: <reason>`` on stderr (exit 2); never an estimate,
interval, rate, count of edits, rank or gain. Run as ``python -m``, the numeric libraries use one thread.

**Claude's choices** beyond the build spec's two (the difference and the joint draw), each marked where the code
makes it: (1) a loop of an SCM instance outside the admission record is left out and named, not refused; (2) the rows
are sorted before the bootstrap; (3) the replay is read in its main candidate set with every read, the experiment
standing in for the disclosure, and gated arms and pooled namespaces are refused; (4) the PREREG chain guard on
``--prereg-version``; (5) the ten ranked gates are the ones reported, and a gate with no edit in a climb stratum's
n-stratum is undefined there; (6) the mapped command's alternative ``--decomp <R37's summary.json>`` is not built:
that summary pools the instances, so it cannot be split by climb type, and the decomposition reads the replay
folders instead.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":  # one thread, set before numpy loads (CLAUDE.md: single-threaded workers)
    for _v in THREAD_ENV:
        os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from analysis import inference as inf  # noqa: E402
from analysis import loop_replay as lr  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import m3_instances as m3  # noqa: E402
from bottomless.seeds import REPO_ROOT  # noqa: E402
from gates.common import is_real_namespace  # noqa: E402
from harness import records, rules  # noqa: E402
from harness.runner import RUN_ID_RE  # noqa: E402

FORMAT = "bottomless-m4-climb-v1"
LABEL = "exploratory (PREREG.md:764, :1159)"
EXPERIMENT = "m4-climb"
SCRIPT = "analysis/m4_climb.py"
STRATA = m3.STRATA  # ("two_step", "one_step")
DIFF = "two_step_minus_one_step"
PART = "m4-climb"
LOOP_QUANTITIES = ("O_SU", "tgain_SU")  # E1 and E2 in SU (inference.reads)
REPLAY_QUANTITIES = ("S_K_SU", "A_K_SU")  # definition 8's split (loop_replay)
REPLAY_CANDIDATES, REPLAY_SUBSET = "valid", "all"
N_STRATA = ("n=200", "n=2000", "n=20000", "n>=2000")  # the evaluator's n-strata read here (not "pooled")
GATE_METRICS = ("auc", "matched_dfpr", "matched_fpr", "native_rate")
B_LOOPS = inf.BOOTSTRAP  # 2,000 (PREREG.md:717)
B_GATES = 2000
NEVER_RUNS = ("m3-online-confirmation", "m3-real-online")  # PREREG.md:1644: gated runs never go to the frozen replay
LF = "\n"

STATISTICS = {
    "strata": "analysis.m3_instances.strata on the admission record (list 'admitted', field 'measured_climb'), "
              "refused unless 7 two-step and 5 one-step (m3_instances.EXPECTED_SIZES; PREREG.md:297); SCM only: a "
              "loop of a real-data namespace, or of an instance the record does not list, is left out and counted.",
    "optimism": "Per stratum x arm (inference.arm_of) x n x read K: inference.mean_boot(rows, q, by='loop', "
                "parts=('m4-climb', stratum, arm, 'n<n>', 'K<K>')) for q in O_SU (E1 in SU) and tgain_SU (E2 in "
                "SU), on inference.reads of the loops.jsonl lines at each K; the plain mean over loops with the "
                "two-stage bootstrap (instances, then loops), 2,000 replicates, seed 20261016, seed string "
                "20261016/inference/mean/m4-climb/<stratum>/<arm>/n<n>/K<K>; rows sorted by (namespace, instance, "
                "draw, n, run, loop) first.",
    "difference": "Claude's choice (stated in the build spec): two-step minus one-step, the difference of the two "
                  "strata's means from independent stratum bootstraps: point = mean(two-step) - mean(one-step); "
                  "replicate b = replicate b of the two-step reading - replicate b of the one-step reading (their "
                  "seed strings differ in the stratum, so the streams are independent); 95% and 90% percentile "
                  "intervals over the replicates, an undefined replicate counted against (as mean_boot's); only "
                  "where both strata have the (arm, n, K) group.",
    "decomposition": "As 'optimism' for S_K_SU and A_K_SU (definition 8, loop_replay), from each replayed loop's "
                     "reads in the candidate set 'valid' with every read (loop_replay._reads(loop, 'valid', 'all')); "
                     "every read K the replay holds, as for optimism: the nested reads at 10, 30, 100 and 300 up to "
                     "the loop's K plus the loop's own K (PREREG.md:714, design section 2.6), so for a loop whose K is "
                     "not one of those four this reads one K more than R37's module, which keeps only 10, 30, 100 "
                     "and 300 (the same set for the grid, K = 100); the arm label takes the loop's experiment in "
                     "place of the disclosure, as R37's module does; the same seed parts rule.",
    "gates": "g3_runner.edit_table on the input runs and the B6 copies' results.jsonl (refused unless their names "
             "and sha256s are the results.jsonl entries of b1_check.COPIES_SHA256) under the frozen SCM "
             "evaluator settings (post_freeze.frozen_command(PREREG_CHAIN[0], 'scm')) with bootstrap set to the "
             "run's B; then per stratum and n-stratum gates.evaluate.evaluate_stratum(tab, strata_masks(tab, "
             "settings)[n] & isin(tab.instance, stratum's instances), '<stratum>/<n>', settings) on the "
             "evaluation's one joint draw over all instances (Claude's choice, stated in the build spec: a "
             "replicate drawing no instance of the stratum is undefined there and counted in 'undefined'); the "
             "evaluator's 95% percentile intervals.",
    "ranking": "Per stratum, the ten ranked gates by the top-2 statistic: the unweighted mean of the n=200 and "
               "n=2000 matched_dfpr points, rounded with numpy.round(x, 12) (B4), lower first; ties to the higher "
               "mean AUC, then the lower mean extra dollars per decision, then the lower mean extra CPU seconds per "
               "decision (a score-only gate's null CPU counts as 0, B5), then section 7.2's order; a level at which "
               "a tied gate's value is undefined does not decide (PREREG.md:1081-1082, :1524-1530; "
               "post_freeze._top2_order); a gate whose matched_dfpr is undefined in either stratum is not ranked "
               "(B2). Decides nothing: the G2 top 2 stays B6's.",
}


class Refused(ValueError):
    """The inputs cannot be read as this module reads them (module docstring)."""


# paths, hashes, inputs ------------------------------------------------------------------------------------------------
def rel(p) -> str:
    """A path relative to the repository root; outside it, ``outside-repo/`` and at most its last two parts, leaving
    out the home folder, every folder above it and any part holding the home folder's name, so that no user name is
    written."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        home = Path.home().resolve()
        name = home.name.casefold()

        def keep(q: Path) -> bool:
            return bool(q.name) and q != home and q not in home.parents and not (name and name in q.name.casefold())

        return "/".join(["outside-repo", *(q.name for q in (p.parent, p) if keep(q))])


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read(path, what: str) -> bytes:
    p = Path(path)
    if not p.is_file():
        raise Refused(f"{what} {rel(p)} is missing")
    return p.read_bytes()


def _jsonl(data: bytes, where: str) -> list[dict]:
    out = []
    for i, line in enumerate(data.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise Refused(f"{where}: line {i + 1} is damaged") from None
        if not isinstance(row, dict):
            raise Refused(f"{where}: line {i + 1} is not an object")
        out.append(row)
    return out


def load_strata(path) -> tuple[dict[str, list[str]], dict]:
    """The measured climb-type strata (``m3_instances.strata``), refused unless 7 / 5; and the file's input record."""
    data = _read(path, "the admission record")
    try:
        adm = json.loads(data.decode("utf-8"))
    except ValueError:
        raise Refused(f"the admission record {rel(path)} is damaged") from None
    if not isinstance(adm, dict):
        raise Refused(f"the admission record {rel(path)} is not an object")
    try:
        by = m3.strata(adm)
    except m3.Refused as e:  # a SystemExit subclass: turned into this module's refusal
        raise Refused(f"the admission record {rel(path)}: {e}") from None
    sizes = {s: len(v) for s, v in by.items()}
    if sizes != m3.EXPECTED_SIZES:
        raise Refused(f"the admission record's strata are {sizes}, not {m3.EXPECTED_SIZES} (PREREG.md:297)")
    return by, {"path": rel(path), "sha256": sha256_bytes(data), "what": "admission record"}


def stratum_of(strata: Mapping[str, Sequence[str]]) -> dict[str, str]:
    return {i: s for s in STRATA for i in strata[s]}


def seed_string(parts: Sequence) -> str:
    """``mean_boot``'s seed string for these parts (``inference.weights``: ("inference", "mean", *parts))."""
    return "/".join([str(ls.SEED), "inference", "mean", *map(str, parts)])


def _order(r: Mapping) -> tuple:
    return (str(r.get("namespace")), str(r["instance_id"]), int(r["draw"]), int(r["n_val"]), str(r.get("run_id")),
            str(r.get("loop_id")))


# the readings (optimism and the decomposition) ------------------------------------------------------------------------
def _boot_summary(b: inf.Boot) -> dict:
    return b.summary()


def stratified(rows: Sequence[dict], strata: Mapping[str, Sequence[str]], quantities: Sequence[str],
               B: int = B_LOOPS) -> list[dict]:
    """Per (arm, n, read K) group and quantity: each stratum's ``mean_boot`` reading and the two-step minus one-step
    difference (``STATISTICS``). ``rows`` are ``inference.reads``-shaped rows of admitted instances."""
    of = stratum_of(strata)
    groups: dict = defaultdict(lambda: {s: [] for s in STRATA})
    for r in sorted(rows, key=_order):
        groups[(inf.arm_of(r), int(r["n_val"]), int(r["K"]))][of[r["instance_id"]]].append(r)
    out = []
    for (arm, n, K) in sorted(groups):
        by_s = groups[(arm, n, K)]
        entry = {"arm": arm, "n_val": n, "K": K, "quantities": {}}
        for q in quantities:
            per, boots = {}, {}
            for s in STRATA:
                rs = [r for r in by_s[s] if r.get(q) is not None and math.isfinite(float(r[q]))]
                if not rs:
                    per[s] = None
                    continue
                parts = (PART, s, arm, f"n{n}", f"K{K}")
                try:
                    b = inf.mean_boot(rs, q, by="loop", B=B, parts=parts)
                except ValueError as e:  # two loops of one arm in one cell (inference.one_loop_per_cell)
                    raise Refused(f"{q} in {s} / {arm} / n{n} / K{K}: {e}") from None
                boots[s] = b
                per[s] = {**_boot_summary(b), "loops": len(rs), "instances": len({r["instance_id"] for r in rs}),
                          "namespaces": sorted({str(r.get("namespace")) for r in rs}),
                          "truncated_reads": sum(bool(r.get("truncated")) for r in rs),
                          "seed_parts": ["inference", "mean", *parts], "seed_string": seed_string(parts)}
            if all(s in boots for s in STRATA):
                a, c = boots[STRATA[0]], boots[STRATA[1]]
                point = None if a.point is None or c.point is None else a.point - c.point
                d = inf.Boot(point, a.reps - c.reps, undefined="against")
                per[DIFF] = _boot_summary(d)
            else:
                per[DIFF] = None
            entry["quantities"][q] = per
        out.append(entry)
    return out


def loops_inputs(paths: Sequence) -> tuple[list[dict], list[dict]]:
    """The loops.jsonl lines of every file (each hashed), refusing the same (run, loop) twice."""
    lines, inputs, seen = [], [], {}
    for p in dict.fromkeys(str(Path(x).resolve()) for x in paths):
        data = _read(p, "the loops file")
        rows = _jsonl(data, rel(p))
        for r in rows:
            k = (r.get("run_id"), r.get("loop_id"))
            if k in seen:
                raise Refused(f"loop {k} is in {seen[k]} and {rel(p)}; it would count twice")
            seen[k] = rel(p)
        lines += rows
        inputs.append({"path": rel(p), "sha256": sha256_bytes(data), "what": "loops.jsonl", "lines": len(rows),
                       "sensitivity_lines": sum("sensitivity" in r for r in rows)})
    return lines, inputs


def admitted(items: Sequence[dict], of: Mapping[str, str], ns_of) -> tuple[list[dict], dict]:
    """The items of admitted SCM instances, and the counts of those left out (real-data namespace; not admitted)."""
    keep, real, other = [], 0, Counter()
    for x in items:
        if is_real_namespace(ns_of(x)):
            real += 1
        elif x.get("instance_id") not in of:
            other[str(x.get("instance_id"))] += 1
        else:
            keep.append(x)
    return keep, {"real_dataset": real, "not_admitted": sum(other.values()),
                  "not_admitted_instances": sorted(other)}


def optimism(lines: Sequence[dict], strata: Mapping[str, Sequence[str]], B: int = B_LOOPS) -> dict:
    """``inference.reads`` at each K any line has a read at, stratified (``stratified``)."""
    keep, left = admitted(lines, stratum_of(strata), lambda r: r.get("namespace"))
    ks = sorted({int(e["K"]) for r in keep for e in r.get("reads") or [] if isinstance(e.get("K"), int)})
    rows, skipped = [], Counter()
    for K in ks:
        sk: list = []
        try:
            rows += inf.reads(keep, K=K, skipped=sk)
        except (KeyError, TypeError, ValueError) as e:
            raise Refused(f"inference.reads at K = {K}: {type(e).__name__}: {e}") from None
        skipped.update(f"K{K}: {why}" for _, _, why in sk)
    return {"rows": stratified(rows, strata, LOOP_QUANTITIES, B), "lines": len(lines), "lines_read": len(keep),
            "left_out": left, "read_Ks": ks, "reads_skipped": dict(sorted(skipped.items()))}


def read_replay(d, candidates: str = REPLAY_CANDIDATES) -> dict:
    """One ``loop_replay --out`` folder: its loops (each given its replay's namespace), with both files' sha256."""
    d = Path(d)
    pl, pj = d / "replay_loops.jsonl", d / "replay.json"
    bl, bj = _read(pl, "the replay file"), _read(pj, "the replay file")
    try:
        rj = json.loads(bj.decode("utf-8"))
    except ValueError:
        raise Refused(f"{rel(pj)} is damaged") from None
    if not isinstance(rj, dict) or rj.get("generated_by") != "analysis/loop_replay.py":
        raise Refused(f"{rel(pj)} was not written by analysis/loop_replay.py")
    loops = _jsonl(bl, rel(pl))
    if rj.get("loops") != loops:
        raise Refused(f"{rel(pj)}'s loops are not {rel(pl)}'s: the two files are not one replay")
    bad = sorted(set(rj.get("run_ids") or []) & set(NEVER_RUNS))
    if bad:
        raise Refused(f"{rel(d)} replays {bad}, which PREREG.md:1644 keeps from the frozen replay")
    ns = rj.get("namespaces") or []
    if len(ns) != 1:
        raise Refused(f"{rel(d)} pools namespaces {ns}; its loops cannot be placed in (namespace, instance, draw) "
                      f"cells")
    for lp in loops:
        if rules.is_gated(str(lp.get("arm"))):
            raise Refused(f"{rel(d)}: loop {lp.get('loop_id')} is of the gated arm {lp.get('arm')} (PREREG.md:1644)")
        if candidates not in (lp.get("reads") or {}):
            raise Refused(f"{rel(d)}: loop {lp.get('loop_id')} has no {candidates!r} candidate set")
        lp["namespace"] = ns[0]
    return {"path": rel(d), "loops": loops, "run_ids": rj.get("run_ids"),
            "inputs": [{"path": rel(pl), "sha256": sha256_bytes(bl), "what": "replay_loops.jsonl", "lines": len(loops)},
                       {"path": rel(pj), "sha256": sha256_bytes(bj), "what": "replay.json"}]}


def read_replays(dirs: Sequence) -> list[dict]:
    reps = [read_replay(Path(d)) for d in dict.fromkeys(str(Path(d).resolve()) for d in dirs)]
    seen: dict = {}
    for r in reps:
        for lp in r["loops"]:
            k = (lp.get("run_id"), lp.get("loop_id"))
            if k in seen:
                raise Refused(f"loop {k} is in two replays ({seen[k]} and {r['path']}); it would count twice")
            seen[k] = r["path"]
    return reps


def replay_rows(loops: Sequence[dict]) -> list[dict]:
    """One row per (replayed loop, read) in the main candidate set with every read, shaped for ``mean_boot``."""
    out = []
    for lp in loops:
        for K, e in lr._reads(lp, REPLAY_CANDIDATES, REPLAY_SUBSET).items():
            out.append({"run_id": lp.get("run_id"), "loop_id": lp.get("loop_id"), "namespace": lp.get("namespace"),
                        "instance_id": lp["instance_id"], "draw": int(lp["draw"]), "n_val": int(lp["n_val"]),
                        "arm": lp.get("arm"), "disclosure": lp.get("disclosure") or lp.get("experiment"),
                        "loop_K": lp.get("K"), "proposer_label": lp.get("proposer_label"), "K": int(K),
                        "truncated": bool(e.get("truncated")),
                        **{q: e.get(q) for q in REPLAY_QUANTITIES}})
    return out


def decomposition(replays: Sequence[dict], strata: Mapping[str, Sequence[str]], B: int = B_LOOPS) -> dict:
    loops = [lp for r in replays for lp in r["loops"]]
    keep, left = admitted(loops, stratum_of(strata), lambda lp: lp.get("namespace"))
    return {"rows": stratified(replay_rows(keep), strata, REPLAY_QUANTITIES, B), "loops": len(loops),
            "loops_read": len(keep), "left_out": left, "candidates": REPLAY_CANDIDATES, "subset": REPLAY_SUBSET}


# the gates ------------------------------------------------------------------------------------------------------------
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def gates_version(prereg_version: str, bootstrap: int, chain: Sequence[Mapping] | None = None) -> tuple[dict, dict]:
    """``edit_table``'s ``version``: ``post_freeze.frozen_command(chain[0], 'scm')``'s settings with ``bootstrap`` set
    and its gate settings; refused unless ``prereg_version`` is in the chain with no entry after the first up to it
    changing what the SCM evaluator computes. Returns (version, a record of what was read)."""
    from analysis import post_freeze as pf

    chain = pf.PREREG_CHAIN if chain is None else chain
    if not isinstance(prereg_version, str) or not HEX64.match(prereg_version):
        raise Refused("--prereg-version must be a full sha256 (64 lowercase hex)")
    pos = next((i for i, e in enumerate(chain) if e["sha256"] == prereg_version), None)
    if pos is None:
        raise Refused(f"--prereg-version {prereg_version[:12]} is not in post_freeze.PREREG_CHAIN")
    changed = [e["sha256"][:12] for e in chain[1:pos + 1] if e["changes_evaluator"].get("scm", True)]
    if changed:
        raise Refused(f"PREREG versions {changed} change what the SCM evaluator computes, so PREREG_CHAIN[0]'s "
                      f"settings are not {prereg_version[:12]}'s")
    if not isinstance(bootstrap, int) or bootstrap < 1:
        raise Refused("--bootstrap must be a positive integer")
    entry = chain[0]
    try:
        cmd = pf.frozen_command(entry, "scm")
    except (pf.Refused, OSError, ValueError) as e:
        raise Refused(f"the frozen evaluator command: {e}") from None
    settings = dict(cmd["settings"])
    frozen_B = settings.get("bootstrap")
    settings["bootstrap"] = int(bootstrap)
    sf = Path(entry["settings_file"])
    return ({"expected_settings": settings, "gate_settings": cmd["gate_settings"]},
            {"settings_file": {"path": rel(sf), "sha256": entry["settings_sha256"], "what": "frozen settings"},
             "chain_entry": entry["sha256"], "chain_position_of_prereg_version": pos, "frozen_bootstrap": frozen_B,
             "bootstrap": int(bootstrap)})


def expected_copies() -> dict[str, str]:
    """B6's recorded result copies: the ``results.jsonl`` entries of ``b1_check.COPIES_SHA256`` (name relative to
    the copies folder -> sha256); Occam's ``decisions.jsonl``, which ``edit_table`` does not need, is left out."""
    from analysis import b1_check

    return {k: v for k, v in b1_check.COPIES_SHA256.items() if k.endswith("/results.jsonl")}


def copies_results(d, expected: Mapping[str, str] | None = None) -> list[tuple[Path, str]]:
    """The B6 copies' result files, each with its sha256: every ``<d>/<gate run>/results.jsonl``, sorted; refused
    unless their names relative to ``d`` and their sha256s are exactly ``expected`` (default ``expected_copies()``,
    B6's record), so a gate-run file B6 did not record is never read without notice."""
    d = Path(d)
    if not d.is_dir():
        raise Refused(f"the copies folder {rel(d)} is missing")
    found = sorted(p for p in d.glob("*/results.jsonl") if p.is_file())
    if not found:
        raise Refused(f"the copies folder {rel(d)} holds no <gate run>/results.jsonl")
    exp = dict(expected_copies() if expected is None else expected)
    names = {p.relative_to(d).as_posix(): p for p in found}
    extra, absent = sorted(set(names) - set(exp)), sorted(set(exp) - set(names))
    if extra or absent:
        raise Refused(f"the copies folder {rel(d)} is not B6's recorded copies: not recorded {extra}; "
                      f"absent {absent}")
    out = [(p, sha256_bytes(p.read_bytes())) for p in found]
    changed = sorted(p.relative_to(d).as_posix() for p, h in out if h != exp[p.relative_to(d).as_posix()])
    if changed:
        raise Refused(f"the copies {changed} in {rel(d)} differ from B6's recorded sha256")
    return out


def stratum_mask(tab, masks: Mapping[str, np.ndarray], n_label: str, ids: Sequence[str]) -> np.ndarray:
    """``strata_masks(tab, settings)[n_label] & isin(tab.instance, ids)``."""
    return np.asarray(masks[n_label], bool) & np.isin(tab.instance, list(ids))


def _ci(e: Mapping, m: str) -> dict:
    point = e.get(m)
    iv = e.get(f"{m}_ci")
    if iv is None:
        return {"point": point, "ci95": None, "se": None, "undefined": None}
    return {"point": point, "ci95": [iv.get("lo"), iv.get("hi")], "se": iv.get("se"), "undefined": iv.get("undefined")}


def gate_reading(e: Mapping | None) -> dict:
    """A gate's metrics in one stratum (the evaluator's entry): each with its point, 95% interval, SE and undefined
    replicates."""
    e = e or {}
    return {"n_edits": e.get("n_edits", 0), "edit_set": e.get("edit_set"),
            **{m: _ci(e, m) for m in GATE_METRICS}, "cost": e.get("cost")}


def climb_gates(tab, s, strata: Mapping[str, Sequence[str]]) -> dict:
    """``evaluate_stratum`` per stratum and n-stratum on the evaluation's one joint draw (module docstring)."""
    from analysis import post_freeze as pf
    from gates import evaluate as gev

    if abs(float(s.ci) - 0.95) > 1e-12:
        raise Refused(f"the evaluator settings' ci is {s.ci}, not the frozen 0.95")
    listed = set(stratum_of(strata))
    have = set(map(str, tab.instance.tolist())) | {str(x["instance"]) for x in (tab.loops or [])}
    unknown = sorted(have - listed)
    if unknown:
        raise Refused(f"the table holds instances in no stratum: {unknown}")
    missing = [g for g in pf.RANKED if g not in tab.gates]
    if missing:
        raise Refused(f"ranked gates absent from the table (B2: absence is not undefined): {missing}")
    masks = gev.strata_masks(tab, s)
    joint = gev.joint_draw(tab, s)
    results, gates_out, meta = {}, {st: {} for st in STRATA}, {st: {} for st in STRATA}
    for st in STRATA:
        for nl in N_STRATA:
            if nl not in masks:
                continue
            mask = stratum_mask(tab, masks, nl, strata[st])
            res = gev.evaluate_stratum(tab, mask, f"{st}/{nl}", s, joint=joint)
            results[(st, nl)] = res
            gates_out[st][nl] = {g: gate_reading(res["gates"].get(g)) for g in pf.RANKED}
            meta[st][nl] = {"n_edits": res["n_edits"], "n_resolved": res["n_resolved"],
                            "n_unresolved": res["n_unresolved"], "n_loops": res.get("n_loops", 0),
                            "n_instances": res.get("n_instances", 0), "n_cells": res.get("n_cells"),
                            "instances": sorted(set(map(str, tab.instance[mask & tab.resolved].tolist())))}
    return {"results": results, "gates": gates_out, "gate_strata": meta,
            "n_strata": [nl for nl in N_STRATA if nl in masks],
            "n_strata_absent": [nl for nl in N_STRATA if nl not in masks],
            "joint_seed": None if joint is None else joint.seed["string"], "B": int(s.bootstrap),
            "n_cells": None if joint is None else len(joint.cells), "table_loops": len(tab.loops or []),
            "table_gates": list(tab.gates), "table_flags": dict(tab.flags),
            "table_edit_set_sha256": gev.edit_set_sha256(tab.loop, tab.a)}


def rank_stratum(per_n: Mapping[str, Mapping]) -> dict:
    """The top-2 rule's order of the ten ranked gates on one stratum's ``evaluate_stratum`` results at n = 200 and
    n = 2,000 (values as ``post_freeze.top2`` builds them; order by ``post_freeze._top2_order``)."""
    from analysis import post_freeze as pf

    missing = [st for st in pf.TWO_STRATA if st not in per_n]
    if missing:
        raise Refused(f"the ranking needs the n-strata {list(pf.TWO_STRATA)}; absent: {missing}")

    def per_stratum(g: str, key: str) -> list[float | None]:
        out = []
        for st in pf.TWO_STRATA:
            e = (per_n[st].get("gates") or {}).get(g) or {}
            if key in ("matched_dfpr", "auc"):
                v = e.get(key)
            else:
                v = (e.get("cost") or {}).get(key)
                if v is None and key == "extra_cpu_seconds" and g in pf.SCORE_ONLY:
                    v = 0.0  # B5: a score-only gate adds no fit or call
            out.append(v if pf._defined(v) else None)
        return out

    values = {}
    for g in pf.RANKED:
        values[g] = {}
        for name, key, _ in pf.TOP2_LEVELS:
            vs = per_stratum(g, key)
            values[g][name] = {"per_stratum": dict(zip(pf.TWO_STRATA, vs)),
                               "mean": None if any(v is None for v in vs) else pf.r12(sum(vs) / len(vs))}
    ranked = [g for g in pf.RANKED if values[g]["rank_statistic"]["mean"] is not None]
    seq, skipped = pf._top2_order(values, ranked)
    order = [{"gate": g, "rank": i + 1, "ranked": True, "separated_from_next_by": by, "not_ranked_strata": [],
              **values[g]} for i, (g, by) in enumerate(seq)]
    for g in pf.RANKED:
        if g not in ranked:
            und = [st for st, v in values[g]["rank_statistic"]["per_stratum"].items() if v is None]
            order.append({"gate": g, "rank": None, "ranked": False, "separated_from_next_by": None,
                          "not_ranked_strata": und, **values[g]})
    return {"ranking": [r["gate"] for r in order if r["ranked"]], "order": order, "skipped_levels": skipped,
            "ranked": len(ranked)}


def gates_report(tab, s, strata: Mapping[str, Sequence[str]]) -> dict:
    cg = climb_gates(tab, s, strata)
    rk = {st: rank_stratum({nl: cg["results"][(st, nl)] for nl in N_STRATA if (st, nl) in cg["results"]})
          for st in STRATA}
    return {"gates": cg["gates"], "gate_strata": cg["gate_strata"], "n_strata": cg["n_strata"],
            "n_strata_absent": cg["n_strata_absent"], "joint_seed": cg["joint_seed"], "B": cg["B"],
            "n_cells": cg["n_cells"], "table_loops": cg["table_loops"], "table_gates": cg["table_gates"],
            "table_flags": cg["table_flags"], "table_edit_set_sha256": cg["table_edit_set_sha256"],
            "ranking": {st: rk[st]["ranking"] for st in STRATA},
            "ranking_detail": {st: {k: rk[st][k] for k in ("order", "skipped_levels", "ranked")} for st in STRATA}}


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 2, sign: bool = True) -> str:
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _pt(x: Mapping | None, d: int = 2, sign: bool = True) -> str:
    """A reading as "point [lo, hi]" (its 95% interval), "—" without a point."""
    if not x or x.get("point") is None:
        return "—"
    ci = x.get("ci95")
    tail = "" if not ci or ci[0] is None or ci[1] is None else f" [{_f(ci[0], d, sign)}, {_f(ci[1], d, sign)}]"
    return _f(x["point"], d, sign) + tail


def _head(title: str, summary: dict, command: str, git: dict) -> list[str]:
    st = summary["strata"]
    return [f"# {title}", "", "Generated by `analysis/m4_climb.py`; do not edit by hand.", "",
            f"**EXPLORATORY.** Label: {LABEL}. Climb-type strata are exploratory (PREREG.md:764, :1159); every "
            "reading here is descriptive, with no test.", "",
            f"- Command: `{command}`", f"- Git: {ls._git(git)}.",
            f"- Strata (measured climb type, `analysis.m3_instances.strata`): two-step ({len(st['two_step'])}): "
            f"{', '.join(st['two_step'])}; one-step ({len(st['one_step'])}): {', '.join(st['one_step'])}.",
            "- Inputs: " + "; ".join(f"`{i['path']}` (sha256 {i['sha256'][:12]})" for i in summary["inputs"]) + "."]


def _reading_table(rows: Sequence[dict], quantities: Sequence[str], names: Mapping[str, str]) -> list[str]:
    L = ["| arm | n | K | quantity | two-step | loops | one-step | loops | two-step − one-step |",
         "|---|---:|---:|---|---|---:|---|---:|---|"]
    for r in rows:
        for q in quantities:
            per = r["quantities"][q]
            a, c = per.get("two_step"), per.get("one_step")
            L.append(f"| {r['arm']} | {r['n_val']} | {r['K']} | {names[q]} | {_pt(a)} | {(a or {}).get('loops', 0)} | "
                     f"{_pt(c)} | {(c or {}).get('loops', 0)} | {_pt(per.get(DIFF))} |")
    return L


def _left_out(block: dict, what: str) -> list[str]:
    lo = block["left_out"]
    L = [f"- {what} left out: {lo['real_dataset']} of a real-data namespace (no climb type); {lo['not_admitted']} of "
         "an instance the admission record does not list"
         + (f" ({', '.join(lo['not_admitted_instances'])})" if lo["not_admitted_instances"] else "") + "."]
    return L


def render(summary: dict, command: str, git: dict) -> str:
    L = _head(f"Climb-type strata (R39): {summary['run_id']}", summary, command, git)
    if summary.get("optimism") is not None:
        o = summary["optimism_inputs"]
        L += ["", "## Optimism (E1) and true gain (E2) by climb type, in SU", "", STATISTICS["optimism"], "",
              STATISTICS["difference"], "",
              f"- {o['lines']} loops.jsonl lines; {o['lines_read']} of admitted SCM instances; reads at K = "
              f"{', '.join(map(str, o['read_Ks'])) or 'none'}."]
        L += _left_out(o, "Lines")
        L += [""] + _reading_table(summary["optimism"], LOOP_QUANTITIES, {"O_SU": "E1 (O)", "tgain_SU": "E2 (T gain)"})
    if summary.get("decomposition") is not None:
        d = summary["decomposition_inputs"]
        L += ["", "## The decomposition by climb type: S_K and A_K, in SU", "", STATISTICS["decomposition"], "",
              f"- {d['loops']} replayed loops; {d['loops_read']} of admitted SCM instances; candidate set "
              f"`{d['candidates']}`, every read."]
        L += _left_out(d, "Replayed loops")
        L += [""] + _reading_table(summary["decomposition"], REPLAY_QUANTITIES, {"S_K_SU": "S_K", "A_K_SU": "A_K"})
    if summary.get("gates") is not None:
        g = summary["gates_meta"]
        L += ["", "## Gate readings by climb type", "", STATISTICS["gates"], "",
              f"- Joint draw: `{g['joint_seed']}`, {g['B']:,} replicates over {g['n_cells']} (instance, draw) cells; "
              f"n-strata read: {', '.join(g['n_strata'])}"
              + (f"; absent from the table: {', '.join(g['n_strata_absent'])}" if g["n_strata_absent"] else "") + ".",
              f"- The table: {g['table_loops']} loops; flags: "
              + (", ".join(f"{k} = {v}" for k, v in sorted(g["table_flags"].items())) or "none")
              + f"; edit-set sha256 `{g['table_edit_set_sha256'][:12]}`."]
        for st in STRATA:
            for nl, gates in summary["gates"][st].items():
                m = g["gate_strata"][st][nl]
                L += ["", f"### {st.replace('_', '-')}, {nl} ({m['n_resolved']} resolved edits, {m['n_loops']} loops, "
                          f"{m['n_instances']} instances)", "",
                      "| gate | edits | AUC | matched_dfpr | matched FPR | native rate |", "|---|---:|---|---|---|---|"]
                for name, e in gates.items():
                    L.append(f"| `{name}` | {e['n_edits']} | {_pt(e['auc'], 3, False)} | {_pt(e['matched_dfpr'], 3)} | "
                             f"{_pt(e['matched_fpr'], 3, False)} | {_pt(e['native_rate'], 3, False)} |")
        L += ["", "## The ranking by climb type (the top-2 statistic; decides nothing)", "", STATISTICS["ranking"]]
        for st in STRATA:
            det = summary["ranking_detail"][st]
            L += ["", f"### {st.replace('_', '-')}", "",
                  "| rank | gate | mean matched_dfpr | mean AUC | mean $ / decision | mean CPU s / decision "
                  "| separated from the next by | not ranked in |", "|---:|---|---:|---:|---:|---:|---|---|"]
            for r in det["order"]:
                L.append(f"| {r['rank'] if r['rank'] is not None else '-'} | `{r['gate']}` | "
                         f"{_f(r['rank_statistic']['mean'], 6)} | {_f(r['auc']['mean'], 4, False)} | "
                         f"{_f(r['extra_usd']['mean'], 4, False)} | {_f(r['extra_cpu_seconds']['mean'], 1, False)} | "
                         f"{r['separated_from_next_by'] or ''} | {', '.join(r['not_ranked_strata'])} |")
    L += ["", "## What this does not show", "",
          "- Any test: the strata are exploratory (PREREG.md:764, :1159), and with 7 and 5 instances the intervals "
          "are wide.",
          "- That climb type causes a difference: the strata also differ in family (two-step: skew_interact, "
          "warp_interact and pool-009's interactions; one-step: interactions, additive and regime; PREREG.md:280-293), "
          "so a stratum difference is not climb type alone.",
          "- An independent-strata interval for the gates: the gate readings use the evaluation's one joint draw over "
          "all instances with a stratum mask (Claude's choice), so a replicate that draws no instance of a stratum is "
          "undefined there (counted in summary.json's `undefined`), and the two strata's replicates are not "
          "independent.",
          "- A new G2 ranking: the per-stratum rankings decide nothing; the top 2 and H4's gate stay B6's "
          "(PREREG.md:1532).",
          "- The LLM's own tailoring: A_K is loop adaptivity, which includes the greedy ratchet (PREREG.md:727); the "
          "decomposition's arm labels carry the experiment, not the disclosure, so they do not match the optimism "
          "table's labels one to one.",
          "- Real datasets, which have no climb type.", ""]
    return LF.join(L)


def _prereg_sha256() -> str | None:
    p = REPO_ROOT / "PREREG.md"
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def _module_sha256() -> str:
    return sha256_bytes(Path(__file__).read_bytes())


def _uv_lock_sha256() -> str | None:
    """The checkout's uv.lock sha256 (CLAUDE.md Pinning: the environment); None if there is none."""
    p = REPO_ROOT / "uv.lock"
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def write_outputs(out: Path, summary: dict, md: str, meta: dict) -> list[tuple[str, str]]:
    """summary.json, summary.md and meta.json, scrubbed (``loop_summary.committed``); (path, sha256) of each."""
    tmp = out / "tmp"
    texts = {"summary.json": json.dumps(ls.committed(summary), indent=1, ensure_ascii=False) + LF,
             "summary.md": md, "meta.json": json.dumps(ls.committed(meta), indent=1, ensure_ascii=False) + LF}
    written = []
    for name, text in texts.items():
        data = ls.committed(text).encode("utf-8")
        records.write_atomic(out / name, data, tmp)
        written.append((rel(out / name), sha256_bytes(data)))
    try:
        tmp.rmdir()
    except OSError:
        pass
    return written


def _base_summary(run_id: str, sub: str, strata: dict, inputs: list) -> dict:
    return {"format": FORMAT, "run_id": run_id, "subcommand": sub, "role": "exploratory", "label": LABEL,
            "strata": {s: list(strata[s]) for s in STRATA}, "statistics": STATISTICS, "inputs": inputs,
            "optimism": None, "optimism_inputs": None, "decomposition": None, "decomposition_inputs": None,
            "gates": None, "ranking": None}


def _meta(run_id: str, sub: str, summary: dict, command: str, started: str, cpu0: float, git: dict, extra: dict
          ) -> dict:
    return {"experiment": EXPERIMENT, "run_id": run_id, "subcommand": sub, "generated_by": SCRIPT,
            "role": "exploratory", "label": LABEL, "git": git, "git_commit": git.get("commit"),
            "git_dirty": git.get("dirty_tracked"), "git_untracked_code": git.get("untracked_code"),
            "prereg_sha256": _prereg_sha256(), "module_sha256": _module_sha256(), "inputs": summary["inputs"],
            "strata": summary["strata"], **extra,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "command": command, "cpu_seconds": round(time.process_time() - cpu0, 3), "paid_calls": 0,
            "tokens": 0, "cost_usd": 0.0, "containers": 0, "threads": {v: os.environ.get(v) for v in THREAD_ENV},
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "uv_lock_sha256": _uv_lock_sha256()}


def run_loops(a, started: str, cpu0: float) -> tuple[dict, str, dict]:
    if not a.loops and not a.replay:
        raise Refused("give at least one --loops file or --replay folder")
    strata, adm = load_strata(a.admission)
    lines, linputs = loops_inputs(a.loops or [])
    replays = read_replays(a.replay or [])
    print(f"inputs: {len(linputs)} loops files, {len(lines)} lines; {len(replays)} replay folders, "
          f"{sum(len(r['loops']) for r in replays)} replayed loops")
    inputs = [adm, *linputs, *(i for r in replays for i in r["inputs"])]
    summary = _base_summary(a.run_id, "loops", strata, inputs)
    if a.loops:
        o = optimism(lines, strata)
        summary["optimism"] = o.pop("rows")
        summary["optimism_inputs"] = o
    if replays:
        d = decomposition(replays, strata)
        summary["decomposition"] = d.pop("rows")
        summary["decomposition_inputs"] = d
    command = " ".join(["uv run python -m analysis.m4_climb loops", "--run-id", a.run_id, "--admission",
                        rel(a.admission), *[x for p in (a.loops or []) for x in ("--loops", rel(p))],
                        *[x for d in (a.replay or []) for x in ("--replay", rel(d))], "--out", rel(a.out)])
    extra = {"bootstrap": {"B": B_LOOPS, "seed": ls.SEED, "seed_parts_rule": ["inference", "mean", PART,
                                                                               "<stratum>", "<arm>", "n<n>", "K<K>"]},
             "replays": [{"replay": r["path"], "run_ids": r["run_ids"], "loops": len(r["loops"])} for r in replays],
             "raw_logs": [r["path"] for r in replays]}
    return summary, command, extra


def run_gates(a, started: str, cpu0: float) -> tuple[dict, str, dict]:
    from analysis import g3_runner as gr
    from gates.prereg import PreregRefused
    from gates import evaluate as gev

    strata, adm = load_strata(a.admission)
    version, vrec = gates_version(a.prereg_version, a.bootstrap)
    copies = copies_results(a.copies)
    results = [p for p, _ in copies]
    if len(set(a.input_run)) != len(a.input_run):
        raise Refused("an --input-run is named twice")
    cinputs = [{"path": rel(p), "sha256": h, "what": "B6 copy (results.jsonl)"} for p, h in copies]
    print(f"inputs: {len(a.input_run)} input runs, {len(results)} result copies")
    try:
        tab, s = gr.edit_table(list(a.input_run), Path(a.raw_root), results, version,
                               prereg_version=a.prereg_version, check_git=True)
    except gr.StopAndAsk as e:
        raise Refused(f"edit_table: {e}") from None
    except (gev.EvalRefused, PreregRefused, ValueError, KeyError, OSError) as e:
        raise Refused(f"edit_table: {type(e).__name__}: {e}") from None
    rep = gates_report(tab, s, strata)
    inputs = [adm, vrec["settings_file"], *cinputs]
    summary = _base_summary(a.run_id, "gates", strata, inputs)
    summary.update(gates=rep["gates"], ranking=rep["ranking"], ranking_detail=rep["ranking_detail"],
                   gates_meta={k: rep[k] for k in ("gate_strata", "n_strata", "n_strata_absent", "joint_seed", "B",
                                                   "n_cells", "table_loops", "table_gates", "table_flags",
                                                   "table_edit_set_sha256")},
                   input_runs=list(a.input_run), prereg_version=a.prereg_version)
    command = " ".join(["uv run python -m analysis.m4_climb gates", "--run-id", a.run_id, "--admission",
                        rel(a.admission), *[x for r in a.input_run for x in ("--input-run", r)],
                        "--prereg-version", a.prereg_version, "--copies", rel(a.copies), "--bootstrap",
                        str(a.bootstrap), "--raw-root", rel(a.raw_root), "--out", rel(a.out)])
    extra = {"prereg_version": a.prereg_version, "input_runs": list(a.input_run), "raw_root": rel(a.raw_root),
             "raw_logs": [f"{rel(a.raw_root)}/{r}" for r in a.input_run],
             "table_edit_set_sha256": rep["table_edit_set_sha256"], "table_flags": rep["table_flags"],
             "frozen_settings": vrec, "evaluator_settings": s.to_json(),
             "bootstrap": {"B": int(s.bootstrap), "seed_string": rep["joint_seed"]}}
    return summary, command, extra


def parser() -> argparse.ArgumentParser:
    from gates.evaluate import RAW_ROOT

    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    subs = ap.add_subparsers(dest="cmd", required=True)
    lp = subs.add_parser("loops", help="optimism from loops.jsonl, and the decomposition from replay folders")
    gp = subs.add_parser("gates", help="the gate readings and rankings per stratum")
    for p in (lp, gp):
        p.add_argument("--run-id", required=True)
        p.add_argument("--admission", type=Path, default=m3.SOURCE)
        p.add_argument("--out", type=Path, default=None)
    lp.add_argument("--loops", action="append", type=Path, help="a committed loops.jsonl (repeatable)")
    lp.add_argument("--replay", action="append", type=Path, help="a loop_replay --out folder (repeatable)")
    gp.add_argument("--input-run", action="append", required=True)
    gp.add_argument("--prereg-version", required=True)
    gp.add_argument("--copies", type=Path, required=True, help="the B6 copies folder (<gate run>/results.jsonl)")
    gp.add_argument("--bootstrap", type=int, default=B_GATES)
    gp.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    try:
        if not RUN_ID_RE.match(a.run_id):
            raise Refused(f"--run-id {a.run_id!r} is not a run id")
        a.out = Path(a.out) if a.out is not None else REPO_ROOT / "results" / EXPERIMENT / a.run_id
        if (a.out / "summary.json").exists():
            raise Refused(f"{rel(a.out)} already holds a summary.json")
        summary, command, extra = (run_loops if a.cmd == "loops" else run_gates)(a, started, cpu0)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    git = ls.git_info()
    md = render(summary, command, git)
    meta = _meta(a.run_id, a.cmd, summary, command, started, cpu0, git, extra)
    for path, sha in write_outputs(a.out, summary, md, meta):
        print(f"wrote {path}")
        print(f"sha256 {sha} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
