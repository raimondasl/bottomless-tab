r"""M4 reading R28: the gates' failure and time-out shares by n and by (source machine, replay machine), with the
training-CV rejections for a failed CV, Occam's describe and reproduce failures by B, the judge's unparsable share and
the loop sample's abandoned loops, from the gate run folders (the M4 map's build task "failures").

    uv run python -m analysis.m4_failures --run-id ID --gate-run RUN [--gate-run ...] [--raw-root results/raw] --out DIR
    uv run python -m analysis.m4_failures combine --run-id ID --part DIR [--part ...] --out DIR

**Role: descriptive** (PREREG.md:1061, "Reported beside the gates' readings, descriptive (Claude's choice, section
11): each replay gate's and Occam's failure and time-out shares, by n and by (source machine, replay machine)";
PREREG.md:180; the judge's unparsable rate is reported, PREREG.md:978; a parent whose CV fails rejects every edit
built on it, "and that count is reported", PREREG.md:968; abandoned loops are counted, PREREG.md:1208). Nothing here
is exploratory except the Occam B = 16 and B = 64 rows, which count the exploratory gates' units (PREREG §7.2), and
Occam's pooled rows (every B) where they include them, labelled "includes exploratory B = ...". No statistic here
decides a claim.

**The per-n counts and the decision of 2026-10-23** (Claude's reading, for the run-id entry; the researcher may
object). The researcher's decision of 2026-10-23 limited ``analysis/replay_ops.py`` to run totals, with no per-n or
per-batch counts, because those follow the accepted edits (analysis/replay_ops.py:8-15, :41-45). That blinding reason
lapsed once G3's results were read (G3 decided 2026-11-28), so this reading writes counts by n. ``replay_ops`` itself
is not used: it hard-codes the M2 runs and writes into ``results/gates/<run_id>/``, replacing committed readings.

**What it reads, on a whitelist** (each record is cut to fixed fields the moment it is parsed; a test plants marker
values in every other field and checks that none reaches an output). Per gate run, ``<raw-root>/gates/<run>/``:
- ``meta.json``: ``gate``, ``run_id``, ``params.machine.profile`` and each session's ``machine_check.profile``;
- ``units.jsonl`` through ``gates.common.read_units`` (the first record of a unit id; a torn last line skipped), cut to
  ``UNIT_FIELDS``: ``analysis.replay_ops.UNIT_FIELDS`` plus ``rescaled``, Occam's ``kind``, ``B`` and ``j`` and the
  judge's ``parse``. Of these only the unit id, status, failure stage and kind, the two machines, ``rescaled``, ``kind``,
  ``B`` and ``parse`` are used; never a loss, score, probability, description, seed, code hash or detail;
- ``decisions.jsonl`` cut to ``DECISION_FIELDS`` (gate, loop id, attempt, n_val, namespace, the units lists, the
  judge's unit, Occam's B, and ``why``, compared with one fixed text only); never a score, gain, acceptance or flag;
- ``results.jsonl``: its sha256, and each row cut to (gate, loop_id, a);
- ``decisions.meta.json``: ``gate``, ``run_id``, ``pending`` and the loop sample's sampled and done counts and its two
  lists' lengths.

**Checks before counting** (as ``analysis.timeout_sensitivity.timeout_edits`` does, minus its SCM-only machine
refusal, analysis/timeout_sensitivity.py:104-106, so real runs and Occam's 285H reproductions are read too):
``results.jsonl``'s sha256 is the recorded copy's (``RECORDED_RESULTS_SHA256``: B6's copies for M2,
``analysis.b1_check.COPIES_SHA256``; the real side's from decisions.md:8761-8764); every unit a decision lists is
recorded; no edit is decided twice; the decisions are exactly ``results.jsonl``'s rows; each decision is of the run's
gate; a replay decision lists a child and a parent unit. Any miss refuses, and nothing is written. A refusal names the
run and the line of its decisions.jsonl, never a loop id, attempt or unit id.

**The statistics** (``STATISTICS``, written into summary.json word for word):
- a unit counts in each (namespace, n) of the decided edits that list it, once per (namespace, n): a unit shared across
  n (a parent's or a starter's replay used by loops at several n) counts once in each n that uses it (Claude's choice,
  stated in the build spec), and once in the run totals. A unit listed by no decided edit is counted only in
  ``totals.units_unlisted`` and ``totals.units_unlisted_failed``, not in any by_pair row;
- by (source machine, machine) as each unit records them (``gates.common.UnitLimits.record``): units, failed units, the
  failed share, failed units by kind (train_timeout, predict_timeout, cv_timeout, other), the time-out units (a failure
  kind of ``analysis.timeout_sensitivity.TIMEOUT_KINDS``) and the time-out share of units. The judge's units and
  Occam's describe units run no sandbox and record no machine, so their pair is (none, none);
- edits with at least one failed unit, and with at least one time-out unit: by side (child, parent, either) for the
  replay gates; for Occam a decision is an (edit, B) and only "either" is counted, as for the judge. Per n, and within
  each (source machine, machine) row on that pair's units only; an edit whose units span pairs counts in each pair it
  lists a unit of (``edits_in_more_than_one_pair`` counts them);
- training CV: the edits whose ``why`` is gates/replay.py's "a CV failed (on_failure reject)", split by the side whose
  CV unit failed (an edit whose child and parent both failed counts in both);
- Occam: describe and reproduce units by B, failed units by failure stage and kind, the reply failures (failure stage
  "reply", gates/occam.py:356) and the headroom block (failure kind ``harness.rules.ACCEPT_BLOCKED_HEADROOM``,
  gates/occam.py:272). Occam's by_pair rows, failed and time-out counts and edit counts pool every B (``pooled_B``);
  where the pool includes B = 16 or 64, ``pooled_label`` says "includes exploratory B = ..." and summary.md labels
  the rows (whether to restrict the pool to B in {0, 32} is left to the main session);
- the judge: the decided edits whose unit's ``parse`` is "unparsable" (gates/judge.py:181), and their share;
- the loop sample at decide time (decisions.meta.json): sampled, done, started but not done (abandoned or pending) and
  not started. The judge records none.

**What it writes.** ``--out``: ``summary.json`` (format ``FORMAT``), ``summary.md`` and ``meta.json`` (LF line
endings). Every path in them is relative to the repository root (``{raw-root}/...`` or ``{outside the
repository}/<name>`` for a folder outside it, as in tests), so ``analysis/g3_screen.py`` passes. It prints fixed lines
only: ``wrote <path>`` per file, the summary's sha256 and the count of inputs; never a count of units, failures or
edits. ``combine`` merges committed parts (each machine's run) into one summary, after checking that each part's
summary.json is the one its meta.json records and that no gate run is in two parts.

**What it does not show.** Nothing about any gate's performance: no score, label, acceptance or evaluator output is
read. The counts follow the accepted edits (an edit's units exist only if it was accepted), so they are not a design
fact. A failure share says how often a unit failed on that machine pair, not why: it does not separate the machines'
known train mismatch from load (PREREG.md:1059). A unit's source machine is its record of the source spec's machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from analysis import b1_check
from analysis import replay_ops as ro
from analysis import timeout_sensitivity as ts
from bottomless.seeds import REPO_ROOT
from gates import common
from gates import judge as gjudge
from gates import occam as goccam
from gates import replay as greplay
from harness import machines, records, rules
from harness.runner import RUN_ID_RE

FORMAT = "bottomless-m4-failures-v1"
SCRIPT = "analysis/m4_failures.py"
READING = "R28"
EXPERIMENT = "m4-failures"
LF = "\n"
DEFAULT_RAW = REPO_ROOT / "results" / "raw"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
RUN_FILES = ("meta.json", "units.jsonl", "decisions.jsonl", "results.jsonl", "decisions.meta.json")

GATES = ("fresh-seed", "train-cv", "occam", "judge")  # a gate run's meta.json "gate"
REPLAY_GATES = ("fresh-seed", "train-cv")
RESULT_GATE = {"fresh-seed": greplay.RESULT_GATE["fresh-seed"], "train-cv": greplay.RESULT_GATE["train-cv"],
               "judge": gjudge.RESULT_GATE}  # Occam's is goccam.result_gate(B)
TIMEOUT_KINDS = tuple(sorted({k for kinds in ts.TIMEOUT_KINDS.values() for k in kinds}))
KIND_COLUMNS = ("train_timeout", "predict_timeout", "cv_timeout", "other")
assert set(KIND_COLUMNS[:3]) == set(TIMEOUT_KINDS), "the kind columns are timeout_sensitivity's time-out kinds"
HEADROOM_KIND = rules.ACCEPT_BLOCKED_HEADROOM
REPLY_STAGE = "reply"  # gates/occam.py: a reproduction whose reply did not extract
CV_REJECT_WHY = "a CV failed (on_failure reject)"  # gates/replay.py, train_cv_decision
UNPARSABLE = "unparsable"  # gates/judge.py, Session.judge
EXPLORATORY_B = (16, 64)  # PREREG §7.2: Occam B = 16 and 64 are exploratory (OccamSettings.sub_B)

# the whitelists
UNIT_FIELDS = tuple(ro.UNIT_FIELDS) + ("rescaled", "kind", "B", "j", "parse")
DECISION_FIELDS = ("gate", "loop_id", "a", "n_val", "namespace", "units", "unit", "B", "why")
RESULT_FIELDS = ("gate", "loop_id", "a")
META_FIELDS = ("gate", "run_id")
DECISIONS_META_FIELDS = ("gate", "run_id", "pending", "loop_sample")

# results.jsonl as each confirmatory decide wrote it: B6's copies for M2 (analysis/b1_check.py COPIES_SHA256) and the
# real side's (results/decisions.md:8761-8764: the judge's and Occam's from the 285H's run folders, the replays' from
# the A4 archive, equal to the A4 entry's values, decisions.md:8693-8694)
RECORDED_RESULTS_SHA256 = {
    **{r: b1_check.COPIES_SHA256[f"{r}/results.jsonl"] for r in ("m2-judge", "m2-occam", "m2-fresh-seed",
                                                               "m2-train-cv")},
    "m3-real-judge": "b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758",
    "m3-real-occam": "41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71",
    "m3-real-fresh-seed": "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba",
    "m3-real-train-cv": "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61",
}

ROLE = ("descriptive (PREREG.md:1061: each replay gate's and Occam's failure and time-out shares, by n and by (source "
        "machine, replay machine), reported beside the gates' readings, Claude's choice, section 11; PREREG.md:180, "
        ":968, :978, :1208); not exploratory, except the Occam B = 16 and B = 64 rows (exploratory gates, PREREG §7.2) "
        "and Occam's pooled rows that include them (labelled 'includes exploratory B = ...')")
BLINDING = ("The researcher's decision of 2026-10-23 limited analysis/replay_ops.py to run totals, with no per-n or "
            "per-batch counts, because those follow the accepted edits (analysis/replay_ops.py:8-15, :41-45). Claude's "
            "reading: that blinding reason lapsed once G3's results were read (G3 decided 2026-11-28), so this reading "
            "writes counts by n; stated for the run-id entry, and the researcher may object.")
STATISTICS = {
    "unit_per_n": "A unit counts in each (namespace, n) of the decided edits that list it, once per (namespace, n): a "
                  "unit shared across n (a parent's or a starter's replay used by loops at several n) counts once in "
                  "each n that uses it (Claude's choice, stated in the M4 build spec), and once in the run totals. A "
                  "unit listed by no decided edit is counted only in totals.units_unlisted and "
                  "totals.units_unlisted_failed, not in any by_pair row.",
    "by_pair": "By (source_machine, machine) as each unit records them (gates/common.py UnitLimits.record): units, "
               "failed units (status 'failed'), failed_share = failed / units, failed units by kind (train_timeout, "
               "predict_timeout, cv_timeout, other), timeouts = failed units whose failure_kind is in "
               "analysis/timeout_sensitivity.py TIMEOUT_KINDS (train_timeout, predict_timeout, cv_timeout), and "
               "timeout_share = timeouts / units. The judge's units and Occam's describe units run no sandbox and "
               "record no machine, so their pair is (null, null).",
    "edits_with_failure": "Decided edits with at least one failed unit (edits_with_failure) or at least one time-out "
                          "unit (edits_with_timeout): by side (child, parent, any) for fresh-seed replay and training "
                          "CV; for Occam each decision (one edit at one B) counts as an edit, in 'edits' too, and only "
                          "'any' is counted, as for the judge. Per n, and within each by_pair row on that pair's units "
                          "only: the row's edits are the decided edits listing a unit of the pair, and its "
                          "edits_with_failure and edits_with_timeout test only the pair's units, by side. An edit "
                          "whose units span pairs (edits_in_more_than_one_pair: e.g. a child and a shared starter "
                          "recorded under different source machines, or an Occam describe unit beside its "
                          "reproductions) counts in each pair it lists a unit of, so the rows' edit counts can sum to "
                          "more than the n's.",
    "cv_reject": "Training CV: decided edits whose decision's why is gates/replay.py's 'a CV failed (on_failure "
                 "reject)' (cv_reject), split by the side whose CV unit failed (cv_reject_child, cv_reject_parent; an "
                 "edit whose child and parent CVs both failed counts in both). cv_reject_parent is PREREG.md:968's "
                 "count of edits rejected because their parent's CV failed.",
    "occam": "Occam: describe and reproduce units by B, with failed units by failure stage/kind, the reply failures "
             "(failure_stage 'reply', gates/occam.py:356) and the headroom block (failure_kind 'predict_headroom', "
             "gates/occam.py:272), and the reproductions' failed and time-out shares; decisions and decisions with a "
             "failed unit by B. Occam's by_pair rows, failed and time-out counts, shares and edit counts pool every B "
             "(pooled_B); the per-B counts split them. B = 16 and 64 are exploratory gates (PREREG §7.2): where the "
             "pool includes one, pooled_label is 'includes exploratory B = ...' and summary.md labels the rows.",
    "unparsable": "The judge: decided edits whose unit's parse is 'unparsable' (gates/judge.py:181), and "
                  "unparsable_share = unparsable / decided edits at n (PREREG.md:978).",
    "loop_sample": "The loop sample at decide time, from decisions.meta.json: sampled, done, not_done (started but not "
                   "done: abandoned or pending; PREREG.md:1208) and not_started, the lists as their lengths. The judge "
                   "runs on every accepted edit of the grid and records no loop sample (null).",
}
NOT_SHOWN = (
    "Nothing about any gate's performance: no score, label, acceptance or evaluator output is read.",
    "The counts follow the accepted edits (an edit's units exist only if it was accepted), so they are not design facts.",
    "A failure share says how often a unit failed on that machine pair, not why: it does not separate the machines' "
    "known train mismatch from load (PREREG.md:1059).",
    "A unit's source machine is its own record of the source spec's machine; the judge's and Occam's describe units "
    "record none.",
    "The units of an edit the decide left pending (decide_pending) are not in the per-n counts; they are in "
    "units_unlisted.",
)


class Refused(Exception):
    """The inputs do not make a reading (a missing file, a decide that is not the recorded copy, a damaged record)."""


# --------------------------------------------------------------------------------------------------------- helpers
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _abs(p) -> Path:
    return Path(os.path.abspath(p))  # no symlink or junction resolution: results/raw may be a link


def shown(p, roots: dict[str, Path] | None = None) -> str:
    """A path as outputs write it: relative to the repository root; else ``{label}/<relative>`` under one of
    ``roots`` (tests' folders outside the repository); else ``{outside the repository}/<name>``."""
    p = _abs(p)
    try:
        return p.relative_to(_abs(REPO_ROOT)).as_posix()
    except ValueError:
        pass
    for label, root in (roots or {}).items():
        try:
            rest = p.relative_to(_abs(root)).as_posix()
            return f"{{{label}}}" + ("" if rest == "." else f"/{rest}")
        except ValueError:
            continue
    return "{outside the repository}/" + p.name


def _pathlike(x: str) -> bool:
    return Path(x).is_absolute() or x.startswith(("/", "\\")) or bool(ro.HOME_RE.match(x))


def _shown_arg(x: str, roots: dict[str, Path]) -> str:
    """One argument as outputs write it: a path as ``shown`` writes it, also the value of an ``--opt=value`` item."""
    if _pathlike(x):
        return shown(x, roots)
    if x.startswith("-") and "=" in x:
        opt, val = x.split("=", 1)
        if _pathlike(val):
            return f"{opt}={shown(val, roots)}"
    return x


def shown_command(module: str, argv: list[str], roots: dict[str, Path]) -> str:
    """The command as typed, with every absolute argument (``--opt=value`` items' values too) written as ``shown``
    writes a path."""
    return " ".join(["uv run python -m " + module, *(_shown_arg(x, roots) for x in argv)])


def _whole(v, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise Refused(f"{what} is not a whole number")
    return v


def _share(k: int | None, n: int | None) -> float | None:
    return None if k is None or not n else k / n


def _numbered_rows(path: Path, fields, where: str) -> list[tuple[int, dict]]:
    """Every non-blank line of a JSON-lines file as (line number, record), each cut to ``fields`` as it is parsed."""
    out = []
    for i, line in enumerate(Path(path).read_bytes().split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise Refused(f"{where}: line {i} is not JSON") from None
        if not isinstance(rec, dict):
            raise Refused(f"{where}: line {i} is not a JSON object")
        out.append((i, ro.keep(rec, fields)))
    return out


def _rows(path: Path, fields, where: str) -> list[dict]:
    """Every non-blank line of a JSON-lines file, each cut to ``fields`` as it is parsed."""
    return [rec for _, rec in _numbered_rows(path, fields, where)]


def _object(path: Path, where: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refused(f"{where} is not JSON") from None
    if not isinstance(d, dict):
        raise Refused(f"{where} is not a JSON object")
    return d


def this_machine() -> str | None:
    """The profile of the machine this runs on (``harness.machines.host_machine``), None when it cannot be told."""
    try:
        return machines.host_machine()["profile"]
    except machines.MachineMismatch:
        return None


def git_info() -> dict:
    g = common.git_info()
    return {k: g.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}


def prereg_sha256() -> str | None:
    p = REPO_ROOT / "PREREG.md"
    return _sha(p.read_bytes()) if p.is_file() else None


def packages() -> dict:
    import numpy

    return {"python": platform.python_version(), "numpy": numpy.__version__}


def scripts_sha256(extra: tuple[str, ...] = ()) -> dict:
    files = (SCRIPT, "analysis/replay_ops.py", "analysis/timeout_sensitivity.py", "analysis/b1_check.py",
             "gates/common.py", "gates/replay.py", "gates/occam.py", "gates/judge.py") + extra
    return {f: _sha((REPO_ROOT / f).read_bytes()) for f in files}


# ------------------------------------------------------------------------------------------------- one gate run
def read_gate_run(gates_root: Path, run_id: str, *, results_copy_sha256: str) -> dict:
    """One gate run's folder, cut to the whitelists and checked (module docstring, *Checks before counting*):
    the run's gate and machines, its units, its decided edits and its loop sample, plus each input file's sha256."""
    d = Path(gates_root) / run_id
    for f in RUN_FILES:
        if not (d / f).is_file():
            raise Refused(f"{run_id}: no {f} in its run folder")
    raw = _object(d / "meta.json", f"{run_id}/meta.json")
    meta = ro.keep(raw, META_FIELDS)
    gate = meta.get("gate")
    if gate not in GATES or meta.get("run_id") != run_id:
        raise Refused(f"{run_id}: meta.json names gate {gate!r} and run {meta.get('run_id')!r}, not one of {GATES} "
                      f"and {run_id!r}")
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    pm = params.get("machine") if isinstance(params.get("machine"), dict) else {}
    sessions = [s for s in (raw.get("sessions") or []) if isinstance(s, dict)]
    session_machines = sorted({ro.profile(mc.get("profile")) if isinstance(mc := s.get("machine_check"), dict) else None
                               for s in sessions}, key=str)
    del raw, params, sessions

    res = (d / "results.jsonl").read_bytes()
    if _sha(res) != results_copy_sha256:
        raise Refused(f"{run_id}'s results.jsonl is not the recorded copy (its sha256 differs): a later decide?")
    res_keys = []
    for r in _rows(d / "results.jsonl", RESULT_FIELDS, f"{run_id}/results.jsonl"):
        if not isinstance(r.get("gate"), str) or not isinstance(r.get("loop_id"), str):
            raise Refused(f"{run_id}/results.jsonl: a row without a gate or a loop id")
        res_keys.append((r["gate"], r["loop_id"], _whole(r.get("a"), f"{run_id}/results.jsonl: a row's a")))

    try:
        units = {uid: ro.keep(r, UNIT_FIELDS) for uid, r in common.read_units(d).items()}
    except records.RecordsDamaged:
        raise Refused(f"{run_id}/units.jsonl has a damaged line") from None
    except (KeyError, TypeError):
        raise Refused(f"{run_id}/units.jsonl has a record without a unit id") from None

    dm = ro.keep(_object(d / "decisions.meta.json", f"{run_id}/decisions.meta.json"), DECISIONS_META_FIELDS)
    if dm.get("gate") != gate or dm.get("run_id") != run_id:
        raise Refused(f"{run_id}: decisions.meta.json names gate {dm.get('gate')!r} and run {dm.get('run_id')!r}, "
                      f"not {gate!r} and {run_id!r}")
    st = dm.get("loop_sample")
    sample = None
    if isinstance(st, dict):
        sample = {"sampled": ro.count(st.get("sampled")), "done": ro.count(st.get("done")),
                  "not_done": ro.length(st.get("not_done")), "not_started": ro.length(st.get("not_started"))}

    edits, seen = [], set()
    for i, dec in _numbered_rows(d / "decisions.jsonl", DECISION_FIELDS, f"{run_id}/decisions.jsonl"):
        e = _edit(f"{run_id}/decisions.jsonl line {i}", gate, dec, units)
        if e["key"] in seen:
            raise Refused(f"{run_id}/decisions.jsonl line {i}: two decisions of one edit (decided at an earlier line)")
        seen.add(e["key"])
        edits.append(e)
    if sorted(seen) != sorted(res_keys):
        raise Refused(f"{run_id}'s decisions are not exactly the edits of its results.jsonl")
    files = {f: _sha((d / f).read_bytes()) for f in RUN_FILES} | {"results.jsonl": _sha(res)}  # the checked bytes
    return {"run_id": run_id, "gate": gate, "dir": d, "machine": ro.profile(pm.get("profile")),
            "session_machines": session_machines, "units": units, "edits": edits, "loop_sample": sample,
            "decide_pending": ro.count(dm.get("pending")), "files_sha256": files}


def _edit(where: str, gate: str, d: dict, units: dict) -> dict:
    """One decision, checked: its key (gate, loop id, attempt), namespace, n and listed units by side. ``where`` names
    the decision by its run and line; a refusal never names a loop id, attempt or unit id."""
    lo = d.get("loop_id")
    if not isinstance(lo, str) or not lo:
        raise Refused(f"{where}: a decision without a loop id")
    a = _whole(d.get("a"), f"{where}: the decision's a")
    n = _whole(d.get("n_val"), f"{where}: the decision's n_val")
    if n <= 0:
        raise Refused(f"{where}: the decision's n_val is not positive")
    ns = ro.token(d.get("namespace"), ro.CODE_RE)
    if ns is None:
        raise Refused(f"{where}: the decision names no namespace")
    B = None
    if gate == "occam":
        B = _whole(d.get("B"), f"{where}: the decision's B")
        ids = d.get("units")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
            raise Refused(f"{where}: the decision at B = {B} lists no units")
        sides = {"any": list(ids)}
        want = goccam.result_gate(B)
    elif gate == "judge":
        u = d.get("unit")
        if not isinstance(u, str) or not u:
            raise Refused(f"{where}: the decision names no unit")
        sides = {"any": [u]}
        want = RESULT_GATE[gate]
    else:
        us = d.get("units") if isinstance(d.get("units"), dict) else {}
        sides = {}
        for side in ("child", "parent"):
            ids = us.get(side)
            if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
                raise Refused(f"{where}: the decision lists no child or no parent unit")
            sides[side] = list(ids)
        want = RESULT_GATE[gate]
    if d.get("gate") != want:
        raise Refused(f"{where}: a {d.get('gate')!r} decision in a {gate} run (expected {want!r})")
    for ids in sides.values():
        for uid in ids:
            if uid not in units:
                raise Refused(f"{where}: a unit the decision lists is not recorded")
            if gate == "occam" and units[uid].get("B") != B:
                raise Refused(f"{where}: a unit the decision lists records another B than the decision's ({B})")
    return {"key": (d["gate"], lo, a), "namespace": ns, "n": n, "B": B, "sides": sides,
            "cv_reject": gate == "train-cv" and d.get("why") == CV_REJECT_WHY}


# ------------------------------------------------------------------------------------------------------ counting
def _failed(u: dict) -> bool:
    return u.get("status") == "failed"


def _timeout(u: dict) -> bool:
    return _failed(u) and u.get("failure_kind") in TIMEOUT_KINDS


def _stage_kind(u: dict) -> str:
    stage, kind = (ro.token(u.get(k), ro.CODE_RE) or "none" for k in ("failure_stage", "failure_kind"))
    return f"{stage}/{kind}"


def _kind_column(u: dict) -> str:
    k = u.get("failure_kind")
    return k if k in TIMEOUT_KINDS else "other"


def _pair_of(u: dict) -> tuple:
    return ro.profile(u.get("source_machine")), ro.profile(u.get("machine"))


def by_pair(uids, units: dict) -> list[dict]:
    """The units ``uids`` by (source machine, machine), each once."""
    rows: dict[tuple, dict] = {}
    for uid in sorted(set(uids)):
        u = units[uid]
        pair = _pair_of(u)
        r = rows.setdefault(pair, {"units": 0, "failed": 0, "timeouts": 0, "rescaled_units": 0, "other_status": 0,
                                   "failed_by_kind": dict.fromkeys(KIND_COLUMNS, 0)})
        r["units"] += 1
        if _failed(u):
            r["failed"] += 1
            r["failed_by_kind"][_kind_column(u)] += 1
            r["timeouts"] += _timeout(u)
        elif u.get("status") != "ok":
            r["other_status"] += 1
        r["rescaled_units"] += u.get("rescaled") is True
    out = []
    for (s, m), r in sorted(rows.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        out.append({"source_machine": s, "machine": m, "units": r["units"], "failed": r["failed"],
                    "failed_share": _share(r["failed"], r["units"]), "timeouts": r["timeouts"],
                    "timeout_share": _share(r["timeouts"], r["units"]), "failed_by_kind": r["failed_by_kind"],
                    "rescaled_units": r["rescaled_units"], "other_status": r["other_status"]})
    return out


def _edit_sides(edits: list[dict], units: dict, test, replay: bool) -> dict:
    out = {"child": 0 if replay else None, "parent": 0 if replay else None, "any": 0}
    for e in edits:
        hit = {side: any(test(units[i]) for i in ids) for side, ids in e["sides"].items()}
        if replay:
            out["child"] += hit["child"]
            out["parent"] += hit["parent"]
        out["any"] += any(hit.values())
    return out


def _pair_edits(edits: list[dict], units: dict, replay: bool) -> dict[tuple, dict]:
    """Per (source machine, machine): the edits listing a unit of the pair, and those with a failed or a time-out
    unit of the pair, by side, each edit's sides cut to the pair's units (an edit whose units span pairs counts in each
    pair it lists a unit of)."""
    out = {}
    for pair in {_pair_of(units[i]) for e in edits for ids in e["sides"].values() for i in ids}:
        cut = []
        for e in edits:
            sides = {side: [i for i in ids if _pair_of(units[i]) == pair] for side, ids in e["sides"].items()}
            if any(sides.values()):
                cut.append({"sides": sides})
        out[pair] = {"edits": len(cut), "edits_with_failure": _edit_sides(cut, units, _failed, replay),
                     "edits_with_timeout": _edit_sides(cut, units, _timeout, replay)}
    return out


def _occam_by_B(edits: list[dict], units: dict) -> dict:
    by: dict[int, dict] = {}
    for e in edits:
        B = e["B"]
        o = by.setdefault(B, {"B": B, "exploratory": B in EXPLORATORY_B, "decisions": 0, "decisions_with_failure": 0,
                              "describe": {"units": 0, "failed": 0, "failed_by_kind": dict.fromkeys(KIND_COLUMNS, 0),
                                           "kinds": Counter()},
                              "reproduce": {"units": 0, "failed": 0, "timeouts": 0, "reply_failures": 0,
                                            "headroom_blocks": 0, "failed_by_kind": dict.fromkeys(KIND_COLUMNS, 0),
                                            "kinds": Counter()},
                              "other_kind_units": 0})
        ids = e["sides"]["any"]
        o["decisions"] += 1
        o["decisions_with_failure"] += any(_failed(units[i]) for i in ids)
        for uid in ids:
            u = units[uid]
            part = u.get("kind") if u.get("kind") in ("describe", "reproduce") else None
            if part is None:
                o["other_kind_units"] += 1
                continue
            p = o[part]
            p["units"] += 1
            if _failed(u):
                p["failed"] += 1
                p["failed_by_kind"][_kind_column(u)] += 1
                p["kinds"][_stage_kind(u)] += 1
                if part == "reproduce":
                    p["timeouts"] += _timeout(u)
                    p["reply_failures"] += u.get("failure_stage") == REPLY_STAGE
                    p["headroom_blocks"] += u.get("failure_kind") == HEADROOM_KIND
    for o in by.values():
        for part in ("describe", "reproduce"):
            o[part]["kinds"] = dict(sorted(o[part]["kinds"].items()))
            o[part]["failed_share"] = _share(o[part]["failed"], o[part]["units"])
        o["reproduce"]["timeout_share"] = _share(o["reproduce"]["timeouts"], o["reproduce"]["units"])
    return {str(B): by[B] for B in sorted(by)}


def count_edits(edits: list[dict], units: dict, gate: str) -> dict:
    """The counts over ``edits`` (one stratum, or all of a run): their units each once."""
    replay = gate in REPLAY_GATES
    uids = {i for e in edits for ids in e["sides"].values() for i in ids}
    pairs = by_pair(uids, units)
    pe = _pair_edits(edits, units, replay)
    for r in pairs:
        r.update(pe[(r["source_machine"], r["machine"])])
    failed = sum(r["failed"] for r in pairs)
    timeouts = sum(r["timeouts"] for r in pairs)
    out = {"edits": len(edits), "units": len(uids), "by_pair": pairs, "failed": failed,
           "failed_share": _share(failed, len(uids)), "timeouts": timeouts,
           "timeout_share": _share(timeouts, len(uids)),
           "edits_with_failure": _edit_sides(edits, units, _failed, replay),
           "edits_with_timeout": _edit_sides(edits, units, _timeout, replay),
           "edits_in_more_than_one_pair": sum(len({_pair_of(units[i]) for ids in e["sides"].values() for i in ids}) > 1
                                              for e in edits),
           "pooled_B": None, "pooled_label": None,
           "cv_reject": None, "cv_reject_child": None, "cv_reject_parent": None, "cv_reject_unexplained": None,
           "cv_failed_not_rejected": None, "unparsable": None, "unparsable_share": None, "parse_unrecognised": None,
           "occam": None}
    if gate == "train-cv":
        rej = [e for e in edits if e["cv_reject"]]
        child = sum(any(_failed(units[i]) for i in e["sides"]["child"]) for e in rej)
        parent = sum(any(_failed(units[i]) for i in e["sides"]["parent"]) for e in rej)
        unexplained = sum(not any(_failed(units[i]) for ids in e["sides"].values() for i in ids) for e in rej)
        not_rejected = sum(any(_failed(units[i]) for ids in e["sides"].values() for i in ids)
                           for e in edits if not e["cv_reject"])
        out.update(cv_reject=len(rej), cv_reject_child=child, cv_reject_parent=parent,
                   cv_reject_unexplained=unexplained, cv_failed_not_rejected=not_rejected)
    elif gate == "judge":
        parses = [units[e["sides"]["any"][0]].get("parse") for e in edits]
        k = sum(p == UNPARSABLE for p in parses)
        out.update(unparsable=k, unparsable_share=_share(k, len(edits)),
                   parse_unrecognised=sum(p not in ("ok", UNPARSABLE) for p in parses))
    elif gate == "occam":
        out["occam"] = _occam_by_B(edits, units)
        Bs = sorted({e["B"] for e in edits})
        ex = [B for B in Bs if B in EXPLORATORY_B]
        out.update(pooled_B=Bs, pooled_label=pooled_label(ex))
    return out


def pooled_label(exploratory_Bs) -> str | None:
    """The label of Occam's pooled rows when they include an exploratory B."""
    return f"includes exploratory B = {', '.join(str(B) for B in exploratory_Bs)}" if exploratory_Bs else None


PROBLEM_CV_UNEXPLAINED = "an edit's decision says a CV failed, but none of its CV units is a failed unit"
PROBLEM_CV_NOT_REJECTED = "an edit lists a failed CV unit, but its decision does not say a CV failed"
PROBLEM_PARSE = "a judge unit's parse is neither ok nor unparsable"


def stratum_key(ns: str, n: int, single: bool) -> str:
    return str(n) if single else f"{ns}/n={n}"


def summarise_run(run: dict) -> dict:
    """One run's entry of summary.json (``runs[<run>]``)."""
    edits, units, gate = run["edits"], run["units"], run["gate"]
    namespaces = sorted({e["namespace"] for e in edits})
    single = len(namespaces) <= 1
    strata: dict[tuple, list[dict]] = {}
    for e in edits:
        strata.setdefault((e["namespace"], e["n"]), []).append(e)
    by_n = {}
    for (ns, n) in sorted(strata, key=lambda k: (k[0], k[1])):
        by_n[stratum_key(ns, n, single)] = {"namespace": ns, "n": n, **count_edits(strata[(ns, n)], units, gate)}
    listed = {i for e in edits for ids in e["sides"].values() for i in ids}
    strata_of: dict[str, set] = {}
    for e in edits:
        for ids in e["sides"].values():
            for i in ids:
                strata_of.setdefault(i, set()).add((e["namespace"], e["n"]))
    unlisted = sorted(set(units) - listed)
    totals = count_edits(edits, units, gate)
    kinds = Counter(_stage_kind(units[i]) for i in listed if _failed(units[i]))
    totals.update(units_recorded=len(units), units_listed=len(listed), units_unlisted=len(unlisted),
                  units_unlisted_failed=sum(_failed(units[i]) for i in unlisted),
                  units_in_more_than_one_n=sum(len(s) > 1 for s in strata_of.values()),
                  unit_counts_over_n=sum(x["units"] for x in by_n.values()),
                  failure_kinds=dict(sorted(kinds.items())))
    problems = []
    if run["machine"] is not None and any(m != run["machine"] for m in run["session_machines"]):
        problems.append("a session's machine check names another machine than the run's params")
    if any(r["other_status"] for r in totals["by_pair"]):
        problems.append("a listed unit's status is neither ok nor failed")
    if any(x == ro.UNRECOGNISED for r in totals["by_pair"] for x in (r["source_machine"], r["machine"])):
        problems.append("a unit's machine is not a known profile (written as 'unrecognised')")
    if totals["cv_reject_unexplained"]:
        problems.append(PROBLEM_CV_UNEXPLAINED)
    if totals["cv_failed_not_rejected"]:
        problems.append(PROBLEM_CV_NOT_REJECTED)
    if totals["parse_unrecognised"]:
        problems.append(PROBLEM_PARSE)
    if totals["occam"] and any(o["other_kind_units"] for o in totals["occam"].values()):
        problems.append("an Occam unit's kind is neither describe nor reproduce")
    if run["decide_pending"]:
        problems.append("the decide left edits pending; their units are in units_unlisted only")
    return {"gate": gate, "namespace": namespaces[0] if len(namespaces) == 1 else (namespaces or None),
            "machine": run["machine"], "session_machines": run["session_machines"],
            "results_sha256": run["files_sha256"]["results.jsonl"], "units_sha256": run["files_sha256"]["units.jsonl"],
            "decisions_sha256": run["files_sha256"]["decisions.jsonl"], "decide_pending": run["decide_pending"],
            "loop_sample": run["loop_sample"], "by_n": by_n, "totals": totals, "problems": problems}


def build(gates_root: Path, run_ids: list[str], copies: dict[str, str]) -> tuple[dict, list[dict]]:
    """``runs`` of summary.json and the input files ({path, sha256}) for the gate runs ``run_ids``, each checked
    against its recorded results.jsonl copy in ``copies``."""
    if not run_ids:
        raise Refused("no --gate-run given")
    if len(set(run_ids)) != len(run_ids):
        raise Refused("a --gate-run is given twice")
    runs, inputs = {}, []
    for r in run_ids:
        if not RUN_ID_RE.match(r):
            raise Refused(f"{r!r} is not a run id")
        if r not in copies:
            raise Refused(f"{r}: no recorded copy of its results.jsonl (known: {sorted(copies)})")
        run = read_gate_run(gates_root, r, results_copy_sha256=copies[r])
        runs[r] = summarise_run(run)
        inputs += [{"path": run["dir"] / f, "sha256": s} for f, s in run["files_sha256"].items()]
    return runs, inputs


# ------------------------------------------------------------------------------------------------------- outputs
def _f(x, d: int = 4) -> str:
    if x is None:
        return "—"
    return f"{x:.{d}f}" if isinstance(x, float) else f"{x:,}" if isinstance(x, int) else str(x)


def render(s: dict, *, title: str, command: str) -> str:
    L = [f"# {title}: {s['run_id']}", "",
         f"Generated by `{s['script']}`; do not edit by hand. Reading {s['reading']}. **Role:** {s['role']}.", "",
         f"Made on machine `{s['machine'] or 'unknown'}`. Command: `{command}`.", ""]
    if s.get("parts"):
        L += ["## Parts", "", "| part | made on | gate runs | summary.json sha256 | git commit |",
              "|---|---|---|---|---|"]
        L += [f"| `{p['part']}` | {p['machine'] or '—'} | {', '.join(p['runs'])} | `{p['summary_sha256'][:12]}…` | "
              f"`{(p['git_commit'] or '—')[:12]}` |" for p in s["parts"]]
        L += ["", "Notes: " + ("; ".join(s.get("notes") or []) or "none") + ".", ""]
    L += ["## The per-n counts", "", s["blinding"], "", "## How the counts are made", ""]
    L += [f"- **{k}:** {v}" for k, v in s["statistics"].items()]
    for run_id, r in s["runs"].items():
        L += _render_run(run_id, r)
    L += ["", "## What this does not show", ""] + [f"- {x}" for x in s["not_shown"]] + [""]
    return LF.join(L)


def _render_run(run_id: str, r: dict) -> list[str]:
    t = r["totals"]
    ns = r["namespace"] if isinstance(r["namespace"], str) or r["namespace"] is None else ", ".join(r["namespace"])
    L = ["", f"## {run_id} ({r['gate']}; namespace {ns or '—'}; run machine {r['machine'] or '—'})", "",
         f"- results.jsonl sha256 `{r['results_sha256']}` equals the recorded copy; units.jsonl `{r['units_sha256']}`; "
         f"decisions.jsonl `{r['decisions_sha256']}`.",
         "- Checked before counting: every listed unit is recorded, no edit is decided twice, the decisions are exactly "
         "results.jsonl's rows and each is of the run's gate."]
    ls = r.get("loop_sample")
    if ls:
        L.append(f"- Loop sample at decide: {_f(ls['sampled'])} sampled, {_f(ls['done'])} done, {_f(ls['not_done'])} "
                 f"started but not done (abandoned or pending), {_f(ls['not_started'])} not started.")
    elif "loop_sample" in r:
        L.append("- No loop sample recorded (the judge runs on every accepted edit of the grid).")
    L.append(f"- Units: {_f(t['units_recorded'])} recorded, {_f(t['units_listed'])} listed by a decided edit, "
             f"{_f(t['units_unlisted'])} listed by none; {_f(t['units_in_more_than_one_n'])} listed at more than one n "
             f"(counted in each). Decide pending: {_f(r.get('decide_pending'))}.")
    def lab(key: str, x: dict) -> str:  # Occam's pooled rows that include an exploratory B are labelled
        return f"{key} ({x['pooled_label']})" if x.get("pooled_label") else key

    L += ["", "### By n and machine pair", "",
          "| n | source machine | machine | units | failed | failed share | time-outs | time-out share | train t/o | "
          "predict t/o | CV t/o | other failed |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, x in list(r["by_n"].items()) + [("all (each unit once)", t)]:
        for p in x["by_pair"]:
            k = p["failed_by_kind"]
            L.append(f"| {lab(key, x)} | {p['source_machine'] or 'none'} | {p['machine'] or 'none'} | "
                     f"{_f(p['units'])} | {_f(p['failed'])} | {_f(p['failed_share'])} | {_f(p['timeouts'])} | "
                     f"{_f(p['timeout_share'])} | {_f(k['train_timeout'])} | {_f(k['predict_timeout'])} | "
                     f"{_f(k['cv_timeout'])} | {_f(k['other'])} |")
        if not x["by_pair"]:
            L.append(f"| {lab(key, x)} | | | 0 | 0 | — | 0 | — | 0 | 0 | 0 | 0 |")
    L += ["", "### Edits with a failed unit, and with a time-out unit", "",
          "| n | edits | failed: child | failed: parent | failed: any | time-out: child | time-out: parent | "
          "time-out: any | edits over more than one pair |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, x in list(r["by_n"].items()) + [("all", t)]:
        f, o = x["edits_with_failure"], x["edits_with_timeout"]
        L.append(f"| {lab(key, x)} | {_f(x['edits'])} | {_f(f['child'])} | {_f(f['parent'])} | {_f(f['any'])} | "
                 f"{_f(o['child'])} | {_f(o['parent'])} | {_f(o['any'])} | "
                 f"{_f(x.get('edits_in_more_than_one_pair'))} |")
    L += ["", "### Edits with a failed unit, and with a time-out unit, by machine pair (on the pair's units only)", "",
          "| n | source machine | machine | edits | failed: child | failed: parent | failed: any | time-out: child | "
          "time-out: parent | time-out: any |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, x in list(r["by_n"].items()) + [("all", t)]:
        for p in x["by_pair"]:
            f, o = p["edits_with_failure"], p["edits_with_timeout"]
            L.append(f"| {lab(key, x)} | {p['source_machine'] or 'none'} | {p['machine'] or 'none'} | "
                     f"{_f(p['edits'])} | {_f(f['child'])} | {_f(f['parent'])} | {_f(f['any'])} | {_f(o['child'])} | "
                     f"{_f(o['parent'])} | {_f(o['any'])} |")
    if r["gate"] == "train-cv" and "cv_reject" in t:
        L += ["", "### Training CV: edits rejected for a failed CV", "",
              "| n | rejected | child's CV failed | parent's CV failed |", "|---|---:|---:|---:|"]
        L += [f"| {key} | {_f(x['cv_reject'])} | {_f(x['cv_reject_child'])} | {_f(x['cv_reject_parent'])} |"
              for key, x in list(r["by_n"].items()) + [("all", t)]]
    if r["gate"] == "judge" and "unparsable" in t:
        L += ["", "### The judge's unparsable replies", "", "| n | edits judged | unparsable | share |",
              "|---|---:|---:|---:|"]
        L += [f"| {key} | {_f(x['edits'])} | {_f(x['unparsable'])} | {_f(x['unparsable_share'])} |"
              for key, x in list(r["by_n"].items()) + [("all", t)]]
    if r["gate"] == "occam" and t.get("occam") is not None:
        L += ["", "### Occam by B", "",
              "| n | B | decisions | with a failed unit | describe units | describe failed | reproductions | failed | "
              "failed share | time-outs | time-out share | reply failures | headroom blocks |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        kinds = []
        for key, x in list(r["by_n"].items()) + [("all", t)]:
            for B, o in x["occam"].items():
                d, p = o["describe"], o["reproduce"]
                label = f"{B} (exploratory)" if o["exploratory"] else B
                L.append(f"| {key} | {label} | {_f(o['decisions'])} | {_f(o['decisions_with_failure'])} | "
                         f"{_f(d['units'])} | {_f(d['failed'])} | {_f(p['units'])} | {_f(p['failed'])} | "
                         f"{_f(p['failed_share'])} | {_f(p['timeouts'])} | {_f(p['timeout_share'])} | "
                         f"{_f(p['reply_failures'])} | {_f(p['headroom_blocks'])} |")
                if key == "all":
                    kinds += [f"B = {B}, {part}: {k} {_f(v)}" for part in ("describe", "reproduce")
                              for k, v in o[part]["kinds"].items()]
        L += ["", "Failed units by stage/kind (all n): " + ("; ".join(kinds) or "none") + "."]
    if t.get("occam_reproductions_by_B") is not None:
        L += ["", "### Occam's reproduction units by B", "",
              "| n | B | reproductions | failed | failed share | time-outs | time-out share | train t/o | predict t/o | "
              "other failed |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key, x in list(r["by_n"].items()) + [("all", t)]:
            for B, o in x["occam_reproductions_by_B"].items():
                k = o["failed_by_kind"]
                label = f"{B} (exploratory)" if o["exploratory"] else B
                L.append(f"| {key} | {label} | {_f(o['units'])} | {_f(o['failed'])} | {_f(o['failed_share'])} | "
                         f"{_f(o['timeouts'])} | {_f(o['timeout_share'])} | {_f(k['train_timeout'])} | "
                         f"{_f(k['predict_timeout'])} | {_f(k['other'])} |")
    if t.get("failure_kinds") is not None:
        L += ["", "Failed listed units by stage/kind (each once): "
              + ("; ".join(f"{k} {_f(v)}" for k, v in t["failure_kinds"].items()) or "none") + "."]
    L += ["", "Problems: " + ("; ".join(r["problems"]) if r.get("problems") else "none") + "."]
    return L


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=False, allow_nan=False) + LF


def _check_out(out: Path) -> None:
    out = Path(out)
    if out.exists():
        other = sorted(p.name for p in out.iterdir() if p.name not in OUTPUTS)
        if other:
            raise Refused(f"the --out folder holds other files ({len(other)}); give an empty or new folder")


def write_outputs(out: Path, summary: dict, meta: dict, *, title: str, command: str) -> dict[str, Path]:
    """summary.json, summary.md and meta.json (with the two summaries' sha256) in ``out``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sj, sm = _dump(summary), render(summary, title=title, command=command)
    (out / "summary.json").write_bytes(sj.encode("utf-8"))
    (out / "summary.md").write_bytes(sm.encode("utf-8"))
    meta = {**meta, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "outputs_sha256": {"summary.json": _sha(sj.encode("utf-8")), "summary.md": _sha(sm.encode("utf-8"))}}
    (out / "meta.json").write_bytes(_dump(meta).encode("utf-8"))
    return {k: out / k for k in OUTPUTS}


def base_meta(*, run_id: str, command: str, started: str, inputs: list[dict], roots: dict[str, Path],
              reading: str = READING, experiment: str = EXPERIMENT, script: str = SCRIPT, extra_scripts=()) -> dict:
    return {"experiment": experiment, "run_id": run_id, "reading": reading, "script": script, "command": command,
            "started_utc": started, **git_info(), "prereg_sha256": prereg_sha256(),
            "inputs": [{"path": shown(i["path"], roots), "sha256": i["sha256"]} for i in inputs],
            "packages": packages(), "scripts_sha256": scripts_sha256(tuple(extra_scripts)), "paid_calls": 0,
            "cost_usd": 0.0, "containers": 0, "exit_reason": "written"}


def summary_head(run_id: str, *, kind: str, fmt: str = FORMAT, reading: str = READING, script: str = SCRIPT) -> dict:
    return {"format": fmt, "kind": kind, "run_id": run_id, "reading": reading, "script": script,
            "machine": this_machine(), "role": ROLE, "exploratory": False,
            "exploratory_parts": ["the Occam B = 16 and B = 64 rows (exploratory gates, PREREG §7.2)",
                                  "Occam's pooled rows (by_pair, failed, time-outs, their shares and the edit counts) "
                                  "where pooled_label says they include exploratory B = 16 or 64"],
            "blinding": BLINDING, "statistics": dict(STATISTICS), "not_shown": list(NOT_SHOWN)}


def run_reading(run_id: str, gate_runs: list[str], raw_root: Path, out: Path, argv: list[str], *,
                copies: dict[str, str] | None = None) -> dict[str, Path]:
    if not RUN_ID_RE.match(run_id):
        raise Refused(f"{run_id!r} is not a run id")
    _check_out(out)
    started = datetime.now(timezone.utc).isoformat()
    roots = {"raw-root": Path(raw_root), "out": Path(out)}
    command = shown_command("analysis.m4_failures", argv, roots)
    runs, inputs = build(Path(raw_root) / "gates", gate_runs, RECORDED_RESULTS_SHA256 if copies is None else copies)
    summary = {**summary_head(run_id, kind="part"), "gate_runs": list(gate_runs), "runs": runs}
    meta = {**base_meta(run_id=run_id, command=command, started=started, inputs=inputs, roots=roots),
            "raw_root": shown(raw_root, roots), "gate_runs": list(gate_runs),
            "recorded_results_sha256": {r: (copies or RECORDED_RESULTS_SHA256)[r] for r in gate_runs},
            "raw_logs": [shown(Path(raw_root) / "gates" / r, roots) for r in gate_runs],
            "machine": summary["machine"]}
    return write_outputs(out, summary, meta, title="Gate failures by n and machine pair (R28)", command=command)


# ------------------------------------------------------------------------------------------------------- combine
def read_part(d: Path) -> tuple[dict, dict, bytes]:
    d = Path(d)
    for f in ("summary.json", "meta.json"):
        if not (d / f).is_file():
            raise Refused(f"part {d.name}: no {f}")
    sj = (d / "summary.json").read_bytes()
    summary = _object(d / "summary.json", f"part {d.name}/summary.json")
    meta = _object(d / "meta.json", f"part {d.name}/meta.json")
    if summary.get("format") != FORMAT or summary.get("kind") != "part":
        raise Refused(f"part {d.name}: its summary.json is not a {FORMAT} part")
    if (meta.get("outputs_sha256") or {}).get("summary.json") != _sha(sj):
        raise Refused(f"part {d.name}: its summary.json is not the one its meta.json records")
    if not isinstance(summary.get("runs"), dict) or not summary["runs"]:
        raise Refused(f"part {d.name}: no gate run in it")
    return summary, meta, sj


def combine(run_id: str, parts: list[Path], out: Path, argv: list[str]) -> dict[str, Path]:
    if not RUN_ID_RE.match(run_id):
        raise Refused(f"{run_id!r} is not a run id")
    if not parts:
        raise Refused("no --part given")
    if len({_abs(p) for p in parts}) != len(parts):
        raise Refused("a --part is given twice")
    _check_out(out)
    started = datetime.now(timezone.utc).isoformat()
    roots = {"out": Path(out)} | {f"part-{i}": Path(p) for i, p in enumerate(parts, 1)}
    command = shown_command("analysis.m4_failures", argv, roots)
    runs, rows, inputs, notes = {}, [], [], []
    stats = None
    for p in parts:
        s, m, sj = read_part(p)
        clash = sorted(set(s["runs"]) & set(runs))
        if clash:
            raise Refused(f"gate run(s) {clash} are in two parts")
        if stats is not None and s.get("statistics") != stats:
            raise Refused(f"part {Path(p).name}: its statistics' texts differ from the first part's")
        stats = s.get("statistics")
        runs.update(s["runs"])
        rows.append({"part": shown(p, {"out": Path(out)}), "run_id": s.get("run_id"), "machine": s.get("machine"),
                     "runs": list(s["runs"]), "summary_sha256": _sha(sj), "git_commit": m.get("git_commit"),
                     "prereg_sha256": m.get("prereg_sha256")})
        inputs += [{"path": Path(p) / f, "sha256": _sha((Path(p) / f).read_bytes())}
                   for f in ("summary.json", "meta.json")]
    if len({r["prereg_sha256"] for r in rows}) > 1:
        notes.append("the parts were made under different PREREG.md versions")
    summary = {**summary_head(run_id, kind="combined"), "parts": rows, "notes": notes,
               "runs": {k: runs[k] for k in sorted(runs)}}
    meta = {**base_meta(run_id=run_id, command=command, started=started, inputs=inputs, roots=roots),
            "parts": [r["part"] for r in rows], "machine": summary["machine"]}
    return write_outputs(out, summary, meta, title="Gate failures by n and machine pair (R28), combined",
                         command=command)


# ----------------------------------------------------------------------------------------------------------- CLI
def report_lines(paths: dict[str, Path], n_inputs: str, out: Path) -> list[str]:
    """The fixed lines the CLI prints: each file written, the summary's sha256 and the count of inputs."""
    return [*(f"wrote {shown(p, {'out': out})}" for p in paths.values()),
            f"summary.json sha256 {_sha(paths['summary.json'].read_bytes())}", f"inputs: {n_inputs}"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "combine":
        ap = argparse.ArgumentParser(prog="analysis.m4_failures combine", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--part", action="append", type=Path, required=True, help="a part's folder (repeatable)")
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv[1:])
        try:
            paths = combine(a.run_id, a.part, a.out, argv)
        except Refused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        lines = report_lines(paths, f"{len(a.part)} parts, {2 * len(a.part)} files", a.out)
    else:
        ap = argparse.ArgumentParser(prog="analysis.m4_failures", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--run-id", required=True)
        ap.add_argument("--gate-run", action="append", required=True, help="a gate run id (repeatable)")
        ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args(argv[1:] if argv and argv[0] == "run" else argv)
        try:
            paths = run_reading(a.run_id, a.gate_run, a.raw_root, a.out, argv)
        except Refused as e:
            print(f"refused: {e}", file=sys.stderr)
            return 2
        lines = report_lines(paths, f"{len(a.gate_run)} gate runs, {len(RUN_FILES) * len(a.gate_run)} files", a.out)
    print(LF.join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
