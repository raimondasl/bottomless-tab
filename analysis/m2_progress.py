r"""M2's progress and PREREG §9.7's descoping trigger (frozen 2026-10-18; open-items item 11; decisions 2026-10-15
(evening), item 11, and 2026-10-17 (evening), item 6).

    uv run python -m analysis.m2_progress --progress [--block <block>] [--loops]
    uv run python -m analysis.m2_progress --reading baseline --run-id m2-progress-<date>-baseline
    uv run python -m analysis.m2_progress --reading before-<block> --run-id m2-progress-<date>-<block>
        [--abandoned <run_id>/<loop_id> ...] [--replacement <run_id>/<loop_id> ...] [--set-aside <run_id> ...]
        [--approved-usd <total approved>] [--loop-run <id> ...] [--gate-run <id> ...]

It reads every M2 run under the raw root by itself: every loop run with a main-namespace loop, and every Occam,
fresh-seed or training-CV run whose source runs include one of them (timing samples and the judge's runs left out).
``--loop-run`` and ``--gate-run``, when given, must name exactly those runs, so a forgotten run can never make a
started item look unstarted. A run is left out only by ``--set-aside <run_id>``, which a line of results/decisions.md
must name as a whole token together with the words "set aside" (a wrong-settings gate run replaced by a new one, a
smoke run left in the main namespace); the gate runs removed with it are listed, and a set-aside loop run holding
loops of an item the rule may drop is a stop-and-ask. ``--abandoned`` and ``--replacement`` (an approved replacement
not started yet, which keeps its cell one loop still to run) are each taken only when results/decisions.md names the
``<run_id>/<loop_id>`` as a whole token. A reading writes only under ``results/m2-progress`` (another ``--out-root``
is for tests, with ``--now``).

**Before each deciding reading** a session of each Occam (and, on the N100, replay) run is started, so its plan
covers every sampled loop done by then: a plan older than the done loops leaves the projection incomplete.

**What it is.** The script PREREG §9.7 names for the descoping trigger. It reads compute fields only (slot-seconds,
attempts, failure kinds, loop states, costs and tokens, and the replay and Occam runners' queued work units) and never
reads or prints V, V′, T, a label, a gate score or an estimand: every record is cut down to a fixed list of
operational fields the moment it is parsed (``SPEC_FIELDS``, ``RECORD_FIELDS``, ``LOOP_FIELDS``, ``UNIT_FIELDS``,
``GATE_META_FIELDS``), and a test plants marker values in every other field and checks that none reaches an output.
It runs where M2's raw records are (the 285H), and its written readings are the committed compute record §9.7 reads.

**The frozen rule, pinned here** (``LAUNCH_ORDER``, ``DROP_ORDER``, ``EXCEEDED_ABOVE``; a test fails if any moves, and
another if PREREG §9.7's text changes, ``SECTION_97_SHA256``):
- *When it is read:* once before M2, as a baseline that decides nothing (``--reading baseline``), and then just
  before each run-last block would launch, as the deciding reading (``--reading before-<block>``). The run-last blocks
  launch in this order: F0/F3 main draws 8-9, then D2, then K = 300.
- *Exceeded* means a projection above 1. An exceeded reading drops items one at a time, in the drop order, re-projecting
  after each, until the projection is at most 1; items already started or finished are skipped, and a started block
  runs to its end. Nothing dropped is restored, and each drop gets a decisions entry first.
- *The drop order:* C5 under F0/F3; then C3-random at n = 2,000 and 20,000; then PLAN §13's steps 1-3 in its order
  (K = 300, D2, F0/F3 main draws 8-9).
- *Not here:* PLAN §13's steps 4-5 are M3 levers (online confirmation at n = 200 only; the second-proposer subset at
  40 loops, which keeps pool-004, pool-002, pool-013 and pool-029 by the hash rule, PREREG §5.5), read by the M3 budget
  projection. By dollars no step applies (§9.7), so spend is reported beside the rule and never drops anything.

**The projection** (PREREG fixes the rule and says the script is built on compute_g1's unit model, but not this
arithmetic; the researcher approved it on 2026-10-19, PR #107's readings 1-15 and the fixes that followed):
- *Needed:* the 285H's slot-hours for M2's work not yet done and not dropped. A loop's slot-seconds are its attempts'
  ``cpu_seconds`` (container wall time plus host scoring), as in compute_g1. A loop not yet done needs
  min(attempts left to its cap, valid proposals left / the valid share) more attempts; a loop not yet started needs
  min(cap, K / the valid share); each attempt costs the mean slot-seconds of M2's committed attempts of the same
  proposer kind, arm and n (``rate_key``) on the 285H, and where M2 has none yet, of the pinned stand-in
  (``RATE_FALLBACK``: C5 under F3 takes C5 under F1 at n = 200, C5 under F0 the same times luna's F0-over-F1 ratio,
  for F0's harness CV, and C3-random at n >= 2,000 takes C3-TPE at the same n times M2's C3-random-over-C3-TPE
  ratio at n = 200). D2 and K = 300 share luna's F1 rate at their n, F0/F3 draws 8-9 their arm's. Each control loop
  also needs its end-of-loop sandbox check (§5.9), at M2's mean slot-seconds per complete check of its key, from the
  check records' timing fields only (``CHECK_ENTRY_FIELDS``), or of its stand-in key's (``CHECK_FALLBACK``): C5
  under F0/F3 takes C5 under F1's at n = 200 unscaled, since the F0 scale is F0's per-attempt CV, which a check does
  not run; C3-random at n >= 2,000 takes C3-TPE's at the same n times M2's C3-random-over-C3-TPE time per check at
  n = 200, incomplete until both are measured. Occam's queued units that hold a slot (on the
  285H, the source machine: §7.4; its descriptions hold none) are added at the mean slot-seconds of its finished
  reproductions.
- *Fresh gate plans:* a gate run plans the units of the sampled loops done, in its own source runs, when its session
  started. If more of them are done now, its queue is stale and the projection is incomplete until a session of it
  runs. A finished F1-grid loop in a run that no Occam run takes as a source (none at all, or a replacement's new run)
  leaves it incomplete too.
- *Capacity:* the 285H's 6 slots over the hours from the reading (or M2's start, if later) to the window's end,
  2026-11-02 00:00 UTC (compute_measured's M2 window, G2's day), at the utilisation the plan's multiples use, 0.952
  (compute_g1's measured figure; ``results/m2-scope/m2-scope-20261015``, whose multiples §9.7 cites). The 285H's
  realised share of its slots since M2's first attempt is reported beside it and decides nothing.
- *The multiple:* needed over capacity (compute_g1's ``multiple``). A deciding reading whose projection lacks a rate
  for work that remains is not applied: the script says stop and ask.
- *The N100* (fresh-seed replay and training CV, the split: §7.4) gets its own multiple from its runners' queued
  units. No item in the drop order is N100 work, so it never drives a drop; above 1 the script says stop and ask.
- *Queued units only* (open-items item 11): units the runners have planned and not finished. The units of loops that
  have not finished yet are not queued; a sensitivity line extrapolates them from each run's units per covered loop
  and decides nothing.

**What it leaves to the researcher, and says so in every output:** a projection still above 1 after every item the
rule may drop (§9.7: Claude stops and asks rather than extending anything); an incomplete projection; the N100's
multiple; spend against the approved pieces and the caps (the $500 line is M2's part only, not the K6 check);
abandoned loops and replacements (§9.1: pass them with ``--abandoned`` and ``--replacement`` once a decisions entry
names them); and the K = 300 block's inspection after its first 4 loops
(§5.8: ``--progress --block k300 --loops`` shows its compute, cost and failure fields; it can only stop and ask). The
rule's "launch" is held (``act.launch_now`` false) while any stop-and-ask item is open: among them a run-last block
that started without a reading saying to launch it, a dropped item with loops, an earlier drop with no decisions entry,
loops off the grid's factor or the frozen PREREG version, a tree that is not clean, §9.7's text not the pinned one,
and a reading's own drops, until a decisions entry names that reading. ``--progress`` prints the stop-and-ask items that
need no projection (an earlier drop no decisions entry names, a dropped item with loops).

**The two conditional items** (C5 under F0/F3; C3-random at n = 2,000 and 20,000) are held until the reading before
K = 300 and launch with K = 300 only if that reading leaves them undropped (the researcher's decision of 2026-10-19);
that reading says so for each, and either item having loops before it is a stop-and-ask.

**Inputs** (under ``--raw-root``, default ``results/raw``): every M2 loop run's ``loops/<run>/loops/<loop>/``
(``spec.json``, ``proposals.jsonl``, ``loop.json``, and a control loop's ``sandbox_check.json``, its status and timing
fields only); every M2 gate run's ``gates/<run>/`` (``meta.json``,
``units.jsonl``); ``results/costs.csv``; ``results/decisions.md`` (whether each earlier drop and held launch has its
entry: the earlier reading's run id appears in it as a whole token); and the earlier readings under ``--out-root``
(their drops stay dropped).

**Outputs** (a reading only; ``--progress`` prints JSON with no projection and writes nothing):
``results/m2-progress/<run_id>/reading.json``, ``summary.md`` and ``meta.json``, with LF line endings. It never
overwrites a reading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from analysis import compute_g1 as cg
from bottomless.seeds import REPO_ROOT
from harness import budget, llm, machines
from harness.runner import RUN_ID_RE

cm = cg.cm
LF = "\n"
SCRIPT = "analysis/m2_progress.py"
EXPERIMENT = "m2-progress"

# ------------------------------------------------------------------------------------- the frozen rule (PREREG §9.7)
PREREG_VERSION = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"  # decisions 2026-10-18
SECTION_97_START, SECTION_97_END = "### 9.7 Budget and descoping", "## 10. Data seen"
SECTION_97_SHA256 = "895b6bbdf12e03f1af07b81e9ca64e5ca054e2d16e16983f1e8c56bc83c4dc11"  # §9.7 as frozen at 57e8451
EXCEEDED_ABOVE = 1.0  # "exceeded" means a projection above 1
LAUNCH_ORDER = ("f0f3-draws-8-9", "d2", "k300")  # decided 2026-10-17 (evening), item 6
DROP_ORDER = ("c5-f0f3", "c3-random-n2k-20k", "k300", "d2", "f0f3-draws-8-9")  # open-items item 11; PLAN §13 steps 1-3
BASELINE = "baseline"
READINGS = (BASELINE,) + tuple(f"before-{b}" for b in LAUNCH_ORDER)

# ------------------------------------------------------------------------------- the unit model (compute_g1's)
WINDOW_START, WINDOW_END = cm.M2_START, cm.G2  # Oct 19 00:00 UTC to G2's day, Nov 2 00:00 UTC
UTILISATION = 0.952  # compute_g1's measured utilisation, at which m2-scope-20261015's multiples are stated
H285, N100 = "h285", machines.REFERENCE
SLOTS = {H285: machines.PROFILES[H285].slots, N100: machines.PROFILES[N100].slots}  # 6 and 3
MACHINE_LABEL = {H285: "the 285H", N100: "the N100"}
GATE_MACHINE = {"occam": H285, "fresh-seed": N100, "train-cv": N100}  # the split (§7.4): Occam on the source machine
GRID_FACTOR = 0.292  # the 285H's factor for the grid (decisions 2026-10-17, item 1)
LUNA_MODEL = "gpt-6-luna"  # the M2 configs name it exactly (decisions 2026-10-15 (evening), item 14)
MVP_CAP_USD = 500.0  # PLAN §13 and K6

# ------------------------------------------------------------------------------- the M2 work (PREREG §5.8-5.10)
N_ALL = (200, 2000, 20000)
DRAWS = tuple(range(10))
MAIN = "main"


@dataclass(frozen=True)
class Block:
    id: str
    label: str
    loops: int  # planned loops, balanced over arms x n
    kinds: tuple[str, ...]
    arms: tuple[str, ...]
    n: tuple[int, ...]
    K: int = 100
    draws: tuple[int, ...] = DRAWS
    disclosure: str | None = "D1"  # None: any (the controls get no prompt)
    mixes: tuple[str, ...] | None = None  # C5's mix
    role: str = "confirmatory"

    @property
    def max_attempts(self) -> int:
        return self.K * 3 // 2  # 1.5 x K: 150 at K = 100, 450 at K = 300 (§9.2)

    def per_cell(self) -> int:
        return self.loops // (len(self.arms) * len(self.n))


BLOCKS = (
    Block("f1-grid", "F1 greedy, luna: 12 instances x 3 n x 10 draws", 360, ("llm",), ("F1",), N_ALL),
    Block("f0f3-draws-0-7", "F0 and F3 at n = 200, main draws 0-7", 192, ("llm",), ("F0", "F3"), (200,),
          draws=tuple(range(8))),
    Block("f0f3-draws-8-9", "F0 and F3 at n = 200, main draws 8-9 (PLAN §13 step 3)", 48, ("llm",), ("F0", "F3"),
          (200,), draws=(8, 9), role="run-last"),
    Block("d2", "D2 family disclosed: 4 instances x n = 2,000 x 10 draws (PLAN §13 step 2)", 40, ("llm",), ("F1",),
          (2000,), disclosure="D2", role="run-last"),
    Block("k300", "K = 300 subset: 4 instances x 3 n x main draws 0-1, up to 450 attempts (PLAN §13 step 1)", 24,
          ("llm",), ("F1",), N_ALL, K=300, draws=(0, 1), role="run-last"),
    Block("c2", "C2 seed-swap, matched to the 360 F1 cells", 360, ("c2",), ("F1",), N_ALL, disclosure=None,
          role="control"),
    Block("c3-tpe", "C3-TPE, matched to the 360 F1 cells", 360, ("c3-tpe",), ("F1",), N_ALL, disclosure=None,
          role="control"),
    Block("c3-random-n200", "C3-random at n = 200", 120, ("c3-random",), ("F1",), (200,), disclosure=None,
          role="control"),
    Block("c3-random-n2k-20k", "C3-random at n = 2,000 and 20,000 (cut first to n = 200 if room is needed)", 240,
          ("c3-random",), ("F1",), (2000, 20000), disclosure=None, role="conditional"),
    Block("c5", "C5 (mix 0.6/0.3/0.1), matched to the 360 F1 cells", 360, ("c5",), ("F1",), N_ALL, disclosure=None,
          mixes=("default",), role="control"),
    Block("c5-mixes", "C5's two sensitivity mixes: 12 instances x n = 200 x draw 0", 24, ("c5",), ("F1",), (200,),
          draws=(0,), disclosure=None, mixes=("local", "global"), role="control"),
    Block("c5-f0f3", "C5 under F0 and F3 at n = 200, exploratory, only if compute allows (Claude's count: the F0/F3 "
          "cells, compute_items' high basis)", 240, ("c5",), ("F0", "F3"), (200,), disclosure=None,
          mixes=("default",), role="conditional"),
)
BLOCK = {b.id: b for b in BLOCKS}
# where M2 has no attempt of a key yet, its per-attempt rate comes from another key (the researcher's approval of
# 2026-10-19, readings 3 and 3b): (the source, a scale or None), the valid share staying the source's. C5 under F0 also
# runs F0's harness CV every attempt, so it takes C5 under F1's slot-seconds times luna's F0-over-F1 ratio at
# n = 200; C3-random at n >= 2,000 takes C3-TPE's at the same n times M2's own C3-random-over-C3-TPE ratio at n = 200.
F0_OVER_F1 = (("llm", "F0", 200), ("llm", "F1", 200))
C3R_OVER_C3T = (("c3-random", "F1", 200), ("c3-tpe", "F1", 200))
RATE_FALLBACK = {("c5", "F0", 200): (("c5", "F1", 200), F0_OVER_F1), ("c5", "F3", 200): (("c5", "F1", 200), None),
                 ("c3-random", "F1", 2000): (("c3-tpe", "F1", 2000), C3R_OVER_C3T),
                 ("c3-random", "F1", 20000): (("c3-tpe", "F1", 20000), C3R_OVER_C3T)}
# the controls' end-of-loop sandbox checks (§5.9: one per control loop, each holding a slot), costed at M2's own mean
# seconds per check of the same key; where none is measured, the stand-in key's (the researcher's approval of
# 2026-10-19, #109's P1): (the source, a scale over checks or None). C5 under F0/F3 takes C5 under F1's at n = 200,
# unscaled (the F0 scale is F0's per-attempt CV, which a check does not run); C3-random at n >= 2,000 takes C3-TPE's
# at the same n times M2's own C3-random-over-C3-TPE time per check at n = 200, incomplete until both are measured.
CONTROL_KINDS = ("c2", "c3-tpe", "c3-random", "c5")
CHECK_FALLBACK = {("c5", "F0", 200): (("c5", "F1", 200), None), ("c5", "F3", 200): (("c5", "F1", 200), None),
                  ("c3-random", "F1", 2000): (("c3-tpe", "F1", 2000), C3R_OVER_C3T),
                  ("c3-random", "F1", 20000): (("c3-tpe", "F1", 20000), C3R_OVER_C3T)}
CHECK_DONE = ("complete", "skipped")  # controls.sandbox_check.DONE_STATUSES: a check in any other state runs again

# --------------------------------------------------------------------------- the operational fields it keeps
SPEC_FIELDS = ("experiment", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K", "max_attempts",
               "failures_count_toward_K", "machine", "machine_time_factor", "prereg_version")
PROPOSER_FIELDS = ("label", "kind", "model")
RECORD_FIELDS = ("a", "t", "status", "failure_stage", "failure_kind", "cpu_seconds", "llm_cost_usd", "input_tokens",
                 "cached_input_tokens", "output_tokens", "reasoning_tokens", "committed_utc", "model_returned")
LOOP_FIELDS = ("loop_id", "exit_reason", "done", "truncated", "K_reached", "attempts", "valid", "failures",
               "cpu_seconds", "llm_cost_usd", "tier_mismatches", "updated_utc")
UNIT_FIELDS = ("unit", "kind", "gate", "status", "cpu_seconds", "llm_cost_usd", "utc")
GATE_META_FIELDS = ("gate", "run_id")
GATE_SESSION_FIELDS = ("units", "sampled_edits", "subsample", "started_utc", "finished_utc", "exit_reason")
GATE_PARAM_FIELDS = ("source_runs", "timing_sample")
TOKEN_FIELDS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
CHECK_FIELDS = ("status",)  # sandbox_check.json: its status, and per refitted incumbent its timing fields only
CHECK_ENTRY_FIELDS = ("sandbox_train_seconds", "sandbox_predict_seconds", "sandbox_predict_us_per_row",
                      "host_refit_fit_seconds", "host_refit_predict_us_per_row")


def keep(d: dict, names) -> dict:
    return {k: d[k] for k in names if k in d}


class Refused(SystemExit):
    """The inputs or the reading asked for do not fit the frozen rule or the pinned inventory."""


# ------------------------------------------------------------------------------------------------------- reading
@dataclass
class Loop:
    run_id: str
    loop_id: str
    spec: dict
    records: list[dict]
    info: dict | None
    torn: int = 0
    abandoned: bool = False
    check: dict | None = None  # a control loop's end-of-loop sandbox check: its status and slot-seconds

    @property
    def key(self) -> tuple[str, str, int]:
        return rate_key(self.spec)

    @property
    def control(self) -> bool:
        return self.spec["proposer"].get("kind") in CONTROL_KINDS

    @property
    def check_done(self) -> bool:
        return bool(self.check and self.check.get("status") in CHECK_DONE)

    @property
    def done(self) -> bool:
        return bool(self.info and self.info.get("done"))

    @property
    def attempts(self) -> list[dict]:
        return [r for r in self.records if int(r.get("a") or 0) > 0]

    @property
    def a(self) -> int:
        return max((int(r["a"]) for r in self.records), default=0)

    @property
    def t(self) -> int:
        return max((int(r["t"]) for r in self.records if r.get("t") is not None), default=0)

    @property
    def state(self) -> str:
        if self.abandoned:
            return "abandoned"
        if self.done:
            return "truncated" if self.info.get("truncated") else "done"
        return "paused" if self.info else "in progress"  # in progress: started, no exit written yet


def rate_key(spec: dict) -> tuple[str, str, int]:
    return spec["proposer"]["kind"], spec["arm"], int(spec["n_val"])


def read_jsonl(path: Path, live: bool, names) -> tuple[list[dict], int]:
    """A JSONL file's rows cut to ``names`` (a live file's torn last line is skipped and counted)."""
    if not path.exists():
        return [], 0
    rows, torn = cg.parse_jsonl(path.read_text(encoding="utf-8"), live=live, label=str(path))
    return [keep(r, names) for r in rows], torn


def read_json(path: Path, names) -> dict | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise Refused(f"{path}: not a JSON object")
    return keep(d, names)


def read_spec(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    spec = keep(d, SPEC_FIELDS)
    p = d.get("proposer") or {}
    spec["proposer"] = {**keep(p, PROPOSER_FIELDS), "mix": (p.get("params") or {}).get("mix")}
    return spec


def check_seconds(entry: dict) -> float:
    """Slot-seconds of one refitted incumbent: the sandbox's fit and predict and the host refit's, the host predict
    from its per-row rate (the stream's row count cancels: host us/row x sandbox seconds / sandbox us/row)."""
    f = {k: float(entry.get(k) or 0.0) for k in CHECK_ENTRY_FIELDS}
    host_pred = (f["host_refit_predict_us_per_row"] * f["sandbox_predict_seconds"] / f["sandbox_predict_us_per_row"]
                 if f["sandbox_predict_us_per_row"] > 0 else 0.0)
    return f["sandbox_train_seconds"] + f["sandbox_predict_seconds"] + f["host_refit_fit_seconds"] + host_pred


def read_check(path: Path) -> dict | None:
    """A control loop's sandbox_check.json cut to its status and its incumbents' timing fields (its agreement,
    differences and the V, V', training and T means it compares are never kept)."""
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise Refused(f"{path}: not a JSON object")
    entries = [keep(e, CHECK_ENTRY_FIELDS) for e in (d.get("attempts") or []) if isinstance(e, dict)]
    return {**keep(d, CHECK_FIELDS), "slot_seconds": sum(check_seconds(e) for e in entries)}


def read_loops(raw_root: Path, run_ids: list[str], abandoned: set[str]) -> list[Loop]:
    out = []
    for run in run_ids:
        base = Path(raw_root) / "loops" / run / "loops"
        if not base.is_dir():
            raise Refused(f"--loop-run {run}: no loop records under {base}")
        for sp in sorted(base.glob("*/spec.json")):
            d = sp.parent
            recs, torn = read_jsonl(d / "proposals.jsonl", True, RECORD_FIELDS)
            if [int(r.get("a", -1)) for r in recs] != list(range(len(recs))):
                raise Refused(f"{d}: attempt indices are not 0..{len(recs) - 1}; the records are damaged")
            info = read_json(d / "loop.json", LOOP_FIELDS)
            if info is not None and info.get("loop_id") not in (None, d.name):
                raise Refused(f"{d}: loop.json names {info.get('loop_id')!r}")
            spec = read_spec(sp)
            if spec.get("failures_count_toward_K") is not False:
                raise Refused(f"{d}: failures_count_toward_K is not false, which §9.2 fixes and this projection assumes")
            out.append(Loop(run, d.name, spec, recs, info, torn, f"{run}/{d.name}" in abandoned,
                            read_check(d / "sandbox_check.json")))
    unknown = abandoned - {f"{lp.run_id}/{lp.loop_id}" for lp in out}
    if unknown:
        raise Refused(f"--abandoned names loops that are not in the runs read: {sorted(unknown)}")
    return out


def main_loop_runs(raw_root: Path) -> list[str]:
    """Every run under the raw root with a loop in the main namespace: M2's runs (pilots are namespace pilot)."""
    out = []
    for run in sorted(p for p in (Path(raw_root) / "loops").glob("*") if (p / "loops").is_dir()):
        for sp in (run / "loops").glob("*/spec.json"):
            if json.loads(sp.read_text(encoding="utf-8")).get("namespace") == MAIN:
                out.append(run.name)
                break
    return out


def m2_gate_runs(raw_root: Path, loop_runs: list[str]) -> list[str]:
    """Every Occam, fresh-seed or training-CV run under the raw root whose source runs include an M2 loop run
    (timing samples left out; the judge's runs, which share the folder, are LLM work only and are not read)."""
    out = []
    for m in sorted((Path(raw_root) / "gates").glob("*/meta.json")):
        raw = json.loads(m.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or keep(raw, GATE_META_FIELDS).get("gate") not in GATE_MACHINE:
            continue
        params = keep(raw.get("params") or {}, GATE_PARAM_FIELDS)
        if set(params.get("source_runs") or ()) & set(loop_runs) and params.get("timing_sample") is None:
            out.append(m.parent.name)
    return out


def check_runs(given: list[str], found: list[str], set_aside: list[str], what: str) -> list[str]:
    """The runs a reading reads: every one the raw root holds (given or not), so no started item looks unstarted,
    less those set aside by name (``--set-aside``, each named in a decisions entry: ``check_set_aside``)."""
    found = sorted(set(found) - set(set_aside))
    if given and set(given) != set(found):
        missing, extra = sorted(set(found) - set(given)), sorted(set(given) - set(found))
        raise Refused(f"the {what} runs given are not every M2 {what} run under the raw root: "
                      + (f"missing {missing}" if missing else "") + ("; " if missing and extra else "")
                      + (f"not M2 runs, or set aside, {extra}" if extra else ""))
    return found


def check_set_aside(set_aside: list[str], runs: list[str], decisions: str) -> None:
    """A run is set aside (a wrong-settings gate run replaced by a new one, a smoke run left in the main namespace)
    only when it is an M2 run under the raw root and a line of results/decisions.md names its exact run id, as a
    whole token, together with the words "set aside" (the approval of 2026-10-19, reading 10)."""
    unknown = sorted(set(set_aside) - set(runs))
    if unknown:
        raise Refused(f"--set-aside names runs that are not M2 runs under the raw root: {unknown}")
    unnamed = sorted(r for r in set_aside if not names_set_aside(decisions, r))
    if unnamed:
        raise Refused(f"--set-aside {unnamed}: no line of results/decisions.md names the run id together with the "
                      "words \"set aside\"; a run is set aside only by a decisions entry")


@dataclass
class GateRun:
    run_id: str
    gate: str
    machine: str
    planned: int  # the units the latest session planned
    sampled: int | None
    covered: int | None  # sampled loops done when that session planned
    units: list[dict] = field(default_factory=list)
    planned_describes: int = 0  # Occam's descriptions among the planned units (they hold no slot)
    sample_loops: list[str] = field(default_factory=list)  # the shared loop sample's loop ids
    source_runs: list[str] = field(default_factory=list)  # the loop runs its plan reads (fixed at its first session)

    @property
    def finished(self) -> int:
        return len({u["unit"] for u in self.units})

    @property
    def failed(self) -> int:
        return sum(u.get("status") == "failed" for u in self.units)

    @property
    def queued(self) -> int:
        return max(self.planned - self.finished, 0)

    @property
    def queued_slot_units(self) -> int:
        """Queued units that hold a slot: the queued units less the descriptions still to come."""
        done_d = len({u["unit"] for u in self.units if u.get("kind") == "describe"})
        return max(self.queued - max(self.planned_describes - done_d, 0), 0)

    def unit_seconds(self) -> float | None:
        """Mean slot-seconds of a finished unit that can hold a slot (Occam's descriptions hold none)."""
        xs = [float(u.get("cpu_seconds") or 0.0) for u in self.units if u.get("kind") != "describe"]
        return sum(xs) / len(xs) if xs else None

    def unit_cost(self) -> float | None:
        xs = [float(u.get("llm_cost_usd") or 0.0) for u in self.units]
        return sum(xs) / len(xs) if xs else None

    def extrapolated(self) -> float | None:
        """Sensitivity: units of the sampled loops not covered yet, at this run's units per covered loop."""
        if not self.covered or self.sampled is None:
            return None
        return self.planned / self.covered * max(self.sampled - self.covered, 0)


def occam_describes(settings: dict, last: dict) -> int:
    """Occam's planned descriptions: one per B > 0 of each sampled edit, and of the sub B too for the subsample's
    (gates.occam.plan), from the session's edit counts and the run's settings."""
    main_b = sum(int(b) > 0 for b in settings.get("main_B") or ())
    sub_b = sum(int(b) > 0 for b in settings.get("sub_B") or ())
    return int(last.get("sampled_edits") or 0) * main_b + int(last.get("subsample") or 0) * sub_b


def read_gate_runs(raw_root: Path, run_ids: list[str]) -> list[GateRun]:
    out = []
    for run in run_ids:
        d = Path(raw_root) / "gates" / run
        raw = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else None
        if not isinstance(raw, dict):
            raise Refused(f"--gate-run {run}: no meta.json under {d}")
        meta = keep(raw, GATE_META_FIELDS)
        gate = meta.get("gate")
        if gate not in GATE_MACHINE:
            raise Refused(f"--gate-run {run}: gate {gate!r} is not one of {sorted(GATE_MACHINE)}")
        params = raw.get("params") or {}
        machine = (params.get("machine") or {}).get("profile")
        if machine != GATE_MACHINE[gate]:
            raise Refused(f"--gate-run {run}: {gate} runs on {GATE_MACHINE[gate]} under the split (§7.4), not "
                          f"{machine!r}")
        sessions = raw.get("sessions") or []
        last = keep(sessions[-1], GATE_SESSION_FIELDS) if sessions else {}
        if sessions and "units" not in last:
            raise Refused(f"--gate-run {run}: its last session records no planned units")
        st = (sessions[-1].get("loop_sample_status") or {}) if sessions else {}
        units, _ = read_jsonl(d / "units.jsonl", True, UNIT_FIELDS)
        settings = params.get("settings") or {}
        out.append(GateRun(run, gate, machine, int(last.get("units") or 0), st.get("sampled"), st.get("done"), units,
                           occam_describes(settings, last) if gate == "occam" else 0,
                           [str(i) for i in ((params.get("loop_sample") or {}).get("loops") or [])],
                           [str(r) for r in keep(params, GATE_PARAM_FIELDS).get("source_runs") or []]))
    return out


def read_readings(out_root: Path) -> list[dict]:
    """The earlier readings' rule fields (their drops stay dropped)."""
    out = []
    for p in sorted(Path(out_root).glob("*/reading.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rule = d.get("rule") or {}
        out.append({"run_id": d.get("run_id"), "reading": d.get("reading"), "generated_utc": d.get("generated_utc"),
                    "dropped": list(rule.get("dropped_by_this_reading") or []), "launch": rule.get("launch"),
                    "launch_now": (d.get("act") or {}).get("launch_now")})
    return sorted(out, key=lambda r: r["generated_utc"] or "")


# ---------------------------------------------------------------------------------------------- the inventory
def block_of(spec: dict) -> Block:
    if spec.get("namespace") != MAIN:
        raise Refused(f"loop in namespace {spec.get('namespace')!r}: M2's inventory is the main namespace only")
    p = spec["proposer"]
    if p.get("kind") == "llm" and p.get("model") != LUNA_MODEL:
        raise Refused(f"loop {p.get('label')!r}: model {p.get('model')!r}; M2's LLM blocks are {LUNA_MODEL}")
    hits = [b for b in BLOCKS if p.get("kind") in b.kinds and spec.get("arm") in b.arms
            and int(spec.get("n_val") or 0) in b.n and int(spec.get("K") or 0) == b.K
            and int(spec.get("draw", -1)) in b.draws
            and (b.disclosure is None or spec.get("disclosure") == b.disclosure)
            and (b.mixes is None or (p.get("mix") or "default") in b.mixes)]
    if len(hits) != 1:
        raise Refused(f"loop {p.get('label')!r} {spec.get('arm')} n={spec.get('n_val')} K={spec.get('K')} draw "
                      f"{spec.get('draw')} {spec.get('disclosure')}: matches {len(hits)} pinned blocks, not 1")
    return hits[0]


@dataclass
class Inventory:
    by_block: dict[str, list[Loop]]
    pending: set[str] = field(default_factory=set)  # loop ids of approved replacements not started yet

    def cell_ids(self, b: Block, arm: str, n: int) -> set[str]:
        return {lp.loop_id for lp in self.by_block[b.id] if lp.spec["arm"] == arm and int(lp.spec["n_val"]) == n}

    def unstarted(self, b: Block, arm: str, n: int) -> int:
        """Loops of the cell still to start: its planned loops less its loop ids, plus each approved replacement not
        started yet (its cell is one loop still to run, not the abandoned loop's closed slot)."""
        ids = self.cell_ids(b, arm, n)
        return b.per_cell() - len(ids) + len(ids & self.pending)

    def state(self, b: Block) -> str:
        loops = self.by_block[b.id]
        if not loops:
            return "not started"
        live = {lp.loop_id for lp in loops if not lp.abandoned}
        closed = {lp.loop_id for lp in loops if lp.done and not lp.abandoned} | \
            {lp.loop_id for lp in loops if lp.abandoned and lp.loop_id not in live and lp.loop_id not in self.pending}
        return "finished" if len(closed) >= b.loops else "started"


def pending_replacements(loops: list[Loop], replacements: set[str]) -> set[str]:
    """The loop ids of the approved replacements (``<run_id>/<loop_id>``, a new run id for an abandoned loop's cell)
    that have not started: no loop with that id is live in any run read."""
    live = {lp.loop_id for lp in loops if not lp.abandoned}
    out = set()
    for tok in sorted(replacements):
        run, _, lid = tok.partition("/")
        old = [lp for lp in loops if lp.abandoned and lp.loop_id == lid]
        if not run or not old:
            raise Refused(f"--replacement {tok}: no abandoned loop {lid!r} (pass it with --abandoned) for it to replace")
        if any(lp.run_id == run for lp in old):
            raise Refused(f"--replacement {tok}: a replacement runs under a new run id (§9.1)")
        if lid not in live:
            out.add(lid)
    return out


def inventory(loops: list[Loop], replacements: set[str] = frozenset()) -> Inventory:
    by: dict[str, list[Loop]] = {b.id: [] for b in BLOCKS}
    for lp in loops:
        if lp.spec.get("machine") != H285:
            raise Refused(f"{lp.run_id}/{lp.loop_id}: machine {lp.spec.get('machine')!r}; M2's loops run on the "
                          f"285H ({H285})")
        by[block_of(lp.spec).id].append(lp)
    inv = Inventory(by, pending_replacements(loops, set(replacements)))
    for b in BLOCKS:
        for arm in b.arms:
            for n in b.n:
                if inv.unstarted(b, arm, n) < 0:
                    raise Refused(f"block {b.id}: {len(inv.cell_ids(b, arm, n))} loops at {arm}, n = {n:,}, "
                                  f"against {b.per_cell()} planned")
        live = Counter(lp.loop_id for lp in by[b.id] if not lp.abandoned)
        twice = sorted(i for i, c in live.items() if c > 1)
        if twice:
            raise Refused(f"block {b.id}: loops present twice and not abandoned: {twice}")
    return inv


# --------------------------------------------------------------------------------------------- rates and work
@dataclass
class Rate:
    attempts: int
    valid: int
    slot_seconds: float
    cost_usd: float

    @property
    def per_attempt(self) -> float:
        return self.slot_seconds / self.attempts

    @property
    def valid_share(self) -> float:
        return self.valid / self.attempts

    @property
    def cost_per_attempt(self) -> float:
        return self.cost_usd / self.attempts


def rates(loops: list[Loop]) -> dict[tuple, Rate]:
    acc: dict[tuple, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for lp in loops:
        for r in lp.attempts:
            x = acc[lp.key]
            x[0] += 1
            x[1] += r.get("status") == "valid"
            x[2] += float(r.get("cpu_seconds") or 0.0)
            x[3] += float(r.get("llm_cost_usd") or 0.0)
    return {k: Rate(int(v[0]), int(v[1]), v[2], v[3]) for k, v in acc.items()}


def check_rates(loops: list[Loop]) -> dict[tuple, tuple[int, float]]:
    """Per key: (complete end-of-loop sandbox checks, their slot-seconds) of M2's control loops."""
    acc: dict[tuple, list[float]] = defaultdict(lambda: [0, 0.0])
    for lp in loops:
        if lp.control and lp.check and lp.check.get("status") == "complete":
            acc[lp.key][0] += 1
            acc[lp.key][1] += float(lp.check.get("slot_seconds") or 0.0)
    return {k: (int(v[0]), v[1]) for k, v in acc.items()}


def check_rate_for(key: tuple, cr: dict[tuple, tuple[int, float]]) -> tuple[float | None, str | None]:
    """Mean slot-seconds per check of a key, and where it came from: its own checks, else its stand-in's (scaled
    where pinned; None until the scale's keys are measured too)."""
    def mean(k):
        return cr[k][1] / cr[k][0] if k in cr and cr[k][0] > 0 else None
    if mean(key) is not None:
        return mean(key), key_text(key)
    src, scale = CHECK_FALLBACK.get(key, (None, None))
    if src is None or mean(src) is None:
        return None, None
    if scale is None:
        return mean(src), key_text(src)
    num, den = (mean(k) for k in scale)
    if num is None or den is None or den <= 0:
        return None, None
    return mean(src) * num / den, f"{key_text(src)} x {key_text(scale[0])} / {key_text(scale[1])}"


def key_text(k) -> str:
    return "/".join(map(str, k))


def rate_for(key: tuple, rr: dict[tuple, Rate]) -> tuple[Rate | None, str | None]:
    """A key's rate and where it came from: its own attempts, else its pinned stand-in (scaled where pinned)."""
    if key in rr:
        return rr[key], key_text(key)
    src, scale = RATE_FALLBACK.get(key, (None, None))
    if src is None or src not in rr:
        return None, None
    r = rr[src]
    if scale is None:
        return r, key_text(src)
    num, den = (rr.get(k) for k in scale)
    if num is None or den is None or den.per_attempt <= 0:
        return None, None
    ratio = num.per_attempt / den.per_attempt
    return (Rate(r.attempts, r.valid, r.slot_seconds * ratio, r.cost_usd),
            f"{key_text(src)} x {key_text(scale[0])} / {key_text(scale[1])}")


def attempts_left(K: int, cap: int, a: int, t: int, r: Rate | None) -> float | None:
    """Expected attempts a loop still needs: valid proposals left over the valid share, at most the attempts left to its
    cap (failures do not count toward K, §9.2). None when the rate is unmeasured and attempts remain."""
    room = max(cap - a, 0)
    need = max(K - t, 0)
    if room == 0 or need == 0:
        return 0.0
    if r is None:
        return None
    v = r.valid_share
    return float(room) if v <= 0 else min(float(room), need / v)


def block_work(b: Block, inv: Inventory, rr: dict[tuple, Rate]) -> list[dict]:
    """Per (arm, n): loops left, expected attempts left, the rate used and the slot-seconds and list cost they need;
    for a control block also its end-of-loop sandbox checks still to run (one per control loop, §5.9: every loop not
    yet done, and every done loop whose check is not complete or skipped), at the key's mean seconds per check.
    ``slot_hours`` is None, and ``missing`` names what, when work is left and its rate is unmeasured."""
    out = []
    kind = b.kinds[0]
    loops = [lp for v in inv.by_block.values() for lp in v]
    cr = check_rates(loops)
    for arm in b.arms:
        for n in b.n:
            key = (kind, arm, n)
            r, src = rate_for(key, rr)
            cell = [lp for lp in inv.by_block[b.id] if lp.spec["arm"] == arm and int(lp.spec["n_val"]) == n
                    and not lp.abandoned]
            live = [lp for lp in cell if not lp.done]
            un = inv.unstarted(b, arm, n)
            parts = [attempts_left(int(lp.spec.get("K") or b.K), int(lp.spec.get("max_attempts") or b.max_attempts),
                                   lp.a, lp.t, r) for lp in live]
            parts += [attempts_left(b.K, b.max_attempts, 0, 0, r)] * un
            known = None not in parts
            att = sum(parts) if known else None
            att_h = (att * r.per_attempt / 3600 if r else 0.0) if known else None
            checks = (len(live) + un + sum(not lp.check_done for lp in cell if lp.done)) if kind in CONTROL_KINDS \
                else 0
            per_check, check_src = check_rate_for(key, cr) if checks else (None, None)
            check_h = 0.0 if checks == 0 else (checks * per_check / 3600 if per_check is not None else None)
            missing = [w for w, h in (("attempts", att_h), ("checks", check_h)) if h is None]
            out.append({"arm": arm, "n": n, "key": list(key), "rate_from": src,
                        "loops_left": len(live) + un, "running_or_paused": len(live), "not_started": un,
                        "attempts_left": att,
                        "slot_seconds_per_attempt": r.per_attempt if r else None,
                        "valid_share": r.valid_share if r else None,
                        "attempt_slot_hours": att_h, "checks_left": checks, "slot_seconds_per_check": per_check,
                        "check_rate_from": check_src, "check_slot_hours": check_h, "missing": missing,
                        "slot_hours": None if missing else att_h + check_h,
                        "llm_cost_usd": (att * r.cost_per_attempt if r else 0.0) if known else None})
    return out


def gate_work(runs: list[GateRun], done: set[tuple[str, str]]) -> list[dict]:
    """Per gate run: its queued units and their slot-hours. A plan made when fewer of the sampled loops were done, in
    the run's own source runs, than are done there now is stale (its newer loops' units are not queued yet):
    ``stale`` is set and the run is not costed. ``done``: (run id, loop id) of the done loops."""
    pooled: dict[str, list[float]] = defaultdict(list)
    for g in runs:
        pooled[g.gate] += [float(u.get("cpu_seconds") or 0.0) for u in g.units if u.get("kind") != "describe"]
    out = []
    for g in runs:
        sec, src = g.unit_seconds(), "this run"
        if sec is None and pooled[g.gate]:
            sec, src = sum(pooled[g.gate]) / len(pooled[g.gate]), f"every {g.gate} run read"
        mine = {lid for run, lid in done if run in g.source_runs}
        done_now = len(set(g.sample_loops) & mine) if g.sample_loops else None
        stale = done_now is not None and done_now > int(g.covered or 0)
        q = g.queued_slot_units
        ext = g.extrapolated()
        cost = g.unit_cost()
        hours = None if stale else (q * sec / 3600 if sec is not None else (0.0 if q == 0 else None))
        out.append({"run_id": g.run_id, "gate": g.gate, "machine": g.machine, "source_runs": list(g.source_runs),
                    "planned": g.planned,
                    "finished": g.finished, "failed": g.failed, "queued": g.queued, "queued_holding_a_slot": q,
                    "sampled_loops": g.sampled, "covered_loops": g.covered, "sampled_loops_done_now": done_now,
                    "stale": stale, "slot_seconds_per_unit": sec, "rate_from": src if sec is not None else None,
                    "slot_hours": hours, "extrapolated_units": ext,
                    "extrapolated_slot_hours": (ext * sec / 3600) if (ext is not None and sec is not None) else None,
                    "llm_cost_usd": g.queued * cost if cost is not None else (0.0 if g.queued == 0 else None)})
    return out


# --------------------------------------------------------------------------------------------- the projection
def hours_left(now: datetime) -> float:
    return max((WINDOW_END - max(now, WINDOW_START)).total_seconds() / 3600, 0.0)


def capacity_hours(machine: str, now: datetime) -> float:
    """Usable slot-hours left in the window: compute_g1's capacity at the plan's utilisation."""
    return cg.capacity_eq([(SLOTS[machine], 1.0)], hours_left(now)) * UTILISATION


def machine_multiple(need: float | None, cap: float) -> float | None:
    if need is None:
        return None
    if cap <= 0:
        return 0.0 if need <= 0 else math.inf
    return cg.multiple(need, cap)


@dataclass
class Projection:
    multiple: float | None  # the 285H's: the trigger's figure; None when incomplete
    need_hours: float | None
    capacity_hours: float
    incomplete: list[str]
    parts: dict
    n100: dict
    sensitivity: dict

    def brief(self) -> dict:
        return {"multiple": self.multiple, "need_slot_hours": self.need_hours,
                "capacity_slot_hours": self.capacity_hours, "incomplete": self.incomplete}


def gate_gap(g: dict) -> str:
    if g["stale"]:
        return (f"gate run {g['run_id']} planned its units when {g['covered_loops']} sampled loops were done, and "
                f"{g['sampled_loops_done_now']} are done now: a session of it plans the newer loops' units")
    return f"gate run {g['run_id']}: no finished unit to cost {g['queued_holding_a_slot']} queued units"


def project(inv: Inventory, rr: dict[tuple, Rate], gates: list[dict], now: datetime,
            dropped: frozenset[str]) -> Projection:
    parts, missing, need = {}, defaultdict(list), 0.0
    for b in BLOCKS:
        if b.id in dropped:
            continue
        w = block_work(b, inv, rr)
        parts[b.id] = w
        for c in w:
            if c["slot_hours"] is None:
                for what in c["missing"]:
                    left = c["loops_left"] if what == "attempts" else c["checks_left"]
                    missing[(key_text(c["key"]), what)].append((b.id, left))
            else:
                need += c["slot_hours"]
    incomplete = [(f"no M2 attempt yet at {k} for {sum(n for _, n in v)} loops left" if what == "attempts" else
                   f"no complete M2 sandbox check yet at {k} for {sum(n for _, n in v)} checks left")
                  + f" ({', '.join(b for b, _ in v)})" for (k, what), v in missing.items()]
    for g in gates:
        if g["machine"] != H285:
            continue
        if g["slot_hours"] is None:
            incomplete.append(gate_gap(g))
        else:
            need += g["slot_hours"]
    # every finished F1-grid loop's run is the source of an Occam run (the approval of 2026-10-19, reading 5): else
    # its edits' reproductions are planned nowhere and the 285H's need is understated
    f1_runs = {lp.run_id for lp in inv.by_block["f1-grid"] if lp.done and not lp.abandoned}
    occam_sources = {r for g in gates if g["gate"] == "occam" for r in g["source_runs"]}
    unread = sorted(f1_runs - occam_sources)
    if unread:
        incomplete.append(f"finished F1-grid loops in runs no Occam run takes as a source: {', '.join(unread)} (an "
                          "Occam run on them plans their reproductions)")
    cap = capacity_hours(H285, now)
    mult = None if incomplete else machine_multiple(need, cap)
    n_gates = [g for g in gates if g["machine"] == N100]
    n_inc = [gate_gap(g) for g in n_gates if g["slot_hours"] is None]
    n_need = None if (n_inc or not n_gates) else sum(g["slot_hours"] for g in n_gates)
    n_cap = capacity_hours(N100, now)
    n100 = {"need_slot_hours": n_need, "capacity_slot_hours": n_cap, "multiple": machine_multiple(n_need, n_cap),
            "incomplete": n_inc, "runs": [g["run_id"] for g in n_gates], "read": bool(n_gates)}
    ext = {}
    for m, base in ((H285, None if incomplete else need), (N100, n_need)):
        extra = [g["extrapolated_slot_hours"] for g in gates if g["machine"] == m]
        if base is None or any(x is None for x in extra) or not extra:
            ext[m] = None
        else:
            ext[m] = machine_multiple(base + sum(extra), capacity_hours(m, now))
    return Projection(mult, None if incomplete else need, cap, incomplete, parts, n100,
                      {"with_extrapolated_gate_units": ext})


# ---------------------------------------------------------------------------------------------- the rule itself
def check_order(reading: str, states: dict[str, str], dropped_before: set[str]) -> str | None:
    """The block a deciding reading is for (None for the baseline), after checking the launch order: every earlier
    run-last block has started, finished or been dropped, and this one has neither started nor been dropped."""
    if reading not in READINGS:
        raise Refused(f"--reading {reading!r}: one of {', '.join(READINGS)}")
    if reading == BASELINE:
        return None
    target = reading[len("before-"):]
    i = LAUNCH_ORDER.index(target)
    for prev in LAUNCH_ORDER[:i]:
        if states[prev] == "not started" and prev not in dropped_before:
            raise Refused(f"the run-last blocks launch in the order {', '.join(LAUNCH_ORDER)}: {prev} has neither "
                          f"launched nor been dropped, so its reading comes first")
    if target in dropped_before:
        nxt = [b for b in LAUNCH_ORDER[i + 1:] if b not in dropped_before and states[b] == "not started"]
        raise Refused(f"{target} was dropped by an earlier reading and nothing dropped is restored; "
                      + (f"the next block in the launch order is {nxt[0]}" if nxt else "no run-last block is left"))
    if states[target] != "not started":
        raise Refused(f"{target} has already {states[target]}: its reading comes just before it launches")
    return target


def apply_rule(reading: str, states: dict[str, str], dropped_before: set[str], projector) -> dict:
    """§9.7's rule. ``states``: each block's 'not started', 'started' or 'finished'; ``projector(dropped)``: a
    Projection with those items left out. The baseline decides nothing: its projection is reported, no item is
    dropped and nothing is launched by it."""
    target = check_order(reading, states, dropped_before)
    dropped = set(dropped_before)
    p0 = projector(frozenset(dropped))
    out = {"reading": reading, "deciding": target is not None, "block": target,
           "dropped_before": sorted(dropped_before, key=DROP_ORDER.index), "projection_before": p0.brief(),
           "steps": [], "dropped_by_this_reading": [], "projection_after": p0.brief(), "exceeded": None,
           "launch": None, "stop_and_ask": []}
    if target is None:
        return out
    if p0.multiple is None:
        out["stop_and_ask"].append("the projection is incomplete (" + "; ".join(p0.incomplete) + "), so the rule is "
                                   "not applied and nothing is dropped or launched on it")
        return out
    out["exceeded"] = p0.multiple > EXCEEDED_ABOVE
    p = p0
    if out["exceeded"]:
        for item in DROP_ORDER:
            if p.multiple <= EXCEEDED_ABOVE:
                break
            if item in dropped:
                out["steps"].append({"item": item, "action": "dropped earlier", "multiple_after": None})
                continue
            if states[item] != "not started":
                out["steps"].append({"item": item, "action": f"skipped: {states[item]}", "multiple_after": None})
                continue
            dropped.add(item)
            p = projector(frozenset(dropped))
            out["steps"].append({"item": item, "action": "dropped", "multiple_after": p.multiple})
            out["dropped_by_this_reading"].append(item)
        if p.multiple > EXCEEDED_ABOVE:
            out["stop_and_ask"].append(f"the projection is still {p.multiple:.3f} after every item the rule may "
                                       "drop: Claude stops and asks rather than extending anything (§9.7)")
    out["projection_after"] = p.brief()
    out["launch"] = target not in dropped
    return out


# ---------------------------------------------------------------------------------------------- progress and spend
def loop_row(lp: Loop) -> dict:
    att = lp.attempts
    return {"run_id": lp.run_id, "loop_id": lp.loop_id, "state": lp.state,
            "exit_reason": (lp.info or {}).get("exit_reason"), "K": lp.spec.get("K"),
            "K_reached": (lp.info or {}).get("K_reached"), "attempts": len(att),
            "valid": sum(r.get("status") == "valid" for r in att),
            "failure_kinds": dict(sorted(Counter(f"{r.get('failure_stage')}/{r.get('failure_kind')}" for r in att
                                                 if r.get("status") == "failed").items())),
            "slot_hours": sum(float(r.get("cpu_seconds") or 0.0) for r in lp.records) / 3600,
            "llm_cost_usd": sum(float(r.get("llm_cost_usd") or 0.0) for r in lp.records),
            **{k: sum(int(r.get(k) or 0) for r in att) for k in TOKEN_FIELDS},
            "models_returned": sorted({r["model_returned"] for r in att if r.get("model_returned")}),
            "torn_last_line": lp.torn}


def block_progress(inv: Inventory) -> list[dict]:
    out = []
    for b in BLOCKS:
        loops = inv.by_block[b.id]
        rows = [loop_row(lp) for lp in loops]
        states = Counter(r["state"] for r in rows)
        fk: Counter = Counter()
        for r in rows:
            fk.update(r["failure_kinds"])
        out.append({"block": b.id, "description": b.label, "role": b.role, "state": inv.state(b), "planned": b.loops,
                    "not_started": sum(inv.unstarted(b, a, n) for a in b.arms for n in b.n),
                    "in_progress": states["in progress"], "paused": states["paused"], "done": states["done"],
                    "truncated": states["truncated"], "abandoned": states["abandoned"],
                    "exit_reasons": dict(sorted(Counter(r["exit_reason"] for r in rows if r["exit_reason"]).items())),
                    "attempts": sum(r["attempts"] for r in rows), "valid": sum(r["valid"] for r in rows),
                    "failed": sum(fk.values()), "failure_kinds": dict(sorted(fk.items())),
                    "slot_hours": sum(r["slot_hours"] for r in rows),
                    "llm_cost_usd": sum(r["llm_cost_usd"] for r in rows),
                    **{k: sum(r[k] for r in rows) for k in TOKEN_FIELDS}})
    return out


def utc(text: str) -> datetime:
    t = datetime.fromisoformat(text)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def realised_utilisation(loops: list[Loop], gate_runs: list[GateRun], now: datetime) -> dict:
    """Descriptive: slot-seconds committed in M2 on the 285H (its loops' attempts and Occam's units) over its
    slot-seconds since M2's first committed attempt."""
    ts = [utc(r["committed_utc"]) for lp in loops for r in lp.attempts if r.get("committed_utc")]
    used = sum(float(r.get("cpu_seconds") or 0.0) for lp in loops for r in lp.attempts)
    used += sum(float(u.get("cpu_seconds") or 0.0) for g in gate_runs if g.machine == H285 for u in g.units)
    if not ts:
        return {"since_utc": None, "share": None}
    wall = (now - min(ts)).total_seconds()
    return {"since_utc": min(ts).isoformat(), "share": used / (SLOTS[H285] * wall) if wall > 0 else None}


def spend(costs_csv: Path, approved: float, projected: float | None) -> dict:
    total, m2 = llm.spent_usd(costs_csv), llm.spent_usd(costs_csv, "M2")
    cap = budget.MILESTONE_CAPS["M2"]
    ask, notes = [], []
    if total > approved:
        ask.append(f"recorded spend ${total:.3f} is above the approved ${approved:.2f}: stop and ask")
    if projected is not None:
        if total + projected > approved:
            notes.append(f"recorded ${total:.3f} plus the projected remaining M2 LLM spend ${projected:.3f} passes the "
                         f"approved ${approved:.2f}: no run that could pass it starts before the researcher approves "
                         "another piece (CLAUDE.md)")
        if m2 + projected > cap:
            ask.append(f"M2's recorded ${m2:.3f} plus the projected ${projected:.3f} passes M2's cap ${cap:.0f}: stop "
                       "and ask")
        if total + projected > MVP_CAP_USD:
            ask.append(f"M2's part only: recorded ${total:.3f} plus the projected remaining M2 ${projected:.3f} passes "
                       f"the MVP's ${MVP_CAP_USD:.0f} (this leaves out M3, the judge and the tagger, so it is not the "
                       "K6 check): stop and ask")
    return {"recorded_usd": total, "recorded_m2_usd": m2, "approved_usd": approved, "m2_cap_usd": cap,
            "mvp_cap_usd": MVP_CAP_USD, "projected_remaining_m2_llm_usd": projected, "stop_and_ask": ask,
            "notes": notes}


def projected_llm_usd(p: Projection, gates: list[dict]) -> float | None:
    xs = [c["llm_cost_usd"] for w in p.parts.values() for c in w] + [g["llm_cost_usd"] for g in gates
                                                                    if g["machine"] == H285]
    return None if any(x is None for x in xs) else sum(xs)


# --------------------------------------------------------------------------------------------------------- outputs
LEFT_TO_RESEARCHER = (
    "a projection still above 1 after every item the rule may drop (Claude stops and asks rather than extending "
    "anything, §9.7), or an incomplete projection",
    "the N100's multiple: no item in the drop order is N100 work, so it never drives a drop",
    "spend against the approved pieces, M2's $320 cap and the MVP's $500 (by dollars no descoping step applies, §9.7; "
    "the $500 line here is M2's part only, not the K6 check)",
    "abandoned loops and replacements (§9.1), which this script takes only as --abandoned and --replacement, each "
    "named in a decisions entry",
    "the K = 300 block's inspection after its first 4 loops (§5.8), which can only stop and ask",
)
# the two conditional items are held until the reading before K = 300 and launch with K = 300 only if that reading
# leaves them undropped (the researcher's approval of 2026-10-19, reading 7b)
HELD_UNTIL_K300 = ("c5-f0f3", "c3-random-n2k-20k")
TOKEN_CHARS = "A-Za-z0-9._/-"


def names(text: str, token: str) -> bool:
    """``text`` names ``token`` as a whole token: no run-id or loop-id character on either side, except that a full
    stop ending a sentence (one not followed by such a character) closes the token."""
    return re.search(rf"(?<![{TOKEN_CHARS}]){re.escape(token)}(?![A-Za-z0-9_/-])(?!\.[{TOKEN_CHARS}])",
                     text) is not None


def names_set_aside(decisions: str, run: str) -> bool:
    """A decisions line names the run id as a whole token together with the words "set aside"."""
    return any(names(line, run) and re.search(r"\bset\s+aside\b", line, re.IGNORECASE)
               for line in decisions.splitlines())


def record_flags(earlier: list[dict], decisions: str, inv: Inventory, dropped_before) -> list[str]:
    """The stop-and-ask items that need no projection: an earlier drop no decisions entry names (the reading's run id as
    a whole token, #109's P3), and a dropped item that has loops (``--progress`` prints them too)."""
    out = []
    for r in earlier:
        if r["dropped"] and not names(decisions, r["run_id"]):
            out.append(f"reading {r['run_id']} dropped {', '.join(r['dropped'])} and results/decisions.md does not "
                       "name it: each drop gets a decisions entry first (§9.7), so stop and ask")
    for item in sorted(dropped_before, key=DROP_ORDER.index):
        if inv.state(BLOCK[item]) != "not started":
            out.append(f"{item} was dropped and has loops: nothing dropped is restored (§9.7), so stop and ask")
    return out


def flags_for(rule: dict, p: Projection, earlier: list[dict], decisions: str, git: dict, inv: Inventory,
              baselines: int, section_97: str | None) -> list[str]:
    out = list(rule["stop_and_ask"])
    if section_97 != SECTION_97_SHA256:
        out.append("PREREG §9.7 is not the frozen text this script pins (its sha256 differs), so the rule here may be "
                   "out of date: stop and ask")
    if p.n100["multiple"] is not None and p.n100["multiple"] > EXCEEDED_ABOVE:
        out.append(f"the N100's multiple is {p.n100['multiple']:.3f}: no item the rule drops is N100 work, so stop "
                   "and ask")
    if p.n100["incomplete"]:
        out.append("the N100's projection is incomplete (" + "; ".join(p.n100["incomplete"]) + "): stop and ask")
    out += record_flags(earlier, decisions, inv, rule["dropped_before"])
    # held items may start only after a reading before K = 300 said to launch, its hold (if any) answered in decisions
    k300_read = any(r["reading"] == "before-k300" and r["launch"] is True
                    and (r["launch_now"] is True or names(decisions, r["run_id"])) for r in earlier)
    for item in HELD_UNTIL_K300:
        if inv.state(BLOCK[item]) != "not started" and not k300_read:
            out.append(f"{item} has loops before the reading before K = 300: it is held until that reading and "
                       "launches with K = 300 only if the reading leaves it undropped (the researcher's decision of "
                       "2026-10-19), so stop and ask")
    for b in LAUNCH_ORDER:  # a launch held by stop-and-ask counts once a decisions entry names that reading
        ok = [r for r in earlier if r["reading"] == f"before-{b}" and r["launch"] is True
              and (r["launch_now"] is True or names(decisions, r["run_id"]))]
        if inv.state(BLOCK[b]) != "not started" and not ok:
            out.append(f"{b} has loops but no earlier reading before it said to launch it, with nothing held or the "
                       "hold answered in results/decisions.md (§9.7 reads the trigger just before each run-last "
                       "block launches): stop and ask")
    specs = [lp.spec for v in inv.by_block.values() for lp in v]
    off = sum(lp.get("machine_time_factor") != GRID_FACTOR for lp in specs)
    if off:
        out.append(f"{off} loops ran at a factor other than the grid's {GRID_FACTOR}: stop and ask")
    unreg = sum(not (isinstance(lp.get("prereg_version"), str) and len(lp["prereg_version"]) >= 12
                     and PREREG_VERSION.startswith(lp["prereg_version"])) for lp in specs)
    if unreg:
        out.append(f"{unreg} loops do not record the frozen PREREG version: stop and ask")
    if git.get("git_dirty_tracked") is not False or git.get("git_untracked_code") is not False:
        out.append("the tree was not clean (or its state unknown), so this reading may not be the committed script's: "
                   "stop and ask before acting on it")
    if rule["deciding"] and not baselines:
        out.append("no baseline reading was found under the output root: §9.7 reads one before M2")
    started = sum(len(v) for v in inv.by_block.values())
    if not rule["deciding"] and started:
        out.append(f"this baseline was read after M2 started ({started} loops have records): §9.7 reads it before M2")
    return out


def fmt(x: float | None, d: int = 3) -> str:
    if x is None:
        return "—"
    return "inf" if math.isinf(x) else f"{x:,.{d}f}"


def say_reading(s: dict) -> list[str]:
    r = s["rule"]
    p = r["projection_before"]
    lines = []
    if not r["deciding"]:
        lines.append("- **This is the baseline reading, before M2. It decides nothing:** no item is dropped and nothing "
                     "is launched by it (§9.7).")
    else:
        lines.append(f"- **This is the deciding reading before `{r['block']}` launches** (§9.7; the launch order is "
                     f"{', '.join(f'`{b}`' for b in LAUNCH_ORDER)}).")
    if p["multiple"] is None:
        lines.append("- The 285H's projection is **incomplete**: " + "; ".join(p["incomplete"]) + ".")
        if not r["deciding"]:
            lines.append("- Before M2 no M2 rate exists yet, so a baseline's projection is incomplete by construction: "
                         "it records the inventory, the window and spend. The planning multiples are in "
                         "`results/m2-scope/m2-scope-20261015`.")
    else:
        lines.append(f"- The 285H needs {fmt(p['need_slot_hours'], 1)} slot-hours for M2's work not yet done and not "
                     f"dropped, against {fmt(p['capacity_slot_hours'], 1)} usable slot-hours left in the window "
                     f"({fmt(s['window']['hours_left'], 1)} h to {WINDOW_END:%Y-%m-%d %H:%M} UTC, {SLOTS[H285]} slots, at "
                     f"utilisation {UTILISATION}). **The projection is {fmt(p['multiple'])}**"
                     + ("" if not r["deciding"] else
                        (", above 1, so the reading is exceeded." if r["exceeded"] else ", at most 1, so the reading "
                         "is not exceeded.")))
    if r["deciding"] and r["exceeded"]:
        for st in r["steps"]:
            tail = f" (projection after: {fmt(st['multiple_after'])})" if st["action"] == "dropped" else ""
            lines.append(f"  - `{st['item']}`: {st['action']}{tail}")
    if r["deciding"] and r["launch"] is not None:
        if r["dropped_by_this_reading"]:
            lines.append("- **On this projection the frozen rule drops "
                         + ", ".join(f"`{i}`" for i in r["dropped_by_this_reading"])
                         + ".** Each drop gets its own entry in `results/decisions.md` before anything launches, "
                         "and nothing dropped is restored (§9.7). The projection's arithmetic is set out below.")
        if r["launch"]:
            held = " **Not yet:** the stop-and-ask items below come first." if s["stop_and_ask"] else ""
            lines.append(f"- **So: launch `{r['block']}`.**{held}")
        else:  # the drops are final at once: nothing is held
            lines.append(f"- **So: `{r['block']}` is dropped and does not launch.**")
    for item, what in (s.get("held_until_k300") or {}).items():
        lines.append(f"- `{item}` (held until this reading, the researcher's decision of 2026-10-19): {what}.")
    still_held = [i for i in HELD_UNTIL_K300 if i not in r["dropped_before"] and i not in r["dropped_by_this_reading"]]
    if r["deciding"] and r["block"] != "k300" and still_held:
        lines.append(f"- {' and '.join(f'`{i}`' for i in still_held)} stay held until the reading before K = 300, and "
                     "launch with K = 300 only if that reading leaves them undropped (the researcher's decision of "
                     "2026-10-19).")
    return lines


def render(s: dict) -> str:
    L = [f"# M2 progress: {s['run_id']}", "",
         f"Generated by `{SCRIPT}`; do not edit by hand. A reading of PREREG §9.7's descoping trigger (PREREG frozen "
         f"2026-10-18, sha256 `{PREREG_VERSION[:12]}…`). **It reads compute fields only** (slot-seconds, attempts, "
         "failure kinds, loop states, costs, tokens and the gate runners' queued units) and never reads or prints V, "
         "V′, T, a label, a gate score or an estimand.", "",
         f"Read at {s['generated_utc']}. Loop runs: {', '.join(s['inputs']['loop_runs']) or 'none'}. Gate runs: "
         f"{', '.join(s['inputs']['gate_runs']) or 'none'}."]
    inp = s["inputs"]
    sa = inp["set_aside"]
    if sa["runs"]:
        L += ["", f"Set aside (each named with \"set aside\" in results/decisions.md): {', '.join(sa['runs'])}; gate "
                  f"runs removed with them: {', '.join(sa['gate_runs_removed_with_them']) or 'none'}."]
    if inp["abandoned"] or inp["replacements"]:
        L += ["", f"Abandoned loops: {', '.join(inp['abandoned']) or 'none'}. Replacements: "
                  f"{', '.join(inp['replacements']) or 'none'} (not started yet: "
                  f"{', '.join(inp['replacements_not_started']) or 'none'})."]
    L += ["", "## What this reading says", ""]
    L += say_reading(s)
    L += ["", "## Stop and ask", ""]
    L += [f"- {f}" for f in s["stop_and_ask"]] or ["- None."]
    L += ["", "## Left to the researcher (the rule does not decide these)", ""]
    L += [f"- {x}" for x in LEFT_TO_RESEARCHER]
    L += ["", "## Progress by block", "",
          "| block | role | state | planned | not started | in progress | paused | done | truncated | abandoned | "
          "attempts | failed | slot-hours | LLM $ |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in s["progress"]:
        L.append(f"| `{b['block']}` | {b['role']} | {b['state']} | {b['planned']} | {b['not_started']} | {b['in_progress']} "
                 f"| {b['paused']} | {b['done']} | {b['truncated']} | {b['abandoned']} | {b['attempts']:,} | "
                 f"{b['failed']:,} | {b['slot_hours']:,.1f} | {b['llm_cost_usd']:.3f} |")
    L += ["", "## The projection, part by part (the 285H, before this reading's drops)", "",
          "| block | arm | n | loops left | attempts left | slot-s per attempt | valid share | rate from | checks left "
          "| slot-s per check | check rate from | slot-hours |",
          "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---:|"]
    for bid, cells in s["projection"]["parts"].items():
        for c in cells:
            if c["loops_left"] == 0 and c["checks_left"] == 0:
                continue
            src = c["rate_from"] or ("unmeasured" if c["loops_left"] else "—")
            csrc = c["check_rate_from"] or ("unmeasured" if c["checks_left"] else "—")
            L.append(f"| `{bid}` | {c['arm']} | {c['n']:,} | {c['loops_left']} | {fmt(c['attempts_left'], 0)} | "
                     f"{fmt(c['slot_seconds_per_attempt'], 1)} | {fmt(c['valid_share'])} | {src} | "
                     f"{c['checks_left']} | {fmt(c['slot_seconds_per_check'], 1)} | {csrc} | "
                     f"{fmt(c['slot_hours'], 1)} |")
    L += ["", "| gate run | gate | machine | planned | finished | failed | queued | slot-s per unit | slot-hours "
          "| extrapolated units (sensitivity) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in s["gates"]:
        L.append(f"| {g['run_id']} | {g['gate']} | {MACHINE_LABEL[g['machine']]} | {g['planned']:,} | "
                 f"{g['finished']:,} | {g['failed']:,} | {g['queued']:,} | {fmt(g['slot_seconds_per_unit'], 1)} | "
                 f"{fmt(g['slot_hours'], 1)} | {fmt(g['extrapolated_units'], 0)} |")
    if not s["gates"]:
        L.append("| none | | | | | | | | | |")
    n1 = s["projection"]["n100"]
    sens = s["projection"]["sensitivity"]["with_extrapolated_gate_units"]
    n100_line = (f"{fmt(n1['need_slot_hours'], 1)} slot-hours of queued units against "
                 f"{fmt(n1['capacity_slot_hours'], 1)} usable ({SLOTS[N100]} slots, utilisation {UTILISATION}): multiple "
                 f"{fmt(n1['multiple'])}" if n1["read"] else
                 "not read: no fresh-seed or training-CV run is under this raw root (they run on the N100)")
    L += ["", f"- **The N100** (fresh-seed replay and training CV): {n100_line}. It decides nothing here (no drop "
          "item is N100 work).",
          f"- **Sensitivity, decides nothing:** with the units of sampled loops not yet covered by a gate plan "
          f"extrapolated at each run's units per covered loop, the 285H's multiple would be {fmt(sens[H285])} and "
          f"the N100's {fmt(sens[N100])}.",
          f"- **Descriptive, decides nothing:** the 285H's realised share of its {SLOTS[H285]} slots since M2's first "
          f"committed attempt ({s['realised_utilisation']['since_utc'] or 'none yet'}) is "
          f"{fmt(s['realised_utilisation']['share'])}, against the plan's {UTILISATION}."]
    sp = s["spend"]
    L += ["", "## Spend (`results/costs.csv`; it never drops anything)", "",
          f"- Recorded: ${sp['recorded_usd']:.3f} in all, M2 ${sp['recorded_m2_usd']:.3f}; approved in all "
          f"${sp['approved_usd']:.2f}; M2's cap ${sp['m2_cap_usd']:.0f}; the MVP's ${sp['mvp_cap_usd']:.0f}, against "
          "which this reading sets M2's part only (it leaves out M3, the judge and the tagger, so it is not the K6 "
          "check).",
          f"- Projected remaining M2 LLM spend (list, from the records: loops not dropped and Occam's queued units; "
          f"the judge and the tagger not included): ${fmt(sp['projected_remaining_m2_llm_usd'])}."]
    L += [f"- {f}" for f in sp["stop_and_ask"] + sp["notes"]]
    L += ["", "## How the projection is made (PREREG fixes the rule, not this arithmetic)", "",
          "- Needed: a loop not yet done needs min(attempts left to its cap, valid proposals left / the valid share) "
          "attempts; a loop not yet started min(1.5 K, K / the valid share). Each attempt costs the mean slot-seconds "
          "(`cpu_seconds`) of M2's committed attempts of its proposer kind, arm and n on the 285H, or the pinned "
          "stand-in's: C5 under F3 takes C5 under F1 at n = 200, C5 under F0 the same times luna's F0-over-F1 ratio "
          "(F0's harness CV), and C3-random at n >= 2,000 takes C3-TPE at the same n times M2's C3-random-over-C3-TPE "
          "ratio at n = 200. Each control loop also needs its end-of-loop sandbox check (§5.9), at M2's mean seconds "
          "per complete check of its key (the check records' timing fields), or its stand-in key's: C5 under F0/F3 "
          "takes C5 under F1's at n = 200, and C3-random at n >= 2,000 takes C3-TPE's at the same n times M2's "
          "C3-random-over-C3-TPE time per check at n = 200. Occam's "
          "queued units that hold a slot (its descriptions hold none) are added at the mean slot-seconds of its "
          "finished reproductions; a gate plan made before more of the sampled loops were done, or a finished F1-grid "
          "loop in a run no Occam run takes as a source, leaves the projection incomplete.",
          f"- Capacity: {SLOTS[H285]} slots over the hours left to {WINDOW_END:%Y-%m-%d %H:%M} UTC, at utilisation "
          f"{UTILISATION} (compute_g1's measured figure; the multiples of `results/m2-scope/m2-scope-20261015` that "
          "§9.7 cites use it). The multiple is needed over capacity; above 1 is exceeded.",
          "- Left out: draw preparation, the judge and the tagger, and the units of loops no gate run has planned yet "
          "(the sensitivity line above extrapolates them).",
          "- The researcher approved these choices on 2026-10-19 (PR #107's readings 1-15, the fixes that followed and "
          "PR #109's points P1-P4).",
          "", "## What this does not show", "",
          "- Nothing about any result: no V, V′, T, label, gate score or estimand is read. The planned work and its "
          "rates are compute only.",
          "- Not a forecast of the calendar beyond the window's capacity arithmetic: slots that wait on the API, or "
          "stops, lower the realised share below the plan's utilisation.",
          "- *Disclosed:* compute follows the loops' paths faintly. An attempt's slot-seconds include its near-δ "
          "rescore and an accepted edit's completion, and the gate runs' units and failures follow from the accepted "
          "edits, which §9.7 counts as compute (open-items item 11). No per-attempt figure is printed, only sums per loop "
          "and per block.", ""]
    return LF.join(L)


# ---------------------------------------------------------------------------------------------------- the reading
def section_97_sha256(prereg: Path) -> str | None:
    if not Path(prereg).is_file():
        return None
    raw = Path(prereg).read_bytes()
    a, b = raw.find(SECTION_97_START.encode("utf-8")), raw.find(SECTION_97_END.encode("utf-8"))
    return hashlib.sha256(raw[a:b]).hexdigest() if 0 <= a < b else None


def sha256_file(p: Path) -> str | None:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def rel(p: Path) -> str:
    """A path relative to the repository when it is inside it (meta.json records no home folder)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        return git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "error": str(e)}


def analyse(a, now: datetime) -> dict:
    """Every M2 run under the raw root (``--loop-run`` and ``--gate-run``, when given, must be exactly those), its
    inventory, rates and gate work, and the projector the rule calls."""
    decisions = Path(a.decisions).read_text(encoding="utf-8") if Path(a.decisions).exists() else ""
    for flag, toks in (("--abandoned", a.abandoned), ("--replacement", a.replacement)):
        unnamed = sorted(t for t in toks if not names(decisions, t))
        if unnamed:
            raise Refused(f"{flag} {unnamed}: results/decisions.md does not name them as a whole token "
                          "(<run_id>/<loop_id>); an abandoned loop or a replacement comes only from a decisions entry")
    found_loops = main_loop_runs(a.raw_root)
    found_gates = m2_gate_runs(a.raw_root, found_loops)
    check_set_aside(a.set_aside, found_loops + found_gates, decisions)
    a.loop_run = check_runs(a.loop_run, found_loops, a.set_aside, "loop")
    kept_gates = m2_gate_runs(a.raw_root, a.loop_run)
    a.gate_run = check_runs(a.gate_run, kept_gates, a.set_aside, "gate")
    removed_with = sorted(set(found_gates) - set(kept_gates) - set(a.set_aside))
    loops = read_loops(a.raw_root, a.loop_run, set(a.abandoned))
    inv = inventory(loops, set(a.replacement))
    rr = rates(loops)
    gate_runs = read_gate_runs(a.raw_root, a.gate_run)
    gates = gate_work(gate_runs, {(lp.run_id, lp.loop_id) for lp in loops if lp.done and not lp.abandoned})
    states = {b.id: inv.state(b) for b in BLOCKS}
    return {"loops": loops, "inv": inv, "rates": rr, "gates": gates, "gate_runs": gate_runs, "states": states,
            "decisions": decisions, "set_aside": set_aside_record(a, found_loops, removed_with),
            "projector": lambda dropped: project(inv, rr, gates, now, dropped)}


def set_aside_record(a, found_loops: list[str], removed_with: list[str]) -> dict:
    """The runs set aside, the gate runs removed with them (no kept loop run is their source), and the droppable
    items whose loops a set-aside loop run holds (a stop-and-ask: they could look unstarted and be dropped)."""
    droppable = set(DROP_ORDER)
    held: dict[str, list[str]] = {}
    for run in sorted(set(a.set_aside) & set(found_loops)):
        for sp in sorted((Path(a.raw_root) / "loops" / run / "loops").glob("*/spec.json")):
            spec = read_spec(sp)
            if spec.get("namespace") != MAIN:
                continue
            try:
                b = block_of(spec).id
            except Refused:
                continue
            if b in droppable:
                held.setdefault(run, [])
                if b not in held[run]:
                    held[run].append(b)
    return {"runs": sorted(a.set_aside), "gate_runs_removed_with_them": removed_with, "droppable_items_held": held}


def reading(a, now: datetime) -> dict:
    earlier = read_readings(a.out_root)
    baselines = sum(r["reading"] == BASELINE for r in earlier)
    if a.reading == BASELINE and baselines:
        raise Refused("a baseline reading exists already: §9.7 reads one baseline, before M2")
    dropped_before = {i for r in earlier for i in r["dropped"]}
    unknown = dropped_before - set(DROP_ORDER)
    if unknown:
        raise Refused(f"earlier readings dropped items outside the drop order: {sorted(unknown)}")
    x = analyse(a, now)
    if a.reading != BASELINE and not x["loops"]:
        raise Refused("a deciding reading needs M2's loop records, and none is under the raw root")
    rule = apply_rule(a.reading, x["states"], dropped_before, x["projector"])
    p = x["projector"](frozenset(dropped_before))
    decisions = x["decisions"]
    git = git_info()
    after = x["projector"](frozenset(dropped_before | set(rule["dropped_by_this_reading"])))
    s = {"run_id": a.run_id, "experiment": EXPERIMENT, "reading": a.reading, "generated_utc": now.isoformat(),
         "rule": rule, "states": x["states"],
         "window": {"start_utc": WINDOW_START.isoformat(), "end_utc": WINDOW_END.isoformat(),
                    "hours_left": hours_left(now), "slots": SLOTS, "utilisation": UTILISATION},
         "projection": {"before": p.brief(), "parts": p.parts, "n100": p.n100, "sensitivity": p.sensitivity},
         "gates": x["gates"], "progress": block_progress(x["inv"]),
         "realised_utilisation": realised_utilisation(x["loops"], x["gate_runs"], now),
         "spend": spend(a.costs_csv, a.approved_usd, projected_llm_usd(after, x["gates"])),
         "inputs": {"loop_runs": list(a.loop_run), "gate_runs": list(a.gate_run), "abandoned": sorted(a.abandoned),
                    "replacements": sorted(a.replacement), "replacements_not_started": sorted(x["inv"].pending),
                    "set_aside": x["set_aside"], "earlier_readings": earlier},
         "left_to_researcher": list(LEFT_TO_RESEARCHER)}
    if a.reading == "before-k300":  # the held items launch with K = 300 only if this reading leaves them undropped
        s["held_until_k300"] = {
            item: ("dropped earlier, does not launch" if item in dropped_before else
                   "dropped by this reading, does not launch" if item in rule["dropped_by_this_reading"] else
                   f"has loops already ({x['states'][item]}), held items should not" if x["states"][item] != "not started"
                   else "the rule was not applied (the projection is incomplete): it does not launch on this reading, "
                        "stop and ask" if rule["launch"] is None
                   else "not dropped: launches with K = 300" if rule["launch"] else
                   "not dropped, but K = 300 does not launch, so neither does it")
            for item in HELD_UNTIL_K300}
    s["stop_and_ask"] = flags_for(rule, p, earlier, decisions, git, x["inv"], baselines,
                                  section_97_sha256(a.prereg)) + s["spend"]["stop_and_ask"]
    for run, items in x["set_aside"]["droppable_items_held"].items():
        s["stop_and_ask"].append(f"set-aside run {run} holds loops of {', '.join(items)}, which the rule may drop: "
                                 "left out, they could look unstarted and be dropped, so stop and ask")
    if rule["dropped_by_this_reading"] and rule["launch"]:  # a drop's decisions entry comes first (§9.7)
        s["stop_and_ask"].append(f"this reading drops {', '.join(rule['dropped_by_this_reading'])}: each drop gets a "
                                 f"decisions entry first (§9.7), so the launch waits until results/decisions.md names "
                                 f"this reading, {a.run_id}")
    # what to do now: the rule's launch, held while any stop-and-ask item is open
    s["act"] = {"launch_now": bool(rule["launch"]) and not s["stop_and_ask"],
                "held_by_stop_and_ask": bool(rule["launch"]) and bool(s["stop_and_ask"])}
    s["git"] = git
    return s


def progress(a, now: datetime) -> dict:
    """Loop states and compute fields per block (and per loop with --loops); no projection, which is read only at
    the committed readings (§9.7)."""
    x = analyse(a, now)
    earlier = read_readings(a.out_root)
    dropped_before = {i for r in earlier for i in r["dropped"] if i in BLOCK}
    blocks = [b for b in block_progress(x["inv"]) if not a.block or b["block"] == a.block]
    out = {"generated_utc": now.isoformat(), "blocks": blocks,
           "gate_runs": [{k: g[k] for k in ("run_id", "gate", "machine", "planned", "finished", "failed", "queued")}
                         for g in x["gates"]],
           "dropped": sorted(dropped_before, key=DROP_ORDER.index),
           "stop_and_ask": record_flags(earlier, x["decisions"], x["inv"], dropped_before),
           "note": "progress only: the projection is read only at the committed readings (PREREG §9.7); the "
                   "stop-and-ask items here are the ones that need no projection"}
    if a.loops:
        out["loops"] = [loop_row(lp) for b in BLOCKS if not a.block or b.id == a.block for lp in x["inv"].by_block[b.id]]
    return out


def finite(x):
    """JSON-safe: an infinite multiple (the window has ended) is written as the string "inf", a NaN as "nan"."""
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, dict):
        return {k: finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return x


def dumps(x, **kw) -> str:
    return json.dumps(finite(x), indent=1, sort_keys=True, default=str, allow_nan=False, **kw)


def write(s: dict, out_root: Path, command: str, a) -> Path:
    out = Path(out_root) / s["run_id"]
    if out.exists():
        raise Refused(f"{out} exists; this script never overwrites a reading")
    git = s.pop("git")
    prereg = Path(a.prereg)
    meta = {"run_id": s["run_id"], "experiment": EXPERIMENT, "reading": s["reading"],
            "generated_utc": s["generated_utc"], "command": command, **{k: git.get(k) for k in
                                                                       ("git_commit", "git_dirty_tracked",
                                                                        "git_untracked_code")},
            "prereg": {"path": "PREREG.md", "sha256": sha256_file(prereg), "frozen_version": PREREG_VERSION,
                       "section_9_7_sha256": section_97_sha256(prereg), "section_9_7_pinned": SECTION_97_SHA256},
            "rule": {"launch_order": list(LAUNCH_ORDER), "drop_order": list(DROP_ORDER),
                     "exceeded_above": EXCEEDED_ABOVE, "utilisation": UTILISATION,
                     "window_utc": [WINDOW_START.isoformat(), WINDOW_END.isoformat()], "slots": SLOTS,
                     "rate_fallback": {key_text(k): key_text(src) + (f" x {key_text(sc[0])} / {key_text(sc[1])}"
                                                                     if sc else "")
                                       for k, (src, sc) in RATE_FALLBACK.items()},
                     "check_fallback": {key_text(k): key_text(src) + (f" x {key_text(sc[0])} / {key_text(sc[1])}"
                                                                      if sc else "")
                                        for k, (src, sc) in CHECK_FALLBACK.items()},
                     "held_until_k300": list(HELD_UNTIL_K300),
                     "grid_factor": GRID_FACTOR, "luna_model": LUNA_MODEL,
                     "blocks": {b.id: {"loops": b.loops, "K": b.K, "role": b.role} for b in BLOCKS}},
            "inputs": {**{k: v for k, v in s["inputs"].items() if k != "earlier_readings"},
                       "raw_root": rel(a.raw_root),
                       "earlier_readings": [r["run_id"] for r in s["inputs"]["earlier_readings"]],
                       "costs_csv": {"path": rel(a.costs_csv), "sha256": sha256_file(a.costs_csv)},
                       "decisions_md": {"path": rel(a.decisions), "sha256": sha256_file(a.decisions)}},
            "scripts": {f: sha256_file(REPO_ROOT / f) for f in (SCRIPT, "analysis/compute_g1.py")},
            "versions": {"python": sys.version.split()[0]}, "paid_calls": 0, "cost_usd": 0.0,
            "outputs": ["reading.json", "summary.md", "meta.json"], "exit_reason": "written"}
    out.mkdir(parents=True)
    (out / "reading.json").write_text(dumps(s) + LF, encoding="utf-8", newline=LF)
    (out / "summary.md").write_text(render(s), encoding="utf-8", newline=LF)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    return out


DEFAULT_RAW = REPO_ROOT / "results" / "raw"
DEFAULT_OUT = REPO_ROOT / "results" / EXPERIMENT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--progress", action="store_true", help="loop states and compute fields; writes nothing")
    mode.add_argument("--reading", choices=READINGS, help="a reading of §9.7's trigger (written and committed)")
    ap.add_argument("--run-id", help="the reading's folder under --out-root")
    ap.add_argument("--loop-run", action="append", default=[], help="an M2 loop run id (repeat)")
    ap.add_argument("--gate-run", action="append", default=[], help="an Occam, fresh-seed or train-cv run id (repeat)")
    ap.add_argument("--abandoned", action="append", default=[], help="<run_id>/<loop_id> of an abandoned loop")
    ap.add_argument("--replacement", action="append", default=[],
                    help="<run_id>/<loop_id> of an approved replacement (a new run id for an abandoned loop's cell); "
                         "results/decisions.md must name it")
    ap.add_argument("--set-aside", action="append", default=[],
                    help="an M2 run not to read (repeat); a results/decisions.md line must name it with \"set aside\"")
    ap.add_argument("--approved-usd", type=float, default=llm.APPROVED_USD,
                    help="the spend the researcher has approved in all (default: the runner's piece)")
    ap.add_argument("--block", choices=[b.id for b in BLOCKS], help="--progress: one block only")
    ap.add_argument("--loops", action="store_true", help="--progress: one row per loop")
    ap.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--costs-csv", type=Path, default=llm.COSTS_CSV)
    ap.add_argument("--decisions", type=Path, default=REPO_ROOT / "results" / "decisions.md")
    ap.add_argument("--prereg", type=Path, default=REPO_ROOT / "PREREG.md")
    ap.add_argument("--now", help=argparse.SUPPRESS)  # tests only: refused under the default raw root
    a = ap.parse_args(argv)
    if a.now is not None and (Path(a.raw_root).resolve() == DEFAULT_RAW.resolve()
                              or Path(a.out_root).resolve() == DEFAULT_OUT.resolve()):
        raise Refused("--now is for tests only and is refused under the default raw root or output root")
    if a.reading and a.now is None and Path(a.out_root).resolve() != DEFAULT_OUT.resolve():
        raise Refused(f"--reading writes to {rel(DEFAULT_OUT)} only (another --out-root is for tests, with --now), so "
                      "every reading is where the next one finds it")
    now = datetime.fromisoformat(a.now) if a.now else datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise Refused("--now needs a UTC offset")
    if a.progress:
        print(dumps(progress(a, now)))
        return 0
    if not a.run_id or not RUN_ID_RE.match(a.run_id):
        raise Refused(f"--run-id {a.run_id!r}: letters, digits, '.', '_' and '-' only")
    s = reading(a, now)
    command = "uv run python -m analysis.m2_progress " + " ".join(argv if argv is not None else sys.argv[1:])
    out = write(s, a.out_root, command, a)
    r = s["rule"]
    print(json.dumps(finite({"out": str(out), "reading": r["reading"], "multiple": r["projection_before"]["multiple"],
                             "dropped_by_this_reading": r["dropped_by_this_reading"], "launch": r["launch"],
                             "launch_now": s["act"]["launch_now"], "stop_and_ask": s["stop_and_ask"]}),
                     default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
