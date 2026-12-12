"""The two re-running gates without LLM calls (PLAN §8.2; the PREREG draft's sections 7.2 and 7.4): fresh-seed replay
and the training 5-fold CV gate, as one resumable runner.

    uv run python -m gates.replay structure --source-run <loop run> [--source-run ...] [--source-root <raw loops>]
    uv run python -m gates.replay sample --design-config <run config> [--design-config ...]   # the loop sample
    uv run python -m gates.replay run --gate fresh-seed|train-cv --run-id <gate run> --source-run <loop run> ...
        --design-config <run config> ... [--workers 1-3] [--max-minutes 25] [--keep-streams] [--settings <json>]
    uv run python -m gates.replay status --run-id <gate run>
    uv run python -m gates.replay decide --gate fresh-seed|train-cv --run-id <gate run>

**Which edits** (the researcher's decision of 2026-10-15, PREREG freeze list item 1, rows 47 and 72): every accepted
edit of the loops in the shared loop sample (``common.loop_sample``: half of the whole F1 loops of the design grid, 5
of the 10 draws in each (instance, n), drawn from the run config(s) given as ``--design-config`` by a sha256 rank under
the fixed seed string ``common.LOOP_SAMPLE_SEED``), the sample Occam uses too. The grid is the luna F1 grid (D1,
K = 100; row 47): the settings' arms, proposer kinds, disclosures, K values and proposer models (``common.in_scope``),
so D2, K = 300, GLM-5.3 and control loops in the same configs or runs are skipped. It is known before M2, so a sampled
loop's edits are processed as soon as that loop is done; sampled loops not done (pending or abandoned) are left out,
counted and reported (rows 51, 55). Every started source loop the settings take must be a loop of the design configs,
and every (instance, n) cell of the grid must have all its draws (``common.check_cells``).

**Fresh-seed replay** (PLAN §8.2: "Re-run the edit with 3 new seeds; accept if the LCB of ΔV > 0"). For each edit,
the child's executed train.py and the parent's are each fitted in the sandbox with k harness-injected seeds and
predicted on the scoring stage; replay j's ΔV_j = V(parent, s_j) − V(child, s_j) on the loop's own n validation rows.
The seeds come from one named stream per draw (``common.gate_seed``), shared by every edit, n and arm of the draw, so
a parent's replays are the same units as its own replays as a child (or the draw's starter's): each parent's replays
run once and are reused. Decision: ``lcb(ΔV) > threshold`` (``FreshSeedSettings``).

**Training 5-fold CV** (PLAN §8.2: "Accept if the training-CV gain is positive (LCB)"). One CV container per train.py
through the harness's CV mode (``harness.cvwrap``, ``Evaluator.cv``) with the draw's folds (the named stream
"cv-folds", identical to F0's), at the record's own logged fit seed; the parent's CV is a unit of its own, run once
and reused. The CV gain is mean(parent OOF loss − child OOF loss) over the 3,000 training rows. Decision:
``lcb(gain) > threshold`` (``TrainCVSettings``).

**Limits** (the PREREG freeze list's new row 90, approved on 2026-10-15). A unit runs under the source loop's limits
in N100 seconds scaled by the running machine's factor (``common.unit_limits``): on the source loop's own machine its
spec's limits, and on another (the N100 replaying the 285H's loops) the same budget in work. The running machine is
the host's (``harness.machines`` profiles and host check; refused when it cannot be told) and is in the run's params,
so every session of a run is on one machine; each unit records both machines and the limits it ran under.

**Units.** A unit is one sandbox evaluation, identified by (gate, draw, executed sha256, seed, stage, limits).
Each finished unit appends one line to ``units.jsonl`` after its per-row losses are saved (``arrays/<unit>.npz``):
the commit point. A restart skips finished units; a unit an infrastructure condition interrupted runs again. Units
are run in draw order on 1-3 worker threads, each holding a machine-wide CPU slot (``harness.slots``) for its
containers; a session ends at ``--max-minutes``, at a ``STOP`` file in the run folder, or when infrastructure pauses
it. ``status.json`` is the heartbeat for a detached run (``bottomless.detach start --name gates-... -- uv run ...``).

**Decisions** (``decide``) are computed from finished units only and written to ``decisions.jsonl``, with the
evaluator's rows (``gates.RESULT_FIELDS``: the LCB as the score, the extra fits and CPU seconds per decision, a shared
unit split among the edits that use it) in ``results.jsonl`` for ``gates.evaluate --gate-results``. They are refused
on real records until PREREG is frozen (``common.prereg_guard`` with ``--prereg-version``; the hard rule of
2026-10-12). So is ``run``, with one exception the researcher allowed on 2026-10-13: ``--timing-sample N`` runs the
units of a fixed sample of at most 50 edits before PREREG, to measure what replays cost on real loop code (no
true-risk row stored, no decision; ``status`` reports the units' seconds). Neither command computes a gate's
performance (AUC, FPR, gain retained): that is ``gates/evaluate.py``'s.

Every rule parameter is a named setting with the PREREG draft's default where it has one; ``NOT_FROZEN`` lists every
place where the rule is not yet frozen, for the researcher.
"""

from __future__ import annotations

import argparse
import json
import math
import secrets
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harness import records, runner, streams
from harness.config import APPROVED_IMAGE_ID
from harness.slots import SlotPool, docker_rm, slots_root

from . import common
from .common import ON_FAILURE, Edit, GateRun, Refused, check_choice

GATES = ("fresh-seed", "train-cv")
RESULT_GATE = {"fresh-seed": "fresh_seed", "train-cv": "train_cv"}  # the gate's name in the evaluator's table

# Where the rule is not frozen yet (the PREREG draft's [PREREG] / [G1] / [FLAG] marks, and choices this code had to
# make). Each is a named setting below, at its default as implemented, which the researcher approved on 2026-10-15
# (the freeze list's Part 2 bundle, rows 67 and 68, and row 40); PREREG freezes them at one commit (row 44).
NOT_FROZEN = (
    "edit_set (decided, the researcher's decision of 2026-10-13): the logged accepted flag is primary; would_accept is a sensitivity analysis "
    "(PREREG draft 7.1, flag 41)",
    "scope (decided, the researcher's decision of 2026-10-15, freeze-list item 1, rows 47 and 72): every accepted "
    "edit of the shared loop sample, half of the whole F1 loops of the design grid (5 of the 10 draws in each "
    f"(instance, n)) by a sha256 rank under the seed string {common.LOOP_SAMPLE_SEED!r} (loop_sample_seed), shared "
    "with Occam; the grid is the luna F1 grid (arms F1, proposer_kinds llm, disclosures D1, Ks 100, proposer_models "
    "gpt-6-luna: row 47's 'D2, K = 300 and GLM-5.3 edits stay outside the gate evaluation'), and other loops of the "
    "configs or runs are skipped; parents' results reused, starters as needed; only_done_loops true, so a sampled "
    "loop that is not done (pending or abandoned) is left out of the gate analysis, counted and reported (rows 51, 55)",
    "fresh-seed lcb_form (decided, the researcher's decision of 2026-10-15, freeze-list row 67): 'replicates_t' over "
    "the k replay ΔVs, which isolates seed noise, the gate's only noise by the decided Occam-reference text; 'rows_z' "
    "over the seed-averaged per-row differences would add the validation rows' noise back (the draft: 'the LCB form "
    "is not stated', 7.2)",
    "fresh-seed alpha (decided, row 67: 0.05, one-sided) and threshold (0: PLAN's 'LCB of ΔV > 0')",
    "fresh-seed on_failure (decided, row 67): a replay pair with a failed run counts as ΔV = 0 ('zero', as Occam's, "
    "so H3's comparison treats failures alike); the alternatives were 'exclude' and 'reject'",
    "fresh-seed stage (decided, row 67): 'validation' (V, V' and the training inputs plus 2 private rows; 'scored on "
    "the validation rows', the 2026-10-11 proposal, the stage compute_g1 and m2-scope cost); 'prefix' or 'full' give "
    "T rows for a seed-variance analysis",
    "fresh-seed seeds (decided, row 67): k = 3 (PLAN) from one named stream per draw, 'gate-fresh-seed', shared by "
    "every edit of the draw, which is what makes the parents' replays reusable",
    "train-cv lcb_form (decided, the researcher's decision of 2026-10-15, freeze-list row 68): 'rows_z' over the "
    "3,000 out-of-fold rows, effect-size's analogue on the training rows; 'folds_t' over the 5 fold means was the "
    "alternative (the draft: the LCB form is not stated)",
    "train-cv alpha (decided, row 68: 0.05) and threshold (0); seed: each record's logged fit seed (as F0)",
    "train-cv on_failure (decided, row 68): a failed CV of the child or parent rejects the edit ('reject': in the "
    "harness a CV failure is a proposal failure); 'zero' (a gain of 0) was the alternative",
    "the matched-acceptance level and how a gate without a free threshold is brought to it (decided, the "
    "researcher's decision of 2026-10-15, freeze-list row 40): the decision records carry the LCB as the gate's "
    "continuous score, which gates/evaluate.py matches to effect-size k = 1's acceptance rate",
    "limits on a machine other than the source loop's (decided, the researcher's approval of 2026-10-15, freeze-list "
    "row 90): the source spec's limits in N100 seconds (its seconds / its factor, rounded half to even to 0.1 s, the "
    "rule of machines.scale_seconds) times the running machine's factor; the source's own limits on its machine; the "
    "running machine from the host check, refused when it cannot be told; both machines and the limits in every unit. "
    "Read literally, the rule replays a 285H loop on the N100 with a predict floor of 60.1 s (18.2 / 0.303), not the "
    "N100's 60 s; fit 300 s, predict overhead 30 s, rate 270 s per 10^6 rows and CV 1,500 s come back exactly. The "
    "60.1 s floor is accepted as built (decided, the researcher's decision of 2026-10-15 on "
    "docs/prereg-open-items.md item 15): it is 0.1 s, and every unit records both machines and the limits it used. "
    "At the grid's factor 0.292 (decisions 2026-10-17) the same rule gives the predict overhead, per-row rate and "
    "floor as 30.1 s, 269.9 s per 10^6 rows and 59.9 s, with fit and CV exact (tests/test_gates_replay.py); PREREG "
    "reads item 15's acceptance as covering the same code at 0.292 (Claude's reading, for the researcher's approval)",
    "edits whose code reads the clock (decided, the researcher's decision of 2026-10-15 on docs/prereg-open-items.md "
    "item 8; row 21): under the split the N100 replays edits the 285H ran, and a program that times itself does less "
    "work on the slower machine; every edit is primary, and the reading without the clock-reading edits is a "
    "pre-specified sensitivity analysis, outside Holm and BH; an edit counts as clock-reading when the scan matches "
    "the child's or the parent's train.py on row 21's five names (time.time, perf_counter, monotonic, process_time, "
    "datetime.now; their _ns variants not added). The count's code is not built here: it may follow the freeze under "
    "item 12's four conditions",
)


@dataclass(frozen=True)
class FreshSeedSettings:
    k: int = 3  # PLAN §8.2
    seed_purpose: str = "gate-fresh-seed"
    stage: str = "validation"
    lcb_form: str = "replicates_t"
    alpha: float = 0.05
    threshold: float = 0.0
    on_failure: str = "zero"
    edit_set: str = "accepted"
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = common.GRID_DISCLOSURES  # with Ks and proposer_models: the luna F1 grid (row 47)
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS
    only_done_loops: bool = True
    loop_sample_seed: str = common.LOOP_SAMPLE_SEED

    def __post_init__(self) -> None:
        if not isinstance(self.k, int) or self.k < 2:
            raise ValueError("k must be an integer of at least 2 (a bound needs two replays)")
        check_choice("stage", self.stage, common.STAGES)
        check_choice("lcb_form", self.lcb_form, ("replicates_t", "rows_z"))
        check_choice("on_failure", self.on_failure, ON_FAILURE)
        check_choice("edit_set", self.edit_set, common.EDIT_SETS)


@dataclass(frozen=True)
class TrainCVSettings:
    seed: str = "logged"
    lcb_form: str = "rows_z"
    alpha: float = 0.05
    threshold: float = 0.0
    on_failure: str = "reject"
    edit_set: str = "accepted"
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = common.GRID_DISCLOSURES
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS
    only_done_loops: bool = True
    loop_sample_seed: str = common.LOOP_SAMPLE_SEED

    def __post_init__(self) -> None:
        check_choice("seed", self.seed, ("logged",))
        check_choice("lcb_form", self.lcb_form, ("rows_z", "folds_t"))
        check_choice("on_failure", self.on_failure, ("reject", "zero"))
        check_choice("edit_set", self.edit_set, common.EDIT_SETS)


SETTINGS = {"fresh-seed": FreshSeedSettings, "train-cv": TrainCVSettings}


def settings_from_json(gate: str, obj: dict | None):
    cls = SETTINGS[gate]
    obj = common.tuple_fields(dict(obj or {}), ("arms", "proposer_kinds", "disclosures", "Ks", "proposer_models"))
    unknown = sorted(set(obj) - set(cls.__dataclass_fields__))
    if unknown:
        raise Refused(f"{gate} settings: unknown keys {unknown}")
    return cls(**obj)


# units --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    id: str
    gate: str
    edit: Edit  # an edit that needs the unit (its spec gives the draw; its code ref the text)
    side: str  # "child" or "parent"
    op: str  # "predict" or "cv"
    seed: int
    seed_index: int | None
    stage: str
    m: int | None
    lim: common.UnitLimits  # the limits it runs under on the run's machine (``common.unit_limits``)

    @property
    def ref(self):
        return self.edit.child if self.side == "child" else self.edit.parent

    @property
    def draw_key(self) -> tuple:
        s = self.edit.spec
        return (s.namespace, s.instance_id, int(s.draw))


def plan(gate: str, edits: list[Edit], settings, key: bytes, layout: streams.StreamLayout, *, machine: str) \
        -> tuple[dict[str, Unit], dict[tuple, dict]]:
    """(units by id, per edit its child and parent unit ids in seed order) on the machine of profile ``machine``.
    Units are shared: a parent's units are the units of the same code at the same seeds in the same draw under the
    same limits (``common.unit_limits``: the source loop's in N100 seconds, scaled to ``machine``), whichever edit
    needs them. ``layout``: the run's one layout (SCM), or a function of the source spec giving its draw's layout (real
    data, ``common.plan_layout``)."""
    check_choice("gate", gate, GATES)
    units: dict[str, Unit] = {}
    per_edit: dict[tuple, dict] = {}
    for e in edits:
        s = e.spec
        draw = (s.namespace, s.instance_id, int(s.draw))
        lim = common.unit_limits(s, machine)
        sides = {}
        for side, ref in (("child", e.child), ("parent", e.parent)):
            ids = []
            if gate == "fresh-seed":
                m = common.stage_m(settings.stage, s, layout(s) if callable(layout) else layout)
                for j in range(settings.k):
                    seed = common.gate_seed(key, s, settings.seed_purpose, j)
                    uid = common.short_id(gate, *draw, ref.executed_sha256, seed, settings.stage, m, lim.id)
                    units.setdefault(uid, Unit(uid, gate, e, side, "predict", seed, j, settings.stage, m, lim))
                    ids.append(uid)
            else:
                if ref.fit_seed is None:
                    raise common.EditDamaged(f"{e.edit_id}: the {side} record has no fit_seed")
                uid = common.short_id(gate, *draw, ref.executed_sha256, int(ref.fit_seed), lim.id)
                units.setdefault(uid, Unit(uid, gate, e, side, "cv", int(ref.fit_seed), None, "cv", None, lim))
                ids.append(uid)
            sides[side] = ids
        per_edit[e.key] = sides
    return units, per_edit


# decisions (pure functions of finished units) -------------------------------------------------------------------------
def fresh_seed_decision(child: list, parent: list, n: int, s: FreshSeedSettings) -> dict:
    """``child`` and ``parent``: per seed index, the unit's per-row V losses (an array over the stored V rows) or None
    for a failed run (``common.replicate_decision``)."""
    if len(child) != s.k or len(parent) != s.k:
        raise ValueError(f"fresh-seed needs {s.k} replays of the child and of the parent")
    return common.replicate_decision(child, parent, n, lcb_form=s.lcb_form, alpha=s.alpha, threshold=s.threshold,
                                     on_failure=s.on_failure)


def train_cv_decision(child, parent, folds, s: TrainCVSettings) -> dict:
    """``child`` and ``parent``: the per-row out-of-fold log-losses over the training rows, or None (a failed CV)."""
    if child is None or parent is None:
        if s.on_failure == "reject":
            return {"gain": None, "score": None, "accept": False, "why": "a CV failed (on_failure reject)"}
        return {"gain": 0.0, "score": 0.0, "accept": bool(0.0 > s.threshold), "why": "a CV failed (counted as 0)"}
    d = np.asarray(parent, dtype=np.float64) - np.asarray(child, dtype=np.float64)
    folds = np.asarray(folds)
    if s.lcb_form == "rows_z":
        bound = common.lcb("rows_z", s.alpha, rows=d)
    else:
        bound = common.lcb("folds_t", s.alpha, folds=[float(d[folds == f].mean()) for f in np.unique(folds)])
    return {"gain": float(d.mean()), "score": bound if math.isfinite(bound) else None,
            "accept": bool(math.isfinite(bound) and bound > s.threshold), "why": None}


# the session --------------------------------------------------------------------------------------------------------
def _evaluator(roots, evaluator, token: str):
    if evaluator is not None:
        return evaluator
    from harness.evaluator import SandboxEvaluator, remove_orphans
    from harness.mounts import mount_root, work_root

    work = work_root(mount_root(roots.mount, roots.local))
    remove_orphans(work)
    return SandboxEvaluator(token, work, disk_floor_gb=roots.disk_floor_gb)


def sandbox_checks(edits: list[Edit], roots, fake: bool) -> dict:
    """``common.sandbox_checks`` for the edits' code: LLM code when any edit's loop had an LLM proposer."""
    return common.sandbox_checks("llm" in {e.spec.proposer.kind for e in edits}, roots, fake)


def run(gate: str, run_id: str, source_runs: list[str], settings=None, *, roots=None, data=None, evaluator=None,
        out_root: Path = common.GATES_RAW, workers: int = 1, max_minutes: float | None = None,
        keep_streams: bool = False, fake_sandbox: bool = False, git: dict | None = None,
        prereg_version: str | None = None, timing_sample: int | None = None, design_configs=None) -> dict:
    """One session of a replay gate run (see the module docstring). ``data``: ``runner.CardData`` by default (the
    master key); tests pass the public test key's data and the fake sandbox (``evaluator``). ``design_configs``: the
    run config(s) the source runs were started from, whose loops are the design grid of the shared loop sample.
    ``timing_sample``: run only a fixed sample of that many edits of every loop (``common.TIMING_SAMPLE_SEED``, as
    decided on 2026-10-13; no loop sample); before PREREG this is the only way to run on real records (at most 50
    edits, no true-risk rows, no decision: ``common.prereg_or_timing_sample``). Bottomless-real source runs read
    ``realdata.RealCardData`` by default (``common.default_data``) and need ``common.REAL_SETTINGS[gate]``."""
    check_choice("gate", gate, GATES)
    settings = settings or SETTINGS[gate]()
    roots = roots or runner.Roots()
    data = data if data is not None else common.default_data(Path(roots.raw), source_runs)
    prereg = common.prereg_or_timing_sample(data, f"a {gate} gate run", prereg_version, timing_sample,
                                            stores_truth=gate == "fresh-seed" and settings.stage != "validation")
    host = common.running_machine(roots)  # the machine whose factor scales the limits (refused if it cannot be told)
    flt = common.loop_filter(settings)  # the luna F1 grid by default (row 47); other loops are skipped
    edits = common.load_edits(Path(roots.raw), source_runs, edit_set=settings.edit_set,
                              only_done_loops=settings.only_done_loops, **flt)
    common.check_records_key(edits, data, f"a {gate} gate run")
    common.check_real_settings(gate, settings, edits)
    sample = sample_status = None
    if timing_sample is not None:
        edits = common.subsample(edits, int(timing_sample), common.TIMING_SAMPLE_SEED)
    else:
        sample = common.sample_record(design_configs, settings.loop_sample_seed, Path(roots.raw), source_runs, **flt)
        edits = common.in_loop_sample(edits, sample["loops"])
        sample_status = common.sample_status(Path(roots.raw), source_runs, sample["loops"], **flt)
    units, per_edit = plan(gate, edits, settings, data.key, common.plan_layout(data), machine=host["profile"])
    if fake_sandbox and evaluator is None:
        from harness.evaluator import FakeSandboxEvaluator

        evaluator = FakeSandboxEvaluator(secrets.token_hex(4))
    checks = sandbox_checks(edits, roots, getattr(evaluator, "name", "") == "fake-sandbox")
    params = {"gate": gate, "settings": common.settings_dict(settings), "source_runs": list(dict.fromkeys(source_runs)),
              "source_root": str(Path(roots.raw)), "timing_sample": timing_sample, "loop_sample": sample,
              "machine": common.machine_params(host), **common.run_identity(data, checks)}
    gr = GateRun(out_root, run_id, gate, params, max_minutes=max_minutes)
    token = secrets.token_hex(4)
    git = git if git is not None else common.git_info()
    done = gr.start({"token": token, "git_commit": git.get("git_commit"),
                     "git_dirty_tracked": git.get("git_dirty_tracked"),
                     "git_untracked_code": git.get("git_untracked_code"), "prereg_sha256": prereg,
                     "code_sha256": common.code_hash("common.py", "replay.py"), "approved_image": APPROVED_IMAGE_ID,
                     "settings_sha256": common.settings_hash(settings), "edits": len(edits), "units": len(units),
                     "loop_sample_status": sample_status, "machine_check": host,
                     "source_machines": common.source_machines(edits), "workers": workers, **checks})
    todo = sorted((u for u in units.values() if u.id not in done), key=lambda u: (u.draw_key, u.id))
    ev = None
    draws = None
    exit_reason, released = "error", []
    try:
        ev = _evaluator(roots, evaluator, token)
        fake = getattr(ev, "name", "") == "fake-sandbox"
        slots = SlotPool(slots_root(roots.local), token=token, runs_dirs=roots.runs_dirs,
                         remove_container=runner.remove_fake_container if fake else docker_rm, on_event=gr.event)
        draws = common.Draws(data, slots, f"gate-{run_id}", streams.streams_root(roots.local, roots.mount),
                             f"gate-{run_id}")

        def work(u: Unit) -> dict:
            return run_unit(u, gr, ev, slots, draws, roots)

        exit_reason = common.run_units(gr, todo, work, workers)
    finally:
        if draws is not None:
            released = draws.release_all(delete=not keep_streams)
        if ev is not None:
            try:
                ev.close()
            except Exception as e:  # noqa: BLE001
                gr.event({"event": "evaluator_close_failed", "error": type(e).__name__})
        gr.finish(exit_reason, streams_released=len(released))
    return {"exit_reason": exit_reason, "edits": len(edits), "units": len(units), "todo": len(todo),
            "done": gr.counts["done"], "loop_sample": sample_status, "run_dir": str(gr.dir)}


def run_unit(u: Unit, gr: GateRun, ev, slots, draws: common.Draws, roots) -> dict:
    spec = u.edit.spec
    code = u.ref.executed_text(spec.epilogue)
    ctx = draws.get(spec)
    draws.stage(ctx, u.m)
    job = common.make_job(f"gate-{u.gate}-{u.id[:12]}", u.seed, code, ctx, u.lim,
                          common.artifact_dir(roots.local, roots.mount, gr.run_id, u.id))
    with slots.acquire(holder=f"gate-{gr.run_id}/{u.id[:12]}") as slot:
        out = common.evaluate(ev, job, slot, ctx, op=u.op, stage=u.stage, m=u.m, on_event=gr.event)
        wait = slot.wait_seconds
    rec = {"unit": u.id, "gate": u.gate, "namespace": spec.namespace, "instance_id": spec.instance_id,
           "draw": int(spec.draw), "executed_sha256": u.ref.executed_sha256, "op": u.op, "seed": u.seed,
           "seed_index": u.seed_index, "stage": u.stage, "m": u.m, "slot_wait_seconds": round(wait, 3),
           "first_edit": u.edit.edit_id, "first_side": u.side, **u.lim.record(), **out.record()}
    if out.rows is not None:
        path = gr.dir / "arrays" / f"{u.id}.npz"
        common.save_rows(path, out.rows, gr.tmp)
        rec["arrays"] = path.relative_to(gr.dir).as_posix()
    return rec


def _rows(run_dir: Path, unit: dict | None, key: str):
    if unit is None or unit.get("status") != "ok":
        return None
    return records.read_arrays(Path(run_dir) / unit["arrays"])[key]


def draw_folds(data, spec, rows: common.RealRows | None = None) -> np.ndarray:
    """The draw's CV folds, as ``starter.draw_data`` assigns them (the named stream "cv-folds" over the training
    labels), from the training rows only. A real-data draw's training rows are its ``RealDataSource``'s (``rows``: the
    session's ``common.RealRows``, so a table is read once)."""
    from bottomless import draws as bdraws
    from harness.starter import cv_folds

    if common.is_real_namespace(spec.namespace):
        common.check_data_kind([spec], data, "the training-CV folds")
        y = (rows or common.RealRows(data)).source(spec).train().y
        return cv_folds(data.key, spec.namespace, spec.instance_id, int(spec.draw), y)
    tr = bdraws.draw(data.instance(spec.instance_id), data.key, spec.namespace, int(spec.draw)).train
    return cv_folds(data.key, spec.namespace, spec.instance_id, int(spec.draw), tr.y[:data.layout.train])


def decide(gate: str, run_id: str, *, roots=None, data=None, out_root: Path = common.GATES_RAW,
           prereg_version: str | None = None) -> dict:
    """The per-edit decisions of a finished (or partly finished) run, from its finished units; written to
    ``decisions.jsonl`` (rewritten whole: decisions are derived). Edits with a pending unit are listed as pending.
    Refused on real records until PREREG is frozen."""
    check_choice("gate", gate, GATES)
    roots = roots or runner.Roots()
    run_dir = Path(out_root) / run_id
    if data is None:  # the source runs' kind (SCM or Bottomless-real), from the run's own params
        params = records.read_json(run_dir / "meta.json")["params"]
        data = common.default_data(Path(params["source_root"]), params["source_runs"])
    prereg = common.prereg_guard(data, f"{gate} decisions", prereg_version)
    meta = records.read_json(run_dir / "meta.json")
    if meta.get("gate") != gate:
        raise Refused(f"run {run_id} is a {meta.get('gate')} run, not {gate}")
    settings = settings_from_json(gate, meta["params"]["settings"])
    flt = common.loop_filter(settings)
    edits = common.load_edits(Path(meta["params"]["source_root"]), meta["params"]["source_runs"],
                              edit_set=settings.edit_set, only_done_loops=settings.only_done_loops, **flt)
    common.check_records_key(edits, data, f"{gate} decisions")
    sample, sample_status = meta["params"].get("loop_sample"), None
    if sample is not None:  # the run's own loop sample (in its params): the design configs are not read again
        edits = common.in_loop_sample(edits, sample["loops"])
        sample_status = common.sample_status(Path(meta["params"]["source_root"]), meta["params"]["source_runs"],
                                             sample["loops"], **flt)
    _, per_edit = plan(gate, edits, settings, data.key, common.plan_layout(data),
                       machine=common.run_machine(meta["params"], f"{gate} decisions"))
    rows = common.RealRows(data) if common.is_real_data(data) else None
    done = common.read_units(run_dir)
    users: dict[str, int] = {}  # how many edits of the run use each unit (a shared unit's cost is split among them)
    for ids in per_edit.values():
        for i in {i for side in ids.values() for i in side}:
            users[i] = users.get(i, 0) + 1
    out, results, pending = [], [], 0
    folds_cache: dict[tuple, np.ndarray] = {}
    for e in edits:
        ids = per_edit[e.key]
        if not all(i in done for side in ids.values() for i in side):
            pending += 1
            continue
        s = e.spec
        base = {"edit": e.edit_id, "source_run": e.source_run, "loop_id": e.loop_id, "a": e.a, "parent_a": e.parent_a,
                "namespace": s.namespace, "instance_id": s.instance_id, "draw": int(s.draw), "n_val": int(s.n_val),
                "gate": RESULT_GATE[gate], "accepted": e.accepted, "would_accept": e.would_accept,
                "units": {k: v for k, v in ids.items()}}
        if gate == "fresh-seed":
            c = [_rows(run_dir, done[i], "v_ll") for i in ids["child"]]
            p = [_rows(run_dir, done[i], "v_ll") for i in ids["parent"]]
            dec = {**base, **fresh_seed_decision(c, p, int(s.n_val), settings)}
            fits_per_unit = 1
        else:
            k = (s.namespace, s.instance_id, int(s.draw))
            if k not in folds_cache:
                folds_cache[k] = draw_folds(data, s, rows)
            c = _rows(run_dir, done[ids["child"][0]], "cv_oof_ll")
            p = _rows(run_dir, done[ids["parent"][0]], "cv_oof_ll")
            dec = {**base, **train_cv_decision(c, p, folds_cache[k], settings)}
            fits_per_unit = int(np.unique(folds_cache[k]).size)  # one fit per fold in the CV container
        mine = sorted({i for side in ids.values() for i in side})
        out.append(dec)
        results.append(common.result_row(
            RESULT_GATE[gate], e, dec["score"], dec["accept"],
            fits=sum(fits_per_unit / users[i] for i in mine), llm_calls=0.0, usd=0.0,
            cpu_seconds=sum(float(done[i].get("cpu_seconds") or 0.0) / users[i] for i in mine)))
    return common.write_decisions(run_dir, out, results, {
        "gate": gate, "run_id": run_id, "pending": pending, "prereg_sha256": prereg,
        "settings_sha256": common.settings_hash(settings), "loop_sample": sample_status})


def status(run_id: str, out_root: Path = common.GATES_RAW) -> dict:
    """The run's heartbeat, its lock and its finished units' seconds (container seconds per unit: what a timing
    sample measures; no loss, score or decision)."""
    d = Path(out_root) / run_id
    st = common._read_json(d / "status.json") or {}
    holder = records.lock_holder(d / "run.lock")
    units = list(common.read_units(d).values())
    secs = np.array([float(u.get("cpu_seconds") or 0.0) for u in units if u.get("status") == "ok"])
    timing = {"ok_units": int(secs.size), "failed_units": sum(u.get("status") == "failed" for u in units)}
    if secs.size:
        timing.update(median_s=round(float(np.median(secs)), 3), mean_s=round(float(secs.mean()), 3),
                      p90_s=round(float(np.quantile(secs, 0.9)), 3), total_s=round(float(secs.sum()), 3))
    return {**st, "lock": "free" if holder is None else
            ("held" if records.holder_alive(holder) else "stale (its holder is dead)"),
            "units_recorded": len(units), "unit_seconds": timing}


def main(argv: list[str] | None = None, *, roots=None, data=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("structure", help="counts only: loops, edits, fields present or missing (no decision)")
    st.add_argument("--source-run", action="append", required=True)
    st.add_argument("--source-root", type=Path, default=None)
    st.add_argument("--edit-set", choices=common.EDIT_SETS, default="accepted")
    sm = sub.add_parser("sample", help="the shared loop sample of a design grid (reads the run configs, no record)")
    sm.add_argument("--design-config", action="append", required=True, type=Path)
    sm.add_argument("--seed", default=None, help=f"default: {common.LOOP_SAMPLE_SEED!r} for an SCM grid, "
                                                 f"{common.REAL_LOOP_SAMPLE_SEED!r} for a real-data grid")
    r = sub.add_parser("run")
    r.add_argument("--gate", choices=GATES, required=True)
    r.add_argument("--run-id", required=True)
    r.add_argument("--source-run", action="append", required=True)
    r.add_argument("--design-config", action="append", type=Path, default=None,
                   help="the run config(s) the source runs were started from: the loop sample's design grid")
    r.add_argument("--settings", type=Path, default=None, help="a JSON object of settings that differ from the defaults")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-minutes", type=float, default=None)
    r.add_argument("--keep-streams", action="store_true")
    r.add_argument("--fake-sandbox", action="store_true", help="tests and dry runs of scripted loops only")
    r.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md (real records)")
    r.add_argument("--timing-sample", type=int, default=None,
                   help="run only a fixed sample of this many edits; before PREREG the only way to run on real "
                        "records (at most 50 edits, validation-stage rows only, no decision)")
    s = sub.add_parser("status")
    s.add_argument("--run-id", required=True)
    dcd = sub.add_parser("decide")
    dcd.add_argument("--gate", choices=GATES, required=True)
    dcd.add_argument("--run-id", required=True)
    dcd.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    a = ap.parse_args(argv)
    roots = roots or runner.Roots()
    if a.cmd == "structure":  # the default settings' grid, as "sample" and the runners (the luna F1 grid, row 47)
        print(json.dumps(common.structure(a.source_root or roots.raw, a.source_run, edit_set=a.edit_set,
                                          **common.loop_filter(FreshSeedSettings())), indent=1))
        return 0
    if a.cmd == "sample":  # the default settings' grid (the luna F1 grid; fresh-seed, training CV and Occam share it)
        flt = common.loop_filter(FreshSeedSettings())
        seed = a.seed if a.seed is not None else common.grid_seed(a.design_config, **flt)
        print(json.dumps(common.describe_sample(a.design_config, seed, **flt), indent=1))
        return 0
    if a.cmd == "status":
        print(json.dumps(status(a.run_id), indent=1))
        return 0
    if a.cmd == "decide":
        print(json.dumps(decide(a.gate, a.run_id, roots=roots, data=data, prereg_version=a.prereg_version),
                         indent=1))
        return 0
    settings = settings_from_json(a.gate, json.loads(a.settings.read_text(encoding="utf-8")) if a.settings else None)
    res = run(a.gate, a.run_id, a.source_run, settings, roots=roots, data=data,
              workers=a.workers, max_minutes=a.max_minutes, keep_streams=a.keep_streams, fake_sandbox=a.fake_sandbox,
              prereg_version=a.prereg_version, timing_sample=a.timing_sample, design_configs=a.design_config)
    print(json.dumps(res, indent=1))
    return 0 if res["exit_reason"] in ("completed", "stopped by request", "time limit") else 1


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        try:
            sys.exit(main())
        except Refused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            sys.exit(2)
