"""M3's online gated arms (PREREG §7.5; the researcher's answers of 2026-11-08 (night), Q1 and Q2, in
results/decisions.md): the gate step a gated arm's loop runs after F1's whole chain (``rules.GATED_ARMS``).

- **When.** Only on a valid proposal F1's chain would accept: greedy's dV > 0, the purity check, the stage-B
  completion and the predict headroom rule all passed (``loop.Loop._run``). Every other proposal is recorded as F1
  records it, with no verdict.
- **The rule.** The gate's frozen rule at its frozen settings, the defaults of ``gates.replay.FreshSeedSettings`` and
  ``gates.replay.TrainCVSettings`` (PREREG.md, section 7.2's frozen rows 67 and 68), through the frozen decision
  functions, called unchanged (``replay.fresh_seed_decision``, ``replay.train_cv_decision``): fresh-seed replay
  accepts iff the one-sided Student t lower bound over the k = 3 seed pairs' ΔV is above 0, a pair with a failed run
  counting as ΔV = 0; training CV accepts iff the rows_z lower bound of the CV gain over the training rows is above
  0, a failed CV of the child or the parent rejecting.
- **The units** are the offline gates' (``gates.replay.plan``): the same ids (``common.short_id`` of the same parts),
  the draw's named seed stream (``common.gate_seed``, purpose "gate-fresh-seed", shared by every edit, n and arm of
  the draw), the "validation" stage (``common.stage_m``), the draw's CV folds and each side's logged fit seed for CV,
  the limits (``common.unit_limits`` on the loop's own machine: its spec's own limits), the jobs
  (``common.make_job``) and one sandbox evaluation per unit (``common.evaluate``). So an online verdict on an edit
  is the verdict the offline gate gives on the same edit (child, parent) on the same machine.
- **The cache.** Each finished unit is kept in the loop's folder: ``gate-units/<unit>.npz`` (the decision's input
  rows: a seed replay's per-row validation losses on the loop's n rows, a CV's out-of-fold losses on the training
  rows), then ``gate-units/<unit>.json`` (its commit point: status, failure, container seconds). A parent's units are
  its own units as the child it once was (or the starter's, run when first needed), so they run once per incumbent;
  a resume, or a re-run of the attempt after an infrastructure condition, reuses every finished unit.
- **Failures.** A unit whose train.py fails (fit, predict or CV) is a failed unit, which the frozen rule reads as
  above. Online a gate failure is therefore a gate rejection, never a proposal failure (Q1): the proposal stays valid
  and counts toward K.
- **Infrastructure and CPU.** Every gate container's result passes the loop's meter first (``_Metered``): a Docker or
  host condition takes the loop's own infrastructure rule (the whole evaluation runs again with a fresh launch,
  finished units reused; or the loop waits or pauses), and the container seconds count in the attempt's
  ``cpu_seconds``, as the purity and CV containers' do. The predict headroom rule does not count the gate's
  containers (Q1), as it does not count the purity and CV containers.
- **What is recorded** (``records.GATE_FIELDS``, on every record of a gated loop): the verdict (``gate_accept``),
  ``gate_blocked`` (the gate kept a proposal greedy would accept from acceptance: valid, counted toward K, not
  accepted, as a headroom block is recorded, but in its own field, so ``accept_blocked`` stays the headroom rule's),
  the bound (``gate_score``), the frozen function's output (``gate_decision``), the units, the failures, and the
  container seconds and fits of the units this attempt ran, in any of its evaluations or sessions (a unit's
  ``first_attempt``; an earlier attempt's units, a parent's among them, are not counted again). ``cpu_seconds`` stays
  the loop's own measured CPU, never this field added. ``would_accept`` stays greedy's, so greedy-accepted
  (``would_accept`` and no ``accept_blocked``) and gate-accepted (``accepted``) are told apart from the record.
- **What the proposer is told** (Q2): nothing of the gate. Its prompt is F1's word for word (``prompt``'s settings take
  ``rules.base_arm``), and a proposal the gate stops shows F1's "rejected" text with its validation score
  (``rules.GatedGreedy.gate_feedback``), never the headroom rule's blocked text and never the gate's score.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from gates import common, replay

from . import extract, machines, records, rules, streams
from .mounts import opaque_id

UNITS_DIR = "gate-units"  # in the loop's folder (results/raw/loops/<run>/loops/<loop>/)
UNIT_KEYS = {"predict": "v_ll", "cv": "cv_oof_ll"}  # the rows of a unit the frozen decision reads


class GateError(RuntimeError):
    """A harness problem in the gate step (an incumbent whose code does not match its record, a damaged unit file):
    stop and investigate."""


@dataclass(frozen=True)
class Side:
    """One side of the edit the gate judges: the train.py the sandbox ran and its logged fit seed."""
    code: str
    sha: str
    fit_seed: int


class _Metered:
    """The loop's evaluator as the frozen gate code calls it (``common.evaluate``): every container result passes the
    loop's ``meter`` first (its infrastructure rule, and the container seconds into the attempt's CPU)."""

    def __init__(self, ev, meter: Callable[[Any], None]):
        self._ev, self._meter = ev, meter
        self.name, self.mode = getattr(ev, "name", None), getattr(ev, "mode", None)

    def begin(self, job, slot):
        return self._ev.begin(job, slot)

    def end(self, h, keep_artifact: bool) -> None:
        self._ev.end(h, keep_artifact)

    def _seen(self, r):
        self._meter(r)
        return r

    def fit(self, h):
        return self._seen(self._ev.fit(h))

    def predict(self, h, stage: str, m: int | None):
        return self._seen(self._ev.predict(h, stage, m))

    def cv(self, h, folds: np.ndarray):
        return self._seen(self._ev.cv(h, folds))


class OnlineGate:
    """The gate step of one gated loop (``loop``: a ``harness.loop.Loop`` whose spec's arm is in
    ``rules.GATED_ARMS``)."""

    def __init__(self, loop):
        s = loop.spec
        if not rules.is_gated(s.arm):
            raise ValueError(f"{s.loop_id}: arm {s.arm!r} is not a gated arm ({tuple(rules.GATED_ARMS)})")
        self.loop = loop
        self.gate = rules.GATED_ARMS[s.arm]
        self.settings = replay.SETTINGS[self.gate]()  # the frozen rule at its frozen defaults
        self.machine = s.machine or machines.REFERENCE  # the loop runs on its spec's machine (the runner's check)
        self.lim = common.unit_limits(s, self.machine)
        self.m = common.stage_m(self.settings.stage, s, loop.layout) if self.gate == "fresh-seed" else None
        self.dir = Path(loop.dir) / UNITS_DIR

    # set-up ---------------------------------------------------------------------------------------------------------
    @property
    def needs_stage(self) -> bool:
        return self.m is not None

    def prepare(self) -> None:
        """The gate's own scoring stage on the draw's stream (fresh-seed: the "validation" stage, as the offline
        runner stages it); the caller holds a CPU slot."""
        if self.m is not None:
            streams.ensure_stage(self.loop.env.stream, self.m)

    # the step -------------------------------------------------------------------------------------------------------
    def no_verdict(self) -> dict:
        """The gate fields of a record the gate did not judge (index 0, a failure, a proposal greedy rejected or the
        headroom rule blocked)."""
        return {f: None for f in records.GATE_FIELDS} | {"gate_blocked": False}

    def decide(self, a: int, job, slot, meter: Callable[[Any], None]) -> dict:
        """The gate's verdict on attempt ``a`` (its evaluation's ``job``: the executed train.py and fit seed) against
        the current incumbent, with the record's gate fields. Units run in ``slot`` (the attempt's); ``meter`` is the
        loop's (it raises the loop's infrastructure exception)."""
        s = self.loop.spec
        child = Side(job.code, extract.sha256_text(job.code), int(job.seed))
        parent = self._parent()
        ev = _Metered(self.loop.env.evaluator, meter)
        units, rows = [], {"parent": [], "child": []}
        for side, ref in (("parent", parent), ("child", child)):
            for op, seed, j in self._plan(ref):
                r, u = self._unit(a, side, ref, op, seed, j, ev, slot)
                rows[side].append(r)
                units.append(u)
        if self.gate == "fresh-seed":
            dec = replay.fresh_seed_decision(rows["child"], rows["parent"], int(s.n_val), self.settings)
        else:
            dec = replay.train_cv_decision(rows["child"][0], rows["parent"][0], self.loop.env.draw.folds,
                                           self.settings)
        ran = [u for u in units if u["first_attempt"] == a]  # this attempt's, in any evaluation or session of it
        accept = bool(dec["accept"])
        return {"gate_accept": accept, "gate_blocked": not accept, "gate_score": dec["score"],
                "gate_decision": dec, "gate_units": units,
                "gate_failures": {side: sum(u["status"] != "ok" for u in units if u["side"] == side)
                                  for side in ("child", "parent")},
                "gate_cpu_seconds": float(sum(float(u["cpu_seconds"] or 0.0) for u in ran)),
                "gate_fits": int(sum(self._fits(u["op"]) for u in ran))}

    def _parent(self) -> Side:
        """The incumbent's executed train.py (the starter's exact text at index 0) and logged fit seed."""
        lp = self.loop
        inc = lp.inc_rec
        code = lp.inc_code if inc["proposer_kind"] == "starter" else extract.executed_text(lp.inc_code,
                                                                                          lp.spec.epilogue)
        sha = extract.sha256_text(code)
        if sha != inc["executed_sha256"] or inc.get("fit_seed") is None:
            raise GateError(f"{lp.spec.loop_id}: incumbent a{inc['a']}'s executed train.py or fit seed does not match "
                            f"its record")
        return Side(code, sha, int(inc["fit_seed"]))

    def _plan(self, ref: Side) -> list[tuple[str, int, int | None]]:
        """(op, seed, seed index) of each unit of one side, as ``gates.replay.plan`` lists them."""
        if self.gate == "fresh-seed":
            return [("predict", common.gate_seed(self.loop.env.key, self.loop.spec, self.settings.seed_purpose, j), j)
                    for j in range(self.settings.k)]
        return [("cv", ref.fit_seed, None)]

    def unit_id(self, ref: Side, op: str, seed: int) -> str:
        """The offline gate's unit id of the same unit (``gates.replay.plan``'s parts)."""
        s = self.loop.spec
        draw = (s.namespace, s.instance_id, int(s.draw))
        if op == "predict":
            return common.short_id(self.gate, *draw, ref.sha, int(seed), self.settings.stage, self.m, self.lim.id)
        return common.short_id(self.gate, *draw, ref.sha, int(seed), self.lim.id)

    def _fits(self, op: str) -> int:
        """Model fits in one unit: one for a seed replay, one per fold for a CV container (as ``replay.decide``)."""
        return 1 if op == "predict" else int(np.unique(self.loop.env.draw.folds).size)

    def _unit(self, a: int, side: str, ref: Side, op: str, seed: int, j: int | None, ev: _Metered, slot) \
            -> tuple[np.ndarray | None, dict]:
        """One unit's decision rows (None for a failed run) and its record entry: from the cache when an earlier
        attempt or evaluation finished it, else run now (one sandbox evaluation) and kept."""
        lp = self.loop
        uid = self.unit_id(ref, op, seed)
        meta = self.dir / f"{uid}.json"
        cached = meta.is_file()
        if not cached:
            ctx = common.DrawCtx(lp.env.draw, lp.env.stream)
            art = lp.art_root / opaque_id(lp.env.run_id, lp.spec.loop_id, f"a{a:04d}", "gate", uid)
            job = common.make_job(f"{lp.spec.loop_id}/gate-{uid[:12]}", seed, ref.code, ctx, self.lim, art)
            stage, m = (self.settings.stage, self.m) if op == "predict" else ("cv", None)
            out = common.evaluate(ev, job, slot, ctx, op=op, stage=stage, m=m)
            if out.rows is not None:
                x = np.asarray(out.rows[UNIT_KEYS[op]], dtype=np.float64)
                common.save_rows(self.dir / f"{uid}.npz", {UNIT_KEYS[op]: x[:int(lp.spec.n_val)] if op == "predict"
                                                          else x}, lp.tmp)
            records.write_json(meta, {"unit": uid, "gate": self.gate, "op": op, "seed": int(seed), "seed_index": j,
                                      "stage": stage, "m": m, "executed_sha256": ref.sha, "first_attempt": a,
                                      "first_side": side, "rows": out.rows is not None, **self.lim.record(),
                                      **out.record(), "committed_utc": records.utc_now()}, lp.tmp)
        u = records.read_json(meta)
        if u.get("unit") != uid or u.get("op") != op or u.get("executed_sha256") != ref.sha:
            raise GateError(f"{lp.spec.loop_id}: gate unit {uid} is damaged ({meta.name})")
        rows = None
        if u["status"] == "ok":
            path = self.dir / f"{uid}.npz"
            if not u.get("rows") or not path.is_file():
                raise GateError(f"{lp.spec.loop_id}: gate unit {uid} has no rows")
            rows = records.read_arrays(path)[UNIT_KEYS[op]]
        entry = {"unit": uid, "side": side, "op": op, "seed": int(seed), "seed_index": j, "status": u["status"],
                 "failure_stage": u.get("failure_stage"), "failure_kind": u.get("failure_kind"),
                 "cpu_seconds": u.get("cpu_seconds"), "first_attempt": u.get("first_attempt"), "cached": cached}
        return rows, entry

    # the loop's summary ---------------------------------------------------------------------------------------------
    def summary(self, recs: list[dict]) -> dict:
        """loop.json's ``online_gate``: the gate, its verdicts, the proposals it accepted and stopped, and the
        container seconds and fits it ran (``records.gate_counts``)."""
        return {"gate": self.gate, **records.gate_counts(recs)}
