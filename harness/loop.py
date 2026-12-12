"""One loop: prompt, propose, extract, evaluate, score, rules and commit; resume from the commit log (design §3.1,
§4.5, §5.4, §5.7, §5.8, §8.3).

``Loop`` only sequences: what a prompt contains is ``prompt``'s, what is scored ``loopscore``'s, what is accepted
``rules``'s (also the counting index, the stop rule, the purity sample and which proposals get full-set labels).
Proposers see only ``proposer.proposer_view`` of the records (and ``incumbent_view`` of the incumbent). Per
attempt ``attempts/a{a:04d}/``, in order:
``request.json`` → (call) → ``response-{try}.json`` →
``proposal.json`` (extraction) → ``train.py``, ``diff.patch`` → ``arrays.npz``, ``pred.npy``, ``incumbent-a{a}.npz``
and the artifact (if accepted) → **the ``proposals.jsonl`` line (the commit point)** → cleanup.

Resume (``run`` on a loop with records) rebuilds the incumbent (its ``incumbent-a*.npz``, checked against the
record's means, and its artifact, checked by sha256), the history window (from the records' ``shown_text``) and the
counters, then continues with the next attempt: a usable stored response is reused (no call); a request without a
response is sent again as the next try after its prompt is rebuilt byte-identically; arrays without a commit line
are overwritten by the re-run.

Paid proposers (``persists_tries``, the LLM): every HTTP try goes through ``_Tries``: the budget's hard guard, then
``request.json`` with that try's index; a 200 body is written to ``response-{try}.json`` (fsync) before anything
parses it, then the ledger record (``budget.Budget``). Before an attempt reuses or re-sends anything,
``Budget.reconcile_attempt`` adds the ledger records a crash skipped (a stored response without its record; a
request without a response, at the worst case). The record's LLM fields are those of the response used, with
``call_ids``, ``tries`` and ``llm_cost_usd`` (the recorded spend of every call of the attempt) from the ledger. An
API condition ends the loop (``ProposerStopped``: budget, api config, api errors, model mismatch) or pauses it
(``ProposerPaused``: it waits, asking the session's gate, then tries the attempt again). A response served at another
tier is used as any other: its call is priced at the served tier, a ``tier_mismatch`` event is logged and loop.json
counts it (``tier_mismatches``; B1).

Counting (§4.5): ``t`` counts valid proposals, ``a`` attempts; the counting index ``k`` is ``a`` when failures count
toward K, else ``t``. The loop stops when k reaches K (``done``) or a reaches ``max_attempts`` (``truncated`` when
k < K). Each record's ``k`` is the counting index after that attempt.

Index 0 is the draw's cached starter, except for a control whose start is its own model (``proposer.index0()``: C2's
base model, §6.1): it is fitted like an attempt (host evaluator, infrastructure rule), predicted on the full stream (an
incumbent's rows cover the full set), scored without a parent and committed accepted, with its artifact kept. A
control proposal that carries its own fit seed (C2) is fitted with it and records it (``fit_seed``, ``seed_policy``);
every other proposal gets the loop's ``fit_seed_policy``.

Prefix-scored loops (``full_scoring`` other than "all", §5.4): stage A first; a near-δ proposal is rescored on the
full set at once (label on every private row; a failed rescore of a proposal that is not accepted leaves the label
"unresolved"); every proposal the rule would accept is completed to the full set before acceptance (a failed
completion is a failed proposal, ``failed_at = "completion"``). Under "accepted_or_near_delta" an accepted
proposal's label is also taken on the full set; under "near_delta" it stays the prefix label and the full-set dT is
logged as ``dT_full``.

The predict headroom rule (§4.6; the researcher's decision of 2026-10-09, ``accept_predict_headroom``, null: no
rule): the containers run and are scored exactly as without it (purity and completion included); then a valid proposal
whose deciding predict containers (``_headroom_used``: the full-stream or stage-A container, and a would-be-accepted
prefix proposal's stage-B completion) used more than that share of their own time limits is not accepted
(``accept_blocked = "predict_headroom"``), stays valid and counts toward K, and later windows show it with the fixed
text ``prompt.blocked_text``. Every record carries the share used (``predict_headroom_used``, never shown) and,
whenever a stage-B prediction finished (a would-be-accepted proposal's completion or a rejected one's near-δ rescore),
stage B's own share of its own limit (``stage_b_headroom_used``, never shown; the researcher's approval of
2026-10-12), which every replay of acceptance reads (``rules.headroom_eligible``).

M3's online gated arms (PREREG §7.5; ``rules.GATED_ARMS``; the researcher's answers of 2026-11-08 (night), Q1 and
Q2): F1's whole chain runs unchanged (greedy, purity, completion, the headroom rule); then, for a proposal that chain
would accept, the gate step (``harness.gated``) runs the gate's extra sandbox units in the attempt's slot and decides at
the gate's frozen rule. A proposal the gate stops stays valid, counts toward K and is not accepted (``gate_blocked``);
its window entry is F1's "rejected" text with its validation score, never the headroom rule's blocked text. The gate's
containers take the loop's infrastructure rule and count in ``cpu_seconds``, not in the headroom rule; every record of
a gated loop carries ``records.GATE_FIELDS``, and loop.json the gate's counts (``online_gate``).

Infrastructure (§8.5): an evaluation that Docker or the host fails is retried with a fresh launch up to
``MAX_INFRA_RETRIES`` times, then the loop pauses (``paused: infrastructure``). ``docker_down`` (the circuit
breaker, including the launch failure that trips it) and ``disk_low`` are not retried: the loop releases its slot,
waits at the session's gate (which probes the engine, or waits for disk) and runs the attempt again, reusing its
stored reply, so no LLM call is ever made again for an infrastructure condition. The container seconds of a
discarded evaluation count in the attempt's ``cpu_seconds``; the record's ``evaluations_discarded`` counts those
evaluations and ``stage_reached`` says how far the furthest got ("train", "predict" or "scored"; null if none), so
the replay can flag attempts re-run after an infrastructure condition (B3). The tally is kept in the attempt folder
(``discarded.json``) until the commit, so a re-run in a later session (after "docker unavailable", "paused:
infrastructure", a stop or a crash after the discard) still counts the earlier session's discards;
the raw ``infra`` event names the operation and kind, and the discarded evaluation's V and ``would_accept`` if it had
got that far.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from bottomless import risk

from . import extract, loopscore, prompt, records, rules, streams
from .evaluator import MAX_INFRA_RETRIES, EvalResult, Job
from .llm import TryHooks
from .proposer import (ControlProposal, ProposeRequest, Proposer, ProposerPaused, ProposerStopped, Reply,
                       incumbent_view, proposal_from_json, proposer_view)
from .mounts import artifacts_root, mount_root, opaque_id
from .seeds import fit_seed
from .starter import STARTER_CODE

# §8.5: infrastructure the loop waits out instead of retrying: it releases its slot, waits at the session's gate
# (which probes the engine while docker_down, and pauses while disk is low), then runs the attempt again (a stored
# usable reply is reused, never asked again)
WAIT_REASONS = {"docker_down": "docker", "disk_low": "disk"}
INFRA_WAIT_S = 30.0
MAX_UNUSABLE_TRIES = 6
FAULT_POINTS = ("after_request", "during_call", "after_response", "after_extract", "mid_train", "after_arrays",
                "after_commit")
REPLY_KINDS = ("llm", "scripted")  # proposals whose code is reply text (store_predictions "llm")
# B3: how far an evaluation got before an infrastructure condition discarded it ("scored": V and would_accept known)
STAGES_REACHED = ("train", "predict", "scored")
DISCARDED = "discarded.json"  # B3: the pending attempt's tally, kept across sessions until its commit


def discarded_stage(op: str, partial: "_Outcome | None") -> str:
    """The ``stage_reached`` of a discarded evaluation: "scored" once its scores exist (purity, CV, completion and
    near-δ containers run after scoring), "predict" once it was fitted, else "train"."""
    if partial is not None and partial.fields.get("V_ll") is not None:
        return "scored"
    return "train" if op == "fit" else "predict"


def stores_predictions(spec) -> bool:
    """Whether a loop keeps pred.npy for its valid proposals (§5.8): all of them under "all"; under "llm" those of
    proposers whose code is reply text (LLM code cannot be refit identically later; controls can)."""
    return spec.store_predictions == "all" or (spec.store_predictions == "llm" and spec.proposer.kind in REPLY_KINDS)


class LoopPaused(RuntimeError):
    """An infrastructure or API condition: the attempt stays pending; a later session resumes it. ``reason`` is a
    fixed code ("infrastructure" or "api") for committed records; the message (host-side detail) stays in raw. The
    reasons "docker" and "disk" (``WAIT_REASONS``) are waited out within the session instead."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class LoopBusy(RuntimeError):
    """Another live process holds this loop's lock."""


class IncumbentDamaged(RuntimeError):
    """The committed incumbent's arrays or artifact do not match its record: stop and investigate."""


class HarnessError(RuntimeError):
    """A harness bug (for example a rebuilt prompt that differs from the stored request): stop."""


class _Infra(Exception):
    def __init__(self, r: EvalResult, partial: "_Outcome | None" = None):
        super().__init__(f"{r.op}: {r.kind}: {r.detail}")
        self.result, self.partial = r, partial  # how far the discarded evaluation had got


@dataclass
class LoopEnv:
    """What a loop shares with its runner."""
    run_id: str
    raw_dir: Path  # results/raw/loops/<run_id>
    local: Path  # LOCAL
    draw: Any  # starter.DrawData
    stream: streams.Stream
    starter: Any  # starter.StarterCache
    key: bytes
    evaluator: Any
    slots: Any
    gate: Callable[[], str | None] = lambda: None  # an exit reason before a new attempt (STOP, deadline), or None
    on_state: Callable[[str, dict], None] = lambda loop_id, state: None
    on_event: Callable[[dict], None] = lambda event: None
    budget: Any = None  # budget.Budget for paid proposers (scripted and control proposers make no paid call)
    mount: Path | None = None  # MOUNT (mounts.mount_root; None: <local>/mnt, as with a LOCAL override in tests)


@dataclass
class _Outcome:
    status: str = "valid"
    stage: str | None = None
    kind: str | None = None
    failed_at: str | None = None
    detail: str | None = None
    stderr: str = ""
    fields: dict = field(default_factory=dict)
    rows: dict | None = None
    inc_rows: dict | None = None
    pred_full: np.ndarray | None = None  # stream order
    feedback: rules.Feedback | None = None
    would_accept: bool | None = None
    accepted: bool = False
    blocked: bool = False  # §4.6: valid, but the predict headroom rule keeps it from acceptance
    gate: dict | None = None  # a gated arm's verdict and its record fields (records.GATE_FIELDS), when the gate ran
    x: dict = field(default_factory=dict)  # execution fields of the record
    handle: Any = None

    def fail(self, stage: str, kind: str, detail: str | None, stderr: str = "", failed_at: str | None = None):
        self.status, self.stage, self.kind, self.detail, self.stderr, self.failed_at = \
            "failed", stage, kind, detail, stderr or "", failed_at
        return self


def _sha(text: str) -> str:
    return extract.sha256_text(text)


class _Tries(TryHooks):
    """One paid attempt's per-try commit protocol (§8.3)."""

    def __init__(self, loop: "Loop", a: int, ad: Path, pr: prompt.Prompt, t_next: int):
        self.loop, self.a, self.ad, self.pr, self.t_next = loop, a, ad, pr, t_next

    def before_try(self, i: int) -> None:
        lp = self.loop
        lp.env.budget.before_call(lp.spec, self.a, i, self.pr.n_bytes)  # the hard guard, before anything is sent
        lp._write_request(self.a, self.ad, i, self.pr, self.t_next)
        lp.fault("after_request", self.a)

    def on_body(self, i: int, body: dict, seconds: float) -> None:
        lp = self.loop
        records.write_json(self.ad / f"response-{i}.json",
                           lp.proposer.stored_response(i, body, seconds, self.pr.n_bytes), lp.tmp)
        lp.fault("after_response", self.a)

    def on_result(self, i: int, result) -> None:
        lp = self.loop
        lp.env.budget.record_call(lp.spec, self.a, i, result, self.pr.n_bytes)
        if getattr(result, "tier_mismatch", False):  # B1: recorded and reported, the attempt goes on
            lp.env.on_event({"event": "tier_mismatch", "loop_id": lp.spec.loop_id, "a": self.a, "try": i,
                             "tier_requested": result.tier_requested, "served_tier": result.served_tier,
                             "priced_tier": result.service_tier})

    def on_error(self, i: int, error) -> None:
        self.loop.env.budget.record_error(self.loop.spec, self.a, i, error, self.pr.n_bytes)

    def end_try(self, i: int) -> None:
        self.loop.env.budget.end_call(self.loop.spec, self.a, i)


class Loop:
    def __init__(self, spec, env: LoopEnv, proposer: Proposer, fault: Callable[[str, int], None] | None = None):
        if not spec.is_pinned():
            raise ValueError(f"{spec.loop_id}: the spec must be pinned before it runs")
        if getattr(proposer, "persists_tries", False) and env.budget is None:
            raise ValueError(f"{spec.loop_id}: a paid proposer needs the budget guard (LoopEnv.budget)")
        bad = spec.not_implemented()
        if bad:
            raise NotImplementedError(f"{spec.loop_id}: not implemented in this harness version: {bad}")
        self.spec, self.env, self.proposer, self._fault = spec, env, proposer, fault
        self.dir = Path(env.raw_dir) / "loops" / spec.loop_id
        self.log, self.tmp = self.dir / "proposals.jsonl", self.dir / "tmp"
        # B2: artifacts under MOUNT/a/<opaque run+loop>/<opaque run+loop+a>; identity.json (never mounted) names them
        mount = Path(env.mount) if env.mount is not None else mount_root(local=env.local)
        self.art_root = artifacts_root(mount) / opaque_id(env.run_id, spec.loop_id)
        dd = env.draw
        self.layout, self.n_classes = dd.layout, dd.n_classes
        self.rule = rules.rule_for(spec.arm, accept_precision=spec.accept_precision, f3_eta_mult=spec.f3_eta_mult,
                                   feedback_digits=spec.feedback_digits)
        self.ps = prompt.settings_from_spec(spec)
        self.system = prompt.render_system(self.ps, dd.train.X.shape[1], dd.n_classes, prompt.data_summary(
            dd.train.X, dd.train.y, dd.n_classes, spec.feedback_digits)) if proposer.needs_prompt else None
        self.full = spec.full_scoring == "all"
        self.m = None if self.full else self.layout.m_n(spec.prefix_rows, spec.shadow_R, spec.n_val)
        self.records: list[dict] = []
        self.a = self.t = self.k = 0
        # attempt -> {cpu, n, stage} of its evaluations an infrastructure condition discarded (B3); mirrored in the
        # attempt folder's discarded.json, so a re-run in a later session still counts them
        self._discarded: dict[int, dict] = {}
        self.online_gate = None  # M3's online gated arms (PREREG §7.5): the gate step after F1's chain
        if rules.is_gated(spec.arm):
            from .gated import OnlineGate

            self.online_gate = OnlineGate(self)

    # helpers --------------------------------------------------------------------------------------------------
    def fault(self, point: str, a: int) -> None:
        if self._fault is not None:
            self._fault(point, a)

    def adir(self, a: int) -> Path:
        return self.dir / "attempts" / f"a{a:04d}"

    def rel(self, path: Path) -> str:
        return Path(path).relative_to(self.dir).as_posix()

    def _state(self, state: str) -> None:
        recs = self.records
        self.env.on_state(self.spec.loop_id, {
            "state": state, "attempt": self.a, "valid": self.t, "k": self.k,
            "accepted": sum(bool(r["accepted"]) for r in recs if r["a"] > 0),
            "failures": sum(r["status"] == "failed" for r in recs),
            "spend": float(sum(r.get("llm_cost_usd") or 0.0 for r in recs))})

    def _identity(self, a: int) -> dict:
        s, p = self.spec, self.spec.proposer
        return dict(run_id=self.env.run_id, loop_id=s.loop_id, namespace=s.namespace, instance_id=s.instance_id,
                    card_hash=s.card_hash, draw=s.draw, n_val=s.n_val, arm=s.arm, disclosure=s.disclosure, K=s.K,
                    proposer_label=p.label, eval_mode=p.eval_mode, a=a, rule=self.rule.name,
                    seed_policy=s.fit_seed_policy, oracle_max_err=float(self.env.draw.scoring.oracle_max_err))

    def _summary(self, rec: dict, rows: dict | None) -> rules.ScoreSummary:
        return rules.ScoreSummary(V_ll=rec.get("V_ll"), v_rows=None if rows is None else rows.get("v_ll"),
                                  cv_ll=rec.get("cv_ll"))

    def _score(self, pred: np.ndarray, m: int | None, parent: dict | None) -> loopscore.Scored:
        s = self.spec
        return loopscore.score_stream(pred, self.layout, self.env.stream.perm, self.env.draw.scoring, s.n_val, m=m,
                                      shadow_R=s.shadow_R, prefix_rows=s.prefix_rows if m is None else None,
                                      parent=parent, delta_headroom=s.delta_headroom if parent is not None else None)

    def _commit(self, rec: dict) -> None:
        records.check_record(rec)
        rec["committed_utc"] = records.utc_now()
        try:
            records.append_jsonl(self.log, rec)
        except BaseException:
            try:
                records.open_jsonl(self.log)  # the owner repairs a torn tail after a failed append
            except OSError as e:
                self.env.on_event({"event": "open_jsonl_failed", "loop_id": self.spec.loop_id, "error": str(e)})
            raise
        self.records.append(rec)

    # run and resume -------------------------------------------------------------------------------------------
    def run(self) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        lock = self.dir / "lock.json"
        if not records.take_lock(lock, purpose="loop", run_id=self.env.run_id, loop_id=self.spec.loop_id):
            raise LoopBusy(f"{self.spec.loop_id} is held by {records.lock_holder(lock)}")
        try:
            self._spec_file()
            records.open_jsonl(self.log)
            committed = records.read_jsonl(self.log)
            if not committed:
                self._state("waiting_slot")
                own = getattr(self.proposer, "index0", None)
                p0 = own() if own is not None else None
                if p0 is not None:  # a control whose start is its own model (C2's base model, §6.1)
                    try:
                        self._commit_index0_control(p0)
                    except LoopPaused as e:  # infrastructure kept index 0 from being evaluated: a later session
                        return self._exit(f"paused: {e.reason}", detail=str(e))
                else:
                    with self.env.slots.acquire(holder=f"{self.spec.loop_id}/a0"):  # §8.1: host scoring holds a slot
                        self._commit_index0()
                committed = list(self.records)
            self._restore(committed)
            if self.m is not None and self.env.evaluator.mode == "sandbox":
                # prefix stages are mounted into sandbox containers only (host controls read full/ by index, §5.2):
                # written once per draw and m, verified by this runner
                with self.env.slots.acquire(holder=f"{self.spec.loop_id}/stages"):
                    streams.ensure_stage(self.env.stream, self.m)
            if self.online_gate is not None and self.online_gate.needs_stage:  # the gate's own scoring stage
                with self.env.slots.acquire(holder=f"{self.spec.loop_id}/gate-stages"):
                    self.online_gate.prepare()
            while True:
                reason = self._stop_reason()
                if reason:
                    return self._exit(reason)
                try:
                    self._attempt(self.a + 1)
                except LoopPaused as e:
                    if e.reason in WAIT_REASONS.values():  # §8.5: wait at the gate, then run the attempt again
                        self.env.on_event({"event": "infra_wait", "loop_id": self.spec.loop_id, "a": self.a + 1,
                                           "reason": e.reason})
                        self._state("paused")
                        reason = self._wait(INFRA_WAIT_S)
                        if reason:
                            return self._exit(reason, detail=str(e))
                        continue
                    return self._exit(f"paused: {e.reason}", detail=str(e))
                except ProposerStopped as e:  # no new calls; the attempt stays pending
                    return self._exit(e.exit_reason, detail=str(e))
                except ProposerPaused as e:
                    self.env.on_event({"event": "api_pause", "loop_id": self.spec.loop_id, "a": self.a + 1,
                                       "reason": e.reason, "wait_s": e.wait_s})
                    self._state("paused")
                    reason = self._wait(e.wait_s)
                    if reason:
                        return self._exit(reason, detail=str(e))
        finally:
            if not records.release_lock(lock):
                self.env.on_event({"event": "release_lock_failed", "loop_id": self.spec.loop_id, "lock": str(lock)})

    def _spec_file(self) -> None:
        from .config import check_resume

        path = self.dir / "spec.json"
        if path.exists():
            check_resume(records.read_json(path), self.spec)
        else:
            records.write_json(path, self.spec.to_json(), self.tmp)

    def _stop_reason(self) -> str | None:
        return rules.stop_reason(self.k, self.a, self.spec.K, self.spec.max_attempts) or self.env.gate()

    def _wait(self, seconds: float, poll_s: float = 5.0) -> str | None:
        """Wait ``seconds`` before trying a paused attempt again; the session's gate can end the wait."""
        deadline = time.monotonic() + seconds
        while True:
            reason = self.env.gate()
            left = deadline - time.monotonic()
            if reason or left <= 0:
                return reason
            time.sleep(min(poll_s, left))

    def _exit(self, reason: str, detail: str | None = None) -> dict:
        """loop.json (raw): ``exit_reason`` is a fixed code; ``exit_detail`` keeps the host-side message."""
        st = self.env.starter.meta
        info = {"loop_id": self.spec.loop_id, "exit_reason": reason, "exit_detail": detail,
                "done": reason in ("done", "truncated"), "truncated": reason == "truncated", "K_reached": self.k,
                "attempts": self.a, "valid": self.t,
                "accepted": sum(bool(r["accepted"]) for r in self.records if r["a"] > 0),
                "failures": sum(r["status"] == "failed" for r in self.records),
                "cpu_seconds": float(sum(r.get("cpu_seconds") or 0.0 for r in self.records)),
                "llm_cost_usd": float(sum(r.get("llm_cost_usd") or 0.0 for r in self.records)),
                "tier_mismatches": self.env.budget.tier_mismatches(self.spec.loop_id) if self.env.budget else 0,
                "final_incumbent": self.inc_rec["a"] if self.records else None,
                "sigma0_ll": st["sigma0_ll"], "sigma0_err": st["sigma0_err"],
                "T_0": self.records[0]["T_ll"] if self.records else st["T_ll"],  # index 0 (C2: its base model)
                "starter_cache": Path(self.env.starter.path).name, "updated_utc": records.utc_now()}
        if self.online_gate is not None:  # a gated arm's gate counts (PREREG §7.5); other loops' loop.json as before
            info["online_gate"] = self.online_gate.summary(self.records)
        records.write_json(self.dir / "loop.json", info, self.tmp)
        self._state("done" if info["done"] else "paused")
        return info

    def _restore(self, committed: list[dict]) -> None:
        if [r["a"] for r in committed] != list(range(len(committed))):
            raise records.RecordsDamaged(f"{self.log}: attempt indices are not 0..{len(committed) - 1}")
        self.records = list(committed)
        inc = [r for r in committed if r["accepted"]][-1]
        rows = records.read_arrays(self.dir / f"incumbent-a{inc['a']:04d}.npz")
        for f, key in (("V_ll", "v_ll"), ("V2_ll", "v2_ll"), ("TR_ll", "tr_ll")):
            if float(rows[key].mean()) != inc[f]:
                raise IncumbentDamaged(f"{self.spec.loop_id}: incumbent a{inc['a']} arrays do not match its {f}")
        if inc["artifact_path"]:
            model = Path(inc["artifact_path"]) / "model" / "model.pkl"
            if not model.is_file() or hashlib.sha256(model.read_bytes()).hexdigest() != inc["artifact_sha256"]:
                raise IncumbentDamaged(f"{self.spec.loop_id}: incumbent a{inc['a']} artifact is missing or changed")
        self.inc_rec, self.inc_rows = inc, rows
        self.inc_code = (self.adir(inc["a"]) / "train.py").read_text(encoding="utf-8")
        last = committed[-1]
        self.a, self.k = last["a"], last["k"]
        self.t = max(r["t"] for r in committed if r["t"] is not None)
        self.proposer.restore([self._view(r) for r in committed])
        self._cleanup(keep=inc["a"])

    def _view(self, rec: dict) -> dict:
        return proposer_view(rec, self.spec.proposer.kind)

    def _cleanup(self, keep: int) -> None:
        """Remove superseded incumbent arrays and artifacts (also those a crash after a commit left behind)."""
        for f in self.dir.glob("incumbent-a*.npz"):
            if f.name != f"incumbent-a{keep:04d}.npz":
                f.unlink(missing_ok=True)
        if self.art_root.exists():
            for d in self.art_root.iterdir():
                if d.is_dir() and d.name != self.art_name(keep):
                    shutil.rmtree(d, ignore_errors=True)

    def _discards(self, a: int) -> dict:
        """Attempt ``a``'s tally of discarded evaluations (B3), read from its folder on first use, so evaluations an
        earlier session discarded still count when a later session commits the attempt."""
        d = self._discarded.get(a)
        if d is None:
            path = self.adir(a) / DISCARDED
            d = records.read_json(path) if path.exists() else {"cpu": 0.0, "n": 0, "stage": None}
            self._discarded[a] = d
        return d

    def art_name(self, a: int) -> str:
        return opaque_id(self.env.run_id, self.spec.loop_id, f"a{a:04d}")

    def _art_identity(self) -> None:
        """The readable identity of the loop's opaque artifact folders (B2), next to them and never mounted."""
        path = self.art_root / "identity.json"
        if not path.exists():
            records.write_json(path, {"run_id": self.env.run_id, "loop_id": self.spec.loop_id,
                                      "attempt_folder": "config.opaque_id(run_id, loop_id, 'a%04d' % a)",
                                      "created_utc": records.utc_now()}, self.art_root.parent / "tmp")

    def _commit_index0(self) -> None:
        """Index 0: the draw's cached starter, scored for this loop's n (same T_0 and σ0 for every n and arm)."""
        st, s, dd = self.env.starter, self.spec, self.env.draw
        if st.meta.get("perm_sha256") != streams.perm_hash(self.env.stream.perm):  # its predictions are in stream order
            raise HarnessError(f"{s.loop_id}: the starter cache {Path(st.path).name} was built on another stream "
                               f"permutation than {self.env.stream.name}")
        sc = self._score(st.pred, None, None)
        rows = dict(sc.rows)
        fields = dict(sc.fields)
        if st.cv_oof is not None:
            rows["cv_oof_ll"] = risk.log_loss_rows(dd.train.y, st.cv_oof)
            fields["cv_ll"], fields["cv_fold_ll"] = st.meta["cv_ll"], st.meta["cv_fold_ll"]
        ad = self.adir(0)
        records.write_atomic(ad / "train.py", STARTER_CODE, self.tmp)
        records.write_arrays(ad / "arrays.npz", rows, self.tmp)
        records.write_incumbent(self.dir / "incumbent-a0000.npz", rows, self.tmp)
        inc_text = self.rule.incumbent_text(rules.ScoreSummary(V_ll=fields["V_ll"], cv_ll=fields.get("cv_ll")))
        now = records.utc_now()
        rec = records.new_record(
            **self._identity(0), proposer_kind="starter", t=0, k=0, parent_attempt=None, incumbent_after=0,
            created_utc=now, proposal_sha256=_sha(STARTER_CODE), executed_sha256=_sha(STARTER_CODE),
            code_bytes=len(STARTER_CODE.encode()), code_path=self.rel(ad / "train.py"),
            summary=prompt.STARTER_SUMMARY, summary_source="harness", static_flags=[], fit_seed=st.fit_seed,
            status="valid", shown_text=prompt.shown_starter(inc_text), redactions=0, accepted=True,
            arrays_path=self.rel(ad / "arrays.npz"), cpu_seconds=0.0, llm_cost_usd=0.0, evaluations_discarded=0,
            **(self.online_gate.no_verdict() if self.online_gate is not None else {}),
            **{k: v for k, v in fields.items() if k in records.FIELDS and k != "oracle_max_err"})
        # the shared starter's own seed policy and evaluator mode, whatever this loop's (starter.py)
        rec["seed_policy"], rec["eval_mode"] = st.meta["seed_policy"], st.meta["eval_mode"]
        self._commit(rec)

    def _commit_index0_control(self, p: ControlProposal) -> None:
        """Index 0 of a control whose start is its own model (``proposer.index0()``; C2's base model, §6.1): fitted
        like an attempt, predicted on the full stream, scored without a parent and committed accepted (its kind is
        ``<kind>-base``, records.INDEX0_KINDS). It cannot fail: a failure is a harness problem, never a proposal's."""
        s, env, dd = self.spec, self.env, self.env.draw
        kind = f"{s.proposer.kind}-base"
        if kind not in records.INDEX0_KINDS or p.seed is None:
            raise HarnessError(f"{s.loop_id}: index 0 of a {s.proposer.kind} control must be a {kind} with its seed")
        ad = self.adir(0)
        ad.mkdir(parents=True, exist_ok=True)
        records.write_json(ad / "proposal.json", p.to_json(), self.tmp)
        records.write_atomic(ad / "train.py", p.train_py, self.tmp)
        jb = Job(label=s.loop_id, a=0, seed=p.seed, train=dd.train, n_classes=dd.n_classes, stream=env.stream,
                 limits=s.limits, predict_time=s.predict_time, cv_seconds=s.cv_seconds,
                 artifact_dir=self.art_root / self.art_name(0), factory=p.factory, params=p.params)
        self._art_identity()
        created = records.utc_now()
        with env.slots.acquire(holder=f"{s.loop_id}/a0") as slot:
            o = self._evaluate(jb, slot, 0, index0=True)
            o.x["slot_wait_seconds"] = slot.wait_seconds
            if o.status != "valid":
                env.evaluator.end(o.handle, keep_artifact=False)
                raise HarnessError(f"{s.loop_id}: index 0 ({kind}) failed: {o.stage}/{o.kind}: {o.detail}")
            records.write_arrays(ad / "arrays.npz", o.rows, self.tmp)
            records.write_incumbent(self.dir / "incumbent-a0000.npz", o.inc_rows, self.tmp)
            self.fault("after_arrays", 0)
            env.evaluator.end(o.handle, keep_artifact=True)
        summary, _ = prompt.clean_summary(p.summary)
        inc_text = self.rule.incumbent_text(rules.ScoreSummary(V_ll=o.fields["V_ll"], cv_ll=o.fields.get("cv_ll")))
        x, d = o.x, self._discards(0)
        self._discarded.pop(0, None)
        rec = records.new_record(
            **{**self._identity(0), "seed_policy": p.seed_policy}, proposer_kind=kind, t=0, k=0, parent_attempt=None,
            incumbent_after=0, created_utc=created, proposal_sha256=_sha(p.train_py), executed_sha256=None,
            code_bytes=len(p.train_py.encode("utf-8")), code_path=self.rel(ad / "train.py"), summary=summary,
            summary_source="control", static_flags=[], fit_seed=p.seed, status="valid",
            shown_text=prompt.shown_valid(0, summary, inc_text.removeprefix(", ")), redactions=0, accepted=True,
            arrays_path=self.rel(ad / "arrays.npz"), artifact_path=x.get("artifact_path"),
            artifact_sha256=x.get("artifact_sha256"), llm_cost_usd=0.0, evaluations_discarded=d["n"],
            stage_reached=d["stage"],
            cpu_seconds=(x.get("cpu", 0.0) or 0.0) + (x.get("host_score_seconds", 0.0) or 0.0) + d["cpu"],
            **{f: x.get(f) for f in ("train_seconds", "predict_seconds", "predict_timeout_s", "cv_seconds_used",
                                     "train_rc", "predict_rc", "oom_killed", "launch_retries", "output_bytes",
                                     "slot_wait_seconds", "host_score_seconds", "host_fit_seconds",
                                     "host_predict_us_per_row", "untrusted_fit_seconds")},
            **{k: v for k, v in o.fields.items() if k in records.FIELDS and k != "oracle_max_err"})
        self._commit(rec)
        self.fault("after_commit", 0)

    # one attempt ----------------------------------------------------------------------------------------------
    def _attempt(self, a: int) -> None:
        s, env = self.spec, self.env
        dd = env.draw
        t_next, parent = self.t + 1, self.inc_rec
        ad = self.adir(a)
        ad.mkdir(parents=True, exist_ok=True)
        created = records.utc_now()
        seed = fit_seed(env.key, s.namespace, s.instance_id, s.draw, s.fit_seed_policy, t=t_next, loop_id=s.loop_id)
        self._state("waiting_api")
        pr = prompt.build(self.ps, self.system, self.records, parent, self.inc_code, self.k) \
            if self.proposer.needs_prompt else None
        proposal, tries = self._propose(a, ad, pr, t_next)
        own_seed = isinstance(proposal, ControlProposal) and proposal.seed is not None
        if own_seed:  # C2's seed swap: the proposal's own seed (§6.1), recorded with its policy
            seed = int(proposal.seed)
        base = dict(**self._identity(a), proposer_kind=s.proposer.kind, parent_attempt=parent["a"],
                    created_utc=created, fit_seed=seed, tries=tries, llm_cost_usd=0.0,
                    prompt_sha256=pr.sha256 if pr else None, prompt_bytes=pr.n_bytes if pr else None,
                    window_valid_shown=pr.window_valid_shown if pr else None,
                    window_failed_shown=pr.window_failed_shown if pr else None)
        if own_seed:
            base["seed_policy"] = proposal.seed_policy
        if isinstance(proposal, Reply) and "call" in proposal.meta:  # a paid response: its call and the ledger's
            base.update(proposal.meta["call"])
            base.update(env.budget.attempt_fields(s, a))
        if isinstance(proposal, Reply):
            ex = extract.extract(proposal.content, proposal.finish_reason, s.code_max_bytes, s.truncated_reply_valid)
            records.write_json(ad / "proposal.json", ex.to_json(), self.tmp)
            base.update(finish_reason=proposal.finish_reason, truncated_reply=ex.truncated_reply,
                        summary=ex.summary, summary_source=ex.summary_source, static_flags=ex.static_flags)
            self.fault("after_extract", a)
            if not ex.ok:
                shown, red = prompt.shown_failed(a, ex.summary, "reply", ex.kind, code_max_bytes=s.code_max_bytes)
                self._finish(a, base, _Outcome().fail("reply", ex.kind, ex.detail), shown, red, t_next)
                return
            code = ex.code
            job = dict(code=extract.executed_text(code, s.epilogue))
        else:
            code = proposal.train_py
            summary, source = prompt.clean_summary(proposal.summary)
            base.update(summary=summary, summary_source="control" if source == "reply" else source, static_flags=[])
            records.write_json(ad / "proposal.json", proposal.to_json(), self.tmp)
            job = dict(factory=proposal.factory, params=proposal.params)
        records.write_atomic(ad / "train.py", code, self.tmp)
        diff = list(difflib.unified_diff(self.inc_code.splitlines(keepends=True), code.splitlines(keepends=True),
                                         f"a{parent['a']:04d}/train.py", f"a{a:04d}/train.py"))
        records.write_atomic(ad / "diff.patch", "".join(diff), self.tmp)
        base.update(proposal_sha256=_sha(code), executed_sha256=_sha(job["code"]) if "code" in job else None,
                    code_bytes=len(code.encode("utf-8")), code_path=self.rel(ad / "train.py"),
                    diff_path=self.rel(ad / "diff.patch"),
                    diff_added=sum(1 for x in diff if x.startswith("+") and not x.startswith("+++")),
                    diff_removed=sum(1 for x in diff if x.startswith("-") and not x.startswith("---")))
        jb = Job(label=s.loop_id, a=a, seed=seed, train=dd.train, n_classes=dd.n_classes, stream=env.stream,
                 limits=s.limits, predict_time=s.predict_time, cv_seconds=s.cv_seconds,
                 artifact_dir=self.art_root / self.art_name(a), **job)
        self._art_identity()
        self._state("waiting_slot")
        with env.slots.acquire(holder=f"{s.loop_id}/a{a}") as slot:
            o = self._evaluate(jb, slot, a)
            o.x["slot_wait_seconds"] = slot.wait_seconds
            files = self._persist(a, ad, o)
            self.fault("after_arrays", a)
            env.evaluator.end(o.handle, keep_artifact=o.accepted)
        base.update(files)
        if o.status == "failed":
            shown, red = prompt.shown_failed(a, base["summary"], o.stage, o.kind, stderr=o.stderr,
                                             code_max_bytes=s.code_max_bytes)
        elif o.blocked:  # §4.6: the fixed outcome text, no score and no timing value
            shown, red = prompt.shown_blocked(a, base["summary"], s.accept_predict_headroom), 0
        else:
            shown, red = prompt.shown_valid(a, base["summary"], o.feedback.text), 0
        if o.stderr:
            records.write_atomic(ad / "stderr.txt", o.stderr, self.tmp)  # raw log only; never shown as is
        self._finish(a, base, o, shown, red, t_next)

    def _write_request(self, a: int, ad: Path, i: int, pr: prompt.Prompt | None, t_next: int) -> None:
        """§3.1 step 2: messages, the request's parameters (the proposer's ``request_parameters``: for the LLM the
        call fields and the payload sent, without the messages), the prompt's sha256 and the try index."""
        params = getattr(self.proposer, "request_parameters", None)
        records.write_json(ad / "request.json", {"a": a, "try": i, "t_next": t_next, "k": self.k,
                                                 "parameters": params() if params is not None else None,
                                                 "messages": pr.messages if pr else None,
                                                 "prompt_sha256": pr.sha256 if pr else None,
                                                 "prompt_bytes": pr.n_bytes if pr else None,
                                                 "window_valid_shown": pr.window_valid_shown if pr else None,
                                                 "window_failed_shown": pr.window_failed_shown if pr else None,
                                                 "proposer": self.spec.proposer.label,
                                                 "created_utc": records.utc_now()}, self.tmp)

    def _propose(self, a: int, ad: Path, pr: prompt.Prompt | None, t_next: int):
        """The attempt's proposal: a stored usable response is reused; otherwise the request is (re)persisted and the
        proposer is asked once more as the next try."""
        paid = getattr(self.proposer, "persists_tries", False)
        if paid:  # the ledger records a crash skipped, before anything is reused or sent again
            self.env.budget.reconcile_attempt(self.spec, ad)
        for _ in range(MAX_UNUSABLE_TRIES):
            done = sorted(int(f.stem.split("-")[1]) for f in ad.glob("response-*.json"))
            for i in done:  # a paid response is parsed and checked again from its stored body
                stored_p = proposal_from_json(records.read_json(ad / f"response-{i}.json"))
                if stored_p.usable:
                    return stored_p, len(done)
            req = ad / "request.json"
            nxt = 0
            if req.exists():
                stored = records.read_json(req)
                if pr is not None and stored.get("prompt_sha256") != pr.sha256:
                    raise HarnessError(f"{self.spec.loop_id} a{a}: the rebuilt prompt differs from the stored request "
                                       f"(the code changed); refusing to send it")
                nxt = int(stored["try"]) + 1  # the stored try may have been sent: never reuse its index
            nxt = max([nxt] + [i + 1 for i in done])
            inc = incumbent_view(self.inc_rec, self.spec.proposer.kind)
            if paid:  # every HTTP try persists its request and response through the hooks
                proposal = self.proposer.propose(ProposeRequest(self.spec.loop_id, a, t_next, self.k, nxt,
                                                                pr.messages, inc,
                                                                tries=_Tries(self, a, ad, pr, t_next)))
                last = int(proposal.meta["try"])
                back = proposal_from_json(records.read_json(ad / f"response-{last}.json"))
                if back.usable:
                    return back, last + 1
                self.env.on_event({"event": "unusable_response", "loop_id": self.spec.loop_id, "a": a, "try": last,
                                   "problem": back.meta.get("problem")})
                continue
            self._write_request(a, ad, nxt, pr, t_next)
            self.fault("after_request", a)
            proposal = self.proposer.propose(ProposeRequest(self.spec.loop_id, a, t_next, self.k, nxt,
                                                            pr.messages if pr else None, inc))
            self.fault("during_call", a)
            resp = {**proposal.to_json(), "try": nxt, "received_utc": records.utc_now()}
            back = proposal_from_json(json.loads(records.dumps(resp)))  # what a resume reads back
            if isinstance(proposal, ControlProposal) and back != proposal:
                raise HarnessError(f"{self.spec.loop_id} a{a}: the control's parameters do not survive JSON "
                                   f"({str(proposal.params)[:200]}); the fit would differ from proposal.json")
            records.write_json(ad / f"response-{nxt}.json", resp, self.tmp)
            self.fault("after_response", a)
            if back.usable:
                return back, nxt + 1  # the persisted proposal, so a first run and a resume evaluate the same one
        raise LoopPaused("api", f"{MAX_UNUSABLE_TRIES} unusable responses for attempt {a}")

    def _evaluate(self, job: Job, slot, a: int, index0: bool = False) -> _Outcome:
        ev, retries = self.env.evaluator, 0
        while True:
            h = ev.begin(job, slot)
            try:
                o = self._run(h, a, index0, job=job, slot=slot)
            except _Infra as e:
                ev.end(h, keep_artifact=False)
                p = e.partial
                cpu = (e.result.seconds or 0.0) + ((p.x.get("cpu") or 0.0) + (p.x.get("host_score_seconds") or 0.0)
                                                   if p is not None else 0.0)
                reached = discarded_stage(e.result.op, p)
                d = self._discards(a)
                d["cpu"] += cpu  # counted in the record's cpu_seconds
                d["n"] += 1
                d["stage"] = max(d["stage"], reached, key=lambda st: STAGES_REACHED.index(st) if st else -1)
                records.write_json(self.adir(a) / DISCARDED, d, self.tmp)
                self.env.on_event({"event": "infra", "loop_id": self.spec.loop_id, "a": a, "detail": str(e),
                                   "op": e.result.op, "kind": e.result.kind, "discarded_cpu_seconds": round(cpu, 3),
                                   "stage_reached": reached,
                                   "discarded_V_ll": p.fields.get("V_ll") if p is not None else None,
                                   "discarded_would_accept": p.would_accept if p is not None else None})
                if e.result.kind in WAIT_REASONS:  # not a retry: no container may start until it clears
                    raise LoopPaused(WAIT_REASONS[e.result.kind], str(e)) from None
                retries += 1
                if retries > MAX_INFRA_RETRIES:
                    raise LoopPaused("infrastructure", str(e)) from None
                continue
            except BaseException:
                ev.end(h, keep_artifact=False)
                raise
            o.handle, o.x["launch_retries"] = h, retries
            return o

    def _run(self, h, a: int, index0: bool = False, job: Job | None = None, slot=None) -> _Outcome:
        """One evaluation. ``index0``: a control's own starting model, predicted on the full stream and scored
        without a parent; it is accepted as the starting incumbent (no feedback, no rule). ``job`` and ``slot``: the
        evaluation's, which a gated arm's gate step reads (the executed train.py and fit seed) and runs its units in."""
        ev, s, o = self.env.evaluator, self.spec, _Outcome()
        host = ev.mode == "host"
        full = self.full or index0

        def check(r: EvalResult) -> EvalResult:
            if r.status == "infra":
                raise _Infra(r, o)
            o.x["output_bytes"] = o.x.get("output_bytes", 0) + (r.output_bytes or 0)
            o.x["cpu"] = o.x.get("cpu", 0.0) + (r.seconds or 0.0)
            return r

        self._state("training")
        r = check(ev.fit(h))
        o.x.update(train_seconds=r.seconds, train_rc=r.rc, oom_killed=r.oom_killed,
                   untrusted_fit_seconds=r.untrusted_fit_seconds, artifact_path=r.artifact_path,
                   artifact_sha256=r.artifact_sha256, host_fit_seconds=r.seconds if host else None)
        self.fault("mid_train", a)
        if r.status != "ok":
            return o.fail("train", r.kind, r.detail, r.stderr)
        stage = "full" if full else "A"
        m = None if full else self.m
        self._state("predicting")
        r = check(ev.predict(h, stage, m))
        o.x.update(predict_seconds=r.seconds, predict_timeout_s=r.timeout_s, predict_rc=r.rc)
        rows_predicted = evaluator_rows(self.env.stream, stage, m)
        if host and r.seconds is not None:
            o.x["host_predict_us_per_row"] = 1e6 * r.seconds / rows_predicted
        if r.status != "ok":
            return o.fail("predict", r.kind, r.detail)
        o.x["_frac_main"] = rules.predict_fraction(r.seconds, r.timeout_s)  # §4.6: this container's share used
        pred = r.pred
        self._state("scoring")
        try:
            sc = self._timed_score(o, pred, m, parent=None if index0 else self.inc_rows)
        except loopscore.ScoreFailure as e:
            return o.fail("predict", e.kind, e.detail)
        o.fields, o.rows = dict(sc.fields), dict(sc.rows)
        if full:
            o.pred_full, o.inc_rows = pred, sc.rows
        if s.arm == "F0":
            r = check(ev.cv(h, self.env.draw.folds))
            o.x["cv_seconds_used"] = r.seconds
            if r.status != "ok":
                return o.fail("cv", r.kind, r.detail, r.stderr)
            try:
                oof = risk.check_proba(r.pred, self.layout.train, self.n_classes)
            except risk.InvalidPrediction as e:
                return o.fail("cv", "cv_invalid", str(e))
            cv_rows = risk.log_loss_rows(self.env.draw.train.y, oof)
            o.rows["cv_oof_ll"] = cv_rows
            folds = self.env.draw.folds
            o.fields.update(cv_ll=float(cv_rows.mean()),
                            cv_fold_ll=[float(cv_rows[folds == f].mean()) for f in range(int(folds.max()) + 1)])
        if index0:  # the starting incumbent: accepted by definition, no rule
            o.accepted = True
            return o
        child = rules.ScoreSummary(V_ll=o.fields["V_ll"], v_rows=sc.rows["v_ll"], cv_ll=o.fields.get("cv_ll"))
        fb = self.rule.feedback(child, self._summary(self.inc_rec, self.inc_rows))
        o.feedback, o.would_accept = fb, fb.accepted
        o.fields["eta"] = fb.eta
        full_sc, b_fail = None, None
        if not self.full and o.fields["near_delta"]:  # §5.4: rescore near δ at once, with the same artifact
            full_sc, b_fail = self._stage_b(h, o, pred, check)
        if not host:
            self._purity(h, a, o, stage, pred, fb.accepted, check)
            if o.status == "failed":
                return o
        if not self.full:
            if fb.accepted and full_sc is None and b_fail is None:  # complete before acceptance
                full_sc, b_fail = self._stage_b(h, o, pred, check)
            label_full = rules.label_on_full_set(o.fields["near_delta"], fb.accepted, s.full_scoring)
            if full_sc is not None:
                o.fields["dT_full"] = full_sc.fields["dT_ll"]
                if label_full:
                    near = o.fields["near_delta"]
                    o.fields.update({k: v for k, v in full_sc.fields.items() if k not in ("cv_ll", "cv_fold_ll")},
                                    near_delta=near, dT_full=full_sc.fields["dT_ll"])
                    o.rows.update({k: v for k, v in full_sc.rows.items()})
                o.inc_rows = full_sc.rows
            elif b_fail is not None:
                if fb.accepted:
                    return o.fail("predict", rules.completion_failure_kind(b_fail), f"completion: {o.detail or b_fail}",
                                  failed_at="completion")
                o.fields["label_status"] = "unresolved"
                o.detail = f"near-delta rescore: {b_fail}"
        # §4.6: the predict headroom rule; a valid proposal over it stays valid and is not accepted (the arm's rule
        # then applies among the eligible proposals: the incumbent stays the parent)
        o.blocked = rules.headroom_blocks(self._headroom_used(o), s.accept_predict_headroom)
        o.accepted = bool(fb.accepted) and not o.blocked
        if self.online_gate is not None and o.accepted:  # PREREG §7.5 (Q1): the gate, after F1's whole chain
            self._gate(a, o, child, job, slot)
        return o

    def _gate(self, a: int, o: _Outcome, child: rules.ScoreSummary, job: Job, slot) -> None:
        """A gated arm's gate step (``harness.gated``) on a proposal F1's chain would accept: its units run in this
        evaluation's slot; every gate container's result takes this loop's infrastructure rule (an infrastructure
        condition discards the whole evaluation, as any other container's does: ``_evaluate``) and counts in the
        attempt's CPU. The verdict decides the acceptance; a proposal the gate stops is shown F1's "rejected" text with
        its validation score (Q2)."""
        def meter(r: EvalResult) -> None:
            if r.status == "infra":
                raise _Infra(r, o)
            o.x["cpu"] = o.x.get("cpu", 0.0) + (r.seconds or 0.0)

        self._state("gating")
        o.gate = self.online_gate.decide(a, job, slot, meter)
        o.accepted = bool(o.gate["gate_accept"])
        o.feedback = self.rule.gate_feedback(child, o.feedback, o.accepted)

    def _headroom_used(self, o: _Outcome) -> float | None:
        """§4.6: the largest share of its own limit used by a predict container whose result decides this proposal's
        acceptance: the full-stream container (full scoring) or stage A (prefix scoring), and, for a proposal the
        arm's rule would accept, its stage-B completion too (prefix scoring; the near-δ rescore is that completion
        when it ran first). Not counted: a near-δ rescore of a proposal the rule rejects (it decides the label, not
        the acceptance), the purity container and the CV containers (checks of their own, whose time-out already
        fails the proposal). None when no deciding container finished."""
        fractions = [o.x.get("_frac_main")]
        if o.would_accept and not self.full:
            fractions.append(o.x.get("_frac_B"))
        return rules.predict_headroom_used(fractions)

    def _timed_score(self, o: _Outcome, pred: np.ndarray, m: int | None, parent: dict | None) -> loopscore.Scored:
        """Score against the parent's rows (the incumbent's; None at index 0)."""
        t0 = time.perf_counter()
        try:
            return self._score(pred, m, parent)
        finally:
            o.x["host_score_seconds"] = o.x.get("host_score_seconds", 0.0) + time.perf_counter() - t0

    def _stage_b(self, h, o: _Outcome, pred_a: np.ndarray, check) -> tuple[loopscore.Scored | None, str | None]:
        """Predict stage B with the same artifact and score the merged full set; (scored, None) or (None, kind)."""
        r = check(self.env.evaluator.predict(h, "B", self.m))
        o.x["predict_seconds"] = (o.x.get("predict_seconds") or 0.0) + (r.seconds or 0.0)
        if r.status != "ok":
            o.detail = r.detail
            return None, "full_timeout" if r.kind == "predict_timeout" else "full_error"
        o.x["_frac_B"] = rules.predict_fraction(r.seconds, r.timeout_s)  # §4.6: stage B's share of its own limit
        pos_a, pos_b = self.env.stream.positions(self.m)
        merged = streams.merge_stages(pred_a, pos_a, r.pred, pos_b)
        try:
            sc = self._timed_score(o, merged, None, self.inc_rows)
        except loopscore.ScoreFailure as e:
            o.detail = e.detail
            return None, "full_error"
        o.pred_full = merged
        return sc, None

    def _purity(self, h, a: int, o: _Outcome, stage: str, pred: np.ndarray, would_accept: bool, check) -> None:
        """§9.3: every would-be-accepted proposal and a V-independent sample, before acceptance."""
        s, pu = self.spec, self.spec.purity
        # a gated arm draws F1's purity sample (rules.base_arm): F1's chain runs unchanged (PREREG §7.5, Q1)
        where = (self.env.key, s.namespace, s.instance_id, s.draw, rules.base_arm(s.arm), s.n_val, s.proposer.label, a)
        sampled, checked = rules.purity_plan(*where, max_attempts=s.max_attempts, sample_rate=pu["sample_rate"],
                                             check_accepted=pu["accepted"], would_accept=would_accept)
        o.x.update(purity_sampled=sampled, purity_checked=checked)
        if not checked:
            return
        positions = rules.purity_positions(*where, pred.shape[0], pu["rows"])
        r = check(self.env.evaluator.purity(h, stage, self.m, positions, pred[positions], chunk_rows=pu["chunk_rows"],
                                            tol=pu["tol"]))
        o.x.update(purity_ok=r.status == "ok", purity_max_diff=r.max_diff)
        if rules.purity_fails(r.status == "ok", pu["on_fail"]):
            o.fail("predict", "impure", r.detail)

    def _persist(self, a: int, ad: Path, o: _Outcome) -> dict:
        out = {}
        if o.rows is not None:
            records.write_arrays(ad / "arrays.npz", o.rows, self.tmp)
            out["arrays_path"] = self.rel(ad / "arrays.npz")
        if stores_predictions(self.spec) and o.status == "valid" and o.pred_full is not None:
            F = streams.unpermute(o.pred_full, self.env.stream.perm)
            records.write_atomic(ad / "pred.npy", lambda f: np.save(f, F, allow_pickle=False), self.tmp)
            out["pred_path"] = self.rel(ad / "pred.npy")
        if o.status == "valid" and o.accepted:
            records.write_incumbent(self.dir / f"incumbent-a{a:04d}.npz", o.inc_rows, self.tmp)
        if o.accepted and o.status == "valid" and o.x.get("artifact_path"):
            out["artifact_path"], out["artifact_sha256"] = o.x["artifact_path"], o.x["artifact_sha256"]
        return out

    def _finish(self, a: int, base: dict, o: _Outcome, shown: dict, redactions: int, t_next: int) -> None:
        s = self.spec
        valid = o.status == "valid"
        accepted = valid and o.accepted
        t = t_next if valid else None
        new_t = t_next if valid else self.t
        k = rules.counting_index(a, new_t, s.failures_count_toward_K)
        x = o.x
        d = self._discards(a)
        self._discarded.pop(a, None)
        cpu = (x.get("cpu", 0.0) or 0.0) + (x.get("host_score_seconds", 0.0) or 0.0) + d["cpu"]
        fb = o.feedback if valid else None
        blocked = valid and o.blocked
        if blocked:  # §4.6: what the proposer is shown is the fixed outcome text, no value (the scores stay)
            fb = rules.Feedback(None, prompt.blocked_text(s.accept_predict_headroom), False, fb.eta)
        gate = {}  # a gated arm's record fields (records.GATE_FIELDS); no other loop's records have them
        if self.online_gate is not None:
            gate = o.gate if valid and o.gate is not None else self.online_gate.no_verdict()
        rec = records.new_record(
            **base, t=t, k=k, incumbent_after=a if accepted else self.inc_rec["a"], status=o.status,
            failure_stage=o.stage, failure_kind=o.kind, failed_at=o.failed_at, failure_detail=o.detail,
            shown_text=shown, redactions=redactions,
            **{f: x.get(f) for f in ("train_seconds", "predict_seconds", "predict_timeout_s", "cv_seconds_used",
                                     "train_rc", "predict_rc", "oom_killed", "launch_retries", "output_bytes",
                                     "slot_wait_seconds", "host_score_seconds", "host_fit_seconds",
                                     "host_predict_us_per_row", "untrusted_fit_seconds", "purity_checked",
                                     "purity_sampled", "purity_ok", "purity_max_diff")},
            **{f: v for f, v in o.fields.items() if f in records.FIELDS and f not in base},
            feedback_value=fb.value if fb else None, feedback_text=fb.text if fb else None,
            would_accept=o.would_accept, accepted=accepted, cpu_seconds=cpu, evaluations_discarded=d["n"],
            stage_reached=d["stage"], predict_headroom_used=self._headroom_used(o),
            stage_b_headroom_used=o.x.get("_frac_B"),
            accept_blocked=rules.ACCEPT_BLOCKED_HEADROOM if blocked else None, **gate)
        self._commit(rec)
        self.fault("after_commit", a)
        self.a, self.t, self.k = a, new_t, k
        if accepted:
            self.inc_rec = rec
            self.inc_rows = records.read_arrays(self.dir / f"incumbent-a{a:04d}.npz")
            self.inc_code = (self.adir(a) / "train.py").read_text(encoding="utf-8")
            self._cleanup(keep=a)
        self.proposer.observe(self._view(rec))


def evaluator_rows(stream: streams.Stream, stage: str, m: int | None) -> int:
    from .evaluator import stage_rows

    return stage_rows(stream, stage, m)
