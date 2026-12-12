"""The Occam compress-and-reproduce gate (PLAN §8.3, scope as the researcher changed it on 2026-10-11; the PREREG
draft's section 7.3), with fresh-agent recovery as its B = 0 case (PLAN §8.2).

    uv run python -m gates.occam select --source-run <loop run> ... --design-config <run config> ...   # counts
    uv run python -m gates.occam run --run-id <gate run> --source-run <loop run> ... --design-config <run config> ...
        --settings <json> --paid [--max-edits N] [--max-usd X] [--workers 1-24] [--max-minutes 25] [--keep-streams]
    uv run python -m gates.occam decide --run-id <gate run>

``--workers``: at most the running machine's gate limit (amendment B13, ``common.gate_workers``): 24 on the 285H, 3 on
the N100. A worker mostly waits for the API; sandbox evaluations stay within the machine's slots (``harness.slots``,
6 on the 285H), and the provider's own request limit still applies.

For each edit of the evaluated set:
1. **Describe** (B > 0): a cheap LLM (the ``describer`` setting) writes a description of the diff (parent train.py →
   child train.py), cut to B tokens by a byte proxy (``bytes_per_token`` UTF-8 bytes per token; whole words).
2. **Reproduce**: a blind reproducer (the ``reproducer`` setting) implements it k = 3 times, each in a fresh context
   (one call each), given the loop's task facts, the training-data summary, the **parent** train.py and the
   description; B = 0 gives no description (fresh-agent recovery). It never sees a score, the history, the child's
   code or its summary line, and the loop's shown scores are redacted from everything it is given (``score_strings``).
3. Each reproduction's reply is extracted as the loop extracts a reply (``harness.extract``) and evaluated in the
   sandbox at the child's logged fit seed (``repro_seed`` "child"; "parent" takes the parent's), on the scoring
   stage, under the source loop's limits on the running machine (``common.unit_limits``: on another machine than the
   source loop's, its limits in N100 seconds times the running machine's factor; freeze-list row 90).
4. **Decision**: ΔV_j = V(parent, logged) − V(reproduction j) on the loop's n validation rows; accept iff the lower
   confidence bound of the ΔV_j is above 0 (``common.replicate_decision``).

**Scope** (2026-10-11; the selection as the researcher decided on 2026-10-15, PREREG freeze list item 1 and row 72,
a dated amendment to PLAN §8.3's "half the edits"): B ∈ {0, 32}, k = 3, on every greedy-accepted edit of the shared
loop sample (``common.loop_sample`` with ``loop_sample_seed``: half of the whole F1 loops of the design grid, 5 of the
10 draws in each (instance, n), drawn from the run config(s) given as ``--design-config``; the grid is the luna F1
grid, D1 and K = 100, by the settings' filter, row 47), the sample fresh-seed replay and training CV use too;
B ∈ {16, 64} and the Occam projection ("deploy the best reproduction instead of the original") on the exploratory
subsample inside it, taken edit by edit by a fixed-probability hash (``common.in_subsample`` with ``subsample_seed``
and ``subsample_probability``, about 500 edits expected). Both are known before M2, so a sampled loop's edits are
processed as soon as that loop is done; sampled loops not done (pending or abandoned) are left out, counted and
reported (rows 51, 55). The subsample's reproductions, every B, are scored on the full stream (``sub_stage``) so the
projection has T on the label rows; the others on the validation stage (``main_stage``).

Units (resumable, ``common.GateRun``): ``d/<edit>/B<B>`` (one describer call) and ``r/<edit>/B<B>/<j>/L<limits>``
(one reproducer call and one sandbox evaluation under those limits; the run's params hold its machine, and each unit
records both machines and its limits). A session runs every pending description first, then the reproductions
whose description exists. Paid calls go through ``gates.paid`` (no call without ``--paid``, the approved prompts, a
chosen model and the budget check). Refused on real records until PREREG is frozen (``common.prereg_guard`` with
``--prereg-version``).
"""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from harness import extract, prompt as loop_prompt, records, rules, runner, streams
from harness.config import APPROVED_IMAGE_ID
from harness.proposer import reply_from_result
from harness.slots import SlotPool, docker_rm, slots_root

from . import common, paid, prompts
from .common import Edit, GateRun, Refused, check_choice
from .paid import ModelSetting

GATE = "occam"
SUBSAMPLE_SEED = "bottomless-occam-subsample-v1"  # fixed and documented: the subsample's per-edit hash uses it
ROLES = ("occam-describer", "occam-reproducer")
ROLE_OF = {"describe": ROLES[0], "reproduce": ROLES[1]}  # a unit's kind -> its paid role

NOT_FROZEN = (
    "describer and reproducer models (decided, the researcher's decision of 2026-10-13): gpt-6-luna with the "
    "pilot's settings (gates.paid.LUNA)",
    "the prompt wording (approved by the researcher on 2026-10-13, gates/prompts.py APPROVED_VERSION)",
    "B (decided: PLAN §8.3 as changed on 2026-10-11, and freeze-list rows 6 and 70 on 2026-10-15): main_B = (0, 32), "
    "B = 32 the Occam gate and B = 0 fresh-agent recovery, and sub_B = (16, 64) exploratory; how B tokens are counted "
    "(decided, the researcher's answer of 2026-10-13 to wording question 1): a byte proxy, 4 UTF-8 bytes per token, "
    "whole words, so B means the same under every model's tokenizer",
    "k = 3 (PLAN); the LCB (decided, the researcher's decision of 2026-10-15, freeze-list row 46): 'replicates_t' "
    "over the k ΔV_j, alpha 0.05, threshold 0, the bound being the score; fewer than two usable reproductions give "
    "no bound (not accepted, ranked lowest); 'rows_z' was the alternative (the draft: 'PLAN does not state the LCB's "
    "form or level', 7.3)",
    "on_failure (decided, the researcher's decision of 2026-10-15, freeze-list row 72): a reproduction whose reply or "
    "run failed counts as ΔV = 0 ('zero', nothing recovered); 'exclude' and 'reject' were the alternatives",
    "the reproduction's seed (decided, row 72): the child's logged fit seed ('child'; 'parent' was the alternative); "
    "ΔV takes the parent's logged V at its own fit seed, so the two sides share one seed only when the parent's and "
    "the child's fit seeds are equal, which the default fit_seed_policy 'per_draw' gives (each unit records "
    "seeds_equal)",
    "the scoring stage (decided, row 72): 'validation' for the main set, 'full' for the subsample (the projection's "
    "T on the label rows), as compute_g1 costs them",
    "the selection (decided, the researcher's decision of 2026-10-15, freeze-list item 1 and row 72; a dated "
    "amendment to PLAN §8.3's 'half the edits'): every accepted edit of the shared loop sample, half of the whole F1 "
    "loops of the design grid (5 of the 10 draws in each (instance, n)) by a sha256 rank under the seed string "
    f"{common.LOOP_SAMPLE_SEED!r} (loop_sample_seed), shared with fresh-seed replay and training CV; the grid is the "
    "luna F1 grid (disclosures D1, Ks 100, proposer_models gpt-6-luna; row 47), other loops skipped; the "
    "exploratory subsample inside it edit by edit, sha256 under "
    f"{SUBSAMPLE_SEED!r} below the probability {common.SUBSAMPLE_PROBABILITY} (about 500 of the G1 projection's "
    "6,050 sampled edits); both known before M2 (the sample's loop ids are in the run's params, so a session on "
    "another sample is refused and decide reads the run's own); sampled loops not done are left out, counted and "
    "reported (rows 51, 55)",
    "the reference of ΔV_j (decided, the researcher's decision of 2026-10-13: kept; PREREG says so): the "
    "reproductions run at the loop's own fit seed and are compared with the parent's logged V at that seed, so the "
    "only noise Occam adds is re-implementation, while fresh-seed replay re-runs child and parent at new seeds (seed "
    "noise only); neither removes the noise of the validation rows the loop selected on, so H3's comparison of the "
    "two gates compares two separate noise sources",
    "the predict headroom rule (decided, 2026-10-13): when the source loop ran under it, the reproducer's prompt has "
    "the loop's headroom line and a reproduction over the rule counts as failed (headroom_failure)",
    "edit_set (decided, the researcher's decision of 2026-10-13): the logged accepted flag is primary, would_accept a "
    "sensitivity analysis; Occam's edits are the loop sample's, compared with each other gate on its own edits "
    "(gates.evaluate 'subsets', draft 7.1 flag 43); H3's Occam-vs-fresh-seed comparison is read on the edits both "
    "gates carry (rows 3 and 43), from the evaluator export's paired arrays (gates.evaluate 'pairs'; decided, the "
    "researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 7)",
    "score_strings (decided, row 72): the loop's shown scores are redacted from the parent code and the description "
    "given to the LLMs ('redact'; 'keep' was the alternative); either way the reproducer gets no score from the "
    "harness",
    "the reproductions' limits on a machine other than the source loop's (decided, the researcher's approval of "
    "2026-10-15, freeze-list row 90): as fresh-seed replay's (common.unit_limits: the source's limits in N100 seconds "
    "times the running machine's factor)",
    "the reproducer's figures on a machine-scaled spec (decided, the researcher's decision of 2026-10-15 on "
    "docs/prereg-open-items.md item 13): prompts.reproducer_figures fills the approved text with the figures the "
    "loop's own prompt stated, by harness.prompt.render_system's own rule (settings_from_spec, prompt_figures, "
    "check_figures, SCALED_SPEED_LINE), so a 285H loop's reproducer (factor 0.303) is told fit 90 s, a predict "
    "budget of about 1.6 s per 20,000 rows and the speed line's 1.8 s, as the loop was (before: the N100's rule, "
    "90.9, 1 and 6); the texts and PROMPT_VERSION are unchanged, and every N100 spec's reproducer prompt is byte for "
    "byte what it was (tests/fixtures/reproducer_prompts_d9a9fa3.json). Disclosed in PREREG (decided, the "
    "researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 7): when the N100 replays a 285H loop, "
    "its reproducer is told the loop's own figures (90 / 1.6 / 1.8) and the speed line's 'on this machine', although "
    "it runs on the N100 under limits worth the same amount of work (the source's limits in N100 seconds, row 90)",
    "edits whose code reads the clock (decided, the researcher's decision of 2026-10-15 on docs/prereg-open-items.md "
    "item 8; row 21): every edit is primary, and the reading without the clock-reading edits is a pre-specified "
    "sensitivity analysis, outside Holm and BH; an edit counts as clock-reading when the scan matches the child's "
    "or the parent's train.py on row 21's five names (time.time, perf_counter, monotonic, process_time, "
    "datetime.now; their _ns variants not added). The count's code is not built here: it may follow the freeze "
    "under item 12's four conditions",
    "the projection rule (decided, row 72; exploratory): deploy the reproduction with the lowest V among those that "
    "ran (PLAN: 'the best reproduction'; 'best' by V is this code's reading)",
)


@dataclass(frozen=True)
class OccamSettings:
    main_B: tuple = (0, 32)
    sub_B: tuple = (16, 64)
    k: int = 3
    loop_sample_seed: str = common.LOOP_SAMPLE_SEED
    subsample_seed: str = SUBSAMPLE_SEED
    subsample_probability: float = common.SUBSAMPLE_PROBABILITY
    main_stage: str = "validation"
    sub_stage: str = "full"
    repro_seed: str = "child"
    lcb_form: str = "replicates_t"
    alpha: float = 0.05
    threshold: float = 0.0
    on_failure: str = "zero"
    bytes_per_token: int = 4
    score_strings: str = "redact"
    describer: ModelSetting | None = paid.LUNA  # the researcher's choice, 2026-10-13
    reproducer: ModelSetting | None = paid.LUNA
    milestone: str = "M2"
    edit_set: str = "accepted"
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = common.GRID_DISCLOSURES  # with Ks and proposer_models: the luna F1 grid (row 47)
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS
    only_done_loops: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.k, int) or self.k < 2:
            raise ValueError("k must be an integer of at least 2")
        if not all(isinstance(b, int) and 0 <= b < 1000 for b in (*self.main_B, *self.sub_B)):
            raise ValueError("B values are integers in [0, 1000)")
        if set(self.main_B) & set(self.sub_B):
            raise ValueError("main_B and sub_B overlap")
        if not 0.0 <= self.subsample_probability <= 1.0:
            raise ValueError("subsample_probability must be in [0, 1]")
        check_choice("main_stage", self.main_stage, common.STAGES)
        check_choice("sub_stage", self.sub_stage, common.STAGES)
        check_choice("repro_seed", self.repro_seed, ("child", "parent"))
        check_choice("lcb_form", self.lcb_form, ("replicates_t", "rows_z"))
        check_choice("on_failure", self.on_failure, common.ON_FAILURE)
        check_choice("score_strings", self.score_strings, ("redact", "keep"))
        check_choice("edit_set", self.edit_set, common.EDIT_SETS)
        if self.k > 99:
            raise ValueError("k must be below 100 (the unit's ledger code)")


def settings_from_json(obj: dict | None) -> OccamSettings:
    obj = common.tuple_fields(dict(obj or {}), ("main_B", "sub_B", "arms", "proposer_kinds", "disclosures", "Ks",
                                                "proposer_models"))
    for f in ("describer", "reproducer"):
        if f in obj:
            obj[f] = ModelSetting.from_json(obj[f])
    unknown = sorted(set(obj) - set(OccamSettings.__dataclass_fields__))
    if unknown:
        raise Refused(f"occam settings: unknown keys {unknown}")
    return OccamSettings(**obj)


# selection and the unit plan --------------------------------------------------------------------------------------
def select(edits: list[Edit], sampled, s: OccamSettings) -> tuple[list[Edit], set[tuple]]:
    """(the evaluated edits: every edit of the sampled loops ``sampled``, the keys of the exploratory subsample
    within them). Each edit's membership depends only on its loop and its attempt, never on the other edits."""
    main = common.in_loop_sample(edits, sampled)
    return main, {e.key for e in main if common.in_subsample(e, s.subsample_seed, s.subsample_probability)}


@dataclass(frozen=True)
class Unit:
    id: str
    kind: str  # "describe" or "reproduce"
    edit: Edit
    B: int
    j: int | None
    stage: str | None
    exploratory: bool
    lim: common.UnitLimits | None = None  # a reproduction's limits on the run's machine (``common.unit_limits``)

    @property
    def code(self) -> int:
        """The unit's attempt number in the ledger: edit a × 100,000 + B × 100 + slot (0 the description, j + 1 a
        reproduction)."""
        return self.edit.a * 100_000 + self.B * 100 + (0 if self.kind == "describe" else self.j + 1)

    @property
    def describe_id(self) -> str:
        return f"d/{self.edit.edit_id}/B{self.B}"


def repro_id(e: Edit, B: int, j: int, lim: common.UnitLimits) -> str:
    """A reproduction's unit id: the edit, B, the replicate and the limits it runs under (``UnitLimits.id``)."""
    return f"r/{e.edit_id}/B{B}/{j}/L{lim.id[:16]}"


def plan(main: list[Edit], sub: set[tuple], s: OccamSettings, *, machine: str) -> list[Unit]:
    """The units of the evaluated edits on the machine of profile ``machine`` (its reproductions' limits)."""
    units = []
    for e in main:
        in_sub = e.key in sub
        lim = common.unit_limits(e.spec, machine)
        for B in s.main_B + (s.sub_B if in_sub else ()):
            stage = s.sub_stage if in_sub else s.main_stage
            explor = B in s.sub_B
            if B > 0:
                units.append(Unit(f"d/{e.edit_id}/B{B}", "describe", e, B, None, None, explor))
            units += [Unit(repro_id(e, B, j, lim), "reproduce", e, B, j, stage, explor, lim) for j in range(s.k)]
    return units


def _texts(e: Edit, s: OccamSettings) -> dict:
    """The parent code and the diff as a gate LLM may see them (the loop's shown scores redacted by default)."""
    parent, diff = e.parent.proposal_code(), e.diff_text()
    n = 0
    if s.score_strings == "redact":
        parent, n1 = prompts.redact(parent, e.feedback_strings)
        diff, n2 = prompts.redact(diff, e.feedback_strings)
        n = n1 + n2
    return {"parent": parent, "diff": diff, "redactions": n}


def headroom_failure(ev: common.EvalOut, spec) -> dict:
    """The predict headroom rule (§4.6) on a reproduction, when the source loop ran under it (the researcher's
    decision of 2026-10-13): a reproduction whose predict container used more than ``accept_predict_headroom`` of its
    time limit could not have been accepted by the loop, so it counts as a failed reproduction (nothing recovered;
    its rows stay stored). Returns the fields that override the unit record ({} when the rule does not apply)."""
    headroom = getattr(spec, "accept_predict_headroom", None)
    if ev.status != "ok" or not rules.headroom_blocks(ev.predict_fraction, headroom):
        return {}
    return {"status": "failed", "failure_stage": "predict", "failure_kind": rules.ACCEPT_BLOCKED_HEADROOM,
            "failure_detail": f"predict used {ev.predict_fraction:.3f} of its limit, over the rule's {headroom}"}


def repro_seed(e: Edit, s: OccamSettings) -> int:
    ref = e.child if s.repro_seed == "child" else e.parent
    if ref.fit_seed is None:
        raise common.EditDamaged(f"{e.edit_id}: the {s.repro_seed} record has no fit_seed")
    return int(ref.fit_seed)


def call_spec(e: Edit, role: str, proposer) -> paid.CallSpec:
    sp = e.spec
    return paid.CallSpec(f"gate-{GATE}/{e.source_run}/{e.loop_id}", proposer, f"gate-{GATE}", role, sp.instance_id,
                         int(sp.n_val), sp.namespace, int(sp.draw))


def call_dir(run_dir: Path, u: Unit) -> Path:
    """A unit's call folder (``a<code>``: the attempt number the ledger reads)."""
    return Path(run_dir) / "calls" / GATE / u.edit.source_run / u.edit.loop_id / f"a{u.code}"


class Session:
    """One Occam session's shared state: the paid session, the draws, the evaluator, the slots and the run."""

    def __init__(self, gr: GateRun, s: OccamSettings, ps: paid.PaidSession, draws: common.Draws, ev, slots, roots):
        self.gr, self.s, self.ps, self.draws, self.ev, self.slots, self.roots = gr, s, ps, draws, ev, slots, roots
        self._summaries: dict[tuple, str] = {}
        self._lock = threading.Lock()
        self.descriptions: dict[str, dict] = {}

    def call_dir(self, u: Unit) -> Path:
        return call_dir(self.gr.dir, u)

    def data_summary(self, e: Edit) -> tuple[str, int, int]:
        ctx = self.draws.get(e.spec)
        k = (e.spec.namespace, e.spec.instance_id, int(e.spec.draw), e.spec.feedback_digits)
        with self._lock:
            if k not in self._summaries:
                dd = ctx.dd
                self._summaries[k] = loop_prompt.data_summary(dd.train.X, dd.train.y, dd.n_classes,
                                                              e.spec.feedback_digits)
        return self._summaries[k], ctx.dd.train.X.shape[1], ctx.dd.n_classes

    # the two unit kinds -------------------------------------------------------------------------------------------
    def describe(self, u: Unit) -> dict:
        t = _texts(u.edit, self.s)
        msgs = prompts.describer_messages(t["diff"], u.B)
        out = self.ps.call("occam-describer", call_spec(u.edit, "occam-describer", self.ps.specs["occam-describer"]),
                           u.code, self.call_dir(u), msgs)
        raw = prompts.parse_description(out.result.content)
        text, cut = prompts.cut_to_tokens(raw, u.B, self.s.bytes_per_token)
        red = 0
        if self.s.score_strings == "redact":
            text, red = prompts.redact(text, u.edit.feedback_strings)
        records.write_json(self.call_dir(u) / "description.json", {"raw": raw, "description": text, "cut": cut},
                           self.gr.tmp)
        return {"unit": u.id, "kind": "describe", "edit": u.edit.edit_id, "B": u.B, "status": "ok",
                "description": text, "description_bytes": len(text.encode("utf-8")), "cut": cut,
                "redactions": t["redactions"] + red, "exploratory": u.exploratory, **paid.call_fields(out)}

    def reproduce(self, u: Unit) -> dict:
        e, spec = u.edit, u.edit.spec
        desc = None
        if u.B > 0:
            d = self.descriptions.get(u.describe_id)
            if d is None:
                raise common.GatePaused("order", f"{u.id}: its description is not recorded")
            desc = d["description"]
        t = _texts(e, self.s)
        summary, p, k = self.data_summary(e)
        msgs = prompts.reproducer_messages(prompts.reproducer_system(spec, p, k, summary), t["parent"], desc)
        if common.is_real_namespace(spec.namespace):  # the task facts name no dataset, column or class (before the call)
            common.check_real_facts([msgs[0]["content"]], summary, p, k, self.draws.rows.words(spec.instance_id),
                                    f"{u.id}: the reproducer's system message")
        out = self.ps.call("occam-reproducer", call_spec(e, "occam-reproducer", self.ps.specs["occam-reproducer"]),
                           u.code, self.call_dir(u), msgs)
        base = {"unit": u.id, "kind": "reproduce", "edit": e.edit_id, "B": u.B, "j": u.j, "stage": u.stage,
                "exploratory": u.exploratory, "redactions": t["redactions"], "seed": repro_seed(e, self.s),
                "seeds_equal": e.child.fit_seed == e.parent.fit_seed, **u.lim.record(),
                **paid.call_fields(out)}
        reply = reply_from_result(out.result, out.try_index)
        ex = extract.extract(reply.content, reply.finish_reason, spec.code_max_bytes, spec.truncated_reply_valid)
        if not ex.ok:
            return {**base, "status": "failed", "failure_stage": "reply", "failure_kind": ex.kind}
        code = extract.executed_text(ex.code, spec.epilogue)
        records.write_atomic(self.call_dir(u) / "train.py", ex.code, self.gr.tmp)
        m = common.stage_m(u.stage, spec, common.layout_of(self.draws.data, spec))
        ctx = self.draws.get(spec)
        self.draws.stage(ctx, m)
        job = common.make_job(f"gate-occam-{common.short_id(u.id)[:12]}", repro_seed(e, self.s), code, ctx, u.lim,
                              common.artifact_dir(self.roots.local, self.roots.mount, self.gr.run_id, u.id))
        with self.slots.acquire(holder=f"gate-{self.gr.run_id}/{common.short_id(u.id)[:12]}") as slot:
            ev = common.evaluate(self.ev, job, slot, ctx, op="predict", stage=u.stage, m=m, on_event=self.gr.event)
        rec = {**base, "executed_sha256": common.sha256_text(code), "summary": ex.summary,
               "static_flags": ex.static_flags, **ev.record(), **headroom_failure(ev, spec)}
        if ev.rows is not None:
            path = self.gr.dir / "arrays" / f"{common.short_id(u.id)}.npz"
            common.save_rows(path, ev.rows, self.gr.tmp)
            rec["arrays"] = path.relative_to(self.gr.dir).as_posix()
        return rec


def _evaluator(roots, evaluator, token: str):
    if evaluator is not None:
        return evaluator
    from harness.evaluator import SandboxEvaluator, remove_orphans
    from harness.mounts import mount_root, work_root

    work = work_root(mount_root(roots.mount, roots.local))
    remove_orphans(work)
    return SandboxEvaluator(token, work, disk_floor_gb=roots.disk_floor_gb)


def run(run_id: str, source_runs: list[str], settings: OccamSettings | None = None, *, roots=None, data=None,
        evaluator=None, out_root: Path = common.GATES_RAW, workers: int = 1, max_minutes: float | None = None,
        max_edits: int | None = None, max_usd: float | None = None, allow_paid: bool = False,
        keep_streams: bool = False, git: dict | None = None, sleep=None, prereg_version: str | None = None,
        design_configs=None) -> dict:
    """One session of an Occam run. ``design_configs``: the run config(s) the source runs were started from (the
    loop sample's design grid). Every refusal (PREREG, the design grid, the paid path, the sandbox) comes before any
    file of the gate run's folder is written; the planning refusal (``paid.PaidSession.start``) may leave the ledger
    file it opened under the loops' raw root, with no call in it. The edits of the sampled loops that are done are
    planned; sampled loops not done are reported (``loop_sample`` in the result) and join a later session."""
    s = settings or OccamSettings()
    roots = roots or runner.Roots()
    data = data if data is not None else common.default_data(Path(roots.raw), source_runs)
    prereg = common.prereg_guard(data, "an Occam gate run", prereg_version)
    host = common.running_machine(roots)  # the machine whose factor scales the limits (refused if it cannot be told)
    most = common.gate_workers(host)  # B13: the running machine's limit
    common.check_workers(workers, most, "an Occam gate run")
    flt = common.loop_filter(s)  # the luna F1 grid by default (row 47); other loops are skipped
    sample = common.sample_record(design_configs, s.loop_sample_seed, Path(roots.raw), source_runs, **flt)
    sample_status = common.sample_status(Path(roots.raw), source_runs, sample["loops"], **flt)
    edits = common.load_edits(Path(roots.raw), source_runs, edit_set=s.edit_set, only_done_loops=s.only_done_loops,
                              **flt)
    common.check_records_key(edits, data, "an Occam gate run")
    common.check_real_settings("occam", s, edits)
    main, sub = select(edits, sample["loops"], s)
    units = plan(main, sub, s, machine=host["profile"])
    git = git if git is not None else common.git_info()
    run_dir = Path(out_root) / run_id
    finished = common.read_units(run_dir) if run_dir.exists() else {}
    pending = [u for u in units if u.id not in finished]
    if max_edits is not None:  # whole edits only, in order, so a session never leaves an edit's descriptions half done
        keep = list(dict.fromkeys(u.edit.key for u in pending))[:max(0, int(max_edits))]
        pending = [u for u in pending if u.edit.key in set(keep)]
    planned = {"occam-describer": sum(u.kind == "describe" for u in pending),
               "occam-reproducer": sum(u.kind == "reproduce" for u in pending)}
    ps = paid.PaidSession(run_id, roots, GATE, {"occam-describer": s.describer, "occam-reproducer": s.reproducer},
                          milestone=s.milestone, max_usd=max_usd, allow_paid=allow_paid, git=git, tmp=run_dir / "tmp",
                          sleep=sleep or time.sleep)
    ps.check()
    fake = getattr(evaluator, "name", "") == "fake-sandbox"
    checks = common.sandbox_checks(True, roots, fake)  # the reproductions are LLM code
    gr = GateRun(out_root, run_id, GATE, {"gate": GATE, "settings": common.settings_dict(s),
                                          "source_runs": list(dict.fromkeys(source_runs)),
                                          "source_root": str(Path(roots.raw)), "loop_sample": sample,
                                          "machine": common.machine_params(host),
                                          **common.run_identity(data, checks, prompt_version=prompts.PROMPT_VERSION)},
                 max_minutes=max_minutes)
    unfinished = [u for u in units if u.id not in finished]  # their call folders get start-up reconciliation
    budget_rec = ps.start(planned, [(call_spec(u.edit, ROLE_OF[u.kind], ps.specs[ROLE_OF[u.kind]]),
                                     call_dir(gr.dir, u)) for u in unfinished])
    token = secrets.token_hex(4)
    ev = draws = None
    exit_reason, released = "error", []
    try:
        done = gr.start({"token": token, "git_commit": git.get("git_commit"),
                         "git_dirty_tracked": git.get("git_dirty_tracked"),
                         "git_untracked_code": git.get("git_untracked_code"), "prereg_sha256": prereg,
                         "code_sha256": common.code_hash("common.py", "occam.py", "paid.py", "prompts.py"),
                         "prompt_version": prompts.PROMPT_VERSION, "prompts_approved_on": prompts.APPROVED_ON,
                         "approved_image": APPROVED_IMAGE_ID, "settings_sha256": common.settings_hash(s),
                         "edits": len(edits), "sampled_edits": len(main), "subsample": len(sub), "units": len(units),
                         "loop_sample_status": sample_status, "machine_check": host,
                         "source_machines": common.source_machines(main), "session_units": len(pending),
                         "workers": workers, "budget": budget_rec, **checks})
        ev = _evaluator(roots, evaluator, token)
        slots = SlotPool(slots_root(roots.local), token=token, runs_dirs=roots.runs_dirs,
                         remove_container=runner.remove_fake_container if fake else docker_rm, on_event=gr.event)
        draws = common.Draws(data, slots, f"gate-{run_id}", streams.streams_root(roots.local, roots.mount),
                             f"gate-{run_id}")
        sess = Session(gr, s, ps, draws, ev, slots, roots)
        sess.descriptions = {k: v for k, v in common.read_units(gr.dir).items() if v.get("kind") == "describe"}
        first = [u for u in pending if u.kind == "describe" and u.id not in done]
        exit_reason = common.run_units(gr, first, sess.describe, workers, max_workers=most)
        if exit_reason == "completed":
            sess.descriptions = {k: v for k, v in common.read_units(gr.dir).items() if v.get("kind") == "describe"}
            second = sorted((u for u in pending if u.kind == "reproduce" and u.id not in done),
                            key=lambda u: ((u.edit.spec.namespace, u.edit.spec.instance_id, int(u.edit.spec.draw)),
                                           u.id))
            exit_reason = common.run_units(gr, second, sess.reproduce, workers, max_workers=most)
    finally:
        if draws is not None:
            released = draws.release_all(delete=not keep_streams)
        if ev is not None:
            try:
                ev.close()
            except Exception as e:  # noqa: BLE001
                gr.event({"event": "evaluator_close_failed", "error": type(e).__name__})
        rows = ps.close({ROLE_OF["reproduce"]: gr.cpu_seconds / 3600.0})  # the session's sandbox CPU
        if gr.session:
            gr.finish(exit_reason, costs_rows=len(rows), streams_released=len(released))
    return {"exit_reason": exit_reason, "edits": len(edits), "sampled_edits": len(main), "subsample": len(sub),
            "units": len(units), "session_units": len(pending), "done": gr.counts["done"], "costs_rows": len(rows),
            "loop_sample": sample_status, "run_dir": str(gr.dir)}


# decisions ----------------------------------------------------------------------------------------------------------
def occam_decision(repro_rows: list, parent_rows: np.ndarray, n: int, s: OccamSettings) -> dict:
    """``repro_rows[j]``: reproduction j's per-row V losses, or None (its reply or its run failed); ``parent_rows``:
    the parent's logged per-row V losses on the loop's n rows. Plus the projection's choice: the reproduction with
    the lowest V among those that ran (exploratory)."""
    if len(repro_rows) != s.k:
        raise ValueError(f"occam needs {s.k} reproductions")
    out = common.replicate_decision(repro_rows, [parent_rows] * s.k, n, lcb_form=s.lcb_form, alpha=s.alpha,
                                    threshold=s.threshold, on_failure=s.on_failure)
    ran = [(float(np.asarray(r[:n]).mean()), j) for j, r in enumerate(repro_rows) if r is not None]
    out["projection_j"] = min(ran)[1] if ran else None
    return out


def decide(run_id: str, *, data=None, out_root: Path = common.GATES_RAW, prereg_version: str | None = None) -> dict:
    run_dir = Path(out_root) / run_id
    if data is None:  # the source runs' kind (SCM or Bottomless-real), from the run's own params
        params = records.read_json(run_dir / "meta.json")["params"]
        data = common.default_data(Path(params["source_root"]), params["source_runs"])
    prereg = common.prereg_guard(data, "Occam decisions", prereg_version)
    meta = records.read_json(run_dir / "meta.json")
    s = settings_from_json(meta["params"]["settings"])
    flt = common.loop_filter(s)
    edits = common.load_edits(Path(meta["params"]["source_root"]), meta["params"]["source_runs"], edit_set=s.edit_set,
                              only_done_loops=s.only_done_loops, **flt)
    common.check_records_key(edits, data, "Occam decisions")
    sample = meta["params"]["loop_sample"]  # the run's own loop sample: the design configs are not read again
    machine = common.run_machine(meta["params"], "Occam decisions")
    main, sub = select(edits, sample["loops"], s)
    sample_status = common.sample_status(Path(meta["params"]["source_root"]), meta["params"]["source_runs"],
                                         sample["loops"], **flt)
    done = common.read_units(run_dir)
    out, results, pending = [], [], 0
    for e in main:
        n = int(e.spec.n_val)
        parent_v = e.arrays("parent")["v_ll"]
        lim = common.unit_limits(e.spec, machine)
        for B in s.main_B + (s.sub_B if e.key in sub else ()):
            ids = [repro_id(e, B, j, lim) for j in range(s.k)]
            desc = [f"d/{e.edit_id}/B{B}"] if B > 0 else []
            if not all(i in done for i in ids + desc):
                pending += 1
                continue
            rows = [records.read_arrays(run_dir / done[i]["arrays"])["v_ll"] if done[i].get("status") == "ok" else None
                    for i in ids]
            dec = occam_decision(rows, parent_v, n, s)
            sp = e.spec
            out.append({"edit": e.edit_id, "source_run": e.source_run, "loop_id": e.loop_id, "a": e.a,
                        "parent_a": e.parent_a, "namespace": sp.namespace, "instance_id": sp.instance_id,
                        "draw": int(sp.draw), "n_val": n, "gate": result_gate(B), "B": B,
                        "exploratory": B in s.sub_B, "in_subsample": e.key in sub, "units": desc + ids,
                        "projection_unit": ids[dec["projection_j"]] if dec["projection_j"] is not None else None,
                        **dec})
            used = [done[i] for i in desc + ids]
            results.append(common.result_row(
                result_gate(B), e, dec["score"], dec["accept"],
                fits=float(sum(u.get("kind") == "reproduce" and u.get("failure_stage") != "reply" for u in used)),
                llm_calls=float(len(used)), usd=float(sum(u.get("llm_cost_usd") or 0.0 for u in used)),
                cpu_seconds=float(sum(u.get("cpu_seconds") or 0.0 for u in used))))
    return common.write_decisions(run_dir, out, results, {
        "gate": GATE, "run_id": run_id, "pending": pending, "prereg_sha256": prereg,
        "settings_sha256": common.settings_hash(s), "loop_sample": sample_status})


def result_gate(B: int) -> str:
    """The gate's name in the evaluator's table: B = 0 is fresh-agent recovery (PLAN §8.2); each B > 0 its own gate
    (B = 32 the main one; 16 and 64 the exploratory sweep)."""
    return "fresh_agent_recovery" if B == 0 else f"occam_B{B}"


def main(argv: list[str] | None = None, *, roots=None, data=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sel = sub.add_parser("select", help="the loop sample's edits and the subsample: counts per stratum only")
    sel.add_argument("--source-run", action="append", required=True)
    sel.add_argument("--source-root", type=Path, default=None)
    sel.add_argument("--design-config", action="append", required=True, type=Path)
    r = sub.add_parser("run")
    r.add_argument("--run-id", required=True)
    r.add_argument("--source-run", action="append", required=True)
    r.add_argument("--design-config", action="append", type=Path, default=None,
                   help="the run config(s) the source runs were started from: the loop sample's design grid")
    r.add_argument("--settings", type=Path, required=True, help="JSON settings; describer and reproducer models needed")
    r.add_argument("--paid", action="store_true", help="allow paid LLM calls (after the budget check)")
    r.add_argument("--max-edits", type=int, default=None)
    r.add_argument("--max-usd", type=float, default=None)
    r.add_argument("--workers", type=int, default=1, help="1-24 on the 285H, 1-3 on the N100 (amendment B13)")
    r.add_argument("--max-minutes", type=float, default=None)
    r.add_argument("--keep-streams", action="store_true")
    r.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md (real records)")
    dcd = sub.add_parser("decide")
    dcd.add_argument("--run-id", required=True)
    dcd.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    a = ap.parse_args(argv)
    roots = roots or runner.Roots()
    if a.cmd == "select":
        s = OccamSettings()
        raw = a.source_root or roots.raw
        if common.source_kind(Path(raw), a.source_run) == "real":  # a real-data run's settings (common.REAL_SETTINGS)
            s = common.real_defaults(s, "occam")
        flt = common.loop_filter(s)
        sample = common.sample_record(a.design_config, s.loop_sample_seed, Path(raw), a.source_run, **flt)
        edits = common.load_edits(raw, a.source_run, edit_set=s.edit_set, only_done_loops=s.only_done_loops, **flt)
        main_edits, subk = select(edits, sample["loops"], s)
        strata: dict[str, list[int]] = {}
        for e in edits:
            strata.setdefault(f"{e.spec.instance_id}/n={e.spec.n_val}", [0, 0, 0])[0] += 1
        for e in main_edits:
            st = strata[f"{e.spec.instance_id}/n={e.spec.n_val}"]
            st[1] += 1
            st[2] += e.key in subk
        status = common.sample_status(Path(raw), a.source_run, sample["loops"], **flt)
        print(json.dumps({"edits": len(edits), "sampled_edits": len(main_edits), "subsample": len(subk),
                          "loop_sample": {k: (len(v) if isinstance(v, list) else v) for k, v in status.items()},
                          "strata (edits, sampled edits, subsample)": strata}, indent=1))
        return 0
    if a.cmd == "decide":
        print(json.dumps(decide(a.run_id, data=data, prereg_version=a.prereg_version), indent=1))
        return 0
    s = settings_from_json(json.loads(a.settings.read_text(encoding="utf-8")))
    res = run(a.run_id, a.source_run, s, roots=roots, data=data, workers=a.workers, max_minutes=a.max_minutes,
              max_edits=a.max_edits, max_usd=a.max_usd, allow_paid=a.paid, keep_streams=a.keep_streams,
              prereg_version=a.prereg_version, design_configs=a.design_config)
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
