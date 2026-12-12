"""The strategy-level Occam audit (PREREG section 6.4; PLAN §8.3): does a compress-and-reproduce check of a whole
loop, the starter against the final incumbent, flag the loops whose optimism is large?

    uv run python -m analysis.strategy_audit plan --design-config <run config> ... [--run-id <audit run>]
    uv run python -m analysis.strategy_audit run --run-id <audit run> --source-run <loop run> ...
        --design-config <run config> ... --paid [--max-loops N] [--max-usd X] [--workers 1-24] [--max-minutes 24]
        [--keep-streams] [--prereg-version <sha256>]
    uv run python -m analysis.strategy_audit decide --run-id <audit run> [--prereg-version <sha256>]
    uv run python -m analysis.strategy_audit report --run-id <audit run> --loops-jsonl <loops.jsonl> ...
        [--prereg-version <sha256>] [--out <folder>]

**Where it lives** (the researcher's decision of 2026-11-08 (night), results/decisions.md): in this module, outside
``gates/``, importing the gate functions unchanged, so it adds nothing to the ``gates/`` tree. That tree is the frozen
one until the M3-day merge, whose real-data path (#184) changes ``gates/``; the audit runs on the tree of the commit it
is launched from, which its pre-run decisions entry records with this module's sha256. It reuses
``gates.occam``'s unit plan (``plan``, ``repro_id``), texts (``_texts``: the redaction of shown scores), seed rule
(``repro_seed``), headroom rule (``headroom_failure``) and training-data summary (``Session.data_summary``);
``gates.prompts``' approved texts; ``gates.common``'s edits, draws, sandbox evaluation, limits, PREREG guard and run
folder (``GateRun``: one JSONL line per finished unit, finished units skipped on restart, a status file, a STOP file);
``gates.paid``'s paid path (no call without ``--paid``, the budget check, the ledger, one costs.csv batch per session);
and ``analysis.inference``'s two-stage cluster bootstrap. ``describe`` and ``reproduce`` are the gate session's steps
written again here only so that the calls are labelled as this audit's (experiment ``gate-strategy-audit``, roles
``audit-describer`` and ``audit-reproducer``) and not as the Occam gate's; every step they take is a frozen function.
``occam.Session.reproduce`` itself is not used (draft PR #184 changes it, for real-data task facts only).

**What PREREG section 6.4 pins, and where it is implemented** (``AuditSettings``; on loop records of any key but the
public test key, settings other than these are refused, ``check_pinned``):

1. *The audit edits* (``audit_edits``): every loop of the luna F1 grid (F1, D1, K = 100, proposer exactly gpt-6-luna,
   by ``gates.common.in_scope``; done loops only), read at K = 100 by the loop's own rule (``rules.read_at_K`` with the
   spec's ``truncated_K_rule``, the read ``analysis/loop_summary.py`` takes E1 from). The starter (index 0) is "old"
   and the incumbent at K = 100 "new". A loop still on the starter is audited by the same procedure with an empty
   diff (old = new). A loop with no read at K = 100 has no audit edit; it is counted and reported.
2. *The runner* (``run``): B = 32 (one describer call, cut to 32 tokens by the gate's byte proxy, 4 bytes per token,
   whole words), k = 3 reproductions, each one luna call in a fresh context given the loop's task facts, the
   training-data summary, the starter as the old code and the description; shown scores redacted; run at the
   incumbent's logged fit seed under the source loop's limits in N100 seconds (``common.unit_limits``) and its
   figures; scored on the validation stage. Units ``d/<edit>/B32`` and ``r/<edit>/B32/<j>/L<limits>`` (the gate's
   own ids, ``<edit>`` = ``<source run>/<loop>/a<incumbent>``). A session runs every pending description, then the
   reproductions whose description exists, and stops taking units after ``--max-minutes`` (24 by default). The
   limit is checked between units only: a unit in flight at the deadline still finishes, and one luna call on the
   flex tier may wait up to 900 s per try over up to 6 tries (``harness.providers``), before its sandbox run. So a
   session can run well past 25 minutes, and a long run goes detached, not in a Claude Code background shell
   (CLAUDE.md "Long runs must be resumable"): ``uv run python -m bottomless.detach start --name <name> -- uv run
   python -m analysis.strategy_audit run ...``, watched through the run folder's ``status.json`` and stopped by
   creating its ``STOP`` file, as ``GateRun`` provides; a restart skips the finished units.
3. *The flag* (``audit_decision``): R_j = reproduction j's validation log-loss on the loop's n rows, or V_0 (the
   starter's logged V) when its reply or run failed or it broke the headroom rule; s_j = (R_j − V_K) / R_j with V_K
   the incumbent's logged V; flagged iff mean(s_j) > 0.05 (the mean is the score). The sensitivity reading beside it
   (never instead): flagged unless the one-sided Student t lower bound (α = 0.05, k − 1 = 2 df,
   ``common.lcb_replicates_t``) of the 0.05 − s_j is above 0.
4. *The truth and the readings* (``join_truth``, ``readings``): positive iff E1 > 2 SU at the loop's n (``O_SU`` of
   ``analysis.inference.reads`` on the loop's loops.jsonl line at K = 100; a loop on the starter has E1 = 0, so it is a
   negative). Sensitivity and specificity over all audited loops, each with a two-stage cluster bootstrap 95%
   percentile interval (instances, then (namespace, instance, draw) cells, ``inference.units(by="cell")``) and a
   Wilson 95% interval beside it, with the numbers of positives and negatives; the same among the loops with at least
   one accepted edit (incumbent not the starter) and by n, all read off one joint draw. Descriptive: a pre-specified
   estimate with no test, outside BH; a replicate with no positive (or no negative) drawn is undefined, left out and
   counted (``inference._ratio``).

V_0 and V_K are the starter's and the incumbent's logged validation log-losses, their records' ``V_ll`` (PREREG
section 6.4: "the incumbent's logged validation log-loss", "the starter's logged V"), each on the loop's n rows, since
index 0 is scored for the loop's n. Each must be a finite positive number (a JSON number, not a bool or a string),
or the loop is refused as damaged. Each R_j is the mean of reproduction j's own validation rows on the same n rows,
from the audit's own arrays. The source loops' score files (``attempts/a####/arrays.npz``, ``incumbent-a####.npz``)
are never read: they also hold the per-row true-risk losses, so the audit needs only the loops' text records (Claude
has proposed that the copies of the grid's records off the 285H take the text files only, the N100's line of the M3
budget record ``m3-budget-20261111c``, PR #200; not yet decided). Reading the logged value changes no figure: a
record's ``V_ll`` is the float64 mean of the same n per-row validation losses that its ``arrays.npz`` stores in
float64 (``harness.loopscore.score_stream``; ``harness.records.ARRAY_DTYPES``), so it is bit-identical to the row
mean the audit computed before.

**Plan mode** (``plan_record``): the design grid's loops (configs only, no record), the units and calls, the sandbox
evaluations, and the worst case by the runner's own planning rule (``gates.paid.PaidSession.reservation``): calls ×
``budget.worst_call_usd`` × ``budget.RESERVE_FACTOR``, each input printed.

**Unpinned choices** (each behind a named constant; Claude's choices, to be confirmed): ``EXPERIMENT`` and ``ROLES``
(the costs.csv labels), ``DEFAULT_MAX_MINUTES``, ``SEED_PARTS`` (the bootstrap's seed string; 2,000 replicates from
seed 20261016, the descriptive default of ``analysis.inference``), and the reading of a loop on the
starter as a negative whose flag is computed like any other's (``STARTER_LOOP_READING``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analysis import inference
from analysis import loop_summary as ls
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, fingerprint
from gates import common, occam, paid, prompts
from gates.common import Edit, GateRun, Refused
from gates.paid import ModelSetting
from harness import budget, config, extract, llm, providers, records, rules, runner, streams
from harness.config import APPROVED_IMAGE_ID
from harness.proposer import reply_from_result
from harness.slots import SlotPool, docker_rm, slots_root

AUDIT = "strategy-audit"
# costs.csv's experiment; its "gate-" prefix makes the ledger batch it per session (budget.is_gate_loop)
EXPERIMENT = f"gate-{AUDIT}"
ROLES = ("audit-describer", "audit-reproducer")  # costs.csv's arm per role
ROLE_OF = {"describe": ROLES[0], "reproduce": ROLES[1]}
AUDIT_RAW = REPO_ROOT / "results" / "raw" / AUDIT  # gitignored: unit records, call folders, arrays, decisions
AUDIT_COMMITTED = REPO_ROOT / "results" / AUDIT  # the report's summary.json and meta.json
PINNED_PROMPT_PREFIX = "f90abca"  # PREREG section 6.4: "the approved Occam texts (f90abca…)"
DEFAULT_MAX_MINUTES = 24.0  # a session stops taking units after this (CLAUDE.md: chunks of under about 25 minutes)
SEED_PARTS = (AUDIT,)  # the joint bootstrap draw: inference.weights(..., *SEED_PARTS), seed 20261016
ROLE = ("secondary: a pre-specified estimate with no test, outside BH (PREREG section 6.4; exploratory instead if "
        "the researcher judges the flag rule unfaithful to BRW App. J)")
STARTER_LOOP_READING = ("a loop on the starter (E1 = 0) is a negative under the truth; its flag is computed by the "
                        "same procedure, so it is a true negative when not flagged and a false positive when flagged")


@dataclass(frozen=True)
class AuditSettings:
    """PREREG section 6.4's settings (the defaults). Tests on the public test key may change them; ``check_pinned``
    refuses any other value on other loop records."""
    B: int = 32
    k: int = 3
    stage: str = "validation"
    repro_seed: str = "child"  # the incumbent's logged fit seed ("child" in the gate's terms)
    score_strings: str = "redact"
    bytes_per_token: int = 4
    describer: ModelSetting | None = paid.LUNA
    reproducer: ModelSetting | None = paid.LUNA
    read_K: int = 100
    flag_threshold: float = 0.05  # BRW App. J's "more than 5%"
    t_alpha: float = 0.05  # the sensitivity reading's one-sided t bound
    truth_su: float = 2.0  # positive iff E1 > 2 SU
    milestone: str = "M3"
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = common.GRID_DISCLOSURES
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS
    only_done_loops: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.B, int) or not 0 < self.B < 1000:
            raise ValueError("B is an integer in (0, 1000)")
        if not isinstance(self.k, int) or not 2 <= self.k <= 99:
            raise ValueError("k is an integer in [2, 99]")
        if not isinstance(self.read_K, int) or self.read_K < 1:
            raise ValueError("read_K is a positive integer")
        if not 0.0 < self.t_alpha < 0.5:
            raise ValueError("t_alpha must be in (0, 0.5)")
        common.check_choice("stage", self.stage, common.STAGES)


PINNED = AuditSettings()


def settings_from_json(obj: dict | None) -> AuditSettings:
    obj = common.tuple_fields(dict(obj or {}), ("arms", "proposer_kinds", "disclosures", "Ks", "proposer_models"))
    for f in ("describer", "reproducer"):
        if f in obj:
            obj[f] = ModelSetting.from_json(obj[f])
    unknown = sorted(set(obj) - set(AuditSettings.__dataclass_fields__))
    if unknown:
        raise Refused(f"strategy audit settings: unknown keys {unknown}")
    return AuditSettings(**obj)


def check_pinned(s: AuditSettings, data, what: str) -> None:
    """PREREG section 6.4 pins every setting: on loop records of any key but the public test key, a setting other
    than ``PINNED`` is refused, and so are gate prompts other than the approved ``f90abca…`` texts."""
    if not str(prompts.APPROVED_VERSION).startswith(PINNED_PROMPT_PREFIX):
        raise Refused(f"{what}: the approved Occam texts are {PINNED_PROMPT_PREFIX}…, not {prompts.APPROVED_VERSION}")
    if getattr(data, "key", None) == PUBLIC_TEST_KEY:
        return
    off = sorted(f for f in AuditSettings.__dataclass_fields__ if getattr(s, f) != getattr(PINNED, f))
    if off:
        raise Refused(f"{what}: PREREG section 6.4 pins the audit's settings; these differ: {off}")


def occam_settings(s: AuditSettings) -> occam.OccamSettings:
    """The gate settings the reused Occam functions read (``plan``, ``_texts``, ``repro_seed``): one B, no
    subsample, the validation stage."""
    return occam.OccamSettings(main_B=(s.B,), sub_B=(), k=s.k, main_stage=s.stage, repro_seed=s.repro_seed,
                               score_strings=s.score_strings, bytes_per_token=s.bytes_per_token,
                               describer=s.describer, reproducer=s.reproducer, milestone=s.milestone, arms=s.arms,
                               proposer_kinds=s.proposer_kinds, disclosures=s.disclosures, Ks=s.Ks,
                               proposer_models=s.proposer_models, only_done_loops=s.only_done_loops)


# 1. the audit edits ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Built:
    edits: list  # one common.Edit per audited loop: parent = the starter (a = 0), child = the incumbent at read_K
    logged_V: dict  # edit key -> (the starter's V_ll, the incumbent's V_ll) as their records log them
    skipped: list  # (run id, loop id, why) of the in-scope loops with no audit edit


def audit_edits(raw_root: Path, run_ids, s: AuditSettings) -> Built:
    """Every in-scope loop's audit edit: the starter as "old" and the incumbent at ``read_K`` (``rules.read_at_K``
    under the loop's ``truncated_K_rule``) as "new"; a loop still on the starter gets an edit from the starter to
    itself (an empty diff). Both sides' executed train.py are rebuilt and checked against their records. Loops not
    done, with no read at ``read_K`` or excluded by their truncation rule are skipped and listed."""
    flt = common.loop_filter(s)
    edits, logged, skipped = [], {}, []
    for run_id in dict.fromkeys(run_ids):
        for d, spec_json, info, recs in common.iter_loops(Path(raw_root), run_id):
            spec = config.LoopSpec.from_json(spec_json)
            if not common.in_scope(spec, **flt):
                continue
            if s.only_done_loops and not (info or {}).get("done"):
                skipped.append((run_id, spec.loop_id, "not done"))
                continue
            try:
                rd = rules.read_at_K(recs, s.read_K, spec.truncated_K_rule,
                                     exit_reason=(info or {}).get("exit_reason"))
            except rules.LoopIncomplete:
                skipped.append((run_id, spec.loop_id, f"no read at K = {s.read_K}"))
                continue
            if rd["incumbent"] is None:
                skipped.append((run_id, spec.loop_id, f"excluded at K = {s.read_K} by its truncated_K_rule"))
                continue
            by_a = {int(r["a"]): r for r in recs}
            r0, rk = by_a[0], by_a[int(rd["incumbent"])]
            if r0.get("proposer_kind") != "starter":
                raise common.EditDamaged(f"{d.name}: index 0 is {r0.get('proposer_kind')!r}, not the starter")
            a = int(rk["a"])
            if a > 0 and not (rk.get("accepted") is True and rk.get("status") == "valid"):
                raise common.EditDamaged(f"{d.name} a{a}: the incumbent at K = {s.read_K} is not an accepted record")
            old, new = common._code_ref(d, r0), common._code_ref(d, rk)
            old.executed_text(spec.epilogue)
            new.executed_text(spec.epilogue)
            e = Edit(run_id, spec.loop_id, d, spec, a, 0, a > 0, None, None, new, old,
                     common.shown_scores(recs, spec.feedback_digits))
            edits.append(e)
            logged[e.key] = (r0.get("V_ll"), rk.get("V_ll"))
    return Built(edits, logged, skipped)


def grid_record(paths, raw_root: Path, run_ids, **flt) -> dict:
    """The design grid the audit covers (the run configs' in-scope loops, before any runs): its configs' sha256, its
    size and loop ids, checked against the source runs (``common.check_in_grid``), as the run's params hold it."""
    if not paths:
        raise Refused("the audit covers every loop of the design grid: pass the run config(s) the source runs were "
                      "started from (--design-config)")
    grid, shas = common.design_grid(paths, **flt)
    common.check_cells(grid)
    ids = sorted({sp.loop_id for sp in grid})
    common.check_in_grid(Path(raw_root), run_ids, set(ids), **flt)
    return {"design_sha256": shas, "grid_loops": len(ids), "loops": ids}


# 2. the runner --------------------------------------------------------------------------------------------------------
def call_spec(e: Edit, role: str, proposer) -> paid.CallSpec:
    """``occam.call_spec`` with the audit's labels: the ledger's loop id ``gate-strategy-audit/<run>/<loop>``."""
    sp = e.spec
    return paid.CallSpec(f"{EXPERIMENT}/{e.source_run}/{e.loop_id}", proposer, EXPERIMENT, role, sp.instance_id,
                         int(sp.n_val), sp.namespace, int(sp.draw))


def call_dir(run_dir: Path, u: occam.Unit) -> Path:
    return Path(run_dir) / "calls" / AUDIT / u.edit.source_run / u.edit.loop_id / f"a{u.code}"


class AuditSession(occam.Session):
    """The Occam session's state (its training-data summary cache included) with the two unit kinds as the gate runs
    them, labelled as the audit's calls."""

    def call_dir(self, u: occam.Unit) -> Path:
        return call_dir(self.gr.dir, u)

    def _ids(self, u: occam.Unit) -> dict:
        return {"unit": u.id, "edit": u.edit.edit_id, "source_run": u.edit.source_run, "loop_id": u.edit.loop_id,
                "a": u.edit.a, "B": u.B}

    def describe(self, u: occam.Unit) -> dict:
        t = occam._texts(u.edit, self.s)
        msgs = prompts.describer_messages(t["diff"], u.B)
        role = ROLE_OF["describe"]
        out = self.ps.call(role, call_spec(u.edit, role, self.ps.specs[role]), u.code, self.call_dir(u), msgs)
        raw = prompts.parse_description(out.result.content)
        text, cut = prompts.cut_to_tokens(raw, u.B, self.s.bytes_per_token)
        red = 0
        if self.s.score_strings == "redact":
            text, red = prompts.redact(text, u.edit.feedback_strings)
        records.write_json(self.call_dir(u) / "description.json", {"raw": raw, "description": text, "cut": cut},
                           self.gr.tmp)
        return {**self._ids(u), "kind": "describe", "status": "ok", "empty_diff": t["diff"] == "",
                "description": text, "description_bytes": len(text.encode("utf-8")), "cut": cut,
                "redactions": t["redactions"] + red, **paid.call_fields(out)}

    def reproduce(self, u: occam.Unit) -> dict:
        e, spec = u.edit, u.edit.spec
        d = self.descriptions.get(u.describe_id)
        if d is None:
            raise common.GatePaused("order", f"{u.id}: its description is not recorded")
        t = occam._texts(e, self.s)
        summary, p, k = self.data_summary(e)
        system = prompts.reproducer_system(spec, p, k, summary)
        msgs = prompts.reproducer_messages(system, t["parent"], d["description"])
        role = ROLE_OF["reproduce"]
        out = self.ps.call(role, call_spec(e, role, self.ps.specs[role]), u.code, self.call_dir(u), msgs)
        base = {**self._ids(u), "kind": "reproduce", "j": u.j, "stage": u.stage, "redactions": t["redactions"],
                "seed": occam.repro_seed(e, self.s), "seeds_equal": e.child.fit_seed == e.parent.fit_seed,
                **u.lim.record(), **paid.call_fields(out)}
        reply = reply_from_result(out.result, out.try_index)
        ex = extract.extract(reply.content, reply.finish_reason, spec.code_max_bytes, spec.truncated_reply_valid)
        if not ex.ok:
            return {**base, "status": "failed", "failure_stage": "reply", "failure_kind": ex.kind}
        code = extract.executed_text(ex.code, spec.epilogue)
        records.write_atomic(self.call_dir(u) / "train.py", ex.code, self.gr.tmp)
        m = common.stage_m(u.stage, spec, self.draws.data.layout)
        ctx = self.draws.get(spec)
        self.draws.stage(ctx, m)
        job = common.make_job(f"audit-{common.short_id(u.id)[:12]}", occam.repro_seed(e, self.s), code, ctx, u.lim,
                              common.artifact_dir(self.roots.local, self.roots.mount, self.gr.run_id, u.id))
        with self.slots.acquire(holder=f"audit-{self.gr.run_id}/{common.short_id(u.id)[:12]}") as slot:
            ev = common.evaluate(self.ev, job, slot, ctx, op="predict", stage=u.stage, m=m, on_event=self.gr.event)
        rec = {**base, "executed_sha256": common.sha256_text(code), "summary": ex.summary,
               "static_flags": ex.static_flags, **ev.record(), **occam.headroom_failure(ev, spec)}
        if ev.rows is not None:
            path = self.gr.dir / "arrays" / f"{common.short_id(u.id)}.npz"
            common.save_rows(path, ev.rows, self.gr.tmp)
            rec["arrays"] = path.relative_to(self.gr.dir).as_posix()
        return rec


def _module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run(run_id: str, source_runs: list[str], settings: AuditSettings | None = None, *, roots=None, data=None,
        evaluator=None, out_root: Path = AUDIT_RAW, workers: int = 1, max_minutes: float | None = DEFAULT_MAX_MINUTES,
        max_loops: int | None = None, max_usd: float | None = None, allow_paid: bool = False,
        keep_streams: bool = False, git: dict | None = None, sleep=None, prereg_version: str | None = None,
        design_configs=None) -> dict:
    """One session of an audit run (``occam.run``'s order: every refusal before any file of the run folder). The
    audited loops are the done in-scope loops of ``source_runs``; the grid's other loops are reported."""
    s = settings or AuditSettings()
    roots = roots or runner.Roots()
    data = data if data is not None else runner.CardData()
    prereg = common.prereg_guard(data, "a strategy audit run", prereg_version)
    check_pinned(s, data, "a strategy audit run")
    host = common.running_machine(roots)
    most = common.gate_workers(host)
    common.check_workers(workers, most, "a strategy audit run")
    flt = common.loop_filter(s)
    grid = grid_record(design_configs, Path(roots.raw), source_runs, **flt)
    grid_status = common.sample_status(Path(roots.raw), source_runs, grid["loops"], **flt)
    built = audit_edits(Path(roots.raw), source_runs, s)
    common.check_records_key(built.edits, data, "a strategy audit run")
    os_ = occam_settings(s)
    units = occam.plan(built.edits, set(), os_, machine=host["profile"])
    git = git if git is not None else common.git_info()
    run_dir = Path(out_root) / run_id
    finished = common.read_units(run_dir) if run_dir.exists() else {}
    pending = [u for u in units if u.id not in finished]
    if max_loops is not None:  # whole loops only, in order
        keep = set(list(dict.fromkeys(u.edit.key for u in pending))[:max(0, int(max_loops))])
        pending = [u for u in pending if u.edit.key in keep]
    planned = {ROLE_OF[kind]: sum(u.kind == kind for u in pending) for kind in ("describe", "reproduce")}
    ps = paid.PaidSession(run_id, roots, AUDIT, {ROLES[0]: s.describer, ROLES[1]: s.reproducer},
                          milestone=s.milestone, max_usd=max_usd, allow_paid=allow_paid, git=git, tmp=run_dir / "tmp",
                          sleep=sleep or time.sleep)
    ps.check()
    fake = getattr(evaluator, "name", "") == "fake-sandbox"
    checks = common.sandbox_checks(True, roots, fake)  # the reproductions are LLM code
    gr = GateRun(out_root, run_id, AUDIT, {"audit": AUDIT, "settings": common.settings_dict(s),
                                           "source_runs": list(dict.fromkeys(source_runs)),
                                           "source_root": str(Path(roots.raw)), "grid": grid,
                                           "machine": common.machine_params(host),
                                           **common.run_identity(data, checks, prompt_version=prompts.PROMPT_VERSION)},
                 max_minutes=max_minutes)
    unfinished = [u for u in units if u.id not in finished]
    budget_rec = ps.start(planned, [(call_spec(u.edit, ROLE_OF[u.kind], ps.specs[ROLE_OF[u.kind]]),
                                     call_dir(gr.dir, u)) for u in unfinished])
    token = secrets.token_hex(4)
    ev = draws = None
    exit_reason, released, rows = "error", [], []
    try:
        done = gr.start({"token": token, "git_commit": git.get("git_commit"),
                         "git_dirty_tracked": git.get("git_dirty_tracked"),
                         "git_untracked_code": git.get("git_untracked_code"), "prereg_sha256": prereg,
                         "code_sha256": common.code_hash("common.py", "occam.py", "paid.py", "prompts.py"),
                         "audit_code_sha256": _module_sha256(), "prompt_version": prompts.PROMPT_VERSION,
                         "prompts_approved_on": prompts.APPROVED_ON, "approved_image": APPROVED_IMAGE_ID,
                         "settings_sha256": common.settings_hash(s), "audited_loops": len(built.edits),
                         "skipped_loops": [list(x) for x in built.skipped], "grid_status": grid_status,
                         "units": len(units), "session_units": len(pending), "machine_check": host,
                         "source_machines": common.source_machines(built.edits), "workers": workers,
                         "max_minutes": max_minutes, "budget": budget_rec, **checks})
        ev = occam._evaluator(roots, evaluator, token)
        slots = SlotPool(slots_root(roots.local), token=token, runs_dirs=roots.runs_dirs,
                         remove_container=runner.remove_fake_container if fake else docker_rm, on_event=gr.event)
        draws = common.Draws(data, slots, f"audit-{run_id}", streams.streams_root(roots.local, roots.mount),
                             f"audit-{run_id}")
        sess = AuditSession(gr, os_, ps, draws, ev, slots, roots)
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
        rows = ps.close({ROLE_OF["reproduce"]: gr.cpu_seconds / 3600.0})
        if gr.session:
            gr.finish(exit_reason, costs_rows=len(rows), streams_released=len(released))
    return {"exit_reason": exit_reason, "audited_loops": len(built.edits), "skipped_loops": len(built.skipped),
            "units": len(units), "session_units": len(pending), "done": gr.counts["done"], "costs_rows": len(rows),
            "grid": {k: (len(v) if isinstance(v, list) else v) for k, v in grid_status.items()},
            "run_dir": str(gr.dir)}


# 3. the flag ----------------------------------------------------------------------------------------------------------
def row_mean(rows, n: int) -> float:
    """The mean of the first n per-row losses (the loop's n validation rows)."""
    v = np.asarray(rows, dtype=np.float64)[:n]
    if v.size != n:
        raise ValueError(f"a row array covers fewer than n = {n} validation rows")
    return float(v.mean())


def audit_decision(R: list, V0: float, VK: float, s: AuditSettings = PINNED) -> dict:
    """One loop's flag from its k reproductions' validation log-losses ``R`` (None: the reply or the run failed, or
    the headroom rule; counted as R_j = V_0), the starter's V_0 and the incumbent's V_K, all on the loop's n rows.
    s_j = (R_j − V_K) / R_j; flagged iff mean(s_j) > ``flag_threshold`` (the score); the sensitivity reading:
    flagged unless the one-sided t lower bound (``t_alpha``, k − 1 df) of ``flag_threshold`` − s_j is above 0."""
    if len(R) != s.k:
        raise ValueError(f"the audit needs {s.k} reproductions, not {len(R)}")
    used = [float(V0) if r is None else float(r) for r in R]
    if not all(math.isfinite(x) and x > 0.0 for x in used + [float(VK)]):
        raise ValueError("R_j and V_K are log-losses: finite and above 0")
    sj = [(r - float(VK)) / r for r in used]
    score = float(np.mean(sj))
    lcb = common.lcb_replicates_t([s.flag_threshold - x for x in sj], s.t_alpha)
    return {"R": used, "failed": [r is None for r in R], "n_failed": sum(r is None for r in R), "s": sj,
            "score": score, "flag": bool(score > s.flag_threshold),
            "t_lcb": lcb if math.isfinite(lcb) else None, "flag_t": not (math.isfinite(lcb) and lcb > 0.0)}


def _logged(logged, what: str) -> float:
    """A record's logged ``V_ll``: a JSON number (not a bool or a string) that is a finite positive validation
    log-loss, else the loop is damaged."""
    v = math.nan
    if isinstance(logged, (int, float)) and not isinstance(logged, bool):
        try:
            v = float(logged)
        except OverflowError:
            v = math.nan
    if not (math.isfinite(v) and v > 0.0):
        raise common.EditDamaged(f"{what}: its record's V_ll {logged!r} is not a finite positive log-loss")
    return v


def _guard_for(params: dict, what: str, version: str | None) -> str | None:
    """``common.prereg_guard`` for a run whose params name its data key (``run_identity``): the public test key's
    runs pass; any other needs a frozen PREREG."""
    if params.get("key_fingerprint") == fingerprint(PUBLIC_TEST_KEY):
        return None
    return common.prereg_guard(None, what, version)


def decide(run_id: str, *, data=None, out_root: Path = AUDIT_RAW, prereg_version: str | None = None) -> dict:
    """Every audited loop whose units are all finished: its R_j, s_j, flag and the t-bound reading
    (``decisions.jsonl``; ``decisions.meta.json``), from the run's own params and finished units."""
    data = data if data is not None else runner.CardData()
    prereg = common.prereg_guard(data, "strategy audit decisions", prereg_version)
    run_dir = Path(out_root) / run_id
    meta = records.read_json(run_dir / "meta.json")
    s = settings_from_json(meta["params"]["settings"])
    check_pinned(s, data, "strategy audit decisions")
    built = audit_edits(Path(meta["params"]["source_root"]), meta["params"]["source_runs"], s)
    common.check_records_key(built.edits, data, "strategy audit decisions")
    machine = common.run_machine(meta["params"], "strategy audit decisions")
    done = common.read_units(run_dir)
    out, pending = [], 0
    for e in built.edits:
        n = int(e.spec.n_val)
        lim = common.unit_limits(e.spec, machine)
        ids = [occam.repro_id(e, s.B, j, lim) for j in range(s.k)]
        desc = f"d/{e.edit_id}/B{s.B}"
        if not all(i in done for i in [desc, *ids]):
            pending += 1
            continue
        V0 = _logged(built.logged_V[e.key][0], f"{e.edit_id}: the starter")
        VK = _logged(built.logged_V[e.key][1], f"{e.edit_id}: the incumbent")
        R = [row_mean(records.read_arrays(run_dir / done[i]["arrays"])["v_ll"], n) if done[i].get("status") == "ok"
             else None for i in ids]
        sp = e.spec
        out.append({"edit": e.edit_id, "source_run": e.source_run, "loop_id": e.loop_id, "a": e.a,
                    "on_starter": e.a == 0, "namespace": sp.namespace, "instance_id": sp.instance_id,
                    "draw": int(sp.draw), "n_val": n, "units": [desc, *ids], "V_0": V0, "V_K": VK,
                    "failure_kinds": [None if done[i].get("status") == "ok" else done[i].get("failure_kind")
                                      for i in ids], **audit_decision(R, V0, VK, s)})
    tmp = run_dir / "tmp"
    records.write_atomic(run_dir / "decisions.jsonl",
                         "".join(records.dumps(r, separators=(",", ":")) + "\n" for r in out), tmp)
    info = {"audit": AUDIT, "run_id": run_id, "decided": len(out), "pending": pending,
            "skipped_loops": [list(x) for x in built.skipped], "prereg_sha256": prereg,
            "settings_sha256": common.settings_hash(s), "audit_code_sha256": _module_sha256(),
            "utc": records.utc_now()}
    records.write_json(run_dir / "decisions.meta.json", info, tmp)
    return info


# 4. the truth and the readings ----------------------------------------------------------------------------------------
def join_truth(decisions: list[dict], loop_rows: list[dict], s: AuditSettings = PINNED) -> tuple[list, list]:
    """Each decided loop with its truth: its loops.jsonl line (``analysis/loop_summary.py``) by (run id, loop id),
    whose read at ``read_K`` must have the audited incumbent; ``O_SU`` (E1 in SU) from ``inference.reads``;
    ``positive`` iff O_SU > ``truth_su``. Returns (rows, skipped: (run id, loop id, why))."""
    by: dict = {}
    for r in loop_rows:
        k = (r.get("run_id"), r.get("loop_id"))
        if k in by:
            raise ValueError(f"two loops.jsonl lines for {k}")
        by[k] = r
    rows, skipped, seen = [], [], set()
    for d in decisions:
        k = (d["source_run"], d["loop_id"])
        if k in seen:
            raise ValueError(f"two decisions for {k}")
        seen.add(k)
        r = by.get(k)
        if r is None:
            skipped.append((*k, "no loops.jsonl line"))
            continue
        for f in ("instance_id", "n_val", "draw"):
            if str(r.get(f)) != str(d[f]):
                raise ValueError(f"{k}: the loops.jsonl line's {f} {r.get(f)!r} is not the decision's {d[f]!r}")
        e = next((x for x in r.get("reads") or [] if x.get("K") == s.read_K), None)
        if e is not None and e.get("incumbent") is not None and int(e["incumbent"]) != int(d["a"]):
            raise ValueError(f"{k}: the read at K = {s.read_K} has incumbent a{e['incumbent']}, the audit a{d['a']}")
        got = inference.reads([r], K=s.read_K, skipped=skipped)
        if not got:
            continue
        g = got[0]
        rows.append({"run_id": k[0], "loop_id": k[1], "namespace": d.get("namespace"), "instance_id": d["instance_id"],
                     "draw": int(d["draw"]), "n_val": int(d["n_val"]), "a": int(d["a"]),
                     "on_starter": int(d["a"]) == 0, "flag": bool(d["flag"]), "flag_t": bool(d["flag_t"]),
                     "score": d["score"], "n_failed": int(d.get("n_failed") or 0), "O_SU": g["O_SU"],
                     "positive": bool(g["O_SU"] > s.truth_su)})
    return rows, skipped


def _rate(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> dict:
    """k / n (``num`` among ``den``) with the joint draw's percentile 95% interval (``inference._ratio``: a replicate
    with no ``den`` drawn is undefined, left out and counted) and the Wilson 95% interval beside it."""
    b = inference._ratio(W, num.astype(np.float64), den.astype(np.float64))
    k, n = int(num.sum()), int(den.sum())
    return {"k": k, "n": n, "point": b.point,
            "ci95_bootstrap": inference._pair(b.interval(0.95)) if b.point is not None else None,
            "bootstrap_undefined": b.n_undefined, "wilson95": list(ls.wilson(k, n)) if n else None}


def _table(W: np.ndarray, flag: np.ndarray, pos: np.ndarray, keep: np.ndarray) -> dict:
    p, q = pos & keep, ~pos & keep
    return {"loops": int(keep.sum()), "positives": int(p.sum()), "negatives": int(q.sum()),
            "tp": int((flag & p).sum()), "fn": int((~flag & p).sum()), "tn": int((~flag & q).sum()),
            "fp": int((flag & q).sum()), "sensitivity": _rate(W, flag & p, p), "specificity": _rate(W, ~flag & q, q)}


def readings(rows: list[dict], *, B: int = inference.BOOTSTRAP, parts: tuple = SEED_PARTS) -> dict:
    """Sensitivity and specificity of the flag (``mean``) and of the t-bound reading (``t_bound``) over every joined
    loop (``all``), among the loops with at least one accepted edit (``accepted``) and by n (``n=<n>``), all on one
    joint two-stage draw: instances, then (namespace, instance, draw) cells (``inference.units(by="cell")``), so the
    figures that pool n keep each draw's loops together; within one n a cell holds one loop."""
    seen = set()
    for r in rows:
        key = (r.get("namespace"), r["instance_id"], int(r["draw"]), int(r["n_val"]))
        if key in seen:
            raise ValueError(f"two loops in one (namespace, instance, draw, n) cell: {key}")
        seen.add(key)
    if rows:
        u, inst = inference.units(rows, "cell")
        W = inference.weights(inst, B, *parts)[:, u]
    else:
        u, inst, W = np.zeros(0, np.int64), [], np.zeros((B, 0))
    pos = np.array([r["positive"] for r in rows], bool)
    nv = np.array([r["n_val"] for r in rows], np.int64)
    subsets = [("all", np.ones(len(rows), bool)),
               ("accepted", np.array([not r["on_starter"] for r in rows], bool))]
    subsets += [(f"n={n}", nv == n) for n in sorted(set(nv.tolist()))]
    out = {"role": ROLE, "starter_loop_reading": STARTER_LOOP_READING, "loops": len(rows),
           "instances": len(set(inst)), "cells": int(len(set(u.tolist()))),
           "starter_loops": sum(bool(r["on_starter"]) for r in rows),
           "flagged_starter_loops": {rule: sum(bool(r["on_starter"] and r[field]) for r in rows)
                                     for rule, field in (("mean", "flag"), ("t_bound", "flag_t"))},
           "loops_with_failed_reproductions": sum(r["n_failed"] > 0 for r in rows),
           "failed_reproductions": sum(r["n_failed"] for r in rows),
           "bootstrap": {"B": B, "seed": inference.SEED, "parts": ["inference", *parts],
                         "unit": "(namespace, instance, draw) cell within instance", "interval": "percentile 95%"},
           "rules": {}}
    for rule, field in (("mean", "flag"), ("t_bound", "flag_t")):
        f = np.array([r[field] for r in rows], bool)
        out["rules"][rule] = {name: _table(W, f, pos, keep) for name, keep in subsets}
    return out


def _sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def report(run_id: str, loops_jsonl: list[Path], *, out_root: Path = AUDIT_RAW, out: Path | None = None,
           prereg_version: str | None = None, B: int = inference.BOOTSTRAP, git: dict | None = None) -> dict:
    """The readings of a decided run against the loops.jsonl lines of its source runs: ``summary.json`` and
    ``meta.json`` in ``out`` (default ``results/strategy-audit/<run_id>/``)."""
    run_dir = Path(out_root) / run_id
    meta = records.read_json(run_dir / "meta.json")
    prereg = _guard_for(meta["params"], "the strategy audit's report", prereg_version)
    s = settings_from_json(meta["params"]["settings"])
    if meta["params"].get("key_fingerprint") != fingerprint(PUBLIC_TEST_KEY) and s != PINNED:
        raise Refused("the strategy audit's report: PREREG section 6.4 pins the audit's settings; this run's differ")
    decisions = records.read_jsonl(run_dir / "decisions.jsonl")
    dmeta = records.read_json(run_dir / "decisions.meta.json")
    lines = [r for p in loops_jsonl for r in records.read_jsonl(Path(p))]
    rows, skipped = join_truth(decisions, lines, s)
    res = {"audit": AUDIT, "run_id": run_id, "decided": len(decisions), "pending": dmeta.get("pending"),
           "skipped_loops": dmeta.get("skipped_loops"), "joined": len(rows),
           "not_joined": [list(x) for x in skipped], "truth": f"E1 > {s.truth_su:g} SU at the loop's n, K = {s.read_K}",
           **readings(rows, B=B)}
    out = Path(out) if out is not None else AUDIT_COMMITTED / run_id
    out.mkdir(parents=True, exist_ok=True)
    g = git if git is not None else common.git_info()
    info = {"experiment": AUDIT, "run_id": run_id, "git_commit": g.get("git_commit"),
            "git_dirty_tracked": g.get("git_dirty_tracked"), "prereg_sha256": prereg,
            "settings_sha256": common.settings_hash(s), "audit_code_sha256": _module_sha256(),
            "decisions_sha256": _sha_file(run_dir / "decisions.jsonl"),
            "loops_jsonl": [{"path": str(p), "sha256": _sha_file(Path(p))} for p in loops_jsonl],
            "raw_path": str(run_dir), "utc": records.utc_now()}
    records.write_json(out / "summary.json", res, out / "tmp")
    records.write_json(out / "meta.json", info, out / "tmp")
    return res


# plan mode ------------------------------------------------------------------------------------------------------------
def worst_call_inputs(m: ModelSetting, role: str) -> dict:
    """The inputs of ``budget.worst_call_usd`` for one role's model, and the value (checked against the function)."""
    spec = m.proposer(role)
    prov = providers.get(spec.provider)
    pr = llm.price(spec.model, spec.tier, prov)
    geo = prov.geo_max() if prov.geo_multipliers else 1.0
    tokens_in = budget.PLANNING_INPUT_TOKENS + budget.TEMPLATE_TOKENS
    value = (tokens_in * pr.input_max() + spec.max_tokens * pr.output) / 1e6 * geo
    worst = budget.worst_call_usd(spec)
    if not math.isclose(value, worst, rel_tol=1e-12):
        raise AssertionError(f"{role}: the worst call's inputs give {value}, budget.worst_call_usd {worst}")
    return {"provider": spec.provider, "model": spec.model, "tier": spec.tier,
            "reasoning_effort": spec.reasoning_effort, "planning_input_tokens": budget.PLANNING_INPUT_TOKENS,
            "template_tokens": budget.TEMPLATE_TOKENS, "input_usd_per_mtok_max": pr.input_max(),
            "output_usd_per_mtok": pr.output, "max_tokens": spec.max_tokens, "geo_max": geo,
            "price_source_date": prov.price_date(spec.model, spec.tier), "worst_call_usd": worst}


def plan_record(design_configs, s: AuditSettings | None = None, *, run_dir: Path | None = None) -> dict:
    """The audit's size from the design grid alone (run configs, no loop record): loops (by n), units and calls per
    role (1 description and k reproductions per loop), sandbox evaluations, and the worst case by the runner's
    planning rule; with ``run_dir``, the finished units of that run and what remains."""
    s = s or AuditSettings()
    if s.describer is None or s.reproducer is None:
        raise Refused("the plan prices the describer's and the reproducer's models: both must be set")
    grid, shas = common.design_grid(design_configs, **common.loop_filter(s))
    common.check_cells(grid)
    loops = {sp.loop_id: sp for sp in grid}
    L = len(loops)
    calls = {ROLES[0]: L, ROLES[1]: s.k * L}
    finished = Counter()
    if run_dir is not None and (Path(run_dir) / "units.jsonl").exists():
        finished = Counter(ROLE_OF[r["kind"]] for r in common.read_units(Path(run_dir)).values())
    remaining = {r: max(0, calls[r] - finished.get(r, 0)) for r in ROLES}
    inputs = {ROLES[0]: worst_call_inputs(s.describer, ROLES[0]), ROLES[1]: worst_call_inputs(s.reproducer, ROLES[1])}

    def usd(c: dict) -> float:  # the runner's planning reservation (gates.paid.PaidSession.reservation)
        return sum(c[r] * inputs[r]["worst_call_usd"] * budget.RESERVE_FACTOR for r in ROLES)

    return {"audit": AUDIT, "design_sha256": shas, "grid_loops": L,
            "loops_by_n": {str(n): c for n, c in sorted(Counter(int(sp.n_val) for sp in loops.values()).items())},
            "B": s.B, "k": s.k, "units": {"describe": L, "reproduce": s.k * L, "total": (1 + s.k) * L},
            "calls": calls, "sandbox_evaluations": s.k * L, "finished_units": dict(finished),
            "remaining_calls": remaining,
            "worst_case": {
                "formula": "reservation = sum over roles of calls x worst_call x RESERVE_FACTOR; worst_call = "
                           "((PLANNING_INPUT_TOKENS + TEMPLATE_TOKENS) x input_max + max_tokens x output) / 1e6 x "
                           "geo_max (budget.worst_call_usd; gates.paid.PaidSession.reservation)",
                "reserve_factor": budget.RESERVE_FACTOR, "per_role": inputs,
                "per_loop_usd": sum((1 if r == ROLES[0] else s.k) * inputs[r]["worst_call_usd"] * budget.RESERVE_FACTOR
                                    for r in ROLES),
                "total_usd": usd(calls), "remaining_usd": usd(remaining),
                "notes": "one call per unit, as the runner's planning guard counts; a unit may try again after an "
                         "unusable response (at most harness.loop.MAX_UNUSABLE_TRIES), each try under the hard "
                         "per-call guard; the milestone's cap and the approved piece bound every session"}}


# CLI ------------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None, *, roots=None, data=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan", help="units, calls and the worst case from the design grid (no loop record)")
    pl.add_argument("--design-config", action="append", required=True, type=Path)
    pl.add_argument("--run-id", default=None, help="an audit run whose finished units to subtract")
    r = sub.add_parser("run")
    r.add_argument("--run-id", required=True)
    r.add_argument("--source-run", action="append", required=True)
    r.add_argument("--design-config", action="append", required=True, type=Path)
    r.add_argument("--paid", action="store_true", help="allow paid LLM calls (after the budget check)")
    r.add_argument("--max-loops", type=int, default=None)
    r.add_argument("--max-usd", type=float, default=None)
    r.add_argument("--workers", type=int, default=1, help="1-24 on the 285H, 1-3 on the N100 (amendment B13)")
    r.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES,
                   help="stop taking units after this (a unit in flight still finishes, and a flex call may take up "
                        "to 900 s x 6 tries): run long sessions detached with bottomless.detach, watch status.json, "
                        "stop with the run folder's STOP file")
    r.add_argument("--keep-streams", action="store_true")
    r.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    dc = sub.add_parser("decide")
    dc.add_argument("--run-id", required=True)
    dc.add_argument("--prereg-version", default=None)
    rp = sub.add_parser("report")
    rp.add_argument("--run-id", required=True)
    rp.add_argument("--loops-jsonl", action="append", required=True, type=Path)
    rp.add_argument("--prereg-version", default=None)
    rp.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan_record(a.design_config, run_dir=AUDIT_RAW / a.run_id if a.run_id else None), indent=1))
        return 0
    if a.cmd == "decide":
        print(json.dumps(decide(a.run_id, data=data, prereg_version=a.prereg_version), indent=1))
        return 0
    if a.cmd == "report":
        res = report(a.run_id, a.loops_jsonl, out=a.out, prereg_version=a.prereg_version)
        print(json.dumps({k: res[k] for k in ("run_id", "decided", "joined", "loops", "starter_loops")}, indent=1))
        return 0
    res = run(a.run_id, a.source_run, roots=roots or runner.Roots(), data=data, workers=a.workers,
              max_minutes=a.max_minutes, max_loops=a.max_loops, max_usd=a.max_usd, allow_paid=a.paid,
              keep_streams=a.keep_streams, prereg_version=a.prereg_version, design_configs=a.design_config)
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
