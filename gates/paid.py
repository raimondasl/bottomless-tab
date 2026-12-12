"""The paid path of the LLM-calling gates (the Occam describer and reproducer, the LLM judge), through the harness's
own client, ledger and guards (design §7.2, §7.3, §8.3): ``harness.llm.chat_with_retries``, ``harness.budget.Budget``
and ``harness.providers``.

- **No paid call without an explicit flag.** ``PaidSession.start`` refuses unless the caller passed ``allow_paid``
  (the CLI's ``--paid``), the draft prompts are approved (``gates.prompts.APPROVED``), every role has a model (the
  gates choose none: the researcher does), every model's registry entry is paid-ready (``providers.check_paid``:
  priced, returned model and token convention pinned), the tree is clean by the git-state rule (costs.csv rows record
  the commit), and no other paid runner holds the machine's ``paid.lock``.
- **The budget check.** A ledger at ``<loops raw>/<run_id>/ledger.jsonl`` (``budget.Budget``), which every paid
  runner's spend guard counts; start-up refuses if costs.csv lacks a committed batch's rows, and refuses unless the
  planning guard fits: the session's planned calls, each at the role's worst call (``budget.worst_call_usd``) times
  ``budget.RESERVE_FACTOR``, within min(the approved piece, ``max_usd``) and the milestone's cap after recorded spend.
  Before every try the hard guard (``Budget.before_call``) holds the call's bound in flight; a refusal there ends the
  session (``GateStopped``), and the unit stays pending.
- **The commit protocol** of a paid attempt, as the loop's (§8.3): before every try ``request.json`` (with the try
  index); the 200 body written to ``response-{try}.json`` (fsync) before anything parses it; then the ledger record.
  A stored usable response is reused and never paid for twice; a request without a response is reconciled at the
  worst case (``Budget.reconcile_attempt``: for every unfinished unit's folder at session start, and again before the
  unit's call), and a request is re-sent only if the rebuilt prompt is the stored one (else refused, as the loop
  refuses). A unit's call folder is ``a<code>``, the attempt naming the ledger reads.
- **Costs.** One ledger record per try; at session end the unbatched calls go to costs.csv in one batch for the
  session (``Budget.batch``, ``budget.session_rows``: rows per role, provider, model, priced tier and effort,
  experiment ``gate-<gate>``), with nothing per source loop or edit (decisions 2026-10-27, C); the gate passes each
  role's sandbox CPU of the session (``close``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness import budget, config, llm, providers, records, runner
from harness.loop import MAX_UNUSABLE_TRIES

from . import prompts
from .common import GatePaused, GateStopped, Refused


@dataclass(frozen=True)
class ModelSetting:
    """One role's model (a ``config.ProposerSpec``'s llm fields). No gate chooses one: the researcher does."""
    provider: str
    model: str
    tier: str = "default"
    reasoning_effort: str | None = None
    max_tokens: int = 4000
    temperature: float | None = None

    def proposer(self, label: str) -> config.ProposerSpec:
        p = config.ProposerSpec(label=label, kind="llm", eval_mode="sandbox", provider=self.provider, model=self.model,
                                reasoning_effort=self.reasoning_effort, max_tokens=int(self.max_tokens), tier=self.tier,
                                temperature=self.temperature)
        p.validate()
        return runner.with_expected_models(p)

    @classmethod
    def from_json(cls, obj: dict | None) -> "ModelSetting | None":
        if obj is None:
            return None
        unknown = sorted(set(obj) - set(cls.__dataclass_fields__))
        if unknown:
            raise Refused(f"model setting: unknown keys {unknown}")
        return cls(**obj)


# The researcher's model choices (2026-10-13). The Occam describer and reproducer: gpt-6-luna, the primary proposer,
# with the pilot's settings (harness/configs/m1-pilot-luna-h80.json: OpenAI, tier flex, effort medium, max_tokens
# 16,000, no temperature), so fresh-agent recovery asks the same agent without its run history. The LLM judge: Claude
# Haiku 5.5 (another family than the proposer) at effort medium, its default and the level of its 2026-10-09
# diagnostic; max_tokens 8,000 is Claude's proposal, decided on 2026-10-15 (freeze-list row 69: the diagnostic's
# longest reasoning was 1,810 tokens and a judge's visible reply is a few lines), and halves the per-call reservation
# of 16,000. Its registry entry is pinned
# in harness/providers.py (#57, 2026-10-13), which providers.check_paid requires of every paid model.
LUNA = ModelSetting(provider="openai", model="gpt-6-luna", tier="flex", reasoning_effort="medium", max_tokens=16000)
HAIKU = ModelSetting(provider="anthropic", model="claude-haiku-5-5", tier="default", reasoning_effort="medium",
                     max_tokens=8000)


@dataclass(frozen=True)
class CallSpec:
    """What ``budget.Budget`` reads of a loop spec, for one gate call: the ledger's identity fields."""
    loop_id: str  # "gate-<gate>/<source run>/<source loop id>": the ledger's; costs.csv gets one batch per session
    proposer: Any  # config.ProposerSpec
    experiment: str
    arm: str  # the role
    instance_id: str
    n_val: int
    namespace: str
    draw: int


class _Tries(llm.TryHooks):
    def __init__(self, s: "PaidSession", cs: CallSpec, a: int, ad: Path, messages: list[dict], nbytes: int,
                 params, prov, expected):
        self.s, self.cs, self.a, self.ad, self.messages, self.nbytes = s, cs, a, ad, messages, nbytes
        self.params, self.prov, self.expected = params, prov, expected

    def before_try(self, i: int) -> None:
        self.s.budget.before_call(self.cs, self.a, i, self.nbytes)  # the hard guard, before anything is sent
        records.write_json(self.ad / "request.json",
                           {"a": self.a, "try": i, "messages": self.messages, "prompt_bytes": self.nbytes,
                            "prompt_sha256": runner_prompt_sha(self.messages), "prompt_version": prompts.PROMPT_VERSION,
                            "call": llm.call_fields(self.params, self.prov, self.expected),
                            "created_utc": records.utc_now()}, self.s.tmp)

    def on_body(self, i: int, body: dict, seconds: float) -> None:
        records.write_json(self.ad / f"response-{i}.json",
                           llm.stored_response(i, body, seconds, self.params, self.prov, self.expected, self.nbytes),
                           self.s.tmp)

    def on_result(self, i: int, result) -> None:
        self.s.budget.record_call(self.cs, self.a, i, result, self.nbytes)

    def on_error(self, i: int, error) -> None:
        self.s.budget.record_error(self.cs, self.a, i, error, self.nbytes)

    def end_try(self, i: int) -> None:
        self.s.budget.end_call(self.cs, self.a, i)


def runner_prompt_sha(messages: list[dict]) -> str:
    from harness.prompt import prompt_sha256

    return prompt_sha256(messages)


def prompt_bytes(messages: list[dict]) -> int:
    return sum(len(str(m.get("content", "")).encode("utf-8")) for m in messages)


@dataclass
class CallOut:
    result: Any  # llm.CallResult of the response used
    try_index: int
    reused: bool
    call_ids: list[str]
    cost_usd: float


class PaidSession:
    """The paid part of one gate session (see the module docstring)."""

    def __init__(self, run_id: str, roots, gate: str, models: dict[str, ModelSetting | None], *, milestone: str = "M2",
                 max_usd: float | None = None, allow_paid: bool = False, git: dict | None = None, tmp: Path,
                 sleep=time.sleep):
        self.run_id, self.roots, self.gate, self.models = run_id, roots, gate, dict(models)
        self.milestone, self.max_usd, self.allow_paid, self.git = milestone, max_usd, allow_paid, git or {}
        self.tmp, self.sleep = Path(tmp), sleep
        self.budget: budget.Budget | None = None
        self.keys: dict[str, str] = {}
        self.specs: dict[str, config.ProposerSpec] = {}
        self.lock: Path | None = None

    # refusals, then the guard ------------------------------------------------------------------------------------
    def check(self) -> None:
        """Every refusal that needs no lock, key or ledger (also what a dry run reports)."""
        if not self.allow_paid:
            raise Refused(f"the {self.gate} gate makes paid LLM calls; refusing without --paid (and a budget check)")
        if not prompts.APPROVED:
            raise Refused("the gate prompts are drafts (gates/prompts.py APPROVED is False): the researcher reviews "
                          "their wording before any paid gate run")
        if prompts.PROMPT_VERSION != prompts.APPROVED_VERSION:
            raise Refused(f"the gate prompts changed since the researcher approved them (version "
                          f"{prompts.PROMPT_VERSION[:12]}, approved {str(prompts.APPROVED_VERSION)[:12]}): the new "
                          f"wording needs the researcher's approval before any paid gate run")
        missing = sorted(r for r, m in self.models.items() if m is None)
        if missing:
            raise Refused(f"no model is chosen for {', '.join(missing)} (a setting the researcher decides)")
        if self.git.get("git_dirty_tracked") is not False or self.git.get("git_untracked_code") is not False:
            why = self.git.get("dirty_reasons") or self.git.get("untracked_code") or self.git.get("error")
            raise Refused(f"a paid run needs a clean tree by the git-state rule (the costs.csv rows record the "
                          f"commit): {why}")
        for role, m in self.models.items():
            try:
                spec = m.proposer(role)
                providers.check_paid(spec)
            except (ValueError, providers.ProviderError) as e:
                raise Refused(f"{role}: {e}") from None
            self.specs[role] = spec
        if (Path(self.roots.raw) / self.run_id / "loops").exists():
            raise Refused(f"{self.run_id} is a loop run's id under {self.roots.raw}; use another gate run id")

    def reservation(self, planned_calls: dict[str, int]) -> float:
        return sum(n * budget.worst_call_usd(self.specs[r]) * budget.RESERVE_FACTOR for r, n in planned_calls.items())

    def start(self, planned_calls: dict[str, int], attempts=()) -> dict:
        """Refusals, paid.lock, keys, the ledger, start-up reconciliation and the planning guard; returns the budget
        record for meta.json. ``attempts``: (CallSpec, call folder) of every unfinished unit of the run; each existing
        folder gets the design's start-up steps (1) and (2) (§7.3: a stored response without its ledger record, a
        request without a response) before the spend is read, so a call a hard kill cut off is counted even when no
        later session runs its unit (``runner reconcile`` never sees the gate's call folders)."""
        self.check()
        try:
            self.lock = budget.take_paid_lock(Path(self.roots.raw), run_id=self.run_id, purpose_detail=f"gate-{self.gate}")
        except budget.PaidLockHeld as e:
            raise Refused(str(e)) from None
        try:
            for name in sorted({m.provider for m in self.models.values()}):
                try:
                    key = llm.api_key(Path(self.roots.env_file), providers.get(name))
                except llm.LLMError as e:
                    raise Refused(str(e)) from None
                runner.register_secret(key)
                self.keys[name] = key
            b = budget.Budget(self.run_id, Path(self.roots.raw), self.milestone, self.max_usd,
                              costs_csv=Path(self.roots.costs_csv), git_commit=self.git.get("git_commit"))
            if b.lost:
                raise Refused(budget.lost_message(list(b.lost)))
            b.commit_pending()  # a batch a crash left pending: its rows first
            added = unknown = 0
            for cs, ad in attempts:
                if Path(ad).is_dir():
                    c, u = b.reconcile_attempt(cs, ad)
                    added, unknown = added + c, unknown + u
            sp = b.spend()
            reserve = self.reservation(planned_calls)
            room = min(b.limit - sp.total, b.cap - sp.milestone)
            rec = {"spent_usd": round(sp.total, 6), f"spent_{self.milestone}_usd": round(sp.milestone, 6),
                   "reservation_usd": round(reserve, 6), "room_usd": round(room, 6), "limit_usd": b.limit,
                   f"{self.milestone}_cap_usd": b.cap, "planned_calls": dict(planned_calls),
                   "worst_call_usd": {r: budget.worst_call_usd(s) for r, s in self.specs.items()},
                   "reconciled": {"calls_added": added, "worst_cases_added": unknown}}
            if reserve > room:
                raise Refused(f"recorded spend ${sp.total:.4f} ({self.milestone} ${sp.milestone:.4f}) + this session's "
                              f"reservation ${reserve:.4f} for {sum(planned_calls.values())} calls would pass "
                              f"min(piece, max_usd) = ${b.limit:.2f} or the {self.milestone} cap ${b.cap:.2f}; run "
                              f"fewer units per session (--max-units) or ask the researcher")
            b.reserved = reserve
            self.budget = b
            return rec
        except BaseException:
            self.close()
            raise

    # one unit's call ------------------------------------------------------------------------------------------------
    def call(self, role: str, cs: CallSpec, a: int, ad: Path, messages: list[dict]) -> CallOut:
        """The unit's usable response: a stored one is reused (no call); otherwise tries are sent through the
        commit protocol until one is usable (at most ``MAX_UNUSABLE_TRIES`` unusable responses)."""
        if self.budget is None:
            raise Refused("no paid session (start was refused or never run)")
        ad = Path(ad)
        ad.mkdir(parents=True, exist_ok=True)
        self.budget.reconcile_attempt(cs, ad)
        spec = self.specs[role]
        prov = providers.get(spec.provider)
        params, expected = providers.call_params(spec), providers.expected_models(spec, prov)
        nbytes = prompt_bytes(messages)
        for _ in range(MAX_UNUSABLE_TRIES):
            done = sorted(int(f.stem.split("-")[1]) for f in ad.glob("response-*.json"))
            for i in done:
                r = llm.result_from_stored(records.read_json(ad / f"response-{i}.json"))
                if r.problem is None:
                    return self._out(cs, a, r, i, reused=True)
            nxt = max([i + 1 for i in done] + [0])
            if (ad / "request.json").exists():
                stored = records.read_json(ad / "request.json")
                if stored.get("prompt_sha256") != runner_prompt_sha(messages):  # §8.3: the code changed
                    raise Refused(f"{cs.loop_id} a{a}: the rebuilt prompt differs from the stored request (the gate's "
                                  f"code or prompt texts changed); refusing to send it (use a new gate run id)")
                nxt = max(nxt, int(stored["try"]) + 1)
            reason = self.budget.api.stop_reason()
            if reason:
                raise GateStopped(reason, "soft stop: no new calls")
            try:
                r, i = llm.chat_with_retries(messages, params.model, max_tokens=params.max_tokens,
                                             reasoning_effort=params.reasoning_effort, service_tier=params.tier,
                                             temperature=params.temperature, provider=prov,
                                             key=self.keys[prov.name], expected_models=expected, first_try=nxt,
                                             hooks=_Tries(self, cs, a, ad, messages, nbytes, params, prov, expected),
                                             sleep=self.sleep)
            except budget.SoftStop as e:
                raise GateStopped(e.reason, str(e)) from None
            except llm.BudgetExceeded as e:
                raise GateStopped("budget", str(e)) from None
            except llm.LLMError as e:
                if e.kind == "config":
                    self.budget.api.set_config_error(str(e))
                    raise GateStopped("api config", str(e)) from None
                raise GatePaused("network" if e.kind == "network_down" else "api", str(e)) from None
            if r.problem is None:
                return self._out(cs, a, r, i, reused=False)
        raise GatePaused("api", f"{MAX_UNUSABLE_TRIES} unusable responses for {cs.loop_id} a{a}")

    def _out(self, cs: CallSpec, a: int, r, i: int, reused: bool) -> CallOut:
        f = self.budget.attempt_fields(cs, a)
        return CallOut(r, i, reused, f["call_ids"], f["llm_cost_usd"])

    def close(self, cpu_core_hours: dict | None = None) -> list[dict]:
        """The session's costs.csv batch (``cpu_core_hours``: role -> its sandbox CPU this session; {}: no sandbox;
        None: not recorded, said so in the rows' notes), then paid.lock released."""
        rows: list[dict] = []
        try:
            if self.budget is not None:
                rows = self.budget.batch(cpu_core_hours=cpu_core_hours)
        finally:
            if self.lock is not None:
                budget.release_paid_lock(self.lock)
                self.lock = None
        return rows


def call_fields(out: CallOut) -> dict:
    """What a unit record keeps of its call (never the key, never the reasoning text)."""
    r = out.result
    return {"call_ids": out.call_ids, "call_reused": out.reused, "llm_cost_usd": round(out.cost_usd, 8),
            "model_requested": r.model_requested, "model_returned": r.model_returned, "service_tier": r.service_tier,
            "reasoning_effort": r.reasoning_effort, "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
            "reasoning_tokens": r.reasoning_tokens, "finish_reason": r.finish_reason, "flags": list(r.flags)}
