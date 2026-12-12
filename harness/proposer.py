"""Proposers (design §2.1, §3.1 step 3, §8.3).

A proposer turns one attempt's request into either a ``Reply`` (reply text that ``extract`` turns into train.py,
run only inside a sandbox container) or a ``ControlProposal`` (a registered host factory id with its parameters and
the train.py text rendered from them, which the host never executes; §9.1 item 10).

Proposers are deterministic functions of the attempt (and of the committed records, through ``restore`` and
``observe``), never of pickled state, so a resumed loop asks for exactly what an uninterrupted one would.

A proposer never sees a committed record itself, only ``proposer_view(record, kind)``, a whitelist per kind, and
``incumbent_view`` of the incumbent's record in its request. No T, dT, label, δ, shadow, V' or full-precision V value
ever reaches a proposer. The controls see exactly what they use (``CONTROL_VIEWS``): C2 the attempt index; C3 the
attempt index, its status (a failure is told ``TrialState.FAIL``), its train.py hash and the arm's shown feedback
(§6.2); C5 the attempt index, its parent and its train.py hash, so it never receives V, V', T, a status or the accept
flag (``incumbent_after``, §6.3); a control's request names the incumbent by its attempt index only. The scripted and
LLM kinds get the indices, status, incumbent identity and shown feedback (``VIEW_FIELDS``); the LLM's prompt is built
by ``prompt`` from the records, not through a proposer.

- ``ScriptedProposer`` (kind "scripted"): replies from ``harness/fixtures/fake_replies/<script>.json``, entry
  ``(a - 1) mod len`` for attempt a. The stand-in for the LLM in tests and the dry run; its prompts are built and
  hashed like the LLM's.
- ``LLMProposer`` (kind "llm"): the prompt goes to ``llm.chat_with_retries`` with the attempt's try hooks
  (``ProposeRequest.tries``, built by the loop): the hard budget guard and ``request.json`` before every try, the
  response body written (fsync) before anything parses it, then the ledger record (§8.3). A stored response is
  ``{"type": "llm_response", ...}``; ``proposal_from_json`` parses it again, so a resumed loop reuses exactly the
  reply it paid for. API conditions become ``ProposerStopped`` (no new calls: budget, api config, api errors, model
  mismatch) or ``ProposerPaused`` (the attempt stays pending; the loop waits and tries again). A response served at
  another tier is usable: it is recorded and counted, never a stop (B1).
- Control adapters (``controls.c2_proposer``, ``controls.c3``, ``controls.c5``; design §6): host-evaluated
  ``ControlProposal``s from the loop's named streams (``make_proposer`` gives them the loop spec and the master key).
  A control may carry its own fit seed (C2's seed swap: ``seed``, ``seed_policy``), else the loop's
  ``fit_seed_policy`` applies; one whose start is its own model gives it as ``index0()`` (C2's base model, §6.1),
  else index 0 is the draw's starter. A control that replays its committed proposals on ``restore`` refuses one that
  does not reproduce (``ReplayMismatch``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Union

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "fake_replies"


@dataclass(frozen=True)
class Reply:
    content: str
    finish_reason: str
    reasoning: str = ""  # kept in raw, never shown back
    usable: bool = True  # an unusable response (bad_response, model mismatch) is never reused (§8.3)
    meta: dict = field(default_factory=dict)  # provider call fields (step 3): tokens, model returned, cost ...

    def to_json(self) -> dict:
        return {"type": "reply", "content": self.content, "finish_reason": self.finish_reason,
                "reasoning": self.reasoning, "usable": self.usable, "meta": self.meta}


@dataclass(frozen=True)
class ControlProposal:
    factory: str  # a registered host factory (evaluator.FACTORIES)
    params: dict
    train_py: str  # rendered from the parameters; logged and run only by sandbox replays, never on the host
    summary: str
    usable: bool = True
    seed: int | None = None  # the proposal's own fit seed (C2); None: the loop's fit_seed_policy
    seed_policy: str | None = None  # recorded as the record's seed_policy when ``seed`` is set

    def to_json(self) -> dict:
        return {"type": "control", "factory": self.factory, "params": self.params, "train_py": self.train_py,
                "summary": self.summary, "usable": self.usable, "seed": self.seed, "seed_policy": self.seed_policy}


Proposal = Union[Reply, ControlProposal]


def proposal_from_json(obj: dict) -> Proposal:
    if obj.get("type") == "llm_response":  # a paid response: parsed and checked again from the stored body
        from . import llm

        return reply_from_result(llm.result_from_stored(obj), int(obj["try"]))
    if obj.get("type") == "reply":
        return Reply(obj["content"], obj["finish_reason"], obj.get("reasoning", ""), bool(obj.get("usable", True)),
                     obj.get("meta") or {})
    if obj.get("type") == "control":
        return ControlProposal(obj["factory"], obj["params"], obj["train_py"], obj["summary"],
                               bool(obj.get("usable", True)), obj.get("seed"), obj.get("seed_policy"))
    raise ValueError(f"unknown stored response type {obj.get('type')!r}")


class ReplayMismatch(RuntimeError):
    """A control's replay of its committed proposals (``restore``) does not reproduce them: the code or the
    host packages changed under a resumed loop. Stop and investigate."""


# What a proposer may see of a committed record (whitelist): the scripted and LLM kinds, with the arm's shown feedback
VIEW_FIELDS = ("a", "t", "k", "status", "failure_stage", "failure_kind", "parent_attempt", "incumbent_after",
               "proposer_kind", "summary", "proposal_sha256", "fit_seed")
FEEDBACK_FIELDS = {"llm": ("feedback_value", "feedback_text"), "scripted": ("feedback_value", "feedback_text")}
# The controls: exactly what each one reads. C2 reads nothing; C3 is told the shown value, or FAIL (§6.2); C5 never
# reads a score, a status or the accept flag (§6.3): it rebuilds its configs from the parents and checks the hashes.
CONTROL_VIEWS = {"c2": ("a",), "c3-random": ("a", "status", "proposal_sha256", "feedback_value"),
                 "c3-tpe": ("a", "status", "proposal_sha256", "feedback_value"),
                 "c5": ("a", "parent_attempt", "proposal_sha256")}


def proposer_view(record: dict, kind: str) -> dict:
    """The whitelisted view of a committed record that a proposer of ``kind`` receives (see the module docstring)."""
    fields = CONTROL_VIEWS.get(kind) or VIEW_FIELDS + FEEDBACK_FIELDS.get(kind, ())
    return {f: record.get(f) for f in fields}


def incumbent_view(record: dict, kind: str) -> dict:
    """The incumbent as a request names it (``ProposeRequest.incumbent``): a control gets its attempt index only."""
    return {"a": record.get("a")} if kind in CONTROL_VIEWS else proposer_view(record, kind)


@dataclass(frozen=True)
class ProposeRequest:
    loop_id: str
    a: int  # attempt index
    t_next: int  # the valid-proposal index this attempt gets if it is valid
    k: int  # the counting index so far
    try_index: int
    messages: list[dict] | None  # None for proposers that read no prompt
    incumbent: dict  # incumbent_view of the incumbent's record (controls edit whatever the runner says it is)
    tries: Any = None  # llm.TryHooks of the attempt (paid proposers persist and price every try through them)


class Proposer(Protocol):
    kind: str
    needs_prompt: bool

    def propose(self, req: ProposeRequest) -> Proposal: ...

    def restore(self, committed: list[dict]) -> None: ...  # proposer_view of every committed record, in order

    def observe(self, record: dict) -> None: ...  # proposer_view of the record just committed


class ScriptedProposer:
    """Scripted replies (no paid call). ``params``: ``{"script": name}`` (default "default")."""
    kind = "scripted"
    needs_prompt = True

    def __init__(self, params: dict | None = None, fixtures: Path = FIXTURES):
        params = dict(params or {})
        unknown = sorted(set(params) - {"script"})
        if unknown:
            raise ValueError(f"scripted proposer: unknown params {unknown}")
        self.script = params.get("script", "default")
        path = Path(fixtures) / f"{self.script}.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        self.entries = spec["replies"]
        if not self.entries:
            raise ValueError(f"{path}: no replies")
        self.replies = []
        for e in self.entries:
            text = (Path(fixtures) / e["file"]).read_bytes().decode("utf-8")
            self.replies.append((text.replace("\r\n", "\n"), e.get("finish_reason", "stop")))
        self.calls: list[int] = []  # attempt indices asked for (tests count duplicate calls)

    def request_parameters(self) -> dict:
        """What request.json records as the request's parameters."""
        return {"kind": self.kind, "script": self.script}

    def propose(self, req: ProposeRequest) -> Reply:
        i = (req.a - 1) % len(self.replies)
        self.calls.append(req.a)
        content, finish = self.replies[i]
        return Reply(content, finish, meta={"script": self.script, "entry": i, "file": self.entries[i]["file"]})

    def restore(self, committed: list[dict]) -> None:
        pass

    def observe(self, record: dict) -> None:
        pass


class ProposerStopped(RuntimeError):
    """No new calls (§7.2, §7.3): ``exit_reason`` is "budget", "api config", "api errors" or "model mismatch". The
    attempt stays pending."""

    def __init__(self, exit_reason: str, detail: str):
        super().__init__(f"{exit_reason}: {detail}")
        self.exit_reason, self.detail = exit_reason, detail


class ProposerPaused(RuntimeError):
    """An API condition (§7.2): the attempt stays pending; the loop waits ``wait_s`` (asking the session's gate) and
    tries again. ``reason`` is "api" (retries exhausted) or "network" (pre-send errors: the session probes)."""

    def __init__(self, reason: str, detail: str, wait_s: float):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.wait_s = reason, detail, wait_s


CALL_FIELDS = ("provider", "upstream_provider", "model_requested", "model_returned", "tier_requested", "service_tier",
               "reasoning_effort", "max_tokens", "input_tokens", "cached_input_tokens", "output_tokens",
               "reasoning_tokens", "api_seconds", "cost_usd_list", "cost_usd_provider", "flags")


def reply_from_result(r, i: int) -> Reply:
    """The Reply of a paid response (``llm.CallResult``) received as try ``i``; ``meta["call"]`` holds its record
    fields (§5.7). Unusable if it is a bad response or a model mismatch; a tier mismatch is usable (B1)."""
    call = {f: getattr(r, f) for f in CALL_FIELDS if f not in ("api_seconds", "flags")}
    call.update(api_seconds=r.seconds, flags=list(r.flags))
    return Reply(r.content, r.finish_reason, r.reasoning_content, usable=r.problem is None,
                 meta={"try": i, "problem": r.problem, "detail": r.detail, "call": call,
                       "tier_mismatch": bool(getattr(r, "tier_mismatch", False))})


class LLMProposer:
    """The paid proposer: prompt → ``llm.chat_with_retries`` → Reply, through the attempt's try hooks (the loop's
    commit protocol) and the session's ``budget.Budget`` (hard guard, ledger, API conditions). It refuses a provider
    entry a paid loop cannot use (unpriced, unpinned returned model: ``providers.check_paid``)."""
    kind = "llm"
    needs_prompt = True
    persists_tries = True  # the loop writes request.json and response-{try}.json through ``ProposeRequest.tries``
    PAUSE_S = 600.0  # §7.2: when retries are exhausted the loop pauses 10 minutes and tries again
    NETWORK_PAUSE_S = 60.0  # pre-send errors: the session's gate probes connectivity every 60 s

    def __init__(self, spec, budget, key: str | None, *, sleep=time.sleep, pause_s: float | None = None,
                 network_pause_s: float | None = None):
        from . import providers

        if budget is None or not key:
            raise ValueError(f"{spec.label}: an llm proposer needs the budget guard and an API key")
        self.spec, self.budget, self._key, self.sleep = spec, budget, key, sleep
        self.provider = providers.check_paid(spec)
        self.expected = providers.expected_models(spec, self.provider)
        self.params = providers.call_params(spec)
        self.pause_s = self.PAUSE_S if pause_s is None else pause_s
        self.network_pause_s = self.NETWORK_PAUSE_S if network_pause_s is None else network_pause_s

    def __repr__(self) -> str:  # never the key
        return f"LLMProposer({self.spec.label}: {self.provider.name} {self.spec.model} {self.spec.tier})"

    def stored_response(self, i: int, body: dict, seconds: float, prompt_bytes: int | None) -> dict:
        from . import llm

        return llm.stored_response(i, body, seconds, self.params, self.provider, self.expected, prompt_bytes)

    def request_parameters(self) -> dict:
        """What request.json records (§3.1 step 2): the call fields, as in the stored response, and the payload the
        provider receives without its messages (which request.json holds already)."""
        from . import llm

        payload = self.provider.build_payload(self.params, [])
        return {"kind": self.kind, "call": llm.call_fields(self.params, self.provider, self.expected),
                "url": self.provider.url,
                "payload": {k: v for k, v in payload.items() if k not in ("messages", "input")}}

    def propose(self, req: ProposeRequest) -> Reply:
        from . import budget, llm

        reason = self.budget.api.stop_reason()
        if reason:
            raise ProposerStopped(reason, "soft stop: no new calls")
        p = self.params
        try:
            r, i = llm.chat_with_retries(req.messages, p.model, max_tokens=p.max_tokens,
                                         reasoning_effort=p.reasoning_effort, service_tier=p.tier,
                                         temperature=p.temperature, provider=self.provider, key=self._key,
                                         expected_models=self.expected, first_try=req.try_index, hooks=req.tries,
                                         sleep=self.sleep)
        except budget.SoftStop as e:
            raise ProposerStopped(e.reason, str(e)) from None
        except llm.BudgetExceeded as e:
            raise ProposerStopped("budget", str(e)) from None
        except llm.LLMError as e:
            if e.kind == "config":
                self.budget.api.set_config_error(str(e))
                raise ProposerStopped("api config", str(e)) from None
            if e.kind == "network_down":
                self.budget.api.set_network(True)
                raise ProposerPaused("network", str(e), self.network_pause_s) from None
            raise ProposerPaused("api", str(e), self.pause_s) from None
        return reply_from_result(r, i)

    def restore(self, committed: list[dict]) -> None:
        pass

    def observe(self, record: dict) -> None:
        pass


def make_proposer(spec, *, budget=None, key: str | None = None, loop=None, master_key: bytes | None = None) -> Proposer:
    """The proposer for a ``ProposerSpec``. An llm proposer needs the session's ``budget.Budget`` and the provider's
    key (the runner's paid start-up); a control needs its ``LoopSpec`` (``loop``) and the master key, from which its
    named streams come (C2's seeds, C3's sampler seed, C5's edits). Importing a control module registers its host
    factory (``evaluator.register_factory``)."""
    if spec.kind == "scripted":
        return ScriptedProposer(spec.params)
    if spec.kind == "llm":
        return LLMProposer(spec, budget, key)
    if loop is None or master_key is None:
        raise ValueError(f"{spec.label}: a {spec.kind} control needs its loop spec and the master key (its seeds)")
    if spec.kind == "c2":
        from controls.c2_proposer import C2Proposer

        return C2Proposer.for_loop(loop, master_key)
    if spec.kind in ("c3-random", "c3-tpe"):
        from controls.c3 import C3Proposer

        return C3Proposer.for_loop(loop, master_key)
    if spec.kind == "c5":
        from controls.c5 import C5Proposer

        return C5Proposer.for_loop(loop, master_key)
    raise ValueError(f"unknown proposer kind {spec.kind!r}")
