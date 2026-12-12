"""What a paid request sends and how a 200 response is read, per API style (design §7.1; step-3 decision B2).

These functions decide the request an LLM proposer receives (the messages, max tokens, effort and tier fields) and
the reply text the loop extracts from (content, finish_reason, usage), so they are part of the llm kind's science
hash (``config.PROPOSER_FILES["llm"]``). The registry, prices and timeouts stay in ``harness.providers`` (infra).

The parsers are total: any JSON object gives a ``Reply`` (a field of the wrong type reads as missing), so a malformed
200 body becomes a bad response, never an exception between storing the body and recording the call.

OpenAI's Responses API, checked on OpenAI's documentation on 2026-10-04 (page content read as data):
- https://developers.openai.com/api/docs/guides/reasoning: ``POST /v1/responses`` with ``input`` (role/content
  messages), ``max_output_tokens`` (a bound on all generated tokens, reasoning included) and ``reasoning:
  {"effort": ...}``. A response cut at the limit has ``status`` "incomplete" and ``incomplete_details.reason``
  "max_output_tokens".
- https://developers.openai.com/api/reference/python/resources/responses: ``status`` (completed, failed,
  in_progress, cancelled, queued, incomplete), ``error`` {code, message}, ``output`` items (``message`` with
  ``output_text`` content; ``reasoning`` with a summary), ``service_tier`` (the tier actually used, which "may be
  different from the value set in the parameter"), ``usage`` {input_tokens, input_tokens_details.cached_tokens,
  output_tokens, output_tokens_details.reasoning_tokens, total_tokens}.
- https://developers.openai.com/api/docs/guides/prompt-caching: cache writes are reported as
  ``usage.input_tokens_details.cache_write_tokens``; input_tokens = uncached + cached + written.

Anthropic's Messages API (added 2026-10-08 for the Claude Haiku 5.5 diagnostic, the researcher's decision that day;
facts from Anthropic's documentation, checked by a research agent and an adversarial verifier, page content read as
data):
- https://platform.claude.com/docs/en/api/overview, https://platform.claude.com/docs/en/api/versioning: ``POST
  /v1/messages`` with the headers ``anthropic-version: 2023-06-01`` (the newest version) and ``content-type:
  application/json`` (``WIRE_HEADERS``; the key header is infra: ``Provider.auth_header``).
- https://platform.claude.com/docs/en/api/messages/create: ``model``, ``max_tokens``, ``messages`` (user and assistant
  turns) and a top-level ``system`` (a string); the reply's ``content`` blocks (``text``; ``thinking`` with its text
  and a signature; ``redacted_thinking``, opaque), ``stop_reason`` (end_turn, max_tokens, stop_sequence, tool_use,
  pause_turn, refusal, model_context_window_exceeded; never null in a non-streaming reply), ``model`` and ``usage``
  {input_tokens, cache_read_input_tokens, cache_creation_input_tokens, output_tokens, output_tokens_details
  .thinking_tokens, service_tier (standard, priority, batch)}; total input = input_tokens + cache_read_input_tokens +
  cache_creation_input_tokens. https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost:
  output_tokens includes the thinking tokens and is the billed total.
- https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide: the request ``thinking: {"type":
  "adaptive"}`` (adaptive thinking, on by default: omitting it is the same) and ``output_config: {"effort": ...}``
  (low, medium (default), high, xhigh, max; https://platform.claude.com/docs/en/build-with-claude/effort; no beta
  header). temperature, top_p and top_k: any value but the defaults returns a 400 and the docs advise omitting all
  three, so none is ever sent (a temperature is refused before any request, ``WireRefused``). An assistant prefill
  returns a 400: the messages must end with a user turn.
- https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback: a refusal is a 200 with stop_reason
  "refusal", empty content and ``stop_details``; Haiku 5.5 has no server-side fallback and a resend "usually returns
  another refusal" (https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-haiku-5-5).
"""

from __future__ import annotations

from dataclasses import dataclass, field


class WireRefused(ValueError):
    """A request its API style cannot carry as asked; refused before anything is sent (``llm`` raises it as a
    ``config`` error)."""


@dataclass(frozen=True)
class CallParams:
    """What a request asks for (the call fields of a ``ProposerSpec``)."""
    model: str
    max_tokens: int
    reasoning_effort: str | None = None
    tier: str | None = None  # None: the provider's default tier
    temperature: float | None = None


@dataclass(frozen=True)
class Reply:
    """A 200 response, normalised. ``error`` is None for a usable reply, else why it is unusable (bad_response)."""
    content: str
    reasoning: str
    finish_reason: str  # "stop", "length", "content_filter", ... (the provider's own string otherwise)
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    reasoning_tokens: int
    served_tier: str | None
    returned_model: str
    provider_cost: float | None
    error: str | None
    usage: dict = field(default_factory=dict, repr=False)
    upstream_provider: str | None = None
    # the Messages API only (the other parsers leave the defaults): the cache writes reported at the 1-hour TTL (a
    # subset of cache_write_tokens), the served inference_geo, and whether the usage carried a reasoning count
    # (None: the parser does not say)
    cache_write_1h_tokens: int = 0
    served_geo: str | None = None
    reasoning_reported: bool | None = None


def _int(x) -> int:
    try:
        return max(int(x or 0), 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def _list(x) -> list:
    return x if isinstance(x, list) else []


def _str(x) -> str | None:
    return x if isinstance(x, str) else None


def _reads_int(x) -> bool:
    """Whether a value is present and reads as an integer by ``_int``'s rule ("600", 600.0 and 0 included)."""
    if x is None:
        return False
    try:
        int(x)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _cost(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < float("inf") else None


# Chat Completions (DeepInfra) ---------------------------------------------------------------------------------------
def chat_completions_payload(p: CallParams, messages: list) -> dict:
    """OpenAI-compatible Chat Completions as DeepInfra serves it: ``max_tokens``, ``reasoning_effort``,
    ``service_tier`` only for a non-default tier (the smoke calls verified the default tier with it omitted)."""
    payload: dict = {"model": p.model, "messages": messages, "max_tokens": p.max_tokens}
    if p.reasoning_effort:
        payload["reasoning_effort"] = p.reasoning_effort
    if p.tier and p.tier != "default":
        payload["service_tier"] = p.tier
    if p.temperature is not None:
        payload["temperature"] = p.temperature
    return payload


def parse_chat_completions(body: dict) -> Reply:
    usage = _dict(body.get("usage"))
    choices = _list(body.get("choices"))
    choice = choices[0] if choices and isinstance(choices[0], dict) else None
    msg = choice.get("message") if choice is not None and isinstance(choice.get("message"), dict) else None
    finish = str(choice.get("finish_reason") or "") if choice is not None else ""
    error = None
    if body.get("error"):
        error = f"error object in a 200 response: {str(body.get('error'))[:300]}"
    elif msg is None:
        error = "no usable choices in a 200 response"
    elif finish == "error":
        error = "finish_reason 'error'"
    msg = msg or {}
    return Reply(content=str(msg.get("content") or ""),
                 reasoning=str(msg.get("reasoning_content") or msg.get("reasoning") or ""), finish_reason=finish,
                 input_tokens=_int(usage.get("prompt_tokens")),
                 cached_input_tokens=_int(_dict(usage.get("prompt_tokens_details")).get("cached_tokens")),
                 cache_write_tokens=0, output_tokens=_int(usage.get("completion_tokens")),
                 reasoning_tokens=_int(_dict(usage.get("completion_tokens_details")).get("reasoning_tokens")),
                 served_tier=_str(body.get("service_tier")), returned_model=str(body.get("model") or ""),
                 provider_cost=_cost(usage.get("estimated_cost")), error=error, usage=usage)


# the Responses API (OpenAI) -----------------------------------------------------------------------------------------
def openai_responses_payload(p: CallParams, messages: list) -> dict:
    """The Responses API: ``input`` messages, ``max_output_tokens``, ``reasoning.effort``, ``service_tier`` always
    (``"default"`` is a documented value; omitting it means the project's "auto"), ``store`` false (a single-turn
    request never needs the response kept)."""
    payload: dict = {"model": p.model, "input": messages, "max_output_tokens": p.max_tokens,
                     "service_tier": p.tier or "default", "store": False}
    if p.reasoning_effort:
        payload["reasoning"] = {"effort": p.reasoning_effort}
    if p.temperature is not None:
        payload["temperature"] = p.temperature
    return payload


RESPONSES_FINISH = {"max_output_tokens": "length", "content_filter": "content_filter"}


def parse_openai_responses(body: dict) -> Reply:
    usage = _dict(body.get("usage"))
    status = str(body.get("status") or "")
    texts, reasoning, messages = [], [], 0
    for item in _list(body.get("output")):
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            messages += 1
            for c in _list(item.get("content")):
                if isinstance(c, dict) and c.get("type") == "output_text":
                    texts.append(str(c.get("text") or ""))
        elif item.get("type") == "reasoning":
            reasoning += [str(s.get("text") or "") for s in _list(item.get("summary")) if isinstance(s, dict)]
    reason = str(_dict(body.get("incomplete_details")).get("reason") or "")
    finish = "stop" if status == "completed" else RESPONSES_FINISH.get(reason, f"{status}:{reason}" if reason
                                                                       else status)
    error = None
    if body.get("error"):
        error = f"error object in a 200 response: {str(body.get('error'))[:300]}"
    elif status not in ("completed", "incomplete"):
        error = f"response status {status!r}"
    elif status == "completed" and not messages:
        error = "a completed response without a message"
    return Reply(content="".join(texts), reasoning="\n".join(reasoning), finish_reason=finish,
                 input_tokens=_int(usage.get("input_tokens")),
                 cached_input_tokens=_int(_dict(usage.get("input_tokens_details")).get("cached_tokens")),
                 cache_write_tokens=_int(_dict(usage.get("input_tokens_details")).get("cache_write_tokens")),
                 output_tokens=_int(usage.get("output_tokens")),
                 reasoning_tokens=_int(_dict(usage.get("output_tokens_details")).get("reasoning_tokens")),
                 served_tier=_str(body.get("service_tier")), returned_model=str(body.get("model") or ""),
                 provider_cost=None, error=error, usage=usage)


# the Messages API (Anthropic) ---------------------------------------------------------------------------------------
ANTHROPIC_VERSION = "2023-06-01"
# headers a request carries beyond content-type and the key (per API style; none for the others)
WIRE_HEADERS = {"anthropic_messages": {"anthropic-version": ANTHROPIC_VERSION}}
ANTHROPIC_THINKING = {"type": "adaptive"}  # the migration guide's request for Haiku 5.5 (its default, sent explicitly)


def wire_headers(api_style: str) -> dict:
    """The API style's own request headers (a copy)."""
    return dict(WIRE_HEADERS.get(api_style, {}))


def anthropic_messages_payload(p: CallParams, messages: list) -> dict:
    """The Messages API: a leading system message goes into the top-level ``system`` string, the rest into
    ``messages``; ``max_tokens``; ``thinking`` adaptive; ``output_config.effort`` when an effort is set (unset: the
    model's default, medium for Haiku 5.5). temperature, top_p and top_k are never sent: a temperature, a non-default
    tier, a system message after the first turn or a conversation that does not end with a user turn is refused
    (``WireRefused``) before any request. No messages at all builds the payload's other fields (what request.json
    records, ``proposer.LLMProposer.request_parameters``); such a body is never sent."""
    if p.temperature is not None:
        raise WireRefused(f"the Messages API is never sent a temperature (Haiku 5.5 rejects any but its default, and "
                          f"the docs advise omitting it); got {p.temperature!r}")
    if p.tier and p.tier != "default":
        raise WireRefused(f"no tier but the default is sent to the Messages API, not {p.tier!r}")
    msgs = list(messages)
    system = None
    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        system, msgs = msgs[0].get("content"), msgs[1:]
    if any(not isinstance(m, dict) or m.get("role") not in ("user", "assistant") for m in msgs):
        raise WireRefused("the Messages API takes one leading system message, then user and assistant turns")
    if messages and (not msgs or msgs[-1].get("role") != "user"):
        raise WireRefused("the conversation must end with a user turn (Haiku 5.5 rejects an assistant prefill)")
    payload: dict = {"model": p.model, "max_tokens": p.max_tokens}
    if system is not None:
        payload["system"] = system
    payload["messages"] = msgs
    payload["thinking"] = dict(ANTHROPIC_THINKING)
    if p.reasoning_effort is not None:
        payload["output_config"] = {"effort": p.reasoning_effort}
    return payload


# stop_reason onto the harness's finish_reason: a normal end is "stop", a cut at the output (or context) limit is
# "length", a refusal "content_filter" (the reply's content is empty: a reply-stage failure, never retried, since a
# resend usually refuses again and some refusals are billed). Any other stop reason (stop_sequence, tool_use,
# pause_turn: none is expected, since no stop sequence or tool is ever sent) is kept as the provider's own string, so
# the reply is extracted as an uncut reply and its record shows what came back.
ANTHROPIC_FINISH = {"end_turn": "stop", "max_tokens": "length", "model_context_window_exceeded": "length",
                    "refusal": "content_filter"}
ANTHROPIC_TIERS = {"standard": "default"}  # usage.service_tier onto the registry's tier names; others as given


def parse_anthropic_messages(body: dict) -> Reply:
    """Visible text: the text blocks, concatenated; reasoning: the thinking blocks' text (empty unless a summary is
    asked for, which it is not: Haiku 5.5's default display is "omitted"), blocks selected by type, never by position.
    Usage in the harness's convention (input tokens include cached and cache-write tokens): input = input_tokens +
    cache_read_input_tokens + cache_creation_input_tokens, cached = cache_read_input_tokens, cache writes =
    cache_creation_input_tokens, output = output_tokens (thinking included), reasoning =
    output_tokens_details.thinking_tokens (0 when not reported; ``reasoning_reported`` says whether it was). The
    1-hour cache writes (``usage.cache_creation.ephemeral_1h_input_tokens``, priced at their own rate) and the served
    ``usage.inference_geo`` (priced by the provider's geo multiplier) are passed on: the harness asks for neither (no
    cache_control, no inference_geo is sent), so either is a surprise the call records. The cache-write total is the
    larger of cache_creation_input_tokens and its 5-minute plus 1-hour breakdown, so a breakdown that disagrees is
    never priced low. No provider cost: the API reports none."""
    usage = _dict(body.get("usage"))
    content = body.get("content")
    stop = body.get("stop_reason")
    texts, thinking = [], []
    for block in _list(content):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text") or ""))
        elif block.get("type") == "thinking" and block.get("thinking"):
            thinking.append(str(block.get("thinking")))
    stop_s = _str(stop) or ""
    finish = ANTHROPIC_FINISH.get(stop_s, stop_s)
    error = None
    if body.get("type") == "error" or body.get("error"):
        error = f"error object in a 200 response: {str(body.get('error'))[:300]}"
    elif body.get("type") != "message":
        error = f"a 200 response that is not a message (type {body.get('type')!r})"
    elif not isinstance(content, list):
        error = "no content blocks in a 200 response"
    elif not stop_s:
        error = "no stop_reason in a 200 response"
    served = _str(usage.get("service_tier"))
    split = _dict(usage.get("cache_creation"))
    w1h = _int(split.get("ephemeral_1h_input_tokens"))
    cached = _int(usage.get("cache_read_input_tokens"))
    written = max(_int(usage.get("cache_creation_input_tokens")), _int(split.get("ephemeral_5m_input_tokens")) + w1h)
    thinking_count = _dict(usage.get("output_tokens_details")).get("thinking_tokens")
    return Reply(content="".join(texts), reasoning="\n".join(thinking), finish_reason=finish,
                 input_tokens=_int(usage.get("input_tokens")) + cached + written, cached_input_tokens=cached,
                 cache_write_tokens=written, output_tokens=_int(usage.get("output_tokens")),
                 reasoning_tokens=_int(thinking_count),
                 served_tier=ANTHROPIC_TIERS.get(served, served) if served is not None else None,
                 returned_model=str(body.get("model") or ""), provider_cost=None, error=error, usage=usage,
                 cache_write_1h_tokens=w1h, served_geo=_str(usage.get("inference_geo")),
                 reasoning_reported=_reads_int(thinking_count))
