"""Proposer providers (design §7.1): the registry, price tables, timeouts and retry policy (infra).

A ``Provider`` says where a call goes (``url``), which environment variable holds its key (``key_env``), what each
(model, tier) costs (``prices``, USD per 10^6 tokens, with source URL and date), how a request is built
(``build_payload``) and a 200 response read (``parse_reply``; both in ``harness.llm_wire``, which is part of the llm
kind's science hash, step-3 decision B2), the HTTP timeout per tier, the retry policy, which returned model strings
are accepted for a requested model (``expected_returned_model``; ``None`` means not pinned yet), and per model
whether its output tokens include its reasoning tokens, so that max tokens bounds both (``reasoning_in_completion``;
``None`` means not verified yet, B4). Both are set from that model's smoke calls (``harness.llm_smoke``), or by a
recorded decision of the researcher (the token conventions of GLM-5.3 and gpt-6.1-sol, below); a paid loop refuses an
entry until both are. ``efforts`` lists, for a model whose provider runs some reasoning efforts (or no effort) as
another one, the values it takes as sent (``None``: no effort sent); ``llm.chat`` and ``llm.chat_with_retries``
refuse any other before a request is sent, so a call is never recorded at an effort it did not run at. A model
without an entry accepts any value.

Registered (``REGISTRY``), prices from ``analysis/proposer_prices.json`` (checked 2026-10-04):
- ``deepinfra`` (OpenAI-compatible Chat Completions): ``deepseek-ai/DeepSeek-V4-Flash-0731`` (tiers default and
  flex; returned string and token convention pinned by results/llm-smoke/) and ``openai/gpt-oss-120b`` (default
  only; no cached price, so cached tokens are billed at the input price; not pinned yet).
- ``openai`` (Responses API): ``gpt-6.1-sol`` (tiers default and flex; pinned on 2026-10-08, below).
- ``anthropic`` (Messages API; prices from Anthropic's pricing page, each model on its own date, below):
  ``claude-haiku-5-5`` (default tier only; pinned on 2026-10-13) and ``claude-sonnet-5-5`` (default tier only; pinned on
  2026-11-30, below).

OpenAI, checked on OpenAI's documentation on 2026-10-04 (page content read as data; the request and reply shapes are
in ``harness.llm_wire``):
- https://developers.openai.com/api/docs/guides/reasoning: reasoning models "work better with the Responses API"
  (Chat Completions is still supported), so the style is ``openai_responses``.
- https://developers.openai.com/api/docs/guides/flex-processing: Flex is ``service_tier: "flex"`` on Responses and
  Chat Completions; no capacity gives "429 Resource Unavailable", which is not charged, and there is no automatic
  fallback to the standard tier; the guide's examples use a 15-minute client timeout (``tier_timeout_s``).
- https://developers.openai.com/api/docs/guides/prompt-caching: caching is automatic; "For GPT-5.6 and later, cache
  writes cost 1.25× the standard, uncached input-token rate".
- https://developers.openai.com/api/docs/models/gpt-6.1-sol: the id ``gpt-6.1-sol`` (no dated snapshot listed);
  efforts low, medium (default), high, xhigh, max. https://developers.openai.com/api/docs/pricing: short context
  (≤ 272K input tokens; every prompt here is ≤ 72,500 bytes): standard $2.00 / cached $0.10 / cache writes $2.50 /
  output $10.00; Flex $1.00 / $0.05 / $1.25 / $5.00.
The returned model string for ``gpt-6.1-sol`` is pinned only from smoke calls (the docs do not settle whether an
alias comes back as a snapshot name). Its token convention was to come from the smoke calls' evidence too (B4; the
docs say ``max_output_tokens`` bounds reasoning and visible tokens together); on 2026-10-08 the researcher pinned it
from OpenAI's documentation instead (below).

Added for the proposer diagnostic's round 2 (approved by the researcher on 2026-10-07; prices checked on the live
pages that day, ``Price.source_date``; GLM-5.3 and gpt-6-luna are pinned from 2026-10-08, below; DeepSeek-V4.1-Flash
and MiMo-V2.6-Pro are not pinned, so no paid loop can use them):
- ``deepinfra`` ``deepseek-ai/DeepSeek-V4.1-Flash`` (MIT): list $0.20 / cached $0.006 / output $0.60
  (https://deepinfra.com/deepseek-ai/DeepSeek-V4.1-Flash,
  https://api.deepinfra.com/models/deepseek-ai/DeepSeek-V4.1-Flash).
  Effort: DeepInfra's blog documents ``reasoning_effort`` as an integer 1-100 for this model, DeepSeek's benchmarks
  using 100 (https://deepinfra.com/blog/deepseek-v4-1-flash-model-overview-integration); DeepInfra's generic docs
  document the strings none/low/medium/high (https://docs.deepinfra.com/chat/reasoning.md). Max output 131,072.
- ``deepinfra`` ``XiaomiMiMo/MiMo-V2.6-Pro`` (MIT): $0.43 / $0.0036 / $0.87, standard only (no flex, no promotion)
  (https://deepinfra.com/XiaomiMiMo/MiMo-V2.6-Pro, https://api.deepinfra.com/models/XiaomiMiMo/MiMo-V2.6-Pro). Tagged
  reasoning and can-disable-reasoning; no effort levels documented, so no effort is sent (thinking is on by default).
- ``deepinfra`` ``zai-org/GLM-5.3`` (the custom "GLM-5.3 License"): list $0.90 / $0.20 / $4.00
  (https://deepinfra.com/zai-org/GLM-5.3, https://api.deepinfra.com/models/zai-org/GLM-5.3). ``reasoning_effort``
  accepts low, high or max; any other value (including "medium") or none becomes max, so ``efforts`` lets only
  low, high and max be sent.
- ``openai`` ``gpt-6-luna`` (closed weights; https://developers.openai.com/api/docs/models/gpt-6-luna; efforts none,
  low, medium (default), high, xhigh, max). https://developers.openai.com/api/docs/pricing, short context: standard
  $0.10 / cached $0.01 / cache writes $0.125 / output $0.50; Flex $0.05 / $0.005 / cache writes $0.0625 / $0.25 (both
  rows, cache writes included, read on the page on 2026-10-07).
From 2026-10-08 (researcher's decision) ``gpt-6-luna`` (openai, tier flex, effort medium) is the primary proposer, in
place of ``deepseek-ai/DeepSeek-V4-Flash-0731``, and ``zai-org/GLM-5.3`` (deepinfra, tier default, effort high) the
second proposer, in place of ``openai/gpt-oss-120b``. Both are pinned on 2026-10-08. Both returned models, and luna's
token convention, are pinned by the rule written in results/decisions.md before their smoke calls were read
(returned model: exactly the strings returned; token convention: no BOUND_BROKEN flag, reasoning <= output <=
max_tokens on every call, and one call cut at the cap or whose reasoning tokens are at least twice its visible
output); GLM-5.3's token convention is pinned by the researcher's decision (below):
- ``gpt-6-luna``: expected returned model {"gpt-6-luna"} and ``reasoning_in_completion`` True, from
  results/llm-smoke/luna-smoke-20261008. Both completed calls returned "gpt-6-luna"; the proposal-high call reasoned
  1,627 of 1,948 output tokens (321 visible), so its reasoning is more than twice its visible output, within
  max_tokens and with no flag. Its echo-low call got OpenAI's Flex 429 (unbilled).
- ``zai-org/GLM-5.3``: expected returned model {"zai-org/GLM-5.3"}, from results/llm-smoke/glm-smoke-20261008 (both
  calls). ``reasoning_in_completion`` True by the researcher's decision of 2026-10-08, from the billing match: on all
  80 GLM-5.3 calls of the proposer diagnostic (results/diag/diag-20261007/units.jsonl, variants v7 and v7s),
  DeepInfra's own billed cost was exactly 0.625 times the list price computed from the tokens (its 37.5% promotion),
  so DeepInfra bills what the tokens say. Those calls were seen before the rule was written. The smoke alone did not
  meet the 2x test (its proposal call reasoned 470 of 1,512 output tokens).
``gpt-6.1-sol`` (openai, the frontier pilot's model) is pinned on 2026-10-08 by the researcher's decision of that
evening, from OpenAI's documentation:
- Its smoke calls: every call of its first two smoke runs (results/llm-smoke/sol-smoke-20261008, -20261008b) got
  OpenAI's Flex 429 (unbilled). In the third (-20261008c) both echo calls got the 429, and the proposal-high call
  returned "gpt-6.1-sol" and reasoned 1,034 of 1,930 output tokens (896 visible), unflagged, within its 12,000
  max_tokens and not cut at them (finish "stop"): below the 2x test of the rule, so the researcher decided.
- Expected returned model {"gpt-6.1-sol"}: the string that proposal-high call returned (sol-smoke-20261008c).
- ``reasoning_in_completion`` True, from https://developers.openai.com/api/docs/guides/reasoning (read 2026-10-08):
  it says reasoning tokens are billed as output tokens; its usage example puts ``reasoning_tokens`` under
  ``output_tokens_details`` with total_tokens = input_tokens + output_tokens; and it says the output-token limit
  covers reasoning and visible output together. sol is called through the same Responses API and the same parser
  (``harness.llm_wire.parse_openai_responses``) as ``gpt-6-luna``, whose smoke met the 2x test.
DeepInfra's pages show promotions without an end date on two of them (DeepSeek-V4.1-Flash 30% off: $0.14 / $0.0042 /
$0.42; GLM-5.3 37.5% off: $0.5625 / $0.125 / $2.50) and a flex tier at 0.8x the current price, which is not
registered. The registry keeps the undiscounted list prices, so no budget guard prices too low if a promotion ends;
while one lasts, the recorded list cost overstates the billed cost (each response's own cost,
``usage.estimated_cost``, is recorded beside it). Only the tiers the diagnostic uses are registered (DeepInfra's
default; luna's flex), plus luna's standard tier: a response reported at another tier is priced at that tier when it
is pinned, else at the dearest pinned one, and the hard guards price the dearest pinned tier, so the standard tier
keeps both from pricing a call served at standard as flex. A DeepInfra response at an unregistered tier is priced at
the default tier and flagged. That is not always the dearer one: DeepInfra also lists a priority tier at 1.5x for
DeepSeek-V4.1-Flash and for DeepSeek-V4-Flash-0731 (``rate_per_service_tier_priority`` at
https://api.deepinfra.com/models/deepseek-ai/DeepSeek-V4.1-Flash and
https://api.deepinfra.com/models/deepseek-ai/DeepSeek-V4-Flash-0731, read 2026-10-07), which is never requested and
not registered; if a response reports it, the provider's own cost, which recorded spend takes when it is higher than
list, carries the difference.
A reply whose returned model is another model the same provider prices is priced at the dearer of the two, so the
hard per-call guards bound a call at the dearest model its reply could be recorded at (``llm.reply_bound_usd``).

Added for the Claude Haiku 5.5 diagnostic (the researcher's decision of 2026-10-08: a direct Anthropic API key,
``ANTHROPIC_API_KEY``; facts checked on Anthropic's documentation by a research agent and an adversarial verifier
that day, page content read as data; the request and reply shapes are in ``harness.llm_wire``):
- ``anthropic`` (Messages API, ``https://api.anthropic.com/v1/messages``; the key in the ``x-api-key`` header, which
  every documented example uses, https://platform.claude.com/docs/en/api/overview): ``claude-haiku-5-5``, closed
  weights, a fixed model ID with no date suffix and no alias
  (https://platform.claude.com/docs/en/models/haiku-5-5/migration-guide). Prices
  (https://platform.claude.com/docs/en/about-claude/pricing, prompts up to 100,000 tokens): input $0.10, cache read
  $0.01, 5-minute cache write $0.125, output $0.50. Registered at the default tier only: there is no flex tier, and
  Priority Tier does not serve Haiku 5.5 (https://platform.claude.com/docs/en/api/service-tiers); no request field
  sets a tier, and a reply's usage.service_tier "standard" reads as "default". Cache writes are priced at the
  5-minute rate, and those a reply reports at the 1-hour TTL (usage.cache_creation.ephemeral_1h_input_tokens) at
  $0.20 (``Price.cache_write_1h``, in the worst cases too): the harness never sends cache_control, the default TTL is
  5 minutes, and a 1-hour write needs an explicit ``ttl`` it never sends, but whether anything is cached without
  cache_control is not verified, so a reported one is priced at its rate and flagged. A reply served at
  inference_geo "us" is priced at 1.1x (``geo_multipliers``; a geography not in the table at the dearest, 1.1x, and
  flagged; the worst cases include 1.1x): the harness never sends inference_geo, and the documented default is
  "global". Prompts over 100,000 tokens are billed at $0.50 / $2.50, which is not
  registered: every prompt is at most 72,500 bytes (``prompt.PROMPT_MAX_BYTES``), so at most about 72,500 tokens.
  ``efforts``: the five documented values (low, medium, high, xhigh, max); no effort sent (unset) is refused, since
  the model would run at medium and the call be recorded as unset. Errors: a failed request is not charged
  (https://support.claude.com/en/articles/8977456), so 529 (overloaded) is, like 429, unbilled and retried
  (``unbilled_statuses``); a 429 whose ``error.details.error_code`` is ``enforced_spend_limit_reached`` (the monthly
  spend cap: retries fail until the next month, https://platform.claude.com/docs/en/api/rate-limits) is a config
  error that stops at once (``fatal_error_codes``); 500 and 504 stay possibly billed, as for every provider.
  Pinned on 2026-10-13 by the researcher's decision, for the LLM judge of the M2 gates (gates/judge.py):
  - expected returned model {"claude-haiku-5-5"}: the string every call of its diagnostic returned (41 calls:
    results/diag/diag-20261008h and its probe), as the pinning rule of 2026-10-08 allows;
  - ``reasoning_in_completion`` True, from Anthropic's documentation
    (https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost, read 2026-10-13, sections
    "Cost control" and "Pricing": max_tokens is a hard cap on total output, thinking and response text combined;
    thinking tokens are billed as output tokens, and usage.output_tokens_details.thinking_tokens is at most
    output_tokens, which stays the inclusive total used for billing). The diagnostic's 41 calls agree (no token
    bound broken; reasoning <= output <= max_tokens on every call), but none met the rule's third condition (a call
    cut at the cap, or reasoning at least twice the visible output; the largest ratio was 1.30), so the researcher
    decided, as for gpt-6.1-sol.

Added for the exploratory Sonnet 5.5 arm (the researcher's request of 2026-11-30; results/decisions.md, 2026-11-30;
facts read on Anthropic's documentation by the main session on 2026-11-30, page content read as data):
- ``anthropic`` ``claude-sonnet-5-5``, closed weights. https://platform.claude.com/docs/en/models/overview (read
  2026-11-30): every Claude model ID is a pinned snapshot, the dateless IDs used from the 4.6 generation on included,
  so the dateless ID is the fixed one and there is no dated snapshot to prefer.
- Prices (https://platform.claude.com/docs/en/about-claude/pricing, read 2026-11-30, ``SONNET_DATE``): input $2.00,
  5-minute cache write $2.50, 1-hour cache write $4.00, cache hits and refreshes $0.10 (0.05x the input price),
  output $10.00 per 10^6 tokens. The plan's row (analysis/proposer_prices.json, checked 2026-10-04) had a cache read
  of $0.20; the page gives $0.10. The 1-hour rate is registered as Haiku's is (never requested, priced and flagged
  if a reply reports it), so ``input_max`` is $4.00 and the planning worst call (``budget.worst_call_usd``) about
  $0.3366, about $55.54 a loop held at a session's start. No long-context tier: the same page says Claude 4.6 and
  later models, Haiku 5.5 excepted, have the full 1M-token context window at standard pricing. inference_geo "us"
  is billed at 1.1x on Claude 4.6 and later (the same page; ``geo_multipliers``, never sent).
- Tiers: Priority Tier is not offered for Sonnet 5.5 (https://platform.claude.com/docs/en/api/service-tiers, read
  2026-11-30, which lists it among the models Priority Tier excludes), and there is no flex tier (as for Haiku,
  above), so only the default tier is registered.
- ``efforts``: low, medium, high, xhigh and max; Sonnet 5.5's API default is high
  (https://platform.claude.com/docs/en/models/overview, read 2026-11-30, "Default effort"). No effort sent (unset) is
  refused, since the model would run at high and the call be recorded as unset.
- Thinking: adaptive. ``harness.llm_wire`` already sends ``thinking: {"type": "adaptive"}`` and
  ``output_config.effort``, so the wire format does not change. The thinking guide
  (https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost, read 2026-11-30) says, as it
  said for Haiku: max_tokens is a hard cap on total output, thinking and response text combined; thinking tokens are
  billed as output tokens; usage.output_tokens_details.thinking_tokens is at most output_tokens, which stays the
  inclusive total used for billing. Every Haiku request's per-call bound rises with Sonnet's row, since
  ``llm.reply_bound_usd`` prices the dearest model the provider lists.
- Pinned on 2026-11-30, from its smoke calls (results/llm-smoke/m4-sonnet-smoke-20261130, 2 calls, read against the
  pinning rule of 2026-10-08, which results/decisions.md, 2026-11-30, wrote down before the replies were read):
  - expected returned model {"claude-sonnet-5-5"}: the string both calls returned;
  - ``reasoning_in_completion`` True, by the researcher's decision of 2026-11-30 from the thinking guide quoted
    above, as for Haiku 5.5. The two calls agree with it (no flag; reasoning <= output <= max_tokens on both:
    0 <= 4 <= 512 and 539 <= 1,601 <= 12,000), but neither met the rule's third condition (a call cut at the cap,
    or reasoning at least twice the visible output: 539 against 1,062).
- Refusals (https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback, read 2026-11-30): a refusal
  is a normal 200 with stop_reason "refusal" (``harness.llm_wire`` reads it as content_filter, a reply-stage failure
  never retried). Sonnet 5.5's categories include frontier_llm, which the page says benign machine learning work can
  trigger; a refusal before any output in the bio, frontier_llm or reasoning_extraction categories is billed (priced
  from its usage). The server-side fallback to another model is opt-in (a beta header and a fallbacks parameter the
  harness never sends), so no reply comes from a fallback model.
- Spend limits (https://platform.claude.com/docs/en/api/rate-limits, read 2026-11-30): the tier's monthly cap
  returns 429 with ``enforced_spend_limit_reached`` (``fatal_error_codes``, above); a spend limit the account sets
  itself returns HTTP 400 invalid_request_error, its message starting "You have reached your specified API usage
  limits". ``llm`` raises that 400, like every 4xx but 408 and 429, at once as a config error (unbilled, never
  retried), so a self-set limit stops a run at once (the runner's soft stop "api config").
- Rate limits: Sonnet 5.5 has its own row on the same page (Start tier: 4,000 requests, 2,000,000 input tokens and
  400,000 output tokens a minute). ``max_concurrency`` stays 4: the arm's sessions run 2 loops, so they send at most
  2 requests at once.

Added for the second-proposer diagnostic (approved by the researcher on 2026-10-20, results/decisions.md D4 and D8;
page content read as data):
- ``deepinfra`` ``zai-org/GLM-5.3-Flash`` (MIT): list $0.15 / cached $0.03 / output $0.50, from
  https://api.deepinfra.com/models/zai-org/GLM-5.3-Flash (``cents_per_input_token`` 1.5e-05,
  ``cents_per_output_token`` 5e-05, ``rate_per_input_token_cached`` 0.2 of the input price), read on 2026-10-19 and
  re-checked the same day. The page also shows a 50% promotion (``discount`` 0.5) whose ``discount_ends_at`` is
  1792540799 (2026-10-20 23:59:59 UTC); as for the other DeepInfra entries, the registry keeps the undiscounted list
  prices. No flex or priority tier is listed (both null). Efforts: the model card
  https://huggingface.co/zai-org/GLM-5.3-Flash (licence MIT; read on 2026-10-19 and re-checked the same day) says
  ``reasoning_effort`` takes low, high and max, and runs at max when it is not passed or given any other value, so
  ``efforts`` lets only those three be sent. Not pinned: its returned model and token convention need smoke calls
  first (D9), so no paid loop can use it, and its worst case is bounded at twice max tokens.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable

from .llm_wire import (CallParams, Reply, anthropic_messages_payload, chat_completions_payload,  # noqa: F401
                       openai_responses_payload, parse_anthropic_messages, parse_chat_completions,
                       parse_openai_responses)

ENDPOINTS = {"chat_completions": "/chat/completions", "openai_responses": "/responses",
             "anthropic_messages": "/messages"}


class ProviderError(ValueError):
    """An unknown provider, an unpriced (model, tier), or an entry a paid loop cannot use yet."""


@dataclass(frozen=True)
class Price:
    input: float
    cached: float | None  # None: cached tokens are billed at the input price
    output: float
    cache_write: float | None = None  # tokens written to the prompt cache; None: no surcharge (billed at input)
    source_url: str = ""
    source_date: str = ""  # the day this entry was checked; "": the provider's price_source_date
    # cache writes a reply reports at a 1-hour TTL (Anthropic's); None: at the cache_write rate
    cache_write_1h: float | None = None

    def input_max(self) -> float:
        """The dearest rate an input token can be billed at (uncached, cached or written to the cache)."""
        return max(self.input, self.cached if self.cached is not None else 0.0,
                   self.cache_write if self.cache_write is not None else 0.0,
                   self.cache_write_1h if self.cache_write_1h is not None else 0.0)


@dataclass(frozen=True)
class RetryPolicy:
    """§7.2: exponential backoff with jitter, 5 s base, x2, 120 s cap, at most 6 tries per attempt."""
    base_s: float = 5.0
    factor: float = 2.0
    cap_s: float = 120.0
    max_tries: int = 6
    jitter: float = 0.5  # the delay is drawn from [(1 - jitter) d, d]

    def delay(self, n: int, u: float) -> float:
        """The wait after the n-th failed try (0-based), for a uniform ``u`` in [0, 1)."""
        d = min(self.cap_s, self.base_s * self.factor ** n)
        return d * (1.0 - self.jitter * u)


@dataclass(frozen=True)
class Provider:
    name: str
    api_style: str  # "chat_completions" | "openai_responses" | "anthropic_messages"
    base_url: str
    key_env: str
    prices: dict  # (model, tier) -> Price
    price_source_url: str
    price_source_date: str
    expected_returned_model: dict  # model requested -> frozenset of exact strings accepted back, or None (unpinned)
    build_payload: Callable[[CallParams, list], dict]
    parse_reply: Callable[[dict], Reply]
    http_timeout_s: float
    # per model: output tokens include reasoning tokens, so max tokens bounds both (True), or not verified (None)
    reasoning_in_completion: dict
    max_concurrency: int
    retry: RetryPolicy = RetryPolicy()
    tier_timeout_s: dict = field(default_factory=dict)  # a slow tier's own HTTP timeout
    # per model: the reasoning efforts it accepts as sent (None: no effort sent); a model without an entry: any
    efforts: dict = field(default_factory=dict)
    # the header the key goes in (never forwarded to a redirect target) and the text before the key
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    # HTTP statuses besides 429 that are unbilled and retried as a rate limit (``llm``'s ``rate_limited``)
    unbilled_statuses: frozenset = frozenset()
    # error.details.error_code values of a 4xx body that stop at once as a config error (unbilled)
    fatal_error_codes: frozenset = frozenset()
    # a reply's served geography (``Reply.served_geo``) -> the multiplier on its whole list cost; empty: none applies.
    # A served geography not in a non-empty table is priced at the dearest multiplier (``llm.parse_response``)
    geo_multipliers: dict = field(default_factory=dict)

    def geo_max(self) -> float:
        """The dearest geo multiplier a reply can be priced at (1.0 without a table): the worst cases include it."""
        return max(self.geo_multipliers.values(), default=1.0)

    @property
    def url(self) -> str:
        return self.base_url + ENDPOINTS[self.api_style]

    @property
    def host(self) -> str:
        return self.base_url.split("://", 1)[1].split("/", 1)[0]

    def price(self, model: str, tier: str | None) -> Price:
        try:
            return self.prices[(model, tier or "default")]
        except KeyError:
            raise ProviderError(f"no pinned price for {model!r} at tier {tier or 'default'!r} on {self.name}; add it "
                                f"to the registry with its source") from None

    def tiers(self, model: str) -> list[str]:
        return [t for (m, t) in self.prices if m == model]

    def price_date(self, model: str, tier: str | None) -> str:
        """The day the (model, tier) entry's price was checked (the provider's date unless the entry has its own)."""
        p = self.prices.get((model, tier or "default"))
        return p.source_date if p is not None and p.source_date else self.price_source_date

    def timeout(self, tier: str | None) -> float:
        return float(self.tier_timeout_s.get(tier or "default", self.http_timeout_s))

    def check_effort(self, model: str, effort) -> None:
        """Refuse a reasoning effort the model's provider would map onto another one (``efforts``)."""
        ok = self.efforts.get(model)
        if ok is not None and effort not in ok:
            shown = sorted("unset" if e is None else str(e) for e in ok)
            raise ProviderError(f"{self.name} {model!r} does not take reasoning_effort "
                                f"{'unset' if effort is None else repr(effort)} as sent (it would run at another "
                                f"effort); accepted: {shown}")


# the registry ---------------------------------------------------------------------------------------------------
DEEPSEEK = "deepseek-ai/DeepSeek-V4-Flash-0731"
GPT_OSS = "openai/gpt-oss-120b"
GPT_SOL = "gpt-6.1-sol"
DEEPSEEK41 = "deepseek-ai/DeepSeek-V4.1-Flash"  # the diagnostic's round 2 (2026-10-07)
MIMO = "XiaomiMiMo/MiMo-V2.6-Pro"
GLM = "zai-org/GLM-5.3"
GPT_LUNA = "gpt-6-luna"
HAIKU = "claude-haiku-5-5"  # the Haiku 5.5 diagnostic (2026-10-08)
GLM_FLASH = "zai-org/GLM-5.3-Flash"  # the second-proposer diagnostic (2026-10-20)
SONNET = "claude-sonnet-5-5"  # the exploratory Sonnet 5.5 proposer arm (2026-11-30); a fixed ID (models overview)
PRICE_DATE = "2026-10-04"
ROUND2_DATE = "2026-10-07"  # the round-2 entries' prices, checked on the live pages that day
HAIKU_DATE = "2026-10-08"  # Haiku 5.5's prices, checked on Anthropic's pricing page that day
FLASH_DATE = "2026-10-19"  # GLM-5.3-Flash's prices, read on DeepInfra's model API page that day
SONNET_DATE = "2026-11-30"  # Sonnet 5.5's prices, read on Anthropic's pricing page that day

DEEPINFRA = Provider(
    name="deepinfra", api_style="chat_completions", base_url="https://api.deepinfra.com/v1/openai",
    key_env="DEEPINFRA_API_KEY",  # docs.deepinfra.com/chat/overview
    prices={
        (DEEPSEEK, "default"): Price(0.06, 0.015, 0.18, source_url=f"https://deepinfra.com/{DEEPSEEK}"),
        (DEEPSEEK, "flex"): Price(0.048, 0.012, 0.144, source_url=f"https://deepinfra.com/{DEEPSEEK}"),
        (GPT_OSS, "default"): Price(0.037, None, 0.17, source_url="https://deepinfra.com/openai/gpt-oss-120b"),
        # round 2: undiscounted list prices (the promotions on DeepSeek-V4.1-Flash and GLM-5.3 are not used: the
        # recorded list cost overstates the billed cost while they last; the provider's own cost is recorded beside it)
        (DEEPSEEK41, "default"): Price(0.20, 0.006, 0.60, source_url=f"https://deepinfra.com/{DEEPSEEK41}",
                                       source_date=ROUND2_DATE),
        (MIMO, "default"): Price(0.43, 0.0036, 0.87, source_url=f"https://deepinfra.com/{MIMO}",
                                 source_date=ROUND2_DATE),
        (GLM, "default"): Price(0.90, 0.20, 4.00, source_url=f"https://deepinfra.com/{GLM}", source_date=ROUND2_DATE),
        # the second-proposer diagnostic: the undiscounted list price (a 50% promotion ends 2026-10-20 23:59:59 UTC)
        (GLM_FLASH, "default"): Price(0.15, 0.03, 0.50, source_url=f"https://api.deepinfra.com/models/{GLM_FLASH}",
                                      source_date=FLASH_DATE),
    },
    price_source_url="https://deepinfra.com/pricing", price_source_date=PRICE_DATE,
    expected_returned_model={DEEPSEEK: frozenset({DEEPSEEK}),  # results/llm-smoke/deepinfra-*-20261004
                             GPT_OSS: None,  # not pinned: smoke calls first
                             DEEPSEEK41: None, MIMO: None,  # not pinned: smoke calls first
                             # both calls of results/llm-smoke/glm-smoke-20261008 returned it (pinned 2026-10-08)
                             GLM: frozenset({"zai-org/GLM-5.3"}),
                             GLM_FLASH: None},  # not pinned: smoke calls first (decisions 2026-10-20, D9)
    build_payload=chat_completions_payload, parse_reply=parse_chat_completions,
    http_timeout_s=600.0,  # §7.1: 16,000 tokens at the slowest measured 41 tokens/s is about 390 s
    # completion_tokens included reasoning_tokens in every DeepSeek smoke call (results/llm-smoke/). GLM-5.3: by the
    # researcher's decision of 2026-10-08, from the billing match: DeepInfra billed exactly 0.625 times the list price
    # from the tokens on all 80 of its diagnostic calls (results/diag/diag-20261007/units.jsonl, v7 and v7s); its smoke
    # (results/llm-smoke/glm-smoke-20261008) alone did not meet the 2x rule. gpt-oss-120b and the other round-2
    # models and GLM-5.3-Flash: smoke calls first
    reasoning_in_completion={DEEPSEEK: True, GPT_OSS: None, DEEPSEEK41: None, MIMO: None, GLM: True, GLM_FLASH: None},
    max_concurrency=8,
    # GLM-5.3 runs any other effort, and no effort, at max (https://deepinfra.com/zai-org/GLM-5.3, 2026-10-07); so does
    # GLM-5.3-Flash (its model card, https://huggingface.co/zai-org/GLM-5.3-Flash, 2026-10-19)
    efforts={GLM: frozenset({"low", "high", "max"}), GLM_FLASH: frozenset({"low", "high", "max"})})

OPENAI = Provider(
    name="openai", api_style="openai_responses", base_url="https://api.openai.com/v1", key_env="OPENAI_API_KEY",
    prices={
        (GPT_SOL, "default"): Price(2.00, 0.10, 10.00, cache_write=2.50,
                                    source_url="https://developers.openai.com/api/docs/pricing"),
        (GPT_SOL, "flex"): Price(1.00, 0.05, 5.00, cache_write=1.25,
                                 source_url="https://developers.openai.com/api/docs/pricing"),
        # round 2: the diagnostic uses flex; standard is registered so a call served at standard is priced at it, and
        # the hard guard prices it (the dearest pinned tier). Both rows, cache writes included, read on the page on
        # 2026-10-07
        (GPT_LUNA, "default"): Price(0.10, 0.01, 0.50, cache_write=0.125,
                                     source_url="https://developers.openai.com/api/docs/pricing",
                                     source_date=ROUND2_DATE),
        (GPT_LUNA, "flex"): Price(0.05, 0.005, 0.25, cache_write=0.0625,
                                  source_url="https://developers.openai.com/api/docs/pricing",
                                  source_date=ROUND2_DATE),
    },
    price_source_url="https://developers.openai.com/api/docs/pricing", price_source_date=PRICE_DATE,
    # the proposal-high call of results/llm-smoke/sol-smoke-20261008c returned it, its one completed smoke call
    # (pinned 2026-10-08, researcher's decision)
    expected_returned_model={GPT_SOL: frozenset({"gpt-6.1-sol"}),
                             # both completed calls of results/llm-smoke/luna-smoke-20261008 returned it (2026-10-08)
                             GPT_LUNA: frozenset({"gpt-6-luna"})},
    build_payload=openai_responses_payload, parse_reply=parse_openai_responses,
    http_timeout_s=600.0, tier_timeout_s={"flex": 900.0},
    # the docs say max_output_tokens bounds both. gpt-6-luna: its smoke proposal call
    # (results/llm-smoke/luna-smoke-20261008) reasoned 1,627 of 1,948 output tokens, more than twice its 321 visible,
    # within max_tokens and unflagged (the rule of 2026-10-08). gpt-6.1-sol: by the researcher's decision of 2026-10-08,
    # from https://developers.openai.com/api/docs/guides/reasoning (read 2026-10-08): reasoning tokens are billed as
    # output tokens, its usage example puts reasoning_tokens under output_tokens_details with total_tokens =
    # input_tokens + output_tokens, and the output-token limit covers reasoning and visible output together; the same
    # Responses API and parser as gpt-6-luna. Its one completed smoke call (results/llm-smoke/sol-smoke-20261008c)
    # reasoned 1,034 of 1,930 output tokens, below the 2x rule, unflagged and not cut at the cap
    reasoning_in_completion={GPT_SOL: True, GPT_LUNA: True},
    # 4 until 2026-10-16. That process-wide bound, not the loops in flight, held the 285H's 12-loop luna trial to about
    # 4.2 of its 6 slots busy (at most about 4 x C / L slots, C the slot-seconds and L the API seconds per attempt).
    # Raised to config.MAX_LOOPS_IN_FLIGHT for the 285H's load trial (24 loops in flight; issue #67, the researcher's
    # decision of 2026-10-16); the researcher approved it with #89 on 2026-10-16 as permanent, so it also sets M2's
    # load on the 285H. Rate-limited replies (429) are retried unbilled.
    max_concurrency=24)

ANTHROPIC_PRICING = "https://platform.claude.com/docs/en/about-claude/pricing"
ANTHROPIC = Provider(
    name="anthropic", api_style="anthropic_messages", base_url="https://api.anthropic.com/v1",
    key_env="ANTHROPIC_API_KEY",  # created by the researcher (2026-10-08)
    prices={
        # Haiku: prompts up to 100,000 tokens. Cache writes at the 5-minute rate, those a reply reports at the 1-hour
        # TTL at theirs (no cache_control is ever sent, so neither is expected)
        (HAIKU, "default"): Price(0.10, 0.01, 0.50, cache_write=0.125, source_url=ANTHROPIC_PRICING,
                                  source_date=HAIKU_DATE, cache_write_1h=0.20),
        # the exploratory Sonnet 5.5 arm (read 2026-11-30): the full context at standard pricing (no long-context
        # tier); the 1-hour write rate registered as Haiku's, never requested
        (SONNET, "default"): Price(2.00, 0.10, 10.00, cache_write=2.50, source_url=ANTHROPIC_PRICING,
                                   source_date=SONNET_DATE, cache_write_1h=4.00),
    },
    price_source_url=ANTHROPIC_PRICING, price_source_date=HAIKU_DATE,
    # Haiku: results/diag/diag-20261008h (41 calls), pinned 2026-10-13. Sonnet:
    # results/llm-smoke/m4-sonnet-smoke-20261130 (2 calls), pinned 2026-11-30
    expected_returned_model={HAIKU: frozenset({HAIKU}), SONNET: frozenset({SONNET})},
    build_payload=anthropic_messages_payload, parse_reply=parse_anthropic_messages,
    http_timeout_s=600.0,  # non-streaming at max_tokens 16,000 (below the SDKs' 21,333 streaming threshold)
    # the docs: max_tokens caps thinking plus text, and output_tokens includes the thinking tokens (Haiku pinned
    # 2026-10-13, Sonnet 2026-11-30, each by the researcher's decision from those docs)
    reasoning_in_completion={HAIKU: True, SONNET: True},
    max_concurrency=4,  # the Sonnet arm's sessions run 2 loops, so at most 2 requests at once (Claude's choice)
    efforts={HAIKU: frozenset({"low", "medium", "high", "xhigh", "max"}),
             SONNET: frozenset({"low", "medium", "high", "xhigh", "max"})},  # Sonnet's default is high
    auth_header="x-api-key", auth_prefix="",
    unbilled_statuses=frozenset({529}), fatal_error_codes=frozenset({"enforced_spend_limit_reached"}),
    # inference_geo "us" is billed at 1.1x on models from 4.6 on (the pricing page); none is ever requested
    geo_multipliers={"global": 1.0, "us": 1.1})

REGISTRY: dict[str, Provider] = {p.name: p for p in (DEEPINFRA, OPENAI, ANTHROPIC)}


def get(name: str) -> Provider:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ProviderError(f"unknown provider {name!r}; registered: {sorted(REGISTRY)}") from None


def call_params(spec) -> CallParams:
    """The request fields of a ``config.ProposerSpec``."""
    return CallParams(spec.model, spec.max_tokens, spec.reasoning_effort, spec.tier, spec.temperature)


def expected_models(spec, provider: Provider | None = None) -> frozenset[str]:
    """The pinned returned-model strings for an llm ``ProposerSpec``. Refuses an unpinned entry, and a spec whose
    own ``expected_returned_model`` differs from the registry's."""
    p = provider or get(spec.provider)
    if spec.model not in p.expected_returned_model:
        raise ProviderError(f"{p.name} has no entry for {spec.model!r}")
    pinned = p.expected_returned_model[spec.model]
    if pinned is None:
        raise ProviderError(f"{p.name} {spec.model!r} is not pinned yet: run harness.llm_smoke against it and pin "
                            f"the returned model string in harness/providers.py")
    if spec.expected_returned_model is not None and frozenset(spec.expected_returned_model) != pinned:
        raise ProviderError(f"{spec.label}: expected_returned_model {sorted(spec.expected_returned_model)} differs "
                            f"from the registry's {sorted(pinned)}")
    return pinned


def check_paid(spec, provider: Provider | None = None) -> Provider:
    """Everything a paid loop needs from the registry: a known provider, a priced (model, tier), an effort the model
    takes as sent (``efforts``), a pinned returned model, and a model whose output tokens are verified to include its
    reasoning (so max_tokens bounds the cost). Returns the provider."""
    p = provider or get(spec.provider)
    p.price(spec.model, spec.tier)
    p.check_effort(spec.model, spec.reasoning_effort)
    expected_models(spec, p)
    if p.reasoning_in_completion.get(spec.model) is not True:
        raise ProviderError(f"{p.name} {spec.model!r}: its smoke calls have not verified that reasoning tokens count "
                            f"within max_tokens (reasoning_in_completion); the budget bound would not hold")
    return p


_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_SEM_LOCK = threading.Lock()


def semaphore(p: Provider) -> threading.BoundedSemaphore:
    """One process-wide bound on concurrent requests per provider (``max_concurrency``)."""
    with _SEM_LOCK:
        return _SEMAPHORES.setdefault(p.name, threading.BoundedSemaphore(p.max_concurrency))
