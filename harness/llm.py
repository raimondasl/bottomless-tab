"""Proposer client: one call (``chat``), the retrying call of the loop (``chat_with_retries``), costs and the
costs.csv row (M0 smoke calls; the M1 loop builds on it; design §2.2, §7.1, §7.2).

- Every function takes a ``provider`` (``harness.providers``; default DeepInfra), which supplies the URL, the key
  variable, the prices, the payload and the reply parser, the HTTP timeout and the costs.csv ``provider`` column.
  ``PROVIDER``, ``PRICES``, ``API_URL`` and ``DEFAULT_MODEL`` stay as DeepInfra aliases.
- The key comes from the provider's ``key_env`` environment variable, or else from the repo's ``.env``
  (gitignored). It is never printed, logged or written. Error messages are scrubbed of it before they are cut to
  length, and it is sent only to the provider's URL (never re-sent on a redirect).
- Every call records the requested and the returned model string and service tier, the token counts, and a
  list-price cost (prices checked on the entry's ``Provider.price_date``). The cost is priced at the tier the
  provider reports it served; a served tier without a pinned price, or a non-default request whose response does not
  say, is priced at the model's dearest pinned tier and flagged. A returned model outside the
  expected set is priced at the dearer of the requested and (if this provider prices it) the returned model. If the
  provider reports its own cost, that is kept too, but recorded spend never uses it to go below the list cost.
- Token accounting assumes the OpenAI convention: output tokens include reasoning tokens (verified per model by its
  smoke calls, ``Provider.reasoning_in_completion``), and input tokens include cached (and cache-write) tokens. Each
  call checks this: a response whose reasoning tokens exceed its completion tokens, or whose completion tokens exceed
  max_tokens, breaks the bound; it is flagged (``BOUND_BROKEN``) and priced on completion plus reasoning tokens (B4).
- A response served or priced at a tier other than the requested one sets ``tier_mismatch`` (the researcher's
  decision of 2026-10-05, step-4b B1): it is recorded and priced at the tier it was served at, the reply stays usable
  and nothing stops; the loop logs a ``tier_mismatch`` event and the ledger counts it. The hard per-call guard prices
  every call at the model's dearest tier, and at the dearest model its reply could be recorded at
  (``reply_bound_usd``: a returned model this provider prices is priced at the dearer of the two), so spend never
  passes the piece. A 200 response that reports no input tokens is flagged ``USAGE_MISSING``: its cost is unknown,
  and the ledger prices it at the call's hard bound (``harness.budget``).
- A model whose provider runs some reasoning efforts as another one (``Provider.efforts``) is refused any other
  effort (``config``) before a request is sent, so no call is recorded at an effort it did not run at.
- A 200 body is parsed by a total parser: a body that is not a JSON object, or one the provider's parser cannot read,
  is a ``bad_response``, never an exception. The key is scrubbed from a 200 body before anything stores or parses it.
- Errors (``LLMError.kind``): ``rate_limited`` (429, and a provider's ``unbilled_statuses``: Anthropic's 529
  overloaded; unbilled), ``server`` (408 and other 5xx, possibly billed), ``config`` (other 4xx: key, account,
  request; and a 4xx whose ``error.details.error_code`` is one of the provider's ``fatal_error_codes``, Anthropic's
  monthly spend cap; unbilled; also a request its API style cannot carry, ``llm_wire.WireRefused``, refused before
  anything is sent), ``network_down`` (a transport error before the request was
  sent: name resolution, connection refused, TLS handshake; unbilled), ``transport`` (after it was sent: a read
  time-out, a reset mid-response, an unreadable body; possibly billed), ``bad_response`` (a 200 without usable
  choices, with an error object or finish_reason "error"; priced from its usage, else at the worst case).
- The key goes in the provider's ``auth_header`` (``Authorization: Bearer`` by default; Anthropic's ``x-api-key``),
  never forwarded to a redirect target; an API style's own headers (Anthropic's ``anthropic-version``) come from
  ``llm_wire.wire_headers``.
- Spend is approved in pieces (results/decisions.md). ``check_budget`` refuses a batch whose worst case would take
  results/costs.csv past ``APPROVED_USD``. ``log_batch`` appends one row per batch with the columns CLAUDE.md
  lists. The file is append-only: a wrong row is corrected by another row, never by an edit. Every row is written by
  ``append_rows`` (one fsynced write; a torn last line is cut first), and every read (``csv_rows``) skips a torn last
  line. A row's billed estimate is the sum over its calls of the larger of list and provider cost, so a row never
  records less than its calls did. The M1 loop's ledger, guards and batching are in ``harness.budget``.
"""

from __future__ import annotations

import csv
import errno
import http.client
import io
import json
import os
import random
import re
import socket
import ssl
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from bottomless.seeds import REPO_ROOT

from . import llm_wire, providers, records
from .providers import DEEPINFRA, CallParams, Provider, ProviderError

API_URL = DEEPINFRA.url  # docs.deepinfra.com/chat/overview
PROVIDER = DEEPINFRA.name
DEFAULT_MODEL = providers.DEEPSEEK
# USD per 10^6 tokens: (input, cached input, output); the DeepInfra aliases (harness/providers.py has the sources)
PRICES = {k: (p.input, p.cached, p.output) for k, p in DEEPINFRA.prices.items()}
PRICE_SOURCE_DATE = DEEPINFRA.price_source_date
# budget pieces 1 ($50, approved by the researcher on 2026-10-04) and 2 ($100, for the 285H's trial loops, approved
# 2026-10-14 (late night), item 7) (results/decisions.md); each milestone's own hard cap still binds its spend
# (harness/budget.py MILESTONE_CAPS: M1's is $110 from 2026-10-22). Piece 3 ($100, approved on 2026-10-20, D1) is
# applied on 2026-10-23 (decisions 2026-10-23, item S1): the 285H's guard counts every milestone's recorded spend,
# and the N100's piece-3 M1 spend since Q1 ($13.45: the diagnostic $9.40 and the GLM pilot $4.05) would otherwise
# refuse the grid's draws 6-7 or 8-9 session. $250 was then the total the researcher approved; M2's $320 cap is
# unchanged. Piece 4 ($181, M3's spend) was approved on 2026-11-11 ("piece 4 $181"; results/decisions.md, 2026-11-11)
# and is applied with M3's configs, on M3 day: $431 in all, below the MVP's $500 (PLAN section 13); M3's $250 cap
# still binds M3's spend. Piece 5 ($69) was approved on 2026-11-30 at 21:20 UTC, asked alone ("yes on option 2 set up
# this way", chat): the exploratory Sonnet 5.5 arm's block as option 2, its 58 loops after the pilot, expected about
# $120-150 (results/decisions.md, 2026-11-30 (night)); $500 in all, the MVP's cap; M4's $270 cap still binds M4's spend
APPROVED_USD = 500.0
COSTS_CSV = REPO_ROOT / "results" / "costs.csv"
COLUMNS = ["timestamp_utc", "run_id", "milestone", "experiment", "arm", "instance_id", "n_val", "draw",
           "model_requested", "model_returned", "provider", "service_tier", "reasoning_effort", "n_calls",
           "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "cost_usd_list",
           "cost_usd_billed_est", "price_source_date", "cpu_core_hours", "git_commit", "notes"]
_KEY_OK = re.compile(r"^[\x21-\x7e]+$")  # printable ASCII, no whitespace
ERROR_KINDS = ("rate_limited", "server", "config", "network_down", "transport", "bad_response")
_UNREACHABLE = {errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, 10050, 10051, 10065}  # + WSA codes
USAGE_MISSING = "usage missing: no input tokens reported; recorded at the call's hard bound"
BOUND_BROKEN = "token bound broken; priced on completion + reasoning tokens"  # B4
# a reply whose usage carried no reasoning count where the parser says so (the Messages API's thinking_tokens): the
# count is recorded as 0, and the cost is unaffected (output tokens include the thinking)
REASONING_UNREPORTED = "reasoning tokens not reported; recorded as 0 (output tokens include them)"


class LLMError(RuntimeError):
    """An API call failed. The message never contains the key. ``maybe_billed`` is True when the request may have
    reached the provider and been processed (408, 5xx, post-send transport errors, unusable 200 responses), never for
    429, other 4xx or pre-send errors. ``exhausted`` marks the error that ended ``chat_with_retries``."""

    def __init__(self, message: str, maybe_billed: bool = False, kind: str = "transport", status: int | None = None,
                 exhausted: bool = False):
        super().__init__(message)
        self.maybe_billed, self.kind, self.status, self.exhausted = maybe_billed, kind, status, exhausted


class BudgetExceeded(RuntimeError):
    """A batch would take recorded spend past the approved budget piece."""


def _env_value(raw: str) -> str:
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        return raw[1:end] if end > 0 else ""
    return re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def api_key(env_file: Path = REPO_ROOT / ".env", provider: Provider = DEEPINFRA) -> str:
    name = provider.key_env
    key = os.environ.get(name, "").strip()
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            var, sep, value = line.partition("=")
            if sep and var.strip() == name:
                key = _env_value(value)
    if not key:
        raise LLMError(f"{name} is not set (environment or .env)", kind="config")
    if not _KEY_OK.match(key):
        raise LLMError(f"{name} contains whitespace or non-printable characters; check .env", kind="config")
    return key


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "[REDACTED]") if key else text


def _scrub_obj(obj, key: str):
    """``_scrub`` applied to every string (keys included) of a decoded JSON value."""
    if isinstance(obj, str):
        return _scrub(obj, key)
    if isinstance(obj, dict):
        return {_scrub(k, key): _scrub_obj(v, key) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_obj(v, key) for v in obj]
    return obj


def price(model: str, tier: str | None, provider: Provider = DEEPINFRA) -> providers.Price:
    try:
        return provider.price(model, tier)
    except ProviderError as e:
        raise LLMError(str(e), kind="config") from None


def check_effort(model: str, effort, provider: Provider = DEEPINFRA) -> None:
    """Refuse (``config``, nothing sent) an effort the model's provider would run as another one."""
    try:
        provider.check_effort(model, effort)
    except ProviderError as e:
        raise LLMError(str(e), kind="config") from None


def build_payload(p: CallParams, messages: list, provider: Provider = DEEPINFRA) -> dict:
    """The request body (``provider.build_payload``); a request its API style cannot carry (``llm_wire.WireRefused``:
    a temperature for the Messages API, say) is refused as ``config`` before anything is sent."""
    try:
        return provider.build_payload(p, messages)
    except llm_wire.WireRefused as e:
        raise LLMError(f"{provider.name}: {e}", kind="config") from None


def _error_code(detail: str) -> str | None:
    """``error.details.error_code`` of an error body (None if it has none or is not JSON)."""
    try:
        obj = json.loads(detail)
    except (ValueError, RecursionError):
        return None
    err = obj.get("error") if isinstance(obj, dict) else None
    details = err.get("details") if isinstance(err, dict) else None
    code = details.get("error_code") if isinstance(details, dict) else None
    return code if isinstance(code, str) else None


def cost_usd(model: str, tier: str | None, input_tokens: int, cached_input_tokens: int, output_tokens: int,
             provider: Provider = DEEPINFRA, cache_write_tokens: int = 0, cache_write_1h_tokens: int = 0) -> float:
    """List cost: uncached input, cached input (at the input price when the cached price is None) and cache-write
    tokens (at the input price when there is no surcharge; those of them written at a 1-hour TTL,
    ``cache_write_1h_tokens``, at ``Price.cache_write_1h`` where it is set), and output."""
    p = price(model, tier, provider)
    fresh = max(input_tokens - cached_input_tokens - cache_write_tokens, 0)
    cached = p.cached if p.cached is not None else p.input
    write = p.cache_write if p.cache_write is not None else p.input
    cost = (fresh * p.input + cached_input_tokens * cached + cache_write_tokens * write
            + output_tokens * p.output) / 1e6
    w1h = min(max(cache_write_1h_tokens, 0), cache_write_tokens)
    if w1h and p.cache_write_1h is not None:  # never for a provider without a 1-hour rate: its cost is unchanged
        cost += w1h * (p.cache_write_1h - write) / 1e6
    return cost


@dataclass
class CallResult:
    content: str
    reasoning_content: str
    model_requested: str
    model_returned: str
    tier_requested: str
    service_tier: str  # the tier the cost is priced at: the served tier if reported and priced, else "default"
    reasoning_effort: str  # "unset" when the request did not set it (the provider's default applies)
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd_list: float
    cost_usd_provider: float | None
    finish_reason: str
    seconds: float
    flags: list[str] = field(default_factory=list)
    usage: dict = field(default_factory=dict, repr=False)
    body: dict = field(default_factory=dict, repr=False)  # the full response, for the raw log only
    provider: str = PROVIDER
    upstream_provider: str | None = None
    cache_write_tokens: int = 0
    max_tokens: int | None = None
    problem: str | None = None  # None (usable), "bad_response" or "model_mismatch"
    detail: str | None = None  # why it is unusable (host-side text)
    tier_mismatch: bool = False  # served or priced at a tier other than the requested one (recorded, never a stop; B1)
    served_tier: str | None = None  # the tier the response reports (None: not reported)


def parse_response(body: dict, model: str, tier: str | None, effort: str | None, seconds: float,
                   max_tokens: int | None = None, provider: Provider = DEEPINFRA,
                   expected_models: frozenset[str] | None = None) -> CallResult:
    """A 200 response read by the provider's parser and priced. With ``expected_models`` (a paid loop), a returned
    model outside the set is ``model_mismatch``: the reply is not used and the call is still priced. A response that
    reports a tier other than the requested one, or is priced at another tier (no served tier reported for a
    non-default request, or a served tier without a pinned price: the dearest pinned tier), sets ``tier_mismatch``
    and stays usable (B1). Cache writes a reply reports at a 1-hour TTL are priced at their rate, and a served
    geography by the provider's ``geo_multipliers`` (one not in the table at the dearest); either is flagged, as is
    a reasoning count the parser says was not reported (``REASONING_UNREPORTED``). Never raises on the body: one that
    is not a JSON object, or that the parser cannot read, is a ``bad_response``."""
    why = None if isinstance(body, dict) else "the 200 body is not a JSON object"
    r = None
    if why is None:
        try:
            r = provider.parse_reply(body)
        except Exception as e:  # the parsers are total; this is the last line of defence
            why = f"the 200 body could not be read ({type(e).__name__})"
    if r is None:
        r = replace(provider.parse_reply({}), error=why)
    served, asked = r.served_tier, tier or "default"
    flags = []
    if served is None:
        tiers = ["default"]
        if asked != "default":  # the served tier is unknown: priced at the dearest pinned tier (B1)
            tiers = provider.tiers(model) or ["default"]
            flags.append(f"served tier not reported; priced at the dearest pinned tier, not {tier}")
    elif (model, served) in provider.prices:
        tiers = [served]
        if served != asked:
            flags.append(f"served tier {served} differs from requested {asked}")
    else:
        tiers = provider.tiers(model) or ["default"]
        flags.append(f"served tier {served} has no pinned price; priced at the dearest pinned tier")
    returned = r.returned_model
    models = [model]
    if returned and returned != model:
        flags.append(f"returned model {returned} differs from requested")
        if provider.tiers(returned):
            models.append(returned)  # priced at the dearer of the two
    if r.input_tokens <= 0:
        flags.append(USAGE_MISSING)
    # the Messages API only (the other parsers leave these at their defaults): things the request never asks for
    if r.cache_write_1h_tokens > 0:
        flags.append(f"{r.cache_write_1h_tokens} cache-write tokens at the 1-hour TTL (none asked for); priced at "
                     "their rate")
    geo = 1.0
    if r.served_geo is not None and provider.geo_multipliers:
        if r.served_geo in provider.geo_multipliers:
            geo = provider.geo_multipliers[r.served_geo]
            if geo != 1.0:
                flags.append(f"served at inference_geo {r.served_geo} (none asked for); priced at {geo}x")
        else:
            geo = provider.geo_max()
            flags.append(f"inference_geo {r.served_geo} has no pinned multiplier; priced at the dearest ({geo}x)")
    if r.reasoning_reported is False and r.input_tokens > 0:
        flags.append(REASONING_UNREPORTED)
    billable_out = r.output_tokens
    broken = []
    if r.reasoning_tokens > r.output_tokens:
        broken.append(f"reasoning tokens exceed completion tokens ({r.reasoning_tokens} > {r.output_tokens})")
    if max_tokens is not None and r.output_tokens > max_tokens:
        broken.append(f"completion tokens exceed max_tokens ({r.output_tokens} > {max_tokens})")
    if broken:  # B4: the token convention behind the budget bound does not hold for this response
        flags.append(f"{BOUND_BROKEN}: {'; '.join(broken)}")
        billable_out = r.output_tokens + r.reasoning_tokens
    priced = [(m, t) for m in models for t in tiers if (m, t) in provider.prices] or [(model, "default")]

    def dearness(m: str, t: str) -> float:  # breaks ties (zero usage) towards the dearer tier, never by its name
        p = price(m, t, provider)
        return p.input_max() + p.output

    list_cost, _, priced_tier = max((cost_usd(m, t, r.input_tokens, r.cached_input_tokens, billable_out, provider,
                                              r.cache_write_tokens, r.cache_write_1h_tokens), dearness(m, t), t)
                                    for m, t in priced)
    if geo != 1.0:
        list_cost *= geo
    pc = r.provider_cost
    if pc is not None and list_cost > 0 and not 0.5 <= pc / list_cost <= 2.0:
        flags.append(f"provider cost {pc:.8f} vs list {list_cost:.8f}")
    problem, detail = None, None
    if r.error is not None:
        problem, detail = "bad_response", r.error
    elif expected_models is not None and returned not in expected_models:
        problem, detail = "model_mismatch", f"returned model {returned!r} is not in {sorted(expected_models)}"
    # an unreported tier for a non-default request is a mismatch whatever tier the call is priced at (B1)
    mismatch = (served != asked if served is not None else asked != "default") or priced_tier != asked
    return CallResult(
        content=r.content, reasoning_content=r.reasoning, model_requested=model, model_returned=returned,
        tier_requested=tier or "default", service_tier=priced_tier, reasoning_effort=effort or "unset",
        input_tokens=r.input_tokens, cached_input_tokens=r.cached_input_tokens, output_tokens=r.output_tokens,
        reasoning_tokens=r.reasoning_tokens, cost_usd_list=list_cost, cost_usd_provider=pc,
        finish_reason=r.finish_reason, seconds=seconds, flags=flags, usage=r.usage, body=body,
        provider=provider.name, upstream_provider=r.upstream_provider, cache_write_tokens=r.cache_write_tokens,
        max_tokens=max_tokens, problem=problem, detail=detail, tier_mismatch=bool(mismatch), served_tier=served)


def stored_response(i: int, body: dict, seconds: float, p: CallParams, provider: Provider,
                    expected_models: frozenset[str] | None, prompt_bytes: int | None = None) -> dict:
    """``response-{i}.json`` of a paid attempt (§8.3): the full body as received, with what is needed to parse and
    price it again (``result_from_stored``)."""
    return {"type": "llm_response", "try": i, "received_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": seconds, "prompt_bytes": prompt_bytes, "call": call_fields(p, provider, expected_models),
            "body": body}


def call_fields(p: CallParams, provider: Provider, expected_models: frozenset[str] | None) -> dict:
    """What a paid request asks for (in its request.json and every stored response)."""
    return {"provider": provider.name, "model": p.model, "tier": p.tier, "reasoning_effort": p.reasoning_effort,
            "max_tokens": p.max_tokens, "temperature": p.temperature,
            "expected_models": sorted(expected_models) if expected_models is not None else None}


def result_from_stored(obj: dict) -> CallResult:
    """A stored response parsed and priced as when it arrived (the provider's current registry entry)."""
    c = obj["call"]
    exp = c.get("expected_models")
    return parse_response(obj.get("body") or {}, c["model"], c.get("tier"), c.get("reasoning_effort"),
                          float(obj.get("seconds") or 0.0), c.get("max_tokens"), providers.get(c["provider"]),
                          frozenset(exp) if exp is not None else None)


def _pre_send(e: BaseException) -> bool:
    """urllib wraps errors raised while connecting and sending in URLError; of those, name resolution, a refused
    connection, a TLS failure and an unreachable network mean the provider never saw a request."""
    if not isinstance(e, urllib.error.URLError) or isinstance(e, urllib.error.HTTPError):
        return False
    reason = e.reason
    if isinstance(reason, (socket.gaierror, ConnectionRefusedError, ssl.SSLError)):
        return True
    return isinstance(reason, OSError) and (reason.errno in _UNREACHABLE or getattr(reason, "winerror", None)
                                            in _UNREACHABLE)


def _send(payload: dict, provider: Provider, key: str, timeout: float) -> tuple[dict, float]:
    """One HTTP request; the decoded JSON body (scrubbed of the key; any JSON value: one that is not an object is
    the caller's bad response) and its latency, or LLMError (scrubbed) with its kind."""
    req = urllib.request.Request(provider.url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **llm_wire.wire_headers(provider.api_style)})
    # never forwarded to a redirect target
    req.add_unredirected_header(provider.auth_header, f"{provider.auth_prefix}{key}")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode()
            body = json.loads(text)
    except urllib.error.HTTPError as e:
        try:
            full = _scrub(e.read().decode(errors="replace"), key)
        except Exception:  # an unreadable error body says nothing more
            full = ""
        detail = full[:2000]
        code = int(e.code)
        kind = "rate_limited" if code == 429 or code in provider.unbilled_statuses else \
            "server" if code == 408 or code >= 500 else "config"
        if provider.fatal_error_codes and 400 <= code < 500 and _error_code(full) in provider.fatal_error_codes:
            kind = "config"  # retries cannot succeed (Anthropic's monthly spend cap): stop at once, unbilled
        raise LLMError(f"HTTP {code} from {provider.name}: {detail}", maybe_billed=kind == "server", kind=kind,
                       status=code) from None
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ValueError, RecursionError) as e:
        pre = _pre_send(e)
        raise LLMError(_scrub(f"request to {provider.name} failed{' before sending' if pre else ''}: "
                              f"{type(e).__name__}: {e}", key)[:2000],
                       maybe_billed=not pre, kind="network_down" if pre else "transport") from None
    if key and (key in text or json.dumps(key)[1:-1] in text):  # a body echoing the key is never stored with it
        body = _scrub_obj(body, key)
    return body, time.perf_counter() - t0


def chat(messages: list[dict], model: str = DEFAULT_MODEL, max_tokens: int = 4096, reasoning_effort: str | None = None,
         service_tier: str | None = None, temperature: float | None = None, timeout: float | None = None,
         key: str | None = None, provider: Provider = DEEPINFRA,
         expected_models: frozenset[str] | None = None) -> CallResult:
    """One request. An unusable 200 response is returned with ``problem`` set (it may have been billed)."""
    price(model, service_tier, provider)  # refuse models and tiers without a pinned price before spending anything
    check_effort(model, reasoning_effort, provider)
    p = CallParams(model, max_tokens, reasoning_effort, service_tier, temperature)
    payload = build_payload(p, messages, provider)  # a request the API style cannot carry: refused here
    key = key or api_key(provider=provider)
    with providers.semaphore(provider):
        body, seconds = _send(payload, provider, key, timeout if timeout is not None else provider.timeout(service_tier))
    return parse_response(body, model, service_tier, reasoning_effort, seconds, max_tokens, provider, expected_models)


class TryHooks:
    """What ``chat_with_retries`` tells its caller about every try (no-ops here; the loop persists and prices)."""

    def before_try(self, i: int) -> None:  # the request is about to be sent as try i (persist it; guard it)
        pass

    def on_body(self, i: int, body: dict, seconds: float) -> None:  # a 200 body, before anything parses it
        pass

    def on_result(self, i: int, result: CallResult) -> None:  # the parsed and priced response
        pass

    def on_error(self, i: int, error: LLMError) -> None:  # a failed try
        pass

    def end_try(self, i: int) -> None:  # always, after the try
        pass


def chat_with_retries(messages: list[dict], model: str = DEFAULT_MODEL, *, max_tokens: int,
                      reasoning_effort: str | None = None, service_tier: str | None = None,
                      temperature: float | None = None, provider: Provider = DEEPINFRA, key: str | None = None,
                      expected_models: frozenset[str] | None = None, first_try: int = 0,
                      hooks: TryHooks | None = None, sleep=time.sleep, uniform=random.random,
                      timeout: float | None = None) -> tuple[CallResult, int]:
    """§7.2. Tries ``first_try``, ``first_try + 1``, ... (at most ``provider.retry.max_tries``) until a 200 response
    with usable choices, which is returned with its try index (``model_mismatch`` included: the caller decides).
    429, 408, 5xx, transport errors before and after sending, and ``bad_response`` are retried with backoff and
    jitter; other 4xx raise at once (``config``). When the tries run out, the last error is raised with
    ``exhausted`` set. Exceptions from the hooks (a budget refusal, a soft stop) propagate."""
    price(model, service_tier, provider)
    check_effort(model, reasoning_effort, provider)
    hooks = hooks or TryHooks()
    p = CallParams(model, max_tokens, reasoning_effort, service_tier, temperature)
    payload = build_payload(p, messages, provider)  # before the key and any try: nothing recorded or sent
    key = key or api_key(provider=provider)
    policy, last = provider.retry, None
    for n in range(policy.max_tries):
        if n:
            sleep(policy.delay(n - 1, uniform()))
        i = first_try + n
        try:
            hooks.before_try(i)
            try:
                with providers.semaphore(provider):
                    body, seconds = _send(payload, provider, key,
                                          timeout if timeout is not None else provider.timeout(service_tier))
            except LLMError as e:
                hooks.on_error(i, e)
                if e.kind == "config":
                    raise
                last = e
                continue
            hooks.on_body(i, body, seconds)
            r = parse_response(body, model, service_tier, reasoning_effort, seconds, max_tokens, provider,
                               expected_models)
            hooks.on_result(i, r)
            if r.problem == "bad_response":
                last = LLMError(_scrub(f"bad response from {provider.name}: {r.detail}", key), maybe_billed=True,
                                kind="bad_response", status=200)
                continue
            return r, i
        finally:
            hooks.end_try(i)
    raise LLMError(f"{policy.max_tries} tries failed; last: {last}", maybe_billed=last.maybe_billed, kind=last.kind,
                   status=last.status, exhausted=True)


def csv_rows(path: Path = COSTS_CSV) -> list[dict]:
    """The complete rows of costs.csv. A torn last line (a crash during an append; the next append cuts it) is not
    a row."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    return list(csv.DictReader(io.StringIO(data[:data.rfind(b"\n") + 1].decode("utf-8"), newline="")))


def spent_usd(path: Path = COSTS_CSV, milestone: str | None = None) -> float:
    """Recorded spend: per row, the larger of the list cost and the billed estimate (rows of one milestone only, if
    given)."""
    return sum(max(float(row.get("cost_usd_list") or 0), float(row.get("cost_usd_billed_est") or 0))
               for row in csv_rows(path) if milestone is None or row.get("milestone") == milestone)


def check_budget(projected_usd: float, approved_usd: float = APPROVED_USD, path: Path = COSTS_CSV) -> float:
    """Raise unless recorded spend plus the batch's worst case stays within the approved piece; return the spend."""
    spent = spent_usd(path)
    if spent + projected_usd > approved_usd:
        raise BudgetExceeded(f"recorded spend ${spent:.4f} + projected ${projected_usd:.4f} would pass the approved "
                             f"${approved_usd:.2f}; ask the researcher before going on")
    return spent


def worst_case_usd(model: str, n_calls: int, input_tokens: int, max_tokens: int,
                   provider: Provider = DEEPINFRA) -> float:
    """Upper bound for a batch at the dearest pinned tier: every input token at its dearest rate (uncached, or
    written to the cache where that costs more), max_tokens of output, times the provider's dearest geo multiplier
    (``Provider.geo_max``; none without a table). It holds only if max_tokens caps reasoning tokens too
    (``provider.reasoning_in_completion[model]``); each call flags a response that breaks this."""
    tiers = provider.tiers(model) or ["default"]
    prices = [price(model, t, provider) for t in tiers]
    worst = n_calls * max((input_tokens * p.input_max() + max_tokens * p.output) / 1e6 for p in prices)
    return worst * provider.geo_max() if provider.geo_multipliers else worst


def reply_bound_usd(model: str, input_tokens: int, max_tokens: int, provider: Provider = DEEPINFRA) -> float:
    """The most one reply to a request for ``model`` can be recorded at (the hard per-call guards): ``parse_response``
    prices a reply whose returned model is another model this provider prices at the dearer of the two, so this is
    the largest ``worst_case_usd`` over the requested model and every other model the provider prices, each at its
    dearest tier, with twice max tokens of output for a model whose token convention is not verified
    (``provider.reasoning_in_completion``). It bounds a call, not a plan: a batch's worst case stays at the requested
    model (``worst_case_usd``)."""
    models = [model] + sorted({m for m, _ in provider.prices} - {model})
    return max(worst_case_usd(m, 1, input_tokens,
                              max_tokens * (1 if provider.reasoning_in_completion.get(m) is True else 2), provider)
               for m in models)


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def git_dirty() -> bool:
    """True if the working tree has any change, untracked files included."""
    return bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip())


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to costs.csv in one write, fsynced. A torn last line (only ever this writer's: one writer at a
    time, ``harness.budget``'s paid.lock) is cut first; a new or empty file gets the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "r+b" if path.exists() else "wb") as f:
        size = f.seek(0, os.SEEK_END)
        keep = records._last_newline_end(f, size) if size else 0
        if keep < size:
            f.truncate(keep)
        f.seek(keep)
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
        if keep == 0:
            w.writeheader()
        for r in rows:
            w.writerow(r)
        f.write(buf.getvalue().encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def append_row(row: dict, path: Path = COSTS_CSV) -> dict:
    append_rows(path, [row])
    return row


def billed_notes(provider_costs: list) -> list[str]:
    """How a row's billed estimate (the sum of each call's larger of list and provider cost) was formed."""
    have = [c for c in provider_costs if c is not None]
    if not have:
        return ["billed = list (no provider cost)"]
    part = f" ({len(have)} of {len(provider_costs)} calls)" if len(have) < len(provider_costs) else ""
    return [f"billed = per-call max(list, provider); provider cost {sum(have):.10f}{part}"]


def log_batch(results: list[CallResult], run_id: str, milestone: str, experiment: str, arm: str = "",
              instance_id: str = "", n_val: str = "", draw: str = "", cpu_core_hours: float = 0.0, notes: str = "",
              path: Path = COSTS_CSV) -> dict:
    """Append one row for a batch of calls that share provider, model, priced tier and reasoning effort."""
    if not results:
        raise ValueError("empty batch")
    keys = {(r.provider, r.model_requested, r.service_tier, r.reasoning_effort) for r in results}
    if len(keys) != 1:
        raise ValueError(f"one row per (provider, model, tier, effort); got {sorted(keys)}")
    prov, model, tier, effort = keys.pop()
    listed = sum(r.cost_usd_list for r in results)
    billed = sum(max(r.cost_usd_list, r.cost_usd_provider or 0.0) for r in results)  # never below its calls
    extra = billed_notes([r.cost_usd_provider for r in results])
    extra += sorted({f for r in results for f in r.flags})
    row = {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": run_id,
           "milestone": milestone, "experiment": experiment, "arm": arm, "instance_id": instance_id, "n_val": n_val,
           "draw": draw, "model_requested": model,
           "model_returned": ";".join(sorted({r.model_returned for r in results})), "provider": prov,
           "service_tier": tier, "reasoning_effort": effort, "n_calls": len(results),
           "input_tokens": sum(r.input_tokens for r in results),
           "cached_input_tokens": sum(r.cached_input_tokens for r in results),
           "output_tokens": sum(r.output_tokens for r in results),
           "reasoning_tokens": sum(r.reasoning_tokens for r in results), "cost_usd_list": f"{listed:.10f}",
           "cost_usd_billed_est": f"{billed:.10f}", "price_source_date": providers.get(prov).price_date(model, tier),
           "cpu_core_hours": cpu_core_hours, "git_commit": git_commit(), "notes": "; ".join([notes] * bool(notes) + extra)}
    return append_row(row, path)


def log_failed_call(model: str, tier: str | None, effort: str | None, worst_usd: float, error: str, run_id: str,
                    milestone: str, experiment: str, path: Path = COSTS_CSV, provider: Provider = DEEPINFRA) -> dict:
    """A call that may have been billed but returned no usage: record its worst case, to be reconciled later."""
    row = {c: "" for c in COLUMNS}
    row.update(timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), run_id=run_id,
               milestone=milestone, experiment=experiment, model_requested=model, provider=provider.name,
               service_tier=tier or "default", reasoning_effort=effort or "unset", n_calls=1, input_tokens=0,
               cached_input_tokens=0, output_tokens=0, reasoning_tokens=0, cost_usd_list=f"{worst_usd:.10f}",
               cost_usd_billed_est=f"{worst_usd:.10f}", price_source_date=provider.price_date(model, tier),
               cpu_core_hours=0.0, git_commit=git_commit(),
               notes=f"failed call, cost unknown: worst case recorded; reconcile with the provider's usage page ({error[:120]})")
    return append_row(row, path)
