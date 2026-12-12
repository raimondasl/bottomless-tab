"""Anthropic's Messages API as a proposer provider (harness/llm_wire.py, harness/providers.py, harness/llm.py; the
Claude Haiku 5.5 diagnostic, the researcher's decision of 2026-10-08).

Doc-shaped fixtures (``loop_fakes.messages_body``: the documented field names, platform.claude.com, checked
2026-10-08): the request body (top-level system, adaptive thinking, output_config.effort, never temperature, top_p or
top_k), the headers (x-api-key off redirects, anthropic-version), the reply parser (thinking and text blocks, a cut
at max_tokens, a refusal, missing usage, the cache fields priced exactly), the temperature refused before any
request, the error classes (400, 401, 429, the spend cap, 500, 529), the registry entry, the smoke suite, and the
existing providers' requests, headers, replies and error classes unchanged. ``urlopen`` is faked everywhere; no key
is ever read (tests pass FAKE_KEY).
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from harness import budget, config, diag, llm, llm_smoke, llm_wire, providers, records
from harness.extract import extract
from loop_fakes import (DS_MODEL, FAKE_KEY, HAIKU, FakeAPI, FakeResp, chat_body, messages_body, responses_body)

MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
AN = providers.ANTHROPIC
PRICE = (0.10, 0.01, 0.125, 0.50)  # input, cache read, 5-minute cache write, output (per 10^6 tokens)
SONNET = providers.SONNET
# Sonnet 5.5, read on Anthropic's pricing page on 2026-11-30: input, cache read, 5-minute cache write, output
SONNET_PRICE = (2.00, 0.10, 2.50, 10.00)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried a real request")

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def fake_api(monkeypatch, *script, default=None) -> FakeAPI:
    fake = FakeAPI(script, default)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    return fake


class Hooks(llm.TryHooks):
    def __init__(self):
        self.events = []

    def before_try(self, i):
        self.events.append(("before", i))

    def on_error(self, i, e):
        self.events.append(("error", i, e.kind, e.maybe_billed, e.status))

    def on_result(self, i, r):
        self.events.append(("result", i, r.problem))


def retry(provider=AN, model=HAIKU, **kw):
    sleeps = kw.pop("sleeps", [])
    args = dict(max_tokens=16000, key=FAKE_KEY, sleep=sleeps.append, uniform=lambda: 0.0, provider=provider,
                reasoning_effort="medium" if provider is AN else None)
    args.update(kw)
    return llm.chat_with_retries(MSG, model, **args)


def parsed(body, max_tokens=16000, tier="default", effort="medium"):
    return llm.parse_response(body, HAIKU, tier, effort, 1.0, max_tokens, AN)


def cost(fresh=0, read=0, write=0, out=0) -> float:
    return (fresh * PRICE[0] + read * PRICE[1] + write * PRICE[2] + out * PRICE[3]) / 1e6


# the registry ----------------------------------------------------------------------------------------------------------
def test_the_anthropic_entry_is_haiku_and_sonnet_pinned_at_the_checked_prices():
    assert providers.get("anthropic") is AN and providers.REGISTRY["anthropic"] is AN
    assert (AN.api_style, AN.url, AN.host, AN.key_env) == (
        "anthropic_messages", "https://api.anthropic.com/v1/messages", "api.anthropic.com", "ANTHROPIC_API_KEY")
    assert (AN.auth_header, AN.auth_prefix) == ("x-api-key", "")
    # no flex, no priority, for either model
    assert set(AN.prices) == {(HAIKU, "default"), (SONNET, "default")}
    assert AN.tiers(HAIKU) == AN.tiers(SONNET) == ["default"]
    p = AN.price(HAIKU, "default")
    assert (p.input, p.cached, p.cache_write, p.output) == PRICE
    assert p.source_url == "https://platform.claude.com/docs/en/about-claude/pricing" == AN.price_source_url
    assert p.source_date == AN.price_source_date == AN.price_date(HAIKU, None) == "2026-10-08"
    # Haiku pinned on 2026-10-13 by the researcher's decision (returned model from the diagnostic; the token
    # convention from Anthropic's documentation), for the M2 LLM judge; Sonnet pinned on 2026-11-30 (the returned
    # model from m4-sonnet-smoke-20261130, the token convention by the researcher's decision from the same docs)
    assert AN.expected_returned_model == {HAIKU: frozenset({HAIKU}), SONNET: frozenset({SONNET})}
    assert AN.reasoning_in_completion == {HAIKU: True, SONNET: True}
    assert AN.efforts == {HAIKU: frozenset({"low", "medium", "high", "xhigh", "max"}),
                          SONNET: frozenset({"low", "medium", "high", "xhigh", "max"})}
    for model in (HAIKU, SONNET):
        for e in ("low", "medium", "high", "xhigh", "max"):
            AN.check_effort(model, e)
        for e in (None, "none", "minimal", 100):  # unset would run at the model's default and be recorded as unset
            with pytest.raises(providers.ProviderError, match="does not take reasoning_effort"):
                AN.check_effort(model, e)
    assert AN.timeout(None) == AN.timeout("default") == 600 and AN.max_concurrency == 4
    assert AN.retry == providers.RetryPolicy()
    assert AN.unbilled_statuses == frozenset({529}) and AN.fatal_error_codes == frozenset(
        {"enforced_spend_limit_reached"})
    with pytest.raises(providers.ProviderError, match="no pinned price"):
        AN.price(HAIKU, "flex")
    spec = config.ProposerSpec.from_json({"label": "haiku", "kind": "llm", "provider": "anthropic", "model": HAIKU,
                                          "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default"})
    assert providers.check_paid(spec) is AN  # pinned: a paid run may use it
    # the 1-hour cache-write rate and the "us" geo multiplier (pricing page), none of which is ever asked for
    assert p.cache_write_1h == 0.20 and p.input_max() == 0.20
    assert AN.geo_multipliers == {"global": 1.0, "us": 1.1} and AN.geo_max() == 1.1
    # worst cases: the dearest input rate (the 1-hour cache write), times the dearest geo multiplier, and max tokens
    # (Haiku's convention is pinned: reasoning counts inside max_tokens). A Haiku request's worst case stays at
    # Haiku's prices (the requested model); its reply bound prices the dearest model the provider lists, Sonnet, at
    # max tokens of output now that Sonnet's convention is pinned (the arm's plan, risk 7)
    assert llm.worst_case_usd(HAIKU, 1, 1000, 16000, AN) == pytest.approx(1.1 * (1000 * 0.20 + 16000 * 0.50) / 1e6)
    assert llm.reply_bound_usd(HAIKU, 1000, 16000, AN) == pytest.approx(1.1 * (1000 * 4.00 + 16000 * 10.00) / 1e6)
    planning = config.ProposerSpec.from_json({"label": "h", "kind": "llm", "provider": "anthropic", "model": HAIKU,
                                              "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default"})
    assert budget.worst_call_usd(planning) == pytest.approx(
        1.1 * ((budget.PLANNING_INPUT_TOKENS + budget.TEMPLATE_TOKENS) * 0.20 + 16000 * 0.50) / 1e6)
    # Sonnet 5.5 (the exploratory arm; Anthropic's pricing page read 2026-11-30): its prices, date and source, the
    # 1-hour write at $4.00 setting its dearest input rate, and its worst case at max tokens (the requested model's)
    s = AN.price(SONNET, "default")
    assert (s.input, s.cached, s.cache_write, s.output) == SONNET_PRICE
    assert s.source_date == providers.SONNET_DATE == AN.price_date(SONNET, None) == "2026-11-30"
    assert s.source_url == providers.ANTHROPIC_PRICING
    assert s.cache_write_1h == 4.00 and s.input_max() == 4.00
    assert llm.worst_case_usd(SONNET, 1, 1000, 16000, AN) == pytest.approx(1.1 * (1000 * 4.00 + 16000 * 10.00) / 1e6)
    sonnet = config.ProposerSpec.from_json({"label": "s", "kind": "llm", "provider": "anthropic", "model": SONNET,
                                            "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default"})
    assert providers.check_paid(sonnet) is AN  # pinned on 2026-11-30: a paid run may use it
    # the existing providers keep their auth and error classes
    for prov in (providers.DEEPINFRA, providers.OPENAI):
        assert (prov.auth_header, prov.auth_prefix) == ("Authorization", "Bearer ")
        assert prov.unbilled_statuses == prov.fatal_error_codes == frozenset()
        # no geo table and no 1-hour rate: their worst cases and prices are unchanged
        assert prov.geo_multipliers == {} and prov.geo_max() == 1.0
        assert all(pr.cache_write_1h is None for pr in prov.prices.values())


# the request -------------------------------------------------------------------------------------------------------------
def test_the_request_body_and_headers_follow_the_docs(monkeypatch):
    fake = fake_api(monkeypatch, ("body", messages_body()), ("body", messages_body()))
    llm.chat(MSG, HAIKU, max_tokens=16000, reasoning_effort="medium", key=FAKE_KEY, provider=AN)
    llm.chat(MSG, HAIKU, max_tokens=16000, reasoning_effort="xhigh", service_tier="default", key=FAKE_KEY,
             provider=AN)
    q = fake.requests[0]
    assert q["url"] == "https://api.anthropic.com/v1/messages" and q["timeout"] == 600
    # the migration guide's request for Haiku 5.5, with the system message as the top-level system string
    assert q["payload"] == {"model": HAIKU, "max_tokens": 16000, "system": "sys",
                            "messages": [{"role": "user", "content": "user"}], "thinking": {"type": "adaptive"},
                            "output_config": {"effort": "medium"}}
    assert fake.requests[1]["payload"]["output_config"] == {"effort": "xhigh"}
    for q in fake.requests:
        body = json.dumps(q["payload"])
        assert not {"temperature", "top_p", "top_k", "service_tier", "stop_sequences"} & set(q["payload"])
        assert "budget_tokens" not in body and FAKE_KEY not in body
        # the key only in the x-api-key header, which urllib never forwards to a redirect target
        assert q["unredirected"] == {"X-api-key": FAKE_KEY} and q["auth"] is None
        assert q["headers"] == {"Content-type": "application/json", "Anthropic-version": "2023-06-01"}
    # no messages: the other fields, as request.json records them (proposer.LLMProposer.request_parameters)
    assert AN.build_payload(providers.CallParams(HAIKU, 16000, "low"), []) == {
        "model": HAIKU, "max_tokens": 16000, "messages": [], "thinking": {"type": "adaptive"},
        "output_config": {"effort": "low"}}
    # no effort: none sent (the model's default; the registry refuses it before a request)
    assert "output_config" not in AN.build_payload(providers.CallParams(HAIKU, 100), MSG)
    # a conversation without a system message, with earlier turns
    turns = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert AN.build_payload(providers.CallParams(HAIKU, 100, "low"), turns)["messages"] == turns
    assert "system" not in AN.build_payload(providers.CallParams(HAIKU, 100, "low"), turns)


@pytest.mark.parametrize("params,messages,match", [
    (providers.CallParams(HAIKU, 100, "medium", None, 0.0), MSG, "never sent a temperature"),
    (providers.CallParams(HAIKU, 100, "medium", None, 1.0), MSG, "never sent a temperature"),
    (providers.CallParams(HAIKU, 100, "medium", "flex"), MSG, "no tier but the default"),
    (providers.CallParams(HAIKU, 100, "medium"), MSG + [{"role": "assistant", "content": "x"}], "end with a user"),
    (providers.CallParams(HAIKU, 100, "medium"), [MSG[1], MSG[0]], "one leading system message"),
    (providers.CallParams(HAIKU, 100, "medium"), [MSG[0]], "end with a user"),
])
def test_requests_the_messages_api_cannot_carry_are_refused(params, messages, match):
    with pytest.raises(llm_wire.WireRefused, match=match):
        AN.build_payload(params, messages)


def test_a_temperature_is_refused_as_a_config_error_before_any_request(monkeypatch):
    fake = fake_api(monkeypatch, default=("body", messages_body()))
    for t in (0.0, 0.7, 1.0):
        with pytest.raises(llm.LLMError, match="never sent a temperature") as e:
            llm.chat(MSG, HAIKU, reasoning_effort="medium", temperature=t, key=FAKE_KEY, provider=AN)
        assert (e.value.kind, e.value.maybe_billed) == ("config", False)
        hooks = Hooks()
        with pytest.raises(llm.LLMError, match="never sent a temperature") as e:
            retry(temperature=t, hooks=hooks)
        assert e.value.kind == "config" and hooks.events == []  # no try started, nothing to record
    assert fake.requests == []
    # refused before the key is read (no key anywhere)
    with pytest.raises(llm.LLMError, match="never sent a temperature"):
        llm.chat(MSG, HAIKU, reasoning_effort="medium", temperature=0.0, provider=AN)
    # the other providers still send a temperature as before
    other = fake_api(monkeypatch, default=("body", chat_body()))
    llm.chat(MSG, DS_MODEL, temperature=0.0, key=FAKE_KEY)
    assert other.requests[0]["payload"]["temperature"] == 0.0


# the reply ---------------------------------------------------------------------------------------------------------------
def test_the_documented_reply_is_read_and_priced_exactly():
    body = messages_body(text="The answer is 12,231.", inp=25, out=348, thinking=312)
    r = AN.parse_reply(body)
    assert (r.content, r.reasoning, r.finish_reason, r.error) == ("The answer is 12,231.", "", "stop", None)
    assert (r.input_tokens, r.cached_input_tokens, r.cache_write_tokens, r.output_tokens, r.reasoning_tokens) == \
           (25, 0, 0, 348, 312)
    assert (r.served_tier, r.returned_model, r.provider_cost) == ("default", HAIKU, None)
    c = parsed(body)
    assert c.problem is None and c.flags == [] and not c.tier_mismatch and c.service_tier == "default"
    assert c.cost_usd_list == pytest.approx(cost(fresh=25, out=348))  # output_tokens includes the thinking
    assert diag.reasoning_reported(c.usage)
    # several text blocks (citations split a reply) are concatenated; thinking, redacted thinking and other blocks
    # are selected by type, not position; a summarised thinking text is the reasoning
    multi = messages_body(text="part 1, ", thinking_text="a summary")
    multi["content"] += [{"type": "redacted_thinking", "data": "opaque"}, {"type": "text", "text": "part 2"},
                         {"type": "thinking", "thinking": "second", "signature": "s"}]
    m = AN.parse_reply(multi)
    assert (m.content, m.reasoning) == ("part 1, part 2", "a summary\nsecond")


def test_cache_fields_are_counted_in_the_harness_convention_and_priced_at_their_rates():
    body = messages_body(inp=4000, cache_read=10000, cache_write=2000, out=1000, thinking=600)
    r = AN.parse_reply(body)
    # total input = input_tokens + cache_read_input_tokens + cache_creation_input_tokens (the docs' sum)
    assert (r.input_tokens, r.cached_input_tokens, r.cache_write_tokens) == (16000, 10000, 2000)
    c = parsed(body)
    assert c.cost_usd_list == pytest.approx(cost(fresh=4000, read=10000, write=2000, out=1000))
    assert c.cost_usd_list == pytest.approx(0.00125)
    # costs.csv: input tokens include the cached ones, as for the other providers
    assert (c.input_tokens, c.cached_input_tokens, c.cache_write_tokens) == (16000, 10000, 2000)


def test_one_hour_cache_writes_are_priced_at_their_rate_and_flagged():
    """usage.cache_creation splits the writes into 5-minute and 1-hour TTLs; the harness asks for neither (no
    cache_control), so a 1-hour write is priced at $0.20 (pricing page) and flagged, never at the 5-minute rate."""
    body = messages_body(inp=3000, cache_write=2000, out=4000, thinking=3000)
    body["usage"]["cache_creation"] = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 2000}
    r = AN.parse_reply(body)
    assert (r.input_tokens, r.cache_write_tokens, r.cache_write_1h_tokens) == (5000, 2000, 2000)
    c = parsed(body)
    assert c.cost_usd_list == pytest.approx((3000 * 0.10 + 2000 * 0.20 + 4000 * 0.50) / 1e6) == pytest.approx(0.0027)
    assert c.problem is None and any("2000 cache-write tokens at the 1-hour TTL" in f for f in c.flags)
    # both TTLs: each at its own rate
    mixed = messages_body(inp=3000, cache_write=3000, out=4000)
    mixed["usage"]["cache_creation"] = {"ephemeral_5m_input_tokens": 1000, "ephemeral_1h_input_tokens": 2000}
    assert parsed(mixed).cost_usd_list == pytest.approx((3000 * 0.10 + 1000 * 0.125 + 2000 * 0.20 + 4000 * 0.50) / 1e6)
    # a breakdown above the total: the larger count, so the reply is never priced low
    odd = messages_body(inp=3000, cache_write=500, out=4000)
    odd["usage"]["cache_creation"] = {"ephemeral_5m_input_tokens": 500, "ephemeral_1h_input_tokens": 2000}
    o = AN.parse_reply(odd)
    assert (o.input_tokens, o.cache_write_tokens, o.cache_write_1h_tokens) == (5500, 2500, 2000)
    assert parsed(odd).cost_usd_list == pytest.approx((3000 * 0.10 + 500 * 0.125 + 2000 * 0.20 + 4000 * 0.50) / 1e6)
    # 5-minute writes only (the documented default TTL): their rate, no flag
    five = parsed(messages_body(inp=3000, cache_write=2000, out=4000))
    assert five.flags == [] and five.cost_usd_list == pytest.approx((3000 * 0.10 + 2000 * 0.125 + 4000 * 0.50) / 1e6)
    # a malformed breakdown reads as missing
    for bad in ("x", [1], {"ephemeral_1h_input_tokens": "lots"}, None):
        b = messages_body(cache_write=2000)
        b["usage"]["cache_creation"] = bad
        assert AN.parse_reply(b).cache_write_1h_tokens == 0 and parsed(b).problem is None
    # the 1-hour rate alone, as llm.cost_usd prices it; a provider without it prices such tokens at cache_write
    assert llm.cost_usd(HAIKU, "default", 2000, 0, 0, AN, 2000, 2000) == pytest.approx(2000 * 0.20 / 1e6)
    assert llm.cost_usd(providers.GPT_LUNA, "default", 2000, 0, 0, providers.OPENAI, 2000, 2000) == \
        llm.cost_usd(providers.GPT_LUNA, "default", 2000, 0, 0, providers.OPENAI, 2000)


def test_a_reply_served_outside_the_global_geo_is_priced_at_its_multiplier_and_flagged():
    """inference_geo "us" is billed at 1.1x on models from 4.6 on (pricing page); the harness never asks for it, and
    the documented default is "global". A geography the table lacks is priced at the dearest multiplier."""
    base = cost(fresh=5000, out=3000)
    us = messages_body()
    us["usage"]["inference_geo"] = "us"
    assert AN.parse_reply(us).served_geo == "us"
    c = parsed(us)
    assert c.cost_usd_list == pytest.approx(1.1 * base) and c.problem is None and not c.tier_mismatch
    assert any("served at inference_geo us" in f and "1.1x" in f for f in c.flags)
    eu = messages_body()
    eu["usage"]["inference_geo"] = "eu"
    e = parsed(eu)
    assert e.cost_usd_list == pytest.approx(1.1 * base)
    assert any("inference_geo eu has no pinned multiplier; priced at the dearest (1.1x)" in f for f in e.flags)
    for geo in ("global", None, 7):  # the default, null, malformed: no multiplier, no flag
        b = messages_body()
        b["usage"]["inference_geo"] = geo
        g = parsed(b)
        assert g.cost_usd_list == pytest.approx(base) and g.flags == []
    gone = messages_body()
    del gone["usage"]["inference_geo"]
    assert parsed(gone).flags == [] and parsed(gone).cost_usd_list == pytest.approx(base)
    # a stored reply is priced again the same
    p = providers.CallParams(HAIKU, 16000, "medium", "default")
    stored = json.loads(json.dumps(llm.stored_response(0, us, 1.5, p, AN, None)))
    assert llm.result_from_stored(stored).cost_usd_list == pytest.approx(1.1 * base)
    # the dearest reply a request can get (max tokens of output, every input token written for an hour, served at
    # "us") is priced at exactly the worst case, and within the reply bound
    worst = messages_body(inp=0, cache_write=1000, out=16000, thinking=16000)
    worst["usage"]["cache_creation"] = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 1000}
    worst["usage"]["inference_geo"] = "us"
    w = parsed(worst)
    assert w.cost_usd_list == pytest.approx(llm.worst_case_usd(HAIKU, 1, 1000, 16000, AN))
    assert w.cost_usd_list <= llm.reply_bound_usd(HAIKU, 1000, 16000, AN)
    # the other parsers report no geography: priced as before, whatever the body says
    chat = chat_body()
    chat["usage"]["inference_geo"] = "us"
    assert providers.DEEPINFRA.parse_reply(chat).served_geo is None
    assert llm.parse_response(chat, DS_MODEL, "default", None, 1.0, 4096).cost_usd_list == \
        llm.parse_response(chat_body(), DS_MODEL, "default", None, 1.0, 4096).cost_usd_list


def test_an_unreported_thinking_count_is_flagged_in_the_call_and_its_costs_row(tmp_path):
    r = parsed(messages_body(thinking=None))
    assert r.reasoning_tokens == 0 and llm.REASONING_UNREPORTED in r.flags
    assert r.cost_usd_list == pytest.approx(cost(fresh=5000, out=3000))  # output_tokens includes the thinking
    assert AN.parse_reply(messages_body(thinking=None)).reasoning_reported is False
    assert AN.parse_reply(messages_body()).reasoning_reported is True
    assert llm.REASONING_UNREPORTED not in parsed(messages_body(thinking=0)).flags  # a reported 0 is a count
    no_usage = {k: v for k, v in messages_body().items() if k != "usage"}  # usage missing says it already
    assert llm.USAGE_MISSING in parsed(no_usage).flags and llm.REASONING_UNREPORTED not in parsed(no_usage).flags
    # costs.csv: the row's notes carry the flag; the token sum counts the call as 0
    row = llm.log_batch([r, parsed(messages_body())], "t", "M1", "x", path=tmp_path / "costs.csv")
    assert llm.REASONING_UNREPORTED in row["notes"] and row["reasoning_tokens"] == 2500
    # the other parsers do not say (None): never flagged, their records unchanged
    assert providers.DEEPINFRA.parse_reply(chat_body()).reasoning_reported is None
    assert providers.OPENAI.parse_reply(responses_body()).reasoning_reported is None
    assert llm.REASONING_UNREPORTED not in llm.parse_response(chat_body(), DS_MODEL, "default", None, 1.0).flags


def test_the_anthropic_key_is_scrubbed_from_every_log_by_its_environment_name(monkeypatch):
    from harness import runner

    names = runner.key_names()
    assert names[:5] == ("DEEPINFRA_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "OPENAI_API_KEY", "HF_TOKEN")
    assert "ANTHROPIC_API_KEY" in names and {p.key_env for p in providers.REGISTRY.values()} <= set(names)
    assert len(names) == len(set(names))
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    assert runner.scrub_keys(f"a {FAKE_KEY} b") == "a [REDACTED] b"
    assert runner.scrub_all({"x": [f"key={FAKE_KEY}"]}) == {"x": ["key=[REDACTED]"]}


def test_a_cut_at_max_tokens_after_thinking_is_a_truncated_reply_within_the_bound():
    body = messages_body(text=None, stop="max_tokens", out=16000, thinking=16000)
    c = parsed(body)
    assert (c.finish_reason, c.content, c.problem) == ("length", "", None)
    assert not any(f.startswith(llm.BOUND_BROKEN) for f in c.flags)  # thinking <= output <= max_tokens
    ex = extract(c.content, c.finish_reason)
    assert (ex.ok, ex.kind, ex.truncated_reply) == (False, "empty_reply", True)
    cut = parsed(messages_body(text="```python\nx = 1\n", stop="max_tokens", out=16000, thinking=15000))
    assert cut.finish_reason == "length" and extract(cut.content, cut.finish_reason).kind == "truncated"
    assert parsed(messages_body(stop="model_context_window_exceeded")).finish_reason == "length"


def test_a_refusal_is_a_usable_empty_reply_never_retried(monkeypatch):
    body = {**messages_body(text=None, out=0, thinking=0), "content": [], "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": "frontier_llm", "explanation": "x"}}
    c = parsed(body)
    assert (c.finish_reason, c.content, c.problem, c.detail) == ("content_filter", "", None, None)
    assert c.cost_usd_list == pytest.approx(cost(fresh=5000))  # a billed category is priced from its usage
    ex = extract(c.content, c.finish_reason)
    assert (ex.ok, ex.kind) == (False, "empty_reply")  # a reply-stage failure of the unit
    fake = fake_api(monkeypatch, ("body", body))
    r, i = retry()
    assert i == 0 and len(fake.requests) == 1 and r.finish_reason == "content_filter"  # a resend usually refuses again


def test_missing_or_partial_usage_and_tiers():
    no_usage = {k: v for k, v in messages_body().items() if k != "usage"}
    c = parsed(no_usage)
    assert c.input_tokens == 0 and llm.USAGE_MISSING in c.flags and c.problem is None
    assert not diag.reasoning_reported(c.usage)
    # thinking tokens not reported: 0 in the count, and the usage says it was not reported
    r = parsed(messages_body(thinking=None))
    assert r.reasoning_tokens == 0 and not diag.reasoning_reported(r.usage) and r.output_tokens == 3000
    # nullable fields read as missing
    nulls = messages_body()
    nulls["usage"].update(cache_creation_input_tokens=None, cache_read_input_tokens=None, service_tier=None,
                          output_tokens_details=None)
    n = parsed(nulls)
    assert (n.input_tokens, n.cached_input_tokens, n.cache_write_tokens, n.served_tier) == (5000, 0, 0, None)
    assert not n.tier_mismatch and n.service_tier == "default"
    # a tier other than standard (never requested) is unpriced: priced at the dearest pinned tier and flagged
    pri = parsed(messages_body(tier="priority"))
    assert pri.served_tier == "priority" and pri.tier_mismatch and pri.service_tier == "default"
    assert any("served tier priority has no pinned price" in f for f in pri.flags)
    # another model string back is flagged
    other = parsed(messages_body(model="claude-haiku-5-5-x"))
    assert any("differs from requested" in f for f in other.flags)


@pytest.mark.parametrize("body,why", [
    ({**messages_body(), "stop_reason": None}, "no stop_reason"),
    ({k: v for k, v in messages_body().items() if k != "stop_reason"}, "no stop_reason"),
    ({**messages_body(), "content": None}, "no content blocks"),
    ({**messages_body(), "type": "completion"}, "not a message"),
    ({"type": "error", "error": {"type": "overloaded_error", "message": "x"}}, "error object"),
    ({}, "not a message"),
])
def test_an_unusable_200_is_a_bad_response(body, why):
    c = parsed(body)
    assert c.problem == "bad_response" and why in c.detail


@pytest.mark.parametrize("path,value", [
    (("content",), "text"), (("content",), [1, None, "x"]), (("content",), [{"type": "text", "text": None}]),
    (("usage",), "x"), (("usage", "input_tokens"), "lots"), (("usage", "output_tokens_details"), [1]),
    (("usage", "cache_read_input_tokens"), -5), (("stop_reason",), 7), (("model",), None),
    (("usage", "service_tier"), 3)])
def test_malformed_bodies_never_raise(path, value):
    body = messages_body()
    target = body
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    c = parsed(body)
    assert c.problem in (None, "bad_response")


def test_an_unexpected_stop_reason_is_kept_as_given():
    for stop in ("pause_turn", "tool_use", "stop_sequence"):  # none expected: no tools or stop sequences are sent
        c = parsed(messages_body(stop=stop))
        assert c.finish_reason == stop and c.problem is None
        assert extract(c.content, c.finish_reason).truncated_reply is False


def test_a_stored_reply_is_read_back_the_same():
    p = providers.CallParams(HAIKU, 16000, "medium", "default")
    stored = json.loads(json.dumps(llm.stored_response(0, messages_body(), 1.5, p, AN, None)))
    assert stored["call"]["provider"] == "anthropic"
    r = llm.result_from_stored(stored)
    assert (r.provider, r.model_returned, r.cost_usd_list, r.reasoning_effort) == (
        "anthropic", HAIKU, pytest.approx(cost(fresh=5000, out=3000)), "medium")


# errors ------------------------------------------------------------------------------------------------------------------
def err(code: int, etype: str, extra: dict | None = None) -> tuple:
    body = {"type": "error", "error": {"type": etype, "message": "m", **(extra or {})}, "request_id": "req_1"}
    return ("http", code, json.dumps(body))


SPEND_CAP = err(429, "rate_limit_error", {"details": {"error_code": "enforced_spend_limit_reached"}})


@pytest.mark.parametrize("action,kind,billed", [
    (err(400, "invalid_request_error"), "config", False), (err(401, "authentication_error"), "config", False),
    (err(402, "billing_error"), "config", False), (err(403, "permission_error"), "config", False),
    (SPEND_CAP, "config", False)])
def test_config_errors_and_the_spend_cap_stop_at_once_unbilled(monkeypatch, action, kind, billed):
    fake = fake_api(monkeypatch, action, ("body", messages_body()))
    hooks = Hooks()
    with pytest.raises(llm.LLMError) as e:
        retry(hooks=hooks)
    assert (e.value.kind, e.value.maybe_billed, e.value.exhausted) == (kind, billed, False)
    assert len(fake.requests) == 1 and hooks.events[-1][2:4] == (kind, billed)


@pytest.mark.parametrize("action,kind,billed", [
    (err(429, "rate_limit_error"), "rate_limited", False),  # a failed request is not charged
    (err(529, "overloaded_error"), "rate_limited", False),  # likewise; retried as a rate limit
    (err(500, "api_error"), "server", True), (err(504, "timeout_error"), "server", True)])  # possibly billed
def test_retried_errors_and_whether_they_may_be_billed(monkeypatch, action, kind, billed):
    fake = fake_api(monkeypatch, action, ("body", messages_body()))
    hooks = Hooks()
    r, i = retry(hooks=hooks)
    assert i == 1 and r.problem is None and len(fake.requests) == 2
    assert hooks.events[1] == ("error", 0, kind, billed, int(action[1]))


def test_exhausted_529s_end_unbilled_and_other_providers_keep_529_as_a_server_error(monkeypatch):
    fake_api(monkeypatch, default=err(529, "overloaded_error"))
    with pytest.raises(llm.LLMError) as e:
        retry()
    assert (e.value.kind, e.value.maybe_billed, e.value.exhausted, e.value.status) == ("rate_limited", False, True, 529)
    for prov, model in ((providers.DEEPINFRA, DS_MODEL), (providers.OPENAI, providers.GPT_SOL)):
        fake = fake_api(monkeypatch, err(529, "overloaded_error"), SPEND_CAP, ("http", 429, "busy"),
                        ("body", responses_body() if prov is providers.OPENAI else chat_body()))
        hooks = Hooks()
        retry(provider=prov, model=model, hooks=hooks)  # the spend-cap code means nothing to them: a rate limit
        assert [x[2:4] for x in hooks.events if x[0] == "error"] == [("server", True), ("rate_limited", False),
                                                                        ("rate_limited", False)]
        assert len(fake.requests) == 4


def test_an_error_body_echoing_the_key_is_scrubbed(monkeypatch):
    fake_api(monkeypatch, ("http", 401, json.dumps({"type": "error", "error": {"message": f"bad key {FAKE_KEY}"}})))
    with pytest.raises(llm.LLMError) as e:
        retry()
    assert FAKE_KEY not in str(e.value) and "[REDACTED]" in str(e.value)


def test_the_key_comes_from_anthropic_api_key(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"DEEPINFRA_API_KEY=other\nANTHROPIC_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    assert llm.api_key(env, AN) == FAKE_KEY
    with pytest.raises(llm.LLMError, match="ANTHROPIC_API_KEY is not set"):
        llm.api_key(tmp_path / "missing.env", AN)


# the existing providers are unchanged ------------------------------------------------------------------------------------
def test_the_existing_providers_requests_headers_and_replies_are_unchanged(monkeypatch):
    fake = fake_api(monkeypatch, ("body", chat_body()), ("body", responses_body()))
    llm.chat(MSG, DS_MODEL, max_tokens=16000, reasoning_effort="medium", key=FAKE_KEY)
    llm.chat(MSG, providers.GPT_SOL, max_tokens=16000, reasoning_effort="medium", service_tier="flex", key=FAKE_KEY,
             provider=providers.OPENAI)
    for q in fake.requests:
        assert q["unredirected"] == {"Authorization": f"Bearer {FAKE_KEY}"}
        assert q["headers"] == {"Content-type": "application/json"}
    assert llm_wire.wire_headers("chat_completions") == llm_wire.wire_headers("openai_responses") == {}
    # the parsers read the same fixtures as before (field by field)
    assert llm_wire.parse_chat_completions(chat_body(content="c", finish="length", cost=0.5, tier="flex")) == \
        llm_wire.Reply(content="c", reasoning="thinking", finish_reason="length", input_tokens=6000,
                       cached_input_tokens=2000, cache_write_tokens=0, output_tokens=900, reasoning_tokens=600,
                       served_tier="flex", returned_model=DS_MODEL, provider_cost=0.5, error=None,
                       usage=chat_body(cost=0.5)["usage"])
    assert llm_wire.parse_openai_responses(responses_body(text="t", status="incomplete", reason="max_output_tokens")) \
        == llm_wire.Reply(content="t", reasoning="", finish_reason="length", input_tokens=6000,
                          cached_input_tokens=1000, cache_write_tokens=2000, output_tokens=3000,
                          reasoning_tokens=2500, served_tier="flex", returned_model=providers.GPT_SOL,
                          provider_cost=None, error=None, usage=responses_body()["usage"])
    assert providers.DEEPINFRA.build_payload is llm_wire.chat_completions_payload
    assert providers.OPENAI.build_payload is llm_wire.openai_responses_payload
    assert llm.API_URL == "https://api.deepinfra.com/v1/openai/chat/completions"
    assert providers.OPENAI.url == "https://api.openai.com/v1/responses"


# the smoke suite -----------------------------------------------------------------------------------------------------------
def test_the_smoke_suite_runs_for_haiku_as_written(tmp_path, monkeypatch, capsys):
    """``--provider anthropic --model claude-haiku-5-5``: the calls at an effort the entry takes (no unset effort), no
    flex call (no flex price); every call recorded in costs.csv with its returned model."""
    smoke = llm_smoke.suite_calls("smoke", AN, HAIKU, None)
    assert [(c["name"], c["reasoning_effort"]) for c in smoke] == [("echo-low", "low"), ("proposal-high", "high")]
    effort = llm_smoke.suite_calls("effort", AN, HAIKU, None)
    assert [c["reasoning_effort"] for c in effort] == ["low", "low", "medium", "medium", "high", "high"]
    with pytest.raises(providers.ProviderError, match="no pinned price"):
        llm_smoke.suite_calls("smoke", AN, HAIKU, "flex")
    roots = llm_smoke.Roots(out=tmp_path / "out", raw=tmp_path / "raw", loops_raw=tmp_path / "loops",
                            costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    clean = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
    argv = ["--run-id", "haiku-smoke-t", "--provider", "anthropic", "--model", HAIKU]
    llm_smoke.main(argv + ["--dry-run"], roots=roots, git_state=lambda: dict(clean))
    assert "this batch's worst case $" in capsys.readouterr().out and not (tmp_path / "costs.csv").exists()
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    fake = fake_api(monkeypatch, default=("body", messages_body(text="OK")))
    llm_smoke.main(argv, roots=roots, git_state=lambda: dict(clean))
    assert len(fake.requests) == 2 and all(q["payload"]["model"] == HAIKU for q in fake.requests)
    assert [q["payload"]["output_config"] for q in fake.requests] == [{"effort": "low"}, {"effort": "high"}]
    rows = llm.csv_rows(tmp_path / "costs.csv")
    assert [(r["provider"], r["model_returned"], r["service_tier"], r["price_source_date"]) for r in rows] == \
           [("anthropic", HAIKU, "default", "2026-10-08")] * 2
    meta = records.read_json(tmp_path / "out" / "haiku-smoke-t" / "meta.json")
    assert meta["exit_reason"] == "completed" and meta["provider"] == "anthropic"
    assert [c["model_returned"] for c in meta["calls"]] == [HAIKU, HAIKU]
    assert not (tmp_path / "loops" / budget.PAID_LOCK).exists()
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []


def test_the_smoke_suite_runs_for_sonnet_as_written(tmp_path, monkeypatch, capsys):
    """``--provider anthropic --model claude-sonnet-5-5 --milestone M4`` (m4-sonnet-smoke-20261130): the suite comes
    from the registry unchanged (harness/llm_smoke.py needs no edit): echo-low (512 tokens) and proposal-high
    (12,000), no unset-effort echo (``efforts``) and no flex call (no flex price). Its dry-run worst case at M4 is
    about $0.14 now that Sonnet is pinned (it was about $0.28, $0.2791 as run, at twice max tokens while unpinned).
    Every call is recorded in costs.csv with its returned model, at Sonnet's price date."""
    smoke = llm_smoke.suite_calls("smoke", AN, SONNET, None)
    assert [(c["name"], c["reasoning_effort"], c["max_tokens"], c["service_tier"]) for c in smoke] == \
           [("echo-low", "low", 512, None), ("proposal-high", "high", 12000, None)]
    with pytest.raises(providers.ProviderError, match="no pinned price"):
        llm_smoke.suite_calls("smoke", AN, SONNET, "flex")
    worst = sum(llm.reply_bound_usd(SONNET, c["input_bound"], c["max_tokens"], AN) for c in smoke)
    assert worst == pytest.approx(sum(1.1 * (c["input_bound"] * 4.00 + c["max_tokens"] * 10.00) / 1e6
                                      for c in smoke))
    assert worst == pytest.approx(0.14, abs=0.01)
    roots = llm_smoke.Roots(out=tmp_path / "out", raw=tmp_path / "raw", loops_raw=tmp_path / "loops",
                            costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    clean = {"git_commit": "test", "git_dirty_tracked": False, "git_untracked_code": False}
    argv = ["--run-id", "sonnet-smoke-t", "--provider", "anthropic", "--model", SONNET, "--milestone", "M4"]
    llm_smoke.main(argv + ["--dry-run"], roots=roots, git_state=lambda: dict(clean))
    out = capsys.readouterr().out
    assert f"this batch's worst case ${worst:.4f}" in out and "M4 cap $" in out
    assert not (tmp_path / "costs.csv").exists()
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    fake = fake_api(monkeypatch, default=("body", messages_body(text="OK", model=SONNET)))
    llm_smoke.main(argv, roots=roots, git_state=lambda: dict(clean))
    assert len(fake.requests) == 2 and all(q["payload"]["model"] == SONNET for q in fake.requests)
    assert [q["payload"]["output_config"] for q in fake.requests] == [{"effort": "low"}, {"effort": "high"}]
    assert [q["payload"]["max_tokens"] for q in fake.requests] == [512, 12000]
    rows = llm.csv_rows(tmp_path / "costs.csv")
    assert [(r["provider"], r["milestone"], r["model_returned"], r["service_tier"], r["price_source_date"])
            for r in rows] == [("anthropic", "M4", SONNET, "default", "2026-11-30")] * 2
    meta = records.read_json(tmp_path / "out" / "sonnet-smoke-t" / "meta.json")
    assert meta["exit_reason"] == "completed" and meta["provider"] == "anthropic" and meta["milestone"] == "M4"
    assert meta["expected_returned_model"] == [SONNET]  # pinned on 2026-11-30
    assert [c["model_returned"] for c in meta["calls"]] == [SONNET, SONNET]
    assert not (tmp_path / "loops" / budget.PAID_LOCK).exists()
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []


def test_the_wire_format_counts_for_the_llm_science_hash_and_the_registry_is_infra():
    assert AN.build_payload.__module__ == AN.parse_reply.__module__ == "harness.llm_wire"
    assert "harness/llm_wire.py" in config.science_files("llm") and "harness/providers.py" in config.INFRA_FILES
    assert "harness/llm_wire.py" not in config.REDTEAM_FILES and "harness/providers.py" not in config.REDTEAM_FILES
    assert "harness/llm.py" not in config.REDTEAM_FILES and "harness/diag.py" not in config.REDTEAM_FILES
    assert not Path(llm_wire.__file__).read_text(encoding="utf-8").count(FAKE_KEY)
