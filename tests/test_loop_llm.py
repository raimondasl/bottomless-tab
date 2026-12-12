"""The paid proposer's client and providers (harness/llm.py, harness/providers.py, harness/proposer.LLMProposer;
design §7.1, §7.2, §9.1 item 9, §11).

``urlopen`` is faked everywhere (an autouse fixture refuses any real request): 429 retried unbilled; 408 and 5xx
retried and possibly billed; pre-send transport errors unbilled (and pausing for the network); post-send ones
possibly billed; other 4xx stop at once (soft stop); a 200 without usable choices, or whose body is not a JSON
object, is a bad response, stored and retried; malformed 200 bodies never raise; ``model_mismatch`` against the
pinned set, priced at the dearer model; a served tier without a pinned price priced at the dearest pinned tier; the
effort, tier and max-tokens mappings and the timeouts per provider; Responses-API replies in the documented shape,
priced with OpenAI's cache-write surcharge; the registry's exact entries against analysis/proposer_prices.json;
request.json's parameters; and the fake key in no file a paid loop or a paid runner session writes, in no captured
output and in no detach-style output.log of a runner process, including error paths through ``chat_with_retries``
and a 200 error object that echoes it. No key is ever read: tests pass FAKE_KEY.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import socket
import ssl
import subprocess
import sys
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

from bottomless.seeds import REPO_ROOT
from harness import budget, config, llm, providers, records, runner
from harness.evaluator import FakeSandboxEvaluator
from harness.proposer import LLMProposer, ProposeRequest, ProposerPaused, ProposerStopped
from loop_fakes import (DS_MODEL, DS_PROPOSER, FAKE_KEY, UNPINNED_OPENAI_MODEL, Crash, FakeAPI, FakeResp, LoopKit,
                        chat_body, config_dict, bypass_sandbox_gates, fixture_reply, key_echo_script, messages_body,
                        responses_body, roots, unpinned_openai_provider)

TESTS = Path(__file__).resolve().parent
REAL_COSTS = REPO_ROOT / "results" / "costs.csv"

OSS, SOL = providers.GPT_OSS, providers.GPT_SOL
DS41, MIMO, GLM, LUNA = providers.DEEPSEEK41, providers.MIMO, providers.GLM, providers.GPT_LUNA
MSG = [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried a real request")

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def fake_api(monkeypatch, *script, default=None) -> FakeAPI:
    fake = FakeAPI(script, default)
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    return fake


def spec(**over) -> config.ProposerSpec:
    return config.ProposerSpec.from_json({**DS_PROPOSER, **over})


class Hooks(llm.TryHooks):
    def __init__(self):
        self.events = []

    def before_try(self, i):
        self.events.append(("before", i))

    def on_body(self, i, body, seconds):
        self.events.append(("body", i))

    def on_result(self, i, r):
        self.events.append(("result", i, r.problem))

    def on_error(self, i, e):
        self.events.append(("error", i, e.kind, e.maybe_billed))

    def end_try(self, i):
        self.events.append(("end", i))


def retry(**kw):
    sleeps = kw.pop("sleeps", [])
    args = dict(max_tokens=100, key=FAKE_KEY, sleep=sleeps.append, uniform=lambda: 0.0)
    args.update(kw)
    return llm.chat_with_retries(MSG, args.pop("model", DS_MODEL), **args)


# the registry --------------------------------------------------------------------------------------------------------
def test_the_registry_holds_exactly_the_decided_entries_at_the_checked_prices():
    assert set(providers.REGISTRY) == {"deepinfra", "openai", "anthropic"}  # anthropic: tests/test_anthropic.py
    di, oa = providers.DEEPINFRA, providers.OPENAI
    # GLM-5.3-Flash added for the second-proposer diagnostic (decisions 2026-10-20, D4, D8; tests/test_diag.py checks
    # its price, sources and efforts)
    assert set(di.prices) == {(DS_MODEL, "default"), (DS_MODEL, "flex"), (OSS, "default"), (DS41, "default"),
                              (MIMO, "default"), (GLM, "default"), (providers.GLM_FLASH, "default")}
    assert set(oa.prices) == {(SOL, "default"), (SOL, "flex"), (LUNA, "default"), (LUNA, "flex")}
    assert (di.key_env, oa.key_env) == ("DEEPINFRA_API_KEY", "OPENAI_API_KEY")
    assert (di.api_style, oa.api_style) == ("chat_completions", "openai_responses")
    assert di.expected_returned_model == {DS_MODEL: frozenset({DS_MODEL}), OSS: None,  # results/llm-smoke/
                                          DS41: None, MIMO: None, GLM: frozenset({"zai-org/GLM-5.3"}),
                                          providers.GLM_FLASH: None}  # not pinned: smoke calls first (D9)
    assert oa.expected_returned_model == {SOL: frozenset({"gpt-6.1-sol"}),  # pinned 2026-10-08
                                          LUNA: frozenset({"gpt-6-luna"})}
    assert di.price_source_date == oa.price_source_date == "2026-10-04"
    table = json.loads((REPO_ROOT / "analysis" / "proposer_prices.json").read_text(encoding="utf-8"))
    rows = {(m["provider"], m["id"]): m for m in table["models"]}
    for (prov, model), name in (((di, DS_MODEL), "DeepInfra"), ((di, OSS), "DeepInfra"), ((oa, SOL), "OpenAI"),
                                ((oa, LUNA), "OpenAI")):
        m = rows[(name, model)]
        p = prov.price(model, "default")
        assert (p.input, p.cached, p.output) == (m["in"], m["cached"], m["out"]) and p.source_url == m["source"]
        if (model, "flex") in prov.prices:
            f = prov.price(model, "flex")
            assert (f.input, f.cached, f.output) == (m["tier"]["in"], m["tier"]["cached"], m["tier"]["out"])
    assert oa.price(SOL, "default").cache_write == 2.50 and oa.price(SOL, "flex").cache_write == 1.25
    assert di.price(OSS, "default").cached is None  # cached tokens billed at the input price
    assert di.timeout("default") == di.timeout("flex") == 600 and oa.timeout("flex") == 900 and oa.timeout(None) == 600
    # round 2 (checked 2026-10-07): DeepInfra at the undiscounted list prices, never the promotions (V4.1-Flash
    # $0.14 / $0.0042 / $0.42, GLM-5.3 $0.5625 / $0.125 / $2.50); luna's cache writes as on the page
    for prov, model, tier, want in ((di, DS41, "default", (0.20, 0.006, 0.60, None)),
                                    (di, MIMO, "default", (0.43, 0.0036, 0.87, None)),
                                    (di, GLM, "default", (0.90, 0.20, 4.00, None)),
                                    (oa, LUNA, "default", (0.10, 0.01, 0.50, 0.125)),
                                    (oa, LUNA, "flex", (0.05, 0.005, 0.25, 0.0625))):
        p = prov.price(model, tier)
        assert (p.input, p.cached, p.output, p.cache_write) == want and p.source_date == "2026-10-07"
        assert prov.price_date(model, tier) == "2026-10-07" and p.source_url.endswith(
            "/pricing" if prov is oa else model)
    assert di.price_date(DS_MODEL, "flex") == oa.price_date(SOL, None) == "2026-10-04"  # the provider's date
    assert di.tiers(DS41) == di.tiers(MIMO) == di.tiers(GLM) == ["default"] and oa.tiers(LUNA) == ["default", "flex"]
    assert di.reasoning_in_completion[DS41] is di.reasoning_in_completion[MIMO] is None
    assert di.reasoning_in_completion[GLM] is oa.reasoning_in_completion[LUNA] is True  # pinned 2026-10-08
    assert oa.reasoning_in_completion[SOL] is True  # pinned 2026-10-08 (the researcher's decision)
    for model, prov_name, tier, effort in ((DS41, "deepinfra", "default", "high"), (MIMO, "deepinfra", "default", None)):
        with pytest.raises(providers.ProviderError, match="not pinned"):  # no paid loop until smoke calls pin them
            providers.check_paid(spec(provider=prov_name, model=model, tier=tier, reasoning_effort=effort, label="r2"))
    for model, prov, tier, effort in ((GLM, di, "default", "high"), (LUNA, oa, "flex", "medium"),
                                      (SOL, oa, "flex", "medium")):
        assert providers.check_paid(spec(provider=prov.name, model=model, tier=tier, reasoning_effort=effort,
                                         label="r2")) is prov


def test_luna_and_glm_are_pinned_to_exactly_the_strings_their_smoke_calls_returned():
    """The pins of 2026-10-08 (results/decisions.md): gpt-6-luna from results/llm-smoke/luna-smoke-20261008 (returned
    "gpt-6-luna"; its proposal call reasoned 1,627 of 1,948 output tokens, more than twice its visible output), and
    zai-org/GLM-5.3 from results/llm-smoke/glm-smoke-20261008 (returned "zai-org/GLM-5.3"), its token convention by
    the researcher's decision from the billing match. Exactly these strings and conventions; with gpt-6.1-sol (the
    next test) and DeepSeek-V4-Flash-0731 (M0) the only pinned entries: gpt-oss-120b, DeepSeek-V4.1-Flash and
    MiMo-V2.6-Pro stay unpinned."""
    di, oa = providers.DEEPINFRA, providers.OPENAI
    assert (providers.GPT_LUNA, providers.GLM) == ("gpt-6-luna", "zai-org/GLM-5.3")
    assert oa.expected_returned_model["gpt-6-luna"] == frozenset({"gpt-6-luna"})
    assert di.expected_returned_model["zai-org/GLM-5.3"] == frozenset({"zai-org/GLM-5.3"})
    assert oa.reasoning_in_completion["gpt-6-luna"] is True and di.reasoning_in_completion["zai-org/GLM-5.3"] is True
    pinned = {(p.name, m) for p in (di, oa) for m, s in p.expected_returned_model.items() if s is not None}
    verified = {(p.name, m) for p in (di, oa) for m, v in p.reasoning_in_completion.items() if v is True}
    assert pinned == verified == {("deepinfra", DS_MODEL), ("deepinfra", "zai-org/GLM-5.3"), ("openai", "gpt-6-luna"),
                                  ("openai", "gpt-6.1-sol")}
    # the committed proposers' settings pass, and the pinned set is what the loop accepts back
    luna = spec(provider="openai", model="gpt-6-luna", tier="flex", reasoning_effort="medium", label="luna-flex")
    glm = spec(model="zai-org/GLM-5.3", reasoning_effort="high", label="glm")
    assert providers.check_paid(luna) is oa and providers.check_paid(glm) is di
    assert providers.expected_models(luna) == frozenset({"gpt-6-luna"})
    assert providers.expected_models(glm) == frozenset({"zai-org/GLM-5.3"})
    # a snapshot or variant name is not accepted, and a spec that names one contradicts the registry
    for s, other in ((luna, "gpt-6-luna-2026-10-01"), (glm, "zai-org/GLM-5.3-FP8")):
        with pytest.raises(providers.ProviderError, match="differs from the registry"):
            providers.expected_models(replace(s, expected_returned_model=(other,)))
    r = llm.parse_response(responses_body(model="gpt-6-luna-2026-10-01"), "gpt-6-luna", "flex", "medium", 1.0,
                           16000, oa, expected_models=providers.expected_models(luna))
    assert r.problem == "model_mismatch"
    ok = llm.parse_response(chat_body(model="zai-org/GLM-5.3"), "zai-org/GLM-5.3", "default", "high", 1.0, 16000,
                            di, expected_models=providers.expected_models(glm))
    assert ok.problem is None and ok.model_returned == "zai-org/GLM-5.3"


def test_sol_is_pinned_to_exactly_the_string_its_smoke_call_returned_and_the_documented_convention():
    """The pin of 2026-10-08 (the researcher's decision): gpt-6.1-sol on openai returns exactly "gpt-6.1-sol" (the
    proposal-high call of results/llm-smoke/sol-smoke-20261008c, its one completed smoke call), and its output tokens
    include its reasoning tokens (``reasoning_in_completion`` True) from OpenAI's reasoning guide
    (https://developers.openai.com/api/docs/guides/reasoning, read 2026-10-08), the convention gpt-6-luna's smoke met
    on the same Responses API and parser. Its smoke alone did not meet the 2x test (1,034 of 1,930 output tokens
    reasoned)."""
    oa = providers.OPENAI
    assert providers.GPT_SOL == "gpt-6.1-sol" and providers.get("openai") is oa
    assert oa.expected_returned_model["gpt-6.1-sol"] == frozenset({"gpt-6.1-sol"})
    assert oa.reasoning_in_completion["gpt-6.1-sol"] is True
    # the same wire format as luna: the Responses API and its parser (whose usage reading is in the llm science hash)
    assert (oa.api_style, oa.parse_reply, oa.build_payload) == ("openai_responses", providers.parse_openai_responses,
                                                                providers.openai_responses_payload)
    # the smoke record the string comes from: its proposal-high call returned it
    smoke = (REPO_ROOT / "results" / "llm-smoke" / "sol-smoke-20261008c" / "summary.md").read_text(encoding="utf-8")
    assert "| proposal-high | flex / flex | high | yes | `gpt-6.1-sol` | 236 | 0 | 1930 | 1034 |" in smoke
    assert "Returned model strings: `gpt-6.1-sol`." in smoke
    # the frontier pilot's committed settings pass, and exactly that string is accepted back
    sol = spec(provider="openai", model="gpt-6.1-sol", tier="flex", reasoning_effort="medium", label="sol-flex")
    assert providers.check_paid(sol) is oa and providers.expected_models(sol) == frozenset({"gpt-6.1-sol"})
    with pytest.raises(providers.ProviderError, match="differs from the registry"):
        providers.expected_models(replace(sol, expected_returned_model=("gpt-6.1-sol-2026-09-30",)))
    snap = llm.parse_response(responses_body(model="gpt-6.1-sol-2026-09-30"), SOL, "flex", "medium", 1.0, 16000, oa,
                              expected_models=providers.expected_models(sol))
    assert snap.problem == "model_mismatch"
    ok = llm.parse_response(responses_body(model="gpt-6.1-sol"), SOL, "flex", "medium", 1.0, 16000, oa,
                            expected_models=providers.expected_models(sol))
    assert ok.problem is None and ok.model_returned == "gpt-6.1-sol" and not ok.flags


def test_a_paid_loop_refuses_unpinned_unpriced_or_contradicting_entries():
    assert providers.check_paid(spec()) is providers.DEEPINFRA
    assert providers.check_paid(spec(tier="flex", label="ds-flex")) is providers.DEEPINFRA
    assert providers.expected_models(spec(expected_returned_model=[DS_MODEL])) == frozenset({DS_MODEL})
    for bad, match in ((spec(model=OSS, label="oss"), "not pinned"),
                       (spec(tier="priority"), "no pinned price"), (spec(provider="together"), "unknown provider"),
                       (spec(model="other/model"), "no pinned price"),
                       (spec(expected_returned_model=["deepseek"]), "differs from the registry")):
        with pytest.raises(providers.ProviderError, match=match):
            providers.check_paid(bad)
    # OpenAI registers no unpinned model since gpt-6.1-sol's pin (2026-10-08): the test-local copy's stand-in
    with pytest.raises(providers.ProviderError, match="not pinned"):
        providers.check_paid(spec(provider="openai", model=UNPINNED_OPENAI_MODEL, tier="flex", label="stand-in"),
                             unpinned_openai_provider())
    with pytest.raises(providers.ProviderError, match="not pinned"):
        LLMProposer(spec(model=OSS, label="oss"), _StubBudget(), FAKE_KEY)
    with pytest.raises(ValueError):
        LLMProposer(spec(), None, FAKE_KEY)
    with pytest.raises(ValueError):
        LLMProposer(spec(), _StubBudget(), "")


# requests per provider -----------------------------------------------------------------------------------------------
def test_effort_tier_and_max_tokens_map_per_provider(monkeypatch):
    fake = fake_api(monkeypatch, ("body", chat_body(tier="flex")), ("body", chat_body()),
                    ("body", responses_body(tier="flex")), ("body", responses_body(tier="default")),
                    ("body", chat_body(model=OSS)))
    llm.chat(MSG, DS_MODEL, max_tokens=16000, reasoning_effort="medium", service_tier="flex", key=FAKE_KEY)
    llm.chat(MSG, DS_MODEL, max_tokens=16000, reasoning_effort="medium", service_tier="default", key=FAKE_KEY)
    llm.chat(MSG, SOL, max_tokens=16000, reasoning_effort="medium", service_tier="flex", key=FAKE_KEY,
             provider=providers.OPENAI)
    llm.chat(MSG, SOL, max_tokens=8000, reasoning_effort=None, service_tier=None, key=FAKE_KEY,
             provider=providers.OPENAI)
    llm.chat(MSG, OSS, max_tokens=16000, reasoning_effort="medium", service_tier="default", key=FAKE_KEY)
    r = fake.requests
    assert r[0]["url"] == "https://api.deepinfra.com/v1/openai/chat/completions" == llm.API_URL
    assert r[0]["payload"] == {"model": DS_MODEL, "messages": MSG, "max_tokens": 16000, "reasoning_effort": "medium",
                               "service_tier": "flex"} and r[0]["timeout"] == 600
    assert "service_tier" not in r[1]["payload"]  # the default tier as the smoke calls verified it: omitted
    assert r[2]["url"] == "https://api.openai.com/v1/responses" and r[2]["timeout"] == 900  # Flex: 15 minutes
    assert r[2]["payload"] == {"model": SOL, "input": MSG, "max_output_tokens": 16000,
                               "reasoning": {"effort": "medium"}, "service_tier": "flex", "store": False}
    assert r[3]["payload"] == {"model": SOL, "input": MSG, "max_output_tokens": 8000, "service_tier": "default",
                               "store": False} and r[3]["timeout"] == 600
    assert r[4]["payload"]["model"] == OSS and r[4]["payload"]["max_tokens"] == 16000
    for req in r:  # the key goes only to the provider's URL, never to a redirect target
        assert req["auth"] == f"Bearer {FAKE_KEY}" and "Authorization" not in req["headers"]


# sha256 (first 16 hex digits) of the request body each existing entry sends, for every effort it was sent with, at
# max_tokens 16,000 and MSG: computed from harness/llm_wire.py at d1c3816 (origin/main before round 2), loaded on its
# own; round 2 left llm_wire.py unchanged, so these bytes (and the llm science hash) are the same
WIRE_BODIES = {
    (DS_MODEL, "default", None): "8ad739b7b619a3a1", (DS_MODEL, "default", "low"): "288280e08b133f60",
    (DS_MODEL, "default", "medium"): "d70f50849fd4c8e8", (DS_MODEL, "default", "high"): "3495098a98b2d75c",
    (DS_MODEL, "flex", None): "7cf8bb5e2cb88efc", (DS_MODEL, "flex", "low"): "3f4d25a7b7a59714",
    (DS_MODEL, "flex", "medium"): "b7cd139c9fe9b229", (DS_MODEL, "flex", "high"): "2651ce2be7164596",
    (OSS, "default", None): "8d192bebc0e4cf12", (OSS, "default", "low"): "78e5b3d79c5536cb",
    (OSS, "default", "medium"): "728fddee4d1b7ed5", (OSS, "default", "high"): "807b2027e4909593",
    (SOL, "default", None): "af3298eacb88bd19", (SOL, "default", "low"): "362d8bff3ce79c7e",
    (SOL, "default", "medium"): "c4fa0fe5cfa810a7", (SOL, "default", "high"): "50f4688eeef2453d",
    (SOL, "flex", None): "dedcf46e2afc707c", (SOL, "flex", "low"): "e9ca977c8ae861f4",
    (SOL, "flex", "medium"): "f57ea0476973e0fd", (SOL, "flex", "high"): "5e35ca67197c5000"}


def wire_bytes(monkeypatch, model: str, tier: str, effort, provider) -> bytes:
    """The bytes ``chat_with_retries`` sends for one request (urlopen captured)."""
    sent = []

    def capture(req, timeout=None):
        sent.append(req.data)
        body = responses_body(model=model, tier=tier) if provider is providers.OPENAI else chat_body(model=model)
        return FakeResp(json.dumps(body).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", capture)
    retry(model=model, max_tokens=16000, reasoning_effort=effort, service_tier=tier, provider=provider)
    assert len(sent) == 1
    return sent[0]


def test_existing_entries_send_byte_identical_bodies_and_an_integer_effort_passes_through(monkeypatch, tmp_path):
    """Round 2 left llm_wire.py unchanged, and llm.py's effort check refuses before a body is built (no existing
    entry has an allow-list): every existing entry's body, for every effort it is sent with, is byte-for-byte the one
    before. An integer effort (DeepSeek-V4.1-Flash's documented 1-100) goes
    into the body as a JSON integer, is recorded as given, and reaches costs.csv as its string form."""
    entries = [(m, t) for (m, t) in providers.DEEPINFRA.prices if m in (DS_MODEL, OSS)]
    assert sorted(entries + [(SOL, "default"), (SOL, "flex")]) == sorted({k[:2] for k in WIRE_BODIES})
    for (model, tier, effort), want in WIRE_BODIES.items():
        prov = providers.OPENAI if model == SOL else providers.DEEPINFRA
        got = wire_bytes(monkeypatch, model, tier, effort, prov)
        assert hashlib.sha256(got).hexdigest()[:16] == want, (model, tier, effort, got)
    # round 2's settings on the wire
    body = json.loads(wire_bytes(monkeypatch, DS41, "default", 100, providers.DEEPINFRA))
    assert body == {"model": DS41, "messages": MSG, "max_tokens": 16000, "reasoning_effort": 100}
    assert type(body["reasoning_effort"]) is int
    assert wire_bytes(monkeypatch, DS41, "default", 100, providers.DEEPINFRA).endswith(b'"reasoning_effort": 100}')
    for model in (DS41, GLM):
        assert json.loads(wire_bytes(monkeypatch, model, "default", "high", providers.DEEPINFRA)) == {
            "model": model, "messages": MSG, "max_tokens": 16000, "reasoning_effort": "high"}
    assert json.loads(wire_bytes(monkeypatch, MIMO, "default", None, providers.DEEPINFRA)) == {
        "model": MIMO, "messages": MSG, "max_tokens": 16000}  # no effort sent: the model's default thinking
    assert json.loads(wire_bytes(monkeypatch, LUNA, "flex", "medium", providers.OPENAI)) == {
        "model": LUNA, "input": MSG, "max_output_tokens": 16000, "service_tier": "flex", "store": False,
        "reasoning": {"effort": "medium"}}
    # recorded as given: the result, the stored response read back, and costs.csv
    r = llm.parse_response(chat_body(model=DS41), DS41, "default", 100, 1.0, 16000)
    assert r.reasoning_effort == 100
    stored = json.loads(json.dumps(llm.stored_response(0, chat_body(model=DS41), 1.0,
                                                       providers.CallParams(DS41, 16000, 100, "default"),
                                                       providers.DEEPINFRA, None)))
    assert llm.result_from_stored(stored).reasoning_effort == 100
    row = llm.log_batch([r], "t", "M1", "proposer-diagnostic", path=tmp_path / "costs.csv")
    got = llm.csv_rows(tmp_path / "costs.csv")[0]
    assert row["reasoning_effort"] == 100 and got["reasoning_effort"] == "100"
    assert got["price_source_date"] == "2026-10-07" and got["model_requested"] == DS41


def test_chat_refuses_an_unpriced_model_before_any_request(monkeypatch):
    fake = fake_api(monkeypatch)
    with pytest.raises(llm.LLMError, match="no pinned price"):
        llm.chat(MSG, "other/model", key=FAKE_KEY)
    with pytest.raises(llm.LLMError, match="no pinned price"):
        retry(model=OSS, service_tier="flex")
    assert fake.requests == []


def test_glm_is_refused_an_effort_it_would_run_at_max_before_any_request(monkeypatch):
    """R2-RULE-1: GLM-5.3 runs any effort but low, high and max, and no effort, at max (its DeepInfra page), so such a
    call would be recorded at an effort it did not run at. ``chat``, ``chat_with_retries`` and ``check_paid`` refuse
    it before anything is sent; the smoke suites leave those calls out; every other DeepInfra and OpenAI entry takes
    any effort (Haiku 5.5's, on the anthropic entry, are tests/test_anthropic.py's)."""
    from harness import llm_smoke

    fake = fake_api(monkeypatch, default=("body", chat_body(model=GLM)))
    for effort in ("medium", None, "xhigh", 100):
        with pytest.raises(llm.LLMError, match="does not take reasoning_effort") as e:
            retry(model=GLM, reasoning_effort=effort)
        assert e.value.kind == "config"
        with pytest.raises(llm.LLMError, match="does not take reasoning_effort"):
            llm.chat(MSG, GLM, reasoning_effort=effort, key=FAKE_KEY)
        with pytest.raises(providers.ProviderError, match="does not take reasoning_effort"):
            providers.check_paid(spec(model=GLM, reasoning_effort=effort, label="glm"))
    assert fake.requests == []
    for effort in ("low", "high", "max"):
        retry(model=GLM, reasoning_effort=effort)
    assert [q["payload"]["reasoning_effort"] for q in fake.requests] == ["low", "high", "max"]
    assert providers.DEEPINFRA.efforts == {GLM: frozenset({"low", "high", "max"}),  # GLM-5.3-Flash's as GLM-5.3's
                                           providers.GLM_FLASH: frozenset({"low", "high", "max"})}
    assert providers.OPENAI.efforts == {}
    for prov in (providers.DEEPINFRA, providers.OPENAI):
        for model in {m for m, _ in prov.prices} - {GLM, providers.GLM_FLASH}:
            for effort in (None, "low", "medium", "high", 100):
                prov.check_effort(model, effort)
    for effort in ("medium", None, "xhigh", 100):  # GLM-5.3-Flash: the same three (its model card, 2026-10-19)
        with pytest.raises(providers.ProviderError, match="does not take reasoning_effort"):
            providers.DEEPINFRA.check_effort(providers.GLM_FLASH, effort)
    smoke = llm_smoke.suite_calls("smoke", providers.DEEPINFRA, GLM, None)
    assert [c["name"] for c in smoke] == ["echo-low", "proposal-high"]  # no flex price for GLM either
    effort = llm_smoke.suite_calls("effort", providers.DEEPINFRA, GLM, None)
    assert {c["reasoning_effort"] for c in effort} == {"low", "high"} and len(effort) == 4
    assert len(llm_smoke.suite_calls("effort", providers.DEEPINFRA, DS41, None)) == 8


def test_a_reply_that_returns_a_dearer_registered_model_stays_within_the_per_call_guard():
    """BRK-1: a reply whose returned model is another model the provider prices is recorded at the dearer of the two,
    so the per-call bound (``llm.reply_bound_usd``) is the dearest model a reply could be recorded at, each at its
    dearest tier and at twice max tokens unless its token convention is verified. Before round 2 no registered
    redirect was dearer than the requested model; GLM-5.3 (DeepInfra) and gpt-6.1-sol (OpenAI, beside luna) are.
    Both token conventions are pinned (2026-10-08), so each bound is at max tokens, still the dearest on its provider.
    A model whose convention is not verified is held at twice max tokens: the test-local OpenAI copy's unpinned
    stand-in, priced as gpt-6.1-sol."""
    n = 6000 + budget.TEMPLATE_TOKENS
    glm = (n * 0.90 + 16000 * 4.00) / 1e6
    for model in (DS_MODEL, OSS, DS41, MIMO, GLM):
        assert llm.reply_bound_usd(model, n, 16000, providers.DEEPINFRA) == pytest.approx(glm)
    sol = (n * 2.50 + 16000 * 10.00) / 1e6
    assert llm.reply_bound_usd(LUNA, n, 16000, providers.OPENAI) == pytest.approx(sol)
    assert llm.reply_bound_usd(SOL, n, 16000, providers.OPENAI) == pytest.approx(sol)
    stand_in = unpinned_openai_provider()  # an unverified convention beside them: twice max tokens
    sol2x = (n * 2.50 + 2 * 16000 * 10.00) / 1e6
    for model in (LUNA, SOL, UNPINNED_OPENAI_MODEL):
        assert llm.reply_bound_usd(model, n, 16000, stand_in) == pytest.approx(sol2x)
    for model, prov, body in (
            (DS41, providers.DEEPINFRA, chat_body(model=GLM, prompt=6000, completion=16000, reasoning=15000)),
            (DS_MODEL, providers.DEEPINFRA, chat_body(model=GLM, prompt=6000, completion=16000, reasoning=15000)),
            (LUNA, providers.OPENAI, responses_body(model=SOL, tier="default", inp=6000, out=16000, reasoning=15000))):
        tier = "flex" if prov is providers.OPENAI else "default"
        r = llm.parse_response(body, model, tier, "medium", 1.0, 16000, prov)
        assert any("differs from requested" in f for f in r.flags)
        own = llm.worst_case_usd(model, 1, n, 16000 * (1 if prov.reasoning_in_completion.get(model) else 2), prov)
        assert own < r.cost_usd_list <= llm.reply_bound_usd(model, n, 16000, prov), model
    # reasoning tokens up to completion tokens keep the bound (B4), so the bound at GLM-5.3's pinned convention holds
    # such a reply; one that breaks it is flagged and priced on both (the token-convention test below)
    broken = llm.parse_response(chat_body(model=GLM, prompt=6000, completion=16000, reasoning=16000), DS41,
                                "default", "high", 1.0, 16000)
    assert broken.cost_usd_list <= llm.reply_bound_usd(DS41, n, 16000)


# replies -------------------------------------------------------------------------------------------------------------
def test_responses_api_replies_are_parsed_and_priced_with_the_cache_write_surcharge():
    text = "SUMMARY: forest\n```python\ndef fit(X, y, seed):\n    return 1\n```\n"
    r = llm.parse_response(responses_body(text=text), SOL, "flex", "medium", 2.0, 16000, providers.OPENAI)
    assert (r.content, r.finish_reason, r.problem) == (text, "stop", None)
    assert (r.service_tier, r.model_returned) == ("flex", SOL)
    assert (r.input_tokens, r.cached_input_tokens, r.cache_write_tokens, r.output_tokens, r.reasoning_tokens) == \
        (6000, 1000, 2000, 3000, 2500)
    assert r.cost_usd_list == pytest.approx((3000 * 1.00 + 1000 * 0.05 + 2000 * 1.25 + 3000 * 5.00) / 1e6)
    assert r.flags == [] and r.provider == "openai"
    cut = llm.parse_response(responses_body(text=None, status="incomplete", reason="max_output_tokens"), SOL, "flex",
                             "medium", 1.0, 16000, providers.OPENAI)
    assert (cut.finish_reason, cut.problem, cut.content) == ("length", None, "")  # a proposal failure, not an API one
    served = llm.parse_response(responses_body(tier="default"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
    assert served.service_tier == "default" and any("differs from requested" in f for f in served.flags)
    failed = dict(responses_body(), status="failed", error={"code": "server_error", "message": "x"})
    assert llm.parse_response(failed, SOL, "flex", None, 1.0, 100, providers.OPENAI).problem == "bad_response"
    empty = responses_body(text=None)
    assert llm.parse_response(empty, SOL, "flex", None, 1.0, 100, providers.OPENAI).problem == "bad_response"
    snap = llm.parse_response(responses_body(model="gpt-6.1-sol-2026-09-30"), SOL, "flex", None, 1.0, 100,
                              providers.OPENAI, frozenset({SOL}))
    assert snap.problem == "model_mismatch" and snap.cost_usd_list > 0  # not used, still priced


@pytest.mark.parametrize("body", [
    {"model": DS_MODEL, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 0}},
    {"model": DS_MODEL, "error": {"message": "upstream failed"}, "choices": [{"message": {"content": "x"}}]},
    chat_body(finish="error"), {"model": DS_MODEL}, {"choices": [{"finish_reason": "stop"}]},
    ["a", "list"], "a string", 42, None,
], ids=["no-choices", "error-object", "finish-error", "nothing", "no-message", "list", "string", "number", "null"])
def test_a_200_without_usable_choices_is_a_bad_response(body):
    r = llm.parse_response(body, DS_MODEL, None, "medium", 1.0, 100)
    assert r.problem == "bad_response" and r.detail


def test_a_200_body_that_is_not_a_json_object_is_stored_and_retried(monkeypatch):
    """F8: an unusable 200 is a bad response (§7.2): its body reaches on_body (stored before parsing, §8.3) and the
    ledger prices it at the worst case (no usage); it is never a transport error with nothing stored."""
    fake_api(monkeypatch, ("body", ["not", "an", "object"]), ("body", chat_body()))
    h = Hooks()
    r, i = retry(hooks=h)
    assert i == 1 and h.events[:4] == [("before", 0), ("body", 0), ("result", 0, "bad_response"), ("end", 0)]
    bad = llm.parse_response(["not", "an", "object"], DS_MODEL, None, "medium", 1.0, 100)
    assert "not a JSON object" in bad.detail and llm.USAGE_MISSING in bad.flags


def _bad(body: dict, path: tuple, value):
    *head, last = path
    d = body
    for k in head:
        d = d[k]
    d[last] = value
    return body


@pytest.mark.parametrize("path,value", [
    (("usage", "completion_tokens_details"), "n/a"), (("usage", "prompt_tokens_details"), [1]),
    (("usage",), "x"), (("choices",), "x"), (("service_tier",), {"tier": "flex"}),
    (("usage", "estimated_cost"), "abc"), (("usage", "prompt_tokens"), {"n": 1}),
    (("choices", 0, "message", "content"), [{"type": "text"}]), (("usage", "completion_tokens"), -5),
])
def test_malformed_chat_bodies_never_raise(path, value, monkeypatch):
    """B3-04: a field of the wrong type reads as missing; nothing escapes between storing a body and recording it."""
    body = _bad(chat_body(content="SUMMARY: x"), path, value)
    r = llm.parse_response(body, DS_MODEL, "default", "medium", 1.0, 16000)
    assert r.output_tokens >= 0 and r.problem in (None, "bad_response")
    fake_api(monkeypatch, ("body", body), ("body", chat_body()))
    h = Hooks()
    retry(hooks=h)
    assert ("body", 0) in h.events and any(e[0] == "result" and e[1] == 0 for e in h.events)


@pytest.mark.parametrize("path,value", [
    (("incomplete_details",), "x"), (("output",), 5), (("output", 1, "content"), 3), (("output", 0, "summary"), 7),
    (("usage", "input_tokens_details"), "n/a"), (("usage", "output_tokens_details"), [2]),
    (("service_tier",), ["flex"]),
])
def test_malformed_responses_bodies_never_raise(path, value):
    body = _bad(responses_body(), path, value)
    r = llm.parse_response(body, SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
    assert r.problem in (None, "bad_response") and r.cost_usd_list >= 0


def test_an_unpinned_served_tier_and_a_mismatched_model_are_priced_at_the_dearer_rates():
    """Integrity F10: a served tier without a pinned price is priced at the model's dearest pinned tier, never at a
    cheaper one, and flagged; a mismatched model this provider prices costs the dearer of the two."""
    ds = llm.parse_response(chat_body(tier="priority"), DS_MODEL, "flex", "medium", 1.0, 16000)
    assert ds.service_tier == "default" and any("no pinned price" in f for f in ds.flags)
    assert ds.cost_usd_list == pytest.approx(llm.cost_usd(DS_MODEL, "default", 6000, 2000, 900))
    sol = llm.parse_response(responses_body(tier="scale"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
    assert sol.service_tier == "default" and sol.cost_usd_list == pytest.approx(
        llm.cost_usd(SOL, "default", 6000, 1000, 3000, providers.OPENAI, 2000))
    mm = llm.parse_response(chat_body(model=DS_MODEL), OSS, "default", "medium", 1.0, 16000,
                            expected_models=frozenset({OSS}))
    assert mm.problem == "model_mismatch"
    assert llm.cost_usd(DS_MODEL, "default", 6000, 2000, 900) > llm.cost_usd(OSS, "default", 6000, 2000, 900)
    assert mm.cost_usd_list == pytest.approx(llm.cost_usd(DS_MODEL, "default", 6000, 2000, 900))
    unknown = llm.parse_response(chat_body(model="other/model"), DS_MODEL, "default", "medium", 1.0, 16000)
    assert unknown.cost_usd_list == pytest.approx(llm.cost_usd(DS_MODEL, "default", 6000, 2000, 900))


# retries -------------------------------------------------------------------------------------------------------------
def test_429_is_retried_unbilled_with_exponential_backoff(monkeypatch):
    fake = fake_api(monkeypatch, ("http", 429, "slow down"), ("http", 429, "slow down"), ("body", chat_body()))
    h, sleeps = Hooks(), []
    r, i = retry(hooks=h, sleeps=sleeps, first_try=3)
    assert (i, r.problem, len(fake.requests), sleeps) == (5, None, 3, [5.0, 10.0])
    assert h.events == [("before", 3), ("error", 3, "rate_limited", False), ("end", 3),
                        ("before", 4), ("error", 4, "rate_limited", False), ("end", 4),
                        ("before", 5), ("body", 5), ("result", 5, None), ("end", 5)]


@pytest.mark.parametrize("code", [408, 500, 502, 503, 504])
def test_408_and_5xx_are_retried_and_possibly_billed(monkeypatch, code):
    fake_api(monkeypatch, ("http", code, "busy"), ("body", chat_body()))
    h = Hooks()
    r, i = retry(hooks=h)
    assert i == 1 and ("error", 0, "server", True) in h.events


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404, 422])
def test_other_4xx_stop_at_once_unbilled(monkeypatch, code):
    fake = fake_api(monkeypatch, ("http", code, f"bad request {FAKE_KEY}"), ("body", chat_body()))
    h = Hooks()
    with pytest.raises(llm.LLMError) as e:
        retry(hooks=h)
    assert e.value.kind == "config" and not e.value.maybe_billed and e.value.status == code
    assert len(fake.requests) == 1 and FAKE_KEY not in str(e.value) and h.events[-1] == ("end", 0)


PRE_SEND = [urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
            urllib.error.URLError(ConnectionRefusedError(10061, "refused")),
            urllib.error.URLError(ssl.SSLError(1, "handshake failure")),
            urllib.error.URLError(OSError(errno.ENETUNREACH, "network is unreachable"))]


@pytest.mark.parametrize("exc", PRE_SEND, ids=["dns", "refused", "tls", "unreachable"])
def test_pre_send_errors_are_unbilled_and_end_as_network_down(monkeypatch, exc):
    fake = fake_api(monkeypatch, default=("raise", exc))
    h, sleeps = Hooks(), []
    with pytest.raises(llm.LLMError) as e:
        retry(hooks=h, sleeps=sleeps)
    assert e.value.kind == "network_down" and e.value.exhausted and not e.value.maybe_billed
    assert len(fake.requests) == 6 and sleeps == [5.0, 10.0, 20.0, 40.0, 80.0]
    assert all(ev[2:] == ("network_down", False) for ev in h.events if ev[0] == "error")


@pytest.mark.parametrize("exc", [TimeoutError("The read operation timed out"),
                                 http.client.RemoteDisconnected("Remote end closed connection"),
                                 ConnectionResetError(10054, "reset by peer"), http.client.IncompleteRead(b"{"),
                                 urllib.error.URLError("reset"), urllib.error.URLError(TimeoutError("timed out")),
                                 ValueError("not json"), RecursionError("a deeply nested body")],
                         ids=["read-timeout", "disconnected", "reset", "incomplete", "urlerror-text",
                              "urlerror-timeout", "bad-json", "too-deep"])
def test_post_send_errors_are_possibly_billed(monkeypatch, exc):
    fake_api(monkeypatch, ("raise", exc), ("body", chat_body()))
    h = Hooks()
    r, i = retry(hooks=h)
    assert i == 1 and ("error", 0, "transport", True) in h.events


def test_bad_responses_are_retried_as_new_tries(monkeypatch):
    fake_api(monkeypatch, ("body", {"model": DS_MODEL, "choices": []}), ("body", chat_body()))
    h = Hooks()
    r, i = retry(hooks=h)
    assert i == 1 and ("result", 0, "bad_response") in h.events and ("body", 0) in h.events


def test_exhausted_retries_raise_the_last_error_and_the_backoff_has_a_cap(monkeypatch):
    fake = fake_api(monkeypatch, default=("http", 503, "down"))
    with pytest.raises(llm.LLMError) as e:
        retry()
    assert e.value.exhausted and e.value.kind == "server" and e.value.maybe_billed and len(fake.requests) == 6
    pol = providers.RetryPolicy()
    assert [pol.delay(n, 0.0) for n in range(7)] == [5, 10, 20, 40, 80, 120, 120]
    assert pol.delay(0, 0.999) == pytest.approx(2.5, abs=0.01) and pol.max_tries == 6


def test_a_model_mismatch_is_returned_unusable_not_retried(monkeypatch):
    fake = fake_api(monkeypatch, ("body", chat_body(model="deepseek-ai/DeepSeek-V4-Flash")))
    r, i = retry(expected_models=frozenset({DS_MODEL}))
    assert (i, r.problem, len(fake.requests)) == (0, "model_mismatch", 1) and r.cost_usd_list > 0


def test_pre_send_classification():
    assert all(llm._pre_send(e) for e in PRE_SEND)
    http_err = urllib.error.HTTPError("u", 503, "x", {}, None)
    for e in (urllib.error.URLError("reset"), urllib.error.URLError(TimeoutError()), TimeoutError(), http_err,
              ConnectionRefusedError()):  # a bare error (not wrapped by urlopen's send) came after sending
        assert not llm._pre_send(e)


# the proposer --------------------------------------------------------------------------------------------------------
class _StubBudget:
    def __init__(self):
        self.api = budget.ApiState()


def _req(i: int = 0) -> ProposeRequest:
    return ProposeRequest("loop", 1, 1, 0, i, MSG, {}, tries=None)


def test_the_llm_proposer_turns_api_conditions_into_stops_and_pauses(monkeypatch):
    sleeps = []
    b = _StubBudget()
    p = LLMProposer(spec(), b, FAKE_KEY, sleep=sleeps.append, pause_s=7.0)
    assert FAKE_KEY not in repr(p)
    fake_api(monkeypatch, ("http", 401, f"invalid key {FAKE_KEY}"))
    with pytest.raises(ProposerStopped) as e:
        p.propose(_req())
    assert e.value.exit_reason == "api config" and FAKE_KEY not in str(e.value)
    assert b.api.stop_reason() == "api config"
    fake = fake_api(monkeypatch, ("body", chat_body()))
    with pytest.raises(ProposerStopped):
        p.propose(_req())  # soft-stopped: no new call
    assert fake.requests == []

    b = _StubBudget()
    p = LLMProposer(spec(), b, FAKE_KEY, sleep=sleeps.append, pause_s=7.0, network_pause_s=3.0)
    fake_api(monkeypatch, default=("raise", PRE_SEND[0]))
    with pytest.raises(ProposerPaused) as e:
        p.propose(_req())
    assert (e.value.reason, e.value.wait_s, b.api.network_down, b.api.stop_reason()) == ("network", 3.0, True, None)
    fake_api(monkeypatch, default=("http", 503, "down"))
    with pytest.raises(ProposerPaused) as e:
        p.propose(_req())
    assert (e.value.reason, e.value.wait_s) == ("api", 7.0)

    fake_api(monkeypatch, ("body", chat_body(model="other")), ("body", chat_body(content="SUMMARY: x")))
    bad = p.propose(_req(4))
    assert not bad.usable and bad.meta["problem"] == "model_mismatch" and bad.meta["try"] == 4
    ok = p.propose(_req(5))
    call = ok.meta["call"]
    assert ok.usable and ok.content == "SUMMARY: x" and ok.finish_reason == "stop" and ok.meta["try"] == 5
    assert call["provider"] == "deepinfra" and call["model_returned"] == DS_MODEL and call["input_tokens"] == 6000
    assert call["tier_requested"] == "default" and call["reasoning_effort"] == "medium" and call["max_tokens"] == 16000
    assert set(call) <= set(llm.CallResult.__dataclass_fields__) | {"api_seconds"}


def test_api_state_soft_stops():
    s = budget.ApiState()
    for _ in range(5):
        s.failure("a")
    assert s.stop_reason() is None
    s.failure("a")  # more than 5 in a loop
    assert s.stop_reason() == "api errors"
    s = budget.ApiState()
    for i in range(30):
        s.failure(f"l{i % 10}")
    assert s.stop_reason() is None
    s.failure("l0")  # more than 30 in a session
    assert s.stop_reason() == "api errors"
    s = budget.ApiState()
    s.mismatch(), s.mismatch()
    assert s.stop_reason() is None
    s.mismatch()
    assert s.stop_reason() == "model mismatch"
    s.set_config_error("HTTP 401")
    assert s.stop_reason() == "api config"


# the key (§9.1 item 9) -----------------------------------------------------------------------------------------------
def test_the_key_never_reaches_a_written_file_or_the_console(loop_data, tmp_path, monkeypatch, capfd):
    """A paid loop on the fake sandbox with error paths whose text carries the key (a 5xx body echoing it, a
    transport error naming it), through chat_with_retries, the hooks, the ledger, the records and costs.csv."""
    kit = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4, "proposer": DS_PROPOSER, "max_usd": 5.0})
    b = budget.Budget(kit.run_id, kit.roots.raw, "M1", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="test")
    kit.env.budget = b
    reply = fixture_reply("valid_logistic_c.md")
    fake_api(monkeypatch, ("http", 500, f"upstream echoed Bearer {FAKE_KEY}"),
             ("raise", urllib.error.URLError(f"connection reset while sending {FAKE_KEY}")),
             ("body", chat_body(content=reply)), ("http", 429, f"rate limit for key {FAKE_KEY}"),
             default=("body", chat_body(content=reply)))
    info = kit.loop(LLMProposer(kit.spec.proposer, b, FAKE_KEY, sleep=lambda s: None)).run()
    assert info["exit_reason"] == "done"
    b.batch()
    led = budget.Ledger(b.dir / budget.LEDGER, owner=False)
    kinds = [r["type"] for r in led.calls.values()]
    assert kinds.count("call_unknown") == 2 and kinds.count("call_failed") == 1  # 500 + transport; the 429
    out = capfd.readouterr()
    assert FAKE_KEY not in out.out and FAKE_KEY not in out.err
    hits = [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()]
    assert hits == []
    assert (tmp_path / "costs.csv").exists() and any("[REDACTED]" in r.get("reason", "") for r in led.calls.values())
    records.close_jsonl()


def test_an_f1_loop_on_anthropic_sends_records_and_prices_sonnet(loop_data, tmp_path, monkeypatch):
    """The exploratory Sonnet 5.5 arm (2026-11-30): one F1 loop through ``LLMProposer`` against a fake Messages API
    (``loop_fakes.messages_body``), with the registry entry monkeypatched as pinned (Sonnet was pinned on 2026-11-30,
    from m4-sonnet-smoke-20261130; the patch restates that pin, so this test does not hang on later registry edits).
    Every request carries adaptive thinking, output_config.effort, max_tokens 16,000,
    no temperature, and the key in the x-api-key header only; every reply's returned model, output tokens and thinking
    tokens are recorded; the cost is priced at Sonnet's row ($2.00 input, $10.00 output per 10^6 tokens)."""
    sonnet, an = providers.SONNET, providers.ANTHROPIC
    pinned = replace(an, expected_returned_model={**an.expected_returned_model, sonnet: frozenset({sonnet})},
                     reasoning_in_completion={**an.reasoning_in_completion, sonnet: True})
    monkeypatch.setitem(providers.REGISTRY, "anthropic", pinned)
    proposer = {"label": "sonnet-medium", "kind": "llm", "provider": "anthropic", "model": sonnet,
                "reasoning_effort": "medium", "max_tokens": 16000, "tier": "default"}
    kit = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4, "proposer": proposer, "max_usd": 5.0})
    assert kit.spec.arm == "F1" and kit.spec.proposer.expected_returned_model == (sonnet,)
    b = budget.Budget(kit.run_id, kit.roots.raw, "M4", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="test")
    kit.env.budget = b
    body = messages_body(text=fixture_reply("valid_logistic_c.md"), model=sonnet, inp=5000, out=3000, thinking=2500)
    fake = fake_api(monkeypatch, default=("body", body))
    info = kit.loop(LLMProposer(kit.spec.proposer, b, FAKE_KEY, sleep=lambda s: None)).run()
    assert info["exit_reason"] == "done" and fake.requests
    for q in fake.requests:
        p = q["payload"]
        assert q["url"] == "https://api.anthropic.com/v1/messages"
        assert (p["model"], p["max_tokens"], p["thinking"], p["output_config"]) == (
            sonnet, 16000, {"type": "adaptive"}, {"effort": "medium"})
        assert not {"temperature", "top_p", "top_k", "service_tier"} & set(p) and FAKE_KEY not in json.dumps(p)
        assert q["unredirected"] == {"X-api-key": FAKE_KEY} and q["auth"] is None
    per_call = (5000 * 2.00 + 3000 * 10.00) / 1e6  # served at inference_geo "global": no multiplier
    calls = [r for r in kit.records() if r.get("model_returned") is not None]
    assert len(calls) == len(fake.requests)
    for r in calls:
        assert (r["model_returned"], r["input_tokens"], r["output_tokens"], r["reasoning_tokens"]) == (
            sonnet, 5000, 3000, 2500)
        assert r["llm_cost_usd"] == pytest.approx(per_call)
    b.batch()
    rows = llm.csv_rows(tmp_path / "costs.csv")
    assert {(r["provider"], r["model_requested"], r["model_returned"], r["price_source_date"]) for r in rows} == {
        ("anthropic", sonnet, sonnet, "2026-11-30")}
    assert sum(float(r["cost_usd_list"]) for r in rows) == pytest.approx(per_call * len(fake.requests))
    assert sum(int(r["reasoning_tokens"]) for r in rows) == 2500 * len(fake.requests)
    records.close_jsonl()


def test_a_200_error_object_echoing_the_key_is_scrubbed_before_it_is_stored(monkeypatch):
    """F6 (c): the key is scrubbed from a 200 body before on_body stores it, so neither the stored response, the
    ledger's detail nor the exhausted error's message (a loop's exit_detail) carries it."""
    echo = {"model": DS_MODEL, "error": {"message": f"bad key {FAKE_KEY}", FAKE_KEY: [FAKE_KEY]}}
    fake_api(monkeypatch, default=("body", echo))
    seen = []

    class Store(Hooks):
        def on_body(self, i, body, seconds):
            seen.append(json.dumps(body))

        def on_result(self, i, r):
            seen.append(r.detail)

    with pytest.raises(llm.LLMError) as e:
        retry(hooks=Store())
    assert e.value.exhausted and e.value.kind == "bad_response" and FAKE_KEY not in str(e.value)
    assert len(seen) == 12 and all(FAKE_KEY not in s and "[REDACTED]" in s for s in seen)


def _paid_session(monkeypatch, tmp_path, loop_data, script, run_id, proposer=DS_PROPOSER, default=None):
    """A runner session on the paid path with the sandbox gates bypassed in this test only (the fake sandbox for
    llm loops, a clean tree, retries without waits)."""
    monkeypatch.setattr(runner, "refuse_unsupported", lambda loops, fake: None)
    bypass_sandbox_gates(monkeypatch.setattr)
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "test", "git_dirty_tracked": False,
                                                               "git_untracked_code": False})
    real_evaluator = runner.Session._evaluator

    def evaluator(self, mode):
        if mode == "sandbox" and mode not in self.evaluators:
            self.evaluators[mode] = FakeSandboxEvaluator(self.token)
        return real_evaluator(self, mode)

    monkeypatch.setattr(runner.Session, "_evaluator", evaluator)
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    fake = fake_api(monkeypatch, *script,
                    default=default or ("body", chat_body(content=fixture_reply("valid_logistic_c.md"))))
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    cfg = config.parse_config(config_dict(K=2, max_attempts=4, proposer=proposer, max_usd=5.0))
    s = runner.Session(cfg, run_id, runner.Options(), rts, loop_data)
    s.proposer_factory = lambda spec: LLMProposer(spec.proposer, s.budget, s.keys[spec.proposer.provider],
                                                  sleep=lambda _: None, pause_s=0.0)
    return s, fake, rts


def test_the_key_never_reaches_a_runner_session_log_on_error_paths(loop_data, tmp_path, monkeypatch, capfd):
    """F6 (b), §9.1 item 9 at the runner: errors echoing the key (a 5xx body, a transport error, a 200 error object
    without usage), then a 401 echoing it, which soft-stops the session ("api config") with the error text in raw
    loop.json's exit_detail; a second session finishes the loop. Every file the sessions write (sessions.jsonl,
    events.jsonl, errors.jsonl, loop.json, status.json, the ledger, requests, responses, meta, costs.csv) and the
    captured stdout and stderr are scanned."""
    before = REAL_COSTS.read_bytes()
    script = key_echo_script() + [("http", 401, f"invalid key {FAKE_KEY}")]
    s, fake, rts = _paid_session(monkeypatch, tmp_path, loop_data, script, "k1")
    assert s.run()["exit_reason"] == "api config"
    loop_id = s.cfg.loops[0].loop_id
    info = records.read_json(rts.raw / "k1" / "loops" / loop_id / "loop.json")
    assert info["exit_reason"] == "api config" and "[REDACTED]" in info["exit_detail"]
    stored = (rts.raw / "k1" / "loops" / loop_id / "attempts" / "a0001" / "response-2.json").read_text(encoding="utf-8")
    assert "[REDACTED]" in stored  # the 200 error object, scrubbed before it was stored
    led = budget.Ledger(rts.raw / "k1" / budget.LEDGER, owner=False)
    assert [r["type"] for r in sorted(led.calls.values(), key=lambda r: r["try"])] == \
        ["call_unknown", "call_unknown", "call_unknown", "call_failed"]
    records.close_jsonl()
    s2, _, _ = _paid_session(monkeypatch, tmp_path, loop_data, [], "k1")
    assert s2.run()["exit_reason"] == "done" and len(fake.requests) == 4
    captured = capfd.readouterr()
    assert FAKE_KEY not in captured.out + captured.err
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []
    assert REAL_COSTS.read_bytes() == before
    records.close_jsonl()


def test_the_key_never_reaches_a_runner_output_log(loop_data, tmp_path):
    """F6 (a), §9.1 item 9: the runner in its own process, its stdout and stderr redirected into one output.log as
    ``bottomless.detach`` does, on the paid path with the key-echoing errors (tests/loop_fakes.paid_fake_main: every
    outside effect faked, costs.csv under the test folder)."""
    before = REAL_COSTS.read_bytes()
    cfg_path = tmp_path / "paid.json"
    cfg_path.write_text(json.dumps(config_dict(K=2, max_attempts=4, proposer=DS_PROPOSER, max_usd=5.0)),
                        encoding="utf-8")
    cmd = [sys.executable, str(TESTS / "loop_fakes.py"), "--paid-fake", "--data", str(loop_data.folder), "--root",
           str(tmp_path), "run", "--config", str(cfg_path), "--run-id", "out1"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "DEEPINFRA_API_KEY": FAKE_KEY}
    log = tmp_path / "output.log"
    with open(log, "wb") as out:
        proc = subprocess.run(cmd, cwd=str(TESTS.parent), env=env, stdout=out, stderr=subprocess.STDOUT, timeout=900)
    text = log.read_bytes()
    assert proc.returncode == 0, text.decode(errors="replace")
    assert b'"exit_reason": "done"' in text and FAKE_KEY.encode() not in text
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []
    led = budget.Ledger(tmp_path / "raw" / "out1" / budget.LEDGER, owner=False)
    assert sum(r["type"] == "call_unknown" for r in led.calls.values()) == 3  # the error paths ran
    assert (tmp_path / "costs.csv").exists() and REAL_COSTS.read_bytes() == before


def test_request_json_records_the_request_parameters(loop_data, tmp_path, monkeypatch):
    """F7 (§3.1 step 2): request.json holds the parameters as well as the messages, so a call that crashed (a
    worst-case record with no response file) still says on disk what was asked for."""
    kit = LoopKit(tmp_path, loop_data, {"K": 2, "max_attempts": 4, "proposer": DS_PROPOSER, "max_usd": 5.0})
    b = budget.Budget(kit.run_id, kit.roots.raw, "M1", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="test")
    kit.env.budget = b
    fake_api(monkeypatch, ("raise", Crash("killed during the call")))
    with pytest.raises(Crash):
        kit.loop(LLMProposer(kit.spec.proposer, b, FAKE_KEY, sleep=lambda s: None)).run()
    req = records.read_json(kit.loop_dir() / "attempts" / "a0001" / "request.json")
    p = req["parameters"]
    assert p["call"] == {"provider": "deepinfra", "model": DS_MODEL, "tier": "default", "reasoning_effort": "medium",
                         "max_tokens": 16000, "temperature": None, "expected_models": [DS_MODEL]}
    assert p["payload"] == {"model": DS_MODEL, "max_tokens": 16000, "reasoning_effort": "medium"}
    assert p["url"] == llm.API_URL and req["messages"] and req["try"] == 0 and req["prompt_sha256"]
    assert kit.spec.proposer.expected_returned_model == (DS_MODEL,)  # pinned from the registry (integrity F6)
    records.close_jsonl()


# step-3 decisions B2, B4, B6/B7 ---------------------------------------------------------------------------------------
def test_the_wire_format_lives_in_llm_wire_and_counts_for_the_llm_science_hash():
    from harness import llm_wire

    for prov in providers.REGISTRY.values():
        assert prov.build_payload.__module__ == prov.parse_reply.__module__ == "harness.llm_wire"
    assert providers.Reply is llm_wire.Reply and providers.CallParams is llm_wire.CallParams
    assert "harness/llm_wire.py" in config.science_files("llm") and "harness/llm_wire.py" not in config.INFRA_FILES
    assert "harness/llm_wire.py" not in config.science_files("scripted")


def test_the_token_convention_is_pinned_per_model_and_a_broken_bound_is_priced_up():
    """B4: reasoning_in_completion is keyed by model and set from that model's smoke calls; a paid loop refuses a
    model whose convention is not verified; a response that breaks the bound is flagged and priced on completion +
    reasoning tokens."""
    assert providers.DEEPINFRA.reasoning_in_completion == {DS_MODEL: True, OSS: None, DS41: None, MIMO: None,
                                                           GLM: True,  # GLM-5.3: the researcher's 2026-10-08 decision
                                                           providers.GLM_FLASH: None}  # not verified yet
    # luna: its smoke calls; sol: the researcher's decision from OpenAI's reasoning guide (both 2026-10-08)
    assert providers.OPENAI.reasoning_in_completion == {SOL: True, LUNA: True}
    pinned = replace(providers.DEEPINFRA, expected_returned_model={DS_MODEL: frozenset({DS_MODEL}),
                                                                   OSS: frozenset({OSS})})
    with pytest.raises(providers.ProviderError, match="reasoning_in_completion"):
        providers.check_paid(spec(model=OSS, label="oss"), pinned)  # returned model pinned, convention not yet
    assert providers.check_paid(spec(model=OSS, label="oss"),
                                replace(pinned, reasoning_in_completion={DS_MODEL: True, OSS: True})) is not None
    p = providers.DEEPINFRA.price(DS_MODEL, "default")
    ok = llm.parse_response(chat_body(prompt=1000, cached=0, completion=900, reasoning=600), DS_MODEL, "default",
                            "medium", 1.0, 16000)
    assert ok.cost_usd_list == pytest.approx((1000 * p.input + 900 * p.output) / 1e6) and not ok.flags
    over = llm.parse_response(chat_body(prompt=1000, cached=0, completion=500, reasoning=600), DS_MODEL, "default",
                              "medium", 1.0, 16000)
    assert over.cost_usd_list == pytest.approx((1000 * p.input + 1100 * p.output) / 1e6)
    assert any(f.startswith(llm.BOUND_BROKEN) for f in over.flags)
    past = llm.parse_response(chat_body(prompt=1000, cached=0, completion=120, reasoning=100), DS_MODEL, "default",
                              "medium", 1.0, 100)  # completion above max_tokens: the bound did not hold either
    assert past.cost_usd_list == pytest.approx((1000 * p.input + 220 * p.output) / 1e6)
    assert any(f.startswith(llm.BOUND_BROKEN) and "max_tokens" in f for f in past.flags)


def test_a_response_at_another_tier_is_recorded_priced_at_its_tier_and_never_stops_anything(tmp_path):
    """B1 (the researcher's decision of 2026-10-05): a reported tier other than the requested one, or a price at
    another tier (an unreported tier for a non-default request, a served tier without a pinned price: the dearest
    pinned tier), sets tier_mismatch; the reply stays usable, the call is priced at the tier it was served at, the
    ledger counts it, nothing soft-stops, and the hard guard keeps pricing every call at the dearest tier."""
    exp = frozenset({SOL})
    same = llm.parse_response(responses_body(tier="flex"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI, exp)
    assert same.problem is None and not same.tier_mismatch
    served = llm.parse_response(responses_body(tier="default"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI,
                                exp)
    assert (served.problem, served.tier_mismatch, served.service_tier, served.served_tier) == \
        (None, True, "default", "default")
    flex = llm.parse_response(responses_body(tier="flex"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
    assert served.cost_usd_list > flex.cost_usd_list  # priced at the tier it was served at
    unreported = dict(responses_body(), service_tier=None)
    r = llm.parse_response(unreported, SOL, "flex", "medium", 1.0, 16000, providers.OPENAI, exp)
    assert (r.problem, r.tier_mismatch, r.service_tier) == (None, True, "default")  # the dearest pinned tier
    assert any("dearest" in f for f in r.flags)
    ds = llm.parse_response(chat_body(), DS_MODEL, "default", "medium", 1.0, 16000,
                            expected_models=frozenset({DS_MODEL}))
    assert ds.problem is None and not ds.tier_mismatch  # DeepInfra's default tier: no tier reported, as requested
    from harness.proposer import reply_from_result

    assert reply_from_result(served, 0).usable and reply_from_result(served, 0).meta["tier_mismatch"]
    b = budget.Budget("t1", tmp_path / "raw", "M1", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="t")
    s = config.parse_config(config_dict(proposer={**DS_PROPOSER, "tier": "flex", "label": "ds-flex"},
                                        max_usd=5.0)).loops[0]
    mismatch = llm.parse_response(chat_body(tier="default"), DS_MODEL, "flex", "medium", 1.0, 16000,
                                  expected_models=frozenset({DS_MODEL}))
    assert mismatch.problem is None and mismatch.tier_mismatch and mismatch.service_tier == "default"
    b.record_call(s, 1, 0, mismatch, 6000)
    rec = b.ledger.attempt(s.loop_id, 1)[0]
    assert rec["tier_mismatch"] and rec["service_tier"] == "default" and rec["served_tier"] == "default"
    assert b.api.stop_reason() is None and b.api.tier_mismatches == 1
    assert b.tier_mismatches() == b.tier_mismatches(s.loop_id) == b.totals()["tier_mismatches"] == 1
    bound = b.before_call(s, 2, 0, 6000)  # the next call goes ahead; its bound is at the dearest (default) tier
    assert bound >= budget.hard_bound_usd(replace(s.proposer, tier="default"), 6000)
    # ... and at the dearest model a reply could be recorded at (BRK-1)
    assert bound == pytest.approx(budget.guard_bound_usd(s.proposer, 6000))
    b.end_call(s, 2, 0)
    rows = b.batch()
    assert rows and "1 tier mismatch" in rows[0]["notes"] and rows[0]["service_tier"] == "default"
    records.close_jsonl()


def test_an_unreported_tier_with_no_usage_is_priced_at_the_dearest_tier_and_flagged():
    """BRK4b-09: with zero usage every tier costs $0, and the tie used to go to the tier with the larger name
    ("flex"), so a Flex request with no served tier and no usage was recorded at flex with no mismatch. The tie now
    goes to the dearer tier, and an unreported tier for a non-default request is always a mismatch."""
    for served in (None, "priority"):
        for tokens in ((0, 0), (1000, 100)):
            body = dict(responses_body(inp=tokens[0], cached=0, written=0, out=tokens[1], reasoning=0),
                        service_tier=served)
            r = llm.parse_response(body, SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
            assert (r.service_tier, r.tier_mismatch) == ("default", True), (served, tokens)
    ok = llm.parse_response(responses_body(tier="flex"), SOL, "flex", "medium", 1.0, 16000, providers.OPENAI)
    assert (ok.service_tier, ok.tier_mismatch) == ("flex", False)


def test_a_loop_goes_on_after_a_tier_mismatch_and_reports_it(loop_data, tmp_path, monkeypatch):
    """B1 at the loop: the reply served at another tier is extracted and evaluated, a tier_mismatch event goes to
    the raw events, and loop.json counts it."""
    from harness.proposer import LLMProposer

    flex = {**DS_PROPOSER, "tier": "flex", "label": "ds-flex"}
    kit = LoopKit(tmp_path, loop_data, {"K": 1, "max_attempts": 2, "proposer": flex, "max_usd": 5.0})
    b = budget.Budget(kit.run_id, kit.roots.raw, "M1", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="test")
    kit.env.budget = b
    fake_api(monkeypatch, ("body", chat_body(content=fixture_reply("valid_logistic_c.md"), tier="default")))
    info = kit.loop(LLMProposer(kit.spec.proposer, b, FAKE_KEY, sleep=lambda s: None)).run()
    recs = kit.records()
    assert info["exit_reason"] == "done" and info["tier_mismatches"] == 1 and recs[1]["status"] == "valid"
    assert (recs[1]["tier_requested"], recs[1]["service_tier"]) == ("flex", "default")
    ev = [e for e in kit.events if e["event"] == "tier_mismatch"]
    assert len(ev) == 1 and ev[0]["served_tier"] == "default" and ev[0]["tier_requested"] == "flex"
    records.close_jsonl()


def test_status_and_meta_final_count_tier_mismatches(loop_data, tmp_path, monkeypatch):
    """DF-17, B1 at the runner: a paid session whose every response is served at another tier finishes its loop and
    reports the count in status.json's runner block and in meta.json's final block (and loop.json)."""
    flex = {**DS_PROPOSER, "tier": "flex", "label": "ds-flex"}
    reply = ("body", chat_body(content=fixture_reply("valid_logistic_c.md"), tier="default"))
    s, fake, rts = _paid_session(monkeypatch, tmp_path, loop_data, [], "tm1", proposer=flex, default=reply)
    assert s.run()["exit_reason"] == "done"
    n = len(fake.requests)
    assert n >= 2
    status = records.read_json(rts.raw / "tm1" / "status.json")
    meta = records.read_json(rts.committed / "tm1" / "meta.json")
    loop_id = s.cfg.loops[0].loop_id
    info = records.read_json(rts.raw / "tm1" / "loops" / loop_id / "loop.json")
    assert status["runner"]["tier_mismatches"] == meta["final"]["tier_mismatches"] == info["tier_mismatches"] == n
    records.close_jsonl()
