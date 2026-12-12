"""DeepInfra client (harness/llm.py): costs, parsing, key handling, the costs.csv row and the budget guard.

No test makes a network call: urlopen is replaced by a fake.
"""

from __future__ import annotations

import csv
import io
import json
import urllib.error

import pytest

from bottomless.seeds import REPO_ROOT
from harness import llm

FAKE_KEY = "sk-test-0123456789abcdef"
MODEL = llm.DEFAULT_MODEL


def body(prompt=1200, completion=5000, cached=200, reasoning=4000, estimated_cost=None, model=MODEL, tier=None):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
             "prompt_tokens_details": {"cached_tokens": cached},
             "completion_tokens_details": {"reasoning_tokens": reasoning}}
    if estimated_cost is not None:
        usage["estimated_cost"] = estimated_cost
    b = {"model": model, "choices": [{"message": {"content": "OK", "reasoning_content": "think"},
                                      "finish_reason": "stop"}], "usage": usage}
    if tier:
        b["service_tier"] = tier
    return b


def test_cost_uses_pinned_prices():
    assert llm.cost_usd(MODEL, None, 1200, 200, 5000) == pytest.approx((1000 * 0.06 + 200 * 0.015 + 5000 * 0.18) / 1e6)
    assert llm.cost_usd(MODEL, "flex", 1200, 200, 5000) == pytest.approx(0.8 * llm.cost_usd(MODEL, None, 1200, 200, 5000))


def test_unpriced_model_or_tier_is_refused():
    with pytest.raises(llm.LLMError):
        llm.price("some/other-model", None)
    with pytest.raises(llm.LLMError):
        llm.price(MODEL, "priority")


def test_parse_response_reads_usage_details_and_provider_cost():
    r = llm.parse_response(body(estimated_cost=0.00093, tier="flex"), MODEL, "flex", "high", 1.5)
    assert (r.input_tokens, r.cached_input_tokens, r.output_tokens, r.reasoning_tokens) == (1200, 200, 5000, 4000)
    assert r.model_returned == MODEL and r.service_tier == "flex" and r.reasoning_effort == "high"
    assert r.cost_usd_provider == pytest.approx(0.00093) and r.flags == []
    assert r.content == "OK" and r.reasoning_content == "think"


def test_parse_response_without_optional_fields():
    b = {"model": MODEL, "choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    r = llm.parse_response(b, MODEL, None, None, 0.1)
    assert (r.cached_input_tokens, r.reasoning_tokens, r.cost_usd_provider) == (0, 0, None)
    assert r.service_tier == "default" and r.reasoning_effort == "unset" and r.flags == []


def test_unreported_flex_tier_is_priced_at_default():
    r = llm.parse_response(body(), MODEL, "flex", "high", 1.0)
    assert r.tier_requested == "flex" and r.service_tier == "default"
    assert r.cost_usd_list == pytest.approx(llm.cost_usd(MODEL, "default", 1200, 200, 5000))
    assert any("not reported" in f for f in r.flags)


def test_reasoning_outside_completion_is_priced_and_flagged():
    r = llm.parse_response(body(completion=1000, reasoning=4000), MODEL, None, "high", 1.0, max_tokens=800)
    assert r.cost_usd_list == pytest.approx(llm.cost_usd(MODEL, None, 1200, 200, 5000))
    assert any("reasoning tokens exceed" in f for f in r.flags) and any("exceed max_tokens" in f for f in r.flags)


def test_provider_cost_far_from_list_is_flagged():
    r = llm.parse_response(body(estimated_cost=1e-9), MODEL, None, "", 1.0)
    assert any("provider cost" in f for f in r.flags)


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_chat_sends_the_request_and_keeps_the_key_off_redirects(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["req"], seen["payload"] = req, json.loads(req.data)
        return FakeResp(json.dumps(body(tier="flex")).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    r = llm.chat([{"role": "user", "content": "hi"}], max_tokens=64, reasoning_effort="low", service_tier="flex", key=FAKE_KEY)
    req = seen["req"]
    assert req.full_url == llm.API_URL
    assert req.unredirected_hdrs.get("Authorization") == f"Bearer {FAKE_KEY}"
    assert "Authorization" not in req.headers  # urllib copies req.headers, not unredirected ones, to a redirect
    assert seen["payload"] == {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64,
                               "reasoning_effort": "low", "service_tier": "flex"}
    assert FAKE_KEY not in repr(r)


def test_http_errors_are_scrubbed_before_truncation(monkeypatch):
    straddle = "x" * 1985 + "bad token " + FAKE_KEY

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(llm.API_URL, 401, "Unauthorized", {}, io.BytesIO(straddle.encode()))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as e:
        llm.chat([{"role": "user", "content": "hi"}], key=FAKE_KEY)
    assert FAKE_KEY[:5] not in str(e.value) and "401" in str(e.value) and not e.value.maybe_billed


@pytest.mark.parametrize("exc", [urllib.error.URLError(f"reset {FAKE_KEY}"), TimeoutError(f"slow {FAKE_KEY}"),
                                 ValueError(f"bad json {FAKE_KEY}")])
def test_transport_errors_are_scrubbed_and_maybe_billed(monkeypatch, exc):
    def fake_urlopen(req, timeout):
        raise exc

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(llm.LLMError) as e:
        llm.chat([{"role": "user", "content": "hi"}], key=FAKE_KEY)
    assert FAKE_KEY not in str(e.value) and e.value.maybe_billed


@pytest.mark.parametrize("text,expected", [
    (f"# comment\nTOGETHER_API_KEY=\nDEEPINFRA_API_KEY={FAKE_KEY}\n", FAKE_KEY),
    (f"﻿DEEPINFRA_API_KEY={FAKE_KEY}\r\n", FAKE_KEY),
    (f"export DEEPINFRA_API_KEY={FAKE_KEY}\n", FAKE_KEY),
    (f"DEEPINFRA_API_KEY={FAKE_KEY}  # deepinfra\n", FAKE_KEY),
    (f'DEEPINFRA_API_KEY="{FAKE_KEY}" # c\n', FAKE_KEY),
    (f"DEEPINFRA_API_KEY='{FAKE_KEY}'\n", FAKE_KEY),
])
def test_api_key_from_env_file(tmp_path, monkeypatch, text, expected):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(text, encoding="utf-8", newline="")
    assert llm.api_key(env) == expected


def test_api_key_missing_or_malformed(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("DEEPINFRA_API_KEY=\n", encoding="utf-8")
    with pytest.raises(llm.LLMError, match="not set"):
        llm.api_key(env)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "abc\ndef")
    with pytest.raises(llm.LLMError) as e:
        llm.api_key(env)
    assert "abc" not in str(e.value)


def test_log_batch_row_matches_the_committed_header(tmp_path):
    with (REPO_ROOT / "results" / "costs.csv").open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == llm.COLUMNS  # CLAUDE.md's column list, as committed
    path = tmp_path / "costs.csv"
    path.write_text(",".join(header) + "\n", encoding="utf-8", newline="")  # LF, like the committed file
    rs = [llm.parse_response(body(), MODEL, None, "high", 1.0), llm.parse_response(body(), MODEL, None, "high", 2.0)]
    row = llm.log_batch(rs, run_id="t", milestone="M0", experiment="test", path=path)
    assert b"\r\n" not in path.read_bytes()
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert len(rows) == 1 and list(rows[0]) == header
    assert rows[0]["n_calls"] == "2" and rows[0]["input_tokens"] == "2400" and rows[0]["reasoning_tokens"] == "8000"
    assert float(rows[0]["cost_usd_billed_est"]) == pytest.approx(2 * llm.cost_usd(MODEL, None, 1200, 200, 5000))
    assert "billed = list" in rows[0]["notes"]
    assert row["provider"] == "deepinfra" and row["price_source_date"] == llm.PRICE_SOURCE_DATE


def test_log_batch_refuses_mixed_batches(tmp_path):
    path = tmp_path / "costs.csv"
    rs = [llm.parse_response(body(), MODEL, None, "", 1.0), llm.parse_response(body(tier="flex"), MODEL, "flex", "", 1.0)]
    with pytest.raises(ValueError):
        llm.log_batch(rs, run_id="t", milestone="M0", experiment="test", path=path)


def test_spend_never_goes_below_list_cost(tmp_path):
    path = tmp_path / "costs.csv"
    llm.log_batch([llm.parse_response(body(estimated_cost=1e-9), MODEL, None, "", 1.0)], run_id="t",
                  milestone="M0", experiment="test", path=path)
    assert llm.spent_usd(path) == pytest.approx(llm.cost_usd(MODEL, None, 1200, 200, 5000))


def test_budget_guard_and_failed_call_rows(tmp_path):
    path = tmp_path / "costs.csv"
    llm.log_batch([llm.parse_response(body(estimated_cost=40.0), MODEL, None, "", 1.0)], run_id="t",
                  milestone="M0", experiment="test", path=path)
    assert llm.spent_usd(path) == pytest.approx(40.0)
    llm.log_failed_call(MODEL, "flex", "high", 1.5, "TimeoutError", run_id="t", milestone="M0", experiment="test", path=path)
    assert llm.spent_usd(path) == pytest.approx(41.5)
    assert llm.check_budget(8.0, approved_usd=50.0, path=path) == pytest.approx(41.5)
    with pytest.raises(llm.BudgetExceeded):
        llm.check_budget(9.0, approved_usd=50.0, path=path)


def test_worst_case_is_an_upper_bound_at_the_dearest_tier():
    assert llm.worst_case_usd(MODEL, 3, 1000, 12000) == pytest.approx(3 * (1000 * 0.06 + 12000 * 0.18) / 1e6)


def test_smoke_code_checks_never_execute_and_survive_pathological_code():
    from harness.llm_smoke import code_checks
    ok = code_checks("```python\ndef fit(X, y, seed):\n    return 1\n\ndef predict_proba(model, X):\n    return X\n```")
    assert ok["compiles"] and ok["defines_fit"] and ok["defines_predict_proba"]
    bad = code_checks("```python\nx = " + "-" * 5000 + "1\n```")
    assert bad["compiles"] is False and bad["compile_error"]
    boom = code_checks("```python\nraise SystemExit('executed')\n```")  # compiling does not run it
    assert boom["compiles"] is True
