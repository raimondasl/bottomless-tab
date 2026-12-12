"""The paid path's ledger, guards, reconciliation and batching (harness/budget.py; the runner's paid start-up and its
``budget`` and ``reconcile`` subcommands; the smoke tool as a paid runner; design §7.3, §8.3, §11).

The hard per-call guard with calls in flight, against the piece and the milestone cap; the planning guard (the
design's reservations, the refusal naming how many loops fit); two-phase batching idempotent under a crash between
the costs.csv append and the commit (and before the append, a torn costs.csv tail, a row of the pending batch torn
after its token, and a ledger append that failed after its line reached the disk); batching never lowering recorded
spend; a response without usage at the hard bound; a costs.csv that lost committed rows (counted, and refused);
start-up reconciliation of a paid loop crashed between the response write and the ledger append, and during the
call, with a faked urlopen, and of an unreadable stored response; one costs.csv row per (loop, session), split by
provider, model, tier and effort; two providers with the same model id priced separately; a null cached price billed
at the input price; one paid runner at a time (the smoke tool included); the runner refusing llm loops without a
passing red-team (§9.1 item 8);
a refused paid session writing no committed file; the network wait's one session deadline; the registry's returned
model pinned into the spec; the planning reservation at the requested tier and the hard bound at the dearest one
(B6/B7); and a whole paid session on the fake sandbox (the refusals bypassed in the test only).
Everything writes a temporary costs.csv: the repository's results/costs.csv is checked unchanged.
"""

from __future__ import annotations

import csv
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from bottomless.seeds import REPO_ROOT
from harness import budget, config, llm, llm_smoke, providers, records, runner
from harness.evaluator import FakeSandboxEvaluator
from harness.proposer import LLMProposer
from loop_fakes import (DS_MODEL, DS_PROPOSER, FAKE_KEY, Crash, FakeAPI, LoopKit, chat_body, config_dict, crash_at,
                        bypass_sandbox_gates, fixture_reply, roots)

REAL_COSTS = REPO_ROOT / "results" / "costs.csv"
OSS = providers.GPT_OSS
PAID = {"K": 2, "max_attempts": 4, "proposer": DS_PROPOSER, "max_usd": 5.0}


@pytest.fixture(autouse=True, scope="module")
def real_costs_csv_unchanged():
    before = REAL_COSTS.read_bytes()
    yield
    assert REAL_COSTS.read_bytes() == before


@pytest.fixture(autouse=True)
def close_logs():
    yield
    records.close_jsonl()  # ledgers and logs this test opened


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a test tried a real request")

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def specs(n: int = 1, **over):
    cfg = config.parse_config(config_dict(**{**PAID, "n_val": [200, 2000, 20000][:n], **over}))
    return list(cfg.loops)


def costs_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_costs(path: Path, rows: list[dict]) -> Path:
    budget.append_rows(path, [{c: r.get(c, "") for c in llm.COLUMNS} for r in rows])
    return path


def result(**kw) -> llm.CallResult:
    model = kw.pop("model", DS_MODEL)
    prov = kw.pop("provider", providers.DEEPINFRA)
    tier = kw.pop("tier", "default")
    return llm.parse_response(chat_body(model=model, tier=tier if tier != "default" else None, **kw), model, tier,
                              "medium", 1.0, 16000, prov)


def new_budget(tmp_path, run_id="r1", max_usd=5.0, milestone="M1", **kw) -> budget.Budget:
    return budget.Budget(run_id, tmp_path / "raw", milestone, max_usd, costs_csv=tmp_path / "costs.csv",
                         git_commit="test", **kw)


# bounds and guards ---------------------------------------------------------------------------------------------------
def test_the_bounds_are_the_designs():
    ds = specs()[0].proposer
    # §7.3: one token per prompt byte (72,500) plus the template allowance, 16,000 out, at the dearer default tier
    assert budget.hard_bound_usd(ds, 72_500) == pytest.approx(((72_500 + 256) * 0.06 + 16_000 * 0.18) / 1e6)
    assert budget.hard_bound_usd(ds, 72_500) == pytest.approx(0.0072, abs=1e-4)
    assert budget.worst_call_usd(ds) == pytest.approx(0.00506, abs=2e-5)  # 36,250 (+256) tokens planned
    assert budget.worst_call_usd(ds) * 150 * budget.RESERVE_FACTOR == pytest.approx(0.83, abs=0.01)
    oss = replace(ds, model=OSS)
    assert budget.worst_call_usd(oss) * 150 * budget.RESERVE_FACTOR == pytest.approx(0.67, abs=0.01)
    assert budget.dearest_tier(ds) == "default"
    sol = replace(ds, provider="openai", model=providers.GPT_SOL, tier="flex")
    flex_only = (36_506 * 1.25 + 16_000 * 5.00) / 1e6  # the cache-write rate is the dearest input rate
    assert budget.worst_call_usd(sol) == pytest.approx(flex_only)  # B6: planned at the requested tier (Flex)
    assert budget.worst_call_usd(sol) * 150 * budget.RESERVE_FACTOR == pytest.approx(20.729, abs=0.001)  # §7.3
    # B7: the hard per-call guard prices every call at the dearest tier known for the model (default)
    assert budget.hard_bound_usd(sol, 72_500) == pytest.approx(((72_500 + 256) * 2.50 + 16_000 * 10.00) / 1e6)


def test_the_hard_guard_counts_calls_in_flight(tmp_path):
    s1, s2 = specs(2)
    bound = budget.guard_bound_usd(s1.proposer, 50_000)  # the dearest model a reply could be recorded at (BRK-1)
    assert bound >= budget.hard_bound_usd(s1.proposer, 50_000)
    write_costs(tmp_path / "costs.csv", [{"milestone": "M0", "cost_usd_list": "1.0", "cost_usd_billed_est": "1.0"}])
    b = new_budget(tmp_path, max_usd=1.0 + 2.5 * bound)
    assert b.spend().total == pytest.approx(1.0)
    b.before_call(s1, 1, 0, 50_000)
    b.before_call(s2, 1, 0, 50_000)
    assert b.in_flight() == pytest.approx(2 * bound)
    with pytest.raises(llm.BudgetExceeded, match="in flight"):
        b.before_call(s1, 2, 0, 50_000)
    b.end_call(s1, 1, 0)
    b.before_call(s1, 2, 0, 50_000)  # room again
    b.end_call(s1, 2, 0), b.end_call(s2, 1, 0)
    b.record_call(s1, 1, 0, result(prompt=40_000, completion=16_000, cached=0, reasoning=0))  # recorded spend counts
    assert b.spend().total == pytest.approx(1.0 + (40_000 * 0.06 + 16_000 * 0.18) / 1e6)
    with pytest.raises(llm.BudgetExceeded):
        new_budget(tmp_path / "small", max_usd=bound * 0.99).before_call(s1, 1, 0, 50_000)


def test_the_hard_guard_holds_a_reply_recorded_at_a_dearer_returned_model(tmp_path):
    """BRK-1: since round 2 DeepInfra prices GLM-5.3 beside DeepSeek, so a pinned DeepSeek loop's reply that returns
    it is a model mismatch priced at the dearer model (GLM, at max tokens: its token convention is pinned since
    2026-10-08; at twice max tokens before). The hard guard holds that much in flight, so the recorded spend stays
    within the limit; a call's worst-case record (a kill, a possibly billed error) stays at the requested model."""
    s = specs()[0]
    held = budget.guard_bound_usd(s.proposer, 6000)
    n = 6000 + budget.TEMPLATE_TOKENS
    assert held == pytest.approx((n * 0.90 + 16_000 * 4.00) / 1e6)
    b = new_budget(tmp_path, max_usd=held)  # room for one call
    assert b.before_call(s, 1, 0, 6000) == pytest.approx(held)
    r = llm.parse_response(chat_body(model=providers.GLM, prompt=6000, completion=16_000, reasoning=15_000), DS_MODEL,
                           "default", "medium", 1.0, 16_000, expected_models=frozenset({DS_MODEL}))
    assert r.problem == "model_mismatch" and r.cost_usd_list > 10 * budget.hard_bound_usd(s.proposer, 6000)
    b.record_call(s, 1, 0, r, 6000)
    b.end_call(s, 1, 0)
    assert r.cost_usd_list <= b.spend().total <= held  # within the limit the guard held room for
    with pytest.raises(llm.BudgetExceeded):
        b.before_call(s, 2, 0, 6000)
    other = new_budget(tmp_path / "unknown")
    other.record_unknown(s, 1, 0, 6000, "crash during the call")
    assert other.spend().total == pytest.approx(budget.hard_bound_usd(s.proposer, 6000))
    records.close_jsonl()


def test_the_milestone_cap_binds_beside_the_piece(tmp_path):
    """A milestone's hard cap binds on that milestone's spend while the approved pieces have room. From M3 day the
    pieces are $431 ($50 + $100 + $100 from 2026-10-23, S1, and piece 4's $181, approved 2026-11-11), $500 from
    2026-11-30 (piece 5's $69), and M1's cap is $110 (raised from $40 on 2026-10-08, to $70 on 2026-10-20, D2, and to
    $110 on 2026-10-22, PLAN §13), so M1's cap binds first; M0's $15 cap shows the same rule."""
    assert budget.MILESTONE_CAPS["M1"] == 110.0 and llm.APPROVED_USD == 500.0 and budget.MILESTONE_CAPS["M0"] == 15.0
    s = specs()[0]
    write_costs(tmp_path / "costs.csv", [{"milestone": "M0", "cost_usd_list": "14.999", "cost_usd_billed_est": ""}])
    b = new_budget(tmp_path, max_usd=None, milestone="M0")  # the pieces have room; the $15 M0 cap does not
    with pytest.raises(llm.BudgetExceeded, match="M0 cap"):
        b.before_call(s, 1, 0, 1000)
    other = tmp_path / "m0"  # another milestone's spend counts against the piece only
    write_costs(other / "costs.csv", [{"milestone": "M0", "cost_usd_list": "39.999", "cost_usd_billed_est": ""}])
    ok = budget.Budget("r1", other / "raw", "M1", None, costs_csv=other / "costs.csv", git_commit="t")
    ok.before_call(s, 1, 0, 1000)
    m1 = tmp_path / "m1"  # M1 spend near its $110 cap: the cap refuses though the pieces have about $140 of room
    write_costs(m1 / "costs.csv", [{"milestone": "M1", "cost_usd_list": "109.999", "cost_usd_billed_est": ""}])
    near = budget.Budget("r1", m1 / "raw", "M1", None, costs_csv=m1 / "costs.csv", git_commit="t")
    with pytest.raises(llm.BudgetExceeded, match="M1 cap"):
        near.before_call(s, 1, 0, 1000)
    with pytest.raises(llm.BudgetExceeded, match="no hard cap"):
        new_budget(tmp_path / "m9", milestone="M9")
    b.api.set_config_error("HTTP 401")
    with pytest.raises(budget.SoftStop):
        b.before_call(s, 1, 0, 1000)  # a soft stop refuses new calls first


def test_unbatched_ledger_spend_of_other_runs_counts(tmp_path):
    s = specs()[0]
    other = new_budget(tmp_path, run_id="older")
    other.record_call(s, 1, 0, result())
    other.record_error(s, 2, 0, llm.LLMError("HTTP 503", maybe_billed=True, kind="server"), 60_000)
    records.close_jsonl()
    owed = result().cost_usd_list + budget.hard_bound_usd(s.proposer, 60_000)
    b = new_budget(tmp_path, run_id="newer")
    assert b.spend().total == pytest.approx(owed) and b.spend().milestone == pytest.approx(owed)
    assert budget.spend_summary(tmp_path / "raw", "M1", tmp_path / "costs.csv").total == pytest.approx(owed)


# planning ------------------------------------------------------------------------------------------------------------
PILOT = {"milestone": "M1", "namespace": "pilot", "draws": [0, 1],
         "instances": ["pool-000", "pool-003", "pool-007", "pool-029"], "n_val": [200, 2000, 20000], "arms": ["F1"],
         "K": 100, "proposer": DS_PROPOSER, "max_attempts": 150, "max_usd": 30.0,
         "groups": [{"experiment": "m1-pilot"},
                    {"experiment": "m1-probe", "instances": ["pool-002", "pool-004", "pool-006", "pool-008",
                                                             "pool-009", "pool-010", "pool-013", "pool-035"],
                     "n_val": [2000], "draws": [0]}]}


def test_the_planning_guard_reserves_the_pilot_and_names_the_loops_that_fit():
    cfg = config.parse_config(PILOT)
    spend = budget.Spend(0.0076, 0.0, 0.0, 0.0)
    pl = budget.plan(cfg.loops, {}, spend, cfg.max_usd, "M1")
    assert len(pl.per_loop) == 32 and pl.reserve == pytest.approx(26.7, abs=0.15) and pl.fits  # §7.3
    assert pl.limit == 30.0 and pl.cap == 110.0  # the M1 cap, $110 since 2026-10-22
    tight = budget.plan(cfg.loops, {}, spend, 20.0, "M1")
    per = 150 * budget.worst_call_usd(cfg.loops[0].proposer) * budget.RESERVE_FACTOR
    assert not tight.fits and tight.loops_fit == int((20.0 - 0.0076) // per) == 23
    assert "23 of these loops would fit" in tight.message()
    capped = budget.plan(cfg.loops, {}, budget.Spend(0.0, 0.0, 85.0, 85.0), None, "M1")  # the M1 cap binds
    assert not capped.fits and capped.room == pytest.approx(25.0)  # the $110 cap's room; the $500 pieces have $415
    pieced = budget.plan(cfg.loops, {}, budget.Spend(489.0, 0.0, 0.0, 0.0), None, "M1")  # other milestones' $489
    assert not pieced.fits and pieced.room == pytest.approx(11.0)  # the pieces bind: min(500 - 489, 110 - 0)
    done = budget.plan(cfg.loops[:1], {cfg.loops[0].loop_id: 100}, spend, 30.0, "M1")
    assert done.reserve == pytest.approx(50 * budget.worst_call_usd(cfg.loops[0].proposer) * 1.1)
    scripted = config.parse_config(config_dict())
    assert budget.plan(scripted.loops, {}, spend, None, "M1").reserve == 0.0


# batching and reconciliation -----------------------------------------------------------------------------------------
def _calls(b, s, n=3):
    for a in range(1, n + 1):
        b.record_call(s, a, 0, result())


def test_two_phase_batching_survives_a_crash_between_the_append_and_the_commit(tmp_path, monkeypatch):
    s = specs()[0]
    b = new_budget(tmp_path)
    _calls(b, s)
    real = budget.Ledger.append

    def crash_on_commit(self, rec):
        if rec.get("type") == "batch_committed":
            raise Crash("after the costs.csv append")
        return real(self, rec)

    monkeypatch.setattr(budget.Ledger, "append", crash_on_commit)
    with pytest.raises(Crash):
        b.batch()
    monkeypatch.setattr(budget.Ledger, "append", real)
    records.close_jsonl()
    assert len(costs_rows(tmp_path / "costs.csv")) == 1
    b2 = new_budget(tmp_path)  # a new session: the same run's ledger
    assert len(b2.ledger.pending) == 1 and not b2.ledger.committed
    assert b2.spend().total == pytest.approx(2 * 3 * result().cost_usd_list)  # counted twice until committed: safe
    rec = b2.reconcile([s])
    assert rec == {"calls_added": 0, "worst_cases_added": 0, "pending_committed": 1, "rows_appended": 0}
    assert len(costs_rows(tmp_path / "costs.csv")) == 1  # the row was not appended again
    assert b2.spend().total == pytest.approx(3 * result().cost_usd_list)
    assert b2.reconcile([s]) == {"calls_added": 0, "worst_cases_added": 0, "pending_committed": 0, "rows_appended": 0}


def test_a_crash_before_the_append_appends_the_rows_at_reconciliation(tmp_path, monkeypatch):
    s = specs()[0]
    b = new_budget(tmp_path)
    _calls(b, s, 2)

    def crash(path, rows):
        raise Crash("before the costs.csv append")

    real = budget.append_rows
    monkeypatch.setattr(budget, "append_rows", crash)
    with pytest.raises(Crash):
        b.batch()
    monkeypatch.setattr(budget, "append_rows", real)
    records.close_jsonl()
    b2 = new_budget(tmp_path)
    assert b2.reconcile([s])["pending_committed"] == 1
    rows = costs_rows(tmp_path / "costs.csv")
    assert len(rows) == 1 and rows[0]["n_calls"] == "2" and rows[0]["notes"].startswith("batch b")


def test_a_torn_costs_csv_tail_is_cut_before_appending(tmp_path):
    path = write_costs(tmp_path / "costs.csv", [{"milestone": "M0", "cost_usd_list": "0.5"}])
    head = path.read_bytes()
    with path.open("ab") as f:
        f.write(b"2026-10-04T00:00:00+00:00,torn")
    b = new_budget(tmp_path)
    _calls(b, specs()[0], 1)
    b.batch()
    data = path.read_bytes()
    assert data.startswith(head) and b"torn" not in data and data.endswith(b"\n")
    assert len(costs_rows(path)) == 2


@pytest.mark.parametrize("tear", ["newline", "notes"])
def test_a_row_of_the_pending_batch_torn_after_its_token_is_appended_again(tmp_path, monkeypatch, tear):
    """F1/B3-01: a crash that tears the pending batch's own row after its ``batch <id> row j/n;`` token (all but the
    final newline, or inside the notes) must not count the row as present: the torn line is not a row, so
    reconciliation cuts it and appends the row again, exactly once, and spend never drops."""
    s = specs()[0]
    b = new_budget(tmp_path)
    b.record_call(s, 1, 0, result(prompt=40_000, completion=16_000))
    owed = sum(budget.cost(r) for r in b.ledger.calls.values())
    real = budget.append_rows

    def torn(path, rows):
        real(path, rows)
        data = Path(path).read_bytes()
        cut = len(data) - 1 if tear == "newline" else data.index(b" row 1/1;") + len(b" row 1/1; calls")
        Path(path).write_bytes(data[:cut])
        raise Crash("during the costs.csv write")

    monkeypatch.setattr(budget, "append_rows", torn)
    with pytest.raises(Crash):
        b.batch()
    monkeypatch.setattr(budget, "append_rows", real)
    records.close_jsonl()
    path = tmp_path / "costs.csv"
    assert costs_rows(path) and llm.csv_rows(path) == []  # csv reads the torn line; csv_rows does not
    b2 = new_budget(tmp_path)
    assert b2.spend().total == pytest.approx(owed)  # the pending batch's calls are unbatched until committed
    assert b2.reconcile([s])["pending_committed"] == 1
    rows = costs_rows(path)
    bid = next(iter(b2.ledger.pending))
    assert len(rows) == 1 and rows[0]["notes"].startswith(f"batch {bid} row 1/1;") and rows[0]["n_calls"] == "1"
    assert path.read_bytes().endswith(b"\n") and b2.spend().total == pytest.approx(owed)
    b2.record_call(s, 2, 0, result())
    b2.batch()  # a later append keeps the row
    assert sum(budget.row_spend(r) for r in costs_rows(path)) == pytest.approx(
        sum(budget.cost(r) for r in b2.ledger.calls.values()))


def test_batching_never_lowers_recorded_spend(tmp_path):
    """F9/B3-07/integrity F8: a row records the sum of its calls' own spend (each the larger of list and provider
    cost), so mixing calls priced above and below list, and worst cases without a provider cost, loses nothing."""
    s = specs()[0]
    b = new_budget(tmp_path)
    above, below = result(cost=0.01), result(cost=1e-7)
    assert above.cost_usd_provider > above.cost_usd_list and below.cost_usd_provider < below.cost_usd_list
    b.record_call(s, 1, 0, above)
    b.record_call(s, 2, 0, below)
    b.record_unknown(s, 3, 0, 60_000, "HTTP 503")
    owed = sum(budget.cost(r) for r in b.ledger.calls.values())
    assert b.spend().total == pytest.approx(owed)
    rows = b.batch()
    assert len(rows) == 1 and b.spend().total == pytest.approx(owed)
    assert sum(budget.row_spend(r) for r in costs_rows(tmp_path / "costs.csv")) == pytest.approx(owed)
    assert "billed = per-call max(list, provider)" in rows[0]["notes"] and "(2 of 3 calls)" in rows[0]["notes"]


def test_a_response_without_usage_is_recorded_at_the_hard_bound(tmp_path):
    """B3-05/integrity F4: a billed 200 that reports no input tokens is never free: usable or mismatched, a ``call``
    at the call's hard bound (flagged); a bad response, a worst-case ``call_unknown``."""
    s = specs()[0]
    body = chat_body(content="SUMMARY: x")
    del body["usage"]
    r = llm.parse_response(body, DS_MODEL, "default", "medium", 1.0, 16000)
    assert r.problem is None and llm.USAGE_MISSING in r.flags and r.cost_usd_list == 0.0
    b = new_budget(tmp_path)
    b.record_call(s, 1, 0, r, 50_000)
    rec = b.ledger.calls[budget.call_id(s.loop_id, 1, 0)]
    assert rec["type"] == "call" and rec["cost_usd"] == pytest.approx(budget.hard_bound_usd(s.proposer, 50_000))
    zero = llm.parse_response(chat_body(prompt=0, completion=0, model="other"), DS_MODEL, "default", "medium", 1.0,
                              16000, expected_models=frozenset({DS_MODEL}))
    b.record_call(s, 2, 0, zero, 50_000)
    assert b.ledger.calls[budget.call_id(s.loop_id, 2, 0)]["cost_usd"] == pytest.approx(rec["cost_usd"])
    bad = llm.parse_response({"model": DS_MODEL, "choices": [], "usage": {"completion_tokens": 3}}, DS_MODEL,
                             "default", "medium", 1.0, 16000)
    b.record_call(s, 3, 0, bad, 50_000)
    assert b.ledger.calls[budget.call_id(s.loop_id, 3, 0)]["type"] == "call_unknown"
    rows = b.batch()
    assert llm.USAGE_MISSING in rows[0]["notes"]


def test_reconciliation_survives_an_unreadable_stored_response(tmp_path):
    """B3-04/integrity F9: a stored body the parser reads as malformed is still priced from what it holds, and one
    that cannot be re-parsed at all gets a worst-case record; reconciliation never wedges on a raw file."""
    s = specs()[0]
    b = new_budget(tmp_path)
    ad = b.dir / "loops" / s.loop_id / "attempts" / "a0001"
    ad.mkdir(parents=True)
    body = chat_body(content="SUMMARY: x")
    body["usage"]["completion_tokens_details"] = "n/a"
    p = providers.call_params(s.proposer)
    records.write_json(ad / "response-0.json", llm.stored_response(0, body, 1.0, p, providers.DEEPINFRA,
                                                                    frozenset({DS_MODEL}), 50_000), tmp_path / "tmp")
    gone = llm.stored_response(1, chat_body(), 1.0, p, providers.DEEPINFRA, None, 50_000)
    gone["call"]["provider"] = "retired-provider"
    records.write_json(ad / "response-1.json", gone, tmp_path / "tmp")
    assert b.reconcile_attempt(s, ad) == (1, 1)
    calls = {r["try"]: r for r in b.ledger.attempt(s.loop_id, 1)}
    assert calls[0]["type"] == "call" and calls[0]["input_tokens"] == 6000 and calls[0]["reasoning_tokens"] == 0
    assert calls[1]["type"] == "call_unknown" and "unreadable" in calls[1]["reason"]
    assert b.reconcile_attempt(s, ad) == (0, 0)


def test_a_failed_ledger_append_never_batches_calls_twice(tmp_path, monkeypatch):
    """Integrity F11: an append that fails after its line reached the disk (an fsync error) re-reads the ledger, so
    the on-disk pending batch's calls are not batched again under a new id; its rows go to costs.csv once."""
    s = specs()[0]
    b = new_budget(tmp_path)
    _calls(b, s, 2)
    owed = sum(budget.cost(r) for r in b.ledger.calls.values())
    real = records.append_jsonl

    def fsync_fails(path, rec):
        real(path, rec)
        if rec.get("type") == "batch_pending":
            raise OSError("fsync failed after the write")

    monkeypatch.setattr(records, "append_jsonl", fsync_fails)
    with pytest.raises(OSError):
        b.batch()
    monkeypatch.setattr(records, "append_jsonl", real)
    assert len(b.ledger.open_batches()) == 1  # the line on disk is known
    b.batch()  # the session's exit batch: commits the open batch, batches nothing twice
    records.close_jsonl()
    b2 = new_budget(tmp_path)
    b2.reconcile([s])
    rows = costs_rows(tmp_path / "costs.csv")
    assert len(rows) == 1 and rows[0]["n_calls"] == "2"
    assert sum(budget.row_spend(r) for r in rows) == pytest.approx(owed) == b2.spend().total


def test_a_costs_csv_that_lost_committed_rows_is_counted_and_refused(loop_data, tmp_path, monkeypatch):
    """Integrity F2: if costs.csv loses the rows of a committed batch (a checkout restored an older costs.csv before
    the results branch merged), those calls still count as spend, the plan does not fit, and a paid start and
    ``runner reconcile`` refuse before appending anything."""
    s = specs()[0]
    path = tmp_path / "costs.csv"
    b = new_budget(tmp_path)
    _calls(b, s, 2)
    b.batch()
    b.record_call(s, 3, 0, result())  # and a batch left pending by a crash before its append
    b.ledger.append({"type": "batch_pending", "batch_id": "bpending", "loop_id": s.loop_id,
                     "call_ids": [budget.call_id(s.loop_id, 3, 0)], "utc": records.utc_now(),
                     "rows": budget.batch_rows([b.ledger.calls[budget.call_id(s.loop_id, 3, 0)]], "r1", "M1",
                                               "bpending", 0.0, "t")})
    owed = sum(budget.cost(r) for r in b.ledger.calls.values())
    records.close_jsonl()
    path.write_text(",".join(llm.COLUMNS) + "\n", encoding="utf-8", newline="")  # main's older costs.csv
    sp = budget.spend_summary(tmp_path / "raw", "M1", path)
    assert sp.total == pytest.approx(owed) and len(sp.lost_batches) == 1 and sp.lost_batches[0].startswith("r1/b")
    assert new_budget(tmp_path, run_id="r2").spend().total == pytest.approx(owed)  # another run sees them
    records.close_jsonl()
    pl = budget.plan(specs(), {}, sp, 5.0, "M1")
    assert not pl.fits and "lacks the rows" in pl.message()
    with pytest.raises(runner.RunRefused, match="lacks the rows"):
        runner.reconcile(["r1"], runner.Roots(raw=tmp_path / "raw", costs_csv=path))
    monkeypatch.setattr(runner, "refuse_unsupported", lambda loops, fake: None)
    bypass_sandbox_gates(monkeypatch.setattr)
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "t", "git_dirty_tracked": False,
                                                               "git_untracked_code": False})
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    rts = replace(roots(tmp_path), costs_csv=path, env_file=tmp_path / "missing.env")
    with pytest.raises(runner.RunRefused, match="lacks the rows"):
        runner.Session(config.parse_config(config_dict(**PAID)), "p9", runner.Options(), rts, loop_data).run()
    assert path.read_text(encoding="utf-8").count("\n") == 1  # nothing appended
    assert not (rts.committed / "p9" / "meta.json").exists()


def test_one_row_per_loop_and_session_split_by_provider_model_tier_and_effort(tmp_path):
    s1, s2 = specs(2)
    b = new_budget(tmp_path)
    loop_dir = b.dir / "loops" / s1.loop_id
    for a, cpu in ((1, 1800.0), (2, 1800.0)):  # committed attempts' CPU goes on the batch's first row
        records.append_jsonl(loop_dir / "proposals.jsonl", {"a": a, "cpu_seconds": cpu})
    b.record_call(s1, 1, 0, result(tier="flex"))  # served flex: priced and batched as flex
    b.record_call(s1, 2, 0, result())
    b.record_unknown(s1, 2, 1, 50_000, "crash")
    b.record_call(s2, 1, 0, result(cost=1e-6))
    rows = b.batch()
    assert len(rows) == 3 and [r["experiment"] for r in rows] == ["m1-test"] * 3
    by_loop = {}
    for r in rows:
        by_loop.setdefault(r["n_val"], []).append(r)
    r1, r2 = sorted(by_loop[200], key=lambda r: r["service_tier"])
    assert (r1["service_tier"], r1["n_calls"], r2["service_tier"], r2["n_calls"]) == ("default", 2, "flex", 1)
    assert "1 worst-case" in r1["notes"] and r1["notes"].split(";")[0].endswith(("row 1/2", "row 2/2"))
    assert {r1["cpu_core_hours"], r2["cpu_core_hours"]} == {1.0, 0.0}
    assert by_loop[2000][0]["n_calls"] == 1 and by_loop[2000][0]["draw"] == "pilot:0"
    csv_rows = costs_rows(tmp_path / "costs.csv")
    assert list(csv_rows[0]) == llm.COLUMNS and len(csv_rows) == 3
    assert {r["provider"] for r in csv_rows} == {"deepinfra"} and {r["milestone"] for r in csv_rows} == {"M1"}
    ledger_total = sum(budget.cost(r) for r in b.ledger.calls.values())
    assert sum(budget.row_spend(r) for r in csv_rows) == pytest.approx(ledger_total)
    assert b.batch() == []  # nothing left
    b.record_call(s1, 3, 0, result())  # a later session's calls: a new row
    assert len(b.batch([s1.loop_id])) == 1 and len(costs_rows(tmp_path / "costs.csv")) == 4


def test_two_providers_with_the_same_model_id_are_priced_separately(tmp_path, monkeypatch):
    other = replace(providers.DEEPINFRA, name="other", prices={(DS_MODEL, "default"): providers.Price(1.0, None, 2.0)},
                    price_source_date="2026-10-03")
    monkeypatch.setitem(providers.REGISTRY, "other", other)
    usage = dict(prompt=10_000, completion=2_000, cached=4_000, reasoning=0)
    a = llm.parse_response(chat_body(**usage), DS_MODEL, None, "medium", 1.0, 16000)
    o = llm.parse_response(chat_body(**usage), DS_MODEL, None, "medium", 1.0, 16000, other)
    assert a.cost_usd_list == pytest.approx((6_000 * 0.06 + 4_000 * 0.015 + 2_000 * 0.18) / 1e6)
    assert o.cost_usd_list == pytest.approx((10_000 * 1.0 + 2_000 * 2.0) / 1e6)  # null cached: the input price
    assert llm.worst_case_usd(DS_MODEL, 1, 100, 100, other) != llm.worst_case_usd(DS_MODEL, 1, 100, 100)
    s_di = specs()[0]
    s_ot = replace(s_di, proposer=replace(s_di.proposer, provider="other", label="other"))
    b = new_budget(tmp_path)
    b.record_call(s_di, 1, 0, a)
    b.record_call(s_ot, 1, 0, o)
    rows = {r["provider"]: r for r in b.batch()}
    assert set(rows) == {"deepinfra", "other"} and rows["other"]["price_source_date"] == "2026-10-03"
    assert float(rows["other"]["cost_usd_list"]) == pytest.approx(o.cost_usd_list)
    assert float(rows["deepinfra"]["cost_usd_list"]) == pytest.approx(a.cost_usd_list)


def test_a_null_cached_price_is_billed_at_the_input_price():
    assert llm.cost_usd(OSS, None, 10_000, 4_000, 1_000) == pytest.approx((10_000 * 0.037 + 1_000 * 0.17) / 1e6)
    assert llm.worst_case_usd(OSS, 1, 10_000, 1_000) == pytest.approx((10_000 * 0.037 + 1_000 * 0.17) / 1e6)


# reconciliation of a paid loop (faked urlopen) -----------------------------------------------------------------------
def paid_kit(tmp_path, loop_data, monkeypatch, script=(), run_id="r1"):
    kit = LoopKit(tmp_path, loop_data, PAID, run_id=run_id)
    reply = fixture_reply("valid_logistic_c.md")
    fake = FakeAPI(script, default=("body", chat_body(content=reply)))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    return kit, fake


def attach(kit, tmp_path):
    b = budget.Budget(kit.run_id, kit.roots.raw, "M1", 5.0, costs_csv=tmp_path / "costs.csv", git_commit="test")
    kit.env.budget = b
    return b, LLMProposer(kit.spec.proposer, b, FAKE_KEY, sleep=lambda s: None)


def test_reconciliation_adds_the_record_a_crash_after_the_response_skipped(loop_data, tmp_path, monkeypatch):
    kit, fake = paid_kit(tmp_path, loop_data, monkeypatch)
    b, p = attach(kit, tmp_path)
    with pytest.raises(Crash):
        kit.loop(p, fault=crash_at("after_response", 2)).run()
    ad = kit.loop_dir() / "attempts" / "a0002"
    assert (ad / "response-0.json").exists() and not b.ledger.has(budget.call_id(kit.spec.loop_id, 2, 0))
    assert len(fake.requests) == 2
    kit.kill()
    b2, p2 = attach(kit, tmp_path)  # a new session
    rec = b2.reconcile([kit.spec])
    assert rec["calls_added"] == 1 and rec["worst_cases_added"] == 0 and rec["rows_appended"] == 1
    assert b2.ledger.calls[budget.call_id(kit.spec.loop_id, 2, 0)]["source"] == "reconciled"
    info = kit.loop(p2).run()
    assert info["exit_reason"] == "done" and len(fake.requests) == 2  # the paid response was reused, not re-sent
    recs = kit.records()
    a2 = recs[2]
    assert a2["call_ids"] == [budget.call_id(kit.spec.loop_id, 2, 0)] and a2["tries"] == 1
    assert a2["llm_cost_usd"] == pytest.approx(a2["cost_usd_list"]) and a2["cost_usd_list"] > 0
    assert a2["provider"] == "deepinfra"
    assert a2["model_returned"] == DS_MODEL and a2["input_tokens"] == 6000 and a2["prompt_bytes"] > 0
    b2.batch()
    ids = [r["call_id"] for r in budget.Ledger(b2.dir / budget.LEDGER, owner=False).calls.values()]
    assert len(ids) == len(set(ids)) == 2
    total = sum(budget.row_spend(r) for r in costs_rows(tmp_path / "costs.csv"))
    assert total == pytest.approx(sum(r["llm_cost_usd"] for r in recs))


def test_a_crash_during_the_call_gets_one_worst_case_record(loop_data, tmp_path, monkeypatch):
    kit, fake = paid_kit(tmp_path, loop_data, monkeypatch, script=[("raise", Crash("killed during the call"))])
    b, p = attach(kit, tmp_path)
    with pytest.raises(Crash):
        kit.loop(p).run()
    kit.kill()
    b2, p2 = attach(kit, tmp_path)
    assert b2.reconcile([kit.spec])["worst_cases_added"] == 1
    assert b2.reconcile([kit.spec])["worst_cases_added"] == 0  # idempotent by call id
    assert kit.loop(p2).run()["exit_reason"] == "done"
    a1 = kit.records()[1]
    worst = budget.hard_bound_usd(kit.spec.proposer, a1["prompt_bytes"])
    assert a1["call_ids"] == [budget.call_id(kit.spec.loop_id, 1, i) for i in (0, 1)] and a1["tries"] == 2
    assert a1["llm_cost_usd"] == pytest.approx(worst + a1["cost_usd_list"])
    assert json.loads((kit.loop_dir() / "attempts" / "a0001" / "request.json").read_text())["try"] == 1


def test_the_budget_guard_stops_a_paid_loop(loop_data, tmp_path, monkeypatch):
    kit, fake = paid_kit(tmp_path, loop_data, monkeypatch)
    b = budget.Budget(kit.run_id, kit.roots.raw, "M1", 0.0001, costs_csv=tmp_path / "costs.csv", git_commit="t")
    kit.env.budget = b
    info = kit.loop(LLMProposer(kit.spec.proposer, b, FAKE_KEY)).run()
    assert info["exit_reason"] == "budget" and not info["done"] and fake.requests == []
    assert not (kit.loop_dir() / "attempts" / "a0001" / "request.json").exists()  # nothing sent, nothing owed


def test_a_paid_loop_needs_the_budget(loop_data, tmp_path):
    kit = LoopKit(tmp_path, loop_data, PAID)
    with pytest.raises(ValueError, match="budget"):
        kit.loop(LLMProposer(kit.spec.proposer, _Stub(), FAKE_KEY))


class _Stub:
    api = budget.ApiState()


# the runner ----------------------------------------------------------------------------------------------------------
def test_one_paid_runner_at_a_time(tmp_path):
    lock = budget.take_paid_lock(tmp_path)
    with pytest.raises(budget.PaidLockHeld):
        budget.take_paid_lock(tmp_path)
    with pytest.raises(runner.RunRefused, match="another paid runner"):
        runner.reconcile(["x"], runner.Roots(raw=tmp_path))
    assert budget.release_paid_lock(lock) and not lock.exists()


def test_the_runner_refuses_llm_loops_without_a_passing_red_team(loop_data, tmp_path, monkeypatch):
    """§9.1 item 8: llm loops run in the real sandbox only once the paid-run gate passes; the refusal comes before
    paid.lock and before any committed file. --fake-sandbox with an llm proposer stays refused."""
    rts = replace(roots(tmp_path), redteam=tmp_path / "redteam")
    monkeypatch.setattr(runner.Session, "_git", lambda self: {"git_commit": "test", "git_dirty_tracked": False,
                                                               "git_untracked_code": False})
    path = tmp_path / "paid.json"
    path.write_text(json.dumps(config_dict(**PAID)), encoding="utf-8")
    with pytest.raises(runner.RunRefused, match="paid-run gate"):
        runner.main(["run", "--config", str(path), "--run-id", "x"], roots=rts, data=loop_data)
    with pytest.raises(runner.RunRefused, match="scripted replies only"):
        runner.main(["run", "--config", str(path), "--run-id", "x", "--fake-sandbox"], roots=rts, data=loop_data)
    assert not (rts.raw / "paid.lock").exists()
    assert not (rts.committed / "x" / "meta.json").exists() and not (rts.committed / "x" / "partition.json").exists()


def test_the_budget_subcommand_reads_no_key(tmp_path, capsys):
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(PILOT), encoding="utf-8")
    assert runner.main(["budget", "--config", str(path)], roots=rts) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paid_loops"] == 32 and out["fits"] and out["M1_cap_usd"] == 110.0
    stage = tmp_path / "stage1.txt"
    stage.write_text("pilot-pool-000-d0-n200-F1-D1-K100-ds\n", encoding="utf-8")
    assert runner.main(["budget", "--config", str(path), "--only-file", str(stage)], roots=rts) == 0
    assert json.loads(capsys.readouterr().out)["paid_loops"] == 1
    path.write_text(json.dumps(dict(PILOT, max_usd=5.0)), encoding="utf-8")
    assert runner.main(["budget", "--config", str(path)], roots=rts) == 1
    assert "would fit" in capsys.readouterr().err
    scripted = tmp_path / "scripted.json"
    scripted.write_text(json.dumps(config_dict()), encoding="utf-8")
    assert runner.main(["budget", "--config", str(scripted)], roots=rts) == 0
    assert not (tmp_path / "costs.csv").exists()


def test_the_reconcile_subcommand(loop_data, tmp_path, monkeypatch, capsys):
    kit, fake = paid_kit(tmp_path, loop_data, monkeypatch, run_id="r9")
    b, p = attach(kit, tmp_path)
    with pytest.raises(Crash):
        kit.loop(p, fault=crash_at("after_response", 1)).run()
    kit.kill()
    rts = replace(kit.roots, costs_csv=tmp_path / "costs.csv")
    assert runner.main(["reconcile", "--run-id", "r9"], roots=rts) == 0
    out = json.loads(capsys.readouterr().out)["r9"]
    assert out["calls_added"] == 1 and out["rows_appended"] == 1
    assert runner.main(["reconcile", "--all"], roots=rts) == 0
    assert json.loads(capsys.readouterr().out)["r9"]["rows_appended"] == 0  # idempotent
    assert len(costs_rows(tmp_path / "costs.csv")) == 1
    assert not (kit.roots.raw / "paid.lock").exists() and not (kit.roots.raw / "r9" / "run.lock").exists()


def test_a_paid_session_end_to_end_on_the_fake_sandbox(loop_data, tmp_path, monkeypatch, capfd):
    """The runner's paid path with the sandbox gates bypassed in this test only (fake sandbox, no red-team run):
    paid.lock, keys, reconciliation, the planning guard, the per-call guard, one costs.csv row per loop at its end,
    meta's ledger totals."""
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
    fake = FakeAPI((), default=("body", chat_body(content=fixture_reply("valid_logistic_c.md"))))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")
    cfg = config.parse_config(config_dict(**{**PAID, "K": [2, 3]}))  # two loops on the test draw
    s = runner.Session(cfg, "paid1", runner.Options(), rts, loop_data)
    out = s.run()
    assert out["exit_reason"] == "done" and len(fake.requests) == 5
    rows = costs_rows(tmp_path / "costs.csv")
    assert len(rows) == 2 and sorted(r["n_calls"] for r in rows) == ["2", "3"]  # one row per loop
    assert not (rts.raw / "paid.lock").exists()
    meta = records.read_json(rts.committed / "paid1" / "meta.json")
    assert meta["final"]["models_returned"] == [DS_MODEL] and meta["final"]["tokens"]["input_tokens"] == 5 * 6000
    assert meta["final"]["ledger_cost_usd"] == pytest.approx(sum(budget.row_spend(r) for r in rows))
    kinds = [r["type"] for r in records.read_jsonl(rts.committed / "paid1" / "sessions.jsonl")]
    assert kinds[:3] == ["start", "reconcile", "budget"] and kinds[-1] == "exit"
    st = records.read_json(rts.raw / "paid1" / "status.json")
    assert st["runner"]["spent_usd"] > 0 and st["runner"]["reserved_usd"] > 0
    assert runner.Session(cfg, "paid1", runner.Options(), rts, loop_data).run()["exit_reason"] == "done"
    assert len(costs_rows(tmp_path / "costs.csv")) == 2 and len(fake.requests) == 5  # nothing new owed or sent
    captured = capfd.readouterr()
    assert FAKE_KEY not in captured.out + captured.err
    assert [p for p in tmp_path.rglob("*") if p.is_file() and FAKE_KEY.encode() in p.read_bytes()] == []


def test_the_paid_start_refuses_a_dirty_tree_a_missing_key_and_an_overdrawn_budget(loop_data, tmp_path, monkeypatch):
    """... and a refused session writes no committed file (F5, §8.7): the meta start block and partition.json are
    written only by the first session that runs, so a refusal never fixes the run's commit and dirty flags."""
    monkeypatch.setattr(runner, "refuse_unsupported", lambda loops, fake: None)
    # its own empty red-team root: the repo's results/redteam may hold a run that passes the gate
    rts = replace(roots(tmp_path), costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env",
                  redteam=tmp_path / "redteam")
    cfg = config.parse_config(config_dict(**PAID))
    clean = {"git_commit": "t", "git_dirty_tracked": False, "git_untracked_code": False}

    def refused(config_, run_id, match):
        with pytest.raises(runner.RunRefused, match=match):
            runner.Session(config_, run_id, runner.Options(), rts, loop_data).run()
        assert not (rts.raw / "paid.lock").exists()  # released on refusal
        assert [p.name for p in (rts.committed / run_id).iterdir() if p.stat().st_size] == []
        assert not (rts.committed / run_id / "meta.json").exists()

    monkeypatch.setattr(runner.Session, "_git", lambda self: dict(clean, git_commit="dirty", git_dirty_tracked=True,
                                                                  dirty_reasons=["changed: harness/x.py"]))
    refused(cfg, "p1", "clean tree")
    monkeypatch.setattr(runner.Session, "_git", lambda self: clean)
    refused(replace(cfg), "p0", "paid-run gate")  # no red-team run passes (§9.1 item 8): before paid.lock
    bypass_sandbox_gates(monkeypatch.setattr)
    refused(cfg, "p2", "DEEPINFRA_API_KEY is not set")
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    refused(config.parse_config(config_dict(**dict(PAID, max_usd=0.001))), "p3", "would fit")
    refused(config.parse_config(config_dict(**dict(PAID, proposer={**DS_PROPOSER, "model": OSS}))), "p4", "not pinned")
    stop = runner.stop("p1", rts)  # a refused session leaves STOP alone; the session that runs removes it
    lock = budget.take_paid_lock(rts.raw)
    with pytest.raises(runner.RunRefused, match="another paid runner"):
        runner.Session(cfg, "p1", runner.Options(), rts, loop_data).run()
    budget.release_paid_lock(lock)
    assert stop.exists()
    # the run refused while dirty now starts clean: its start block records the session that ran
    meta_git = {}

    def first_meta(self, every, pins, git):
        meta_git.update(git)
        raise runner.RunRefused("stop here: the start block is being written")

    monkeypatch.setattr(runner.Session, "_meta_start", first_meta)
    with pytest.raises(runner.RunRefused, match="stop here"):
        runner.Session(cfg, "p1", runner.Options(), rts, loop_data).run()
    assert meta_git["git_dirty_tracked"] is False and meta_git["git_commit"] == "t" and not stop.exists()
    assert records.read_json(rts.committed / "p1" / "partition.json")["git_commit"] == "t"


def test_the_spec_pins_the_registry_returned_model_set(loop_data, monkeypatch):
    """Integrity F6 (§7.1, §8.2): an llm loop whose config leaves expected_returned_model unset gets the registry's
    pinned set in its spec, so spec.json, the resume check and the experiment key carry what the loop accepts, and a
    registry edit between sessions is a SpecMismatch, not a silent change."""
    cfg = config.parse_config(config_dict(**PAID))
    pinned, _ = runner.pin_specs(list(cfg.loops), loop_data)
    p = pinned[0].proposer
    assert cfg.loops[0].proposer.expected_returned_model is None and p.expected_returned_model == (DS_MODEL,)
    assert providers.expected_models(p) == frozenset({DS_MODEL})
    assert config.experiment_key(pinned[0])["proposer"]["expected_returned_model"] == [DS_MODEL]
    monkeypatch.setitem(providers.DEEPINFRA.expected_returned_model, DS_MODEL, frozenset({DS_MODEL, "x/snapshot"}))
    again, _ = runner.pin_specs(list(cfg.loops), loop_data)
    assert again[0].proposer.expected_returned_model == (DS_MODEL, "x/snapshot")
    with pytest.raises(config.SpecMismatch, match="proposer"):
        config.check_resume(pinned[0].to_json(), again[0])
    unpinned = config.parse_config(config_dict(**dict(PAID, proposer={**DS_PROPOSER, "model": OSS})))
    assert runner.pin_specs(list(unpinned.loops), loop_data)[0][0].proposer.expected_returned_model is None
    scripted = config.parse_config(config_dict())
    assert runner.pin_specs(list(scripted.loops), loop_data)[0][0].proposer.expected_returned_model is None


def test_the_gate_soft_stops_and_probes_the_network(loop_data, tmp_path):
    # an emptied list keeps failing: with no sleep between probes, 1,000 of them can take less than the 0.05 s
    # deadline on an idle machine (about 47 ms measured on the N100 on 2026-10-08), and pop() would then raise
    s = runner.Session(config.parse_config(config_dict(**PAID)), "g1", runner.Options(), roots(tmp_path), loop_data,
                       network_probe=lambda: probes.pop(0) if probes else False)
    s.budget = new_budget(tmp_path, run_id="g1")
    s.network_probe_s, s.network_max_s = 0.0, 0.05
    probes = [False, True]
    s.budget.api.set_network(True)
    assert s.gate() is None and not s.budget.api.network_down  # back up after one failed probe
    probes = [False] * 1000
    s.budget.api.set_network(True)
    assert s.gate() == "network unavailable" and s.gate() == "network unavailable"
    s.network_failed = False
    s.budget.api.set_network(False)
    s.budget.api.set_config_error("HTTP 401")
    assert s.gate() == "api config"


def test_the_network_wait_has_one_session_deadline_and_honours_the_time_limit(loop_data, tmp_path):
    """B3-03 (§7.2): loop threads queued behind the probing thread share its deadline (60 minutes per outage for the
    session, not per thread), and the session's time limit ends the wait."""
    cfg = config.parse_config(config_dict(**PAID))
    s = runner.Session(cfg, "g2", runner.Options(), roots(tmp_path), loop_data, network_probe=lambda: False)
    s.budget = new_budget(tmp_path, run_id="g2")
    s.network_probe_s, s.network_max_s = 0.02, 0.4
    s.budget.api.set_network(True)
    out = {}

    def gate(i):
        t0 = time.monotonic()
        out[i] = (s.gate(), time.monotonic() - t0)

    threads = [threading.Thread(target=gate, args=(i,)) for i in range(4)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert [r for r, _ in out.values()] == ["network unavailable"] * 4
    assert time.monotonic() - t0 < 1.2  # one 0.4 s wait, not four in a row
    records.close_jsonl()
    s2 = runner.Session(cfg, "g3", runner.Options(max_minutes=0.002), roots(tmp_path), loop_data,
                        network_probe=lambda: False)  # a 0.12 s time limit
    s2.budget = new_budget(tmp_path, run_id="g3")
    s2.network_probe_s, s2.network_max_s = 0.02, 30.0
    s2.budget.api.set_network(True)
    t0 = time.monotonic()
    assert s2.gate() == "time limit" and time.monotonic() - t0 < 5.0
    s2.budget.api.set_network(False)
    probes = [False, True]
    s3 = runner.Session(cfg, "g4", runner.Options(), roots(tmp_path), loop_data, network_probe=lambda: probes.pop(0))
    s3.budget = new_budget(tmp_path, run_id="g4")
    s3.network_probe_s, s3.network_max_s = 0.0, 5.0
    s3.budget.api.set_network(True)
    assert s3.gate() is None and s3._net_deadline is None  # back up: the next outage gets a fresh deadline


# the smoke tool is a paid runner (F2, F3, F4) -----------------------------------------------------------------------
CLEAN = {"git_commit": "t", "git_dirty_tracked": False, "git_untracked_code": False}


def smoke_roots(tmp_path) -> llm_smoke.Roots:
    return llm_smoke.Roots(out=tmp_path / "llm-smoke", raw=tmp_path / "raw-smoke", loops_raw=tmp_path / "raw",
                           costs_csv=tmp_path / "costs.csv", env_file=tmp_path / "missing.env")


def test_the_smoke_tool_runs_as_a_paid_runner(tmp_path, monkeypatch, capsys):
    """The smoke tool takes paid.lock (one costs.csv writer, no loop runner spending meanwhile), checks the git-state
    rule (untracked results such as results/ref-hpo/ do not block it; untracked code does), counts every paid run's
    unbatched ledger spend and the milestone's cap, writes its rows under --milestone (default M1) through the
    durable writer, and records a response without usage at its worst case."""
    monkeypatch.setenv("DEEPINFRA_API_KEY", FAKE_KEY)
    reply = "SUMMARY: s\n```python\ndef fit(X, y, seed):\n    return 1\n\ndef predict_proba(m, X):\n    return X\n```\n"
    no_usage = chat_body(content="OK")
    del no_usage["usage"]
    fake = FakeAPI([("body", no_usage)], default=("body", chat_body(content=reply)))
    monkeypatch.setattr(llm.urllib.request, "urlopen", fake)
    rts = smoke_roots(tmp_path)
    lock = budget.take_paid_lock(rts.loops_raw)
    with pytest.raises(SystemExit, match="another paid runner"):
        llm_smoke.main(["--run-id", "s1"], roots=rts, git_state=lambda: CLEAN)
    budget.release_paid_lock(lock)
    with pytest.raises(SystemExit, match="clean tree"):
        llm_smoke.main(["--run-id", "s1"], roots=rts, git_state=lambda: dict(
            CLEAN, git_untracked_code=True, untracked_code=["harness/x.py"]))
    assert fake.requests == []
    worst = sum(llm.reply_bound_usd(DS_MODEL, c["input_bound"], c["max_tokens"])  # BRK-1: a redirect's price too
                for c in llm_smoke.suite_calls("smoke", providers.DEEPINFRA, DS_MODEL, None))
    s = specs()[0]
    other = new_budget(tmp_path, run_id="paid-run")  # a loop run's unbatched worst case counts
    other.record_unknown(s, 1, 0, 72_500, "crash during the call")
    records.close_jsonl()
    owed = budget.hard_bound_usd(s.proposer, 72_500)
    real_piece = llm.APPROVED_USD
    monkeypatch.setattr(llm, "APPROVED_USD", worst + owed * 0.5)
    with pytest.raises(llm.BudgetExceeded, match="approved"):
        llm_smoke.main(["--run-id", "s1"], roots=rts, git_state=lambda: CLEAN)
    monkeypatch.setattr(llm, "APPROVED_USD", real_piece)
    # the milestone's cap binds on its own rows while the pieces have room: M0's $15 here (M1's own $110 cap in
    # test_the_milestone_cap_binds_beside_the_piece)
    write_costs(rts.costs_csv, [{"milestone": "M0", "cost_usd_list": f"{15.0 - worst / 2:.6f}"}])
    with pytest.raises(llm.BudgetExceeded, match="M0 cap"):
        llm_smoke.main(["--run-id", "s1", "--dry-run", "--milestone", "M0"], roots=rts, git_state=lambda: CLEAN)
    assert llm_smoke.main(["--run-id", "s1", "--dry-run"], roots=rts,
                          git_state=lambda: CLEAN) is None  # M0 rows do not count against M1's cap
    assert fake.requests == [] and not (rts.loops_raw / "paid.lock").exists()
    rts2 = smoke_roots(tmp_path / "clean")
    llm_smoke.main(["--run-id", "s2"], roots=rts2, git_state=lambda: CLEAN)
    rows = costs_rows(rts2.costs_csv)
    assert len(rows) == 4 == len(fake.requests) and {r["milestone"] for r in rows} == {"M1"}
    first = [r for r in rows if "failed call" in r["notes"]]
    assert len(first) == 1 and llm.USAGE_MISSING in first[0]["notes"] and float(first[0]["cost_usd_list"]) > 0
    meta = json.loads((rts2.out / "s2" / "meta.json").read_text(encoding="utf-8"))
    assert (meta["milestone"], meta["git_dirty_tracked"], meta["git_untracked_code"]) == ("M1", False, False)
    assert meta["spent_after_usd"] == pytest.approx(sum(budget.row_spend(r) for r in rows))
    assert not (rts2.loops_raw / "paid.lock").exists() and rts2.costs_csv.read_bytes().endswith(b"\n")
    assert "returned model strings" in capsys.readouterr().out
