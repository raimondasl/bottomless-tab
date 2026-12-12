"""analysis/m2_pilot_ops.py: the operational report of an M2 pilot run, on synthetic run folders.

Every field the script must not read (V, V', T, labels, acceptance, scores, starter figures, gate texts, error
messages) carries a marker value, and no marker may reach an output (#67's no-outcome rule). The arrays, predictions
and incumbent files hold markers too, and the script must not open them. The expected counts, costs and timing
figures are worked out here by their own arithmetic, not the script's functions.
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import m2_pilot_ops as mo
from harness import llm, records

MARK = "SENTINEL-OUTCOME"
MARK_NUM = 987654.321
RUN = "pilot-t"
T0 = datetime(2026, 10, 21, 10, 0, tzinfo=timezone.utc)
TOK = {"input_tokens": 1000, "cached_input_tokens": 200, "output_tokens": 300, "reasoning_tokens": 100}
WORST_NOTE = "1 worst-case (cost unknown; reconcile with the provider's usage page)"


def iso(t: datetime) -> str:
    return t.isoformat()


# ------------------------------------------------------------------------------------------------------ fixtures
# each loop: (instance, n, arm, disclosure, start offset in minutes, attempts); an attempt: its overrides
LOOPS = {
    "L1": ("pool-000", 200, "F0", "D1", 0, [
        dict(api=10.0),
        dict(status="failed", stage="reply", kind="truncated", finish="length", cut=True, api=20.0),
        dict(finish="length", cut=True, tries=2, api=30.0),
        dict(status="failed", stage="train", kind="train_error", api=40.0),
        dict(api=50.0)]),
    "L2": ("pool-003", 200, "F0", "D1", 20, [
        dict(api=60.0), dict(tries=3, api=70.0), dict(api=80.0)]),
    "L3": ("pool-000", 2000, "F1", "D2", 70, [
        dict(api=5.0), dict(status="failed", stage="predict", kind="predict_timeout", tries=2, unknown_first=True,
                            api=6.0),
        dict(api=7.0), dict(api=8.0)]),
}


def loop_id(key: str) -> str:
    inst, n, arm, disc, _, _ = LOOPS[key]
    return f"pilot-{inst}-d0-n{n}-{arm}-{disc}-K3-luna-flex"


def marked_record() -> dict:
    """Every §5.7 field marked (strings and numbers in turn), before the operational ones are set."""
    return {f: (MARK_NUM if j % 2 else f"{MARK}-{f}") for j, f in enumerate(records.FIELDS)}


def attempt_record(lid: str, a: int, start: datetime, o: dict) -> dict:
    created = start + timedelta(minutes=a)
    r = marked_record()
    r.update(run_id=RUN, loop_id=lid, a=a, status=o.get("status", "valid"), failure_stage=o.get("stage"),
             failure_kind=o.get("kind"), finish_reason=o.get("finish", "stop"), truncated_reply=o.get("cut", False),
             tries=o.get("tries", 1), model_returned="gpt-6-luna-2026-09", service_tier="flex", **TOK,
             llm_cost_usd=0.001 * o.get("tries", 1), api_seconds=o["api"], slot_wait_seconds=o["api"] / 10,
             train_seconds=2.0 * a, predict_seconds=0.5, cv_seconds_used=None, cpu_seconds=3.0 * a,
             launch_retries=0, oom_killed=False, created_utc=iso(created),
             committed_utc=iso(created + timedelta(seconds=10 * a)))
    return r


def ledger_lines(lid: str, a: int, start: datetime, o: dict, arm: str, n: int) -> list[dict]:
    """The attempt's calls: its earlier tries failed (rate limited) or, with unknown_first, of unknown cost."""
    base = {"run_id": RUN, "loop_id": lid, "a": a, "milestone": "M2", "experiment": "m2-pilot", "arm": arm,
            "n_val": n, "instance_id": "x", "draw": "pilot:0", "provider": "openai", "model_requested": "gpt-6-luna",
            "tier_requested": "flex", "reasoning_effort": "medium", "max_tokens": 32000,
            "price_source_date": "2026-10-01"}
    out, tries = [], o.get("tries", 1)
    t = start + timedelta(minutes=a)
    for i in range(tries - 1):
        if o.get("unknown_first"):
            out.append({**base, "type": "call_unknown", "call_id": f"{lid}/a{a}/{i}", "try": i, "utc": iso(t),
                        "source": "reconciled", "model_returned": "", "service_tier": "default",
                        "cost_usd_list": 0.01, "cost_usd_provider": None, "cost_usd": 0.01, "prompt_bytes": 9000,
                        "reason": f"server: {MARK} request persisted", "flags": []})
        else:
            out.append({**base, "type": "call_failed", "call_id": f"{lid}/a{a}/{i}", "try": i, "utc": iso(t),
                        "source": "live", "model_returned": "", "service_tier": "flex", "cost_usd_list": 0.0,
                        "cost_usd_provider": None, "cost_usd": 0.0, "error_kind": "rate_limited", "status": 429,
                        "reason": f"{MARK} {MARK_NUM}", "flags": []})
    out.append({**base, "type": "call", "call_id": f"{lid}/a{a}/{tries - 1}", "try": tries - 1, "utc": iso(t),
                "source": "live", "model_returned": "gpt-6-luna-2026-09", "service_tier": "flex",
                "upstream_provider": None, **TOK, "cache_write_tokens": 0, "cost_usd_list": 0.001,
                "cost_usd_provider": None, "cost_usd": 0.001, "finish_reason": o.get("finish", "stop"),
                "seconds": o["api"], "problem": None, "detail": f"{MARK} {MARK_NUM}", "flags": [],
                "tier_mismatch": False, "served_tier": "flex"})
    return out


def costs_row(lid: str, arm: str, n: int, inst: str, bid: str, j: int, k: int, calls: list[dict], note: str = "",
              run: str = RUN) -> dict:
    done = [c for c in calls if c["type"] == "call"]
    cost = sum(c["cost_usd"] for c in calls)
    notes = f"batch {bid} row {j}/{k}; calls {calls[0]['call_id']} .. {calls[-1]['call_id']} ({len(calls)})"
    notes += f"; {note}" if note else ""
    notes += "; billed = list (no provider cost)"
    return {"timestamp_utc": iso(T0 + timedelta(hours=3)), "run_id": run, "milestone": "M2",
            "experiment": "m2-pilot", "arm": arm, "instance_id": inst, "n_val": n, "draw": "pilot:0",
            "model_requested": "gpt-6-luna", "model_returned": "gpt-6-luna-2026-09" if done else "",
            "provider": "openai", "service_tier": calls[0]["service_tier"], "reasoning_effort": "medium",
            "n_calls": len(calls), **{k2: sum(c.get(k2, 0) for c in done) for k2 in TOK},
            "cost_usd_list": f"{cost:.10f}", "cost_usd_billed_est": f"{cost:.10f}",
            "price_source_date": "2026-10-01", "cpu_core_hours": 0.01 if j == 1 else 0.0, "git_commit": "abc",
            "notes": notes}


def jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


def build(tmp: Path) -> dict:
    """A finished three-loop pilot run: raw and committed folders and a costs.csv (with another run's row)."""
    raw = tmp / "raw" / "loops" / RUN
    com = tmp / "committed" / RUN
    ledger = [{"type": "run", "run_id": RUN, "milestone": "M2", "config_sha256": MARK, "utc": iso(T0)}]
    costs, events = [], []
    for key, (inst, n, arm, disc, off, atts) in LOOPS.items():
        lid = loop_id(key)
        d = raw / "loops" / lid
        start = T0 + timedelta(minutes=off)
        spec = {"experiment": "m2-pilot", "namespace": "pilot", "instance_id": inst, "draw": 0, "n_val": n,
                "arm": arm, "disclosure": disc, "K": 3, "max_attempts": 4 if key != "L1" else 5, "machine": "h285",
                "card_hash": MARK, "delta_headroom": MARK_NUM, "key_fingerprint": MARK, "shadow_R": MARK_NUM,
                "proposer": {"label": "luna-flex", "kind": "llm", "provider": "openai", "model": "gpt-6-luna",
                             "tier": "flex", "reasoning_effort": "medium", "max_tokens": 32000,
                             "params": {"secret": MARK}, "expected_returned_model": MARK}}
        d.mkdir(parents=True)
        (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        r0 = {**marked_record(), **{f: None for f in mo.RECORD_FIELDS}}  # index 0: the starter, no call
        r0.update(run_id=RUN, loop_id=lid, a=0, status="valid", failure_stage=None, failure_kind=None,
                  finish_reason=None, truncated_reply=None, tries=None, cpu_seconds=1.0, llm_cost_usd=0.0,
                  created_utc=iso(start), committed_utc=iso(start))
        recs = [r0] + [attempt_record(lid, a, start, o) for a, o in enumerate(atts, 1)]
        jsonl(d / "proposals.jsonl", recs)
        valid = sum(o.get("status", "valid") == "valid" for o in atts)
        (d / "loop.json").write_text(json.dumps({
            "loop_id": lid, "exit_reason": "done", "exit_detail": MARK, "done": True, "truncated": False,
            "K_reached": valid, "attempts": len(atts), "valid": valid, "accepted": MARK_NUM,
            "failures": len(atts) - valid, "cpu_seconds": 1.0, "llm_cost_usd": 0.0, "tier_mismatches": 0,
            "final_incumbent": MARK, "sigma0_ll": MARK_NUM, "sigma0_err": MARK_NUM, "T_0": MARK_NUM,
            "starter_cache": MARK, "updated_utc": iso(start + timedelta(hours=1))}), encoding="utf-8")
        for a in range(1, len(atts) + 1):  # files the script must never open
            ad = d / "attempts" / f"a{a:04d}"
            ad.mkdir(parents=True)
            for f in ("arrays.npz", "pred.npy", "train.py", "request.json", "response-0.json", "proposal.json"):
                (ad / f).write_text(f"{MARK} {MARK_NUM}", encoding="utf-8")
        (d / "incumbent-a0001.npz").write_text(f"{MARK} {MARK_NUM}", encoding="utf-8")
        calls = [c for a, o in enumerate(atts, 1) for c in ledger_lines(lid, a, start, o, arm, n)]
        ledger += calls
        billed = [c for c in calls if c["type"] in ("call", "call_unknown")]
        bid = f"b{key.lower()}0000000000"
        flex = [c for c in billed if c["service_tier"] == "flex"]
        dflt = [c for c in billed if c["service_tier"] != "flex"]
        rows = [costs_row(lid, arm, n, inst, bid, 1, 1 + bool(dflt), flex)]
        if dflt:
            rows.append(costs_row(lid, arm, n, inst, bid, 2, 2, dflt, WORST_NOTE))
        ledger.append({"type": "batch_pending", "batch_id": bid, "loop_id": lid,
                       "call_ids": [c["call_id"] for c in billed], "rows": [{**r, "x": MARK} for r in rows],
                       "utc": iso(T0 + timedelta(hours=3))})
        ledger.append({"type": "batch_committed", "batch_id": bid, "utc": iso(T0 + timedelta(hours=3))})
        costs += rows
        events.append({"utc": iso(start), "event": "starter_ref_pair", "T_0": MARK_NUM, "T_start": MARK_NUM,
                       "diff": MARK_NUM, "draw": MARK, "n_private": MARK_NUM, "pair": MARK})
        events.append({"utc": iso(T0 + timedelta(hours=3)), "event": "costs_rows", "loops": [lid], "rows": len(rows)})
    events += [
        {"utc": iso(T0 + timedelta(minutes=5)), "event": "api_pause", "loop_id": loop_id("L1"), "a": 2,
         "reason": "api", "wait_s": 300},
        {"utc": iso(T0 + timedelta(minutes=50)), "event": "api_pause", "loop_id": loop_id("L2"), "a": 3,
         "reason": "api", "wait_s": 300},
        {"utc": iso(T0 + timedelta(minutes=75)), "event": "api_pause", "loop_id": loop_id("L3"), "a": 1,
         "reason": "network", "wait_s": 60},
        {"utc": iso(T0 + timedelta(minutes=80)), "event": "sandbox_check", "loop_id": loop_id("L3"), "agree": MARK,
         "max_abs_diff": MARK_NUM}]
    jsonl(raw / "events.jsonl", events)
    jsonl(raw / "ledger.jsonl", ledger)
    (raw / "errors.jsonl").write_text("", encoding="utf-8")
    (raw / "status.json").write_text(json.dumps({
        "run_id": RUN, "pid": 2147483644, "created": 1, "token": MARK, "written_utc": iso(T0 + timedelta(hours=3)),
        "loops": {loop_id("L1"): {"accepted": MARK_NUM}}, "runner": {"spent_usd": MARK_NUM}}), encoding="utf-8")
    jsonl(com / "sessions.jsonl", [
        {"utc": iso(T0 - timedelta(minutes=6)), "run_id": RUN, "type": "start", "pid": 1, "token": MARK,
         "loops": [loop_id(k) for k in LOOPS], "science_hash": {"llm": MARK}, "spend_usd_before": 0.0},
        {"utc": iso(T0 - timedelta(minutes=6)), "run_id": RUN, "type": "budget", "fits": True, "room_usd": MARK_NUM},
        {"utc": iso(T0 + timedelta(hours=3)), "run_id": RUN, "type": "exit", "exit_reason": "done", "loops_done": 3,
         "loops_pending": 0, "loops_failed": 0, "spend_usd_before": 0.0, "spend_usd_after": 0.017,
         "cpu_core_hours_session": 0.05, "cpu_core_hours": 0.05}])
    (com / "meta.json").write_text(json.dumps({
        "start": {"run_id": RUN, "experiment": "m2-pilot", "created_utc": iso(T0), "git_commit": "abc",
                  "git_dirty_tracked": False, "prereg_version": "e155", "config": {"x": MARK},
                  "card_hashes": {"pool-000": MARK}, "key_fingerprint": MARK,
                  "machine": {"profile": "h285", "hardware": MARK}},
        "final": {"exit_reason": "done", "first_utc": iso(T0), "last_utc": iso(T0 + timedelta(hours=3)),
                  "loops_done": 3, "loops_pending": 0, "loops_truncated": 0, "cost_usd": 0.016,
                  "ledger_cost_usd": 0.025, "cpu_core_hours": 0.05, "models_returned": ["gpt-6-luna-2026-09"],
                  "tier_mismatches": 0, "sandbox_checks_pending": [],
                  "tokens": {"input_tokens": 12000, "output_tokens": 3600, "reasoning_tokens": 1200, "x": MARK},
                  "loops": {loop_id(k): {"T_0": MARK_NUM, "sigma0_ll": MARK_NUM, "accepted": MARK}
                            for k in LOOPS},
                  "streams_released": [MARK],
                  "sessions": [{"started_utc": iso(T0 - timedelta(minutes=6)),
                                "ended_utc": iso(T0 + timedelta(hours=3)), "exit_reason": "done",
                                "git_commit": "abc", "infra_hash": MARK, "science_hash": {"llm": MARK}}]}}),
        encoding="utf-8")
    (com / "partition.json").write_text(json.dumps({"loops": [loop_id(k) for k in LOOPS], "config_sha256": MARK}),
                                        encoding="utf-8")
    other = costs_row("other-loop", "F1", 200, "pool-001", "bother000000", 1, 1,
                      [{"type": "call", "call_id": "other-loop/a1/0", "cost_usd": 5.0, "service_tier": "flex",
                        **TOK}], run="other-run")
    path = tmp / "costs.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=llm.COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in [other] + costs:
            w.writerow(r)
    return {"raw": raw, "com": com, "costs": path, "tmp": tmp}


def argv(tmp: Path, run_id: str = "ops-test") -> list[str]:
    return ["--run", RUN, "--run-id", run_id, "--raw-root", str(tmp / "raw"), "--committed-root",
            str(tmp / "committed"), "--costs-csv", str(tmp / "costs.csv"), "--out-root", str(tmp / "out")]


def report(tmp: Path, capsys=None, run_id: str = "ops-test") -> tuple[dict, str]:
    assert mo.main(argv(tmp, run_id)) == 0
    out = tmp / "out" / run_id
    blob = "".join((out / f).read_text(encoding="utf-8") for f in ("summary.md", "summary.json", "meta.json"))
    if capsys is not None:
        blob += capsys.readouterr().out
    return json.loads((out / "summary.json").read_text(encoding="utf-8")), blob


def by_loop(s: dict) -> dict:
    return {r["loop_id"]: r for r in s["loops"]}


def by_group(s: dict) -> dict:
    return {g["group"]: g for g in s["groups"]}


def p95(xs: list[float]) -> float:
    """The 95th percentile by linear interpolation between order statistics, worked out by hand."""
    v = sorted(xs)
    pos = 0.95 * (len(v) - 1)
    lo = math.floor(pos)
    return v[lo] + (pos - lo) * (v[min(lo + 1, len(v) - 1)] - v[lo])


# --------------------------------------------------------------------------------------------- the no-outcome rule
def test_no_marker_reaches_any_output(tmp_path, capsys):
    build(tmp_path)
    s, blob = report(tmp_path, capsys)
    assert MARK not in blob
    no_hashes = re.sub(r"\b[0-9a-f]{40,64}\b", "", blob)  # a digest may hold any six digits by chance
    assert "987654" not in no_hashes
    meta = json.loads((tmp_path / "out" / "ops-test" / "meta.json").read_text(encoding="utf-8"))
    read = list(meta["inputs"]["files"])
    allowed = ("spec.json", "proposals.jsonl", "loop.json", "events.jsonl", "ledger.jsonl", "errors.jsonl",
               "status.json", "sessions.jsonl", "meta.json", "partition.json", "costs.csv")
    assert read and all(Path(p).name in allowed for p in read)  # never an array, prediction, code or reply file
    assert not any("attempts" in p or p.endswith((".npz", ".npy")) for p in read)


def test_whitelists_hold_no_outcome_field():
    outcome = {f for g in ("scores", "paired", "decision", "files") for f in records.FIELD_GROUPS[g]}
    outcome |= {"failed_at", "host_score_seconds", "host_fit_seconds", "untrusted_fit_seconds", "purity_checked",
                "purity_ok", "purity_sampled", "purity_max_diff", "predict_headroom_used", "stage_b_headroom_used",
                "failure_detail", "shown_text", "feedback_text", "incumbent_after", "parent_attempt", "summary",
                "static_flags"}
    assert not outcome & set(mo.RECORD_FIELDS)
    assert set(mo.RECORD_FIELDS) <= set(records.FIELDS)  # every kept name is a real record field
    assert not {"T_0", "sigma0_ll", "sigma0_err", "accepted", "final_incumbent", "exit_detail"} & set(mo.LOOP_FIELDS)
    assert not {"T_0", "T_start", "diff", "detail"} & set(mo.EVENT_FIELDS)
    assert not {"detail", "reason", "rows"} & set(mo.LEDGER_FIELDS)
    assert "loops" not in mo.META_FINAL_FIELDS and "traceback" not in mo.ERROR_FIELDS


def test_error_entries_give_their_type_only(tmp_path, capsys):
    run = build(tmp_path)
    tb = ("Traceback (most recent call last):\n  File \"x.py\", line 3, in f\n    raise RecordsDamaged(v)\n"
          f"harness.records.RecordsDamaged: {MARK} V_ll={MARK_NUM}\nsecond_line_of_{MARK.replace('-', '_')}\n")
    jsonl(run["raw"] / "errors.jsonl", [{"utc": iso(T0), "where": loop_id("L1"), "traceback": tb},
                                        {"utc": iso(T0), "where": "session", "traceback": f"{MARK}"}])
    s, blob = report(tmp_path, capsys)
    e = s["integrity"]["errors_jsonl"]
    assert e["entries"] == 2 and e["kinds"] == {"RecordsDamaged": 1, "unparsed": 1}
    assert MARK not in blob and "SENTINEL_OUTCOME" not in blob
    assert any("errors.jsonl: 2" in p for p in s["integrity"]["problems"])


# ------------------------------------------------------------------------------------------------- the counts
def test_attempts_failures_and_cut_replies(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    L = by_loop(s)
    l1, l2, l3 = L[loop_id("L1")], L[loop_id("L2")], L[loop_id("L3")]
    assert (l1["attempts"], l1["valid"], l1["failed"]) == (5, 3, 2)
    assert l1["failed_by_kind"] == {"train_error": 1, "truncated": 1}
    assert l1["failed_by_stage"] == {"reply": 1, "train": 1}
    assert (l1["cut_replies"], l1["cut_replies_code_complete"], l1["cut_replies_failed"]) == (2, 1, 1)
    assert (l1["tries"], l1["attempts_retried"]) == (6, 1)
    assert (l1["exit_reason"], l1["K_reached"], l1["instance_id"], l1["n_val"], l1["draw"]) == \
        ("done", 3, "pool-000", 200, 0)
    assert (l2["attempts"], l2["failed"], l2["tries"]) == (3, 0, 5)
    assert l3["failed_by_stage"] == {"predict": 1} and l3["failed_by_kind"] == {"predict_timeout": 1}
    assert l1["cpu_hours"] == pytest.approx((1.0 + 3.0 * (1 + 2 + 3 + 4 + 5)) / 3600)
    g = by_group(s)
    assert set(g) == {"F0 n=200", "F1 n=2,000"}
    f0 = g["F0 n=200"]
    assert (f0["loops"], f0["attempts"], f0["valid"], f0["failed"], f0["cut_replies"]) == (2, 8, 6, 2, 2)
    h = s["headline"]
    assert (h["loops"], h["loops_done"], h["attempts"], h["valid"], h["failed"]) == (3, 3, 12, 9, 3)
    assert h["failed_by_kind"] == {"predict_timeout": 1, "train_error": 1, "truncated": 1}
    assert h["logging_problems"] == len(s["integrity"]["problems"])


def test_costs_by_loop_and_run_rows_only(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    c = s["headline"]["costs"]
    # billed calls: L1 5 + L2 3 + L3 4 completed and 1 of unknown cost; the other run's $5 row is not read
    assert (c["rows"], c["batches"], c["calls"]) == (4, 3, 13)
    assert c["cost_usd_billed_est"] == pytest.approx(12 * 0.001 + 0.01)
    assert c["input_tokens"] == 12 * 1000 and c["reasoning_tokens"] == 12 * 100
    assert (c["worst_case_rows"], c["worst_case_calls"]) == (1, 1)
    assert s["headline"]["cost_per_loop_usd"] == pytest.approx((12 * 0.001 + 0.01) / 3)
    L = by_loop(s)
    assert L[loop_id("L2")]["costs"]["calls"] == 3
    assert L[loop_id("L3")]["costs"]["rows"] == 2
    assert L[loop_id("L3")]["costs"]["cost_usd_billed_est"] == pytest.approx(0.004 + 0.01)
    assert s["integrity"]["costs_rows_mapped_via"] == {"ledger batch": 4}
    assert s["headline"]["meta_final"]["ledger_cost_usd"] == 0.025
    assert s["headline"]["meta_final"]["tokens"] == {"input_tokens": 12000, "output_tokens": 3600,
                                                     "reasoning_tokens": 1200}


def test_split_batch_is_reported_with_why(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    split = s["integrity"]["costs_batches_split"]
    assert len(split) == 1
    b = split[0]
    assert (b["batch_id"], b["loop_id"], b["rows"], b["differ_by"]) == ("bl30000000000", loop_id("L3"), 2,
                                                                       ["service_tier"])
    assert [r["service_tier"] for r in b["rows_detail"]] == ["flex", "default"]
    assert [r["n_calls"] for r in b["rows_detail"]] == [4, 1]
    assert b["rows_detail"][1]["why"].startswith("1 worst-case")
    assert any("split into 2 rows" in p and "service_tier" in p for p in s["integrity"]["notes"])
    assert s["integrity"]["costs_batches_incomplete"] == []
    assert s["integrity"]["costs_calls_vs_ledger_billed_in_batches"] == {"costs_csv": 13, "ledger": 13}


def test_missing_split_row_and_unbatched_call(tmp_path):
    run = build(tmp_path)
    with open(run["costs"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if "row 2/2" not in r["notes"]]
    with open(run["costs"], "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=llm.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(keep)
    led = run["raw"] / "ledger.jsonl"
    extra = {"type": "call", "call_id": f"{loop_id('L2')}/a4/0", "loop_id": loop_id("L2"), "a": 4, "try": 0,
             "utc": iso(T0 + timedelta(hours=2)), "cost_usd": 0.002, "service_tier": "flex", **TOK}
    led.write_text(led.read_text(encoding="utf-8") + json.dumps(extra) + "\n", encoding="utf-8", newline="\n")
    s, _ = report(tmp_path)
    i = s["integrity"]
    assert i["costs_batches_incomplete"] == [{"batch_id": "bl30000000000", "rows_present": [1],
                                              "rows_declared": [2]}]
    assert (i["ledger_billed_calls_in_no_batch"], i["ledger_billed_calls_in_no_batch_usd"]) == (1, 0.002)
    assert any("rows [1] of [2]" in p for p in i["problems"])
    assert any("in no batch" in p for p in i["problems"])


# ------------------------------------------------------------------------------------------------------ timing
def test_timing_medians_and_p95(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    t = by_group(s)["F0 n=200"]["timing"]
    api = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    assert t["api_seconds"]["n"] == 8
    assert t["api_seconds"]["median"] == pytest.approx(45.0)
    assert t["api_seconds"]["p95"] == pytest.approx(p95(api))
    assert t["api_seconds"]["p95"] == pytest.approx(76.5)
    trains = [2.0 * a for a in (1, 2, 3, 4, 5)] + [2.0 * a for a in (1, 2, 3)]
    assert t["train_seconds"]["median"] == pytest.approx(sorted(trains)[3] / 2 + sorted(trains)[4] / 2)
    assert t["train_seconds"]["p95"] == pytest.approx(p95(trains))
    assert t["cv_seconds_used"]["n"] == 0  # null where the arm runs no harness CV
    walls = [10.0 * a for a in (1, 2, 3, 4, 5)] + [10.0 * a for a in (1, 2, 3)]
    assert t[mo.ATTEMPT_WALL]["median"] == pytest.approx(sorted(walls)[3] / 2 + sorted(walls)[4] / 2)
    assert t[mo.ATTEMPT_WALL]["p95"] == pytest.approx(p95(walls))
    ses = s["sessions"]
    assert (ses["starts"], ses["exits"], ses["without_exit_line"]) == (1, 1, 0)
    assert ses["wall_hours"] == pytest.approx(3 + 6 / 60)
    assert s["ledger"]["call_seconds"]["n"] == 12


def test_api_pauses_and_failed_tries_by_hour(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    api, led = s["api"], s["ledger"]
    assert api["api_pauses"] == 3 and api["api_pauses_by_reason"] == {"api": 2, "network": 1}
    assert api["api_pauses_by_hour"] == {"2026-10-21 10:00Z": {"api": 2}, "2026-10-21 11:00Z": {"network": 1}}
    assert api["api_pause_wait_seconds"] == 660
    # failed tries: L1 a3 (1, at 10:03) and L2 a2 (2, at 10:22), all rate limited; L3's extra try is of unknown cost
    assert (led["failed_tries"], led["completed_calls"], led["unknown_cost_calls"]) == (3, 12, 1)
    assert led["failed_by_error_kind"] == {"rate_limited": 3}
    assert led["failed_by_http_status"] == {"429": 3}
    assert led["failed_by_hour"] == {"2026-10-21 10:00Z": {"rate_limited": 3}}
    assert led["unknown_by_service_tier"] == {"default": 1}
    assert led["unknown_by_kind"] == {"server": 1}  # from the reason's prefix; the message is never kept
    assert s["integrity"]["records_tries_vs_ledger_calls"] == {"records": 16, "ledger": 16}


def test_unknown_call_kinds_are_the_harness_error_kinds():
    assert mo.LLM_ERROR_KINDS == llm.ERROR_KINDS
    assert mo.ledger_counts({"type": "call_unknown", "reason": "transport: timed out"}) == {"unknown_kind": "transport"}
    assert mo.ledger_counts({"type": "call_unknown", "reason": "weird: x"}) == {"unknown_kind": "other"}
    assert mo.ledger_counts({"type": "call_unknown"}) == {"unknown_kind": "other"}


def test_a_cut_reply_that_fails_as_another_reply_kind_counts_as_failed(tmp_path):
    run = build(tmp_path)
    p = run["raw"] / "loops" / loop_id("L2") / "proposals.jsonl"
    recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    recs[1].update(status="failed", failure_stage="reply", failure_kind="syntax_error", finish_reason="length",
                   truncated_reply=True)
    jsonl(p, recs)
    s, _ = report(tmp_path)
    l2 = by_loop(s)[loop_id("L2")]
    assert (l2["cut_replies"], l2["cut_replies_code_complete"], l2["cut_replies_failed"]) == (1, 0, 1)


# --------------------------------------------------------------------------------------------- logging integrity
def test_clean_run_has_no_problem_and_notes_the_split_batch(tmp_path):
    build(tmp_path)
    s, _ = report(tmp_path)
    assert s["integrity"]["problems"] == []
    assert len(s["integrity"]["notes"]) == 1 and "split into 2 rows" in s["integrity"]["notes"][0]
    assert (s["headline"]["logging_problems"], s["headline"]["logging_notes"]) == (0, 1)


def test_torn_and_damaged_lines_are_counted(tmp_path):
    run = build(tmp_path)
    p = run["raw"] / "loops" / loop_id("L2") / "proposals.jsonl"
    p.write_bytes(p.read_bytes() + b'{"a": 4, "status": "val')  # a torn last line: not a record
    ev = run["raw"] / "events.jsonl"
    lines = ev.read_text(encoding="utf-8").splitlines(keepends=True)
    ev.write_text(lines[0] + f"{MARK} not json\n" + "".join(lines[1:]), encoding="utf-8", newline="\n")
    s, blob = report(tmp_path)
    L = by_loop(s)
    assert L[loop_id("L2")]["attempts"] == 3  # the torn line is not read
    f = s["integrity"]["files"]
    assert f[f"loops/{loop_id('L2')}/proposals.jsonl"]["torn_last_line"] == 1
    assert f["events.jsonl"]["damaged_lines"] == 1 and f["events.jsonl"]["damaged_at"] == [2]
    assert (s["integrity"]["torn_last_lines"], s["integrity"]["damaged_lines"]) == (1, 1)
    assert any("torn last line" in x for x in s["integrity"]["problems"])
    assert any("damaged line" in x for x in s["integrity"]["problems"])
    assert MARK not in blob
    # a blank line inside a log is damage too (harness.records.read_jsonl refuses it)
    p3 = run["raw"] / "loops" / loop_id("L3") / "proposals.jsonl"
    lines = p3.read_text(encoding="utf-8").splitlines(keepends=True)
    p3.write_text(lines[0] + "\n" + "".join(lines[1:]), encoding="utf-8", newline="\n")
    s, _ = report(tmp_path, run_id="ops-test-blank")
    assert s["integrity"]["files"][f"loops/{loop_id('L3')}/proposals.jsonl"]["damaged_at"] == [2]


def test_duplicates_wrong_loop_ids_missing_loop_json_and_open_session(tmp_path):
    run = build(tmp_path)
    d1 = run["raw"] / "loops" / loop_id("L1")
    recs = [json.loads(x) for x in (d1 / "proposals.jsonl").read_text(encoding="utf-8").splitlines()]
    recs.append(dict(recs[2]))  # a second record with a = 2
    recs[3]["loop_id"] = "another-loop"
    jsonl(d1 / "proposals.jsonl", recs)
    (run["raw"] / "loops" / loop_id("L2") / "loop.json").unlink()
    ses = run["com"] / "sessions.jsonl"
    ses.write_text(ses.read_text(encoding="utf-8") + json.dumps(
        {"utc": iso(T0 + timedelta(hours=4)), "run_id": RUN, "type": "start", "loops": []}) + "\n",
        encoding="utf-8", newline="\n")
    s, _ = report(tmp_path)
    i = s["integrity"]
    assert i["duplicate_a"] == {loop_id("L1"): {"2": 2}}
    assert i["records_other_loop_id"] == {loop_id("L1"): 1}
    assert i["loops_without_loop_json"] == [loop_id("L2")]
    assert i["sessions_without_exit_line"] == 1
    assert i["loop_json_counts_differ"][loop_id("L1")] == {"failures": {"loop_json": 2, "records": 3}}
    assert s["headline"]["sessions"] == 2 and s["headline"]["sessions_with_exit_line"] == 1
    assert by_loop(s)[loop_id("L2")]["exit_reason"] is None


# --------------------------------------------------------------------------------------------------------- outputs
def test_never_overwrites_and_writes_lf(tmp_path):
    build(tmp_path)
    report(tmp_path)
    with pytest.raises(SystemExit):
        mo.main(argv(tmp_path))
    out = tmp_path / "out" / "ops-test"
    for f in ("summary.md", "summary.json", "meta.json"):
        assert b"\r\n" not in (out / f).read_bytes()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert {"git_commit", "git_dirty_tracked", "command", "inputs", "fields"} <= set(meta)
    assert meta["paid_calls"] == 0 and meta["fields"]["record"] == list(mo.RECORD_FIELDS)
    assert all(len(v["sha256"]) == 64 for v in meta["inputs"]["files"].values())
    assert "--run pilot-t" in meta["command"]


def test_refuses_a_run_without_loops(tmp_path):
    (tmp_path / "raw" / "loops" / RUN).mkdir(parents=True)
    with pytest.raises(SystemExit):
        mo.main(argv(tmp_path))
    assert not (tmp_path / "out").exists()
