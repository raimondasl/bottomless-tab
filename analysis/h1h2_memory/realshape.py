"""Generate a loop tree shaped like the real m2-f1-grid and m2-controls runs at their worst case, from the committed
configs and the harness's record schema only (no real record is read), for measuring ``loop_summary.load_run``.

    uv run python <this> --out DIR --shape worst|typical [--every N]

Run from the checkout's root. For each run, every loop of its committed config is in partition.json; every
N-th loop (``--every``, 1 = all) is generated with spec.json, loop.json, sandbox_check.json (controls) and
proposals.jsonl holding 151 records (index 0 plus attempts 1-150: the 150-attempt cap of both configs, every loop at
the cap). Records carry all 135 ``harness.records.FIELDS``. Shapes (per-record content; the counts are the cap in both):

- worst: every field non-null in every record of every loop (controls too), text at the harness's caps: summary 100
  characters (one non-Latin-1 character, so Python holds it as UCS-2), shown_text's line 300 and details 1,500 bytes
  (prompt.LINE_MAX_BYTES, DETAILS_MAX_BYTES), failure_detail 2,100 characters (sandbox detail[-2000:] plus the
  evaluator's prefix), 6 call ids (providers.RetryPolicy.max_tries), all 21 static flags, 3 call flags, a 200-character
  feedback text, 5 CV fold values; the m2-f1-grid ledger holds 6 call records per luna attempt (each with a
  500-character detail and 3 flags), plus one batch record per loop.
- typical: luna records with the LLM fields of one call (1 call id, no flags, 3 static flags), an 80-character
  summary, a 200-byte line and a 1,500-byte details block (every record, failed or not), a 300-character
  failure_detail, an 80-character feedback text, no CV or shadow values; control records with no LLM or prompt
  fields, no static flags, a 60-character summary and a 150-byte line, otherwise the same; the ledger 1 call record
  per luna attempt (no detail, no flags) plus one batch record per loop.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from analysis import h1h2 as h  # noqa: E402
from controls import sandbox_check as scheck  # noqa: E402
from harness import config, records  # noqa: E402

ATTEMPTS = 150  # both configs' max_attempts
LF = "\n"


def hexs(rng: random.Random) -> str:
    return "%064x" % rng.getrandbits(256)


def text(rng: random.Random, n: int, wide: bool = False) -> str:
    s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJ0123456789.,:;_-()") for _ in range(n))
    return (s[:-1] + "–") if wide else s


def utc(rng: random.Random) -> str:
    return f"2026-10-{rng.randint(10, 31):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:" \
           f"{rng.randint(0, 59):02d}.{rng.randint(0, 999999):06d}+00:00"


def record(spec: config.LoopSpec, a: int, shape: str, rng: random.Random) -> dict:
    j = spec.to_json()
    luna = spec.proposer.kind == "llm"
    worst = shape == "worst"
    llm = worst or luna
    F = rng.random
    big = lambda: rng.randint(10_000, 10**9)  # noqa: E731 - a new int object, as json gives for any value > 256
    n_calls = 6 if worst else 1
    f = dict(run_id="m2-f1-grid" if luna else "m2-controls", loop_id=spec.loop_id, namespace=spec.namespace,
             instance_id=spec.instance_id, card_hash=j["card_hash"], draw=spec.draw, n_val=spec.n_val, arm=spec.arm,
             disclosure=spec.disclosure, K=spec.K, proposer_label=spec.proposer.label,
             proposer_kind=("starter" if a == 0 else spec.proposer.kind), eval_mode=spec.proposer.eval_mode,
             a=a, t=a, k=min(a, 100), parent_attempt=max(a - 1, 0), incumbent_after=a, created_utc=utc(rng),
             committed_utc=utc(rng),
             proposal_sha256=hexs(rng), executed_sha256=hexs(rng), code_bytes=big(), code_path=f"a{a:04d}/train.py",
             diff_path=f"a{a:04d}/diff.patch", diff_added=rng.randint(300, 900), diff_removed=rng.randint(300, 900),
             summary=text(rng, 100, wide=True) if worst else text(rng, 80 if luna else 60),
             summary_source="reply" if llm else "control",
             static_flags=(list(__import__("harness.extract", fromlist=["x"]).STATIC_PATHS)
                           + list(__import__("harness.extract", fromlist=["x"]).STATIC_NAMES)) if worst
             else (["os", "subprocess", "open"] if luna else []),
             fit_seed=rng.getrandbits(63), seed_policy="per_draw",
             call_ids=[f"{spec.loop_id}/a{a}/{i}" for i in range(n_calls)] if llm else None,
             tries=n_calls if llm else None, provider="openai" if llm else None,
             upstream_provider="openai" if llm else None, model_requested="gpt-6-luna" if llm else None,
             # model_returned below is synthetic: an invented string, not one a provider returned
             model_returned="gpt-6-luna-2026-09-30" if llm else None, tier_requested="flex" if llm else None,
             service_tier="flex" if llm else None, reasoning_effort="medium" if llm else None,
             max_tokens=16000 if llm else None, input_tokens=big() if llm else None,
             cached_input_tokens=big() if llm else None, output_tokens=big() if llm else None,
             reasoning_tokens=big() if llm else None, finish_reason="length" if llm else None,
             truncated_reply=False if llm else None, api_seconds=F() if llm else None,
             cost_usd_list=F() if llm else None, cost_usd_provider=F() if llm else None,
             flags=[text(rng, 90) for _ in range(3)] if worst else ([] if llm else None),
             prompt_sha256=hexs(rng) if llm else None, prompt_bytes=big() if llm else None,
             window_valid_shown=10 if llm else None, window_failed_shown=10 if llm else None,
             status="valid", failure_stage="train", failure_kind="train_error", failed_at="completion",
             failure_detail=text(rng, 2100 if worst else 300),
             shown_text={"line": text(rng, 300 if worst else (200 if luna else 150)), "details": text(rng, 1500)},
             redactions=rng.randint(0, 3),
             train_seconds=F(), predict_seconds=F(), predict_timeout_s=F(), predict_headroom_used=F(),
             stage_b_headroom_used=F(), cv_seconds_used=F(), train_rc=1, predict_rc=0, oom_killed=False,
             launch_retries=0, output_bytes=big(), slot_wait_seconds=F(), host_score_seconds=F(),
             host_fit_seconds=F(), host_predict_us_per_row=F(), untrusted_fit_seconds=F(), purity_checked=True,
             purity_sampled=True, purity_ok=True, purity_max_diff=F(), evaluations_discarded=0,
             stage_reached="scored",
             V_ll=F(), V_err=F(), V2_ll=F(), V2_err=F(), TR_ll=F(), TR_err=F(), T_ll=F(), T_ll_se=F(), T_err=F(),
             T_err_se=F(), T_rows=big(), T_ll_prefix=F(), T_err_prefix=F(),
             cv_ll=F() if worst else None, cv_fold_ll=[F() for _ in range(5)] if worst else None,
             shadow_ll=F() if worst else None, shadow_err=F() if worst else None, oracle_max_err=F(),
             dV=F(), sd_dV=F(), corr_v_parent=F(), dV2=F(), dT_ll=F(), se_dT_ll=F(), dT_err=F(), se_dT_err=F(),
             dT_ll_prefix=F(), se_dT_ll_prefix=F(), dT_full=F(), delta_headroom=F(), delta_se=F(), delta=F(),
             delta_binding="se", near_delta=True, label=True, label_rows=big(), label_status="resolved",
             rule="greedy", feedback_value=F(), feedback_text=text(rng, 200 if worst else 80), eta=F(),
             would_accept=True, accepted=False, accept_blocked="predict_headroom",
             cpu_seconds=F(), llm_cost_usd=F(),
             arrays_path=f"a{a:04d}/arrays.npz", pred_path=f"a{a:04d}/pred.npy",
             artifact_path=f"artifacts/{spec.loop_id}/a{a:04d}", artifact_sha256=hexs(rng))
    assert set(f) == set(records.FIELDS), sorted(set(records.FIELDS) ^ set(f))
    return records.new_record(**f)


def ledger_lines(spec: config.LoopSpec, shape: str, rng: random.Random) -> list[str]:
    worst = shape == "worst"
    out = []
    for a in range(1, ATTEMPTS + 1):
        for i in range(6 if worst else 1):
            rec = {"call_id": f"{spec.loop_id}/a{a}/{i}", "run_id": "m2-f1-grid", "loop_id": spec.loop_id, "a": a,
                   "try": i, "milestone": "M2", "experiment": spec.experiment, "arm": spec.arm,
                   "instance_id": spec.instance_id, "n_val": spec.n_val, "draw": f"{spec.namespace}:{spec.draw}",
                   "provider": "openai", "model_requested": "gpt-6-luna", "tier_requested": "flex",
                   "reasoning_effort": "medium", "max_tokens": 16000, "price_source_date": "2026-10-08",
                   # model_returned below is synthetic: an invented string, not one a provider returned
                   "utc": utc(rng), "type": "call", "source": "live", "model_returned": "gpt-6-luna-2026-09-30",
                   "service_tier": "flex", "upstream_provider": "openai", "input_tokens": rng.randint(10**4, 10**5),
                   "cached_input_tokens": rng.randint(10**4, 10**5), "cache_write_tokens": rng.randint(300, 10**4),
                   "output_tokens": rng.randint(10**3, 16000), "reasoning_tokens": rng.randint(10**3, 16000),
                   "cost_usd_list": rng.random(), "cost_usd_provider": rng.random(), "cost_usd": rng.random(),
                   "finish_reason": "stop", "seconds": rng.random() * 100, "problem": None,
                   "detail": text(rng, 500) if worst else None,
                   "flags": [text(rng, 90) for _ in range(3)] if worst else [], "tier_mismatch": False,
                   "served_tier": "flex"}
            out.append(records.dumps(rec, separators=(",", ":")))
    rows = [{c: (text(rng, 20) if c in ("notes", "run_id", "experiment") else rng.random()) for c in (
        "timestamp_utc", "run_id", "milestone", "experiment", "arm", "instance_id", "n_val", "draw",
        "model_requested", "model_returned", "provider", "service_tier", "reasoning_effort", "n_calls",
        "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "cost_usd_list",
        "cost_usd_billed_est", "price_source_date", "cpu_core_hours", "git_commit", "notes")}]
    out.append(records.dumps({"type": "batch_pending", "batch_id": f"{spec.loop_id}/s1", "rows": rows},
                             separators=(",", ":")))
    out.append(records.dumps({"type": "batch_committed", "batch_id": f"{spec.loop_id}/s1", "utc": utc(rng)},
                             separators=(",", ":")))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shape", choices=("worst", "typical"), required=True)
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    raw, com = a.out / "raw", a.out / "committed"
    a.out.mkdir(parents=True, exist_ok=False)
    host = config.host_package_versions()
    summary = {}
    for run in h.INPUT_RUNS:
        cfg = config.load_config(h.CONFIGS[run])
        (raw / run / "loops").mkdir(parents=True)
        ledger = [records.dumps({"type": "run", "run_id": run, "milestone": "M2", "max_usd": 500.0})]
        starts = {}
        made = recs_n = 0
        for i, spec in enumerate(cfg.loops):
            spec = config.pin(h._pin(spec), card_hash="%064x" % random.Random(spec.instance_id).getrandbits(256),
                              key_fingerprint="%064x" % 1, science_hash="%064x" % 2, host_packages=host)
            starts[spec.loop_id] = spec.to_json()
            if i % a.every:
                continue
            rng = random.Random(f"realshape/{a.shape}/{spec.loop_id}")
            d = raw / run / "loops" / spec.loop_id
            d.mkdir()
            (d / "spec.json").write_text(json.dumps(spec.to_json(), indent=1), encoding="utf-8")
            recs = [record(spec, x, a.shape, rng) for x in range(ATTEMPTS + 1)]
            (d / "proposals.jsonl").write_text("".join(records.dumps(r, separators=(",", ":")) + LF for r in recs),
                                               encoding="utf-8")
            info = {"loop_id": spec.loop_id, "exit_reason": "truncated", "exit_detail": None, "done": True,
                    "truncated": True, "K_reached": 99, "attempts": ATTEMPTS, "valid": 99, "accepted": 10,
                    "failures": 51, "final_incumbent": 140, "sigma0_ll": 0.5, "sigma0_err": 0.25, "T_0": 0.5,
                    "tier_mismatches": 0}
            if spec.proposer.kind in config.CONTROL_KINDS:
                check = {"loop_id": spec.loop_id, "status": "complete", "agree": True, "n_checked": 3,
                         "evaluator": "x" * 64}
                info["sandbox_check"] = {k: v for k, v in check.items() if k != "loop_id"}
                (d / scheck.CHECK).write_text(json.dumps(check, indent=1), encoding="utf-8")
            (d / "loop.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
            if spec.proposer.kind == "llm":
                ledger += ledger_lines(spec, a.shape, rng)
            made += 1
            recs_n += len(recs)
        if cfg.has_paid_calls():
            (raw / run / "ledger.jsonl").write_text("".join(x + LF for x in ledger), encoding="utf-8")
        c = com / run
        c.mkdir(parents=True)
        (c / "partition.json").write_text(json.dumps({"loops": [s.loop_id for s in cfg.loops],
                                                      "config_sha256": cfg.sha256}), encoding="utf-8")
        sessions = [{"science_hash": {k: "%064x" % 2 for k in ("llm", "c2", "c3-tpe", "c5", "c3-random")},
                     "infra_hash": "%064x" % 3, "git_commit": "%040x" % 4, "git_dirty_tracked": False,
                     "git_untracked_code": False, "started_utc": "2026-10-20T00:00:00+00:00",
                     "ended_utc": "2026-10-30T00:00:00+00:00"} for _ in range(20)]
        (c / "meta.json").write_text(json.dumps({"start": {"run_id": run, "loops": starts, "git_commit": "%040x" % 4},
                                                 "final": {"sessions": sessions}}), encoding="utf-8")
        (c / "sessions.jsonl").write_text("".join(json.dumps({"type": "start", **s}) + LF for s in sessions),
                                          encoding="utf-8")
        summary[run] = {"config_loops": len(cfg.loops), "generated_loops": made, "records": recs_n,
                        "ledger_lines": len(ledger) if cfg.has_paid_calls() else 0}
    print(json.dumps({"shape": a.shape, "every": a.every, **summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
