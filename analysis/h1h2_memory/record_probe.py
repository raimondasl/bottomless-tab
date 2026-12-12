"""Memory probe for the H1/H2 runner's load_run: one synthetic attempt record of each kind, shaped as
harness/loop.py writes it (records.new_record, every section 5.7 field), with text fields at their code caps.
No real record is read. Measures, per kind: the JSON line's bytes, tracemalloc's retained bytes per parsed record,
and (at scale) the process's private bytes per record when records are loaded as loop_summary.load_run loads them
(records.read_jsonl of a proposals.jsonl, then sorted by a). Also a ledger call record (budget.record_call's shape).

    uv run python <this> <workdir> <loops_for_scale>
"""
from __future__ import annotations

import ctypes
import gc
import json
import random
import sys
import tracemalloc
from ctypes import wintypes
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from harness import records  # noqa: E402


class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD)
_k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL


def mem() -> dict:
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    if not _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise OSError(ctypes.get_last_error())
    return {"private": c.PrivateUsage, "peak_commit": c.PeakPagefileUsage, "ws": c.WorkingSetSize,
            "peak_ws": c.PeakWorkingSetSize}


MiB = 1024 * 1024
LOOP_ID = "main-pool-035-d9-n20000-F1-D1-K100-luna-flex"  # 44 chars, the longest grid id shape
TPE_ID = "main-pool-035-d9-n200-F1-D1-K100-c3t"
TS = "2026-10-25T12:34:56.123456+00:00"
rng = random.Random(1)


def hx(n=64):
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def f():
    return rng.uniform(-1, 1) * 0.123456789


def path(loop, a, name):
    return f"results/raw/loops/m2-f1-grid/loops/{loop}/attempts/a{a:04d}/{name}"


def ident(loop, kind, label, a, t, k):
    return dict(run_id="m2-f1-grid", loop_id=loop, namespace="main", instance_id="pool-035", card_hash=hx(),
                draw=9, n_val=20000, arm="F1", disclosure="D1", K=100, proposer_label=label, proposer_kind=kind,
                eval_mode="sandbox", a=a, t=t, k=k, parent_attempt=max(a - 3, 0) if a else None,
                incumbent_after=max(a - 3, 0), created_utc=TS, committed_utc=TS)


def llm_fields(loop, a):
    return dict(call_ids=[f"{loop}/a{a}/0"], tries=1, provider="openai", upstream_provider=None,
                # model_returned below is synthetic: an invented string, not one a provider returned
                model_requested="gpt-6-luna", model_returned="gpt-6-luna-2026-09-30", tier_requested="flex",
                service_tier="flex", reasoning_effort="medium", max_tokens=16000, input_tokens=23456,
                cached_input_tokens=12288, output_tokens=7890, reasoning_tokens=5432, finish_reason="stop",
                truncated_reply=False, api_seconds=f() + 90, cost_usd_list=f() + 0.05, cost_usd_provider=None,
                flags=[], prompt_sha256=hx(), prompt_bytes=41234, window_valid_shown=10, window_failed_shown=3,
                llm_cost_usd=f() + 0.05)


def code_fields(loop, a, summary):
    return dict(proposal_sha256=hx(), executed_sha256=hx(), code_bytes=8123, code_path=path(loop, a, "train.py"),
                diff_path=path(loop, a, "diff.patch"), diff_added=37, diff_removed=21, summary=summary,
                summary_source="reply", static_flags=["subprocess"], fit_seed=3141592653)


def exec_fields():
    return dict(train_seconds=f() + 40, predict_seconds=f() + 9, predict_timeout_s=24.3, predict_headroom_used=0.41,
                stage_b_headroom_used=0.37, cv_seconds_used=None, train_rc=0, predict_rc=0, oom_killed=False,
                launch_retries=0, output_bytes=1234, slot_wait_seconds=f() + 3, host_score_seconds=f() + 1,
                host_fit_seconds=None, host_predict_us_per_row=None, untrusted_fit_seconds=f() + 38,
                purity_checked=True, purity_sampled=False, purity_ok=True, purity_max_diff=1.2e-9,
                evaluations_discarded=0, stage_reached=None, cpu_seconds=f() + 55)


def score_fields():
    d = {k: f() for k in ("V_ll", "V_err", "V2_ll", "V2_err", "TR_ll", "TR_err", "T_ll", "T_ll_se", "T_err",
                          "T_err_se", "T_ll_prefix", "T_err_prefix", "shadow_ll", "shadow_err", "oracle_max_err")}
    d.update(T_rows=600000, cv_ll=None, cv_fold_ll=None)
    d.update({k: f() for k in ("dV", "sd_dV", "corr_v_parent", "dV2", "dT_ll", "se_dT_ll", "dT_err", "se_dT_err",
                               "dT_ll_prefix", "se_dT_ll_prefix", "dT_full", "delta_headroom", "delta_se",
                               "delta")})
    d.update(delta_binding="se", near_delta=True, label=False, label_rows=600000, label_status="resolved")
    return d


SUMMARY = "x" * 100  # SUMMARY_MAX_CHARS (prompt.py): 100 characters, at most 200 bytes
LINE = "y" * 300  # LINE_MAX_BYTES
DETAILS = "z" * 1500  # DETAILS_MAX_BYTES
FAIL_DETAIL = "w" * 2100  # sandbox detail[-2000:] plus the evaluator's prefix


def rec_llm_valid(a, accepted=False):
    r = records.new_record(**ident(LOOP_ID, "llm", "luna-flex", a, a, a), **llm_fields(LOOP_ID, a),
                           **code_fields(LOOP_ID, a, SUMMARY), **exec_fields(), **score_fields(), status="valid",
                           shown_text={"line": LINE, "details": None}, redactions=0, rule="greedy",
                           feedback_value=f(), feedback_text="accepted, validation log-loss 0.4321",
                           eta=None, would_accept=accepted, accepted=accepted, accept_blocked=None,
                           arrays_path=path(LOOP_ID, a, "arrays.npz"),
                           pred_path=path(LOOP_ID, a, "pred.npy"),
                           artifact_path=path(LOOP_ID, a, "artifact") if accepted else None,
                           artifact_sha256=hx() if accepted else None)
    return records.check_record(r)


def rec_llm_failed(a):
    e = exec_fields()
    r = records.new_record(**ident(LOOP_ID, "llm", "luna-flex", a, None, a), **llm_fields(LOOP_ID, a),
                           **code_fields(LOOP_ID, a, SUMMARY), **e, status="failed", failure_stage="train",
                           failure_kind="train_error", failed_at=None, failure_detail=FAIL_DETAIL,
                           shown_text={"line": LINE, "details": DETAILS}, redactions=2, would_accept=None,
                           accepted=False)
    return records.check_record(r)


def rec_tpe_valid(a):
    d = ident(TPE_ID, "c3-tpe", "c3t", a, a, a)
    d.update(run_id="m2-controls", n_val=200, eval_mode="host")
    r = records.new_record(**d, **code_fields(TPE_ID, a, SUMMARY), tries=1, llm_cost_usd=0.0, **exec_fields(),
                           **score_fields(), status="valid", shown_text={"line": LINE, "details": None},
                           redactions=0, rule="greedy", feedback_value=f(),
                           feedback_text="rejected, validation log-loss 0.4321", would_accept=False, accepted=False,
                           arrays_path=path(TPE_ID, a, "arrays.npz"))
    return records.check_record(r)


def rec_tpe_failed(a):
    d = ident(TPE_ID, "c3-tpe", "c3t", a, None, a)
    d.update(run_id="m2-controls", n_val=200, eval_mode="host")
    r = records.new_record(**d, **code_fields(TPE_ID, a, SUMMARY), tries=1, llm_cost_usd=0.0, **exec_fields(),
                           status="failed", failure_stage="train", failure_kind="train_timeout",
                           failure_detail=FAIL_DETAIL, shown_text={"line": LINE, "details": DETAILS}, redactions=0,
                           accepted=False)
    return records.check_record(r)


def ledger_call(a, i=0):
    """budget.record_call's 'call' record (budget._identity plus the call fields)."""
    return {"call_id": f"{LOOP_ID}/a{a}/{i}", "run_id": "m2-f1-grid", "loop_id": LOOP_ID, "a": a, "try": i,
            "milestone": "M2", "experiment": "m2-f1-grid", "arm": "F1", "instance_id": "pool-035", "n_val": 20000,
            "draw": "main:9", "provider": "openai", "model_requested": "gpt-6-luna", "tier_requested": "flex",
            "reasoning_effort": "medium", "max_tokens": 16000, "price_source_date": "2026-10-08", "utc": TS,
            # model_returned below is synthetic: an invented string, not one a provider returned
            "type": "call", "source": "live", "model_returned": "gpt-6-luna-2026-09-30", "service_tier": "flex",
            "upstream_provider": None, "input_tokens": 23456, "cached_input_tokens": 12288, "cache_write_tokens": 0,
            "output_tokens": 7890, "reasoning_tokens": 5432, "cost_usd_list": f() + 0.05, "cost_usd_provider": None,
            "cost_usd": f() + 0.05, "finish_reason": "stop", "seconds": f() + 90, "problem": None, "detail": None,
            "flags": [], "tier_mismatch": False, "served_tier": "flex"}


KINDS = {"llm_valid_rejected": lambda a: rec_llm_valid(a, False), "llm_valid_accepted": lambda a: rec_llm_valid(a, True),
         "llm_failed_train": rec_llm_failed, "tpe_valid": rec_tpe_valid, "tpe_failed": rec_tpe_failed,
         "ledger_call": ledger_call}


def line_of(rec) -> bytes:
    return (records.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8")


def per_kind(n=3000) -> dict:
    out = {}
    for name, make in KINDS.items():
        lines = [line_of(make(1 + (j % 150))) for j in range(n)]
        nbytes = sum(len(x) for x in lines) / n
        gc.collect()
        tracemalloc.start()
        s0 = tracemalloc.take_snapshot()  # noqa: F841 (warm)
        base = tracemalloc.get_traced_memory()[0]
        kept = [json.loads(x.decode("utf-8")) for x in lines]
        cur = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        out[name] = {"json_bytes": round(nbytes), "tracemalloc_bytes_per_record": round((cur - base) / n),
                     "keys": len(kept[0])}
        del kept
    return out


def at_scale(workdir: Path, loops: int, kind: str) -> dict:
    """Write ``loops`` proposals.jsonl files of 151 records of one kind (index 0 aside), then load each as load_run
    does (records.read_jsonl, sorted by a), keeping all; private bytes and peak commit measured around it."""
    workdir.mkdir(parents=True, exist_ok=True)
    make = KINDS[kind]
    files = []
    for j in range(loops):
        p = workdir / f"{kind}-{j:04d}.jsonl"
        if not p.exists():
            p.write_bytes(b"".join(line_of(make(a if a else 1)) for a in range(151)))
        files.append(p)
    gc.collect()
    m0 = mem()
    kept = []
    for p in files:
        kept.append(sorted(records.read_jsonl(p), key=lambda r: r["a"]))
    gc.collect()
    m1 = mem()
    nrec = loops * 151
    fbytes = sum(p.stat().st_size for p in files)
    res = {"kind": kind, "loops": loops, "records": nrec, "file_bytes_per_record": round(fbytes / nrec),
           "private_bytes_per_record": round((m1["private"] - m0["private"]) / nrec),
           "ws_bytes_per_record": round((m1["ws"] - m0["ws"]) / nrec),
           "private_MiB_delta": round((m1["private"] - m0["private"]) / MiB, 1),
           "peak_commit_MiB_after": round(m1["peak_commit"] / MiB, 1), "private_MiB_before": round(m0["private"] / MiB, 1)}
    del kept
    gc.collect()
    m2 = mem()
    res["private_MiB_after_free"] = round(m2["private"] / MiB, 1)
    return res


def big_file_transient(workdir: Path, n: int) -> dict:
    """records.read_jsonl's transient on one large file (the ledger): n call records in one file."""
    p = workdir / f"ledger-{n}.jsonl"
    if not p.exists():
        with open(p, "wb") as fh:
            for j in range(n):
                fh.write(line_of(ledger_call(1 + j, 0)))  # unique call ids, as the real ledger's
    gc.collect()
    m0 = mem()
    seen, kept = set(), []
    for r in records.read_jsonl(p):  # loop_summary.load_run's ledger read, as written there
        if r.get("type") in ("call", "call_unknown", "call_failed") and r.get("call_id") not in seen:
            seen.add(r["call_id"])
            kept.append(r)
    gc.collect()
    m1 = mem()
    return {"ledger_records": n, "file_MiB": round(p.stat().st_size / MiB, 1),
            "kept_private_bytes_per_record": round((m1["private"] - m0["private"]) / n),
            "peak_commit_MiB": round(m1["peak_commit"] / MiB, 1), "private_MiB_before": round(m0["private"] / MiB, 1),
            "private_MiB_after": round(m1["private"] / MiB, 1)}


if __name__ == "__main__":
    work = Path(sys.argv[1])
    loops = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    print(json.dumps({"start": mem()}))
    print(json.dumps({"per_kind": per_kind()}, indent=1))
    for kind in ("llm_valid_rejected", "llm_failed_train", "tpe_valid"):
        print(json.dumps(at_scale(work / "files", loops, kind)))
    print(json.dumps(big_file_transient(work / "files", 54000)))
    print(json.dumps({"end": mem()}))
