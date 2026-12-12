"""Phase-by-phase memory of the H1/H2 runner's chain, using the runner's own functions on an existing loop tree.

    uv run python <this> --raw RAW --committed COM [--chain] [--B 20000] [--tracemalloc] [--out FILE]

Run from the checkout's root (``analysis.h1h2`` is imported from there). It writes nothing but ``--out``.
Phases: imports; ``loop_summary.load_run`` of both runs (as ``interim`` calls it); with ``--chain``, item D
(``loop_states``), ``check_structure``, ``select``, ``lines_of``, ``check_lines``, ``primary_rows``, the six calls
at B and the sensitivity reading at B (as ``interim`` makes them). At each phase: this process's private bytes, its
peak private bytes so far (PeakPagefileUsage), working set and peak working set. ``--tracemalloc`` adds Python's
traced bytes per phase (slower). Also counts loops, records and ledger entries loaded, and the JSONL bytes read.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import ctypes  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402
from ctypes import wintypes  # noqa: E402
from pathlib import Path  # noqa: E402

MiB = 1024 * 1024


class PMC_EX(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


_k32 = ctypes.WinDLL("kernel32")
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(PMC_EX), wintypes.DWORD)
PHASES: list[dict] = []
T0 = time.perf_counter()


def snap(name: str, **extra) -> None:
    c = PMC_EX()
    c.cb = ctypes.sizeof(c)
    _k32.K32GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    row = {"phase": name, "t_s": round(time.perf_counter() - T0, 2), "private_mib": round(c.PrivateUsage / MiB, 1),
           "peak_private_mib": round(c.PeakPagefileUsage / MiB, 1), "ws_mib": round(c.WorkingSetSize / MiB, 1),
           "peak_ws_mib": round(c.PeakWorkingSetSize / MiB, 1), **extra}
    if tracemalloc.is_tracing():
        cur, peak = tracemalloc.get_traced_memory()
        row.update(traced_mib=round(cur / MiB, 1), traced_peak_mib=round(peak / MiB, 1))
    PHASES.append(row)
    print(json.dumps(row), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--committed", type=Path, required=True)
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--tracemalloc", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--ledger-only", action="store_true")
    a = ap.parse_args()
    if a.tracemalloc:
        tracemalloc.start()
    snap("start")
    from threadpoolctl import threadpool_limits

    from analysis import h1h2 as h
    from analysis import loop_summary as ls
    gc.collect()
    snap("imports")
    jsonl_bytes = sum(p.stat().st_size for r in h.INPUT_RUNS for p in (a.raw / r / "loops").glob("*/proposals.jsonl"))
    ledger_bytes = sum((a.raw / r / "ledger.jsonl").stat().st_size for r in h.INPUT_RUNS
                       if (a.raw / r / "ledger.jsonl").exists())
    if a.ledger_only:  # load_run's ledger step alone (records.read_jsonl, then the CALL_TYPES filter)
        from harness import records
        kept = []
        for r in h.INPUT_RUNS:
            seen = set()
            for x in records.read_jsonl(a.raw / r / "ledger.jsonl"):
                if x.get("type") in ls.CALL_TYPES and x.get("call_id") not in seen:
                    seen.add(x["call_id"])
                    kept.append(x)
        snap("ledger_only", ledger_entries=len(kept), ledger_jsonl_mib=round(ledger_bytes / MiB, 1))
        if a.out:
            a.out.write_text(json.dumps(PHASES, indent=1), encoding="utf-8")
        return 0
    with threadpool_limits(limits=1):
        runs = [ls.load_run(r, a.raw, a.committed) for r in h.INPUT_RUNS]
        n_loops = sum(len(r.loops) for r in runs)
        n_recs = sum(len(lg.records) for r in runs for lg in r.loops)
        n_ledger = sum(len(r.ledger) for r in runs)
        snap("load_run", loops=n_loops, records=n_recs, ledger_entries=n_ledger,
             proposals_jsonl_mib=round(jsonl_bytes / MiB, 1), ledger_jsonl_mib=round(ledger_bytes / MiB, 1),
             per_run={r.run_id: {"loops": len(r.loops), "records": sum(len(lg.records) for lg in r.loops),
                                 "ledger": len(r.ledger)} for r in runs})
        gc.collect()
        snap("load_run+gc")
        if a.chain:
            dz = h.design()
            flags, states = h.loop_states(a.raw, dz)
            snap("item_d", flags=flags)
            h.check_structure(a.raw, dz)
            kept, sel_runs = h.select(runs, dz)
            ls.check_pooling(sel_runs, exploratory=False)
            lines = h.lines_of(kept)
            h.check_lines(lines, states)
            rows = h.primary_rows(lines)
            snap("rows", rows={k: len(v) for k, v in rows.items()})
            results = h.six_calls(rows["luna"], rows["tpe"], a.B)
            snap("six_calls", B=a.B)
            errors: list = []
            sens = h.sensitivity(lines, a.B, errors)
            snap("sensitivity", B=a.B)
            blocks = (h.tests_block(results), h.tests_block(sens[0]), h.replicate_hashes(results))
            snap("blocks", n=len(blocks))
            del results, sens, blocks
    if a.out:
        a.out.write_text(json.dumps(PHASES, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
