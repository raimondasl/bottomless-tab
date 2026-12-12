"""Check that one SU behaves as the standard error of the starting script's validation score (review of 2026-12-11).

sigma0 (harness/loopscore.py:sigma0) is the exact sd of one row's log-loss over (x, y): the mean over the private rows of
sum_k P(k|x) l_k(x)^2, minus T^2. If it is right, then for each loop z = (V_0 - T_0) * sqrt(n) / sigma0_ll, the starting
script's validation error in SU, is close to N(0, 1) over draws, so its sd is about 1. Had sigma0 left out the labels'
own variance, the sd would be well above 1.

Reads only the committed loop summaries of the luna F1 grid (results/loops/m2-f1-grid/loops.jsonl) and prints aggregates.
At each n the 120 loops come from 120 separate (task, draw) pairs; the same pair's loops at different n share nested
validation rows, so the three rows of the table are not independent of each other.

Run: uv run --no-sync python -m analysis.su_calibration_check
"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

LOOPS = Path(__file__).resolve().parents[1] / "results" / "loops" / "m2-f1-grid" / "loops.jsonl"


def main() -> None:
    by_n: dict[int, list[float]] = {}
    skipped = 0
    with LOOPS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("V_0") is None or r.get("T_0") is None or not r.get("sigma0_ll"):
                skipped += 1
                continue
            z = (r["V_0"] - r["T_0"]) * math.sqrt(r["n_val"]) / r["sigma0_ll"]
            by_n.setdefault(int(r["n_val"]), []).append(z)
    print(f"source: {LOOPS.relative_to(LOOPS.parents[3]).as_posix()}; loops skipped for missing fields: {skipped}")
    print("n | loops | mean z (SE) | sd z | sd of a sample sd under N(0,1)")
    for n in sorted(by_n):
        z = by_n[n]
        k, m, s = len(z), st.fmean(z), st.stdev(z)
        print(f"{n:,} | {k} | {m:+.3f} ({s / math.sqrt(k):.3f}) | {s:.3f} | {1 / math.sqrt(2 * (k - 1)):.3f}")


if __name__ == "__main__":
    main()
