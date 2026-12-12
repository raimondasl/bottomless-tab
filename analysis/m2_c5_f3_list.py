"""Build ``harness/configs/m2-c5-f0f3-f3.txt``, the F3 half of C5 under F0/F3 (the researcher's decision of
2026-11-08, results/decisions.md, 2026-11-08 (later), item 2: C5 under F0 is dropped, C5 under F3 is kept): every
loop of ``m2-c5-f0f3.json`` whose arm is F3, in the config's own order, 120 loops. The config itself is unchanged.

    uv run python -m analysis.m2_c5_f3_list [--out PATH]

It reads only the committed config. It reads no loop record and no result. It refuses (an assertion) unless the
config holds 240 loops, 120 under each of F0 and F3, all C5 at n = 200, and the list is 120 F3 loops.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from harness import config

REPO = Path(__file__).resolve().parents[1]
C5F = REPO / "harness" / "configs" / "m2-c5-f0f3.json"
OUT = REPO / "harness" / "configs" / "m2-c5-f0f3-f3.txt"


def f3_loops() -> tuple[list[str], str]:
    loops = list(config.load_config(C5F).loops)
    assert len(loops) == len({s.loop_id for s in loops}) == 240, len(loops)
    by_arm = {arm: [s for s in loops if s.arm == arm] for arm in ("F0", "F3")}
    assert len(by_arm["F0"]) == len(by_arm["F3"]) == 120 and {s.arm for s in loops} == {"F0", "F3"}
    for s in loops:
        assert s.proposer.kind == "c5" and s.n_val == 200 and s.namespace == "main", s.loop_id
    todo = [s.loop_id for s in by_arm["F3"]]
    assert len(todo) == 120 and all("-F3-" in lid for lid in todo), todo[:3]
    return todo, hashlib.sha256(C5F.read_bytes()).hexdigest()


def text(todo: list[str], cfg_sha: str) -> str:
    head = [
        "# C5 under F3, the half of m2-c5-f0f3.json that runs (the researcher's decision of 2026-11-08,",
        "# results/decisions.md, 2026-11-08 (later), item 2: C5 under F0 is dropped, on its pre-registered role,",
        "# after the gate readings, not for compute). Every F3 loop of harness/configs/m2-c5-f0f3.json, in its own",
        "# order: 120 loops. Built by analysis/m2_c5_f3_list.py from the committed config only. The config is",
        "# unchanged; its comment's hold until the reading before K = 300 ended with section 9.7's compute trigger",
        "# (same entry, items 1 and 2).",
        "# An unpaid runner, run only when no paid session is live, to its end, sandbox checks included:",
        "# --config harness/configs/m2-c5-f0f3.json --run-id m2-c5-f0f3 --only-file <this file>",
        f"# m2-c5-f0f3.json sha256 {cfg_sha}",
    ]
    return "\n".join(head + todo) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    todo, cfg_sha = f3_loops()
    Path(a.out).write_bytes(text(todo, cfg_sha).encode("utf-8"))
    print(f"C5 under F3: {len(todo)} loops; m2-c5-f0f3.json sha256 {cfg_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
