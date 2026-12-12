"""Build ``harness/configs/m2-controls-session2.txt``, the controls' second session (the researcher's answer of
2026-11-08, "Split G2"): every C3-TPE and C2 loop at n = 200 that H1/H2's item D needs, as ``analysis.h1h2.design()``
selects them (120 + 120), minus the loops ``m2-controls-session1.txt`` already ran, in ``m2-controls.json``'s own order.

    uv run python -m analysis.m2_controls_session2 [--out PATH]

It reads only the committed configs (``m2-f1-grid.json`` and ``m2-controls.json``, through ``design()``) and the
session-1 list. It reads no loop record and no result. It refuses (an assertion) unless the counts are 120, 120 and
238 and session 1 overlaps in exactly 2 loops.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from analysis import h1h2
from harness import config

REPO = Path(__file__).resolve().parents[1]
CONTROLS = REPO / "harness" / "configs" / "m2-controls.json"
SESSION1 = REPO / "harness" / "configs" / "m2-controls-session1.txt"
OUT = REPO / "harness" / "configs" / "m2-controls-session2.txt"


def session2() -> tuple[list[str], list[str], str]:
    dz = h1h2.design()
    need = set(dz.loops["tpe"]) | set(dz.loops["c2"])
    assert len(dz.loops["tpe"]) == 120 and len(dz.loops["c2"]) == 120 and len(need) == 240, len(need)
    s1 = config.read_selection(SESSION1)
    assert len(s1) == 10, len(s1)
    order = [s.loop_id for s in config.load_config(CONTROLS).loops]
    assert len(order) == len(set(order)) == 1200, len(order)
    assert need <= set(order)
    done = sorted(need & set(s1))
    todo = [lid for lid in order if lid in need and lid not in done]
    assert len(todo) == 238 and len(done) == 2, (len(todo), done)
    for lid in todo:
        assert "-n200-" in lid and (lid.endswith("-c2") or lid.endswith("-c3t")), lid
    return todo, done, hashlib.sha256(CONTROLS.read_bytes()).hexdigest()


def text(todo: list[str], cfg_sha: str) -> str:
    head = [
        "# The controls' second session (the researcher's answer of 2026-11-08, \"Split G2\"): every C3-TPE and C2",
        "# loop at n = 200 that H1/H2's item D needs (analysis.h1h2.design(), 120 + 120 loops), minus the two that",
        "# m2-controls-session1.txt ran, in harness/configs/m2-controls.json's own order: 238 loops. Built by",
        "# analysis/m2_controls_session2.py from the committed configs only, before the N100 read any gate result.",
        "# An unpaid runner, run only when no paid session is live, to its end, sandbox checks included:",
        "# --config harness/configs/m2-controls.json --run-id m2-controls --only-file <this file>",
        f"# m2-controls.json sha256 {cfg_sha}",
    ]
    return "\n".join(head + todo) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    todo, done, cfg_sha = session2()
    Path(a.out).write_bytes(text(todo, cfg_sha).encode("utf-8"))
    print(f"C3-TPE {sum(l.endswith('-c3t') for l in todo)}, C2 {sum(l.endswith('-c2') for l in todo)}, "
          f"total {len(todo)}; session 1 already ran {', '.join(done)}; m2-controls.json sha256 {cfg_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
