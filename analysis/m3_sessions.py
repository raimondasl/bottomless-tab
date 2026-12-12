"""M3's session lists: each loop block's loops, in its config's order, cut into committed ``--only-file`` lists that
the 285H runs one after another (the M3 runbook, ``docs/m3-runbook.md``, section 4).

    uv run python -m analysis.m3_sessions write
    uv run python -m analysis.m3_sessions check

**Why lists.** The runner's start check reads C:'s free space and refuses a session unless it covers the session's
projection (``runner.projected_bytes`` for each loop not yet started), the live runners' projections and the 30 GB
floor (``harness/runner.py``, ``Session._disk_check``). C:'s free space is never read off the 285H
(results/decisions.md, 2026-11-09 (afternoon): "yes to dropping free space"), so the lists are cut from committed
files alone, each with a start projection of at most ``CAP_GB``. A whole online-confirmation block would reserve
about 440 GB.

**The cut** (Claude's choices, in the runbook the researcher approves): contiguous slices of the config's own loop
order (``RunConfig.select`` keeps a list's order, and the runner runs the loops of a list in that order), of at most
``SIZES[block]`` loops:
- the two real-data blocks: one list each (their whole start projection is about 40 GB);
- online confirmation: 48 loops, two full rounds of its 24 loops in flight;
- GLM-5.3: 8 loops, its loops in flight, so a session runs in one round (``analysis/m3_budget.py``'s session plan).

Every list's start projection must be at most ``CAP_GB``, or ``write`` refuses.

**What it reads:** the four M3 configs, the SCM instance cards' class counts and the real-check record's pool sizes,
through ``analysis.m3_budget``'s own loaders and disk formula. It reads no loop record, cost row or free-space figure.

``write`` writes ``harness/configs/m3-sessions/<block>-s<k>.txt``. Each file starts with a header of '#' lines, which
``harness.config.read_selection`` skips, followed by one loop id per line. ``check`` exits 1 if any committed file
differs from what ``write`` would write, or if a file is missing or extra. Neither command prints a path or a free-space
figure. The spend guard is not decided here: before each session ``runner budget`` must say the list fits, and if it
does not, the list is split (the runbook, section 4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from analysis import m3_budget as mb
from harness import config, runner

OUT = mb.CONFIGS / "m3-sessions"
CAP_GB = 90.0
SIZES = {"m3-real-greedy": 120, "m3-online-confirmation": 48, "m3-real-online": 120, "m3-second-proposer": 8}


def start_bytes(s: config.LoopSpec, sizes: dict) -> int:
    """``runner.projected_bytes`` for a loop not yet started, as the start check counts it (``m3_budget.disk``)."""
    lay, k = mb.layout_of(s, sizes)
    return runner.projected_bytes(s, s.max_attempts + 1, s.K, lay, k)


def plan(cfgs: dict[str, config.RunConfig] | None = None) -> dict[str, list[dict]]:
    """Each block's lists: the loop ids and the start projection in GB, in the config's order."""
    cfgs = cfgs if cfgs is not None else mb.load_blocks()
    if set(cfgs) != set(SIZES):
        raise ValueError(f"the blocks are {sorted(SIZES)}, not {sorted(cfgs)}")
    sizes = mb.all_sizes(*cfgs.values())
    out: dict[str, list[dict]] = {}
    for block, cfg in cfgs.items():
        loops = list(cfg.loops)
        n = SIZES[block]
        lists = []
        for i in range(0, len(loops), n):
            part = loops[i:i + n]
            gb = sum(start_bytes(s, sizes) for s in part) / mb.GB
            if gb > CAP_GB:
                raise ValueError(f"{block}: list {len(lists) + 1} projects {gb:.1f} GB, above {CAP_GB:g} GB")
            lists.append({"ids": [s.loop_id for s in part], "first": i + 1, "last": i + len(part), "gb": gb})
        out[block] = lists
    return out


def render(block: str, k: int, lists: list[dict]) -> str:
    x = lists[k - 1]
    head = [
        f"# Session list {k} of {len(lists)} of run {block} (the M3 runbook, docs/m3-runbook.md, section 4): loops",
        f"# {x['first']}-{x['last']} of harness/configs/{mb.BLOCKS[block][0]} in its own order, start projection "
        f"{x['gb']:.1f} GB by",
        f"# harness/runner.py projected_bytes (loops not yet started), at most {CAP_GB:g} GB. Written by",
        "# `uv run python -m analysis.m3_sessions write` from committed files only. Before the session,",
        "# `runner budget` must say this list fits the spend guard.",
    ]
    return "\n".join(head + x["ids"]) + "\n"


def files(p: dict[str, list[dict]] | None = None) -> dict[Path, str]:
    p = p if p is not None else plan()
    return {OUT / f"{block}-s{k}.txt": render(block, k, lists)
            for block, lists in p.items() for k in range(1, len(lists) + 1)}


def write() -> int:
    want = files()
    OUT.mkdir(parents=True, exist_ok=True)
    extra = sorted(p.name for p in OUT.glob("*.txt") if p not in want)
    if extra:
        print(f"REFUSED: files not in the plan: {extra}", file=sys.stderr)
        return 2
    for path, text in want.items():
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"ok: {len(want)} lists")
    return 0


def check() -> int:
    want = files()
    have = {p for p in OUT.glob("*.txt")} if OUT.exists() else set()
    bad = sorted(p.name for p in want if not p.exists() or p.read_text(encoding="utf-8") != want[p])
    bad += sorted(p.name for p in have - set(want))
    print("ok: the committed lists are the plan's" if not bad else f"FAIL: {bad}")
    return 0 if not bad else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("write", "check"))
    a = ap.parse_args(argv)
    return write() if a.cmd == "write" else check()


if __name__ == "__main__":
    sys.exit(main())
