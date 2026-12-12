"""The M1 run order against the M1 cap (``budget.MILESTONE_CAPS``: $110 from 2026-10-22, $70 from 2026-10-20, $50
from 2026-10-08, $40 before; the order was approved under $50), and PLAN §13's phase totals at the proposer
diagnostic's rates (PLANNING ARITHMETIC: no result, not pre-registered, not a gate input).

    uv run python analysis/m1_budget_order.py --run-id m1-budget-order-YYYYMMDD [--unrecorded-usd X]

Reads:
- the run configs and stage files of M1's three paid proposers: ``harness/configs/m1-pilot-luna.json`` with
  ``m1-pilot-luna-stage1.txt`` and ``-stage2.txt`` (the loops left are stage 3), ``m1-frontier.json`` with
  ``m1-frontier-loop1.txt`` and ``-loop2.txt``, and ``m1-smoke2.json`` (GLM-5.3: one loop at a time, or stage 1's two
  loops at once with ``m1-smoke2-stage1.txt``). Each step's reservation and limit are the planning guard's
  (``budget.plan``: what ``runner budget`` prints);
- recorded spend: ``results/costs.csv`` plus every run's unbatched ledger calls (``budget.spend_summary``, as
  ``runner budget``), plus ``--unrecorded-usd``: spend known to be on its way but not in costs.csv yet, an estimate
  the caller gives (recorded in meta.json and printed beside every figure that uses it);
- the expected cost of a loop: ``results/diag/diag-20261007/proposers.csv`` (``analysis/diag_proposers.py``; one-step
  rates, exploratory) at the list price, which is what the budget counts (each costs.csv row at the larger of list
  and billed); the billed estimate is shown beside it.

Writes ``results/m1-budget-order/<run_id>/summary.md`` and ``meta.json``.

Rules of the arithmetic:
- A step fits when its reservation is at most min(limit - recorded spend, M1 cap - M1's recorded spend), exactly as
  ``budget.plan``. After a step runs, recorded spend grows by its expected cost (list). A step that does not fit is
  refused and the order goes on with the next step.
- The approved order (the researcher, 2026-10-08) is luna's three stages, then the GLM-5.3 smoke, then the two
  frontier loops last. It is computed twice: with the committed GLM-5.3 stage file (stage 1's two loops at once, then
  the other four one at a time with ``--only``), and with all six GLM-5.3 loops one at a time.
- The orders searched keep luna's stage 1 before its other stages (a new proposer's first stage is its pilot,
  CLAUDE.md); every other step may go anywhere. Steps of one kind (the two frontier loops, the six GLM-5.3 loops)
  cost the same, so orders that differ only by swapping them are counted once. The search runs GLM-5.3 one loop at a
  time.
- "Stage 2 in thirds" splits luna's stage 2 into three 8-loop steps. No such stage files are committed: it is an
  option for the researcher, computed here so the docs can state what it gives.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from analysis import diag_proposers as dp  # its GRID and the variants that stand for each proposer
from bottomless.seeds import REPO_ROOT
from harness import budget, config, llm
from harness.gitstate import git_state

CONFIGS = REPO_ROOT / "harness" / "configs"
LUNA, FRONTIER, GLM = (CONFIGS / f"m1-{x}.json" for x in ("pilot-luna", "frontier", "smoke2"))
LUNA_STAGES = (CONFIGS / "m1-pilot-luna-stage1.txt", CONFIGS / "m1-pilot-luna-stage2.txt")
FRONTIER_LOOPS = (CONFIGS / "m1-frontier-loop1.txt", CONFIGS / "m1-frontier-loop2.txt")
GLM_STAGE1 = CONFIGS / "m1-smoke2-stage1.txt"
OLD_PILOT = CONFIGS / "m1-pilot.json"  # the stopped DeepSeek pilot's config (its max_usd, for comparison)
PROPOSERS_CSV = REPO_ROOT / "results" / "diag" / "diag-20261007" / "proposers.csv"
OUT_ROOT = REPO_ROOT / "results" / "m1-budget-order"
MILESTONE = "M1"
# The order the researcher approved (2026-10-08): luna's three stages, the GLM-5.3 smoke, then the two frontier loops
# last (as approved 2026-10-04). GLM-5.3 with its committed stage file (G2: stage 1's two loops at once, then the
# other four one at a time), or all six one at a time.
APPROVED = {"stage_file": ("L1", "L2", "L3", "G2", "G", "G", "G", "G", "F", "F"),
            "one_at_a_time": ("L1", "L2", "L3", "G", "G", "G", "G", "G", "G", "F", "F")}
LUNA_LATER = ("L2", "L3", "L2/3")  # luna steps that come after its stage 1

# PLAN §13's other items (not proposer loops), unchanged on 2026-10-08: (low, high) in $.
OTHER = {"M0": {"API smoke calls; local CPU": (0.0, 10.0)},
         "M2": {"Occam, LLM judge and tagger on accepted edits": (25.0, 55.0), "compute": (0.0, 60.0)},
         "M3": {"strategy-level Occam": (5.0, 15.0), "compute": (0.0, 40.0)},
         "M4": {"best-of-N demo": (10.0, 30.0)}}
MVP_CAP = 500.0


@dataclass(frozen=True)
class Kind:
    """One kind of paid step: every step of a kind has the same loops count, reservation and expected cost."""
    key: str
    name: str
    loops: int
    reserve: float  # the planning guard's reservation for the step
    limit: float  # min(piece, max_usd) of its config
    cap: float  # the milestone's hard cap
    cost: float  # expected recorded cost (list)
    billed: float  # expected billed cost
    max_usd: float | None = None  # its config's max_usd (None: the piece alone)


@dataclass
class Outcome:
    loops: int = 0  # loops of the steps that ran
    refused: tuple = ()  # kinds of the steps refused, in order
    first_short: float | None = None  # how much the first refused step was short by
    min_margin: float | None = None  # the least room left at the start of a step that ran
    seq: tuple = ()  # (kind, ran, spend at start, margin)


def fits(k: Kind, total: float, ms: float) -> tuple[bool, float]:
    room = min(k.limit - total, k.cap - ms)
    return k.reserve <= room, room - k.reserve


def simulate(order, kinds: dict[str, Kind], total: float, ms: float) -> Outcome:
    o = Outcome()
    for key in order:
        k = kinds[key]
        ok, margin = fits(k, total, ms)
        o.seq += ((key, ok, total, margin),)
        if ok:
            o.loops += k.loops
            o.min_margin = margin if o.min_margin is None else min(o.min_margin, margin)
            total, ms = total + k.cost, ms + k.cost
        else:
            o.refused += (key,)
            if o.first_short is None:
                o.first_short = -margin
    return o


def orders(counts: dict[str, int], allowed=lambda prefix, key, left: True):
    """Every distinct order of a multiset of step kinds (``counts``) that ``allowed`` accepts step by step."""
    left = dict(counts)
    prefix: list[str] = []

    def rec():
        if not any(left.values()):
            yield tuple(prefix)
            return
        for key in left:
            if left[key] and allowed(prefix, key, left):
                left[key] -= 1
                prefix.append(key)
                yield from rec()
                prefix.pop()
                left[key] += 1

    yield from rec()


def luna_first(prefix, key, left) -> bool:
    return key not in LUNA_LATER or "L1" in prefix


def luna_first_overall(prefix, key, left) -> bool:
    return (key == "L1") if not prefix else luna_first(prefix, key, left)


@dataclass
class Search:
    n_orders: int
    max_loops: int
    all_loops: int
    by_refused: dict  # refused kinds -> [count, min short, max short, order with the least short]
    best: Outcome | None  # most loops, then the largest least margin
    n_all_fit: int


def _rank(o: Outcome) -> tuple:
    return o.loops, -1e9 if o.min_margin is None else o.min_margin


def search(kinds: dict[str, Kind], counts: dict[str, int], total: float, ms: float, allowed=luna_first) -> Search:
    n, best, n_all = 0, None, 0
    all_loops = sum(kinds[k].loops * c for k, c in counts.items())
    by_loops: dict[int, dict] = {}  # loops -> refused kinds -> [count, min short, max short, order with the least]
    for order in orders(counts, allowed):
        o = simulate(order, kinds, total, ms)
        n += 1
        n_all += o.loops == all_loops
        if best is None or _rank(o) > _rank(best):
            best = o
        if o.refused:
            e = by_loops.setdefault(o.loops, {}).setdefault(tuple(sorted(o.refused)),
                                                            [0, o.first_short, o.first_short, o])
            e[0] += 1
            e[1], e[2] = min(e[1], o.first_short), max(e[2], o.first_short)
            if o.first_short < e[3].first_short:
                e[3] = o
    top = best.loops
    return Search(n, top, all_loops, by_loops.get(top, {}), best, n_all)


# inputs -----------------------------------------------------------------------------------------------------------
def per_loop_costs(path: Path = PROPOSERS_CSV) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {r["variant"]: r for r in csv.DictReader(f)}


def _variant_for(cfg, row: dict, variant: str) -> None:
    """The config's proposer must be the diagnostic variant whose cost stands for it."""
    ps = {(s.proposer.model, s.proposer.tier or "default", s.proposer.reasoning_effort) for s in cfg.loops}
    if len(ps) != 1:
        raise SystemExit(f"{cfg.path}: more than one proposer: {sorted(ps)}")
    model, tier, effort = next(iter(ps))
    want = f"{model} {tier} {effort} + speed line"
    if row["setting"] != want:
        raise SystemExit(f"{cfg.path}: proposer {want!r}, but {variant} in {PROPOSERS_CSV.name} is {row['setting']!r}")


def reservation(cfg, ids: list[str]) -> float:
    """The planning guard's reservation for these loops of ``cfg`` (no attempts done), as ``runner budget``."""
    zero = budget.Spend(0.0, 0.0, 0.0, 0.0)
    return budget.plan(cfg.select(ids), {}, zero, cfg.max_usd, cfg.milestone).reserve


def kinds_and_counts(costs: dict[str, dict]) -> tuple[dict[str, Kind], dict[str, int], dict[str, int], dict]:
    """The step kinds, their counts with the committed stage files, and with luna's stage 2 in thirds."""
    luna, front, glm = (config.load_config(p) for p in (LUNA, FRONTIER, GLM))
    for cfg in (luna, front, glm):
        if cfg.milestone != MILESTONE:
            raise SystemExit(f"{cfg.path}: milestone {cfg.milestone}, not {MILESTONE}")
    var = {"luna": dp.PRIMARY, "frontier": dp.FRONTIER, "glm": dp.SECOND}
    for cfg, v in ((luna, var["luna"]), (front, var["frontier"]), (glm, var["glm"])):
        _variant_for(cfg, costs[v], v)
    s1, s2 = (config.read_selection(p) for p in LUNA_STAGES)
    s3 = [i for i in luna.loop_ids() if i not in s1 and i not in s2]
    f1, f2 = (config.read_selection(p) for p in FRONTIER_LOOPS)
    if len(f1) != 1 or len(f2) != 1 or sorted(f1 + f2) != sorted(front.loop_ids()):
        raise SystemExit("the frontier loop files must name its two loops, one each")
    g1 = config.read_selection(GLM_STAGE1)
    if len(g1) != 2 or not set(g1) <= set(glm.loop_ids()):
        raise SystemExit(f"{GLM_STAGE1.name} must name two GLM-5.3 loops")
    thirds = [s2[i::3] for i in range(3)] if len(s2) % 3 == 0 else None
    if thirds is None:
        raise SystemExit(f"luna stage 2 has {len(s2)} loops, not a multiple of 3")

    def lim(cfg):
        return min(llm.APPROVED_USD, cfg.max_usd) if cfg.max_usd is not None else llm.APPROVED_USD

    cap = budget.milestone_cap(MILESTONE)

    def kind(key, name, cfg, ids, v):
        r = costs[v]
        n = len(ids)
        return Kind(key, name, n, reservation(cfg, ids), lim(cfg), cap, n * float(r["usd_per_loop_list"]),
                    n * float(r["usd_per_loop_billed_est"]), cfg.max_usd)

    ks = {"L1": kind("L1", "luna stage 1", luna, s1, var["luna"]),
          "L2": kind("L2", "luna stage 2", luna, s2, var["luna"]),
          "L3": kind("L3", "luna stage 3 (the probes left)", luna, s3, var["luna"]),
          "L2/3": kind("L2/3", "a third of luna stage 2", luna, thirds[0], var["luna"]),
          "F": kind("F", "frontier loop (gpt-6.1-sol)", front, f1, var["frontier"]),
          "G": kind("G", "GLM-5.3 smoke loop", glm, glm.loop_ids()[:1], var["glm"]),
          "G2": kind("G2", "GLM-5.3 smoke stage 1 (both loops at once)", glm, g1, var["glm"])}
    # every step of a kind must reserve the same
    for ids in thirds[1:]:
        assert abs(reservation(luna, ids) - ks["L2/3"].reserve) < 1e-9
    assert abs(reservation(front, f2) - ks["F"].reserve) < 1e-9
    for i in glm.loop_ids():
        assert abs(reservation(glm, [i]) - ks["G"].reserve) < 1e-9
    committed = {"L1": 1, "L2": 1, "L3": 1, "F": len(front.loops), "G": len(glm.loops)}
    restaged = {"L1": 1, "L2/3": 3, "L3": 1, "F": len(front.loops), "G": len(glm.loops)}
    files = [LUNA, *LUNA_STAGES, FRONTIER, *FRONTIER_LOOPS, GLM, GLM_STAGE1, OLD_PILOT]
    return ks, committed, restaged, {"configs": files, "old_pilot_max_usd": config.load_config(OLD_PILOT).max_usd,
                                     "all_reserve": {
        "luna": reservation(luna, luna.loop_ids()), "frontier": reservation(front, front.loop_ids()),
        "glm": reservation(glm, glm.loop_ids())}}


# phase totals (PLAN §13) ------------------------------------------------------------------------------------------
def phase_totals(costs: dict[str, dict], recorded_m1: float) -> dict:
    """Per phase: (low, high) at list (what the caps count) and at the billed estimate, from the grid items of
    diag_proposers.GRID and PLAN §13's other items. M1 starts from its recorded spend."""
    out = {}
    for ms in ("M0", "M1", "M2", "M3", "M4"):
        items = []
        if ms == "M1":
            items.append(("recorded M1 spend (costs.csv and unbatched ledgers)", recorded_m1, recorded_m1,
                          recorded_m1, recorded_m1))
        for gms, item, v, n in dp.GRID:
            if gms == ms:
                li, bi = n * float(costs[v]["usd_per_loop_list"]), n * float(costs[v]["usd_per_loop_billed_est"])
                items.append((f"{item}, {v}", li, li, bi, bi))
        for item, (lo, hi) in OTHER.get(ms, {}).items():
            items.append((item, lo, hi, lo, hi))
        out[ms] = {"items": items, "list": (sum(i[1] for i in items), sum(i[2] for i in items)),
                   "billed": (sum(i[3] for i in items), sum(i[4] for i in items)),
                   "cap": budget.MILESTONE_CAPS.get(ms)}
    out["MVP"] = {"list": tuple(sum(out[m]["list"][j] for m in ("M0", "M1", "M2", "M3", "M4")) for j in (0, 1)),
                  "billed": tuple(sum(out[m]["billed"][j] for m in ("M0", "M1", "M2", "M3", "M4")) for j in (0, 1)),
                  "cap": MVP_CAP}
    return out


# report -----------------------------------------------------------------------------------------------------------
def d(x: float, n: int = 2) -> str:
    return f"-${-x:,.{n}f}" if x < 0 else f"${x:,.{n}f}"


def seq_text(o: Outcome, kinds) -> str:
    parts, i = [], 0
    while i < len(o.seq):
        key, ok = o.seq[i][0], o.seq[i][1]
        j = i
        while j < len(o.seq) and o.seq[j][0] == key and o.seq[j][1] == ok:
            j += 1
        parts.append(f"{key}" + (f" x{j - i}" if j - i > 1 else "") + ("" if ok else " (refused)"))
        i = j
    return ", ".join(parts)


def binding(k: Kind, total: float, ms: float) -> str:
    """The limit that leaves the least room for a step at recorded spend ``total`` (``ms`` of it the milestone's):
    the M1 cap, or the config's min(piece, max_usd)."""
    if k.cap - ms < k.limit - total:
        return f"M1 cap {d(k.cap)}"
    if k.max_usd is not None and k.max_usd < llm.APPROVED_USD:
        return f"max_usd {d(k.limit)}"
    return f"piece{' and max_usd' if k.max_usd == llm.APPROVED_USD else ''} {d(k.limit)}"


def order_table(o: Outcome, kinds, other: float = 0.0) -> list[str]:
    """One row per step. ``other``: recorded spend outside the milestone (constant over the steps, which are all
    the milestone's), so the milestone's spend at a step's start is its recorded spend minus ``other``."""
    L = ["| # | step | recorded spend at its start | reservation | fits | room left (short if negative) | "
         "binding limit |", "|---:|---|---:|---:|---|---:|---|"]
    for i, (key, ok, start, margin) in enumerate(o.seq, 1):
        k = kinds[key]
        L.append(f"| {i} | {k.name} | {d(start)} | {d(k.reserve)} | {'yes' if ok else '**no**'} | {d(margin)} | "
                 f"{binding(k, start, start - other)} |")
    return L


ORDINALS = ("first", "second", "third", "fourth")


def frontier_steps(o: Outcome) -> list[dict]:
    """Each frontier loop of an order, in order: its recorded spend at the start, whether it fits, and its room
    (short if negative)."""
    return [{"start_usd": start, "fits": ok, "room_usd": margin} for key, ok, start, margin in o.seq if key == "F"]


def frontier_last_text(last: dict[int, Outcome], k_last: int, ks) -> str:
    """The sentence on the frontier kept last: how many GLM-5.3 loops fit before both frontier loops, and with one
    more, what happens to each frontier loop (the first can still fit while the second is refused)."""
    s = f"After luna's three stages, {k_last} GLM-5.3 loops fit before the two frontier loops, which then still fit"
    if k_last + 1 not in last:
        return s + "."
    o = last[k_last + 1]
    parts = []
    g_refused = sum(1 for key, ok, _, _ in o.seq if key == "G" and not ok)
    if g_refused:
        parts.append(f"{g_refused} of those GLM-5.3 loops would be refused")
    for n, f in enumerate(frontier_steps(o)):
        name = ORDINALS[n] if n < len(ORDINALS) else f"number {n + 1}"
        parts.append(f"the {name} frontier loop would start at {d(f['start_usd'])} and "
                     + (f"fit, with {d(f['room_usd'])} of room" if f["fits"] else
                        f"be refused, short by {d(-f['room_usd'])}"))
    return (s + f"; with {k_last + 1}, " + ", and ".join(parts) + " (a frontier loop fits while recorded spend is at "
            f"most {d(min(ks['F'].limit, ks['F'].cap) - ks['F'].reserve)}).")


def render(run_id: str, ks, committed, restaged, extra, spend: budget.Spend, unrecorded: float, costs) -> tuple[str, dict]:
    total, ms = spend.total + unrecorded, spend.milestone + unrecorded
    keys = ("L1", "L2", "L3", "L2/3", "F", "G", "G2")
    appr = {name: simulate(order, ks, total, ms) for name, order in APPROVED.items()}
    cap = budget.milestone_cap(MILESTONE)
    s_comm = search(ks, committed, total, ms)
    s_comm_l1 = search(ks, committed, total, ms, luna_first_overall)
    s_re = search(ks, restaged, total, ms)
    s_re_l1 = search(ks, restaged, total, ms, luna_first_overall)
    # frontier last, as approved: luna's stages, then k GLM-5.3 loops, then the two frontier loops
    last = {}
    for k in range(committed["G"] + 1):
        last[k] = simulate(("L1", "L2", "L3") + ("G",) * k + ("F",) * committed["F"], ks, total, ms)
    k_last = max(k for k, o in last.items() if not o.refused)
    phases = phase_totals(costs, spend.milestone)
    m3 = phases["M3"]
    m3_proposers = sum(i[1] for i in m3["items"] if "loops" in i[0])
    unrec = f" + {d(unrecorded)} not yet in costs.csv (an estimate given with --unrecorded-usd)" if unrecorded else ""

    L = [f"# M1 run order and phase totals: {run_id} (planning arithmetic)", "",
         "Generated by `analysis/m1_budget_order.py`; do not edit by hand. Planning arithmetic, not a result: the "
         "expected costs are the proposer diagnostic's one-step rates (`results/diag/diag-20261007/proposers.csv`, "
         "exploratory), and the planning guard (`runner budget`) is the real gate at every step.", "",
         "**In plain words.** Before each paid step the runner reserves a worst case (every remaining attempt at "
         f"max_tokens) and starts the step only if recorded spend plus that reservation stays within the {d(cap)} M1 "
         f"cap and the step's own limit (the {d(llm.APPROVED_USD)} piece, or its config's max_usd if lower). "
         "Each step that runs adds its expected cost to recorded spend, so the order of the steps decides which of "
         "them still fit. This file works out, at the expected costs, which orders fit, and what the phases of "
         "PLAN §13 come to at these rates.", "",
         "## Inputs", "",
         f"- Recorded spend: {d(spend.total, 4)} in total, {d(spend.milestone, 4)} of it M1 (costs.csv "
         f"{d(spend.costs_csv, 4)} + unbatched ledgers {d(spend.unbatched, 4)}){unrec}. So the steps start at "
         f"{d(total, 4)} ({d(ms, 4)} M1).",
         f"- Limits: each config's min(piece {d(llm.APPROVED_USD)}, max_usd) and the M1 cap {d(cap)}.",
         f"- Expected cost per loop, at the list price the budget counts (billed in brackets): luna "
         f"({dp.PRIMARY}) {d(float(costs[dp.PRIMARY]['usd_per_loop_list']), 4)}, gpt-6.1-sol ({dp.FRONTIER}) "
         f"{d(float(costs[dp.FRONTIER]['usd_per_loop_list']), 4)}, GLM-5.3 ({dp.SECOND}) "
         f"{d(float(costs[dp.SECOND]['usd_per_loop_list']), 4)} "
         f"({d(float(costs[dp.SECOND]['usd_per_loop_billed_est']), 4)} billed while DeepInfra's promotion lasts).",
         "- Not included: the tagger/judge smoke (PLAN §13's M1 row) and any other M1 spend before a step; each "
         "dollar of it comes out of the same room.", "",
         "## Steps", "",
         "| key | step | loops | reservation | limit | fits while recorded spend is at most | expected cost (list) | "
         "expected (billed) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key in keys:
        k = ks[key]
        note = " (not a committed stage file)" if key == "L2/3" else ""
        L.append(f"| {key} | {k.name}{note} | {k.loops} | {d(k.reserve, 4)} | {d(k.limit)} | "
                 f"{d(min(k.limit, k.cap) - k.reserve)} | {d(k.cost, 4)} | {d(k.billed, 4)} |")
    ar = extra["all_reserve"]
    old = extra["old_pilot_max_usd"]
    old_lim = min(llm.APPROVED_USD, old, ks["L2"].cap)
    at_l2 = appr["stage_file"].seq[APPROVED["stage_file"].index("L2")][2]
    L += ["", f"All at once: luna's 32 loops reserve {d(ar['luna'], 4)}, the two frontier loops {d(ar['frontier'], 4)}, "
          f"the six GLM-5.3 loops {d(ar['glm'], 4)}; GLM-5.3 smoke stage 1 (two loops at once) "
          f"{d(2 * ks['G'].reserve, 4)} (expected cost {d(2 * ks['G'].cost)}), which fits while recorded spend is "
          f"at most {d(min(ks['G'].limit, ks['G'].cap) - 2 * ks['G'].reserve)}.", "",
          f"max_usd of the luna pilot config: {d(ks['L2'].limit)}; the DeepSeek pilot config (m1-pilot.json) has "
          f"{d(old)}. At {d(old)}, luna's 32 loops "
          + (f"would fit at once while recorded spend is at most {d(old_lim - ar['luna'])}" if old_lim >= ar["luna"]
             else f"would never fit at once ({d(ar['luna'])} reserved)")
          + f", and stage 2 only while recorded spend is at most {d(old_lim - ks['L2'].reserve)}; in the approved "
          f"order below, stage 2 starts at {d(at_l2)}.", "",
          "## The approved order (the researcher, 2026-10-08)", "",
          "Luna's three stages, then the GLM-5.3 smoke, then the two frontier loops last (approved 2026-10-04; PLAN "
          "§6.5: \"run last in M1\"). The GLM-5.3 smoke is computed both ways: with its committed stage file, and one "
          "loop at a time. \"Binding limit\" is the limit that leaves the least room at that step."]

    def approved_lines(name: str, title: str) -> list[str]:
        o = appr[name]
        head = f"{seq_text(o, ks)}: {o.loops} of {s_comm.all_loops} loops fit"
        if o.refused:
            head += (f"; the first refused step is short by {d(o.first_short)}, so it would fit with an M1 cap (and "
                     f"max_usd) of at least {d(cap + o.first_short)}.")
        else:
            head += f"; the least room left at any step is {d(o.min_margin)}."
        return ["", f"### {title}", "", head, ""] + order_table(o, ks, total - ms)

    L += approved_lines("stage_file", "GLM-5.3 with its committed stage file (stage 1's two loops at once with "
                        "`--only-file harness/configs/m1-smoke2-stage1.txt`, then the other four one at a time with "
                        "`--only`)")
    L += approved_lines("one_at_a_time", "GLM-5.3 one loop at a time (`--only`)")
    L += ["", frontier_last_text(last, k_last, ks)]

    def search_lines(s: Search, title: str) -> list[str]:
        out = [f"- **{title}:** {s.n_orders:,} distinct orders. "
               + (f"All {s.all_loops} loops fit in {s.n_all_fit:,} of them; the best leaves at least "
                  f"{d(s.best.min_margin)} of room at every step: {seq_text(s.best, ks)}." if s.n_all_fit else
                  f"At most {s.max_loops} of {s.all_loops} loops fit.")]
        for sig, (cnt, lo, hi, ex) in sorted(s.by_refused.items()):
            out.append(f"  - Orders with {s.max_loops} loops where {', '.join(sig)} is refused: {cnt:,}; the refused "
                       f"step is short by {d(lo)} to {d(hi)} (least in: {seq_text(ex, ks)}).")
        return out

    L += ["", "## Every order", "",
          "Luna's stage 1 comes before its other stages; \"stage 1 first\" also puts it before every other step. A "
          "refused step is skipped and the order goes on.", ""]
    L += search_lines(s_comm, "With the committed stage files")
    L += search_lines(s_comm_l1, "With the committed stage files, luna stage 1 first")
    L += search_lines(s_re, "With luna stage 2 in thirds")
    L += search_lines(s_re_l1, "With luna stage 2 in thirds, luna stage 1 first")
    L += ["", "## Phase totals at these rates (PLAN §13)", "",
          "The proposer items of M1-M3 at the diagnostic's per-loop costs times PLAN's loop counts "
          "(`analysis/diag_proposers.py` GRID), plus PLAN §13's other items, unchanged. \"List\" is what the caps "
          "count; \"billed\" is what DeepInfra charges while its GLM-5.3 promotion lasts (it has no end date). M1 "
          "starts from its recorded spend and leaves out the spend not yet in costs.csv and the tagger/judge smoke.",
          "", "| phase | items | at list (what the caps count) | billed estimate | hard cap |", "|---|---|---:|---:|---:|"]
    for name in ("M0", "M1", "M2", "M3", "M4", "MVP"):
        p = phases[name]
        items = "sum of the rows above" if name == "MVP" else "; ".join(
            f"{i[0]} {d(i[1]) if i[1] == i[2] else d(i[1]) + '-' + d(i[2])}"
            + ("" if (i[3], i[4]) == (i[1], i[2]) else f" (billed {d(i[3])})") for i in p["items"])

        def rng(t):
            return d(t[0]) if abs(t[0] - t[1]) < 5e-3 else f"{d(t[0])}-{d(t[1])}"

        L.append(f"| {name} | {items} | {rng(p['list'])} | {rng(p['billed'])} | {d(p['cap']) if p['cap'] else ''} |")
    L += ["", f"M3 at list: its proposer loops alone come to {d(m3_proposers)}, so M3 passes its {d(m3['cap'])} cap "
          f"once strategy-level Occam and compute together pass {d(m3['cap'] - m3_proposers)}.", "",
          "## What this does not show", "",
          "- The expected costs are one-step rates on 40 recorded DeepSeek-loop prompts (20 for gpt-6.1-sol); a real "
          "loop's failure rate and tokens per call can differ, and the pilot's stage 1 is the first measurement.",
          "- Margins of a few tens of cents are smaller than the uncertainty of these expected costs and of the "
          "spend not yet recorded.",
          "- The order is the researcher's decision; nothing here changes a cap, a stage file or a config."]
    facts = {"start_total_usd": total, "start_M1_usd": ms, "M1_cap_usd": cap,
             "approved": {name: {"order": APPROVED[name], "loops": o.loops, "refused": o.refused,
                                 "short_usd": o.first_short, "min_margin_usd": o.min_margin,
                                 "steps": [{"step": key, "fits": ok, "start_usd": start, "room_usd": margin}
                                           for key, ok, start, margin in o.seq]}
                          for name, o in appr.items()},
             "frontier_last_glm_loops": k_last,
             "frontier_last_one_more_glm": frontier_steps(last[k_last + 1]) if k_last + 1 in last else None,
             "committed": {"max_loops": s_comm.max_loops, "all_loops": s_comm.all_loops},
             "restaged": {"all_fit_orders": s_re.n_all_fit, "best_min_margin_usd": s_re.best.min_margin},
             "phases": {k: {kk: vv for kk, vv in v.items() if kk != "items"} for k, v in phases.items()}}
    return "\n".join(L) + "\n", facts


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--unrecorded-usd", type=float, default=0.0,
                    help="spend on its way but not in costs.csv yet (an estimate; default 0)")
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    out = OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    costs = per_loop_costs()
    ks, committed, restaged, extra = kinds_and_counts(costs)
    spend = budget.spend_summary(budget.RAW_ROOT, MILESTONE, llm.COSTS_CSV)
    if spend.lost_batches:
        raise SystemExit(budget.lost_message(spend.lost_batches))
    text, facts = render(a.run_id, ks, committed, restaged, extra, spend, a.unrecorded_usd, costs)
    (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    gs = git_state()
    inputs = [*extra["configs"], llm.COSTS_CSV, PROPOSERS_CSV]
    meta = {"experiment": "m1-budget-order", "run_id": a.run_id, "milestone": MILESTONE,
            "git_commit": gs["git_commit"], "git_dirty": gs["git_dirty_tracked"],
            "git_untracked_code": gs["git_untracked_code"], "prereg_version": None,
            "args": {"unrecorded_usd": a.unrecorded_usd},
            "inputs": {Path(p).relative_to(REPO_ROOT).as_posix(): sha256(p) for p in inputs},
            "costs_csv_rows": len(llm.csv_rows(llm.COSTS_CSV)),
            "spend": {"costs_csv_usd": spend.costs_csv, "costs_csv_M1_usd": spend.costs_csv_milestone,
                      "unbatched_usd": spend.unbatched, "unbatched_M1_usd": spend.unbatched_milestone},
            "kinds": {k: v.__dict__ for k, v in ks.items()}, "facts": facts,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "completed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=list) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out / 'summary.md'} and meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
