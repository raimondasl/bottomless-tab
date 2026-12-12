"""analysis/m1_budget_order.py (planning arithmetic): the orders it searches are exactly the distinct orders that keep
luna's stage 1 first among its stages; a step "fits" exactly when the runner's planning guard (``budget.plan``) says so;
its reservations are ``runner budget``'s; the approved order (2026-10-08) runs luna's stages, then the GLM-5.3 smoke,
then the two frontier loops last, every M1 loop once; each step names the limit that binds it; the search finds the one
order that fits on a toy case; the frontier-last sentence names the frontier loop that is refused; and the phase
totals are PLAN §13's items recomputed here from proposers.csv.
"""

from __future__ import annotations

import csv
import itertools

import pytest

from analysis import m1_budget_order as bo
from harness import budget, config, llm, runner


@pytest.fixture
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the budget arithmetic made a network call")

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    for name in ("DEEPINFRA_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def steps():
    return bo.kinds_and_counts(bo.per_loop_costs())


def test_the_orders_are_the_distinct_permutations_with_luna_stage_1_first():
    counts = {"L1": 1, "L2": 1, "L3": 1, "F": 2, "G": 3}
    bag = [k for k, c in counts.items() for _ in range(c)]
    every = set(itertools.permutations(bag))

    def ok(o):
        return all(o.index("L1") < o.index(k) for k in ("L2", "L3"))

    got = list(bo.orders(counts, bo.luna_first))
    assert len(got) == len(set(got)) and set(got) == {o for o in every if ok(o)}
    first = list(bo.orders(counts, bo.luna_first_overall))
    assert set(first) == {o for o in every if o[0] == "L1"}
    assert len(list(bo.orders(counts))) == len(every)


def test_a_step_fits_exactly_when_the_planning_guard_says_so(steps, no_network):
    ks = steps[0]
    files = {"L1": (bo.LUNA, bo.LUNA_STAGES[0]), "L2": (bo.LUNA, bo.LUNA_STAGES[1]),
             "F": (bo.FRONTIER, bo.FRONTIER_LOOPS[0])}
    for key, (cfg_path, stage) in files.items():
        cfg = config.load_config(cfg_path)
        sel = cfg.select(config.read_selection(stage))
        edge = min(ks[key].limit, ks[key].cap) - ks[key].reserve
        for total, ms in ((0.0, 0.0), (edge - 0.01, edge - 0.02), (edge + 0.01, edge - 1.0), (edge - 1.0, edge + 0.01),
                          (edge, edge)):
            want = budget.plan(sel, {}, budget.Spend(total, ms, 0.0, 0.0), cfg.max_usd, "M1").fits
            assert bo.fits(ks[key], total, ms)[0] == want, (key, total, ms)


def test_the_reservations_are_runner_budget_s(steps, tmp_path, no_network):
    ks = steps[0]
    csv_path = tmp_path / "costs.csv"
    csv_path.write_text(",".join(llm.COLUMNS) + "\n", encoding="utf-8", newline="\n")
    roots = runner.Roots(raw=tmp_path / "raw", committed=tmp_path / "committed", costs_csv=csv_path)
    luna, front, glm = (config.load_config(p) for p in (bo.LUNA, bo.FRONTIER, bo.GLM))
    s1, s2 = (config.read_selection(p) for p in bo.LUNA_STAGES)
    s3 = [i for i in luna.loop_ids() if i not in s1 + s2]
    for key, cfg, ids in (("L1", luna, s1), ("L2", luna, s2), ("L3", luna, s3), ("L2/3", luna, s2[:8]),
                          ("F", front, config.read_selection(bo.FRONTIER_LOOPS[1])), ("G", glm, glm.loop_ids()[-1:]),
                          ("G2", glm, config.read_selection(bo.GLM_STAGE1))):
        pl = runner.budget_check(cfg, ids, roots=roots)
        assert ks[key].reserve == pytest.approx(pl.reserve, rel=1e-12) and ks[key].limit == pl.limit, key
        assert ks[key].loops == len(ids) and ks[key].cap == pl.cap == 110.0 and ks[key].max_usd == cfg.max_usd
    assert ks["L2"].reserve == pytest.approx(24.8752, abs=1e-4) and ks["G"].reserve == pytest.approx(15.9811, abs=1e-4)
    assert ks["G2"].reserve == pytest.approx(31.9623, abs=1e-4) and ks["G2"].cost == pytest.approx(2 * ks["G"].cost)
    assert steps[1] == {"L1": 1, "L2": 1, "L3": 1, "F": 2, "G": 6} and steps[2]["L2/3"] == 3


def test_the_approved_order_runs_luna_then_glm_then_the_frontier_last(steps):
    """The researcher's order of 2026-10-08: luna's stages 1, 2, 3, then the GLM-5.3 smoke (its committed stage file,
    or one loop at a time), then the two frontier loops last (as approved 2026-10-04); each runs all 40 M1 loops."""
    ks = steps[0]
    assert set(bo.APPROVED) == {"stage_file", "one_at_a_time"}
    for name, order in bo.APPROVED.items():
        assert order[:3] == ("L1", "L2", "L3") and order[-2:] == ("F", "F"), name
        assert set(order[3:-2]) <= {"G", "G2"} and sum(ks[k].loops for k in order[3:-2]) == 6, name
        assert sum(ks[k].loops for k in order) == 40, name
    assert bo.APPROVED["stage_file"][3:-2] == ("G2", "G", "G", "G", "G")
    assert bo.APPROVED["one_at_a_time"][3:-2] == ("G",) * 6


def test_each_step_names_the_limit_that_binds_it(monkeypatch):
    """The M1 cap when its room is the smaller, else the config's max_usd when it is below the piece, else the piece.
    The toy kinds model the $50 piece of the M1 run order (limit 50, cap 50); under the approved pieces ($150 from
    2026-10-14, $250 from 2026-10-23, $431 from M3 day, $500 from 2026-11-30) a $50 max_usd is below the piece, so it
    names max_usd."""
    real_piece = llm.APPROVED_USD
    monkeypatch.setattr(llm, "APPROVED_USD", 50.0)
    luna = bo.Kind("L", "l", 1, 1.0, 40.0, 50.0, 0.0, 0.0, 40.0)
    glm = bo.Kind("G", "g", 1, 1.0, 50.0, 50.0, 0.0, 0.0, 50.0)
    piece = bo.Kind("P", "p", 1, 1.0, 50.0, 50.0, 0.0, 0.0, None)
    capped = bo.Kind("C", "c", 1, 1.0, 50.0, 40.0, 0.0, 0.0, 50.0)
    assert bo.binding(luna, 5.0, 4.99) == "max_usd $40.00"
    assert bo.binding(glm, 5.0, 4.99) == "piece and max_usd $50.00"
    assert bo.binding(piece, 5.0, 4.99) == "piece $50.00"
    assert bo.binding(capped, 5.0, 4.99) == "M1 cap $40.00"
    o = bo.simulate(("L", "G"), {"L": luna, "G": glm}, 5.0, 4.99)
    table = bo.order_table(o, {"L": luna, "G": glm}, 0.01)
    assert table[2].endswith("| max_usd $40.00 |") and table[3].endswith("| piece and max_usd $50.00 |")
    monkeypatch.setattr(llm, "APPROVED_USD", real_piece)
    assert real_piece == 500.0 and bo.binding(glm, 5.0, 4.99) == "max_usd $50.00"


def test_the_search_finds_the_one_order_that_fits():
    """A reserves 10 and costs 8; B reserves 25 and costs 1; the limit is 30. A then B: B would need 33. B then A:
    both fit (A at 1 + 10)."""
    a = bo.Kind("A", "a", 1, 10.0, 30.0, 40.0, 8.0, 8.0)
    b = bo.Kind("B", "b", 2, 25.0, 30.0, 40.0, 1.0, 1.0)
    kinds = {"A": a, "B": b}
    ab = bo.simulate(("A", "B"), kinds, 0.0, 0.0)
    assert ab.loops == 1 and ab.refused == ("B",) and ab.first_short == pytest.approx(3.0)
    s = bo.search(kinds, {"A": 1, "B": 1}, 0.0, 0.0, lambda p, k, left: True)
    assert s.n_orders == 2 and s.n_all_fit == 1 and s.max_loops == s.all_loops == 3
    assert [x[0] for x in s.best.seq] == ["B", "A"] and s.best.min_margin == pytest.approx(5.0)
    assert s.by_refused == {}
    # the milestone's spend binds on its own: B fits the limit at 4 but not the cap at 15.01 + 25
    assert bo.fits(b, 4.0, 4.0)[0] and not bo.fits(b, 4.0, 15.01)[0]


def test_the_phase_totals_are_plan_s_items_at_the_diagnostic_s_rates(steps):
    with bo.PROPOSERS_CSV.open(encoding="utf-8", newline="") as f:
        r = {row["variant"]: row for row in csv.DictReader(f)}
    li = {v: float(r[v]["usd_per_loop_list"]) for v in ("v8s", "v7s", "v4s")}
    bi = {v: float(r[v]["usd_per_loop_billed_est"]) for v in ("v8s", "v7s", "v4s")}
    p = bo.phase_totals(bo.per_loop_costs(), 4.0)
    assert p["M1"]["list"][0] == pytest.approx(4.0 + 32 * li["v8s"] + 6 * li["v7s"] + 2 * li["v4s"])
    assert p["M1"]["billed"][0] == pytest.approx(4.0 + 32 * bi["v8s"] + 6 * bi["v7s"] + 2 * bi["v4s"])
    assert p["M2"]["list"] == pytest.approx((712 * li["v8s"] + 25, 712 * li["v8s"] + 55 + 60))
    assert p["M3"]["list"] == pytest.approx((480 * li["v8s"] + 60 * li["v7s"] + 5, 480 * li["v8s"] + 60 * li["v7s"] + 55))
    assert p["M3"]["billed"][0] == pytest.approx(480 * bi["v8s"] + 60 * bi["v7s"] + 5)
    lo = 0 + p["M1"]["list"][0] + p["M2"]["list"][0] + p["M3"]["list"][0] + 10
    hi = 10 + p["M1"]["list"][1] + p["M2"]["list"][1] + p["M3"]["list"][1] + 30
    assert p["MVP"]["list"] == pytest.approx((lo, hi)) and p["MVP"]["cap"] == 500.0
    assert p["M3"]["cap"] == budget.MILESTONE_CAPS["M3"] == 250.0


def test_the_frontier_last_sentence_names_the_frontier_loop_that_is_refused():
    """Kept last, with one GLM-5.3 loop more than fit, the first frontier loop can still fit while the second is
    refused (the 2026-10-08 inputs), or both can be refused; the sentence says which."""
    zero = {key: bo.Kind(key, key, 1, 0.0, 40.0, 40.0, 0.0, 0.0) for key in ("L1", "L2", "L3")}

    def text(g_cost: float, f_cost: float) -> tuple[str, int, list]:
        ks = {**zero, "G": bo.Kind("G", "g", 1, 1.0, 40.0, 40.0, g_cost, g_cost),
              "F": bo.Kind("F", "f", 1, 20.0, 40.0, 40.0, f_cost, f_cost)}
        last = {k: bo.simulate(("L1", "L2", "L3") + ("G",) * k + ("F", "F"), ks, 0.0, 0.0) for k in range(8)}
        k_last = max(k for k, o in last.items() if not o.refused)
        return bo.frontier_last_text(last, k_last, ks), k_last, bo.frontier_steps(last[k_last + 1])

    # G 3, F 2.5: 5 GLM loops fit before both; with 6 the first starts at 18 (fits, 2 of room), the second at 20.5
    s, k, f = text(3.0, 2.5)
    assert k == 5 and [x["fits"] for x in f] == [True, False]
    assert "with 6, the first frontier loop would start at $18.00 and fit, with $2.00 of room" in s
    assert "the second frontier loop would start at $20.50 and be refused, short by $0.50" in s
    assert "at most $20.00" in s and "GLM-5.3 loops would be refused" not in s
    # G 6, F 1: 3 fit before both; with 4 the first starts at 24 and is refused, so the second starts there too
    s, k, f = text(6.0, 1.0)
    assert k == 3 and [x["fits"] for x in f] == [False, False]
    assert "with 4, the first frontier loop would start at $24.00 and be refused, short by $4.00" in s
    assert "the second frontier loop would start at $24.00 and be refused, short by $4.00" in s
    # every GLM loop fits before both: nothing more to say
    ks = {**zero, "G": bo.Kind("G", "g", 1, 1.0, 40.0, 40.0, 0.5, 0.5),
          "F": bo.Kind("F", "f", 1, 20.0, 40.0, 40.0, 1.0, 1.0)}
    last = {k: bo.simulate(("L1", "L2", "L3") + ("G",) * k + ("F", "F"), ks, 0.0, 0.0) for k in range(3)}
    assert bo.frontier_last_text(last, 2, ks).endswith("which then still fit.")
