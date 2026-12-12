"""M3's committed budget projection (analysis/m3_budget.py): its arithmetic on synthetic spend rows, the three budget
readings kept apart (PREREG section 5.5's rule and its two options, section 9.7's drop order on the MVP cap, piece 4's
size), the runner's guard played session after session, GLM-5.3's wall-time estimate, the disk lines, and the
committed record reproduced from the costs.csv it names.

No network, no key, no record under results/raw: the script reads spend rows, run configs and record sizes only, plus
the GLM-5.3 pilot's session start and the N100's free disk.
"""

from __future__ import annotations

import json
import math
import subprocess
from types import SimpleNamespace

import pytest

from analysis import m3_budget as mb
from bottomless.seeds import REPO_ROOT
from harness import budget, llm, runner, streams

RECORDS = sorted((REPO_ROOT / "results" / "m3-budget").glob("*/meta.json"))
FIELDS = ("timestamp_utc,run_id,milestone,experiment,arm,instance_id,n_val,draw,model_requested,model_returned,"
          "provider,service_tier,reasoning_effort,n_calls,input_tokens,cached_input_tokens,output_tokens,"
          "reasoning_tokens,cost_usd_list,cost_usd_billed_est,price_source_date,cpu_core_hours,git_commit,notes").split(",")
PILOT_START = "2026-10-22T17:00:00+00:00"


def row(milestone, experiment, arm, model, effort, cost, calls=100, iid="pool-000", n="200", draw="0",
        billed=None, ts="", cpu="") -> dict:
    r = dict.fromkeys(FIELDS, "")
    r.update(milestone=milestone, experiment=experiment, arm=arm, model_requested=model, reasoning_effort=effort,
             cost_usd_list=str(cost), cost_usd_billed_est=str(cost if billed is None else billed),
             n_calls=str(calls), instance_id=iid, n_val=str(n), draw=str(draw), timestamp_utc=ts,
             cpu_core_hours=str(cpu))
    return r


def synthetic_rows() -> list[dict]:
    """A small costs.csv: the luna grid at n = 200, 2,000 and 20,000 (two loops each, one with two session rows), D2,
    the GLM-5.3 pilot at $1.01 per loop (its loops ending 10 and 12 hours after the session start, with 6 and 8 CPU
    core-hours), M2's judge and Occam rows, and nothing of M3 or K = 300."""
    luna = ("gpt-6-luna", "medium")
    return [
        row("M2", "m2-f1-grid", "F1", *luna, 0.06, 60, "pool-000", 200, 0),
        row("M2", "m2-f1-grid", "F1", *luna, 0.04, 40, "pool-000", 200, 0),  # a second session of the same loop
        row("M2", "m2-f1-grid", "F1", *luna, 0.10, 100, "pool-002", 200, 1),
        row("M2", "m2-f1-grid", "F1", *luna, 0.12, 100, "pool-000", 2000, 0),
        row("M2", "m2-f1-grid", "F1", *luna, 0.10, 100, "pool-002", 2000, 1, billed=0.08),  # list binds
        row("M2", "m2-f1-grid", "F1", *luna, 0.12, 100, "pool-000", 20000, 0),
        row("M2", "m2-f1-grid", "F1", *luna, 0.12, 100, "pool-002", 20000, 1),
        row("M2", "m2-d2", "F1", *luna, 0.11, 104, "pool-000", 2000, 0),
        row("M1", "m1-second-proposer-pilot", "F1", "zai-org/GLM-5.3", "low", 1.00, 120, "pool-003", 200, 0,
            ts="2026-10-23T03:00:00+00:00", cpu=6.0),
        row("M1", "m1-second-proposer-pilot", "F1", "zai-org/GLM-5.3", "low", 1.02, 110, "pool-007", 2000, 0,
            ts="2026-10-23T05:00:00+00:00", cpu=8.0),
        row("M2", "gate-judge", "llm-judge", "claude-haiku-5-5", "medium", 3.6, 4500, "", "", ""),
        row("M2", "gate-occam", "occam-describer", *luna, 0.18, 3000, "", "", ""),
        row("M2", "gate-occam", "occam-reproducer", *luna, 18.0, 27000, "", "", ""),
        row("M1", "h285-trial-glm", "F1", "zai-org/GLM-5.3", "high", 6.85, 150, "pool-000", 200, 0),  # not a basis
    ]


@pytest.fixture(scope="module")
def inputs() -> dict:
    return mb.load_inputs()


def synthetic_project(inputs, rows=None, piece4=100.0, free=None) -> dict:
    return mb.project(synthetic_rows() if rows is None else rows, inputs["cfgs"], inputs["sizes"], piece4,
                      inputs["grid"], inputs["others"], PILOT_START, free)


def test_the_bases_are_spend_over_distinct_loops():
    rows = synthetic_rows()
    luna = mb.basis(rows, mb.LUNA_BASIS, by_n=True)
    assert luna[200].per_loop == pytest.approx(0.10) and len(luna[200].cells) == 2  # two rows of one loop sum
    assert luna[2000].per_loop == pytest.approx(0.11)  # the larger of list and billed per row
    assert luna[200].calls_per_loop == pytest.approx(100.0)
    glm = mb.basis(rows, mb.GLM_BASIS)
    assert glm["all"].per_loop == pytest.approx(1.01) and len(glm["all"].cells) == 2  # effort high not read


def test_the_projection_on_synthetic_rows(inputs):
    """Every M3 loop at its measured basis, the gate items per source loop, the pending M2 items, the rooms and
    PREREG section 5.5's rule, by hand."""
    p = synthetic_project(inputs)
    b = p["blocks"]
    assert b["m3-real-greedy"]["expected_usd"] == pytest.approx(60 * 0.10 + 60 * 0.11)
    assert b["m3-online-confirmation"]["expected_usd"] == pytest.approx(120 * 0.10 + 120 * 0.11)
    assert b["m3-real-online"]["expected_usd"] == pytest.approx(120 * 0.10)
    assert b["m3-second-proposer"]["expected_usd"] == pytest.approx(60 * 1.01)
    g = p["gates"]
    assert g["real-judge"]["expected_usd"] == pytest.approx(3.6 / 360 * 120)
    assert g["real-occam"]["expected_usd"] == pytest.approx(18.18 / 180 * 60)
    assert g["strategy-audit"]["expected_usd"] == pytest.approx(360 * (0.18 / 3000 + 3 * 18.0 / 27000))
    assert g["strategy-audit"]["calls"] == 1440
    loops_usd = sum(x["expected_usd"] for x in b.values())
    gates_usd = sum(x["expected_usd"] for x in g.values())
    assert p["m3"]["total_usd"] == pytest.approx(loops_usd + gates_usd)
    pooled = (0.20 + 0.22 + 0.24) / 6
    assert p["pending_m2"]["k300"]["expected_usd"] == pytest.approx(72 * pooled)
    assert p["pending_m2"]["tagging"]["calls"] == 200 + 200 + 200 + 104
    assert p["pending_m2"]["tagging"]["expected_usd"] == pytest.approx(704 * 3.6 / 4500)
    recorded = sum(budget.row_spend(r) for r in synthetic_rows())
    pending = p["pending_m2_usd"]
    assert p["rooms"]["m3_cap"]["room_usd"] == 250.0  # no M3 row
    assert p["rooms"]["approved_with_piece4"]["room_usd"] == pytest.approx(
        mb.PIECES_BEFORE_4_USD + 100 - recorded - pending)
    assert p["rooms"]["mvp_cap"]["room_usd"] == pytest.approx(500 - recorded - pending)
    assert p["rule_5_5"]["fires"] is False and p["drop_order"]["needed"] is False
    # the drop order reads the MVP cap's room only (PREREG section 9.7), not the approved pieces
    assert p["drop_order"]["limit_usd"] == pytest.approx(p["rooms"]["mvp_cap"]["room_usd"])
    assert p["piece4"]["needed_usd"] == pytest.approx(
        max(0.0, p["m3"]["total_usd"] - (mb.PIECES_BEFORE_4_USD - recorded - pending)))
    # the guard's sessions: GLM-5.3 reserves 150 worst calls x 1.1 a loop; the first session takes what fits, at most
    # the block's 8 loops in flight, so each session runs in one round
    s = p["sessions"]["m3-second-proposer"]
    assert s["reservation_per_loop_usd"] == pytest.approx(150 * 0.0968554 * 1.1, abs=1e-4)
    assert s["loops_first_session"] == min(60, 8, int(s["room_usd"] // s["reservation_per_loop_usd"]))
    assert s["sizes"] == mb.guard_sessions(60, s["reservation_per_loop_usd"], 1.01, s["room_usd"], 8)
    assert max(p["sessions"]["m3-online-confirmation"]["sizes"]) > 24  # the luna blocks are not held to their 24
    # an M3 row counts against M3's cap, and the rule then offers section 5.5's two options
    p2 = synthetic_project(inputs, synthetic_rows() + [row("M3", "m3-real-greedy", "F1", "gpt-6-luna", "medium",
                                                           200.0, 1, "adult", 200, 0)])
    assert p2["rooms"]["m3_cap"]["room_usd"] == pytest.approx(50.0) and p2["rule_5_5"]["fires"] is True


def test_rule_5_5_offers_step_5_or_a_cap_change_never_step_4():
    """M3's cap breached: the options are descoping step 5 (60 -> 40 GLM-5.3 loops, the four of PREREG section 5.5)
    and a cap change of the excess; nothing else."""
    glm = [SimpleNamespace(n_val=n, instance_id=i) for i in mb_six() for n in (200, 2000) for _ in range(5)]
    r = mb.rule_5_5(240.0, 20.0, glm, lambda b, loops: 1.0 * len(loops), 300.0)
    assert r["fires"] and r["projected_usd"] == pytest.approx(260.0)
    assert set(r["options"]) == {"step5", "cap_change"}
    o5 = r["options"]["step5"]
    assert (o5["loops_before"], o5["loops_after"]) == (60, 40)
    assert o5["projected_usd"] == pytest.approx(240.0) and o5["within_cap"]
    assert r["options"]["cap_change"]["raise_by_usd"] == pytest.approx(10.0)
    assert r["options"]["cap_change"]["within_mvp_total"]
    quiet = mb.rule_5_5(100.0, 0.0, glm, lambda b, loops: 1.0 * len(loops), 300.0)
    assert not quiet["fires"] and quiet["options"]["cap_change"]["raise_by_usd"] == 0.0


def test_a_piece_shortfall_is_a_piece_size_question_not_descoping(inputs):
    """With $200 more recorded (no basis, not M3) and piece 4 at $0, M3 passes the approved pieces' room but neither
    cap: no drop-order step and no rule fires; the record names the smallest piece that covers M3."""
    rows = synthetic_rows() + [row("M2", "m2-elsewhere", "F1", "gpt-6-luna", "medium", 200.0, 1)]
    p = synthetic_project(inputs, rows, piece4=0.0)
    piece = p["piece4"]
    assert not piece["covers"] and piece["needed_usd"] > 0
    assert piece["piece_at_least_usd"] == pytest.approx(piece["needed_usd"])
    assert not p["drop_order"]["needed"] and p["drop_order"]["steps"] == [] and not p["rule_5_5"]["fires"]
    summary = mb.render("synthetic", p, {"path": "results/costs.csv", "commit": None, "rows": 12})
    assert "a question of piece 4's size" in summary and "not a reason to descope" in summary


def test_the_guard_sessions_fall_with_each_sessions_spend():
    """Room 100, a $16 reservation and $1 spend a loop: 6 loops fit, then the room is 94 (5 fit), and so on."""
    assert mb.guard_sessions(20, 16.0, 1.0, 100.0) == [6, 5, 5, 4]
    assert mb.guard_sessions(20, 16.0, 1.0, 100.0, max_per_session=4) == [4, 4, 4, 4, 4]
    assert mb.guard_sessions(5, 16.0, 1.0, 10.0) == []  # none fits
    assert mb.guard_sessions(10, 16.0, 4.0, 40.0) == [2, 2, 1, 1, 1]  # rooms 40, 32, 24, 20, 16, then 12: none
    # the room that lets sizes [4, 4] run: max(4 x 16, 4 x 16 + 4 x 1)
    assert mb.room_needed([4, 4], 16.0, 1.0) == pytest.approx(68.0)


def test_glm_wall_time_from_the_pilot(inputs):
    """A loop at its pilot wall time less its CPU hours plus those hours x the factor; a session of S loops takes
    ceil(S / loops in flight) rounds; the upper bound is the pilot's own wall time."""
    pilot = mb.pilot_loop_hours(synthetic_rows(), PILOT_START)
    assert [(x["wall_h"], x["cpu_h"]) for x in pilot] == [(10.0, 6.0), (12.0, 8.0)]
    w = mb.glm_wall(pilot, 0.25, 8, 6, {"a": [5, 5], "b": [11, 2]})
    assert w["loop_h_estimate"] == pytest.approx((10 - 6 + 1.5, 12 - 8 + 2.0)) and w["loop_h_upper"] == 12.0
    assert w["plans"]["a"]["rounds"] == 2 and w["plans"]["b"]["rounds"] == 3
    assert w["plans"]["b"]["wall_h_estimate"] == pytest.approx((3 * 5.5, 3 * 6.0))
    assert w["plans"]["b"]["wall_h_upper"] == pytest.approx(36.0)
    p = synthetic_project(inputs)
    gs = p["glm_sessions"]
    assert gs["loops_per_session_at_cap"] == int(gs["cap_room_usd"] // p["sessions"]["m3-second-proposer"][
        "reservation_per_loop_usd"])
    assert gs["sessions_static_at_cap"] == math.ceil(60 / gs["loops_per_session_at_cap"])
    assert all(s <= 8 for s in p["glm_wall"]["plans"]["cap_in_flight"]["sizes"])


def test_the_pilot_start_is_its_one_start_line(tmp_path):
    f = tmp_path / "sessions.jsonl"
    f.write_text(json.dumps({"type": "start", "utc": "2026-10-22T17:13:14+00:00", "loops": ["a"]}) + "\n"
                 + json.dumps({"type": "exit", "utc": "2026-10-23T04:29:55+00:00", "loops_done": 4}) + "\n",
                 encoding="utf-8")
    assert mb.glm_pilot_start(f) == "2026-10-22T17:13:14+00:00"
    f.write_text(f.read_text(encoding="utf-8") + json.dumps({"type": "start", "utc": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="one session"):
        mb.glm_pilot_start(f)
    with pytest.raises(ValueError, match="more than one cost row"):
        glm = [r for r in synthetic_rows() if r["experiment"] == "m1-second-proposer-pilot"]
        mb.pilot_loop_hours(synthetic_rows() + glm[:1], PILOT_START)


def test_the_record_allowance_is_the_runners(inputs):
    """RECORD_BYTES is runner.projected_bytes's per-attempt allowance beyond the arrays and shadow rows."""
    s = inputs["cfgs"]["m3-online-confirmation"].loops[0]
    lay = streams.FULL_LAYOUT
    n, R = s.n_val, s.shadow_R
    arrays = 8 * (4 * n + 2 * lay.train) + 4 * lay.m_n(s.prefix_rows, R, n) + 5 * R * n
    assert s.full_scoring != "all" and runner.projected_bytes(s, 1, 0, lay, 2) - arrays == mb.RECORD_BYTES


def test_the_disk_lines(inputs):
    """The N100's need is the sum of its items (text-only or full copies) against its free space less the 30 GB
    floor; not read, no verdict. K = 300's and D2's C: figures are the start check's formula over their configs."""
    p = synthetic_project(inputs, free=100.0)
    n = p["n100"]
    fixed = sum(x["gb"] for x in n["items"].values() if "gb" in x)
    assert n["need_text_copies_gb"] == pytest.approx(fixed + sum(x["text_gb"] for x in n["items"].values()
                                                                 if "text_gb" in x))
    assert n["need_full_copies_gb"] > n["need_text_copies_gb"]
    # the real judge and Occam run on the 285H (Claude's placement): their records are not in the N100's need, and
    # the N100 copies only the real sample's records, which the replays read
    assert set(n["h285_gates"]) == {"real-occam", "real-judge"} and not set(n["h285_gates"]) & set(n["items"])
    assert n["items"]["real-copy"]["what"].startswith("the 60 sampled real F1 loops' records")
    assert n["room_gb"] == pytest.approx(100.0 - runner.DISK_FLOOR_GB)
    assert n["fits_text_copies"] == (n["need_text_copies_gb"] <= 70.0)
    unread = synthetic_project(inputs)["n100"]
    assert unread["free_gb"] is None and unread["fits_text_copies"] is None and unread["fits_full_copies"] is None
    k3 = p["c_drive_285h"]["m2-k300"]
    want = sum(runner.projected_bytes(s, s.max_attempts + 1, s.K, *mb.layout_of(s, inputs["sizes"]))
               for s in inputs["others"]["m2-k300"].loops) / mb.GB
    assert k3["loops"] == 24 and k3["start_gb"] == pytest.approx(want) and 0 < k3["predictions_gb"] < want
    a = p["archive"]
    extra = a["d2_k300_predictions_gb"]["m2-d2"] + a["d2_k300_predictions_gb"]["m2-k300"]
    assert a["with_d2_k300_gb"][1] == pytest.approx(a["after_m3_gb"][1] + extra)


def test_decision_b_is_checked(inputs):
    """PREREG section 5.5's rule reads $1.01 per GLM-5.3 loop (Decision B): rows that no longer give it are refused."""
    rows = [r if r["experiment"] != "m1-second-proposer-pilot" else {**r, "cost_usd_list": "2.0",
                                                                    "cost_usd_billed_est": "2.0"}
            for r in synthetic_rows()]
    with pytest.raises(ValueError, match="Decision"):
        synthetic_project(inputs, rows)


def mb_six() -> list[str]:
    return ["pool-002", "pool-004", "pool-006", "pool-013", "pool-029", "pool-035"]


def fake_loops(block: str) -> list:
    """Loops with only what the drop order reads (n, instance)."""
    if block == "m3-online-confirmation":
        return [SimpleNamespace(n_val=n, instance_id=i) for i in mb_six() for n in (200, 2000) for _ in range(20)]
    if block == "m3-second-proposer":
        return [SimpleNamespace(n_val=n, instance_id=i) for i in mb_six() for n in (200, 2000) for _ in range(5)]
    return [SimpleNamespace(n_val=200, instance_id="adult") for _ in range(120)]


BLOCK_COST = {"m3-real-greedy": 0.1, "m3-online-confirmation": 0.1, "m3-real-online": 0.1, "m3-second-proposer": 1.0}


def cost_of(block, loops) -> float:
    return BLOCK_COST[block] * len(loops)


def blocks() -> dict:
    return {b: fake_loops(b) for b in mb.BLOCKS}


def test_the_drop_order_takes_no_step_within_the_room():
    d = mb.apply_drop_order(blocks(), cost_of, 10.0, 1000.0)
    assert d["steps"] == [] and not d["needed"] and d["fits_after"] and not d["stop_and_ask"]
    assert d["total_before_usd"] == d["total_after_usd"] == pytest.approx(10 + 12 + 24 + 12 + 60)


def test_the_drop_order_steps_in_order_and_stops_when_within():
    """Total 118: step 4 (online confirmation at n = 200 only, -12) is enough for a room of 107; steps 1-3 are M2
    blocks, skipped and said so; step 5 is not taken."""
    d = mb.apply_drop_order(blocks(), cost_of, 10.0, 107.0)
    assert [s["step"] for s in d["steps"]] == ["1", "2", "3", "4"]
    assert [s["taken"] for s in d["steps"]] == [False, False, False, True]
    assert all("dated amendment" in s["why"] for s in d["steps"][:3])
    s4 = d["steps"][3]
    assert (s4["block"], s4["loops_before"], s4["loops_after"]) == ("m3-online-confirmation", 240, 120)
    assert d["fits_after"] and d["stop_and_ask"]  # a proposal for the researcher, never a silent cut
    assert d["loops_after"]["m3-real-greedy"] == 120  # never cut


def test_the_drop_order_takes_step_5_then_stops_and_asks():
    """Room 80: step 4 (-12) then step 5 (60 -> 40 loops, -20) leave 86, still above: stop and ask. The real greedy
    arm and the fixed gate calls (the judge among them) are never cut."""
    d = mb.apply_drop_order(blocks(), cost_of, 10.0, 80.0)
    taken = [s for s in d["steps"] if s["taken"]]
    assert [s["step"] for s in taken] == ["4", "5"]
    assert (taken[1]["loops_before"], taken[1]["loops_after"]) == (60, 40)
    assert d["total_after_usd"] == pytest.approx(118 - 12 - 20) and not d["fits_after"] and d["stop_and_ask"]
    assert d["loops_after"]["m3-real-greedy"] == 120 and d["loops_after"]["m3-real-online"] == 120
    assert set(mb.STEP5_KEEP) == {"pool-004", "pool-002", "pool-013", "pool-029"}


def test_step5s_four_are_the_records():
    meta = json.loads((REPO_ROOT / "results" / "m3-instances" / "m3-instances-20261016" / "meta.json")
                      .read_text(encoding="utf-8"))
    assert tuple(meta["if_descoping_step_5"]["instances"]) == mb.STEP5_KEEP


def test_the_script_reads_no_outcome():
    """It opens costs.csv, run configs, the real-check record, instance cards and the GLM-5.3 pilot's sessions.jsonl
    (its 'start' line only): no loop record, loops.jsonl, gate record or results/raw path."""
    src = (REPO_ROOT / "analysis" / "m3_budget.py").read_text(encoding="utf-8")
    for word in ("results/raw", "results\" / \"raw", "loops.jsonl", "proposals.jsonl", "loop_summary", "evaluate"):
        assert word not in src, word


@pytest.mark.parametrize("meta_path", RECORDS, ids=[p.parent.name for p in RECORDS])
def test_the_committed_projection_reproduces_from_costs_csv(meta_path, inputs):
    """Each committed record re-derived: the costs.csv it names (its git commit, sha256 and row count), the committed
    configs and the pilot's sessions.jsonl (their sha256 as recorded, so a change needs a new record), the N100's free
    disk as recorded, and the same summary.md."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    src = meta["inputs"]["costs_csv"]
    if src["commit"] is not None:
        try:
            data = subprocess.run(["git", "-C", str(REPO_ROOT), "show", f"{src['commit']}:{src['path']}"],
                                  capture_output=True, check=True).stdout
        except subprocess.CalledProcessError:
            pytest.skip(f"the costs.csv commit {src['commit'][:12]} is not in this clone")
    else:
        data = (REPO_ROOT / src["path"]).read_bytes()
    assert mb.sha256_bytes(data) == src["sha256"] and len(mb.parse_costs(data)) == src["rows"]
    cfgs = inputs["cfgs"]
    assert {name: c.sha256 for name, c in ((mb.BLOCKS[b][0], c) for b, c in cfgs.items())} == \
        meta["inputs"]["configs"]
    assert {mb.OTHER_CONFIGS[k].name: c.sha256 for k, c in inputs["others"].items()} == meta["inputs"]["other_configs"]
    sessions = mb.GLM_PILOT_SESSIONS.relative_to(REPO_ROOT).as_posix()
    assert meta["inputs"]["glm_pilot_sessions"][sessions] == mb.sha256_bytes(mb.GLM_PILOT_SESSIONS.read_bytes())
    assert meta["inputs"]["glm_pilot_sessions"]["start_utc"] == inputs["pilot_start"]
    p = mb.project(mb.parse_costs(data), cfgs, inputs["sizes"], meta["params"]["piece4_usd"], inputs["grid"],
                   inputs["others"], inputs["pilot_start"], meta["inputs"]["n100_disk"]["free_gb"])
    assert mb.jsonable(p) == meta["projection"]
    summary = (meta_path.parent / "summary.md").read_text(encoding="utf-8")
    assert mb.render(meta["run_id"], p, src) == summary
    assert meta["git_dirty"] is False and meta["git_untracked_code"] is False and meta["cost_usd"] == 0.0
