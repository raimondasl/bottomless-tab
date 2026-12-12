"""analysis/m2_progress.py: PREREG §9.7's descoping trigger, on synthetic M2 records.

The launch order, the drop order and "exceeded" are pinned here as literals, and PREREG §9.7's text by its sha256, so
a change to either shows up as a failure. Every branch of the rule is driven through ``apply_rule`` with a stand-in
projector, and the deciding path end to end through ``main`` on synthetic raw folders, where an exceeded reading drops
exactly one item. Every field the script must not read (V, V′, T, labels, acceptance, scores, starter figures, gate
texts) carries a marker value, and no marker may reach an output. The expected projection is recomputed here by its
own arithmetic, not the script's functions.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import m2_progress as mp
from harness import records

REPO = Path(__file__).resolve().parent.parent
MARK = "SENTINEL-OUTCOME"
MARK_NUM = 987654.321
T0 = datetime(2026, 10, 20, tzinfo=timezone.utc)


# ------------------------------------------------------------------------------------------------------ fixtures
def loop_id(inst, draw, n, arm, disc, K, label):
    return f"main-{inst}-d{draw}-n{n}-{arm}-{disc}-K{K}-{label}"


LABEL = {"llm": "luna", "c2": "c2", "c3-tpe": "c3t", "c3-random": "c3r", "c5": "c5"}


def make_loop(raw: Path, run: str, *, kind="llm", arm="F1", n=200, K=100, draw=0, inst="pool-000", disc="D1",
              mix=None, attempts=20, valid=16, cpu=10.0, cost=0.001, done=True, truncated=False,
              namespace="main", machine="h285", label=None, max_attempts=None, failure="train/train_error",
              model="gpt-6-luna", factor=0.292, fctk=False, check_sec=20.0, check_status="complete"):
    """One loop folder: spec.json, proposals.jsonl (index 0 plus ``attempts``) and, if it has ended, loop.json.
    Every field m2_progress must not read carries a marker."""
    label = label or LABEL[kind] + (f"-{mix}" if mix and mix != "default" else "")
    lid = loop_id(inst, draw, n, arm, disc, K, label).replace("main-", f"{namespace}-", 1)
    d = raw / "loops" / run / "loops" / lid
    d.mkdir(parents=True)
    params = {"mix": mix} if mix else {}
    spec = {"experiment": "m2-test", "namespace": namespace, "instance_id": inst, "draw": draw, "n_val": n, "arm": arm,
            "disclosure": disc, "K": K, "max_attempts": max_attempts or K * 3 // 2, "failures_count_toward_K": fctk,
            "machine": machine, "machine_time_factor": factor, "prereg_version": mp.PREREG_VERSION,
            "delta_headroom": MARK_NUM, "card_hash": MARK, "key_fingerprint": MARK,
            "proposer": {"label": label, "kind": kind, "eval_mode": "host", "model": model if kind == "llm" else None,
                         "params": {**params, "secret": MARK}}}
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    rows, t = [], 0
    stage, fkind = failure.split("/")
    for a in range(attempts + 1):
        ok = a == 0 or a <= valid
        t += ok and a > 0
        rec = {f: f"{MARK}-{f}" for f in records.FIELDS}  # every field marked, then the operational ones set
        rec.update(a=a, t=t, status="valid" if ok else "failed", failure_stage=None if ok else stage,
                   failure_kind=None if ok else fkind, cpu_seconds=cpu if a else 0.0,
                   llm_cost_usd=cost if (a and kind == "llm") else 0.0, input_tokens=100, cached_input_tokens=10,
                   output_tokens=50, reasoning_tokens=5, committed_utc=(T0 + timedelta(minutes=a)).isoformat(),
                   model_returned="gpt-6-luna" if kind == "llm" else None)
        for f in ("V_ll", "T_ll", "dV", "dT_ll", "sd_dV", "corr_v_parent"):
            rec[f] = MARK_NUM
        rows.append(rec)
    (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if done is not None:
        info = {"loop_id": lid, "exit_reason": ("truncated" if truncated else "done") if done else "paused",
                "exit_detail": MARK, "done": bool(done), "truncated": truncated, "K_reached": t, "attempts": attempts,
                "valid": t, "accepted": MARK, "failures": attempts - t, "cpu_seconds": cpu * attempts,
                "llm_cost_usd": cost * attempts, "tier_mismatches": 0, "final_incumbent": MARK,
                "sigma0_ll": MARK_NUM, "sigma0_err": MARK_NUM, "T_0": MARK_NUM, "starter_cache": MARK,
                "updated_utc": T0.isoformat()}
        (d / "loop.json").write_text(json.dumps(info), encoding="utf-8")
        if done and kind in mp.CONTROL_KINDS and check_status is not None:  # the end-of-loop sandbox check
            q = check_sec / 4  # sandbox fit and predict, host refit and its predict (same rate per row): check_sec
            entry = {"a": attempts, "sandbox_train_seconds": q, "sandbox_predict_seconds": q,
                     "sandbox_predict_us_per_row": 3.0, "host_refit_fit_seconds": q,
                     "host_refit_predict_us_per_row": 3.0, "agree": MARK, "max_abs_diff": MARK_NUM,
                     "loss_max_diff": MARK_NUM, "sandbox": {"V_ll": MARK_NUM, "T_ll": MARK_NUM},
                     "host": {"V_ll": MARK_NUM, "T_ll": MARK_NUM}, "pred_max_diff": MARK_NUM}
            (d / "sandbox_check.json").write_text(json.dumps({
                "loop_id": lid, "status": check_status, "attempts": [entry], "agree": MARK,
                "max_abs_diff": MARK_NUM, "checked_utc": T0.isoformat()}), encoding="utf-8")
    return f"{run}/{lid}"


KEYS = ([("llm", "F1", n) for n in mp.N_ALL] + [("llm", "F0", 200), ("llm", "F3", 200)]
        + [(k, "F1", n) for k in ("c2", "c3-tpe", "c5") for n in mp.N_ALL] + [("c3-random", "F1", 200)])


def one_per_key(raw: Path, run: str = "m2-grid", cpu_of=None, check_of=None, occam: bool = False, **kw) -> None:
    """A done loop at every rate key the confirmatory blocks have (C3-random at n >= 2,000 and C5 under F0/F3 are
    left to their stand-ins), each control loop with a complete end-of-loop check; ``cpu_of(kind, arm, n)`` sets each
    key's slot-seconds per attempt and ``check_of`` its seconds per check. ``occam``: an Occam run with nothing queued
    takes the run as its source (a finished F1-grid loop in a run no Occam run reads leaves a projection incomplete)."""
    for kind, arm, n in KEYS:
        if cpu_of is not None:
            kw["cpu"] = cpu_of(kind, arm, n)
        if check_of is not None and kind in mp.CONTROL_KINDS:
            kw["check_sec"] = check_of(kind, arm, n)
        make_loop(raw, run, kind=kind, arm=arm, n=n, mix="default" if kind == "c5" else None, **kw)
    if occam:
        occam_on(raw, (run,))


def occam_on(raw: Path, runs=("m2-grid",), name: str = "occ-m2") -> None:
    """An Occam run with nothing queued whose source runs are ``runs``."""
    make_gate(raw, name, "occam", "h285", planned=0, describe=0, units=0, cpu=0.0, sources=runs)


def make_gate(raw: Path, run: str, gate: str, machine: str, planned: int, describe: int, units: int, cpu: float,
              sampled: int = 180, covered: int = 10, sources=("m2-grid",), sample_loops=(), sampled_edits=0,
              subsample=0) -> None:
    d = raw / "gates" / run
    d.mkdir(parents=True)
    meta = {"experiment": f"gate-{gate}", "gate": gate, "run_id": run,
            "params": {"machine": {"profile": machine, "time_factor": 0.292}, "source_runs": list(sources),
                       "loop_sample": {"seed": MARK, "loops": list(sample_loops)},
                       "settings": {"main_B": [0, 32], "sub_B": [16, 64], "k": 3, "x": MARK}},
            "sessions": [{"units": planned, "edits": 20, "sampled_edits": sampled_edits, "subsample": subsample,
                          "started_utc": T0.isoformat(), "prereg_sha256": MARK,
                          "loop_sample_status": {"sampled": sampled, "done": covered, "not_done": [MARK],
                                                 "not_started": []}}]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    rows = [{"unit": f"d/{i}", "kind": "describe", "status": "ok", "description": MARK, "llm_cost_usd": 0.0001}
            for i in range(describe)]
    rows += [{"unit": f"u/{i}", "kind": "reproduce" if gate == "occam" else None, "status": "ok", "cpu_seconds": cpu,
              "V_ll": MARK_NUM, "summary": MARK, "llm_cost_usd": 0.0002 if gate == "occam" else 0.0}
             for i in range(units)]
    (d / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def costs_csv(path: Path, rows: list[tuple[str, float]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "run_id", "milestone", "cost_usd_list", "cost_usd_billed_est"])
        for i, (m, usd) in enumerate(rows):
            w.writerow([T0.isoformat(), f"r{i}", m, usd, usd])
    return path


@pytest.fixture
def env(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    dec = tmp_path / "decisions.md"
    dec.write_text("# decisions\n", encoding="utf-8")
    return {"raw": raw, "out": out, "decisions": dec, "costs": costs_csv(tmp_path / "costs.csv", [("M1", 36.464)]),
            "tmp": tmp_path}


def run_main(env, *args, now: datetime):
    return mp.main(["--raw-root", str(env["raw"]), "--out-root", str(env["out"]), "--decisions",
                    str(env["decisions"]), "--costs-csv", str(env["costs"]), "--now", now.isoformat(), *args])


def read_out(env, run_id):
    d = env["out"] / run_id
    return (json.loads((d / "reading.json").read_text(encoding="utf-8")), (d / "summary.md").read_text(encoding="utf-8"),
            json.loads((d / "meta.json").read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------------- the independent arithmetic
# PREREG §5.8-5.10's cells written out by hand: block -> [(kind, arm, n, planned loops in the cell)]
CELLS = {"f1-grid": [("llm", "F1", n, 120) for n in (200, 2000, 20000)],
         "f0f3-draws-0-7": [("llm", a, 200, 96) for a in ("F0", "F3")],
         "f0f3-draws-8-9": [("llm", a, 200, 24) for a in ("F0", "F3")],
         "d2": [("llm", "F1", 2000, 40)],
         "k300": [("llm", "F1", n, 8) for n in (200, 2000, 20000)],
         "c2": [("c2", "F1", n, 120) for n in (200, 2000, 20000)],
         "c3-tpe": [("c3-tpe", "F1", n, 120) for n in (200, 2000, 20000)],
         "c3-random-n200": [("c3-random", "F1", 200, 120)],
         "c3-random-n2k-20k": [("c3-random", "F1", n, 120) for n in (2000, 20000)],
         "c5": [("c5", "F1", n, 120) for n in (200, 2000, 20000)],
         "c5-mixes": [("c5", "F1", 200, 24)],
         "c5-f0f3": [("c5", a, 200, 120) for a in ("F0", "F3")]}
ONE_PER_KEY_BLOCK = {"llm/F1": "f1-grid", "llm/F0": "f0f3-draws-0-7", "llm/F3": "f0f3-draws-0-7", "c2/F1": "c2",
                     "c3-tpe/F1": "c3-tpe", "c3-random/F1": "c3-random-n200", "c5/F1": "c5"}


def cpu_of(kind, arm, n):
    return ({"llm": 10.0, "c2": 3.0, "c3-tpe": 5.0, "c3-random": 4.0, "c5": 6.0}[kind]
            * {"F1": 1.0, "F0": 2.5, "F3": 1.2}[arm] * {200: 1.0, 2000: 1.5, 20000: 3.0}[n])


def check_of(kind, arm, n):
    return {"c2": 20.0, "c3-tpe": 30.0, "c3-random": 25.0, "c5": 15.0}[kind] * {200: 1.0, 2000: 2.0, 20000: 4.0}[n]


def expected_by_cell(valid_share: float = 0.8) -> dict[str, float]:
    """Slot-hours per block after one_per_key(cpu_of=cpu_of, check_of=check_of), each cell at its own key's rates or
    its stand-in's: attempts, and for the controls one end-of-loop check per loop still to check."""
    def sec(kind, arm, n):
        if (kind, arm) == ("c5", "F0"):
            return cpu_of("c5", "F1", 200) * cpu_of("llm", "F0", 200) / cpu_of("llm", "F1", 200)
        if (kind, arm) == ("c5", "F3"):
            return cpu_of("c5", "F1", 200)
        if kind == "c3-random" and n != 200:
            return cpu_of("c3-tpe", "F1", n) * cpu_of("c3-random", "F1", 200) / cpu_of("c3-tpe", "F1", 200)
        return cpu_of(kind, arm, n)

    def check(kind, arm, n):  # C5 under F0/F3's check stand-in is unscaled; C3-random's takes the checks' own ratio
        if kind == "c5" and arm != "F1":
            return check_of("c5", "F1", 200)
        if kind == "c3-random" and n != 200:
            return check_of("c3-tpe", "F1", n) * check_of("c3-random", "F1", 200) / check_of("c3-tpe", "F1", 200)
        return check_of(kind, arm, n)
    out = {}
    for b, cells in CELLS.items():
        K = 300 if b == "k300" else 100
        h = 0.0
        for kind, arm, n, planned in cells:
            done = 1 if ONE_PER_KEY_BLOCK.get(f"{kind}/{arm}") == b and (kind, arm, n) in KEYS else 0
            h += (planned - done) * min(1.5 * K, K / valid_share) * sec(kind, arm, n) / 3600
            if kind != "llm":
                h += (planned - done) * check(kind, arm, n) / 3600
        out[b] = h
    return out


# every block's planned loops (PREREG §5.8-5.10)
PLANNED = {"f1-grid": 360, "f0f3-draws-0-7": 192, "f0f3-draws-8-9": 48, "d2": 40, "k300": 24, "c2": 360,
           "c3-tpe": 360, "c3-random-n200": 120, "c3-random-n2k-20k": 240, "c5": 360, "c5-mixes": 24, "c5-f0f3": 240}


def capacity_at(now: datetime, slots: int = 6) -> float:
    start = max(now, datetime(2026, 10, 19, tzinfo=timezone.utc))
    return slots * (datetime(2026, 11, 2, tzinfo=timezone.utc) - start).total_seconds() / 3600 * 0.952


def now_for_capacity(cap: float, slots: int = 6) -> datetime:
    return datetime(2026, 11, 2, tzinfo=timezone.utc) - timedelta(hours=cap / (slots * 0.952))


# ------------------------------------------------------------------------------------------------------------ pins
def test_the_launch_order_the_drop_order_and_exceeded_are_pinned():
    assert mp.LAUNCH_ORDER == ("f0f3-draws-8-9", "d2", "k300")
    assert mp.DROP_ORDER == ("c5-f0f3", "c3-random-n2k-20k", "k300", "d2", "f0f3-draws-8-9")
    assert mp.EXCEEDED_ABOVE == 1.0
    assert mp.READINGS == ("baseline", "before-f0f3-draws-8-9", "before-d2", "before-k300")
    assert set(mp.LAUNCH_ORDER) <= set(mp.DROP_ORDER) <= set(mp.BLOCK)
    # PLAN §13's steps 1-3 come last in the drop order, in PLAN's order: K = 300, D2, F0/F3 draws
    assert mp.DROP_ORDER[2:] == ("k300", "d2", "f0f3-draws-8-9")


def test_prereg_section_97_is_the_frozen_text_the_constants_come_from():
    prereg = REPO / "PREREG.md"
    assert mp.section_97_sha256(prereg) == mp.SECTION_97_SHA256
    text = prereg.read_text(encoding="utf-8")
    sec = text[text.index(mp.SECTION_97_START):text.index(mp.SECTION_97_END)]
    flat = " ".join(sec.split())
    assert "The run-last blocks launch in this order: F0/F3 main draws 8-9, then D2, then K = 300" in flat
    assert '"exceeded" means a projection above 1' in flat
    assert ("An exceeded reading drops items one at a time, in the drop order below, re-projecting after each, until "
            "the projection is at most 1; items already started or finished are skipped, and a started block runs to "
            "its end") in flat
    assert ("*The drop order:* C5 under F0/F3; then C3-random at n = 2,000 and 20,000 (section 5.9); then PLAN §13's "
            "steps 1-3 in its order (K = 300, D2, F0/F3 main draws 8-9)") in flat
    assert "once before M2, as a baseline that decides nothing" in flat
    assert "nothing dropped is restored" in flat


def test_the_frozen_version_is_the_one_decisions_records():
    log = REPO / "results" / "decisions.md"
    if not log.exists():
        pytest.skip("the decisions log is not in this clone")
    assert mp.PREREG_VERSION in log.read_text(encoding="utf-8")


def test_the_inventory_is_prereg_s_grid():
    assert {b.id: b.loops for b in mp.BLOCKS} == PLANNED
    B = mp.BLOCK
    assert B["f1-grid"].n == (200, 2000, 20000) and B["f1-grid"].draws == tuple(range(10))
    assert B["f0f3-draws-0-7"].loops + B["f0f3-draws-8-9"].loops == 240  # 12 x 10 x 2 at n = 200
    assert B["f0f3-draws-8-9"].draws == (8, 9) and B["f0f3-draws-0-7"].draws == tuple(range(8))
    assert (B["d2"].disclosure, B["d2"].n) == ("D2", (2000,))
    assert (B["k300"].K, B["k300"].max_attempts, B["k300"].draws) == (300, 450, (0, 1))
    assert B["c3-random-n200"].loops + B["c3-random-n2k-20k"].loops == 360  # C3-random at every n
    assert B["c5-mixes"].mixes == ("local", "global") and B["c5-mixes"].draws == (0,)
    for b in mp.BLOCKS:
        assert b.loops % (len(b.arms) * len(b.n)) == 0, b.id  # balanced over arms x n
        assert b.max_attempts == b.K * 3 // 2
    assert {b.id for b in mp.BLOCKS if b.role == "run-last"} == set(mp.LAUNCH_ORDER)
    assert {b.id for b in mp.BLOCKS if b.role == "conditional"} == {"c5-f0f3", "c3-random-n2k-20k"}
    # the hand-written cells agree with the module's blocks, cell by cell
    assert {b.id: [(b.kinds[0], a, n, b.per_cell()) for a in b.arms for n in b.n] for b in mp.BLOCKS} == CELLS
    assert {b: sum(c[3] for c in cells) for b, cells in CELLS.items()} == PLANNED


def test_the_unit_model_is_compute_g1_s_and_m2_scope_s():
    assert (mp.WINDOW_START, mp.WINDOW_END) == (datetime(2026, 10, 19, tzinfo=timezone.utc),
                                                datetime(2026, 11, 2, tzinfo=timezone.utc))
    assert mp.SLOTS == {"h285": 6, "n100": 3}
    scope = (REPO / "results" / "m2-scope" / "m2-scope-20261015" / "summary.md").read_text(encoding="utf-8")
    assert f"utilisation ({mp.UTILISATION})" in scope
    assert mp.GATE_MACHINE == {"occam": "h285", "fresh-seed": "n100", "train-cv": "n100"}
    assert mp.RATE_FALLBACK == {
        ("c5", "F0", 200): (("c5", "F1", 200), (("llm", "F0", 200), ("llm", "F1", 200))),
        ("c5", "F3", 200): (("c5", "F1", 200), None),
        ("c3-random", "F1", 2000): (("c3-tpe", "F1", 2000), (("c3-random", "F1", 200), ("c3-tpe", "F1", 200))),
        ("c3-random", "F1", 20000): (("c3-tpe", "F1", 20000), (("c3-random", "F1", 200), ("c3-tpe", "F1", 200)))}
    assert mp.CHECK_FALLBACK == {  # #109's P1, approved on 2026-10-19
        ("c5", "F0", 200): (("c5", "F1", 200), None), ("c5", "F3", 200): (("c5", "F1", 200), None),
        ("c3-random", "F1", 2000): (("c3-tpe", "F1", 2000), (("c3-random", "F1", 200), ("c3-tpe", "F1", 200))),
        ("c3-random", "F1", 20000): (("c3-tpe", "F1", 20000), (("c3-random", "F1", 200), ("c3-tpe", "F1", 200)))}
    assert mp.HELD_UNTIL_K300 == ("c5-f0f3", "c3-random-n2k-20k")
    assert (mp.GRID_FACTOR, mp.LUNA_MODEL) == (0.292, "gpt-6-luna")


# ------------------------------------------------------------------------------- the rule, with a stand-in projector
def fake(m, incomplete=()):
    return mp.Projection(m, m, 1.0, list(incomplete), {}, {}, {})


def projector(base: float, share: dict[str, float], seen: list | None = None):
    """The multiple as ``base`` less each dropped item's share."""
    def f(dropped):
        if seen is not None:
            seen.append(set(dropped))
        return fake(base - sum(share.get(i, 0.0) for i in dropped))
    return f


def states(**kw):
    s = {b.id: "not started" for b in mp.BLOCKS}
    s.update({k.replace("_", "-"): v for k, v in kw.items()})
    return s


SHARE = {"c5-f0f3": 0.10, "c3-random-n2k-20k": 0.15, "k300": 0.08, "d2": 0.04, "f0f3-draws-8-9": 0.05}


def test_the_baseline_decides_nothing_even_above_1():
    r = mp.apply_rule("baseline", states(), set(), projector(1.4, SHARE))
    assert (r["deciding"], r["exceeded"], r["launch"], r["dropped_by_this_reading"], r["steps"]) == \
        (False, None, None, [], [])
    assert r["projection_before"]["multiple"] == pytest.approx(1.4)


def test_not_exceeded_launches_and_drops_nothing():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(0.97, SHARE))
    assert (r["exceeded"], r["launch"], r["dropped_by_this_reading"], r["stop_and_ask"]) == (False, True, [], [])


def test_exactly_1_is_not_exceeded():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(1.0, SHARE))
    assert (r["exceeded"], r["launch"], r["dropped_by_this_reading"]) == (False, True, [])


def test_an_exceeded_reading_drops_exactly_one_item_when_one_is_enough():
    seen = []
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(1.05, SHARE, seen))
    assert r["exceeded"] is True
    assert r["dropped_by_this_reading"] == ["c5-f0f3"]
    assert [s["action"] for s in r["steps"]] == ["dropped"]
    assert r["projection_after"]["multiple"] == pytest.approx(0.95)
    assert r["launch"] is True
    assert seen == [set(), {"c5-f0f3"}]  # projected before, and once after the one drop


def test_started_and_finished_items_are_skipped_not_dropped():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(c5_f0f3="started", c3_random_n2k_20k="finished"), set(),
                      projector(1.05, SHARE))
    assert [(s["item"], s["action"]) for s in r["steps"]] == [
        ("c5-f0f3", "skipped: started"), ("c3-random-n2k-20k", "skipped: finished"), ("k300", "dropped")]
    assert r["dropped_by_this_reading"] == ["k300"]
    assert r["launch"] is True


def test_drops_go_one_at_a_time_re_projecting_after_each_and_stop_at_1():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(1.30, SHARE))
    assert [s["item"] for s in r["steps"]] == ["c5-f0f3", "c3-random-n2k-20k", "k300"]
    assert [s["multiple_after"] for s in r["steps"]] == pytest.approx([1.20, 1.05, 0.97])
    assert r["dropped_by_this_reading"] == ["c5-f0f3", "c3-random-n2k-20k", "k300"]  # D2 and draws 8-9 kept
    assert r["launch"] is True


def test_the_block_about_to_launch_can_itself_be_dropped():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(1.40, SHARE))
    assert r["dropped_by_this_reading"] == list(mp.DROP_ORDER)
    assert r["projection_after"]["multiple"] == pytest.approx(0.98)
    assert r["launch"] is False and r["stop_and_ask"] == []


def test_still_above_1_after_every_item_stops_and_asks():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(2.0, SHARE))
    assert r["dropped_by_this_reading"] == list(mp.DROP_ORDER)
    assert r["launch"] is False
    assert len(r["stop_and_ask"]) == 1 and "stops and asks" in r["stop_and_ask"][0]


def test_items_dropped_earlier_stay_dropped_and_out_of_the_projection():
    seen = []
    r = mp.apply_rule("before-d2", states(f0f3_draws_8_9="started"), {"c5-f0f3", "k300"},
                      projector(0.5, SHARE, seen))
    assert seen[0] == {"c5-f0f3", "k300"}  # never restored, even when the projection is low
    assert (r["exceeded"], r["launch"], r["dropped_by_this_reading"]) == (False, True, [])
    r = mp.apply_rule("before-d2", states(f0f3_draws_8_9="started"), {"c5-f0f3"}, projector(1.3, SHARE))
    assert r["projection_before"]["multiple"] == pytest.approx(1.2)  # the earlier drop is already out
    assert [(s["item"], s["action"]) for s in r["steps"]] == [
        ("c5-f0f3", "dropped earlier"), ("c3-random-n2k-20k", "dropped"), ("k300", "dropped")]
    assert r["dropped_by_this_reading"] == ["c3-random-n2k-20k", "k300"]
    assert r["launch"] is True


def test_a_started_k300_block_runs_to_its_end():
    r = mp.apply_rule("before-k300", states(f0f3_draws_8_9="finished", d2="started"), set(), projector(1.2, SHARE))
    assert r["block"] == "k300" and r["launch"] is True and r["dropped_by_this_reading"] == ["c5-f0f3",
                                                                                            "c3-random-n2k-20k"]
    with pytest.raises(mp.Refused, match="already started"):
        mp.apply_rule("before-k300", states(f0f3_draws_8_9="finished", d2="started", k300="started"), set(),
                      projector(5.0, SHARE))


def test_an_incomplete_projection_is_not_applied():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), lambda d: fake(None, ["no rate at c2/F1/200"]))
    assert (r["exceeded"], r["launch"], r["dropped_by_this_reading"]) == (None, None, [])
    assert "incomplete" in r["stop_and_ask"][0]


def test_the_launch_order_is_enforced():
    with pytest.raises(mp.Refused, match="f0f3-draws-8-9 has neither launched nor been dropped"):
        mp.apply_rule("before-d2", states(), set(), projector(0.5, SHARE))
    with pytest.raises(mp.Refused, match="d2 has neither"):
        mp.apply_rule("before-k300", states(f0f3_draws_8_9="started"), set(), projector(0.5, SHARE))
    assert mp.apply_rule("before-d2", states(), {"f0f3-draws-8-9"}, projector(0.5, SHARE))["launch"] is True
    assert mp.apply_rule("before-k300", states(f0f3_draws_8_9="started"), {"d2"}, projector(0.5, SHARE))["launch"]
    with pytest.raises(mp.Refused, match="dropped by an earlier reading.*next block in the launch order is k300"):
        mp.apply_rule("before-d2", states(f0f3_draws_8_9="started"), {"d2"}, projector(0.5, SHARE))
    with pytest.raises(mp.Refused, match="already started"):
        mp.apply_rule("before-f0f3-draws-8-9", states(f0f3_draws_8_9="started"), set(), projector(0.5, SHARE))
    with pytest.raises(mp.Refused, match="--reading"):
        mp.apply_rule("before-c2", states(), set(), projector(0.5, SHARE))


# ------------------------------------------------------------------------------------- reading the records
def test_attempts_left():
    r = mp.Rate(attempts=20, valid=16, slot_seconds=200.0, cost_usd=0.02)
    assert mp.attempts_left(100, 150, 0, 0, r) == pytest.approx(125.0)
    assert mp.attempts_left(100, 150, 140, 80, r) == pytest.approx(10.0)  # capped by the attempts left
    assert mp.attempts_left(300, 450, 0, 0, r) == pytest.approx(375.0)
    assert mp.attempts_left(100, 150, 120, 100, None) == 0.0  # K reached: nothing left, no rate needed
    assert mp.attempts_left(100, 150, 150, 90, None) == 0.0  # at the cap
    assert mp.attempts_left(100, 150, 0, 0, None) is None
    assert mp.attempts_left(100, 150, 0, 0, mp.Rate(10, 0, 50.0, 0.0)) == 150.0  # every attempt failed: the cap


def test_only_operational_fields_are_kept(env):
    make_loop(env["raw"], "m2-a", attempts=5, valid=4)
    (lp,) = mp.read_loops(env["raw"], ["m2-a"], set())
    assert set(lp.spec) <= set(mp.SPEC_FIELDS) | {"proposer"}
    assert set(lp.spec["proposer"]) == {"label", "kind", "model", "mix"}
    assert all(set(r) <= set(mp.RECORD_FIELDS) for r in lp.records)
    assert set(lp.info) <= set(mp.LOOP_FIELDS)
    blob = json.dumps([lp.spec, lp.records, lp.info])
    assert MARK not in blob and str(MARK_NUM) not in blob
    for forbidden in ("V_ll", "T_ll", "label", "accepted", "sigma0_ll", "T_0", "dV", "near_delta", "feedback_text",
                      "delta_headroom", "would_accept"):
        assert forbidden not in mp.RECORD_FIELDS + mp.LOOP_FIELDS + mp.SPEC_FIELDS + mp.UNIT_FIELDS


def test_the_inventory_refuses_what_it_does_not_plan(env):
    make_loop(env["raw"], "pilot-run", namespace="pilot")
    with pytest.raises(mp.Refused, match="main namespace only"):
        mp.inventory(mp.read_loops(env["raw"], ["pilot-run"], set()))
    make_loop(env["raw"], "k200", K=200)
    with pytest.raises(mp.Refused, match="matches 0 pinned blocks"):
        mp.inventory(mp.read_loops(env["raw"], ["k200"], set()))
    make_loop(env["raw"], "n100-run", machine=None)
    with pytest.raises(mp.Refused, match="285H"):
        mp.inventory(mp.read_loops(env["raw"], ["n100-run"], set()))
    for i in range(2):
        make_loop(env["raw"], "mixes", kind="c5", mix="local", inst=f"pool-00{i}")
    inv = mp.inventory(mp.read_loops(env["raw"], ["mixes"], set()))
    assert len(inv.by_block["c5-mixes"]) == 2 and inv.unstarted(mp.BLOCK["c5-mixes"], "F1", 200) == 22
    with pytest.raises(mp.Refused, match="no loop records"):
        mp.read_loops(env["raw"], ["missing"], set())


def test_a_replacement_takes_its_abandoned_loop_s_place(env):
    old = make_loop(env["raw"], "m2-a", done=False, attempts=30, valid=20)
    make_loop(env["raw"], "m2-b", done=None, attempts=5, valid=5)  # same cell, a new run id
    loops = mp.read_loops(env["raw"], ["m2-a", "m2-b"], set())
    with pytest.raises(mp.Refused, match="present twice"):
        mp.inventory(loops)
    loops = mp.read_loops(env["raw"], ["m2-a", "m2-b"], {old})
    inv = mp.inventory(loops)
    b = mp.BLOCK["f1-grid"]
    assert inv.unstarted(b, "F1", 200) == 119  # the cell counts once
    work = {c["n"]: c for c in mp.block_work(b, inv, mp.rates(loops))}[200]
    assert work["running_or_paused"] == 1  # the replacement only
    with pytest.raises(mp.Refused, match="--abandoned names"):
        mp.read_loops(env["raw"], ["m2-a"], {"m2-a/nope"})


def test_damaged_records_are_refused(env):
    make_loop(env["raw"], "m2-a", attempts=3)
    p = next((env["raw"] / "loops" / "m2-a" / "loops").glob("*/proposals.jsonl"))
    lines = p.read_text(encoding="utf-8").splitlines()
    p.write_text("\n".join(lines[:1] + lines[2:]) + "\n", encoding="utf-8")
    with pytest.raises(mp.Refused, match="attempt indices"):
        mp.read_loops(env["raw"], ["m2-a"], set())


def test_a_torn_last_line_of_a_live_file_is_skipped(env):
    make_loop(env["raw"], "m2-a", attempts=3, done=None)
    p = next((env["raw"] / "loops" / "m2-a" / "loops").glob("*/proposals.jsonl"))
    p.write_text(p.read_text(encoding="utf-8") + '{"a": 4, "t"', encoding="utf-8")
    (lp,) = mp.read_loops(env["raw"], ["m2-a"], set())
    assert (lp.a, lp.torn, lp.state) == (3, 1, "in progress")


def test_gate_units_queued_and_their_machine(env):
    # Occam: 12 sampled edits (B = 32 described) and 2 in the subsample (B = 16 and 64 described): 16 descriptions
    make_gate(env["raw"], "occ", "occam", "h285", planned=100, describe=10, units=30, cpu=60.0, sampled_edits=12,
              subsample=2)
    make_gate(env["raw"], "fs", "fresh-seed", "n100", planned=50, describe=0, units=20, cpu=120.0)
    g = {x["run_id"]: x for x in mp.gate_work(mp.read_gate_runs(env["raw"], ["occ", "fs"]), set())}
    assert (g["occ"]["queued"], g["occ"]["queued_holding_a_slot"]) == (60, 54)  # 6 descriptions still to come
    assert (g["occ"]["slot_seconds_per_unit"], g["occ"]["slot_hours"]) == (60.0, pytest.approx(0.9))
    assert (g["fs"]["queued"], g["fs"]["slot_hours"], g["fs"]["machine"]) == (30, 1.0, "n100")
    assert g["occ"]["extrapolated_units"] == pytest.approx(100 / 10 * 170)
    make_gate(env["raw"], "bad", "train-cv", "h285", planned=5, describe=0, units=1, cpu=1.0)
    with pytest.raises(mp.Refused, match="split"):
        mp.read_gate_runs(env["raw"], ["bad"])
    make_gate(env["raw"], "empty", "occam", "h285", planned=40, describe=0, units=0, cpu=0.0)
    (e,) = mp.gate_work(mp.read_gate_runs(env["raw"], ["empty"]), set())
    assert e["slot_hours"] is None  # queued units with nothing to cost them: the projection is incomplete


def test_a_gate_plan_older_than_the_done_loops_is_stale(env):
    make_gate(env["raw"], "occ", "occam", "h285", planned=60, describe=0, units=10, cpu=60.0, covered=1,
              sample_loops=["main-a", "main-b", "main-c"])
    (g,) = mp.gate_work(mp.read_gate_runs(env["raw"], ["occ"]), {("m2-grid", "main-a")})
    assert (g["stale"], g["slot_hours"]) == (False, pytest.approx(50 * 60 / 3600))
    (g,) = mp.gate_work(mp.read_gate_runs(env["raw"], ["occ"]), {("m2-grid", "main-a"), ("m2-grid", "main-c")})
    assert (g["stale"], g["sampled_loops_done_now"], g["slot_hours"]) == (True, 2, None)
    assert "a session of it plans" in mp.gate_gap(g)
    # a loop done in a run the gate run does not read (a replacement under a new run id) never makes it stale
    (g,) = mp.gate_work(mp.read_gate_runs(env["raw"], ["occ"]), {("m2-grid", "main-a"), ("m2-repl", "main-c")})
    assert (g["stale"], g["sampled_loops_done_now"]) == (False, 1)


def test_a_replacement_under_a_new_run_id_leaves_the_gate_plan_fresh(env):
    one_per_key(env["raw"])
    lid = loop_id("pool-000", 0, 200, "F1", "D1", 100, "luna")
    make_loop(env["raw"], "m2-repl", inst="pool-001")  # another cell, so the grid has room for it
    make_gate(env["raw"], "occ", "occam", "h285", planned=20, describe=0, units=5, cpu=30.0, covered=1,
              sample_loops=[lid, loop_id("pool-001", 0, 200, "F1", "D1", 100, "luna")])
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    (g,) = s["gates"]
    assert (g["stale"], g["sampled_loops_done_now"]) == (False, 1)  # never stale over a run it does not read
    # but the new run's finished F1-grid loop is planned by no Occam run, so the projection is incomplete (reading 5)
    assert s["rule"]["launch"] is None
    assert any("no Occam run takes as a source: m2-repl" in f for f in s["stop_and_ask"])


def test_the_judge_s_runs_are_not_read(env):
    one_per_key(env["raw"], occam=True)
    make_gate(env["raw"], "jd", "judge", "h285", planned=10, describe=0, units=3, cpu=0.0)
    assert mp.m2_gate_runs(env["raw"], ["m2-grid"]) == ["occ-m2"]
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    assert s["inputs"]["gate_runs"] == ["occ-m2"] and s["rule"]["launch"] is True


def test_a_run_is_set_aside_only_by_a_decisions_entry(env):
    one_per_key(env["raw"])
    make_gate(env["raw"], "occ-old", "occam", "h285", planned=500, describe=0, units=1, cpu=600.0)
    make_gate(env["raw"], "occ", "occam", "h285", planned=10, describe=0, units=5, cpu=30.0)
    with pytest.raises(mp.Refused, match="no line of results/decisions.md names"):
        run_main(env, "--progress", "--set-aside", "occ-old", now=T0)
    with pytest.raises(mp.Refused, match="not M2 runs under the raw root"):
        run_main(env, "--progress", "--set-aside", "nope", now=T0)
    env["decisions"].write_text("occ-old started with the wrong settings and is replaced by occ\n"
                                "occ-old is set aside (it started with the wrong settings)\n", encoding="utf-8")
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--set-aside", "occ-old",
             now=T0)
    s, _, meta = read_out(env, "m2-progress-t")
    assert s["inputs"]["gate_runs"] == ["occ"] and s["inputs"]["set_aside"]["runs"] == ["occ-old"]
    assert meta["inputs"]["set_aside"]["runs"] == ["occ-old"]


def test_a_held_launch_needs_its_answer_in_the_decisions(env):
    one_per_key(env["raw"])
    prev = env["out"] / "m2-progress-held"
    prev.mkdir(parents=True)
    prev.joinpath("reading.json").write_text(json.dumps({
        "run_id": "m2-progress-held", "reading": "before-f0f3-draws-8-9", "generated_utc": T0.isoformat(),
        "rule": {"dropped_by_this_reading": [], "launch": True}, "act": {"launch_now": False}}), encoding="utf-8")
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-a", now=T0)
    s, _, _ = read_out(env, "m2-progress-a")
    assert any("f0f3-draws-8-9 has loops but no earlier reading" in f for f in s["stop_and_ask"])
    env["decisions"].write_text("the hold of m2-progress-held was answered: launch\n", encoding="utf-8")
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-b", now=T0)
    s, _, _ = read_out(env, "m2-progress-b")
    assert not any("f0f3-draws-8-9 has loops but no earlier reading" in f for f in s["stop_and_ask"])


def test_non_finite_numbers_are_written_as_text():
    assert mp.finite({"a": [float("inf"), float("nan"), -float("inf"), 1.5]}) == {"a": ["inf", "nan", "-inf", 1.5]}
    assert json.loads(mp.dumps({"x": float("nan")})) == {"x": "nan"}


# ------------------------------------------------------------------------------------------- end to end
def test_a_deciding_reading_end_to_end_drops_exactly_one_item(env, capsys):
    one_per_key(env["raw"], cpu_of=cpu_of, check_of=check_of, occam=True, attempts=20, valid=16)
    need = expected_by_cell()
    total = sum(need.values())
    cap = total - need["c5-f0f3"] / 2  # above 1 with C5 under F0/F3, at most 1 without it
    now = now_for_capacity(cap)
    assert now > mp.WINDOW_START  # inside the window, so the capacity is the one asked for
    assert total / capacity_at(now) > 1 >= (total - need["c5-f0f3"]) / capacity_at(now)
    env["decisions"].write_text("# decisions\nm2-progress-t-baseline\n", encoding="utf-8")
    assert run_main(env, "--reading", "baseline", "--run-id", "m2-progress-t-baseline",
                    now=datetime(2026, 10, 18, 20, tzinfo=timezone.utc)) == 0
    assert run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t-89", "--loop-run",
                    "m2-grid", now=now) == 0
    s, md, meta = read_out(env, "m2-progress-t-89")
    r = s["rule"]
    assert r["projection_before"]["multiple"] == pytest.approx(total / capacity_at(now))
    assert r["projection_before"]["need_slot_hours"] == pytest.approx(total)
    assert r["dropped_by_this_reading"] == ["c5-f0f3"]
    assert r["projection_after"]["multiple"] == pytest.approx((total - need["c5-f0f3"]) / capacity_at(now))
    assert r["launch"] is True
    parts = {b: sum(c["slot_hours"] for c in cells) for b, cells in s["projection"]["parts"].items()}
    assert parts == pytest.approx(need)
    c5f = {c["arm"]: c["rate_from"] for c in s["projection"]["parts"]["c5-f0f3"]}
    assert c5f == {"F0": "c5/F1/200 x llm/F0/200 / llm/F1/200", "F3": "c5/F1/200"}  # the pinned stand-ins
    c3r = {c["n"]: c["rate_from"] for c in s["projection"]["parts"]["c3-random-n2k-20k"]}
    assert c3r == {n: f"c3-tpe/F1/{n} x c3-random/F1/200 / c3-tpe/F1/200" for n in (2000, 20000)}
    assert "**On this projection the frozen rule drops `c5-f0f3`.**" in md
    assert "**So: launch `f0f3-draws-8-9`.**" in md
    assert "Left to the researcher" in md
    assert meta["rule"]["drop_order"] == list(mp.DROP_ORDER) and meta["rule"]["launch_order"] == list(mp.LAUNCH_ORDER)
    for k in ("git_commit", "git_dirty_tracked", "prereg", "inputs", "scripts", "generated_utc", "command",
              "paid_calls", "cost_usd", "exit_reason"):
        assert k in meta
    assert meta["prereg"]["section_9_7_sha256"] == mp.SECTION_97_SHA256
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed["dropped_by_this_reading"] == ["c5-f0f3"] and printed["launch"] is True

    # the next reading keeps the drop, and asks when the drop has no decisions entry
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)  # draws 8-9 have launched
    assert run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-t-d2", "--loop-run", "m2-grid",
                    "--loop-run", "m2-late", now=now + timedelta(hours=1)) == 0
    s2, _, _ = read_out(env, "m2-progress-t-d2")
    assert s2["rule"]["dropped_before"] == ["c5-f0f3"]
    assert "c5-f0f3" not in s2["projection"]["parts"]
    assert any("m2-progress-t-89" in f and "decisions entry" in f for f in s2["stop_and_ask"])


def test_no_outcome_field_reaches_any_output(env, capsys):
    one_per_key(env["raw"])
    make_gate(env["raw"], "occ", "occam", "h285", planned=50, describe=5, units=10, cpu=30.0)
    make_gate(env["raw"], "fs", "fresh-seed", "n100", planned=50, describe=0, units=10, cpu=30.0)
    args = ["--loop-run", "m2-grid", "--gate-run", "occ", "--gate-run", "fs"]
    run_main(env, "--progress", "--loops", *args, now=T0 + timedelta(days=3))
    printed = capsys.readouterr().out
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", *args, now=T0 + timedelta(days=3))
    d = env["out"] / "m2-progress-t"
    texts = [printed] + [(d / f).read_text(encoding="utf-8") for f in ("reading.json", "summary.md", "meta.json")]
    for t in texts:
        assert MARK not in t and str(MARK_NUM) not in t and "987654" not in t
    s = json.loads(texts[1])

    def keys(x):
        if isinstance(x, dict):
            for k, v in x.items():
                yield k
                yield from keys(v)
        elif isinstance(x, list):
            for v in x:
                yield from keys(v)
    bad = {"V_ll", "V_err", "T_ll", "T_err", "T_0", "V_0", "dV", "dT_ll", "label", "label_status", "accepted",
           "near_delta", "would_accept", "sigma0_ll", "sigma0_err", "E1_SU_final", "reads", "quality", "score", "auc"}
    assert not bad & set(keys(s))
    assert not bad & set(keys(json.loads(printed)))


def test_progress_prints_no_projection_and_writes_nothing(env, capsys):
    one_per_key(env["raw"])
    assert run_main(env, "--progress", "--loop-run", "m2-grid", "--block", "f1-grid", "--loops",
                    now=T0 + timedelta(days=1)) == 0
    out = json.loads(capsys.readouterr().out)
    assert [b["block"] for b in out["blocks"]] == ["f1-grid"]
    assert out["blocks"][0]["done"] == 3 and out["blocks"][0]["attempts"] == 60
    assert out["blocks"][0]["failure_kinds"] == {"train/train_error": 12}
    assert len(out["loops"]) == 3 and "multiple" not in json.dumps(out)
    assert not env["out"].exists()


def test_the_n100_never_drives_a_drop(env):
    one_per_key(env["raw"], cpu=1.0, occam=True)
    make_gate(env["raw"], "fs", "fresh-seed", "n100", planned=200_000, describe=0, units=10, cpu=120.0)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--loop-run", "m2-grid",
             "--gate-run", "fs", "--gate-run", "occ-m2", now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["projection"]["n100"]["multiple"] > 1
    assert s["rule"]["exceeded"] is False and s["rule"]["dropped_by_this_reading"] == [] and s["rule"]["launch"]
    assert any("N100" in f and "stop and ask" in f for f in s["stop_and_ask"])


def test_the_window_s_end_exceeds_every_reading(env):
    one_per_key(env["raw"], occam=True)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--loop-run", "m2-grid",
             now=datetime(2026, 11, 2, 1, tzinfo=timezone.utc))
    s, _, _ = read_out(env, "m2-progress-t")
    assert s["window"]["hours_left"] == 0.0
    assert s["rule"]["dropped_by_this_reading"] == list(mp.DROP_ORDER) and s["rule"]["launch"] is False
    assert any("stops and asks" in f for f in s["stop_and_ask"])


def test_an_incomplete_deciding_reading_stops_and_asks(env):
    make_loop(env["raw"], "m2-a")  # luna at n = 200 only: no rate for the rest
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--loop-run", "m2-a",
             now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["launch"] is None and s["rule"]["dropped_by_this_reading"] == []
    assert any("incomplete" in f for f in s["stop_and_ask"])
    assert "no M2 attempt yet at c2/F1/200" in md


def test_readings_are_never_overwritten_and_one_baseline_only(env):
    run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b", now=T0 - timedelta(days=2))
    s, md, _ = read_out(env, "m2-progress-b")
    assert s["rule"]["deciding"] is False and "It decides nothing" in md
    with pytest.raises(mp.Refused, match="baseline reading exists"):
        run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b2", now=T0)
    one_per_key(env["raw"])
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-x", "--loop-run", "m2-grid", now=T0)
    with pytest.raises(mp.Refused, match="never overwrites"):
        run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-x", "--loop-run", "m2-grid",
                 now=T0)


def test_a_dropped_item_that_has_loops_stops_and_asks(env):
    one_per_key(env["raw"])
    prev = env["out"] / "m2-progress-old"
    prev.mkdir(parents=True)
    prev.joinpath("reading.json").write_text(json.dumps({
        "run_id": "m2-progress-old", "reading": "before-f0f3-draws-8-9", "generated_utc": T0.isoformat(),
        "rule": {"dropped_by_this_reading": ["k300"]}}), encoding="utf-8")
    env["decisions"].write_text("m2-progress-old\n", encoding="utf-8")
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)
    make_loop(env["raw"], "m2-k", K=300, done=None, attempts=2, valid=2)
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-t", "--loop-run", "m2-grid", "--loop-run",
             "m2-late", "--loop-run", "m2-k", now=T0 + timedelta(days=1))
    s, _, _ = read_out(env, "m2-progress-t")
    assert any("k300 was dropped and has loops" in f for f in s["stop_and_ask"])
    assert not any("decisions entry" in f for f in s["stop_and_ask"])


def test_spend_is_reported_and_never_drops(env):
    env["costs"] = costs_csv(env["tmp"] / "c2.csv", [("M1", 36.464), ("M2", 10.0)])
    one_per_key(env["raw"], cost=0.01, occam=True)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--loop-run", "m2-grid",
             "--approved-usd", "40", now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    sp = s["spend"]
    assert (sp["recorded_usd"], sp["recorded_m2_usd"], sp["m2_cap_usd"]) == pytest.approx((46.464, 10.0, 320.0))
    assert any("above the approved $40.00" in f for f in s["stop_and_ask"])
    # luna's loops left (not C5 under F0/F3 or C3-random: no LLM) at 0.01 per attempt, 125 attempts a loop
    luna_left = 357 + 190 + 48 + 40
    assert sp["projected_remaining_m2_llm_usd"] == pytest.approx(luna_left * 125 * 0.01 + 24 * 375 * 0.01)
    assert s["rule"]["exceeded"] is False


def test_a_changed_section_97_or_a_late_baseline_stops_and_asks(env):
    one_per_key(env["raw"])
    text = (REPO / "PREREG.md").read_text(encoding="utf-8")
    changed = env["tmp"] / "PREREG.md"
    changed.write_text(text.replace("then D2, then K = 300", "then K = 300, then D2", 1), encoding="utf-8",
                       newline="\n")
    run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b", "--loop-run", "m2-grid", "--prereg",
             str(changed), now=T0)
    s, _, meta = read_out(env, "m2-progress-b")
    assert any("§9.7 is not the frozen text" in f for f in s["stop_and_ask"])
    assert any("baseline was read after M2 started (15 loops" in f for f in s["stop_and_ask"])
    assert meta["prereg"]["section_9_7_sha256"] != mp.SECTION_97_SHA256


def test_landing_exactly_on_1_after_a_drop_stops_there():
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(), projector(1.25, {**SHARE, "c5-f0f3": 0.25}))
    assert r["dropped_by_this_reading"] == ["c5-f0f3"] and r["projection_after"]["multiple"] == 1.0
    assert r["stop_and_ask"] == [] and r["launch"] is True
    r = mp.apply_rule("before-f0f3-draws-8-9", states(), set(),
                      projector(1.5, {"c5-f0f3": 0.25, "c3-random-n2k-20k": 0.25, "k300": 0.25, "d2": 0.25,
                                      "f0f3-draws-8-9": 0.25}))
    assert r["dropped_by_this_reading"] == ["c5-f0f3", "c3-random-n2k-20k"]  # 1.5, 1.25, then 1.0 exactly: stop


def test_no_run_last_block_is_left():
    with pytest.raises(mp.Refused, match="no run-last block is left"):
        mp.apply_rule("before-d2", states(f0f3_draws_8_9="finished"), {"d2", "k300"}, projector(0.5, SHARE))


def test_the_run_last_and_conditional_blocks_are_classified(env):
    make_loop(env["raw"], "r", disc="D2", n=2000)
    make_loop(env["raw"], "r", kind="c5", arm="F0", mix="default")
    make_loop(env["raw"], "r", kind="c3-random", n=20000)
    make_loop(env["raw"], "r", K=300, n=2000, draw=1)
    make_loop(env["raw"], "r", arm="F3", draw=9)
    inv = mp.inventory(mp.read_loops(env["raw"], ["r"], set()))
    assert {b: len(v) for b, v in inv.by_block.items() if v} == {"d2": 1, "c5-f0f3": 1, "c3-random-n2k-20k": 1,
                                                                  "k300": 1, "f0f3-draws-8-9": 1}
    make_loop(env["raw"], "bad", K=300, draw=5)  # K = 300 runs on main draws 0-1 only
    with pytest.raises(mp.Refused, match="matches 0 pinned blocks"):
        mp.inventory(mp.read_loops(env["raw"], ["bad"], set()))
    make_loop(env["raw"], "glm", model="zai-org/GLM-5.3")
    with pytest.raises(mp.Refused, match="gpt-6-luna"):
        mp.inventory(mp.read_loops(env["raw"], ["glm"], set()))
    make_loop(env["raw"], "fct", fctk=True)
    with pytest.raises(mp.Refused, match="failures_count_toward_K"):
        mp.read_loops(env["raw"], ["fct"], set())


def test_the_stand_ins_and_their_scale():
    rr = {("c5", "F1", 200): mp.Rate(10, 8, 60.0, 0.0), ("llm", "F0", 200): mp.Rate(10, 9, 250.0, 0.0),
          ("llm", "F1", 200): mp.Rate(10, 9, 100.0, 0.0), ("c3-tpe", "F1", 2000): mp.Rate(4, 4, 40.0, 0.0)}
    r, src = mp.rate_for(("c5", "F0", 200), rr)
    assert (r.per_attempt, r.valid_share, src) == (pytest.approx(15.0), 0.8, "c5/F1/200 x llm/F0/200 / llm/F1/200")
    r, src = mp.rate_for(("c5", "F3", 200), rr)
    assert (r.per_attempt, src) == (6.0, "c5/F1/200")
    assert mp.rate_for(("c3-random", "F1", 2000), rr) == (None, None)  # its scale keys are not measured yet
    rr[("c3-random", "F1", 200)] = mp.Rate(5, 5, 10.0, 0.0)
    rr[("c3-tpe", "F1", 200)] = mp.Rate(5, 5, 20.0, 0.0)
    r, src = mp.rate_for(("c3-random", "F1", 2000), rr)
    assert (r.per_attempt, r.valid_share, src) == (pytest.approx(5.0), 1.0,
                                                    "c3-tpe/F1/2000 x c3-random/F1/200 / c3-tpe/F1/200")
    rr[("c3-random", "F1", 2000)] = mp.Rate(2, 2, 2.0, 0.0)  # its own attempts win once M2 has them
    assert mp.rate_for(("c3-random", "F1", 2000), rr)[1] == "c3-random/F1/2000"
    del rr[("llm", "F0", 200)]
    assert mp.rate_for(("c5", "F0", 200), rr) == (None, None)  # no scale, no rate: the projection is incomplete


def test_every_m2_run_is_read(env):
    one_per_key(env["raw"])
    make_loop(env["raw"], "m2-more", kind="c3-random", n=2000)
    make_loop(env["raw"], "pilot-x", namespace="pilot")  # a pilot run is not M2's
    assert mp.main_loop_runs(env["raw"]) == ["m2-grid", "m2-more"]
    with pytest.raises(mp.Refused, match=r"missing \['m2-more'\]"):
        run_main(env, "--progress", "--loop-run", "m2-grid", now=T0)
    with pytest.raises(mp.Refused, match=r"not M2 runs, or set aside, \['pilot-x'\]"):
        run_main(env, "--progress", "--loop-run", "m2-grid", "--loop-run", "m2-more", "--loop-run", "pilot-x", now=T0)
    make_gate(env["raw"], "occ", "occam", "h285", planned=5, describe=0, units=1, cpu=1.0)
    make_gate(env["raw"], "other", "occam", "h285", planned=5, describe=0, units=1, cpu=1.0, sources=("pilot-x",))
    assert mp.m2_gate_runs(env["raw"], ["m2-grid", "m2-more"]) == ["occ"]
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)  # found by itself
    s, _, _ = read_out(env, "m2-progress-t")
    assert s["inputs"]["loop_runs"] == ["m2-grid", "m2-more"] and s["inputs"]["gate_runs"] == ["occ"]
    assert s["states"]["c3-random-n2k-20k"] == "started"


def test_a_stale_gate_plan_stops_the_reading(env):
    one_per_key(env["raw"])
    done = [loop_id("pool-000", 0, n, "F1", "D1", 100, "luna") for n in mp.N_ALL]
    make_gate(env["raw"], "occ", "occam", "h285", planned=50, describe=0, units=10, cpu=30.0, covered=1,
              sample_loops=done)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["launch"] is None and s["rule"]["dropped_by_this_reading"] == []
    assert any("incomplete" in f and "a session of it plans" in f for f in s["stop_and_ask"])


def test_a_run_last_block_launched_without_its_reading_stops_and_asks(env):
    one_per_key(env["raw"])
    make_loop(env["raw"], "m2-late", arm="F3", draw=9)
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-t", now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    assert any("f0f3-draws-8-9 has loops but no earlier reading" in f for f in s["stop_and_ask"])


def test_launch_is_held_while_anything_is_open(env, monkeypatch):
    monkeypatch.setattr(mp, "git_info", lambda: {"git_commit": "abc", "git_dirty_tracked": False,
                                                 "git_untracked_code": False})
    run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b", now=T0 - timedelta(days=2))
    one_per_key(env["raw"], occam=True)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-ok", now=T0)
    s, md, _ = read_out(env, "m2-progress-ok")
    assert s["stop_and_ask"] == [] and s["act"] == {"launch_now": True, "held_by_stop_and_ask": False}
    assert "Not yet" not in md
    make_loop(env["raw"], "m2-off", kind="c5", mix="local", factor=0.303)  # a loop off the grid's factor
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-held", now=T0)
    s, md, _ = read_out(env, "m2-progress-held")
    assert s["rule"]["launch"] is True and s["act"] == {"launch_now": False, "held_by_stop_and_ask": True}
    assert any("factor other than the grid's 0.292" in f for f in s["stop_and_ask"])
    assert "**Not yet:** the stop-and-ask items below come first." in md


# ------------------------------------------------------- the researcher's approval of 2026-10-19 (readings 3-14)
def test_1a_the_controls_end_of_loop_checks_are_counted(env):
    make_loop(env["raw"], "r", kind="c2", check_sec=40.0)  # done and checked: its check sets the rate
    make_loop(env["raw"], "r", kind="c2", inst="pool-001", check_status="pending")  # done, its check still to run
    make_loop(env["raw"], "r", kind="c2", inst="pool-002", done=None, attempts=5, valid=5)  # in progress
    loops = mp.read_loops(env["raw"], ["r"], set())
    assert loops[0].check == {"status": "complete", "slot_seconds": pytest.approx(40.0)}  # timing fields only
    inv = mp.inventory(loops)
    (c,) = [c for c in mp.block_work(mp.BLOCK["c2"], inv, mp.rates(loops)) if c["n"] == 200]
    # 117 not started + 1 in progress + 1 done with its check pending, each at 40 s per check
    assert (c["checks_left"], c["slot_seconds_per_check"], c["check_rate_from"]) == (119, pytest.approx(40.0),
                                                                                  "c2/F1/200")
    assert c["check_slot_hours"] == pytest.approx(119 * 40 / 3600)
    assert c["slot_hours"] == pytest.approx(c["attempt_slot_hours"] + c["check_slot_hours"])
    (c,) = [c for c in mp.block_work(mp.BLOCK["c2"], inv, mp.rates(loops)) if c["n"] == 2000]
    assert c["missing"] == ["attempts", "checks"] and c["slot_hours"] is None  # nothing measured at n = 2,000
    assert mp.block_work(mp.BLOCK["f1-grid"], inv, mp.rates(loops))[0]["checks_left"] == 0  # luna has no check


def test_1a_an_unmeasured_check_rate_leaves_the_projection_incomplete(env):
    one_per_key(env["raw"], occam=True, check_status=None)  # no control loop has a check record
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["launch"] is None
    assert "no complete M2 sandbox check yet at c2/F1/200" in md
    assert "the controls' end-of-loop sandbox checks" not in md  # no longer "left out"


def test_1b_c3_random_takes_c3_tpe_times_m2_s_own_ratio(env):
    one_per_key(env["raw"], cpu_of=cpu_of, check_of=check_of, occam=True)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    c = {c["n"]: c for c in s["projection"]["parts"]["c3-random-n2k-20k"]}
    for n in (2000, 20000):
        assert c[n]["slot_seconds_per_attempt"] == pytest.approx(
            cpu_of("c3-tpe", "F1", n) * cpu_of("c3-random", "F1", 200) / cpu_of("c3-tpe", "F1", 200))
        assert c[n]["check_rate_from"] == f"c3-tpe/F1/{n} x c3-random/F1/200 / c3-tpe/F1/200"  # P1
        assert c[n]["slot_seconds_per_check"] == pytest.approx(
            check_of("c3-tpe", "F1", n) * check_of("c3-random", "F1", 200) / check_of("c3-tpe", "F1", 200))


def test_5_a_finished_grid_loop_no_occam_run_reads_leaves_it_incomplete(env):
    one_per_key(env["raw"])  # no Occam run at all
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["launch"] is None
    assert any("no Occam run takes as a source: m2-grid" in f for f in s["stop_and_ask"])


def test_7b_the_conditional_items_are_held_until_the_reading_before_k300(env):
    one_per_key(env["raw"], occam=True)
    env["decisions"].write_text("m2-progress-89 m2-progress-d2\n", encoding="utf-8")
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)
    for name, reading in (("m2-progress-89", "before-f0f3-draws-8-9"), ("m2-progress-d2", "before-d2")):
        prev = env["out"] / name
        prev.mkdir(parents=True)
        prev.joinpath("reading.json").write_text(json.dumps({
            "run_id": name, "reading": reading, "generated_utc": T0.isoformat(),
            "rule": {"dropped_by_this_reading": [], "launch": True}, "act": {"launch_now": True}}), encoding="utf-8")
    make_loop(env["raw"], "m2-late", disc="D2", n=2000)
    run_main(env, "--reading", "before-k300", "--run-id", "m2-progress-k", now=T0)
    s, md, _ = read_out(env, "m2-progress-k")
    assert s["held_until_k300"] == {"c5-f0f3": "not dropped: launches with K = 300",
                                    "c3-random-n2k-20k": "not dropped: launches with K = 300"}
    assert "`c5-f0f3` (held until this reading, the researcher's decision of 2026-10-19): not dropped: launches " \
           "with K = 300." in md
    assert not any("before the reading before K = 300" in f for f in s["stop_and_ask"])


def test_7b_a_held_item_with_loops_before_that_reading_stops_and_asks(env):
    one_per_key(env["raw"], occam=True)
    make_loop(env["raw"], "m2-grid-c5", kind="c5", arm="F3", mix="default")
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=T0)
    s, md, _ = read_out(env, "m2-progress-t")
    assert any("c5-f0f3 has loops before the reading before K = 300" in f for f in s["stop_and_ask"])
    assert "stay held until the reading before K = 300" in md


def earlier_reading(env, name, reading, launch=True, launch_now=True, dropped=()):
    prev = env["out"] / name
    prev.mkdir(parents=True)
    prev.joinpath("reading.json").write_text(json.dumps({
        "run_id": name, "reading": reading, "generated_utc": T0.isoformat(),
        "rule": {"dropped_by_this_reading": list(dropped), "launch": launch}, "act": {"launch_now": launch_now}}),
        encoding="utf-8")


def k300_ready(env):
    """The grid with draws 8-9 and D2 launched after their readings, so the next reading is before K = 300."""
    one_per_key(env["raw"], occam=True)
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)
    make_loop(env["raw"], "m2-late", disc="D2", n=2000)
    earlier_reading(env, "m2-progress-89", "before-f0f3-draws-8-9")
    earlier_reading(env, "m2-progress-d2", "before-d2")


def test_7b_at_the_k300_reading_each_held_item_s_branch(env):
    assert mp.HELD_UNTIL_K300 == mp.DROP_ORDER[:2]  # the rule drops them before K = 300 itself
    k300_ready(env)
    earlier_reading(env, "m2-progress-old", "before-d2", dropped=["c5-f0f3"])
    env["decisions"].write_text("m2-progress-old\n", encoding="utf-8")
    run_main(env, "--reading", "before-k300", "--run-id", "m2-progress-k", now=T0)
    s, _, _ = read_out(env, "m2-progress-k")
    assert s["held_until_k300"] == {"c5-f0f3": "dropped earlier, does not launch",
                                    "c3-random-n2k-20k": "not dropped: launches with K = 300"}


def test_7b_an_incomplete_k300_reading_launches_neither_and_does_not_release_them(env):
    k300_ready(env)
    make_loop(env["raw"], "m2-new", inst="pool-001")  # a finished grid loop no Occam run reads: incomplete
    run_main(env, "--reading", "before-k300", "--run-id", "m2-progress-k1", now=T0)
    s, _, _ = read_out(env, "m2-progress-k1")
    assert s["rule"]["launch"] is None
    assert all(v.startswith("the rule was not applied") for v in s["held_until_k300"].values())
    # a held item started after that incomplete reading: the next reading before K = 300 still stops and asks
    make_loop(env["raw"], "m2-c5", kind="c5", arm="F0", mix="default")
    occam_on(env["raw"], ("m2-grid", "m2-new"), name="occ-all")
    run_main(env, "--reading", "before-k300", "--run-id", "m2-progress-k2", now=T0)
    s, _, _ = read_out(env, "m2-progress-k2")
    assert any("c5-f0f3 has loops before the reading before K = 300" in f for f in s["stop_and_ask"])
    assert s["act"]["launch_now"] is False
    assert s["held_until_k300"]["c5-f0f3"] == "has loops already (started), held items should not"


def test_7b_held_items_the_k300_reading_drops_do_not_launch(env):
    k300_ready(env)
    run_main(env, "--reading", "before-k300", "--run-id", "m2-progress-k",
             now=datetime(2026, 11, 2, 1, tzinfo=timezone.utc))  # past the window: every item left is dropped
    s, md, _ = read_out(env, "m2-progress-k")
    assert s["rule"]["dropped_by_this_reading"] == ["c5-f0f3", "c3-random-n2k-20k", "k300"]
    assert s["held_until_k300"] == {i: "dropped by this reading, does not launch" for i in mp.HELD_UNTIL_K300}
    assert "**So: `k300` is dropped and does not launch.**\n" in md


def test_1a_check_seconds_derive_the_host_predict_from_its_rate():
    e = {"sandbox_train_seconds": 3.0, "sandbox_predict_seconds": 10.0, "sandbox_predict_us_per_row": 2.0,
         "host_refit_fit_seconds": 4.0, "host_refit_predict_us_per_row": 5.0}
    assert mp.check_seconds(e) == pytest.approx(3.0 + 10.0 + 4.0 + 5.0 * 10.0 / 2.0)  # the host predicts 25 s
    assert mp.check_seconds({}) == 0.0


def test_1a_the_check_fields_are_controls_sandbox_check_s():
    from controls import sandbox_check
    assert mp.CHECK_DONE == sandbox_check.DONE_STATUSES
    src = (REPO / "controls" / "sandbox_check.py").read_text(encoding="utf-8")
    for f in mp.CHECK_ENTRY_FIELDS:  # every timing field the cost reads is one the check writes
        assert f"{f}=" in src or f'"{f}"' in src, f


def test_1a_a_skipped_check_is_done_and_sets_no_rate(env):
    make_loop(env["raw"], "r", kind="c2", check_status="skipped")
    loops = mp.read_loops(env["raw"], ["r"], set())
    assert loops[0].check_done and mp.check_rates(loops) == {}
    (c,) = [c for c in mp.block_work(mp.BLOCK["c2"], mp.inventory(loops), mp.rates(loops)) if c["n"] == 200]
    assert c["checks_left"] == 119  # the 119 loops not started, not the skipped one


def test_p1_the_checks_stand_ins_and_the_c3_check_scale():
    cr = {("c5", "F1", 200): (4, 60.0), ("c3-tpe", "F1", 2000): (2, 100.0)}
    assert mp.check_rate_for(("c5", "F0", 200), cr) == (pytest.approx(15.0), "c5/F1/200")  # unscaled
    assert mp.check_rate_for(("c5", "F3", 200), cr) == (pytest.approx(15.0), "c5/F1/200")
    assert mp.check_rate_for(("c3-random", "F1", 2000), cr) == (None, None)  # incomplete until both are measured
    cr[("c3-random", "F1", 200)] = (3, 30.0)  # 10 s per check
    assert mp.check_rate_for(("c3-random", "F1", 2000), cr) == (None, None)  # C3-TPE at n = 200 still missing
    cr[("c3-tpe", "F1", 200)] = (5, 100.0)  # 20 s per check
    assert mp.check_rate_for(("c3-random", "F1", 2000), cr) == (
        pytest.approx(50.0 * 10.0 / 20.0), "c3-tpe/F1/2000 x c3-random/F1/200 / c3-tpe/F1/200")
    cr[("c3-random", "F1", 2000)] = (1, 7.0)  # its own checks win once M2 has them
    assert mp.check_rate_for(("c3-random", "F1", 2000), cr) == (pytest.approx(7.0), "c3-random/F1/2000")


def test_p3_a_reading_s_drops_count_as_recorded_only_when_named_as_a_whole_token(env, capsys):
    one_per_key(env["raw"])
    earlier_reading(env, "m2-progress-dd", "before-f0f3-draws-8-9", dropped=["c5-f0f3"])
    env["decisions"].write_text("the drops of m2-progress-dd-rerun are recorded\n", encoding="utf-8")
    run_main(env, "--progress", now=T0)  # the id appears only inside a longer token
    out = json.loads(capsys.readouterr().out)
    assert any("m2-progress-dd dropped c5-f0f3 and results/decisions.md does not name it" in f
               for f in out["stop_and_ask"])
    env["decisions"].write_text("the drops of m2-progress-dd are recorded.\n", encoding="utf-8")
    run_main(env, "--progress", now=T0)
    out = json.loads(capsys.readouterr().out)
    assert not any("does not name it" in f for f in out["stop_and_ask"])


def test_p3_a_held_launch_is_released_only_by_a_whole_token(env):
    one_per_key(env["raw"], occam=True)
    make_loop(env["raw"], "m2-late", arm="F0", draw=8)
    earlier_reading(env, "m2-progress-89", "before-f0f3-draws-8-9", launch_now=False)  # held, then launched
    env["decisions"].write_text("the hold of m2-progress-89x was answered\n", encoding="utf-8")
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-a", now=T0)
    s, _, _ = read_out(env, "m2-progress-a")
    assert any("f0f3-draws-8-9 has loops but no earlier reading" in f for f in s["stop_and_ask"])
    env["decisions"].write_text("the hold of m2-progress-89 was answered: launch\n", encoding="utf-8")
    run_main(env, "--reading", "before-d2", "--run-id", "m2-progress-b", now=T0)
    s, _, _ = read_out(env, "m2-progress-b")
    assert not any("f0f3-draws-8-9 has loops but no earlier reading" in f for f in s["stop_and_ask"])


def test_p3_the_held_items_are_released_only_by_a_whole_token(env):
    k300_ready(env)
    earlier_reading(env, "m2-progress-k1", "before-k300", launch_now=False)  # said launch, held
    make_loop(env["raw"], "m2-c5", kind="c5", arm="F0", mix="default")  # a held item started after it
    make_loop(env["raw"], "m2-k300", K=300)  # and K = 300 itself
    env["decisions"].write_text("m2-progress-89 m2-progress-d2; the hold of m2-progress-k1x was answered\n",
                                encoding="utf-8")
    s = mp.flags_for(  # the flags a later deciding reading would raise (K = 300 has started: none is left to take)
        {"stop_and_ask": [], "dropped_before": [], "deciding": True},
        mp.Projection(0.5, 1.0, 2.0, [], {}, {"multiple": None, "incomplete": []}, {}),
        mp.read_readings(env["out"]), env["decisions"].read_text(encoding="utf-8"),
        {"git_dirty_tracked": False, "git_untracked_code": False},
        mp.inventory(mp.read_loops(env["raw"], mp.main_loop_runs(env["raw"]), set())), 1, mp.SECTION_97_SHA256)
    assert any("c5-f0f3 has loops before the reading before K = 300" in f for f in s)
    env["decisions"].write_text("m2-progress-89 m2-progress-d2; the hold of m2-progress-k1 was answered\n",
                                encoding="utf-8")
    s = mp.flags_for(
        {"stop_and_ask": [], "dropped_before": [], "deciding": True},
        mp.Projection(0.5, 1.0, 2.0, [], {}, {"multiple": None, "incomplete": []}, {}),
        mp.read_readings(env["out"]), env["decisions"].read_text(encoding="utf-8"),
        {"git_dirty_tracked": False, "git_untracked_code": False},
        mp.inventory(mp.read_loops(env["raw"], mp.main_loop_runs(env["raw"]), set())), 1, mp.SECTION_97_SHA256)
    assert not any("before the reading before K = 300" in f for f in s)


def test_meta_records_the_stand_ins_with_their_scales(env):
    run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b", now=T0)
    _, _, meta = read_out(env, "m2-progress-b")
    assert meta["rule"]["check_fallback"] == {
        "c5/F0/200": "c5/F1/200", "c5/F3/200": "c5/F1/200",
        "c3-random/F1/2000": "c3-tpe/F1/2000 x c3-random/F1/200 / c3-tpe/F1/200",
        "c3-random/F1/20000": "c3-tpe/F1/20000 x c3-random/F1/200 / c3-tpe/F1/200"}
    assert meta["rule"]["rate_fallback"]["c5/F0/200"] == "c5/F1/200 x llm/F0/200 / llm/F1/200"
    assert meta["rule"]["held_until_k300"] == ["c5-f0f3", "c3-random-n2k-20k"]


def test_names_takes_a_full_stop_as_the_end_of_a_token():
    assert mp.names("We set aside m2-smoke.", "m2-smoke")
    assert mp.names("abandoned: m2-x/main-a-d0.\n", "m2-x/main-a-d0")
    assert not mp.names("m2-smoke.2 is another run", "m2-smoke")
    assert not mp.names("m2-smoke-2", "m2-smoke") and not mp.names("xm2-smoke", "m2-smoke")
    assert mp.names_set_aside("We set aside m2-smoke.", "m2-smoke")
    assert not mp.names_set_aside("m2-smoke\nset aside", "m2-smoke")  # the same line


def test_the_summary_lists_set_aside_runs_replacements_and_check_only_cells(env):
    one_per_key(env["raw"], occam=True)
    make_loop(env["raw"], "m2-x", kind="c3-random", inst="pool-001", check_status="pending")  # done, check left
    for i in range(2, 120):  # the rest of C3-random at n = 200, all done and checked
        make_loop(env["raw"], "m2-x", kind="c3-random", inst=f"pool-{i:03d}")
    old = make_loop(env["raw"], "m2-x", inst="pool-001", done=False, attempts=30, valid=20)
    repl = f"m2-y/{old.split('/', 1)[1]}"
    make_loop(env["raw"], "m2-smoke", kind="c2", n=2000, inst="pool-009")
    env["decisions"].write_text(f"abandoned {old}; replacement {repl}\nm2-smoke is set aside\n", encoding="utf-8")
    occam_on(env["raw"], ("m2-grid", "m2-x"), name="occ-x")
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--abandoned", old,
             "--replacement", repl, "--set-aside", "m2-smoke", now=T0)
    _, md, _ = read_out(env, "m2-progress-t")
    assert "Set aside (each named with \"set aside\" in results/decisions.md): m2-smoke; gate runs removed with " \
           "them: none." in md
    assert f"Replacements: {repl} (not started yet: {old.split('/', 1)[1]})." in md
    assert "| `c3-random-n200` | F1 | 200 | 0 | 0 | " in md  # no loop left, one check left: still shown


def test_9_abandoned_and_replacement_loops_come_only_from_a_decisions_entry(env):
    one_per_key(env["raw"], occam=True)
    old = make_loop(env["raw"], "m2-x", inst="pool-001", done=False, attempts=30, valid=20)
    repl = f"m2-y/{old.split('/', 1)[1]}"
    env["decisions"].write_text(f"abandoned: {old}x (a different token)\n", encoding="utf-8")
    with pytest.raises(mp.Refused, match="--abandoned .*does not name them as a whole token"):
        run_main(env, "--progress", "--abandoned", old, now=T0)
    env["decisions"].write_text(f"abandoned: `{old}`\n", encoding="utf-8")
    with pytest.raises(mp.Refused, match="--replacement .*does not name them"):
        run_main(env, "--progress", "--abandoned", old, "--replacement", repl, now=T0)
    env["decisions"].write_text(f"abandoned: `{old}`; its approved replacement: {repl}\n", encoding="utf-8")
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--abandoned", old,
             "--replacement", repl, now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    assert s["inputs"]["replacements_not_started"] == [old.split("/", 1)[1]]
    (c,) = [c for c in s["projection"]["parts"]["f1-grid"] if c["n"] == 200]
    assert c["not_started"] == 119  # 120 cells less the grid's done loop, the abandoned cell one loop still to run


def test_9_a_pending_replacement_keeps_its_block_unfinished(env):
    for i in range(24):  # all of the C5 mixes' cells, one abandoned
        make_loop(env["raw"], "r", kind="c5", mix=("local", "global")[i % 2], inst=f"pool-{i // 2:03d}")
    lid = loop_id("pool-000", 0, 200, "F1", "D1", 100, "c5-local")
    loops = mp.read_loops(env["raw"], ["r"], {f"r/{lid}"})
    assert mp.inventory(loops).state(mp.BLOCK["c5-mixes"]) == "finished"  # abandoned with no replacement
    inv = mp.inventory(loops, {f"r2/{lid}"})
    assert inv.state(mp.BLOCK["c5-mixes"]) == "started" and inv.unstarted(mp.BLOCK["c5-mixes"], "F1", 200) == 1
    with pytest.raises(mp.Refused, match="new run id"):
        mp.inventory(loops, {f"r/{lid}"})
    with pytest.raises(mp.Refused, match="no abandoned loop"):
        mp.inventory(loops, {"r2/main-nope"})


def test_10_set_aside_needs_the_whole_run_id_and_the_words_set_aside(env):
    one_per_key(env["raw"], occam=True)
    make_loop(env["raw"], "m2-smoke", kind="c3-random", n=2000)  # a smoke run holding a droppable item's loop
    make_gate(env["raw"], "occ-smoke", "occam", "h285", planned=0, describe=0, units=0, cpu=0.0,
              sources=("m2-smoke",))
    env["decisions"].write_text("m2-smoke was a smoke run\nset aside: m2-smoke-2\n", encoding="utf-8")
    with pytest.raises(mp.Refused, match="no line of results/decisions.md names"):
        run_main(env, "--progress", "--set-aside", "m2-smoke", now=T0)
    env["decisions"].write_text("m2-smoke is set aside: a smoke run left in the main namespace\n", encoding="utf-8")
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", "--set-aside", "m2-smoke",
             now=T0)
    s, _, _ = read_out(env, "m2-progress-t")
    sa = s["inputs"]["set_aside"]
    assert sa == {"runs": ["m2-smoke"], "gate_runs_removed_with_them": ["occ-smoke"],
                  "droppable_items_held": {"m2-smoke": ["c3-random-n2k-20k"]}}
    assert s["inputs"]["gate_runs"] == ["occ-m2"]
    assert any("set-aside run m2-smoke holds loops of c3-random-n2k-20k" in f for f in s["stop_and_ask"])


def test_12_a_reading_that_drops_holds_its_launch_until_named(env):
    one_per_key(env["raw"], cpu_of=cpu_of, check_of=check_of, occam=True, attempts=20, valid=16)
    need = expected_by_cell()
    total = sum(need.values())
    now = now_for_capacity(total - need["c5-f0f3"] / 2)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t", now=now)
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["dropped_by_this_reading"] == ["c5-f0f3"] and s["rule"]["launch"] is True
    assert any("the launch waits until results/decisions.md names this reading, m2-progress-t" in f
               for f in s["stop_and_ask"])
    assert s["act"] == {"launch_now": False, "held_by_stop_and_ask": True}
    assert "**So: launch `f0f3-draws-8-9`.** **Not yet:**" in md


def test_12_progress_prints_the_flags_that_need_no_projection(env, capsys):
    one_per_key(env["raw"])
    prev = env["out"] / "m2-progress-old"
    prev.mkdir(parents=True)
    prev.joinpath("reading.json").write_text(json.dumps({
        "run_id": "m2-progress-old", "reading": "before-f0f3-draws-8-9", "generated_utc": T0.isoformat(),
        "rule": {"dropped_by_this_reading": ["c5-f0f3"], "launch": True}}), encoding="utf-8")
    make_loop(env["raw"], "m2-c5", kind="c5", arm="F0", mix="default")
    run_main(env, "--progress", now=T0)
    out = json.loads(capsys.readouterr().out)
    assert out["dropped"] == ["c5-f0f3"]
    assert any("m2-progress-old dropped c5-f0f3 and results/decisions.md does not name it" in f
               for f in out["stop_and_ask"])
    assert any("c5-f0f3 was dropped and has loops" in f for f in out["stop_and_ask"])
    assert "multiple" not in json.dumps(out)


def test_14_a_reading_writes_only_to_the_default_output_root(env):
    with pytest.raises(mp.Refused, match="--reading writes to results/m2-progress only"):
        mp.main(["--reading", "baseline", "--run-id", "m2-progress-x", "--raw-root", str(env["raw"]),
                 "--out-root", str(env["out"])])
    assert not env["out"].exists()


def test_11_13_wording_a_dropped_block_is_not_held_and_500_is_m2_s_part(env):
    one_per_key(env["raw"], occam=True)
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-t",
             now=datetime(2026, 11, 2, 1, tzinfo=timezone.utc))  # past the window: everything is dropped
    s, md, _ = read_out(env, "m2-progress-t")
    assert s["rule"]["launch"] is False
    assert "**So: `f0f3-draws-8-9` is dropped and does not launch.**\n" in md  # no "Not yet" after it
    assert "M2's part only (it leaves out M3, the judge and the tagger, so it is not the K6 check)" in md
    env["costs"] = costs_csv(env["tmp"] / "big.csv", [("M1", 499.0)])
    env["out"] = env["tmp"] / "out2"  # a fresh output root: the first reading's drops would bind this one
    run_main(env, "--reading", "before-f0f3-draws-8-9", "--run-id", "m2-progress-u", "--approved-usd", "600",
             now=T0)
    s, _, _ = read_out(env, "m2-progress-u")
    assert any(f.startswith("M2's part only:") and "not the K6 check" in f for f in s["stop_and_ask"])


def test_now_is_refused_under_the_default_raw_or_output_root(env):
    with pytest.raises(mp.Refused, match="tests only"):
        mp.main(["--progress", "--now", T0.isoformat()])
    with pytest.raises(mp.Refused, match="tests only"):
        mp.main(["--progress", "--raw-root", str(env["raw"]), "--now", T0.isoformat()])


def test_the_script_hash_is_recorded_and_the_module_reads_no_score_module(env):
    run_main(env, "--reading", "baseline", "--run-id", "m2-progress-b", now=T0)
    _, _, meta = read_out(env, "m2-progress-b")
    src = (REPO / mp.SCRIPT).read_bytes()
    assert meta["scripts"][mp.SCRIPT] == hashlib.sha256(src).hexdigest()
    text = src.decode("utf-8")
    for mod in ("gates.scores", "gates.evaluate", "analysis.loop_summary", "analysis.inference"):
        assert f"import {mod.split('.')[-1]}" not in text and f"from {mod}" not in text
