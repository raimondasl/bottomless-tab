"""analysis/replay_ops.py: the N100's replay gate runs as a committed operational record, on synthetic raw folders in
gates/replay.py's and gates/common.py's formats and the transfer receipt's.

Every field the script must not read (a session's edits, planned units and source machines, its token and host
details, a unit's first edit, failure detail, seeds, draw, code hash, losses and arrays, the manifest's rows, other
runs and folders) carries a marker value, and no marker may reach an output. The expected projection and the separate
line are recomputed here by their own arithmetic, with the per-loop rates read from the committed compute-g1 and
m2-scope files rather than taken from the script.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import m2_progress as mp
from analysis import replay_ops as ro

REPO = Path(__file__).resolve().parent.parent
MARK = "SENTINEL-OUTCOME"
MARK_INT = 987654
MARK_NUM = 987654.321
HOME_MARK = "HOMEUSERMARK"
T0 = datetime(2026, 10, 24, tzinfo=timezone.utc)
CLEAN = "missing 0, mismatched 0, extra 0"


def lid(pool: int, n: int, draw: int = 0) -> str:
    return f"main-pool-{pool:03d}-d{draw}-n{n}-F1-D1-K100-luna-flex"


# the shared sample in these tests: 4 pools x 3 n; placed: n = 200 and pools 0-1 at n = 2,000; held: n = 20,000
SAMPLE = [lid(p, n) for p in range(4) for n in (200, 2000, 20000)]
PLACED = [lid(p, 200) for p in range(4)] + [lid(p, 2000) for p in range(2)]
HELD = [lid(p, 20000) for p in range(4)]


# ------------------------------------------------------------------------------------------------------ fixtures
def session(i: int, *, planned: int, covered: int, finished: bool = True, exit_reason: str = "time limit",
            dirty: bool = False, prereg: str = mp.PREREG_VERSION, code: str = "c" * 64, profile: str = "n100") -> dict:
    """One session as GateRun.start and finish write it (gates/replay.py's session fields); every field the script
    must not read carries a marker."""
    start = T0 - timedelta(hours=10 - i)
    s = {"token": MARK, "git_commit": "ab" * 20, "git_dirty_tracked": dirty, "git_untracked_code": False,
         "prereg_sha256": prereg, "code_sha256": code, "approved_image": "sha256:" + "e" * 64,
         "settings_sha256": "5" * 64, "edits": MARK_INT, "units": planned,
         "loop_sample_status": {"sampled": len(SAMPLE), "done": covered, "not_done": [MARK, MARK],
                                "not_started": [MARK]},
         "machine_check": {"profile": profile, "time_factor": MARK_NUM, "slots": MARK_INT, "provisional": MARK,
                           "declared": MARK, "declared_from": MARK, "hardware": {"processor": MARK}},
         "source_machines": {MARK: MARK_INT}, "workers": 3, "evaluator": MARK, "image_id": MARK,
         "redteam": {"redteam_run_id": "redteam-20261020-loops", "redteam_hash": MARK, "redteam_git_commit": MARK,
                     "redteam_machine": MARK},
         "started_utc": start.isoformat(), "pid": MARK_INT, "created": MARK}
    if finished:
        s.update(exit_reason=exit_reason, finished_utc=(start + timedelta(minutes=25)).isoformat(),
                 done_before=MARK_INT, done=MARK_INT, failed_units=MARK_INT, todo=MARK_INT, streams_released=4)
    return s


def unit(i: int, gate: str, *, status: str = "ok", cpu: float = 60.0, kind: str | None = None,
         src: str = "h285") -> dict:
    """One finished unit as gates/replay.py's run_unit writes it; every field outside the whitelist is marked."""
    stage = None if status == "ok" else ("cv" if gate == "train-cv" else "train")
    seconds = {"cv": cpu} if gate == "train-cv" else {"fit": cpu / 4, "predict": cpu * 3 / 4}
    return {"unit": f"{MARK}-{i:05d}", "gate": gate, "namespace": MARK, "instance_id": MARK, "draw": MARK_INT,
            "executed_sha256": MARK, "op": MARK, "seed": MARK_INT, "seed_index": MARK_INT, "stage": MARK,
            "m": MARK_INT, "slot_wait_seconds": MARK_NUM, "first_edit": MARK, "first_side": MARK,
            "source_machine": src, "source_time_factor": MARK_NUM, "machine": "n100",
            "machine_time_factor": MARK_NUM, "rescaled": MARK, "limits_used": {"limits": MARK, "id": MARK},
            "status": status, "failure_stage": stage, "failure_kind": kind, "failure_detail": MARK,
            "seconds": {**seconds, MARK: MARK_NUM}, "cpu_seconds": cpu, "launch_retries": MARK_INT,
            "predict_fraction": MARK_NUM, "arrays": MARK, "utc": MARK, "v_ll": MARK_NUM, "cv_oof_ll": MARK_NUM}


def make_run(raw: Path, run_id: str, gate: str, *, planned: int, units: list[dict], covered: int = len(PLACED),
             sessions: list[dict] | None = None, machine: str = "n100", sample=SAMPLE) -> Path:
    d = raw / "gates" / run_id
    (d / "arrays").mkdir(parents=True)
    sessions = sessions or [{**session(1, planned=planned, covered=covered), "units": MARK_INT},
                            session(2, planned=planned, covered=covered)]
    meta = {"experiment": f"gate-{gate}", "gate": gate, "run_id": run_id,
            "params": {"gate": gate, "settings": {"k": 3, "x": MARK, "loop_sample_seed": MARK},
                       "source_runs": ["m2-f1-grid"], "timing_sample": None,
                       "source_root": f"C:\\Users\\{HOME_MARK}\\bottomless\\results\\raw\\loops",
                       "loop_sample": {"seed": MARK, "design_sha256": [MARK], "grid_loops": MARK_INT,
                                       "loops": list(sample)},
                       "machine": {"profile": machine, "time_factor": MARK_NUM}, "key_fingerprint": MARK,
                       "draw_cache_hash": MARK, "evaluator": MARK, "image_id": MARK},
            "sessions": sessions}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "units.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units), encoding="utf-8")
    (d / "status.json").write_text(json.dumps({
        "run_id": run_id, "gate": gate, "state": "paused", "done_before": MARK_INT, "done": MARK_INT,
        "failed_units": MARK_INT, "todo": MARK_INT, "pid": MARK_INT, "created": MARK,
        "updated_utc": (T0 - timedelta(hours=7)).isoformat()}), encoding="utf-8")
    for name in ("events.jsonl", "decisions.jsonl", "results.jsonl", "run.lock", "decisions.meta.json"):
        (d / name).write_text("{{{ " + MARK + "\n", encoding="utf-8")  # unreadable: the script must not open them
    (d / "arrays" / "x.npz").write_bytes(MARK.encode())
    return d


def make_batch(raw: Path, batch: str, placed, held, *, check: str = CLEAN, entries: int = 3, released=None,
               bom: bool = False, rows: int | None = None, override: dict | None = None) -> Path:
    d = raw / "transfer" / f"m2-f1-grid-{batch}"
    d.mkdir(parents=True)
    rec = {"batch": batch, "tar_sha256": "A1" * 32, "manifest_sha256": "B2" * 32, "entries": entries,
           "bytes": 12_345, "placed": placed, "held": held, "check": check, "ref": "main@8faae6d",
           "utc": "2026-10-23T22:40:00+00:00"}
    for k, v in (override or {}).items():
        if v is ro.RECEIPT_KEYS:  # sentinel: drop the key
            rec.pop(k)
        else:
            rec[k] = v
    text = json.dumps(rec)
    (d / "receipt.json").write_bytes((b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8"))
    with (d / f"m2-f1-grid-{batch}.manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for i in range(entries if rows is None else rows):
            w.writerow([f"{MARK}/loops/{i}/train.py", MARK_INT, MARK])
    if released is not None:
        (d / "released.json").write_text(json.dumps({"released": released, "utc": "2026-10-25T01:00:00Z"}),
                                         encoding="utf-8")
    return d


def plant_unread(raw: Path) -> None:
    """Folders the script must not open: other gate runs and other transfers (each unreadable as JSON)."""
    for d in (raw / "gates" / "occ-m2", raw / "gates" / "m2-fresh-seed-old", raw / "transfer" / "raw-diag-20261007",
              raw / "transfer" / "m2-f1-grid-d99"):
        d.mkdir(parents=True)
        for name in ("meta.json", "receipt.json", "units.jsonl"):
            (d / name).write_text("{{{ " + MARK, encoding="utf-8")


FS_UNITS = ([unit(i, "fresh-seed") for i in range(36)]
            + [unit(36 + i, "fresh-seed", status="failed", kind="train_timeout", cpu=300.0) for i in range(3)]
            + [unit(39, "fresh-seed", status="failed", kind="train_error", cpu=12.0, src="n100")])
CV_UNITS = [unit(100 + i, "train-cv", cpu=120.0) for i in range(19)] + [
    unit(119, "train-cv", status="failed", kind="cv_timeout", cpu=1500.0)]


@pytest.fixture
def env(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    return {"raw": raw, "out": out}


def standard(env, *, fs_planned: int = 400, cv_planned: int = 150, covered: int = len(PLACED), batches=True) -> None:
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=fs_planned, units=FS_UNITS, covered=covered)
    make_run(env["raw"], "m2-train-cv", "train-cv", planned=cv_planned, units=CV_UNITS, covered=covered)
    if batches:
        make_batch(env["raw"], "d01", PLACED[:4], HELD[:2])
        make_batch(env["raw"], "d23", PLACED[4:], HELD[2:])
    plant_unread(env["raw"])


def run_main(env, *args, now: datetime = T0, full: bool = True) -> int:
    """A full reading by default (the records these tests check); ``full=False`` for an interim reading."""
    return ro.main(["--raw-root", str(env["raw"]), "--out-root", str(env["out"]), "--now", now.isoformat(), *args,
                    *(["--full"] if full else [])])


def read_out(env, run_id: str) -> tuple[dict, str]:
    d = env["out"] / run_id
    assert sorted(p.name for p in d.iterdir()) == ["meta.json", "summary.md"]
    return json.loads((d / "meta.json").read_text(encoding="utf-8")), (d / "summary.md").read_text(encoding="utf-8")


# ------------------------------------------------------------------------- the committed rates, read independently
def committed_rates() -> dict[str, float]:
    """Slot-hours per sampled loop from the committed files: compute_g1's gate-design hours over its replayed edits,
    times m2-scope's replay units for the 50% loop sample over the sample's loops."""
    g1 = json.loads((REPO / "results/compute-g1/g1-compute-20261014/meta.json").read_text(encoding="utf-8"))
    items = g1["gate_design"]["m2"]["nbal | full | N100"]["items"]
    counts = g1["gate_design"]["counts"]["nbal"]
    with (REPO / "results/m2-scope/m2-scope-20261015/options.csv").open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if (r["near_delta"], r["rule"], r["step"], r["share"], r["sampling"])
                   == ("plan", "full", "0", "0.5", "loops"))
    loops = json.loads((REPO / "results/loop-sample/m2-f1-grid-20261023/meta.json").read_text(encoding="utf-8"))
    units, n = float(row["replay_units"]), loops["sampled_loops"]
    return {g: items[f"m2-gate-{g}"] / counts[f"m2-gate-{g}"][0][1] * units / n for g in ("fresh-seed", "train-cv")}


def test_the_per_loop_rates_are_the_committed_ones():
    want = committed_rates()
    assert ro.RATE_PER_LOOP == pytest.approx(want, rel=1e-12)
    # 180 loops at both rates are m2-scope's N100 share: its multiple at compute_g1's measured utilisation
    g1 = json.loads((REPO / "results/compute-g1/g1-compute-20261014/meta.json").read_text(encoding="utf-8"))
    with (REPO / "results/m2-scope/m2-scope-20261015/options.csv").open(encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if (r["near_delta"], r["rule"], r["step"], r["share"], r["sampling"])
                   == ("plan", "full", "0", "0.5", "loops"))
    assert 180 * sum(want.values()) / 1008 / g1["utilisation"] == pytest.approx(float(row["split_steps_n100"]),
                                                                                rel=1e-12)
    assert 180 * sum(ro.RATE_PER_LOOP.values()) == pytest.approx(811.72, abs=0.01)


def test_the_frozen_constants_come_from_the_descoping_script():
    assert ro.mp is mp  # the projection is m2_progress's own code, not a copy
    assert (mp.SLOTS[mp.N100], mp.UTILISATION, mp.EXCEEDED_ABOVE) == (3, 0.952, 1.0)
    assert mp.WINDOW_END == datetime(2026, 11, 2, tzinfo=timezone.utc)


# ------------------------------------------------------------------------------------------------- the leak test
def keys(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from keys(v)
    elif isinstance(x, list):
        for v in x:
            yield from keys(v)


def test_no_marker_reaches_any_output(env, capsys):
    standard(env, fs_planned=73_519)  # a planned total that must never be written as such
    make_batch(env["raw"], "d45", [], None, released=[HELD[0]])
    make_run(env["raw"], "m2-replay-pilot-fresh-seed", "fresh-seed", planned=73_519, units=FS_UNITS[:5])
    assert run_main(env) == 0
    assert run_main(env, "--pilot") == 0
    printed = capsys.readouterr().out
    texts = [printed]
    for run_id in ("m2-fresh-seed", "m2-train-cv", "m2-replay-pilot-fresh-seed"):
        meta, summary = read_out(env, run_id)
        texts += [json.dumps(meta), summary]
        bad = {"first_edit", "first_side", "failure_detail", "edits", "source_machines", "token", "v_ll", "cv_oof_ll",
               "executed_sha256", "seed", "seed_index", "draw", "instance_id", "namespace", "limits_used", "arrays",
               "done_before", "todo", "failed_units", "planned", "pid", "created", "hardware", "key_fingerprint",
               "draw_cache_hash", "settings", "image_id", "evaluator", "extrapolated_units", "slot_wait_seconds",
               "launch_retries", "predict_fraction", "redteam_hash", "time_factor", "grid_loops", "design_sha256"}
        assert not bad & set(keys(meta)), bad & set(keys(meta))
        assert all(not {"entries", "bytes", "manifest_rows"} & set(b) for b in meta["transfer"]["batches"])
    for t in texts:
        t = re.sub(r"\b[0-9a-f]{40,64}\b|\d{4}-\d{2}-\d{2}T[\d:.]+", "", t)  # a digest or clock time may hold digits
        # a batch's own bytes (12,345 each) are written only as the total over the batches
        for m in (MARK, str(MARK_INT), f"{MARK_INT:,}", HOME_MARK, "73519", "73,519", "redteam_hash", "12345",
                  "12,345"):
            assert m not in t, m
    assert not (env["out"] / "m2-replay-pilot-train-cv").exists()


def test_each_record_is_cut_to_its_whitelist(env):
    standard(env)
    run = ro.read_run(env["raw"], "m2-fresh-seed", "fresh-seed")
    assert all(set(u) <= set(ro.UNIT_FIELDS) for u in run["units"])
    assert set(run["sessions"][0]) == {*ro.SESSION_FIELDS, "redteam_run_id", "machine_profile", "loop_sample"}
    assert run["sessions"][0]["loop_sample"] == {"sampled": 12, "done": 6, "not_done": 2, "not_started": 1}
    assert set(run["status"]) == set(ro.STATUS_FIELDS)
    assert run["source_root"] == "~\\bottomless\\results\\raw\\loops"
    for forbidden in ("edits", "units", "source_machines", "first_edit", "first_side", "failure_detail", "token"):
        assert forbidden not in ro.SESSION_FIELDS + ro.UNIT_FIELDS + ro.STATUS_FIELDS + ro.META_FIELDS


# ------------------------------------------------------------------------------------------------- the totals
def test_run_totals(env):
    standard(env)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    t = meta["totals"]
    assert (t["sessions"], t["sessions_finished"], t["exit_reasons"]) == (2, 2, {"time limit": 2})
    assert t["wall_hours"] == pytest.approx(50 / 60)
    assert (t["units_finished"], t["units_ok"], t["units_failed"]) == (40, 36, 4)
    assert t["failure_kinds"] == {"train/train_error": 1, "train/train_timeout": 3}
    cpu = 36 * 60 + 3 * 300 + 12
    assert t["slot_hours"] == pytest.approx(cpu / 3600)
    assert t["slot_seconds_per_unit"] == pytest.approx(cpu / 40)
    assert t["op_hours"]["fit"] == pytest.approx(cpu / 4 / 3600) and t["op_hours"]["cv"] == 0.0
    assert t["by_machines"] == [
        {"source_machine": "h285", "replay_machine": "n100", "units": 39, "failed": 3, "failed_share": 3 / 39},
        {"source_machine": "n100", "replay_machine": "n100", "units": 1, "failed": 1, "failed_share": 1.0}]
    assert meta["problems"] == [] and meta["stop_and_ask"] == []
    assert "| 40 | 36 | 4 |" in summary


def test_a_unit_recorded_twice_counts_once_and_a_torn_line_is_skipped(env):
    standard(env)
    p = env["raw"] / "gates" / "m2-fresh-seed" / "units.jsonl"
    p.write_text(p.read_text(encoding="utf-8") + json.dumps(FS_UNITS[0]) + "\n" + '{"unit": "torn', encoding="utf-8")
    run = ro.read_run(env["raw"], "m2-fresh-seed", "fresh-seed")
    assert len(run["units"]) == 40 and run["torn_last_line"] == 1


# ---------------------------------------------------------------------------------------------- the projection
def expected(fs_planned=400, cv_planned=150, now=T0):
    """The N100's projection by hand: queued units x the run's mean slot-seconds per finished unit, over 3 slots x
    the hours left to Nov 2 x 0.952; the separate line from the committed per-loop rates."""
    fs_mean = (36 * 60 + 3 * 300 + 12) / 40
    cv_mean = (19 * 120 + 1500) / 20
    need = ((fs_planned - 40) * fs_mean + (cv_planned - 20) * cv_mean) / 3600
    cap = 3 * (datetime(2026, 11, 2, tzinfo=timezone.utc) - now).total_seconds() / 3600 * 0.952
    rates = committed_rates()
    outside = (len(HELD) + 2) * (rates["fresh-seed"] + rates["train-cv"])  # held + not yet copied, each gate
    return need, cap, outside


def test_the_projection_is_the_frozen_definition(env):
    standard(env)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    p = meta["projection"]
    need, cap, outside = expected()
    assert p["need_slot_hours"] == pytest.approx(need) and p["capacity_slot_hours"] == pytest.approx(cap)
    assert p["multiple"] == pytest.approx(need / cap)
    assert [(g["run_id"], g["queued_holding_a_slot"], g["stale"]) for g in p["runs"]] == [
        ("m2-fresh-seed", 360, False), ("m2-train-cv", 130, False)]
    assert p["outside_slot_hours"] == pytest.approx(outside)
    assert p["multiple_with_outside"] == pytest.approx((need + outside) / cap)
    assert [(x["held_back"], x["not_yet_copied"]) for x in p["outside_plans"]] == [(4, 2), (4, 2)]
    assert p["outside_plans"][0]["held_back_by_n"] == {"20000": 4}
    assert p["outside_plans"][0]["not_yet_copied_by_n"] == {"2000": 2}
    assert meta["stop_and_ask"] == []
    assert read_out(env, "m2-train-cv")[0]["projection"] == p  # one projection, in both records
    assert f"**Multiple: {need / cap:.3f}.**" in summary and "decides nothing" in summary


def test_above_1_stops_and_asks(env):
    standard(env, fs_planned=73_519)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    need, cap, _ = expected(fs_planned=73_519)
    assert meta["projection"]["multiple"] == pytest.approx(need / cap) and need / cap > 1
    assert meta["stop_and_ask"] == [f"the N100's multiple is {need / cap:.2f}: no item the rule drops is N100 work, "
                                    "so stop and ask"]
    assert "above 1, so stop and ask" in summary


def test_a_plan_older_than_the_placed_loops_is_stale(env):
    standard(env, covered=len(PLACED) - 1)
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    p = meta["projection"]
    assert p["multiple"] is None and all(g["stale"] for g in p["runs"])
    assert len(meta["stop_and_ask"]) == 1 and "incomplete" in meta["stop_and_ask"][0]
    assert "planned its units when 5 sampled loops were done, and 6 are done now" in meta["stop_and_ask"][0]


def test_an_interim_reading_holds_only_the_multiple_and_the_finish_date(env, capsys):
    """PR #135 question 1 (the researcher's answer of 2026-10-23): a reading without --full writes the N100's multiple
    at two decimals and the projected finish date, and no queued units, slot-hours or unit totals."""
    standard(env)
    run_main(env, full=False)
    printed = json.loads(capsys.readouterr().out)
    need, cap, _ = expected()
    m = round(need / cap, 2)
    finish = (T0 + timedelta(hours=need / (3 * 0.952))).date().isoformat()
    for run_id in ("m2-fresh-seed", "m2-train-cv"):
        meta, summary = read_out(env, run_id)
        assert meta["reading"] == "interim" and not {"totals", "transfer", "run"} & set(meta)
        assert meta["projection"] == {"multiple": m, "above_1": False, "finish_date": finish, "incomplete": False,
                                      "window_end_utc": mp.WINDOW_END.isoformat()}
        for words in ("Units finished", "queued units holding a slot", "Slot-hours:", "**Needed:**", "Separate line"):
            assert words not in summary, words
        assert f"multiple **{m:.2f}**" in summary and finish in summary
        assert "still moves when a batch is planned" in summary
    assert (printed["reading"], printed["n100_multiple"], printed["finish_date"]) == ("interim", m, finish)


def test_an_interim_verdict_is_read_from_the_unrounded_multiple(env):
    """A multiple just above 1 can round to 1.00 at two decimals; the verdict follows the unrounded value, as the
    stop-and-ask item does (review of 2026-10-28)."""
    standard(env, fs_planned=73_519)
    run_main(env, full=False)
    meta, summary = read_out(env, "m2-fresh-seed")
    need, cap, _ = expected(fs_planned=73_519)
    assert need / cap > 1 and meta["projection"]["above_1"] is True
    assert meta["projection"]["multiple"] == round(need / cap, 2)
    assert "above 1, so stop and ask" in summary and len(meta["stop_and_ask"]) == 1


def test_an_interim_reading_keeps_an_incomplete_projections_details_out(env):
    """The frozen script's incomplete-projection message can name a queued-unit count, so an interim reading says only
    that it is incomplete."""
    standard(env, covered=len(PLACED) - 1)
    run_main(env, full=False)
    meta, summary = read_out(env, "m2-fresh-seed")
    assert meta["projection"]["multiple"] is None and meta["projection"]["finish_date"] is None
    assert meta["projection"]["incomplete"] is True
    assert meta["stop_and_ask"] == [f"{ro.INCOMPLETE_PREFIX} (the details are in the next full reading): stop and ask"]
    assert "sampled loops were done" not in summary and "incomplete, so stop and ask" in summary


def test_without_a_receipt_the_plans_freshness_cannot_be_told(env):
    standard(env, batches=False)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    p = meta["projection"]
    assert p["multiple"] is not None
    assert any("no transfer receipt" in x for x in meta["stop_and_ask"])
    # which sampled loops no plan holds cannot be told: the separate line is not computed
    assert meta["transfer"]["placed"] == [] and meta["transfer"]["not_yet_copied"] is None
    assert (p["outside_read"], p["outside_plans"], p["multiple_with_outside"]) == (False, [], None)
    assert "not computed, because no transfer receipt was read" in summary


def test_a_missing_confirmatory_run_is_said(env):
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS)
    make_batch(env["raw"], "d01", PLACED, HELD)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    assert not (env["out"] / "m2-train-cv").exists()
    assert [g["run_id"] for g in meta["projection"]["runs"]] == ["m2-fresh-seed"]
    assert any(n.startswith("m2-train-cv has no folder") for n in meta["notes"])


def test_released_loops_are_placed_and_no_longer_held(env):
    standard(env)
    make_batch(env["raw"], "d45", [], None, released=HELD[:2])
    run_main(env)
    tr = read_out(env, "m2-fresh-seed")[0]["transfer"]
    assert tr["held_now"] == sorted(HELD[2:]) and set(HELD[:2]) <= set(tr["placed"])
    assert tr["placed_by_n"] == {"200": 4, "2000": 2, "20000": 2} and tr["released_by_n"] == {"20000": 2}
    assert (tr["entries"], tr["bytes"], tr["manifest_rows"]) == (9, 37_035, 9)


# ------------------------------------------------------------------------------------------------- the receipts
def test_powershell_s_one_element_lists_null_and_a_bom_are_read(env):
    make_batch(env["raw"], "d01", PLACED[0], None, bom=True)
    make_batch(env["raw"], "d23", [], HELD[0])
    tr = ro.read_transfer(env["raw"])
    assert tr["placed"] == [PLACED[0]] and tr["held_now"] == [HELD[0]]


@pytest.mark.parametrize("edit, match", [
    ({"ref": ro.RECEIPT_KEYS}, r"missing key\(s\) \['ref'\]"),
    ({"extra": 1}, r"unknown key\(s\) \['extra'\]"),
    ({"utc": ro.RECEIPT_KEYS, "note": "x"}, r"missing key\(s\) \['utc'\]; unknown key\(s\) \['note'\]"),
    ({"batch": "d23"}, "is not this folder's"),
    ({"tar_sha256": "xyz"}, "tar_sha256 is not a sha256"),
    ({"entries": "3"}, "entries is not a whole number"),
    ({"placed": [1]}, "placed: not a loop id"),
    ({"held": [MARK + " x"]}, "held: 1 value"),
    ({"placed": ""}, "placed: 1 value"),
    ({"utc": "yesterday"}, "utc is not an ISO 8601 time"),
])
def test_a_receipt_that_does_not_fit_is_refused_by_name(env, edit, match):
    make_batch(env["raw"], "d01", PLACED, HELD, override=edit)
    with pytest.raises(ro.Refused, match=match):
        ro.read_transfer(env["raw"])


def test_a_released_json_with_an_unknown_key_is_refused(env):
    d = make_batch(env["raw"], "d01", PLACED, HELD)
    (d / "released.json").write_text(json.dumps({"released": HELD, "utc": "2026-10-25T00:00Z", "x": 1}),
                                     encoding="utf-8")
    with pytest.raises(ro.Refused, match=r"released.json: unknown key\(s\) \['x'\]"):
        ro.read_transfer(env["raw"])


def test_the_batch_accepts_its_folder_name_too(env):
    make_batch(env["raw"], "d67", PLACED, HELD, override={"batch": "m2-f1-grid-d67"})
    assert [b["batch"] for b in ro.read_transfer(env["raw"])["batches"]] == ["d67"]


def test_a_folder_without_its_receipt_yet_is_noted_not_counted(env):
    standard(env)
    (env["raw"] / "transfer" / "m2-f1-grid-d89").mkdir()
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    assert meta["transfer"]["folders_without_receipt"] == ["d89"]
    assert any("without a receipt" in n for n in meta["notes"])


# ------------------------------------------------------------------------------------------------- the checks
def test_problems_are_listed(env):
    sessions = [session(1, planned=400, covered=6, dirty=True), session(2, planned=400, covered=6, code="d" * 64),
                session(3, planned=400, covered=6, prereg="f" * 64, exit_reason="error"),
                session(4, planned=400, covered=6, finished=False)]
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS, sessions=sessions)
    make_batch(env["raw"], "d01", PLACED, HELD, check="missing 1, mismatched 0, extra 0", rows=2)
    run_main(env)
    meta, summary = read_out(env, "m2-fresh-seed")
    probs = "\n".join(meta["problems"])
    for want in ("session 1 ran on a tree that was not clean", "the sessions differ in code_sha256",
                 "session 3 does not record the frozen PREREG", "session 3 ended on an error",
                 "session 4 has no finish time", "batch d01's transfer check is not clean",
                 "batch d01's manifest rows differ"):
        assert want in probs, want
    assert "| 4 | " in summary


def test_the_latest_session_still_running_is_a_note_not_a_problem(env):
    sessions = [session(1, planned=400, covered=6), session(2, planned=400, covered=6, finished=False)]
    d = make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS, sessions=sessions)
    st = json.loads((d / "status.json").read_text(encoding="utf-8"))
    (d / "status.json").write_text(json.dumps({**st, "state": "running"}), encoding="utf-8")
    make_batch(env["raw"], "d01", PLACED, HELD)
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    assert meta["problems"] == [] and any("says running" in n for n in meta["notes"])


def test_a_run_on_another_machine_is_refused(env):
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS, machine="h285")
    with pytest.raises(mp.Refused, match="runs on n100 under the split"):
        run_main(env)


def test_a_confirmatory_timing_sample_is_refused(env):
    d = make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["params"]["timing_sample"] = 50
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ro.Refused, match="m2-fresh-seed: a timing-sample run"):
        run_main(env)


def test_a_loop_sample_that_is_not_loop_ids_is_refused(env):
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS,
             sample=SAMPLE + [MARK + " loss=0.69 -n7- x"])
    make_batch(env["raw"], "d01", PLACED, HELD)
    with pytest.raises(ro.Refused, match="not loop ids naming their n"):
        run_main(env)


def test_a_plan_covering_more_than_the_receipts_place_is_a_problem(env):
    standard(env, covered=len(PLACED) + 1)
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    assert not any(g["stale"] for g in meta["projection"]["runs"])
    assert any("plan covers 7 sampled loops, more than the 6 the receipts place" in x for x in meta["problems"])


def test_a_run_with_no_finished_unit_writes_its_queued_units_and_stops(env):
    """With nothing finished, the queued units (the approved output) equal the plan; m2_progress cannot cost them."""
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS)
    make_run(env["raw"], "m2-train-cv", "train-cv", planned=150, units=[])
    make_batch(env["raw"], "d01", PLACED, HELD)
    run_main(env)
    meta, _ = read_out(env, "m2-train-cv")
    g = meta["projection"]["runs"][1]
    assert (g["queued_holding_a_slot"], g["finished"], g["slot_hours"]) == (150, 0, None)
    assert meta["projection"]["multiple"] is None
    assert any("no finished unit to cost 150 queued units" in x for x in meta["stop_and_ask"])
    assert meta["totals"]["units_finished"] == 0 and meta["totals"]["failed_share"] is None


def test_values_out_of_form_are_written_as_unrecognised(env):
    s = session(1, planned=400, covered=6, exit_reason="loss=0.6931")
    s.update(started_utc="loss=0.6931", approved_image="loss=0.6931")
    s["loop_sample_status"]["done"] = "loss=0.6931"
    d = make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS,
                 sessions=[s, session(2, planned=400, covered=6)])
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["params"]["source_root"] = "C:\\data\n## injected `x`"
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    make_batch(env["raw"], "d01", PLACED, HELD)
    run_main(env)
    out, summary = read_out(env, "m2-fresh-seed")
    row = out["run"]["sessions"][0]
    assert (row["exit_reason"], row["started_utc"], row["approved_image"]) == ("unrecognised",) * 3
    assert out["run"]["source_root"] == "unrecognised" and row["loop_sample"]["done"] is None
    assert "loss=0.6931" not in json.dumps(out) + summary and "## injected" not in summary
    assert any("expected form" in x for x in out["problems"])


def test_the_latest_session_s_loop_counts_must_be_whole_numbers(env):
    s = session(1, planned=400, covered=6)
    s["loop_sample_status"]["done"] = "loss=0.6931"
    make_run(env["raw"], "m2-fresh-seed", "fresh-seed", planned=400, units=FS_UNITS, sessions=[s])
    make_batch(env["raw"], "d01", PLACED, HELD)
    with pytest.raises(ro.Refused, match="loop-sample counts are not whole numbers"):
        run_main(env)


def test_a_folder_of_the_other_gate_is_refused(env):
    make_run(env["raw"], "m2-fresh-seed", "train-cv", planned=400, units=CV_UNITS)
    with pytest.raises(ro.Refused, match="names gate 'train-cv'"):
        run_main(env)


# ------------------------------------------------------------------------------------------------ the pilot runs
def test_the_pilot_runs_are_labelled_and_never_projected(env):
    standard(env)
    make_run(env["raw"], "m2-replay-pilot-fresh-seed", "fresh-seed", planned=50, units=FS_UNITS[:10])
    make_run(env["raw"], "m2-replay-pilot-train-cv", "train-cv", planned=20, units=CV_UNITS[:5])
    run_main(env, "--pilot")
    meta, summary = read_out(env, "m2-replay-pilot-train-cv")
    assert meta["role"] == "pilot" and meta["projection"] is None and meta["stop_and_ask"] == []
    assert "**pilot** replay gate run" in summary and "not in the projection" in summary
    assert not (env["out"] / "m2-fresh-seed").exists()
    run_main(env)  # the confirmatory projection counts the confirmatory runs only
    p = read_out(env, "m2-fresh-seed")[0]["projection"]
    assert [g["run_id"] for g in p["runs"]] == ["m2-fresh-seed", "m2-train-cv"]


def test_no_run_folder_is_refused(env):
    with pytest.raises(ro.Refused, match="no confirmatory replay run"):
        run_main(env)


# --------------------------------------------------------------------------------------------- paths and the CLI
@pytest.mark.parametrize("path, want", [
    # another user's folder: this checkout may itself sit under C:\Users\<this user>\bottomless (the N100's does),
    # where the path is written repository-relative instead (the next test)
    ("C:\\Users\\someone\\bottomless\\results\\raw\\loops", "~\\bottomless\\results\\raw\\loops"),
    ("c:/Users/USER/x", "~/x"),
    ("/home/someone/bottomless/results/raw/loops", "~/bottomless/results/raw/loops"),
    ("/Users/someone/raw", "~/raw"),
    ("D:\\data\\raw", "D:\\data\\raw"),
    ("/mnt/c/Users/someone/bottomless", "~/bottomless"),
    ("/var/home/someone/raw", "~/raw"),
    ("\\\\someone-PC\\share\\raw", "\\\\(host)\\share\\raw"),
    ("C:\\data\n## injected", "unrecognised"),
    (None, None),
])
def test_the_home_folder_is_removed(path, want):
    assert ro.strip_home(path) == want


def test_a_path_inside_the_checkout_is_written_relative():
    assert ro.strip_home(str(REPO / "results" / "raw" / "loops")) == "results/raw/loops"


def test_meta_json_holds_the_script_s_identity_and_the_inputs_hashes(env):
    standard(env)
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    assert meta["script"] == "analysis/replay_ops.py" and meta["git_commit"]
    assert set(meta["scripts_sha256"]) == {"analysis/replay_ops.py", "analysis/m2_progress.py", "analysis/compute_g1.py"}
    want = {f"gates/{r}/{f}" for r in ("m2-fresh-seed", "m2-train-cv") for f in ("meta.json", "units.jsonl",
                                                                               "status.json")}
    want |= {f"transfer/m2-f1-grid-{b}/{f}" for b in ("d01", "d23")
             for f in ("receipt.json", f"m2-f1-grid-{b}.manifest.csv")}
    assert set(meta["inputs_sha256"]) == want and all(len(v) == 64 for v in meta["inputs_sha256"].values())
    # the home folder stripped, as for any path (on Windows the test's temporary folder sits under it)
    assert meta["raw_log"] == ro.strip_home(str(env["raw"] / "gates" / "m2-fresh-seed")) and meta["paid_calls"] == 0
    assert meta["prereg_frozen_version"] == mp.PREREG_VERSION


def test_the_command_line_carries_no_home_folder(env, monkeypatch):
    standard(env)
    monkeypatch.setattr(ro, "strip_home", lambda x, f=ro.strip_home: f(x.replace(str(env["raw"]), f"/home/{HOME_MARK}/raw")))
    run_main(env)
    meta, _ = read_out(env, "m2-fresh-seed")
    assert HOME_MARK not in meta["command"] and "--raw-root ~/raw" in meta["command"]


def test_a_second_reading_replaces_the_first(env):
    standard(env)
    run_main(env, now=T0)
    run_main(env, now=T0 + timedelta(days=1))
    meta, _ = read_out(env, "m2-fresh-seed")
    assert meta["generated_utc"] == (T0 + timedelta(days=1)).isoformat()


def test_now_and_other_roots_are_for_tests_only(env):
    with pytest.raises(ro.Refused, match="--now is for tests only"):
        ro.main(["--out-root", str(env["out"]), "--now", T0.isoformat()])
    with pytest.raises(ro.Refused, match="another --out-root is for tests"):
        ro.main(["--raw-root", str(env["raw"]), "--out-root", str(env["out"])])
