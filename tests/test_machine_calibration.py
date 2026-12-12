"""analysis/machine_calibration.py on small synthetic fixtures (tests/fixtures/machine_calibration/), with the expected
numbers worked out by hand. No Docker, no seed, no key, no network; the git-reader test uses the git CLI only to build
a throwaway repository, and is skipped where git is missing.

The fixture world (seconds; the 1x predict limit is 311.61 s):

| unit | N100 recheck-2 (2x) predict / train / orig train | R1 (10x) predict / train | R3 (9x) | R2 (9.5x) |
|---|---|---|---|---|
| u1 v4  | 400 finished / 100 / 90 (session 1) | 200 / 50  | 220 / 55 | 168 / 50 |
| u2 v5  | 500 finished / 50 / 50              | 300 / 40 (V_ll differs by 1e-12) | | |
| u3 v8  | 280 finished / 20 / 25              | 196 / 25  | 196 / 25 | 196 / 25 |
| u4 v5  | timed out / 30 / 30                 | 500 / 30  | | |
| u5 v8  | 600 finished / 40 / 40              | 720 / 45  | 648 / 45 | timed out |
| u6 v7  | timed out / 60 / 60 (session 1)     | timed out (3117) / 60 | | |
| u7 v8s | (units.jsonl only: 1x time-out)     | 300 / 25, purity failure | 330 / 25 | 300 / 25 |
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from analysis import machine_calibration as mc
from harness import gitstate

FX = Path(__file__).resolve().parent / "fixtures" / "machine_calibration"
U = {i: u for i, u in enumerate(["", "v4/L-pool-000/a0001", "v5/L-pool-000/a0002", "v8/L-pool-003/a0003",
                                 "v5/L-pool-003/a0004", "v8/L-pool-007/a0005", "v7/L-pool-029/a0006",
                                 "v8s/L-pool-029/a0007"]) if i}
LIMIT = 311.61


def recs(path: Path) -> dict:
    return mc.by_unit(mc.parse_jsonl(path.read_text(encoding="utf-8")))[0]


N100 = lambda: recs(FX / "repo" / mc.DIAG_DIR / "recheck-2.jsonl")
R1 = lambda: recs(FX / "old" / "recheck-10.jsonl")


# ------------------------------------------------------------------------------------------- the fixture world
CANNED = {
    ("uv", "--version"): b"uv 0.11.2\n",
    ("docker", "info", "--format", "{{.NCPU}}"): b"16\n",
    ("docker", "info", "--format", "{{.MemTotal}}"): b"21474836480\n",
    ("docker", "info", "--format", "{{json .DriverStatus}}"): b'[["Backing Filesystem","extfs"]]\n',
    ("docker", "info", "--format", "{{.ServerVersion}}"): b"29.1.0\n",
    ("wsl", "--version"): "﻿WSL version: 2.6.1.0\r\nKernel version: 6.6.87.2-1\r\n".encode("utf-16-le"),
    ("powercfg", "/getactivescheme"): b"Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\r\n",
}
CPU_SETS = [{"id": 256 + i, "group": 0, "logical_processor_index": i, "core_index": i, "last_level_cache_index": 0,
             "numa_node_index": 0, "efficiency_class": 1 if i in (0, 1, 10, 11, 12, 13) else 0, "flags": 0,
             "parked": False, "scheduling_class": 2 if i in (0, 1, 10, 11, 12, 13) else 1 if i < 14 else 0}
            for i in range(16)]


def fake_machine(a, clone, old):
    def run(args, timeout=mc.CMD_TIMEOUT_S, cwd=None):
        shown = " ".join(args)
        if args[0] == "git":
            return {"cmd": shown, "rc": 0, "out": "2614af9" + "0" * 33 if cwd == Path(old) else "8d67203" + "0" * 33}
        if args[:3] == ["docker", "image", "inspect"]:
            return {"cmd": shown, "error": "FileNotFoundError: docker"}  # a failure is text, not a crash
        return {"cmd": shown, "rc": 0, "out": mc.decode_console(CANNED[tuple(args)]), "err": ""}
    return mc.machine_info(a, clone, old, run=run, cpu_sets=lambda: (CPU_SETS, None))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The fixture repository (N100 records, timing runs, the clone's red-team record), an old checkout with R1-R3
    and R1's raw events, and a home folder with a .wslconfig."""
    repo = tmp_path / "repo"
    shutil.copytree(FX / "repo", repo)
    old = tmp_path / "old"
    (old / mc.DIAG_DIR).mkdir(parents=True)
    for p in (FX / "old").glob("recheck-*"):
        shutil.copyfile(p, old / mc.DIAG_DIR / p.name)
    ev = old / "results" / "raw" / "diag" / "diag-20261007" / "recheck-10" / "events.jsonl"
    ev.parent.mkdir(parents=True)
    shutil.copyfile(FX / "old" / "events-10.jsonl", ev)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".wslconfig").write_text("[wsl2]\nmemory=20GB\n", encoding="utf-8")
    monkeypatch.setenv("USERPROFILE", str(home))
    calib = repo / "results" / "machine-calibration" / "calib-20261010-h285"
    return SimpleNamespace(tmp=tmp_path, repo=repo, old=old, calib=calib)


def record_args(w, *extra):
    return mc.parser().parse_args(
        ["record", "--calib-dir", str(w.calib), "--old-checkout", str(w.old), "--clone", str(w.repo),
         "--n100-events", str(FX / "n100-recheck-2-events.jsonl"), "--typeperf", f"r1={FX / 'typeperf-r1.csv'}",
         "--redteam-run", "redteam-20261010-h285", "--power-mode", "Best performance", "--note", "docker_cpus=16",
         *extra])


def run_record(w, *extra) -> int:
    return mc.record(record_args(w, *extra), machine=fake_machine)


# ------------------------------------------------------------------------------------------------- statistics
def test_quartiles_on_a_small_known_set():
    # sorted 1, 2, 4, 8; linear (type 7): position (n-1)p -> Q1 at 0.75: 1 + 0.75 x 1; median at 1.5: 2 + 0.5 x 2;
    # Q3 at 2.25: 4 + 0.25 x 4
    s = mc.stats([8, 1, 4, 2])
    assert s == {"n": 4, "median": 3.0, "q1": 1.75, "q3": 5.0, "min": 1.0, "max": 8.0}
    assert mc.stats([]) is None
    assert mc.stats([0.5, 0.6, 0.7, 1.2]) == pytest.approx(
        {"n": 4, "median": 0.65, "q1": 0.575, "q3": 0.825, "min": 0.5, "max": 1.2})


def test_gaps_between_sorted_values():
    v, top, med = mc.gap_report([0.0, 0.1, 1.0, 1.05, 0.12], k=2)
    assert v == [0.0, 0.1, 0.12, 1.0, 1.05]
    assert top[0] == pytest.approx({"gap": 0.88, "below": 0.12, "above": 1.0, "n_below": 3, "n_above": 2})
    assert top[1]["gap"] == pytest.approx(0.1) and top[1]["n_below"] == 1
    assert med == pytest.approx((0.05 + 0.1) / 2)  # gaps 0.1, 0.02, 0.88, 0.05


# -------------------------------------------------------------------------------------------- pairing, censoring
def test_pairing_by_unit_excludes_censored_replies():
    num = {"a": {"predict": "finished", "predict_seconds": 100.0}, "b": {"predict": "finished", "predict_seconds": 50.0},
           "c": {"predict": "timed_out", "predict_seconds": 3117.0}, "d": {"predict": "finished", "predict_seconds": 30.0}}
    den = {"b": {"predict": "finished", "predict_seconds": 25.0}, "a": {"predict": "finished", "predict_seconds": 200.0},
           "c": {"predict": "finished", "predict_seconds": 10.0}, "e": {"predict": "finished", "predict_seconds": 1.0}}
    assert mc.ratio_pairs(num, den, mc.finished, mc.predict_s) == [("a", 0.5), ("b", 2.0)]
    # on the fixture: the four replies finished on both machines; u6 (censored on both) and u4 (N100 censored) drop out
    pairs = dict(mc.ratio_pairs(R1(), N100(), mc.finished, mc.predict_s))
    assert pairs == pytest.approx({U[1]: 0.5, U[2]: 0.6, U[3]: 0.7, U[5]: 1.2})
    assert [u for u, r in R1().items() if mc.censored(r)] == [U[6]]


def test_training_pairs_use_orig_and_skip_replies_that_did_not_train():
    pairs = dict(mc.ratio_pairs(R1(), mc.orig_of(R1()), mc.trained, mc.train_s))
    assert pairs == pytest.approx({U[1]: 50 / 90, U[2]: 0.8, U[3]: 1.0, U[4]: 1.0, U[5]: 45 / 40, U[6]: 1.0, U[7]: 1.0})
    assert not mc.trained({"train_seconds": 300.2, "failure_stage": "train"})
    assert not mc.trained({"train_seconds": None, "failure_stage": None})


def test_n100_session_follows_from_committed_utc():
    meta = json.loads((FX / "repo" / mc.DIAG_DIR / "recheck-2-meta.json").read_text(encoding="utf-8"))
    ss = mc.sessions_of(meta)
    assert mc.session_index("2026-10-08T02:30:00+00:00", ss) == 0  # session 1 has no ended_utc
    assert mc.session_index("2026-10-08T07:10:00+00:00", ss) == 1
    assert mc.session_index("2026-10-08T07:00:54.664219+00:00", ss) == 1  # at its start
    assert mc.session_index("2026-10-08T01:00:00+00:00", ss) is None
    by = {u: mc.session_index(r["committed_utc"], ss) for u, r in N100().items()}
    assert sorted(u for u, i in by.items() if i == 0) == sorted([U[1], U[6]])


# ------------------------------------------------------------------------------------------------ throughput
def test_throughput_per_session_with_the_rebuilt_stream_split():
    meta = json.loads((FX / "old" / "recheck-10-meta.json").read_text(encoding="utf-8"))
    events, bad = mc.extract_events((FX / "old" / "events-10.jsonl").read_text(encoding="utf-8").splitlines())
    rows = mc.throughput(list(R1().values()), mc.sessions_of(meta), events)
    s1, s2 = rows
    # session 1, 10:00-12:00: u1-u6; train 50+40+25+30+45+60 = 250, predict 200+300+196+500+720+3117 = 5033
    assert (s1["items"], s1["wall_s"]) == (6, 7200.0)
    assert s1["items_per_h"] == pytest.approx(3.0)
    assert s1["container_per_wall"] == pytest.approx(5283 / 7200)
    # the last rebuilt stream at 10:30 (the 10:35 one was not rebuilt): u1 (10:20) drops out; 1.5 h
    a = s1["after"]
    assert a["from"] == mc.utc("2026-10-10T10:30:00+00:00")
    assert (a["items"], a["wall_s"]) == (5, 5400.0)
    assert a["items_per_h"] == pytest.approx(5 / 1.5) and a["container_per_wall"] == pytest.approx(5033 / 5400)
    # session 2, 12:10-12:40: u7 only (25 + 300), its stream reused
    assert (s2["items"], s2["items_per_h"]) == (1, pytest.approx(2.0))
    assert s2["container_per_wall"] == pytest.approx(325 / 1800)
    assert s2["after"] == "no stream rebuilt in this session"
    assert mc.throughput(list(R1().values()), mc.sessions_of(meta), None)[0]["after"] == "events not available"


def test_throughput_of_a_session_without_an_end():
    items = [{"committed_utc": "2026-10-08T03:00:00+00:00", "train_seconds": 10.0, "predict_seconds": 50.0},
             {"committed_utc": "2026-10-08T04:00:00+00:00", "train_seconds": 20.0, "predict_seconds": None}]
    (row,) = mc.throughput(items, [{"started_utc": "2026-10-08T02:00:00+00:00", "workers": 2}], [])
    assert row["note"] == "no ended_utc: wall time to its last item"
    assert (row["items"], row["wall_s"], row["container_s"]) == (2, 7200.0, 80.0)


# -------------------------------------------------------------------------------------------------- outcomes
def test_outcome_counts_at_1x_and_2x():
    o = mc.outcome_1x(R1())
    # within 1x: u1 0.642x, u2 0.963x, u3 0.629x (valid); u7 0.963x but a purity failure; u4 1.60x, u5 2.31x
    assert {v: (c["items"], c["orig_timeout"], c["valid"], c["other"]) for v, c in o.items()} == {
        "v4": (1, 1, 1, 0), "v5": (2, 2, 1, 0), "v7": (1, 1, 0, 0), "v8": (2, 2, 1, 0), "v8s": (1, 1, 0, 1)}
    assert o["v8s"]["units_other"] == [U[7]]
    o2 = mc.outcome_2x(R1(), N100())
    assert o2["timeouts"] == sorted([U[4], U[6]]) and o2["within"] == [U[4]]
    assert o2["more"] == [(U[5], pytest.approx(720 / LIMIT), "finished")]
    assert len(o2["finishers"]) == 4 and o2["missing"] == []


def test_other_differing_outcomes_ignore_differences_the_limit_explains():
    units = recs(FX / "repo" / mc.DIAG_DIR / "units.jsonl")
    ref = {u: N100().get(u) or units.get(u) for u in R1()}
    diff = mc.differing(R1(), ref)
    assert diff == [(U[7], ("failed", "purity", "purity_mismatch"), ("failed", "predict", "predict_timeout"))]
    assert mc.differing(recs(FX / "old" / "recheck-9.5.jsonl"), R1()) == []  # u5: timed out vs valid: the limit


def test_exactness_counts_identical_values_and_the_largest_difference():
    n, rows = mc.exactness(R1(), N100())
    assert n == 4  # u1, u2, u3, u5
    by = {r["field"]: r for r in rows}
    assert (by["V_ll"]["identical"], by["V_ll"]["different"], by["V_ll"]["units"]) == (3, 1, [U[2]])
    assert by["V_ll"]["max_abs_diff"] == pytest.approx(1e-12, rel=1e-3)
    for fld in ("T_ll", "dV", "dT_ll", "would_accept"):
        assert (by[fld]["identical"], by[fld]["different"], by[fld]["max_abs_diff"]) == (4, 0, None)
    assert mc.same_value(None, None) and not mc.same_value(0.0, None)
    assert not mc.same_value(True, 1) and mc.same_value(False, False) and mc.same_value(0.25, 0.25)
    a = {"x": {"status": "valid", "would_accept": True}}
    b = {"x": {"status": "valid", "would_accept": False}}
    assert mc.exactness(a, b, ("would_accept",))[1][0]["different"] == 1
    # the same NaN (or infinity) on both machines is the same value; NaN against a number is a difference
    nan, inf = float("nan"), float("inf")
    assert mc.same_value(nan, nan) and mc.same_value(inf, inf) and not mc.same_value(inf, -inf)
    assert not mc.same_value(nan, 0.5) and not mc.same_value("1", 1)
    a = {"x": {"status": "valid", "V_ll": nan, "T_ll": inf}, "y": {"status": "valid", "V_ll": 0.5, "T_ll": 1.0}}
    b = {"x": {"status": "valid", "V_ll": nan, "T_ll": inf}, "y": {"status": "valid", "V_ll": nan, "T_ll": 1.0}}
    by = {r["field"]: r for r in mc.exactness(a, b, ("V_ll", "T_ll"))[1]}
    assert (by["V_ll"]["identical"], by["V_ll"]["different"], by["V_ll"]["units"], by["V_ll"]["max_abs_diff"]) == \
        (1, 1, ["y"], None)
    assert (by["T_ll"]["identical"], by["T_ll"]["different"]) == (2, 0)


# ----------------------------------------------------------------------------------------- record: parsing
def test_event_extraction_keeps_the_named_events_and_drops_the_stream_name():
    lines = (FX / "old" / "events-10.jsonl").read_text(encoding="utf-8").splitlines()
    kept, bad = mc.extract_events(lines)
    assert bad == 1  # the torn tail
    assert [e["event"] for e in kept] == ["recheck_start", "stream", "stream", "stream", "recheck_not_reached",
                                          "stream_release_failed", "recheck_start", "stream"]  # docker_up dropped
    assert all("stream" not in e for e in kept)
    assert [e["rebuilt"] for e in kept if e["event"] == "stream"] == [True, True, False, False]
    assert kept[0] == {"utc": "2026-10-10T10:00:00+00:00", "event": "recheck_start", "todo": 7, "factor": 10.0,
                       "token": "aaaa0001"}
    stop = json.dumps({"utc": "x", "event": "stop", "unit": "u", "reason": "error", "detail": "d"})
    wait = json.dumps({"utc": "y", "event": "infra_wait", "reason": "docker", "detail": "d"})
    assert [e["event"] for e in mc.extract_events([stop, wait, "", '{"event": "slot_wait"}'])[0]] == ["stop", "infra_wait"]
    assert mc.extract_events(["[1, 2]", "7"]) == ([], 2)  # JSON but not an event


def test_event_extraction_scrubs_the_stream_name_and_home_inside_other_fields():
    # harness/diag.py at 2614af9 logs stream_release_failed with the unscrubbed error text, which names the stream's
    # lock file <root>/<16-hex>.lock under the home folder
    kept, _ = mc.extract_events((FX / "old" / "events-10.jsonl").read_text(encoding="utf-8").splitlines())
    (fail,) = [e for e in kept if e["event"] == "stream_release_failed"]
    assert fail["error"] == "TimeoutError: ~\\AppData\\Local\\bottomless\\streams\\<16-hex>.lock is held by pid 1"
    assert kept[0]["token"] == "aaaa0001"  # 8 hex digits are no stream name
    home = "/home/someone"
    line = json.dumps({"utc": "u", "event": "stop", "unit": "v4/L-pool-000/a0001", "reason": "error",
                       "detail": f"StreamInvalid: fedcba9876543210: rebuild failed in {home}/x and {home}2/y; "
                                 f"WinError 5: 'D:\\\\Users\\\\other\\\\s' 0123456789abcdef0123 ab12"})
    (e,) = mc.extract_events([line], home=home)[0]
    assert e["detail"] == ("StreamInvalid: <16-hex>: rebuild failed in ~/x and /home/someone2/y; WinError 5: "
                           "'~\\\\s' 0123456789abcdef0123 ab12")  # a repr's doubled \ too; 20 hex digits stay
    assert e["unit"] == "v4/L-pool-000/a0001"


def test_event_and_typeperf_files_with_a_zero_filled_tail_stay_readable():
    raw = (FX / "old" / "events-10.jsonl").read_bytes()
    for pad in (0, 346, 4096):  # an append cut short can leave NULs; NUL bytes must not turn the file into UTF-16
        kept, bad = mc.extract_events(mc.decode_file(raw + b"\0" * pad).split("\n"))
        assert (len(kept), bad) == (8, 1), pad
    t = mc.parse_typeperf(mc.decode_file((FX / "typeperf-r1.csv").read_bytes() + b"\0" * 4096))
    assert t["samples"] == 3 and len(t["processors"]) == 16
    text = "a,b\r\nc\r\n"
    assert mc.decode_file(text.encode("utf-8")) == "a,b\nc\n"
    assert mc.decode_file(b"\xef\xbb\xbf" + text.encode("utf-8")) == "a,b\nc\n"
    assert mc.decode_file(b"\xff\xfe" + text.encode("utf-16-le")) == "a,b\nc\n"  # UTF-16 only with its BOM
    assert mc.decode_file("caf\xe9".encode("cp1252")) == "caf\ufffd" and mc.decode_file(b"") == ""


def test_typeperf_parsing_with_blanks():
    t = mc.parse_typeperf((FX / "typeperf-r1.csv").read_text(encoding="utf-8"))
    assert t["samples"] == 3 and t["header"] == "(PDH-CSV 4.0) (Eastern Daylight Time)(240)"
    assert (t["first_sample"], t["last_sample"]) == ("10/10/2026 18:19:28.066", "10/10/2026 18:19:30.084")
    assert list(t["processors"]) == [f"0,{i}" for i in range(16)]  # numeric order, not "0,10" before "0,2"
    p = t["processors"]["0,0"]
    # the first sample is blank (" ") for every counter but Processor Frequency
    assert p["busy_n"] == 2 and p["busy_mean_pct"] == pytest.approx((9.3096168451207503836 + 1.615322733224533458) / 2)
    assert p["clock_source"] == "Actual Frequency" and p["clock_n"] == 2
    assert p["clock_max_mhz"] == pytest.approx(2743.0609951507485675)
    assert p["clock_mean_mhz"] == pytest.approx((2743.0609951507485675 + 2511.3961906738977632) / 2)
    assert p["counters"]["Processor Frequency"] == {"n": 3, "mean": 2900.0, "max": 2900.0}
    assert t["processors"]["0,4"]["busy_n"] == 1  # blank in the second sample too
    assert t["processors"]["0,14"]["clock_max_mhz"] == pytest.approx(1128.3066202090592469)


def test_typeperf_clock_falls_back_to_frequency_times_performance():
    text = "\r\n".join([
        '"(PDH-CSV 4.0) (UTC)(0)","\\\\HOST\\Processor Information(0,0)\\% Processor Time",'
        '"\\\\HOST\\Processor Information(0,0)\\% Processor Performance",'
        '"\\\\HOST\\Processor Information(0,0)\\Processor Frequency",'
        '"\\\\HOST\\Processor Information(0,_Total)\\% Processor Time","\\\\HOST\\Memory\\Available MBytes"',
        '"10/10/2026 18:00:00.000","50","120","2000","10","900"',
        '"10/10/2026 18:00:10.000"," ","","2000","10","900"',
        '"10/10/2026 18:00:20.000","25","80","2000","10","900"', ""])
    t = mc.parse_typeperf(text)
    assert list(t["processors"]) == ["0,0"]  # _Total and other objects are left out
    p = t["processors"]["0,0"]
    assert p["busy_mean_pct"] == pytest.approx(37.5) and p["busy_n"] == 2
    assert p["clock_source"] == "Processor Frequency x % Processor Performance / 100"
    assert (p["clock_max_mhz"], p["clock_mean_mhz"], p["clock_n"]) == (pytest.approx(2400), pytest.approx(2000), 2)
    assert mc.parse_typeperf("")["processors"] == {}


def test_wsl_version_output_in_utf16_is_decoded():
    text = "WSL version: 2.6.1.0\r\nKernel version: 6.6.87.2-1\r\n"
    want = "WSL version: 2.6.1.0\nKernel version: 6.6.87.2-1"
    assert mc.decode_console(text.encode("utf-16-le")) == want  # no BOM
    assert mc.decode_console(b"\xff\xfe" + text.encode("utf-16-le")) == want  # with a BOM
    assert mc.decode_console(text.encode("utf-16-le") + b"\x00") == want  # an odd trailing byte
    assert mc.decode_console("16\n".encode("utf-8")) == "16"
    assert mc.decode_console(b"Power Scheme GUID: x\x00\r\n") == "Power Scheme GUID: x"
    assert mc.decode_console(b"") == "" and mc.decode_console(None) == ""


def test_cpu_set_information_is_parsed_from_the_raw_buffer():
    def entry(lpi, eff, sched, flags=0, typ=0):
        b = struct.pack("<II", 32, typ) + struct.pack("<IHBBBBBB", 256 + lpi, 0, lpi, lpi, 14 if eff == 0 and sched == 0
                                                       else 0, 0, eff, flags)
        return b + bytes([sched, 0, 0, 0]) + struct.pack("<Q", 0)
    buf = entry(14, 0, 0) + entry(2, 0, 1, flags=1) + entry(0, 1, 2) + entry(5, 9, 9, typ=1)
    got = mc.parse_cpu_sets(buf)
    assert [(c["logical_processor_index"], c["efficiency_class"], c["scheduling_class"], c["parked"]) for c in got] == \
        [(0, 1, 2, False), (2, 0, 1, True), (14, 0, 0, False)]  # sorted; the type-1 entry is skipped
    assert got[2]["last_level_cache_index"] == 14 and got[0]["id"] == 256
    assert mc.parse_cpu_sets(b"") == [] and mc.parse_cpu_sets(struct.pack("<II", 0, 0)) == []


def test_a_command_that_fails_or_hangs_is_recorded_as_text(tmp_path):
    got = mc.run_cmd(["bottomless-no-such-command-xyz", "--version"])
    assert set(got) == {"cmd", "error"} and "Error" in got["error"]
    got = mc.run_cmd([sys.executable, "-c", "import os, sys; print(os.getcwd()); print('e', file=sys.stderr)"],
                     cwd=tmp_path)
    assert got["rc"] == 0 and Path(got["out"]).resolve() == tmp_path.resolve() and got["err"] == "e"
    assert got["cmd"].endswith("print('e', file=sys.stderr)") and str(tmp_path) not in got["cmd"]
    # the command starts a child that keeps its output handles (as wsl.exe's stub and git's cmd wrapper do): the
    # timeout still holds, and the tree is killed
    hang = ("import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "time.sleep(30)")
    t0 = time.monotonic()
    got = mc.run_cmd([sys.executable, "-c", hang], timeout=1.5)
    assert got == {"cmd": f"{sys.executable} -c {hang}", "error": "timed out after 1.5 s"}
    assert time.monotonic() - t0 < 15


def test_paths_are_shown_relative_to_the_repo_or_home():
    home, repo = Path("/h/someone"), Path("/h/someone/bottomless")
    assert mc.show_path(repo / "results" / "x.csv", repo, home=home) == "results/x.csv"
    assert mc.show_path(home / "bll-transfer" / "e.jsonl", repo, home=home) == str(Path("~") / "bll-transfer" / "e.jsonl")
    assert mc.show_path(Path("/h/someone2/x/y.csv"), repo, home=home) == str(Path("/h/someone2/x/y.csv").resolve())
    assert mc.show_path(home, repo, home=home) == "~"


# --------------------------------------------------------------------------------------------- record: files
def test_record_writes_copies_extracts_typeperf_and_machine_json(world):
    assert run_record(world) == 0
    c = world.calib
    for tag in ("10", "9.5", "9"):
        for name in (f"recheck-{tag}.jsonl", f"recheck-{tag}-meta.json"):
            assert (c / name).read_bytes() == (world.old / mc.DIAG_DIR / name).read_bytes()
    rt = world.repo / "results" / "redteam" / "redteam-20261010-h285"
    assert (c / "redteam-20261010-h285" / "meta.json").read_bytes() == (rt / "meta.json").read_bytes()
    assert (c / "redteam-20261010-h285" / "report.json").read_bytes() == (rt / "report.json").read_bytes()
    ev = mc.parse_jsonl((c / "events-10.jsonl").read_text(encoding="utf-8"))
    assert len(ev) == 8 and all("stream" not in e for e in ev)
    for s in ("0123456789abcdef", "fedcba9876543210", "00112233445566ff", "someone"):  # nowhere in the extract
        assert s not in (c / "events-10.jsonl").read_text(encoding="utf-8"), s
    n100_ev = mc.parse_jsonl((c / "events-n100-2.jsonl").read_text(encoding="utf-8"))
    assert [e["event"] for e in n100_ev] == ["recheck_start", "stream", "recheck_start", "stream"]
    assert "XXXXXXXXXXXXXXXX" not in (c / "events-n100-2.jsonl").read_text(encoding="utf-8")
    assert not (c / "events-9.jsonl").exists() and not (c / "events-9.5.jsonl").exists()  # no raw source: skipped
    t = json.loads((c / "typeperf-r1.json").read_text(encoding="utf-8"))
    assert t["name"] == "r1" and t["samples"] == 3 and len(t["processors"]) == 16
    m = json.loads((c / "machine.json").read_text(encoding="utf-8"))
    results = {x["name"]: x["result"] for x in m["files"]}
    assert results["recheck-10.jsonl"] == "copied" and results["events-9.jsonl"] == "missing source: skipped"
    assert results["events-10.jsonl"] == "extracted 8 events; 1 unreadable lines skipped"
    assert m["wsl_version"]["out"] == "WSL version: 2.6.1.0\nKernel version: 6.6.87.2-1"
    assert m["image"]["id"] == {"cmd": f"docker image inspect --format {{{{.Id}}}} {mc.IMAGE}",
                                "error": "FileNotFoundError: docker"}
    assert m["docker"]["NCPU"]["out"] == "16" and m["power_mode"] == "Best performance"
    assert m["wslconfig"]["text"] == "[wsl2]\nmemory=20GB" and m["wslconfig"]["path"].endswith(".wslconfig")
    assert m["notes"] == {"docker_cpus": "16"} and m["cpu_sets"] == CPU_SETS
    assert m["git"]["old_checkout"]["head"]["out"].startswith("2614af9")
    assert m["git"]["clone"]["head"]["out"].startswith("8d67203")
    # git runs in each checkout (cwd): the recorded command lines hold no absolute path
    assert m["git"]["clone"]["head"]["cmd"] == m["git"]["old_checkout"]["head"]["cmd"] == "git rev-parse HEAD"
    assert str(world.tmp) not in json.dumps(m["git"]) and m["git"]["clone"]["path"] == "."
    # the full base prefix (why this interpreter is a --note)
    assert m["python"]["base_prefix"] == sys.base_prefix and m["python"]["version"] == sys.version
    assert m["runs"]["recheck"]["R1"]["raw_log"] == "results/raw/runs/loops-recheck-r1/output.log"
    assert m["runs"]["clone"]["loops-redteam"]["exists"] is False
    assert m["runs"]["timing"]["timing-20261010-h285-solo"] is True and m["python"]["version"]
    assert m["runs"]["typeperf"]["r1"]["exists"] is True


def test_record_refuses_to_overwrite_a_differing_copy(world):
    world.calib.mkdir(parents=True)
    (world.calib / "recheck-9.jsonl").write_text("not the record\n", encoding="utf-8")
    assert run_record(world) == 1
    assert (world.calib / "recheck-9.jsonl").read_text(encoding="utf-8") == "not the record\n"
    assert sorted(p.name for p in world.calib.iterdir()) == ["recheck-9.jsonl"]  # nothing else written
    # an identical copy already there is accepted and left as it is
    shutil.copyfile(world.old / mc.DIAG_DIR / "recheck-9.jsonl", world.calib / "recheck-9.jsonl")
    assert run_record(world) == 0
    m = json.loads((world.calib / "machine.json").read_text(encoding="utf-8"))
    assert {x["name"]: x["result"] for x in m["files"]}["recheck-9.jsonl"] == "identical copy already present"


def test_record_runs_once(world, capsys):
    assert run_record(world) == 0
    before = {p: p.read_bytes() for p in world.calib.rglob("*") if p.is_file()}
    # a second record (here without --power-mode and with no typeperf) would replace machine.json and the extracts
    args = ["record", "--calib-dir", str(world.calib), "--old-checkout", str(world.old), "--clone", str(world.repo)]
    assert mc.record(mc.parser().parse_args(args), machine=fake_machine) == 1
    assert "record has run for this folder" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in world.calib.rglob("*") if p.is_file()} == before
    (world.calib / "machine.json").unlink()  # removing machine.json is the deliberate way to record again
    assert run_record(world) == 0


def test_record_refuses_red_team_ids_that_are_paths_or_collide(world, capsys):
    rt = world.repo / "results" / "redteam" / "redteam-20261010-h285"
    for rid in (str(rt), "..\\x", "redteam-x/../../y", "redteam-x.", "other-run"):
        assert run_record(world, "--redteam-run", rid) == 2, rid
        assert "must be a run id" in capsys.readouterr().out
    # decision 2 with the same run id in both checkouts: two sources for one copy
    old_rt = world.old / "results" / "redteam" / "redteam-20261010-h285"
    old_rt.mkdir(parents=True)
    (old_rt / "meta.json").write_text('{"passed": true, "old": 1}\n', encoding="utf-8")
    (old_rt / "report.json").write_text("{}\n", encoding="utf-8")
    assert run_record(world, "--old-redteam-run", "redteam-20261010-h285") == 2
    assert "would be copied more than once" in capsys.readouterr().out
    assert not world.calib.exists()  # nothing written by any refusal


def test_record_options_parse_pairs():
    a = mc.parser().parse_args(["record", "--calib-dir", "c", "--old-checkout", "o", "--note", "a=1", "b = two",
                                "--note", "c=x=y", "--typeperf", "r1=p1.csv", "--typeperf", "r3=p3.csv"])
    assert a.note == [("a", "1"), ("b", "two"), ("c", "x=y")]
    assert a.typeperf == [("r1", "p1.csv"), ("r3", "p3.csv")] and a.redteam_run == [] and a.n100_events == ""
    with pytest.raises(SystemExit):
        mc.parser().parse_args(["record", "--calib-dir", "c", "--old-checkout", "o", "--note", "novalue"])


def test_copy_exact_checks_and_skips(tmp_path):
    src, dst = tmp_path / "a.jsonl", tmp_path / "out" / "a.jsonl"
    src.write_bytes(b'{"x": 1}\r\n')  # bytes as they are, CR included
    got = mc.copy_exact(src, dst)
    assert got["result"] == "copied" and dst.read_bytes() == b'{"x": 1}\r\n' and not dst.with_name("a.jsonl.part").exists()
    assert mc.copy_exact(tmp_path / "missing.jsonl", tmp_path / "out" / "m.jsonl") == {"result": "missing source: skipped"}
    dst.write_bytes(b"other")
    with pytest.raises(mc.CopyRefused):
        mc.copy_exact(src, dst)


# ----------------------------------------------------------------------------------------------- summarise
def test_summarise_reports_the_hand_worked_numbers(world):
    assert run_record(world) == 0
    text = mc.summarise(world.calib, world.repo)
    rows = [
        # item 1: R1 / recheck-2 predict 0.5, 0.6, 0.7, 1.2; session 1 holds u1 only
        "| predict | all | 4 | 0.650 | 0.575 | 0.825 | 0.500 | 1.200 |",
        "| predict | N100 session 1 (2 workers) | 1 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |",
        "| predict | N100 session 2 (3 workers) | 3 | 0.700 | 0.650 | 0.950 | 0.600 | 1.200 |",
        # train R1 / recheck-2: 0.5, 0.8, 1.25, 1.0, 1.125, 1.0 -> sorted 0.5 0.8 1 1 1.125 1.25
        "| train R1 / recheck-2 | all | 6 | 1.000 | 0.850 | 1.094 | 0.500 | 1.250 |",
        # host scoring, valid on both: 0.5/1, 1/2, 0.5/0.5, 1.5/1
        "| host scoring R1 / recheck-2 (valid on both) | all | 4 | 0.750 | 0.500 | 1.125 | 0.500 | 1.500 |",
        # the N100's own train noise: 100/90, 50/50, 20/25, 30/30, 40/40, 60/60
        "| train recheck-2 / run's own (orig) | all | 6 | 1.000 | 1.000 | 1.000 | 0.800 | 1.111 |",
        "Censored on the 285H (timed out at 10x; no ratio, a lower bound only): 1.",
        "- `v7/L-pool-029/a0006`: needs > 3116.1 s (> 10x the 1x limit); the N100 is censored too.",
        "the 2x recheck after timing out at 1x in the run: 1 (v8 1).",
        # item 2: R3/R1 predict 1.1, 1.0, 0.9, 1.1 -> logs sorted -0.105, 0, 0.095, 0.095
        "| predict | 4 | +0.048 | -0.026 | +0.095 | -0.105 | +0.095 | 1.049 |",
        # R2 / mean(R1, R3): 168/210, 196/196, 300/315 (u5 censored in R2)
        "| predict | 3 | -0.049 | -0.136 | -0.024 | -0.223 | +0.000 | 0.952 |",
        "1: `v8/L-pool-007/a0005` censored in R2, needed 2.311x in R1.",
        # item 4 (the last column: needed more than 1x, u4 1.605x, u5 2.311x, u6 timed out at 10x)
        "| v4 | 1 | 1 | 1 | 0 | 0 |", "| v5 | 2 | 2 | 1 | 0 | 1 |", "| v8s | 1 | 1 | 0 | 1 | 0 |",
        "| all | 7 | 7 | 3 | 1 | 3 |",
        "Needed more than 1x: `v5/L-pool-003/a0004` (1.605x), `v7/L-pool-029/a0006` (timed out at 10x), "
        "`v8/L-pool-007/a0005` (2.311x).",
        "- Of the N100's 2 time-outs at 2x, 1 finish within 2x in R1: `v5/L-pool-003/a0004` (1.605x).",
        "- Of the N100's 4 finishers at 2x, 1 need more than 2x in R1: `v8/L-pool-007/a0005` (2.311x).",
        # every reply valid on both comes from recheck-2, so the exactness rows name it alone
        "| R1 vs N100 recheck-2 | V_ll | 4 | 3 | 1 | 1e-12 |",
        "| R3 vs R1 | V_ll | 3 | 3 | 0 | - |",
        # item 3: timing ratios
        "| pool-000 | starter_logistic | fit_3000 | 0.020 | 0.010 | 0.500 | 0.030 | - | - |",
        "| sandbox:lgbm_default | sandbox_train | 20.000 | 8.000 | 0.400 | 18.800 | 7.400 | 0.394 |",
        # typeperf beside the CPU sets
        "| 0,0 | 1 | 2 | 5.5 | 2743 | 2627 | Actual Frequency |",
        "| 0,14 | 0 | 0 |",
    ]
    for r in rows:
        assert r in text, r
    assert "- R1: `recheck_not_reached` events (failed before predict; no line, a later session tries again) 1 " \
           "(`v8s/L-pool-029/a0007` train/train_timeout); not reached at a session's end 1 (`v8s/L-pool-029/a0007` " \
           "train/train_timeout, done in a later session); never got past training 0; stop events 0; infra waits 0; " \
           "failure events stream_release_failed." in text
    assert "- R1 vs the N100 (recheck-2, else the run's units.jsonl): 1 of 7: `v8s/L-pool-029/a0007` " \
           "failed/purity/purity_mismatch vs failed/predict/predict_timeout." in text
    assert "from 2026-10-10 10:30:00: 5 items, 1.50 h, 3.33 items/h" in text
    assert "Power mode (as the researcher reports it): Best performance." in text
    assert "passed True; real_engine True" in text
    assert "Image `bottomless-sandbox:dev`: failed: FileNotFoundError: docker." in text
    assert "class 1 (scheduling 2): 0, 1, 10, 11, 12, 13" in text
    assert ".wslconfig here: memory=20GB" in text
    assert f"base prefix `{mc.scrub_home(sys.base_prefix)}` (why this interpreter: the notes below)." in text
    # the readings the spec leaves open, stated in the summary
    assert "The series are not merged into one list" in text and "(two NaNs count as identical)" in text
    assert "every 16-hex-digit name (the form of a stream's opaque folder name) is written `<16-hex>`" in text
    # the summary chooses nothing, and says so near the top
    assert text.index("This summary chooses nothing: whether limits are scaled") < text.index("## Inputs")
    # censored predict replies: an upper bound per reply, against the limit each timed out at
    assert "- Finished on the 285H, N100 censored (timed out at 2x in recheck-2): 1; each reply's ratio lies below R1 " \
           "time / the N100's 2x limit, an upper bound per reply; the bounds range 0.802 to 0.802." in text
    assert "(timed out at 1x in the run, not in recheck-2): 1; each reply's ratio lies below R1 time / the N100's 1x " \
           "limit, an upper bound per reply; the bounds range 0.963 to 0.963." in text
    # typeperf in UTC (the header's bias, 240 min), with no time-zone name; no host name
    assert "`r1`: 3 samples, 2026-10-10 22:19:28 to 2026-10-10 22:19:30 UTC." in text
    assert "Eastern Daylight Time" not in text and "local time" not in text and "- Host:" not in text
    assert "| run | session | workers | from (UTC) | to (UTC) |" in text
    # the core types named by the measured classes and highest sampled clocks, never by specification figures
    assert ("EfficiencyClass 1, SchedulingClass 2 (processors 0, 1, 10-13) are the 6 performance cores, highest sampled "
            "clock 3878 MHz; EfficiencyClass 0, SchedulingClass 1 (processors 2-9) are the 8 efficient cores, highest "
            "sampled clock 2323 MHz; EfficiencyClass 0, SchedulingClass 0 (processors 14, 15) are the 2 low-power "
            "cores, highest sampled clock 1128 MHz.") in text
    assert "GHz" not in text and "would not cover that" not in text and "No visible groups" not in text
    assert "In words: the largest gap (0.539, against a median gap of 0.182) separates the highest value from the " \
           "other 3." in text
    assert "(the N100's own training repeat ratio ranges 0.800 to 1.111, item 1)" in text
    # both machines' 3-process host runs carry one label
    assert text.count("host steps, 4 cards in 3 processes (pool-029 / pool-007 / pool-000+pool-003), 3 at once") == 2
    # the N100's count of replies not reached is not recorded, and is said to be
    assert "| N100 recheck-2 | 2 | 6 | 2 (2, 3) | completed | - | present |" in text
    assert "no count for the N100 recheck-2: its session 1 carries no `not_reached` field." in text
    # item 5, with its counts from the same records
    assert "- The predict median in item 1 covers the 4 replies with an exact predict time on both machines. For the " \
           "other 2 that finished on the 285H (the N100 cut them off: 1 at 2x in recheck-2, 1 at 1x in the run only)" in text
    assert "decision 4b would give it for the 3 of R3's 4 replies that finished at 2x in recheck-2." in text
    assert "- Exactness is checked on 4 cross-machine replies (valid on both); 1 differs (item 4)." in text
    assert "The timing suite covers the typical case" not in text and "The ratio holds" not in text


def test_summary_presentation_helpers():
    # typeperf's local sample time to UTC by the header's bias (UTC = local + bias, in minutes)
    hdr = "(PDH-CSV 4.0) (Eastern Daylight Time)(240)"
    assert mc.typeperf_utc("10/10/2026 23:58:18.001", hdr) == "2026-10-11 03:58:18"
    assert mc.typeperf_utc("01/02/2026 00:10:00", "(PDH-CSV 4.0) (W. Europe Standard Time)(-60)") == "2026-01-01 23:10:00"
    assert mc.typeperf_utc("10/10/2026 23:58:18.001", "(PDH-CSV 4.0)") is None and mc.typeperf_utc(None, hdr) is None
    assert mc._ranges([13, 0, 1, 10, 11, 12]) == "0, 1, 10-13" and mc._ranges([14, 15]) == "14, 15"
    assert mc._ranges(range(2, 10)) == "2-9" and mc._ranges([]) == ""
    # a Windows user folder as ~, as in the event extracts; anything else stays
    assert mc.scrub_home("installed in C:\\Users\\someone\\.uv-python (x)") == "installed in ~\\.uv-python (x)"
    assert mc.scrub_home("`C:\\Users\\someone\\.uv-python\\cpython`") == "`~\\.uv-python\\cpython`"
    assert mc.scrub_home("/usr/lib/python3.12 and D:\\data") == "/usr/lib/python3.12 and D:\\data"


def test_summary_scrubs_user_folders_in_machine_json_strings(world):
    assert run_record(world) == 0
    p = world.calib / "machine.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    m["python"]["base_prefix"] = "C:\\Users\\someone\\.uv-python\\cpython-3.12.15-windows-x86_64-none"
    m["notes"]["python"] = "uv-managed CPython installed in C:\\Users\\someone\\.uv-python (--no-bin)"
    m["notes"]["power_overlay_ac"] = "x (ActiveOverlayAcPowerScheme)"
    p.write_text(json.dumps(m), encoding="utf-8")
    text = mc.summarise(world.calib, world.repo)
    assert "someone" not in text
    assert "base prefix `~\\.uv-python\\cpython-3.12.15-windows-x86_64-none`" in text
    assert "python = uv-managed CPython installed in ~\\.uv-python (--no-bin)" in text
    assert "The power mode is a separate overlay on the plan (`ActiveOverlayAcPowerScheme` in the notes)." in text


def test_summarise_with_optional_inputs_missing(world):
    world.calib.mkdir(parents=True)
    text = mc.summarise(world.calib, world.repo, timing_prefix="timing-20990101-h285")
    for s in ("R1 (recheck-10) not run: no per-reply ratio. The N100-only numbers follow.",
              "Not available: `record` has not run (no machine.json in the calibration folder).",
              "| train recheck-2 / run's own (orig) | all | 6 |", "Not available: R1, R3 not run.",
              "| h285-sbx-8 | 285H | not run |", "typeperf summaries: not available.",
              "Not available: no `redteam-*` folder in the calibration folder.",
              "| R1 (recheck-10) | 10 | not run |", "| N100 recheck-2 (its second session only) | 2 | 3 |"):
        assert s in text, s
    # R1's records alone: no meta, no events, no R2/R3
    shutil.copyfile(FX / "old" / "recheck-10.jsonl", world.calib / "recheck-10.jsonl")
    text = mc.summarise(world.calib, world.repo)
    # the run is there (item 1 uses its records); only its sessions, and so its wall time, are not
    assert "| predict | all | 4 | 0.650 |" in text and "| R1 (recheck-10) | not run |" not in text
    assert "| R1 (recheck-10) | sessions not available (no recheck-10-meta.json: no session wall time) |" in text
    assert "| R1 (recheck-10) | 10 | 7 | not available (no recheck-10-meta.json) | - | - | not available |" in text
    assert "| R2 (recheck-9.5) | not run |" in text
    assert "Not available: R1, R2, R3 not run." not in text and "Not available: R3 not run." in text
    # no N100 records either
    shutil.rmtree(world.repo / "results" / "diag")
    text = mc.summarise(world.calib, world.repo)
    assert "The N100's recheck-2.jsonl is not available: no per-reply ratio." in text
    assert "N100 records not present:" in text


def test_summarise_reads_an_n100_repeat_of_r3_when_one_is_committed(world):
    assert run_record(world) == 0
    n100_r3 = world.repo / "results" / "machine-calibration" / "calib-20261012-n100"
    n100_r3.mkdir(parents=True)
    for name in ("recheck-9.jsonl", "recheck-9-meta.json"):  # stand-in: the 285H's R3 records as the N100's
        shutil.copyfile(FX / "old" / name, n100_r3 / name)
    text = mc.summarise(world.calib, world.repo)
    assert "From `results/machine-calibration/calib-20261012-n100`." in text
    # N100 R3 / recheck-2, finished on both: 220/400, 196/280, 648/600
    assert "| N100 predict: R3 there / recheck-2 (finished on both) | 3 | 0.700 | 0.625 | 0.890 | 0.550 | 1.080 |" in text
    assert "| predict: 285H R3 / N100 R3 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |" in text
    assert "| N100 R3 vs recheck-2 | V_ll | 3 | 3 | 0 | - |" in text
    assert "(an N100 repeat of R3 is present; see item 1)" in text


def test_summarise_never_touches_the_machine(world, monkeypatch):
    assert run_record(world) == 0

    def boom(*a, **k):
        raise AssertionError("summarise queried the machine")
    # git is the one process summarise starts (it reads the repository, not the machine); stub it, then forbid the rest
    monkeypatch.setattr(mc, "git_state", lambda root: {"git_commit": "c", "git_dirty_tracked": False,
                                                       "git_untracked_code": False, "untracked_code": []})
    for name in ("run", "Popen", "check_output", "check_call", "call"):
        monkeypatch.setattr(subprocess, name, boom)
    for name in ("node", "processor", "platform", "uname", "system"):
        monkeypatch.setattr(platform, name, boom)
    monkeypatch.setattr(os, "system", boom)
    text = mc.summarise(world.calib, world.repo)
    assert "## 5. What the numbers do not show" in text


def test_a_rerun_gives_identical_summary_bytes_and_writes_only_the_calib_dir(world):
    assert run_record(world) == 0

    def snapshot():
        return {p.relative_to(world.tmp).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
                for p in world.tmp.rglob("*") if p.is_file() and world.calib not in p.parents}
    before = snapshot()
    mc.summarise(world.calib, world.repo)
    first = (world.calib / "summary.md").read_bytes()
    mc.summarise(world.calib, world.repo)
    assert (world.calib / "summary.md").read_bytes() == first
    assert b"\r\n" not in first
    assert snapshot() == before
    meta = json.loads((world.calib / "meta.json").read_text(encoding="utf-8"))
    assert meta["summary"]["sha256"] == mc.sha256_bytes(first)
    paths = {x["path"]: x["sha256"] for x in meta["inputs"]}
    rel = world.calib.relative_to(world.repo).as_posix()
    assert paths[f"{rel}/recheck-10.jsonl"] == mc.sha256_bytes((world.calib / "recheck-10.jsonl").read_bytes())
    assert paths["results/diag/diag-20261007/recheck-2.jsonl"]
    assert meta["git_commit"] is None and meta["git_dirty_tracked"] is None  # the fixture is no git repository
    assert meta["git_untracked_code"] is None and meta["git_note"].startswith("not read: ")
    assert "summary.md" not in json.dumps(meta["inputs"]) and meta["created_utc"]


# ----------------------------------------------------------------------------------------------------------- git
def test_git_state_outside_a_repository_is_none_with_a_note(tmp_path):
    st = mc.git_state(tmp_path)
    assert (st["git_commit"], st["git_dirty_tracked"], st["git_untracked_code"]) == (None, None, None)
    assert st["git_note"].startswith("not read: ")


@pytest.mark.skipif(shutil.which("git") is None or not (mc.REPO_ROOT / ".git").exists(), reason="needs a git checkout")
def test_git_state_of_this_repository_is_the_runners_rule():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=mc.REPO_ROOT, capture_output=True, text=True).stdout.strip()
    st, ref = mc.git_state(mc.REPO_ROOT), gitstate.git_state(mc.REPO_ROOT)
    assert st["git_commit"] == head == ref["git_commit"]
    assert (st["git_dirty_tracked"], st["git_untracked_code"]) == (ref["git_dirty_tracked"], ref["git_untracked_code"])
