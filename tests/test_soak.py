"""analysis/soak.py on synthetic records, with the expected numbers worked out by hand. No Docker, no machine queries
(the conditions parser gets canned outputs; the worker loop gets a fake sandbox and a fake clock).

The synthetic run (UTC; T0 = 2026-10-12 01:00, 80 minutes, deadline 02:20; minutes from T0):

| bin | predict calls (end minute: inner s; call = inner + 10) | train calls (inner / call) | session | flag |
|---|---|---|---|---|
| 0 | 3: 10, 6: 12, 9: 11 | 1: 2.0 / 4.0, 2: 2.2 / 4.2 | A | |
| 1 | 10 (exactly on the boundary): 13, 13: 12, 16: 14 | | A | |
| 2 | 22: 12, 25: 13, 28: failed (timeout) | | A | |
| 3 | 31: 15, 34: 15 (A's last call) | | A | gap (01:34-01:42) |
| 4 | 45: 16, 48: 16 | | B (starts 01:42) | gap |
| 5 | 52: 14, 56: 30 | | B | in use (01:55-01:58) |
| 6 | 62: 14, 65: 16 | 61: 2.2 / 4.4 | B | |
| 7 | 72: 15, 80 minus 1 us: 15 | 71: 2.6 / 4.8 | B | |
| 8 | 80 (exactly the deadline): 50, 81: 50 | | B | after the deadline |

Headline, predict inner: last hour [01:20, 02:20) without bins 3-5 = bins 2, 6, 7: 12, 13, 14, 16, 15, 15 (median
14.5) over the first 10 minutes' 10, 12, 11 (median 11) = 1.318; call 24.5 / 21 = 1.167. Train inner 2.4 / 2.1 =
1.143, call 4.6 / 4.1 = 1.122. Left out: 6 ok predict calls in flagged bins, 1 failed, 2 after the deadline.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import machine_calibration as mc
from analysis import soak

T0 = datetime(2026, 10, 12, 1, 0, tzinfo=timezone.utc)
RUN = "heavy-test"


def at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def rec(end: datetime, step: str, inner: float | None, call: float | None = None, ok: bool = True, worker: int = 0,
        session: str = "A", p: int = 0) -> dict:
    c = (inner + 10 if step == "predict" else 2.0) if call is None and inner is not None else (call or 30.0)
    return {"utc_start": (end - timedelta(seconds=c)).isoformat(), "utc_end": end.isoformat(), "session": session,
            "worker": worker, "pass": p, "step": step, "call_seconds": c, "docker_seconds": c - 0.5,
            "inner_seconds": inner, "exit_reason": "ok" if ok else "timeout"}


PREDICT = [  # (end, inner, worker, session); None = failed
    (at(3), 10, 0, "A"), (at(6), 12, 1, "A"), (at(9), 11, 0, "A"),
    (at(10), 13, 1, "A"), (at(13), 12, 0, "A"), (at(16), 14, 1, "A"),
    (at(22), 12, 0, "A"), (at(25), 13, 1, "A"), (at(28), None, 0, "A"),
    (at(31), 15, 1, "A"), (at(34), 15, 0, "A"),
    (at(45), 16, 0, "B"), (at(48), 16, 1, "B"),
    (at(52), 14, 0, "B"), (at(56), 30, 1, "B"),
    (at(62), 14, 0, "B"), (at(65), 16, 1, "B"),
    (at(72), 15, 0, "B"), (at(80) - timedelta(microseconds=1), 15, 1, "B"),
    (at(80), 50, 0, "B"), (at(81), 50, 1, "B"),
]
TRAIN = [(at(1), 2.0, 4.0, "A"), (at(2), 2.2, 4.2, "A"), (at(61), 2.2, 4.4, "B"), (at(71), 2.6, 4.8, "B")]

CPU_SETS = [{"group": 0, "logical_processor_index": i, "efficiency_class": e, "scheduling_class": s}
            for i, e, s in ((0, 1, 2), (1, 1, 2), (2, 0, 1), (14, 0, 0))]
HDR = "(PDH-CSV 4.0) (Eastern Daylight Time)(240)"  # UTC = local + 240 minutes
TP_COLS = [r"\\HOST\Processor Information(0,0)\% Processor Time", r"\\HOST\Processor Information(0,0)\% Processor Utility",
           r"\\HOST\Processor Information(0,0)\Actual Frequency", r"\\HOST\Processor Information(0,1)\% Processor Time",
           r"\\HOST\Processor Information(0,1)\Actual Frequency", r"\\HOST\Processor Information(0,2)\% Processor Time",
           r"\\HOST\Processor Information(0,2)\Processor Frequency",
           r"\\HOST\Processor Information(0,2)\% Processor Performance",
           r"\\HOST\Processor Information(0,14)\% Processor Time", r"\\HOST\Processor Information(0,14)\Actual Frequency",
           r"\\HOST\Processor Information(_Total)\% Processor Time"]
TP_ROWS = [["10/11/2026 20:59:30.000", "99", "99", "9999", "99", "9999", "99", "9999", "99", "99", "9999", "1"],  # before T0
           ["10/11/2026 21:00:30.000", "50", "60", "4000", "30", "3000", "20", "3000", "50", "10", "1000", "1"],
           ["10/11/2026 21:05:30.000", "70", "80", "4400", " ", "3200", "40", "3000", "100", "30", "1200", "1"],
           ["10/11/2026 21:10:00.000", "90", "100", "5000", "10", "2000", "60", "2000", "100", "50", "1500", "1"]]
MEM_COLS = [r"\\HOST\Process(vmmemWSL)\Private Bytes", r"\\HOST\Memory\Committed Bytes", r"\\HOST\Memory\Commit Limit",
            r"\\HOST\Memory\% Committed Bytes In Use"]
G = 2 ** 30
MEM_ROWS = [["10/11/2026 21:00:10.000", str(3 * G), str(20 * G), str(40 * G), "50"],
            ["10/11/2026 21:05:10.000", str(5 * G), str(22 * G), str(40 * G), "55"],
            ["10/11/2026 21:10:10.000", str(4 * G), str(24 * G), str(40 * G), "60"],
            ["10/11/2026 21:15:10.000", " ", str(24 * G), str(40 * G), "60"]]


def csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buf = io.StringIO()
    csv.writer(buf, quoting=csv.QUOTE_ALL, lineterminator="\r\n").writerows([header, *rows])
    return buf.getvalue().encode("utf-8")


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")


def canned_conditions(utc: str) -> dict:
    raw = {k: {"cmd": k, "rc": 0, "out": v, "err": ""} for k, v in (
        ("power_plan", "Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)"),
        ("power_overlay_ac", "    ActiveOverlayAcPowerScheme    REG_SZ    ded574b5-45a0-4f42-8737-46345c09c238"),
        ("battery", '{"BatteryStatus":2,"EstimatedChargeRemaining":100}'))}
    wc = {"path": "~\\.wslconfig", "text": "[wsl2]\nmemory=20GB"}
    return {"utc": utc, "wslconfig": wc, **raw, "parsed": soak.parse_conditions(raw, wc)}


@pytest.fixture
def world(tmp_path):
    raw = tmp_path / "results" / "raw" / "soak" / RUN
    raw.mkdir(parents=True)
    write_jsonl(raw / "sessions.jsonl", [
        {"event": "start", "session": "A", "utc": T0.isoformat(), "workers": 2, "minutes": 80, "seed": 0,
         "deadline": at(80).isoformat(), "git_commit": "abc1234def", "git_dirty_tracked": False,
         "git_untracked_code": False, "model": soak.MODEL, "n_train": 3000, "n_predict": 1000000,
         "card": {"instance": "pool-000", "card_hash": "46cf0c0a7d4ca871"}, "image_id": "sha256:e18dbe7d7c65",
         "limits": {"cpus": 1.0, "memory": "3g", "train_seconds": 900.0, "predict_timeout_s": 1800.0}},
        {"event": "start", "session": "B", "utc": at(42).isoformat(), "workers": 2, "minutes": 80, "seed": 0,
         "deadline": at(80).isoformat(), "git_commit": "abc1234def", "git_dirty_tracked": False,
         "git_untracked_code": False},
        {"event": "end", "session": "B", "utc": at(82.5).isoformat(), "exit_reason": "deadline",
         "worker_exit_codes": {"0": 0, "1": 0}}])
    by_worker = {0: [], 1: []}
    for end, inner, w, s in PREDICT:
        by_worker[w].append(rec(end, "predict", inner, ok=inner is not None, worker=w, session=s))
    for end, inner, call, s in TRAIN:
        by_worker[0].append(rec(end, "train", inner, call, session=s))
    for w, rs in by_worker.items():
        write_jsonl(raw / f"worker-{w}.jsonl", sorted(rs, key=lambda r: r["utc_end"]))
    with (raw / "worker-1.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"utc_start": "2026-10-12T02:2')  # a torn last line
    (raw / "typeperf.csv").write_bytes(csv_bytes([HDR, *TP_COLS], TP_ROWS))
    (raw / "typeperf-B.csv").write_bytes(csv_bytes([HDR, *TP_COLS], [
        ["10/11/2026 22:02:00.000", "80", "90", "4500", "80", "4500", "50", "4000", "50", "20", "1100", "1"]]))
    (raw / "memory.csv").write_bytes(csv_bytes([HDR, *MEM_COLS], MEM_ROWS))
    mc.write_json(raw / "conditions-A-start.json", canned_conditions(T0.isoformat()))
    calib = tmp_path / "calib"
    calib.mkdir()
    mc.write_json(calib / "machine.json", {"cpu_sets": CPU_SETS, "power_mode": "Best performance",
                                           "notes": {"power_overlay_ac": "ded574b5-45a0-4f42-8737-46345c09c238 (x)"}})
    return SimpleNamespace(root=tmp_path, raw=raw, calib=calib, out=tmp_path / "results" / "soak" / RUN)


def summarise(w, notes=(("in_use", "01:55-01:58"),)):
    return soak.summarise(RUN, list(notes), w.calib, repo_root=w.root)


def bins_of(w) -> list[dict]:
    return list(csv.DictReader(io.StringIO((w.out / "bins.csv").read_text(encoding="utf-8"))))


# ----------------------------------------------------------------------------------------------- summary arithmetic
def test_bins_flags_and_boundaries(world):
    summarise(world)
    rows = bins_of(world)
    assert [r["bin"] for r in rows] == [str(i) for i in range(9)]
    assert [r["flags"] for r in rows] == ["", "", "", "gap", "gap", "in use", "", "", "after the deadline"]
    pick = lambda r, *keys: tuple(r[k] for k in keys)
    # bin 0: 3 predicts (10, 12, 11), 2 trains (2.0, 2.2)
    assert pick(rows[0], "predict_ok", "predict_median_inner_s", "predict_median_call_s") == ("3", "11.000", "21.000")
    assert pick(rows[0], "train_ok", "train_median_inner_s", "train_median_call_s") == ("2", "2.100", "4.100")
    assert rows[0]["workers"] == "2" and rows[0]["predict_inner_ratio"] == "1.000"
    # a call ending exactly at T0 + 10 min belongs to bin 1; one 1 us before T0 + 80 min to bin 7; one at the deadline to 8
    assert pick(rows[1], "predict_ok", "predict_median_inner_s", "predict_inner_ratio") == ("3", "13.000", "1.182")
    assert rows[1]["predict_call_ratio"] == f"{23 / 21:.3f}"
    assert pick(rows[2], "predict_ok", "predict_failed", "predict_median_inner_s") == ("2", "1", "12.500")
    assert rows[7]["predict_ok"] == "2" and rows[8]["predict_ok"] == "2"
    assert rows[1]["train_ok"] == "0" and rows[1]["train_median_inner_s"] == "" and rows[1]["train_inner_ratio"] == ""
    assert (rows[3]["from_min"], rows[3]["to_min"], rows[3]["from_utc"]) == ("30.0", "40.0", "2026-10-12 01:30:00")


def test_headline_numbers_and_exclusions(world):
    text = summarise(world)
    assert "| predict | inner | 3 | 11.000 | 6 | 14.500 | 1.318 |" in text
    assert "| predict | call | 3 | 21.000 | 6 | 24.500 | 1.167 |" in text
    assert "| train | inner | 2 | 2.100 | 2 | 2.400 | 1.143 |" in text
    assert "| train | call | 2 | 4.100 | 2 | 4.600 | 1.122 |" in text
    assert ("train: 0 ok calls in flagged bins in the first window and 0 in the last, 0 failed calls; predict: 0 ok calls "
            "in flagged bins in the first window and 6 in the last, 1 failed calls; 2 calls ended at or after the "
            "deadline") in text
    assert "the last window is the calls ending in [2026-10-12 01:20:00, 2026-10-12 02:20:00) UTC" in text
    # the gap from session A's last call (01:34) to B's start (01:42), and the note's interval
    assert "2026-10-12 01:34:00 to 2026-10-12 01:42:00 UTC (8.0 min)" in text
    assert "`01:55-01:58` = 2026-10-12 01:55:00 to 2026-10-12 01:58:00" in text
    assert "| A | 2026-10-12 01:00:00 | no end record | 2026-10-12 01:34:00 |" in text
    assert "| B | 2026-10-12 01:42:00 | 2026-10-12 02:22:30 | 2026-10-12 02:21:00 | deadline | 2 | 0: 0, 1: 0 |" in text
    assert "worker files 1" in text  # the torn line is counted, not fatal


def test_headline_function_direct(world):
    calls = [c for p in sorted(world.raw.glob("worker-*.jsonl")) for c in map(soak.norm_call, soak.read_jsonl(p)[0])]
    tl = soak.timeline(soak.read_jsonl(world.raw / "sessions.jsonl")[0], calls)
    assert tl["t0"] == T0 and tl["deadline"] == at(80) and tl["end"] == at(80) and tl["gaps"] == [(at(34), at(42))]
    rows = soak.bin_rows(calls, tl, [(at(55), at(58))])
    h = soak.headline(calls, tl, rows)
    assert h["predict"]["inner"]["ratio"] == pytest.approx(14.5 / 11)
    assert h["predict"]["call"]["ratio"] == pytest.approx(24.5 / 21)
    assert h["train"]["inner"]["ratio"] == pytest.approx(2.4 / 2.1)
    assert h["train"]["call"]["ratio"] == pytest.approx(4.6 / 4.1)
    assert (h["predict"]["last"]["excluded"], h["predict"]["last"]["failed"], h["after_deadline"]) == (6, 1, 2)
    lo, hi = h["predict"]["inner"]["ci"]
    assert 12 / 12 <= lo <= hi <= 16 / 10  # within the extremes of the resampled medians
    assert not h["early_end"] and not h["overlap"]


def test_first_passes_against_the_last_hour():
    """Exploratory section. Two workers; predict inner (call = inner + 10):
    - pass 0 ends at minutes 2 and 2.5: 8, 9 (median 8.5; calls 18, 19: 18.5);
    - pass 1 at 4 and 4.5: 10, 12 (passes 0-1: 8, 9, 10, 12, median 9.5; calls 18-22: 19.5);
    - pass 2 at 6: 13, and a failed one at 5; pass 3 at 12 and 14 (bin 1): 11, 11;
    - the last hour [20, 80): 15 at every odd minute (30 calls), and a restart's pass 0 (session B) at 50: 1.0, which
      is not a first pass of the first session. Last-hour median 15 (call 25).
    Bin 0's ok predicts 8, 9, 10, 12, 13 (median 10; call 20); bin 1's 11, 11 (call 21): ratios 1.100 and 1.050."""
    def mk(m, x, w, p, s="A", ok=True):
        return soak.norm_call(rec(at(m), "predict", x, ok=ok, worker=w, session=s, p=p))
    calls = [mk(2, 8.0, 0, 0), mk(2.5, 9.0, 1, 0), mk(4, 10.0, 0, 1), mk(4.5, 12.0, 1, 1), mk(6, 13.0, 0, 2),
             mk(5, None, 1, 2, ok=False), mk(12, 11.0, 0, 3), mk(14, 11.0, 1, 3),
             *[mk(m, 15.0, m % 2, 10 + m) for m in range(21, 80, 2)], mk(50, 1.0, 0, 0, s="B")]
    records = [{"event": "start", "session": "A", "utc": T0.isoformat(), "workers": 2, "minutes": 80,
                "deadline": at(80).isoformat()}]
    tl = soak.timeline(records, calls)
    rows = soak.bin_rows(calls, tl, [])
    h = soak.headline(calls, tl, rows)
    fp = soak.first_passes(calls, tl, rows)
    assert fp[("predict", "pass 0")]["inner"] == {"n": 2, "median": 8.5}
    assert fp[("predict", "pass 0")]["last_end"] == at(2.5)
    assert fp[("predict", "passes 0-1")]["inner"] == {"n": 4, "median": 9.5}
    assert fp[("predict", "passes 0-1")]["call"] == {"n": 4, "median": 19.5}
    assert fp[("predict", "passes 0-1")]["last_end"] == at(4.5)
    assert fp[("train", "pass 0")] == {"last_end": None, "inner": {"n": 0, "median": None},
                                       "call": {"n": 0, "median": None}}
    assert h["predict"]["inner"]["last"] == 15.0 and h["predict"]["call"]["last"] == 25.0
    text = "\n".join(soak.s_first_passes({"tl": tl, "headline": h, "first_passes": fp, "bins": rows}))
    assert text.startswith("## Exploratory: the first passes")
    assert ("(bin 1's predict medians are already 1.100 (inner) and 1.050 (call) times bin 0's); this section shows "
            "how much faster (or slower) the very first calls were.") in text
    assert "the first session's (A) first pass of every worker (pass 0)" in text
    for row in ("| predict | inner | pass 0 | 2 | 8.500 | 2026-10-12 01:02:30 | 2.5 | 15.000 | 1.765 |",  # 15 / 8.5
                "| predict | inner | passes 0-1 | 4 | 9.500 | 2026-10-12 01:04:30 | 4.5 | 15.000 | 1.579 |",  # 15 / 9.5
                "| predict | call | pass 0 | 2 | 18.500 | 2026-10-12 01:02:30 | 2.5 | 25.000 | 1.351 |",  # 25 / 18.5
                "| train | inner | pass 0 | 0 | - | - | - | - | - |"):
        assert row in text, row


def test_first_passes_in_the_summary(world):
    """In the fixture every call is pass 0. Session A's ok predicts outside the gap bin 3: 10, 12, 11, 13, 12, 14, 12,
    13 (median 12, the last ending at minute 25), against the last hour's 14.5: 1.208. Train: 2.0 and 2.2 (2.1) against
    2.4: 1.143."""
    text = summarise(world)
    sec = text[text.index("## Exploratory: the first passes"):text.index("## Processors per bin")]
    assert text.index("## Headline") < text.index("## Calls per") < text.index("## Exploratory: the first passes")
    assert "| predict | inner | pass 0 | 8 | 12.000 | 2026-10-12 01:25:00 | 25.0 | 14.500 | 1.208 |" in sec
    assert "| predict | inner | passes 0-1 | 8 | 12.000 |" in sec
    assert "| train | inner | pass 0 | 2 | 2.100 | 2026-10-12 01:02:00 | 2.0 | 2.400 | 1.143 |" in sec
    assert "Exploratory, outside the brief; the headline above stays the headline." in sec


def test_the_summary_wording(world):
    text = summarise(world)
    for s in ("A ratio above 1 means the later calls took longer (slower).",
              "| last / first | bootstrap 2.5-97.5% |",
              "The interval is how far the ratio of medians moves when each window's calls are resampled as if "
              "independent. Calls running at the same time share the machine, and the first window's workers ran in "
              "step, so it is likely too narrow. It is not a confidence interval or a guarantee. Its upper end mostly "
              "reflects the first window's 2-3 calls.",  # train 2, predict 3
              "`% Processor Utility` counts work relative to the nominal (base) clock, so it exceeds 100 when cores run "
              "above base.",
              "Sample times are converted to UTC by the bias in each CSV's header, keeping their fractional seconds, "
              "and each sample is placed in the bin its timestamp falls in.",
              "are averages over the interval before the timestamp",
              "The samples column counts typeperf rows, each CSV's first row included.",
              "Each memory sample is a reading at its timestamp, not an average over the interval before it",
              "(BatteryStatus 2 means on AC power, as Windows reports it)",
              "- Whether 2 containers at their 3 GB limit each (6 GB) fit in WSL's memory (`memory=20GB` in .wslconfig, "
              "the conditions above). This run's model peaked WSL at 5.00 GiB.",
              "and measuring real proposals at 6 needs a change to N_SLOTS, a reviewed proposal for the researcher "
              "after G1 (docs/h285-g1-runs.md §5).",
              "later they drift apart, so the first window differs from the last in more than temperature.",
              "- Whether the machine was cool at the start is not recorded here (idle time before the run is not "
              "measured). Bins are flagged in use only where the researcher's notes say so",
              "The run chooses nothing: the slot count, scaling the time limits and the prompt's figures, spend "
              "accounting on the 285H and running the grid on the 285H alone stay with the researcher at G1."):
        assert s in text, s
    assert "95% interval" not in text and "bin 0 has fewer samples" not in text
    assert "No bin is flagged in use because no note was given, not because idleness was checked." in summarise(
        world, notes=())


def test_early_end_counts_back_from_the_last_call():
    calls = [soak.norm_call(rec(at(m), "predict", x)) for m, x in ((3, 10), (6, 10), (70, 12), (95, 13))]
    records = [{"event": "start", "session": "A", "utc": T0.isoformat(), "deadline": at(120).isoformat()}]
    tl = soak.timeline(records, calls)
    assert tl["end"] == at(95)
    h = soak.headline(calls, tl, soak.bin_rows(calls, tl, []))
    assert h["early_end"] and h["predict"]["inner"]["n_last"] == 2 and h["predict"]["inner"]["ratio"] == pytest.approx(1.25)


def test_no_calls_flag_and_no_start_record(tmp_path):
    calls = [soak.norm_call(rec(at(m), "predict", 10.0)) for m in (5, 35)]
    tl = soak.timeline([{"event": "start", "session": "A", "utc": T0.isoformat(), "deadline": at(60).isoformat()}], calls)
    rows = soak.bin_rows(calls, tl, [])
    assert [r["flags"] for r in rows] == [[], ["no calls"], ["no calls"], []]
    raw = tmp_path / "results" / "raw" / "soak" / RUN
    raw.mkdir(parents=True)
    text = soak.summarise(RUN, [], tmp_path / "calib", repo_root=tmp_path)
    assert "nothing to summarise" in text and not (tmp_path / "results" / "soak" / RUN / "bins.csv").exists()


def test_a_deadline_inside_a_bin_keeps_its_earlier_calls():
    """--minutes 125: bin 12 [120, 130) holds the deadline. Its calls ending before the deadline count in the last
    window; only the bin starting at or after the deadline is "after the deadline", and neither flag excludes a call."""
    calls = [soak.norm_call(rec(at(m), "predict", 20.0 if m in (121, 123) else 10.0 if m < 10 else 12.0))
             for m in range(1, 132, 2)]  # one worker, a call ending every 2 minutes at odd minutes 1..131
    records = [{"event": "start", "session": "A", "utc": T0.isoformat(), "workers": 1, "minutes": 125,
                "deadline": at(125).isoformat()}]
    tl = soak.timeline(records, calls)
    assert tl["end"] == at(125)
    rows = soak.bin_rows(calls, tl, [])
    assert [r["flags"] for r in rows] == [[]] * 12 + [["deadline inside"], ["after the deadline"]]
    h = soak.headline(calls, tl, rows)
    # the last window [65, 125): calls ending at 65, 67, ..., 123 = 30 calls, 121 and 123 among them; none left out
    assert h["predict"]["inner"]["n_last"] == 30 and h["predict"]["last"]["excluded"] == 0
    assert h["predict"]["inner"]["n_first"] == 5 and h["predict"]["inner"]["ratio"] == pytest.approx(1.2)
    assert h["after_deadline"] == 4 and h["fewer_workers"] == []  # 125, 127, 129, 131


def test_fewer_workers_are_flagged_and_warned_not_left_out():
    """Two workers; worker 1 dies after its call ending at minute 38. Bins 4-11 (wholly inside the run, no gap) have one
    worker: flagged, kept in the headline, and the headline warns about those in the windows (6-11)."""
    calls = [soak.norm_call(rec(at(m), "predict", 10.0, worker=0)) for m in range(1, 122, 2)]
    calls += [soak.norm_call(rec(at(m), "predict", 10.0, worker=1)) for m in range(2, 39, 2)]
    records = [{"event": "start", "session": "A", "utc": T0.isoformat(), "workers": 2, "minutes": 120,
                "deadline": at(120).isoformat()}]
    tl = soak.timeline(records, calls)
    rows = soak.bin_rows(calls, tl, [])
    assert [r["workers"] for r in rows] == [2] * 4 + [1] * 9
    assert [r["flags"] for r in rows] == [[]] * 4 + [["fewer workers"]] * 8 + [["after the deadline"]]
    h = soak.headline(calls, tl, rows)
    assert h["fewer_workers"] == [6, 7, 8, 9, 10, 11]
    assert h["predict"]["last"]["excluded"] == 0 and h["predict"]["inner"]["n_last"] == 30
    text = "\n".join(soak.s_headline({"tl": tl, "headline": h}))
    assert "Warning: in bins 6, 7, 8, 9, 10, 11 of the windows fewer workers had a call than the run's 2" in text


def test_an_empty_window_says_the_headline_is_not_defined(world):
    text = summarise(world, notes=(("in_use", "01:00-01:05"),))  # bin 0, the whole first window, in use
    # the last window without bins 3-4 (gap; bin 5 is not in use here): 12, 13, 14, 30, 14, 16, 15, 15 -> 14.5
    assert ("Not defined, because a window holds no usable call (none ended there, or all were in flagged bins or "
            "failed): train inner (first window 0 usable calls, last window 2); train call (first window 0 usable "
            "calls, last window 2); predict inner (first window 0 usable calls, last window 8); predict call") in text
    assert "| predict | inner | 0 | - | 8 | 14.500 | - | - |" in text
    assert "Not defined" not in summarise(world)


def test_run_ids_are_folder_names():
    for bad in ("C:/Users/x/e2e", "../heavy", "a/b", "a\\b", "..", ".hidden", "", "x" * 101):
        with pytest.raises(SystemExit):
            soak.parser().parse_args(["summarise", "--run-id", bad])
        assert not soak.valid_run_id(bad)
    for good in ("heavy-20261012-h285", "smoke2-20261011-h285", "a.b_c"):
        assert soak.parser().parse_args(["run", "--run-id", good]).run_id == good
        assert soak.parser().parse_args(["worker", "--run-id", good, "--k", "0", "--seed", "0", "--deadline", "x"])
    with pytest.raises(ValueError, match="folder name"):
        soak.summarise("C:/elsewhere/e2e", [], None)


def test_run_refuses_while_sandbox_containers_run(tmp_path, monkeypatch, capsys):
    ps = {("docker", "ps", "--format", "{{.Names}}"): b"bl-pred-0a1b-123456\nother\nbl-train-0a1b\n"}
    assert soak.live_containers(fake_run(ps)) == ["bl-pred-0a1b-123456", "bl-train-0a1b"]
    assert soak.live_containers(fake_run({})) is None  # docker could not answer
    assert soak.live_containers(fake_run({k: b"\n" for k in ps})) == []
    monkeypatch.setattr(soak, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(soak, "live_containers", lambda *a, **k: ["bl-pred-0a1b-123456"])
    monkeypatch.setattr(soak, "run_session", lambda *a, **k: pytest.fail("a session started"))
    a = SimpleNamespace(run_id=RUN, workers=2, minutes=5, seed=0, calib_dir="calib")
    assert soak.run(a) == 1
    assert "refused: sandbox containers are still running (bl-pred-0a1b-123456)" in capsys.readouterr().out
    assert not (tmp_path / soak.RAW_DIR / RUN / "sessions.jsonl").exists()
    monkeypatch.setattr(soak, "live_containers", lambda *a, **k: None)  # docker down: the run is not refused for it
    monkeypatch.setattr(soak, "run_session", lambda a, out, plan: 0)
    assert soak.run(a) == 0


def test_bootstrap_is_deterministic():
    a, b = [12.0, 13, 14, 16, 15, 15], [10.0, 12, 11]
    assert soak.bootstrap_ratio(a, b, [soak.BOOT_SEED, 1, 0]) == soak.bootstrap_ratio(a, b, [soak.BOOT_SEED, 1, 0])
    g = np.random.default_rng(5)
    big_a, big_b = list(g.normal(14, 2, 60)), list(g.normal(11, 2, 40))
    one = soak.bootstrap_ratio(big_a, big_b, [soak.BOOT_SEED, 1, 0])
    assert one == soak.bootstrap_ratio(big_a, big_b, [soak.BOOT_SEED, 1, 0])
    assert one != soak.bootstrap_ratio(big_a, big_b, [soak.BOOT_SEED, 1, 1])  # the seed is what fixes it
    assert one[0] < np.median(big_a) / np.median(big_b) < one[1]
    assert soak.bootstrap_ratio([], b, 0) is None


def test_summary_is_byte_identical_on_a_rerun(world):
    summarise(world)
    first = {n: (world.out / n).read_bytes() for n in ("summary.md", "bins.csv")}
    meta1 = json.loads((world.out / "meta.json").read_text(encoding="utf-8"))
    summarise(world)
    assert {n: (world.out / n).read_bytes() for n in ("summary.md", "bins.csv")} == first
    assert b"\r\n" not in first["summary.md"] and b"\r\n" not in first["bins.csv"]
    meta = json.loads((world.out / "meta.json").read_text(encoding="utf-8"))
    assert meta["outputs"] == meta1["outputs"]
    assert meta["outputs"]["summary.md"]["sha256"] == hashlib.sha256(first["summary.md"]).hexdigest()
    inputs = {x["path"]: x["sha256"] for x in meta["inputs"]}
    w0 = f"results/raw/soak/{RUN}/worker-0.jsonl"
    assert inputs[w0] == hashlib.sha256((world.raw / "worker-0.jsonl").read_bytes()).hexdigest()
    assert "calib/machine.json" in inputs and f"results/raw/soak/{RUN}/conditions-A-start.json" in inputs
    assert meta["first_start_utc"] == T0.isoformat() and meta["deadline_utc"] == at(80).isoformat()
    assert meta["last_end_utc"] == at(82.5).isoformat()
    assert "conditions-A-start.json" in meta["conditions"] and len(meta["sessions"]) == 3
    assert meta["notes"] == [{"key": "in_use", "value": "01:55-01:58"}]
    assert {"git_commit", "git_dirty_tracked", "git_untracked_code", "created_utc"} <= set(meta)


def test_in_use_parsing():
    t0 = datetime(2026, 10, 11, 23, 30, tzinfo=timezone.utc)
    t1 = t0 + timedelta(hours=3)
    day = lambda d, h, m: datetime(2026, 10, d, h, m, tzinfo=timezone.utc)
    assert soak.parse_in_use("23:50-00:10", t0, t1) == [(day(11, 23, 50), day(12, 0, 10))]
    assert soak.parse_in_use("01:00-01:30", t0, t1) == [(day(12, 1, 0), day(12, 1, 30))]
    assert soak.parse_in_use("12:00-12:30", t0, t1) == []
    with pytest.raises(ValueError):
        soak.parse_in_use("1:00 to 2:00", t0, t1)
    with pytest.raises(ValueError):
        soak.parse_in_use("25:00-26:00", t0, t1)


# ----------------------------------------------------------------------------------------------------- typeperf
def test_typeperf_by_class():
    classes = soak.core_classes({"cpu_sets": CPU_SETS})
    assert classes == {"0,0": "performance", "0,1": "performance", "0,2": "efficient", "0,14": "low-power"}
    tp = soak.typeperf_by_bin({"typeperf.csv": csv_bytes([HDR, *TP_COLS], TP_ROWS)}, T0, 2, classes)
    c = tp["cells"]
    # bin 0: performance busy (50 + 70 + 30) / 3 (the blank is missing), utility (60 + 80) / 2, clock (4000+4400+3000+3200)/4
    assert c[(0, "performance")]["busy"] == pytest.approx(50.0)
    assert c[(0, "performance")]["util"] == pytest.approx(70.0)
    assert c[(0, "performance")]["clock"] == pytest.approx(3650.0)
    assert c[(0, "performance")]["procs"] == 2
    # efficient: no Actual Frequency, so Processor Frequency x % Processor Performance / 100: 1500 and 3000
    assert c[(0, "efficient")]["busy"] == pytest.approx(30.0) and c[(0, "efficient")]["clock"] == pytest.approx(2250.0)
    assert c[(0, "efficient")]["util"] is None
    assert c[(0, "low-power")]["busy"] == pytest.approx(20.0) and c[(0, "low-power")]["clock"] == pytest.approx(1100.0)
    # the sample at local 21:10:00 is UTC 01:10:00, the first second of bin 1
    assert c[(1, "performance")]["busy"] == pytest.approx(50.0) and c[(1, "performance")]["clock"] == pytest.approx(3500.0)
    assert c[(1, "low-power")]["clock"] == pytest.approx(1500.0)
    assert tp["samples"] == {0: 2, 1: 1} and tp["outside"] == 1
    assert tp["classes"] == ["performance", "efficient", "low-power"]
    assert tp["sources"] == ["Actual Frequency", "Processor Frequency x % Processor Performance / 100"]


def test_sample_times_keep_their_fractional_seconds():
    hdr = HDR  # UTC = local + 240 minutes
    assert soak._sample_time("10/11/2026 21:10:00.481", hdr) == datetime(2026, 10, 12, 1, 10, 0, 481000, timezone.utc)
    assert soak._sample_time("10/11/2026 21:10:00", hdr) == datetime(2026, 10, 12, 1, 10, tzinfo=timezone.utc)
    assert soak._sample_time("10/11/2026 21:10:00.481", "(PDH-CSV 4.0)") is None  # no bias in the header
    assert soak._sample_time("garbled", hdr) is None and soak._sample_time("", hdr) is None


def test_samples_just_after_a_bin_edge_go_to_the_later_bin(world):
    """The run starts 0.181 s after a whole second, as the real run did (22:50:30.181), so bin 1 starts at
    01:10:00.181. A typeperf row and a memory row stamped 01:10:00.481, 0.3 s after that edge, belong to bin 1; with
    their times cut to the whole second (01:10:00) they fell into bin 0."""
    recs = soak.read_jsonl(world.raw / "sessions.jsonl")[0]
    recs[0]["utc"] = (T0 + timedelta(milliseconds=181)).isoformat()
    write_jsonl(world.raw / "sessions.jsonl", recs)
    (world.raw / "typeperf.csv").write_bytes(csv_bytes([HDR, *TP_COLS], [
        ["10/11/2026 21:09:30.000", *["10"] * len(TP_COLS)],    # 01:09:30.000: bin 0
        ["10/11/2026 21:10:00.481", *["90"] * len(TP_COLS)]]))  # 01:10:00.481: bin 1
    (world.raw / "memory.csv").write_bytes(csv_bytes([HDR, *MEM_COLS], [
        ["10/11/2026 21:09:59.900", str(3 * G), str(20 * G), str(40 * G), "50"],    # 01:09:59.900: bin 0
        ["10/11/2026 21:10:00.481", str(5 * G), str(22 * G), str(40 * G), "55"]]))  # 01:10:00.481: bin 1
    summarise(world)
    rows = bins_of(world)
    assert (rows[0]["typeperf_samples"], rows[0]["performance_busy_pct"]) == ("1", "10.0")
    assert (rows[1]["typeperf_samples"], rows[1]["performance_busy_pct"]) == ("1", "90.0")
    assert (rows[0]["vmmem_gib_max"], rows[0]["commit_pct_max"]) == ("3.00", "50.0")
    assert (rows[1]["vmmem_gib_max"], rows[1]["commit_pct_max"]) == ("5.00", "55.0")
    s, _ = soak.memory_samples({"memory.csv": (world.raw / "memory.csv").read_bytes()}, {})
    assert [x["t"].microsecond for x in s] == [900000, 481000]


def test_typeperf_files_merge_in_bins_csv(world):
    summarise(world)
    rows = bins_of(world)
    assert rows[0]["typeperf_samples"] == "2" and rows[0]["performance_busy_pct"] == "50.0"
    assert rows[0]["efficient_clock_mhz"] == "2250" and rows[0]["low_power_busy_pct"] == "20.0"
    assert rows[6]["typeperf_samples"] == "1" and rows[6]["performance_busy_pct"] == "80.0"  # from typeperf-B.csv
    assert rows[2]["typeperf_samples"] == "0" and rows[2]["performance_busy_pct"] == ""


# ------------------------------------------------------------------------------------------------------- memory
def test_memory_peaks():
    s, bad = soak.memory_samples({"memory.csv": csv_bytes([HDR, *MEM_COLS], MEM_ROWS)}, {})
    assert bad == {"bad_time": 0, "no_value": 0} and len(s) == 4
    vm, pct = soak.peak(s, "vmmem"), soak.peak(s, "pct")
    assert vm["value"] == 5 * G and vm["t"] == datetime(2026, 10, 12, 1, 5, 10, tzinfo=timezone.utc)
    assert (vm["first"], vm["last"], vm["n"], vm["by_src"]) == (3 * G, 4 * G, 3, {"typeperf": 3})
    assert pct["value"] == 60 and pct["t"] == datetime(2026, 10, 12, 1, 10, 10, tzinfo=timezone.utc)  # earliest of a tie
    # the fallback's row with a time but no value is "no value", not an unreadable time; a typeperf row of blanks too
    fallback = (b"utc,private_bytes,error\n2026-10-12T01:20:00+00:00,%d,\n2026-10-12T01:25:00+00:00,,no value\n"
                b"not a time,123,\n" % (6 * G))
    blank = csv_bytes([HDR, *MEM_COLS], [*MEM_ROWS, ["10/11/2026 21:20:10.000", " ", " ", " ", " "],
                                         ["garbled", "1", "1", "1", "1"]])
    s2, bad2 = soak.memory_samples({"memory.csv": blank}, {"vmmem.csv": fallback})
    assert soak.peak(s2, "vmmem")["value"] == 6 * G and bad2 == {"bad_time": 2, "no_value": 2}
    assert soak.peak(s2, "vmmem")["by_src"] == {"typeperf": 3, "get-process": 1}


def test_memory_from_the_conditions_records():
    """A session shorter than typeperf's 5-minute interval has no memory row; the conditions records' readings at its
    start and end are samples too."""
    def cond(utc, vm, pct):
        return {"utc": utc.isoformat(), "parsed": {"vmmem_private_bytes": vm, "commit_pct": pct,
                                                   "commit_limit_bytes": 40 * G, "committed_bytes": None}}
    header_only = csv_bytes([HDR, *MEM_COLS], [])
    conds = {"conditions-s-start.json": cond(T0, 2 * G, 55.0), "conditions-s-end.json": cond(at(4), 3 * G, 58.5),
             "conditions-x.json": {"utc": at(2).isoformat(), "parsed": {}}}  # no reading: no sample
    s, bad = soak.memory_samples({"memory.csv": header_only}, {}, conds)
    assert bad == {"bad_time": 0, "no_value": 0}
    assert [(x["t"], x["src"], x.get("vmmem"), x.get("pct")) for x in s] == [
        (T0, "conditions", 2 * G, 55.0), (at(4), "conditions", 3 * G, 58.5)]
    assert "committed" not in s[0] and s[0]["limit"] == 40 * G
    d = {"memory": s, "memory_bad": bad, "memory_files": {"memory.csv": header_only}, "vmmem_files": {}}
    text = "\n".join(soak.s_memory(d))
    assert ("peak 3.00 GiB at 2026-10-12 01:04:00 UTC; first sample 2.00 GiB, last 3.00 GiB (2 samples: 2 from the "
            "conditions records)") in text
    assert "peak 58.5 % at 2026-10-12 01:04:00 UTC (commit limit then 40.0 GiB)" in text
    none = "\n".join(soak.s_memory({**d, "memory": [], "memory_bad": {"bad_time": 0, "no_value": 0}}))
    assert "Not available: the memory CSVs hold no sample row (a session shorter than one interval has none)" in none
    absent = "\n".join(soak.s_memory({**d, "memory": [], "memory_files": {}}))
    assert "Not available: no memory CSV in the run folder, and no conditions record holds a reading." in absent
    one = soak.s_memory({**d, "memory": s[:1]})
    assert any("(1 sample: 1 from the conditions records)" in x for x in one)


def test_memory_in_summary(world):
    text = summarise(world)
    assert ("peak 5.00 GiB at 2026-10-12 01:05:10 UTC; first sample 3.00 GiB, last 4.00 GiB (3 samples: 3 from "
            "typeperf's memory CSVs)") in text
    assert ("peak 60.0 % at 2026-10-12 01:10:10 UTC (commit limit then 40.0 GiB); first 50.0 %, last 60.0 % "
            "(4 samples: 4 from typeperf's memory CSVs)") in text
    assert "Samples whose time could not be read" not in text and "no value" not in text
    rows = bins_of(world)
    assert rows[0]["vmmem_gib_max"] == "5.00" and rows[1]["commit_pct_max"] == "60.0"


# ------------------------------------------------------------------------------------------------------- worker
class Clock:
    def __init__(self, step_s: float = 20.0):
        self.t, self.step = T0, timedelta(seconds=step_s)

    def __call__(self) -> datetime:
        t = self.t
        self.t += self.step
        return t


def result(key: str, value: float, reason: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(exit_reason=reason, seconds=value + 1.0, returncode=0 if reason == "ok" else 1,
                           stderr_tail=f"[harness] {key}={value:.3f} x=1" if reason == "ok" else "boom")


class FakeSandbox:
    def __init__(self, root: Path, train_results=(), on_predict=None):
        self.root, self.n, self.log, self.cleaned = root, 0, [], []
        self.train_results, self.on_predict = list(train_results), on_predict

    def new_workdir(self) -> Path:
        self.n += 1
        d = self.root / f"wd{self.n}"
        d.mkdir()
        return d

    def train(self, wd, train_py, X, y, seed):
        self.log.append(("train", seed, train_py))
        r = self.train_results.pop(0) if self.train_results else result("fit_seconds", 0.5)
        if isinstance(r, Exception):
            raise r
        return r

    def predict(self, wd, X, n_classes, timeout=None):
        self.log.append(("predict", timeout, len(X), n_classes))
        if self.on_predict:
            self.on_predict()
        return result("predict_seconds", 2.5), np.zeros((len(X), n_classes))

    def cleanup(self, wd):
        self.cleaned.append(wd)


DATA = SimpleNamespace(train_X=np.zeros((4, 2)), train_y=np.zeros(4), big_X=np.zeros((7, 2)), n_classes=2)


def perf_counter():
    n = iter(range(10 ** 6))
    return lambda: 1.5 * next(n)


def test_worker_stops_at_the_deadline(tmp_path):
    sb, waits = FakeSandbox(tmp_path), []
    # each pass reads the clock 5 times (the check, start and end of 2 calls), 20 s apart: passes begin at 0, 100, 200 s
    why, n = soak.worker_loop(tmp_path, 1, 7, T0 + timedelta(seconds=300), "S", sb, DATA, clock=Clock(),
                              perf=perf_counter(), wait=waits.append)
    assert (why, n) == ("deadline", 3)
    recs = soak.read_jsonl(tmp_path / "worker-1.jsonl")[0]
    assert [(r["pass"], r["step"]) for r in recs] == [(0, "train"), (0, "predict"), (1, "train"), (1, "predict"),
                                                       (2, "train"), (2, "predict")]
    assert list(recs[0]) == ["utc_start", "utc_end", "session", "worker", "pass", "step", "call_seconds",
                             "docker_seconds", "inner_seconds", "exit_reason", "returncode"]
    assert {r["session"] for r in recs} == {"S"} and {r["worker"] for r in recs} == {1}
    assert [r["inner_seconds"] for r in recs[:2]] == [0.5, 2.5] and [r["docker_seconds"] for r in recs[:2]] == [1.5, 3.5]
    assert all(r["exit_reason"] == "ok" and r["call_seconds"] == 1.5 for r in recs)
    assert recs[0]["utc_start"] == (T0 + timedelta(seconds=20)).isoformat()
    assert recs[0]["utc_end"] == (T0 + timedelta(seconds=40)).isoformat()
    assert sb.log[0] == ("train", 7, soak.TRAIN_PY) and sb.log[1] == ("predict", soak.PREDICT_TIMEOUT_S, 7, 2)
    assert len(sb.cleaned) == 3 and waits == []
    assert "n_estimators=1000, num_leaves=31, random_state=seed, n_jobs=1, verbose=-1" in soak.TRAIN_PY


def test_worker_stops_on_a_stop_file(tmp_path):
    seen = []

    def on_predict():
        seen.append(1)
        if len(seen) == 2:
            (tmp_path / "STOP").write_text("", encoding="utf-8")

    sb = FakeSandbox(tmp_path, on_predict=on_predict)
    why, n = soak.worker_loop(tmp_path, 0, 0, T0 + timedelta(days=1), "S", sb, DATA, clock=Clock(),
                              perf=perf_counter(), wait=lambda s: None)
    assert (why, n) == ("stop_file", 2)
    assert len(soak.read_jsonl(tmp_path / "worker-0.jsonl")[0]) == 4  # the pass under way finishes


def test_worker_records_failures_and_goes_on(tmp_path):
    clock, waits = Clock(), []

    def wait(s):
        waits.append(s)
        clock.t += timedelta(seconds=s)

    sb = FakeSandbox(tmp_path, train_results=[result("fit_seconds", 0, "timeout"), OSError("disk full")],
                     on_predict=lambda: (tmp_path / "STOP").write_text("", encoding="utf-8"))
    why, n = soak.worker_loop(tmp_path, 2, 0, T0 + timedelta(days=1), "S", sb, DATA, clock=clock,
                              perf=perf_counter(), wait=wait, fail_pause=15)
    assert (why, n) == ("stop_file", 3)
    recs = soak.read_jsonl(tmp_path / "worker-2.jsonl")[0]
    assert [(r["pass"], r["step"], r["exit_reason"]) for r in recs] == [
        (0, "train", "timeout"), (1, "train", "exception"), (2, "train", "ok"), (2, "predict", "ok")]
    assert recs[0]["stderr_tail"] == "boom" and recs[0]["inner_seconds"] is None
    assert recs[1]["error"] == "OSError: disk full" and recs[1]["docker_seconds"] is None
    assert waits == [1.0] * 30 and len(sb.cleaned) == 3


def test_worker_after_the_deadline_does_nothing(tmp_path):
    sb = FakeSandbox(tmp_path)
    assert soak.worker_loop(tmp_path, 0, 0, T0, "S", sb, DATA, clock=Clock()) == ("deadline", 0)
    assert sb.n == 0 and not (tmp_path / "worker-0.jsonl").exists()


# --------------------------------------------------------------------------------------------- run: planning
def test_plan_session_first_and_restart(tmp_path):
    now = T0
    p = soak.plan_session([], 6, 120, 0, now, 123, tmp_path)
    assert p == {"session": "20261012T010000-123", "restart": False, "deadline": None, "typeperf_csv": "typeperf.csv",
                 "memory_csv": "memory.csv", "vmmem_csv": "vmmem.csv"}
    (tmp_path / "typeperf.csv").write_text("left over", encoding="utf-8")
    assert soak.plan_session([], 6, 120, 0, now, 123, tmp_path)["typeperf_csv"] == "typeperf-20261012T010000-123.csv"
    first = {"event": "start", "session": "s1", "utc": T0.isoformat(), "workers": 6, "minutes": 120, "seed": 0,
             "deadline": at(120).isoformat()}
    later = {"event": "start", "session": "s2", "utc": at(50).isoformat(), "workers": 6, "minutes": 120, "seed": 0,
             "deadline": at(170).isoformat()}  # a later session's own deadline field never moves the run's
    r = soak.plan_session([later, first], 6, 120, 0, at(70), 9, tmp_path)
    assert r["restart"] and r["deadline"] == at(120)
    assert (r["typeperf_csv"], r["memory_csv"]) == ("typeperf-20261012T021000-9.csv", "memory-20261012T021000-9.csv")
    with pytest.raises(soak.Refused, match="workers 6 \\(first session\\) vs 8"):
        soak.plan_session([first], 8, 120, 0, at(70), 9, tmp_path)
    with pytest.raises(soak.Refused, match="seed"):
        soak.plan_session([first], 6, 120, 1, at(70), 9, tmp_path)
    with pytest.raises(soak.Refused, match="has passed"):
        soak.plan_session([first], 6, 120, 0, at(120), 9, tmp_path)


@pytest.mark.parametrize("worker_codes, reason", [((0, 0), "deadline"), ((0, 1), "worker_failed")])
def test_run_session_records_with_everything_faked(tmp_path, monkeypatch, worker_codes, reason):
    from harness import gitstate
    popen, samplers = [], []

    class FakeProc:
        def __init__(self, args, **kw):
            popen.append((args, kw))
            self.pid, self.returncode = 1, worker_codes[len(popen) - 1]

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(soak.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(soak, "conditions", lambda *a, **k: {"utc": soak.now_utc().isoformat(), "parsed": {}})
    monkeypatch.setattr(soak, "vmmem_counter_ok", lambda *a, **k: True)
    monkeypatch.setattr(soak, "start_sampler", lambda cs, path, interval, count:
                        samplers.append((len(cs), path.name, interval, count)) or path.name)
    monkeypatch.setattr(soak, "stop_sampler", lambda p: {"rc": 0, "stopped": f"ctrl-break {p}"})
    monkeypatch.setattr(soak, "live_containers", lambda *a, **k: [])
    monkeypatch.setattr(soak.mc, "run_cmd", lambda args, **k: {"cmd": " ".join(args), "rc": 0, "out": "sha256:abc",
                                                               "err": ""})
    monkeypatch.setattr(gitstate, "git_state", lambda *a, **k: {"git_commit": "c0ffee", "git_dirty_tracked": False,
                                                                "git_untracked_code": False, "dirty_reasons": [],
                                                                "untracked_code": []})
    calib = tmp_path / "calib"
    calib.mkdir()
    mc.write_json(calib / "machine.json", {"cpu_sets": CPU_SETS})
    a = SimpleNamespace(run_id=RUN, workers=2, minutes=5, seed=0, calib_dir=str(calib))
    plan = soak.plan_session([], 2, 5, 0, soak.now_utc(), 42, tmp_path)
    assert soak.run_session(a, tmp_path, plan) == (0 if reason == "deadline" else 1)
    start, end = soak.read_jsonl(tmp_path / "sessions.jsonl")[0]
    session = plan["session"]
    assert (start["event"], start["session"], start["workers"], start["minutes"], start["seed"]) == (
        "start", session, 2, 5, 0)
    assert mc.utc(start["deadline"]) - mc.utc(start["utc"]) == timedelta(minutes=5)
    assert start["card"]["instance"] == "pool-000" and start["image_id"] == "sha256:abc"
    assert (start["git_commit"], start["git_dirty_tracked"], start["git_untracked_code"]) == ("c0ffee", False, False)
    assert start["typeperf"]["csv"] == "typeperf.csv" and start["memory"]["vmmem"] == "typeperf"
    assert start["typeperf"]["processors_from"] == "machine.json cpu_sets" and start["model"] == soak.MODEL
    assert (end["event"], end["session"], end["exit_reason"]) == ("end", session, reason)
    assert end["worker_exit_codes"] == {"0": worker_codes[0], "1": worker_codes[1]}
    assert end["samplers"] == {"typeperf": {"rc": 0, "stopped": "ctrl-break typeperf.csv"},
                               "memory": {"rc": 0, "stopped": "ctrl-break memory.csv"}}
    assert end["containers_at_end"] == []
    # 4 processors x 5 counters every 60 s; 4 memory counters every 300 s; each runs to the deadline + 30 min
    assert samplers == [(20, "typeperf.csv", 60, 35), (4, "memory.csv", 300, 7)]
    assert [args[2:] for args, _ in popen] == [
        ["worker", "--run-id", RUN, "--k", str(k), "--seed", "0", "--deadline", start["deadline"], "--session", session]
        for k in range(2)]
    assert all(args[1] == "analysis/soak.py" for args, _ in popen)
    assert all(kw["env"]["OMP_NUM_THREADS"] == "1" and kw["cwd"] == soak.REPO_ROOT for _, kw in popen)
    assert (tmp_path / f"conditions-{session}-start.json").is_file()
    assert (tmp_path / f"conditions-{session}-end.json").is_file()


def test_counter_paths():
    paths, src = soak.proc_counter_paths(CPU_SETS)
    assert src == "machine.json cpu_sets" and len(paths) == 4 * 5
    assert paths[:5] == [r"\Processor Information(0,0)\% Processor Time", r"\Processor Information(0,0)\% Processor Utility",
                         r"\Processor Information(0,0)\% Processor Performance",
                         r"\Processor Information(0,0)\Processor Frequency", r"\Processor Information(0,0)\Actual Frequency"]
    assert paths[-1] == r"\Processor Information(0,14)\Actual Frequency"
    wild, src = soak.proc_counter_paths(None)
    assert src == "wildcard" and wild[0] == r"\Processor Information(*)\% Processor Time" and len(wild) == 5


def test_locks(tmp_path):
    a = soak.try_lock(tmp_path / "run.lock")
    assert a is not None and soak.try_lock(tmp_path / "run.lock") is None and soak.held(tmp_path / "run.lock")
    soak.release(a)
    assert not soak.held(tmp_path / "run.lock")


# ------------------------------------------------------------------------------------------------- conditions
TYPEPERF_COMMIT = (b'\r\n"(PDH-CSV 4.0)","\\\\HOST\\Memory\\Committed Bytes","\\\\HOST\\Memory\\Commit Limit",'
                   b'"\\\\HOST\\Memory\\% Committed Bytes In Use"\r\n"10/11/2026 17:31:03.476","20999192576.000000",'
                   b'"39046471680.000000","53.780000"\r\nExiting, please wait...\r\nThe command completed successfully.\r\n')
CANNED = {
    ("powercfg", "/getactivescheme"): b"Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)\r\n",
    tuple(soak.REG_OVERLAY): (b"\r\nHKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Power\\User\\PowerSchemes\r\n"
                              b"    ActiveOverlayAcPowerScheme    REG_SZ    DED574B5-45a0-4f42-8737-46345c09c238\r\n\r\n"),
    ("wsl", "--version"): "\ufeffWSL version: 3.0.1.0\r\nKernel version: 6.18.40.1-1\r\n".encode("utf-16-le"),
    (*soak.PS, soak.BATTERY_PS): b'{"BatteryStatus":2,"EstimatedChargeRemaining":100}\r\n',
    ("docker", "info", "--format", "{{.NCPU}}"): b"16\n",
    ("docker", "info", "--format", "{{.MemTotal}}"): b"20974219264\n",
    ("docker", "info", "--format", "{{.ServerVersion}}"): b"29.8.2\n",
    ("docker", "image", "inspect", "--format", "{{.Id}}", mc.IMAGE): b"sha256:e18dbe7d7c65\n",
    (*soak.PS, soak.VMMEM_PS): b'{"Id":3052,"PrivateMemorySize64":2147483648}\r\n',
    ("typeperf", *soak.COMMIT_COUNTERS, "-sc", "1"): TYPEPERF_COMMIT,
}


def fake_run(canned: dict):
    def run(args, timeout=60, cwd=None):
        b = canned.get(tuple(args))
        if b is None:
            return {"cmd": " ".join(args), "error": "FileNotFoundError: not here"}
        if isinstance(b, tuple):  # (rc, output)
            return {"cmd": " ".join(args), "rc": b[0], "out": mc.decode_console(b[1]), "err": ""}
        return {"cmd": " ".join(args), "rc": 0, "out": mc.decode_console(b), "err": ""}
    return run


def test_conditions_parser_on_canned_outputs(tmp_path):
    wsl = tmp_path / ".wslconfig"
    wsl.write_bytes(b"[wsl2]\r\nmemory = 20GB\r\n")
    c = soak.conditions(run=fake_run(CANNED), wslconfig=wsl)
    p = c["parsed"]
    assert p == {"power_plan_guid": "381b4222-f694-41f0-9685-ff5bb260df2e", "power_plan_name": "Balanced",
                 "power_overlay_ac": "ded574b5-45a0-4f42-8737-46345c09c238",
                 "battery": [{"status": 2, "charge_pct": 100}], "docker_ncpu": 16, "docker_memtotal_bytes": 20974219264,
                 "docker_server": "29.8.2", "image_id": "sha256:e18dbe7d7c65", "wsl_version": "WSL version: 3.0.1.0",
                 "wslconfig_memory": "memory = 20GB", "vmmem_processes": 1, "vmmem_private_bytes": 2 * G,
                 "vmmem_private_gib": 2.0, "committed_bytes": 20999192576.0, "commit_limit_bytes": 39046471680.0,
                 "commit_pct": 53.78}
    assert c["wslconfig"]["text"] == "[wsl2]\nmemory = 20GB" and c["image_name"] == mc.IMAGE
    assert c["image"]["out"] == "sha256:e18dbe7d7c65"
    # the machine's name in typeperf's raw output is scrubbed (it would reach the committed meta.json)
    assert "HOST" not in json.dumps(c) and "\\\\<host>\\Memory\\Committed Bytes" in c["commit"]["out"]
    json.dumps(c)  # serialisable as recorded


def test_scrub_host_and_meta_conditions(world):
    assert soak.scrub_host({"a": ['"\\\\A-ZEN\\Memory\\% Committed Bytes In Use"', 3], "b": "C:\\Users\\x"}) == {
        "a": ['"\\\\<host>\\Memory\\% Committed Bytes In Use"', 3], "b": "C:\\Users\\x"}
    raw = canned_conditions(at(83).isoformat())
    raw["commit"] = {"cmd": "typeperf", "rc": 0, "out": '"(PDH-CSV 4.0)","\\\\A-ZEN\\Memory\\Committed Bytes"'}
    mc.write_json(world.raw / "conditions-B-end.json", raw)  # as an older recorder would have written it
    summarise(world)
    meta = (world.out / "meta.json").read_text(encoding="utf-8")
    assert "A-ZEN" not in meta and "<host>" in meta
    text = (world.out / "summary.md").read_text(encoding="utf-8")
    assert "A-ZEN" not in text


def test_conditions_rows_in_time_order(world):
    mc.write_json(world.raw / "conditions-A-end.json", canned_conditions(at(40).isoformat()))
    mc.write_json(world.raw / "conditions-B-start.json", canned_conditions(at(42).isoformat()))
    text = summarise(world)
    rows = [ln.split(" | ")[0].lstrip("| ") for ln in text.splitlines() if ln.startswith("| conditions-")]
    assert rows == ["conditions-A-start.json", "conditions-A-end.json", "conditions-B-start.json"]


def test_conditions_parser_failures_are_text(tmp_path):
    canned = {k: v for k, v in CANNED.items() if k[0] not in ("docker", "wsl")}
    canned[(*soak.PS, soak.BATTERY_PS)] = b""  # no battery (a desktop)
    canned[(*soak.PS, soak.VMMEM_PS)] = (1, b"Get-Process : Cannot find a process with the name vmmemWSL.")
    canned[tuple(soak.REG_OVERLAY)] = (1, b"ERROR: The system was unable to find the specified registry key or value.")
    c = soak.conditions(run=fake_run(canned), wslconfig=tmp_path / "absent")
    p = c["parsed"]
    assert p["battery"] is None and p["vmmem_private_bytes"] is None and p["vmmem_processes"] is None
    assert p["power_overlay_ac"] is None and p["docker_ncpu"] is None and p["wsl_version"] is None
    assert c["docker"]["NCPU"]["error"].startswith("FileNotFoundError") and c["vmmem"]["rc"] == 1
    assert c["wslconfig"]["text"] is None and c["wslconfig"]["error"] == "FileNotFoundError"
    assert p["commit_pct"] == 53.78


def test_two_batteries_and_vmmem_counter_check():
    bats = soak.parse_conditions({"battery": {"rc": 0, "out": '[{"BatteryStatus":1,"EstimatedChargeRemaining":80},'
                                                              '{"BatteryStatus":2,"EstimatedChargeRemaining":90}]'}}, {})
    assert bats["battery"] == [{"status": 1, "charge_pct": 80}, {"status": 2, "charge_pct": 90}]
    ok = (b'\r\n"(PDH-CSV 4.0)","\\\\HOST\\Process(vmmemWSL)\\Private Bytes"\r\n"10/11/2026 17:31:03.476",'
          b'"2096635904.000000"\r\nExiting, please wait...\r\n')
    assert soak.vmmem_counter_ok(fake_run({("typeperf", soak.VMMEM_COUNTER, "-sc", "1"): ok}))
    assert not soak.vmmem_counter_ok(fake_run({("typeperf", soak.VMMEM_COUNTER, "-sc", "1"): (
        1, b"Error: No valid counters.\r\n")}))
    assert not soak.vmmem_counter_ok(fake_run({}))


def test_conditions_in_summary(world):
    text = summarise(world)
    assert ("| conditions-A-start.json | 2026-10-12 01:00:00 | Balanced | ded574b5-45a0-4f42-8737-46345c09c238 | 2, 100 |"
            in text)
    assert ("The calibration recorded the AC overlay ded574b5-45a0-4f42-8737-46345c09c238 with the power mode reported "
            "as Best performance") in text
