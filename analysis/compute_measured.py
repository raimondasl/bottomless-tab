"""Measured slot-hour projection for the rest of M1, for M2 and for M3, from the pilot's and the diagnostic's records.

The 2026-10-04 projection (``analysis/compute_projection.py``, ``projection-20261004``) costed LLM-written models with
a placeholder ("mixed": the mean of four library models) until the M1 pilot measured real proposals. This script
re-costs them from what the records measured and keeps compute_projection's own costing for every other item.
It reads only records and committed files: no Docker, no key, no paid call, no master seed.

Inputs:
- **In-loop attempts**: ``<raw-root>/loops/<run>/loops/*/proposals.jsonl`` (and the controls' ``sandbox_check.json``)
  of pilot-f1-20261006 (DeepSeek-V4-Flash-0731, F1), shakedown-20261006 and dryrun-20261006 (scripted replies and one
  loop each of C2, C3-random, C3-TPE and C5), with each run's committed ``results/loops/<run>/sessions.jsonl``.
- **One-step evaluations** per proposer: ``results/diag/diag-20261007/units.jsonl`` (each reply through the loop's own
  evaluation path: train, predict over the full 1,043,000-row stream, scoring, purity sampling), ``recheck-2.jsonl``
  (the timed-out replies of v4, v5, v7 and v8 at twice the predict limit), the sessions in ``meta.json`` and
  ``recheck-2-meta.json``, and the failure rates in ``summary.md``.
- **Container start-up** on the bytecode image: ``results/timing/timing-20261004-bytecode3-{a,b,c}``.
- ``analysis/compute_items.json`` + ``analysis/compute_projection.py`` (imported, unchanged; it costs every item that
  is not an LLM-written model, and gives the old placeholder beside each re-costed item), ``analysis/compute_items_m3.json``
  (M3, which compute_items.json left out), ``harness/configs/m1-pilot.json`` (scoring settings), the last red-team's
  ``meta.json`` (its duration), ``results/ref-hpo/ref-hpo-20261004/sessions-*.jsonl`` (when reference workers held
  slots), ``results/real-check/real-check-20261004b/datasets.jsonl`` (real-data rows).

**Units.** A slot-second is one second of one of the 3 single-threaded worker slots (CLAUDE.md). Per attempt it is
the record's ``cpu_seconds``: container wall time (train, predict, CV, purity) plus host scoring, i.e. the time the
slot is busy with the attempt's work. The purity container's seconds are not a field; they are ``cpu_seconds`` minus
the train, predict, CV and scoring fields (``purity`` below). Utilisation is the sum of slot-seconds over 3 x the
session's wall time, so wall-clock days = slot-hours / (3 x 24 x utilisation).

**Costing an attempt under a scoring rule.** Under F1's rule ("all": every proposal predicts the full stream) the
attempt costs what it measured. Under prefix scoring (definition 10, design §5.4) it costs its train container, its
predict container on stage A (43,000 non-private rows + m_n = max(prefix_rows, shadow_R x n) private rows), scoring
in proportion to the rows, its purity container, and, for proposals the rule would accept, the completion to the
full set (stage B) before acceptance. A predict container's time at R rows is a fixed part F (container start-up,
imports, I/O at zero rows: the bytecode timing runs' intercept) plus the attempt's own per-row rate, measured as
(predict seconds - F) / 1,043,000 over the full stream (model load is not separable from the records and sits in the
per-row part). A proposal that timed out on the full stream is given the per-row rate at the median time its model
family needed in the 2x recheck, capped by the R-row limit (30 s + 270 s per 10^6 rows, at least 60 s) plus its
measured overshoot. Failure rates (hence attempts per loop = K / (1 - failure rate), at most 1.5 K) come from the
diagnostic's ``summary.md`` and are not re-derived for prefix scoring. F0's CV (never run yet) is costed from the
measured fits of valid proposals: the one-container layout (a CV train container that fits the five folds, then a
predict container) at the low reading, per-fold containers (10) at the high.

**Windows** end at 00:00 UTC of their gate day (G1, G2, G3), so a milestone's runs are done when its gate is computed;
Oct 16-18 (G1 and PREREG) is its own window for the post-G1 set-up. M1's finish dates follow the plan's order: the
two gpt-6.1-sol loops run last and one at a time, with the $0 control stage beside them.

    uv run python analysis/compute_measured.py --run-id measured-20261008 --raw-root C:\\Users\\raimo\\bottomless\\results\\raw

Writes results/compute-measured/<run_id>/summary.md, items.csv and meta.json. Numbers only: no option is proposed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analysis import compute_projection as cp
from bottomless.seeds import REPO_ROOT

WORKERS = 3
LF = chr(10)  # outputs are written with LF line endings on every OS (.gitattributes: eol=lf)
LOOP_RUNS =("pilot-f1-20261006", "shakedown-20261006", "dryrun-20261006")
DIAG_RUN = "diag-20261007"
DIAG_PROBES = ("diag-20261007-probe", "diag-20261007-probe2", "diag-20261007-probe3")  # probes before each round
BYTECODE_RUNS = ("timing-20261004-bytecode3-a", "timing-20261004-bytecode3-b", "timing-20261004-bytecode3-c")
PROJECTION_RUN = "projection-20261004"  # the 2026-10-04 projection whose timing runs compute_projection is fed
REDTEAM_RUN = "redteam-20261006b-loops"  # the last red-team record
REAL_CHECK = "real-check-20261004b"
REFHPO_RUN = "ref-hpo-20261004"
DIAG_CALLS_IN_FLIGHT = 4  # harness/diag.py's --calls-in-flight default; the launch records pass none
STREAM_NONPRIV = 43_000  # V 20,000 + V' 20,000 + training 3,000 (harness.streams.StreamLayout)
REAL_NONPRIV = 7_000  # training 3,000 + V 2,000 + V' 2,000 (real-check-20261004b)
N_SPLIT = {"200": 1 / 3, "2000": 1 / 3, "20000": 1 / 3}  # the F1 grid: 12 instances x 3 n x 10 draws

# Windows (slot-hours at 3 slots around the clock), PLAN §12 dates. Each milestone window ends at 00:00 UTC of its gate
# day (G1 Fri Oct 16, G2 Mon Nov 2, G3 Wed Nov 11), so its runs are finished when the gate's metrics are computed that
# day; M3 starts on G2's day, as PLAN §12 dates it. Oct 16-18 (G1 and PREREG) holds the post-G1 set-up.
M1_START = datetime(2026, 10, 9, tzinfo=timezone.utc)
G1 = datetime(2026, 10, 16, tzinfo=timezone.utc)
M2_START = datetime(2026, 10, 19, tzinfo=timezone.utc)
G2 = datetime(2026, 11, 2, tzinfo=timezone.utc)
G3 = datetime(2026, 11, 11, tzinfo=timezone.utc)
WINDOWS = {"M1-remaining": (M1_START, G1), "G1-to-M2": (G1, M2_START), "M2": (M2_START, G2), "M3": (G2, G3)}
WINDOW_LABELS = {"M1-remaining": "M1 remaining, Oct 9-15 (G1 Oct 16)", "G1-to-M2": "G1 to M2, Oct 16-18 (G1, PREREG)",
                 "M2": "M2, Oct 19-Nov 1 (G2 Nov 2)", "M3": "M3, Nov 2-10 (G3 Nov 11)"}
NOT_COUNTED = "not counted"  # compute_items items that are done, replaced, excluded or a contingency (0 slot-h)

# Proposers: the decided ones (decisions.md 2026-10-08) and the sensitivities, by diagnostic variant.
PRIMARY, SECOND, FRONTIER, DEEPSEEK = "v8s", "v7s", "v4s", "v0"
RECHECK_BASE = {"v4": "v4", "v4s": "v4", "v5": "v5", "v5s": "v5", "v7": "v7", "v7s": "v7", "v8": "v8", "v8s": "v8"}

# compute_items.json loop items whose high count adds "+N starters if not cached" (count_basis). The harness caches
# the starter per draw (design §5.3), so the measured costing counts valid proposals only.
STARTER_MARGIN = {"m2-f1-grid": 360, "m2-f0": 120, "m2-f3": 120, "m2-k300": 24, "m2-d2": 40}
# How each LLM item of compute_items.json is re-costed: (arm, scoring rule, n mix, K) for loop proposals; shares for
# the new-arm pilots (count basis: F0, F3, D2 at 4 loops x 100 and K = 300 at 4 x 300 in the high reading).
LLM_LOOP_ITEMS = {
    "m2-f1-grid": {"arm": "F1", "n_mix": N_SPLIT, "K": 100},
    "m2-f0": {"arm": "F0", "n_mix": {"200": 1.0}, "K": 100},
    "m2-f3": {"arm": "F3", "n_mix": {"200": 1.0}, "K": 100},
    "m2-k300": {"arm": "F1", "n_mix": N_SPLIT, "K": 300},
    "m2-d2": {"arm": "F1", "n_mix": {"2000": 1.0}, "K": 100},
    "m2-power-topup-draws": {"arm": "F1", "n_mix": N_SPLIT, "K": 100},
}
NEW_ARM_SHARES = [(1 / 6, {"arm": "F0", "n_mix": {"200": 1.0}, "K": 100}), (1 / 6, {"arm": "F3", "n_mix": {"200": 1.0}, "K": 100}),
                  (1 / 6, {"arm": "F1", "n_mix": {"2000": 1.0}, "K": 100}), (1 / 2, {"arm": "F1", "n_mix": N_SPLIT, "K": 300})]
SUBSUMED = {
    "m1m2-failed-proposal-replacement": "subsumed: attempts per loop = K / (1 - failure rate) already count every failed attempt",
    "m1m2-timeouts": "subsumed for loop proposals: their time-outs are in the measured per-attempt mean; gate re-runs "
                     "re-run code that already passed the limits once (their time-outs are not counted)",
    "purity-check-per-proposal (M2)": "subsumed: the approved purity rule (A6) is in the measured per-attempt mean; "
                                      "host-evaluated controls skip it (design §9.3)",
}
DESCOPE = ("drop the K = 300 subset", "drop D2", "F0/F3 draws 10 -> 8", "online confirmation at n = 200 only",
           "second-proposer subset 60 -> 40 loops")
# m1m2-near-delta-rescore's LLM prefix pool, from its count_basis: F0 and F3 12,000 each, plus D2 4,000 and K = 300
# 7,200 at the high reading ("if not F1-labelled"). D2 and K = 300 are F1 loops here (full_scoring {F1: all}), whose
# near-delta cost sits inside their own items, so only F0's and F3's part of the LLM share is kept.
NEAR_LLM_POOL = ({"m2-f0": 12_000, "m2-f3": 12_000}, {"m2-f0": 12_000, "m2-f3": 12_000, "m2-d2": 4_000, "m2-k300": 7_200})
SHADOW_HIGH, SHADOW_K300 = 58_900, 7_200  # m1m2-shadow-n20k-extra's high count, and K = 300's prefix proposals in it
# The M2 LLM loops in the count bases of m3-occam-strategy-audit (high: all 664) and m1m2-analysis (both readings).
LLM_LOOPS_M2 = {"m2-f1-grid": 360, "m2-f0": 120, "m2-f3": 120, "m2-k300": 24, "m2-d2": 40}
SOL_LOOPS = 2  # harness/configs/m1-frontier.json: two loops, loops_in_flight 1, last in M1
# The $0 control stage: it can fill the two slots the sol loops leave free (no budget reservation).
FILLER_IDS = ("m1-pilot-c2", "m1-pilot-c3", "m1-pilot-c5", "m1-pilot-c5-sensitivity", "m1-controls-sandbox-checks")
# M1 control items and the m1-controls.json proposer labels they cover.
CONTROL_LABELS = {"m1-pilot-c2": ("c2",), "m1-pilot-c3": ("c3r", "c3t"), "m1-pilot-c5": ("c5",),
                  "m1-pilot-c5-sensitivity": ("c5-local", "c5-global")}
# The A11 reading (design §12 A11, still open): F0, F3 and D2 pilots of 1-4 loops late in M1; K = 300 (A12) stays in M2.
A11_PILOTS = [{"arm": "F0", "n_mix": {"200": 1.0}, "K": 100}, {"arm": "F3", "n_mix": {"200": 1.0}, "K": 100},
              {"arm": "F1", "n_mix": {"2000": 1.0}, "K": 100}]
A11_LOOPS = (1, 4)
# compute_items items that this projection does not cost as work ahead, with their status. "ahead" items fall in
# G1-to-M2; the rest are listed at 0 slot-h.
ITEM_STATUS = {
    "pre-m2-oracle-main-private": ("done", "P cache complete and sealed for all 12 private sets (decisions.md 2026-10-04, late evening)"),
    "pre-m2-ref-hpo-main": ("done", "all 128 pairs done (decisions.md 2026-10-07, night; refhpo-summary-20261007)"),
    "pre-m2-ref-final-scoring": ("done", "each entry's best re-scored on the 10^6 private rows inside ref-hpo-20261004 "
                                         "(bottomless/refhpo.py finalize)"),
    "pre-m2-family-fit-anchor": ("excluded", "unmeasured; decision 7 open; needs a weights download (as in compute_projection)"),
    "m1-ref-hpo-pilot": ("done", "the 8 pilot pairs (refhpo-summary-20261007)"),
    "m1-oracle-pilot-private": ("not needed", "the pilot shares the cached private set"),
    "m1-harness-smoke-and-reruns": ("contingency", "one full luna pilot rerun would add m1-luna-pilot's cost"),
    "pre-m2-oracle-spotcheck-sets": ("ahead", "the spot-check P cache is not built yet (design §1.2); any time before M2's "
                                              "spot check; compute_projection costing"),
    "pre-m2-draw-setup": ("ahead", "streams and starter caches of the 120 main draws, built in slots by runner prepare "
                                   "(design §5.3) before their first M2 loop; the starter runs in the sandbox"),
    "pre-m2-3class-candidates": ("ahead", "before PREREG (definition 1); compute_projection costing"),
    "pre-m2-replacement-candidates": ("ahead", "between G1 and the grid, only if criterion 3 fails; compute_projection costing"),
    "pre-m2-added-instance-setup": ("ahead", "for each added or replacement instance, before its M2 loops (its 1-4 pilot "
                                             "loops are not costed); compute_projection costing"),
}


# ---------------------------------------------------------------------------------------------------------- reading
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def parse_failure_rates(md: str) -> dict[str, tuple[int, int]]:
    """{variant: (failed, evaluated)} from the diagnostic summary's 'Failure rate by variant' table."""
    out, on = {}, False
    for line in md.splitlines():
        if line.startswith("## "):
            on = line.strip() == "## Failure rate by variant"
            continue
        m = re.match(r"^\| (v\w+) \| [^|]* \|(?: [^|]* \|){4} (\d+)/(\d+) = [0-9.]+ \[", line) if on else None
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def loop_sessions(rows: list[dict]) -> list[dict]:
    """Start/exit pairs of a loop run's committed sessions.jsonl. A start with no exit (a hard kill) ends at the next
    start, an upper bound on its wall time, and is flagged."""
    starts = [r for r in rows if r["type"] == "start"]
    exits = [r for r in rows if r["type"] == "exit"]
    out = []
    for i, s in enumerate(starts):
        t0 = ts(s["utc"])
        nxt = ts(starts[i + 1]["utc"]) if i + 1 < len(starts) else None
        ex = next((e for e in exits if ts(e["utc"]) > t0 and (nxt is None or ts(e["utc"]) <= nxt)), None)
        out.append({"start": t0, "end": ts(ex["utc"]) if ex else nxt, "end_recorded": ex is not None,
                    "slots_eligible": len(s.get("slots_eligible") or [0, 1, 2]), "loops": len(s.get("loops") or []),
                    "exit_reason": ex.get("exit_reason") if ex else "no exit record (hard kill)",
                    "cpu_core_hours_session": ex.get("cpu_core_hours_session") if ex else None})
    return out


def refhpo_windows(dirpath: Path) -> list[tuple[datetime, datetime]]:
    """(start, end) of every reference-tuning worker session: each holds one slot while alive (design §8.1)."""
    out = []
    for p in sorted(dirpath.glob("sessions-*-w*.jsonl")):
        rows = read_jsonl(p)
        for r in rows:
            if "started_utc" in r:
                end = next((e for e in rows if e.get("pid") == r.get("pid") and "finished_utc" in e), None)
                if end:
                    out.append((ts(r["started_utc"]), ts(end["finished_utc"])))
    return out


@dataclass
class Inputs:
    loop_records: dict[str, list[dict]]
    loop_sessions: dict[str, list[dict]]
    loop_configs: dict[str, dict]
    sandbox_checks: list[dict]
    diag_units: list[dict]
    diag_sessions: list[dict]
    probe_units: dict[str, list[dict]]
    probe_sessions: dict[str, list[dict]]
    diag_variants: dict[str, dict]
    diag_sample_a: list[int]
    recheck: list[dict]
    recheck_sessions: list[dict]
    failure_rates: dict[str, tuple[int, int]]
    bytecode_runs: dict[str, list[dict]]
    cp_costs: dict
    items: list[dict]
    m3_items: list[dict]
    pilot_config: dict
    redteam: dict
    refhpo: list[tuple[datetime, datetime]]
    real: dict[str, dict]
    files: dict[str, Path] = field(default_factory=dict)
    controls_config: dict = field(default_factory=dict)  # harness/configs/m1-controls.json (the approved control grid)


def gather(raw_root: Path) -> Inputs:
    R = REPO_ROOT
    files: dict[str, Path] = {}

    def use(label: str, p: Path) -> Path:
        files[label] = p
        return p

    recs, sess, cfgs, checks = {}, {}, {}, []
    for run in LOOP_RUNS:
        recs[run] = []
        for p in sorted((raw_root / "loops" / run / "loops").glob("*/proposals.jsonl")):
            recs[run] += read_jsonl(use(f"raw:loops/{run}/loops/{p.parent.name}/proposals.jsonl", p))
            sc = p.parent / "sandbox_check.json"
            if sc.exists():
                d = json.loads(use(f"raw:loops/{run}/loops/{p.parent.name}/sandbox_check.json", sc).read_text(encoding="utf-8"))
                checks += [{**a, "run": run, "loop_id": d.get("loop_id")} for a in d.get("attempts", [])]
        if not recs[run]:
            raise SystemExit(f"no records under {raw_root / 'loops' / run}")
        sess[run] = loop_sessions(read_jsonl(use(f"results/loops/{run}/sessions.jsonl", R / "results" / "loops" / run / "sessions.jsonl")))
    for name, run in (("m1-pilot.json", "pilot-f1-20261006"), ("m1-shakedown.json", "shakedown-20261006"),
                      ("m1-dryrun.json", "dryrun-20261006")):
        cfgs[run] = json.loads(use(f"harness/configs/{name}", R / "harness" / "configs" / name).read_text(encoding="utf-8"))
    dd = R / "results" / "diag" / DIAG_RUN
    meta = json.loads(use(f"results/diag/{DIAG_RUN}/meta.json", dd / "meta.json").read_text(encoding="utf-8"))
    rmeta = json.loads(use(f"results/diag/{DIAG_RUN}/recheck-2-meta.json", dd / "recheck-2-meta.json").read_text(encoding="utf-8"))
    sample = json.loads(use(f"results/diag/{DIAG_RUN}/sample.json", dd / "sample.json").read_text(encoding="utf-8"))
    probe_units, probe_sessions = {}, {}
    for run in DIAG_PROBES:
        pd = R / "results" / "diag" / run
        probe_units[run] = read_jsonl(use(f"results/diag/{run}/units.jsonl", pd / "units.jsonl"))
        probe_sessions[run] = json.loads(use(f"results/diag/{run}/meta.json", pd / "meta.json").read_text(encoding="utf-8"))["sessions"]
    sample_a = sorted((int(x["a"]), int(x.get("t_next") or 0)) for x in sample.get("prompts", []))
    bc = {}
    for run in BYTECODE_RUNS:
        for p in sorted((R / "results" / "timing" / run).glob("units-*.jsonl")):
            use(f"results/timing/{run}/{p.name}", p)
        bc[run] = cp.load_runs([run])[run]
    pmeta = json.loads((R / "results" / "compute-projection" / PROJECTION_RUN / "meta.json").read_text(encoding="utf-8"))
    use(f"results/compute-projection/{PROJECTION_RUN}/meta.json", R / "results" / "compute-projection" / PROJECTION_RUN / "meta.json")
    for run in pmeta["timing_runs"]:
        for p in sorted((R / "results" / "timing" / run).glob("units-*.jsonl")):
            use(f"results/timing/{run}/{p.name}", p)
    runs = cp.load_runs(pmeta["timing_runs"])
    c = cp.unit_costs(runs, pmeta["timing_runs"][0])
    items = json.loads(use("analysis/compute_items.json", R / "analysis" / "compute_items.json").read_text(encoding="utf-8"))["items"]
    m3 = json.loads(use("analysis/compute_items_m3.json", R / "analysis" / "compute_items_m3.json").read_text(encoding="utf-8"))["items"]
    use("analysis/compute_projection.py", R / "analysis" / "compute_projection.py")
    use("analysis/compute_measured.py", R / "analysis" / "compute_measured.py")
    rt = json.loads(use(f"results/redteam/{REDTEAM_RUN}/meta.json", R / "results" / "redteam" / REDTEAM_RUN / "meta.json").read_text(encoding="utf-8"))
    for p in sorted((R / "results" / "ref-hpo" / REFHPO_RUN).glob("sessions-*-w*.jsonl")):
        use(f"results/ref-hpo/{REFHPO_RUN}/{p.name}", p)
    real = {d["dataset"]: d for d in read_jsonl(use(f"results/real-check/{REAL_CHECK}/datasets.jsonl",
                                                    R / "results" / "real-check" / REAL_CHECK / "datasets.jsonl"))}
    for name in ("m1-frontier.json", "m1-smoke2.json", "m1-controls.json"):
        use(f"harness/configs/{name}", R / "harness" / "configs" / name)
    ctrl_cfg = json.loads((R / "harness" / "configs" / "m1-controls.json").read_text(encoding="utf-8"))
    return Inputs(
        loop_records=recs, loop_sessions=sess, loop_configs=cfgs, sandbox_checks=checks,
        diag_units=read_jsonl(use(f"results/diag/{DIAG_RUN}/units.jsonl", dd / "units.jsonl")),
        diag_sessions=meta["sessions"], probe_units=probe_units, probe_sessions=probe_sessions,
        diag_variants=meta.get("variants", {}), diag_sample_a=sample_a,
        recheck=read_jsonl(use(f"results/diag/{DIAG_RUN}/recheck-2.jsonl", dd / "recheck-2.jsonl")),
        recheck_sessions=rmeta.get("sessions", []),
        failure_rates=parse_failure_rates(use(f"results/diag/{DIAG_RUN}/summary.md", dd / "summary.md").read_text(encoding="utf-8")),
        bytecode_runs=bc, cp_costs=c, items=items, m3_items=m3, pilot_config=cfgs["pilot-f1-20261006"],
        redteam=rt, refhpo=refhpo_windows(R / "results" / "ref-hpo" / REFHPO_RUN), real=real, files=files,
        controls_config=ctrl_cfg)


def control_grid(cfg: dict) -> dict[str, int]:
    """Proposals per control label in a controls config: loops (draws x instances x n per group and proposer) x
    (K + 1), index 0 included as in compute_items' counts (101 per K = 100 loop)."""
    out: dict[str, int] = defaultdict(int)
    for g in cfg.get("groups", []):
        cells = (len(g.get("draws", cfg.get("draws", []))) * len(g.get("instances", cfg.get("instances", [])))
                 * len(g.get("n_val", cfg.get("n_val", []))))
        for p in g.get("proposers", []):
            out[p["label"]] += cells * (int(cfg["K"]) + 1)
    return dict(out)


# ------------------------------------------------------------------------------------------------------- measuring
def f0(x) -> float:
    return float(x) if x is not None else 0.0


def components(r: dict) -> dict:
    """Slot-seconds of one attempt by component; purity is the remainder of cpu_seconds (design §5.7: cpu_seconds =
    container wall + host scoring + purity)."""
    train, predict, cv, score, total = (f0(r.get(k)) for k in ("train_seconds", "predict_seconds", "cv_seconds_used",
                                                                 "host_score_seconds", "cpu_seconds"))
    rest = total - train - predict - cv - score
    return {"train": train, "predict": predict, "cv": cv, "score": score, "purity": max(rest, 0.0), "total": total,
            "rest_negative": rest < -1e-6}


def outcome(r: dict) -> str:
    return "valid" if r.get("status") == "valid" else f"{r.get('failure_stage')}/{r.get('failure_kind')}"


def unit_view(r: dict, source: str, proposer: str) -> dict:
    """One attempt in the form the costing uses."""
    comp = components(r)
    kind = r.get("failure_kind")
    reached_predict = r.get("predict_seconds") is not None
    return {**comp, "source": source, "proposer": proposer, "outcome": outcome(r), "status": r.get("status"),
            "kind": kind, "stage": r.get("failure_stage"), "a": r.get("a"), "n_val": r.get("n_val"),
            "loop_id": r.get("loop_id"), "host_us_per_row": r.get("host_predict_us_per_row"),
            "reached_predict": reached_predict, "predict_timeout": kind == "predict_timeout",
            "predict_limit": r.get("predict_timeout_s"), "would_accept": r.get("would_accept"),
            "near_delta": r.get("near_delta"), "purity_checked": bool(r.get("purity_checked")),
            "reached_cv": r.get("status") == "valid" or kind == "impure" or r.get("failure_stage") == "cv",
            "committed": r.get("committed_utc"), "created": r.get("created_utc"),
            "api": r.get("api_seconds") if r.get("api_seconds") is not None else (r.get("call") or {}).get("seconds"),
            "slot_wait": r.get("slot_wait_seconds"), "discarded": int(r.get("evaluations_discarded") or 0),
            "eval_mode": r.get("eval_mode", "sandbox")}


def build_units(inp: Inputs) -> list[dict]:
    """Every attempt (index 0 left out: a cached starter or a control's base fit) and every diagnostic unit."""
    out = []
    for run, recs in inp.loop_records.items():
        for r in recs:
            if int(r.get("a") or 0) > 0:
                out.append(unit_view(r, run, r.get("proposer_label") or r.get("proposer_kind")))
    for u in inp.diag_units:
        out.append(unit_view(u, DIAG_RUN, u["variant"]))
    for run, us in inp.probe_units.items():
        out += [unit_view(u, run, u["variant"]) for u in us]
    return out


def mean(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


def median(xs) -> float:
    xs = list(xs)
    return statistics.median(xs) if xs else float("nan")


def boot_ci(xs: list[float], reps: int = 2000, seed: int = 20261008) -> tuple[float, float]:
    """Percentile 95% interval of the mean (resampling attempts; ignores within-loop dependence)."""
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    ms = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval of a proportion k / n."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return mid - half, mid + half


def fixed_predict(bc_runs: dict[str, list[dict]]) -> dict:
    """The predict container's fixed part F (start-up, imports and I/O at zero rows: the intercept of each model's
    overhead line between 10^5 and 10^6 rows, as compute_projection derives it), its I/O slope, and the train
    container's start-up, over the bytecode-image runs timed under 3 concurrent workers."""
    lines, trains = [], []
    for recs in bc_runs.values():
        for m in sorted({r["model"] for r in recs if r["model"].startswith("sandbox:")}):
            s = {r["step"]: r["overhead_seconds"] for r in recs if r["model"] == m}
            lines.append(cp.two_point(s[f"sandbox_predict_{cp.LO}"], s[f"sandbox_predict_{cp.HI}"]))
            trains.append(s["sandbox_train"])
    line = cp.mean_line(lines)
    return {"F": line["at_lo"] - line["slope"] * cp.LO, "io_per_row": line["slope"], "F_train": mean(trains),
            "lines": len(lines)}


@dataclass
class Ctx:
    """What a scoring rule needs: the stream, the time rule, the fixed parts and the timed-out models' rates."""
    n_full: int
    prefix_rows: int
    shadow_R: int
    overhead_s: float
    per_million_s: float
    floor_s: float
    F: float
    F_train: float
    r_timeout: dict[str, float]  # base variant (or "all") -> per-row rate of models that timed out on the full stream

    def rows_a(self, n: int) -> int:
        return STREAM_NONPRIV + max(self.prefix_rows, self.shadow_R * n)

    def limit(self, rows: float) -> float:
        return max(self.floor_s, self.overhead_s + self.per_million_s * rows / 1e6)

    def rate(self, u: dict) -> float | None:
        """Per-row rate of a unit's model (s/row) from its full-stream predict; None if it never predicted."""
        if not u["reached_predict"]:
            return None
        if u["predict_timeout"]:
            return self.r_timeout.get(RECHECK_BASE.get(u["proposer"], "all"), self.r_timeout["all"])
        return max(u["predict"] - self.F, 0.0) / self.n_full

    def predict_at(self, u: dict, rows: float) -> float:
        """Predict-container seconds at ``rows`` rows (0 if the attempt never reached predict). At the full stream a
        unit costs exactly what it measured."""
        if not u["reached_predict"]:
            return 0.0
        if u["predict_timeout"]:
            over = max(u["predict"] - (u["predict_limit"] or self.limit(self.n_full)), 0.0)
            return min(self.F + self.rate(u) * rows, self.limit(rows) + over)
        return self.F + self.rate(u) * rows


def make_ctx(inp: Inputs, fx: dict) -> Ctx:
    cfg = inp.pilot_config
    pt = cfg["predict_time"]
    n_full = STREAM_NONPRIV + 1_000_000
    base = Ctx(n_full, int(cfg["prefix_rows"]), int(cfg["shadow_R"]), float(pt["overhead_s"]), float(pt["per_million_rows_s"]),
               float(pt.get("floor_s", 60)), fx["F"], fx["F_train"], {})
    by = defaultdict(list)
    for r in inp.recheck:
        if r.get("predict_seconds") is None:
            continue
        rate = max(float(r["predict_seconds"]) - fx["F"], 0.0) / n_full  # censored ones: a lower bound
        by[r["variant"]].append(rate)
        by["all"].append(rate)
    base.r_timeout = {k: median(v) for k, v in by.items()}
    if "all" not in base.r_timeout:  # no recheck: the full-stream limit's own rate
        base.r_timeout["all"] = (base.limit(n_full) - fx["F"]) / n_full
    return base


def attempt_cost(u: dict, rule: tuple, ctx: Ctx) -> float:
    """Slot-seconds of one attempt under a rule, completion before acceptance left out (``per_attempt`` adds it).
    rule: ("all",) | ("prefix", n) | ("rows", R, with_purity) | ("real", rows_A, with_purity)."""
    if rule[0] == "all":
        return u["total"]
    rows = ctx.rows_a(rule[1]) if rule[0] == "prefix" else rule[1]
    purity = u["purity"] if (rule[0] == "prefix" or rule[2]) else 0.0
    score = u["score"] * rows / ctx.n_full
    return u["train"] + ctx.predict_at(u, rows) + score + purity + u["cv"]


def completion_cost(u: dict, rows_b: float, ctx: Ctx) -> float:
    """Stage B with the same artifact, then the merged full set scored (design §5.4)."""
    return ctx.F + ctx.rate(u) * rows_b + u["score"]


def per_attempt(units: list[dict], rule: tuple, ctx: Ctx, completion_share: float = 0.0, rows_b: float = 0.0,
                cv_seconds: float = 0.0) -> float:
    """Mean slot-seconds per attempt: the rule's cost, plus completion for the share of valid proposals the rule would
    accept (prefix rules), plus a CV container for every attempt that reaches the CV stage (F0)."""
    if not units:
        return float("nan")
    base = mean(attempt_cost(u, rule, ctx) for u in units)
    valid = [u for u in units if u["status"] == "valid"]
    comp = 0.0
    if completion_share and rows_b > 0 and valid:
        comp = len(valid) / len(units) * completion_share * mean(completion_cost(u, rows_b, ctx) for u in valid)
    cv = cv_seconds * sum(1 for u in units if u["reached_cv"]) / len(units) if cv_seconds else 0.0
    return base + comp + cv


def attempts_per_loop(K: int, fail: float, cap_factor: float = 1.5) -> tuple[float, float, bool]:
    """(attempts, valid proposals reached, capped): failures do not count toward K (A13), at most 1.5 K attempts."""
    want = K / (1.0 - fail) if fail < 1 else float("inf")
    cap = cap_factor * K
    if want > cap:
        return cap, cap * (1.0 - fail), True
    return want, float(K), False


# ------------------------------------------------------------------------------------------------------- the report
@dataclass
class Model:
    """Per-proposer measured quantities the projection uses."""
    label: str
    units: list[dict]
    fail: float
    fail_kn: tuple[int, int] | None
    accept_share_loop: float  # would-accept per valid proposal, in-loop (pilot records)
    accept_share_diag: float  # would-accept per valid proposal, this proposer's diagnostic units
    near_share_loop: float
    union_share_loop: float  # would accept or near δ, per valid proposal, in-loop
    union_share_diag: float | None = None  # the same in this proposer's diagnostic units (None: the in-loop share)

    def valid(self) -> list[dict]:
        return [u for u in self.units if u["status"] == "valid"]

    def completion_share(self, end: int, near: bool) -> float:
        """Share of valid proposals completed to the full set: would accept (low: in-loop, high: diagnostic), or
        would accept or near δ when near-δ rescoring has no item of its own."""
        if near:
            return (self.union_share_loop, self.union_share_loop if self.union_share_diag is None else self.union_share_diag)[end]
        return (self.accept_share_loop, self.accept_share_diag)[end]


def model_from_units(label: str, units: list[dict], loop: Model) -> Model:
    """A proposer model from a set of units (a variant's, or a bootstrap resample of them), with the in-loop shares
    of ``loop`` and its own failure rate and diagnostic shares."""
    vv = [u for u in units if u["status"] == "valid"]
    k = len(units) - len(vv)
    acc = sum(1 for u in vv if u["would_accept"]) / len(vv) if vv else 0.0
    uni = sum(1 for u in vv if u["would_accept"] or u["near_delta"]) / len(vv) if vv else 0.0
    return Model(label, units, k / len(units), (k, len(units)), loop.accept_share_loop, acc, loop.near_share_loop,
                 loop.union_share_loop, uni)


def session_rows(inp: Inputs, units: list[dict]) -> list[dict]:
    """Realised throughput per session: attempts committed per hour, slot-seconds, utilisation."""
    out = []
    by_run = defaultdict(list)
    for run, recs in inp.loop_records.items():
        for r in recs:
            by_run[run].append(r)
    for run, sessions in inp.loop_sessions.items():
        cfg = inp.loop_configs.get(run, {})
        for i, s in enumerate(sessions):
            rr = [r for r in by_run[run] if s["start"] <= ts(r["committed_utc"]) <= s["end"]]
            att = [r for r in rr if int(r.get("a") or 0) > 0]
            cpu = sum(f0(r.get("cpu_seconds")) for r in rr)
            wall = (s["end"] - s["start"]).total_seconds()
            elig = eligible_slot_seconds(s["start"], s["end"], inp.refhpo)
            api = [r["api_seconds"] for r in att if r.get("api_seconds") is not None]
            in_flight = min(s["loops"], int(cfg.get("loops_in_flight") or s["loops"]))
            out.append(_session_row(run, i + 1, s["start"], s["end"], s["end_recorded"], wall, elig, in_flight,
                                    len(att), cpu, api, [f0(r.get("cpu_seconds")) for r in att], s["exit_reason"]))
    for run, sessions in [(DIAG_RUN, inp.diag_sessions)] + list(inp.probe_sessions.items()):
        diag = [u for u in units if u["source"] == run]
        for i, s in enumerate(sessions):
            t0, t1 = ts(s["started_utc"]), ts(s["ended_utc"]) if s.get("ended_utc") else None
            uu = [u for u in diag if t0 <= ts(u["committed"]) <= (t1 or datetime.max.replace(tzinfo=timezone.utc))]
            if not uu:
                continue
            end = t1 or max(ts(u["committed"]) for u in uu)
            wall = (end - t0).total_seconds()
            out.append(_session_row(run, i + 1, t0, end, t1 is not None, wall,
                                    eligible_slot_seconds(t0, end, inp.refhpo), DIAG_CALLS_IN_FLIGHT, len(uu),
                                    sum(u["total"] for u in uu), [u["api"] for u in uu if u["api"] is not None],
                                    [u["total"] for u in uu], s.get("exit_reason", ""), variants=s.get("variants")))
    rs = inp.recheck_sessions
    for i, s in enumerate(rs):
        t0 = ts(s["started_utc"])
        nxt = ts(rs[i + 1]["started_utc"]) if i + 1 < len(rs) else None
        t1 = ts(s["ended_utc"]) if s.get("ended_utc") else None
        hi = t1 or nxt or datetime.max.replace(tzinfo=timezone.utc)
        rr = [r for r in inp.recheck if t0 <= ts(r["committed_utc"]) <= hi]
        if not rr:
            continue
        end = t1 or max(ts(r["committed_utc"]) for r in rr)
        out.append(_session_row(f"{DIAG_RUN} recheck", i + 1, t0, end, t1 is not None, (end - t0).total_seconds(),
                                eligible_slot_seconds(t0, end, inp.refhpo), int(s.get("workers") or WORKERS), len(rr),
                                sum(f0(r.get("cpu_seconds")) for r in rr), [], [f0(r.get("cpu_seconds")) for r in rr],
                                s.get("exit_reason", "") or ("" if t1 else "no end record")))
    return out


def eligible_slot_seconds(t0: datetime, t1: datetime, windows: list[tuple[datetime, datetime]]) -> float:
    """3 slots minus one per live reference worker (design §8.1), integrated over [t0, t1]."""
    held = sum(max((min(t1, b) - max(t0, a)).total_seconds(), 0.0) for a, b in windows)
    return WORKERS * (t1 - t0).total_seconds() - held


def _session_row(run, i, t0, t1, recorded, wall, elig, in_flight, n, cpu, api, per, why, variants=None) -> dict:
    A = mean(api) if api else float("nan")
    C = mean(per) if per else float("nan")
    model = min(WORKERS, in_flight * C / (A + C)) if api and per and (A + C) > 0 else float("nan")
    return {"run": run, "session": i, "start": t0, "end": t1, "end_recorded": recorded, "wall_h": wall / 3600,
            "eligible_slot_h": elig / 3600, "in_flight": in_flight, "attempts": n,
            "attempts_per_h": n / (wall / 3600) if wall > 0 else float("nan"), "slot_h": cpu / 3600,
            "util3": cpu / (WORKERS * wall) if wall > 0 else float("nan"),
            "util_eligible": cpu / elig if elig > 0 else float("nan"), "api_mean": A, "slot_s_mean": C,
            "model_busy": model, "exit": why, "variants": variants}


def proposer_models(inp: Inputs, units: list[dict]) -> dict[str, Model]:
    """Every diagnostic variant, plus the in-loop DeepSeek pilot ('pilot-ds'), with failure rates and shares."""
    pilot = [u for u in units if u["source"] == "pilot-f1-20261006"]
    pv = [u for u in pilot if u["status"] == "valid"]
    acc_loop = sum(1 for u in pv if u["would_accept"]) / len(pv) if pv else 0.0
    near_loop = sum(1 for u in pv if u["near_delta"]) / len(pv) if pv else 0.0
    union_loop = sum(1 for u in pv if u["would_accept"] or u["near_delta"]) / len(pv) if pv else 0.0
    out = {}
    for v in sorted({u["proposer"] for u in units if u["source"] == DIAG_RUN}):
        uu = [u for u in units if u["source"] == DIAG_RUN and u["proposer"] == v]
        kn = inp.failure_rates.get(v)
        fail = kn[0] / kn[1] if kn else sum(1 for u in uu if u["status"] != "valid") / len(uu)
        vv = [u for u in uu if u["status"] == "valid"]
        out[v] = Model(v, uu, fail, kn, acc_loop, sum(1 for u in vv if u["would_accept"]) / len(vv) if vv else 0.0,
                       near_loop, union_loop,
                       sum(1 for u in vv if u["would_accept"] or u["near_delta"]) / len(vv) if vv else 0.0)
    fail_p = sum(1 for u in pilot if u["status"] != "valid") / len(pilot)
    out["pilot-ds"] = Model("pilot-ds", pilot, fail_p, (sum(1 for u in pilot if u["status"] != "valid"), len(pilot)),
                            acc_loop, acc_loop, near_loop, union_loop)
    return out


def valid_formula(m: Model, ctx: Ctx) -> dict:
    """Measured luna-style constants for re-running valid LLM code (gates, spot check, near-delta rescoring)."""
    vv = m.valid()
    return {"fit_inner": mean(max(u["train"] - ctx.F_train, 0.0) for u in vv), "rate": mean(ctx.rate(u) for u in vv),
            "score_full": mean(u["score"] for u in vv), "train": mean(u["train"] for u in vv)}


def rerun_seconds(vf: dict, ctx: Ctx, fits: float, train_containers: float, predict_containers: float, rows: float) -> float:
    """fits x measured fit + start-ups + rows x the measured per-row rate + scoring in proportion to the rows."""
    return (fits * vf["fit_inner"] + train_containers * ctx.F_train + predict_containers * ctx.F + rows * vf["rate"]
            + vf["score_full"] * rows / ctx.n_full)


def cv_old_seconds(c: dict, container: float, end: int) -> float:
    """F0's CV container under the 2026-10-04 costing (m2-f0's rule): 5 extra fits of the mixed model, 3,000
    out-of-fold rows, and 1 (low) or 10 (high) extra containers over the F3 unit's 2."""
    mx = c["mixes"]["mixed"]
    return 5 * mx["fit"] + cp.at(mx["predict"], 3000) + cp.at(c["score"], 3000) + 3000 * c["container_io_per_row"] \
        + (1, 10)[end] * container


def cv_measured_seconds(m: Model, ctx: Ctx, end: int = 0) -> float:
    """One 5-fold CV of a valid proposal from its measured fit and per-row rate (5 fits on 2,400 rows, linear in rows;
    3,000 out-of-fold rows predicted). Low (end 0): the one-container layout the configs set (cv_layout
    "one_container", design §4.3; harness/evaluator.py cv): a CV train container that fits the folds and predicts the
    held-out rows, then a predict container that returns the out-of-fold matrix. High (end 1): per-fold containers,
    A11's alternative, a train and a predict container per fold (10)."""
    vf = valid_formula(m, ctx)
    inner = 5 * 0.8 * vf["fit_inner"] + 3000 * vf["rate"]
    return inner + (1, 5)[end] * (ctx.F_train + ctx.F)


def loop_item_hours(m: Model, ctx: Ctx, valid: float, spec: dict, end: int, c: dict, container: float,
                    f1_rule: str = "all", cv: str = "measured", scale: float = 1.0,
                    near_in_loop: bool = False) -> tuple[float, float, float]:
    """(slot-hours, attempts, per-attempt seconds) for ``valid`` valid proposals of loops with this arm, n mix and K.
    ``near_in_loop``: prefix-scored proposals near δ are also completed here (items with no near-δ item of their own)."""
    if valid <= 0:
        return 0.0, 0.0, 0.0
    att_per_loop, _, _ = attempts_per_loop(spec["K"], m.fail)
    attempts = valid / spec["K"] * att_per_loop  # the loops are fixed: a capped loop stops short of K
    per = 0.0
    for n, w in spec["n_mix"].items():
        n = int(n)
        prefix = spec["arm"] in ("F0", "F3") or (spec["arm"] == "F1" and f1_rule != "all")
        if not prefix:
            per += w * per_attempt(m.units, ("all",), ctx)
            continue
        share = m.completion_share(end, near_in_loop or (f1_rule == "accepted_or_near_delta" and spec["arm"] == "F1"))
        cvs = 0.0
        if spec["arm"] == "F0":
            cvs = cv_old_seconds(c, container, end) if cv == "old" else cv_measured_seconds(m, ctx, end)
        per += w * per_attempt(m.units, ("prefix", n), ctx, share, ctx.n_full - ctx.rows_a(n), cvs)
    per *= scale
    return attempts * per / 3600, attempts, per


def real_loop_hours(m: Model, ctx: Ctx, inp: Inputs, cost: dict, loops: float, end: int, gate_s: float) -> tuple[float, float, float]:
    """Real-data F1 loops: per-attempt cost averaged over the datasets (equal loops each). Under prefix scoring,
    would-accept and near-δ proposals are completed (M3 has no near-δ item of its own)."""
    att_per_loop, _, _ = attempts_per_loop(cost["K"], m.fail)
    per = 0.0
    names = cost["datasets"]
    for name in names:
        d = inp.real[name]
        full = int(d["rows_dedup"])
        pool = int(d["test_pool"])
        if cost["scoring"][end] == "all":
            rows_a, rows_b = full, 0
        else:
            rows_a = REAL_NONPRIV + min(pool, ctx.prefix_rows)
            rows_b = full - rows_a
        share = m.completion_share(end, True)
        per += per_attempt(m.units, ("real", rows_a, True), ctx, share if rows_b > 0 else 0.0, rows_b) / len(names)
    per += gate_s
    attempts = loops * att_per_loop
    return attempts * per / 3600, attempts, per


def gate_refit3_seconds(m: Model, ctx: Ctx, n: float) -> float:
    """A refit gate (fresh-seed replay, k = 3) on every attempt greedy would accept: 3 x (train + predict V rows),
    per attempt (the diagnostic's would-accept share of valid proposals)."""
    vf = valid_formula(m, ctx)
    per_decision = 3 * rerun_seconds(vf, ctx, 1, 1, 1, n)
    valid_frac = len(m.valid()) / len(m.units)
    return valid_frac * m.accept_share_diag * per_decision


@dataclass
class Row:
    id: str
    window: str
    milestone: str
    source: str
    method: str
    count_low: float
    count_high: float
    hours_low: float
    hours_high: float
    attempts_low: float = 0.0
    attempts_high: float = 0.0
    per_unit_low: float = 0.0
    per_unit_high: float = 0.0
    old_low: float | None = None
    old_high: float | None = None
    old_orig_low: float | None = None
    old_orig_high: float | None = None
    explicit_in_plan: bool | None = None
    core: bool | None = None
    note: str = ""


def cp_rows(c: dict, items: list[dict], container: float | None) -> dict[str, dict]:
    cp.ITEMS = items
    return {r["id"]: r for r in cp.project(c, container=container)}


def project_all(inp: Inputs, models: dict[str, Model], ctx: Ctx, primary: str = PRIMARY, second: str = SECOND,
                f1_rule: str = "all", cv: str = "measured", scale: float = 1.0, gates: str = "measured",
                descope: int = 0, controls: str = "cp", a11_m1: bool = False) -> list[Row]:
    """Every item of M1-remaining, G1-to-M2, M2 and M3 under one set of choices (the base case and each sensitivity).
    ``a11_m1``: the F0, F3 and D2 pilots run late in M1 (design §12 A11's recommendation, still open) instead of in
    M2's m1m2-new-arm-pilots."""
    c = inp.cp_costs
    bc = c["container"] - c["bytecode_saving_per_container"]
    old = cp_rows(c, inp.items, bc)
    orig = cp_rows(c, inp.items, None)
    byid = {it["id"]: it for it in inp.items}
    P, S = models[primary], models[second]
    vfP = valid_formula(P, ctx)
    rows: list[Row] = []

    def oldv(i):
        o, g = old.get(i), orig.get(i)
        return dict(old_low=o["hours_low"] if o else None, old_high=o["hours_high"] if o else None,
                    old_orig_low=g["hours_low"] if g else None, old_orig_high=g["hours_high"] if g else None)

    # ---- M1 remaining (from Oct 9)
    frontier, smoke = models[FRONTIER], models[SECOND]
    rt_s = (ts(inp.redteam["finished_utc"]) - ts(inp.redteam["started_utc"])).total_seconds()
    luna_unit = per_attempt(models[PRIMARY].units, ("all",), ctx) * scale
    rows.append(Row("m1-haiku-diag", "M1-remaining", "M1", "decisions.md 2026-10-08 (later)",
                    "assumed: luna (v8s) per-unit cost, full stream", 40, 40, 40 * luna_unit / 3600, 40 * luna_unit / 3600,
                    40, 40, luna_unit, luna_unit, explicit_in_plan=False,
                    note="Haiku 5.5 (v9s), 40 one-step units; luna-like per-unit cost assumed"))
    rows.append(Row("m1-redteam-rerun", "M1-remaining", "M1", f"results/redteam/{REDTEAM_RUN}/meta.json",
                    "measured: the last red-team's wall time, one slot", 1, 1, rt_s / 3600, rt_s / 3600, per_unit_low=rt_s,
                    per_unit_high=rt_s, explicit_in_plan=False, note=f"{rt_s / 60:.1f} min on one slot; each further re-run adds the same"))
    prep = starter_prepare_seconds(c, ctx, ctx.n_full)
    rows.append(Row("m1-draw-prepare", "M1-remaining", "M1", "docs/m1-harness-design.md §5.3; harness/config.py SCIENCE_FILES",
                    "assumed: starter cache rebuilt per draw (bytecode start-ups + starter predict)", 16, 16,
                    16 * prep / 3600, 16 * prep / 3600, per_unit_low=prep, per_unit_high=prep, explicit_in_plan=False,
                    note="the speed line changes harness/prompt.py, which is in the draw-cache hash, so the 16 pilot and "
                         "probe starter caches are rebuilt"))
    for rid, loops, m, src, note, was in (
            ("m1-luna-pilot", 24, P, "harness/configs/m1-pilot.json group m1-pilot", "4 instances x 3 n x 2 pilot draws",
             "m1-pilot-f1-llm"),
            ("m1-luna-probes", 8, P, "harness/configs/m1-pilot.json group m1-probe", "criterion-3 probes, n = 2,000",
             "m1-criterion3-extra-pilot"),
            ("m1-sol-frontier", 2, frontier, "harness/configs/m1-frontier.json", "gpt-6.1-sol Flex with the speed line (v4s)", None),
            ("m1-glm-smoke", 6, smoke, "harness/configs/m1-smoke2.json cells", "GLM-5.3 with the speed line (v7s)",
             "m1-second-proposer-smoke")):
        att, valid, capped = attempts_per_loop(100, m.fail)
        per = per_attempt(m.units, ("all",), ctx) * scale
        h = loops * att * per / 3600
        rows.append(Row(rid, "M1-remaining", "M1", src, f"measured: {m.label} per attempt, F1 full stream", loops * 100,
                        loops * 100, h, h, loops * att, loops * att, per, per, explicit_in_plan=True,
                        note=f"{note}; {loops} loops x {att:.1f} attempts (failure rate {m.fail:.3f})"
                             + ("; capped at 150, K not reached" if capped else "")
                             + (f"; old = compute_items' {was} ({byid[was]['count_low']:,}-{byid[was]['count_high']:,} "
                                "proposals, the item it replaces)" if was else ""),
                        **(oldv(was) if was else {})))
    units_all = [unit_view(r, "dryrun-20261006", r.get("proposer_label") or r.get("proposer_kind"))
                 for r in inp.loop_records.get("dryrun-20261006", []) if int(r.get("a") or 0) > 0]
    grid = control_grid(inp.controls_config)
    for iid in ("m1-pilot-c2", "m1-pilot-c3", "m1-pilot-c5", "m1-pilot-c5-sensitivity"):
        it = byid["m1-pilot-c5" if iid == "m1-pilot-c5-sensitivity" else iid]  # the sensitivity mixes cost like C5
        # the approved grid at both readings (harness/configs/m1-controls.json; compute_items' high counts); only the
        # per-unit cost differs between low and high
        n = sum(grid.get(lab, 0) for lab in CONTROL_LABELS[iid]) or (2424 if iid == "m1-pilot-c5-sensitivity" else it["count_high"])
        pu = [cp.unit_seconds(it, cp.RULES[it["id"]], e, c, "mixed", bc,
                              (it["predict_rows_per_unit_low"], it["predict_rows_per_unit_high"])[e]) for e in (0, 1)]
        meth = ("compute_projection per-unit cost (bytecode image), approved grid" if iid != "m1-pilot-c5-sensitivity"
                else "compute_projection per-unit cost of m1-pilot-c5 (bytecode image), approved grid")
        if controls == "measured":
            pu = [control_measured_seconds(units_all, CONTROL_KINDS[iid], ctx)] * 2
            meth = "sensitivity: the dry run's measured host cost, approved grid"
        note = {"m1-pilot-c5-sensitivity": "the two C5 sensitivity mixes on the 12 pilot-draw-0 cells: 24 loops x 101"}.get(
            iid, f"not run yet; m1-controls.json: {n // 101} loops x 101 (compute_items' low reading, 1 loop per n, is "
                 "below the approved grid)")
        rows.append(Row(iid, "M1-remaining", "M1", "harness/configs/m1-controls.json; analysis/compute_items.json", meth,
                        n, n, n * pu[0] / 3600, n * pu[1] / 3600, per_unit_low=pu[0], per_unit_high=pu[1],
                        explicit_in_plan=it["explicit_in_plan"] if iid != "m1-pilot-c5-sensitivity" else False, note=note,
                        **(oldv(iid) if iid in old else {})))
    chk = mean(sandbox_check_seconds(x, ctx) for x in inp.sandbox_checks) if inp.sandbox_checks else 0.0
    rows.append(Row("m1-controls-sandbox-checks", "M1-remaining", "M1", "docs/m1-harness-design.md §6; dryrun sandbox_check.json",
                    "measured: dry-run sandbox checks (sandbox train + predict + host refit over the stream)", 360, 360,
                    360 * chk / 3600, 360 * chk / 3600, per_unit_low=chk, per_unit_high=chk, explicit_in_plan=False,
                    note="120 control loops x 3 nested K reads (10, 30, 100)"))
    if a11_m1:
        hl = hh = al = ah = 0.0
        for spec in A11_PILOTS:
            for end in (0, 1):
                h, a, _ = loop_item_hours(P, ctx, A11_LOOPS[end] * spec["K"], spec, end, c, bc, f1_rule, cv, scale)
                if end == 0:
                    hl, al = hl + h, al + a
                else:
                    hh, ah = hh + h, ah + a
        n_lo, n_hi = (len(A11_PILOTS) * A11_LOOPS[e] * 100 for e in (0, 1))
        rows.append(Row("m1-a11-arm-pilots", "M1-remaining", "M1+M2", "docs/m1-harness-design.md §12 A11; analysis/compute_items.json",
                        f"measured: {P.label} per attempt; F0 prefix + CV, F3 prefix, D2 F1 full stream", n_lo, n_hi, hl, hh, al, ah,
                        hl * 3600 / al, hh * 3600 / ah, explicit_in_plan=False,
                        note=f"A11's reading (open): F0 (n = 200), F3 (n = 200) and D2 (n = 2,000) pilots of "
                             f"{A11_LOOPS[0]}-{A11_LOOPS[1]} loops each late in M1; moved out of m1m2-new-arm-pilots, "
                             "whose K = 300 share stays in M2"))

    # ---- M2: every M2 and M1+M2 item of compute_items.json (and compute_projection's purity row)
    m2_ids = [i["id"] for i in inp.items if i["milestone"] in ("M2", "M1+M2")] + ["purity-check-per-proposal (M2)"]
    for iid in m2_ids:
        it = byid.get(iid)
        o = old.get(iid)
        ms = it["milestone"] if it else "M2"
        ex = it["explicit_in_plan"] if it else False
        if iid in LLM_LOOP_ITEMS or iid == "m1m2-new-arm-pilots":
            hl, hh, al, ah, pl, ph = [0.0] * 6
            for end in (0, 1):
                n_valid = (it["count_low"], it["count_high"] - STARTER_MARGIN.get(iid, 0))[end]
                parts = [(1.0, LLM_LOOP_ITEMS[iid])] if iid in LLM_LOOP_ITEMS else \
                    [(w, s) for w, s in NEW_ARM_SHARES if not a11_m1 or s["K"] == 300]
                h = a = 0.0
                for w, spec in parts:
                    sc = descope_scale(iid, spec, descope)
                    hh_, aa_, _ = loop_item_hours(P, ctx, w * n_valid * sc, spec, end, c, bc, f1_rule, cv, scale)
                    h, a = h + hh_, a + aa_
                if end == 0:
                    hl, al, pl = h, a, (h * 3600 / a if a else 0.0)
                else:
                    hh, ah, ph = h, a, (h * 3600 / a if a else 0.0)
            arm = LLM_LOOP_ITEMS.get(iid, {}).get("arm", "F0/F3/D2/K300")
            rule = {"F0": "prefix + CV", "F3": "prefix", "F0/F3/D2/K300": "F0/F3 prefix, D2/K=300 per F1's rule"}.get(
                arm, "full stream" if f1_rule == "all" else f"prefix ({f1_rule})")
            bits = ["valid proposals = count minus its starter margin"] if iid in STARTER_MARGIN else []
            if iid == "m1m2-new-arm-pilots" and a11_m1:
                bits.append("K = 300 share only (F0/F3/D2 pilots in M1's m1-a11-arm-pilots)")
            if arm in ("F0", "F0/F3/D2/K300"):
                bits.append("CV: 2026-10-04 placeholder (sensitivity)" if cv == "old" else
                            "CV from measured luna fits: one-container layout (low), per-fold containers (high)")
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json", f"measured: {P.label} per attempt, {arm}, {rule}",
                            it["count_low"], it["count_high"], hl, hh, al, ah, pl, ph, explicit_in_plan=ex,
                            note="; ".join(bits), **oldv(iid)))
        elif iid in SUBSUMED:
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json" if it else "analysis/compute_projection.py",
                            "subsumed in the measured items", it["count_low"] if it else 0, it["count_high"] if it else 0,
                            0.0, 0.0, explicit_in_plan=ex, note=SUBSUMED[iid], **oldv(iid)))
        elif iid in ("m2-gate-occam-reproductions",) and gates == "measured":
            hrs = []
            for end in (0, 1):
                n = it[("count_low", "count_high")[end]]
                R = it[("predict_rows_per_unit_low", "predict_rows_per_unit_high")[end]]
                per = per_attempt(P.units, ("rows", R, False), ctx) * scale
                hrs.append((n * per / 3600, n, per))
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json", f"measured: {P.label} per attempt at the item's rows (no purity)",
                            it["count_low"], it["count_high"], hrs[0][0], hrs[1][0], hrs[0][1], hrs[1][1], hrs[0][2], hrs[1][2],
                            explicit_in_plan=ex, note="each reproduction is a new LLM proposal: failed ones cost what they used",
                            **oldv(iid)))
        elif iid in ("m2-gate-fresh-seed", "m2-spotcheck-scoring") and gates == "measured":
            rule = cp.RULES[iid]
            hrs = []
            for end in (0, 1):
                n = it[("count_low", "count_high")[end]]
                fits = rule.get("fits", (it["fits_per_unit"],) * 2)[end]
                cont = rule.get("containers", (0, 0))[end]
                R = it[("predict_rows_per_unit_low", "predict_rows_per_unit_high")[end]]
                per = rerun_seconds(vfP, ctx, fits, cont / 2, cont / 2, R) * scale
                hrs.append((n * per / 3600, per))
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json",
                            f"measured: valid {P.label} fit and per-row rate at the item's fits, containers and rows",
                            it["count_low"], it["count_high"], hrs[0][0], hrs[1][0], per_unit_low=hrs[0][1],
                            per_unit_high=hrs[1][1], explicit_in_plan=ex, **oldv(iid)))
        elif iid == "m1m2-near-delta-rescore" and gates == "measured":
            hrs = []
            for end in (0, 1):
                n = it[("count_low", "count_high")[end]]
                R = it[("predict_rows_per_unit_low", "predict_rows_per_unit_high")[end]]
                pool = NEAR_LLM_POOL[end]
                keep = sum(v * descope_scale(k, {}, descope) for k, v in pool.items() if k in ("m2-f0", "m2-f3")) / sum(pool.values())
                h = units_ = 0.0
                for frac, sub in cp.RULES[iid]["shares"][end]:
                    if sub.get("model") == "llm":
                        # stage B with the kept artifact (loop.py _stage_b, design §5.4): one predict container, no refit
                        k_units = n * frac * keep
                        h += k_units * rerun_seconds(vfP, ctx, 0, 0, 1, R) * scale / 3600
                    else:
                        k_units = n * frac
                        h += k_units * cp.unit_seconds(it, sub, end, c, "mixed", bc, R) / 3600
                    units_ += k_units
                hrs.append((h, units_, h * 3600 / units_ if units_ else 0.0))
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json",
                            "LLM share measured (valid luna rate at the item's rows, kept artifact: one predict container); "
                            "control shares compute_projection",
                            hrs[0][1], hrs[1][1], hrs[0][0], hrs[1][0], per_unit_low=hrs[0][2],
                            per_unit_high=hrs[1][2], explicit_in_plan=ex,
                            note=f"the item's own near-delta share (2-40%); its count {it['count_low']:,}-{it['count_high']:,} "
                                 "less D2's and K = 300's part of the LLM share at the high reading (F1 loops here, whose "
                                 "near-delta cost is in their own items)"
                                 + (f"; F0/F3 part x {descope_scale('m2-f0', {}, descope):.1f} (descoping)" if descope >= 3 else ""),
                            **oldv(iid)))
        elif iid == "m2-gate-train-cv" and cv == "measured":
            cvm = [cv_measured_seconds(P, ctx, end) * scale for end in (0, 1)]
            hrs = [it[("count_low", "count_high")[end]] * cvm[end] / 3600 for end in (0, 1)]
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json",
                            f"measured: valid {P.label} fit and per-row rate; one-container CV (low), per-fold containers (high)",
                            it["count_low"], it["count_high"], hrs[0], hrs[1], per_unit_low=cvm[0], per_unit_high=cvm[1],
                            explicit_in_plan=ex, note="the CV container itself has never run (cv_seconds_used is null in "
                                                      "every record); its fits are luna's measured ones", **oldv(iid)))
        elif iid in CONTROL_KINDS and controls == "measured":
            per = control_measured_seconds(units_all, CONTROL_KINDS[iid], ctx)
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json", "sensitivity: the dry run's measured host cost",
                            it["count_low"], it["count_high"], it["count_low"] * per / 3600, it["count_high"] * per / 3600,
                            per_unit_low=per, per_unit_high=per, explicit_in_plan=ex, **oldv(iid)))
        else:
            exc = (it and cp.RULES.get(iid, {}).get("exclude")) or ""
            meth = "excluded (as in compute_projection)" if exc else "compute_projection (bytecode image)"
            cl, ch, hl, hh, note = it["count_low"], it["count_high"], o["hours_low"], o["hours_high"], exc
            if iid == "m2-gate-train-cv":
                meth = "compute_projection placeholder (sensitivity): the 2026-10-04 mixed-model CV"
            elif iid in ("m2-gate-fresh-seed", "m2-spotcheck-scoring", "m2-gate-occam-reproductions", "m1m2-near-delta-rescore"):
                meth = "compute_projection placeholder (sensitivity)"
            elif iid == "m1m2-shadow-n20k-extra":
                # K = 300 is an F1 arm on the full stream here, and prefix-scored LLM proposals already predict
                # m_n = max(prefix_rows, shadow_R x n) rows in the measured costing
                keep = (SHADOW_HIGH - SHADOW_K300) / SHADOW_HIGH
                ch, hh = ch * keep, hh * keep
                note = (f"K = 300's {SHADOW_K300:,} n = 20k proposals removed from the high count ({SHADOW_HIGH:,}): an F1 "
                        "arm on the full stream here, and the measured prefix costing already predicts m_n rows")
            elif iid == "m1m2-analysis" and descope:
                cut = llm_loops_cut(descope)
                hl, hh = hl * (cl - cut) / cl, hh * (ch - cut) / ch
                cl, ch = cl - cut, ch - cut
                note = f"{cut:.0f} descoped LLM loops removed"
            rows.append(Row(iid, "M2", ms, "analysis/compute_items.json", meth, cl, ch, hl, hh, explicit_in_plan=ex,
                            note=note, **oldv(iid)))

    # ---- M3 (analysis/compute_items_m3.json)
    m2rows = {r.id: r for r in rows if r.window == "M2"}
    for it in inp.m3_items:
        cost = it["costing"]
        meth = cost["method"]
        hrs, atts, pers = [], [], []
        for end in (0, 1):
            m = P if cost.get("proposer", "primary") == "primary" else S
            if meth == "llm_loops":
                loops = cost["loops"][end] if isinstance(cost["loops"], list) else cost["loops"]
                loops *= descope_scale(it["id"], {}, descope)
                spec = {"arm": "F1" if cost["scoring"][end] == "all" else "F3", "n_mix": cost["n_mix"], "K": cost["K"]}
                h, a, per = loop_item_hours(m, ctx, loops * cost["K"], spec, end, c, bc, f1_rule if spec["arm"] == "F1" else "all",
                                            cv, scale, near_in_loop=True)
                if cost["gate"][end] == "refit3":
                    n_mean = sum(int(n) * w for n, w in cost["n_mix"].items())
                    g = gate_refit3_seconds(m, ctx, n_mean) * scale
                    h += a * g / 3600
                    per += g
            elif meth == "llm_real_loops":
                loops = cost["loops"][end] if isinstance(cost["loops"], list) else cost["loops"]
                g = gate_refit3_seconds(m, ctx, cost.get("n", 1100)) if cost["gate"][end] == "refit3" else 0.0
                h, a, per = real_loop_hours(m, ctx, inp, cost, loops, end, g)
                h, per = h * scale, per * scale
            elif meth == "llm_reproductions":
                n = it[("count_low", "count_high")[end]]
                if it["id"] == "m3-occam-strategy-audit" and end == 1:
                    n -= 3 * llm_loops_cut(descope)  # its high reading audits all 664 M2 LLM loops x k = 3
                per = per_attempt(m.units, ("rows", cost["rows"][end], False), ctx) * scale
                h, a = n * per / 3600, n
            elif meth == "like_m2":
                src = m2rows[cost["m2_item"]]
                h = (src.hours_low, src.hours_high)[end] * cost["scale"]
                a, per = 0.0, (src.per_unit_low, src.per_unit_high)[end]
            elif meth == "seconds":
                per = cost["seconds"][end]
                a = it[("count_low", "count_high")[end]]
                h = a * per / 3600
            elif meth == "starter_prepare":
                per = starter_prepare_seconds(c, ctx, cost["rows"])
                a = it[("count_low", "count_high")[end]]
                h = a * per / 3600
            else:
                raise SystemExit(f"unknown costing method {meth} in {it['id']}")
            hrs.append(h)
            atts.append(a)
            pers.append(per)
        rows.append(Row(it["id"], "M3", "M3", "analysis/compute_items_m3.json", f"{meth}; " + _m3_note(cost, P, S),
                        it["count_low"], it["count_high"], hrs[0], hrs[1], atts[0], atts[1], pers[0], pers[1],
                        explicit_in_plan=it["explicit_in_plan"], core=it["core"]))

    # ---- the rest of compute_items.json: pre-M2 work still ahead (G1-to-M2), and items done, excluded or not needed
    for iid, (status, why) in ITEM_STATUS.items():
        it, o = byid.get(iid), old.get(iid)
        if it is None:
            continue
        if status != "ahead":
            rows.append(Row(iid, NOT_COUNTED, it["milestone"], "analysis/compute_items.json", status, it["count_low"],
                            it["count_high"], 0.0, 0.0, explicit_in_plan=it["explicit_in_plan"], note=why, **oldv(iid)))
        elif iid == "pre-m2-draw-setup":
            n = 120  # the main draws; the 8 pilot pairs are M1's m1-draw-prepare
            prep_main = starter_prepare_seconds(c, ctx, ctx.n_full)
            rows.append(Row(iid, "G1-to-M2", it["milestone"], "analysis/compute_items.json; design §5.3",
                            "assumed: starter cache per draw (bytecode start-ups + starter predict), as m1-draw-prepare",
                            n, n, n * prep_main / 3600, n * prep_main / 3600, per_unit_low=prep_main, per_unit_high=prep_main,
                            explicit_in_plan=it["explicit_in_plan"], note=why, **oldv(iid)))
        else:
            rows.append(Row(iid, "G1-to-M2", it["milestone"], "analysis/compute_items.json", "compute_projection (bytecode image)",
                            it["count_low"], it["count_high"], o["hours_low"], o["hours_high"],
                            explicit_in_plan=it["explicit_in_plan"], note=why, **oldv(iid)))
    return rows


def llm_loops_cut(step: int) -> float:
    """M2 LLM loops removed by PLAN §13's descoping steps 1-3 (K = 300's 24, D2's 40, a fifth of F0/F3's 240)."""
    cut = 0.0
    if step >= 1:
        cut += LLM_LOOPS_M2["m2-k300"]
    if step >= 2:
        cut += LLM_LOOPS_M2["m2-d2"]
    if step >= 3:
        cut += 0.2 * (LLM_LOOPS_M2["m2-f0"] + LLM_LOOPS_M2["m2-f3"])
    return cut


def _m3_note(cost: dict, P: Model, S: Model) -> str:
    m = P if cost.get("proposer", "primary") == "primary" else S
    bits = [f"proposer {m.label}"] if cost.get("proposer") else []
    if cost.get("method") == "seconds":
        bits.append(f"{cost['seconds'][0]}-{cost['seconds'][1]} s per loop (compute_projection's m1m2-analysis assumption)")
    if cost.get("method") == "starter_prepare":
        bits.append("a starter cache per (dataset, draw) at bytecode start-ups")
    if "scoring" in cost:
        bits.append(f"scoring {cost['scoring'][0]} (low) / {cost['scoring'][1]} (high)")
    if "gate" in cost and cost["gate"] != ["none", "none"]:
        bits.append(f"gate {cost['gate'][0]} (low) / {cost['gate'][1]} (high)")
    if cost.get("method") == "like_m2":
        bits.append(f"{cost['m2_item']} x {cost['scale']:.3f}")
    return "; ".join(bits)


CONTROL_KINDS = {"m1-pilot-c2": ("c2",), "m2-c2": ("c2",), "m1-pilot-c3": ("c3r", "c3t"), "m2-c3": ("c3r", "c3t"),
                 "m1-pilot-c5": ("c5",), "m2-c5": ("c5",), "m1-pilot-c5-sensitivity": ("c5",)}


def control_measured_seconds(units: list[dict], labels: tuple[str, ...], ctx: Ctx) -> float:
    """Sensitivity: a control proposal at the dry run's measured host costs (n = 200, K = 12, one loop each), moved to
    the F1 grid's n mix by the host predict rate: fit + rate x stage-A rows + scoring, plus stage B for the dry run's
    would-accept share (host-evaluated controls complete in-process, design §5.4)."""
    us = [u for u in units if u["source"] == "dryrun-20261006" and u["proposer"] in labels]
    if not us:
        return float("nan")
    rate = mean(u["host_us_per_row"] / 1e6 for u in us if u["host_us_per_row"] is not None and not u["predict_timeout"])
    acc = sum(1 for u in us if u["would_accept"]) / len(us)
    per = 0.0
    for n, w in N_SPLIT.items():
        ra = ctx.rows_a(int(n))
        per += w * (mean(u["train"] for u in us) + rate * ra + mean(u["score"] for u in us) + acc * rate * (ctx.n_full - ra))
    return per


def descope_scale(iid: str, spec: dict, step: int) -> float:
    """PLAN §13's descoping order, applied cumulatively up to ``step`` (0 = none)."""
    s = 1.0
    if step >= 1 and (iid == "m2-k300" or (iid == "m1m2-new-arm-pilots" and spec.get("K") == 300)):
        s = 0.0
    if step >= 2 and (iid == "m2-d2" or (iid == "m1m2-new-arm-pilots" and spec.get("arm") == "F1" and spec.get("K") == 100)):
        s = 0.0
    if step >= 3 and iid in ("m2-f0", "m2-f3"):
        s *= 0.8
    if step >= 4 and iid == "m3-online-confirmation":
        s *= 0.5
    if step >= 5 and iid == "m3-second-proposer":
        s *= 40 / 60
    return s


def starter_prepare_seconds(c: dict, ctx: Ctx, rows: float) -> float:
    """One starter cache (design §5.3): the starter trained in the sandbox, predicted on the stream, scored, and its
    CV score (CV container + predict container), at bytecode start-ups and the timed starter's own costs."""
    st = c["mixes"]["starter"]
    return (2 * ctx.F_train + 6 * st["fit"] + 2 * ctx.F + cp.at(st["predict"], rows) + rows * c["container_io_per_row"]
            + cp.at(c["score"], rows))


def sandbox_check_seconds(x: dict, ctx: Ctx) -> float:
    return (f0(x.get("sandbox_train_seconds")) + f0(x.get("sandbox_predict_seconds")) + f0(x.get("host_refit_fit_seconds"))
            + f0(x.get("host_refit_predict_us_per_row")) * ctx.n_full / 1e6)


def totals(rows: list[Row]) -> dict[str, tuple[float, float]]:
    t = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        t[r.window][0] += r.hours_low
        t[r.window][1] += r.hours_high
        if r.window == "M3":
            k = "M3 core" if r.core else "M3 implied"
            t[k][0] += r.hours_low
            t[k][1] += r.hours_high
    return {k: tuple(v) for k, v in t.items()}


def capacity(window: str) -> float:
    a, b = WINDOWS[window]
    return (b - a).total_seconds() / 3600 * WORKERS


def m1_schedule(rows: list[Row], sol: Model, ctx: Ctx, util: float, scale: float = 1.0) -> list[dict]:
    """Wall-clock finish of M1-remaining (low, high) in the plan's order. Everything except the gpt-6.1-sol loops and
    the $0 control stage runs first, on the 3 slots at ``util``. Then the sol loops run last, one at a time
    (m1-frontier.json: loops_in_flight 1; decisions.md 2026-10-04 and 2026-10-08), each attempt an API wait followed by
    its slot time, so they take attempts x (API + slot) of wall time on one slot; the control stage fills the other 2
    slots at ``util`` meanwhile, and control work that does not fit beside them runs before them. Paid loops are not
    put beside sol (its budget reservation is why it runs last)."""
    m1 = [r for r in rows if r.window == "M1-remaining"]
    A = mean(u["api"] for u in sol.units if u["api"] is not None)
    C = per_attempt(sol.units, ("all",), ctx) * scale
    att, _, _ = attempts_per_loop(100, sol.fail)
    has_sol = any(r.id == "m1-sol-frontier" for r in m1)
    tail_h = SOL_LOOPS * att * (A + C) / 3600 if has_sol else 0.0
    out = []
    for end in (0, 1):
        hv = lambda r: (r.hours_low, r.hours_high)[end]
        w_sol = sum(hv(r) for r in m1 if r.id == "m1-sol-frontier")
        w_fill = sum(hv(r) for r in m1 if r.id in FILLER_IDS)
        w_first = sum(hv(r) for r in m1) - w_sol - w_fill
        beside = (WORKERS - 1) * util * tail_h
        first_h = (w_first + max(w_fill - beside, 0.0)) / (WORKERS * util)
        total_h = first_h + tail_h
        out.append({"first_h": first_h, "tail_h": tail_h, "sol_api_s": A, "sol_slot_s": C, "sol_attempts": SOL_LOOPS * att,
                    "fill_slot_h": w_fill, "fill_beside_slot_h": min(w_fill, beside), "beside_capacity_slot_h": beside,
                    "wall_h": total_h, "finish": M1_START + timedelta(hours=total_h)})
    return out


# -------------------------------------------------------------------------------------------------------- analysis
@dataclass
class Report:
    units: list[dict]
    sessions: list[dict]
    fixed: dict
    ctx: Ctx
    models: dict[str, Model]
    rows: list[Row]
    tot: dict
    sens: list[tuple[str, dict]]
    descope: list[tuple[str, dict]]
    util: dict
    notes: dict
    a11_rows: list[Row] = field(default_factory=list)  # the A11 reading: F0/F3/D2 pilots late in M1
    a11_tot: dict = field(default_factory=dict)
    sched: dict = field(default_factory=dict)  # {"base" | "a11": {"measured" | "full": m1_schedule(...)}}


def joint_bootstrap(P: Model, reps: int = 2000, seed: int = 20261008) -> tuple[tuple[float, list[dict]], tuple[float, list[dict]], float]:
    """Resample the primary proposer's units with replacement, failure rate and cost together, and return the resamples
    at the 2.5th and 97.5th percentiles of slot-hours per K = 100 full-stream loop, with the point value."""
    rng = random.Random(seed)
    sims = []
    for _ in range(reps):
        us = rng.choices(P.units, k=len(P.units))
        k = sum(1 for u in us if u["status"] != "valid")
        if k == len(us):
            continue
        sims.append((attempts_per_loop(100, k / len(us))[0] * mean(u["total"] for u in us) / 3600, us))
    sims.sort(key=lambda x: x[0])
    point = attempts_per_loop(100, P.fail)[0] * mean(u["total"] for u in P.units) / 3600
    return sims[int(0.025 * len(sims))], sims[int(0.975 * len(sims)) - 1], point


def analyse(inp: Inputs) -> Report:
    units = build_units(inp)
    fx = fixed_predict(inp.bytecode_runs)
    ctx = make_ctx(inp, fx)
    models = proposer_models(inp, units)
    sess = session_rows(inp, units)
    rows = project_all(inp, models, ctx)
    tot = totals(rows)
    a11_rows = project_all(inp, models, ctx, a11_m1=True)
    a11_tot = totals(a11_rows)
    P = models[PRIMARY]
    sens = []
    sens.append(("F0, F3 and D2 pilots late in M1 (A11's recommendation, open), not in M2", a11_tot))
    sens.append(("F1 under accepted_or_near_delta (design §4.5's M2 option)", totals(project_all(inp, models, ctx, f1_rule="accepted_or_near_delta"))))
    for lab, v in (("DeepSeek-V4-Flash-0731 (v0) in place of luna", DEEPSEEK), ("DeepSeek in-loop pilot records in place of luna", "pilot-ds"),
                   ("GLM-5.3 with the speed line (v7s) in place of luna", SECOND), ("gpt-6.1-sol with the speed line (v4s) in place of luna", FRONTIER)):
        sens.append((lab, totals(project_all(inp, models, ctx, primary=v))))
    lo, hi = boot_ci([u["total"] for u in P.units])
    m0 = per_attempt(P.units, ("all",), ctx)
    sens.append((f"luna per-attempt cost at its bootstrap 95% bounds ({lo:.0f}-{hi:.0f} s vs {m0:.0f} s; failure rate fixed)",
                 _merge(totals(project_all(inp, models, ctx, scale=lo / m0)), totals(project_all(inp, models, ctx, scale=hi / m0)))))
    fk = P.fail_kn or (sum(1 for u in P.units if u["status"] != "valid"), len(P.units))
    wl, wh = wilson(*fk)
    sens.append((f"luna failure rate at its Wilson 95% bounds ({wl:.2f}-{wh:.2f} vs {P.fail:.2f}; per-attempt cost fixed)",
                 _merge(totals(project_all(inp, {**models, PRIMARY: replace(P, fail=wl)}, ctx)),
                        totals(project_all(inp, {**models, PRIMARY: replace(P, fail=wh)}, ctx)))))
    (jl, ul), (jh, uh), jp = joint_bootstrap(P)
    ml, mh = model_from_units(P.label, ul, P), model_from_units(P.label, uh, P)
    sens.append((f"luna resampled jointly, failure rate and cost (the resamples at the 2.5th and 97.5th percentiles of slot-h "
                 f"per K = 100 loop: {jl:.2f}-{jh:.2f} vs {jp:.2f})",
                 _merge(totals(project_all(inp, {**models, PRIMARY: ml}, ctx)), totals(project_all(inp, {**models, PRIMARY: mh}, ctx)))))
    drift = drift_ratio(units)
    sens.append((f"in-loop drift: every LLM cost x {drift:.2f} (the DeepSeek pilot's last-third / all-attempts mean)",
                 totals(project_all(inp, models, ctx, scale=drift))))
    sens.append(("F0's CV and the training-CV gate at the 2026-10-04 placeholder (mixed model; 1 or 10 extra containers)",
                 totals(project_all(inp, models, ctx, cv="old"))))
    sens.append(("gate re-runs, spot check and near-delta rescoring at the old placeholder", totals(project_all(inp, models, ctx, gates="placeholder"))))
    sens.append(("C2, C3 and C5 at the dry run's measured host cost (instead of compute_projection's)",
                 totals(project_all(inp, models, ctx, controls="measured"))))
    desc = [(f"{i}. {DESCOPE[i - 1]}" if i else "0. as projected", totals(project_all(inp, models, ctx, descope=i)))
            for i in range(0, len(DESCOPE) + 1)]
    pilot2 = next((s for s in sess if s["run"] == "pilot-f1-20261006" and s["session"] == 2), None)
    diag_l = next((s for s in sess if s["run"] == DIAG_RUN and PRIMARY in (s.get("variants") or [])), None)
    util = {"pilot S2": pilot2["util3"] if pilot2 else float("nan"),
            "diag luna session": diag_l["util3"] if diag_l else float("nan")}
    u_meas = util["pilot S2"] if util["pilot S2"] == util["pilot S2"] else 1.0
    sched = {k: {"measured": m1_schedule(rr, models[FRONTIER], ctx, u_meas), "full": m1_schedule(rr, models[FRONTIER], ctx, 1.0)}
             for k, rr in (("base", rows), ("a11", a11_rows))}
    notes = {"drift": drift, "luna_ci": (lo, hi), "luna_mean": m0, "fail_wilson": (wl, wh),
             "joint_loop_h": (jl, jh, jp)}
    return Report(units, sess, fx, ctx, models, rows, tot, sens, desc, util, notes, a11_rows, a11_tot, sched)


def _merge(a: dict, b: dict) -> dict:
    """Low from a, high from b."""
    return {k: (a.get(k, (0, 0))[0], b.get(k, (0, 0))[1]) for k in set(a) | set(b)}


def drift_ratio(units: list[dict]) -> float:
    """Mean slot-seconds of the last third of each in-loop pilot loop's attempts over the mean of all its attempts,
    pooled over the pilot's loops (attempts weighted equally)."""
    pilot = [u for u in units if u["source"] == "pilot-f1-20261006"]
    by = defaultdict(list)
    for u in pilot:
        by[u.get("loop_id") or ""].append(u)
    last, allu = [], []
    for us in by.values():
        us = sorted(us, key=lambda u: u["a"])
        last += us[2 * len(us) // 3:]
        allu += us
    return mean(u["total"] for u in last) / mean(u["total"] for u in allu) if allu else 1.0


# ---------------------------------------------------------------------------------------------------------- render
def fmt(v, d=0) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:,.{d}f}"


def lohi(t: tuple[float, float], d=0) -> str:
    a, b = t
    return fmt(a, d) if abs(a - b) < 0.5 * 10 ** -d else f"{fmt(a, d)}-{fmt(b, d)}"


def table(head: list[str], rows: list[list], align: str | None = None) -> list[str]:
    align = align or "|".join(["---"] + ["---:"] * (len(head) - 1))
    return ["| " + " | ".join(head) + " |", "|" + align + "|"] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def wall_days(slot_h: float, util: float) -> float:
    return slot_h / (WORKERS * 24 * util) if util and util > 0 else float("nan")


def render(rep: Report, inp: Inputs, run_id: str) -> str:
    U, ctx, M, T = rep.units, rep.ctx, rep.models, rep.tot
    P = M[PRIMARY]
    u_meas = rep.util["pilot S2"]
    caps = {w: capacity(w) for w in WINDOWS}
    L = [f"# Measured compute projection: {run_id}", "",
         "Generated by `analysis/compute_measured.py` from the M1 records; do not edit by hand. Units are slot-hours: hours "
         f"of one of the {WORKERS} single-threaded worker slots. Numbers and what they assume only; no option is proposed "
         "here. Low and high are the range of the plan's readings (as in `projection-20261004`), not bounds and not a forecast.", ""]
    # headline
    S = rep.sched
    L += ["## Headline: needed slot-hours over each window's slot-hours", ""]
    hrows = []
    for w, label, tt, rr, sk in (
            ("M1-remaining", WINDOW_LABELS["M1-remaining"], T, rep.rows, "base"),
            ("M1-remaining", "M1 remaining with the F0/F3/D2 pilots late in M1 (A11's reading, open)", rep.a11_tot, rep.a11_rows, "a11"),
            ("G1-to-M2", WINDOW_LABELS["G1-to-M2"], T, rep.rows, None),
            ("M2", WINDOW_LABELS["M2"], T, rep.rows, None), ("M3", WINDOW_LABELS["M3"], T, rep.rows, None)):
        t = tt.get(w, (0.0, 0.0))
        o = old_total(rr, w)
        if sk:
            d100 = f"{S[sk]['full'][0]['wall_h'] / 24:.1f}-{S[sk]['full'][1]['wall_h'] / 24:.1f}"
            du = f"{S[sk]['measured'][0]['wall_h'] / 24:.1f}-{S[sk]['measured'][1]['wall_h'] / 24:.1f}"
        else:
            d100 = f"{wall_days(t[0], 1):.1f}-{wall_days(t[1], 1):.1f}"
            du = f"{wall_days(t[0], u_meas):.1f}-{wall_days(t[1], u_meas):.1f}"
        hrows.append([label, lohi(t), fmt(caps[w]), lohi(o) if o else "—", f"{t[0] / caps[w]:.2f}-{t[1] / caps[w]:.2f}",
                      f"{t[0] / (caps[w] * u_meas):.2f}-{t[1] / (caps[w] * u_meas):.2f}", d100, du])
    L += table(["window", "needed, low-high", "window slot-h", "old (2026-10-04), same items", "multiple at 100%",
                f"multiple at measured {u_meas:.0%}", "wall days at 100%", f"wall days at {u_meas:.0%}"], hrows,
               "---|---:|---:|---:|---:|---:|---:|---:")
    ud = rep.util["diag luna session"]
    sb, sm = S["base"]["measured"], S["base"]["full"]
    L += ["", f"Each window ends at 00:00 UTC on its gate day, so its runs are done when the gate is computed (with the gate "
              f"day: M1 {fmt(caps['M1-remaining'] + 72)}, M3 {fmt(caps['M3'] + 72)} slot-h). Wall days for the M1 rows follow "
              "the plan's order (the two sol loops last, one at a time, with the $0 control stage beside them; section 5); for "
              "the other windows they are slot-hours / (3 x 24 x utilisation). 'old' is `projection-20261004` (bytecode image) "
              "for the same items: for M1 the items these rows replace or keep (the luna pilot, probes and GLM smoke replace "
              "m1-pilot-f1-llm, m1-criterion3-extra-pilot and m1-second-proposer-smoke; the control pilots at compute_items' "
              "counts); for M2 every M2 and M1+M2 item, spanning items whole (decisions.md 2026-10-04 gave 1,006-7,247 for its "
              "Oct 19-Nov 1 split); M3 was not projected then.", "",
          f"Measured utilisation is pilot stage 1's second session (3 eligible slots, 4 loops in flight), "
          f"{u_meas:.1%} of 3 slots" + (f"; the diagnostic session that ran luna with the speed line reached {ud:.1%} with "
                                       f"{DIAG_CALLS_IN_FLIGHT} calls in flight" if ud == ud else "") + ". "
          f"M3 core (the four blocks PLAN §12 names) is {lohi(T.get('M3 core', (0, 0)))} slot-h; the implied extras "
          f"(pilots, real-data offline gates, analysis, set-up) {lohi(T.get('M3 implied', (0, 0)))}.", ""]
    luna_all = per_attempt(P.units, ("all",), ctx)
    att, _, _ = attempts_per_loop(100, P.fail)
    lo, hi = rep.notes["luna_ci"]
    tmo, rpl = _row(rep, "m1m2-timeouts"), _row(rep, "m1m2-failed-proposal-replacement")
    cv_old = _sens(rep, "F0's CV and the training-CV gate at the 2026-10-04 placeholder")
    a11 = rep.a11_tot.get("M1-remaining", (0.0, 0.0))
    sa = S["a11"]["measured"]
    L += [f"- **luna (v8s), the primary proposer:** {luna_all:.0f} slot-s per attempt on the full stream (bootstrap 95% "
          f"{lo:.0f}-{hi:.0f}), failure rate {P.fail_kn[0]}/{P.fail_kn[1]} = {P.fail:.2f}, so {att:.1f} attempts and "
          f"{att * luna_all / 3600:.2f} slot-h per K = 100 loop. The 2026-10-04 placeholder put an F1 proposal at "
          f"{_old_f1_unit(inp):.0f} slot-s (bytecode image) and costed time-outs and failed proposals as separate items (on "
          f"M2: m1m2-timeouts {fmt(tmo.old_low, 1)}-{fmt(tmo.old_high, 1)} and m1m2-failed-proposal-replacement "
          f"{fmt(rpl.old_low, 1)}-{fmt(rpl.old_high, 1)} slot-h); the measured per-attempt cost includes them.",
          f"- **M2 alone** needs {lohi(T['M2'])} slot-h against {fmt(caps['M2'])} ({T['M2'][0] / caps['M2']:.1f}-"
          f"{T['M2'][1] / caps['M2']:.1f}x at 100% utilisation; old, same items, {lohi(old_total(rep.rows, 'M2'))}); the F1 grid "
          f"alone is {fmt(_row(rep, 'm2-f1-grid').hours_low)} slot-h.",
          f"- **M3** needs {lohi(T['M3'])} slot-h against {fmt(caps['M3'])}; its core blocks alone {lohi(T.get('M3 core', (0, 0)))}.",
          f"- **M1 remaining** needs {lohi(T['M1-remaining'])} slot-h. In the plan's order it ends {_dt(sb[0]['finish'])} (low) "
          f"to {_dt(sb[1]['finish'])} (high) at the measured utilisation, {_dt(sm[0]['finish'])} to {_dt(sm[1]['finish'])} at "
          f"100%; G1 is Oct 16. The two sol loops alone take {sb[0]['tail_h']:.1f} h of wall time at the end.",
          f"- **If the F0, F3 and D2 pilots run late in M1** (design §12 A11's recommendation, not yet decided), M1 remaining "
          f"needs {lohi(a11)} slot-h ({a11[0] / caps['M1-remaining']:.2f}-{a11[1] / caps['M1-remaining']:.2f}x at 100%, "
          f"{a11[0] / (caps['M1-remaining'] * u_meas):.2f}-{a11[1] / (caps['M1-remaining'] * u_meas):.2f}x at {u_meas:.0%}) and "
          f"ends {_dt(sa[0]['finish'])} to {_dt(sa[1]['finish'])} at {u_meas:.0%}"
          + (" (after the start of G1's day at the high reading)" if sa[1]["finish"] > G1 else "") + ".",
          f"- **G1 to M2 (Oct 16-18)** holds {lohi(T.get('G1-to-M2', (0, 0)))} slot-h of pre-M2 set-up against "
          f"{fmt(caps['G1-to-M2'])} (section 6).",
          f"- **F0's CV and the training-CV gate** are costed from luna's measured fits (one container pair low, per-fold "
          f"containers high); the CV container itself has never run. At the 2026-10-04 placeholder M2 would need "
          f"{lohi(cv_old['M2'])} slot-h.", ""]

    # measurement: components
    L += ["## 1. Measured slot-seconds per attempt", "",
          "Per attempt (index 0 left out), by component: train container, predict container(s), CV container, host "
          "scoring, purity container (cpu_seconds minus the other four), and the total (the record's cpu_seconds). Means, "
          "with medians in brackets. Reply failures cost 0 slot-seconds (no container starts). Controls are host-evaluated "
          "(train = host fit, predict = host predict).", ""]
    groups = defaultdict(list)
    for u in U:
        groups[(u["source"], u["proposer"])].append(u)
    rws = []
    for (src, prop), us in sorted(groups.items(), key=lambda kv: (kv[0][0] != DIAG_RUN, kv[0])):
        ci = boot_ci([u["total"] for u in us])
        rws.append([src, _prop_label(prop, inp), len(us), f"{mean(u['train'] for u in us):.1f} ({median(u['train'] for u in us):.1f})",
                    f"{mean(u['predict'] for u in us):.1f} ({median(u['predict'] for u in us):.1f})", f"{mean(u['cv'] for u in us):.1f}",
                    f"{mean(u['score'] for u in us):.2f}", f"{mean(u['purity'] for u in us):.1f} ({sum(u['purity_checked'] for u in us)} checked)",
                    f"{mean(u['total'] for u in us):.1f} ({median(u['total'] for u in us):.1f})", f"{ci[0]:.0f}-{ci[1]:.0f}"])
    L += table(["run", "proposer / variant", "attempts", "train", "predict", "CV", "score", "purity", "total", "total, 95% CI of mean"],
               rws, "---|---|" + "|".join(["---:"] * 8))
    L += ["", "The CV container was never measured: no F0 attempt has run (`cv_seconds_used` is null in every record). "
              "The 95% interval resamples attempts and ignores within-loop dependence. " + probe_note(U), ""]
    L += ["### Outcome mix and cost by outcome", "",
          "Time-outs burn the limit: the full stream's predict limit is "
          f"{ctx.limit(ctx.n_full):.2f} s (30 s + 270 s per 10^6 rows over {ctx.n_full:,} rows) and the train limit 300 s.", ""]
    rws = []
    for (src, prop), us in sorted(groups.items(), key=lambda kv: (kv[0][0] != DIAG_RUN, kv[0])):
        oc = Counter(u["outcome"] for u in us)
        for o, k in sorted(oc.items(), key=lambda kv: -kv[1]):
            xs = [u for u in us if u["outcome"] == o]
            mm = lambda k_: f"{mean(x[k_] for x in xs):.1f} ({median(x[k_] for x in xs):.1f})"
            rws.append([src, prop, o, k, f"{k / len(us):.0%}", mm("train"), mm("predict"), f"{mean(x['score'] for x in xs):.2f}",
                        mm("purity"), mm("total")])
    L += table(["run", "proposer", "outcome", "n", "share", "train", "predict", "score", "purity", "total"],
               rws, "---|---|---|" + "|".join(["---:"] * 7))
    L += ["", "Means with medians in brackets, slot-seconds per attempt. The CV column is 0 in every row (no F0 attempt has run).", ""]
    neg = sum(u["rest_negative"] for u in U)
    disc = sum(u["discarded"] for u in U)
    L += ["", f"Records whose cpu_seconds is below the sum of its fields: {neg}. Attempts with discarded evaluations "
              f"(whose cpu_seconds also holds the discarded work): {disc}.", ""]

    # sessions
    L += ["## 2. Realised throughput and slot utilisation", "",
          "Attempts committed per wall-clock hour in each session, and utilisation = the session's measured slot-seconds / "
          f"({WORKERS} x its wall time). Eligible slot-hours subtract one slot per live reference-tuning worker "
          "(`results/ref-hpo/ref-hpo-20261004/sessions-*.jsonl`). The last column is what a simple in-flight model expects: "
          "L loops (or calls) in flight, each alternating a mean API wait A with a mean slot time C, keep min(3, L x C / (A + C)) "
          "slots busy (no queueing).", ""]
    rws = []
    for s in rep.sessions:
        rws.append([s["run"], s["session"], f"{s['start']:%m-%d %H:%M}-{s['end']:%m-%d %H:%M}" + ("" if s["end_recorded"] else "*"),
                    f"{s['wall_h']:.2f}", f"{s['eligible_slot_h']:.1f}", s["in_flight"], s["attempts"], f"{s['attempts_per_h']:.1f}",
                    f"{s['slot_h']:.2f}", f"{s['util3']:.0%}", f"{s['util_eligible']:.0%}", fmt(s["api_mean"], 0),
                    fmt(s["slot_s_mean"], 0), fmt(s["model_busy"] / WORKERS if s["model_busy"] == s["model_busy"] else None, 2)])
    L += table(["run", "session", "UTC", "wall h", "eligible slot-h", "in flight", "attempts", "attempts/h", "slot-h",
                "util (3 slots)", "util (eligible)", "mean API s", "mean slot-s", "in-flight model util"],
               rws, "---|---:|---|" + "|".join(["---:"] * 11))
    L += ["", "\\* no end record: the session's end is taken as the next session's start (loop runs) or the last unit committed "
              "(recheck), so its utilisation is an upper bound. The diagnostic's sessions ran with 4 calls in flight (its default; "
              "the launch records pass none); the recheck's with the workers its meta records.", ""]
    L += [f"- {x}" for x in utilisation_notes(rep, inp)] + [""]

    # predict split
    fx = rep.fixed
    L += ["## 3. Predict cost: fixed part and per-row part", "",
          f"- **Fixed part F = {fx['F']:.2f} s** per predict container: start-up, imports and I/O at zero rows, the intercept "
          f"of the overhead line between 10^5 and 10^6 rows over {fx['lines']} (run, model) lines of "
          f"{', '.join(BYTECODE_RUNS)} (bytecode image, 3 concurrent workers). Their I/O slope is "
          f"{fx['io_per_row'] * 1e6:.2f} µs per row, and the train container's start-up {fx['F_train']:.2f} s. Model load "
          "for those runs' small models is inside their inner seconds; for LLM-written models it cannot be separated from "
          "the records, so it is in the per-row part below (which understates a heavy model's cost on few rows).",
          f"- **Per-row part** r = (predict seconds - F) / {ctx.n_full:,} for every valid proposal's full-stream predict "
          "(predicts that crashed or returned invalid output stop early and are left out of this table; each attempt is "
          "still costed from its own record). "
          f"Stage A holds {STREAM_NONPRIV:,} non-private rows + m_n private rows, m_n = max({ctx.prefix_rows:,}, "
          f"{ctx.shadow_R} x n): {ctx.rows_a(200):,} rows at n = 200 and 2,000, {ctx.rows_a(20000):,} at n = 20,000. "
          f"Its limit is {ctx.limit(ctx.rows_a(200)):.2f} s and {ctx.limit(ctx.rows_a(20000)):.2f} s.", ""]
    rws = []
    for prop in [k for k in M if k != "pilot-ds"] + ["pilot-ds"]:
        m = M[prop]
        fin = m.valid()
        rates = [ctx.rate(u) * 1e6 for u in fin]
        to = [u for u in m.units if u["predict_timeout"]]
        if not fin:
            continue
        mr = mean(ctx.rate(u) for u in fin)
        rws.append([prop, len(fin), f"{mean(rates):.0f}", f"{median(rates):.0f}", f"{min(rates):.0f}-{max(rates):.0f}",
                    f"{ctx.F + mr * ctx.rows_a(200):.1f}", f"{ctx.F + mr * ctx.rows_a(20000):.1f}",
                    f"{ctx.F + mr * ctx.n_full:.1f}", len(to),
                    f"{ctx.r_timeout.get(RECHECK_BASE.get(prop, 'all'), ctx.r_timeout['all']) * 1e6:.0f}"])
    L += table(["proposer", "valid predicts", "r mean µs/row", "r median", "r range", f"mean model at {ctx.rows_a(200):,} rows s",
                f"at {ctx.rows_a(20000):,} s", f"at {ctx.n_full:,} s", "full-stream time-outs", "time-out models' r (recheck median)"],
               rws, "---|" + "|".join(["---:"] * 9))
    rk = defaultdict(list)
    for r in inp.recheck:
        rk[r["variant"]].append(r)
    L += ["", "Time-out models' per-row rate: the median, over the 2x recheck of their model family's timed-out replies "
              "(v8 for luna, v7 for GLM-5.3, v4 for sol, v5 for V4.1-Flash, all pooled otherwise), of (predict seconds - F) / "
              f"{ctx.n_full:,}; replies that timed out again at 2x enter at the 2x limit, so it is a lower bound when they "
              "are many. Rechecked: " + ", ".join(f"{v} {sum(1 for r in rs if not r['censored'])} finished + "
                                                    f"{sum(1 for r in rs if r['censored'])} censored" for v, rs in sorted(rk.items())) + ".",
          f"Under prefix scoring a time-out model is costed at min(F + r x rows, the rows' limit + its overshoot), and its "
          f"outcome is kept as a failure (the failure rates are not re-derived). From the recheck, a reply needs at most "
          f"{_pass_ratio(ctx, ctx.rows_a(200)):.2f}x the full-stream limit to pass stage A at {ctx.rows_a(200):,} rows: "
          + ", ".join(f"{v} {sum(1 for r in rs if (r.get('time_needed_x') or 99) <= _pass_ratio(ctx, ctx.rows_a(200)))}/{len(rs)}"
                      for v, rs in sorted(rk.items())) + " of the rechecked replies would (the stage-A limit's 30 s overhead "
          f"exceeds F = {ctx.F:.1f} s), so prefix arms would fail somewhat less often than F1.", "",
          f"**In-sample range.** The diagnostic's replies answer {len(inp.diag_sample_a)} recorded pilot prompts at attempt "
          f"indices {_rng([a for a, _ in inp.diag_sample_a])} (valid-proposal index {_rng([t for _, t in inp.diag_sample_a])}) "
          "of DeepSeek loops, one step each, against DeepSeek's incumbents; in-loop proposals build on their own incumbents "
          f"and may get heavier as a loop progresses. In the DeepSeek pilot the last third of each loop's attempts cost "
          f"{rep.notes['drift']:.2f}x the mean of all attempts (pooled; per loop, loop mean -> last third: {_drift_by_loop(U)}).", ""]

    # per proposer cost table
    L += ["## 4. Per-attempt and per-loop cost by proposer and scoring rule", "",
          "Slot-seconds per attempt under F1's rule (full stream), and under prefix scoring at n = 200/2,000 and n = 20,000, "
          "with completion to the full set for the share of valid proposals the rule would accept (low: the DeepSeek "
          f"pilot's in-loop share, {P.accept_share_loop:.1%} of valid proposals; high: the proposer's own diagnostic "
          "share against DeepSeek's incumbents). Attempts per K = 100 loop = 100 / (1 - failure rate), at most 150.", ""]
    rws = []
    for prop in [k for k in M if k != "pilot-ds"] + ["pilot-ds"]:
        m = M[prop]
        a, v, capd = attempts_per_loop(100, m.fail)
        full = per_attempt(m.units, ("all",), ctx)
        p2 = [per_attempt(m.units, ("prefix", 200), ctx, s, ctx.n_full - ctx.rows_a(200)) for s in (m.accept_share_loop, m.accept_share_diag)]
        p20 = [per_attempt(m.units, ("prefix", 20000), ctx, s, ctx.n_full - ctx.rows_a(20000)) for s in (m.accept_share_loop, m.accept_share_diag)]
        rws.append([_prop_label(prop, inp), f"{m.fail_kn[0]}/{m.fail_kn[1]} = {m.fail:.2f}", f"{a:.1f}" + (f" (K reached: {v:.0f})" if capd else ""),
                    f"{full:.0f}", f"{p2[0]:.0f} / {p2[1]:.0f}", f"{p20[0]:.0f} / {p20[1]:.0f}", f"{m.accept_share_diag:.0%}",
                    f"{a * full / 3600:.2f}", f"{a * p2[0] / 3600:.2f} / {a * p2[1] / 3600:.2f}"])
    L += table(["proposer", "failure rate", "attempts per loop", "s/attempt, full", "prefix n ≤ 2k (in-loop / diag share)",
                "prefix n = 20k (in-loop / diag share)", "would-accept share (diag)", "slot-h/loop, full",
                "slot-h/loop, prefix n ≤ 2k"], rws, "---|---:|---:|---:|---:|---:|---:|---:|---:")
    L += ["", "Failure rates are the diagnostic summary's (`summary.md`, 'Failure rate by variant'); pilot-ds is the DeepSeek "
              f"pilot's own records ({M['pilot-ds'].fail_kn[0]}/{M['pilot-ds'].fail_kn[1]}). In-loop shares from the pilot: would accept "
              f"{P.accept_share_loop:.1%}, near δ {P.near_share_loop:.1%}, either {P.union_share_loop:.1%} of valid proposals.", ""]

    # items
    for w, title in (("M1-remaining", "## 5. M1 remaining (from Oct 9)"), ("G1-to-M2", "## 6. G1 to M2 (Oct 16-18): pre-M2 set-up"),
                     ("M2", "## 7. M2 (Oct 19-Nov 1, 14 days)"), ("M3", "## 8. M3 (Nov 2-10, 9 days before G3)"),
                     (NOT_COUNTED, "## 9. compute_items items not costed as work ahead")):
        rr = sorted([r for r in rep.rows if r.window == w], key=lambda r: -r.hours_high)
        L += [title, ""]
        if w == "M2":
            L += ["Every M2 and M1+M2 item of `analysis/compute_items.json` (spanning items in full: their M1 shares in "
                  "compute_projection's `M1_SHARE` are small except the new-arm pilots and test runs, 50%; the A11 reading "
                  "moves the F0/F3/D2 pilots to M1, section 5). LLM-written models are re-costed from the luna records; the "
                  "rest keep compute_projection's costing on the bytecode image the study adopted (2026-10-04, later). 'old' "
                  "is the 2026-10-04 placeholder on the bytecode image; items.csv also has it on the original image "
                  "(`projection-20261004/items.csv`).", ""]
        if w == "G1-to-M2":
            L += ["The pre-M2 items of `analysis/compute_items.json` that are still ahead. None needs the pilot's results except "
                  "the replacement candidates and their set-up (criterion 3 at G1), so the rest could also run earlier; they "
                  "are placed after G1, when M1's slots are free.", ""]
        if w == NOT_COUNTED:
            L += ["Items of `analysis/compute_items.json` that are done, excluded, not needed or a contingency, at 0 slot-h, "
                  "with their old cost. The three M1 items the measured rows replace (`m1-pilot-f1-llm`, "
                  "`m1-criterion3-extra-pilot`, `m1-second-proposer-smoke`) are the 'old' of `m1-luna-pilot`, "
                  "`m1-luna-probes` and `m1-glm-smoke`.", ""]
        rws = []
        for r in rr:
            att = "" if not r.attempts_high else (fmt(r.attempts_low) if abs(r.attempts_low - r.attempts_high) < 1 else f"{fmt(r.attempts_low)}-{fmt(r.attempts_high)}")
            old = "" if r.old_low is None else f"{fmt(r.old_low, 1)}-{fmt(r.old_high, 1)}"
            pu = "" if not r.per_unit_high else (fmt(r.per_unit_high, 0) if not r.per_unit_low or abs(r.per_unit_low - r.per_unit_high) < 0.5
                                                 else f"{fmt(r.per_unit_low, 0)}-{fmt(r.per_unit_high, 0)}")
            rws.append([r.id, f"{fmt(r.count_low)}-{fmt(r.count_high)}" if abs(r.count_low - r.count_high) >= 0.5 else fmt(r.count_low), att, pu,
                        fmt(r.hours_low, 1), fmt(r.hours_high, 1), old,
                        "" if r.explicit_in_plan is None else ("yes" if r.explicit_in_plan else "inferred"), r.method + (f"; {r.note}" if r.note else "")])
        L += table(["item", "count", "attempts", "s per attempt/unit", "low", "high", "old (placeholder)", "in plan", "method; note"],
                   rws, "---|---:|---:|---:|---:|---:|---:|:-:|---")
        if w == NOT_COUNTED:
            L += [""]
            continue
        t = T.get(w, (0, 0))
        L += ["", f"**Total {w}: {lohi(t)} slot-h** against {fmt(caps[w])} ({t[0] / caps[w]:.2f}-{t[1] / caps[w]:.2f}x); wall-clock "
                  f"days {wall_days(t[0], 1):.1f}-{wall_days(t[1], 1):.1f} at 100% utilisation, {wall_days(t[0], u_meas):.1f}-"
                  f"{wall_days(t[1], u_meas):.1f} at the measured {u_meas:.0%}"
                  + (" if every item could share the 3 slots freely (the plan's order: below)" if w == "M1-remaining" else "") + ".", ""]
        if w == "M2":
            per_inst = [r for r in rep.rows if r.window == "M2" and r.id in cp.PER_INSTANCE_M2]
            three = (sum(r.hours_low for r in per_inst) * 3 / 12, sum(r.hours_high for r in per_inst) * 3 / 12)
            chk = mean(sandbox_check_seconds(x, ctx) for x in inp.sandbox_checks) if inp.sandbox_checks else 0.0
            ctrl_loops = (120 + 120 + 36, 360 + 720 + 600)  # C2, C3, C5 loops in m2-c2/c3/c5's count bases
            L += ["Readings left out of the M2 total (slot-h):", "",
                  *table(["reading", "low", "high"], [
                      ["3-class tasks added rather than swapped in: +3/12 of the per-instance M2 items "
                       "(compute_projection's PER_INSTANCE_M2) at these costs", fmt(three[0]), fmt(three[1])],
                      [f"the M2 control loops' end-of-loop sandbox checks (design §6; C2, C3, C5 loops {ctrl_loops[0]}-"
                       f"{ctrl_loops[1]} x 3 reads x {chk:.0f} s, as measured in the dry run)",
                       fmt(ctrl_loops[0] * 3 * chk / 3600), fmt(ctrl_loops[1] * 3 * chk / 3600)],
                      ["F0's CV container: never run; costed from luna's measured fits (the 2026-10-04 placeholder is a "
                       "sensitivity row)", "—", "—"]],
                        "---|---:|---:"), ""]
        if w == "M1-remaining":
            L += m1_schedule_text(rep, caps, u_meas)
            L += ["Not in this total: the DeepSeek stage 1 already run, the reference tuning (done), the harness contingency "
                  "rerun (`m1-harness-smoke-and-reruns`: one full luna pilot rerun would add the pilot's own cost), the "
                  "F0/F3/D2 pilots (in M2's `m1m2-new-arm-pilots` in the base case; A11's reading puts them here, see the "
                  "headline), and compute_items' M1 items that were replaced or are done or not needed (section 9).", ""]
            dr = [u for u in U if u["source"] == "dryrun-20261006" and u["proposer"] in ("c2", "c3r", "c3t", "c5")]
            if dr:
                L += ["Cross-check of the control items' compute_projection costing against the dry run (n = 200, K = 12, "
                      "one loop each; host-evaluated, prefix-scored): mean slot-seconds per proposal " +
                      ", ".join(f"{p} {mean(u['total'] for u in dr if u['proposer'] == p):.1f}" for p in ("c2", "c3r", "c3t", "c5")) +
                      f"; compute_projection's per-unit costs (low-high) are C2 {_cp_unit(inp, 'm1-pilot-c2')}, C3 "
                      f"{_cp_unit(inp, 'm1-pilot-c3')}, C5 {_cp_unit(inp, 'm1-pilot-c5')} s.", ""]
        if w == "M3":
            L += [f"Core (PLAN §12's four M3 blocks): {lohi(T.get('M3 core', (0, 0)))} slot-h; implied extras: "
                  f"{lohi(T.get('M3 implied', (0, 0)))}. M3 has no near-δ item of its own, so its prefix-scored readings "
                  "complete would-accept and near-δ proposals in the loop items. Real-data rows from "
                  f"`{REAL_CHECK}/datasets.jsonl`: "
                  + ", ".join(f"{n} {int(inp.real[n]['rows_dedup']):,} rows ({int(inp.real[n]['n_features'])} features)"
                              for n in ("covertype", "MiniBooNE", "higgs", "jannis", "adult", "electricity")) + ".", ""]

    # sensitivities
    L += ["## 10. Sensitivities (slot-hours, low-high)", "", "Each row replaces one choice of the base case and reruns every item.", ""]
    rws = [["base case", lohi(T["M1-remaining"]), lohi(T["M2"]), f"{T['M2'][0] / caps['M2']:.2f}-{T['M2'][1] / caps['M2']:.2f}",
            lohi(T["M3"]), f"{T['M3'][0] / caps['M3']:.2f}-{T['M3'][1] / caps['M3']:.2f}"]]
    for lab, t in rep.sens:
        rws.append([lab, lohi(t["M1-remaining"]), lohi(t["M2"]), f"{t['M2'][0] / caps['M2']:.2f}-{t['M2'][1] / caps['M2']:.2f}",
                    lohi(t["M3"]), f"{t['M3'][0] / caps['M3']:.2f}-{t['M3'][1] / caps['M3']:.2f}"])
    L += table(["variant", "M1 remaining", "M2", "M2 multiple", "M3", "M3 multiple"], rws, "---|---:|---:|---:|---:|---:")
    L += ["", "The proposer rows replace luna in every primary-proposer item (the M1 pilot included) with that model's per-attempt "
              "cost and failure rate; a model whose failure rate needs more than 150 attempts per K = 100 loop stops at 150, so its "
              "loops do not reach K (DeepSeek: about 41 valid proposals per loop). The accepted_or_near_delta row applies to every "
              "F1-arm item of M2 and M3 (the M1 pilot keeps F1 'all', as configured), completing would-accept or near-δ proposals "
              "(low: the in-loop share; high: the diagnostic's). The bootstrap rows take the low reading at the lower bound and "
              "the high reading at the upper bound; the joint row resamples luna's 40 units, so the failure rate and the "
              "per-attempt cost move together. The utilisation sensitivity is in the headline (multiples and wall days at 100% "
              "and at the measured value).", ""]
    L += ["### PLAN §13's descoping order, applied step by step", ""]
    rws = []
    for lab, t in rep.descope:
        rws.append([lab, lohi(t["M2"]), f"{t['M2'][0] / caps['M2']:.2f}-{t['M2'][1] / caps['M2']:.2f}",
                    f"{t['M2'][0] / (caps['M2'] * u_meas):.2f}-{t['M2'][1] / (caps['M2'] * u_meas):.2f}", lohi(t["M3"]),
                    f"{t['M3'][0] / caps['M3']:.2f}-{t['M3'][1] / caps['M3']:.2f}"])
    L += table(["cumulative step", "M2", "M2 multiple at 100%", f"M2 multiple at {u_meas:.0%}", "M3", "M3 multiple at 100%"],
               rws, "---|---:|---:|---:|---:|---:")
    L += ["", "PLAN §13 never cuts the C1 attack, the 12-instance F1 grid or the Bottomless-real greedy arm. Steps 1-3 move M2 "
              "(steps 1-2 also drop the K = 300 and D2 shares of the new-arm pilots; step 3 also cuts F0/F3's near-δ share; "
              "steps 1-3 cut their loops from m1m2-analysis) and the high reading of M3's strategy-level audit (which audits "
              "every M2 LLM loop); steps 4-5 move M3.", ""]

    # assumptions, inconsistencies, limits
    L += ["## 11. Assumptions", ""] + [f"- {a}" for a in assumptions(rep, inp)] + [""]
    L += ["## 12. Inconsistencies seen in the records", ""] + [f"- {a}" for a in inconsistencies(rep, inp)] + [""]
    L += ["Checked and consistent: " + "; ".join(consistency_checks(rep, inp)) + ".", ""]
    wl, wh = rep.notes["fail_wilson"]
    L += ["## 13. What this does not show", "",
          "- What in-loop luna proposals cost: every luna number is one-step replies to DeepSeek-loop prompts, 40 of them. The "
          "first luna pilot loops measure it.",
          f"- How precise luna's failure rate is: {P.fail_kn[0]}/{P.fail_kn[1]} has a Wilson 95% interval of {wl:.2f}-{wh:.2f} "
          "(section 10's failure-rate and joint rows); and whether failure rates under prefix scoring, under F0/F3 feedback "
          "or late in loops match the diagnostic's.",
          "- What F0's CV container costs (never run: its fits are luna's measured ones, its layout is A11's open choice), what "
          "the winning gates cost online (chosen at G2), and real-data per-row costs on 8-54 features (measured on "
          "13-24-feature SCM streams).",
          "- Queueing: the in-flight model ignores contention; the utilisation measured with DeepSeek's latency and 4 loops "
          "in flight need not hold for luna with 6. The sol loops' wall time assumes Flex serves them (every sol smoke call "
          "got a Flex 429 on 2026-10-08).",
          "- Dollar cost: this is CPU only.", ""]
    return "\n".join(L) + "\n"


def m1_schedule_text(rep: Report, caps: dict, u_meas: float) -> list[str]:
    """M1's finish dates in the plan's order (m1_schedule), for the base case and A11's reading."""
    out = []
    for key, lab in (("base", "Base case"), ("a11", "With A11's F0/F3/D2 pilots in M1")):
        sm, sf = rep.sched[key]["measured"], rep.sched[key]["full"]
        out.append(f"- **{lab}:** at {u_meas:.0%} the low reading ends {_dt(sm[0]['finish'])} and the high "
                   f"{_dt(sm[1]['finish'])} (at 100%: {_dt(sf[0]['finish'])} and {_dt(sf[1]['finish'])}). The work before the "
                   f"sol loops takes {sm[0]['first_h']:.1f}-{sm[1]['first_h']:.1f} h of wall time; the control stage's "
                   f"{sm[0]['fill_slot_h']:.1f}-{sm[1]['fill_slot_h']:.1f} slot-h has {sm[0]['beside_capacity_slot_h']:.1f} "
                   f"slot-h of room beside them, the rest runs before.")
    s = rep.sched["base"]["measured"][0]
    return ([f"**Finish dates in the plan's order** (from Oct 9 00:00 UTC; G1 is Oct 16). The two gpt-6.1-sol loops run last "
             f"and one at a time (m1-frontier.json: loops_in_flight 1): {s['sol_attempts']:.0f} attempts, each a "
             f"{s['sol_api_s']:.0f} s API wait then {s['sol_slot_s']:.0f} slot-s (v4s means), {s['tail_h']:.1f} h of wall time "
             "on one slot. The $0 control stage fills the other two slots meanwhile, at the same utilisation; the paid loops "
             "(luna pilot, probes, GLM smoke, Haiku test) and the set-up run before, on all three. Slot time outside "
             "cpu_seconds (about 3.5 s per evaluated attempt) and Flex 429 waits would lengthen the sol tail.", ""]
            + out + ["", f"The window to Oct 16 00:00 holds {fmt(caps['M1-remaining'])} slot-h (to Oct 16 24:00, "
                     f"{fmt(caps['M1-remaining'] + 72)}).", ""])


def old_total(rows: list[Row], window: str) -> tuple[float, float] | None:
    """The 2026-10-04 projection's hours (bytecode image) summed over a window's rows that have one."""
    rr = [r for r in rows if r.window == window and r.old_low is not None]
    if not rr:
        return None
    return sum(r.old_low for r in rr), sum(r.old_high for r in rr)


def _sens(rep: Report, prefix: str) -> dict:
    return next(t for lab, t in rep.sens if lab.startswith(prefix))


def _dt(d: datetime) -> str:
    return f"{d:%b %d %H:%M} UTC"


def utilisation_notes(rep: Report, inp: Inputs) -> list[str]:
    """What lowers utilisation, from the session rows and the records."""
    S = {(s["run"], s["session"]): s for s in rep.sessions}
    out = []
    p2 = S.get(("pilot-f1-20261006", 2))
    if p2:
        out.append(f"**Few loops in flight against 3 slots.** Pilot session 2 ran {p2['in_flight']} loops; each waited "
                   f"{p2['api_mean']:.0f} s on the API per attempt (mean) and then held a slot {p2['slot_s_mean']:.0f} s, so "
                   f"at most {p2['in_flight']} x {p2['slot_s_mean']:.0f} / ({p2['api_mean']:.0f} + {p2['slot_s_mean']:.0f}) = "
                   f"{p2['model_busy']:.2f} of 3 slots could be busy without queueing ({p2['model_busy'] / WORKERS:.0%}); it "
                   f"measured {p2['util3']:.0%}. The rest is queueing (loops waiting for a slot while others hold all three) "
                   "and the slot time outside cpu_seconds below.")
    P = rep.models[PRIMARY]
    A = mean(u["api"] for u in P.units if u["api"] is not None)
    C = mean(u["total"] for u in P.units)
    out.append(f"**For luna** (v8s: mean API {A:.0f} s, mean slot time {C:.0f} s per attempt) the same model gives "
               f"{C / (A + C):.2f} busy slots per loop in flight: 4 loops -> {min(3, 4 * C / (A + C)):.2f}, 6 loops (the pilot "
               f"config's loops_in_flight) -> {min(3, 6 * C / (A + C)):.2f} of 3, before queueing. A Flex 429 adds wait "
               "without slot time (one of luna's smoke calls got one).")
    d2, d3 = S.get((DIAG_RUN, 2)), S.get((DIAG_RUN, 3))
    v6 = [u for u in rep.units if u["source"] == DIAG_RUN and u["proposer"] == "v6"]
    if d2 and d3 and v6:
        out.append(f"**Longer API waits.** Diagnostic session 2 (MiMo-V2.6-Pro among its variants, mean call "
                   f"{mean(u['api'] for u in v6 if u['api'] is not None):.0f} s for v6) had mean API {d2['api_mean']:.0f} s "
                   f"and {d2['util3']:.0%} utilisation; session 3, without MiMo, {d3['api_mean']:.0f} s and {d3['util3']:.0%}.")
    pilot = [u for u in rep.units if u["source"] == "pilot-f1-20261006"]
    by_third = []
    for third in range(3):
        xs = []
        for lid in sorted({u["loop_id"] for u in pilot}):
            us = sorted([u for u in pilot if u["loop_id"] == lid], key=lambda u: u["a"])
            k = len(us)
            xs += [u["api"] for u in us[third * k // 3:(third + 1) * k // 3] if u["api"] is not None]
        by_third.append(mean(xs))
    out.append(f"DeepSeek's mean API wait by third of each pilot loop's attempts: {by_third[0]:.0f}, {by_third[1]:.0f}, "
               f"{by_third[2]:.0f} s.")
    p1 = S.get(("pilot-f1-20261006", 1))
    if p1:
        out.append(f"**Fewer eligible slots.** In pilot session 1 a reference-tuning worker held one slot for part of the "
                   f"session: {p1['eligible_slot_h']:.1f} eligible slot-h of {WORKERS * p1['wall_h']:.1f}, so "
                   f"{p1['util3']:.0%} of 3 slots was {p1['util_eligible']:.0%} of the eligible ones.")
    ev = [u for u in pilot if u["train"] > 0 and u["created"] and u["committed"]]
    out_cpu = [(ts(u["committed"]) - ts(u["created"])).total_seconds() - f0(u["api"]) - f0(u["slot_wait"]) - u["total"] for u in ev]
    if out_cpu:
        out.append(f"**Slot time outside cpu_seconds.** Per evaluated pilot attempt, committed - created - API - slot wait - "
                   f"cpu_seconds is {median(out_cpu):.1f} s (median; mean {mean(out_cpu):.1f}): writing arrays and predictions, "
                   "moving artifacts and building the prompt (not all of it holds a slot). It counts as idle here.")
    r1 = next((s for s in rep.sessions if s["run"] == f"{DIAG_RUN} recheck" and s["session"] == 1), None)
    pr3 = next((s for s in rep.sessions if s["run"] == "diag-20261007-probe3"), None)
    if r1 and pr3:
        a, b = max(r1["start"], pr3["start"]), min(r1["end"], pr3["end"])
        if b > a:
            span = (max(r1["end"], pr3["end"]) - min(r1["start"], pr3["start"])).total_seconds() / 3600
            both = r1["slot_h"] + pr3["slot_h"]
            out.append(f"**Overlap.** Recheck session 1 ({r1['start']:%H:%M}-{r1['end']:%H:%M}) ran beside probe3 "
                       f"({pr3['start']:%H:%M}-{pr3['end']:%H:%M}) for {(b - a).total_seconds() / 3600:.2f} h; together they "
                       f"used {both:.2f} slot-h over {span:.2f} h of wall time, {both / (WORKERS * span):.0%} of 3 slots, so "
                       "each row alone understates the machine's utilisation.")
    return out


def probe_note(units: list[dict]) -> str:
    """The probe runs answer other prompts than the frozen 40-prompt sample, so they stay out of the projection."""
    pv = [u for u in units if u["source"] == "diag-20261007-probe3" and u["proposer"] == PRIMARY]
    main = [u for u in units if u["source"] == DIAG_RUN and u["proposer"] == PRIMARY]
    txt = ("The probe runs (diag-20261007-probe, -probe2, -probe3: one recorded prompt per loop, mostly not in the frozen "
           "sample) are listed but not used in the projection, whose failure rates and costs are the 40-prompt sample's.")
    if pv and main:
        pooled = (sum(u["total"] for u in pv) + sum(u["total"] for u in main)) / (len(pv) + len(main))
        txt += (f" probe3's {len(pv)} luna (v8s) units answer prompts at attempt indices {_rng([int(u['a']) for u in pv])} "
                f"(the sample's: {_rng([int(u['a']) for u in main])}) and averaged {mean(u['total'] for u in pv):.0f} s per "
                f"attempt against the sample's {mean(u['total'] for u in main):.0f} s; pooling them would give {pooled:.0f} s. "
                "Four units are too few to say more than that late prompts were not cheaper.")
    return txt


def _rng(xs: list[int]) -> str:
    return f"{min(xs)}-{max(xs)}" if xs else "—"


def _row(rep: Report, rid: str) -> Row:
    return next(r for r in rep.rows if r.id == rid)


def _pass_ratio(ctx: Ctx, rows: float) -> float:
    """Largest multiple of the full-stream limit a reply can need and still finish ``rows`` rows within their limit."""
    r = (ctx.limit(rows) - ctx.F) / rows
    return (ctx.F + r * ctx.n_full) / ctx.limit(ctx.n_full)


def _drift_by_loop(units: list[dict]) -> str:
    by = defaultdict(list)
    for u in units:
        if u["source"] == "pilot-f1-20261006":
            by[u.get("loop_id") or ""].append(u)
    out = []
    for lid, us in sorted(by.items()):
        us = sorted(us, key=lambda u: u["a"])
        out.append(f"{lid.split('-F1')[0].removeprefix('pilot-')} {mean(u['total'] for u in us):.0f} -> "
                   f"{mean(u['total'] for u in us[2 * len(us) // 3:]):.0f} s")
    return "; ".join(out)


def _prop_label(prop: str, inp: Inputs) -> str:
    v = inp.diag_variants.get(prop)
    if v:
        return f"{prop} ({v.get('setting', v.get('name'))})"
    return {"pilot-ds": "pilot-ds (DeepSeek-V4-Flash-0731 medium, in-loop pilot)", "ds": "ds (DeepSeek-V4-Flash-0731 medium)",
            "ds-flex": "ds-flex (DeepSeek, flex)", "fake": "fake (scripted fixtures)", "c2": "c2 (seed swap)",
            "c3r": "c3r (random search)", "c3t": "c3t (TPE)", "c5": "c5 (random-edit chain)"}.get(prop, prop)


def _old_f1_unit(inp: Inputs) -> float:
    c = inp.cp_costs
    bc = c["container"] - c["bytecode_saving_per_container"]
    it = next(i for i in inp.items if i["id"] == "m2-f1-grid")
    return cp.unit_seconds(it, cp.RULES["m2-f1-grid"], 0, c, "mixed", bc, it["predict_rows_per_unit_low"])


def _cp_unit(inp: Inputs, iid: str) -> str:
    c = inp.cp_costs
    bc = c["container"] - c["bytecode_saving_per_container"]
    it = next(i for i in inp.items if i["id"] == iid)
    v = [cp.unit_seconds(it, cp.RULES[iid], e, c, "mixed", bc, (it["predict_rows_per_unit_low"], it["predict_rows_per_unit_high"])[e])
         for e in (0, 1)]
    return f"{v[0]:.1f}-{v[1]:.1f}"


def assumptions(rep: Report, inp: Inputs) -> list[str]:
    P = rep.models[PRIMARY]
    ctx = rep.ctx
    c = inp.cp_costs
    bc = c["container"] - c["bytecode_saving_per_container"]
    return [
        f"The primary proposer's cost is luna with the speed line (v8s), from the diagnostic's {len(P.units)} one-step units "
        "on the frozen 40-prompt sample; the second proposer is GLM-5.3 with the speed line (v7s), the frontier pilot sol with "
        "the speed line (v4s, 20 prompts). Haiku 5.5's 40-unit test (v9s) is costed at luna's per-unit mean, as instructed.",
        "Attempts per loop = K / (1 - failure rate), failures not counted toward K (A13), at most 1.5 K (150 for K = 100; 450 "
        "assumed for K = 300). Failure rates come from the diagnostic summary and are applied unchanged to prefix-scored arms, "
        "F0/F3 feedback, real data and late loop steps.",
        "A slot-second is the record's cpu_seconds; the purity container is its remainder. Slot time outside cpu_seconds "
        "(writing arrays and predictions, moving artifacts: about 2-4 s per evaluated attempt in the pilot) is left out of "
        "slot-hours and shows up as lower utilisation instead.",
        f"Predict time at R rows = F + r x R, F = {ctx.F:.2f} s (bytecode-image intercept), r from the full-stream predict; "
        "model load sits in r. Timed-out models get the recheck median rate of their family, capped at the R-row limit plus "
        "their measured overshoot. Scoring time scales with rows.",
        f"Prefix arms (F0, F3) predict stage A ({ctx.rows_a(200):,} rows at n = 200) and complete to the full set before "
        f"acceptance for the would-accept share of valid proposals: low {P.accept_share_loop:.1%} (the DeepSeek pilot's "
        f"in-loop greedy share), high {P.accept_share_diag:.1%} (luna's diagnostic share against DeepSeek's incumbents). "
        "F3's and F0's own acceptance rules are not modelled. Near-δ rescoring stays in its own item at that item's stated "
        "share (2-40%), with the LLM share re-costed at luna's valid per-row rate as one stage-B predict container with the "
        "kept artifact (no refit: loop.py _stage_b, design §5.4) and limited to F0's and F3's part of compute_items' LLM pool "
        "(D2's and K = 300's near-δ cost is inside their own F1 items). M3 has no such item, so its prefix-scored readings "
        f"complete would-accept or near-δ proposals in the loop (low {P.union_share_loop:.1%}, high "
        f"{P.completion_share(1, True):.1%} of valid proposals).",
        "F1-arm items (the F1 grid, D2, K = 300, the top-up draws, the D2 and K = 300 new-arm pilots, the second-proposer "
        "subset) are full-stream scored, per the pilot config's full_scoring {'F1': 'all'}; D2 and K = 300 are F1 loops, "
        "which the config keys by arm. compute_items' prefix readings for D2 and K = 300 are therefore not used.",
        f"F0's CV and the training-CV gate are costed from luna's valid proposals: fit {valid_formula(P, ctx)['fit_inner']:.1f} s "
        "inside the train container (train seconds minus the start-up), 5 folds at 2,400/3,000 of it, and 3,000 out-of-fold "
        f"rows at the per-row rate. Low: the configs' one-container layout, one CV train and one predict container "
        f"({cv_measured_seconds(P, ctx, 0):.1f} s); high: per-fold containers, A11's alternative (10 containers, "
        f"{cv_measured_seconds(P, ctx, 1):.1f} s). No CV container has run (cv_seconds_used is null in every record). The "
        f"2026-10-04 placeholder (5 mixed-model fits, 1 or 10 extra containers at {bc:.2f} s: "
        f"{cv_old_seconds(c, bc, 0):.1f}-{cv_old_seconds(c, bc, 1):.1f} s) is a sensitivity row.",
        "Loop items count valid proposals: compute_items' '+N starters if not cached' margins are removed, because the harness "
        "caches each draw's starter (design §5.3); starter caches are costed separately where they must be rebuilt.",
        "Gate re-runs (fresh-seed replays, the spot check, near-δ rescoring) use luna's valid proposals' measured fit and "
        "per-row rate at each item's own fits, containers and rows; Occam reproductions are new LLM proposals and use the "
        "per-attempt mean (failures included) at the item's rows, without purity.",
        "Items not written by an LLM keep compute_projection's costing with the adopted bytecode image's container time; the "
        "spanning (M1+M2) items are counted whole in M2. The failed-proposal-replacement, time-out and per-proposal purity rows "
        "are subsumed in the measured per-attempt costs and set to 0.",
        "M1 remaining: the 32 luna loops (24 pilot + 8 probes), 2 sol loops and 6 GLM loops are F1 K = 100 full-stream loops; "
        "the control stage is the approved grid of harness/configs/m1-controls.json at both readings (C2 24, C3 48 and C5 24 "
        "loops x 101, plus the 24 C5 sensitivity loops), at compute_projection's per-unit costs (low and high), plus 360 "
        "end-of-loop sandbox checks (measured in the dry run); the red-team re-run is the last record's wall time on one slot; "
        "the 16 pilot/probe starter caches are rebuilt because the speed line changes a draw-cache-hashed file. Finish dates "
        "put the 2 sol loops last, one at a time, with only the $0 control stage beside them. The F0/F3/D2 pilots are in M2 in "
        f"the base case; A11's reading moves them to M1 at {A11_LOOPS[0]}-{A11_LOOPS[1]} loops each.",
        "M3 (analysis/compute_items_m3.json): online gated loops cost a refit gate (fresh-seed k = 3 on V rows) per would-be-"
        "accepted proposal at the high reading and nothing at the low; Bottomless-real streams are each draw's de-duplicated "
        "rows with 3,000 training rows, prefix-scored to 200,000 test rows at the low reading and full at the high, at the "
        "per-row rate measured on SCM streams; real-data offline gates are the M2 gate items x 120/360.",
        f"Windows, 3 slots around the clock, each ending at 00:00 UTC of its gate day: M1 remaining Oct 9-15 "
        f"({capacity('M1-remaining'):.0f} slot-h), G1 to M2 Oct 16-18 ({capacity('G1-to-M2'):.0f}), M2 Oct 19-Nov 1 "
        f"({capacity('M2'):.0f}), M3 Nov 2-10 ({capacity('M3'):.0f}; with G3's day, {capacity('M3') + 72:.0f}). Measured "
        f"utilisation = pilot stage 1's second session ({rep.util['pilot S2']:.1%}).",
        "Pre-M2 items still ahead (the spot-check P cache, the 120 main draws' starter caches, 3-class and replacement "
        "candidates, added-instance set-up) are in G1 to M2 at compute_projection's costing, the starter caches at the "
        "sandboxed starter's cost; the done, excluded or not-needed items of compute_items are listed at 0 (section 9).",
    ]


def inconsistencies(rep: Report, inp: Inputs) -> list[str]:
    out = []
    pilot = inp.loop_records["pilot-f1-20261006"]
    att = sum(1 for r in pilot if int(r.get("a") or 0) > 0)
    out.append(f"The pilot's records hold {att} LLM attempts (4 loops: "
               + ", ".join(str(sum(1 for r in pilot if r['loop_id'] == l and int(r.get('a') or 0) > 0))
                           for l in sorted({r['loop_id'] for r in pilot})) +
               "); decisions.md (2026-10-07 night and 2026-10-08) says stage 1 stopped at 499 of 600 attempts. The 600 is "
               "4 x the 150-attempt cap; the 499 does not match the records, which the pilot's meta.json final block "
               "confirms.")
    out.append(f"decisions.md (2026-10-07) gives the stream as 1,041,200 rows; the code (harness.streams.StreamLayout: "
               f"20,000 + 20,000 + 3,000 + 1,000,000) and every record's predict limit ({rep.ctx.limit(rep.ctx.n_full):.2f} s = 30 + "
               f"270 x 1.043) give {rep.ctx.n_full:,}.")
    pilot_api = mean(u["api"] for u in rep.units if u["source"] == "pilot-f1-20261006" and u["api"] is not None)
    out.append(f"decisions.md's G0 entry (2026-10-04) expected DeepSeek at medium effort to answer in 'about 10-20 s per "
               f"proposal, so M2's loops are CPU-bound'; in the pilot the mean API wait was {pilot_api:.0f} s per attempt "
               "(luna's diagnostic calls: about a minute), so API waits do bound how many slots a few loops keep busy (section 2).")
    m0 = rep.models[PRIMARY]
    out.append(f"PLAN §13 ('Compute') puts a tabular iteration at 'about 10 s'; the 2026-10-04 placeholder at about "
               f"{_old_f1_unit(inp):.0f} s on the bytecode image; luna measures {per_attempt(m0.units, ('all',), rep.ctx):.0f} s per "
               f"attempt ({mean(u['total'] for u in m0.valid()):.0f} s per valid proposal). Design §10.3 expected 26-70 "
               f"worker-hours for the 24 pilot loops; DeepSeek's stage 1 used {sum(s['slot_h'] for s in rep.sessions if s['run'] == 'pilot-f1-20261006'):.1f} "
               "slot-h for 4 loops that each stopped near 40-50 valid proposals.")
    dr = [u for u in rep.units if u["source"] == "dryrun-20261006" and u["proposer"] in ("c3r", "c3t")]
    if dr:
        out.append(f"compute_projection costs a C3 trial as an oracle-scored TPE trial of the reference library ({_cp_unit(inp, 'm1-pilot-c3')} s; "
                   "its ASSUMED note: the space was undefined then); the dry run's C3 trials in the approved LightGBM space "
                   f"(A8) cost {mean(u['total'] for u in dr):.1f} s at n = 200 (stage A, 243,000 rows). The base case keeps "
                   "compute_projection's costing for the controls, as instructed; the sensitivity row uses the dry run.")
    s1 = next((s for s in rep.sessions if s["run"] == "pilot-f1-20261006" and s["session"] == 1), None)
    if s1:
        rec = next(x["cpu_core_hours_session"] for x in inp.loop_sessions["pilot-f1-20261006"] if x["start"] == s1["start"])
        if rec is not None and abs(rec - s1["slot_h"]) > 0.01:
            out.append(f"Pilot session 1: this script sums {s1['slot_h']:.2f} slot-h, the runner's exit record "
                       f"{rec:.2f} cpu_core_hours_session.")
    fr = inp.failure_rates
    for v, (k, n) in sorted(fr.items()):
        us = [u for u in rep.units if u["source"] == DIAG_RUN and u["proposer"] == v]
        kk = sum(1 for u in us if u["status"] != "valid")
        if len(us) != n or kk != k:
            out.append(f"{v}: summary.md says {k}/{n} failed, units.jsonl has {kk}/{len(us)}.")
    missing = []
    if any(not s["end_recorded"] for s in inp.loop_sessions.get("dryrun-20261006", [])):
        missing.append("the dry run's first session (the deliberate hard kill)")
    rs = [s for s in inp.recheck_sessions if not s.get("ended_utc")]
    if rs:
        missing.append(f"{len(rs)} recheck session (summary.md: 'not ended')")
    if missing:
        out.append("Sessions with no end record: " + "; ".join(missing) + ". Their ends are the next session's start or the "
                   "last item committed, so their utilisation is an upper bound.")
    neg = [u for u in rep.units if u["rest_negative"]]
    if neg:
        out.append(f"{len(neg)} records have cpu_seconds below the sum of their component fields.")
    return out


def consistency_checks(rep: Report, inp: Inputs) -> list[str]:
    """Cross-checks that passed (reported so their absence is not mistaken for not checking)."""
    out = []
    for run, sessions in inp.loop_sessions.items():
        for i, s in enumerate(sessions):
            row = next((x for x in rep.sessions if x["run"] == run and x["session"] == i + 1), None)
            rec = s["cpu_core_hours_session"]
            if row and rec is not None:
                out.append(f"{run} session {i + 1}: {row['slot_h']:.3f} slot-h summed here vs {rec:.3f} in the runner's exit record")
    bad = []
    for v, (k, n) in sorted(inp.failure_rates.items()):
        us = [u for u in rep.units if u["source"] == DIAG_RUN and u["proposer"] == v]
        if len(us) != n or sum(1 for u in us if u["status"] != "valid") != k:
            bad.append(v)
    out.append(f"failure rates in summary.md vs units.jsonl: {len(inp.failure_rates) - len(bad)} of {len(inp.failure_rates)} variants agree")
    out.append(f"records with cpu_seconds below the sum of their fields: {sum(u['rest_negative'] for u in rep.units)}; "
               f"attempts with discarded evaluations: {sum(u['discarded'] for u in rep.units)}")
    return out


# ------------------------------------------------------------------------------------------------------------ main
CSV_FIELDS = ["id", "window", "milestone", "source", "method", "count_low", "count_high", "attempts_low", "attempts_high",
              "per_unit_s_low", "per_unit_s_high", "hours_low", "hours_high", "old_hours_low", "old_hours_high",
              "old_orig_hours_low", "old_orig_hours_high", "explicit_in_plan", "core", "note"]


def csv_rows(rows: list[Row]) -> list[dict]:
    r2 = lambda v: "" if v is None else round(v, 2)
    cnt = lambda v: int(round(v)) if abs(v - round(v)) < 1e-6 else round(v, 2)
    return [{"id": r.id, "window": r.window, "milestone": r.milestone, "source": r.source, "method": r.method,
             "count_low": cnt(r.count_low), "count_high": cnt(r.count_high), "attempts_low": r2(r.attempts_low), "attempts_high": r2(r.attempts_high),
             "per_unit_s_low": r2(r.per_unit_low), "per_unit_s_high": r2(r.per_unit_high), "hours_low": r2(r.hours_low),
             "hours_high": r2(r.hours_high), "old_hours_low": r2(r.old_low), "old_hours_high": r2(r.old_high),
             "old_orig_hours_low": r2(r.old_orig_low), "old_orig_hours_high": r2(r.old_orig_high),
             "explicit_in_plan": "" if r.explicit_in_plan is None else r.explicit_in_plan, "core": "" if r.core is None else r.core,
             "note": r.note} for r in rows]


def scrub(s: str) -> str:
    home = str(Path.home())
    return s.replace(home, "~").replace(home.replace("\\", "/"), "~")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--raw-root", required=True, help="the main checkout's results/raw (read only)")
    a = ap.parse_args()
    raw_root = Path(a.raw_root)
    # the tree's state before this run writes anything (a rerun rewrites its own tracked outputs)
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    inp = gather(raw_root)
    rep = analyse(inp)
    out = REPO_ROOT / "results" / "compute-measured" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(render(rep, inp, a.run_id), encoding="utf-8", newline=LF)
    with (out / "items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows(rep.rows))
    meta = {"experiment": "compute-measured", "run_id": a.run_id, "milestone": "M1",
            "git_commit": commit, "git_dirty": dirty,
            "prereg_version": None, "raw_root": scrub(str(raw_root)),
            "inputs": {k: {"sha256": sha256(p)} for k, p in sorted(inp.files.items())},
            "windows": {w: {"start": s.isoformat(), "end": e.isoformat(), "slot_hours": capacity(w)} for w, (s, e) in WINDOWS.items()},
            "workers": WORKERS, "proposers": {"primary": PRIMARY, "second": SECOND, "frontier": FRONTIER, "deepseek": DEEPSEEK},
            "fixed_predict": rep.fixed, "time_rule": {"n_full": rep.ctx.n_full, "prefix_rows": rep.ctx.prefix_rows,
                                                      "shadow_R": rep.ctx.shadow_R, "overhead_s": rep.ctx.overhead_s,
                                                      "per_million_rows_s": rep.ctx.per_million_s, "floor_s": rep.ctx.floor_s,
                                                      "r_timeout_per_row": rep.ctx.r_timeout},
            "per_attempt_full_s": {k: per_attempt(m.units, ("all",), rep.ctx) for k, m in rep.models.items()},
            "failure_rates": {k: m.fail for k, m in rep.models.items()},
            "shares": {"accept_loop": rep.models[PRIMARY].accept_share_loop, "accept_diag_primary": rep.models[PRIMARY].accept_share_diag,
                       "near_loop": rep.models[PRIMARY].near_share_loop, "union_loop": rep.models[PRIMARY].union_share_loop},
            "utilisation": rep.util, "totals": rep.tot, "totals_a11_pilots_in_m1": rep.a11_tot,
            "m1_schedule": {k: {u: [{kk: (vv.isoformat() if isinstance(vv, datetime) else vv) for kk, vv in e.items()}
                                    for e in v] for u, v in d.items()} for k, d in rep.sched.items()},
            "notes": rep.notes, "sensitivities": dict(rep.sens), "descoping": dict(rep.descope),
            "sessions": [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in s.items()} for s in rep.sessions],
            "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "completed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + LF, encoding="utf-8", newline=LF)
    txt = (out / "summary.md").read_text(encoding="utf-8")
    print(txt[: txt.index("## 1.")])


if __name__ == "__main__":
    main()
