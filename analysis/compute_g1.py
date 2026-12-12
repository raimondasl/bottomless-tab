r"""G1 compute plan: luna's cost measured in its own pilot loops, M2 and M3 re-projected with it, and what each machine
scenario (the N100, the Core Ultra 9 285H, both) holds per window.

compute_measured.py (``measured-20261008``) costed luna from 40 one-step diagnostic replies (v8s). The restarted pilot
(``pilot-luna-20261010``, the 80% predict-headroom rule) now measures luna in K = 100 loops, and ``calib-20261010-h285``
measured how long the 285H takes for the same work. This script re-projects M2 and M3 with the pilot-measured luna and
converts the needed slot-hours to each machine scenario. It imports compute_measured's machinery (``gather``,
``build_units``/``unit_view``, ``Model``, ``make_ctx``, ``loop_item_hours``, ``project_all``, ``totals``, the descoping
steps) and machine_calibration's ``load``, ``stats`` and ratio functions, both unchanged, and checks that both scripts'
committed summaries regenerate byte-identically from the same inputs, so every reused number is theirs. It reads only
records and committed files: no Docker, no key, no paid call, no master seed. Numbers only: no option is proposed.

Section 11 is a gate-design scenario (Occam's scope as the researcher decided it on 2026-10-11; fresh-seed replay and
training CV as Claude proposed them, not decided): accepted edits per K = 100 loop measured from the pilot's done loops
(their logged ``accepted`` flags; n-balanced, with a bootstrap interval), and M2's gate items re-counted from them at
the per-unit seconds project_all gives each item's reading, every other item unchanged; with a split variant (the
fresh-seed and training-CV replays on the N100, the rest on the 285H).

Inputs:
- **The restarted luna pilot** (live while its stage 2 runs): every committed attempt in
  ``<raw-root>/loops/pilot-luna-20261010/loops/*/proposals.jsonl`` (in a file still being written, a last line that
  does not parse is a write in progress: it is skipped and counted), each loop's ``loop.json`` (done or not), the run's
  ``ledger.jsonl`` (the ``seconds`` of each ``call`` row: one answered API call's wall time) and ``events.jsonl``
  (``paid_start``: when each session started, for the live session the committed sessions.jsonl does not hold yet),
  with the committed ``results/loops/pilot-luna-20261010/sessions.jsonl`` and ``meta.json`` (the configured loops) and
  the config it names (``loops_in_flight``).
- **The G1 controls** ``pilot-controls-20261010`` (C3-random, C3-TPE, C5 on the 8 n = 200 pilot cells): the same files
  of that run, plus each loop's ``sandbox_check.json``.
- **compute_measured.py's inputs**, read by its ``gather``, and its committed
  ``results/compute-measured/measured-20261008/summary.md`` (regenerated as a check).
- **The machine calibration** ``results/machine-calibration/calib-20261010-h285/`` with the N100 records and timing
  runs it compares, read by machine_calibration.py's ``load``, and its committed summary.md (regenerated as a check).
- **The 285H's Run A** (docs/h285-g1-runs.md §2): the committed timing runs ``results/timing/timing-20261011-h285-*``
  (3, 6 and 8 containers at once) and the ones they are set against, read by h285_g1_timing.py's ``load``; its
  committed ``results/machine-calibration/g1-timing-20261011-h285/summary.md`` is regenerated as a check.
- **The 285H's Run B** (docs/h285-g1-runs.md §3, ``heavy-20261011-h285``): its committed
  ``results/soak/heavy-20261011-h285/summary.md`` (the headline and first-pass ratios, the WSL memory peak, and WSL's
  memory and Docker's MemTotal at its first session's start, read from its tables) and
  meta.json (the summary's SHA256, checked). Its raw call records stay on the 285H (``results/raw/`` is gitignored).

**6 slots on the 285H.** Run A's 6-over-3 slowdown of the whole container call (6 containers at once over 3, same
day), per timing-suite step through h285_g1_timing.py's ``series``, multiplies the 3-at-once rho as the calibration's
8-over-3 does for 8 slots, in two readings shown side by side, neither chosen: the median over the steps (its
quartiles at the IQR ends, as the 8-slot rows), and the heaviest step's (the longest compute inside the container at
3 at once, as that script picks it; one value at every reading). Run B's ratios (its predict step's whole call, the
last hour over the first 10 minutes, and, exploratory, over the workers' first two passes) multiply the 6-slot
scenarios as sensitivity readings only.

**Units.** Needed work is in N100 slot-hours, as in compute_measured: hours of one of the N100's single-threaded worker
slots, a slot-second being a record's ``cpu_seconds`` (container wall time plus host scoring). The 285H's time for the
same work comes from re-running the same projection with every N100 second converted to 285H seconds by component
(train container, predict container, host scoring, purity container, container start-up, the host steps of the items
compute_projection costs), each at the calibration's median ratio (point) or its quartiles (the IQR ends, all
components at once); rho is that 285H time over the N100 time for a window's work. A scenario's capacity is in
N100-equivalent slot-hours: for each machine, slots x window hours / rho (rho = 1 on the N100; 6 and 8 slots on the
285H multiply rho by the measured 6- or 8-at-once slowdown). The multiple is needed over capacity; wall days are
needed over the scenario's N100-equivalent slot-hours per day, at 100% or at the N100's measured utilisation. Time limits on the
285H are taken as scaled to its measured speed component by component, so each proposal keeps its N100 outcome and a
time-out costs the scaled limit (its N100 cost times the ratio).

**Quiet attempts only** (``--contention <attempts.csv>``; section 12, exploratory: not pre-registered; decisions.md,
2026-10-12 (evening), item 2). Claude's own commands ran beside part of the pilot; a contention record
(``analysis/pilot_contention.py``) gives each attempt's overlap with them. luna's model is rebuilt from the attempts
the record classes as quiet (``analysis/contention_rules.py``: no overlap with the container phase, or no container
phase at all) and, as a sensitivity, from those with an overlap share below 0.5, and the same projection is rerun with
each (its own slot-seconds per attempt, failure rate and in-loop completion shares; every other input, ratio,
slowdown and the utilisation unchanged), beside a model of every attempt the record covers. Attempts the record left
out for another reason or committed after its coverage ended are in no reading and are counted. Without the option
none of this is computed and the outputs are as before.

    uv run python analysis/compute_g1.py --run-id g1-compute-20261011 --raw-root C:\Users\USER\bottomless\results\raw
        [--contention results/contention/<run_id>/attempts.csv]

Writes results/compute-g1/<run_id>/summary.md, items.csv and meta.json, with LF line endings; summary.md is
byte-identical on a rerun with the same inputs. Numbers only: no option is proposed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from analysis import compute_measured as cm
from analysis import compute_projection as cp
from analysis import contention_rules as cr
from analysis import h285_g1_timing as ht
from analysis import machine_calibration as mc
from bottomless.seeds import REPO_ROOT

LF = cm.LF
PILOT_RUN = "pilot-luna-20261010"
CONTROLS_RUN = "pilot-controls-20261010"
CALIB_DIR = "results/machine-calibration/calib-20261010-h285"
MEASURED_RUN = "measured-20261008"  # compute_measured's committed record, regenerated as a check
LUNA = "luna-pilot"  # the projection's model of luna measured in its own loops
PRIMARY = cm.PRIMARY  # v8s, compute_measured's luna (the diagnostic's one-step replies)
N_LEVELS = (200, 2000, 20000)
SLOTS_8 = 8  # the 285H's measured 8-at-once timing runs
BOOT_REPS, BOOT_SEED = 2000, 20261011
F1_RULES = (("full", "all"), ("prefix", "accepted_or_near_delta"))  # compute_measured's F1 rules (design §4.5's M2 option)
RULE_LABEL = {"full": "F1 full stream", "prefix": "prefix scoring"}
READINGS = ("median", "q1", "q3")  # the calibration's median ratio and its quartiles (the IQR ends)
WINDOWS = ("M2", "M3")
SCENARIOS = (("N100, 3 slots", (("N100", 3),)),
             ("285H alone, 3 slots", (("285H", 3),)),
             ("285H alone, 8 slots", (("285H", SLOTS_8),)),
             ("285H 3 slots + N100 3 slots", (("285H", 3), ("N100", 3))),
             ("285H 8 slots + N100 3 slots", (("285H", SLOTS_8), ("N100", 3))))
MACHINE_CONFIGS = (("N100", 3), ("285H", 3), ("285H", SLOTS_8))
UNIFORM_CHECK = 0.37  # a uniform ratio for the self-check: every total must scale by it

# 6 slots on the 285H (decisions.md, 2026-10-11 (night, later), "Next, on the N100", item 2): Run A's 6-over-3 per-call
# slowdown in two readings, shown side by side and neither chosen; Run B's ratios as sensitivity readings only.
SLOTS_6 = 6
G1_TIMING_DATE = "20261011"  # Run A: h285_g1_timing.py's day D
G1_TIMING_DIR = ht.OUT_FMT.format(date=G1_TIMING_DATE)  # its committed summary, regenerated as a check
SIX_LABEL = "call, 6 / 3, same day"  # h285_g1_timing.series' label of the whole call's 6-over-3 per step
SIX_INNER_LABEL = "inner, 6 / 3, same day"  # the compute inside the container (shown, not applied)
EIGHT_SAME_DAY_LABEL = "call, 8 / 3, same day"  # Run A's own 8 over 3 (shown beside the calibration's, not applied)
S6_READINGS = (("steps", "6/3: median over the steps"), ("heavy", "6/3: heaviest step"))
SOAK_DIR = "results/soak/heavy-20261011-h285"  # Run B: its committed summary.md and meta.json
SOAK_RUN = "heavy-20261011-h285"
SOAK_WORKERS = 6
# Run B's readings applied (every 6-slot component times the predict step's whole-call ratio): the headline window and,
# exploratory, the workers' first two passes. (key, label, the summary table's row: step, measure, passes)
SOAK_READINGS = (("headline", "Run B: last 60 min over the first 10 min", ("predict", "call", None)),
                 ("first", "Run B, exploratory: last 60 min over the first two passes", ("predict", "call", "passes 0-1")))
SCENARIOS_6_ALONE = tuple((f"285H alone, 6 slots ({lab})", (("285H", SLOTS_6, k),)) for k, lab in S6_READINGS)
SCENARIOS_6_N100 = tuple((f"285H 6 slots ({lab}) + N100 3 slots", (("285H", SLOTS_6, k), ("N100", 3)))
                         for k, lab in S6_READINGS)
SCENARIOS_6 = SCENARIOS_6_ALONE + SCENARIOS_6_N100
# every scenario in display order: the 6-slot rows beside the 3- and 8-slot ones
ALL_SCENARIOS = (SCENARIOS[0], SCENARIOS[1]) + SCENARIOS_6_ALONE + (SCENARIOS[2], SCENARIOS[3]) + SCENARIOS_6_N100 \
    + (SCENARIOS[4],)
MACHINE_CONFIGS_ALL = (("N100", 3), ("285H", 3)) + tuple(("285H", SLOTS_6, k) for k, _ in S6_READINGS) \
    + (("285H", SLOTS_8),)


# ---------------------------------------------------------------------------------------------------------- reading
class Files:
    """Every input read, with its SHA256 and size, by label (repository-relative; raw records ``raw:<path>``)."""

    def __init__(self):
        self.inputs: dict[str, dict] = {}

    def read(self, label: str, path: Path) -> bytes:
        b = Path(path).read_bytes()
        self.inputs[label] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
        return b

    def json(self, label: str, path: Path):
        return json.loads(self.read(label, path).decode("utf-8"))

    def jsonl(self, label: str, path: Path, live: bool = False) -> tuple[list[dict], int]:
        return parse_jsonl(self.read(label, path).decode("utf-8"), live, label)


def parse_jsonl(text: str, live: bool = False, label: str = "") -> tuple[list[dict], int]:
    """Records of a JSONL text and how many lines were skipped. In a file another process may be appending to
    (``live``), a last line that does not parse is a write in progress and is skipped; any other bad line stops."""
    lines = text.splitlines()
    out, skipped = [], 0
    for i, x in enumerate(lines):
        if not x.strip():
            continue
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            if live and i == len(lines) - 1:
                skipped += 1
                continue
            raise SystemExit(f"{label}: line {i + 1} is not JSON")
    return out, skipped


@dataclass
class LoopRun:
    run: str
    records: list[dict]  # every committed record, index 0 included
    loops: dict[str, dict]  # loop_id -> state ("done" / "in progress" / "not started"), n_val, experiment, loop.json
    sessions: list[dict]  # compute_measured.loop_sessions of the committed sessions.jsonl, plus a live one if any
    config: dict
    meta: dict  # the committed meta.json (its start block: limits, configured loops)
    ledger: list[dict]
    checks: list[dict]  # end-of-loop sandbox checks (controls)
    skipped: int  # partial last lines skipped (writes in progress)


def read_loop_run(files: Files, raw_root: Path, run: str) -> LoopRun:
    rd = raw_root / "loops" / run
    meta = files.json(f"results/loops/{run}/meta.json", REPO_ROOT / "results" / "loops" / run / "meta.json")
    start = meta["start"]
    cfg_rel = str(start["config"]).replace("\\", "/")
    config = files.json(cfg_rel, REPO_ROOT / cfg_rel)
    loops = {lid: {"state": "not started", "n_val": spec.get("n_val"), "experiment": spec.get("experiment"),
                   "instance_id": spec.get("instance_id"), "loop_json": None, "configured": True}
             for lid, spec in sorted(start["loops"].items())}
    recs, skipped, checks = [], 0, []
    if not (rd / "loops").is_dir():
        raise SystemExit(f"no records under {rd / 'loops'}")
    for d in sorted(p for p in (rd / "loops").iterdir() if p.is_dir()):
        info = loops.setdefault(d.name, {"state": "not started", "n_val": None, "experiment": None, "instance_id": None,
                                         "loop_json": None, "configured": False})
        pf = d / "proposals.jsonl"
        rr = []
        if pf.exists():
            rr, sk = files.jsonl(f"raw:loops/{run}/loops/{d.name}/proposals.jsonl", pf, live=True)
            recs += rr
            skipped += sk
        if (d / "loop.json").exists():
            info["loop_json"] = files.json(f"raw:loops/{run}/loops/{d.name}/loop.json", d / "loop.json")
        if info["loop_json"] and info["loop_json"].get("done"):
            info["state"] = "done"
        elif any(int(r.get("a") or 0) > 0 for r in rr):
            info["state"] = "in progress"
        if (d / "sandbox_check.json").exists():
            x = files.json(f"raw:loops/{run}/loops/{d.name}/sandbox_check.json", d / "sandbox_check.json")
            checks += [{**a, "run": run, "loop_id": x.get("loop_id")} for a in x.get("attempts", [])]
    if not any(int(r.get("a") or 0) > 0 for r in recs):
        raise SystemExit(f"no attempts under {rd / 'loops'}")
    rows, _ = files.jsonl(f"results/loops/{run}/sessions.jsonl", REPO_ROOT / "results" / "loops" / run / "sessions.jsonl")
    sessions = cm.loop_sessions(rows)
    ledger, events = [], []
    if (rd / "ledger.jsonl").exists():
        ledger, sk = files.jsonl(f"raw:loops/{run}/ledger.jsonl", rd / "ledger.jsonl", live=True)
        skipped += sk
    if (rd / "events.jsonl").exists():
        events, sk = files.jsonl(f"raw:loops/{run}/events.jsonl", rd / "events.jsonl", live=True)
        skipped += sk
    # a session the committed sessions.jsonl does not hold yet (the live one): a paid_start event more than a minute
    # from every recorded start and after every recorded session's end
    for t in sorted({cm.ts(e["utc"]) for e in events if e.get("event") == "paid_start" and e.get("type") == "reconcile"}):
        if all(abs((t - s["start"]).total_seconds()) > 60 and s["end"] is not None and t >= s["end"] for s in sessions):
            sessions.append({"start": t, "end": None, "end_recorded": False, "slots_eligible": cm.WORKERS, "loops": 0,
                             "exit_reason": "live: no exit record yet", "cpu_core_hours_session": None, "live": True})
    return LoopRun(run, recs, loops, sessions, config, meta, ledger, checks, skipped)


def loop_units(run: LoopRun, label: str | None = None) -> list[dict]:
    """Every committed attempt (index 0, the cached starter or a control's base fit, left out) as compute_measured's
    unit_view, with its loop's state."""
    out = []
    for r in run.records:
        if int(r.get("a") or 0) > 0:
            u = cm.unit_view(r, run.run, label or r.get("proposer_label") or r.get("proposer_kind"))
            u["loop_state"] = run.loops.get(r.get("loop_id"), {}).get("state")
            out.append(u)
    return out


def state_counts(run: LoopRun) -> dict[str, int]:
    c = Counter(v["state"] for k, v in run.loops.items())
    return {s: c.get(s, 0) for s in ("done", "in progress", "not started")} | {"configured": sum(
        1 for v in run.loops.values() if v["configured"])}


# ------------------------------------------------------------------------------------------------------- measuring
def cluster_ci(units: list[dict], reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Percentile 95% interval of the mean slot-seconds per attempt, resampling loops (each loop's attempts together,
    so within-loop dependence is kept); nan with fewer than 2 loops."""
    by = defaultdict(list)
    for u in units:
        by[u["loop_id"]].append(u["total"])
    groups = [by[k] for k in sorted(by)]
    if len(groups) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    ms = []
    for _ in range(reps):
        pick = rng.choices(groups, k=len(groups))
        ms.append(sum(sum(g) for g in pick) / sum(len(g) for g in pick))
    ms.sort()
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def thirds(units: list[dict]) -> list[list[dict]]:
    """Each loop's attempts sorted by index and cut in thirds (compute_measured's drift_ratio cut), pooled."""
    by = defaultdict(list)
    for u in units:
        by[u["loop_id"]].append(u)
    out = [[], [], []]
    for lid in sorted(by):
        us = sorted(by[lid], key=lambda u: u["a"])
        k = len(us)
        for i in range(3):
            out[i] += us[i * k // 3:(i + 1) * k // 3]
    return out


def loop_model(label: str, units: list[dict]) -> cm.Model:
    """A proposer model from in-loop attempts: its own failure rate, and its own in-loop would-accept, near-δ and
    union shares of valid proposals at both readings (for v8s they were the DeepSeek pilot's in-loop share, low, and
    the diagnostic's, high)."""
    vv = [u for u in units if u["status"] == "valid"]
    k = len(units) - len(vv)

    def share(pred) -> float:
        return sum(1 for u in vv if pred(u)) / len(vv) if vv else 0.0

    acc = share(lambda u: u["would_accept"])
    near = share(lambda u: u["near_delta"])
    uni = share(lambda u: u["would_accept"] or u["near_delta"])
    return cm.Model(label, units, k / len(units), (k, len(units)), acc, acc, near, uni, uni)


def ledger_latency(run: LoopRun) -> dict:
    """Per committed attempt, its API wall time from the ledger: the sum of the ``seconds`` of its ``call`` rows (one
    per answered try). ``call_failed`` rows (a Flex 429 here) carry no time."""
    calls, n_calls, failed = defaultdict(float), Counter(), Counter()
    for r in run.ledger:
        key = (r.get("loop_id"), r.get("a"))
        if r.get("type") == "call":
            calls[key] += float(r.get("seconds") or 0.0)
            n_calls[key] += 1
        elif r.get("type") == "call_failed":
            failed[key] += 1
    att = [r for r in run.records if int(r.get("a") or 0) > 0]
    keys = {(r["loop_id"], r["a"]) for r in att}
    per, api_diff, tries_diff, no_call = [], 0, 0, 0
    for r in att:
        key = (r["loop_id"], r["a"])
        if key not in n_calls:
            no_call += 1
            continue
        per.append(calls[key])
        if r.get("api_seconds") is None or abs(float(r["api_seconds"]) - calls[key]) > 1e-6:
            api_diff += 1
        if int(r.get("tries") or 0) != n_calls[key] + failed[key]:
            tries_diff += 1
    with_failed = [r for r in att if failed[(r["loop_id"], r["a"])]]
    return {"per": per, "mean": cm.mean(per), "median": cm.median(per), "n": len(per), "api_diff": api_diff,
            "tries_diff": tries_diff, "no_call": no_call, "failed_rows": sum(failed.values()),
            "attempts_with_failed": len(with_failed),
            "tries_counts_failed": sum(1 for r in with_failed if int(r.get("tries") or 0) == n_calls[(r["loop_id"], r["a"])]
                                       + failed[(r["loop_id"], r["a"])]),
            "uncommitted": len({k for k in set(n_calls) | set(failed) if k not in keys})}


def other_seconds(units: list[dict]) -> list[float]:
    """Per evaluated attempt: committed - created - API - slot wait - cpu_seconds (compute_measured's 'slot time outside
    cpu_seconds', which also holds prompt building and the wait after a failed try)."""
    ev = [u for u in units if u["train"] > 0 and u["created"] and u["committed"]]
    return [(cm.ts(u["committed"]) - cm.ts(u["created"])).total_seconds() - cm.f0(u["api"]) - cm.f0(u["slot_wait"])
            - u["total"] for u in ev]


# --------------------------------------------------------------------------------------------- machine conversion
@dataclass(frozen=True)
class Ratios:
    """285H seconds per N100 second, by component, at one reading of the calibration; ``slowdown`` multiplies every
    component (the 8-at-once slowdown)."""
    train: float  # train container (start-up included), and the CV field (no CV container has run)
    predict: float  # predict container (start-up included), the predict limits, and the purity container (below)
    score: float  # host scoring (Windows host, outside any container), and compute_projection's scorer step
    startup: float  # a container's fixed part: compute_measured's F and F_train, compute_projection's container costs
    host: float  # host steps of compute_projection-costed items (fits, predicts, the oracle, TPE trials, seconds rules)
    purity: float
    slowdown: float = 1.0

    @classmethod
    def uniform(cls, r: float) -> "Ratios":
        return cls(r, r, r, r, r, r)

    def times(self, k: float) -> "Ratios":
        return replace(self, slowdown=self.slowdown * k)


UNIT_PARTS = ("train", "predict", "cv", "score", "purity")


def unit_ratio(R: Ratios, part: str) -> float:
    return {"train": R.train, "predict": R.predict, "cv": R.train, "score": R.score, "purity": R.purity}[part] * R.slowdown


def scale_unit(u: dict, R: Ratios) -> dict:
    """One attempt in 285H seconds: each component times its ratio; the total is their sum (plus the scaled shortfall
    where cpu_seconds is below its fields, 0 in these records); a timed-out predict's limit scales with the predict."""
    v = dict(u)
    for part in UNIT_PARTS:
        v[part] = u[part] * unit_ratio(R, part)
    rest = u["total"] - sum(u[part] for part in UNIT_PARTS)
    # total + the change of each part (exactly the measured total at ratio 1)
    v["total"] = (u["total"] + sum((unit_ratio(R, part) - 1.0) * u[part] for part in UNIT_PARTS)
                  + (R.predict * R.slowdown - 1.0) * rest)
    if u.get("predict_limit") is not None:
        v["predict_limit"] = u["predict_limit"] * R.predict * R.slowdown
    if u.get("host_us_per_row") is not None:
        v["host_us_per_row"] = u["host_us_per_row"] * R.host * R.slowdown
    return v


def scale_ctx(ctx: cm.Ctx, R: Ratios) -> cm.Ctx:
    """The time rule and fixed parts in 285H seconds: limits scale with the predict ratio, the fixed parts F and
    F_train with the start-up ratio, and the timed-out models' per-row rate as if their recheck seconds had scaled
    with the predict ratio: (rp x seconds - rs x F) / rows."""
    rp, rs = R.predict * R.slowdown, R.startup * R.slowdown
    shift = ctx.F * (rp - rs) / ctx.n_full
    return replace(ctx, overhead_s=ctx.overhead_s * rp, per_million_s=ctx.per_million_s * rp, floor_s=ctx.floor_s * rp,
                   F=ctx.F * rs, F_train=ctx.F_train * rs, r_timeout={k: v * rp + shift for k, v in ctx.r_timeout.items()})


def _line(line: dict, r: float) -> dict:
    return {"at_lo": line["at_lo"] * r, "slope": line["slope"] * r}


def scale_cp(c: dict, R: Ratios) -> dict:
    """compute_projection's unit costs in 285H seconds: host steps (model fits and predicts, the oracle, TPE trials) at
    the host-step ratio, the scorer at the host-scoring ratio, container start-up and container I/O at the start-up
    ratio."""
    k = R.slowdown
    h, s, su = R.host * k, R.score * k, R.startup * k
    out = dict(c)
    out["mixes"] = {name: {**m, "fit": m["fit"] * h, "predict": _line(m["predict"], h)} for name, m in c["mixes"].items()}
    out["score"] = _line(c["score"], s)
    out["oracle_per_row"] = c["oracle_per_row"] * h
    out["oracle_per_row_by_card"] = {x: v * h for x, v in c.get("oracle_per_row_by_card", {}).items()}
    if c.get("tpe_trial") is not None:
        out["tpe_trial"] = c["tpe_trial"] * h
    out["tpe_trial_by_recipe"] = {x: v * h for x, v in (c.get("tpe_trial_by_recipe") or {}).items()}
    for key in ("container", "container_train", "container_predict", "bytecode_saving_per_container", "container_io_per_row"):
        if c.get(key) is not None:
            out[key] = c[key] * su
    return out


@contextmanager
def scaled_rules(r: float):
    """compute_projection's fixed per-unit seconds (its "seconds" rules: C1's salted runs, the analysis, the test suite)
    times r while the projection runs; the module's RULES are restored afterwards."""
    saved = cp.RULES
    cp.RULES = {k: ({**v, "seconds": tuple(x * r for x in v["seconds"])} if "seconds" in v else v) for k, v in saved.items()}
    try:
        yield
    finally:
        cp.RULES = saved


def scale_m3(items: list[dict], r: float) -> list[dict]:
    """compute_items_m3's fixed per-unit seconds (method "seconds") times r."""
    out = []
    for it in items:
        cost = it.get("costing") or {}
        if cost.get("method") == "seconds":
            it = {**it, "costing": {**cost, "seconds": [x * r for x in cost["seconds"]]}}
        out.append(it)
    return out


def scale_inputs(inp: cm.Inputs, R: Ratios) -> cm.Inputs:
    """compute_measured's Inputs with every cost the projection reads in 285H seconds. The dry run's control records
    (read only by the controls="measured" sensitivity) and the M1-only fields are left unscaled."""
    return replace(inp, cp_costs=scale_cp(inp.cp_costs, R), m3_items=scale_m3(inp.m3_items, R.host * R.slowdown))


def scale_model(m: cm.Model, R: Ratios) -> cm.Model:
    return replace(m, units=[scale_unit(u, R) for u in m.units])


class Projector:
    """compute_measured.project_all on the N100's seconds, or on the same inputs converted to 285H seconds."""

    def __init__(self, inp: cm.Inputs, models: dict[str, cm.Model], ctx: cm.Ctx):
        self.inp, self.models, self.ctx = inp, models, ctx
        self._scaled: dict[Ratios, tuple] = {}

    def objs(self, R: Ratios | None) -> tuple[cm.Inputs, dict[str, cm.Model], cm.Ctx]:
        if R is None:
            return self.inp, self.models, self.ctx
        if R not in self._scaled:
            self._scaled[R] = (scale_inputs(self.inp, R), {k: scale_model(m, R) for k, m in self.models.items()},
                               scale_ctx(self.ctx, R))
        return self._scaled[R]

    def rows(self, primary: str, f1_rule: str, R: Ratios | None = None, **kw) -> list[cm.Row]:
        inp, models, ctx = self.objs(R)
        if R is None:
            return cm.project_all(inp, models, ctx, primary=primary, f1_rule=f1_rule, **kw)
        with scaled_rules(R.host * R.slowdown):
            return cm.project_all(inp, models, ctx, primary=primary, f1_rule=f1_rule, **kw)

    def totals(self, primary: str, f1_rule: str, R: Ratios | None = None, **kw) -> dict[str, tuple[float, float]]:
        return cm.totals(self.rows(primary, f1_rule, R, **kw))

    def per_attempt_grid(self, primary: str, f1_rule: str, R: Ratios | None = None) -> float:
        """Slot-seconds per attempt of an F1 grid loop (its n mix, K = 100) under a rule, completion included."""
        inp, models, ctx = self.objs(R)
        c = inp.cp_costs
        bc = c["container"] - c["bytecode_saving_per_container"]
        return cm.loop_item_hours(models[primary], ctx, 100.0, cm.LLM_LOOP_ITEMS["m2-f1-grid"], 0, c, bc, f1_rule=f1_rule)[2]


# ------------------------------------------------------------------------------------------------------- calibration
def calibration_ratios(d: dict) -> dict[str, dict]:
    """Each component's ratio values and their statistics (machine_calibration.stats: n, median, quartiles, range):
    per reply (R1 at 10x against the N100's recheck-2, as machine_calibration's item 1), per timing step (its item 3)."""
    R1 = (d["runs"].get("R1") or {}).get("recs") or {}
    N = d["n100"]["recs"] or {}
    T = d["timing"]

    def steps(num: str, den: str, fld: str) -> list[float]:
        keys = sorted({k for g in (num, den) for k in T[g]["combined"]})
        return [x for x in (mc.ratio(mc._tval(d, num, k, fld), mc._tval(d, den, k, fld)) for k in keys) if x is not None]

    vals = {"predict": [x for _, x in mc.ratio_pairs(R1, N, mc.finished, mc.predict_s)],
            "train": [x for _, x in mc.ratio_pairs(R1, N, mc.trained, mc.train_s)],
            "score": [x for _, x in mc.ratio_pairs(R1, N, mc.valid, mc.score_s)],
            "host": steps("h285-host-3", "n100-host-3", "seconds"),
            "startup": steps("h285-sbx-3", "n100-sbx-3-current", "overhead"),
            "slow8": steps("h285-sbx-8", "h285-sbx-3", "seconds")}
    out = {}
    for k, v in vals.items():
        s = mc.stats(v)
        if s is None:
            raise SystemExit(f"calibration: no {k} ratio")
        out[k] = {**s, "values": v}
    return out


def ratios_at(cal: dict, reading: str) -> Ratios:
    g = lambda k: cal[k][reading]  # noqa: E731
    return Ratios(train=g("train"), predict=g("predict"), score=g("score"), startup=g("startup"), host=g("host"),
                  purity=g("predict"))


def memory_flag(d: dict, pilot_cfg_limits: dict) -> dict:
    """The 285H's container memory against 8 containers at the sandbox's limit: Docker's MemTotal (machine.json) and the
    .wslconfig memory line, against the pilot's per-container memory limit."""
    m = d.get("machine") or {}
    total = mc._cmd_text((m.get("docker") or {}).get("MemTotal"))
    wsl = ((m.get("wslconfig") or {}).get("text") or "")
    mm = re.search(r"(?im)^\s*memory\s*=\s*(\S+)", wsl)
    lim = str(pilot_cfg_limits.get("memory") or "")
    g = re.fullmatch(r"(\d+(?:\.\d+)?)([gGmM])", lim)
    per_gib = (float(g.group(1)) / (1024 if g.group(2).lower() == "m" else 1)) if g else None
    return {"docker_memtotal_bytes": int(total) if total.isdigit() else None, "wslconfig_memory": mm.group(1) if mm else None,
            "container_memory": lim, "container_gib": per_gib}


# ------------------------------------------------------------------------------------ Run A and Run B (the 285H)
def six_over_three(d6: dict) -> dict:
    """Run A's 6-over-3 slowdown of the whole container call, through h285_g1_timing.py's own functions on its loaded
    rounds (``ht.load``): each step's ratio (``series``' "call, 6 / 3, same day"); machine_calibration.stats over the
    steps (the "steps" reading: its median the point, its quartiles the IQR ends, as the calibration's 8-over-3 is
    used); and the heaviest step's ratio (the step with the longest compute inside the container at 3 at once, picked
    as h285_g1_timing's summary picks it: the "heavy" reading, one value at every reading). For the text only: the
    compute inside the container's 6-over-3, Run A's own 8-over-3 of the whole call, each step's ratios, and the
    heaviest step's 3-at-once call and per-container overhead (seconds) with the overhead's 6-over-3."""
    T = d6["rounds"]
    miss = [k for k in ("d3", "d6") if not ht.ran(T, k)]
    if miss:
        raise SystemExit("Run A: not run: " + "; ".join(T[k]["group"].note for k in miss))
    keys = sorted({k for t in T.values() for k in t["combined"]})
    S = {lab: v for lab, _, v in ht.series(T, keys)}
    st = mc.stats(S[SIX_LABEL])
    if st is None:
        raise SystemExit("Run A: no step has a 6-over-3 ratio of the whole call")
    heavy = max((k for k in keys if ht.tval(T, "d3", k, "inner") is not None),
                key=lambda k: (ht.tval(T, "d3", k, "inner"), k), default=None)
    hv = mc.ratio(ht.tval(T, "d6", heavy, "seconds"), ht.tval(T, "d3", heavy, "seconds")) if heavy else None
    if hv is None:
        raise SystemExit("Run A: the heaviest step has no 6-over-3 ratio of the whole call")
    per_step = [{"step": list(k), "call": mc.ratio(ht.tval(T, "d6", k, "seconds"), ht.tval(T, "d3", k, "seconds")),
                 "inner": mc.ratio(ht.tval(T, "d6", k, "inner"), ht.tval(T, "d3", k, "inner"))} for k in keys]
    return {"steps": {**st, "values": S[SIX_LABEL]},
            "heavy": {"n": 1, "median": hv, "q1": hv, "q3": hv, "min": hv, "max": hv, "values": [hv], "step": list(heavy),
                      "lowest": hv <= st["min"], "highest": hv >= st["max"],
                      "inner": mc.ratio(ht.tval(T, "d6", heavy, "inner"), ht.tval(T, "d3", heavy, "inner")),
                      "call3_s": ht.tval(T, "d3", heavy, "seconds"), "overhead3_s": ht.tval(T, "d3", heavy, "overhead"),
                      "overhead": mc.ratio(ht.tval(T, "d6", heavy, "overhead"), ht.tval(T, "d3", heavy, "overhead"))},
            "inner_steps": mc.stats(S[SIX_INNER_LABEL]), "eight_same_day": mc.stats(S[EIGHT_SAME_DAY_LABEL]),
            "per_step": per_step}


def run_a_checks(d6: dict, six: dict, files: Files) -> list[dict]:
    """Run A's committed summary regenerated by h285_g1_timing.build_summary from the same loaded rounds, against its
    committed bytes; and the 6-over-3 values used here against that summary's printed cells (section 4's row of the
    whole call's 6 / 3, section 2's per-step cells, section 5's heaviest-step sentence)."""
    new = ht.build_summary(d6)
    old = files.read(f"{G1_TIMING_DIR}/summary.md", REPO_ROOT / G1_TIMING_DIR / "summary.md").decode("utf-8")
    out = [{"what": f"h285_g1_timing.py's `{Path(G1_TIMING_DIR).name}/summary.md` (Run A)", "identical": new == old,
            "diff": first_diff(new, old)}]
    s, h = six["steps"], six["heavy"]
    want = [f"| {SIX_LABEL} | {s['n']} | {mc.f(s['median'])} | {mc.f(s['min'])} | {mc.f(s['max'])} |",
            f"{h['step'][1]} {h['step'][2]}, has 6 / 3: the whole call {mc.f(h['median'])}"]
    want += [f"| {p['step'][1]} | {p['step'][2]} | {mc.f(p['call'])} | {mc.f(p['inner'])} | " for p in six["per_step"]]
    missing = [w for w in want if w not in old]
    out.append({"what": "Run A's 6-over-3 values used here against its summary's printed cells (the whole call's median "
                        "and range over the steps, the heaviest step's, every step's call and inner 6 / 3)",
                "identical": not missing, "diff": ("not found: " + "; ".join(missing)) if missing else None})
    return out


SOAK_HEAD = "Headline: the last hour against the first 10 minutes"
SOAK_FIRST = "Exploratory: the first passes"
SOAK_ROW_RE = re.compile(r"^\| (train|predict) \| (inner|call) \| ([\d,]+) \| ([\d.]+) \| ([\d,]+) \| ([\d.]+) \| ([\d.]+) "
                         r"\| ([\d.]+)-([\d.]+) \|$")
SOAK_FIRST_RE = re.compile(r"^\| (train|predict) \| (inner|call) \| (pass 0|passes 0-1) \| ([\d,]+) \| ([\d.]+) \| "
                           r"([^|]+?) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$")
SOAK_WSL_RE = re.compile(r"WSL \(vmmemWSL private bytes\): peak ([\d.]+) GiB")
SOAK_COND = "Conditions at each session's start and end"
SOAK_COND_COLS = {"file": "file", "utc": "UTC", "wsl_gib": "vmmemWSL (GiB)", "memtotal_gib": "docker MemTotal (GiB)"}


def soak_start_conditions(lines: list[str]) -> dict | None:
    """The first session-start row of Run B's conditions table (its file ends in -start.json, recorded before the
    workers start): its file, UTC, vmmemWSL private bytes and Docker's MemTotal (GiB, as printed). None when the table,
    a column or a start row is missing or a value is not a number."""
    hdr = None
    for line in lines:
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if hdr is None:
            if "file" in cells:
                hdr = cells
                if not all(c in hdr for c in SOAK_COND_COLS.values()):
                    return None
            continue
        if len(cells) != len(hdr):
            continue
        row = dict(zip(hdr, cells))
        if row["file"].endswith("-start.json"):
            try:
                return {"file": row["file"], "utc": row["UTC"], "wsl_gib": float(row[SOAK_COND_COLS["wsl_gib"]]),
                        "memtotal_gib": float(row[SOAK_COND_COLS["memtotal_gib"]])}
            except ValueError:
                return None
    return None


def soak_tables(text: str) -> dict:
    """Run B's ratios as its committed summary.md prints them: the headline table (per step and measure: calls and
    median in the first 10 minutes and in the last 60, last / first, the bootstrap interval), the exploratory
    first-pass table (per step, measure and passes: calls, median, minutes from start, the last hour's median, last
    hour / first passes), the WSL memory peak and the first session's start conditions (WSL's memory before the workers
    started, Docker's MemTotal). Stops when a section or a row a reading needs is missing."""
    sec, cur = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            sec[cur] = []
        elif cur is not None:
            sec[cur].append(line)
    for name in (SOAK_HEAD, SOAK_FIRST):
        if name not in sec:
            raise SystemExit(f"Run B's summary has no section '{name}'")
    num = lambda x: float(x.replace(",", ""))  # noqa: E731
    head = []
    for line in sec[SOAK_HEAD]:
        m = SOAK_ROW_RE.match(line)
        if m:
            head.append({"step": m[1], "measure": m[2], "first_calls": int(num(m[3])), "first_median": num(m[4]),
                         "last_calls": int(num(m[5])), "last_median": num(m[6]), "ratio": num(m[7]),
                         "boot": (num(m[8]), num(m[9]))})
    first = []
    for line in sec[SOAK_FIRST]:
        m = SOAK_FIRST_RE.match(line)
        if m:
            first.append({"step": m[1], "measure": m[2], "passes": m[3], "calls": int(num(m[4])), "median": num(m[5]),
                          "minutes": num(m[7]), "last_median": num(m[8]), "ratio": num(m[9])})
    wsl = next((m[1] for m in (SOAK_WSL_RE.search(x) for x in sec.get("Memory", [])) if m), None)
    t = {"head": head, "first": first, "wsl_peak_gib": float(wsl) if wsl else None,
         "start": soak_start_conditions(sec.get(SOAK_COND, []))}
    for _, lab, sel in SOAK_READINGS:
        soak_row(t, sel)  # stops if missing
    return t


def soak_row(t: dict, sel: tuple) -> dict:
    """The headline row (passes None) or first-pass row of a step and measure; stops when it is not there once."""
    step, meas, passes = sel
    rows = ([r for r in t["head"] if (r["step"], r["measure"]) == (step, meas)] if passes is None else
            [r for r in t["first"] if (r["step"], r["measure"], r["passes"]) == (step, meas, passes)])
    if len(rows) != 1:
        where = "headline" if passes is None else f"first-pass ({passes})"
        raise SystemExit(f"Run B's summary: {len(rows)} {where} rows for {step} {meas} (one expected)")
    return rows[0]


def printed_quotient_ok(num: float, den: float, r: float, h: float = 5e-4) -> bool:
    """Whether a ratio printed as r can be the quotient of two values printed as num and den, every one rounded to the
    same 3 decimals (half-width h): the quotient's range over the rounding intervals meets r's."""
    lo, hi = (num - h) / (den + h), (num + h) / (den - h)
    return lo <= r + h and r - h <= hi


def soak_consistent(t: dict) -> list[str]:
    """Rows whose printed ratio cannot be their printed medians' quotient, given the printing (3 decimals)."""
    bad = [f"{r['step']} {r['measure']}" for r in t["head"]
           if not printed_quotient_ok(r["last_median"], r["first_median"], r["ratio"])]
    bad += [f"{r['step']} {r['measure']} {r['passes']}" for r in t["first"]
            if not printed_quotient_ok(r["last_median"], r["median"], r["ratio"])]
    return bad


def read_soak(files: Files) -> dict:
    """Run B's readings from its committed summary.md and meta.json, with checks: the summary's SHA256 against the one
    its meta.json records, the run, script and workers, and every printed ratio against its printed medians."""
    sb = files.read(f"{SOAK_DIR}/summary.md", REPO_ROOT / SOAK_DIR / "summary.md")
    meta = files.json(f"{SOAK_DIR}/meta.json", REPO_ROOT / SOAK_DIR / "meta.json")
    t = soak_tables(sb.decode("utf-8"))
    sha = hashlib.sha256(sb).hexdigest()
    rec = ((meta.get("outputs") or {}).get("summary.md") or {}).get("sha256")
    workers = sorted({s.get("workers") for s in meta.get("sessions") or [] if s.get("event") == "start"}, key=str)
    readings = {}
    for key, lab, sel in SOAK_READINGS:
        r = soak_row(t, sel)
        inner = soak_row(t, (sel[0], "inner", sel[2]))
        readings[key] = {"label": lab, "factor": r["ratio"], "inner": inner["ratio"], "step": sel[0], "measure": sel[1],
                         "passes": sel[2], "row": r}
    bad = soak_consistent(t)
    who = meta.get("run_id") == SOAK_RUN and meta.get("script") == "analysis/soak.py" and workers == [SOAK_WORKERS]
    checks = [{"what": f"Run B's committed `{SOAK_RUN}/summary.md` against the SHA256 its meta.json records",
               "identical": sha == rec, "diff": None if sha == rec else f"file {sha[:12]}, meta.json {str(rec)[:12]}"},
              {"what": f"Run B's meta.json: run `{SOAK_RUN}`, script analysis/soak.py, {SOAK_WORKERS} workers in every "
                       "session", "identical": who,
               "diff": None if who else f"run {meta.get('run_id')}, script {meta.get('script')}, workers {workers}"},
              {"what": "Run B's printed ratios against their printed medians (headline and first-pass rows: each ratio "
                       "within the quotient's range given the 3-decimal printing)", "identical": not bad,
               "diff": ("differ: " + ", ".join(bad)) if bad else None}]
    return {"sha256": sha, "meta_sha256": rec, "workers": workers, "tables": t, "readings": readings,
            "wsl_peak_gib": t["wsl_peak_gib"], "start": t["start"],
            "wsl_start_gib": t["start"]["wsl_gib"] if t["start"] else None, "checks": checks}


def memory_checks(mem: dict, soak: dict) -> list[dict]:
    """Run B's Docker MemTotal at its start (its conditions table, 2 decimals) against the calibration's (machine.json),
    which the memory text subtracts from; none when either is not read."""
    st, tot = soak.get("start"), mem.get("docker_memtotal_bytes")
    if not st or not tot:
        return []
    cal = tot / 2**30
    ok = abs(st["memtotal_gib"] - cal) <= 0.005 + 1e-9
    return [{"what": "Run B's Docker MemTotal at its start (its conditions table) against the calibration's "
                     "(machine.json), to the 2 decimals printed", "identical": ok,
             "diff": None if ok else f"Run B {st['memtotal_gib']:.2f} GiB, calibration {cal:.2f} GiB"}]


# --------------------------------------------------------------------------------------------------------- capacity
def capacity_eq(parts: list[tuple[int, float]], hours: float) -> float:
    """N100-equivalent slot-hours of machines working a window together: each machine's slots x hours over its rho
    (285H seconds per N100 second for this work; 1 on the N100). The work is taken to divide freely between them."""
    return sum(slots * hours / rho for slots, rho in parts)


def multiple(needed: float, cap: float) -> float:
    return needed / cap if cap > 0 else float("nan")


def wall_days(needed: float, parts: list[tuple[int, float]], util: float = 1.0) -> float:
    """Days of wall time: needed N100 slot-hours over the scenario's N100-equivalent slot-hours per day at ``util``."""
    per_day = sum(slots / rho for slots, rho in parts) * 24 * util
    return needed / per_day if per_day > 0 else float("nan")


def loops_in_flight(slots: int, api_s: float, slot_s: float) -> float:
    """Loops in flight that keep ``slots`` busy when each attempt waits ``api_s`` on the API and then holds a slot
    ``slot_s``: slots x (api + slot) / slot (compute_measured's in-flight model, no queueing)."""
    return slots * (api_s + slot_s) / slot_s if slot_s > 0 else float("nan")


def window_hours(window: str) -> float:
    return cm.capacity(window) / cm.WORKERS


# ---------------------------------------------------------------------------------------------------- utilisation
def session_rows(run: LoopRun, others: list[LoopRun]) -> list[dict]:
    """Per session: compute_measured's session row (attempts committed in it, slot-seconds, utilisation of 3 slots,
    mean API and slot time, the in-flight model), plus the other runs' slot-seconds committed in the same window (the
    slot pool is machine-wide) and the machine's utilisation. A live session ends at its last committed record."""
    out = []
    cfg = int(run.config.get("loops_in_flight") or 0)
    for i, s in enumerate(run.sessions):
        t0 = s["start"]
        if s["end"] is not None:
            t1 = s["end"]
        else:
            later = [cm.ts(r["committed_utc"]) for r in run.records if r.get("committed_utc") and cm.ts(r["committed_utc"]) >= t0]
            if not later:
                continue
            t1 = max(later)
        rr = [r for r in run.records if r.get("committed_utc") and t0 <= cm.ts(r["committed_utc"]) <= t1]
        att = [r for r in rr if int(r.get("a") or 0) > 0]
        if not att:
            continue
        cpu = sum(cm.f0(r.get("cpu_seconds")) for r in rr)
        wall = (t1 - t0).total_seconds()
        here = s.get("loops") or len({r["loop_id"] for r in att})
        in_flight = min(here, cfg) if cfg else here
        api = [r["api_seconds"] for r in att if r.get("api_seconds") is not None]
        row = cm._session_row(run.run, i + 1, t0, t1, s["end_recorded"], wall, cm.WORKERS * wall, in_flight, len(att), cpu,
                              api, [cm.f0(r.get("cpu_seconds")) for r in att], s["exit_reason"])
        other = sum(cm.f0(r.get("cpu_seconds")) for o in others for r in o.records
                    if r.get("committed_utc") and t0 <= cm.ts(r["committed_utc"]) <= t1)
        row.update(other_slot_h=other / 3600, util_machine=(cpu + other) / (cm.WORKERS * wall) if wall > 0 else float("nan"),
                   live=bool(s.get("live")), recorded_cpu_h=s.get("cpu_core_hours_session"), loops_cfg=cfg,
                   slot_wait_mean=cm.mean(cm.f0(r.get("slot_wait_seconds")) for r in att))
        out.append(row)
    return out


def measured_utilisation(rows: list[dict]) -> tuple[float, list[dict]]:
    """The machine's utilisation over the luna sessions that ran the config's loops in flight (all sessions if none
    did): slot-seconds of every run committed in them over 3 x their wall time."""
    use = [r for r in rows if r["loops_cfg"] and r["in_flight"] == r["loops_cfg"]] or rows
    wall = sum(r["wall_h"] for r in use)
    used = sum(r["slot_h"] + r["other_slot_h"] for r in use)
    return (used / (cm.WORKERS * wall) if wall > 0 else float("nan")), use


# ----------------------------------------------------------------------------------------------------------- checks
def first_diff(a: str, b: str) -> str | None:
    if a == b:
        return None
    x, y = a.splitlines(), b.splitlines()
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return f"line {i + 1}"
    return f"line {min(len(x), len(y)) + 1} (lengths {len(x)} and {len(y)})"


def regeneration_checks(inp: cm.Inputs, d: dict, files: Files) -> list[dict]:
    """compute_measured's measured-20261008 summary and the calibration summary, regenerated from the same inputs by the
    imported functions, against their committed bytes."""
    new = cm.render(cm.analyse(inp), inp, MEASURED_RUN)
    p = REPO_ROOT / "results" / "compute-measured" / MEASURED_RUN / "summary.md"
    old = files.read(f"results/compute-measured/{MEASURED_RUN}/summary.md", p).decode("utf-8")
    out = [{"what": f"compute_measured.py's `{MEASURED_RUN}/summary.md`", "identical": new == old, "diff": first_diff(new, old)}]
    new2 = mc.build_summary(d)
    p2 = REPO_ROOT / CALIB_DIR / "summary.md"
    old2 = files.read(f"{CALIB_DIR}/summary.md", p2).decode("utf-8")
    out.append({"what": f"machine_calibration.py's `{Path(CALIB_DIR).name}/summary.md`", "identical": new2 == old2,
                "diff": first_diff(new2, old2)})
    return out


def summary_cells_check(cal: dict, d: dict, files: Files) -> dict:
    """The ratio statistics used here against the calibration summary's printed cells: the per-reply and host-step rows
    (machine_calibration.stat_cells), and every timing-step value of the start-up and 8-at-once ratios."""
    text = (REPO_ROOT / CALIB_DIR / "summary.md").read_text(encoding="utf-8")
    rows = {"predict": "| predict | all | ", "train": "| train R1 / recheck-2 | all | ",
            "score": "| host scoring R1 / recheck-2 (valid on both) | all | ", "host": "| 3 workers | "}
    missing = [k for k, head in rows.items() if head + mc.stat_cells(mc.stats(cal[k]["values"])) + " |" not in text]
    missing += [f"{k} {mc.f(x)}" for k in ("startup", "slow8") for x in cal[k]["values"] if f" {mc.f(x)} |" not in text]
    return {"what": "the ratios' statistics against the calibration summary's printed cells (predict, train, host scoring, "
                    "host steps; every start-up and 8-at-once step value)", "identical": not missing,
            "diff": ("not found: " + ", ".join(missing)) if missing else None}


def max_rel_dev(a: dict, b: dict, r: float) -> float:
    """Largest relative deviation of a from r x b over M2 and M3, low and high."""
    return max(abs(a[w][e] - r * b[w][e]) / (r * b[w][e]) for w in WINDOWS for e in (0, 1) if b[w][e])


# ---------------------------------------------------------------------------------------------------------- analysis
@dataclass
class G1:
    inp: cm.Inputs
    ctx: cm.Ctx
    models: dict
    units: list[dict]  # compute_measured's units (diagnostic, DeepSeek pilot, dry run, ...)
    pilot: LoopRun
    ctrl: LoopRun
    lu: list[dict]  # luna's in-loop attempts
    cu: list[dict]  # the controls' attempts
    cal: dict
    calib_d: dict
    ratios: dict[str, Ratios]
    proj: Projector
    N: dict  # (model, rule, descope) -> totals in N100 slot-hours
    H: dict  # (rule, reading, descope) -> totals in 285H slot-hours (3 at once)
    rows: dict  # (label, machine) -> rows (items.csv)
    sens: list
    latency: dict
    other: list[float]
    sessions: list[dict]
    ctrl_sessions: list[dict]
    util: float
    util_sessions: list[dict]
    per_attempt: dict  # (machine reading key, rule) -> slot-s per attempt
    checks: list[dict]
    memory: dict
    notes: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)  # the gate-design scenario (section 11)
    slow6: dict = field(default_factory=dict)  # Run A's 6-over-3 (six_over_three): the "steps" and "heavy" readings
    soak: dict = field(default_factory=dict)  # Run B's readings (read_soak), sensitivity only
    contention: dict = field(default_factory=dict)  # quiet attempts only (--contention; section 12), else empty


def analyse(raw_root: Path, files: Files, contention: Path | None = None) -> G1:
    inp = cm.gather(raw_root)
    d = mc.load(REPO_ROOT / CALIB_DIR, REPO_ROOT)
    files.inputs.update({k: dict(v) for k, v in d["reader"].inputs.items()})
    checks = regeneration_checks(inp, d, files)
    units = cm.build_units(inp)
    fx = cm.fixed_predict(inp.bytecode_runs)
    ctx = cm.make_ctx(inp, fx)
    models = cm.proposer_models(inp, units)
    pilot = read_loop_run(files, raw_root, PILOT_RUN)
    ctrl = read_loop_run(files, raw_root, CONTROLS_RUN)
    lu = loop_units(pilot, LUNA)
    cu = loop_units(ctrl)
    models[LUNA] = loop_model(LUNA, lu)
    cal = calibration_ratios(d)
    ratios = {r: ratios_at(cal, r) for r in READINGS}
    proj = Projector(inp, models, ctx)
    N, H, rows = {}, {}, {}
    for model in (PRIMARY, LUNA):
        for rk, rule in F1_RULES:
            rr = proj.rows(model, rule)
            rows[(f"{model}/{rk}", "N100")] = rr
            N[(model, rk, 0)] = cm.totals(rr)
    for rk, rule in F1_RULES:
        for step in range(1, len(cm.DESCOPE) + 1):
            N[(LUNA, rk, step)] = proj.totals(LUNA, rule, descope=step)
        for reading in READINGS:
            for step in range(0, len(cm.DESCOPE) + 1):
                rr = proj.rows(LUNA, rule, ratios[reading], descope=step)
                H[(rk, reading, step)] = cm.totals(rr)
                if step == 0:
                    rows[(f"{LUNA}/{rk}", f"285H ({reading} ratios, 3 at once)")] = rr
    # self-checks of the conversion on the real projection: ratio 1 changes nothing; a uniform ratio scales every total
    ident = proj.totals(LUNA, "all", Ratios.uniform(1.0))
    checks.append({"what": "every ratio 1: the converted projection equals the N100's", "identical": ident == N[(LUNA, "full", 0)],
                   "diff": None})
    r0 = UNIFORM_CHECK
    part = {rk: proj.totals(LUNA, rule, Ratios.uniform(r0)) for rk, rule in F1_RULES}
    dev = max(max_rel_dev(part[rk], N[(LUNA, rk, 0)], r0) for rk, _ in F1_RULES)
    checks.append({"what": f"every ratio {r0}: every M2 and M3 total scales by {r0} (both rules, both readings)",
                   "identical": dev < 1e-9, "diff": f"largest relative deviation {dev:.1e}"})
    checks.append(summary_cells_check(cal, d, files))
    d6 = ht.load(G1_TIMING_DATE, REPO_ROOT)  # Run A: the committed timing rounds, by h285_g1_timing's own reader
    files.inputs.update({k: dict(v) for k, v in d6["reader"].inputs.items()})
    six = six_over_three(d6)
    checks += run_a_checks(d6, six, files)
    soak = read_soak(files)
    checks += soak["checks"]
    sens = sensitivities(inp, models, ctx, proj, lu, pilot, ctrl)
    lat = ledger_latency(pilot)
    oth = other_seconds(lu)
    srows = session_rows(pilot, [ctrl])
    crows = session_rows(ctrl, [pilot])
    util, used = measured_utilisation(srows)
    per = {}
    for rk, rule in F1_RULES:
        per[("N100", rk)] = proj.per_attempt_grid(LUNA, rule)
        for reading in READINGS:
            per[(reading, rk)] = proj.per_attempt_grid(LUNA, rule, ratios[reading])
    mem = memory_flag(d, pilot.meta["start"].get("limits") or {})
    mem["run_b_wsl_peak_gib"] = soak["wsl_peak_gib"]
    mem["run_b_wsl_start_gib"] = soak["wsl_start_gib"]
    checks += memory_checks(mem, soak)
    old = next((s for s in cm.session_rows(inp, units) if s["run"] == "pilot-f1-20261006" and s["session"] == 2), None)
    notes = {"drift_ds": cm.drift_ratio(units), "util_measured": old["util3"] if old else float("nan")}
    gate = gate_design(pilot, rows)
    gate["vmix"] = vmix_sensitivity(inp, models, ctx, gate)
    g = G1(inp, ctx, models, units, pilot, ctrl, lu, cu, cal, d, ratios, proj, N, H, rows, sens, lat, oth, srows, crows,
           util, used, per, checks, mem, notes, gate, slow6=six, soak=soak)
    if contention is not None:
        g.contention = contention_analysis(g, contention, files)
    return g


def sensitivities(inp, models, ctx, proj: Projector, lu, pilot: LoopRun, ctrl: LoopRun) -> list[tuple[str, dict]]:
    """M2 and M3 needed (N100 slot-hours) under one changed choice each, for both rules: {rule: totals}."""
    out = []
    P = models[LUNA]
    both = lambda fn: {rk: fn(rk, rule) for rk, rule in F1_RULES}  # noqa: E731
    done = [u for u in lu if u["loop_state"] == "done"]
    if done and len(done) != len(lu):
        m2 = {**models, "luna-done": loop_model("luna-done", done)}
        p2 = Projector(inp, m2, ctx)
        out.append((f"done loops only ({len(done):,} attempts of {len({u['loop_id'] for u in done})} loops; the base uses "
                    f"every committed attempt, {len(lu):,})", both(lambda rk, rule: p2.totals("luna-done", rule))))
    by_n = {n: [u for u in lu if u["n_val"] == n] for n in N_LEVELS}
    if all(by_n.values()):
        mn = {**models, **{f"luna-n{n}": loop_model(f"luna-n{n}", us) for n, us in by_n.items()}}
        pn = Projector(inp, mn, ctx)

        def balanced(rk, rule):
            ts = [pn.totals(f"luna-n{n}", rule) for n in N_LEVELS]
            return {w: tuple(sum(t[w][e] for t in ts) / len(ts) for e in (0, 1)) for w in WINDOWS}
        out.append(("n-balanced: each n's attempts as its own model (its own cost and failure rate), averaged 1/3 each "
                    "(the F1 grid's n mix), for every item", both(balanced)))
    lo, hi = cluster_ci(lu)
    m0 = cm.per_attempt(P.units, ("all",), ctx)
    out.append((f"luna's per-attempt cost at its 95% bounds, loops resampled ({lo:.0f}-{hi:.0f} s vs {m0:.0f} s; failure "
                "rate fixed)", both(lambda rk, rule: cm._merge(proj.totals(LUNA, rule, scale=lo / m0),
                                                                proj.totals(LUNA, rule, scale=hi / m0)))))
    wl, wh = cm.wilson(*P.fail_kn)
    pw = {e: Projector(inp, {**models, LUNA: replace(P, fail=f)}, ctx) for e, f in ((0, wl), (1, wh))}
    out.append((f"luna's failure rate at its Wilson 95% bounds ({wl:.3f}-{wh:.3f} vs {P.fail:.3f}; per-attempt cost fixed)",
                both(lambda rk, rule: cm._merge(pw[0].totals(LUNA, rule), pw[1].totals(LUNA, rule)))))
    labels = {r.get("proposer_label") for r in ctrl.records}
    dry = [r for r in inp.loop_records.get("dryrun-20261006", []) if r.get("proposer_label") not in labels]
    inp_c = replace(inp, loop_records={**inp.loop_records, "dryrun-20261006": dry + ctrl.records})
    pc = Projector(inp_c, models, ctx)
    out.append((f"C3 and C5 at {CONTROLS_RUN}'s measured host cost, C2 at the dry run's (compute_measured's "
                "controls = \"measured\" costing; the base keeps compute_projection's)",
                both(lambda rk, rule: pc.totals(LUNA, rule, controls="measured"))))
    return out


# ---------------------------------------------------------------------------------------------------- scenarios
def slowdown(g: G1, slots: int, reading: str, s6: str | None = None, soak: float = 1.0) -> float:
    """A 285H configuration's slowdown over 3 at once at a reading of the ratios: 8 slots the calibration's 8-over-3,
    6 slots Run A's 6-over-3 at its reading ``s6`` ("steps" or "heavy") times a Run B factor (sensitivity readings;
    1 otherwise), 3 slots none."""
    if slots == SLOTS_8:
        return g.cal["slow8"][reading]
    if slots == SLOTS_6:
        return g.slow6[s6][reading] * soak
    return 1.0


def part(p: tuple) -> tuple[str, int, str | None, float]:
    """A scenario part, (machine, slots) or (machine, 6, its 6-over-3 reading[, a Run B factor]), unpacked."""
    return p[0], p[1], (p[2] if len(p) > 2 else None), (p[3] if len(p) > 3 else 1.0)


def with_soak(parts, f: float) -> tuple:
    """The scenario's parts with every 6-slot part times the Run B factor f."""
    out = []
    for p in parts:
        m, s, s6, _ = part(p)
        out.append((m, s, s6, f) if s == SLOTS_6 else p)
    return tuple(out)


def rho(g: G1, rk: str, reading: str, step: int, window: str, end: int, slots: int, s6: str | None = None,
        soak: float = 1.0) -> float:
    """285H seconds per N100 second for a window's work at a reading of the ratios; 6 and 8 slots add their slowdown."""
    r = g.H[(rk, reading, step)][window][end] / g.N[(LUNA, rk, step)][window][end]
    return r * slowdown(g, slots, reading, s6, soak)


def scenario_parts(g: G1, parts, rk: str, reading: str, step: int, window: str, end: int) -> list[tuple[int, float]]:
    out = []
    for p in parts:
        m, s, s6, f = part(p)
        out.append((s, 1.0 if m == "N100" else rho(g, rk, reading, step, window, end, s, s6, f)))
    return out


def scenario_core(need: tuple[float, float], sparts, hrs: float, util: float) -> dict:
    """Needed, capacity, multiples and wall days of a machine scenario (low, high readings), at the median ratios, with
    the IQR ends (the low reading at the Q1 ratios, the high at the Q3). ``sparts(reading, end)`` gives the scenario's
    (slots, rho) per machine at a reading of the ratios."""
    pm = [sparts("median", e) for e in (0, 1)]
    cap = [capacity_eq(pm[e], hrs) for e in (0, 1)]
    caps_all = [capacity_eq(sparts(rd, e), hrs) for rd in ("q1", "q3") for e in (0, 1)]
    lo_iqr = multiple(need[0], capacity_eq(sparts("q1", 0), hrs))
    hi_iqr = multiple(need[1], capacity_eq(sparts("q3", 1), hrs))
    return {"needed": need, "capacity": cap, "capacity_iqr": (min(caps_all), max(caps_all)),
            "multiple": tuple(multiple(need[e], cap[e]) for e in (0, 1)), "multiple_iqr": (lo_iqr, hi_iqr),
            "multiple_util": tuple(multiple(need[e], cap[e]) / util for e in (0, 1)),
            "days": tuple(wall_days(need[e], pm[e]) for e in (0, 1)),
            "days_util": tuple(wall_days(need[e], pm[e], util) for e in (0, 1)),
            "rho": [p for p in pm]}


def scenario(g: G1, parts, rk: str, window: str, step: int = 0) -> dict:
    """Needed, capacity, multiples and wall days of a machine scenario for a window (low, high readings), at the median
    ratios, with the IQR ends (the low reading at the Q1 ratios, the high at the Q3)."""
    return scenario_core(g.N[(LUNA, rk, step)][window],
                         lambda rd, e: scenario_parts(g, parts, rk, rd, step, window, e), window_hours(window), g.util)


def flight(g: G1, machine: str, slots: int, rk: str, reading: str, with_other: bool = False,
           s6: str | None = None) -> tuple[float, float]:
    """(loops in flight, slot-seconds per attempt) for a machine configuration and rule (6 slots: at Run A's reading
    ``s6``)."""
    if machine == "N100":
        C = g.per_attempt[("N100", rk)]
    else:
        C = g.per_attempt[(reading, rk)] * slowdown(g, slots, reading, s6)
    A = g.latency["mean"] + (cm.median(g.other) if with_other and g.other else 0.0)
    return loops_in_flight(slots, A, C), C


# ------------------------------------------------------------------------------------------ the gate-design scenario
# A scenario, not the G1 gate design. Occam's scope is the researcher's decision of 2026-10-11 (decisions.md, 2026-10-11
# (night), item 3; PLAN §8.3). Fresh-seed replay and training CV on every accepted F1 edit, with parents' results reused,
# are Claude's proposal (same entry, item 4; not decided); k = 3 and the CV layout come from PLAN §8.2 / §8.3 and the
# items' low readings (compute_items.json). The power top-up is set to 0 here as a placeholder; the proposal is: as G1's
# power estimate says. Only the M2 items below are replaced; every other item keeps the luna-pilot projection's row,
# with its own low-high readings.
F1_GRID_LOOPS = cm.LLM_LOOPS_M2["m2-f1-grid"]  # 12 instances x 3 n x 10 draws, K = 100
GATE_STARTERS = 120  # one starter per training draw (12 instances x 10 draws): the first parents (compute_items' bases)
OCCAM_MAIN = {"share": 0.5, "B": (0, 32), "k": 3}  # a random half of the accepted edits, stratified by instance and n
# The exploratory subsample (about 500 of the main set's edits): B ∈ {16, 64} added to its B ∈ {0, 32}, and the Occam
# projection ("deploy the best reproduction", PLAN §8.2), which may deploy any of its reproductions, so every B of it
# needs T rows.
OCCAM_SUB = {"edits": 500, "B": (0, 16, 32, 64), "k": 3}
GATE_ITEMS = ("m2-gate-occam-reproductions", "m2-gate-fresh-seed", "m2-gate-train-cv", "m2-power-topup-draws")
SPLIT_N100 = ("m2-gate-fresh-seed", "m2-gate-train-cv")  # the split variant's N100 share (no API calls)
# A's readings: the n-balanced mean (the point), its bootstrap 95% interval's ends, and the pooled mean (a sensitivity)
A_READINGS = (("nbal", "n-balanced mean"), ("lo", "95% interval, low end"), ("hi", "95% interval, high end"),
              ("pooled", "pooled mean (sensitivity)"))
HEADROOM_BLOCK = "predict_headroom"  # a record's accept_blocked when the 80% predict-headroom rule kept it from acceptance
LOW, HIGH = 0, 1


def accepted_edits(run: LoopRun) -> dict[str, dict]:
    """Accepted edits per done F1 K = 100 loop: committed attempts (index 0, the cached starter, left out) whose logged
    ``accepted`` flag is set, i.e. the edits on the incumbent path (under the loop's own acceptance rule, the pilot's
    80% predict-headroom rule included). Also per loop: the attempts that rule kept from acceptance (``accept_blocked``
    = ``predict_headroom``) and how many of them the greedy rule would accept; whether the records' path is consistent
    (each attempt's ``parent_attempt`` is the incumbent before it, its ``incumbent_after`` the attempt if accepted and
    the parent otherwise) and whether loop.json agrees (its ``accepted`` count and ``final_incumbent``). Done loops that
    are not F1 at K = 100 are returned with ``f1_k100`` False and are not counted."""
    out = {}
    for lid, info in sorted(run.loops.items()):
        if info["state"] != "done":
            continue
        att = sorted((r for r in run.records if r.get("loop_id") == lid and int(r.get("a") or 0) > 0),
                     key=lambda r: int(r["a"]))
        inc, path_ok = 0, True
        for r in att:
            after = int(r["a"]) if r.get("accepted") else inc
            if r.get("parent_attempt") != inc or r.get("incumbent_after") != after:
                path_ok = False
            inc = after
        lj = info.get("loop_json") or {}
        n_acc = sum(1 for r in att if r.get("accepted"))
        blocked = [r for r in att if r.get("accept_blocked") == HEADROOM_BLOCK]
        out[lid] = {"n_val": info.get("n_val") or (att[0].get("n_val") if att else None), "attempts": len(att),
                    "accepted": n_acc, "blocked": len(blocked),
                    "blocked_would_accept": sum(1 for r in blocked if r.get("would_accept")), "path_ok": path_ok,
                    "loop_json_ok": lj.get("accepted") == n_acc and lj.get("final_incumbent") == inc,
                    "f1_k100": bool(att) and all(r.get("arm") == "F1" and int(r.get("K") or 0) == 100 for r in att)}
    return out


def nbal_mean(groups: list[list[float]]) -> float:
    """The n-balanced mean: each group's (n's) mean, averaged with equal weight (the F1 grid is a third at each n)."""
    return sum(sum(xs) / len(xs) for xs in groups) / len(groups)


def nbal_boot_ci(groups: list[list[float]], reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple[float, float]:
    """Percentile 95% interval of the n-balanced mean: each replicate resamples the loops within each n (with
    replacement, as many as that n has) and n-balances the resampled means; the seed is fixed. An n with one loop adds
    no spread."""
    rng = random.Random(seed)
    ms = sorted(nbal_mean([rng.choices(xs, k=len(xs)) for xs in groups]) for _ in range(reps))
    return ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1]


def accepted_summary(acc: dict[str, dict]) -> dict:
    """Accepted edits per loop: the n-balanced mean (each n weighted 1/3, the F1 grid's mix) with its bootstrap 95%
    interval (loops resampled within each n), the pooled mean (a sensitivity), the min and max (printed facts, not a
    range used), and A (the F1 grid's accepted edits: 360 loops x each of the first three)."""
    use = {k: v for k, v in acc.items() if v["f1_k100"]}
    xs = [v["accepted"] for v in use.values()]
    if not xs:
        raise SystemExit("no done F1 K = 100 loop: accepted edits per loop cannot be measured")
    by_n = {n: [v["accepted"] for v in use.values() if v["n_val"] == n] for n in N_LEVELS}
    empty = [n for n, v in by_n.items() if not v]
    if empty:
        raise SystemExit(f"no done F1 K = 100 loop at n = {', '.join(f'{n:,}' for n in empty)}: the n-balanced mean of "
                         "accepted edits per loop cannot be measured")
    nb, pooled = nbal_mean(list(by_n.values())), sum(xs) / len(xs)
    ci = nbal_boot_ci(list(by_n.values()))
    return {"loops": len(xs), "nbal": nb, "pooled": pooled, "min": min(xs), "max": max(xs), "ci": ci,
            "A": {"nbal": F1_GRID_LOOPS * nb, "lo": F1_GRID_LOOPS * ci[0], "hi": F1_GRID_LOOPS * ci[1],
                  "pooled": F1_GRID_LOOPS * pooled},
            "by_n": {n: (sum(v) / len(v), len(v)) for n, v in by_n.items()},
            "blocked": sum(v["blocked"] for v in use.values()),
            "blocked_would_accept": sum(v["blocked_would_accept"] for v in use.values()),
            "excluded": sorted(k for k, v in acc.items() if not v["f1_k100"]),
            "path_ok": sum(1 for v in use.values() if v["path_ok"]),
            "loop_json_ok": sum(1 for v in use.values() if v["loop_json_ok"])}


def gate_counts(A: float) -> dict[str, list[tuple[str, float, int]]]:
    """The scenario's units of each replaced item, as (part, count, the item's reading whose per-unit cost it takes:
    LOW or HIGH). Occam: the exploratory subsample's reproductions (every B of it, the main set's B = 0 and 32 included)
    at the HIGH reading, since the Occam projection may deploy any of them and so needs their T rows; the main set's
    other reproductions at the LOW reading (validation rows only)."""
    main_edits = OCCAM_MAIN["share"] * A
    sub = min(OCCAM_SUB["edits"], main_edits)  # the subsample is part of the main set's edits
    return {
        "m2-gate-occam-reproductions": [
            (f"main: B ∈ {{0, 32}}, k = 3, half the accepted edits, less the {OCCAM_SUB['edits']}-edit subsample",
             (main_edits - sub) * len(OCCAM_MAIN["B"]) * OCCAM_MAIN["k"], LOW),
            (f"subsample: B ∈ {{0, 16, 32, 64}}, k = 3, {OCCAM_SUB['edits']} edits (B = 16 and 64 and the projection "
             "exploratory)", sub * len(OCCAM_SUB["B"]) * OCCAM_SUB["k"], HIGH)],
        "m2-gate-fresh-seed": [("every accepted edit and starter, k = 3", A + GATE_STARTERS, LOW)],
        "m2-gate-train-cv": [("every accepted edit and starter, one container", A + GATE_STARTERS, LOW)],
        "m2-power-topup-draws": [],
    }


def gate_item_hours(row: cm.Row, parts: list[tuple[str, float, int]]) -> float:
    """Slot-hours of an item at the scenario's counts, each part at the per-unit seconds project_all costed the
    item's reading with (the row's ``per_unit_low`` or ``per_unit_high``)."""
    return sum(n * (row.per_unit_low, row.per_unit_high)[end] for _, n, end in parts) / 3600


def gate_m2(rows: list[cm.Row], counts: dict[str, list]) -> dict:
    """M2 under the gate-design scenario: the replaced items' hours (one value each), every other M2 item's (low, high) as the
    projection has it, and the total (low, high)."""
    m2 = [r for r in rows if r.window == "M2"]
    ids = Counter(r.id for r in m2)
    bad = [i for i in counts if ids.get(i) != 1]
    if bad:
        raise SystemExit(f"gate-design scenario: M2 rows for {', '.join(bad)} missing or repeated")
    items = {i: gate_item_hours(next(r for r in m2 if r.id == i), counts[i]) for i in counts}
    others = tuple(sum((r.hours_low, r.hours_high)[e] for r in m2 if r.id not in counts) for e in (0, 1))
    fixed = sum(items.values())
    return {"items": items, "others": others, "total": (others[0] + fixed, others[1] + fixed)}


def gate_row_key(rk: str, machine: str) -> tuple[str, str]:
    """g.rows' key of the luna-pilot projection under a rule, on the N100 or at a reading of the 285H's ratios."""
    return f"{LUNA}/{rk}", ("N100" if machine == "N100" else f"285H ({machine} ratios, 3 at once)")


def per_unit_check(rows: list[cm.Row]) -> float:
    """Largest relative deviation, over the replaced items whose per-unit seconds the scenario reuses (all but the power
    top-up, set to 0) and both readings, of count x per-unit seconds / 3600 from the row's hours: 0 when the per-unit
    fields are what project_all multiplied its counts by."""
    dev = 0.0
    for r in rows:
        if r.window == "M2" and r.id in GATE_ITEMS and r.id != "m2-power-topup-draws":
            for c, pu, h in ((r.count_low, r.per_unit_low, r.hours_low), (r.count_high, r.per_unit_high, r.hours_high)):
                if h:
                    dev = max(dev, abs(c * pu / 3600 - h) / h)
                elif c * pu:
                    dev = max(dev, float("inf"))
    return dev


def gate_design(pilot: LoopRun, rows: dict) -> dict:
    """The gate-design scenario's M2 for each A reading, rule and machine reading (the N100's seconds, the 285H's at the median
    ratios and at the quartiles), from the luna-pilot projection's rows."""
    acc = accepted_edits(pilot)
    s = accepted_summary(acc)
    m2, dev = {}, 0.0
    for ak, _ in A_READINGS:
        counts = gate_counts(s["A"][ak])
        for rk, _ in F1_RULES:
            for machine in ("N100",) + READINGS:
                rr = rows[gate_row_key(rk, machine)]
                m2[(ak, rk, machine)] = gate_m2(rr, counts)
                dev = max(dev, per_unit_check(rr))
    return {"acc": acc, "summary": s, "counts": {ak: gate_counts(s["A"][ak]) for ak, _ in A_READINGS}, "m2": m2,
            "per_unit_dev": dev}


VMIX_ITEMS = ("m2-gate-occam-reproductions", "m2-gate-fresh-seed")  # LOW readings that predict V rows at n = 200


def vmix_sensitivity(inp: cm.Inputs, models: dict, ctx: cm.Ctx, gate: dict) -> dict:
    """Sensitivity (N100, F1 full stream, A at its n-balanced mean): the LOW readings of the Occam and fresh-seed items predict the
    n = 200 validation set (200 rows per run); at the F1 grid's n mix a run predicts the mean of the three V sizes. The
    items' low row counts are scaled to that mean and project_all is rerun (nothing else changed); returns the
    scenario's M2 total with those per-unit seconds and its change."""
    v = sum(N_LEVELS) / len(N_LEVELS)
    items = [{**it, "predict_rows_per_unit_low": it["predict_rows_per_unit_low"] * v / N_LEVELS[0]}
             if it["id"] in VMIX_ITEMS else it for it in inp.items]
    saved = cp.ITEMS  # project_all sets compute_projection's module-level ITEMS; put the unmodified list back
    try:
        rows = cm.project_all(replace(inp, items=items), models, ctx, primary=LUNA, f1_rule="all")
    finally:
        cp.ITEMS = saved
    base = gate["m2"][("nbal", "full", "N100")]
    new = gate_m2(rows, gate["counts"]["nbal"])
    return {"v_rows": v, "items": {i: new["items"][i] - base["items"][i] for i in VMIX_ITEMS},
            "total": new["total"], "delta": new["total"][0] - base["total"][0]}


def gate_scenario(g, parts, rk: str, ak: str = "nbal") -> dict:
    """A machine scenario's M2 under the gate-design scenario (scenario_core), with rho = its 285H time over its N100
    time at each reading of the plan and of the ratios (6 and 8 slots: times the 6- or 8-at-once slowdown)."""
    gm = g.gate["m2"]
    need = gm[(ak, rk, "N100")]["total"]

    def sparts(rd: str, e: int) -> list[tuple[int, float]]:
        r = gm[(ak, rk, rd)]["total"][e] / need[e]
        out = []
        for p in parts:
            m, s, s6, f = part(p)
            out.append((s, 1.0 if m == "N100" else r * slowdown(g, s, rd, s6, f)))
        return out
    return scenario_core(need, sparts, window_hours("M2"), g.util)


def split_scenario(g, rk: str, slots: int, ak: str = "nbal", s6: str | None = None) -> dict:
    """The split variant: the N100's 3 slots run the fresh-seed and training-CV replays (N100 seconds), the 285H's
    ``slots`` run every other M2 item (285H seconds; 6 and 8 slots times the 6- or 8-at-once slowdown, 6 at Run A's
    reading ``s6``). Each machine's multiple is its own work over its own capacity in the window (low, high readings;
    the 285H's IQR ends as in scenario_core)."""
    gm = g.gate["m2"]
    hrs = window_hours("M2")
    n100 = sum(gm[(ak, rk, "N100")]["items"][i] for i in SPLIT_N100)
    rest_n = tuple(gm[(ak, rk, "N100")]["total"][e] - n100 for e in (0, 1))

    def rest_h(rd: str, e: int) -> float:  # 285H slot-hours of the 285H's share, 3 at once
        t = gm[(ak, rk, rd)]
        return t["total"][e] - sum(t["items"][i] for i in SPLIT_N100)

    def sparts(rd: str, e: int) -> list[tuple[int, float]]:
        return [(slots, rest_h(rd, e) / rest_n[e] * slowdown(g, slots, rd, s6))]
    h = scenario_core(rest_n, sparts, hrs, g.util)
    cap_n = capacity_eq([(cm.WORKERS, 1.0)], hrs)
    return {"n100_hours": n100, "n100_capacity": cap_n, "n100_multiple": multiple(n100, cap_n),
            "n100_multiple_util": multiple(n100, cap_n) / g.util,
            "h285_needed": rest_n, "h285_hours": tuple(rest_h("median", e) * slowdown(g, slots, "median", s6)
                                                       for e in (0, 1)),
            "h285": h}


# ------------------------------------------------------------------------------------- quiet attempts (section 12)
# Exploratory (decisions.md, 2026-10-12 (evening), item 2): luna re-estimated from the attempts a contention record
# classes as quiet (analysis/contention_rules.py) and the projection rerun with each set's model. Only with --contention.
CONTENTION_SETS = (("covered", "in the record (any exposure)"), ("quiet", "quiet: no overlap"),
                   ("not_busy", "not busy: share below 0.5 (sensitivity)"))
CONTENTION_MODELS = {"covered": "luna-covered", "quiet": "luna-quiet", "not_busy": "luna-not-busy"}
SET_CLASSES = {"covered": cr.CLASSES, **cr.READING_CLASSES}


def contention_class(u: dict, cls: dict) -> str:
    """An attempt's exposure class in the record (contention_rules.classes), or "uncovered" when the record has no
    row for it (committed after the record's coverage ended)."""
    return cls.get((u["loop_id"], int(u["a"])), "uncovered")


def contention_sets(units: list[dict], cls: dict) -> dict[str, list[dict]]:
    """luna's attempts in each set, in their order: every attempt the record covers (any class), the quiet ones, and
    the not-busy ones (quiet, or some overlap with a share below 0.5)."""
    return {key: [u for u in units if contention_class(u, cls) in SET_CLASSES[key]] for key, _ in CONTENTION_SETS}


def set_metrics(us: list[dict]) -> dict:
    """Section 1's per-attempt and per-loop figures of a set of attempts: failures (Wilson 95%), predict time-outs,
    attempts per K = 100 loop (100 / (1 - failure rate), at most 150), mean slot-seconds per attempt (the records'
    cpu_seconds) with the loop-resampled 95% interval, and slot-hours per loop (attempts x slot-seconds)."""
    n = len(us)
    if not n:
        return {"attempts": 0, "loops": 0}
    k = sum(1 for u in us if u["status"] != "valid")
    a, _, capped = cm.attempts_per_loop(100, k / n)
    per = cm.mean(u["total"] for u in us)
    return {"attempts": n, "loops": len({u["loop_id"] for u in us}), "failed": k, "fail": k / n,
            "wilson": cm.wilson(k, n), "predict_timeouts": sum(1 for u in us if u["predict_timeout"]),
            "attempts_per_loop": a, "capped": capped, "slot_s": per, "slot_s_ci": cluster_ci(us),
            "slot_h_per_loop": a * per / 3600}


def contention_projection(inp: cm.Inputs, models: dict, ctx: cm.Ctx, ratios: dict, sets: dict[str, list[dict]]):
    """The projection rerun with luna's model built from each non-empty set (``loop_model``): (the sets' models,
    N100 totals per (set, rule), 285H totals at 3 at once per (set, rule, reading), the F1 grid loop's slot-seconds
    per attempt per (set, rule))."""
    ms = dict(models)
    for key, us in sets.items():
        if us:
            ms[CONTENTION_MODELS[key]] = loop_model(CONTENTION_MODELS[key], us)
    p = Projector(inp, ms, ctx)
    N, H, per = {}, {}, {}
    for key, us in sets.items():
        if not us:
            continue
        m = CONTENTION_MODELS[key]
        for rk, rule in F1_RULES:
            N[(key, rk)] = p.totals(m, rule)
            per[(key, rk)] = p.per_attempt_grid(m, rule)
            for rd in READINGS:
                H[(key, rk, rd)] = p.totals(m, rule, ratios[rd])
    return {k: ms[CONTENTION_MODELS[k]] for k, us in sets.items() if us}, N, H, per


def contention_scenario(g, key: str, parts, rk: str, window: str) -> dict:
    """``scenario`` with luna's model built from a set of section 12: rho is that projection's 285H time over its N100
    time at each reading and end (6 and 8 slots: times their slowdown), the utilisation the base's."""
    c = g.contention
    need = c["N"][(key, rk)][window]

    def sparts(rd: str, e: int) -> list[tuple[int, float]]:
        r = c["H"][(key, rk, rd)][window][e] / need[e] if need[e] else 1.0
        out = []
        for p in parts:
            m, s, s6, f = part(p)
            out.append((s, 1.0 if m == "N100" else r * slowdown(g, s, rd, s6, f)))
        return out
    return scenario_core(need, sparts, window_hours(window), g.util)


def contention_analysis(g: G1, path: Path, files: Files) -> dict:
    """Section 12's numbers: the record (its SHA256 among the inputs), luna's attempts by exposure class, each set's
    per-attempt and per-loop figures, and the projection rerun with each set's model."""
    path = Path(path)
    label = cr.rel(path)
    try:
        rec = cr.read_record(path, files.read(label, path))
    except (cr.SelectionError, OSError) as e:
        raise SystemExit(f"--contention: {e}") from None
    if rec.meta.get("pilot_run") not in (None, PILOT_RUN):
        raise SystemExit(f"--contention: {label} is a record of {rec.meta['pilot_run']}, not {PILOT_RUN}")
    cls = cr.classes(rec.rows)
    keys = {(u["loop_id"], int(u["a"])) for u in g.lu}
    if not keys & set(cls):
        raise SystemExit(f"--contention: no attempt of {label} is among {PILOT_RUN}'s committed attempts")
    by_class = Counter(contention_class(u, cls) for u in g.lu)
    sets = contention_sets(g.lu, cls)
    models, N, H, per = contention_projection(g.inp, g.models, g.ctx, g.ratios, sets)
    zero = cr.zero_exposure_keys(rec.rows)
    metrics = {"base": set_metrics(g.lu), **{k: set_metrics(v) for k, v in sets.items()},
               "busy": set_metrics([u for u in g.lu if contention_class(u, cls) == "busy"])}
    for n in N_LEVELS:
        metrics[f"quiet n{n}"] = set_metrics([u for u in sets["quiet"] if u["n_val"] == n])
    return {"record": {"path": label, "sha256": rec.sha256, **rec.meta},
            "classes": {k: by_class.get(k, 0) for k in cr.CLASSES + ("uncovered",)},
            "zero_exposure": sum(1 for u in sets["quiet"] if (u["loop_id"], int(u["a"])) in zero),
            "record_rows": len(rec.rows), "record_rows_not_in_pilot": len(set(cls) - keys),
            "uncovered_loops": sorted({u["loop_id"] for u in g.lu if contention_class(u, cls) == "uncovered"}),
            "metrics": metrics, "models": models, "N": N, "H": H, "per_attempt_grid": per}


# ------------------------------------------------------------------------------------------------------------ render
fmt, table = cm.fmt, cm.table


def rng2(a: float, b: float, d: int = 2) -> str:
    x, y = cm.fmt(a, d), cm.fmt(b, d)
    return x if x == y else f"{x}-{y}"


def comp_row(label: str, us: list[dict], in_loop: bool = True) -> list:
    """compute_measured's table 1 row (means with medians in brackets), with loops and the loop-resampled interval."""
    ci = cm.boot_ci([u["total"] for u in us])
    cc = cluster_ci(us) if in_loop else (float("nan"), float("nan"))
    mm = lambda k: f"{cm.mean(u[k] for u in us):.1f} ({cm.median(u[k] for u in us):.1f})"  # noqa: E731
    return [label, f"{len(us):,}", len({u['loop_id'] for u in us}) if in_loop else "—", mm("train"), mm("predict"),
            f"{cm.mean(u['cv'] for u in us):.1f}", f"{cm.mean(u['score'] for u in us):.2f}",
            f"{cm.mean(u['purity'] for u in us):.1f} ({sum(u['purity_checked'] for u in us)} checked)", mm("total"),
            f"{ci[0]:.0f}-{ci[1]:.0f}", "—" if cc[0] != cc[0] else f"{cc[0]:.0f}-{cc[1]:.0f}"]


def render(g: G1, run_id: str) -> str:
    P, V = g.models[LUNA], g.models[PRIMARY]
    ctx = g.ctx
    st = state_counts(g.pilot)
    U = g.util
    L = [f"# G1 compute plan: {run_id}", "",
         "Generated by `analysis/compute_g1.py` from the M1 records and the 285H calibration; do not edit by hand. "
         "Needed work is in N100 slot-hours (hours of one of the N100's 3 single-threaded worker slots), as in "
         f"`{MEASURED_RUN}`; a scenario's capacity is in N100-equivalent slot-hours. Low and high are the range of the "
         "plan's readings (as in compute_measured), not bounds and not a forecast. Numbers and what they assume only; no "
         "option is proposed here.", "",
         f"**Pilot status in these records:** `{PILOT_RUN}` has {st['configured']} configured loops: {st['done']} done, "
         f"{st['in progress']} in progress, {st['not started']} not started; {len(g.lu):,} committed attempts are used "
         f"(every one, from done and running loops alike)"
         + (f"; {g.pilot.skipped} partial last line(s) of files being written were skipped" if g.pilot.skipped else "")
         + ". " + ("Stage 2 is still running, so this is a draft: attempts from running loops are early ones, which cost "
                   "less than late ones (section 1)." if st["in progress"] or st["not started"] else ""), ""]
    # ---- headline
    L += ["## Headline: needed over available, by machine scenario and scoring rule", "",
          f"Multiples of each window's capacity (M2 Oct 19-Nov 1, {window_hours('M2') / 24:.0f} days; M3 Nov 2-10, "
          f"{window_hours('M3') / 24:.0f} days), luna as measured in its own pilot loops, the 285H's time at the "
          f"calibration's median ratios; 'at {U:.0%}' divides by the N100's measured utilisation (section 6). Below 1 the "
          "window's work fits.", ""]
    rws = []
    for name, parts in ALL_SCENARIOS:
        for rk, _ in F1_RULES:
            s2, s3 = scenario(g, parts, rk, "M2"), scenario(g, parts, rk, "M3")
            rws.append([name, RULE_LABEL[rk], rng2(*s2["multiple"]), rng2(*s2["multiple_util"]), rng2(*s3["multiple"]),
                        rng2(*s3["multiple_util"]), rng2(*s2["days_util"], d=0), rng2(*s3["days_util"], d=0)])
    L += table(["scenario", "scoring", "M2 multiple at 100%", f"M2 at {U:.0%}", "M3 multiple at 100%", f"M3 at {U:.0%}",
                f"M2 wall days at {U:.0%}", f"M3 wall days at {U:.0%}"], rws, "---|---|---:|---:|---:|---:|---:|---:")
    full_att = cm.per_attempt(P.units, ("all",), ctx)
    v_att = cm.per_attempt(V.units, ("all",), ctx)
    a_l, _, _ = cm.attempts_per_loop(100, P.fail)
    a_v, _, _ = cm.attempts_per_loop(100, V.fail)
    clo, chi = cluster_ci(g.lu)
    lf = {(m, s, rk): flight(g, m, s, rk, "median")[0] for m, s in MACHINE_CONFIGS for rk, _ in F1_RULES}
    lf6 = {(k, rk): flight(g, "285H", SLOTS_6, rk, "median", s6=k)[0] for k, _ in S6_READINGS for rk, _ in F1_RULES}
    L += ["",
          f"- **luna in its own loops** costs {full_att:.0f} slot-s per attempt on the full stream (95% {clo:.0f}-{chi:.0f}, "
          f"loops resampled) against the diagnostic's {v_att:.0f} (v8s), and fails {P.fail_kn[0]}/{P.fail_kn[1]} = "
          f"{P.fail:.3f} against {V.fail:.2f}; a K = 100 loop takes {a_l:.1f} attempts and {a_l * full_att / 3600:.2f} "
          f"slot-h (v8s: {a_v:.1f} and {a_v * v_att / 3600:.2f}).",
          f"- **On the N100 alone** M2 needs {cm.lohi(g.N[(LUNA, 'full', 0)]['M2'])} slot-h under F1's full stream and "
          f"{cm.lohi(g.N[(LUNA, 'prefix', 0)]['M2'])} under prefix scoring, against {cm.capacity('M2'):,.0f}; M3 "
          f"{cm.lohi(g.N[(LUNA, 'full', 0)]['M3'])} and {cm.lohi(g.N[(LUNA, 'prefix', 0)]['M3'])} against "
          f"{cm.capacity('M3'):,.0f}.",
          h285_headline(g),
          soak_headline(g),
          f"- **Loops in flight** to keep the slots busy (luna's {g.latency['mean']:.0f} s API wait per attempt, section 5): "
          f"N100 3 slots {lf[('N100', 3, 'full')]:.1f} (full) / {lf[('N100', 3, 'prefix')]:.1f} (prefix); 285H 3 slots "
          f"{lf[('285H', 3, 'full')]:.1f} / {lf[('285H', 3, 'prefix')]:.1f}; 285H 6 slots "
          f"{lf6[('steps', 'full')]:.1f} / {lf6[('steps', 'prefix')]:.1f} (6/3 median over the steps; "
          f"{lf6[('heavy', 'full')]:.1f} / {lf6[('heavy', 'prefix')]:.1f} at the heaviest step); 285H 8 slots "
          f"{lf[('285H', SLOTS_8, 'full')]:.1f} / {lf[('285H', SLOTS_8, 'prefix')]:.1f}. The pilot config runs "
          f"{g.pilot.config.get('loops_in_flight')}.",
          gate_headline(g),
          "- The IQR ends of the ratios, every capacity and the descoping steps are in sections 2-4; what the numbers rest "
          "on is in sections 9-10.", ""]
    L += section1(g) + section2(g) + section3(g) + section4(g) + section5(g) + section6(g)
    L += ["## 7. Checks", ""] + [f"- {c['what']}: " + ("identical" if c["identical"] else "DIFFERS") +
                                  (f" ({c['diff']})" if c.get("diff") else "") + "." for c in g.checks] + [""]
    L += ["## 8. Inconsistencies and notes from the records", ""] + [f"- {x}" for x in inconsistencies(g)] + [""]
    L += ["## 9. Assumptions", ""] + [f"- {x}" for x in assumptions(g)] + [""]
    L += ["## 10. What this does not show", ""] + [f"- {x}" for x in limits(g)] + [""]
    L += section11(g)
    L += contention_section(g)
    return LF.join(L).rstrip(LF) + LF


def h285_headline(g: G1) -> str:
    """The headline's 285H bullet: its 3-at-once time over the N100's for M2's work, the M2 capacity of 3, 6 (both of
    Run A's readings) and 8 slots, and the memory clause."""
    s3m = [scenario(g, SCENARIOS[i][1], "full", "M2") for i in (1, 2)]
    s6m = {k: scenario(g, parts, "full", "M2") for (k, _), (_, parts) in zip(S6_READINGS, SCENARIOS_6_ALONE)}
    rh3 = g.H[("full", "median", 0)]["M2"][0] / g.N[(LUNA, "full", 0)]["M2"][0]
    six = g.slow6
    h = six["heavy"]
    why = (", the lowest of the steps, as its container overhead slowed less than its compute: section 3"
           if h["lowest"] and h.get("overhead") is not None and h.get("inner") is not None and h["overhead"] < h["inner"]
           else "")
    return (f"- **The 285H** takes {rh3:.3f} of the N100's time for M2's work (full stream, median ratios, 3 at once; "
            "section 3), so 3 of its slots hold "
            f"{s3m[0]['capacity'][0]:,.0f} N100-equivalent slot-h in M2. At 6 at once (Run A) each container ran "
            f"{six['steps']['median']:.2f}x slower than at 3 (the median over the timing suite's steps; "
            f"{h['median']:.2f}x at its heaviest step{why}), so 6 slots hold {s6m['steps']['capacity'][0]:,.0f} "
            f"({s6m['heavy']['capacity'][0]:,.0f} at the heaviest step's ratio; neither reading is chosen here). "
            "At 8 at once each container ran "
            f"{g.cal['slow8']['median']:.2f}x slower than at 3, so 8 slots hold {s3m[1]['capacity'][0]:,.0f}. "
            + memory_short(g.memory))


def gate_headline(g: G1) -> str:
    s = g.gate["summary"]
    gm = g.gate["m2"]
    sc = [gate_scenario(g, SCENARIOS[i][1], "full") for i in (0, 1, 2)]
    sp = [split_scenario(g, "full", k) for k in (3, SLOTS_8)]
    g6 = {k: gate_scenario(g, parts, "full") for (k, _), (_, parts) in zip(S6_READINGS, SCENARIOS_6_ALONE)}
    sp6 = {k: split_scenario(g, "full", SLOTS_6, s6=k) for k, _ in S6_READINGS}
    return (f"- **A gate-design scenario** (section 11; Occam's scope as the researcher decided it on 2026-10-11, fresh-seed "
            "replay and training CV on every accepted edit as Claude proposed them, not decided): the "
            f"{s['loops']} done loops (the earliest finishers) kept {s['nbal']:.1f} accepted edits per K = 100 loop, "
            f"n-balanced (95% {s['ci'][0]:.1f}-{s['ci'][1]:.1f}, loops resampled within n; pooled {s['pooled']:.1f}), under "
            f"the pilot's 80% predict-headroom rule, so A = {fmt(s['A']['nbal'])} accepted F1 edits in the grid "
            f"({fmt(s['A']['lo'])}-{fmt(s['A']['hi'])}); M2 then needs {cm.lohi(gm[('nbal', 'full', 'N100')]['total'])} "
            f"N100 slot-h on the full stream ({cm.lohi(gm[('nbal', 'prefix', 'N100')]['total'])} with prefix scoring), "
            f"multiples {rng2(*sc[0]['multiple'])} on the N100, {rng2(*sc[1]['multiple'])} on the 285H with 3 slots, "
            f"{rng2(*g6['steps']['multiple'])} with 6 (6/3 median over the steps; {rng2(*g6['heavy']['multiple'])} at the "
            f"heaviest step) and "
            f"{rng2(*sc[2]['multiple'])} with 8 (full stream, 100%). With the fresh-seed and training-CV replays on the "
            f"N100 and the rest on the 285H: the N100 {sp[0]['n100_multiple']:.2f}, the 285H "
            f"{rng2(*sp[0]['h285']['multiple'])} (3 slots), {rng2(*sp6['steps']['h285']['multiple'])} or "
            f"{rng2(*sp6['heavy']['h285']['multiple'])} (6 slots, 6/3 median over the steps or heaviest step) or "
            f"{rng2(*sp[1]['h285']['multiple'])} (8 slots).")


def soak_headline(g: G1) -> str:
    R = g.soak["readings"]
    h, f = R["headline"], R["first"]
    m = {(k, rd): scenario(g, with_soak(parts, R[rd]["factor"] if rd else 1.0), "full", "M2")["multiple"]
         for (k, _), (_, parts) in zip(S6_READINGS, SCENARIOS_6_ALONE) for rd in (None, "headline", "first")}
    return (f"- **Run B** (`{SOAK_RUN}`: the 285H at 6 at once for 2 hours on one fixed LightGBM; sensitivity readings "
            f"only, section 4): its predict calls in the last hour took {h['factor']:.3f}x as long as in the first 10 "
            f"minutes (the whole call; {h['inner']:.3f} inside the container) and, exploratory, {f['factor']:.3f}x as "
            f"long as in the workers' first two passes ({f['inner']:.3f}). With every 6-slot component times these, "
            f"M2's 285H-alone 6-slot multiple on the full stream goes from {rng2(*m[('steps', None)])} to "
            f"{rng2(*m[('steps', 'headline')])} or {rng2(*m[('steps', 'first')])} (6/3 median over the steps), and from "
            f"{rng2(*m[('heavy', None)])} to {rng2(*m[('heavy', 'headline')])} or {rng2(*m[('heavy', 'first')])} "
            "(heaviest step).")


def by_rule(cells: list[str]) -> str:
    """One cell per F1 rule (full, prefix), or one cell when they agree."""
    return cells[0] if len(set(cells)) == 1 else f"{cells[0]} (full); {cells[1]} (prefix)"


def a_cell(s: dict, ak: str, lab: str) -> str:
    return f"{lab}: {fmt(s['A'][ak])}"


def section11(g: G1) -> list[str]:
    G = g.gate
    s = G["summary"]
    U = g.util
    byid = {it["id"]: it for it in g.inp.items}
    rows_n = {r.id: r for r in g.rows[gate_row_key("full", "N100")] if r.window == "M2"}
    proj_rows = {rk: {r.id: r for r in g.rows[gate_row_key(rk, "N100")] if r.window == "M2"} for rk, _ in F1_RULES}
    fs = cp.RULES["m2-gate-fresh-seed"]
    oc = byid["m2-gate-occam-reproductions"]
    fe = byid["m2-gate-fresh-seed"]
    cvi = byid["m2-gate-train-cv"]
    n0 = N_LEVELS[0]
    sub = OCCAM_SUB["edits"]
    n_sub = sub * len(OCCAM_SUB["B"]) * OCCAM_SUB["k"]
    L = ["## 11. A gate-design scenario", "",
         "A scenario for costing, not the G1 gate design. **Occam's scope** is the researcher's decision of 2026-10-11 "
         "(decisions.md, 2026-10-11 (night), item 3; PLAN §8.3): B ∈ {0, 32}, k = 3, on a random half of the "
         "greedy-accepted F1 edits (stratified by instance and n); B ∈ {16, 64} and the Occam projection on about "
         f"{sub:,} of those edits, exploratory. **Fresh-seed replay and training 5-fold CV on every accepted F1 edit**, "
         "scored on the validation rows, with each parent's results reused (cached), are Claude's proposal (same entry, "
         "item 4; not decided), as are the score-only gates and the LLM judge on every accepted edit (no CPU). k = 3 and "
         "5 folds come from PLAN §8.2 (and k = 3 for Occam from §8.3); the CV layout (one container) from "
         "compute_measured's low reading (the configs' cv_layout), the replay's containers from compute_projection's "
         f"rules, and its rows (n = {n0:,}'s validation rows) from compute_items.json's low reading. **The power top-up** "
         "is set to 0 here as a placeholder; the proposal is: as G1's power estimate says. Four M2 items are replaced "
         "(the Occam reproductions, fresh-seed replay, training CV and the power top-up; the score-only and judge item "
         "stays at its 0). Every other item keeps the luna-pilot projection's row (section 2) with its own low and high "
         "readings, so a total's low-high comes from those items alone; M3 is not part of this scenario.", "",
         "### Accepted edits per K = 100 loop", "",
         f"The done loops of `{PILOT_RUN}` (F1, K = 100): committed attempts (index 0, the cached starter, left out) "
         "whose logged `accepted` flag is set, i.e. the edits on the incumbent path. **These are the edits the loops "
         "actually accepted under the pilot's 80% predict-headroom rule** (a valid proposal whose predict used more than "
         "80% of its limit is not accepted; its record has `accept_blocked` = `predict_headroom`), so A assumes the grid "
         "keeps that rule. **The done loops are the earliest finishers** of the pilot's loops, not a random sample of "
         f"them. A here is the F1 grid's accepted edits: {F1_GRID_LOOPS} loops (12 instances x 3 n x 10 draws) x the "
         "n-balanced mean per loop (each n's mean weighted 1/3, the F1 grid's mix), with its bootstrap 95% interval "
         f"(loops resampled within each n, then n-balanced; {BOOT_REPS:,} replicates, seed {BOOT_SEED}) and the pooled "
         "mean over all done loops as a sensitivity.", ""]
    use = {k: v for k, v in G["acc"].items() if v["f1_k100"]}
    L += table(["loop", "n", "attempts", "accepted", "over the headroom (`accept_blocked`)",
                "of them greedy would-accepts (kept from acceptance)"],
               [[k, fmt(v["n_val"]), v["attempts"], v["accepted"], v["blocked"], v["blocked_would_accept"]]
                for k, v in use.items()], "---|---:|---:|---:|---:|---:")
    L += [""] + table(["done loops", "accepted per loop: n-balanced mean", "95% CI (loops resampled within n)",
                       "pooled mean (sensitivity)", f"A = {F1_GRID_LOOPS} x n-balanced mean", "A at the 95% CI's ends",
                       "A at the pooled mean", "over the headroom (of them greedy would-accepts)"],
                      [[s["loops"], f"{s['nbal']:.1f}", f"{s['ci'][0]:.1f}-{s['ci'][1]:.1f}", f"{s['pooled']:.1f}",
                        fmt(s["A"]["nbal"]), f"{fmt(s['A']['lo'])}-{fmt(s['A']['hi'])}", fmt(s["A"]["pooled"]),
                        f"{s['blocked']} ({s['blocked_would_accept']})"]])
    L += ["", "By n (the done loops are mostly the n = 2,000 probes; the F1 grid is a third at each n): "
          + ", ".join(f"n = {n:,} {fmt(m, 1)} ({k} loop{'s' if k != 1 else ''})" for n, (m, k) in s["by_n"].items())
          + f". The fewest and most accepted edits in a done loop are {s['min']} and {s['max']} (a fact about these "
          "loops; no range below uses them). In the done loops "
          f"{s['blocked']} valid proposals went over the 80% headroom; the greedy rule would have accepted "
          f"{s['blocked_would_accept']} of them, the edits the rule kept from acceptance (against the incumbent of the "
          "time; had they been accepted, later attempts would have had other parents). The incumbent path is consistent "
          f"in {s['path_ok']} of {s['loops']} loops (each attempt's `parent_attempt` is the incumbent before it, its `incumbent_after` the attempt when accepted and the parent "
          f"otherwise); loop.json's `accepted` count and `final_incumbent` agree in {s['loop_json_ok']} of {s['loops']}."
          + (f" Done loops not F1 at K = 100, left out: {', '.join(s['excluded'])}." if s["excluded"] else ""), ""]
    # the replaced items
    L += ["### The replaced items (N100 slot-hours)", "",
          "Each part is costed at the per-unit seconds project_all gives the item's low or high reading (its rows' per-unit "
          "fields, luna-pilot model), with only the count changed. **Occam:** the Occam projection (\"deploy the best "
          f"reproduction\", PLAN §8.2) on the ~{sub:,}-edit subsample may pick any of that subsample's reproductions, so "
          f"all of them, {sub:,} edits x 4 B values (0, 16, 32, 64) x k = 3 = {n_sub:,}, are costed at the item's high "
          "reading (T rows); the main set's other reproductions (0.5 x A x 2 B values x 3, less the subsample's "
          f"{sub:,} x 2 x 3 = {sub * len(OCCAM_MAIN['B']) * OCCAM_MAIN['k']:,} counted there) at its low reading "
          "(validation rows only). "
          "Counts and hours at A's n-balanced mean, with A at its 95% interval's ends in brackets; the last column is "
          "the item in the luna-pilot projection (section 2, both rules).", ""]
    what = {
        ("m2-gate-occam-reproductions", 0): f"low: n = {n0:,}'s validation rows ({oc['predict_rows_per_unit_low']:,} per "
                                            "run), no purity",
        ("m2-gate-occam-reproductions", 1): f"high: {oc['predict_rows_per_unit_high']:,} rows per run (T rows, for the "
                                            "projection), no purity",
        ("m2-gate-fresh-seed", 0): f"low: {fs['fits'][0]} fits, {fs['containers'][0] // 2} train + {fs['containers'][0] // 2} "
                                   f"predict containers, n = {n0:,}'s validation rows "
                                   f"({fe['predict_rows_per_unit_low'] // fs['fits'][0]:,} per run, "
                                   f"{fe['predict_rows_per_unit_low']:,} per edit)",
        ("m2-gate-train-cv", 0): f"low: one-container CV on the training rows ({cvi['fits_per_unit']} fits on 2,400 rows, "
                                 f"{cvi['predict_rows_per_unit_low']:,} out-of-fold rows)"}
    rws, tot = [], {ak: 0.0 for ak, _ in A_READINGS}
    for iid in GATE_ITEMS:
        r = rows_n[iid]
        pr = by_rule([cm.lohi((p[iid].hours_low, p[iid].hours_high), 1) for p in proj_rows.values()])
        parts = G["counts"]["nbal"][iid]
        if not parts:
            rws.append([iid, "none (placeholder: power top-up draws 0)", "0", "—", "—", "0.0", pr])
            continue
        for j, (lab, n, end) in enumerate(parts):
            cnt = {ak: G["counts"][ak][iid][j][1] for ak, _ in A_READINGS}
            h = {ak: gate_item_hours(r, [G["counts"][ak][iid][j]]) for ak, _ in A_READINGS}
            for ak in tot:
                tot[ak] += h[ak]
            pu = (r.per_unit_low, r.per_unit_high)[end]
            vary = cnt["lo"] != cnt["hi"]
            rws.append([iid if j == 0 else "", lab, fmt(cnt["nbal"]) + (f" ({fmt(cnt['lo'])}-{fmt(cnt['hi'])})" if vary else ""),
                        what[(iid, end)], f"{pu:.1f}",
                        fmt(h["nbal"], 1) + (f" ({fmt(h['lo'], 1)}-{fmt(h['hi'], 1)})" if vary else ""),
                        pr if j == 0 else ""])
    sj = proj_rows["full"]["m2-gates-score-only-and-judge"]
    rws.append(["m2-gates-score-only-and-judge", "every accepted edit (unchanged item)", "—", "no CPU (its API calls are "
                "not costed here)", "—", "0.0", cm.lohi((sj.hours_low, sj.hours_high), 1)])
    rws.append(["**the gate items**", "", "", "", "", f"{fmt(tot['nbal'], 1)} ({fmt(tot['lo'], 1)}-{fmt(tot['hi'], 1)})",
                by_rule([cm.lohi(tuple(sum((p[i].hours_low, p[i].hours_high)[e] for i in GATE_ITEMS) for e in (0, 1)), 1)
                         for p in proj_rows.values()])])
    L += table(["item", "part", "count", "per-unit costing (the item's reading)", "N100 s per unit", "slot-h",
                "luna-pilot projection, slot-h"], rws, "---|---|---:|---|---:|---:|---:")
    vm = G["vmix"]
    L += ["", f"Check: count x per-unit seconds / 3600 reproduces each reused item's hours in the projection at both "
              f"readings (N100 and the 285H's three readings, both rules; largest relative deviation "
              f"{G['per_unit_dev']:.1e}).", "",
          f"Sensitivity (N100, F1 full stream, A at its n-balanced mean): the low readings of the Occam and fresh-seed "
          f"items predict n = {n0:,}'s validation rows ({n0:,} per run); at the grid's n mix a run predicts "
          f"{vm['v_rows']:,.0f} V rows on average. With project_all rerun at those rows (nothing else changed), the items "
          "change by " + ", ".join(f"{i} {vm['items'][i]:+,.1f}" for i in VMIX_ITEMS)
          + f" slot-h, and M2 on the full stream becomes {cm.lohi(vm['total'])} ({vm['delta']:+,.1f}).", ""]
    # needed and multiples
    L += ["### M2 needed and multiples, by machine scenario", "",
          "As section 4, with this scenario's M2: needed in N100 slot-hours, capacity in N100-equivalent slot-hours from "
          "the scenario's own 285H time (rho), multiples at the median ratios with the IQR ends in brackets; A at its "
          "n-balanced mean. The last column is section 4's multiple for the projection as it stands.", ""]
    rws = []
    for name, parts in ALL_SCENARIOS:
        for rk, _ in F1_RULES:
            x = gate_scenario(g, parts, rk)
            n100_only = all(p[0] == "N100" for p in parts)
            rws.append([name, RULE_LABEL[rk], cm.lohi(x["needed"]),
                        rng2(*x["capacity"], d=0) + ("" if n100_only else
                                                     f" [{fmt(x['capacity_iqr'][0])}-{fmt(x['capacity_iqr'][1])}]"),
                        rng2(*x["multiple"]) + ("" if n100_only else f" [{rng2(*x['multiple_iqr'])}]"),
                        rng2(*x["multiple_util"]), rng2(*x["days_util"], d=1),
                        rng2(*scenario(g, parts, rk, "M2")["multiple"])])
    L += table(["scenario", "scoring", "M2 needed (N100 slot-h)", "capacity (N100-eq slot-h) [IQR ends]",
                "multiple at 100% [IQR ends]", f"multiple at {U:.0%}", f"wall days at {U:.0%}", "as projected, at 100%"],
               rws, "---|---|---:|---:|---:|---:|---:|---:")
    L += [""] + gate_six_table(g)
    L += ["", "The 6- and 8-slot rows carry section 3's memory caveat.", "",
          "A at its 95% interval's ends and at the pooled mean (multiples at 100%, median ratios):", ""]
    rws = []
    for rk, _ in F1_RULES:
        for ak, lab in A_READINGS:
            rws.append([RULE_LABEL[rk], a_cell(s, ak, lab), cm.lohi(G["m2"][(ak, rk, "N100")]["total"])]
                       + [rng2(*gate_scenario(g, parts, rk, ak)["multiple"]) for _, parts in SCENARIOS])
    L += table(["scoring", "A", "M2 needed"] + [name for name, _ in SCENARIOS], rws, "---|---|---:|---:|---:|---:|---:|---:")
    L += ["", "The same with 6 slots on the 285H:", ""] + gate_six_a_table(g)
    # split
    L += ["", "### Split: fresh-seed and training CV on the N100, everything else on the 285H", "",
          "The N100's 3 slots run the fresh-seed and training-CV replays (no API calls) in N100 seconds; the 285H runs every "
          "other M2 item, this scenario's Occam reproductions included, in the projection's 285H seconds (8 slots: times "
          f"the 8-at-once slowdown). Each machine's multiple is its own work over its own slot-hours in M2 (N100: "
          f"{cm.capacity('M2'):,.0f}; 285H: slots x {window_hours('M2'):,.0f} h). The N100's share has no low-high (the "
          "replaced items have one value each); the 285H's low-high comes from the other items, the brackets are its IQR "
          "ends.", ""]
    rws = []
    for rk, _ in F1_RULES:
        for ak, lab in A_READINGS:
            x3, x8 = split_scenario(g, rk, 3, ak), split_scenario(g, rk, SLOTS_8, ak)
            rws.append([RULE_LABEL[rk], a_cell(s, ak, lab), fmt(x3["n100_hours"]),
                        f"{x3['n100_multiple']:.2f}", f"{x3['n100_multiple_util']:.2f}", cm.lohi(x3["h285_needed"]),
                        cm.lohi(x3["h285_hours"]),
                        f"{rng2(*x3['h285']['multiple'])} [{rng2(*x3['h285']['multiple_iqr'])}]",
                        rng2(*x3["h285"]["multiple_util"]),
                        f"{rng2(*x8['h285']['multiple'])} [{rng2(*x8['h285']['multiple_iqr'])}]",
                        rng2(*x8["h285"]["multiple_util"])])
    L += table(["scoring", "A", "N100 share, slot-h", "N100 multiple at 100%", f"at {U:.0%}",
                "285H share, N100 slot-h", "285H share, 285H slot-h (3 at once, median)", "285H 3 slots: multiple at 100% "
                "[IQR ends]", f"at {U:.0%}", "285H 8 slots: multiple at 100% [IQR ends]", f"at {U:.0%}"], rws,
               "---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    L += ["", "The same split with 6 slots on the 285H (its share times Run A's 6-over-3 in each reading; the N100's share "
              "is as above):", ""] + split_six_table(g)
    L += ["", "### What this scenario does not show", "",
          f"- The final accepted-edit rate: {s['loops']} done loops ("
          + ", ".join(f"{k} at n = {n:,}" for n, (_, k) in s["by_n"].items())
          + "), the earliest finishers of the pilot's loops and not a random sample of them. The 95% interval resamples "
          "only those loops within each n; with so few loops at an n it is rough (an n with one loop would add no "
          "spread), and it is not an interval over the grid's instances.",
          "- Accepted edits without the headroom rule: A counts the edits the loops actually accepted under the pilot's "
          f"80% predict-headroom rule (in the done loops' records {s['blocked']} valid proposals went over the headroom; it "
          f"kept the {s['blocked_would_accept']} greedy would-accepts among them from acceptance), so A assumes the grid keeps that rule. Without it, "
          "more edits would be accepted and later parents would differ; not modelled.",
          "- Dollars: the Occam reproductions, their B-token descriptions and the LLM judge are API calls; this is CPU only.",
          "- The decision: this is a scenario, not the G1 gate design. Only Occam's scope is decided (the researcher, "
          "2026-10-11). Fresh-seed replay, training CV, the score-only gates and the judge are costed as Claude proposed "
          "them; whether the N100 runs the replays is open; the power top-up's 0 is a placeholder (the proposal: as "
          "G1's power estimate says).",
          f"- The Occam subsample: all {n_sub:,} of its reproductions are costed with T rows, on the assumption that the "
          "projection may deploy any of them; if only the best reproduction's T rows were needed, fewer rows would be "
          "predicted.",
          "- Parents' results reused: each starter is replayed once (the +120) and every accepted edit once; edits that "
          "were not accepted are not replayed. Fresh LLM code in the reproductions fails and times out like luna's loop "
          "attempts (the item's costing), not measured for reproductions.",
          "- In the split the N100 replays edits the 285H's loops wrote. With each machine's limits scaled to its speed, a "
          "replay can pass or time out differently from its original (section 10's per-reply spread); not modelled.",
          "- 6 slots with real work: the 6-slot rows rest on Run A's timing suite (small fixed models, one round per "
          "container count, in a fixed 3-6-8 order) and Run B's single fixed model; replays, reproductions and loops at 6 "
          "at once, and their memory, are not measured (section 10).", ""]
    return L


def gate_six_table(g: G1) -> list[str]:
    """Section 11's 6-slot paragraph and table: the gate-design scenario's 6-slot multiples as measured and times each
    of Run B's factors (A at its n-balanced mean)."""
    six, R = g.slow6, g.soak["readings"]
    L = [f"**285H, 6 slots.** The 6-slot rows take this scenario's 285H time at 3 at once times Run A's 6-over-3 "
         f"slowdown (section 3), in its two readings, neither chosen: the median over the timing suite's steps "
         f"({six['steps']['median']:.3f}; its quartiles at the IQR ends) and the heaviest step's "
         f"({six['heavy']['median']:.3f}, at every reading). Run B's readings (sensitivity, the 285H-alone and "
         "with-N100 6-slot rows, A at its n-balanced mean; every 6-slot component times the factor):", ""]
    rws = []
    for name, parts in SCENARIOS_6:
        for rk, _ in F1_RULES:
            rws.append([name, RULE_LABEL[rk], rng2(*gate_scenario(g, parts, rk)["multiple"])]
                       + [rng2(*gate_scenario(g, with_soak(parts, R[k]["factor"]), rk)["multiple"]) for k, _, _ in SOAK_READINGS])
    return L + table(["scenario", "scoring", "multiple at 100%, as measured"]
                     + [f"x {R[k]['factor']:.3f} ({lab})" for k, lab, _ in SOAK_READINGS], rws, "---|---|---:|---:|---:")


def gate_six_a_table(g: G1) -> list[str]:
    """Section 11's 6-slot multiples with A at each of its readings (multiples at 100%, median ratios)."""
    G, s = g.gate, g.gate["summary"]
    rws = []
    for rk, _ in F1_RULES:
        for ak, lab in A_READINGS:
            rws.append([RULE_LABEL[rk], a_cell(s, ak, lab), cm.lohi(G["m2"][(ak, rk, "N100")]["total"])]
                       + [rng2(*gate_scenario(g, parts, rk, ak)["multiple"]) for _, parts in SCENARIOS_6])
    return table(["scoring", "A", "M2 needed"] + [name for name, _ in SCENARIOS_6], rws,
                 "---|---|---:" + "|---:" * len(SCENARIOS_6))


def split_six_table(g: G1) -> list[str]:
    """Section 11's split with 6 slots on the 285H: per rule and A reading, each of Run A's readings' 285H share in 285H
    slot-h at 6 at once, its multiple with the IQR ends, and at the N100's measured utilisation."""
    s, U = g.gate["summary"], g.util
    rws = []
    for rk, _ in F1_RULES:
        for ak, lab in A_READINGS:
            row_ = [RULE_LABEL[rk], a_cell(s, ak, lab)]
            for k, _ in S6_READINGS:
                x6 = split_scenario(g, rk, SLOTS_6, ak, s6=k)
                row_ += [cm.lohi(x6["h285_hours"]), f"{rng2(*x6['h285']['multiple'])} [{rng2(*x6['h285']['multiple_iqr'])}]",
                         rng2(*x6["h285"]["multiple_util"])]
            rws.append(row_)
    head6 = []
    for _, lab in S6_READINGS:
        head6 += [f"285H 6 slots ({lab}): its share, 285H slot-h at 6 at once (median ratios)",
                  "multiple at 100% [IQR ends]", f"at {U:.0%}"]
    return table(["scoring", "A"] + head6, rws, "---|---" + "|---:" * len(head6))


def section1(g: G1) -> list[str]:
    P, V, ctx = g.models[LUNA], g.models[PRIMARY], g.ctx
    lu = g.lu
    done = [u for u in lu if u["loop_state"] == "done"]
    prog = [u for u in lu if u["loop_state"] == "in progress"]
    L = [f"## 1. luna in its own loops (`{PILOT_RUN}`)", "",
         "Per attempt (index 0, the cached starter, left out), by component as compute_measured's table 1: train "
         "container, predict container, CV container, host scoring, purity container (cpu_seconds minus the other four) "
         "and the total (the record's cpu_seconds); means with medians in brackets, slot-seconds. The first interval "
         "resamples attempts (compute_measured's), the second resamples loops. Thirds cut each done loop's attempts by "
         "index.", ""]
    rws = [comp_row(f"diag-20261007 {PRIMARY} (one-step replies)", V.units, False),
           comp_row("pilot, every committed attempt", lu)]
    if prog:
        rws += [comp_row("pilot, done loops", done), comp_row("pilot, loops in progress", prog)]
    for n in N_LEVELS:
        us = [u for u in lu if u["n_val"] == n]
        if us:
            rws.append(comp_row(f"pilot, n = {n:,}", us))
    for i, t in enumerate(thirds(done)):
        if t:
            rws.append(comp_row(f"pilot done loops, {('first', 'middle', 'last')[i]} third", t))
    L += table(["set", "attempts", "loops", "train", "predict", "CV", "score", "purity", "total", "95% CI (attempts)",
                "95% CI (loops)"], rws, "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    th = thirds(done)
    drift = cm.mean(u["total"] for u in th[2]) / cm.mean(u["total"] for u in done) if done and th[2] else float("nan")
    L += ["", f"The CV column is 0: no F0 attempt has run. In the done loops the last third of each loop's attempts costs "
              f"{drift:.2f}x the mean of all their attempts (the DeepSeek pilot's: {g.notes['drift_ds']:.2f}x); attempts "
              "from loops still running are early ones.", ""]
    # failure and per-loop
    L += ["### Failure rate, attempts and slot-hours per K = 100 loop", "",
          "Attempts per loop = 100 / (1 - failure rate), at most 150 (compute_measured's rule; failures do not count "
          "toward K); slot-h per loop = attempts x the mean slot-seconds per attempt. Done loops: as measured, the sum of "
          "their records' cpu_seconds (index 0 included).", ""]
    rws = []

    def frow(label, us, kn=None):
        k, n = kn or (sum(1 for u in us if u["status"] != "valid"), len(us))
        wl, wh = cm.wilson(k, n)
        a, v, capd = cm.attempts_per_loop(100, k / n)
        per = cm.mean(u["total"] for u in us)
        dl = sorted({u["loop_id"] for u in us if u.get("loop_state") == "done"})
        att = [sum(1 for u in us if u["loop_id"] == lid) for lid in dl]
        sh = [loop_slot_h(g.pilot, lid) for lid in dl]
        rws.append([label, f"{k}/{n} = {k / n:.3f}", f"{wl:.3f}-{wh:.3f}", f"{a:.1f}" + (" (capped)" if capd else ""),
                    f"{per:.1f}", f"{a * per / 3600:.2f}", len(dl),
                    f"{cm.mean(att):.1f} ({min(att)}-{max(att)})" if att else "—",
                    f"{cm.mean(sh):.2f} ({min(sh):.2f}-{max(sh):.2f})" if sh else "—"])
    frow(f"diag-20261007 {PRIMARY} (summary.md's rate)", V.units, V.fail_kn)
    frow("pilot, every committed attempt", lu)
    if prog:
        frow("pilot, done loops", done)
    for n in N_LEVELS:
        us = [u for u in lu if u["n_val"] == n]
        if us:
            frow(f"pilot, n = {n:,}", us)
    L += table(["set", "failed", "Wilson 95%", "attempts per loop", "slot-s per attempt", "slot-h per loop", "done loops",
                "done loops' attempts (range)", "done loops' slot-h (range)"], rws, "---|---:|---:|---:|---:|---:|---:|---:|---:")
    oc = Counter(u["outcome"] for u in lu)
    rws = []
    for o, k in sorted(oc.items(), key=lambda kv: (-kv[1], kv[0])):
        xs = [u for u in lu if u["outcome"] == o]
        mm = lambda k_: f"{cm.mean(x[k_] for x in xs):.1f} ({cm.median(x[k_] for x in xs):.1f})"  # noqa: E731
        rws.append([o, k, f"{k / len(lu):.1%}", mm("train"), mm("predict"), f"{cm.mean(x['score'] for x in xs):.2f}",
                    mm("purity"), mm("total")])
    vv = [u for u in lu if u["status"] == "valid"]
    blocked = sum(1 for r in g.pilot.records if int(r.get("a") or 0) > 0 and r.get("accept_blocked") == "predict_headroom")
    bl_acc = sum(1 for r in g.pilot.records if int(r.get("a") or 0) > 0 and r.get("accept_blocked") == "predict_headroom"
                 and r.get("would_accept"))
    L += ["", "### Outcome mix (pilot)", "", f"Time-outs burn the limit: {ctx.limit(ctx.n_full):.2f} s for the full stream's "
          "predict, 300 s for training.", ""]
    L += table(["outcome", "n", "share", "train", "predict", "score", "purity", "total"], rws, "---|---:|---:|---:|---:|---:|---:|---:")
    L += ["", f"The headroom rule kept {blocked} valid proposals from acceptance ({bl_acc} of them would-accept under the "
              "greedy rule); they are valid attempts and cost what they measured.", "",
          "### Completion shares under prefix scoring", "",
          f"Share of valid proposals the greedy rule would accept, near δ, or either: luna in its loops "
          f"{P.accept_share_loop:.1%}, {P.near_share_loop:.1%}, {P.union_share_loop:.1%} ({len(vv):,} valid). "
          f"compute_measured used, for v8s, the DeepSeek pilot's in-loop shares at the low reading ({V.accept_share_loop:.1%}, "
          f"{V.near_share_loop:.1%}, {V.union_share_loop:.1%}) and the diagnostic's at the high ({V.accept_share_diag:.1%} "
          f"would accept, {V.completion_share(1, True):.1%} either). The luna model uses its own in-loop shares at both "
          "readings.", ""]
    L += controls_section(g)
    return L


def loop_slot_h(run: LoopRun, lid: str) -> float:
    return sum(cm.f0(r.get("cpu_seconds")) for r in run.records if r.get("loop_id") == lid) / 3600


def controls_section(g: G1) -> list[str]:
    ctx = g.ctx
    L = [f"### The G1 controls (`{CONTROLS_RUN}`)", "",
         "Host-evaluated (train = host fit, predict = host predict over stage A's rows), n = 200, K = 100, per attempt "
         "(index 0, the base fit, left out). Beside them: compute_measured's costing of the same controls, which keeps "
         "compute_projection's per-unit cost in its base case, the dry run's measured cost (n = 200, K = 12), and the "
         "sensitivity cost per proposal moved to the F1 grid's n mix (compute_measured's control_measured_seconds) from "
         "either.", ""]
    rws = []
    cp_unit = {"c3r": cm._cp_unit(g.inp, "m1-pilot-c3"), "c3t": cm._cp_unit(g.inp, "m1-pilot-c3"),
               "c5": cm._cp_unit(g.inp, "m1-pilot-c5"), "c2": cm._cp_unit(g.inp, "m1-pilot-c2")}
    dry = [u for u in g.units if u["source"] == "dryrun-20261006"]
    labels = sorted({u["proposer"] for u in g.cu})
    for lab in labels + [x for x in ("c2",) if x not in labels]:
        us = [u for u in g.cu if u["proposer"] == lab]
        du = [u for u in dry if u["proposer"] == lab]
        k = sum(1 for u in us if u["status"] != "valid")
        ch = [x for x in g.ctrl.checks if x.get("loop_id") and any(u["loop_id"] == x["loop_id"] for u in us)]
        dl = sorted({u["loop_id"] for u in us if u["loop_state"] == "done"})
        sh = [loop_slot_h(g.ctrl, lid) for lid in dl]
        relabel = [{**u, "source": "dryrun-20261006"} for u in us]  # control_measured_seconds reads that source's units
        sens_pilot = cm.control_measured_seconds(relabel, (lab,), ctx) if us else float("nan")
        sens_dry = cm.control_measured_seconds(dry, (lab,), ctx) if du else float("nan")
        rws.append([lab, f"{len(us):,}" if us else "not run", len(dl) if us else "—",
                    f"{cm.mean(u['train'] for u in us):.1f}" if us else "—",
                    f"{cm.mean(u['predict'] for u in us):.1f}" if us else "—",
                    f"{cm.mean(u['score'] for u in us):.2f}" if us else "—",
                    f"{cm.mean(u['total'] for u in us):.1f} ({cm.median(u['total'] for u in us):.1f})" if us else "—",
                    (lambda c: f"{c[0]:.1f}-{c[1]:.1f}")(cluster_ci(us)) if len(dl) > 1 else "—",
                    f"{k}/{len(us)}" if us else "—",
                    f"{cm.mean(cm.sandbox_check_seconds(x, ctx) for x in ch):.0f} ({len(ch)})" if ch else "—",
                    f"{cm.mean(sh):.2f}" if sh else "—", cp_unit[lab],
                    f"{cm.mean(u['total'] for u in du):.1f}" if du else "—", fmt(sens_dry, 1), fmt(sens_pilot, 1)])
    L += table(["control", "attempts", "done loops", "train (host fit)", "predict (host)", "score", "total", "95% CI (loops)",
                "failed", "sandbox checks s (n)", "slot-h per loop", "compute_projection s (low-high)", "dry run s",
                "F1-mix cost from the dry run s", "F1-mix cost from this run s"], rws,
               "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    L += ["", "C2 (seed swap) is not in this run; its row is the dry run's. Section 2's last sensitivity row costs C3 and C5 "
              "at this run's measured cost.", ""]
    return L


def section2(g: G1) -> list[str]:
    capm2, capm3 = cm.capacity("M2"), cm.capacity("M3")
    L = ["## 2. M2 and M3 needed slot-hours (N100 units)", "",
         "compute_measured's projection (`project_all`, unchanged) with luna's model replaced: `v8s` is its base case (the "
         "diagnostic's 40 one-step replies), `luna-pilot` luna as measured in its own loops (every committed attempt, its "
         "own failure rate and in-loop completion shares). F1 full stream: every F1-arm proposal predicts the full stream "
         "(the pilot config's rule); prefix scoring: F1 proposals predict stage A and complete to the full set when the "
         "greedy rule would accept them or they are near δ (compute_measured's accepted_or_near_delta, design §4.5's M2 "
         "option). Multiples are against the N100's 3 slots.", ""]
    rws = []
    for model in (PRIMARY, LUNA):
        for rk, _ in F1_RULES:
            t = g.N[(model, rk, 0)]
            rws.append([model, RULE_LABEL[rk], cm.lohi(t["M2"]), rng2(t["M2"][0] / capm2, t["M2"][1] / capm2),
                        rng2(t["M2"][0] / capm2 / g.util, t["M2"][1] / capm2 / g.util), cm.lohi(t["M3"]),
                        rng2(t["M3"][0] / capm3, t["M3"][1] / capm3), rng2(t["M3"][0] / capm3 / g.util, t["M3"][1] / capm3 / g.util)])
    L += table(["model", "scoring", "M2 needed", f"M2 multiple (of {capm2:,.0f})", f"at {g.util:.0%}", "M3 needed",
                f"M3 multiple (of {capm3:,.0f})", f"at {g.util:.0%}"], rws, "---|---|---:|---:|---:|---:|---:|---:")
    # items
    L += ["", "### Items (slot-hours, low-high)", "",
          "Every M2 and M3 item, by the luna-pilot model's full-stream high reading; the method of each item is "
          f"compute_measured's (`{MEASURED_RUN}/summary.md` sections 7-8). Items not written by an LLM keep "
          "compute_projection's costing and do not change between columns.", ""]
    rv = {r.id: r for r in g.rows[(f"{PRIMARY}/full", "N100")]}
    rf = {r.id: r for r in g.rows[(f"{LUNA}/full", "N100")]}
    rp = {r.id: r for r in g.rows[(f"{LUNA}/prefix", "N100")]}
    for w in WINDOWS:
        ids = sorted([i for i, r in rf.items() if r.window == w], key=lambda i: (-rf[i].hours_high, i))
        rws = [[i, cm.lohi((rv[i].hours_low, rv[i].hours_high), 1), cm.lohi((rf[i].hours_low, rf[i].hours_high), 1),
                cm.lohi((rp[i].hours_low, rp[i].hours_high), 1)] for i in ids]
        rws.append([f"**total {w}**", cm.lohi(g.N[(PRIMARY, 'full', 0)][w]), cm.lohi(g.N[(LUNA, 'full', 0)][w]),
                    cm.lohi(g.N[(LUNA, 'prefix', 0)][w])])
        L += [f"{w}:", ""] + table(["item", "v8s, full stream", "luna-pilot, full stream", "luna-pilot, prefix scoring"], rws,
                                    "---|---:|---:|---:") + [""]
    # sensitivities
    L += ["### Sensitivities (luna-pilot model, N100 slot-hours)", "", "Each row changes one choice of the luna-pilot "
          "projection and reruns every item; the bootstrap and Wilson rows take the low reading at the lower bound and the "
          "high reading at the upper.", ""]
    rws = [["base: every committed attempt", cm.lohi(g.N[(LUNA, "full", 0)]["M2"]), cm.lohi(g.N[(LUNA, "prefix", 0)]["M2"]),
            cm.lohi(g.N[(LUNA, "full", 0)]["M3"]), cm.lohi(g.N[(LUNA, "prefix", 0)]["M3"])]]
    for lab, t in g.sens:
        rws.append([lab, cm.lohi(t["full"]["M2"]), cm.lohi(t["prefix"]["M2"]), cm.lohi(t["full"]["M3"]), cm.lohi(t["prefix"]["M3"])])
    L += table(["variant", "M2, full stream", "M2, prefix", "M3, full stream", "M3, prefix"], rws, "---|---:|---:|---:|---:")
    # descoping
    L += ["", "### PLAN §13's descoping order, step by step", "",
          "Cumulative steps (compute_measured's `descope`), luna-pilot model; multiples at 100% utilisation and the median "
          "ratios for the N100 alone, the 285H alone with 3 slots and with 8.", ""]
    for rk, _ in F1_RULES:
        rws = []
        for step in range(0, len(cm.DESCOPE) + 1):
            lab = f"{step}. {cm.DESCOPE[step - 1]}" if step else "0. as projected"
            t = g.N[(LUNA, rk, step)]
            cells = [lab]
            for w in WINDOWS:
                cells.append(cm.lohi(t[w]))
                cells += [rng2(*scenario(g, parts, rk, w, step)["multiple"]) for _, parts in SCENARIOS[:3]]
            rws.append(cells)
        L += [f"{RULE_LABEL[rk]}:", ""] + table(
            ["cumulative step", "M2 needed", "M2: N100 3", "285H 3", "285H 8", "M3 needed", "M3: N100 3", "285H 3", "285H 8"],
            rws, "---|---:|---:|---:|---:|---:|---:|---:|---:") + [""]
    L += descope_six(g)
    L += ["PLAN §13 never cuts the C1 attack, the 12-instance F1 grid or the Bottomless-real greedy arm; steps 1-3 move "
          "M2, steps 4-5 M3 (compute_measured section 10).", ""]
    return L


def descope_six(g: G1) -> list[str]:
    """PLAN §13's descoping steps for the 285H alone with 6 slots, in both of Run A's readings (the tables above keep
    their 3- and 8-slot columns)."""
    L = ["The same steps for the 285H alone with 6 slots (multiples at 100% utilisation and the median ratios, times Run "
         "A's 6-over-3 in its two readings, neither chosen; section 3):", ""]
    labs = [lab for _, lab in S6_READINGS]
    for rk, _ in F1_RULES:
        rws = []
        for step in range(0, len(cm.DESCOPE) + 1):
            lab = f"{step}. {cm.DESCOPE[step - 1]}" if step else "0. as projected"
            cells = [lab]
            for w in WINDOWS:
                cells += [rng2(*scenario(g, parts, rk, w, step)["multiple"]) for _, parts in SCENARIOS_6_ALONE]
            rws.append(cells)
        L += [f"{RULE_LABEL[rk]}:", ""] + table(
            ["cumulative step"] + [f"{w}: 285H 6 ({lab})" if j == 0 else f"285H 6 ({lab})" for w in WINDOWS
                                   for j, lab in enumerate(labs)],
            rws, "---" + "|---:" * (len(WINDOWS) * len(labs))) + [""]
    return L


COMPONENT_TEXT = (
    ("train", "train container (start-up included)", "train, R1 / recheck-2 per reply",
     "the same replies' train containers, timed by the harness on both machines at 3 at once; train time-outs burn the "
     "300 s limit, assumed scaled by the same ratio; the CV field (0 in every record) uses it too"),
    ("predict", "predict container (start-up included)", "predict, R1 / recheck-2 per reply, finished on both",
     "the same replies' full-stream predict containers on both machines at 3 at once; predict limits are assumed scaled by "
     "it, so a time-out costs the scaled limit"),
    ("predict", "purity container", "predict ratio (no measurement of its own)",
     "a predict container of the same LLM-written model on 500 rows; neither machine timed it alone, the per-reply predict "
     "containers (start-up and model load included) are the nearest measured containers"),
    ("score", "host scoring", "host scoring, R1 / recheck-2 per reply, valid on both",
     "scoring runs on Windows itself, outside any container; also used for compute_projection's scorer step"),
    ("startup", "container start-up (fixed part)", "per-container overhead (call - inner), timing suite, 3 at once, 285H "
     "against the N100's current image (`timing-20261009-n100-sbx3-*`)",
     "compute_measured's F (predict container at zero rows) and F_train, which formula-costed work adds per container "
     "(prefix stage-A and stage-B predicts, CV, gate re-runs, starter caches), and compute_projection's container costs"),
    ("host", "host steps of compute_projection-costed items", "host steps, timing suite, 3 workers",
     "the controls' host fits and predicts, the oracle, TPE trials, analysis and test-suite seconds: the timing suite's "
     "host steps are the same kind of work"),
)


def section3(g: G1) -> list[str]:
    cal = g.cal
    L = ["## 3. 285H seconds per N100 second, by component", "",
         "Every N100 second of the projection is converted with its component's ratio from the calibration "
         f"(`{CALIB_DIR}`, read by machine_calibration.py's `load`, `ratio_pairs`, `stats` and `_tval`): the median is the "
         "point; the quartiles are the IQR ends, applied to every component at once (a wider spread than independent "
         "components would give). Quantiles: numpy linear (type 7), as the calibration.", ""]
    rws = []
    for key, what, src, why in COMPONENT_TEXT:
        s = cal[key]
        rws.append([what, src, s["n"], f"{s['median']:.3f}", f"{s['q1']:.3f}", f"{s['q3']:.3f}",
                    f"{s['min']:.3f}-{s['max']:.3f}", why])
    s8 = cal["slow8"]
    rws.insert(1, ["CV container", "none of its own (never run on either machine)", "—", "—", "—", "—", "—",
                   "F0's CV and the training-CV gate are costed by compute_measured from luna's fits (train seconds minus "
                   "F_train), its per-row predict rate and container start-ups, so they convert through those parts' ratios"])
    six = g.slow6
    s6, h6 = six["steps"], six["heavy"]
    rws.append(["6 at once against 3 (every component): median over the steps", "call 6 / 3, Run A's timing suite "
                f"sandbox steps on the 285H, same day (`{Path(G1_TIMING_DIR).name}`)", s6["n"], f"{s6['median']:.3f}",
                f"{s6['q1']:.3f}", f"{s6['q3']:.3f}", f"{s6['min']:.3f}-{s6['max']:.3f}",
                "the whole container call at 6 processes over the same call at 3, the same day; applied to every component "
                "of the 6-slot scenarios (one of two readings), host scoring and host steps included (not measured at 6); "
                "its quartiles over the steps at the IQR ends, as the 8-at-once ratio's"])
    rws.append(["6 at once against 3 (every component): heaviest step", f"call 6 / 3 of the heaviest step, "
                f"{h6['step'][1]} {h6['step'][2]} (the longest compute inside the container at 3 at once)", 1,
                f"{h6['median']:.3f}", "—", "—", "—",
                "the other reading of the 6-slot scenarios: one step, so the same value at every reading of the ratios"
                + (f"; the lowest 6 / 3 of the {s6['n']} steps" if h6["lowest"] else
                   f"; the highest 6 / 3 of the {s6['n']} steps" if h6["highest"] else "")])
    rws.append(["8 at once against 3 (every component)", "call 8 / 3, timing suite sandbox steps on the 285H", s8["n"],
                f"{s8['median']:.3f}", f"{s8['q1']:.3f}", f"{s8['q3']:.3f}", f"{s8['min']:.3f}-{s8['max']:.3f}",
                "the whole container call at 8 processes over the same call at 3; applied to every component of the 8-slot "
                "scenarios, host scoring and host steps included (not measured at 8)"])
    L += table(["component", "ratio", "n", "median", "Q1", "Q3", "range", "why this ratio"], rws,
               "---|---|---:|---:|---:|---:|---:|---")
    i6, e8 = six["inner_steps"], six["eight_same_day"]
    L += ["", "**Run A** (`analysis/h285_g1_timing.py`, `" + G1_TIMING_DIR + "`, its functions on its committed timing "
              "records): per step, 6 at once over 3 at once, the whole call (inside the container in brackets): "
              + "; ".join(f"{p['step'][1]} {p['step'][2]} {mc.f(p['call'])} ({mc.f(p['inner'])})" for p in six["per_step"])
              + ". Inside the container the median over the steps is "
              + (f"{i6['median']:.3f} ({i6['min']:.3f}-{i6['max']:.3f})" if i6 else "not available")
              + f" and the heaviest step's {mc.f(h6['inner'])}; not applied, since the projection's slot time is the whole "
              "call. " + heavy_caveat(g) + "Run A's own 8 over 3 of the whole call, the same day, is "
              + (f"{e8['median']:.3f} ({e8['min']:.3f}-{e8['max']:.3f})" if e8 else "not available")
              + f", beside the calibration's {s8['median']:.3f} that the 8-slot rows use. The rounds ran once each, in a "
              "fixed order (3, 6, 8 at once), so warming is not told apart from the container count, and 6 over 3 has no "
              "repeat (Run A's summary, section 5).", ""]
    L += ["### The window's work, 285H time over N100 time (rho)", "",
          "From the projection rerun on converted seconds (luna-pilot model, as projected); 6 and 8 slots multiply it "
          "by the 6- or 8-at-once slowdown (6: in both of Run A's readings).", ""]
    rws = []
    for w in WINDOWS:
        for rk, _ in F1_RULES:
            cells = [w, RULE_LABEL[rk]]
            for reading in READINGS:
                cells.append(rng2(rho(g, rk, reading, 0, w, 0, 3), rho(g, rk, reading, 0, w, 1, 3), 3))
            for k, _ in S6_READINGS:
                cells.append(rng2(rho(g, rk, "median", 0, w, 0, SLOTS_6, k), rho(g, rk, "median", 0, w, 1, SLOTS_6, k), 3))
            cells.append(rng2(rho(g, rk, "median", 0, w, 0, SLOTS_8), rho(g, rk, "median", 0, w, 1, SLOTS_8), 3))
            rws.append(cells)
    L += table(["window", "scoring", "rho, median ratios (low-high reading)", "Q1 ratios", "Q3 ratios"]
               + [f"6 slots ({lab}), median" for _, lab in S6_READINGS] + ["8 slots, median"], rws,
               "---|---|---:|---:|---:|---:|---:|---:")
    L += ["", memory_text(g.memory), ""]
    return L


def heavy_caveat(g: G1) -> str:
    """Why the heaviest step's whole-call 6 / 3 is not a stand-in for heavy proposals: its per-container overhead's share
    of the 3-at-once call and that overhead's 6 / 3 beside the compute inside the container, and luna's predict share
    (section 1). Text only: no ratio is changed. Empty when Run A gives no overhead or inner ratio for the step."""
    h, s = g.slow6["heavy"], g.slow6["steps"]
    o, i, c = h.get("overhead"), h.get("inner"), h["median"]
    if o is None or i is None or not h.get("call3_s") or h.get("overhead3_s") is None:
        return ""
    pred, tot = cm.mean(u["predict"] for u in g.lu), cm.mean(u["total"] for u in g.lu)
    txt = (f"At the heaviest step the per-container overhead is {mc.f(h['overhead3_s'])} s of the 3-at-once call's "
           f"{mc.f(h['call3_s'])} s ({h['overhead3_s'] / h['call3_s']:.0%}), and its 6 / 3 is {mc.f(o)} against {mc.f(i)} "
           "inside the container"
           + (", which pulls the step's whole-call 6 / 3 down to " if o < i else ", so the step's whole-call 6 / 3 is ")
           + mc.f(c) + (f", the lowest of the {s['n']} steps" if h.get("lowest") else "") + ". "
           f"luna's attempts spend {pred:.1f} of their {tot:.1f} slot-s per attempt on the N100 in the predict container "
           f"(section 1; compute_measured's fixed part per predict container, F, is {g.ctx.F:.1f} s), so if their predict "
           f"calls slowed at 6 as this step's compute did, their 6 / 3 would be nearer {mc.f(i)}, {i / c:.3f}x the "
           "heaviest-step reading, which would raise that reading's 285H-alone multiples by the same factor. ")
    if c < s["median"]:
        txt += ("The heaviest step is thus the more optimistic of the two readings (the smaller multiples), not a "
                "stand-in for heavy proposals. ")
    return txt + "Applying another ratio would be a separate proposal. "


def memory_need(m: dict, slots: int) -> tuple[float | None, str]:
    """GiB that ``slots`` containers at the sandbox's limit may use, and how that compares with Docker's MemTotal on the
    285H ("more than", "within" or "not compared with")."""
    tot, per = m["docker_memtotal_bytes"], m["container_gib"]
    need = slots * per if per else None
    return need, ("more than" if need and tot and need * 2**30 > tot else "within" if need and tot else "not compared with")


def memory_left6(m: dict) -> float | None:
    """GiB of Docker's MemTotal that 6 containers at the sandbox's limit would leave (None unless they are within it)."""
    n6, v6 = memory_need(m, SLOTS_6)
    return m["docker_memtotal_bytes"] / 2**30 - n6 if v6 == "within" else None


def memory_six(m: dict) -> str:
    """The headline's clause on 6 containers at the sandbox's limit: what they would leave of Docker's MemTotal against
    WSL's own memory at Run B's start (before its workers ran). Whether they fit is not measured, and it says so."""
    n6, v6 = memory_need(m, SLOTS_6)
    if v6 == "more than":
        return f"{SLOTS_6} at that limit ({n6:g} GiB) exceed it too"
    if v6 != "within":
        return f"{SLOTS_6} slots' memory is not compared"
    left, w = memory_left6(m), m.get("run_b_wsl_start_gib")
    if w is None:
        return (f"{SLOTS_6} at that limit ({n6:g} GiB) would leave {left:.1f} GiB of it for WSL's own use (not read "
                f"here); whether {SLOTS_6} fit is not measured")
    cmp_ = "less than" if left < w else "more than" if left > w else "as much as"
    return (f"{SLOTS_6} at that limit ({n6:g} GiB) would leave {left:.1f} GiB of it, {cmp_} the {w:.2f} GiB WSL held at "
            f"Run B's start, before its workers ran; whether {SLOTS_6} fit is not measured")


def memory_short(m: dict) -> str:
    tot, per = m["docker_memtotal_bytes"], m["container_gib"]
    _, v6 = memory_need(m, SLOTS_6)
    six = memory_six(m)
    if per and tot and SLOTS_8 * per * 2**30 > tot:
        return (f"But {SLOTS_8} containers at the sandbox's {m['container_memory']} limit ({SLOTS_8 * per:g} GiB) exceed "
                f"the {tot / 2**30:.1f} GiB Docker has on the 285H; {six} (section 3).")
    return f"Memory: {six} (section 3)." if v6 != "not compared with" else "Memory is not compared (section 3)."


def memory_text(m: dict) -> str:
    tot = m["docker_memtotal_bytes"]
    n6, v6 = memory_need(m, SLOTS_6)
    need, verdict = memory_need(m, SLOTS_8)
    peak, start, left = m.get("run_b_wsl_peak_gib"), m.get("run_b_wsl_start_gib"), memory_left6(m)
    at_start = ""
    if start is not None:
        at_start = (f" At Run B's start, before its workers ran, WSL's process already held {start:.2f} GiB (vmmemWSL "
                    "private bytes, its conditions table)"
                    + ("" if left is None else
                       f", {'more than' if start > left else 'no more than'} the {left:.1f} GiB {SLOTS_6} containers at "
                       "the limit would leave") + ".")
    return (f"**Memory at {SLOTS_6} and {SLOTS_8} slots.** Each sandbox container may use "
            f"{m['container_memory'] or 'an unread amount'} (the pilot's limit); {SLOTS_6} at once may use "
            + (f"{n6:g} GiB" if n6 else "an unread amount") + f", {v6} Docker's MemTotal on the 285H ("
            + (f"{tot / 2**30:.1f} GiB" if tot else "not read")
            + f"; `.wslconfig` memory={m['wslconfig_memory'] or 'not read'}), and {SLOTS_8} at once "
            + (f"{need:g} GiB" if need else "an unread amount") + f", {verdict} it, before the host's own work."
            + at_start + " The 6- and 8-at-once timing runs used small models"
            + (f", and Run B's fixed LightGBM at 6 at once peaked WSL's private bytes at {peak:.2f} GiB (its summary)"
               if peak is not None else "")
            + "; whether 6 or 8 LLM-written models fit is not measured.")


def section4(g: G1) -> list[str]:
    U = g.util
    L = ["## 4. Capacity per window, by machine scenario", "",
         "Capacity in N100-equivalent slot-hours = for each machine, slots x window hours / rho (rho = 1 on the N100), "
         "with the work dividing freely between machines. Low-high follow the plan's readings at the median ratios; "
         "the brackets are the IQR ends (capacity: smallest to largest over the quartile ratios; multiple: the low "
         f"reading at the Q1 ratios to the high reading at the Q3). Wall days at {U:.0%} assume each machine reaches the "
         "N100's measured utilisation (section 6), which needs the loops in flight of section 5.", ""]
    rws = []
    for w in WINDOWS:
        for name, parts in ALL_SCENARIOS:
            for rk, _ in F1_RULES:
                s = scenario(g, parts, rk, w)
                n100_only = all(p[0] == "N100" for p in parts)  # no ratio: no IQR ends
                rws.append([w, name, RULE_LABEL[rk], cm.lohi(s["needed"]),
                            rng2(*s["capacity"], d=0) + ("" if n100_only else
                                                          f" [{fmt(s['capacity_iqr'][0])}-{fmt(s['capacity_iqr'][1])}]"),
                            rng2(*s["multiple"]) + ("" if n100_only else f" [{rng2(*s['multiple_iqr'])}]"),
                            rng2(*s["multiple_util"]), rng2(*s["days"], d=1), rng2(*s["days_util"], d=1)])
    L += table(["window", "scenario", "scoring", "needed (N100 slot-h)", "capacity (N100-eq slot-h) [IQR ends]",
                "multiple at 100% [IQR ends]", f"multiple at {U:.0%}", "wall days at 100%", f"wall days at {U:.0%}"], rws,
               "---|---|---|---:|---:|---:|---:|---:|---:")
    L += ["", f"Window slot-hours on the N100 alone: M2 {cm.capacity('M2'):,.0f}, M3 {cm.capacity('M3'):,.0f} "
              "(compute_measured's windows, each ending at 00:00 UTC of its gate day).", ""]
    L += soak_section(g)
    return L


def soak_section(g: G1) -> list[str]:
    S = g.soak
    R = S["readings"]
    t = S["tables"]
    hd = {(r["step"], r["measure"]): r for r in t["head"]}
    fp = {(r["step"], r["measure"], r["passes"]): r for r in t["first"]}
    tr = [hd.get(("train", "call")), hd.get(("train", "inner")), fp.get(("train", "call", "passes 0-1")),
          fp.get(("train", "inner", "passes 0-1"))]
    L = ["### 6 slots: Run B's readings (sensitivity)", "",
         f"Run B (`{SOAK_RUN}`, docs/h285-g1-runs.md §3) ran {', '.join(str(w) for w in S['workers'])} workers on the "
         "285H for 2 hours, each repeating one fixed LightGBM (train on 3,000 rows, predict on 10^6). Its ratios are read "
         f"from its committed `{SOAK_DIR}/summary.md` (SHA256 {S['sha256'][:12]}…, the one its meta.json records: section "
         "7), since its raw call records stay on the 285H. They enter only as sensitivity readings: every component of "
         "the 6-slot scenarios times the predict step's whole-call ratio (the projection's slot time is the whole call, "
         "most of it predict). "
         + "; ".join(f"{R[k]['label']}: {R[k]['factor']:.3f} ({R[k]['row']['last_median']:.3f} s over "
                     + (f"{R[k]['row']['first_median']:.3f} s" if R[k]["passes"] is None else
                        f"{R[k]['row']['median']:.3f} s, {R[k]['row']['calls']} calls ending within "
                        f"{R[k]['row']['minutes']:.1f} minutes of the start")
                     + f"; inside the container {R[k]['inner']:.3f})" for k, _, _ in SOAK_READINGS) + ". "
         + ("The train step's ratios are not applied (its calls are a few seconds, mostly container start-up): "
            f"{tr[0]['ratio']:.3f} for the whole call and {tr[1]['ratio']:.3f} inside the container in the headline, "
            f"{tr[2]['ratio']:.3f} and {tr[3]['ratio']:.3f} over the first two passes"
            + ("; the train step's whole-call ratios are below the predict step's, so applying the predict ratio to the "
               "train share too errs upward" if tr[0]["ratio"] < R["headline"]["factor"] and tr[2]["ratio"] < R["first"]["factor"]
               else "") + ". " if all(tr) else "")
         + "Why the later calls took longer (heat, power limits, other load, the workers' first calls running in step) "
           "is not shown, and nor is whether Run A's or the calibration's rounds ran in a state like Run B's first "
           "minutes. Multiples at 100%, median ratios (the factor scales a 285H-alone row exactly; with the N100 it moves "
           "the 285H's share only).", ""]
    rws = []
    for w in WINDOWS:
        for name, parts in SCENARIOS_6:
            for rk, _ in F1_RULES:
                rws.append([w, name, RULE_LABEL[rk], rng2(*scenario(g, parts, rk, w)["multiple"])]
                           + [rng2(*scenario(g, with_soak(parts, R[k]["factor"]), rk, w)["multiple"])
                              for k, _, _ in SOAK_READINGS])
    L += table(["window", "scenario", "scoring", "as measured"]
               + [f"x {R[k]['factor']:.3f} ({lab})" for k, lab, _ in SOAK_READINGS], rws, "---|---|---|---:|---:|---:")
    return L + [""]


def section5(g: G1) -> list[str]:
    lat = g.latency
    oth = g.other
    L = ["## 5. Loops in flight", "",
         "compute_measured's in-flight model: a loop alternates an API wait A with a slot time C, so S slots stay busy "
         "(no queueing) with S x (A + C) / C loops in flight. A is luna's API wall time per attempt from the pilot's "
         f"ledger (`{PILOT_RUN}/ledger.jsonl`): the sum of the `seconds` field of an attempt's `call` rows, mean "
         f"{lat['mean']:.1f} s (median {lat['median']:.1f}) over {lat['n']:,} committed attempts; it equals each record's "
         f"`api_seconds` ({lat['api_diff']} differ). `call_failed` rows (Flex 429s: {lat['failed_rows']}) carry no time; "
         "their wait is in the 'other' time instead, the per-attempt committed - created - API - slot wait - cpu_seconds "
         f"(median {cm.median(oth):.1f} s, mean {cm.mean(oth):.1f}), part of which holds a slot. C is the F1 grid loop's "
         "slot-seconds per attempt on that machine (its n mix; under prefix scoring stage A plus completion).", ""]
    rws = []
    labels6 = dict(S6_READINGS)
    for p in MACHINE_CONFIGS_ALL:
        m, s, s6, _ = part(p)
        for rk, _ in F1_RULES:
            l_med, c_med = flight(g, m, s, rk, "median", s6=s6)
            l_o, _ = flight(g, m, s, rk, "median", with_other=True, s6=s6)
            if m == "N100":
                cr, lr = "—", "—"
            else:
                ends = [flight(g, m, s, rk, rd, s6=s6) for rd in ("q1", "q3")]
                cr = f"{ends[0][1]:.0f}-{ends[1][1]:.0f}"
                lr = f"{ends[1][0]:.1f}-{ends[0][0]:.1f}"
            rws.append([m, s if s6 is None else f"{s} ({labels6[s6]})", RULE_LABEL[rk], f"{g.latency['mean']:.1f}",
                        f"{c_med:.1f}", cr, f"{l_med:.1f}", lr, f"{l_o:.1f}"])
    L += table(["machine", "slots", "scoring", "A, API s", "C, slot-s per attempt", "C at the IQR ends", "loops in flight",
                "at the IQR ends", "with the median 'other' time added to A"], rws, "---|---:|---|---:|---:|---:|---:|---:|---:")
    L += ["", "Two machines together need the sum of their rows (each machine's slots are fed by its own loops). "
              f"The pilot config runs {g.pilot.config.get('loops_in_flight')} loops in flight on the N100's 3 slots; in its "
              "sessions the mean slot wait per attempt was "
              + ", ".join(f"session {r['session']} {r['slot_wait_mean']:.0f} s" for r in g.sessions if r.get('slot_wait_mean') == r.get('slot_wait_mean'))
              + " (loops queueing for a slot). The model ignores queueing and Flex 429 waits.", ""]
    return L


def section6(g: G1) -> list[str]:
    L = ["## 6. Utilisation of the N100's slots in the pilot", "",
         "Per session (compute_measured's session row): attempts committed in it, their slot-hours, utilisation = "
         "slot-seconds over 3 x wall time. The slot pool is machine-wide, so the machine's utilisation adds the other "
         f"run's slot-seconds committed in the same window (`{CONTROLS_RUN}` beside `{PILOT_RUN}` and the reverse). The "
         "last column is the in-flight model: min(3, L x C / (A + C)) / 3.", ""]
    rws = []
    for r in g.sessions + g.ctrl_sessions:
        rws.append([r["run"], r["session"], f"{r['start']:%m-%d %H:%M}-{r['end']:%m-%d %H:%M}" + ("" if r["end_recorded"] else "*"),
                    f"{r['wall_h']:.2f}", r["in_flight"], r["attempts"], f"{r['slot_h']:.2f}", f"{r['util3']:.1%}",
                    f"{r['other_slot_h']:.2f}", f"{r['util_machine']:.1%}", fmt(r["api_mean"], 0), fmt(r["slot_s_mean"], 0),
                    fmt(r["model_busy"] / cm.WORKERS if r["model_busy"] == r["model_busy"] else None, 2)])
    L += table(["run", "session", "UTC", "wall h", "in flight", "attempts", "slot-h", "util (this run)",
                "other run's slot-h", "util (machine)", "mean API s", "mean slot-s", "in-flight model"], rws,
               "---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    L += ["", "\\* no exit record: a live session, ended here at its last committed record (work in flight then is not "
              "counted, so its utilisation is a slight underestimate).", "",
          f"**Measured utilisation used here: {g.util:.1%}**, the machine's over the luna sessions that ran the config's "
          f"{g.pilot.config.get('loops_in_flight')} loops in flight (sessions "
          + ", ".join(str(r["session"]) for r in g.util_sessions) + f"); compute_measured used "
          f"{g.notes['util_measured']:.1%} (the DeepSeek pilot's second session, 4 loops in flight).", ""]
    return L


def inconsistencies(g: G1) -> list[str]:
    out = []
    lat = g.latency
    if lat["attempts_with_failed"]:
        out.append(f"{lat['attempts_with_failed']} committed attempts had a failed try (a `call_failed` row, Flex 429) before "
                   f"the answered one; {lat['tries_counts_failed']} of them count it in `tries`. Their `api_seconds` (= the "
                   "ledger's `call` seconds) holds only the answered call: the failed try and the wait before the retry "
                   "are in the 'other' time.")
    if lat["tries_diff"]:
        out.append(f"{lat['tries_diff']} committed attempts have `tries` different from their ledger rows (calls + failed calls).")
    if lat["no_call"]:
        out.append(f"{lat['no_call']} committed attempts have no `call` row in the ledger.")
    if lat["uncommitted"]:
        out.append(f"{lat['uncommitted']} attempts are in the ledger with no committed record: in flight when the files "
                   "were read (the run is live).")
    for run in (g.pilot, g.ctrl):
        bad = []
        for lid, info in sorted(run.loops.items()):
            lj = info.get("loop_json")
            if not lj or not lj.get("done"):
                continue
            att = [r for r in run.records if r.get("loop_id") == lid and int(r.get("a") or 0) > 0]
            cpu = sum(cm.f0(r.get("cpu_seconds")) for r in run.records if r.get("loop_id") == lid)
            if lj.get("attempts") != len(att) or abs(float(lj.get("cpu_seconds") or 0) - cpu) > 1e-3:
                bad.append(f"{lid}: loop.json {lj.get('attempts')} attempts / {float(lj.get('cpu_seconds') or 0):.1f} s, "
                           f"records {len(att)} / {cpu:.1f} s")
        n_done = sum(1 for v in run.loops.values() if v["state"] == "done")
        out.append(f"{run.run}: done loops' loop.json against their records (attempts, cpu_seconds): "
                   + (f"{n_done} of {n_done} agree" if not bad else "; ".join(bad)) + ".")
        ss = [r for r in (g.sessions if run is g.pilot else g.ctrl_sessions) if r["recorded_cpu_h"] is not None]
        if ss:
            out.append(f"{run.run}: sessions' exit records (cpu_core_hours_session) against the records committed in them: "
                       + "; ".join(f"session {r['session']} {r['recorded_cpu_h']:.3f} vs {r['slot_h']:.3f} slot-h" for r in ss) + ".")
        live = [r for r in (g.sessions if run is g.pilot else g.ctrl_sessions) if r["live"]]
        if live:
            out.append(f"{run.run}: the committed sessions.jsonl has no record of session {live[0]['session']} (live); its start "
                       f"({live[0]['start']:%Y-%m-%d %H:%M} UTC) is the raw events.jsonl's `paid_start`.")
    # overlap of the two runs (one machine-wide slot pool)
    for a in g.sessions:
        for b in g.ctrl_sessions:
            lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
            if hi > lo:
                inside = lambda run: [cm.ts(r["committed_utc"]) for r in run.records  # noqa: E731
                                      if r.get("committed_utc") and lo <= cm.ts(r["committed_utc"]) <= hi]
                first = min(inside(g.ctrl), default=None)
                out.append(f"`{CONTROLS_RUN}` session {b['session']} was open beside `{PILOT_RUN}` session {a['session']} from "
                           f"{lo:%m-%d %H:%M:%S} to {hi:%m-%d %H:%M:%S} UTC ({(hi - lo).total_seconds() / 3600:.2f} h); the "
                           "controls committed their first record in it at "
                           + (f"{first:%H:%M:%S}" if first else "none") + f" ({len(inside(g.ctrl))} records in the overlap). "
                           "The slot pool is machine-wide; section 6 counts both runs in the machine's utilisation.")
    hr = [r for r in g.pilot.records if int(r.get("a") or 0) > 0 and r.get("status") == "valid"
          and (r.get("predict_headroom_used") or 0) > float(g.pilot.config.get("accept_predict_headroom") or 1) and r.get("accepted")]
    out.append(f"Valid proposals accepted although their predict used more than {g.pilot.config.get('accept_predict_headroom')} "
               f"of its limit: {len(hr)}.")
    no_cpu = sum(1 for r in g.pilot.records if int(r.get("a") or 0) > 0 and r.get("cpu_seconds") is None)
    neg = sum(1 for u in g.lu if u["rest_negative"])
    out.append(f"Pilot attempts with no cpu_seconds: {no_cpu}; with cpu_seconds below the sum of its fields: {neg}.")
    if g.pilot.skipped or g.ctrl.skipped:
        out.append(f"Partial last lines skipped (files being written): {g.pilot.skipped} in {PILOT_RUN}, {g.ctrl.skipped} in "
                   f"{CONTROLS_RUN}.")
    return out


def assumptions(g: G1) -> list[str]:
    P = g.models[LUNA]
    return [
        "Everything not named here is compute_measured's (its section 11): attempts per loop = K / (1 - failure rate), at "
        "most 1.5 K; failure rates unchanged under prefix scoring, F0/F3 feedback, real data and late loop steps; time-outs "
        "burn the limit; controls, analysis and set-up at compute_projection's costing; F0's CV from luna's measured fits.",
        f"The luna-pilot model is every committed attempt of `{PILOT_RUN}` ({len(g.lu):,}, all n pooled: "
        + ", ".join(f"n = {n:,} {sum(1 for u in g.lu if u['n_val'] == n):,}" for n in N_LEVELS)
        + "), with its own failure rate and its own in-loop shares at both readings. The F1 grid is a third at each n; the "
          "n-balanced sensitivity row weights them so. Loops still running add early attempts (the done-loop row).",
        "The pilot runs F1 with the 80% predict-headroom rule (a valid proposal over 80% of its predict limit is valid, "
        "not accepted). The rule is refused under prefix scoring today, so the prefix rows complete the share the greedy "
        f"rule would accept ({P.accept_share_loop:.1%}) or near δ, and keep the full-stream failure rate.",
        "The 285H runs every component at its median ratio (the IQR ends: every component at its quartile at once), with "
        "its time limits scaled per component so outcomes and failure rates are the N100's. compute_projection-costed work "
        "(controls, oracle, analysis, tests) runs at the host-step ratio, its container start-ups at the start-up ratio.",
        f"8 slots on the 285H: every component x the 8-at-once slowdown ({g.cal['slow8']['median']:.2f}, the timing suite's "
        f"whole-call ratio), with limits scaled to match. 6 slots: every component x Run A's 6-at-once slowdown of the "
        f"whole call, in two readings shown side by side and not chosen between: its median over the timing suite's steps "
        f"({g.slow6['steps']['median']:.2f}, quartiles at the IQR ends) and its heaviest step's "
        f"({g.slow6['heavy']['median']:.2f}, at every reading), applied on top of the calibration's 3-at-once ratios, "
        "which come from other runs than Run A's 3-at-once round (as the 8-slot rows apply the calibration's own "
        "8-over-3). Run B's ratios only as sensitivity readings (section 4). 3, 6 and 8 are the only slot counts "
        "measured.",
        "Capacity assumes the work divides freely between machines and that each reaches the N100's measured utilisation; "
        "a scenario with both machines makes the machine a factor of the results (option (a)-(c) of decisions.md "
        "2026-10-08, open).",
        f"Windows as compute_measured's: M2 Oct 19-Nov 1 ({cm.capacity('M2') / cm.WORKERS / 24:.0f} days), M3 Nov 2-10 "
        f"({cm.capacity('M3') / cm.WORKERS / 24:.0f} days), around the clock, each ending at 00:00 UTC of its gate day.",
    ]


def limits(g: G1) -> list[str]:
    st = state_counts(g.pilot)
    return [
        f"luna's final in-loop cost: {st['done']} of {st['configured']} configured loops are done; the probes (n = 2,000) "
        "dominate the done loops, and running loops contribute early, cheaper attempts.",
        "How the 285H runs loops: it has run no loop. Its ratios come from 70 rechecked replies, the slow tail that timed "
        "out on the N100 (40 with an exact predict time on both), and from the timing suite's fixed models; 6 and 8 slots "
        "from the timing suite only, with small models (6: Run A, one round per container count in a fixed 3-6-8 order, "
        "so warming is not told apart from the count; the heaviest step's 6 over 3 is "
        + ("the lowest of the steps'" if g.slow6["heavy"]["lowest"] else "not the lowest of the steps'")
        + "); memory at 6 and 8 slots is not measured with real proposals.",
        "The 285H over hours: Run B (2 hours of one fixed model at 6 at once) is the only long run; its ratios enter only "
        "as sensitivity readings (section 4), and why its later calls took longer is not shown. Hours 3-336 of a window "
        "are not measured.",
        "Whether one scale factor per limit keeps every outcome: per-reply ratios spread (predict IQR "
        f"{g.cal['predict']['q1']:.3f}-{g.cal['predict']['q3']:.3f}), so under a single scaled limit some replies would pass "
        "or time out differently; not modelled.",
        "F0's CV container, the F0/F3 arms, prefix scoring in a loop and real-data per-row costs: none has run; their costs "
        "are compute_measured's derivations from luna's full-stream records.",
        "Queueing, Flex 429 waits and the 285H's utilisation: the in-flight model ignores queueing; the 285H's utilisation "
        "is assumed equal to the N100's measured one.",
        "Dollar cost: this is CPU only. More loops in flight do not change dollars per loop, but they change how many paid "
        "calls run at once.",
    ]


def contention_section(g) -> list[str]:
    """Section 12 (``--contention``): luna re-estimated from quiet attempts only, the projection's needed slot-hours
    and every scenario's multiples beside the base's. Nothing without the option."""
    c = getattr(g, "contention", None)
    if not c:
        return []
    rc, cl, M, U = c["record"], c["classes"], c["metrics"], g.util
    keys = [k for k, _ in CONTENTION_SETS]
    labels = dict(CONTENTION_SETS)
    cov = f", coverage to {rc['coverage_end_utc']}" if rc.get("coverage_end_utc") else ""
    bad = (" **Its SHA256 differs from the one the record's meta.json holds.**"
           if rc.get("csv_matches_meta") is False else "")
    L = [f"## 12. Quiet attempts only: luna without Claude's load (sensitivity; contention record "
         f"`{rc.get('run_id') or rc['path']}`)", "",
         f"Exploratory, not pre-registered ({cr.DECISION}). Record: `{rc['path']}` (SHA256 {rc['sha256'][:12]}{cov})."
         f"{bad} An attempt is *quiet* when none of Claude's commands overlapped its container phase (the record's "
         "`any_overlap` 0: overlap share 0), or when it had no container phase (a reply that failed before training: "
         f"nothing to overlap; {cr.QUIET_DECIDED}); *not busy*, a sensitivity reading, adds the attempts with some "
         "overlap but a share below 0.5 (`busy` 0). Each set's model is built from its attempts alone (its own "
         "slot-seconds per attempt, failure rate and in-loop completion shares) and the projection of sections 2-3 is "
         "rerun with it; every other input, the 285H's ratios and slowdowns, and the utilisation "
         f"({U:.0%}, measured with the load in) are the base's. "
         "*Base* is sections 1-3's luna-pilot model (every committed attempt); *in the record* is every attempt the "
         "record covers, whatever its exposure, so comparing the quiet readings with it holds the coverage fixed.", ""]
    rws = [["every committed attempt (the base)", f"{len(g.lu):,}"],
           ["in the record", f"{sum(cl[k] for k in cr.CLASSES):,}"],
           ["in the record: quiet, no overlap", f"{cl['quiet']:,}"],
           ["in the record: quiet, of which no container phase (zero exposure)", f"{c['zero_exposure']:,}"],
           ["in the record: some overlap, share below 0.5", f"{cl['low']:,}"],
           ["in the record: busy, share 0.5 or more", f"{cl['busy']:,}"],
           ["in the record, exposure unknown (left out of its analysis for another reason): in no reading",
            f"{cl['unknown']:,}"],
           ["not in the record (committed after its coverage ended): in no reading", f"{cl['uncovered']:,}"]]
    L += ["### Coverage", ""] + table(["luna's committed attempts", "n"], rws, "---|---:")
    if c["uncovered_loops"]:
        L += ["", f"{len(c['uncovered_loops'])} loop(s) have attempts the record does not cover; their later attempts "
                  "(or all of them, for loops started after its coverage ended) are in neither quiet reading."]
    if c["record_rows_not_in_pilot"]:
        L += ["", f"{c['record_rows_not_in_pilot']} of the record's {c['record_rows']:,} rows match no committed attempt "
                  f"of `{PILOT_RUN}` here."]

    def mrow(label: str, m: dict, per: tuple | None) -> list:
        if not m["attempts"]:
            return [label, "0"] + ["—"] * 9
        lo, hi = m["slot_s_ci"]
        return [label, f"{m['attempts']:,}", m["loops"], f"{m['failed']}/{m['attempts']} = {m['fail']:.3f}",
                f"{m['wilson'][0]:.3f}-{m['wilson'][1]:.3f}", m["predict_timeouts"],
                f"{m['attempts_per_loop']:.1f}" + (" (capped)" if m["capped"] else ""), f"{m['slot_s']:.1f}",
                "—" if lo != lo else f"{lo:.0f}-{hi:.0f}", f"{m['slot_h_per_loop']:.2f}",
                "—" if per is None else f"{per[0]:.0f} / {per[1]:.0f}"]
    pg = c["per_attempt_grid"]
    rws = [mrow("base: every committed attempt", M["base"], (g.per_attempt[("N100", "full")],
                                                             g.per_attempt[("N100", "prefix")]))]
    rws += [mrow(labels[k], M[k], (pg[(k, "full")], pg[(k, "prefix")]) if (k, "full") in pg else None) for k in keys]
    rws.append(mrow("busy: share 0.5 or more (for reference; not projected)", M["busy"], None))
    rws += [mrow(f"quiet, n = {n:,} (not projected)", M[f"quiet n{n}"], None) for n in N_LEVELS]
    L += ["", "### luna per attempt and per K = 100 loop (N100)", "",
          "As section 1: attempts per loop = 100 / (1 - failure rate), at most 150; slot-h per loop = attempts x the "
          "mean slot-seconds per attempt (the records' cpu_seconds); the interval resamples loops. The last column is "
          "the projection's F1 grid loop (its n mix, K = 100) per attempt under each scoring rule, completion included "
          "(section 5's C).", ""]
    L += table(["set", "attempts", "loops", "failed", "Wilson 95%", "predict time-outs", "attempts per loop",
                "slot-s per attempt", "95% CI (loops)", "slot-h per loop", "F1 grid loop slot-s per attempt (full / prefix)"],
               rws, "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:")
    capm2, capm3 = cm.capacity("M2"), cm.capacity("M3")
    rws = [["base: every committed attempt"] + [cm.lohi(g.N[(LUNA, rk, 0)][w]) for w in WINDOWS for rk, _ in F1_RULES]]
    rws += [[labels[k]] + [cm.lohi(c["N"][(k, rk)][w]) if (k, rk) in c["N"] else "—" for w in WINDOWS
                           for rk, _ in F1_RULES] for k in keys]
    L += ["", "### M2 and M3 needed (N100 slot-hours, low-high readings)", "",
          f"Against the N100's {capm2:,.0f} slot-h in M2 and {capm3:,.0f} in M3.", ""]
    L += table(["luna model", "M2, full stream", "M2, prefix", "M3, full stream", "M3, prefix"], rws, "---|---:|---:|---:|---:")

    def mtab(field_: str) -> list[list]:
        out = []
        for name, parts in ALL_SCENARIOS:
            for rk, _ in F1_RULES:
                cells = [name, RULE_LABEL[rk]]
                for w in WINDOWS:
                    cells.append(rng2(*scenario(g, parts, rk, w)[field_]))
                    cells += [rng2(*contention_scenario(g, k, parts, rk, w)[field_]) if (k, rk) in c["N"] else "—"
                              for k in keys]
                out.append(cells)
        return out
    head = ["scenario", "scoring"] + [f"{w}: {x}" if j == 0 else x for w in WINDOWS
                                      for j, x in enumerate(["base"] + [labels[k] for k in keys])]
    align = "---|---" + "|---:" * (len(WINDOWS) * (1 + len(keys)))
    L += ["", "### Multiples of each window's capacity, at 100% utilisation", "",
          "As the headline: median ratios, low-high readings; below 1 the window's work fits.", ""]
    L += table(head, mtab("multiple"), align)
    L += ["", f"### The same at the N100's measured utilisation ({U:.0%})", ""]
    L += table(head, mtab("multiple_util"), align)
    L += ["", "### What section 12 does not show", "",
          "- A causal effect: quiet and busy attempts differ in when they ran (hour, loop phase, which loops were "
          "running), so the quiet readings are not stratified like the record's own within-loop comparison; loops "
          "whose early (cheaper) or late attempts were busy shift the mix.",
          "- Other load: the record marks only Claude's commands, not their CPU use, nor detached jobs, the controls "
          "run or the pilot's own other containers; a quiet attempt may still have run beside other load.",
          "- Paths: an attempt that timed out under load instead of finishing changed what later attempts in its loop "
          "built on; later quiet attempts keep that path.",
          "- Coverage: attempts committed after the record's coverage ended, and those whose exposure it could not "
          "measure, are in neither quiet reading (see Coverage above).",
          "- The utilisation, the 285H's ratios and slowdowns, and section 11's accepted edits per loop are the base's, "
          "measured with the load in.", ""]
    return L


def contention_meta(g) -> dict | None:
    """meta.json's ``contention`` block (``--contention``), or None."""
    c = getattr(g, "contention", None)
    if not c:
        return None
    return {"what": f"quiet attempts only (section 12): exploratory, not pre-registered ({cr.DECISION})",
            "classes_rule": "analysis/contention_rules.py", "record": c["record"], "classes": c["classes"],
            "zero_exposure": c["zero_exposure"], "record_rows": c["record_rows"],
            "record_rows_not_in_pilot": c["record_rows_not_in_pilot"], "uncovered_loops": c["uncovered_loops"],
            "metrics": c["metrics"],
            "models": {k: {"label": m.label, "fail": m.fail, "fail_kn": m.fail_kn, "accept_share_loop": m.accept_share_loop,
                           "near_share_loop": m.near_share_loop, "union_share_loop": m.union_share_loop}
                       for k, m in c["models"].items()},
            "needed_n100": {f"{k} | {rk}": t for (k, rk), t in sorted(c["N"].items())},
            "needed_285h_3": {f"{k} | {rk} | {rd}": t for (k, rk, rd), t in sorted(c["H"].items())},
            "per_attempt_grid_s": {f"{k} | {rk}": v for (k, rk), v in sorted(c["per_attempt_grid"].items())},
            "scenarios": {f"{name} | {rk} | {w} | {k}": contention_scenario(g, k, parts, rk, w)
                          for name, parts in ALL_SCENARIOS for rk, _ in F1_RULES for w in WINDOWS
                          for k, _ in CONTENTION_SETS if (k, rk) in c["N"]}}


# ------------------------------------------------------------------------------------------------------------ main
CSV_FIELDS = ["projection", "machine"] + cm.CSV_FIELDS


def csv_rows(g: G1) -> list[dict]:
    out = []
    for (label, machine), rows in g.rows.items():
        for r in cm.csv_rows([x for x in rows if x.window in WINDOWS]):
            out.append({"projection": label, "machine": machine, **r})
    return out


def git_info() -> dict:
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            **{k: v for k, v in mc.git_state(REPO_ROOT).items() if k != "git_commit"}}


def meta_json(g: G1, run_id: str, raw_root: Path, files: Files, git: dict, started: datetime) -> dict:
    inputs = dict(files.inputs)
    for label, p in sorted(g.inp.files.items()):
        if label not in inputs:
            b = Path(p).read_bytes()
            inputs[label] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    scen = {}
    for name, parts in ALL_SCENARIOS:
        for rk, _ in F1_RULES:
            for w in WINDOWS:
                s = scenario(g, parts, rk, w)
                scen[f"{name} | {rk} | {w}"] = {k: v for k, v in s.items() if k != "rho"} | {"rho": s["rho"]}
    soak_scen = {}
    for name, parts in SCENARIOS_6:
        for rk, _ in F1_RULES:
            for w in WINDOWS:
                for k, _, _ in SOAK_READINGS:
                    s = scenario(g, with_soak(parts, g.soak["readings"][k]["factor"]), rk, w)
                    soak_scen[f"{name} | {rk} | {w} | x Run B {k}"] = {kk: v for kk, v in s.items()}
    soak = {k: v for k, v in g.soak.items() if k != "checks"}
    quiet = contention_meta(g)
    fin = datetime.now(timezone.utc)
    out = {"experiment": "compute-g1", "run_id": run_id, "milestone": "M1", **git, "prereg_version": None,
            "raw_root": cm.scrub(str(raw_root)), "calib_dir": CALIB_DIR, "measured_run": MEASURED_RUN,
            "pilot": {"run": PILOT_RUN, **state_counts(g.pilot), "attempts": len(g.lu), "skipped_lines": g.pilot.skipped},
            "controls": {"run": CONTROLS_RUN, **state_counts(g.ctrl), "attempts": len(g.cu)},
            "inputs": {k: inputs[k] for k in sorted(inputs)},
            "ratios": {k: {kk: vv for kk, vv in v.items()} for k, v in g.cal.items()},
            "ratio_readings": {k: vars(v) for k, v in g.ratios.items()},
            "needed_n100": {f"{m} | {rk} | descope {s}": t for (m, rk, s), t in sorted(g.N.items())},
            "needed_285h_3": {f"{rk} | {rd} | descope {s}": t for (rk, rd, s), t in sorted(g.H.items())},
            "scenarios": scen, "per_attempt_grid_s": {f"{a} | {b}": v for (a, b), v in sorted(g.per_attempt.items())},
            "loops_in_flight": {f"{m} {s} | {rk}": flight(g, m, s, rk, "median")[0] for m, s in MACHINE_CONFIGS for rk, _ in F1_RULES}
            | {f"285H {SLOTS_6} ({k}) | {rk}": flight(g, "285H", SLOTS_6, rk, "median", s6=k)[0] for k, _ in S6_READINGS
               for rk, _ in F1_RULES},
            "h285_6_slots": {"run_a": {"dir": G1_TIMING_DIR, "date": G1_TIMING_DATE, "series": SIX_LABEL,
                                       "readings": dict(S6_READINGS), **g.slow6},
                             "run_b": {"dir": SOAK_DIR, "applied": "every 6-slot component times the factor "
                                                                   "(sensitivity readings only)", **soak},
                             "scenarios_run_b": soak_scen},
            "latency": {k: v for k, v in g.latency.items() if k != "per"}, "utilisation": g.util,
            "sessions": [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in r.items()} for r in g.sessions + g.ctrl_sessions],
            "sensitivities": {lab: t for lab, t in g.sens}, "checks": g.checks, "memory": g.memory,
            "gate_design": gate_meta(g),
            "started_utc": started.isoformat(), "finished_utc": fin.isoformat(),
            "run_seconds": round((fin - started).total_seconds(), 1), "exit_reason": "completed"}
    if quiet is not None:
        out["contention"] = quiet
    return out


def gate_meta(g: G1) -> dict:
    G = g.gate
    return {"what": "a gate-design scenario (section 11), not the G1 gate design",
            "attribution": {"occam_scope": "the researcher's decision of 2026-10-11 (decisions.md 2026-10-11 (night), "
                                           "item 3; PLAN §8.3)",
                            "fresh_seed_and_train_cv": "Claude's proposal (decisions.md 2026-10-11 (night), item 4; not "
                                                       "decided): every accepted F1 edit, parents' results reused",
                            "k_and_cv_layout": "k and folds: PLAN §8.2 / §8.3; CV layout: compute_measured's low reading (cv_layout one_container); replay containers: compute_projection's rules; replay rows: compute_items.json's low reading",
                            "power_topup": "0 here as a placeholder; the proposal is: as G1's power estimate says"},
            "occam_costing": {"main_low": "(0.5 x A - subsample) x 2 B x 3 at the item's low reading (validation rows)",
                              "subsample_high": f"{OCCAM_SUB['edits']} edits x {len(OCCAM_SUB['B'])} B x "
                                                f"{OCCAM_SUB['k']} at the item's high reading (T rows): the Occam "
                                                "projection may deploy any of the subsample's reproductions"},
            "a_readings": dict(A_READINGS), "bootstrap": {"reps": BOOT_REPS, "seed": BOOT_SEED,
                                                          "method": "loops resampled within each n, then n-balanced"},
            "accept_rule": "edits accepted under the pilot's 80% predict-headroom rule; the done loops are the earliest "
                           "finishers",
            "accepted_per_loop": G["acc"], "summary": G["summary"],
            "counts": {ak: {i: [list(p) for p in parts] for i, parts in c.items()} for ak, c in G["counts"].items()},
            "m2": {f"{ak} | {rk} | {m}": v for (ak, rk, m), v in G["m2"].items()},
            "scenarios": {f"{name} | {rk} | A {ak}": gate_scenario(g, parts, rk, ak) for name, parts in ALL_SCENARIOS
                          for rk, _ in F1_RULES for ak, _ in A_READINGS},
            "scenarios_6_run_b": {f"{name} | {rk} | A nbal | x Run B {k}": gate_scenario(
                g, with_soak(parts, g.soak["readings"][k]["factor"]), rk) for name, parts in SCENARIOS_6
                for rk, _ in F1_RULES for k, _, _ in SOAK_READINGS},
            "split": {f"N100 3 + 285H {k} | {rk} | A {ak}": split_scenario(g, rk, k, ak) for k in (3, SLOTS_8)
                      for rk, _ in F1_RULES for ak, _ in A_READINGS}
            | {f"N100 3 + 285H {SLOTS_6} ({s6}) | {rk} | A {ak}": split_scenario(g, rk, SLOTS_6, ak, s6=s6)
               for s6, _ in S6_READINGS for rk, _ in F1_RULES for ak, _ in A_READINGS},
            "per_unit_dev": G["per_unit_dev"], "vmix": G["vmix"],
            "h285_6_slots": "Run A's 6-over-3 in two readings (meta.json's top-level h285_6_slots); Run B's ratios as "
                            "sensitivity readings (scenarios_6_run_b)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--raw-root", required=True, help="the main checkout's results/raw (read only)")
    ap.add_argument("--contention", type=Path, default=None, metavar="ATTEMPTS_CSV",
                    help="a contention record's attempts.csv: adds section 12, luna from quiet attempts only")
    a = ap.parse_args()
    started = datetime.now(timezone.utc)
    git = git_info()  # the tree's state before this run writes anything
    files = Files()
    raw_root = Path(a.raw_root)
    g = analyse(raw_root, files, a.contention)
    out = REPO_ROOT / "results" / "compute-g1" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    text = render(g, a.run_id)
    (out / "summary.md").write_text(text, encoding="utf-8", newline=LF)
    with (out / "items.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(csv_rows(g))
    meta = meta_json(g, a.run_id, raw_root, files, git, started)
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + LF, encoding="utf-8", newline=LF)
    print(text[: text.index("## 1.")])


if __name__ == "__main__":
    main()
