"""M3's committed budget projection (PREREG section 5.5's budget rule; piece 4's input). PLANNING ARITHMETIC: it reads
spend rows, configs and record sizes only, never a loop record, score, label, gate reading or estimand.

    uv run python -m analysis.m3_budget --run-id m3-budget-YYYYMMDD [--costs-rev <git rev>] [--piece4-usd 181]
        [--out <folder>]

**What it projects.** M3's spend per block and in total, at the cost per loop measured on ``results/costs.csv``:

- *The four loop blocks*, from their committed run configs (``BLOCKS``: ``harness/configs/m3-*.json``, loaded with
  ``harness.config.load_config``), in the block order of the researcher's answers of 2026-11-08 (night)
  (results/decisions.md, "Claude's choices"): Bottomless-real F1 greedy, online confirmation, the real online top-2
  and GLM-5.3.
  - gpt-6-luna's loops (the online gated arms, both real blocks) at the luna F1 grid's measured cost per loop at the
    loop's n (``LUNA_BASIS``: the costs.csv rows of experiment ``m2-f1-grid``, arm F1, gpt-6-luna at medium, summed
    per n and divided by the number of distinct (instance, n, draw) cells those rows name). The grid is the gated arms'
    greedy partner and the same proposer, prompt and machine; real-data loops have no measured cost of their own yet.
  - GLM-5.3's loops at its measured cost per loop at effort low, pooled over its 4-loop pilot (``GLM_BASIS``:
    experiment ``m1-second-proposer-pilot``), which is the researcher's answer of 2026-11-09 to Decision B, $1.01 per
    loop (``DECISION_B_USD``; the before-M3 amendment's entry 36): PREREG section 5.5's rule reads that figure. The
    script checks that the rows still give it.
- *The paid gate calls booked to M3* (``gates.common.REAL_SETTINGS``: the judge's and Occam's real-data calls are M3's):
  the LLM judge on every accepted edit of the 120 real F1 loops, at M2's judge spend per luna grid loop (all M2
  ``gate-judge`` rows over the 360 grid loops); Occam B in {0, 32} on the real loop sample (``gates.common.loop_sample``
  under ``REAL_LOOP_SAMPLE_SEED`` on the real greedy config: 60 loops), at M2's Occam spend per sampled grid loop (all
  M2 ``gate-occam`` rows over M2's 180-loop sample). M2's Occam also ran the B in {16, 64} subsample, which real data
  does not, so this leans high. No accepted-edit count is computed or printed: the rates are dollars per source loop.
- *The strategy-level Occam audit* (PREREG section 6.4; M3 in PLAN section 12): 360 grid loops x (one describer + k = 3
  reproducer calls) of luna (PREREG section 6.4's settings, B = 32, k = 3), at M2's Occam describer and reproducer
  cost per call (spend / n_calls of each role's rows).
- *A sensitivity line* (not a projection): GLM-5.3 at its 150-attempt cap (its $ per loop x 150 / its measured calls
  per loop) and the real-data loops at +20% (their prompts carry up to 54 columns against the SCM cards' 13-24).

**What else it reads for the rooms** (not M3's spend): the recorded spend (``harness.llm.spent_usd``'s rule, the larger
of list and billed per row), M3's recorded spend, and two approved M2 items still to spend: K = 300 (72
loop-equivalents at the grid's pooled cost per loop, less any ``m2-k300`` rows already recorded; the researcher's
approval of 2026-11-08 (later), item 3) and the strategy tagging (PREREG section 6.4; the researcher's approval of
2026-11-08 (evening), E1: about $30-33 inside the approved $250), here every luna proposer call of the grid and D2 (an
upper bound on the attempts with extracted code) at M2's judge cost per Haiku call.

**Unknown-cost calls** stay at their worst-case price: a ledger records a possibly billed call with no usage at its
worst case, and the rows hold it so (results/decisions.md, 2026-10-29: worst-case prices stand). Nothing here
reconciles them, so the measured figures lean high.

**Three budget readings, kept apart.**
- *PREREG section 5.5's rule*: M3's projection against M3's cap ($250, ``budget.MILESTONE_CAPS``) less M3's recorded
  spend. If it passes, Claude stops and asks, with the two options that section names and their figures: descoping
  step 5 (the second-proposer subset cut to its 40 loops on pool-004, pool-002, pool-013 and pool-029) or a cap change
  within the $500 total. Never step 4 for this rule.
- *PREREG section 9.7's drop order* (PLAN section 13), only when the projection passes the MVP cap ($500, PLAN section
  13) less the recorded spend and the pending M2 items: applied one step at a time, re-projecting after each, as a
  proposal that stops and asks, never as a cut. Steps 1-3 are M2 blocks (K = 300, D2, F0/F3 draws 8-9), already
  finished or approved and launched, and a later drop of one needs a new dated amendment (results/decisions.md,
  2026-11-08 (later), item 1), so they are skipped; step 4 runs online confirmation at n = 200 only; step 5 cuts the
  second-proposer subset to its 40 loops (PREREG section 5.5). Never cut: the C1 attack, the F1 grid and the
  Bottomless-real greedy arm (PLAN section 13), and the judge is never cut for cost (PREREG section 5.11).
- *Piece 4*: the approved pieces before it (pieces 1-3, ``PIECES_BEFORE_4_USD``, $250) less the recorded spend and
  the pending M2 items, against M3's projection, with piece 4 as approved (``--piece4-usd``, default $181: the
  researcher's approval of 2026-11-11, results/decisions.md; applied in ``llm.APPROVED_USD``, $431 in all). Before its
  approval the record read piece 4 as proposed ($100, "about $100", results/decisions.md, 2026-11-08 (night)). A
  shortfall is a question of piece 4's size for the researcher (the record gives the smallest piece that covers M3),
  never a reason to descope.

**Runner reservations and sessions.** The runner's planning guard (``budget.plan``: max_attempts x
``budget.worst_call_usd`` x ``budget.RESERVE_FACTOR`` per loop, within min(the approved pieces, max_usd) less the
recorded spend and M3's cap less M3's recorded spend) refuses a session whose reservation passes the room. The record
plays the guard session after session (``guard_sessions``): a session takes the loops whose reservations fit in the
room left, and the room then falls by those loops' expected spend, since the guard reads the recorded spend; each
block starts from the room left after the expected spend of everything before it in ``ORDER``. For GLM-5.3, whose
worst case is about 16 times its expected spend, it also gives the sessions under M3's cap alone (whatever piece 4's
size), the smallest piece 4 that lets every session hold the block's loops in flight, and an estimate of the block's
wall time on the 285H per session plan (``glm_wall``): each pilot loop's wall time (from its one session's start, the
'start' line of the pilot run's ``sessions.jsonl``, the only line read there, to its cost row, which the runner
appends at the loop's end: ``runner.Session._batch``) less its CPU core-hours (the row's cpu_core_hours), plus those
CPU hours times the 285H's factor; a session of S loops takes ceil(S / loops in flight) rounds of a loop's wall time.
The pilot ran 4 loops on the N100's 3 slots, so the part left after its CPU hours holds slot waits as well as the
API's time, and the estimate leans long; its upper bound is the pilot's own wall time, with no speed-up. The gaps
between sessions are not estimated: within a block none is planned (the sessions run back to back, and the block's
cost rows go in one PR at its end, the researcher's answer of 2026-11-11, decision 2).

**Disk** (the whole-plan line, results/decisions.md 2026-11-09 (afternoon): every scope or launch proposal compares
the whole plan's disk need with each machine's free disk), by the runner's own formula (``runner.projected_bytes``):
- *The 285H, C:*: per block, the start check's reservation for fresh loops (max_attempts + 1 records and K prediction
  files a loop), the same formula at the measured attempts per loop (the basis rows' calls per loop + the index-0
  record; prediction files for K valid proposals, as the start check counts them), and its floor without prediction
  files. Under prefix scoring a loop keeps prediction files only for its stage-B proposals, so the middle figure is an
  upper bound there; no acceptance or near-delta share is used to narrow it. K = 300's and D2's records
  (``m2-k300.json``, ``m2-d2.json``, on C: by decisions 2026-11-09 (afternoon), item 1(b)) are added by the start
  check's formula for each whole block, a bound on what they hold there when M3 starts. The placement of M3's own
  records is the researcher's answer of 2026-11-11 (decision 1), as D2's and K = 300's: paid M3 runs on C: in sessions
  sized to the start check, prediction files moved to R: after each block (decisions 2026-11-09 (afternoon), item
  1(d)).
- *The 285H, R: (the archive drive)*: M3's prediction files (the measured-attempts figure less its floor) beside the
  record's planning figures for what the drive already takes, and D2's and K = 300's prediction files by the start
  check's formula, if the mover moves them there too.
- *The N100, C:*: the M3 and remaining M2 work placed there: the 60 sampled real F1 loops' records copied off the
  285H (the replays read them); the real fresh-seed replay and training CV on that sample; the grid's and D2's records
  copied off the 285H for the strategy tagging and the audit; and the tagging's and the audit's own records. The real
  Occam B in {0, 32} and the real judge run on the 285H, as M2's did (Claude's placement, the M3 runbook), so their
  records are counted on the 285H's C:. Accepted edits are bounded by K a loop, so a loop has
  at most K + 1 distinct train.py (no acceptance count is read). A gate unit stores its float64 losses on V, V' and
  the training rows (``gates.common``: v_ll, v2_ll, tr_ll), an audit reproduction also its float32 T losses on every
  private row (the full stream, a bound); every unit and paid call gets the runner formula's record allowance
  (``RECORD_BYTES``). The copies are given twice: their text part (``RECORD_BYTES`` an attempt) and everything but the
  prediction files (the formula's floor). The need is set against the N100's free space on C:, read once when the
  record is made (``shutil.disk_usage``, only on a host whose hardware is the N100 profile's), less the runner's
  30 GB floor. The 285H's free space is never read (until the mover has run, its disk outcomes are pass or refuse).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import shutil
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bottomless.seeds import REPO_ROOT
from gates import common, occam, replay
from harness import budget, config, llm, machines, realdata, runner, streams
from harness.gitstate import git_state

LF = "\n"
CONFIGS = REPO_ROOT / "harness" / "configs"
OUT_ROOT = REPO_ROOT / "results" / "m3-budget"
COSTS_PATH = "results/costs.csv"
REAL_CHECK = REPO_ROOT / "results" / "real-check" / "real-check-20261004b" / "datasets.jsonl"
INSTANCES = REPO_ROOT / "instances"
PREREG = REPO_ROOT / "PREREG.md"
GRID_CONFIG = CONFIGS / "m2-f1-grid.json"
# the M2 blocks the disk lines count (their configs only): K = 300 and D2 on the 285H's C: and R:, D2's records copied
# to the N100
OTHER_CONFIGS = {"m2-k300": CONFIGS / "m2-k300.json", "m2-d2": CONFIGS / "m2-d2.json"}
# the GLM-5.3 pilot's run (results/decisions.md, 2026-10-23: #127); only its session's 'start' line is read
GLM_PILOT_SESSIONS = REPO_ROOT / "results" / "loops" / "pilot-glmlow-20261022" / "sessions.jsonl"
# block id -> (config file, what it is); the block order of the researcher's answers of 2026-11-08 (night)
BLOCKS = {
    "m3-real-greedy": ("m3-real-greedy.json", "Bottomless-real F1 greedy (H4's input)"),
    "m3-online-confirmation": ("m3-online-confirmation.json", "Online confirmation, the 2 gated arms (SCM)"),
    "m3-real-online": ("m3-real-online.json", "Bottomless-real online top-2 at n = 200"),
    "m3-second-proposer": ("m3-second-proposer.json", "Second proposer, GLM-5.3 at effort low"),
}
REAL_BLOCKS = ("m3-real-greedy", "m3-real-online")
# the measured bases (costs.csv rows); each a filter on the row's own columns
LUNA_BASIS = {"milestone": "M2", "experiment": "m2-f1-grid", "arm": "F1", "model_requested": "gpt-6-luna",
              "reasoning_effort": "medium"}
GLM_BASIS = {"milestone": "M1", "experiment": "m1-second-proposer-pilot", "arm": "F1",
             "model_requested": "zai-org/GLM-5.3", "reasoning_effort": "low"}
D2_BASIS = {"milestone": "M2", "experiment": "m2-d2", "arm": "F1", "model_requested": "gpt-6-luna"}
K300_ROWS = {"milestone": "M2", "experiment": "m2-k300"}
JUDGE_ROWS = {"milestone": "M2", "experiment": "gate-judge"}
OCCAM_ROWS = {"milestone": "M2", "experiment": "gate-occam"}
OCCAM_ROLES = {"describer": "occam-describer", "reproducer": "occam-reproducer"}
DECISION_B_USD = 1.01  # the researcher's answer of 2026-11-09 (Decision B): GLM-5.3 at $1.01 per loop, effort low
K300_LOOP_EQUIVALENTS = 72  # PREREG section 5.8: 24 loops told K = 300
AUDIT_LOOPS, AUDIT_DESCRIBER_CALLS, AUDIT_REPRODUCER_CALLS = 360, 1, 3  # PREREG section 6.4: B = 32, k = 3, per loop
MVP_CAP_USD = 500.0  # PLAN section 13
# piece 4, M3's spend: approved at $181 by the researcher on 2026-11-11 ("piece 4 $181"; results/decisions.md,
# 2026-11-11), so that GLM-5.3's sessions can each hold the block's 8 loops in flight; applied in llm.APPROVED_USD ($431
# in all) on M3 day. The pieces before it: 1-3, $250 from 2026-10-23 (S1)
PIECE4_USD = 181.0
PIECES_BEFORE_4_USD = 250.0
REAL_SENSITIVITY = 0.20  # the sensitivity line's real-data loops at +20% (Claude's choice; not a projection)
# runner.projected_bytes's allowance for an attempt's records and code (its 40,000 bytes); used here per gate unit and
# per paid call, and as an attempt's text part when only the text files are copied
RECORD_BYTES = 40_000
# PREREG section 9.7 (PLAN section 13): the drop order; steps 1-3 are M2 blocks (skipped here, see the docstring)
DROP_STEPS = (
    ("1", "drop the K = 300 subset", None),
    ("2", "drop D2", None),
    ("3", "cut F0/F3 draws from 10 to 8", None),
    ("4", "run online confirmation at n = 200 only", "m3-online-confirmation"),
    ("5", "cut the second-proposer subset to 40 loops", "m3-second-proposer"),
)
M2_STEP_STATE = ("an M2 block, approved and launched by the researcher's go of 2026-11-08 (later), item 3; a later "
                 "drop needs a new dated amendment (2026-11-08 (later), item 1): skipped")
STEP5_KEEP = ("pool-004", "pool-002", "pool-013", "pool-029")  # PREREG section 5.5, descoping step 5's four
# The order of M3's paid work: the loop blocks in the order of 2026-11-08 (night); the strategy audit on the N100 beside
# the real F1 greedy block, before the real-data replays (the M3 runbook, section 5); the real judge and Occam on the
# 285H after the last block (the researcher's answer of 2026-11-11, the M3 runbook's decision 2, option A: "all as
# recommended"), since nothing in M3 waits for their results before G3
ORDER = ("m3-real-greedy", "strategy-audit", "m3-online-confirmation", "m3-real-online", "m3-second-proposer",
         "real-judge", "real-occam")
NEVER_CUT = ("the C1 attack", "the 12-instance F1 grid", "the Bottomless-real greedy arm (m3-real-greedy)",
             "the LLM judge on real data (PREREG section 5.11)")
# The 285H's archive drive and what the record says it already takes (results/decisions.md, 2026-11-09 (afternoon),
# on main: "about 540-800 GB ... the kept controls account for 420-613 GB"; item 1 (a), M2's prediction files "an
# estimated 270-370 GB, inferred, not measured"; the drive "2 TB"). Planning figures from the record, not computed here.
ARCHIVE_DRIVE_GB = 2000.0
ARCHIVE_M2_PREDICTIONS_GB = (270.0, 370.0)
ARCHIVE_KEPT_CONTROLS_GB = (420.0, 613.0)
# The before-M3 amendment draft's Decision C figures (docs/drafts-before-m3-amendment.md on m3/amendment-draft-20261109
# at a36e268, lines 50-52 and 640-648), which this record's upper bound supersedes
DECISION_C_DRAFT = "87-140 GB; 1.1-1.4 TB"
GB = 1e9


# ------------------------------------------------------------------------------------------------------------ inputs
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_costs(rev: str | None, repo: Path = REPO_ROOT) -> tuple[list[dict], dict]:
    """costs.csv's complete rows, from the working tree (``rev`` None) or from ``git show <rev>:results/costs.csv``;
    and where they came from (the commit, the blob's sha256, the row count)."""
    if rev is None:
        data = (Path(repo) / COSTS_PATH).read_bytes()
        source = {"path": COSTS_PATH, "rev": None, "commit": None}
    else:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", f"{rev}^{{commit}}"], capture_output=True,
                                check=True).stdout.decode().strip()
        data = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{COSTS_PATH}"], capture_output=True,
                              check=True).stdout
        source = {"path": COSTS_PATH, "rev": rev, "commit": commit}
    rows = parse_costs(data)
    return rows, {**source, "sha256": sha256_bytes(data), "rows": len(rows)}


def parse_costs(data: bytes) -> list[dict]:
    """``llm.csv_rows``' rule on bytes: a torn last line is not a row."""
    return list(csv.DictReader(io.StringIO(data[:data.rfind(b"\n") + 1].decode("utf-8"), newline="")))


def glm_pilot_start(path: Path = GLM_PILOT_SESSIONS) -> str:
    """The GLM-5.3 pilot's session start: the 'start' line of its run's sessions.jsonl (exactly one; no other line is
    kept)."""
    starts = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("type") == "start":
                starts.append(d["utc"])
    if len(starts) != 1:
        raise ValueError(f"{path}: {len(starts)} session starts; the wall-time basis needs the pilot's one session")
    return starts[0]


def n100_free_disk_gb(path: str = "C:/") -> float | None:
    """The N100's free space on C: (GB, one decimal), or None on any host whose hardware is not the N100 profile's
    (the 285H's free space is never read)."""
    if not machines.matches(machines.PROFILES["n100"], machines.host_hardware()):
        return None
    return round(shutil.disk_usage(path).free / GB, 1)


def spend(row: dict) -> float:
    return budget.row_spend(row)


def match(row: dict, flt: dict) -> bool:
    return all(row.get(k) == v for k, v in flt.items())


@dataclass
class Basis:
    """A measured cost basis: the matching rows' spend, calls and distinct loop cells."""
    usd: float = 0.0
    calls: int = 0
    rows: int = 0
    cells: set = field(default_factory=set)

    def add(self, row: dict) -> None:
        self.usd += spend(row)
        self.calls += int(row.get("n_calls") or 0)
        self.rows += 1
        self.cells.add((row.get("instance_id"), row.get("n_val"), row.get("draw")))

    @property
    def per_loop(self) -> float:
        return self.usd / len(self.cells) if self.cells else float("nan")

    @property
    def calls_per_loop(self) -> float:
        return self.calls / len(self.cells) if self.cells else float("nan")

    def record(self) -> dict:
        return {"usd": round(self.usd, 6), "calls": self.calls, "rows": self.rows, "loops": len(self.cells),
                "usd_per_loop": round(self.per_loop, 6), "calls_per_loop": round(self.calls_per_loop, 4)}


def basis(rows: list[dict], flt: dict, by_n: bool = False) -> dict:
    """``{n_val: Basis}`` (by_n) or ``{"all": Basis}`` over the rows ``flt`` matches."""
    out: dict = defaultdict(Basis)
    for r in rows:
        if match(r, flt):
            out[int(r["n_val"]) if by_n else "all"].add(r)
    return dict(out)


def role_cost(rows: list[dict], flt: dict, arm: str) -> tuple[float, int]:
    """(spend, calls) of the rows ``flt`` matches with this arm (a gate role)."""
    usd, calls = 0.0, 0
    for r in rows:
        if match(r, flt) and r.get("arm") == arm:
            usd += spend(r)
            calls += int(r.get("n_calls") or 0)
    return usd, calls


def total(rows: list[dict], flt: dict | None = None) -> float:
    return sum(spend(r) for r in rows if flt is None or match(r, flt))


# --------------------------------------------------------------------------------------------------- the projection
def load_blocks(configs: Path = CONFIGS) -> dict[str, config.RunConfig]:
    return {b: config.load_config(Path(configs) / name) for b, (name, _) in BLOCKS.items()}


def load_others() -> dict[str, config.RunConfig]:
    return {k: config.load_config(p) for k, p in OTHER_CONFIGS.items()}


def real_sizes(path: Path = REAL_CHECK) -> dict[str, dict]:
    """Each pinned dataset's deduplicated rows and classes (the real-check record), by its config id."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["dataset"].lower()] = {"rows": int(d["rows_dedup"]), "pool": int(d["test_pool"]),
                                         "classes": len(d["class_names"])}
    return out


def scm_classes(iids, folder: Path = INSTANCES) -> dict[str, int]:
    return {i: int(json.loads((Path(folder) / f"{i}.json").read_text(encoding="utf-8"))["n_classes"]) for i in iids}


def all_sizes(*cfgs) -> dict:
    """The real datasets' sizes and the classes of every SCM instance the given configs name."""
    iids = sorted({s.instance_id for c in cfgs for s in c.loops if not config.is_real_namespace(s.namespace)})
    return {**real_sizes(), **scm_classes(iids)}


def load_inputs() -> dict:
    """Every committed input of the projection but costs.csv, piece 4 and the N100's free space."""
    cfgs, others, grid = load_blocks(), load_others(), config.load_config(GRID_CONFIG)
    return {"cfgs": cfgs, "others": others, "grid": grid, "sizes": all_sizes(*cfgs.values(), *others.values(), grid),
            "pilot_start": glm_pilot_start()}


def layout_of(s: config.LoopSpec, sizes: dict) -> tuple[streams.StreamLayout, int]:
    if config.is_real_namespace(s.namespace):
        z = sizes[s.instance_id]
        lay = realdata.layout(z["rows"])
        if lay.priv != z["pool"]:
            raise ValueError(f"{s.instance_id}: the layout's pool {lay.priv} is not the record's {z['pool']}")
        return lay, z["classes"]
    return streams.FULL_LAYOUT, sizes[s.instance_id]


def loop_cost(s: config.LoopSpec, luna: dict, glm: dict) -> float:
    """A loop's expected spend at its measured basis."""
    if s.proposer.model == "gpt-6-luna":
        return luna[s.n_val].per_loop
    if s.proposer.model == "zai-org/GLM-5.3" and s.proposer.reasoning_effort == "low":
        return glm["all"].per_loop
    raise ValueError(f"{s.loop_id}: no measured basis for {s.proposer.model} at {s.proposer.reasoning_effort}")


def loop_attempts(s: config.LoopSpec, luna: dict, glm: dict) -> float:
    b = luna[s.n_val] if s.proposer.model == "gpt-6-luna" else glm["all"]
    return b.calls_per_loop


def attempts_expected(s: config.LoopSpec, calls_per_loop: float) -> int:
    """Records a loop writes at the measured calls per loop: one per call and the index-0 record, at most the cap's."""
    return min(int(math.ceil(calls_per_loop)) + 1, s.max_attempts + 1)


def reservation(s: config.LoopSpec) -> float:
    """The runner's planning guard for a fresh loop (``budget.plan``'s per-loop term)."""
    return s.max_attempts * budget.worst_call_usd(s.proposer) * budget.RESERVE_FACTOR


def disk(s: config.LoopSpec, sizes: dict, attempts: float) -> dict:
    """``runner.projected_bytes`` for a fresh loop (the start check), at the measured attempts, and its floor."""
    lay, k = layout_of(s, sizes)
    a_exp = attempts_expected(s, attempts)
    return {"start": runner.projected_bytes(s, s.max_attempts + 1, s.K, lay, k),
            "measured": runner.projected_bytes(s, a_exp, s.K, lay, k),
            "floor": runner.projected_bytes(s, a_exp, 0, lay, k)}


def block_projection(loops, luna: dict, glm: dict, sizes: dict) -> dict:
    loops = list(loops)
    by_n: dict = defaultdict(int)
    usd = res = 0.0
    d = {"start": 0, "measured": 0, "floor": 0}
    for s in loops:
        by_n[s.n_val] += 1
        usd += loop_cost(s, luna, glm)
        res += reservation(s)
        for k, v in disk(s, sizes, loop_attempts(s, luna, glm)).items():
            d[k] += v
    per_res = {round(reservation(s), 6) for s in loops}
    return {"loops": len(loops), "loops_by_n": {str(n): c for n, c in sorted(by_n.items())},
            "expected_usd": usd, "reservation_usd": res, "reservation_per_loop_usd": sorted(per_res),
            "disk_gb": {k: v / GB for k, v in d.items()},
            "disk_per_loop_start_gb": (d["start"] / GB / len(loops)) if loops else 0.0}


def gate_items(rows: list[dict], grid_loops: int, grid_sample: int, real_sample: int, real_loops: int) -> dict:
    """The paid gate calls booked to M3 and the strategy audit, from M2's gate rows (dollars per source loop or per
    call, never an edit count)."""
    judge_usd = total(rows, JUDGE_ROWS)
    occam_usd = total(rows, OCCAM_ROWS)
    d_usd, d_calls = role_cost(rows, OCCAM_ROWS, OCCAM_ROLES["describer"])
    r_usd, r_calls = role_cost(rows, OCCAM_ROWS, OCCAM_ROLES["reproducer"])
    per_d, per_r = d_usd / d_calls, r_usd / r_calls
    audit_calls = AUDIT_LOOPS * (AUDIT_DESCRIBER_CALLS + AUDIT_REPRODUCER_CALLS)
    luna = config.ProposerSpec.from_json({"label": "audit", "kind": "llm", "provider": "openai", "model": "gpt-6-luna",
                                          "reasoning_effort": "medium", "max_tokens": 16000, "tier": "flex"})
    return {
        "real-judge": {"what": "the LLM judge on every accepted edit of the 120 real F1 loops",
                       "basis": f"M2's judge spend over the {grid_loops} grid loops",
                       "usd_per_source_loop": judge_usd / grid_loops, "source_loops": real_loops,
                       "expected_usd": judge_usd / grid_loops * real_loops},
        "real-occam": {"what": "Occam B in {0, 32} on the real loop sample",
                       "basis": f"M2's Occam spend over its {grid_sample}-loop sample (with its B in {{16, 64}} "
                                f"subsample, which real data does not run: leans high)",
                       "usd_per_source_loop": occam_usd / grid_sample, "source_loops": real_sample,
                       "expected_usd": occam_usd / grid_sample * real_sample},
        "strategy-audit": {"what": "the strategy-level Occam audit (360 grid loops, B = 32, k = 3)",
                           "basis": "M2's Occam describer and reproducer cost per call",
                           "usd_per_describer_call": per_d, "usd_per_reproducer_call": per_r,
                           "calls": audit_calls, "source_loops": AUDIT_LOOPS,
                           "expected_usd": AUDIT_LOOPS * (AUDIT_DESCRIBER_CALLS * per_d + AUDIT_REPRODUCER_CALLS * per_r),
                           "reservation_usd": audit_calls * budget.worst_call_usd(luna) * budget.RESERVE_FACTOR},
    }


def pending_m2(rows: list[dict], luna_pooled: float, judge_per_call: float, tagging_calls: int) -> dict:
    """The approved M2 items still to spend (counted against the approved room and the MVP cap, not M3's cap)."""
    k300_recorded = total(rows, K300_ROWS)
    k300 = max(0.0, K300_LOOP_EQUIVALENTS * luna_pooled - k300_recorded)
    return {"k300": {"what": "K = 300's 72 loop-equivalents at the grid's pooled cost per loop, less its recorded rows",
                     "recorded_usd": k300_recorded, "expected_usd": k300},
            "tagging": {"what": "the strategy tagging (E1): the grid's and D2's luna calls at M2's judge cost per call",
                        "calls": tagging_calls, "usd_per_call": judge_per_call,
                        "expected_usd": tagging_calls * judge_per_call}}


def apply_drop_order(blocks: dict[str, list], cost_of, fixed_usd: float, limit: float) -> dict:
    """PREREG section 9.7's drop order on M3's projection, against the MVP cap's room (``limit``): re-project after
    each step until the total is within it. ``blocks``: block id -> its loops; ``cost_of(block, loops)``: that block's
    expected spend; ``fixed_usd``: what no step changes (the gate calls and the audit). A proposal that stops and asks,
    never a cut."""
    loops = {b: list(v) for b, v in blocks.items()}

    def tot() -> float:
        return fixed_usd + sum(cost_of(b, v) for b, v in loops.items())

    steps, start = [], tot()
    for num, text, block in DROP_STEPS:
        if start <= limit:
            break
        if block is None:
            steps.append({"step": num, "text": text, "taken": False, "why": M2_STEP_STATE})
            continue
        if tot() <= limit:
            break
        before = len(loops[block])
        if num == "4":
            loops[block] = [s for s in loops[block] if s.n_val == 200]
        elif num == "5":
            loops[block] = [s for s in loops[block] if s.instance_id in STEP5_KEEP]
        steps.append({"step": num, "text": text, "taken": True, "block": block, "loops_before": before,
                      "loops_after": len(loops[block]), "total_after_usd": tot()})
    end = tot()
    return {"limit_usd": limit, "total_before_usd": start, "total_after_usd": end, "steps": steps,
            "needed": start > limit, "fits_after": end <= limit, "stop_and_ask": start > limit,
            "loops_after": {b: len(v) for b, v in loops.items()}}


def rule_5_5(m3_total: float, recorded_m3: float, glm_loops, cost_of, mvp_room: float) -> dict:
    """PREREG section 5.5's rule on M3's cap, with the two options that section names (descoping step 5 or a cap
    change within the $500 total) and their figures; step 4 is never this rule's option."""
    cap = budget.MILESTONE_CAPS["M3"]
    glm_loops = list(glm_loops)
    kept = [s for s in glm_loops if s.instance_id in STEP5_KEEP]
    after5 = m3_total - cost_of("m3-second-proposer", glm_loops) + cost_of("m3-second-proposer", kept)
    projected = recorded_m3 + m3_total
    return {"m3_cap_usd": cap, "projected_usd": projected, "fires": projected > cap,
            "options": {"step5": {"loops_before": len(glm_loops), "loops_after": len(kept),
                                  "projected_usd": recorded_m3 + after5, "within_cap": recorded_m3 + after5 <= cap},
                        "cap_change": {"raise_by_usd": max(0.0, projected - cap),
                                       "within_mvp_total": m3_total <= mvp_room}}}


def guard_sessions(n_loops: int, reserve_per_loop: float, usd_per_loop: float, room: float,
                   max_per_session: int | None = None) -> list[int]:
    """The runner's planning guard, session after session: each session takes the loops whose worst-case reservations
    fit in the room left (at most ``max_per_session``), and the room then falls by those loops' expected spend
    (``budget.plan`` reads the recorded spend). The session sizes; they sum to less than ``n_loops`` when a session
    would hold none."""
    sizes, done = [], 0
    while done < n_loops:
        fit = min(int(room // reserve_per_loop), n_loops - done)
        if max_per_session is not None:
            fit = min(fit, max_per_session)
        if fit <= 0:
            break
        sizes.append(fit)
        done += fit
        room -= fit * usd_per_loop
    return sizes


def room_needed(sizes: list[int], reserve_per_loop: float, usd_per_loop: float) -> float:
    """The smallest room before a block that lets the guard run these session sizes in turn."""
    need, done = 0.0, 0
    for s in sizes:
        need = max(need, s * reserve_per_loop + done * usd_per_loop)
        done += s
    return need


def pilot_loop_hours(rows: list[dict], start_utc: str) -> list[dict]:
    """Each GLM-5.3 pilot loop's wall hours (its session's start to its cost row, which the runner appends at the
    loop's end) and CPU core-hours (the row's cpu_core_hours); one row a loop."""
    t0 = datetime.fromisoformat(start_utc)
    out, seen = [], set()
    for r in rows:
        if not match(r, GLM_BASIS):
            continue
        cell = (r["instance_id"], r["n_val"], r["draw"])
        if cell in seen:
            raise ValueError(f"the GLM-5.3 pilot loop {cell} has more than one cost row; the wall-time basis needs one")
        seen.add(cell)
        wall = (datetime.fromisoformat(r["timestamp_utc"]) - t0).total_seconds() / 3600
        out.append({"loop": f"{cell[0]} n={cell[1]}", "wall_h": wall, "cpu_h": float(r["cpu_core_hours"])})
    return sorted(out, key=lambda x: x["wall_h"])


def glm_wall(pilot: list[dict], factor: float, in_flight: int, slots: int, plans: dict[str, list[int]]) -> dict:
    """The GLM-5.3 block's wall time on the 285H per session plan: a loop at its pilot wall time less its CPU hours,
    plus those hours times the 285H's factor (an estimate leaning long), and at most its pilot wall time (no
    speed-up); a session of S loops takes ceil(S / in_flight) rounds."""
    t = [p["wall_h"] - p["cpu_h"] + factor * p["cpu_h"] for p in pilot]
    t_lo, t_hi, w_hi = min(t), max(t), max(p["wall_h"] for p in pilot)
    cpu_mean = sum(p["cpu_h"] for p in pilot) / len(pilot)
    out = {}
    for name, sizes in plans.items():
        rounds = sum(math.ceil(s / in_flight) for s in sizes)
        out[name] = {"sessions": len(sizes), "sizes": sizes, "loops": sum(sizes), "rounds": rounds,
                     "wall_h_estimate": (rounds * t_lo, rounds * t_hi), "wall_h_upper": rounds * w_hi}
    return {"pilot_loops": pilot, "loop_h_estimate": (t_lo, t_hi), "loop_h_upper": w_hi, "factor": factor,
            "loops_in_flight": in_flight, "slots": slots,
            "slots_busy_mean": in_flight * factor * cpu_mean / ((t_lo + t_hi) / 2), "plans": out}


def m2_block_line(cfg: config.RunConfig, sizes: dict) -> dict:
    """An M2 block's records (K = 300, D2) by the start check's formula for its whole block (a bound): all, and its
    prediction files."""
    start = floor = 0
    for s in cfg.loops:
        lay, k = layout_of(s, sizes)
        start += runner.projected_bytes(s, s.max_attempts + 1, s.K, lay, k)
        floor += runner.projected_bytes(s, s.max_attempts + 1, 0, lay, k)
    return {"loops": len(cfg.loops), "start_gb": start / GB, "predictions_gb": (start - floor) / GB}


def unit_bytes(lay: streams.StreamLayout, t_rows: int = 0) -> int:
    """A gate unit's stored losses (float64 on V, V' and the training rows; float32 on ``t_rows`` T rows) and its
    record allowance."""
    return 8 * (lay.val + lay.val2 + lay.train) + 4 * t_rows + RECORD_BYTES


def n100_line(cfgs: dict, grid_cfg: config.RunConfig, d2_cfg: config.RunConfig, luna: dict, glm: dict, sizes: dict,
              tagging_calls: int, free_gb: float | None) -> dict:
    """The N100's share of the remaining plan on its C: (see the docstring), against its free space less the
    runner's floor."""
    real = list(cfgs["m3-real-greedy"].loops)
    picked = set(common.loop_sample(real, common.REAL_LOOP_SAMPLE_SEED))
    sample = [s for s in real if s.loop_id in picked]
    fs_k, occ = replay.FreshSeedSettings().k, occam.OccamSettings()
    main_b = tuple(common.REAL_SETTINGS["occam"]["main_B"])
    items: dict = {}

    def copy(loops, attempts_of) -> dict:
        text = full = 0
        for s in loops:
            a = attempts_of(s)
            lay, k = layout_of(s, sizes)
            text += a * RECORD_BYTES
            full += runner.projected_bytes(s, a, 0, lay, k)
        return {"text_gb": text / GB, "full_gb": full / GB}

    measured = lambda s: attempts_expected(s, loop_attempts(s, luna, glm))  # noqa: E731
    items["real-copy"] = {"what": f"the {len(sample)} sampled real F1 loops' records, copied off the 285H (the "
                                  "replays read them)", **copy(sample, measured)}
    rep = occ_b = 0
    for s in sample:
        lay, _ = layout_of(s, sizes)
        rep += (s.K + 1) * (fs_k + 1) * unit_bytes(lay)
        occ_b += s.K * (sum(1 for b in main_b if b > 0) * RECORD_BYTES + len(main_b) * occ.k * unit_bytes(lay))
    items["real-replays"] = {"what": f"fresh-seed replay (k = {fs_k}) and training CV on the {len(sample)}-loop real "
                                     "sample: at most K + 1 train.py a loop", "gb": rep / GB}
    # on the 285H's C:, as M2's (Claude's placement, the M3 runbook): not in the N100's need
    h285_gates = {"real-occam": {"what": f"Occam B in {{{', '.join(map(str, main_b))}}}, k = {occ.k}, on the real "
                                         "sample: at most K accepted edits a loop", "gb": occ_b / GB},
                  "real-judge": {"what": f"the judge on the {len(real)} real F1 loops: at most K calls a loop",
                                 "gb": sum(s.K for s in real) * RECORD_BYTES / GB}}
    g = copy(grid_cfg.loops, measured)
    d = copy(d2_cfg.loops, lambda s: s.max_attempts + 1)
    items["grid-d2-copy"] = {"what": f"the grid's {len(grid_cfg.loops)} and D2's {len(d2_cfg.loops)} loops' records, "
                                     "copied off the 285H for the tagging and the audit (D2 at its attempt cap)",
                             "text_gb": g["text_gb"] + d["text_gb"], "full_gb": g["full_gb"] + d["full_gb"]}
    items["tagging"] = {"what": f"the strategy tagging's records ({tagging_calls:,} calls at most)",
                        "gb": tagging_calls * RECORD_BYTES / GB}
    full = streams.FULL_LAYOUT
    items["audit"] = {"what": "the strategy audit's records (its reproductions scored on the full stream, a bound)",
                      "gb": AUDIT_LOOPS * (AUDIT_DESCRIBER_CALLS * RECORD_BYTES
                                           + AUDIT_REPRODUCER_CALLS * unit_bytes(full, full.priv)) / GB}
    fixed = sum(x["gb"] for x in items.values() if "gb" in x)
    need_text = fixed + sum(x["text_gb"] for x in items.values() if "text_gb" in x)
    need_full = fixed + sum(x["full_gb"] for x in items.values() if "full_gb" in x)
    room = None if free_gb is None else free_gb - runner.DISK_FLOOR_GB
    return {"items": items, "h285_gates": h285_gates, "need_text_copies_gb": need_text,
            "need_full_copies_gb": need_full,
            "free_gb": free_gb, "floor_gb": runner.DISK_FLOOR_GB, "room_gb": room,
            "fits_text_copies": None if room is None else need_text <= room,
            "fits_full_copies": None if room is None else need_full <= room}


def project(rows: list[dict], cfgs: dict[str, config.RunConfig], sizes: dict, piece4_usd: float,
            grid_cfg: config.RunConfig, others: dict[str, config.RunConfig], pilot_start: str,
            n100_free_gb: float | None) -> dict:
    """The whole projection (no I/O beyond what the arguments hold)."""
    luna = basis(rows, LUNA_BASIS, by_n=True)
    glm = basis(rows, GLM_BASIS)
    d2 = basis(rows, D2_BASIS)
    if not glm or round(glm["all"].per_loop, 2) != DECISION_B_USD:
        raise ValueError(f"GLM-5.3's pilot rows give {glm['all'].per_loop if glm else None} per loop, not Decision "
                         f"B's ${DECISION_B_USD}")
    pooled = sum(b.usd for b in luna.values()) / sum(len(b.cells) for b in luna.values())
    grid_loops = len(grid_cfg.loops)
    grid_sample = len(common.loop_sample(list(grid_cfg.loops), common.LOOP_SAMPLE_SEED))
    real_loops = list(cfgs["m3-real-greedy"].loops)
    real_sample = len(common.loop_sample(real_loops, common.REAL_LOOP_SAMPLE_SEED))
    blocks = {b: block_projection(c.loops, luna, glm, sizes) for b, c in cfgs.items()}
    gates = gate_items(rows, grid_loops, grid_sample, real_sample, len(real_loops))
    j_usd, j_calls = role_cost(rows, JUDGE_ROWS, "llm-judge")
    tagging_calls = sum(b.calls for b in luna.values()) + sum(b.calls for b in d2.values())
    pend = pending_m2(rows, pooled, j_usd / j_calls, tagging_calls)
    loops_usd = sum(b["expected_usd"] for b in blocks.values())
    gates_usd = sum(g["expected_usd"] for g in gates.values())
    m3_total = loops_usd + gates_usd
    recorded = total(rows)
    recorded_m3 = total(rows, {"milestone": "M3"})
    pending = sum(p["expected_usd"] for p in pend.values())
    cap = budget.MILESTONE_CAPS["M3"]
    rooms = {
        "m3_cap": {"cap_usd": cap, "room_usd": cap - recorded_m3},
        "mvp_cap": {"cap_usd": MVP_CAP_USD, "room_usd": MVP_CAP_USD - recorded - pending},
        "approved_with_piece4": {"approved_usd": PIECES_BEFORE_4_USD, "piece4_usd": piece4_usd,
                                 "room_usd": PIECES_BEFORE_4_USD + piece4_usd - recorded - pending},
    }

    def cost_of(block: str, loops) -> float:
        return sum(loop_cost(s, luna, glm) for s in loops)

    drops = apply_drop_order({b: c.loops for b, c in cfgs.items()}, cost_of, gates_usd, rooms["mvp_cap"]["room_usd"])
    rule = rule_5_5(m3_total, recorded_m3, cfgs["m3-second-proposer"].loops, cost_of, rooms["mvp_cap"]["room_usd"])
    room_now = PIECES_BEFORE_4_USD - recorded - pending
    needed = max(0.0, m3_total - room_now)
    # the guard's sessions, block after block in ORDER, each from the room left after the expected spend of everything
    # before it (the gate calls and the audit included), at piece 4 as approved; GLM-5.3's sessions hold at most its
    # loops in flight, so each runs in one round (a larger session's extra loops would wait for a free place)
    sessions, spent_before = {}, recorded + pending
    glm_before = None
    for item in ORDER:
        if item in blocks:
            x = blocks[item]
            m3_before = spent_before - recorded - pending
            cap_room = cap - recorded_m3 - m3_before
            room = min(PIECES_BEFORE_4_USD + piece4_usd - spent_before, cap_room)
            per = max(x["reservation_per_loop_usd"])
            usd_loop = x["expected_usd"] / x["loops"]
            sizes_ = guard_sessions(x["loops"], per, usd_loop, room,
                                    cfgs[item].loops_in_flight if item == "m3-second-proposer" else None)
            sessions[item] = {"room_usd": room, "reservation_per_loop_usd": per, "usd_per_loop": usd_loop,
                              "loops_first_session": sizes_[0] if sizes_ else 0, "sessions": len(sizes_),
                              "sizes": sizes_, "all_fit": sum(sizes_) == x["loops"]}
            if item == "m3-second-proposer":
                glm_before = {"spent_before_usd": spent_before, "cap_room_usd": cap_room}
            spent_before += x["expected_usd"]
        else:
            spent_before += gates[item]["expected_usd"]
    # GLM-5.3: its sessions under M3's cap alone (whatever piece 4's size), and the smallest piece 4 that lets every
    # session hold the block's loops in flight; its wall time per session plan
    gcfg, gs = cfgs["m3-second-proposer"], sessions["m3-second-proposer"]
    n_glm, per, usd_loop = blocks["m3-second-proposer"]["loops"], gs["reservation_per_loop_usd"], gs["usd_per_loop"]
    cap_room = glm_before["cap_room_usd"]
    plans = {"piece4": gs["sizes"],
             "cap_largest": guard_sessions(n_glm, per, usd_loop, cap_room),
             "cap_in_flight": guard_sessions(n_glm, per, usd_loop, cap_room, gcfg.loops_in_flight)}
    need_room = room_needed(plans["cap_in_flight"], per, usd_loop)
    piece_in_flight = need_room - (PIECES_BEFORE_4_USD - glm_before["spent_before_usd"])
    most = int(cap_room // per)
    glm_sessions = {"cap_room_usd": cap_room, "loops_per_session_at_cap": most,
                    "sessions_static_at_cap": math.ceil(n_glm / most) if most else None,
                    "room_for_in_flight_usd": need_room,
                    "piece4_for_in_flight_usd": piece_in_flight if need_room <= cap_room else None}
    h285 = machines.PROFILES[gcfg.machine]
    wall = glm_wall(pilot_loop_hours(rows, pilot_start), gcfg.loops[0].machine_time_factor, gcfg.loops_in_flight,
                    h285.slots, plans)
    # the sensitivity line: GLM-5.3 at its attempt cap, the real-data loops at +20%
    glm_cap_extra = sum(loop_cost(s, luna, glm) * (s.max_attempts / glm["all"].calls_per_loop - 1)
                        for s in gcfg.loops)
    real_extra = REAL_SENSITIVITY * sum(blocks[b]["expected_usd"] for b in REAL_BLOCKS)
    smallest = min(r["room_usd"] for r in rooms.values())
    m2_lines = {k: m2_block_line(others[k], sizes) for k in ("m2-k300", "m2-d2")}
    sens = {"glm_at_attempt_cap_usd": glm_cap_extra, "real_plus_usd": real_extra, "real_share": REAL_SENSITIVITY,
            "total_usd": m3_total + glm_cap_extra + real_extra,
            "within_smallest_room": m3_total + glm_cap_extra + real_extra <= smallest}
    return {
        "bases": {"luna_by_n": {str(n): b.record() for n, b in sorted(luna.items())},
                  "luna_pooled_usd_per_loop": pooled, "glm_low": glm["all"].record(),
                  "glm_low_by_n": {str(n): b.record() for n, b in sorted(basis(rows, GLM_BASIS, True).items())},
                  "decision_b_usd": DECISION_B_USD, "grid_loops": grid_loops, "grid_sample_loops": grid_sample,
                  "real_sample_loops": real_sample, "judge_usd_per_call": j_usd / j_calls},
        "blocks": blocks, "gates": gates, "pending_m2": pend,
        "m3": {"loops_usd": loops_usd, "gates_usd": gates_usd, "total_usd": m3_total, "recorded_usd": recorded_m3},
        "recorded_usd": recorded, "pending_m2_usd": pending, "rooms": rooms, "smallest_room_usd": smallest,
        "rule_5_5": rule,
        "drop_order": drops,
        "piece4": {"room_now_usd": room_now, "needed_usd": needed, "assumed_usd": piece4_usd,
                   "covers": needed <= piece4_usd, "piece_at_least_usd": needed},
        "sensitivity": sens,
        "sessions": sessions, "glm_sessions": glm_sessions, "glm_wall": wall,
        "archive": archive_line(blocks, m2_lines["m2-k300"], m2_lines["m2-d2"]),
        "c_drive_285h": m2_lines,
        "n100": n100_line(cfgs, grid_cfg, others["m2-d2"], luna, glm, sizes, tagging_calls, n100_free_gb),
    }


def archive_line(blocks: dict, k300: dict, d2: dict) -> dict:
    """The archive drive after M3, at the record's planning figures for what it already takes and M3's prediction
    files (the measured-attempts formula less its floor, an upper bound under prefix scoring); and with D2's and
    K = 300's prediction files by the start check's formula, if the mover moves them there too."""
    preds = sum(b["disk_gb"]["measured"] - b["disk_gb"]["floor"] for b in blocks.values())
    lo = ARCHIVE_M2_PREDICTIONS_GB[0] + ARCHIVE_KEPT_CONTROLS_GB[0] + preds
    hi = ARCHIVE_M2_PREDICTIONS_GB[1] + ARCHIVE_KEPT_CONTROLS_GB[1] + preds
    extra = k300["predictions_gb"] + d2["predictions_gb"]
    return {"drive_gb": ARCHIVE_DRIVE_GB, "m2_predictions_gb": ARCHIVE_M2_PREDICTIONS_GB,
            "kept_controls_gb": ARCHIVE_KEPT_CONTROLS_GB, "m3_predictions_upper_gb": preds,
            "after_m3_gb": (lo, hi), "fits": hi <= ARCHIVE_DRIVE_GB,
            "d2_k300_predictions_gb": {"m2-d2": d2["predictions_gb"], "m2-k300": k300["predictions_gb"]},
            "with_d2_k300_gb": (lo + extra, hi + extra), "fits_with_d2_k300": hi + extra <= ARCHIVE_DRIVE_GB}


# ---------------------------------------------------------------------------------------------------------- output
def usd(x: float) -> str:
    return f"${x:,.2f}"


def gb(x: float) -> str:
    return f"{x:,.1f}"


def hours(x: float) -> str:
    return f"{x:,.0f} h ({x / 24:.1f} days)"


def render(run_id: str, p: dict, costs_source: dict) -> str:
    b, g, r = p["blocks"], p["gates"], p["rooms"]
    m3 = p["m3"]
    drops, piece, rule = p["drop_order"], p["piece4"], p["rule_5_5"]
    gs, gw, glm_s = p["sessions"]["m3-second-proposer"], p["glm_wall"], p["glm_sessions"]
    L = [f"# M3's budget projection: {run_id}", "",
         "Planning arithmetic for piece 4 (M3's spend), PREREG section 5.5's budget rule and the whole-plan disk line. "
         "It reads spend rows, run configs and record sizes only, plus the GLM-5.3 pilot's session start and the "
         "N100's free disk: no loop record, score, label, gate reading or estimand. Made by `analysis/m3_budget.py`.",
         "", "## In plain words", ""]
    L.append(f"- **M3 is expected to cost {usd(m3['total_usd'])}** at the cost per loop already measured: "
             f"{usd(m3['loops_usd'])} for the {sum(x['loops'] for x in b.values())} loops of its four blocks and "
             f"{usd(m3['gates_usd'])} for the paid gate calls on real data and the strategy audit.")
    if not rule["fires"]:
        L.append(f"- **PREREG section 5.5's rule does not fire**: M3's projection, {usd(rule['projected_usd'])} with "
                 f"M3's recorded {usd(m3['recorded_usd'])}, is below its {usd(rule['m3_cap_usd'])} cap. GLM-5.3 is "
                 f"read at its measured {usd(p['bases']['glm_low']['usd_per_loop'])} per loop at effort low "
                 "(Decision B: $1.01).")
    else:
        o = rule["options"]
        L.append(f"- **PREREG section 5.5's rule fires**: M3's projection {usd(rule['projected_usd'])} passes its "
                 f"{usd(rule['m3_cap_usd'])} cap. Claude stops and asks, with the two options section 5.5 names: "
                 f"descoping step 5 (the second-proposer subset {o['step5']['loops_before']} -> "
                 f"{o['step5']['loops_after']} loops; M3 then {usd(o['step5']['projected_usd'])}, "
                 + ("within the cap" if o["step5"]["within_cap"] else "still above the cap")
                 + f") or a cap change of {usd(o['cap_change']['raise_by_usd'])} "
                 + ("within the $500 total." if o["cap_change"]["within_mvp_total"] else
                    "(above the $500 total's room)."))
    L.append(f"- **Piece 4.** The approved pieces before it ({usd(PIECES_BEFORE_4_USD)}) have "
             f"{usd(piece['room_now_usd'])} left after the recorded {usd(p['recorded_usd'])} and the approved M2 items "
             f"still to spend ({usd(p['pending_m2_usd'])}: K = 300 and the strategy tagging). M3 needs "
             f"{usd(piece['needed_usd'])} beyond that, so piece 4, approved at {usd(piece['assumed_usd'])} on "
             "2026-11-11, "
             + ("covers it; the rest is headroom for the spend guard, not expected spend." if piece["covers"] else
                f"does not cover it; a piece of at least {usd(piece['piece_at_least_usd'])} would. That is a question "
                "of piece 4's size for the researcher, not a reason to descope."))
    L.append("- **PREREG section 9.7's drop order takes no step**: M3 is within the MVP cap's room."
             if not drops["needed"] else
             "- **PREREG section 9.7's drop order would be needed** (the MVP cap; a proposal: Claude stops and asks; "
             "nothing is cut): " + "; ".join(f"step {s['step']} {'taken' if s['taken'] else 'skipped'}"
                                             for s in drops["steps"]) + ".")
    worst = max(b.values(), key=lambda x: x["disk_gb"]["start"])
    L.append(f"- **Spend guard.** The runner reserves each loop's worst case, about "
             f"{usd(gs['reservation_per_loop_usd'])} a GLM-5.3 loop and "
             f"{usd(max(b['m3-real-greedy']['reservation_per_loop_usd']))} a luna loop, so every block runs in sessions "
             f"the guard fits. At piece 4 as approved GLM-5.3 runs in {gs['sessions']} sessions of "
             f"{gs['loops_first_session']} loops down to {(gs['sizes'] or [0])[-1]}, each of at most its "
             f"{gw['loops_in_flight']} loops in flight, and smaller where a session's spend has come off the room for "
             f"the next or the block's loops run out; under M3's cap, whatever piece 4's size, at least "
             f"{glm_s['sessions_static_at_cap']} (at most {glm_s['loops_per_session_at_cap']} loops a session; "
             f"{gw['plans']['cap_largest']['sessions']} once each session's spend comes off the room). Its wall time "
             "on the 285H is estimated below per session plan.")
    L.append(f"- **Disk.** On the 285H's C: the start check reserves up to {gb(worst['disk_gb']['start'])} GB for a "
             "whole block, so blocks run in sessions sized to it. Placement is the researcher's answer of 2026-11-11 "
             "(decision 1), as D2's and K = 300's: paid M3 runs on C: in sessions sized to the start check, prediction "
             "files moved to R: after each block (decisions 2026-11-09 (afternoon), item 1(d)). The N100's line is "
             "below.")
    L += ["", "## Per block (block order of 2026-11-08 (night))", "",
          "| Block | Loops | $ per loop (basis) | Expected $ | Runner's reservation $ | Disk, start check GB | "
          "Disk, measured attempts GB | of it prediction files GB | Floor GB |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for bid, x in b.items():
        cfg_name, what = BLOCKS[bid]
        per = ", ".join(f"n={n}: {c}" for n, c in x["loops_by_n"].items())
        basis_txt = ("GLM-5.3 low, pooled" if bid == "m3-second-proposer" else "luna grid at the loop's n")
        dg = x["disk_gb"]
        L.append(f"| {what} (`{cfg_name}`) | {x['loops']} ({per}) | {usd(x['expected_usd'] / x['loops'])} "
                 f"({basis_txt}) | {usd(x['expected_usd'])} | {usd(x['reservation_usd'])} | {gb(dg['start'])} | "
                 f"{gb(dg['measured'])} | {gb(dg['measured'] - dg['floor'])} | {gb(dg['floor'])} |")
    tot_d = {k: sum(x["disk_gb"][k] for x in b.values()) for k in ("start", "measured", "floor")}
    L.append(f"| **The four blocks** | {sum(x['loops'] for x in b.values())} | | **{usd(m3['loops_usd'])}** | "
             f"{usd(sum(x['reservation_usd'] for x in b.values()))} | {gb(tot_d['start'])} | {gb(tot_d['measured'])} | "
             f"{gb(tot_d['measured'] - tot_d['floor'])} | {gb(tot_d['floor'])} |")
    L += ["", "## Paid gate calls booked to M3, and the strategy audit", "",
          "| Item | Source loops | Basis | Expected $ |", "|---|---:|---|---:|"]
    for gid, x in g.items():
        L.append(f"| {x['what']} | {x['source_loops']} | {x['basis']} | {usd(x['expected_usd'])} |")
    L.append(f"| **Gate calls and audit** | | | **{usd(m3['gates_usd'])}** |")
    s = p["sensitivity"]
    L += ["", f"**M3 in total: {usd(m3['total_usd'])}.** The audit's own worst-case reservation is "
          f"{usd(g['strategy-audit']['reservation_usd'])}; the real judge's and Occam's depend on the accepted edits, "
          "and their runners reserve them at run time (`gates.paid`).", "",
          f"*Sensitivity (not a projection):* GLM-5.3 at its 150-attempt cap adds {usd(s['glm_at_attempt_cap_usd'])} "
          f"and the real-data loops at +{s['real_share']:.0%} add {usd(s['real_plus_usd'])}: M3 would be "
          f"{usd(s['total_usd'])}, " + ("within" if s["within_smallest_room"] else "above")
          + f" the smallest room below ({usd(p['smallest_room_usd'])}).", "",
          "## Caps, rooms and the three readings", "",
          f"- Recorded spend: {usd(p['recorded_usd'])} in all, {usd(m3['recorded_usd'])} of it M3 "
          f"(`{costs_source['path']}`"
          + (f" at `{costs_source['commit'][:12]}`" if costs_source.get("commit") else "")
          + f", {costs_source['rows']:,} rows; per row the larger of list and billed).",
          f"- Approved M2 items still to spend: K = 300 {usd(p['pending_m2']['k300']['expected_usd'])} "
          f"(its recorded rows {usd(p['pending_m2']['k300']['recorded_usd'])}); the strategy tagging "
          f"{usd(p['pending_m2']['tagging']['expected_usd'])} (an upper bound: every luna call of the grid and D2).", "",
          "| Limit | Cap or pieces | Room for M3 | What passing it means |", "|---|---:|---:|---|",
          f"| M3's cap | {usd(r['m3_cap']['cap_usd'])} | {usd(r['m3_cap']['room_usd'])} | PREREG section 5.5's rule: "
          "stop and ask; descoping step 5 or a cap change |",
          f"| The MVP cap (PLAN section 13), less the pending M2 items | {usd(r['mvp_cap']['cap_usd'])} | "
          f"{usd(r['mvp_cap']['room_usd'])} | PREREG section 9.7's drop order, proposed step by step |",
          f"| The approved pieces before piece 4, plus piece 4 as approved, less the pending M2 items | "
          f"{usd(r['approved_with_piece4']['approved_usd'])} + {usd(r['approved_with_piece4']['piece4_usd'])} | "
          f"{usd(r['approved_with_piece4']['room_usd'])} | a question of piece 4's size; no descoping |", "",
          f"M3's projection is {usd(m3['total_usd'])}; the smallest room is {usd(p['smallest_room_usd'])}.", ""]
    o = rule["options"]
    step5 = (f"step 5 ({o['step5']['loops_before']} -> {o['step5']['loops_after']} GLM-5.3 loops; M3 then "
             f"{usd(o['step5']['projected_usd'])})")
    L.append(f"- *Section 5.5's rule* fires: stop and ask; the options are {step5} or a cap change of "
             f"{usd(o['cap_change']['raise_by_usd'])}. Step 4 is not this rule's option." if rule["fires"] else
             f"- *Section 5.5's rule* does not fire. Were it to fire, the options would be {step5} or a cap change; "
             "step 4 is not this rule's option.")
    if not drops["needed"]:
        L.append("- *Section 9.7's drop order* takes no step.")
    else:
        L.append("- *Section 9.7's drop order*, one step at a time (a proposal; Claude stops and asks):")
        for st in drops["steps"]:
            L.append(f"  - step {st['step']} ({st['text']}): " + (
                f"{st['block']} {st['loops_before']} -> {st['loops_after']} loops, M3 then "
                f"{usd(st['total_after_usd'])}" if st["taken"] else st["why"]))
        L.append("  - Within the room after these steps." if drops["fits_after"] else
                 "  - Still above the room after every step: stop and ask.")
    L.append(f"- *Piece 4*: {usd(piece['needed_usd'])} needed beyond the approved pieces before it; "
             + (f"piece 4, approved at {usd(piece['assumed_usd'])}, covers it." if piece["covers"] else
                f"a piece of at least {usd(piece['piece_at_least_usd'])} would cover it (a piece-size question)."))
    L.append("- Never cut: " + "; ".join(NEVER_CUT) + ".")
    L += ["", "## Sessions under the runner's spend guard", "",
          "At piece 4 as approved, the room left before each block after the earlier blocks' expected spend, and the "
          "sessions the guard allows in turn: each holds the loops whose worst-case reservations fit in the room left, "
          "and the room then falls by those loops' expected spend (the guard reads the recorded spend). The lists are "
          "committed at launch from the room the runner then reports, and C:'s start check may split them further. "
          "GLM-5.3's sessions hold at most its loops in flight, so each runs in one round.",
          "", "| Block | Room before it | Reservation a loop | Sessions | Loops a session |",
          "|---|---:|---:|---:|---|"]
    for bid, x in p["sessions"].items():
        sizes = x["sizes"]
        txt = (", ".join(map(str, sizes)) if len(sizes) <= 6 else
               f"{sizes[0]} falling to {sizes[-1]} ({', '.join(map(str, sizes))})")
        L.append(f"| `{BLOCKS[bid][0]}` | {usd(x['room_usd'])} | {usd(x['reservation_per_loop_usd'])} | "
                 f"{x['sessions'] if x['all_fit'] else str(x['sessions']) + ' (not all fit)'} | {txt or 'none fits'} |")
    plan_names = {"piece4": f"piece 4 at {usd(piece['assumed_usd'])} (the guard's sessions above)",
                  "cap_largest": "M3's cap alone, sessions as large as the guard allows",
                  "cap_in_flight": f"M3's cap alone, sessions of at most {gw['loops_in_flight']} loops "
                                   "(the block's loops in flight)"}
    pl = gw["plans"]
    walls = ", ".join(f"{x['wall_h']:.1f} h" for x in gw["pilot_loops"])
    cpus = ", ".join(f"{x['cpu_h']:.1f}" for x in gw["pilot_loops"])
    L += ["", "## GLM-5.3: sessions and wall time (proposal 6)", "",
          f"- **The floor.** Under M3's $250 cap the room before the block is {usd(glm_s['cap_room_usd'])} whatever "
          f"piece 4's size, so a session holds at most {glm_s['loops_per_session_at_cap']} loops at "
          f"{usd(gs['reservation_per_loop_usd'])} each: at least {glm_s['sessions_static_at_cap']} sessions even with "
          f"unlimited headroom, and {pl['cap_largest']['sessions']} once each session's own expected spend comes off "
          "the room before the next.",
          f"- **Headroom, not spend.** A piece 4 of at least {usd(glm_s['piece4_for_in_flight_usd'])} would let every "
          f"session hold the block's {gw['loops_in_flight']} loops in flight: "
          f"{pl['cap_in_flight']['sessions']} sessions. The expected spend is the same."
          if glm_s["piece4_for_in_flight_usd"] is not None else
          "- **Headroom.** No piece lets every session hold the block's loops in flight under M3's cap.",
          f"- **The wall-time basis.** The pilot's 4 loops ran in one session on the N100 at factor 1 (4 in flight on "
          f"3 slots): {walls} of wall time and {cpus} CPU core-hours a loop. On the 285H "
          f"(factor {gw['factor']}) a loop is estimated at {gw['loop_h_estimate'][0]:.1f}-"
          f"{gw['loop_h_estimate'][1]:.1f} h (the wall time less the CPU hours, plus the CPU hours x "
          f"{gw['factor']}), at most {gw['loop_h_upper']:.1f} h (the pilot's own, no speed-up). "
          f"{gw['loops_in_flight']} loops at once keep about {gw['slots_busy_mean']:.1f} of the 285H's "
          f"{gw['slots']} slots busy on average, so a session of up to {gw['loops_in_flight']} loops takes one "
          "round of a loop's wall time.", "",
          "| Session plan | Sessions | Rounds | Wall time, estimate | At most |", "|---|---:|---:|---:|---:|"]
    for name, x in pl.items():
        lo, hi = x["wall_h_estimate"]
        L.append(f"| {plan_names[name]} | {x['sessions']} | {x['rounds']} | {lo:,.0f}-{hi:,.0f} h "
                 f"({lo / 24:.1f}-{hi / 24:.1f} days) | {hours(x['wall_h_upper'])} |")
    L += ["", "The gaps between sessions are not in these figures, nor is any wait for the 285H. Within the block "
          "the sessions run back to back, and its cost rows go in one PR at its end (the researcher's answer of "
          "2026-11-11, decision 2).", ""]
    a, k3, d2, n1 = p["archive"], p["c_drive_285h"]["m2-k300"], p["c_drive_285h"]["m2-d2"], p["n100"]
    L += ["## The whole-plan disk line", "",
          "The figures are the runner's own formula (`runner.projected_bytes`), not measurements.", "",
          "**The 285H** (live free space is not read on either drive: results/decisions.md, 2026-11-09 (afternoon), "
          "until the mover has run, disk outcomes are reported as pass or refuse).",
          "- **C: (paid runs).** Placement, the researcher's answer of 2026-11-11 (decision 1), as D2's and K = 300's: "
          "paid M3 runs on C: in sessions sized to the start check, prediction files moved to R: after each block "
          "(decisions 2026-11-09 (afternoon), item 1(d), \"M3 is placed the same way\"; the before-M3 amendment draft, "
          "which read it as junctions to the archive drive, is changed to match). The runner's start check reads C: "
          "and refuses a session unless free "
          "space covers the session's projection, the live runners' projections and the "
          f"{runner.DISK_FLOOR_GB:.0f} GB floor. A whole block's start reservation is "
          + ", ".join(f"{gb(x['disk_gb']['start'])} GB ({BLOCKS[bid][0]}, {gb(x['disk_per_loop_start_gb'])} GB a loop)"
                      for bid, x in b.items())
          + f". K = 300's and D2's records also sit on C: (item 1(b)), at most {gb(k3['start_gb'])} GB "
          f"(K = 300, {k3['loops']} loops) and {gb(d2['start_gb'])} GB (D2, {d2['loops']} loops) by the start check's "
          f"formula for each whole block, {gb(k3['predictions_gb'])} and {gb(d2['predictions_gb'])} GB of it "
          "prediction files, until the mover moves those. The real-data judge's and Occam's records, at most "
          f"{gb(sum(x['gb'] for x in n1['h285_gates'].values()))} GB, also sit on C: (Claude's placement, the M3 "
          "runbook). The starter caches and the real-data streams are not counted.",
          f"- **R: (the archive drive, {gb(a['drive_gb'])} GB).** M3's prediction files, at most "
          f"{gb(a['m3_predictions_upper_gb'])} GB by the formula at the measured attempts (an upper bound under prefix "
          "scoring, where only stage-B proposals keep one), beside M2's moved prediction files "
          f"({gb(a['m2_predictions_gb'][0])}-{gb(a['m2_predictions_gb'][1])} GB) and the kept controls "
          f"({gb(a['kept_controls_gb'][0])}-{gb(a['kept_controls_gb'][1])} GB), both the record's planning estimates: "
          f"{gb(a['after_m3_gb'][0])}-{gb(a['after_m3_gb'][1])} GB, "
          + ("within its size" if a["fits"] else "above its size: stop and ask")
          + f". With D2's and K = 300's prediction files moved there too ({gb(a['d2_k300_predictions_gb']['m2-d2'])} "
          f"and {gb(a['d2_k300_predictions_gb']['m2-k300'])} GB by the start check's formula): "
          f"{gb(a['with_d2_k300_gb'][0])}-{gb(a['with_d2_k300_gb'][1])} GB, "
          + ("within its size." if a["fits_with_d2_k300"] else "above its size: stop and ask."), "",
          "**The N100 (C:).** Its share of the remaining plan, by formula (accepted edits bounded by K a loop; no "
          "acceptance count is read):", "", "| Item | GB |", "|---|---:|"]
    for key, x in n1["items"].items():
        val = (f"{gb(x['text_gb'])} (text) / {gb(x['full_gb'])} (all but prediction files)" if "text_gb" in x
               else gb(x["gb"]))
        L.append(f"| {x['what']} | {val} |")
    L.append(f"| **Need, text-only copies / full copies** | **{gb(n1['need_text_copies_gb'])} / "
             f"{gb(n1['need_full_copies_gb'])}** |")
    if n1["free_gb"] is None:
        L += ["", "The N100's free space was not read (the record was not made on the N100)."]
    else:
        L += ["", f"Free on the N100's C: when this record was made: {gb(n1['free_gb'])} GB, less the runner's "
              f"{n1['floor_gb']:.0f} GB floor: {gb(n1['room_gb'])} GB. With text-only copies the need "
              + ("fits" if n1["fits_text_copies"] else "does not fit") + "; copying everything but the prediction "
              "files " + ("fits too." if n1["fits_full_copies"] else
                          "does not, so Claude proposes that the copies off the 285H take the text files only (the "
                          "code, replies and records the tagging, the audit, the replays and the judge read), not "
                          "the score arrays.")]
    L += ["", "- Not counted on the N100: the draw streams a gate session holds while it runs (released at its end "
          "unless kept), Docker images, the TabICL anchor's outputs, and the M2 records already there (in the free "
          "space as read).", "- Not counted anywhere: the gated loops' gate-unit files (a few kB a unit).", "",
          "## The measured bases", "",
          "| Basis | Rows | Loops | $ | $ per loop | Calls per loop |", "|---|---:|---:|---:|---:|---:|"]
    for n, x in p["bases"]["luna_by_n"].items():
        L.append(f"| gpt-6-luna, F1 grid, n = {n} | {x['rows']} | {x['loops']} | {usd(x['usd'])} | "
                 f"${x['usd_per_loop']:.4f} | {x['calls_per_loop']:.1f} |")
    x = p["bases"]["glm_low"]
    L.append(f"| GLM-5.3 at low, its pilot (both n) | {x['rows']} | {x['loops']} | {usd(x['usd'])} | "
             f"${x['usd_per_loop']:.4f} | {x['calls_per_loop']:.1f} |")
    for n, x in p["bases"]["glm_low_by_n"].items():
        L.append(f"| GLM-5.3 at low, its pilot, n = {n} | {x['rows']} | {x['loops']} | {usd(x['usd'])} | "
                 f"${x['usd_per_loop']:.4f} | {x['calls_per_loop']:.1f} |")
    L += ["", f"The grid's pooled cost per loop is ${p['bases']['luna_pooled_usd_per_loop']:.4f} (K = 300's basis). "
          f"The M2 loop sample holds {p['bases']['grid_sample_loops']} of the {p['bases']['grid_loops']} grid loops; "
          f"the real one {p['bases']['real_sample_loops']} of the 120 real F1 loops.", "",
          "## Notes", "",
          f"- Decision C's figures in the amendment draft ({DECISION_C_DRAFT}) are superseded by this record's upper "
          "bound.",
          "- Earlier versions, none merged: this record's first version counted the real-data judge and Occam on "
          "the N100 and copied all 120 real F1 loops' records there; m3-budget-20261111b read piece 4 as proposed "
          "($100), the placement as pending and GLM-5.3's sessions as large as the guard allows; and "
          "m3-budget-20261111 cited item 1(b) for the placement, had no N100 line and counted GLM-5.3's sessions as "
          "60 loops over the first session's size.",
          "- The placement of M3's records on the 285H is the researcher's answer of 2026-11-11 (decision 1); the "
          "configs say the same.", "",
          "## What this does not show", "",
          "- The real-data loops' own cost per loop: none has run. Their prompts carry a longer data summary (up to "
          "54 columns), so their cost per loop may differ from the SCM grid's; it is not measured (the sensitivity "
          "line above takes +20%).",
          "- GLM-5.3's cost on the 285H at 0.292 and on the six instances: its $1.01 comes from 4 loops on the N100 "
          "at factor 1, on two other instances, full-scored there. The block's first loops are read against P4's cost "
          "bar.",
          "- The gate calls' cost on real data: M2's judge and Occam spend per source loop is carried over; real "
          "accepted edits per loop may differ from the grid's. Their rates include M2's judge and Occam pilot rows.",
          "- The strategy audit's cost per call comes from M2's edit-level Occam calls; its describer sees the whole "
          "starter-to-incumbent diff, so its calls may be longer.",
          "- Compute: CPU is $0 (no rented compute) and is not projected here; time is estimated for GLM-5.3's block "
          "only, from 4 pilot loops on another machine.",
          "- Calls of unknown cost stay at their worst-case price in the rows, so the measured figures lean high.",
          "- The disk figures are formulas, not measurements, and the archive figures beside M3's are the record's "
          "estimates."]
    return LF.join(L) + LF


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in (sorted(x) if isinstance(x, set) else x)]
    if isinstance(x, float):
        return round(x, 6)
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--costs-rev", default=None, help="read results/costs.csv at this git revision (default: the "
                                                      "working tree's file)")
    ap.add_argument("--piece4-usd", type=float, default=PIECE4_USD)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    started, t0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    rows, source = read_costs(a.costs_rev)
    inp = load_inputs()
    free = n100_free_disk_gb()
    disk_read = {"host": "n100" if free is not None else None, "path": "C:/", "free_gb": free,
                 "read_utc": datetime.now(timezone.utc).isoformat() if free is not None else None}
    p = project(rows, inp["cfgs"], inp["sizes"], a.piece4_usd, inp["grid"], inp["others"], inp["pilot_start"], free)
    out = a.out or OUT_ROOT / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(render(a.run_id, p, source), encoding="utf-8", newline=LF)
    gs = git_state()
    inputs = {"costs_csv": source,
              "configs": {c.path and Path(c.path).name: c.sha256 for c in inp["cfgs"].values()},
              "grid_config": {GRID_CONFIG.name: inp["grid"].sha256},
              "other_configs": {Path(c.path).name: c.sha256 for c in inp["others"].values()},
              "glm_pilot_sessions": {GLM_PILOT_SESSIONS.relative_to(REPO_ROOT).as_posix():
                                     sha256_bytes(GLM_PILOT_SESSIONS.read_bytes()),
                                     "start_utc": inp["pilot_start"]},
              "n100_disk": disk_read,
              "real_check": {REAL_CHECK.relative_to(REPO_ROOT).as_posix(): sha256_bytes(REAL_CHECK.read_bytes())},
              "instance_cards": {i: sha256_bytes((INSTANCES / f"{i}.json").read_bytes())
                                 for i in sorted(k for k in inp["sizes"] if k.startswith("pool-"))}}
    meta = {"experiment": "m3-budget", "run_id": a.run_id, "milestone": "M3", "git_commit": gs["git_commit"],
            "git_dirty": gs["git_dirty_tracked"], "git_untracked_code": gs["git_untracked_code"],
            "prereg_version": sha256_bytes(PREREG.read_bytes()), "inputs": inputs,
            "params": {"piece4_usd": a.piece4_usd, "decision_b_usd": DECISION_B_USD, "mvp_cap_usd": MVP_CAP_USD,
                       "approved_usd": llm.APPROVED_USD, "pieces_before_4_usd": PIECES_BEFORE_4_USD,
                       "m3_cap_usd": budget.MILESTONE_CAPS["M3"],
                       "reserve_factor": budget.RESERVE_FACTOR, "disk_floor_gb": runner.DISK_FLOOR_GB,
                       "record_bytes": RECORD_BYTES, "real_sensitivity": REAL_SENSITIVITY},
            "projection": jsonable(p),
            "what_is_read": ("spend rows, run configs, record sizes, the GLM-5.3 pilot's session start and the N100's "
                             "free disk; no outcome"),
            "tokens": 0, "cost_usd": 0.0, "cpu_seconds": round(time.process_time() - t0, 3), "raw_log": None,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "completed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
