"""The paid path's ledger, guards, reconciliation and costs.csv batching (design §7.2, §7.3, §8.3).

- **Ledger** ``results/raw/loops/<run_id>/ledger.jsonl`` (``records.append_jsonl``: fsync per line, one writer lock
  per path) is the source of truth. Its first line is the run header (run id, milestone). One record per call, keyed
  by the call id ``<loop_id>/a<a>/<try>`` and idempotent by it: ``call`` (a 200 response, priced from its usage),
  ``call_unknown`` (possibly billed with no usage: 408, 5xx, a post-send transport error, a crash during the call, a
  bad response without usage; priced at the worst case) or ``call_failed`` (unbilled: 429, other 4xx, a pre-send
  network error; $0). Each record's ``cost_usd`` is the spend it adds: the larger of the list cost and the
  provider's cost.
- **costs.csv** batching is two-phase and idempotent: ledger ``batch_pending`` (with the rows) → append the rows
  (their notes carry ``batch <id> row j/n``) → ledger ``batch_committed``. One batch per (loop, session); its rows
  are split by (provider, model, priced tier, effort). A row's billed estimate is the sum of its records'
  ``cost_usd``, so batching never lowers recorded spend. ``cpu_core_hours`` (on the batch's first row) is the CPU of
  the committed attempts whose calls the batch holds. A gate run's calls (ledger loop ids ``gate-…``,
  ``gates.paid.CallSpec``) go in one batch per session instead, its rows split by role as well, with nothing per loop
  or per edit (decisions 2026-10-27, C: a gate's source loops are accepted edits' loops, so a row per loop would show
  per-loop acceptance): ``instance_id``, ``n_val`` and ``draw`` blank, and notes that name the gate, the run, the
  session's start and the role but no call id; a role's ``cpu_core_hours`` is the CPU the gate passes for it (its
  session's sandbox units; ``Budget.batch``). costs.csv is read through ``llm.csv_rows`` (a torn last line
  is not a row) and written through ``llm.append_rows`` (one fsynced write; a torn last line is cut first). A
  ledger append that fails re-reads the ledger from disk, so a line that reached the disk is never batched twice.
- **Start-up reconciliation** (``Budget.reconcile``; every paid session, and ``runner reconcile``), in order:
  (1) every stored response without a ledger record gets a ``call`` priced from its stored usage (an unreadable one
  a worst-case ``call_unknown``); (2) every persisted request try with no response and no ledger record gets a
  worst-case ``call_unknown``; (3) every pending batch is committed, after appending whichever of its rows costs.csv
  lacks (a torn row is lacking); (4) every unbatched call is batched. ``reconcile_attempt`` does (1) and (2) for one
  attempt; the loop also calls it before reusing a stored response.
- **Spend** = costs.csv (per row, the larger of list and billed) + every run's ledger calls not in a committed
  batch (a batch whose rows are appended but not committed counts twice, the safe direction). A committed batch
  whose rows costs.csv no longer holds (``lost_batches``: for example a checkout that restored an older costs.csv)
  counts as unbatched, and a paid start refuses until costs.csv has them again.
- A 200 response that reports no input tokens (``llm.USAGE_MISSING``) has an unknown cost: a bad response gets a
  worst-case ``call_unknown``, a usable or mismatched one a ``call`` priced at the call's hard bound.
- **Hard guard before each call**: spend + in-flight bounds + this call's bound ≤ min(``llm.APPROVED_USD``,
  ``max_usd``), and the milestone's spend + the same ≤ its hard cap (``MILESTONE_CAPS``, PLAN §13; $110 for M1 from
  2026-10-22).
  A call's bound prices its prompt bytes as tokens (one token per byte at most) plus ``TEMPLATE_TOKENS`` for the
  chat template's own tokens, and max_tokens of output, at the dearest price known for the model (every tier in the
  price table, requested or not; B7), and at the dearest other model the provider prices, since a reply that returns
  one is recorded at the dearer of the two (``guard_bound_usd``, ``llm.reply_bound_usd``; twice max tokens for a model
  whose token convention is not verified). A call's worst-case record (a kill, a possibly billed error, no usage)
  stays at the requested model (``hard_bound_usd``).
- **Planning guard before a run**: the same limits against spend + Σ_loops (max_attempts − attempts done) x the
  worst call x ``RESERVE_FACTOR``, the worst call at ``PLANNING_INPUT_TOKENS`` (2 bytes per token at the prompt cap)
  priced at the requested tier (B6). A response served at another tier stops nothing (the researcher's decision of
  2026-10-05, step-4b B1): it is priced at the tier it was served at and counted (``tier_mismatch`` on its ledger
  record, ``tier_mismatches``); calls at a dearer tier can outrun the planning reservation, never the hard guard,
  which prices every call at the dearest tier.
- **API conditions** (``ApiState``, §7.2): a config error (other 4xx) soft-stops the runner (``"api config"``); more
  than 5 possibly-billed failures in a loop or 30 in a session (``"api errors"``); 3 model mismatches in a session
  (``"model mismatch"``). Tier mismatches are counted, never a stop (B1). Pre-send network errors never count; they
  set ``network_down`` for the session's gate.
- **One paid runner at a time** on the machine: ``results/raw/loops/paid.lock`` (``records.take_lock``).
"""

from __future__ import annotations

import os
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from bottomless.seeds import REPO_ROOT

from . import llm, prompt, providers, records

RAW_ROOT = REPO_ROOT / "results" / "raw" / "loops"  # every paid run's ledger, and paid.lock
CALL_TYPES = ("call", "call_unknown", "call_failed")
BILLED_TYPES = ("call", "call_unknown")
# PLAN §13 hard caps per phase (the MVP's $500 overall cap binds before their sum); M1 raised from $40 to $50 on
# 2026-10-08 (researcher's decision: the runner's worst-case reservations, not expected spend, made the approved order
# not fit), from $50 to $70 on 2026-10-20 (results/decisions.md 2026-10-20, D2: the second-proposer diagnostic and
# its pilot are booked as M1), and from $70 to $110 on 2026-10-22 (results/decisions.md 2026-10-22: the researcher's
# spend approval for the second-proposer pilot, GLM-5.3 at low, about $64 reserved for its 4 loops); the MVP's $500
# cap is unchanged. M4 raised from $40 to $120 on 2026-11-30 (the researcher's spend answer "yes on Sonnet", chat,
# 07:11 UTC; results/decisions.md, 2026-11-30 (later)): the exploratory Sonnet 5.5 arm's smoke calls and its 2-loop pilot,
# at most $120 together; the runner holds about $111.09 for the pilot's 2 loops at its start, and this cap is the
# hard ceiling for both. M4 raised from $120 to $270 on 2026-11-30 (the researcher's spend answer "yes on option 2 set
# up this way", chat, 21:20 UTC, asked alone; results/decisions.md, 2026-11-30 (night)): the Sonnet arm's block, option
# 2, its 58 loops after the pilot in 29 sessions of 2 (harness/configs/m4-sonnet-opt2.json), expected about $120-150;
# the runner holds about $55.54 a loop at each session's start, and this cap is the block's hard ceiling with the
# approved total (llm.APPROVED_USD, $500 with piece 5)
MILESTONE_CAPS = {"M0": 15.0, "M1": 110.0, "M2": 320.0, "M3": 250.0, "M4": 270.0}
RESERVE_FACTOR = 1.1
TEMPLATE_TOKENS = 256  # tokens a chat template or a provider's hidden preamble adds beyond the prompt's bytes
PLANNING_INPUT_TOKENS = prompt.PROMPT_MAX_BYTES // 2  # 36,250: at least 2 bytes per token on average
LEDGER = "ledger.jsonl"
PAID_LOCK = "paid.lock"
GATE_LOOP_PREFIX = "gate-"  # a gate call's ledger loop id: "gate-<gate>/<source run>/<source loop>" (gates.paid)


class SoftStop(RuntimeError):
    """No new calls: an API condition soft-stopped the runner."""

    def __init__(self, reason: str):
        super().__init__(f"soft stop: {reason}")
        self.reason = reason


class PaidLockHeld(RuntimeError):
    """Another live paid runner holds paid.lock."""


def call_id(loop_id: str, a: int, i: int) -> str:
    return f"{loop_id}/a{a}/{i}"


def milestone_cap(milestone: str) -> float:
    try:
        return MILESTONE_CAPS[milestone]
    except KeyError:
        raise llm.BudgetExceeded(f"no hard cap for milestone {milestone!r} (PLAN §13); refusing paid calls") from None


def hard_bound_usd(p, prompt_bytes: int) -> float:
    """The most one call of ``ProposerSpec`` p with a prompt of ``prompt_bytes`` UTF-8 bytes can cost."""
    return llm.worst_case_usd(p.model, 1, int(prompt_bytes) + TEMPLATE_TOKENS, p.max_tokens, providers.get(p.provider))


def guard_bound_usd(p, prompt_bytes: int) -> float:
    """What the hard per-call guard holds in flight for a call of ``ProposerSpec`` p: the most its reply can be
    recorded at, a reply that returns another model this provider prices included (``llm.reply_bound_usd``)."""
    return llm.reply_bound_usd(p.model, int(prompt_bytes) + TEMPLATE_TOKENS, p.max_tokens, providers.get(p.provider))


def worst_call_usd(p) -> float:
    """The planning bound of one call (§7.3): ``PLANNING_INPUT_TOKENS`` (+ the template allowance) at the dearest
    input rate and max_tokens of output, at the requested tier (B6; the hard guard prices the dearest tier), times
    the provider's dearest geo multiplier where it has a table (``Provider.geo_max``)."""
    prov = providers.get(p.provider)
    pr = llm.price(p.model, p.tier, prov)
    worst = ((PLANNING_INPUT_TOKENS + TEMPLATE_TOKENS) * pr.input_max() + p.max_tokens * pr.output) / 1e6
    return worst * prov.geo_max() if prov.geo_multipliers else worst


def dearest_tier(p) -> str:
    """The pinned tier a worst case of ``ProposerSpec`` p is priced at."""
    prov = providers.get(p.provider)

    def worst(t: str) -> float:
        pr = prov.price(p.model, t)
        return PLANNING_INPUT_TOKENS * pr.input_max() + p.max_tokens * pr.output

    return max(prov.tiers(p.model), key=worst) if prov.tiers(p.model) else (p.tier or "default")


def cost(rec: dict) -> float:
    return float(rec.get("cost_usd") or 0.0)


# the API conditions of a session ----------------------------------------------------------------------------------
class ApiState:
    def __init__(self, max_loop_failures: int = 5, max_session_failures: int = 30, max_mismatches: int = 3):
        self._lock = threading.Lock()
        self.max_loop, self.max_session, self.max_mismatches = max_loop_failures, max_session_failures, max_mismatches
        self.loop_failures: Counter = Counter()
        self.session_failures = 0
        self.mismatches = 0
        self.tier_mismatches = 0
        self.config_error: str | None = None
        self.network_down = False

    def failure(self, loop_id: str) -> None:
        """A possibly-billed failure (408, 5xx, post-send transport error, bad response)."""
        with self._lock:
            self.loop_failures[loop_id] += 1
            self.session_failures += 1

    def mismatch(self) -> None:
        with self._lock:
            self.mismatches += 1

    def tier_mismatch(self) -> None:
        """Counted for the session (B1: recorded and reported, never a stop)."""
        with self._lock:
            self.tier_mismatches += 1

    def set_config_error(self, detail: str) -> None:
        with self._lock:
            self.config_error = self.config_error or detail[:300]

    def set_network(self, down: bool) -> None:
        with self._lock:
            self.network_down = down

    def stop_reason(self) -> str | None:
        with self._lock:
            if self.config_error:
                return "api config"
            if self.session_failures > self.max_session or any(v > self.max_loop for v in self.loop_failures.values()):
                return "api errors"
            if self.mismatches >= self.max_mismatches:
                return "model mismatch"
            return None


# the ledger -------------------------------------------------------------------------------------------------------
class Ledger:
    """One run's ledger. ``owner`` (the run's runner, under its run lock or paid.lock) opens it for appends and
    repairs a torn tail; a reader only reads committed lines. Loop threads append while the guard and the heartbeat
    read, so every read takes the ledger's lock and returns a copy."""

    def __init__(self, path: Path, owner: bool = True):
        self.path, self.owner = Path(path), owner
        self._lock = threading.Lock()
        if owner:
            records.open_jsonl(self.path)
        self._load()

    def _load(self) -> None:
        self.header: dict | None = None
        self.calls: dict[str, dict] = {}
        self.by_attempt: dict[tuple[str, int], list[str]] = {}
        self.pending: dict[str, dict] = {}
        self.committed: set[str] = set()
        for rec in records.read_jsonl(self.path):
            self._index(rec)

    def _index(self, rec: dict) -> None:
        t = rec.get("type")
        if t == "run":
            self.header = self.header or rec
        elif t in CALL_TYPES and rec["call_id"] not in self.calls:
            self.calls[rec["call_id"]] = rec
            self.by_attempt.setdefault((rec["loop_id"], rec["a"]), []).append(rec["call_id"])
        elif t == "batch_pending":
            self.pending[rec["batch_id"]] = rec
        elif t == "batch_committed":
            self.committed.add(rec["batch_id"])

    def append(self, rec: dict) -> None:
        if not self.owner:
            raise RuntimeError(f"{self.path}: read-only ledger")
        with self._lock:
            self._append(rec)

    def _append(self, rec: dict) -> None:
        try:
            try:
                records.append_jsonl(self.path, rec)
            except records.RecordsDamaged:
                records.open_jsonl(self.path)  # the owner repairs a torn tail, then tries once more
                records.append_jsonl(self.path, rec)
        except BaseException:
            try:  # the line may be on disk although the append failed (fsync): index what the disk holds
                self._load()
            except Exception:
                pass
            raise
        self._index(rec)

    def add_call(self, rec: dict) -> bool:
        """Append a call record unless its call id has one (idempotent); True if appended."""
        with self._lock:
            if rec["call_id"] in self.calls:
                return False
            self._append(rec)
            return True

    def has(self, cid: str) -> bool:
        with self._lock:
            return cid in self.calls

    def all_calls(self) -> list[dict]:
        with self._lock:
            return list(self.calls.values())

    def open_batches(self) -> list[tuple[str, dict]]:
        """Pending batches not yet committed."""
        with self._lock:
            return [(b, rec) for b, rec in self.pending.items() if b not in self.committed]

    def unbatched(self, for_spend: bool = False, lost: set[str] | frozenset = frozenset()) -> list[dict]:
        """Billed calls not yet in a batch. For spend, calls of a pending (uncommitted) batch, and of a ``lost``
        committed batch (its rows are missing from costs.csv), count as unbatched."""
        with self._lock:
            done = {c for b, rec in self.pending.items()
                    if not for_spend or (b in self.committed and b not in lost) for c in rec["call_ids"]}
            return [r for c, r in self.calls.items() if r["type"] in BILLED_TYPES and c not in done]

    def lost_batches(self, tokens: set[str]) -> list[str]:
        """Committed batches with a row that costs.csv (its batch-row ``tokens``, ``csv_tokens``) does not hold."""
        with self._lock:
            return sorted(b for b in self.committed if b in self.pending and
                          any(row_token(b, j, len(self.pending[b]["rows"])) not in tokens
                              for j in range(1, len(self.pending[b]["rows"]) + 1)))

    def attempt(self, loop_id: str, a: int) -> list[dict]:
        with self._lock:
            return [self.calls[c] for c in self.by_attempt.get((loop_id, a), [])]


def ledger_paths(raw_root: Path) -> list[Path]:
    return sorted(Path(raw_root).glob(f"*/{LEDGER}"))


@dataclass(frozen=True)
class Spend:
    costs_csv: float  # every row of costs.csv
    costs_csv_milestone: float
    unbatched: float  # every run's ledger calls not in a committed batch (or in a lost one)
    unbatched_milestone: float
    lost_batches: tuple = ()  # "<run_id>/<batch_id>" of committed batches whose rows costs.csv does not hold

    @property
    def total(self) -> float:
        return self.costs_csv + self.unbatched

    @property
    def milestone(self) -> float:
        return self.costs_csv_milestone + self.unbatched_milestone


def unbatched_spend(raw_root: Path, milestone: str, exclude: Path | None = None,
                    tokens: set[str] | None = None) -> tuple[float, float, list[str]]:
    """(all, the milestone's) unbatched ledger spend of every run under ``raw_root`` but ``exclude``, and the lost
    batches (``Ledger.lost_batches`` against costs.csv's ``tokens``; none checked if None), whose calls count as
    unbatched. A ledger without a header is counted against the milestone too (the safe direction)."""
    total = ms = 0.0
    lost_all: list[str] = []
    skip = os.path.normcase(os.path.abspath(exclude)) if exclude is not None else None
    for p in ledger_paths(raw_root):
        if os.path.normcase(os.path.abspath(p)) == skip:
            continue
        led = Ledger(p, owner=False)
        lost = set(led.lost_batches(tokens)) if tokens is not None else set()
        lost_all += [f"{p.parent.name}/{b}" for b in sorted(lost)]
        s = sum(cost(r) for r in led.unbatched(for_spend=True, lost=lost))
        total += s
        if (led.header or {}).get("milestone", milestone) == milestone:
            ms += s
    return total, ms, lost_all


def spend_summary(raw_root: Path, milestone: str, costs_csv: Path = llm.COSTS_CSV) -> Spend:
    t, m, lost = unbatched_spend(raw_root, milestone, tokens=csv_tokens(costs_csv))
    return Spend(llm.spent_usd(costs_csv), llm.spent_usd(costs_csv, milestone), t, m, tuple(lost))


# planning ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Plan:
    spend: Spend
    milestone: str
    limit: float  # min(APPROVED_USD, max_usd)
    cap: float  # the milestone's hard cap
    per_loop: dict = field(hash=False)  # loop id -> reservation
    reserve: float
    room: float
    fits: bool
    loops_fit: int

    def summary(self) -> dict:
        return {"spent_costs_csv_usd": round(self.spend.costs_csv, 6),
                "spent_unbatched_ledgers_usd": round(self.spend.unbatched, 6),
                f"spent_{self.milestone}_usd": round(self.spend.milestone, 6),
                "reservation_usd": round(self.reserve, 4),
                "paid_loops": len(self.per_loop), "piece_usd": llm.APPROVED_USD, "limit_usd": self.limit,
                f"{self.milestone}_cap_usd": self.cap, "room_usd": round(self.room, 4), "fits": self.fits,
                "loops_that_fit": self.loops_fit, "batches_missing_from_costs_csv": list(self.spend.lost_batches)}

    def message(self) -> str:
        if self.spend.lost_batches:
            return lost_message(self.spend.lost_batches)
        return (f"recorded spend ${self.spend.total:.4f} (costs.csv ${self.spend.costs_csv:.4f} + unbatched ledgers "
                f"${self.spend.unbatched:.4f}; {self.milestone} ${self.spend.milestone:.4f}) + this run's reservation "
                f"${self.reserve:.4f} for {len(self.per_loop)} paid loops would pass min(piece "
                f"${llm.APPROVED_USD:.2f}, max_usd) = ${self.limit:.2f} or the {self.milestone} cap ${self.cap:.2f}; "
                f"{self.loops_fit} of these loops would fit; ask the researcher before going on")


def plan(loops, attempts_done: dict[str, int], spend: Spend, max_usd: float | None, milestone: str,
         approved_usd: float | None = None) -> Plan:
    """§7.3's planning guard for the paid loops among ``loops`` (``attempts_done``: committed attempts per loop)."""
    approved = llm.APPROVED_USD if approved_usd is None else approved_usd
    limit = min(approved, max_usd) if max_usd is not None else approved
    cap = milestone_cap(milestone)
    per = {s.loop_id: max(s.max_attempts - attempts_done.get(s.loop_id, 0), 0) * worst_call_usd(s.proposer)
           * RESERVE_FACTOR for s in loops if s.proposer.kind == "llm"}
    reserve = sum(per.values())
    room = min(limit - spend.total, cap - spend.milestone)
    acc, n = 0.0, 0
    for v in per.values():
        if acc + v > room:
            break
        acc, n = acc + v, n + 1
    return Plan(spend, milestone, limit, cap, per, reserve, room, reserve <= room and not spend.lost_batches, n)


def lost_message(lost) -> str:
    return (f"costs.csv lacks the rows of {len(lost)} committed batch(es) the ledgers recorded ({', '.join(lost[:3])}"
            f"{' ...' if len(lost) > 3 else ''}), for example after a checkout restored an older costs.csv; restore "
            f"them (merge the results branch) before any paid call. Their calls count as unbatched spend meanwhile")


# costs.csv rows ---------------------------------------------------------------------------------------------------
def row_token(batch_id: str, j: int, n: int) -> str:
    return f"batch {batch_id} row {j}/{n};"


def is_gate_loop(loop_id: str) -> bool:
    return str(loop_id).startswith(GATE_LOOP_PREFIX)


def _tail_notes(recs: list[dict]) -> list[str]:
    """A row's notes after its identity: worst cases, problems, tier mismatches, how billed was formed, flags (counts
    and kinds over the row's calls only)."""
    unknown = sum(r["type"] == "call_unknown" for r in recs)
    problems = Counter(r.get("problem") for r in recs if r.get("problem"))
    notes = [f"{unknown} worst-case (cost unknown; reconcile with the provider's usage page)"] * bool(unknown)
    notes += [f"{v} {k}" for k, v in sorted(problems.items())]
    tm = sum(bool(r.get("tier_mismatch")) for r in recs)
    notes += [f"{tm} tier mismatch"] * bool(tm)
    notes += llm.billed_notes([r.get("cost_usd_provider") for r in recs])
    notes += sorted({f for r in recs for f in r.get("flags") or []})
    return notes


def _row(recs: list[dict], run_id: str, milestone: str, where: dict, key: tuple, cpu_core_hours: float,
         git_commit: str, notes: list[str]) -> dict:
    """One costs.csv row of ``recs`` (one group: ``key`` = provider, model, priced tier, effort); ``where`` gives its
    instance_id, n_val and draw."""
    prov, model, tier, effort = key
    first = recs[0]
    listed = sum(float(r.get("cost_usd_list") or 0.0) for r in recs)
    billed = sum(cost(r) for r in recs)  # each call's larger of list and provider: batching never lowers spend
    return {
        "timestamp_utc": records.utc_now()[:19] + "+00:00", "run_id": run_id, "milestone": milestone,
        "experiment": first["experiment"], "arm": first["arm"], **where, "model_requested": model,
        "model_returned": ";".join(sorted({r["model_returned"] for r in recs if r.get("model_returned")})),
        "provider": prov, "service_tier": tier, "reasoning_effort": effort, "n_calls": len(recs),
        **{k: sum(int(r.get(k) or 0) for r in recs) for k in ("input_tokens", "cached_input_tokens",
                                                             "output_tokens", "reasoning_tokens")},
        "cost_usd_list": f"{listed:.10f}", "cost_usd_billed_est": f"{billed:.10f}",
        "price_source_date": first["price_source_date"], "cpu_core_hours": cpu_core_hours,
        "git_commit": git_commit, "notes": "; ".join(notes)}


def batch_rows(calls: list[dict], run_id: str, milestone: str, batch_id: str, cpu_core_hours: float,
               git_commit: str) -> list[dict]:
    """The costs.csv rows of one batch (one loop's calls): one per (provider, model, priced tier, effort)."""
    groups: dict[tuple, list[dict]] = {}
    for r in calls:
        groups.setdefault((r["provider"], r["model_requested"], r["service_tier"], r["reasoning_effort"]), []).append(r)
    rows, n = [], len(groups)
    for j, (key, recs) in enumerate(groups.items(), 1):
        first = recs[0]
        notes = [row_token(batch_id, j, n)[:-1], f"calls {first['call_id']} .. {recs[-1]['call_id']} ({len(recs)})"]
        where = {k: first[k] for k in ("instance_id", "n_val", "draw")}
        rows.append(_row(recs, run_id, milestone, where, key, cpu_core_hours if j == 1 else 0.0, git_commit,
                         notes + _tail_notes(recs)))
    return rows


def session_rows(calls: list[dict], run_id: str, milestone: str, batch_id: str, session_utc: str,
                 cpu_core_hours: dict | None, git_commit: str) -> list[dict]:
    """The costs.csv rows of one gate session's batch (decisions 2026-10-27, C): one per (gate, role, provider, model,
    priced tier, effort), the session's totals, with nothing per loop or per edit: ``instance_id``, ``n_val`` and
    ``draw`` blank, and notes that name the gate, the run, the session's start and the role but no call id.
    ``cpu_core_hours``: role -> the CPU the gate ran for it this session, on the role's first row only (a role it does
    not name: 0); a role with CPU but no call in the batch has it on the batch's first row, with a note (a batch with
    no call has no row: that CPU is in the gate's unit records only); None: not recorded (a gate that passes none, or
    ``runner reconcile``), said so in the notes."""
    groups: dict[tuple, list[dict]] = {}
    for r in calls:
        k = (r["experiment"], r["arm"], r["provider"], r["model_requested"], r["service_tier"], r["reasoning_effort"])
        groups.setdefault(k, []).append(r)
    given = {role: float(h) for role, h in (cpu_core_hours or {}).items() if h}
    spare = sorted(set(given) - {k[1] for k in groups})
    rows, n, placed = [], len(groups), set()
    for j, (k, recs) in enumerate(sorted(groups.items()), 1):
        gate, role = k[0], k[1]
        notes = [row_token(batch_id, j, n)[:-1], f"{gate} session {session_utc}, run {run_id}, role {role}"]
        notes += ["cpu_core_hours not recorded (no CPU passed for this gate session)"] * (cpu_core_hours is None)
        cpu = given.get(role, 0.0) if role not in placed else 0.0  # a role's CPU once, on its first row
        placed.add(role)
        if j == 1 and spare:
            cpu += sum(given[s] for s in spare)
            notes += [f"cpu_core_hours includes the sandbox CPU of {', '.join(spare)} (no call of it in this batch)"]
        rows.append(_row(recs, run_id, milestone, {"instance_id": "", "n_val": "", "draw": ""}, k[2:], cpu,
                         git_commit, notes + _tail_notes(recs)))
    return rows


def row_spend(row: dict) -> float:
    return max(float(row.get("cost_usd_list") or 0), float(row.get("cost_usd_billed_est") or 0))


def append_rows(path: Path, rows: list[dict]) -> None:
    """Append rows to costs.csv in one write, fsynced; a torn last line (only ever this writer's, paid.lock) is cut
    first. The header is written for a new file (``llm.append_rows``)."""
    llm.append_rows(path, rows)


def csv_tokens(path: Path) -> set[str]:
    """The batch-row tokens (``batch <id> row j/n;``) of costs.csv's complete rows (a torn last line is not a row,
    so a row torn after its token is lacking and gets appended again)."""
    return {(row.get("notes") or "").split(";", 1)[0] + ";" for row in llm.csv_rows(path)
            if (row.get("notes") or "").startswith("batch ")}


def rows_present(path: Path, batch_id: str) -> set[str]:
    return {t for t in csv_tokens(path) if t.startswith(f"batch {batch_id} ")}


# the session's budget ---------------------------------------------------------------------------------------------
class Budget:
    """The paid path of one run: its ledger (owned), the hard guard, reconciliation and batching. One per session;
    ``api`` holds the session's API conditions."""

    def __init__(self, run_id: str, raw_root: Path, milestone: str, max_usd: float | None,
                 costs_csv: Path = llm.COSTS_CSV, approved_usd: float | None = None, config_sha256: str | None = None,
                 api: ApiState | None = None, git_commit: str | None = None):
        self.run_id, self.raw_root, self.milestone = run_id, Path(raw_root), milestone
        self.dir = self.raw_root / run_id
        self.costs_csv = Path(costs_csv)
        approved = llm.APPROVED_USD if approved_usd is None else approved_usd
        self.limit = min(approved, max_usd) if max_usd is not None else approved
        self.cap = milestone_cap(milestone)
        self.api = api or ApiState()
        self.ledger = Ledger(self.dir / LEDGER)
        if self.ledger.header is None:
            self.ledger.append({"type": "run", "run_id": run_id, "milestone": milestone,
                                "config_sha256": config_sha256, "utc": records.utc_now()})
        elif self.ledger.header.get("milestone") != milestone:
            raise ValueError(f"run {run_id} is milestone {self.ledger.header.get('milestone')!r}, not {milestone!r}")
        self.git_commit = git_commit if git_commit is not None else llm.git_commit()
        self.session_utc = records.utc_now()  # what a gate session's rows name (session_rows)
        self._lock, self._batch_lock = threading.Lock(), threading.Lock()
        self._inflight: dict[str, float] = {}
        # costs.csv is read once: one writer at a time (paid.lock), and this Budget counts its own appends
        self._csv = [llm.spent_usd(self.costs_csv), llm.spent_usd(self.costs_csv, milestone)]
        tokens = csv_tokens(self.costs_csv)
        self._lost_own = set(self.ledger.lost_batches(tokens))
        *self._others, lost = unbatched_spend(self.raw_root, milestone, exclude=self.dir / LEDGER, tokens=tokens)
        self.lost = tuple([f"{run_id}/{b}" for b in sorted(self._lost_own)] + lost)
        self.reserved = 0.0

    # spend and the hard guard -------------------------------------------------------------------------------
    def spend(self) -> Spend:
        own = sum(cost(r) for r in self.ledger.unbatched(for_spend=True, lost=self._lost_own))
        return Spend(self._csv[0], self._csv[1], self._others[0] + own, self._others[1] + own, self.lost)

    def before_call(self, spec, a: int, i: int, prompt_bytes: int) -> float:
        """The hard per-call guard (§7.3); registers the call's bound as in flight. Raises SoftStop or
        llm.BudgetExceeded."""
        reason = self.api.stop_reason()
        if reason:
            raise SoftStop(reason)
        bound = guard_bound_usd(spec.proposer, prompt_bytes)
        with self._lock:
            sp, inflight = self.spend(), sum(self._inflight.values())
            if sp.total + inflight + bound > self.limit or sp.milestone + inflight + bound > self.cap:
                raise llm.BudgetExceeded(
                    f"{spec.loop_id} a{a}: spend ${sp.total:.4f} ({self.milestone} ${sp.milestone:.4f}) + in flight "
                    f"${inflight:.4f} + this call's bound ${bound:.4f} would pass ${self.limit:.2f} or the "
                    f"{self.milestone} cap ${self.cap:.2f}")
            self._inflight[call_id(spec.loop_id, a, i)] = bound
        return bound

    def end_call(self, spec, a: int, i: int) -> None:
        with self._lock:
            self._inflight.pop(call_id(spec.loop_id, a, i), None)

    def in_flight(self) -> float:
        with self._lock:
            return sum(self._inflight.values())

    # ledger records -----------------------------------------------------------------------------------------
    def _identity(self, spec, a: int, i: int) -> dict:
        p = spec.proposer
        return {"call_id": call_id(spec.loop_id, a, i), "run_id": self.run_id, "loop_id": spec.loop_id, "a": a,
                "try": i, "milestone": self.milestone, "experiment": spec.experiment, "arm": spec.arm,
                "instance_id": spec.instance_id, "n_val": spec.n_val, "draw": f"{spec.namespace}:{spec.draw}",
                "provider": p.provider, "model_requested": p.model, "tier_requested": p.tier,
                "reasoning_effort": p.reasoning_effort or "unset", "max_tokens": p.max_tokens,
                "price_source_date": providers.get(p.provider).price_date(p.model, p.tier), "utc": records.utc_now()}

    def record_call(self, spec, a: int, i: int, r: llm.CallResult, prompt_bytes: int | None = None,
                    source: str = "live") -> bool:
        """A 200 response, priced from its usage. Without usage (no input tokens reported) its cost is unknown: a bad
        response gets the worst case instead (§7.2), a usable or mismatched one is priced at the call's hard bound."""
        if r.input_tokens <= 0 and r.problem == "bad_response":
            return self.record_unknown(spec, a, i, prompt_bytes, f"bad response without usage: {r.detail}", source,
                                       count=True)
        listed = r.cost_usd_list
        if r.input_tokens <= 0:
            listed = max(listed, hard_bound_usd(spec.proposer, prompt_bytes if prompt_bytes is not None
                                                else prompt.PROMPT_MAX_BYTES))
        rec = {**self._identity(spec, a, i), "type": "call", "source": source, "model_returned": r.model_returned,
               "service_tier": r.service_tier, "upstream_provider": r.upstream_provider,
               "input_tokens": r.input_tokens, "cached_input_tokens": r.cached_input_tokens,
               "cache_write_tokens": r.cache_write_tokens, "output_tokens": r.output_tokens,
               "reasoning_tokens": r.reasoning_tokens, "cost_usd_list": listed,
               "cost_usd_provider": r.cost_usd_provider,
               "cost_usd": max(listed, r.cost_usd_provider or 0.0), "finish_reason": r.finish_reason,
               "seconds": r.seconds, "problem": r.problem, "detail": r.detail, "flags": list(r.flags),
               "tier_mismatch": bool(getattr(r, "tier_mismatch", False)),
               "served_tier": getattr(r, "served_tier", None)}
        added = self.ledger.add_call(rec)
        if added and source == "live":
            if r.problem == "model_mismatch":
                self.api.mismatch()
            elif r.problem == "bad_response":
                self.api.failure(spec.loop_id)
            if rec["tier_mismatch"]:
                self.api.tier_mismatch()
        return added

    def tier_mismatches(self, loop_id: str | None = None) -> int:
        """Calls of this run (of one loop) served or priced at a tier other than the requested one (B1), from the
        ledger: durable across sessions, reconciled calls included."""
        return sum(bool(r.get("tier_mismatch")) for r in self.ledger.all_calls()
                   if loop_id is None or r.get("loop_id") == loop_id)

    def record_unknown(self, spec, a: int, i: int, prompt_bytes: int | None, reason: str, source: str = "live",
                       count: bool = False) -> bool:
        worst = hard_bound_usd(spec.proposer, prompt_bytes if prompt_bytes is not None else prompt.PROMPT_MAX_BYTES)
        rec = {**self._identity(spec, a, i), "type": "call_unknown", "source": source, "model_returned": "",
               "service_tier": dearest_tier(spec.proposer), "cost_usd_list": worst, "cost_usd_provider": None,
               "cost_usd": worst, "prompt_bytes": prompt_bytes, "reason": reason[:500], "flags": []}
        added = self.ledger.add_call(rec)
        if added and count:
            self.api.failure(spec.loop_id)
        return added

    def record_error(self, spec, a: int, i: int, err: llm.LLMError, prompt_bytes: int | None) -> bool:
        if err.maybe_billed:
            return self.record_unknown(spec, a, i, prompt_bytes, f"{err.kind}: {err}", count=True)
        rec = {**self._identity(spec, a, i), "type": "call_failed", "source": "live", "model_returned": "",
               "service_tier": spec.proposer.tier, "cost_usd_list": 0.0, "cost_usd_provider": None, "cost_usd": 0.0,
               "error_kind": err.kind, "status": err.status, "reason": str(err)[:500], "flags": []}
        return self.ledger.add_call(rec)

    def attempt_fields(self, spec, a: int) -> dict:
        """The record fields every call of the attempt gives (§5.7): call ids, tries, the attempt's recorded spend."""
        calls = sorted(self.ledger.attempt(spec.loop_id, a), key=lambda r: r["try"])
        return {"call_ids": [r["call_id"] for r in calls], "tries": len(calls),
                "llm_cost_usd": float(sum(cost(r) for r in calls))}

    # reconciliation -----------------------------------------------------------------------------------------
    def reconcile_attempt(self, spec, ad: Path) -> tuple[int, int]:
        """(1) and (2) for one attempt folder: (calls added from stored responses, worst cases added)."""
        a = int(Path(ad).name[1:])
        added = unknown = 0
        stored = {}
        for f in Path(ad).glob("response-*.json"):
            stored[int(f.stem.split("-")[1])] = f
        for i, f in sorted(stored.items()):
            if self.ledger.has(call_id(spec.loop_id, a, i)):
                continue
            obj = records.read_json(f)
            if obj.get("type") != "llm_response":
                continue
            try:
                r = llm.result_from_stored(obj)
            except Exception as e:  # never wedge reconciliation on one unreadable file: price it at the worst case
                unknown += self.record_unknown(spec, a, i, obj.get("prompt_bytes"),
                                               f"stored response unreadable ({type(e).__name__})", source="reconciled")
                continue
            added += self.record_call(spec, a, i, r, obj.get("prompt_bytes"), source="reconciled")
        req = Path(ad) / "request.json"
        if req.exists():
            r = records.read_json(req)
            i = int(r["try"])
            if i not in stored and not self.ledger.has(call_id(spec.loop_id, a, i)):
                unknown += self.record_unknown(spec, a, i, r.get("prompt_bytes"),
                                               "request persisted, no response and no record (a crash during the "
                                               "call)", source="reconciled")
        return added, unknown

    def commit_pending(self) -> int:
        """(3): every pending batch committed, after appending whichever of its rows costs.csv lacks."""
        with self._batch_lock:
            return self._commit_open()

    def _commit_open(self) -> int:
        n = 0
        for bid, rec in self.ledger.open_batches():
            have = rows_present(self.costs_csv, bid)  # complete rows only: a torn row is appended again
            rows = rec["rows"]
            missing = [r for j, r in enumerate(rows, 1) if row_token(bid, j, len(rows)) not in have]
            if missing:
                self._append(missing)
            self.ledger.append({"type": "batch_committed", "batch_id": bid, "utc": records.utc_now(),
                                "source": "reconciled", "rows_appended": len(missing)})
            n += 1
        return n

    def reconcile(self, specs) -> dict:
        """Start-up reconciliation (§7.3, steps 1-4) for this run's llm loops (``specs``: LoopSpec objects)."""
        added = unknown = 0
        for spec in specs:
            if spec.proposer.kind != "llm":
                continue
            for ad in sorted((self.dir / "loops" / spec.loop_id / "attempts").glob("a*")):
                if ad.is_dir():
                    c, u = self.reconcile_attempt(spec, ad)
                    added, unknown = added + c, unknown + u
        committed = self.commit_pending()
        rows = self.batch()
        return {"calls_added": added, "worst_cases_added": unknown, "pending_committed": committed,
                "rows_appended": len(rows)}

    # batching -----------------------------------------------------------------------------------------------
    def _append(self, rows: list[dict]) -> None:
        append_rows(self.costs_csv, rows)
        s = sum(row_spend(r) for r in rows)
        self._csv[0] += s
        self._csv[1] += sum(row_spend(r) for r in rows if r.get("milestone") == self.milestone)

    def _cpu_hours(self, loop_id: str, attempts: set[int]) -> float:
        try:
            recs = records.read_jsonl(self.dir / "loops" / loop_id / "proposals.jsonl")
        except (OSError, records.RecordsDamaged):
            return 0.0
        return sum(float(r.get("cpu_seconds") or 0.0) for r in recs if r.get("a") in attempts) / 3600.0

    def batch(self, loop_ids: list[str] | None = None, cpu_core_hours: dict | None = None) -> list[dict]:
        """One batch per loop of the unbatched calls (two-phase; §7.3), and one for all of a gate run's
        (``session_rows``; ``cpu_core_hours``: role -> the CPU the gate ran for it this session); returns the rows
        appended. A gate's calls are batched only whole (``loop_ids`` None), never for some source loops. A batch left
        pending by a failure earlier in this session is committed first (as at start-up)."""
        out = []
        with self._batch_lock:
            self._commit_open()
            by_loop: dict[str, list[dict]] = {}
            gate: list[dict] = []
            for r in self.ledger.unbatched():
                if is_gate_loop(r["loop_id"]):
                    if loop_ids is None:
                        gate.append(r)
                elif loop_ids is None or r["loop_id"] in loop_ids:
                    by_loop.setdefault(r["loop_id"], []).append(r)
            batches = [(loop_id, recs) for loop_id, recs in sorted(by_loop.items())] + [(None, gate)] * bool(gate)
            for loop_id, recs in batches:
                bid = "b" + uuid.uuid4().hex[:12]
                if loop_id is None:
                    recs.sort(key=lambda r: r["call_id"])
                    rows = session_rows(recs, self.run_id, self.milestone, bid, self.session_utc, cpu_core_hours,
                                        self.git_commit)
                else:
                    recs.sort(key=lambda r: (r["a"], r["try"]))
                    rows = batch_rows(recs, self.run_id, self.milestone, bid,
                                      self._cpu_hours(loop_id, {r["a"] for r in recs}), self.git_commit)
                self.ledger.append({"type": "batch_pending", "batch_id": bid, "loop_id": loop_id,
                                    "call_ids": [r["call_id"] for r in recs], "rows": rows, "utc": records.utc_now()})
                self._append(rows)
                self.ledger.append({"type": "batch_committed", "batch_id": bid, "utc": records.utc_now()})
                out += rows
        return out

    def totals(self) -> dict:
        """Token, cost and model totals of this run's ledger (for meta.json's final block)."""
        every = self.ledger.all_calls()
        calls = [r for r in every if r["type"] == "call"]
        return {"calls": len(every), "input_tokens": sum(int(r.get("input_tokens") or 0) for r in calls),
                "output_tokens": sum(int(r.get("output_tokens") or 0) for r in calls),
                "reasoning_tokens": sum(int(r.get("reasoning_tokens") or 0) for r in calls),
                "cost_usd": float(sum(cost(r) for r in every)),
                "models_returned": sorted({r["model_returned"] for r in calls if r.get("model_returned")}),
                "tier_mismatches": sum(bool(r.get("tier_mismatch")) for r in calls)}


# paid.lock ----------------------------------------------------------------------------------------------------------
def take_paid_lock(raw_root: Path, **info) -> Path:
    path = Path(raw_root) / PAID_LOCK
    if not records.take_lock(path, purpose="paid runner", **info):
        raise PaidLockHeld(f"another paid runner holds {path}: {records.lock_holder(path)}")
    return path


def release_paid_lock(path: Path) -> bool:
    return records.release_lock(path)
