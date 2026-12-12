"""Feedback and acceptance as pure functions of logged quantities (design §4; δ §5.5; the predict time rule §5.4).

The same functions run online and in the offline replay (AC-02). Losses are risks (lower is better);
dV = V(parent) − V(child) and dT = T(parent) − T(child), so a positive difference is an improvement. The parent is
the incumbent at proposal time. dV is the difference of float64 means, so ``dV > 0`` and ``V(child) < V(parent)``
agree exactly: greedy reads the logged means; F3 takes dV and its threshold from the same per-row losses.

Arms: F1 greedy on validation log-loss (§4.1); F3 the 1-bit ladder (§4.2); F0 greedy on the harness's 5-fold CV
log-loss of the training rows (§4.3). The feedback strings are the §3.2 table (``FEEDBACK_TEXTS``); ``prompt.py``
must include them in TEMPLATE_VERSION.

M3's online gated arms (PREREG §7.5; the researcher's answers of 2026-11-08 (night), Q1 and Q2): ``GATED_ARMS`` names
F1 with one of G2's top 2 gates on top of greedy (``GatedGreedy``). F1's whole chain runs unchanged (dV > 0, purity,
stage-B completion, the predict headroom rule); then the gate decides at its frozen rule, with extra sandbox fits the
loop runs (``harness.gated``). A proposal the gate stops stays valid, counts toward K and is not accepted
(``gate_blocked``). The proposer is told nothing of the gate: its prompt and history are F1's word for word, so a
proposal the gate stops shows F1's "rejected" text with its validation score (``GatedGreedy.gate_feedback``).

The predict headroom rule (§4.6; the researcher's decision of 2026-10-09, option A, spec field
``accept_predict_headroom``): a proposal whose deciding predict container used more than that share of its time limit
stays valid and is not accepted; the arm's rule applies among the other (eligible) proposals, online and in every
replay (``headroom_eligible``).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from bottomless.seeds import REPO_ROOT

from .seeds import draw_rng

ARMS = ("F1", "F3", "F0")
# M3's online gated arms (PREREG §7.5, the top 2 of G2: fresh-seed replay and training CV): arm -> the gate's name in
# gates/replay.py (``replay.GATES``). Both are F1 with the gate on top (``GatedGreedy``); ``base_arm`` maps them to F1
# for everything but the acceptance (the prompt, the feedback texts, full_scoring's fallback)
GATED_ARMS: dict[str, str] = {"F1-fresh-seed": "fresh-seed", "F1-train-cv": "train-cv"}
ALL_ARMS = ARMS + tuple(GATED_ARMS)
ACCEPT_PRECISIONS = ("full", "display")  # §12 A5, not decided: "full" recommended
DELTA_FLOOR_CSV = REPO_ROOT / "results" / "delta" / "delta-floor-20261004" / "delta_floor.csv"
DELTA_SE_MULT = 5.0  # definition 5: δ = max(1% of the headroom, 5 × the exact scorer's SE)
NEAR_DELTA_SE_MULT = 3.0  # §5.5

FEEDBACK_TEXTS = {
    "F1": {"incumbent": ", validation log-loss {v}", "accepted": "accepted, validation log-loss {v}",
           "rejected": "rejected, validation log-loss {v}"},
    "F3": {"incumbent": "", "accepted": "accepted: improved by at least the threshold",
           "rejected": "rejected: did not improve by at least the threshold"},
    "F0": {"incumbent": ", training 5-fold CV log-loss {v}", "accepted": "accepted, CV log-loss {v}",
           "rejected": "rejected, CV log-loss {v}"},
}


def fmt(x: float, digits: int = 4) -> str:
    """Exactly ``digits`` significant digits in fixed notation, trailing zeros kept (the exact binary value rounded
    half to even): the one formatter for every arm.

    Not numpy's ``format_float_positional(precision=4, unique=False, trim="k")``: when rounding carries into a new
    leading digit it prints one digit fewer (0.689995 gives "0.690", 0.690004 "0.6900"), so whether a trailing zero
    shows would tell the proposer on which side of the shown value V lies."""
    v = float(x)
    if not math.isfinite(v) or digits < 1:
        raise ValueError(f"cannot show {v!r} with {digits} significant digits")
    d = Decimal(v)  # exact
    if d == 0:
        return "0." + "0" * (digits - 1) if digits > 1 else "0"
    for _ in range(2):  # the second pass re-quantizes after a carry (0.99996 -> 1.0000 -> 1.000)
        d = d.quantize(Decimal(1).scaleb(d.adjusted() - digits + 1), rounding=ROUND_HALF_EVEN)
    return format(d, "f")


def _shown(x: float, digits: int) -> float:
    return float(fmt(x, digits))


@dataclass(frozen=True)
class ScoreSummary:
    """What a rule reads of one candidate: greedy reads the logged float64 mean (``V_ll``, or ``cv_ll`` for F0); F3
    reads only the per-row validation losses ``v_rows`` (dV and eta from the same rows).

    The offline replay on shadow set s puts the shadow mean in ``V_ll`` (greedy) or the shadow rows in ``v_rows``
    (F3); either substitution alone is consistent."""
    V_ll: float | None = None
    v_rows: np.ndarray | None = None
    cv_ll: float | None = None


@dataclass(frozen=True)
class Feedback:
    value: float | bool  # the number or bit the proposer is shown (a number at the shown precision)
    text: str  # the proposal's {RESULT} text (§3.2)
    accepted: bool
    eta: float | None = None  # F3 only


class AcceptanceRule(Protocol):
    name: str
    arm: str

    def accept(self, child: ScoreSummary, parent: ScoreSummary) -> bool: ...

    def feedback(self, child: ScoreSummary, parent: ScoreSummary) -> Feedback: ...

    def incumbent_text(self, incumbent: ScoreSummary) -> str: ...


def _improves(child: float, parent: float, precision: str, digits: int) -> bool:
    if precision == "full":
        return parent - child > 0  # strict; equal means are a rejection
    if precision == "display":
        return _shown(parent, digits) - _shown(child, digits) > 0  # ties at the shown precision are rejected
    raise ValueError(f"accept_precision must be one of {ACCEPT_PRECISIONS}, not {precision!r}")


@dataclass(frozen=True)
class Greedy:
    """F1 (on V) and F0 (on the CV score): accept iff the score improves at ``precision``."""
    arm: str = "F1"
    precision: str = "full"
    digits: int = 4

    def __post_init__(self) -> None:
        if self.arm not in ("F1", "F0") or self.precision not in ACCEPT_PRECISIONS:
            raise ValueError(f"greedy acceptance is for F1 or F0 at {ACCEPT_PRECISIONS}, "
                             f"not {self.arm}/{self.precision}")

    @property
    def name(self) -> str:
        return "greedy" if self.arm == "F1" else "cv_greedy"

    def _score(self, s: ScoreSummary) -> float:
        v = s.V_ll if self.arm == "F1" else s.cv_ll
        if v is None:
            raise ValueError(f"{self.name} needs {'V_ll' if self.arm == 'F1' else 'cv_ll'}")
        return float(v)

    def accept(self, child: ScoreSummary, parent: ScoreSummary) -> bool:
        return _improves(self._score(child), self._score(parent), self.precision, self.digits)

    def feedback(self, child: ScoreSummary, parent: ScoreSummary) -> Feedback:
        ok = self.accept(child, parent)
        shown = fmt(self._score(child), self.digits)  # the full-precision score is in the record (V_ll, cv_ll)
        return Feedback(float(shown), FEEDBACK_TEXTS[self.arm]["accepted" if ok else "rejected"].format(v=shown), ok)

    def incumbent_text(self, incumbent: ScoreSummary) -> str:
        return FEEDBACK_TEXTS[self.arm]["incumbent"].format(v=fmt(self._score(incumbent), self.digits))


@dataclass(frozen=True)
class Ladder:
    """F3: one bit, dV > 0 and dV ≥ eta with eta = eta_mult × sd(d) / sqrt(n) over the n validation rows.

    dV is mean(parent rows) − mean(child rows), the logged dV when the rows are the logged ones; ``V_ll`` is not read,
    so a replay that substitutes shadow rows gets dV and eta from the same rows."""
    eta_mult: float = 1.0
    arm: str = "F3"
    name: str = "ladder"

    @staticmethod
    def _rows(child: ScoreSummary, parent: ScoreSummary) -> tuple[np.ndarray, np.ndarray]:
        if child.v_rows is None or parent.v_rows is None:
            raise ValueError("the F3 rule needs per-row validation losses of child and parent")
        p, c = np.asarray(parent.v_rows, dtype=np.float64), np.asarray(child.v_rows, dtype=np.float64)
        if p.ndim != 1 or p.shape != c.shape or p.size < 2:
            raise ValueError("the F3 rule needs at least 2 paired validation rows of child and parent")
        return p, c

    def eta(self, child: ScoreSummary, parent: ScoreSummary) -> float:
        p, c = self._rows(child, parent)
        return float(self.eta_mult * (p - c).std(ddof=1) / math.sqrt(p.size))

    def _decide(self, child: ScoreSummary, parent: ScoreSummary) -> tuple[bool, float]:
        p, c = self._rows(child, parent)
        eta = self.eta(child, parent)
        dV = float(p.mean()) - float(c.mean())
        return bool(dV > 0 and dV >= eta), eta  # dV > 0 makes identical predictions (sd = 0) a rejection

    def accept(self, child: ScoreSummary, parent: ScoreSummary) -> bool:
        return self._decide(child, parent)[0]

    def feedback(self, child: ScoreSummary, parent: ScoreSummary) -> Feedback:
        bit, eta = self._decide(child, parent)
        return Feedback(bit, FEEDBACK_TEXTS["F3"]["accepted" if bit else "rejected"], bit, eta)

    def incumbent_text(self, incumbent: ScoreSummary) -> str:
        return FEEDBACK_TEXTS["F3"]["incumbent"]


def is_gated(arm: str) -> bool:
    """One of M3's online gated arms (``GATED_ARMS``)."""
    return arm in GATED_ARMS


def base_arm(arm: str) -> str:
    """The arm whose prompt, feedback texts and greedy rule an arm uses: F1 for a gated arm, else the arm itself."""
    return "F1" if is_gated(arm) else arm


@dataclass(frozen=True)
class GatedGreedy:
    """A gated arm (``GATED_ARMS``; PREREG §7.5, Q1): F1's greedy rule, then the gate at its frozen rule.

    ``accept`` and ``feedback`` are F1's greedy stage only, on the logged scores: the gate's verdict needs the extra
    fits the loop runs (``harness.gated``), so it is not a function of the scores. ``gate_feedback`` is what the
    proposer is told once the gate has decided (Q2): F1's own feedback when the gate accepts, and F1's "rejected" text
    with the validation score when it stops a proposal greedy would accept; the gate is never named and its score is
    never shown. ``replay_accepts`` replays a gated loop only with the gate's logged verdicts (``gate_verdict``)."""
    arm: str = "F1-fresh-seed"
    precision: str = "full"
    digits: int = 4

    def __post_init__(self) -> None:
        if not is_gated(self.arm):
            raise ValueError(f"a gated rule is for one of {tuple(GATED_ARMS)}, not {self.arm!r}")
        self.greedy  # F1's validation of the precision

    @property
    def gate(self) -> str:
        return GATED_ARMS[self.arm]

    @property
    def name(self) -> str:
        return f"greedy+{self.gate}"

    @property
    def greedy(self) -> Greedy:
        return Greedy("F1", self.precision, self.digits)

    def accept(self, child: ScoreSummary, parent: ScoreSummary) -> bool:
        return self.greedy.accept(child, parent)

    def feedback(self, child: ScoreSummary, parent: ScoreSummary) -> Feedback:
        return self.greedy.feedback(child, parent)

    def gate_feedback(self, child: ScoreSummary, fb: Feedback, gate_accept: bool) -> Feedback:
        """Q2: the feedback of a proposal greedy would accept, after the gate's verdict: ``fb`` itself (F1's
        "accepted") when the gate accepts; F1's "rejected" text with the same validation score when it does not."""
        if gate_accept:
            return fb
        shown = fmt(self.greedy._score(child), self.digits)
        return Feedback(float(shown), FEEDBACK_TEXTS["F1"]["rejected"].format(v=shown), False, fb.eta)

    def incumbent_text(self, incumbent: ScoreSummary) -> str:
        return self.greedy.incumbent_text(incumbent)


def rule_for(arm: str, *, accept_precision: str, f3_eta_mult: float, feedback_digits: int) -> AcceptanceRule:
    if accept_precision not in ACCEPT_PRECISIONS:
        raise ValueError(f"accept_precision must be one of {ACCEPT_PRECISIONS}, not {accept_precision!r}")
    if arm in ("F1", "F0"):
        return Greedy(arm, accept_precision, feedback_digits)
    if arm == "F3":
        return Ladder(f3_eta_mult)
    if is_gated(arm):
        return GatedGreedy(arm, accept_precision, feedback_digits)
    raise ValueError(f"arm must be one of {ALL_ARMS}, not {arm!r}")


class GateVerdictMissing(ValueError):
    """A replay of a gated loop would accept a candidate against an incumbent the gate never judged it against
    online: the verdict needs the gate's extra fits, which ran only in the loop, so the replay cannot go on."""


def gate_verdict(rec: dict) -> tuple[int, bool] | None:
    """A gated loop's logged verdict for one record, for ``replay_accepts``: (the parent it was judged against, the
    gate's accept), or None where the gate did not run (the greedy rule rejected it, the headroom rule blocked it, it
    failed, or the loop is not gated)."""
    if rec.get("gate_accept") is None:
        return None
    return int(rec["parent_attempt"]), bool(rec["gate_accept"])


def replay_accepts(candidates: Sequence[ScoreSummary | None], rule: AcceptanceRule,
                   eligible: Sequence[bool] | None = None,
                   gate: Sequence[tuple[int, bool] | None] | None = None) -> list[bool]:
    """Accept flags of a logged loop: index 0 is the starting incumbent (accepted); None is a failed attempt.
    ``eligible`` (one flag per candidate, from ``headroom_eligible``): a candidate the predict headroom rule (§4.6)
    blocks is never accepted, and the rule then applies among the eligible ones.

    A gated arm's rule (``GatedGreedy``) needs ``gate``, one logged verdict per candidate (``gate_verdict``): a
    candidate the greedy rule accepts against incumbent #i is accepted iff the gate's logged verdict against #i
    accepted it. A replay that would need a verdict against another incumbent, or one the loop never logged, raises
    ``GateVerdictMissing`` (no verdict is ever made up). On the logged scores the replay reproduces the loop's path."""
    if not candidates or candidates[0] is None:
        raise ValueError("index 0 must be the starting incumbent")
    if eligible is not None and len(eligible) != len(candidates):
        raise ValueError("one eligibility flag per candidate")
    gated = isinstance(rule, GatedGreedy)
    if gated != (gate is not None):
        raise ValueError("a gated arm's replay needs the gate's logged verdicts, and only a gated arm's takes them")
    if gate is not None and len(gate) != len(candidates):
        raise ValueError("one gate verdict per candidate")
    inc, inc_i, out = candidates[0], 0, [True]
    for i, c in enumerate(candidates[1:], start=1):
        ok = c is not None and (eligible is None or bool(eligible[i])) and rule.accept(c, inc)
        if ok and gated:
            v = gate[i]
            if v is None or int(v[0]) != inc_i:
                raise GateVerdictMissing(f"candidate {i}: the replay needs the gate's verdict against #{inc_i}; the "
                                         f"loop logged {'none' if v is None else f'one against #{v[0]}'}")
            ok = bool(v[1])
        out.append(ok)
        if ok:
            inc, inc_i = c, i
    return out


# the loop's counting index, stop rule, purity sampling and label rows (§4.5, §5.4, §9.3) ----------------------------
# Pure decisions the loop only sequences: they are in this (science-hashed) module, so a resume never mixes regimes.
def counting_index(a: int, t: int, failures_count_toward_K: bool) -> int:
    """k after attempt a with t valid proposals: a when failures count toward K, else t."""
    return int(a) if failures_count_toward_K else int(t)


def stop_reason(k: int, a: int, K: int, max_attempts: int) -> str | None:
    """"done" once k reaches K; "truncated" once a reaches ``max_attempts`` first (k < K); else None."""
    if k >= K:
        return "done"
    if a >= max_attempts:
        return "truncated"
    return None


def purity_plan(key: bytes, namespace: str, instance_id: str, d: int, arm: str, n_val: int, proposer_label: str,
                a: int, *, max_attempts: int, sample_rate: float, check_accepted: bool,
                would_accept: bool) -> tuple[bool, bool]:
    """(sampled, checked) for attempt a (§9.3): the V-independent sample is drawn by attempt index from the named
    stream ("purity", arm, n, proposer label) before any score exists, so a resume reproduces it; every proposal
    the rule would accept is checked as well when ``check_accepted``."""
    u = draw_rng(key, namespace, instance_id, d, "purity", arm, f"n{n_val}", proposer_label).random(max_attempts + 1)
    sampled = bool(u[a] < sample_rate)
    return sampled, bool(sampled or (check_accepted and would_accept))


def purity_positions(key: bytes, namespace: str, instance_id: str, d: int, arm: str, n_val: int,
                     proposer_label: str, a: int, n_rows: int, rows: int) -> np.ndarray:
    """The sorted stream positions the purity container re-predicts for attempt a (a named stream per attempt)."""
    g = draw_rng(key, namespace, instance_id, d, "purity", arm, f"n{n_val}", proposer_label, f"a{a}", "rows")
    return np.sort(g.choice(n_rows, size=min(rows, n_rows), replace=False))


def purity_fails(ok: bool, on_fail: str) -> bool:
    """§12 A6: a failed purity check makes the proposal failed (``impure``) under "fail"; "flag" only logs it."""
    return not ok and on_fail == "fail"


def label_on_full_set(near_delta: bool, would_accept: bool, full_scoring: str) -> bool:
    """§5.4: a prefix-scored proposal's label is taken on every private row when it is near δ, or when it would be
    accepted under "accepted_or_near_delta"; otherwise it keeps the prefix label (an accepted proposal's full-set
    dT is still logged as ``dT_full``)."""
    return bool(near_delta or (would_accept and full_scoring == "accepted_or_near_delta"))


def completion_failure_kind(rescore_kind: str) -> str:
    """§3.4: a would-be-accepted proposal whose completion to the full set fails is a failed proposal, kind
    ``predict_timeout`` (the stage-B container ran out of time) or ``predict_error`` (anything else)."""
    return "predict_timeout" if rescore_kind == "full_timeout" else "predict_error"


# nested K reads (§4.5, §5.9) --------------------------------------------------------------------------------------
TRUNCATED_K_RULES = ("carry_forward", "exclude", "read_at_t_max")


class LoopIncomplete(ValueError):
    """A read above K_reached of a loop that was not truncated (paused, stopped or failed): it has no value yet."""


def read_at_K(records: Sequence[dict], K: int, truncated_K_rule: str = "carry_forward", *,
              exit_reason: str | None) -> dict:
    """The incumbent after K units of the loop's counting index. Each record's ``k`` already follows the spec's
    counting (t when failures do not count toward K, a when they do), so the read is the ``incumbent_after`` of the
    last record with k ≤ K. Above ``K_reached`` only a loop whose ``loop.json`` says ``exit_reason == "truncated"``
    (it stopped at ``max_attempts``) is read, by the rule: "carry_forward" reads the final incumbent as K,
    "read_at_t_max" reads it as K_reached, "exclude" reads nothing. Any other loop (paused, stopped by request,
    failed, or not run that far) raises ``LoopIncomplete``. Returns ``{"incumbent", "K_read", "K_reached",
    "truncated"}``."""
    if truncated_K_rule not in TRUNCATED_K_RULES:
        raise ValueError(f"truncated_K_rule must be one of {TRUNCATED_K_RULES}, not {truncated_K_rule!r}")
    recs = sorted(records, key=lambda r: r["a"])
    if not recs or recs[0]["a"] != 0:
        raise ValueError("the records must start with index 0")
    reached = int(recs[-1]["k"])
    if K <= reached:
        last = [r for r in recs if r["k"] <= K][-1]
        return {"incumbent": last["incumbent_after"], "K_read": K, "K_reached": reached, "truncated": False}
    if exit_reason != "truncated":
        raise LoopIncomplete(f"the loop reached k = {reached} < K = {K} and ended {exit_reason!r}, not 'truncated': "
                             f"it has no read at K")
    final = recs[-1]["incumbent_after"]
    if truncated_K_rule == "exclude":
        return {"incumbent": None, "K_read": None, "K_reached": reached, "truncated": True}
    return {"incumbent": final, "K_read": K if truncated_K_rule == "carry_forward" else reached,
            "K_reached": reached, "truncated": True}


# δ and labels (§5.5) ------------------------------------------------------------------------------------------
class DeltaFloorMismatch(ValueError):
    """The frozen δ floor does not belong to this card: refuse the run."""


def load_delta_headroom(instance_id: str, card_hash: str, path: Path = DELTA_FLOOR_CSV) -> float:
    """1% of the instance's headroom from the frozen delta_floor.csv; refuses a card-hash mismatch."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["instance_id"] == instance_id]
    if len(rows) != 1:
        raise DeltaFloorMismatch(f"{path} has {len(rows)} rows for {instance_id}, not 1")
    if rows[0]["card_hash"] != card_hash:
        raise DeltaFloorMismatch(f"{instance_id}: delta_floor.csv was made for card {rows[0]['card_hash'][:16]}, "
                                 f"not {card_hash[:16]}")
    return float(rows[0]["delta_headroom_term"])


def delta(delta_headroom: float, se_dT_ll: float, se_mult: float = DELTA_SE_MULT) -> dict:
    """δ = max(headroom term, 5 × se_dT_ll at the label rows), both terms and the binding one (definition 5)."""
    delta_se = se_mult * float(se_dT_ll)
    binding = "headroom" if delta_headroom >= delta_se else "se"
    return {"delta_headroom": float(delta_headroom), "delta_se": delta_se,
            "delta": max(float(delta_headroom), delta_se), "delta_binding": binding}


def near_delta(dT_ll: float, delta_value: float, se_dT_ll: float, mult: float = NEAR_DELTA_SE_MULT) -> bool:
    return bool(abs(dT_ll - delta_value) < mult * se_dT_ll)


def label(dT_ll: float, delta_value: float) -> bool:
    return bool(dT_ll > delta_value)


# the predict time rule (§5.4, §12 A14) ------------------------------------------------------------------------
def predict_timeout_s(rows: int, *, overhead_s: float, per_million_rows_s: float, floor_s: float) -> float:
    """A predict container over ``rows`` rows: overhead + rate × rows, never below the floor."""
    return max(float(floor_s), float(overhead_s) + float(per_million_rows_s) * rows / 1e6)


def host_predict_limit_s(rows: int, *, per_million_rows_s: float, **_) -> float:
    """A host-evaluated control: the same per-row rate over the rows predicted, without the container overhead."""
    return float(per_million_rows_s) * rows / 1e6


def pred_budget_s(*, per_million_rows_s: float, rows: int = 20_000, **_) -> int:
    """``{pred_budget}`` in the prompt: whole seconds per ``rows`` rows (5 at 270 s per 10^6)."""
    return math.floor(rows * float(per_million_rows_s) / 1e6)


# the predict headroom rule (§4.6; the researcher's decision of 2026-10-09, option A) -------------------------------
# A valid proposal is accepted only if, besides the arm's rule, every predict container whose result decides its
# acceptance finished within ``accept_predict_headroom`` of its own time limit. One that finishes between that share
# and the limit stays valid (scored, counted toward K, in every summary) and is not accepted. The spec field absent or
# null means no such rule (every config, run and record before 2026-10-09).
ACCEPT_BLOCKED_HEADROOM = "predict_headroom"  # the record's ``accept_blocked`` when the rule kept it from acceptance


def predict_fraction(seconds: float | None, limit_s: float | None) -> float | None:
    """The share of its time limit one predict container used: the wall-clock seconds the harness measured over the
    limit it enforced (the same clock, ``EvalResult.seconds`` and ``timeout_s``); None when either is missing or the
    limit is not positive (an empty stage B)."""
    if seconds is None or limit_s is None or not float(limit_s) > 0:
        return None
    return float(seconds) / float(limit_s)


def predict_headroom_used(fractions: Sequence[float | None]) -> float | None:
    """The largest share used over the predict containers that decide a proposal's acceptance (None if none ran)."""
    known = [float(f) for f in fractions if f is not None]
    return max(known) if known else None


def headroom_blocks(used: float | None, headroom: float | None) -> bool:
    """True when the rule is set and a deciding predict container used more than ``headroom`` of its limit (at most
    the share is allowed: exactly 0.8 of the limit passes 0.8)."""
    return headroom is not None and used is not None and float(used) > float(headroom)


def headroom_eligible(rec: dict, headroom: float | None) -> bool:
    """Whether a logged candidate may be accepted under the rule, for every replay of acceptance: never one the rule
    blocked online (``accept_blocked``); otherwise the same test on the larger of its logged ``predict_headroom_used``
    and ``stage_b_headroom_used`` (stage B's share whenever a stage-B prediction finished: so a rejected proposal
    whose near-δ rescore ran is held to that rescore as its completion, as the online rule would have held it; the
    researcher's approval of 2026-10-12). A scored failure kept as a replay candidate (impure, completion) takes the
    same test. Records without the stage-B field read as before. Without the rule every candidate is eligible."""
    if headroom is None:
        return True
    if rec.get("accept_blocked"):
        return False
    used = predict_headroom_used([rec.get("predict_headroom_used"), rec.get("stage_b_headroom_used")])
    return not headroom_blocks(used, headroom)
