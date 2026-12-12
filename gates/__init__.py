"""Acceptance gates scored offline against exact labels (PLAN §8; PREREG draft §7).

This file is the only contract between the modules of ``gates/``; keep it minimal.

- ``gates.scores``: the score-only gates (a pure function of each edit's logged data, or of one loop's logged
  sequence for the stateful ones), each giving a continuous score and its decision at the default threshold.
- ``gates.evaluate``: the offline evaluator at matched acceptance (AUC, FPR, true gain retained, extra cost per
  decision; per n and pooled; two-stage cluster bootstrap).
- Gates computed elsewhere (fresh-seed replay, training CV, Occam, the LLM judge) hand the evaluator one JSON line per
  (gate, edit) with ``RESULT_FIELDS``; the evaluator joins them to the edits on (``loop_id``, ``a``).

**The edit set** (PLAN §8.1 "every greedy-accepted edit"): a valid proposal after index 0 whose ``EDIT_FLAG`` is
true, in a loop of the F1 arm. ``EDIT_FLAG`` is ``"accepted"`` (the loop's own accept flag, after the predict headroom
rule of 2026-10-09) or ``"would_accept"`` (the arm's greedy rule on the scores alone). The researcher decided on
2026-10-13 (PREREG draft §7.1, flag 41) that ``"accepted"`` is the primary edit set, the edits the loop kept and built
on, and ``"would_accept"`` (adding the edits the predict headroom rule kept from acceptance) a sensitivity analysis.
Every module reads this edit set of the luna F1 grid (D1, K = 100, proposer model exactly gpt-6-luna; freeze-list rows
41 and 47) by one loop filter, ``gates.common.in_scope``, on its settings' defaults: the evaluator (and so the
score-only gates it computes) and the replay, Occam and judge runners alike (open-items item 14, decided 2026-10-15),
so every gate scores the same edit set. The score-only gates and the judge score every edit; fresh-seed replay,
training CV and Occam score the edits of the shared loop sample (``gates.common.loop_sample``: half of the grid's
whole loops), and Occam B = 16 and 64 a subsample inside that.
"""

from __future__ import annotations

EDIT_ARM = "F1"
EDIT_FLAGS = ("accepted", "would_accept")
EDIT_FLAG = "accepted"  # primary (the researcher's decision of 2026-10-13); "would_accept" is the sensitivity analysis

# One line per (gate, edit) from a gate computed outside gates.scores. ``score``: larger means more likely a true
# improvement (the evaluator thresholds it at matched acceptance); ``accept``: the decision at the gate's own rule;
# costs are the gate's extra cost for this decision beyond greedy (None when not logged).
RESULT_FIELDS = ("gate", "loop_id", "a", "score", "accept", "extra_fits", "extra_llm_calls", "extra_usd",
                 "extra_cpu_seconds")


def is_edit(rec: dict, arm: str, flag: str = EDIT_FLAG) -> bool:
    """Whether one proposal record (design §5.7) is in the edit set of a loop of ``arm``."""
    if flag not in EDIT_FLAGS:
        raise ValueError(f"the edit flag is one of {EDIT_FLAGS}, not {flag!r}")
    return arm == EDIT_ARM and rec.get("a", 0) > 0 and rec.get("status") == "valid" and rec.get(flag) is True
