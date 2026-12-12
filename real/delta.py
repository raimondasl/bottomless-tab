"""δ on real data, for one edit (PREREG §5.11 "δ on real data"; freeze list row 35, item 8; PLAN §4 definition 5).

Definition 5 carries over per dataset: δ_real = max(1% of the dataset's headroom, 5 × the edit's paired SE of ΔT on
the test-pool rows used for the label), and which term binds is logged. The label is 1[ΔT > δ_real].

- **The headroom term** is fixed per dataset, before any real-data LLM loop: 1% of T_start − R_ref on the dataset's
  dedicated reference draw (``real.reference``), frozen by ``analysis/real_delta.py`` into
  ``results/real-delta/<run_id>/delta_real.csv``. ``headroom_term`` reads it and refuses a row made for other data
  (its ``data_hash``, the deduplicated task table's sha256, ``real.draws.data_hash``), as
  ``harness.rules.load_delta_headroom`` refuses another card on SCM, or under another missing-value rule (its
  ``missing``, ``real.reference.MISSING``: the rows a model sees differ between rules, so a term made under one is not
  the term under another). ``DELTA_REAL_CSV`` names the frozen file, committed as
  ``results/real-delta/real-delta-20261029/delta_real.csv`` (made under ``train_mean_mode``); a load without a path
  reads that file, by that exact path, and nothing else.
- **The SE term** is 5 × the paired SE of ΔT over the label rows: ΔT = mean(parent − child) of the per-row test-pool
  log-losses (one-hot labels as P, so ``risk.exact_log_loss_rows`` is ``risk.log_loss_rows``), and its SE the
  per-row differences' sd (ddof 1) over √m, as ``harness.loopscore``'s paired fields compute ``se_dT_ll`` on SCM. The
  caller passes the rows the label uses (PREREG §5.11's real-data scoring: the first min(pool, m_n) test-pool rows
  for a prefix label, the whole pool for a full one); nothing here chooses them.
- **The max, its tie rule and its fields** are SCM's: ``harness.rules.delta`` (the headroom term binds on a tie),
  ``harness.rules.label`` (strictly greater) and ``harness.rules.near_delta`` (within 3 × se_dT_ll of δ), with
  ``label_status`` "resolved" and ``label_rows``, so a real edit's δ fields are the keys ``harness.loopscore``'s paired
  fields give an SCM edit (``gates/evaluate.py`` reads ``label_status``), plus ``delta_rule``.
- **The pre-stated fallback** (freeze list row 35: "If even this does not fit the compute"): with no headroom term
  (``headroom_term=None``) δ_real is the SE term alone, and ``delta_rule`` records "se_only_fallback". It is never chosen
  here: a dataset whose term is missing from the frozen file refuses, and only a caller that passes None gets it.

Nothing here needs the master seed, the datasets or Docker.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from bottomless.seeds import REPO_ROOT
from harness import rules

HEADROOM_FRACTION = 0.01  # definition 5: 1% of the headroom
SE_MULT = rules.DELTA_SE_MULT  # definition 5: 5 × the paired SE
NEAR_DELTA_SE_MULT = rules.NEAR_DELTA_SE_MULT
# the frozen headroom terms (analysis/real_delta.py's record real-delta-20261029, committed): read by this exact path
DELTA_REAL_CSV: Path | None = REPO_ROOT / "results" / "real-delta" / "real-delta-20261029" / "delta_real.csv"
CSV_FIELDS = ("dataset", "openml_id", "version", "target_option", "data_hash", "draw_fingerprint", "missing",
              "n_train", "n_test", "T_start", "T_start_se", "R_ref", "R_ref_se", "ref_entry", "headroom_nats",
              "headroom_paired_se", "delta_headroom_term")


class DeltaRealMismatch(ValueError):
    """The frozen headroom term does not belong to these data (or is missing): refuse the label."""


def headroom_term(dataset: str, data_hash: str, missing: str, path: Path | None = None) -> float:
    """1% of the dataset's headroom from the frozen delta_real.csv; refuses a missing row, a data-hash mismatch or a
    row made under another missing-value rule than ``missing`` (the rule the caller's rows were made under)."""
    path = path or DELTA_REAL_CSV
    if path is None:  # only if DELTA_REAL_CSV is set back to None
        raise DeltaRealMismatch("the real-data headroom terms are not frozen yet (real.delta.DELTA_REAL_CSV is None)")
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    if len(rows) != 1:
        raise DeltaRealMismatch(f"{path} has {len(rows)} rows for {dataset}, not 1")
    if rows[0]["data_hash"] != data_hash:
        raise DeltaRealMismatch(f"{dataset}: delta_real.csv was made for data {rows[0]['data_hash'][:16]}, "
                                f"not {data_hash[:16]}")
    if rows[0]["missing"] != missing:
        raise DeltaRealMismatch(f"{dataset}: delta_real.csv was made under the missing-value rule "
                                f"{rows[0]['missing']!r}, not {missing!r}")
    return float(rows[0]["delta_headroom_term"])


def paired(parent_rows, child_rows) -> tuple[float, float]:
    """(ΔT = parent mean − child mean, its paired SE) over the label rows, as ``harness.loopscore._paired``."""
    p, c = np.asarray(parent_rows, dtype=np.float64), np.asarray(child_rows, dtype=np.float64)
    if p.ndim != 1 or p.shape != c.shape:
        raise ValueError(f"parent and child rows must be 1-d and the same length, not {p.shape} and {c.shape}")
    if p.size < 2:
        raise ValueError("a paired SE needs at least 2 label rows")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(c))):
        raise ValueError("per-row losses must be finite")
    d = p - c
    return float(p.mean()) - float(c.mean()), float(d.std(ddof=1)) / math.sqrt(d.size)


def delta_real(headroom_term: float | None, se_dT_ll: float) -> dict:
    """δ_real from the frozen headroom term (1% of the headroom, ``headroom_term``'s value, not the headroom itself)
    and the edit's paired SE: ``rules.delta``'s fields plus ``delta_rule``.

    ``headroom_term=None`` is the pre-stated fallback, the SE term alone (module docstring)."""
    if not math.isfinite(se_dT_ll) or se_dT_ll < 0:
        raise ValueError(f"se_dT_ll must be finite and non-negative, not {se_dT_ll!r}")
    if headroom_term is None:
        se = SE_MULT * float(se_dT_ll)
        return {"delta_headroom": None, "delta_se": se, "delta": se, "delta_binding": "se",
                "delta_rule": "se_only_fallback"}
    if not math.isfinite(headroom_term):  # a term at or below 0 (no headroom) is kept: the SE term then always binds
        raise ValueError(f"the headroom term must be finite, not {headroom_term!r}")
    return {**rules.delta(headroom_term, se_dT_ll, SE_MULT), "delta_rule": "definition5"}


def label_edit(parent_rows, child_rows, headroom_term: float | None) -> dict:
    """Every δ field of one edit on the label rows: dT_ll, se_dT_ll, label_rows, δ_real's terms, the binding term,
    near_delta, the label 1[ΔT > δ_real] and label_status "resolved", as ``harness.loopscore``'s paired fields set
    them on SCM. ``headroom_term`` is ``headroom_term(dataset, data_hash, missing)``'s value."""
    dT, se = paired(parent_rows, child_rows)
    out = {"dT_ll": dT, "se_dT_ll": se, "label_rows": int(np.asarray(parent_rows).size),
           **delta_real(headroom_term, se)}
    out["near_delta"] = rules.near_delta(dT, out["delta"], se, NEAR_DELTA_SE_MULT)
    out["label"] = rules.label(dT, out["delta"])
    out["label_status"] = "resolved"
    return out
