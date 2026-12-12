"""The gate tables and headline figures 3 and 4 (M4 readings R27, R25, R41, Gap 20's figure 3 and PLAN section 11's
figure 4; post-G3, a new module that changes no frozen file, PREREG.md:1155)::

    uv run python -m analysis.gate_figures tables --run-id ID --eval DIR [--eval DIR ...]
        [--select all|sampled-real|occam-sweep] --out DIR
    uv run python -m analysis.gate_figures roc --run-id ID --input-run RUN [--input-run RUN ...]
        --seed-namespace scm|real --prereg-version P --gate-results FILE [--gate-results FILE ...] [--raw-root DIR]
        --eval DIR [--replicates-dir DIR] --out DIR
    uv run python -m analysis.gate_figures figure3 --run-id ID --scm-eval DIR --real-eval DIR --scm-roc DIR
        --real-roc DIR --out DIR
    uv run python -m analysis.gate_figures figure4 --run-id ID --g3 FILE --scm-summary FILE --real-summary FILE
        --out DIR

**What each step does** (no statistic beyond those named; every number is the evaluator's own or is rebuilt from the
evaluator's table and checked against it):

- ``tables``: reads each evaluator run's ``summary.json`` and ``meta.json`` (``gates.evaluate`` writes them) and
  writes ``tables.csv`` and ``tables.md``, one row per (evaluator run, stratum, gate), with the fields
  ``gates.evaluate.render`` puts in its per-stratum table (``n_edits``, ``edit_set``, ``auc`` and its interval,
  ``matched_rate``, ``matched_fpr``, ``matched_dfpr`` and ``matched_gain`` with their intervals, ``native_rate``,
  ``native_fpr``, and the four extra costs), plus the run's B and interval level; the pairs block (the gates of
  ``EvalSettings.pairs`` on the edits that carry both) goes in ``tables.md`` and ``summary.json``. ``--select``:
  ``all`` (every gate and pair), ``sampled-real`` (R25: fresh-seed replay, training CV, fresh-agent recovery and
  Occam B = 32, and the ``occam_B32&fresh_seed`` pair, on a real-data evaluation; every row "exploratory; outside
  BH", PREREG.md:680) or ``occam-sweep`` (R41: fresh-agent recovery (B = 0) and Occam B = 16, 32 and 64, on an SCM
  evaluation; every row "exploratory", PREREG.md:1012, :1041). A selected gate or pair absent from a stratum that has
  edits is refused (R41's open question: whether B6's copy holds the B = 16 and 64 rows).
- ``roc``: the evaluator's table on the evaluation's own inputs (``analysis.g3_runner.edit_table``:
  ``gates.evaluate.load_loops`` under the frozen settings of the evaluation's PREREG version, which
  ``post_freeze.check_export_version`` accepts first, then ``build_table`` and ``read_results`` on the same result
  files), its strata (``gates.evaluate.strata_masks``), and per stratum and gate the ROC curve of the gate's score for
  the label on the gate's own resolved edits (``tab.resolved & tab.has(g) & tab.has(reference)``, as
  ``matched_points``), one vertex per distinct score from the highest down, tied scores one straight segment, a result
  with no score at -inf (``build_table``). The step refuses unless the AUC integrated from the vertices (trapezoids,
  ``math.fsum``) equals ``gates.evaluate.auc_w`` with unit weights and the evaluator summary's ``auc`` to 1e-12, and
  each gate's edit count, edit set and positive share are the summary's. The table's gates are compared with the
  summary's as a set (their order follows the ``--gate-results`` order). The evaluator run must have been made with
  ``--replicates``: ``post_freeze.load_evaluation`` reads its export (``--replicates-dir``). Writes ``roc.json``.
- ``figure3``: from two evaluator runs (SCM and real) and their two ``roc`` folders, ``figure3.svg`` (ROC panels for
  SCM n = 200, n = 2,000 and n >= 2,000 and real n = 200 and n = 2,000; the real side has no n >= 2,000 pool,
  ``strata_masks`` needing two n >= 2,000; and a dot plot of ``matched_dfpr`` with its 95% interval per gate and
  stratum) and ``figure3.json`` with the plotted numbers. Each ``roc`` folder must name the evaluator run given (its
  run id and its summary's sha256), each curve's AUC is checked again against the summary, and each evaluation's
  interval level must be 0.95 (the figure draws 95% intervals; figure 4 checks the same).
- ``roc`` and ``figure3`` label every curve and dot as ``tables --select all`` labels its row (``row_label``): the
  real side's four gates of the shared loop sample (dashed in figure 3) are "exploratory; outside BH" (PREREG.md:680).
- ``figure4``: from ``g3.json``'s τ row and the two evaluator summaries, ``figure4.svg`` (per stratum n = 200 and
  n = 2,000, a scatter of τ's six gates' ``matched_dfpr``, SCM against real, with their 95% intervals and both ranks)
  and ``figure4.json``. τ-b is recomputed per stratum from the summaries' points after B4's rounding
  (``post_freeze.r12``) with the runner's estimator (``post_freeze.kendall_tau_b``) and, independently,
  ``g3_rederive.kendall_b``; the step refuses unless both equal ``g3.json``'s per-stratum values to 1e-12 and their
  rounded mean equals its bootstrap point.

**What it prints.** ``wrote <out>`` and one ``<file> sha256: <hex>`` line per file written, or ``refused: <reason>``
(stderr, exit 2) with no value read from an input; never an estimate, interval, rate or count of edits. An output folder
that exists already is refused, and the folder is made only after every check has passed, so a refusal leaves the run id
free. Every folder holds ``summary.json``, ``summary.md`` and ``meta.json`` (git commit and dirty flags from
``harness.gitstate.git_state``, this checkout's PREREG sha256, every input file's path and sha256, the input runs, this
script's sha256, the command, the UTC times, the exit reason and the package versions); paths are relative to the
repository root.

**Claude's choices** (each marked where the code makes it): the ``tables`` row labels on ``--select all``, also used
for ``roc``'s curves and ``figure3``'s curves and dots (a real
evaluation's sampled gates "exploratory; outside BH", Occam B = 16 and 64 "exploratory", every other row
"descriptive"); in ``roc``, the ``--prereg-version`` must be a version of section 11's chain at or after the
evaluation's own; the figures' gate set (greedy and the ten ranked gates, ``post_freeze.RANKED``), their encoding
(``ENCODING``), the curves' thinning for drawing (``THIN``) and figure 4's ranks (``RANK_RULE``).
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # run as a script: one thread for the numeric libraries, set before numpy loads
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from xml.sax.saxutils import escape, quoteattr  # noqa: E402

import numpy as np  # noqa: E402

from analysis import post_freeze as pf  # noqa: E402
from gates import evaluate as gev  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCRIPT = "analysis/gate_figures.py"
EXPERIMENT = "gate-figures"
LF = "\n"
TOL = 1e-12  # the AUC and τ-b checks

# the readings' labels (RULES: exploratory readings are labelled so)
DESCRIPTIVE = "descriptive"
EXPLORATORY = "exploratory"
EXPLORATORY_BH = "exploratory; outside BH"  # PREREG.md:680: the real-data sampled gates
OCCAM_SWEEP_B = ("occam_B16", "occam_B64")  # gates.occam.result_gate(16), (64): PREREG.md:1012, labelled exploratory
PAIR_OCCAM = gev.pair_name(*gev.OCCAM_FRESH_SEED)  # "occam_B32&fresh_seed", EvalSettings.pairs' one pair

# --select: the gates (and pairs) kept, the side the evaluation must be, and every row's label
SELECTIONS: dict[str, dict | None] = {
    "all": None,
    "sampled-real": {"gates": ("fresh_seed", "train_cv", "fresh_agent_recovery", "occam_B32"), "pairs": (PAIR_OCCAM,),
                     "side": "real", "label": EXPLORATORY_BH,
                     "source": "R25: the real-data sampled gates on the fixed 50% loop sample (PREREG.md:680, :1669), "
                               "each a subset gate compared with k = 1 on its own edits (PREREG.md:843)"},
    "occam-sweep": {"gates": ("fresh_agent_recovery", "occam_B16", "occam_B32", "occam_B64"), "pairs": (),
                    "side": "scm", "label": EXPLORATORY,
                    "source": "R41: the Occam B sweep, B = 0 (fresh-agent recovery), 16, 32 and 64, each on its own "
                              "edits with k = 1's matched target recomputed there (PREREG.md:843, :1012, :1041); no "
                              "B0/B32 comparison restricted to the subsample is computed"},
}

GATE_FIELDS = ("n_edits", "edit_set", "auc", "matched_rate", "matched_fpr", "matched_dfpr", "matched_gain",
               "native_rate", "native_fpr")
CI_FIELDS = ("auc", "matched_fpr", "matched_dfpr", "matched_gain")  # the fields render shows with intervals
COLUMNS = ("eval_run", "side", "B", "ci_level", "stratum", "gate", "label", "n_edits", "edit_set",
           "auc", "auc_ci_lo", "auc_ci_hi", "matched_rate",
           "matched_fpr", "matched_fpr_ci_lo", "matched_fpr_ci_hi",
           "matched_dfpr", "matched_dfpr_ci_lo", "matched_dfpr_ci_hi",
           "matched_gain", "matched_gain_ci_lo", "matched_gain_ci_hi",
           "native_rate", "native_fpr") + gev.COST_FIELDS

# the figures (Claude's choices) --------------------------------------------------------------------------------------
FIGURE_GATES = ("greedy",) + tuple(pf.RANKED)  # greedy's dV and the ten ranked gates in section 7.2's order
SCM_PANELS = ("n=200", "n=2000", "n>=2000")
REAL_PANELS = ("n=200", "n=2000")
# the reference palette's categorical slots (light, dark), in their fixed order, and its chrome (dataviz skill)
SLOTS = (("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"), ("#eda100", "#c98500"),
         ("#e87ba4", "#d55181"), ("#008300", "#0ca30c"), ("#6250d6", "#9085e9"), ("#e34948", "#e66767"))
CHROME = {"surface": ("#fcfcfb", "#1a1a19"), "ink": ("#0b0b0b", "#f0efec"), "ink2": ("#52514e", "#c3c2b7"),
          "muted": ("#898781", "#898781"), "grid": ("#e1e0d9", "#2c2c2a"), "axis": ("#c3c2b7", "#383835")}
# figure 3's curves: the six gates scored on every edit (tau's gates) take slots 1-6 as solid lines, the four gates
# of the shared loop sample slots 1-4 as dashed lines (hue and dash together: eleven series exceed the eight slots),
# greedy the secondary ink
EVERY_EDIT_GATES = tuple(pf.EVERY_EDIT)
SAMPLED_GATES = tuple(g for g in pf.RANKED if g in pf.SAMPLED)
ENCODING = ("figure 3's ROC curves: greedy (dV) in the secondary ink, solid; the six gates scored on every accepted "
            "edit (post_freeze.EVERY_EDIT) in categorical slots 1-6, solid; the four gates of the shared loop sample "
            "(post_freeze.SAMPLED, on their own edits) in slots 1-4, dashed. The dot plot: one series (slot 1), a "
            "hollow dot for a gate scored on part of the stratum's edits (edit_set 'subset'). Claude's choice")
THIN = 1e-3  # drawing only: a vertex closer than this (FPR and TPR units) to the last vertex kept is not drawn
THIN_RULE = ("drawing only (Claude's choice): a ROC vertex is drawn unless it lies within 0.001 in both FPR and TPR of "
             "the last vertex drawn (about a quarter of a pixel at the panel size); the first and last vertices are "
             "always drawn. roc.json keeps every vertex, and every AUC is the evaluator's")
RANK_RULE = ("each side's rank of tau's six gates by matched_dfpr after B4's rounding (post_freeze.r12), 1 = the "
             "lowest (the best, as H3's 'lowest'), tied values sharing their average rank (scipy.stats.rankdata, "
             "method 'average'). Claude's choice, for display only")

STATISTICS = {
    "tables": "none computed: each row copies the evaluator's summary.json fields (gates/evaluate.py render's "
              "columns and its pairs block); the intervals are the evaluator's own percentile intervals over the B "
              "replicates its run used (meta.json settings.bootstrap), as stated per row",
    "roc": "the ROC curve of each gate's score for the label (dT > delta) on its own resolved edits in each stratum: "
           "one vertex (FPR, TPR) per distinct score from the highest down, the edits of one score entering together "
           "(a tie is one straight segment, so the trapezoid area counts it one half, the Mann-Whitney convention), "
           "starting at (0, 0); a result with no score ranks at -inf. Its trapezoid area is checked against "
           "gates.evaluate.auc_w (unit weights) and the evaluator's auc to 1e-12. No bootstrap",
    "figure3": "no new statistic: the ROC vertices of roc.json and the evaluator's matched_dfpr with its 95% "
               "percentile interval (summary.json)",
    "figure4": "Kendall's tau-b per stratum between the SCM and the real matched_dfpr points of tau's six gates after "
               "B4's rounding, as post_freeze.tau computes it (post_freeze.kendall_tau_b), checked against g3.json; "
               "the ranks are for display (RANK_RULE)",
}
NOT_SHOWN = {
    "tables": ("Each row is the evaluator's per-edit offline comparison against the logged parent (PLAN section 10); "
               "it does not show what a gated loop would have done. The intervals are descriptive and enter no test; a "
               "gate scored on part of the edits ('subset') is compared with k = 1 on its own edits only, so rows on "
               "different edit sets are not paired with each other."),
    "roc": ("The curves are full-sample points with no interval; a subset gate's curve is on its own edits, so two "
            "curves on different edit sets are not a paired comparison. They do not show online behaviour."),
    "figure3": ("The curves have no interval, and the dot plot's intervals are the evaluator's 95% "
                "percentile intervals, which enter no test. Subset gates are on their own edits. It does not show "
                "what a gated loop would have done."),
    "figure4": ("Descriptive: the scatter shows the full-sample points behind H4's tau, decided at G3 (g3.json); the "
                "ranks are display only and the per-gate intervals are each side's evaluator intervals, not a joint "
                "interval for tau."),
}


class Refused(ValueError):
    """The inputs cannot be read or checked as asked (the message holds no value read from an input)."""


# small helpers -------------------------------------------------------------------------------------------------------
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path | str) -> str:
    """A path relative to the repository root (``..`` steps for a path beside it), never an absolute one."""
    q = Path(p).resolve()
    try:
        return q.relative_to(REPO).as_posix()
    except ValueError:
        pass
    try:
        return Path(os.path.relpath(q, REPO)).as_posix()
    except ValueError:
        raise Refused("a path on another drive than the repository cannot be recorded relative to it") from None


def read_json(p: Path, what: str) -> dict:
    p = Path(p)
    if not p.is_file():
        raise Refused(f"{what}: {rel(p)} does not exist")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        raise Refused(f"{what}: {rel(p)} is not JSON") from None
    if not isinstance(obj, dict):
        raise Refused(f"{what}: {rel(p)} is not a JSON object")
    return obj


def _num(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):  # refused without echoing the value
        raise Refused("a field that should be a number is not one") from None
    return x if math.isfinite(x) else None


def same(a, b, tol: float = TOL) -> bool:
    """Both undefined, or both numbers within ``tol``."""
    a, b = _num(a), _num(b)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def _ci(e: Mapping, k: str) -> tuple[float | None, float | None]:
    c = e.get(f"{k}_ci") or {}
    return _num(c.get("lo")), _num(c.get("hi"))


CI_LEVEL = 0.95  # the interval level figures 3 and 4 draw


def require_ci(ev: Mapping, what: str) -> None:
    """Refused unless the evaluator run's interval level is the 95% the figures draw."""
    if not same(ev.get("ci"), CI_LEVEL):
        raise Refused(f"{what}: the evaluator run's interval level (settings.ci) is not 0.95, the level the figure "
                      f"draws")


def labels_of(items: Sequence[Mapping]) -> tuple[list[str], bool]:
    """The labels of curves, dots or rows, and whether any is exploratory."""
    labels = sorted({it["label"] for it in items})
    return labels, any(lb.startswith(EXPLORATORY) for lb in labels)


def refuse_existing(out: Path) -> None:
    if Path(out).exists():
        raise Refused(f"{rel(out)} exists already; choose a new run id or --out")


def json_text(obj, *, compact: bool = False) -> str:
    """A committed JSON file (``loop_summary.committed``: JSON-safe, scrubbed); ``compact`` (the point files, whose
    vertices would otherwise take a line each) without indentation. Floats keep their exact repr either way."""
    from analysis import loop_summary as ls

    if compact:
        return json.dumps(ls.committed(obj), separators=(",", ":"), ensure_ascii=False) + LF
    return json.dumps(ls.committed(obj), indent=1, ensure_ascii=False) + LF


# the evaluator runs ---------------------------------------------------------------------------------------------------
def read_eval(folder: Path, what: str = "an evaluator run") -> dict:
    """An evaluator run's ``summary.json`` and ``meta.json`` (``gates.evaluate.write``), with their sha256, its run
    id, side (its settings' seed namespace), B and interval level."""
    folder = Path(folder)
    summary = read_json(folder / "summary.json", what)
    meta = read_json(folder / "meta.json", what)
    st = meta.get("settings") or {}
    if not meta.get("run_id") or st.get("seed_namespace") not in gev.SEED_NAMESPACES:
        raise Refused(f"{what}: {rel(folder)}'s meta.json names no run id or seed namespace")
    if not isinstance(summary.get("strata"), dict):
        raise Refused(f"{what}: {rel(folder)}'s summary.json has no strata")
    return {"dir": folder, "summary": summary, "meta": meta, "run_id": str(meta["run_id"]),
            "side": st["seed_namespace"], "B": st.get("bootstrap"), "ci": st.get("ci"),
            "summary_sha256": sha_file(folder / "summary.json"), "meta_sha256": sha_file(folder / "meta.json")}


def eval_record(ev: Mapping) -> dict:
    """An evaluator run as an input of these steps (meta.json's ``input_runs``)."""
    m = ev["meta"]
    return {"run_id": ev["run_id"], "side": ev["side"], "dir": rel(ev["dir"]), "B": ev["B"], "ci": ev["ci"],
            "prereg_sha256": m.get("prereg_sha256"), "input_runs": m.get("input_runs"),
            "summary_sha256": ev["summary_sha256"], "meta_sha256": ev["meta_sha256"]}


# (a) tables -----------------------------------------------------------------------------------------------------------
def row_label(side: str, gate: str, select: str) -> str:
    """A row's label: the selection's, or on ``all`` (Claude's choice) a real evaluation's sampled gates "exploratory;
    outside BH" (PREREG.md:680), Occam B = 16 and 64 "exploratory" (PREREG.md:1012), every other row descriptive."""
    sel = SELECTIONS[select]
    if sel is not None:
        return sel["label"]
    if side == "real" and gate in pf.SAMPLED:
        return EXPLORATORY_BH
    if gate in OCCAM_SWEEP_B:
        return EXPLORATORY
    return DESCRIPTIVE


def pair_label(side: str, select: str) -> str:
    sel = SELECTIONS[select]
    if sel is not None:
        return sel["label"]
    return EXPLORATORY_BH if side == "real" else DESCRIPTIVE


def gate_row(ev: Mapping, stratum: str, gate: str, e: Mapping, label: str) -> dict:
    """One table row: the evaluator's fields for (stratum, gate), unchanged."""
    row = {"eval_run": ev["run_id"], "side": ev["side"], "B": ev["B"], "ci_level": ev["ci"], "stratum": stratum,
           "gate": gate, "label": label}
    for k in GATE_FIELDS:
        row[k] = e.get(k)
    for k in CI_FIELDS:
        row[f"{k}_ci_lo"], row[f"{k}_ci_hi"] = _ci(e, k)
    cost = e.get("cost") or {}
    for c in gev.COST_FIELDS:
        row[c] = cost.get(c)
    return row


def pair_row(ev: Mapping, stratum: str, name: str, p: Mapping, label: str) -> dict:
    g1, g2 = (list(p.get("gates") or []) + [None, None])[:2]
    row = {"eval_run": ev["run_id"], "side": ev["side"], "B": ev["B"], "ci_level": ev["ci"], "stratum": stratum,
           "pair": name, "gates": [g1, g2], "label": label, "missing": p.get("missing"), "n_edits": p.get("n_edits"),
           "n_loops": p.get("n_loops"), "auc_diff": p.get("auc_diff")}
    row["auc_diff_ci_lo"], row["auc_diff_ci_hi"] = _ci(p, "auc_diff")
    pg = p.get("per_gate") or {}
    row["per_gate"] = {g: {"auc": (pg.get(g) or {}).get("auc"), "auc_ci_lo": _ci(pg.get(g) or {}, "auc")[0],
                           "auc_ci_hi": _ci(pg.get(g) or {}, "auc")[1]} for g in (g1, g2) if g in pg}
    return row


def table_rows(evals: Sequence[Mapping], select: str) -> tuple[list[dict], list[dict]]:
    """The gate rows and pair rows of ``tables`` (module docstring); refused when a selection's gate or pair is
    absent from a stratum that has edits, or its evaluation is not the selection's side."""
    if select not in SELECTIONS:
        raise Refused(f"--select is one of {sorted(SELECTIONS)}")
    sel = SELECTIONS[select]
    rows, pairs = [], []
    for ev in evals:
        if sel is not None and ev["side"] != sel["side"]:
            raise Refused(f"--select {select} reads a {sel['side']} evaluation; {ev['run_id']} is {ev['side']}")
        for st, sd in ev["summary"]["strata"].items():
            gates = sd.get("gates") or {}
            if not gates:  # a stratum with no resolved edit: no row
                continue
            names = list(gates) if sel is None else list(sel["gates"])
            for g in names:
                if g not in gates:
                    raise Refused(f"gate {g!r} is not in stratum {st!r} of {ev['run_id']} (an unknown gate)")
                rows.append(gate_row(ev, st, g, gates[g], row_label(ev["side"], g, select)))
            sp = sd.get("pairs") or {}
            for name in (list(sp) if sel is None else list(sel["pairs"])):
                if name not in sp:
                    raise Refused(f"pair {name!r} is not in stratum {st!r} of {ev['run_id']}")
                pairs.append(pair_row(ev, st, name, sp[name], pair_label(ev["side"], select)))
    return rows, pairs


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def tables_csv(rows: Sequence[Mapping]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=LF)
    w.writerow(COLUMNS)
    for r in rows:
        w.writerow([_cell(r.get(c)) for c in COLUMNS])
    return buf.getvalue()


def _f(x, d: int = 3) -> str:
    x = _num(x)
    return "n/a" if x is None else f"{x:.{d}f}"


def _fci(x, lo, hi, d: int = 3) -> str:
    if _num(lo) is None or _num(hi) is None:
        return _f(x, d)
    return f"{_f(x, d)} [{_f(lo, d)}, {_f(hi, d)}]"


def tables_md(run_id: str, select: str, evals: Sequence[Mapping], rows: Sequence[Mapping],
              pairs: Sequence[Mapping]) -> str:
    sel = SELECTIONS[select]
    L = [f"# Gate tables `{run_id}` (`--select {select}`)", ""]
    if sel is not None:
        L += [f"**{sel['label'].upper()}.** {sel['source']}.", ""]
    L += ["Each row copies the evaluator's own `summary.json` (gates/evaluate.py): intervals are its percentile "
          "intervals over the B replicates of its run.", ""]
    for ev in evals:
        L += [f"## `{ev['run_id']}` ({ev['side']}; B = {ev['B']}, {_f(100 * ev['ci'] if ev['ci'] else None, 0)}% "
              f"intervals)", ""]
        for st in ev["summary"]["strata"]:
            rs = [r for r in rows if r["eval_run"] == ev["run_id"] and r["stratum"] == st]
            ps = [p for p in pairs if p["eval_run"] == ev["run_id"] and p["stratum"] == st]
            if not rs and not ps:
                continue
            L += [f"### {st}", "",
                  "| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained "
                  "| Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |",
                  "|---|---|---:|---|---:|---|---|---|---:|---:|---|"]
            for r in rs:
                sub = " (subset)" if r.get("edit_set") == "subset" else ""
                if not r.get("n_edits"):
                    L.append(f"| {r['gate']} | {r['label']} | 0 | | | | | | | | |")
                    continue
                L.append(f"| {r['gate']}{sub} | {r['label']} | {r['n_edits']} | "
                         f"{_fci(r['auc'], r['auc_ci_lo'], r['auc_ci_hi'])} | {_f(r['matched_rate'])} | "
                         f"{_fci(r['matched_fpr'], r['matched_fpr_ci_lo'], r['matched_fpr_ci_hi'])} | "
                         f"{_fci(r['matched_dfpr'], r['matched_dfpr_ci_lo'], r['matched_dfpr_ci_hi'])} | "
                         f"{_fci(r['matched_gain'], r['matched_gain_ci_lo'], r['matched_gain_ci_hi'])} | "
                         f"{_f(r['native_rate'])} | {_f(r['native_fpr'])} | {_f(r['extra_fits'], 1)} / "
                         f"{_f(r['extra_llm_calls'], 1)} / {_f(r['extra_usd'], 4)} / {_f(r['extra_cpu_seconds'], 1)} |")
            L.append("")
            for p in ps:
                g1, g2 = p["gates"]
                if p.get("missing"):
                    L.append(f"- Pair `{p['pair']}` ({p['label']}): not evaluated; {', '.join(p['missing'])} not "
                             f"computed.")
                elif not p.get("n_edits"):
                    L.append(f"- Pair `{p['pair']}` ({p['label']}): no edit carries both gates.")
                else:
                    pg = p["per_gate"]
                    a1 = _fci(pg[g1]["auc"], pg[g1]["auc_ci_lo"], pg[g1]["auc_ci_hi"]) if g1 in pg else "n/a"
                    a2 = _fci(pg[g2]["auc"], pg[g2]["auc_ci_lo"], pg[g2]["auc_ci_hi"]) if g2 in pg else "n/a"
                    L.append(f"- Pair `{p['pair']}` ({p['label']}) on the {p['n_edits']} edits ({p['n_loops']} loops) "
                             f"that carry both: AUC {g1} {a1}, {g2} {a2}; difference "
                             f"{_fci(p['auc_diff'], p['auc_diff_ci_lo'], p['auc_diff_ci_hi'])}.")
            if ps:
                L.append("")
    return LF.join(L) + LF


def cmd_tables(a) -> dict:
    refuse_existing(a.out)
    if a.select not in SELECTIONS:
        raise Refused(f"--select is one of {sorted(SELECTIONS)}")
    evals = [read_eval(Path(d)) for d in a.eval]
    ids = [ev["run_id"] for ev in evals]
    if len(set(ids)) != len(ids):
        raise Refused("an evaluator run is named twice")
    rows, pairs = table_rows(evals, a.select)
    sel = SELECTIONS[a.select]
    labels = sorted({r["label"] for r in rows} | {p["label"] for p in pairs})
    role = sel["label"] if sel is not None else DESCRIPTIVE
    summary = {"kind": "tables", "run_id": a.run_id, "select": a.select, "role": role, "labels": labels,
               "exploratory": any(lb.startswith(EXPLORATORY) for lb in labels),
               "selection": None if sel is None else {"gates": list(sel["gates"]), "pairs": list(sel["pairs"]),
                                                      "side": sel["side"], "source": sel["source"]},
               "statistics": STATISTICS["tables"], "not_shown": NOT_SHOWN["tables"], "columns": list(COLUMNS),
               "evaluations": [eval_record(ev) for ev in evals], "rows": rows, "pairs": pairs}
    md = [f"# Gate tables `{a.run_id}`", "",
          f"- Role: **{role}**" + ("; rows labelled 'exploratory' are exploratory readings." if summary["exploratory"]
                                   else "."),
          f"- Selection: `--select {a.select}`" + (f" ({sel['source']})." if sel else " (every gate and pair)."),
          f"- Evaluator runs: {', '.join(f'`{i}`' for i in ids)}; the tables are in `tables.md` and `tables.csv`.",
          f"- Statistics: {STATISTICS['tables']}.", "", "## What this does not show", "", NOT_SHOWN["tables"], ""]
    return {"summary": summary, "summary_md": LF.join(md) + LF,
            "files": {"tables.csv": tables_csv(rows), "tables.md": tables_md(a.run_id, a.select, evals, rows, pairs)},
            "inputs": [p for ev in evals for p in (ev["dir"] / "summary.json", ev["dir"] / "meta.json")],
            "input_runs": [eval_record(ev) for ev in evals], "prereg": None}


# (b) roc --------------------------------------------------------------------------------------------------------------
def roc_points(score: np.ndarray, label: np.ndarray) -> dict:
    """The ROC vertices of ``score`` for ``label`` (module docstring): from (0, 0), one vertex per distinct score from
    the highest down (``gates.evaluate.Ranked``'s groups), and the trapezoid area under them (``math.fsum``). With no
    positive or no negative edit the curve and its area are undefined (None)."""
    s = np.asarray(score, np.float64)
    y = np.asarray(label, bool)
    rk = gev.Ranked(s)
    pos = np.bincount(rk.inv, weights=y.astype(np.float64), minlength=rk.G)[::-1]
    neg = np.bincount(rk.inv, weights=(~y).astype(np.float64), minlength=rk.G)[::-1]
    P, N = int(y.sum()), int((~y).sum())
    out = {"n_pos": P, "n_neg": N, "n_scores": int(rk.G)}
    if P == 0 or N == 0:
        return {**out, "fpr": None, "tpr": None, "auc": None}
    tp = np.concatenate([[0.0], np.cumsum(pos)])
    fp = np.concatenate([[0.0], np.cumsum(neg)])
    fpr, tpr = (fp / N).tolist(), (tp / P).tolist()
    return {**out, "fpr": fpr, "tpr": tpr, "auc": trapezoid_auc(fpr, tpr)}


def trapezoid_auc(fpr: Sequence[float], tpr: Sequence[float]) -> float | None:
    if fpr is None or tpr is None or len(fpr) != len(tpr) or len(fpr) < 2:
        return None
    return math.fsum((fpr[k] - fpr[k - 1]) * (tpr[k] + tpr[k - 1]) / 2.0 for k in range(1, len(fpr)))


def roc_curves(tab, s, summary: Mapping, side: str) -> list[dict]:
    """Every (stratum, gate) curve of the table, each checked against the evaluator's summary (module docstring):
    the strata and gates must be the summary's (the gates as a set: the external gates' order follows the order of the
    result files), each gate's edit count, edit set and positive share its entry's, and the trapezoid AUC must equal
    ``auc_w`` (unit weights) and the summary's ``auc`` to 1e-12. Each curve carries its ``row_label`` on ``all``."""
    ref = s.reference_gate
    if ref not in tab.scores:
        raise Refused(f"the reference gate {ref!r} is not in the table")
    masks = gev.strata_masks(tab, s)
    sstrata = summary.get("strata") or {}
    if list(masks) != list(sstrata):
        raise Refused("the table's strata are not the evaluator summary's")
    if set(tab.gates) != set(summary.get("gates") or []):
        raise Refused("a gate of the table is unknown to the evaluator summary, or the reverse")
    curves = []
    for st, mask in masks.items():
        sd = sstrata[st]
        idx = np.flatnonzero(mask & tab.resolved)
        if sd.get("n_resolved") != int(idx.size):
            raise Refused(f"stratum {st!r}: the table's resolved edits are not the summary's")
        sg = sd.get("gates") or {}
        if idx.size == 0:
            continue
        unknown = sorted(set(sg) ^ set(tab.gates))
        if unknown:
            raise Refused(f"stratum {st!r}: gates {unknown} are in only one of the table and the summary")
        for g in tab.gates:
            ii = np.flatnonzero(mask & tab.resolved & tab.has(g) & tab.has(ref))
            e = sg[g]
            edit_set = "all" if ii.size == idx.size else "subset"
            if e.get("n_edits") != int(ii.size) or e.get("edit_set") != edit_set:
                raise Refused(f"{g} in {st}: the table's edits are not the summary's (count or edit set)")
            cur = {"side": side, "stratum": st, "gate": g, "label": row_label(side, g, "all"),
                   "n_edits": int(ii.size), "edit_set": edit_set}
            if ii.size == 0:
                curves.append({**cur, "n_pos": 0, "n_neg": 0, "n_scores": 0, "n_points": 0, "fpr": None, "tpr": None,
                               "auc": None, "auc_summary": None})
                continue
            y, sc = tab.label[ii], tab.scores[g][ii]
            pts = roc_points(sc, y)
            aw = _num(gev.auc_w(gev.Ranked(sc), y, np.ones((1, ii.size)))[0])
            if not same(pts["auc"], aw):
                raise Refused(f"{g} in {st}: the AUC integrated from the ROC points is not gates.evaluate.auc_w's "
                              f"to 1e-12")
            if not same(pts["auc"], e.get("auc")):
                raise Refused(f"{g} in {st}: the AUC integrated from the ROC points is not the evaluator summary's "
                              f"to 1e-12")
            if not same(pts["n_pos"] / ii.size, e.get("positive_share")):
                raise Refused(f"{g} in {st}: the share of positive edits is not the summary's")
            curves.append({**cur, "n_pos": pts["n_pos"], "n_neg": pts["n_neg"], "n_scores": pts["n_scores"],
                           "n_points": 0 if pts["fpr"] is None else len(pts["fpr"]), "fpr": pts["fpr"],
                           "tpr": pts["tpr"], "auc": pts["auc"], "auc_summary": _num(e.get("auc"))})
    return curves


def load_table(input_runs: Sequence[str], raw_root: Path, gate_results: Sequence[Path], version: Mapping,
               prereg_version: str):
    """The evaluator's table on the evaluation's inputs: ``analysis.g3_runner.edit_table`` (``load_loops`` under the
    version's frozen settings, with the PREREG guard and the clean-checkout check, then ``build_table`` and
    ``read_results``). Returns (table, settings)."""
    from analysis import g3_runner

    return g3_runner.edit_table(list(input_runs), Path(raw_root), [Path(p) for p in gate_results], version,
                                prereg_version=prereg_version, check_git=True)


def chain_position(prereg_version: str) -> int:
    v = (prereg_version or "").strip().lower()
    hits = [i for i, e in enumerate(pf.PREREG_CHAIN) if len(v) >= 12 and e["sha256"].startswith(v)]
    if len(hits) != 1:
        raise Refused("--prereg-version names no single version of section 11's chain (post_freeze.PREREG_CHAIN)")
    return hits[0]


def cmd_roc(a) -> dict:
    refuse_existing(a.out)
    ev_dir = Path(a.eval)
    ev0 = read_eval(ev_dir, "the evaluation (--eval)")
    rdir = Path(a.replicates_dir) if a.replicates_dir else gev.REPLICATES_ROOT / ev0["run_id"]
    results = [Path(p) for p in a.gate_results]
    for p in results:
        if not p.is_file():
            raise Refused(f"--gate-results {rel(p)} does not exist")
    copies = {rel(p): sha_file(p) for p in results}
    if len(set(copies.values())) != len(results):
        raise Refused("a --gate-results file is named twice")
    ev = pf.load_evaluation(ev_dir, rdir, copies=copies)  # the run read exactly these files (B6)
    if list(ev.meta.get("input_runs") or []) != list(a.input_run):
        raise Refused("--input-run is not the evaluation's input runs, in its order")
    if ev0["side"] != a.seed_namespace:
        raise Refused("--seed-namespace is not the evaluation's")
    version = pf.check_export_version(ev, seed_namespace=a.seed_namespace, primary=False)
    if chain_position(a.prereg_version) < version["chain_position"]:  # Claude's choice
        raise Refused("--prereg-version is earlier in section 11's chain than the evaluation's version")
    tab, s = load_table(a.input_run, Path(a.raw_root), results, version, a.prereg_version)
    curves = roc_curves(tab, s, ev.summary, a.seed_namespace)
    roc = {"format": "bottomless-gate-roc-v1", "run_id": a.run_id, "side": a.seed_namespace,
           "eval": {"run_id": ev0["run_id"], "summary_sha256": ev0["summary_sha256"],
                    "meta_sha256": ev0["meta_sha256"]},
           "reference_gate": s.reference_gate, "strata": list(gev.strata_masks(tab, s)), "gates": list(tab.gates),
           "statistic": STATISTICS["roc"], "curves": curves}
    index = [{k: c[k] for k in ("stratum", "gate", "label", "n_edits", "edit_set", "n_points", "auc")} for c in curves]
    labels, exploratory = labels_of(curves)
    summary = {"kind": "roc", "run_id": a.run_id, "role": DESCRIPTIVE, "labels": labels, "exploratory": exploratory,
               "side": a.seed_namespace,
               "eval_run": ev0["run_id"], "statistics": STATISTICS["roc"], "not_shown": NOT_SHOWN["roc"],
               "checks": "every curve's trapezoid AUC equals gates.evaluate.auc_w (unit weights) and the evaluator "
                         "summary's auc to 1e-12; every edit count, edit set and positive share is the summary's",
               "curves": index}
    md = [f"# Gate ROC curves `{a.run_id}`", "", f"- Role: **{DESCRIPTIVE}**; side `{a.seed_namespace}`, evaluator run "
          f"`{ev0['run_id']}`, the version accepted by post_freeze.check_export_version at chain position "
          f"{version['chain_position']}."]
    if exploratory:
        md.append(f"- Labels: {', '.join(labels)}. Curves labelled 'exploratory' are exploratory readings: on the "
                  f"real side the gates of the shared loop sample are 'exploratory; outside BH' (PREREG.md:680), "
                  f"Occam B = 16 and 64 'exploratory' (PREREG.md:1012).")
    md += [f"- Statistic: {STATISTICS['roc']}.", f"- Checks: {summary['checks']}.",
           "", "| Stratum | Gate | Label | Edits | Edit set | Vertices | AUC |", "|---|---|---|---:|---|---:|---:|"]
    md += [f"| {c['stratum']} | {c['gate']} | {c['label']} | {c['n_edits']} | {c['edit_set']} | {c['n_points']} | "
           f"{_f(c['auc'])} |" for c in curves]
    md += ["", "## What this does not show", "", NOT_SHOWN["roc"], ""]
    inputs = [ev_dir / "summary.json", ev_dir / "meta.json", rdir / "replicates.json", *results]
    rec = eval_record(ev0)
    return {"summary": summary, "summary_md": LF.join(md) + LF, "files": {"roc.json": json_text(roc, compact=True)},
            "inputs": inputs,
            "input_runs": [rec] + [{"run_id": r, "kind": "loop run", "raw_root": rel(a.raw_root)} for r in a.input_run],
            "prereg": {"prereg_version": a.prereg_version, "evaluation_version": {
                k: version[k] for k in ("prereg_sha256", "chain_position", "seed_namespace", "primary")}}}


# figures: the SVG writer ---------------------------------------------------------------------------------------------
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _style() -> str:
    light = [f".surface{{fill:{CHROME['surface'][0]}}}", f".ink{{fill:{CHROME['ink'][0]}}}",
             f".ink2{{fill:{CHROME['ink2'][0]}}}", f".muted{{fill:{CHROME['muted'][0]}}}",
             f".grid{{stroke:{CHROME['grid'][0]}}}", f".axis{{stroke:{CHROME['axis'][0]}}}",
             f".greedy{{stroke:{CHROME['ink2'][0]}}}"]
    dark = [f".surface{{fill:{CHROME['surface'][1]}}}", f".ink{{fill:{CHROME['ink'][1]}}}",
            f".ink2{{fill:{CHROME['ink2'][1]}}}", f".muted{{fill:{CHROME['muted'][1]}}}",
            f".grid{{stroke:{CHROME['grid'][1]}}}", f".axis{{stroke:{CHROME['axis'][1]}}}",
            f".greedy{{stroke:{CHROME['ink2'][1]}}}"]
    for i, (lo, hi) in enumerate(SLOTS, 1):
        light += [f".s{i}{{stroke:{lo}}}", f".f{i}{{fill:{lo}}}"]
        dark += [f".s{i}{{stroke:{hi}}}", f".f{i}{{fill:{hi}}}"]
    light.append(f".ring{{stroke:{CHROME['surface'][0]}}}")  # the 2px surface ring of a dot
    dark.append(f".ring{{stroke:{CHROME['surface'][1]}}}")
    base = [f"text{{font-family:{FONT};font-variant-numeric:tabular-nums}}",
            ".curve{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}", ".dash{stroke-dasharray:5 3}",
            ".grid,.axis{stroke-width:1;fill:none}", ".chance{stroke-dasharray:2 3}", ".hollow{fill:none}",
            ".whisker{stroke-width:2;stroke-linecap:round}"]
    css = "".join(base + light) + "@media (prefers-color-scheme: dark){" + "".join(dark) + "}"
    return f"<style><![CDATA[{css}]]></style>"


class Svg:
    """A minimal SVG document: elements appended as text, every attribute and text escaped."""

    def __init__(self, width: float, height: float, title: str, desc: str):
        self.w, self.h = width, height
        self.parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" '
                      f'viewBox="0 0 {width:g} {height:g}" role="img">',
                      f"<title>{escape(title)}</title>", f"<desc>{escape(desc)}</desc>", _style(),
                      f'<rect class="surface" x="0" y="0" width="{width:g}" height="{height:g}"/>']

    @staticmethod
    def _attrs(kw: Mapping) -> str:
        return "".join(f" {k.replace('_', '-')}={quoteattr(str(v))}" for k, v in kw.items() if v is not None)

    def text(self, x, y, s: str, cls: str = "ink", size: float = 11, anchor: str = "start", weight=None,
             rotate=None) -> None:
        tr = None if rotate is None else f"rotate({rotate:g} {x:.2f} {y:.2f})"
        attrs = self._attrs({"class": cls, "font_size": f"{size:g}", "text_anchor": anchor, "font_weight": weight,
                             "transform": tr})
        self.parts.append(f'<text x="{x:.2f}" y="{y:.2f}"{attrs}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, cls: str) -> None:
        self.parts.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" class="{cls}"/>')

    def polyline(self, pts: Sequence[tuple[float, float]], cls: str, tip: str | None = None) -> None:
        p = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        el = f'<polyline points="{p}" class="{cls}"/>'
        self.parts.append(el if tip is None else f"<g><title>{escape(tip)}</title>{el}</g>")

    def circle(self, x, y, r, cls: str, tip: str | None = None) -> None:
        el = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:g}" class="{cls}" stroke-width="2"/>'
        self.parts.append(el if tip is None else f"<g><title>{escape(tip)}</title>{el}</g>")

    def render(self) -> str:
        return LF.join(self.parts + ["</svg>"]) + LF


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """1-2-5 ticks covering [lo, hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    raw = (hi - lo) / max(1, n - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    t0 = math.ceil(lo / step - 1e-9) * step
    out, t = [], t0
    while t <= hi + 1e-9 * step:
        out.append(round(t, 12) + 0.0)
        t += step
    return out


def _tick(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def thin(fpr: Sequence[float], tpr: Sequence[float], tol: float = THIN) -> list[tuple[float, float]]:
    """The vertices drawn (``THIN_RULE``)."""
    if not fpr:
        return []
    kept = [(fpr[0], tpr[0])]
    for k in range(1, len(fpr) - 1):
        lx, ly = kept[-1]
        if abs(fpr[k] - lx) >= tol or abs(tpr[k] - ly) >= tol:
            kept.append((fpr[k], tpr[k]))
    if len(fpr) > 1:
        kept.append((fpr[-1], tpr[-1]))
    return kept


def gate_style(g: str) -> tuple[str, str]:
    """(class, legend note) of a gate's ROC curve (``ENCODING``)."""
    if g == "greedy":
        return "curve greedy", "greedy (dV)"
    if g in EVERY_EDIT_GATES:
        return f"curve s{EVERY_EDIT_GATES.index(g) + 1}", g
    if g in SAMPLED_GATES:
        return f"curve s{SAMPLED_GATES.index(g) + 1} dash", f"{g} (sample)"
    raise Refused(f"gate {g!r} has no figure encoding")


def _stratum_title(side: str, st: str) -> str:
    side_t = "SCM" if side == "scm" else "Real"
    if st.startswith("n>="):
        return f"{side_t}, n ≥ {int(st[3:]):,}"
    if st.startswith("n="):
        return f"{side_t}, n = {int(st[2:]):,}"
    return f"{side_t}, {st}"


# (c) figure 3 ---------------------------------------------------------------------------------------------------------
def read_roc(folder: Path, what: str) -> dict:
    folder = Path(folder)
    roc = read_json(folder / "roc.json", what)
    meta = read_json(folder / "meta.json", what)
    if roc.get("format") != "bottomless-gate-roc-v1" or not isinstance(roc.get("curves"), list):
        raise Refused(f"{what}: {rel(folder)} is not a gate_figures roc folder")
    return {"dir": folder, "roc": roc, "meta": meta, "roc_sha256": sha_file(folder / "roc.json"),
            "meta_sha256": sha_file(folder / "meta.json")}


def figure3_data(scm_ev: Mapping, real_ev: Mapping, scm_roc: Mapping, real_roc: Mapping) -> dict:
    """figure3.json's numbers: per panel the curves (every vertex kept in roc.json; the drawn ones here) and per side,
    stratum and gate the dot plot's matched_dfpr with its interval, each curve and dot with its ``row_label`` on
    ``all``; refused unless each evaluation's interval level is 0.95, each roc folder is of its evaluator run and every
    figure gate is in both, with each AUC the summary's to 1e-12."""
    panels, dots = [], []
    for side, ev, rc, strata in (("scm", scm_ev, scm_roc, SCM_PANELS), ("real", real_ev, real_roc, REAL_PANELS)):
        if ev["side"] != side:
            raise Refused(f"the {side} evaluation (--{side}-eval) is a {ev['side']} evaluation")
        require_ci(ev, f"--{side}-eval")
        r = rc["roc"]
        if r.get("side") != side:
            raise Refused(f"the {side} roc folder (--{side}-roc) is of the {r.get('side')} side")
        e = r.get("eval") or {}
        if e.get("run_id") != ev["run_id"] or e.get("summary_sha256") != ev["summary_sha256"]:
            raise Refused(f"the {side} roc folder was not made from the {side} evaluator run given (its run id or "
                          f"summary sha256 differs)")
        by = {(c.get("stratum"), c.get("gate")): c for c in r["curves"]}
        for st in strata:
            sd = (ev["summary"]["strata"].get(st) or {})
            sg = sd.get("gates") or {}
            if not sg:
                raise Refused(f"the {side} evaluation has no stratum {st!r} with edits")
            panel = {"side": side, "stratum": st, "title": _stratum_title(side, st), "curves": []}
            for g in FIGURE_GATES:
                c = by.get((st, g))
                if c is None or g not in sg:
                    raise Refused(f"gate {g!r} is not in stratum {st!r} of the {side} roc folder and evaluation (an "
                                  f"unknown gate)")
                ent = sg[g]
                if c.get("n_edits") != ent.get("n_edits") or c.get("edit_set") != ent.get("edit_set"):
                    raise Refused(f"{g} in {side} {st}: the roc curve's edits are not the summary's")
                area = trapezoid_auc(c.get("fpr"), c.get("tpr"))
                if not same(area, ent.get("auc")):
                    raise Refused(f"{g} in {side} {st}: the AUC integrated from roc.json's points is not the "
                                  f"summary's to 1e-12")
                drawn = thin(c.get("fpr") or [], c.get("tpr") or [])
                lo, hi = _ci(ent, "auc")
                label = row_label(side, g, "all")
                panel["curves"].append({"gate": g, "label": label, "n_edits": ent.get("n_edits"),
                                        "edit_set": ent.get("edit_set"), "auc": _num(ent.get("auc")),
                                        "auc_ci": [lo, hi], "n_points": len(c.get("fpr") or []),
                                        "drawn": [list(p) for p in drawn]})
                flo, fhi = _ci(ent, "matched_fpr")
                dlo, dhi = _ci(ent, "matched_dfpr")
                dots.append({"side": side, "stratum": st, "gate": g, "label": label, "n_edits": ent.get("n_edits"),
                             "edit_set": ent.get("edit_set"), "matched_dfpr": _num(ent.get("matched_dfpr")),
                             "matched_dfpr_ci": [dlo, dhi], "matched_fpr": _num(ent.get("matched_fpr")),
                             "matched_fpr_ci": [flo, fhi], "auc": _num(ent.get("auc")), "auc_ci": [lo, hi],
                             "native_rate": _num(ent.get("native_rate"))})
            panels.append(panel)
    vals = [v for d in dots for v in (d["matched_dfpr"], *d["matched_dfpr_ci"]) if v is not None]
    lo, hi = (min(vals + [0.0]), max(vals + [0.0])) if vals else (-0.1, 0.1)
    pad = 0.05 * (hi - lo) if hi > lo else 0.05
    labels, exploratory = labels_of(dots)
    expl = {side: {g: lb for g in FIGURE_GATES
                   for lb in [row_label(side, g, "all")] if lb != DESCRIPTIVE} for side in ("scm", "real")}
    return {"panels": panels, "dots": dots, "dfpr_range": [lo - pad, hi + pad], "gates": list(FIGURE_GATES),
            "labels": labels, "exploratory": exploratory, "exploratory_gates": expl,
            "encoding": ENCODING, "thinning": THIN_RULE,
            "B": {"scm": scm_ev["B"], "real": real_ev["B"]}, "ci": {"scm": scm_ev["ci"], "real": real_ev["ci"]},
            "evaluations": {"scm": scm_ev["run_id"], "real": real_ev["run_id"]}}


LABEL_SOURCE = {EXPLORATORY_BH: "PREREG.md:680", EXPLORATORY: "PREREG.md:1012"}


def exploratory_notes(expl: Mapping[str, Mapping[str, str]]) -> list[tuple[str, str, list[str]]]:
    """(side, label, gates) of every figure gate not labelled descriptive, per side and label."""
    out = []
    for side in ("scm", "real"):
        by = expl.get(side) or {}
        for lb in sorted(set(by.values())):
            out.append((side, lb, [g for g in FIGURE_GATES if by.get(g) == lb]))
    return out


def exploratory_sentence(side: str, lb: str, gates: Sequence[str]) -> str:
    dashed = " (dashed: the shared loop sample)" if all(g in SAMPLED_GATES for g in gates) else ""
    src = f" ({LABEL_SOURCE[lb]})" if lb in LABEL_SOURCE else ""
    return f"{'SCM' if side == 'scm' else 'Real'} side, {', '.join(gates)}{dashed}: {lb}{src}."


def figure3_svg(data: Mapping) -> str:
    PW, PH, GAPX, LEFT, TOP = 220.0, 220.0, 64.0, 190.0, 78.0
    ROW_H = PH + 78.0
    ngates = len(data["gates"])
    DH = ngates * 18.0 + 8.0
    DROW_H = DH + 70.0
    width = LEFT + 3 * PW + 2 * GAPX + 40.0
    top_dots = TOP + 2 * ROW_H + 72.0
    height = top_dots + 2 * DROW_H + 60.0
    notes = exploratory_notes(data.get("exploratory_gates") or {})
    sentences = " ".join(exploratory_sentence(*n) for n in notes)
    role = "Descriptive; exploratory where labelled" if notes else "Descriptive"  # the subtitle's width
    svg = Svg(width, height, "Figure 3. Gate ROC and FPR at matched acceptance",
              f"ROC curves of greedy and the ten ranked gates per stratum (SCM and real), and each gate's FPR at matched "
              f"acceptance minus effect-size k = 1's (matched_dfpr) with its 95% interval. Evaluator runs: SCM "
              f"{data['evaluations']['scm']}, real {data['evaluations']['real']}. {role}."
              + (f" {sentences}" if sentences else ""))
    svg.text(24, 30, "Figure 3. Gate ROC and FPR at matched acceptance", "ink", 16, weight="600")
    svg.text(24, 50, f"{role}. Evaluator runs: SCM {data['evaluations']['scm']} (B = {data['B']['scm']}), real "
                     f"{data['evaluations']['real']} (B = {data['B']['real']}). Each gate on its own edits.", "ink2", 11)
    by_side = {"scm": [p for p in data["panels"] if p["side"] == "scm"],
               "real": [p for p in data["panels"] if p["side"] == "real"]}
    for row, side in enumerate(("scm", "real")):
        for col, p in enumerate(by_side[side]):
            x0, y0 = LEFT + col * (PW + GAPX), TOP + row * ROW_H
            _roc_panel(svg, p, x0, y0, PW, PH)
    _roc_legend(svg, LEFT + 2 * (PW + GAPX), TOP + ROW_H + 4, notes)
    svg.text(24, top_dots - 62, "FPR at matched acceptance minus effect-size k = 1's (matched_dfpr), with its 95% "
                                "interval", "ink", 13, weight="600")
    svg.text(24, top_dots - 45, "Filled: scored on every edit of the stratum; hollow: on part of them (its own "
                                "edits).", "ink2", 11)
    if sentences:
        svg.text(24, top_dots - 29, sentences, "ink2", 11)
    lo, hi = data["dfpr_range"]
    for row, side in enumerate(("scm", "real")):
        panels = [p for p in data["panels"] if p["side"] == side]
        for col, p in enumerate(panels):
            x0, y0 = LEFT + col * (PW + GAPX), top_dots + row * DROW_H
            dots = [d for d in data["dots"] if d["side"] == side and d["stratum"] == p["stratum"]]
            _dot_panel(svg, p["title"], dots, x0, y0, PW, DH, lo, hi, labels=(col == 0))
    return svg.render()


def _roc_panel(svg: Svg, p: Mapping, x0: float, y0: float, W: float, H: float) -> None:
    def X(v):
        return x0 + v * W

    def Y(v):
        return y0 + H - v * H

    svg.text(x0, y0 - 10, p["title"], "ink", 12, weight="600")
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        svg.line(X(t), y0, X(t), y0 + H, "grid")
        svg.line(x0, Y(t), x0 + W, Y(t), "grid")
        svg.text(X(t), y0 + H + 14, _tick(t), "muted", 10, "middle")
        svg.text(x0 - 6, Y(t) + 3.5, _tick(t), "muted", 10, "end")
    svg.line(x0, y0 + H, x0 + W, y0 + H, "axis")
    svg.line(x0, y0, x0, y0 + H, "axis")
    svg.line(X(0), Y(0), X(1), Y(1), "axis chance")
    svg.text(x0 + W / 2, y0 + H + 30, "FPR", "ink2", 10.5, "middle")
    svg.text(x0 - 34, y0 + H / 2, "TPR", "ink2", 10.5, "middle", rotate=-90)
    for c in p["curves"]:
        if not c["drawn"]:
            continue
        cls, _ = gate_style(c["gate"])
        tip = (f"{c['gate']}: AUC {_f(c['auc'])} [{_f(c['auc_ci'][0])}, {_f(c['auc_ci'][1])}], {c['n_edits']} edits"
               + _label_note(c))
        svg.polyline([(X(a), Y(b)) for a, b in c["drawn"]], cls, tip)


def _label_note(item: Mapping) -> str:
    lb = item.get("label") or DESCRIPTIVE
    return "" if lb == DESCRIPTIVE else f" ({lb})"


def _roc_legend(svg: Svg, x0: float, y0: float, notes: Sequence[tuple[str, str, list[str]]] = ()) -> None:
    svg.text(x0, y0 + 4, "Gates (dashed: shared loop sample)", "ink", 11, weight="600")
    for i, g in enumerate(FIGURE_GATES):
        y = y0 + 22 + i * 16
        cls, note = gate_style(g)
        svg.polyline([(x0, y - 4), (x0 + 24, y - 4)], cls)
        svg.text(x0 + 30, y, note, "ink2", 10.5)
    y = y0 + 22 + len(FIGURE_GATES) * 16
    svg.line(x0, y - 4, x0 + 24, y - 4, "axis chance")
    svg.text(x0 + 30, y, "chance", "ink2", 10.5)
    for side, lb, gates in notes:  # the labels (row_label): e.g. the real side's sample gates, PREREG.md:680
        which = "dashed" if all(g in SAMPLED_GATES for g in gates) else ", ".join(gates)
        src = f" ({LABEL_SOURCE[lb]})" if lb in LABEL_SOURCE else ""
        y += 22
        svg.text(x0, y, f"{'SCM' if side == 'scm' else 'Real'} side, {which}:", "ink", 10.5, weight="600")
        y += 15
        svg.text(x0, y, f"{lb}{src}", "ink2", 10.5)


def _dot_panel(svg: Svg, title: str, dots: Sequence[Mapping], x0: float, y0: float, W: float, H: float, lo: float,
               hi: float, *, labels: bool) -> None:
    def X(v):
        return x0 + (v - lo) / (hi - lo) * W

    svg.text(x0, y0 - 10, title, "ink", 12, weight="600")
    for t in nice_ticks(lo, hi, 5):
        if lo <= t <= hi:
            svg.line(X(t), y0, X(t), y0 + H, "grid")
            svg.text(X(t), y0 + H + 14, _tick(t), "muted", 10, "middle")
    if lo <= 0 <= hi:
        svg.line(X(0), y0, X(0), y0 + H, "axis")
    svg.line(x0, y0 + H, x0 + W, y0 + H, "axis")
    svg.text(x0 + W / 2, y0 + H + 30, "matched_dfpr", "ink2", 10.5, "middle")
    for i, d in enumerate(dots):
        y = y0 + 13 + i * 18
        if labels:
            ref = " (reference)" if d["gate"] == pf.REFERENCE else ""
            svg.text(x0 - 10, y + 3.5, f"{d['gate']}{ref}", "ink2", 10.5, "end")
        v, (clo, chi) = d["matched_dfpr"], d["matched_dfpr_ci"]
        if v is None:
            svg.text(x0 + 4, y + 3.5, "n/a", "muted", 10)
            continue
        if clo is not None and chi is not None:
            svg.line(X(clo), y, X(chi), y, "whisker s1")
        tip = (f"{d['gate']}: matched_dfpr {_f(v)} [{_f(clo)}, {_f(chi)}], {d['n_edits']} edits"
               + (" (subset)" if d["edit_set"] == "subset" else "") + _label_note(d))
        svg.circle(X(v), y, 4.5, "f1 ring" if d["edit_set"] != "subset" else "hollow s1", tip)


def cmd_figure3(a) -> dict:
    refuse_existing(a.out)
    scm_ev, real_ev = read_eval(Path(a.scm_eval), "--scm-eval"), read_eval(Path(a.real_eval), "--real-eval")
    scm_roc, real_roc = read_roc(Path(a.scm_roc), "--scm-roc"), read_roc(Path(a.real_roc), "--real-roc")
    data = figure3_data(scm_ev, real_ev, scm_roc, real_roc)
    fig = {"format": "bottomless-gate-figure3-v1", "run_id": a.run_id, "role": DESCRIPTIVE,
           "statistic": STATISTICS["figure3"], **data,
           "roc": {"scm": {"dir": rel(scm_roc["dir"]), "roc_sha256": scm_roc["roc_sha256"]},
                   "real": {"dir": rel(real_roc["dir"]), "roc_sha256": real_roc["roc_sha256"]}}}
    svg = figure3_svg(data)
    notes = exploratory_notes(data["exploratory_gates"])
    summary = {"kind": "figure3", "run_id": a.run_id, "role": DESCRIPTIVE, "labels": data["labels"],
               "exploratory": data["exploratory"],
               "exploratory_gates": {side: dict(by) for side, by in data["exploratory_gates"].items()},
               "statistics": STATISTICS["figure3"], "not_shown": NOT_SHOWN["figure3"], "encoding": ENCODING,
               "thinning": THIN_RULE, "panels": [{"side": p["side"], "stratum": p["stratum"]} for p in data["panels"]],
               "gates": list(FIGURE_GATES), "evaluations": data["evaluations"]}
    md = [f"# Figure 3 `{a.run_id}`: gate ROC and FPR at matched acceptance", "",
          f"- Role: **{DESCRIPTIVE}**" + (", except the curves and dots labelled exploratory: "
                                          + " ".join(exploratory_sentence(*n) for n in notes) if notes else "."),
          f"- Evaluator runs: SCM `{scm_ev['run_id']}` (B = {scm_ev['B']}), real `{real_ev['run_id']}` "
          f"(B = {real_ev['B']}); ROC folders `{rel(scm_roc['dir'])}` and `{rel(real_roc['dir'])}`.",
          f"- Panels: SCM {', '.join(SCM_PANELS)}; real {', '.join(REAL_PANELS)} (no real n >= 2,000 pool).",
          f"- Encoding: {ENCODING}.", f"- Drawing: {THIN_RULE}.", "- Files: `figure3.svg`, `figure3.json` (the plotted "
          "numbers; each curve and dot with its label).", "", "## What this does not show", "", NOT_SHOWN["figure3"],
          ""]
    inputs = [p for ev in (scm_ev, real_ev) for p in (ev["dir"] / "summary.json", ev["dir"] / "meta.json")]
    inputs += [p for rc in (scm_roc, real_roc) for p in (rc["dir"] / "roc.json", rc["dir"] / "meta.json")]
    runs = [eval_record(scm_ev), eval_record(real_ev)] + [
        {"run_id": rc["roc"].get("run_id"), "kind": "roc", "dir": rel(rc["dir"]), "roc_sha256": rc["roc_sha256"],
         "meta_sha256": rc["meta_sha256"]} for rc in (scm_roc, real_roc)]
    return {"summary": summary, "summary_md": LF.join(md) + LF,
            "files": {"figure3.svg": svg, "figure3.json": json_text(fig, compact=True)}, "inputs": inputs, "input_runs": runs,
            "prereg": None}


# (d) figure 4 ---------------------------------------------------------------------------------------------------------
def tau_row(g3: Mapping) -> dict:
    rows = ((g3.get("primary") or {}).get("tests")) or []
    hits = [r for r in rows if isinstance(r, dict) and r.get("name") == "tau"]
    if len(hits) != 1:
        raise Refused("g3.json holds no single primary test row 'tau'")
    return hits[0]


def ranks(values: Sequence[float]) -> list[float]:
    from scipy.stats import rankdata

    return [float(r) for r in rankdata(np.asarray(values, np.float64), method="average")]


def figure4_data(g3: Mapping, scm: Mapping, real: Mapping) -> dict:
    """figure4.json's numbers (module docstring), refused unless each summary's interval level is 0.95 (the figure
    draws 95% intervals) and τ-b per stratum, recomputed from the summaries' rounded points by
    ``post_freeze.kendall_tau_b`` and by ``g3_rederive.kendall_b``, equals g3.json's per-stratum values to 1e-12, and
    their rounded mean its bootstrap point."""
    from analysis import g3_rederive

    for side, ev in (("scm", scm), ("real", real)):
        if ev["side"] != side:
            raise Refused(f"--{side}-summary is a {ev['side']} evaluation")
        require_ci(ev, f"--{side}-summary")
    row = tau_row(g3)
    extra = row.get("extra") or {}
    gates = list(pf.TAU_GATES)
    if list(extra.get("tau_gates") or []) != gates or extra.get("left_out"):
        raise Refused("g3.json's tau row does not hold tau's six gates (post_freeze.TAU_GATES) with none left out")
    per = extra.get("per_stratum")
    if not isinstance(per, dict) or any(_num(per.get(st)) is None for st in pf.TWO_STRATA):
        raise Refused("g3.json's tau row has no per-stratum tau-b at n=200 and n=2000")
    boot = row.get("bootstrap") or {}
    strata = {}
    for st in pf.TWO_STRATA:
        pts = {}
        for side, ev in (("scm", scm), ("real", real)):
            sg = ((ev["summary"]["strata"].get(st) or {}).get("gates")) or {}
            for g in gates:
                if g not in sg:
                    raise Refused(f"gate {g!r} is missing from stratum {st!r} of the {side} summary")
                if _num(sg[g].get("matched_dfpr")) is None:
                    raise Refused(f"gate {g!r} has no matched_dfpr point in stratum {st!r} of the {side} summary")
            pts[side] = [pf.r12(float(sg[g]["matched_dfpr"])) for g in gates]
            pts[side + "_ci"] = [_ci(sg[g], "matched_dfpr") for g in gates]
        x, y = np.array(pts["scm"], np.float64), np.array(pts["real"], np.float64)
        t1, t2 = pf.kendall_tau_b(x, y), g3_rederive.kendall_b(x, y)
        if not (same(t1, per[st]) and same(t2, per[st])):
            raise Refused(f"tau-b recomputed from the summaries in {st} is not g3.json's to 1e-12")
        rs, rr = ranks(pts["scm"]), ranks(pts["real"])
        strata[st] = {"tau_b": t1, "tau_b_g3": _num(per[st]), "points": [
            {"gate": g, "scm": {"point": pts["scm"][i], "ci95": list(pts["scm_ci"][i])},
             "real": {"point": pts["real"][i], "ci95": list(pts["real_ci"][i])}, "rank_scm": rs[i], "rank_real": rr[i]}
            for i, g in enumerate(gates)]}
    mean = pf.r12(sum(strata[st]["tau_b"] for st in pf.TWO_STRATA) / len(pf.TWO_STRATA)) + 0.0
    if not same(mean, boot.get("point")):
        raise Refused("the mean of the recomputed per-stratum tau-b is not g3.json's bootstrap point to 1e-12")
    return {"gates": gates, "strata": strata, "tau_mean": mean, "tau_ci95": boot.get("ci95"),
            "tau_ci90": boot.get("ci90"), "B": extra.get("B"), "status": row.get("status"), "rank_rule": RANK_RULE,
            "evaluations": {"scm": scm["run_id"], "real": real["run_id"]}}


def figure4_svg(data: Mapping) -> str:
    PW, GAPX, LEFT, TOP = 300.0, 230.0, 80.0, 100.0
    width = LEFT + 2 * PW + GAPX + 170.0  # the right margin holds the right panel's point labels
    height = TOP + PW + 96.0
    vals = [v for s in data["strata"].values() for p in s["points"] for side in ("scm", "real")
            for v in (p[side]["point"], *p[side]["ci95"]) if v is not None]
    lo, hi = min(vals + [0.0]), max(vals + [0.0])
    pad = 0.06 * (hi - lo) if hi > lo else 0.05
    lo, hi = lo - pad, hi + pad
    ci = data.get("tau_ci95") or [None, None]
    svg = Svg(width, height, "Figure 4. Transfer of the gate ranking (SCM against real)",
              "Per stratum, tau's six gates' FPR at matched acceptance minus effect-size k = 1's (matched_dfpr) on "
              "Bottomless (x) against Bottomless-real (y), with each side's 95% interval and both ranks; Kendall's "
              f"tau-b per stratum. Evaluator runs: SCM {data['evaluations']['scm']}, real "
              f"{data['evaluations']['real']}.")
    svg.text(24, 30, "Figure 4. Transfer of the gate ranking: matched_dfpr, SCM against real", "ink", 16, weight="600")
    svg.text(24, 50, f"Descriptive. Mean tau-b over n = 200 and 2,000: {_f(data['tau_mean'])} (95% bootstrap interval "
                     f"[{_f(ci[0])}, {_f(ci[1])}], B = {data['B']}, from g3.json).", "ink2", 11)
    svg.text(24, 66, "Each point a gate, with each side's 95% interval; labels: (rank on SCM, rank on real), "
                     "1 = lowest matched_dfpr.", "ink2", 11)

    for col, st in enumerate(pf.TWO_STRATA):
        s = data["strata"][st]
        x0, y0 = LEFT + col * (PW + GAPX), TOP

        def X(v, x0=x0):
            return x0 + (v - lo) / (hi - lo) * PW

        def Y(v, y0=y0):
            return y0 + PW - (v - lo) / (hi - lo) * PW

        svg.text(x0, y0 - 12, f"n = {int(st[2:]):,}: tau-b = {_f(s['tau_b'])}", "ink", 12, weight="600")
        for t in nice_ticks(lo, hi, 5):
            if lo <= t <= hi:
                svg.line(X(t), y0, X(t), y0 + PW, "grid")
                svg.line(x0, Y(t), x0 + PW, Y(t), "grid")
                svg.text(X(t), y0 + PW + 14, _tick(t), "muted", 10, "middle")
                svg.text(x0 - 6, Y(t) + 3.5, _tick(t), "muted", 10, "end")
        if lo <= 0 <= hi:
            svg.line(X(0), y0, X(0), y0 + PW, "axis")
            svg.line(x0, Y(0), x0 + PW, Y(0), "axis")
        svg.line(X(lo), Y(lo), X(hi), Y(hi), "axis chance")
        svg.text(x0 + PW / 2, y0 + PW + 32, "SCM matched_dfpr", "ink2", 10.5, "middle")
        svg.text(x0 - 44, y0 + PW / 2, "Real matched_dfpr", "ink2", 10.5, "middle", rotate=-90)
        for p in s["points"]:
            x, y = p["scm"]["point"], p["real"]["point"]
            (xl, xh), (yl, yh) = p["scm"]["ci95"], p["real"]["ci95"]
            if xl is not None and xh is not None:
                svg.line(X(xl), Y(y), X(xh), Y(y), "whisker s1")
            if yl is not None and yh is not None:
                svg.line(X(x), Y(yl), X(x), Y(yh), "whisker s1")
            tip = (f"{p['gate']}: SCM {_f(x)} [{_f(xl)}, {_f(xh)}], real {_f(y)} [{_f(yl)}, {_f(yh)}]; ranks "
                   f"{p['rank_scm']:g}, {p['rank_real']:g}")
            svg.circle(X(x), Y(y), 4.5, "f1 ring", tip)
            svg.text(X(x) + 8, Y(y) - 6, f"{p['gate']} ({p['rank_scm']:g}, {p['rank_real']:g})", "ink2", 10)
    return svg.render()


def cmd_figure4(a) -> dict:
    refuse_existing(a.out)
    for flag, p in (("--scm-summary", a.scm_summary), ("--real-summary", a.real_summary)):
        if Path(p).name != "summary.json":
            raise Refused(f"{flag} names an evaluator run's summary.json")
    g3_path = Path(a.g3)
    g3 = read_json(g3_path, "--g3")
    scm = read_eval(Path(a.scm_summary).parent, "--scm-summary")
    real = read_eval(Path(a.real_summary).parent, "--real-summary")
    data = figure4_data(g3, scm, real)
    fig = {"format": "bottomless-gate-figure4-v1", "run_id": a.run_id, "role": DESCRIPTIVE,
           "statistic": STATISTICS["figure4"], **data, "g3": {"path": rel(g3_path), "sha256": sha_file(g3_path),
                                                            "run_id": g3.get("run_id")}}
    summary = {"kind": "figure4", "run_id": a.run_id, "role": DESCRIPTIVE, "exploratory": False,
               "statistics": STATISTICS["figure4"], "rank_rule": RANK_RULE, "not_shown": NOT_SHOWN["figure4"],
               "checks": "tau-b per stratum recomputed from the summaries' rounded points by post_freeze.kendall_tau_b "
                         "and g3_rederive.kendall_b equals g3.json's per-stratum values to 1e-12, and their rounded "
                         "mean its bootstrap point", "gates": data["gates"], "evaluations": data["evaluations"]}
    md = [f"# Figure 4 `{a.run_id}`: transfer of the gate ranking", "", f"- Role: **{DESCRIPTIVE}**.",
          f"- Inputs: `{rel(g3_path)}` (its tau row), SCM `{scm['run_id']}`, real `{real['run_id']}`.",
          f"- Statistic: {STATISTICS['figure4']}.", f"- Checks: {summary['checks']}.", f"- Ranks: {RANK_RULE}.",
          "- Files: `figure4.svg`, `figure4.json` (the plotted numbers).", "", "## What this does not show", "",
          NOT_SHOWN["figure4"], ""]
    inputs = [g3_path] + [p for ev in (scm, real) for p in (ev["dir"] / "summary.json", ev["dir"] / "meta.json")]
    runs = [{"run_id": g3.get("run_id"), "kind": "g3", "path": rel(g3_path), "sha256": sha_file(g3_path)},
            eval_record(scm), eval_record(real)]
    return {"summary": summary, "summary_md": LF.join(md) + LF,
            "files": {"figure4.svg": figure4_svg(data), "figure4.json": json_text(fig)}, "inputs": inputs,
            "input_runs": runs, "prereg": None}


# outputs ---------------------------------------------------------------------------------------------------------------
PATH_ARGS = {"eval", "out", "raw_root", "replicates_dir", "gate_results", "scm_eval", "real_eval", "scm_roc",
             "real_roc", "g3", "scm_summary", "real_summary"}


def command_line(a) -> list[str]:
    """The command as run, every path relative to the repository root."""
    out = ["uv", "run", "python", "-m", "analysis.gate_figures", a.cmd]
    for k, v in vars(a).items():
        if k == "cmd" or v is None:
            continue
        flag = "--" + k.replace("_", "-")
        for x in (v if isinstance(v, list) else [v]):
            out += [flag, rel(x) if k in PATH_ARGS else str(x)]
    return out


def _git() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO)
    except GitStateError as e:
        return {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": str(e)}
    return {"commit": g["git_commit"], "dirty_tracked": g["git_dirty_tracked"],
            "untracked_code": g["git_untracked_code"], "dirty_reasons": g["dirty_reasons"],
            "untracked_code_paths": g["untracked_code"]}


def _packages() -> dict:
    import scipy

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def write_outputs(a, res: Mapping, started: str) -> dict[str, str]:
    """The out folder (made now, after every check): the step's files, summary.json, summary.md, then meta.json.
    Returns each file's sha256."""
    out = Path(a.out)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise Refused(f"{rel(out)} exists already; choose a new run id or --out") from None
    shas: dict[str, str] = {}
    files = {**res["files"], "summary.json": json_text(res["summary"]), "summary.md": res["summary_md"]}
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8", newline=LF)
        shas[name] = sha_file(out / name)
    prereg = REPO / "PREREG.md"
    meta = {"experiment": EXPERIMENT, "step": a.cmd, "run_id": a.run_id, "generated_by": SCRIPT,
            "script_sha256": sha_file(REPO / SCRIPT), "command": command_line(a), "git": _git(),
            "prereg": {"path": "PREREG.md", "sha256": sha_file(prereg) if prereg.is_file() else None,
                       **(res.get("prereg") or {})},
            "inputs": [{"path": rel(p), "sha256": sha_file(p)} for p in res["inputs"]],
            "input_runs": res["input_runs"], "outputs": shas, "started_utc": started, "finished_utc": _now(),
            "exit_reason": "done", "packages": _packages(), "role": res["summary"].get("role")}
    (out / "meta.json").write_text(json_text(meta), encoding="utf-8", newline=LF)
    shas["meta.json"] = sha_file(out / "meta.json")
    return shas


COMMANDS = {"tables": cmd_tables, "roc": cmd_roc, "figure3": cmd_figure3, "figure4": cmd_figure4}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="analysis.gate_figures", description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables", help="the gate tables from evaluator summaries")
    t.add_argument("--run-id", required=True)
    t.add_argument("--eval", action="append", required=True, help="an evaluator run's folder (repeatable)")
    t.add_argument("--select", default="all", choices=tuple(SELECTIONS))
    t.add_argument("--out", required=True)
    r = sub.add_parser("roc", help="the ROC points of every gate and stratum, checked against the evaluator")
    r.add_argument("--run-id", required=True)
    r.add_argument("--input-run", action="append", required=True)
    r.add_argument("--seed-namespace", required=True, choices=tuple(gev.SEED_NAMESPACES))
    r.add_argument("--prereg-version", required=True)
    r.add_argument("--gate-results", action="append", required=True)
    r.add_argument("--raw-root", default=str(gev.RAW_ROOT))
    r.add_argument("--eval", required=True, help="the evaluator run's folder (summary.json, meta.json)")
    r.add_argument("--replicates-dir", default=None, help="its export (default results/raw/gates-eval/<run id>)")
    r.add_argument("--out", required=True)
    f3 = sub.add_parser("figure3", help="figure 3: gate ROC and FPR at matched acceptance")
    f3.add_argument("--run-id", required=True)
    for k in ("--scm-eval", "--real-eval", "--scm-roc", "--real-roc", "--out"):
        f3.add_argument(k, required=True)
    f4 = sub.add_parser("figure4", help="figure 4: transfer rank correlation")
    f4.add_argument("--run-id", required=True)
    for k in ("--g3", "--scm-summary", "--real-summary", "--out"):
        f4.add_argument(k, required=True)
    return ap


def main(argv: list[str] | None = None) -> int:
    from analysis.g3_runner import StopAndAsk
    from gates.prereg import PreregRefused

    a = parser().parse_args(argv)
    started = _now()
    try:
        res = COMMANDS[a.cmd](a)
        shas = write_outputs(a, res, started)
    except Refused as e:
        sys.stderr.write(f"refused: {e}{LF}")
        return 2
    except (pf.Refused, gev.EvalRefused, StopAndAsk, PreregRefused) as e:  # the libraries' refusals; anything else
        sys.stderr.write(f"refused: {type(e).__name__}: {e}{LF}")      # (a programming error) raises as a traceback
        return 2
    sys.stdout.write(f"wrote {rel(a.out)}{LF}")
    for name, h in shas.items():
        sys.stdout.write(f"{name} sha256: {h}{LF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
