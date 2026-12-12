"""R26: the agreement of the offline per-edit approximation of a gate's effect with the online result (M4; descriptive,
``PREREG.md:758`` and ``:1093``; the statistic fixed in the pre-run entry, ``results/decisions.md:9439-9448``, item 10,
Claude's proposal, approved by the researcher by merging #247)::

    uv run python -m analysis.offline_online --run-id <id> --prereg-version <64-hex>
        --runlist FILE --runlist-sha256 HEX --real-eval FILE --real-eval-sha256 HEX
        --scm-eval-out DIR --scm-replicates DIR --real-eval-out DIR --real-replicates DIR
        [--raw-root DIR] [--committed-root DIR] [--copies-root DIR] [--out DIR]

**What it computes** (decisions ``:9441-9447``), six comparisons: for each gated arm, ``F1-fresh-seed`` then
``F1-train-cv`` (``harness.rules.GATED_ARMS``' order, not a rank), at each place it ran online: SCM at n = 200 and
n = 2,000 (the run-id list's ``online_rank1``/``online_rank2`` selection whose ``arm`` is that arm, against its partner
``luna``), and real at n = 200 (``real_online_rank1``/``real_online_rank2`` against ``real_greedy``); the partners are
``analysis.g3_runner.PARTNERS``, the pairings of members 12-17.

- *The cells.* ``inference.shared_cells`` of the gated loops' and the greedy loops' rows at n; the cells used are the
  shared cells whose greedy loop is in the shared loop sample (both gates are sampled gates, scored offline only on
  it): on the SCM side ``post_freeze.designed_edit_sets`` on ``b6.input_runs`` and ``b6.design_config`` (the run-id
  list's, which ``analysis/g3_runlist.py``'s ``b6_ok`` pins to ``m2-f1-grid`` and
  ``harness/configs/m2-f1-grid.json``), on the real side ``analysis.b1_real.real_designed`` on the real-evaluation
  file's design config; their ``loop_sample``.
- *FPR_online* = Σ n_false / Σ n_resolved over the gated loops of the cells used, each loop's counts by the read at
  K = 100 exactly as members 12-17 count them: ``g3_runner.Loops(...).select``, ``g3_runner.rows_of(lines, 100)``,
  then ``g3_runner.counts_rows`` (``online_fpr.loop_row``). FPR_online over every shared cell is reported beside it.
- *FPR_offline* = Σ accept_gate·(1 − label) / Σ accept_gate over the per-edit points of the greedy partner loops of the
  cells used: ``gates.evaluate.matched_points`` at the stratum ``n=<n>`` for the gate's evaluator name
  (``gates.replay.RESULT_GATE``: ``fresh_seed``, ``train_cv``), on the table ``g3_runner.edit_table`` rebuilds from
  the confirmatory export's inputs (B6's evaluation on the SCM side, A7's on the real side), after
  ``post_freeze.load_evaluation`` with the copies' recorded sha256 and ``post_freeze.check_export_version``
  (``primary=True``).
- *D* = FPR_online − FPR_offline, in probability units; no point when either full-sample denominator is 0.
- *The interval*: B = 2,000 replicates of the two-stage bootstrap over the cells used (``inference.units(cells,
  "cell")``; ``inference.weights(instances, 2000, "offline-online", <scm|real>, <fresh-seed|train-cv>, "n<n>")``,
  seed string ``20261016/inference/offline-online/<scm|real>/<fresh-seed|train-cv>/n<n>``): instances (datasets on
  the real side), then cells within each drawn one. Per cell, the gated loop's n_false and n_resolved and the greedy
  loop's accept-weighted false count and accepts; the same multiplicities weight both sides:
  D_b = (W@false_on)/(W@res_on) − (W@accfalse_off)/(W@acc_off), undefined (NaN) when either denominator is 0, its
  share reported. The 95% percentile interval over the defined replicates is
  ``inference.replicate_evidence(point, reps, undefined="drop").interval(0.95)``, as ``post_freeze.projection_reading``
  uses it. No p-value and no test; outside Holm and BH.
- *Not computed* (decisions ``:9448``: not fixed, so exploratory if read later): any agreement statistic on true gain
  (E2), and any pooling across n or arms.

**Outputs**, in ``--out`` (by default ``results/m4-offline-online/<run_id>``, the M4 entry's folder, decisions
``:10528``), a new folder: ``summary.json`` (the six comparisons and the statistic's text), ``summary.md`` and
``meta.json`` (the command, the script's sha256, the git state through ``loop_summary.git_info``, the PREREG version
and PREREG.md's sha256, every input file's path and sha256: the run-id list, the real-evaluation file, both exports'
files and fingerprints, the copies, the design configs, and per selection the loops read (their count, and the
sha256 of their sorted run/loop keys and of their canonical lines); the roots, B, the seed strings, the threads, the
package versions, the UTC times, CPU and wall time and the exit reason). Paths are written relative to the repository; a path
outside it is written as ``(outside the repository)/<its last part>``. Every JSON output passes through
``loop_summary.committed`` (JSON-safe; the home path and key values scrubbed).

**The console** carries fixed lines only: ``wrote <out>`` on success (exit 0); ``refused: <code>`` (exit 2, before any
loop record or export is read; nothing is made but ``<out>.refused-<UTC stamp>/errors.txt`` beside the output folder);
``stop and ask: <code>`` (exit 3, after reading began; ``errors.txt`` and ``meta.json`` in the output folder, no
summary). No estimate, interval, rate or count is printed. Library output during the run is captured into
``errors.txt``. One thread for the numeric libraries.

**Claude's choices** (beyond the approved statistic, each for the main session's review):

1. The real copies' recorded sha256, the real evaluation's run id, input runs and design config come from the
   real-evaluation file (``--real-eval``, ``--real-eval-sha256``; ``g3_runner.real_eval_problems`` checks its form),
   as the G3 runner takes them; its ``design_config`` must be ``harness/configs/m3-real-greedy.json``, the config the
   spec names (``REAL_DESIGN_CONFIG``), else a refusal before any record. The copies' files are read under ``--copies-root`` by their keys, by default each
   evaluation's ``results/raw/gates-eval/<its run id>/inputs/`` (the runner's default), and each file's bytes must be
   its recorded sha256.
2. The real side needs the sampled gates: a real-evaluation file with ``gate_results`` "judge-only", or one listing
   fresh-seed replay or training CV as not complete, is a stop and ask.
3. Checks beside the statistic, each a stop and ask: each export's run id and input runs are the run-id list's
   (``b6``) or the real-evaluation file's; the offline points' ``edit_set_sha256`` at the stratum equals the export's
   for that gate (the rebuilt table is the export's edit set; an export with no entry for the gate there passes only
   when the points hold no edit); every offline edit's loop is in the loop sample;
   ``runlist.gated_arms`` holds exactly the gated arms, and each arm is the ``arm`` of exactly one online selection
   at each place.
4. The cells are ordered by (instance, namespace, draw) before resampling, as ``online_fpr.contrast`` orders them,
   so the replicates do not depend on the order the rows come in.
5. Counts reported beside the six named in the spec: the shared cells outside the loop sample, the one-side-only
   cells, the gated and greedy loops at n, the instances of the cells used and the resolved accepted edits online
   over every shared cell (FPR_online over all shared cells' denominator).

A post-freeze module (``PREREG.md:1155``, ``:1445``): it imports the frozen and post-freeze functions as they are and
changes none. Nothing here reads the master seed, ``private/`` or a key, calls a model or starts a container. The tests
use synthetic records only.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")
if __name__ == "__main__":  # one thread, set before numpy loads
    for _v in THREAD_ENV:
        os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis import g3_runner as gr  # noqa: E402
from analysis import inference as inf  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SCRIPT = "analysis/offline_online.py"
EXPERIMENT = "offline-online"
READING = "R26"
FORMAT = "bottomless-offline-online-v1"
OUT_ROOT = REPO / "results" / "m4-offline-online"  # the M4 entry's folder (decisions :10528)
REPLICATES_ROOT = REPO / "results" / "raw" / "gates-eval"  # each evaluation's copies: <run id>/inputs/ (runner's)
OUTSIDE = "(outside the repository)"

READ_K = 100  # members 12-17's read (online_fpr.K_READ)
BOOTSTRAP = 2_000  # decisions :9446
STREAM = "offline-online"  # the seed string's part after "inference"
SEED_NAMESPACES = ("scm", "real")
GATES = ("fresh-seed", "train-cv")  # gates/replay.py GATES
ROLE = "descriptive; outside Holm and BH; no p-value"
INTERVAL = ("95% percentile interval over the defined replicates: inference.replicate_evidence(point, reps, "
            "undefined='drop').interval(0.95)")
# (place, its two online selections, its n): decisions :9441; the partners are g3_runner.PARTNERS
PLACES = (("scm", ("online_rank1", "online_rank2"), (200, 2000)),
          ("real", ("real_online_rank1", "real_online_rank2"), (200,)))
NEEDED = ("online_rank1", "online_rank2", "real_online_rank1", "real_online_rank2", "luna", "real_greedy")
# the real loop sample's design config the spec names (the real-evaluation file's design_config must be it; the
# run-id list's b6.design_config is pinned by analysis/g3_runlist.py's b6_ok); tests point it at a synthetic root's
REAL_DESIGN_CONFIG = "harness/configs/m3-real-greedy.json"

# the gated arms, in harness/rules.py's order (not a rank): arm -> the gate's name in gates/replay.py (tests point
# this at a synthetic root's made-up arm names)
ARM_GATES: dict = {}


def _arm_gates() -> dict:
    from harness.rules import GATED_ARMS

    return dict(ARM_GATES or GATED_ARMS)


def evaluator_gate(gate: str) -> str:
    """The gate's name in the evaluator's table (``gates.replay.RESULT_GATE``)."""
    from gates.replay import RESULT_GATE

    if gate not in RESULT_GATE:
        raise Refused("arguments", detail=f"gate {gate!r} is not one of {tuple(RESULT_GATE)}")
    return RESULT_GATE[gate]


# the statistic's text, as the pre-run entry states it (decisions :9441-9448, its formatting marks left out; Claude's
# proposal, approved by merging #247), recorded in summary.json
STATISTIC = {
    "source": "results/decisions.md:9439-9448, the pre-run entry's item 10 (Claude's proposal, approved by the "
              "researcher by merging #247)",
    "where": "each of the two gated arms (F1-fresh-seed and F1-train-cv, in harness/rules.py's order, not a rank), at "
             "each place it ran online: SCM at n = 200 and n = 2,000 (m3-online-confirmation against its greedy "
             "partner loops in m2-f1-grid), and real at n = 200 (m3-real-online against m3-real-greedy). That is six "
             "comparisons, on the same pairings as members 12-17 (interface 8).",
    "D": "D = FPR_online − FPR_offline, in probability units.",
    "FPR_online": "FPR_online = Σ n_false / Σ n_resolved over the gated loops of the comparison's cells. "
                  "Each loop's counts are taken by the read at K = 100, exactly as members 12-17 count them "
                  "(interface 8).",
    "FPR_offline": "FPR_offline = Σ acc·(1 − label) / Σ acc over the resolved accepted edits of "
                   "the greedy partner loops of the same cells. Here acc is the gate's acceptance at its own rule and "
                   "label is 1[ΔT > δ], both from gates.evaluate.matched_points on the confirmatory "
                   "export's table: B6's evaluation on the SCM side, A7's on the real side. These are the per-edit "
                   "points the runner already builds for H3 and H4.",
    "cells": "both gates are sampled gates, scored offline only on the shared loop sample (PREREG.md:1394, :1402; "
             "B1, :1522). So both sides take only the shared cells whose greedy loop is in that sample. FPR_online "
             "over all the shared cells is reported beside it.",
    "interval": "a two-stage bootstrap. The first stage draws instances (datasets on the real side), the second "
                "(instance, draw) cells within each drawn one (interface 6.2's multiplicities), and the same "
                "multiplicities weight both sides' per-cell sums. B = 2,000, with interface 6.1's generator and the "
                "parts (\"inference\", \"offline-online\", scm or real, fresh-seed or train-cv, \"n200\" or "
                "\"n2000\"), seed string 20261016/inference/offline-online/<scm|real>/<gate>/n<n>. A replicate with "
                "either denominator 0 is undefined, and its share is reported. The 95% percentile interval is taken "
                "over the defined replicates.",
    "reported": "D, FPR_online and FPR_offline, the counts on each side (cells, loops, resolved accepted edits), and "
                "the interval. No p-value and no test; outside Holm and BH. It is read at M4 under a run id named in "
                "an entry before it is read (decisions :4056).",
    "not_fixed": "Not fixed now, so exploratory if read later: any agreement statistic on true gain (E2), and any "
                 "pooling across n or arms.",
}
NOT_COMPUTED = ("not fixed in the pre-run entry (decisions.md:9448), so exploratory if read later, and not computed "
                "here: any agreement statistic on true gain (E2), and any pooling across n or arms")

REFUSALS = {"arguments": "the command line does not parse, or an argument is missing or malformed",
            "run-id": "--run-id is not a run id",
            "output-exists": "the output folder exists already", "output-folder": "the output folder could not be made",
            "prereg": "--prereg-version is not the amended PREREG, or PREREG.md is not that committed file",
            "runlist-sha256": "the run-id list's sha256 is not --runlist-sha256",
            "runlist": "the run-id list is not of the interface's form, or its prereg_sha256 is not --prereg-version",
            "real-eval-sha256": "the real-evaluation file's sha256 is not --real-eval-sha256",
            "real-eval": "the real-evaluation file is not of the interface's form, or its design_config is not "
                         "harness/configs/m3-real-greedy.json",
            "gated-arms": "the run-id list's gated arms or online selections are not the gated arms, one each",
            "error": "an error before any record was read (errors.txt)"}
STOPS = {"scm-evaluation": "the SCM evaluation cannot be read as B6's run on its copies",
         "real-evaluation": "the real evaluation cannot be read as A7's run on its copies",
         "real-eval": "the real-evaluation file does not hold the sampled gates' results",
         "copies": "a copied result file is missing or its bytes are not its recorded sha256",
         "sample": "the shared loop sample cannot be built", "table": "the edit table cannot be built",
         "points": "the per-edit points cannot be taken",
         "edit-set": "the offline points are not the export's edit set",
         "comparison": "a comparison refused its input",
         "interrupted": "the run was interrupted", "error": "an error after reading began (errors.txt)",
         **{k: v for k, v in gr.STOPS.items() if k in ("selection", "selection-count", "spec-fields", "not-done-list",
                                                       "unlisted-not-done", "no-row", "gate-settings")}}

RUN_ID_RE = gr.RUN_ID_RE
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
SUMMARY_JSON, SUMMARY_MD, META_JSON, ERRORS_TXT = "summary.json", "summary.md", "meta.json", "errors.txt"


class Refused(Exception):
    """A check before any record is read failed (exit 2), or a comparison's input is malformed (``code``)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


class StopAndAsk(Exception):
    """A check or a step after reading began failed (exit 3)."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}")
        self.code = code


# small helpers --------------------------------------------------------------------------------------------------------
def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path | str | None) -> str | None:
    """A path as written into an output: relative to the repository, or ``(outside the repository)/<name>``."""
    if p is None:
        return None
    try:
        return Path(p).resolve().relative_to(REPO).as_posix()
    except ValueError:
        return f"{OUTSIDE}/{Path(p).name}"


def _num(x):
    """A sum as a plain number: an integer when it is one."""
    x = float(x)
    return int(x) if math.isfinite(x) and x == int(x) else x


def _at(rows: Sequence[dict], n: int) -> list[dict]:
    return [r for r in rows if r["n_val"] == n]


def seed_string(seed_namespace: str, gate: str, n: int) -> str:
    """The comparison's seed string (decisions :9446): 20261016/inference/offline-online/<ns>/<gate>/n<n>."""
    return "/".join(str(p) for p in (inf.SEED, "inference", STREAM, seed_namespace, gate, f"n{n}"))


def _check_args(seed_namespace: str, gate: str, n) -> None:
    if seed_namespace not in SEED_NAMESPACES:
        raise Refused("comparison", f"seed_namespace is one of {SEED_NAMESPACES}, not {seed_namespace!r}")
    if gate not in GATES:
        raise Refused("comparison", f"gate is one of {GATES}, not {gate!r}")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise Refused("comparison", f"n is a validation size, not {n!r}")


def check_namespaces(namespaces, seed_namespace: str, what: str) -> None:
    """The data namespace must match the seed namespace, as the evaluator and ``online_fpr.contrast`` check it: the
    SCM data namespaces (``bottomless.draws.NAMESPACES``) take "scm", and only those do."""
    from bottomless.draws import NAMESPACES as SCM_DATA_NAMESPACES

    for ns in sorted({str(x) for x in namespaces}):
        if (ns in SCM_DATA_NAMESPACES) != (seed_namespace == "scm"):
            raise Refused("comparison", f"{what}: data namespace {ns!r} under seed namespace {seed_namespace!r} (the "
                                        f"SCM data namespaces {SCM_DATA_NAMESPACES} take 'scm' and only those do)")


def _counts(r: Mapping, side: str) -> tuple[int, int, int]:
    """A count row's (n_accepted, n_resolved, n_false), refused unless they are counts with false <= resolved <=
    accepted and the loop is done (as ``online_fpr.contrast`` refuses them)."""
    if "done" in r and not bool(r["done"]):
        raise Refused("comparison", f"{side}: a loop that is not done ({r.get('loop_id')})")
    vals = []
    for k in ("n_accepted", "n_resolved", "n_false"):
        v = r.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            # the value is left out of the detail (errors.txt may be read before the screen): its type only
            raise Refused("comparison", f"{side}: {k} is not a non-negative integer (a {type(v).__name__}; "
                                        f"{r.get('loop_id')})")
        vals.append(int(v))
    acc, res, false = vals
    if not false <= res <= acc:
        which = "n_false <= n_resolved" if false > res else "n_resolved <= n_accepted"
        raise Refused("comparison", f"{side}: counts need n_false <= n_resolved <= n_accepted; {which} fails "
                                    f"({r.get('loop_id')})")
    return acc, res, false


def _cell_order(c: Mapping) -> tuple:
    return str(c["instance_id"]), str(c.get("namespace")), int(c["draw"])


def _ratio(W: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """(W @ num) / (W @ den) per replicate, NaN where W @ den is 0."""
    d = W @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, (W @ num) / np.where(d > 0, d, 1.0), np.nan)


def _point(num: np.ndarray, den: np.ndarray) -> float | None:
    s = float(np.sum(den))
    return float(np.sum(num)) / s if s > 0 else None


# the statistic --------------------------------------------------------------------------------------------------------
def agreement(cells: Sequence[Mapping], *, seed_namespace: str, gate: str, n: int, B: int = BOOTSTRAP) -> dict:
    """D = FPR_online − FPR_offline on the cells used (module docstring), with its bootstrap. Each cell: its
    ``namespace``, ``instance_id`` and ``draw``, the gated loop's ``n_false`` and ``n_resolved``, and the greedy loop's
    ``acc_false`` (Σ accept·(1 − label)) and ``acc`` (Σ accept). The cells are ordered by (instance, namespace, draw);
    the replicates' multiplicities W (``inference.weights`` over ``inference.units(cells, "cell")``) weight both
    sides. ``_reps`` and ``_W``: the replicates and the multiplicities (not written)."""
    _check_args(seed_namespace, gate, n)
    cells = sorted((dict(c) for c in cells), key=_cell_order)
    keys = [inf.cell_of(c) for c in cells]
    if len(set(keys)) != len(keys):
        raise Refused("comparison", "a cell is given twice")
    check_namespaces([c.get("namespace") for c in cells], seed_namespace, "a cell")
    f_on = np.array([float(c["n_false"]) for c in cells], np.float64)
    r_on = np.array([float(c["n_resolved"]) for c in cells], np.float64)
    f_off = np.array([float(c["acc_false"]) for c in cells], np.float64)
    a_off = np.array([float(c["acc"]) for c in cells], np.float64)
    for name, v in (("n_false", f_on), ("n_resolved", r_on), ("acc_false", f_off), ("acc", a_off)):
        if not np.isfinite(v).all() or (v < 0).any():
            raise Refused("comparison", f"a cell's {name} is not a finite non-negative number")
    if (f_on > r_on).any() or (f_off > a_off).any():
        raise Refused("comparison", "a cell's false count exceeds its denominator")
    if cells:
        u, inst = inf.units(cells, "cell")
        W = inf.weights(inst, int(B), STREAM, seed_namespace, gate, f"n{n}")[:, u]
    else:
        inst, W = [], np.zeros((int(B), 0))
    reps = _ratio(W, f_on, r_on) - _ratio(W, f_off, a_off)  # NaN where either denominator is 0
    fpr_on, fpr_off = _point(f_on, r_on), _point(f_off, a_off)
    point = None if fpr_on is None or fpr_off is None else fpr_on - fpr_off
    ev = inf.replicate_evidence(point, reps, undefined="drop")
    undefined = int(np.isnan(reps).sum())
    return {"D": point, "FPR_online": fpr_on, "FPR_offline": fpr_off, "ci95": inf._pair(ev.interval(0.95)),
            "interval": INTERVAL, "B": int(B), "undefined": undefined,
            "undefined_share": undefined / int(B) if int(B) else None, "defined": int(B) - undefined,
            "seed_string": seed_string(seed_namespace, gate, n), "instances": len(set(inst)), "cells": len(cells),
            "_reps": reps, "_W": W}


def offline_by_loop(pts: Mapping, loop_sample, *, gate: str) -> dict:
    """Per loop of the per-edit points (``gates.evaluate.matched_points`` for the gate's evaluator name): Σ
    accept_gate·(1 − label), Σ accept_gate and the edit count. Refused unless the points are the gate's and every
    edit's loop is in the loop sample (a sampled gate is scored on the sample only)."""
    want = evaluator_gate(gate)
    if pts.get("gate") != want:
        raise Refused("comparison", f"the points are of gate {pts.get('gate')!r}, not {want!r}")
    loops = [str(x) for x in pts["loop"]]
    acc = np.asarray(pts["accept_gate"], np.float64)
    lab = np.asarray(pts["label"], np.float64)
    if not (len(loops) == acc.size == lab.size):
        raise Refused("comparison", "the points' loop, accept_gate and label differ in length")
    if not (np.isfinite(acc).all() and ((acc >= 0) & (acc <= 1)).all() and np.isin(lab, (0.0, 1.0)).all()):
        raise Refused("comparison", "an acceptance outside [0, 1] or a label that is not 0 or 1")
    outside = sorted(set(loops) - {str(x) for x in loop_sample})
    if outside:
        raise Refused("comparison", f"{len(outside)} offline edit loop(s) outside the loop sample, e.g. {outside[:3]}")
    out: dict = {}
    for lid, a, y in zip(loops, acc, lab):
        o = out.setdefault(lid, {"acc_false": 0.0, "acc": 0.0, "edits": 0})
        o["acc_false"] += float(a) * (1.0 - float(y))
        o["acc"] += float(a)
        o["edits"] += 1
    return out


def comparison(gated_rows: Sequence[Mapping], greedy_rows: Sequence[Mapping], pts: Mapping, loop_sample, *,
               seed_namespace: str, gate: str, n: int, B: int = BOOTSTRAP) -> dict:
    """One comparison (module docstring): the gated loops' and the greedy loops' count rows at n (``counts_rows``:
    a row per loop with its cell, setting, read ``K`` = 100 and ``online_fpr.fpr_counts``' counts), the gate's
    per-edit points at the stratum ``n=<n>`` and the shared loop sample's loop ids. Returns ``agreement``'s result on
    the cells used, FPR_online over every shared cell and the counts."""
    _check_args(seed_namespace, gate, n)
    gated, greedy = [dict(r) for r in gated_rows], [dict(r) for r in greedy_rows]
    for side, rs in (("gated", gated), ("greedy", greedy)):
        try:
            inf.require_setting(rs, f"offline_online ({side} side)", n=int(n), K=READ_K)
        except ValueError as e:
            raise Refused("comparison", str(e)) from None
        check_namespaces([r.get("namespace") for r in rs], seed_namespace, f"the {side} side")
        for r in rs:
            _counts(r, side)
    check_namespaces([x for x in pts.get("namespace", []) if x is not None], seed_namespace, "the offline points")
    sample = {str(x) for x in loop_sample}
    off = offline_by_loop(pts, sample, gate=gate)
    try:
        sa, sb, only_a, only_b = inf.shared_cells(gated, greedy)
    except ValueError as e:
        raise Refused("comparison", str(e)) from None
    shared = []
    for ra, rb in zip(sa, sb):
        g_loop = str(rb["loop_id"])
        o = off.get(g_loop, {"acc_false": 0.0, "acc": 0.0, "edits": 0})
        shared.append({"namespace": ra.get("namespace"), "instance_id": ra["instance_id"], "draw": int(ra["draw"]),
                       "n_val": ra["n_val"], "greedy_loop": g_loop, "in_sample": g_loop in sample,
                       "n_false": int(ra["n_false"]), "n_resolved": int(ra["n_resolved"]), **o})
    shared.sort(key=_cell_order)
    used = [c for c in shared if c["in_sample"]]
    stat = agreement(used, seed_namespace=seed_namespace, gate=gate, n=n, B=B)
    all_on = _point(np.array([c["n_false"] for c in shared], np.float64),
                    np.array([c["n_resolved"] for c in shared], np.float64))
    counts = {"cells_used": len(used), "shared_cells": len(shared),
              "shared_cells_outside_sample": len(shared) - len(used), "only_gated": only_a, "only_greedy": only_b,
              "gated_loops": len(used), "greedy_loops": len(used), "gated_loops_at_n": len(gated),
              "greedy_loops_at_n": len(greedy), "instances": stat["instances"],
              "resolved_accepted_edits_online": sum(c["n_resolved"] for c in used),
              "resolved_accepted_edits_online_all_shared": sum(c["n_resolved"] for c in shared),
              "offline_matched_edits": sum(c["edits"] for c in used),
              "offline_accepts": _num(sum(c["acc"] for c in used))}
    return {**{k: v for k, v in stat.items() if k not in ("instances", "cells")},
            "FPR_online_all_shared": all_on, "counts": counts, "role": ROLE}


# the plan -------------------------------------------------------------------------------------------------------------
def plan(runlist: Mapping) -> list[dict]:
    """The six comparisons in order (module docstring): per gated arm (``harness.rules.GATED_ARMS``' order), SCM at
    n = 200 and 2,000, then real at n = 200, each with its online selection (the one whose ``arm`` is that arm) and
    its partner (``g3_runner.PARTNERS``). Refused unless ``gated_arms`` holds exactly the gated arms and each arm is
    the arm of exactly one online selection at each place."""
    arms = _arm_gates()
    sels = runlist["selections"]
    if sorted(runlist.get("gated_arms") or []) != sorted(arms):
        raise Refused("gated-arms", f"gated_arms {runlist.get('gated_arms')!r}, not {sorted(arms)}")
    out = []
    for arm, gate in arms.items():
        for place, names, ns in PLACES:
            hits = [nm for nm in names if (sels.get(nm) or {}).get("arm") == arm]
            if len(hits) != 1:
                raise Refused("gated-arms", f"{arm}: {len(hits)} {place} online selections have it as their arm")
            sel = hits[0]
            for n in ns:
                out.append({"arm": arm, "gate": gate, "evaluator_gate": evaluator_gate(gate), "place": place,
                            "seed_namespace": place, "n": n, "stratum": f"n={n}", "selection": sel,
                            "partner": gr.PARTNERS[sel]})
    return out


# the readings ---------------------------------------------------------------------------------------------------------
def _stage(code: str, fn: Callable, *a, **kw):
    """A step after reading began: a refusal of a library function is a stop and ask with ``code``; the G3 runner's
    own stops keep their codes."""
    from gates.evaluate import EvalRefused
    from gates.prereg import PreregRefused

    try:
        return fn(*a, **kw)
    except (StopAndAsk, Refused):
        raise
    except gr.StopAndAsk as e:
        raise StopAndAsk(e.codes[0] if e.codes else code, detail=str(e)) from e
    except (pf.Refused, EvalRefused, PreregRefused, ValueError, KeyError, TypeError, IndexError, OSError) as e:
        raise StopAndAsk(code, detail=f"{type(e).__name__}: {e}") from e


def _copies_ok(copies: Mapping[str, str], root: Path, code: str) -> None:
    for k, v in copies.items():
        p = Path(root) / k
        if not p.is_file() or _sha_file(p) != v:
            raise StopAndAsk(code, detail=f"the copy {k} is missing under the copies root, or its bytes are not its "
                                          f"recorded sha256")


def load_side(code: str, out_dir: Path, reps_dir: Path, copies: Mapping[str, str], copies_root: Path, *,
              run_id: str, input_runs: Sequence[str], seed_namespace: str):
    """One evaluation as one run on its copies (``post_freeze.load_evaluation`` with the copies' sha256), its run id
    and input runs checked, then B7's version check (``check_export_version``, primary). Returns (ev, version)."""
    _copies_ok(copies, copies_root, "copies")
    ev = _stage(code, pf.load_evaluation, out_dir, reps_dir, copies=dict(copies))
    if ev.rp.index.get("run_id") != run_id:
        raise StopAndAsk(code, detail=f"the export is of run {ev.rp.index.get('run_id')!r}, not {run_id!r}")
    if list(ev.rp.index.get("input_runs") or []) != list(input_runs):
        raise StopAndAsk(code, detail=f"the export's input runs {ev.rp.index.get('input_runs')} are not "
                                      f"{list(input_runs)}")
    version = _stage(code, pf.check_export_version, ev, seed_namespace=seed_namespace, primary=True)
    return ev, version


def export_record(out_dir: Path, reps_dir: Path, ev, copies: Mapping[str, str], copies_root: Path) -> dict:
    """meta.json's record of one evaluation: its files' sha256, its export's fingerprint, B, PREREG and input runs,
    and each copy's path, sha256 from its bytes and recorded sha256."""
    return {"out_dir": _rel(out_dir), "replicates_dir": _rel(reps_dir), "run_id": ev.rp.index.get("run_id"),
            "meta_sha256": _sha_file(Path(out_dir) / "meta.json"),
            "summary_sha256": _sha_file(Path(out_dir) / "summary.json"),
            "replicates_json_sha256": _sha_file(Path(reps_dir) / "replicates.json"),
            "replicates_npz_sha256": ev.rp.index.get("npz_sha256"),
            "fingerprint": pf.export_fingerprint(ev.rp), "B": int(ev.rp.index["B"]),
            "prereg_sha256": ev.rp.index.get("prereg_sha256"), "input_runs": ev.rp.index.get("input_runs"),
            "copies": {k: {"path": _rel(Path(copies_root) / k), "sha256": _sha_file(Path(copies_root) / k),
                           "recorded_sha256": v} for k, v in sorted(copies.items())}}


def compute(*, runlist: Mapping, real_eval: Mapping, prereg_version: str, scm_eval_out: Path, scm_replicates: Path,
            real_eval_out: Path, real_replicates: Path, raw_root: Path, committed_root: Path,
            copies_root: Path | None = None, check_git: bool = True, config_roots: Sequence[Path] = (),
            B: int = BOOTSTRAP) -> dict:
    """The six comparisons on the run-id list's selections, both evaluations and the loop records (module
    docstring). ``check_git`` and ``config_roots`` are the tests' (a synthetic root's PREREG guard and design
    configs). Returns {"comparisons", "inputs"}."""
    from analysis import b1_real, g3_b6
    from gates import evaluate as gev

    steps = plan(runlist)
    b6 = runlist["b6"]
    if real_eval["gate_results"] != "all" or any(g in real_eval["not_complete"] for g in
                                                 {p["evaluator_gate"] for p in steps}):
        raise StopAndAsk("real-eval", detail=f"gate_results {real_eval['gate_results']!r}, not complete "
                                             f"{real_eval['not_complete']}")
    if list(real_eval["input_runs"]) != list(b1_real.INPUT_RUNS):
        raise StopAndAsk("real-eval", detail=f"input_runs {real_eval['input_runs']}, not {list(b1_real.INPUT_RUNS)}")
    scm_copies = gr.results_copies(b6["copies"])
    real_copies = gr.results_copies(real_eval["copies"])
    scm_root = (Path(copies_root) if copies_root is not None
                else REPLICATES_ROOT / b6["scm_evaluation_run_id"] / "inputs")
    real_root = Path(copies_root) if copies_root is not None else REPLICATES_ROOT / real_eval["run_id"] / "inputs"

    # the two evaluations, each as one run on its copies (B6, A7), B7's version check
    ev_scm, v_scm = load_side("scm-evaluation", scm_eval_out, scm_replicates, scm_copies, scm_root,
                              run_id=b6["scm_evaluation_run_id"], input_runs=b6["input_runs"], seed_namespace="scm")
    ev_real, v_real = load_side("real-evaluation", real_eval_out, real_replicates, real_copies, real_root,
                                run_id=real_eval["run_id"], input_runs=real_eval["input_runs"], seed_namespace="real")

    # the online side: the selections' loops, read at K = 100, with members 12-17's counts
    loops = gr.Loops(raw_root, committed_root, runlist["excluded"])
    S = {name: _stage("selection", loops.select, name, runlist["selections"][name]) for name in NEEDED}
    rows = {name: _stage("no-row", gr.rows_of, S[name].lines, READ_K, name) for name in NEEDED}
    logs = {k: v for s in S.values() for k, v in s.logs.items()}

    # the shared loop samples
    scm_config = g3_b6.resolve_config(b6["design_config"], roots=config_roots)
    real_config = g3_b6.resolve_config(real_eval["design_config"], roots=config_roots)
    samples = {"scm": set(_stage("sample", pf.designed_edit_sets, Path(raw_root), list(b6["input_runs"]),
                                 [scm_config])["loop_sample"]),
               "real": set(_stage("sample", b1_real.real_designed, Path(raw_root), real_config)["loop_sample"])}

    # the offline side: the evaluator's tables on the exports' inputs
    tables = {"scm": _stage("table", gr.edit_table, b6["input_runs"], Path(raw_root),
                            [scm_root / k for k in scm_copies], v_scm, prereg_version=prereg_version,
                            check_git=check_git),
              "real": _stage("table", gr.edit_table, real_eval["input_runs"], Path(raw_root),
                             [real_root / k for k in real_copies], v_real, prereg_version=prereg_version,
                             check_git=check_git)}
    masks = {ns: gev.strata_masks(tab, s) for ns, (tab, s) in tables.items()}
    exports = {"scm": ev_scm, "real": ev_real}

    out = []
    for p in steps:
        ns, n, g = p["seed_namespace"], p["n"], p["evaluator_gate"]
        tab, s = tables[ns]
        if p["stratum"] not in masks[ns]:
            raise StopAndAsk("points", detail=f"{ns}: the table has no stratum {p['stratum']}")
        pts = _stage("points", gev.matched_points, tab, masks[ns][p["stratum"]], g, s)
        entry = (((exports[ns].rp.index.get("strata") or {}).get(p["stratum"]) or {}).get("gates") or {}).get(g)
        # the export holds no entry for a gate with no edit in the stratum (gates.evaluate._gate_entry)
        same = len(pts["loop"]) == 0 if entry is None else pts["edit_set_sha256"] == entry.get("edit_set_sha256")
        if not same:
            raise StopAndAsk("edit-set", detail=f"{ns} {p['stratum']} {g}: the rebuilt table's points are not the "
                                                f"export's edit set")
        gated = _stage("comparison", gr.counts_rows, _at(rows[p["selection"]], n), logs)
        greedy = _stage("comparison", gr.counts_rows, _at(rows[p["partner"]], n), logs)
        try:
            res = comparison(gated, greedy, pts, samples[ns], seed_namespace=ns, gate=p["gate"], n=n, B=B)
        except Refused as e:
            raise StopAndAsk("comparison", detail=f"{p['arm']} {ns} n={n}: {e}") from e
        out.append({**p, **{k: v for k, v in res.items() if not k.startswith("_")}})

    inputs = {"exports": {"scm": export_record(scm_eval_out, scm_replicates, ev_scm, scm_copies, scm_root),
                          "real": export_record(real_eval_out, real_replicates, ev_real, real_copies, real_root)},
              "design_configs": {"scm": {"path": _rel(scm_config), "sha256": _sha_file(scm_config)},
                                 "real": {"path": _rel(real_config), "sha256": _sha_file(real_config)}},
              "loop_runs": sorted({r for name in NEEDED for r in runlist["selections"][name]["runs"]}),
              "selections": {name: selection_record(S[name]) for name in NEEDED},
              "loop_sample_seeds": {"scm": _loop_sample_seed("scm"), "real": _loop_sample_seed("real")},
              "raw_root": _rel(raw_root), "committed_root": _rel(committed_root),
              "excluded": list(runlist["excluded"])}
    return {"comparisons": out, "inputs": inputs}


def selection_record(sel) -> dict:
    """meta.json's fingerprint of the loop records one selection read: its done loops' count, the sha256 of their
    sorted ``<run>/<loop>`` keys (one a line) and the sha256 of their lines as loops.jsonl would hold them (canonical
    JSON, ``g3_runner._canon``, one a line, sorted by run and loop)."""
    lines = sorted(sel.lines, key=lambda x: (str(x["run_id"]), str(x["loop_id"])))
    keys = LF.join(f"{x['run_id']}/{x['loop_id']}" for x in lines)
    return {"loops": len(lines), "keys_sha256": hashlib.sha256(keys.encode("utf-8")).hexdigest(),
            "lines_sha256": hashlib.sha256(LF.join(gr._canon(x) for x in lines).encode("utf-8")).hexdigest()}


def _loop_sample_seed(ns: str) -> str:
    from gates import common

    return common.LOOP_SAMPLE_SEED if ns == "scm" else common.REAL_LOOP_SAMPLE_SEED


# outputs --------------------------------------------------------------------------------------------------------------
def summary_body(run_id: str, comparisons: Sequence[Mapping]) -> dict:
    return {"format": FORMAT, "reading": READING, "run_id": run_id, "role": ROLE, "statistic": STATISTIC,
            "not_computed": NOT_COMPUTED, "B": BOOTSTRAP, "K": READ_K, "interval": INTERVAL,
            "order": "harness/rules.py's gated arms in order (not a rank), each at SCM n = 200, SCM n = 2,000 and real "
                     "n = 200",
            "comparisons": list(comparisons)}


def _f(x, d: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def render(body: Mapping) -> str:
    """summary.md: the six comparisons' rows, the statistic, and what the reading does not show."""
    L = [f"# R26: offline per-edit approximation against the online result ({body['run_id']})", "",
         f"**Role:** {body['role']}. Read at M4 under its run id; it decides nothing.", "",
         f"**Statistic** ({body['statistic']['source']}): {body['statistic']['D']} "
         f"{body['statistic']['FPR_online']} {body['statistic']['FPR_offline']}", "",
         f"**Cells:** {body['statistic']['cells']}", "",
         f"**Interval:** {body['statistic']['interval']}", "",
         "| Arm | Place | n | D | 95% interval | FPR online | FPR offline | FPR online, all shared cells | "
         "Cells used / shared | Resolved accepted online | Offline edits / accepts | Undefined share |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in body["comparisons"]:
        k = c["counts"]
        lo, hi = c["ci95"]
        L.append(f"| {c['arm']} | {c['place']} | {c['n']} | {_f(c['D'])} | [{_f(lo)}, {_f(hi)}] | "
                 f"{_f(c['FPR_online'])} | {_f(c['FPR_offline'])} | {_f(c['FPR_online_all_shared'])} | "
                 f"{k['cells_used']} / {k['shared_cells']} | {k['resolved_accepted_edits_online']} | "
                 f"{k['offline_matched_edits']} / {k['offline_accepts']} | {_f(c['undefined_share'], 3)} |")
    L += ["", "Seed strings: " + ", ".join(f"`{c['seed_string']}`" for c in body["comparisons"]) + f"; B = "
          f"{body['B']} each.", "",
          f"**Not computed:** {body['not_computed']}.", "",
          "**What this does not show.**",
          "- It is not a test: no p-value, outside Holm and BH, and it decides nothing.",
          "- FPR_offline is the gate applied after the fact to the greedy loops' accepted edits; a gate run online "
          "changes the later proposals, so the two sides do not hold the same edits.",
          "- It compares false-promotion rates only, not true gain (E2), and pools neither n nor arms.",
          "- It covers only the cells whose greedy loop is in the shared loop sample (FPR_online over every shared "
          "cell is given beside it).", ""]
    return LF.join(L)


def _write_json(path: Path, obj) -> str:
    Path(path).write_text(json.dumps(ls.committed(obj), indent=1, sort_keys=True) + LF, encoding="utf-8",
                          newline=LF)
    return _sha_file(path)


def _packages() -> dict:
    import scipy
    import threadpoolctl

    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def _threads() -> dict:
    from threadpoolctl import threadpool_info

    return {"env": {v: os.environ.get(v) for v in THREAD_ENV},
            "threadpoolctl": sorted(({k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                                     for p in threadpool_info()), key=lambda p: json.dumps(p, sort_keys=True))}


# the command line -----------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    """argparse without its own printing: an error, or anything that would exit, is a refusal."""

    def error(self, message):
        raise Refused("arguments", message)

    def exit(self, status=0, message=None):
        raise Refused("arguments", f"argparse exit {status}: {message}")


def parser() -> _Parser:
    ap = _Parser(prog="analysis.offline_online", allow_abbrev=False, add_help=False)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--prereg-version", required=True)
    for f in ("runlist", "real-eval"):
        ap.add_argument(f"--{f}", type=Path, required=True)
        ap.add_argument(f"--{f}-sha256", required=True)
    for f in ("scm-eval-out", "scm-replicates", "real-eval-out", "real-replicates"):
        ap.add_argument(f"--{f}", type=Path, required=True)
    ap.add_argument("--raw-root", type=Path, default=None)
    ap.add_argument("--committed-root", type=Path, default=None)
    ap.add_argument("--copies-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    return ap


def _load_sha(path: Path, want: str, code: str) -> tuple[dict, str]:
    if not Path(path).is_file():
        raise Refused(code, f"{Path(path).name} is not a file")
    sha = _sha_file(path)
    if not (isinstance(want, str) and SHA_RE.match(want)) or sha != want:
        raise Refused(code, f"{Path(path).name}: its sha256 is not the one given")
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        raise Refused(code.replace("-sha256", ""), f"{type(e).__name__}") from None
    if not isinstance(obj, dict):
        raise Refused(code.replace("-sha256", ""), "not a JSON object")
    return obj, sha


class _Run:
    def __init__(self):
        self.started = datetime.now(timezone.utc).isoformat()
        self.cpu0, self.wall0 = time.process_time(), time.perf_counter()
        self.errors: list[str] = []
        self.out: Path | None = None
        self.refused_base: Path | None = None
        self.meta: dict = {}


def _flush_errors(run: _Run) -> None:
    """errors.txt (scrubbed by ``harness.runner.scrub``): in the output folder, or before it exists beside it, in a
    new ``<out>.refused-<UTC stamp>`` folder."""
    if not run.errors:
        return
    from harness.runner import scrub

    target = None
    if run.out is not None and run.out.is_dir():
        target = run.out / ERRORS_TXT
    elif run.refused_base is not None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        d = run.refused_base.with_name(f"{run.refused_base.name}.refused-{stamp}")
        d.mkdir(parents=True, exist_ok=False)
        target = d / ERRORS_TXT
    if target is not None:
        with open(target, "a", encoding="utf-8", newline=LF) as f:
            f.write(scrub((LF + "-" * 80 + LF).join(run.errors) + LF))
    run.errors.clear()


def _meta(run: _Run, exit_reason: str, outputs: Mapping[str, str]) -> dict:
    return {**run.meta, "experiment": EXPERIMENT, "reading": READING, "script": SCRIPT,
            "script_sha256": _sha_file(REPO / SCRIPT), "git": ls.git_info(), "started_utc": run.started,
            "finished_utc": datetime.now(timezone.utc).isoformat(), "cpu_seconds": time.process_time() - run.cpu0,
            "wall_seconds": time.perf_counter() - run.wall0, "exit_reason": exit_reason, "threads": _threads(),
            "packages": _packages(), "B": BOOTSTRAP, "K": READ_K, "seed": inf.SEED, "paid_calls": 0, "tokens": 0,
            "cost_usd": 0.0, "containers": 0, "outputs_sha256": dict(outputs)}


def _main(argv: Sequence[str], run: _Run, say: Callable[[str], None]) -> int:
    a = parser().parse_args(list(argv))
    if not RUN_ID_RE.fullmatch(a.run_id or ""):
        raise Refused("run-id", f"{a.run_id!r}")
    out = Path(a.out) if a.out is not None else OUT_ROOT / a.run_id
    run.refused_base = out
    if out.exists():
        raise Refused("output-exists", _rel(out))
    try:
        prereg = gr.check_prereg(a.prereg_version)
    except gr.Refused as e:
        raise Refused("prereg", str(e)) from None
    runlist, runlist_sha = _load_sha(a.runlist, a.runlist_sha256, "runlist-sha256")
    bad = gr.runlist_problems(runlist)
    if bad:
        raise Refused("runlist", "; ".join(bad))
    if runlist["prereg_sha256"] != a.prereg_version:
        raise Refused("runlist", "the run-id list's prereg_sha256 is not --prereg-version")
    real_eval, real_sha = _load_sha(a.real_eval, a.real_eval_sha256, "real-eval-sha256")
    bad = gr.real_eval_problems(real_eval, runlist_sha)
    if bad:
        raise Refused("real-eval", "; ".join(bad))
    if Path(real_eval["design_config"]).as_posix() != REAL_DESIGN_CONFIG:
        raise Refused("real-eval", f"design_config {real_eval['design_config']!r} is not {REAL_DESIGN_CONFIG}")
    plan(runlist)  # the gated arms' refusal, before any record
    raw_root = Path(a.raw_root) if a.raw_root is not None else ls.RAW_ROOT
    committed_root = Path(a.committed_root) if a.committed_root is not None else ls.COMMITTED_ROOT
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=False)
    except FileExistsError:
        raise Refused("output-exists", _rel(out)) from None
    except OSError as e:
        raise Refused("output-folder", type(e).__name__) from None
    run.out = out
    from harness.runner import scrub

    run.meta = {"run_id": a.run_id, "command": scrub("uv run python -m analysis.offline_online " + " ".join(argv)),
                "prereg_version": a.prereg_version, "prereg_sha256": prereg.get("prereg_sha256"),
                "prereg_path": _rel(gr.PREREG_PATH), "out": _rel(out),
                "inputs": {"runlist": {"path": _rel(a.runlist), "sha256": runlist_sha},
                           "real_eval": {"path": _rel(a.real_eval), "sha256": real_sha}}}
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        res = compute(runlist=runlist, real_eval=real_eval, prereg_version=a.prereg_version,
                      scm_eval_out=a.scm_eval_out, scm_replicates=a.scm_replicates, real_eval_out=a.real_eval_out,
                      real_replicates=a.real_replicates, raw_root=raw_root, committed_root=committed_root,
                      copies_root=a.copies_root, check_git=CHECK_GIT, config_roots=CONFIG_ROOTS)
    run.meta["inputs"].update(res["inputs"])
    run.meta["seed_strings"] = [c["seed_string"] for c in res["comparisons"]]
    body = summary_body(a.run_id, res["comparisons"])
    shas = {SUMMARY_JSON: _write_json(out / SUMMARY_JSON, body)}
    (out / SUMMARY_MD).write_text(render(ls.committed(body)), encoding="utf-8", newline=LF)
    shas[SUMMARY_MD] = _sha_file(out / SUMMARY_MD)
    _write_json(out / META_JSON, _meta(run, "done", shas))
    say(f"wrote {scrub(out.as_posix())}")
    return 0


CHECK_GIT = True  # the PREREG guard of gates.evaluate.load_loops (tests may point the run at a synthetic root)
CONFIG_ROOTS: tuple = ()  # where a relative design config is looked up before the repository (tests only)


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring). Fixed lines only; exit 0 done, 2 refused, 3 stop and ask."""
    argv = list(sys.argv[1:] if argv is None else argv)
    console = sys.stdout

    def say(line: str) -> None:
        console.write(line + LF)
        console.flush()

    run = _Run()
    prev = (sys.stdout, sys.stderr)
    cap_out, cap_err = io.StringIO(), io.StringIO()
    code, exit_reason = 3, "stop and ask: error"
    try:
        sys.stdout, sys.stderr = cap_out, cap_err
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                code = _main(argv, run, say)
                exit_reason = "done"
            except Refused as e:
                code, exit_reason = (2, f"refused: {e.code}") if run.out is None else (3, f"stop and ask: {e.code}")
                run.errors.append(f"{exit_reason}: {''.join(traceback.format_exception(e))}")
            except StopAndAsk as e:
                code, exit_reason = 3, f"stop and ask: {e.code}"
                run.errors.append(f"{exit_reason}: {''.join(traceback.format_exception(e))}")
            except KeyboardInterrupt as e:
                code, exit_reason = 3, "stop and ask: interrupted"
                run.errors.append(f"interrupted: {''.join(traceback.format_exception(e))}")
            except BaseException as e:  # noqa: BLE001 - every exception goes to errors.txt
                code, exit_reason = (2, "refused: error") if run.out is None else (3, "stop and ask: error")
                run.errors.append(f"{exit_reason}: {''.join(traceback.format_exception(e))}")
            for w in caught:
                run.errors.append(f"warning: {warnings.formatwarning(w.message, w.category, w.filename, w.lineno)}")
    finally:
        sys.stdout, sys.stderr = prev
    for what, buf in (("stdout", cap_out), ("stderr", cap_err)):
        if buf.getvalue():
            run.errors.append(f"text written to {what} during the run:{LF}{buf.getvalue()}")
    try:
        if code != 0 and run.out is not None and run.out.is_dir():
            _write_json(run.out / META_JSON, _meta(run, exit_reason, {}))
        _flush_errors(run)
    except BaseException:  # noqa: BLE001 - a failed write still ends with the fixed line
        pass
    if code != 0:
        say(exit_reason)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
