"""R23 (M4): greedy's false-promotion rate at each n, the statistic of H2's "falls only slowly with n"
(``PREREG.md:99``), read from the luna F1 grid's committed ``loops.jsonl``.

    uv run python -m analysis.m4_fpr_slow --run-id <run_id> --loops FILE [--K 100] [--B 2000] [--out DIR]
        [--eval-summary FILE]

For example (the N100, on the committed input): ``uv run python -m analysis.m4_fpr_slow --run-id
m4-fpr-slow-20261129 --loops results/loops/m2-f1-grid/loops.jsonl --K 100 --out
results/m4-fpr-slow/m4-fpr-slow-20261129``.

**Role.** Descriptive. "Falls only slowly with n" is outside Holm and BH (``PREREG.md:124``, ``:151``) and stays
descriptive (``PREREG.md:1159``). It is pre-specified, so it is not labelled exploratory. It is described, never tested.

**The statistic** was fixed before G2 at ``results/decisions.md:5998``. ``STATISTIC`` holds that text verbatim, and
``summary.json`` records it. In short: E4 (``PREREG.md:701``) at each n over that n's luna F1 loops. That is the share
of their accepted edits, up to the read at K = 100 and pooled over the loops, whose full-set ΔT ≤ δ, with the count of
such edits beside it. Its 95% interval comes from the two-stage cluster bootstrap at B = 2,000 from seed 20261016,
seed string ``20261016/fpr-slow/n<n>``.

**What is computed** (the build spec of M4 task ``fpr_slow``):

- *Which loops.* Every line of ``--loops`` must be a loop of the setting ``F1/D1/K100/luna-flex`` in namespace
  ``main`` at n ∈ {200, 2,000, 20,000}. The setting is ``inference.arm_of`` on the line's arm, disclosure, own K budget
  (the line's ``K``, which ``inference.reads`` calls ``loop_K``) and proposer label. A line of any other setting,
  namespace or n refuses the whole file; nothing is skipped silently. So do two lines with one loop id, two loops of
  the setting in one (namespace, instance, draw, n) cell (``inference.one_loop_per_cell``), and an n with no line.
- *A loop's counts* are its K = 100 read's own: ``n_accepted``, ``n_accepted_false`` and ``n_accepted_unresolved``,
  as ``analysis/loop_summary.py``'s ``loop_row`` writes them (``:636-637``) and ``loop_line`` keeps them
  (``:1217-1223``). Its resolved accepted edits number n_accepted − n_accepted_unresolved. Its false ones (full-set
  ΔT ≤ δ, the label logged false; F1's ``full_scoring`` is ``accepted_or_near_delta``, so an accepted edit's label is
  taken on the full set, ``harness/rules.py`` ``label_on_full_set``) number n_accepted_false.
- *FPR_n* = Σ n_accepted_false / Σ (n_accepted − n_accepted_unresolved) over the done loops at n. It is a ratio of
  sums, pooled over the loops, not a mean of per-loop shares. Σ n_accepted_false is reported beside it (``false``).
- *The bootstrap*, per n: ``inference.stream_weights(instance_ids, B, ("fpr-slow", "n<n>"))``. That draws instances
  with replacement, then loops with replacement within each drawn instance (``loop_summary.cluster_indices``), from
  ``SeedSequence([20261016, crc32("fpr-slow"), crc32("n<n>")])``. The seed string is ``20261016/fpr-slow/n<n>``, built
  as ``analysis/vprime_placebo.py:138-143`` builds its own. The ratio is taken on the replicates by
  ``inference._ratio``. A replicate with no resolved accepted edit (Σ denominator ≤ 0) is undefined. It is dropped
  from the interval and the SE and counted (``fpr.undefined``), as a descriptive reading's are
  (``inference.Boot(undefined="drop")``).
- *The interval* is the equal-tailed 95% percentile interval of the defined replicates (``inference.Boot.interval``).
  *The SE* is their SD with ddof 1, as ``gates/evaluate.py``'s ``_interval`` and ``analysis/vprime_placebo.py``'s
  ``boot_se`` compute it. It is none with fewer than 2 defined replicates.
- *No cross-n statistic.* ``results/decisions.md:5998`` states none, so none is computed: no difference or ratio
  between the n values.
- *The cross-check.* This compares each n's point with greedy's ``native_fpr`` in stratum ``n=<n>`` of the committed
  SCM gate evaluation (``results/gates/m2-eval-scm/summary.json``; ``--eval-summary``), when that file is on main.
  Two values within 1e-12 "agree". The comparison also sets greedy's edit count there beside this reading's resolved
  accepted edits. It is a consistency check of one edit set counted two ways, not an independent re-derivation.

**Claude's readings** (``READINGS``; each is also in ``summary.json`` and ``summary.md``):

1. *Unit order.* Within each n the loops are sorted by (instance, namespace, draw, loop id) before resampling. The
   replicates then do not depend on the order of the file's lines (as ``analysis/online_fpr.py`` orders its cells).
2. *Unresolved accepted edits.* The denominator leaves them out (the build spec's formula). ``loop_summary`` counts
   ``n_accepted_false`` as label false over every accepted edit (``:636``), so an unresolved one logged false would
   stay in the numerator. The harness never leaves an accepted edit unresolved. ``harness/loop.py:819-823`` fails a
   would-be-accepted proposal whose completion fails, and only a proposal that is not accepted keeps the status
   "unresolved". So on harness records the unresolved count is 0 and the two agree. A read whose false count exceeds
   its resolved count refuses. The unresolved count is reported per n (``accepted_unresolved``).
3. *Loops left out.* A line that is not done, or is done with no read at K = 100, is left out and counted by reason
   per n (``left_out``). Truncated reads are kept (the statistic names no exclusion). The one exception is a read the
   truncated-K rule ``exclude`` left with no incumbent (``harness/rules.py:397-398``): ``loop_summary`` writes no
   counts for it (``:619-637``), so it is left out and counted as "excluded truncated read" (or "no incumbent at
   K = 100" if it is not marked truncated). A read that has an incumbent but no counts still refuses.
4. *"On main"* is read as: the evaluator's ``summary.json`` is in this checkout, tracked by git and unchanged against
   HEAD. Otherwise the cross-check is not made and its status says why: absent, not committed or unreadable.

**What it prints** (stdout, fixed lines only, never an outcome): ``read <count> lines from <path>``, then ``wrote
<path> sha256 <hex>`` for ``summary.json``, ``summary.md`` and ``meta.json``. A refusal is one stderr line, ``refused:
<reason>``, naming no count of edits or rate, with exit code 2. Any other error prints only its type, with exit code 3.
Every path written into an output is relative to the repository root (a path outside it is written as ``(outside the
repository)/<name>``), so ``analysis/g3_screen.py`` finds no absolute path.

No Docker, no key, no master seed and no raw record are used: this reads one committed ``loops.jsonl`` and, for the
cross-check, one committed evaluator summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT

EXPERIMENT = "m4-fpr-slow"
FORMAT = "bottomless-m4-fpr-slow-v1"
READING = "R23"
ARM = "F1/D1/K100/luna-flex"  # inference.arm_of of the luna F1 grid's loops
NAMESPACE = "main"
NS = (200, 2_000, 20_000)
K_READ = 100  # decisions :5998: "up to the read at K = 100"
B_FIXED = inf.BOOTSTRAP  # decisions :5998: B = 2,000 (inference.BOOTSTRAP)
SEED_PART = "fpr-slow"  # seed strings 20261016/fpr-slow/n<n> (decisions :5998; runbook :512)
GREEDY, NATIVE = "greedy", "native_fpr"  # the evaluator's greedy gate and its FPR at its own rule
CROSS_TOL = 1e-12
OUT_ROOT = REPO_ROOT / "results" / "m4-fpr-slow"
EVAL_SUMMARY = REPO_ROOT / "results" / "gates" / "m2-eval-scm" / "summary.json"
PREREG_PATH = REPO_ROOT / "PREREG.md"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")  # harness.runner.RUN_ID_RE's pattern (b1_check.SAFE_ID)
OUTSIDE = "(outside the repository)"
LF = "\n"
LINE_FIELDS = ("run_id", "loop_id", "namespace", "instance_id", "draw", "n_val", "arm", "disclosure", "K",
               "proposer_label", "done")
COUNT_FIELDS = ("n_accepted", "n_accepted_false", "n_accepted_unresolved")
OUTPUTS = ("summary.json", "summary.md", "meta.json")

STATISTIC_SOURCE = "results/decisions.md:5998"
# results/decisions.md:5998, verbatim (quoted for this build in the M4 build brief of task fpr_slow)
STATISTIC = (
    "**The FPR statistic** for \"falls only slowly with n\" (`PREREG.md:99`): E4 (`PREREG.md:701`, \"FPR = P(ΔT ≤ δ "
    "| accepted)\") at each n over that n's 120 luna F1 loops: the share of their accepted edits, up to the read at "
    "K = 100 and pooled over the loops, whose full-set ΔT ≤ δ, with δ as PREREG sets it, and with the count of such "
    "edits beside it. Its 95% interval is the percentile interval of the two-stage cluster bootstrap (instances, then "
    "loops within each drawn instance, `PREREG.md:1098`) at B = 2,000, seed 20261016 (`inference.BOOTSTRAP` and "
    "`SEED`), from the seed string `20261016/fpr-slow/n<n>` (Claude's choice). It is described, never tested.")
ESTIMATOR = ("FPR_n = Σ n_accepted_false / Σ (n_accepted − n_accepted_unresolved) over the done loops' reads at "
             "K = 100 (each read's own counts), pooled over the loops; with Σ n_accepted_false beside it")
BOOTSTRAP_TEXT = ("two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops "
                  "with replacement within each drawn instance), B replicates from the seed string "
                  "20261016/fpr-slow/n<n>; the ratio on the replicates by inference._ratio; a replicate with no "
                  "resolved accepted edit is undefined, dropped and counted")
INTERVAL_TEXT = "the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval)"
SE_TEXT = "the SD (ddof = 1) of the defined replicates; none with fewer than 2 defined replicates"
CROSS_N_TEXT = ("none: results/decisions.md:5998 states no cross-n statistic, so no difference or ratio between the "
                "n values is computed")
REUSE_TEXT = ("PREREG.md:99: \"The false-promotion rate falls only slowly with n. REUSE's best-of-K made 75 → 71 "
              "false promotions from n = 2k to 10k.\"")
READINGS = (
    "Unit order (Claude's reading): within each n the loops are sorted by (instance, namespace, draw, loop id) before "
    "resampling, so the replicates do not depend on the order of the file's lines (as analysis/online_fpr.py orders "
    "its cells).",
    "Unresolved accepted edits (Claude's reading): the denominator leaves them out (the build spec's formula). "
    "loop_summary counts n_accepted_false as label false over every accepted edit (analysis/loop_summary.py:636), so "
    "an unresolved one logged false would stay in the numerator. The harness never leaves an accepted edit "
    "unresolved: harness/loop.py:819-823 fails a would-be-accepted proposal whose completion fails, and only a "
    "proposal that is not accepted keeps the status unresolved. So on harness records the unresolved count is 0 and "
    "the two agree. A read whose false count exceeds its resolved count refuses, and the unresolved count is "
    "reported per n (accepted_unresolved).",
    "Loops left out (Claude's reading): a line that is not done, or is done with no read at K = 100, is left out and "
    "counted by reason per n (left_out). Truncated reads are kept, since the statistic names no exclusion. The one "
    "exception is a read the truncated-K rule exclude left with no incumbent (harness/rules.py:397-398): "
    "loop_summary writes no counts for it (analysis/loop_summary.py:619-637), so it is left out and counted as "
    "excluded truncated read (or no incumbent at K = 100 if it is not marked truncated). A read that has an "
    "incumbent but no counts refuses, and a line of another setting, namespace or n refuses the whole file.",
    "On main (Claude's reading): the cross-check is made only when the evaluator's summary.json is in this checkout, "
    "tracked by git and unchanged against HEAD. Otherwise its status says why: absent, not committed or unreadable.",
)
DOES_NOT_SHOW = (
    "It is no test, and it does not judge whether the rate falls only slowly. No cross-n statistic and no threshold "
    "for \"slowly\" is defined (results/decisions.md:5998), so the per-n readings are described side by side only.",
    "It is not comparable with REUSE's 75 → 71, which are counts of false promotions by best-of-K in another setting "
    "(n = 2k to 10k). These are rates among greedy-accepted edits on these loops.",
    "It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1, K = 100) on this "
    "design's SCM instances. It says nothing about gated arms, other proposers or feedback arms, or real data.",
    "Its interval reflects resampling of this design's instances and loops at B = 2,000, not uncertainty about other "
    "instance families.",
)


class Refused(ValueError):
    """The input cannot be read as the statistic's loops (module docstring), or the call is not the fixed statistic."""


# seeds ----------------------------------------------------------------------------------------------------------------
def seed_parts(n: int) -> tuple[str, str]:
    return SEED_PART, f"n{int(n)}"


def seed_string(n: int) -> str:
    """``20261016/fpr-slow/n<n>``: the seed and the parts, joined by "/" (``vprime_placebo.seed_string``'s form)."""
    return "/".join([str(inf.SEED), *seed_parts(n)])


# the loops ------------------------------------------------------------------------------------------------------------
def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def parse_lines(raw: bytes) -> list[dict]:
    """The loops.jsonl lines (one JSON object per non-blank line); a file that is not UTF-8 JSON lines refuses."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("the loops file is not UTF-8") from None
    out = []
    for i, ln in enumerate(text.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            raise Refused(f"line {i} of the loops file is not JSON") from None
        if not isinstance(d, dict):
            raise Refused(f"line {i} of the loops file is not a JSON object")
        out.append(d)
    if not out:
        raise Refused("the loops file holds no line")
    return out


def setting_of(line: dict) -> str:
    """``inference.arm_of`` on a loops.jsonl line: the loop's own K budget is the line's ``K`` (``inference.reads``'
    ``loop_K``), e.g. ``F1/D1/K100/luna-flex``."""
    return inf.arm_of({"arm": line.get("arm"), "disclosure": line.get("disclosure"), "loop_K": line.get("K"),
                       "proposer_label": line.get("proposer_label")})


def select(lines: list[dict]) -> list[dict]:
    """Every line, checked (module docstring, "Which loops"): of the setting ``ARM`` in namespace ``main`` at an n of
    ``NS``, one line per loop id, one loop per (namespace, instance, draw, n) cell, and every n present. Anything else
    refuses."""
    for i, line in enumerate(lines, 1):
        missing = [k for k in LINE_FIELDS if k not in line]
        if missing:
            raise Refused(f"line {i} of the loops file has no {missing}")
        if not _is_int(line["draw"]) or not _is_int(line["n_val"]):
            raise Refused(f"line {i} of the loops file has a draw or n_val that is not an integer")
    arms = sorted({setting_of(x) for x in lines})
    if arms != [ARM]:
        raise Refused(f"the loops file holds the settings {arms}; only {ARM} is read")
    spaces = sorted({str(x["namespace"]) for x in lines})
    if spaces != [NAMESPACE]:
        raise Refused(f"the loops file holds the namespaces {spaces}; only {NAMESPACE!r} is read")
    other_n = sorted({x["n_val"] for x in lines} - set(NS))
    if other_n:
        raise Refused(f"the loops file holds loops at n = {other_n}; only n in {list(NS)} is read")
    absent = [n for n in NS if not any(x["n_val"] == n for x in lines)]
    if absent:
        raise Refused(f"the loops file has no loop at n = {absent}")
    dup = sorted(k for k, c in Counter(str(x["loop_id"]) for x in lines).items() if c > 1)
    if dup:
        raise Refused(f"loop ids on more than one line: {dup}")
    rows = [{"arm": x["arm"], "disclosure": x["disclosure"], "loop_K": x["K"], "proposer_label": x["proposer_label"],
             "namespace": x["namespace"], "instance_id": x["instance_id"], "draw": x["draw"], "n_val": x["n_val"]}
            for x in lines]
    try:
        inf.one_loop_per_cell(rows, "m4_fpr_slow")
    except ValueError as e:
        raise Refused(str(e)) from None
    return lines


def read_counts(line: dict, K: int = K_READ) -> tuple[dict | None, str | None]:
    """A loop's accepted-edit counts at its read at K, the read's own (``loop_summary.py:636-637``): (counts, None), or
    (None, why) for a loop left out (not done; no read at K; a read with no incumbent, which the truncated-K rule
    ``exclude`` leaves and which carries no counts, reading 3). A read with an incumbent but no counts, or counts
    that are not non-negative integers nesting as unresolved ≤ accepted and false ≤ accepted − unresolved,
    refuses."""
    if line.get("done") is not True:
        return None, "not done"
    e = next((e for e in line.get("reads") or [] if isinstance(e, dict) and e.get("K") == K), None)
    if e is None:
        return None, f"no read at K = {K}"
    if ("incumbent" in e and e["incumbent"] is None) or ("K_read" in e and e["K_read"] is None):
        return None, "excluded truncated read" if e.get("truncated") is True else f"no incumbent at K = {K}"
    if any(k not in e for k in COUNT_FIELDS):
        raise Refused(f"loop {line.get('loop_id')}: its read at K = {K} has no accepted-edit counts")
    a, f, u = (e[k] for k in COUNT_FIELDS)
    if not all(_is_int(x) and x >= 0 for x in (a, f, u)) or u > a or f > a - u:
        raise Refused(f"loop {line.get('loop_id')}: its read at K = {K} has accepted-edit counts that are not "
                      f"non-negative integers that nest")
    return {"accepted": a, "false": f, "unresolved": u, "resolved": a - u}, None


def units_at(lines: list[dict], n: int, K: int = K_READ) -> tuple[list[dict], dict]:
    """The loops at n with their counts, sorted by (instance, namespace, draw, loop id) (reading 1), and the loops
    left out, counted by reason."""
    units, left = [], Counter()
    for line in lines:
        if line["n_val"] != n:
            continue
        c, why = read_counts(line, K)
        if c is None:
            left[why] += 1
            continue
        units.append({"loop_id": str(line["loop_id"]), "instance_id": str(line["instance_id"]),
                      "namespace": str(line["namespace"]), "draw": int(line["draw"]), **c})
    units.sort(key=lambda x: (x["instance_id"], x["namespace"], x["draw"], x["loop_id"]))
    return units, dict(sorted(left.items()))


# the statistic --------------------------------------------------------------------------------------------------------
def fpr_boot(units: list[dict], n: int, B: int = B_FIXED) -> inf.Boot:
    """FPR_n with its replicates: ``inference._ratio`` (Σ false / Σ resolved; a replicate with Σ resolved ≤ 0 is NaN,
    ``undefined="drop"``) on ``inference.stream_weights`` over the loops, with the instance as the cluster, from the
    seed string ``20261016/fpr-slow/n<n>``."""
    if not units:
        return inf.Boot(None, np.full(B, np.nan), undefined="drop")
    num = np.array([u["false"] for u in units], np.float64)
    den = np.array([u["resolved"] for u in units], np.float64)
    W = inf.stream_weights([u["instance_id"] for u in units], B, seed_parts(n))
    return inf._ratio(W, num, den)


def boot_se(reps: np.ndarray) -> float | None:
    """The SD (ddof 1) of the defined replicates; None with fewer than 2."""
    reps = np.asarray(reps, np.float64)
    ok = reps[~np.isnan(reps)]
    return float(ok.std(ddof=1)) if ok.size > 1 else None


def row_at(lines: list[dict], n: int, K: int = K_READ, B: int = B_FIXED) -> tuple[dict, inf.Boot]:
    """One n's row of ``summary.json`` and its bootstrap."""
    units, left = units_at(lines, n, K)
    b = fpr_boot(units, n, B)
    return {"n_val": n, "loops": len(units), "instances": len({u["instance_id"] for u in units}),
            "accepted_resolved": int(sum(u["resolved"] for u in units)),
            "false": int(sum(u["false"] for u in units)),
            "accepted_unresolved": int(sum(u["unresolved"] for u in units)), "left_out": left,
            "fpr": {"point": b.point, "ci95": inf._pair(b.interval(0.95)) if b.point is not None else [None, None],
                    "se": boot_se(b.reps), "undefined": b.n_undefined}}, b


def analyse(lines: list[dict], *, K: int = K_READ, B: int = B_FIXED) -> tuple[dict, dict[int, inf.Boot]]:
    """The summary (without its cross-check) and each n's bootstrap, from the loops.jsonl lines."""
    sel = select(lines)
    rows, boots = [], {}
    for n in NS:
        r, b = row_at(sel, n, K, B)
        rows.append(r)
        boots[n] = b
    return {"format": FORMAT, "reading": READING, "experiment": EXPERIMENT, "role": inf.DESCRIPTIVE,
            "label": "descriptive", "exploratory": False, "statistic": STATISTIC, "statistic_source": STATISTIC_SOURCE,
            "selection": {"setting": ARM, "namespace": NAMESPACE, "n_values": list(NS), "K": K},
            "estimator": ESTIMATOR, "bootstrap": BOOTSTRAP_TEXT, "interval": INTERVAL_TEXT, "se": SE_TEXT,
            "B": B, "seed": inf.SEED, "seed_strings": {str(n): seed_string(n) for n in NS}, "cross_n": CROSS_N_TEXT,
            "rows": rows, "context": REUSE_TEXT, "readings": list(READINGS),
            "does_not_show": list(DOES_NOT_SHOW)}, boots


# the cross-check ------------------------------------------------------------------------------------------------------
def cross_check(rows: list[dict], path: Path, *, check_git: bool = True) -> tuple[dict, dict | None]:
    """Each n's point beside greedy's ``native_fpr`` in stratum ``n=<n>`` of the SCM evaluator's summary.json (module
    docstring; reading 4), and that file's input record (None when it is absent). ``check_git`` False (the tests)
    skips the committed check."""
    path = Path(path)
    out = {"source": _rel(path), "gate": GREEDY, "metric": NATIVE, "tolerance": CROSS_TOL}
    if not path.is_file():
        return {**out, "status": "absent", "rows": []}, None
    raw = path.read_bytes()
    committed = _committed_unchanged(path)
    rec = {"role": "eval_summary", "path": _rel(path), "sha256": hashlib.sha256(raw).hexdigest(),
           "committed_unchanged": committed}
    if check_git and committed is not True:
        return {**out, "status": "not committed", "rows": []}, rec
    try:
        strata = json.loads(raw.decode("utf-8"))["strata"]
        if not isinstance(strata, dict):
            raise TypeError("strata")
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
        return {**out, "status": "unreadable", "rows": []}, rec
    res = []
    for r in rows:
        st = f"n={r['n_val']}"
        g = ((strata.get(st) or {}).get("gates") or {}).get(GREEDY) if isinstance(strata.get(st), dict) else None
        g = g if isinstance(g, dict) else {}
        native, n_edits = g.get(NATIVE), g.get("n_edits")
        native = float(native) if isinstance(native, (int, float)) and not isinstance(native, bool) else None
        n_edits = n_edits if _is_int(n_edits) else None
        p = r["fpr"]["point"]
        diff = p - native if p is not None and native is not None else None
        res.append({"n_val": r["n_val"], "stratum": st, "point": p, "greedy_native_fpr": native, "difference": diff,
                    "agree": None if diff is None else bool(abs(diff) <= CROSS_TOL),
                    "accepted_resolved": r["accepted_resolved"], "greedy_n_edits": n_edits,
                    "same_edit_count": None if n_edits is None else n_edits == r["accepted_resolved"]})
    return {**out, "status": "compared", "rows": res}, rec


# files and git --------------------------------------------------------------------------------------------------------
def _rel(p: Path) -> str:
    """A path relative to the repository root; outside it, only its name (no absolute or home path is written)."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"{OUTSIDE}/{Path(p).name}"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _committed_unchanged(path: Path) -> bool | None:
    """Whether a file of this checkout is tracked by git and unchanged against HEAD; None outside the repository."""
    try:
        rel = Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return None
    try:
        tracked = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "--error-unmatch", "--", rel],
                                 capture_output=True, timeout=60)
        clean = subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--quiet", "HEAD", "--", rel],
                               capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return tracked.returncode == 0 and clean.returncode == 0


GIT_ERROR_TEXT = "GitStateError (its message is left out: it can hold git's stderr and a path)"


def git_record() -> dict:
    """The commit and the git-state rule's flags (``loop_summary.git_info``, ``harness.gitstate``). When git fails,
    the helper's error message (which can hold up to 300 characters of git's stderr, ``harness/gitstate.py:45``) is
    replaced by its type only, so no path reaches ``meta.json``."""
    g = dict(ls.git_info())
    if g.get("error") is not None:
        g["error"] = GIT_ERROR_TEXT
    return g


def _packages() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def _f(x, d: int = 4) -> str:
    return "–" if x is None else f"{x:.{d}f}"


def _ci(iv) -> str:
    return "–" if not iv or iv[0] is None or iv[1] is None else f"[{iv[0]:.4f}, {iv[1]:.4f}]"


def _n(n: int) -> str:
    return f"{n:,}"


def render(summary: dict, meta: dict) -> str:
    """summary.md."""
    L = [f"# {READING}: greedy's false-promotion rate at each n", "",
         f"**Role: {summary['role']}.** \"Falls only slowly with n\" is outside Holm and BH (`PREREG.md:124`, "
         f"`:151`) and stays descriptive (`PREREG.md:1159`). It is pre-specified, not exploratory, and is described, "
         f"never tested.", "",
         f"Run `{meta['run_id']}`, from `{meta['inputs'][0]['path']}` (sha256 `{meta['inputs'][0]['sha256']}`). The "
         f"setting is `{ARM}` in namespace `{NAMESPACE}`, with the read at K = {summary['selection']['K']} and "
         f"B = {summary['B']:,} bootstrap replicates.", "",
         f"## The statistic (`{STATISTIC_SOURCE}`, verbatim)", "", f"> {STATISTIC}", "",
         f"- *Estimator:* {ESTIMATOR}.", f"- *Interval:* {BOOTSTRAP_TEXT}; {INTERVAL_TEXT}.", f"- *SE:* {SE_TEXT}.",
         f"- *Cross-n statistic:* {CROSS_N_TEXT}.", "",
         "## Readings", "",
         "| n | loops | instances | accepted edits (resolved) | false (ΔT ≤ δ) | FPR | 95% interval | SE | "
         "undefined replicates | seed string |",
         "|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in summary["rows"]:
        fp = r["fpr"]
        L.append(f"| {_n(r['n_val'])} | {r['loops']} | {r['instances']} | {r['accepted_resolved']} | {r['false']} | "
                 f"{_f(fp['point'])} | {_ci(fp['ci95'])} | {_f(fp['se'])} | {fp['undefined']} of {summary['B']:,} | "
                 f"`{summary['seed_strings'][str(r['n_val'])]}` |")
    unresolved = ", ".join(f"{r['accepted_unresolved']} at n = {_n(r['n_val'])}" for r in summary["rows"])
    left = [f"n = {_n(r['n_val'])}: " + ", ".join(f"{c} {why}" for why, c in r["left_out"].items())
            for r in summary["rows"] if r["left_out"]]
    L += ["", f"Unresolved accepted edits left out of the denominator: {unresolved}.",
          f"Loops left out: {'; '.join(left) if left else 'none'}.", ""]
    cc = summary["cross_check"]
    L += ["## Cross-check against the SCM gate evaluation", ""]
    if cc["status"] == "compared":
        L.append(f"Greedy's `{NATIVE}` per n in `{cc['source']}` (stratum `n=<n>`). Two values within "
                 f"{CROSS_TOL:g} agree. This is a consistency check of one edit set counted two ways, not an "
                 f"independent re-derivation.")
        L.append("")
        for x in cc["rows"]:
            diff = "–" if x["difference"] is None else f"{x['difference']:+.2e}"
            there = "–" if x["greedy_n_edits"] is None else x["greedy_n_edits"]
            L.append(f"- n = {_n(x['n_val'])}: this reading {_f(x['point'])}, the evaluator's "
                     f"{_f(x['greedy_native_fpr'])}; difference {diff}; agree: {_yn(x['agree'])}; edits "
                     f"{x['accepted_resolved']} here, {there} there (same count: {_yn(x['same_edit_count'])}).")
    else:
        why = {"absent": "the file is not in this checkout", "not committed":
               "the file is not committed unchanged in this checkout", "unreadable":
               "the file has no readable `strata`"}[cc["status"]]
        L.append(f"Not made: `{cc['source']}`: {why} (status `{cc['status']}`).")
    L += ["", "## Context", "", f"{REUSE_TEXT} That prediction is what this reading describes; REUSE's figures are "
          f"cited as `PREREG.md:99` cites them.", "", "## What this does not show", ""]
    L += [f"- {x}" for x in DOES_NOT_SHOW]
    L += ["", "## Claude's readings", ""]
    L += [f"{i}. {x}" for i, x in enumerate(READINGS, 1)]
    L += ["", "## Provenance", "",
          f"- git commit `{meta['git'].get('commit')}`, dirty (tracked) {meta['git'].get('dirty_tracked')}, "
          f"untracked code {meta['git'].get('untracked_code')}; PREREG.md sha256 `{meta['prereg']['sha256']}`.",
          f"- `analysis/m4_fpr_slow.py` sha256 `{meta['code_sha256']['analysis/m4_fpr_slow.py']}`.",
          f"- Command (effective: rebuilt from the parsed arguments, defaults filled in): `{meta['command']}`.", ""]
    return LF.join(L)


def _yn(v) -> str:
    return "–" if v is None else ("yes" if v else "no")


def _command(run_id: str, loops: Path, K: int, B: int, out: Path, eval_summary: Path) -> str:
    return (f"uv run python -m analysis.m4_fpr_slow --run-id {run_id} --loops {_rel(loops)} --K {K} --B {B} "
            f"--out {_rel(out)} --eval-summary {_rel(eval_summary)}")


COMMAND_FORM = ("effective: rebuilt from the parsed arguments, with defaults filled in and paths relative to the "
                "repository root; argv holds the arguments as typed, each path value relative to the repository root")


def typed_args(argv: list[str], paths: tuple = ()) -> list[str]:
    """The arguments as typed, for ``meta.json``. A value that is one of the parsed ``paths`` or looks absolute (a
    drive, a root, a leading ``/``, ``\\`` or ``~``) is written by ``_rel``, also in the ``--flag=value`` form, so no
    absolute or home path is written. Other tokens are kept as typed."""
    def safe(v: str) -> str:
        p = Path(v)
        if p.is_absolute() or p.drive or v.startswith(("/", "\\", "~")) or \
                any(q is not None and p == Path(q) for q in paths):
            return _rel(p.expanduser()) if v.startswith("~") else _rel(p)
        return v

    out = []
    for t in argv:
        t = str(t)
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
            out.append(f"{k}={safe(v)}")
        else:
            out.append(t if t.startswith("-") else safe(t))
    return out


def run(run_id: str, loops: Path, *, K: int = K_READ, B: int = B_FIXED, out: Path | None = None,
        eval_summary: Path = EVAL_SUMMARY, check_git: bool = True, argv: list[str] | None = None) -> dict:
    """One reading: summary.json, summary.md and meta.json in ``out`` (default ``results/m4-fpr-slow/<run_id>``).
    Returns the input line count and each written file's repository-relative path and sha256 (what ``main`` prints).
    ``check_git`` False (the tests) skips the cross-check's committed check. ``argv`` is the arguments as typed
    (``main`` passes them; recorded through ``typed_args``, None when ``run`` is called directly)."""
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    if K != K_READ or B != B_FIXED:
        raise Refused(f"the statistic is fixed at K = {K_READ} and B = {B_FIXED} ({STATISTIC_SOURCE})")
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    loops = Path(loops)
    try:
        raw = loops.read_bytes()
    except OSError as e:
        raise Refused(f"the loops file cannot be read ({type(e).__name__})") from None
    lines = parse_lines(raw)
    summary, _ = analyse(lines, K=K, B=B)
    summary["cross_check"], cc_input = cross_check(summary["rows"], Path(eval_summary), check_git=check_git)
    inputs = [{"role": "loops", "path": _rel(loops), "sha256": _sha(raw), "lines": len(lines),
               "committed_unchanged": _committed_unchanged(loops)}]
    if cc_input is not None:
        inputs.append(cc_input)
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "reading": READING, "format": FORMAT,
            "generated_by": "analysis/m4_fpr_slow.py", "role": inf.DESCRIPTIVE, "exploratory": False,
            "git": git_record(), "prereg": {"path": "PREREG.md", "sha256": _sha(PREREG_PATH.read_bytes())},
            "code_sha256": {"analysis/m4_fpr_slow.py": _sha(Path(__file__).read_bytes())},
            "command": _command(run_id, loops, K, B, out, Path(eval_summary)), "command_form": COMMAND_FORM,
            "argv": None if argv is None else typed_args(argv, (loops, out, Path(eval_summary))),
            "packages": _packages(),
            "inputs": inputs, "input_runs": sorted({str(x["run_id"]) for x in lines}),
            "proposers_seen": sorted({(str(x.get("proposer_kind")), str(x.get("model_requested"))) for x in lines}),
            "settings": {"setting": ARM, "namespace": NAMESPACE, "n_values": list(NS), "K": K, "B": B,
                         "seed": inf.SEED, "seed_strings": {str(n): seed_string(n) for n in NS}},
            "out": _rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": _sha(sj), "summary.md": _sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((_rel(out / name), _sha(b)))
    return {"lines": len(lines), "loops": _rel(loops), "written": written}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--loops", type=Path, required=True, help="the committed loops.jsonl of the luna F1 grid")
    ap.add_argument("--K", type=int, default=K_READ, help=f"the read (fixed: {K_READ})")
    ap.add_argument("--B", type=int, default=B_FIXED, help=f"bootstrap replicates (fixed: {B_FIXED})")
    ap.add_argument("--out", type=Path, default=None, help="default results/m4-fpr-slow/<run_id>")
    ap.add_argument("--eval-summary", type=Path, default=EVAL_SUMMARY,
                    help="the SCM gate evaluation's summary.json for the cross-check (default: m2-eval-scm's)")
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        res = run(a.run_id, a.loops, K=a.K, B=a.B, out=a.out, eval_summary=a.eval_summary, argv=typed)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value (module docstring)
        print(f"failed: {type(e).__name__}", file=sys.stderr)
        return 3
    print(f"read {res['lines']} lines from {res['loops']}")
    for path, sha in res["written"]:
        print(f"wrote {path} sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
