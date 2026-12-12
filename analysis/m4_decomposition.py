"""M4's interval post-processor for the logged replay (R37: H5's decomposition; R38: the LLM's own tailoring), on the
frozen ``analysis/loop_replay.py``'s outputs. Exploratory throughout (PREREG.md:108, :199, :734, :1159).

    uv run python -m analysis.m4_decomposition boot --run-id <id> --replay DIR [--replay DIR ...] [--B 2000]
        [--candidates valid] [--out DIR]
    uv run python -m analysis.m4_decomposition tailoring --run-id <id> --replay DIR [--replay DIR ...] [--B 2000]
        [--candidates valid] [--out DIR]

**Why it exists.** ``loop_replay`` (hash-frozen, PREREG.md:1155) gives loop-level mean ± SE only
(``aggregate``, ``contrasts``; no bootstrap in the file), while PREREG.md:199 asks for S_K and A_K against K "as curves
with cluster-bootstrap intervals" and PREREG.md:717 names the descriptive readings' bootstrap: percentile, two-stage,
2,000 draws, a fixed seed. This module reads what the replay wrote and adds those intervals. It never reads raw records
and never re-runs the replay.

**What it reads.** Each ``--replay DIR`` is one ``loop_replay --out DIR`` folder: ``DIR/replay_loops.jsonl`` (one line
per replayed loop) and ``DIR/replay.json`` (its run ids, git, command and namespaces; ``c2_check`` and
``real_path_not_reproduced`` for R37; ``calibration_paired`` for R38). Both files' sha256 are recorded. Refused: a
missing file, a damaged line, a ``replay.json`` not written by ``analysis/loop_replay.py``, a ``replay.json`` whose
``loops`` differ from ``replay_loops.jsonl`` (the two files of one replay), a replay pooling namespaces (its loops
cannot be placed in (namespace, instance, draw) cells, since the loop lines carry no namespace; Claude's choice), the
same (run, loop) in two replays, a candidate set a loop does not carry, and **any gated arm** (``F1-fresh-seed``,
``F1-train-cv``; ``harness.rules.is_gated``, as ``analysis/gated_summary.py`` uses it): PREREG.md:1644 (amendment 32)
says a gated run is never passed to the frozen replay, which knows nothing of the gate. A replay of the runs
``m3-online-confirmation`` or ``m3-real-online``, which that amendment names, is refused by name as well.

**R37, ``boot``** (H5; PREREG.md:108, :199, :723-752).
- *Groups:* the arm label ``<arm>/<disclosure or experiment>/K<loop K>/<proposer label>`` (the replay's loop lines carry
  the experiment, not the disclosure, so the experiment stands in for it: D2 is its own experiment, ``m2-d2``), × n ×
  the read K, for K in {10, 30, 100, 300} among the loop's reads, × one candidate set (``--candidates``, ``valid`` by
  default) × the three subsets of ``loop_replay._reads`` (``all``, ``no_truncated_loops``, ``no_truncated_reads``).
- *Quantities* (SU): O_K, O_K_common, S_K, A_K, O'_K and A'_K (``O_K_SU`` ... ``Ap_K_SU``). The point is the plain
  mean over loops, which is ``loop_replay.aggregate``'s ``mean_se`` mean whenever one arm label is one (experiment,
  setting, variant) group (each row lists its setting and variant ids). Where an arm label covers more than one such
  group (a run reusing another run's experiment name, such as ``m2-f0f3-d89`` and ``m2-f0f3``), its loops are pooled,
  as the spec's grouping by arm label pools them: the row's ``settings_pooled`` is true and ``summary.md`` names the
  pooled labels. A loop whose value is null (O_K without a full-set T_K) is left out of that quantity, as ``mean_se``
  leaves it out (each quantity's ``n``).
- *Bootstrap* (in the style of ``vprime_placebo.describe``): ``inference.stream_weights(instances, B, parts)`` with
  ``parts = ('m4-decomp', <arm label>, 'n<n>', 'K<K>', <quantity>)`` (seed 20261016; seed string
  ``20261016/m4-decomp/<arm label>/n<n>/K<K>/<quantity>``), two-stage: instances with replacement, then units within
  each drawn instance. Per n the unit is the loop; pooled over n (``n_val`` "all", parts ``'nall'``) it is the
  (namespace, instance, draw) cell (``inference.units(by='cell')``), each loop weighted by its cell's multiplicity, so
  the loops of one draw at different n stay together. The units are taken in their first-seen order among the loops
  sorted by (namespace, instance, draw, n, run, loop). The replicate is ``inference._wmean``; ``undefined`` counts the
  replicates with no defined value (dropped); SE is the SD of the defined replicates (``vprime_placebo.boot_se``) and
  the 95% interval the percentile one (``inference.Boot``), both null on fewer than 2 units or replicates that do not
  vary. The parts name neither the candidate set nor the subset, so two subsets on the same units share their draw.
- *H5's two statements, as descriptive readings:* (i) S_K − A_K at K = 10 and 30, the mean over loops of each loop's
  S_K_SU − A_K_SU with the same bootstrap (quantity part ``S_minus_A``); positive means selection on noise is the larger
  part of O_K_common = S_K + A_K; (ii) the adaptive share mean(A_K) / mean(O_K_common) per K, a ratio of sums with the
  numerator and denominator on the same replicates (``inference._ratio``; quantity part ``adaptive_share``): undefined
  where the denominator is ≤ 0, such replicates dropped and counted, and the point null when the full sample's is.
- Beside them, each replay's own ``c2_check`` (C2's A ≈ 0, loop-level) and ``real_path_not_reproduced``, copied.

**R38, ``tailoring``** (PREREG.md:727, :734, :570, :634-636).
- *Rows:* per loop of an agent kind (``loop_summary.AGENT_KINDS``) or of C5, at each read (the loop's own K and the
  nested K), in the chosen candidate set and each subset: its namespace, instance, draw, n, arm, proposer label and
  loop K (the fields ``inference.arm_of`` reads) and A_K_SU.
- *Pairs:* within one setting (``setting_id``: PREREG's join, "a cell is the experiment key without the proposer",
  PREREG.md:713, so an agent is paired only with the C5 loops of its own arm, disclosure, K and machine), each
  agent variant against each C5 variant (the main mix 0.6/0.3/0.1 and each sensitivity mix: the variant holds the mix),
  per subset, read K and n, and pooled over n: ``inference.paired(agent rows, C5 rows, 'A_K_SU', parts=('m4-tailoring',
  <agent>, <c5>, 'n<n>', 'K<K>'))``, which pairs on the (namespace, instance, draw, n) cells both sides have
  (``inference.shared_cells``) and bootstraps by cell (seed string ``20261016/inference/paired/A_K_SU/1.0/
  m4-tailoring/<agent>/<c5>/n<n>/K<K>``; <agent> and <c5> are ``inference.arm_of``). Within one setting those cells
  are ``loop_replay.contrasts``' cells, so each point is its pooled mean. ``only_agent`` / ``only_c5`` count the cells
  of one side only. Agent and C5 variants with no partner in their setting are listed (C5 under F0 never ran).
  Refused up front: two loops of one variant in one cell (``inference.paired`` refuses them; the refusal names the
  loops, their experiment keys and each replay's ``duplicate_experiment_keys``), and two pairings (settings or
  variants) with one (agent, C5) label pair, since the seed parts name the labels, not the setting, and the two would
  share one bootstrap stream and seed string.
- *The mismatch, beside it:* each replay's ``calibration_paired`` (``loop_summary.paired_calibration``): the median
  sd_dV/σ0 and corr_v_parent of the agent's and C5's edits on the cells they share, with their ratio for sd_dV/σ0
  (Claude's arithmetic), and PREREG.md:636's sentence.

**Writes** ``summary.json``, ``summary.md`` and ``meta.json`` to ``--out`` (default ``results/m4-decomp/<run id>`` or
``results/m4-tailoring/<run id>``; refused if it already holds a ``summary.json``). Paths are written relative to the
repository root (``outside-repo/...`` for a path outside it, with no part naming the home folder or a folder above
it, ``rel``). The CLI prints fixed lines only: the counts of inputs,
then ``wrote <path>`` and ``sha256 <hex> <path>`` for each file; never an estimate, interval or count of edits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_replay as lr
from analysis import loop_summary as ls
from analysis import vprime_placebo as vp
from bottomless.seeds import REPO_ROOT
from harness import records, rules
from harness.runner import RUN_ID_RE

FORMAT_BOOT = "bottomless-m4-decomposition-v1"
FORMAT_TAILORING = "bottomless-m4-tailoring-v1"
QUANTITIES = ("O_K_SU", "O_K_common_SU", "S_K_SU", "A_K_SU", "Op_K_SU", "Ap_K_SU")
READ_KS = (10, 30, 100, 300)  # the nested reads (loop_summary.NESTED_K)
H5_KS = (10, 30)  # H5: "At K ≤ 30, selection on noise is the larger part of optimism"
BOOT_PART, TAILORING_PART = "m4-decomp", "m4-tailoring"
S_MINUS_A, SHARE = "S_minus_A", "adaptive_share"
ALL_N = "all"
B_DEFAULT = inf.BOOTSTRAP  # 2,000: the descriptive readings' count (PREREG.md:717)
NEVER_RUNS = ("m3-online-confirmation", "m3-real-online")  # PREREG.md:1644: gated runs never go to the frozen replay
LF = "\n"

LABEL_BOOT = ("exploratory: H5 stays exploratory, outside the Holm family (PREREG.md:108, :199); descriptive "
              "readings with cluster-bootstrap intervals, no test")
LABEL_TAILORING = "exploratory; C5 mismatch about 40x (PREREG.md:636); different acceptance rules (PREREG.md:570)"
# PREREG.md:636, word for word up to its source bracket (a test checks that PREREG.md holds it)
PREREG_636 = ("A_K(LLM) − A_K(C5), the LLM's own tailoring (section 6.2), is labelled **exploratory**, with the "
              "mismatch stated: the draft's edits have a median sd_dV/σ0 of 0.391 against luna's 0.0096, about 40 "
              "times luna's, and a median corr_v_parent of 0.935 against luna's 1.000, on the 8 pilot cells at "
              "n = 200")

STATISTICS_BOOT = {
    "rows": "Per arm label (<arm>/<disclosure or experiment>/K<loop K>/<proposer label>), n (and pooled over n, n_val "
            "'all') and read K in {10, 30, 100, 300}: the mean over loops of each quantity in SU, a loop with a null "
            "value left out of that quantity; two-stage bootstrap from inference.stream_weights, seed 20261016, "
            "parts ('m4-decomp', arm label, 'n<n>' or 'nall', 'K<K>', quantity): instances with replacement, then "
            "loops (per n) or (namespace, instance, draw) cells (pooled over n) within each drawn instance; the "
            "replicate is inference._wmean; SE the SD of the defined replicates (vprime_placebo.boot_se), the 95% "
            "interval percentile; both null on fewer than 2 units or replicates that do not vary.",
    "S_minus_A": "H5 (i), descriptive: per loop S_K_SU − A_K_SU at K = 10 and K = 30, the mean over loops with the "
                 "same bootstrap, quantity part 'S_minus_A'; a positive value means selection on noise is the larger "
                 "part of O_K_common = S_K + A_K at that K.",
    "adaptive_share": "H5 (ii), descriptive: per K, sum of A_K_SU / sum of O_K_common_SU over the loops (mean(A_K) / "
                      "mean(O_K_common)), numerator and denominator on the same replicates (inference._ratio), "
                      "quantity part 'adaptive_share'; undefined where the denominator is <= 0: such replicates are "
                      "dropped and counted ('undefined'), and the point is null when the full sample's is.",
}
STATISTICS_TAILORING = {
    "diff_SU": "A_K(agent) − A_K(C5) in SU per shared (namespace, instance, draw, n) cell within one setting, and its "
               "mean over cells: inference.paired(agent rows, C5 rows, 'A_K_SU', parts=('m4-tailoring', agent, c5, "
               "'n<n>' or 'nall', 'K<K>')), two-stage bootstrap over (namespace, instance, draw) cells (seed string "
               "20261016/inference/paired/A_K_SU/1.0/m4-tailoring/<agent>/<c5>/n<n>/K<K>); SE the SD of the "
               "replicates (vprime_placebo.boot_se), the 95% interval percentile; both null on fewer than 2 cells.",
    "calibration": "From each replay's calibration_paired (loop_summary.paired_calibration): the medians of sd_dV/σ0 "
                   "and corr_v_parent over the agent's and C5's edits on the cells they share, and sd_dV_ratio = the "
                   "C5 median / the agent median (Claude's arithmetic; null when the agent median is not positive).",
}


class Refused(ValueError):
    """The inputs cannot be read as the replay's outputs (module docstring)."""


# paths, hashes, inputs ------------------------------------------------------------------------------------------------
def rel(p) -> str:
    """A path relative to the repository root; outside it, ``outside-repo/`` and at most its last two parts, leaving
    out the home folder, every folder above it (the Users folder, the drive) and any part holding the home folder's
    name (``pytest-of-<name>``), so that no user name is written: the home folder itself is ``outside-repo``."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        home = Path.home().resolve()
        name = home.name.casefold()

        def keep(q: Path) -> bool:
            return bool(q.name) and q != home and q not in home.parents and not (name and name in q.name.casefold())

        return "/".join(["outside-repo", *(q.name for q in (p.parent, p) if keep(q))])


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _jsonl(data: bytes, where: str) -> list[dict]:
    out = []
    for i, line in enumerate(data.decode("utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise Refused(f"{where}: line {i + 1} is damaged") from None
        if not isinstance(row, dict):
            raise Refused(f"{where}: line {i + 1} is not an object")
        out.append(row)
    return out


def read_replay(d: Path, candidates: str) -> dict:
    """One ``loop_replay --out`` folder: its loops (each given its replay's namespace) and what replay.json holds
    beside them, with both files' paths and sha256; refused as the module docstring says."""
    d = Path(d)
    pl, pj = d / "replay_loops.jsonl", d / "replay.json"
    for p in (pl, pj):
        if not p.is_file():
            raise Refused(f"{rel(p)} is missing")
    bl, bj = pl.read_bytes(), pj.read_bytes()
    try:
        rj = json.loads(bj.decode("utf-8"))
    except ValueError:
        raise Refused(f"{rel(pj)} is damaged") from None
    if not isinstance(rj, dict) or rj.get("generated_by") != "analysis/loop_replay.py":
        raise Refused(f"{rel(pj)} was not written by analysis/loop_replay.py")
    loops = _jsonl(bl, rel(pl))
    if rj.get("loops") != loops:
        raise Refused(f"{rel(pj)}'s loops are not {rel(pl)}'s: the two files are not one replay")
    bad_runs = sorted(set(rj.get("run_ids") or []) & set(NEVER_RUNS))
    if bad_runs:
        raise Refused(f"{rel(d)} replays {bad_runs}, which PREREG.md:1644 keeps from the frozen replay")
    ns = rj.get("namespaces") or []
    if len(ns) != 1:
        raise Refused(f"{rel(d)} pools namespaces {ns}; its loops cannot be placed in (namespace, instance, draw) "
                      f"cells")
    for lp in loops:
        if rules.is_gated(str(lp.get("arm"))):
            raise Refused(f"{rel(d)}: loop {lp.get('loop_id')} is of the gated arm {lp.get('arm')} (PREREG.md:1644: "
                          f"a gated run is never passed to the frozen replay)")
        if candidates not in (lp.get("reads") or {}):
            raise Refused(f"{rel(d)}: loop {lp.get('loop_id')} has no {candidates!r} candidate set")
        lp["namespace"] = ns[0]
    return {"dir": d, "path": rel(d), "loops": loops, "json": rj,
            "inputs": [{"path": rel(pl), "sha256": sha256_bytes(bl)}, {"path": rel(pj), "sha256": sha256_bytes(bj)}]}


def read_replays(dirs: list, candidates: str) -> list[dict]:
    if not dirs:
        raise Refused("no --replay folder given")
    reps = [read_replay(Path(d), candidates) for d in dict.fromkeys(str(Path(d).resolve()) for d in dirs)]
    seen: dict = {}
    for r in reps:
        for lp in r["loops"]:
            k = (lp.get("run_id"), lp.get("loop_id"))
            if k in seen:
                raise Refused(f"loop {k} is in two replays ({seen[k]} and {r['path']}); it would count twice")
            seen[k] = r["path"]
    return reps


ABSOLUTE = re.compile(r"^(?:~|[A-Za-z]:[\\/]|[\\/])")


def rel_command(cmd):
    """A replay's recorded command with each absolute or home-relative path argument written as ``rel`` writes it
    (the replay's own command is relative when it was run as M4's commands run it; this keeps it so otherwise)."""
    if not isinstance(cmd, str):
        return cmd
    return " ".join(rel(Path(t).expanduser()) if ABSOLUTE.match(t) else t for t in cmd.split(" "))


def replay_identity(r: dict) -> dict:
    j = r["json"]
    return {"replay": r["path"], "run_ids": j.get("run_ids"), "namespaces": j.get("namespaces"),
            "exploratory": j.get("exploratory"), "loops": len(r["loops"]), "git": j.get("git"),
            "command": rel_command(j.get("command"))}


# readings -------------------------------------------------------------------------------------------------------------
def _num(x) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def arm_label(lp: dict) -> str:
    """R37's group: ``<arm>/<disclosure or experiment>/K<loop K>/<proposer label>``."""
    return f"{lp['arm']}/{lp.get('disclosure') or lp['experiment']}/K{lp['K']}/{lp['proposer_label']}"


def _order(r: dict) -> tuple:
    return str(r.get("namespace")), str(r["instance_id"]), int(r["draw"]), int(r["n_val"]), str(r.get("run_id")), \
        str(r.get("loop_id"))


class _LastWeights:
    """``inference.stream_weights`` for the last (units' instances, B, parts) asked: subsets with the same units and
    parts share one draw, computed once (a cache only; the draw is a function of its arguments)."""

    def __init__(self) -> None:
        self.key, self.W = None, None

    def get(self, inst: list, B: int, parts: tuple) -> np.ndarray:
        key = (tuple(inst), B, tuple(parts))
        if key != self.key:
            self.key, self.W = key, inf.stream_weights(inst, B, parts)
        return self.W


def seed_string(parts) -> str:
    return "/".join([str(ls.SEED), *map(str, parts)])


def _empty(B: int) -> dict:
    return {"point": None, "ci95": None, "se": None, "undefined": B, "n": 0, "units": 0}


def _summary(b: inf.Boot, units: int, scale: float, n: int) -> dict:
    """``vprime_placebo``'s reading of a Boot: SE (``boot_se``) and the percentile 95% interval only with an SE."""
    se = vp.boot_se(b.reps, units, scale)
    return {"point": b.point, "ci95": inf._pair(b.interval(0.95)) if se is not None else None, "se": se,
            "undefined": b.n_undefined, "n": n, "units": units}


def mean_reading(rs: list[dict], value, B: int, parts: tuple, by: str, wc: _LastWeights | None = None) -> dict:
    """The mean over rows of ``value(row)`` (rows with a null value left out) with the two-stage bootstrap: units
    loops (``by='loop'``) or (namespace, instance, draw) cells (``by='cell'``), ``stream_weights(.., parts)``."""
    wc = wc or _LastWeights()
    keep = [(r, v) for r in rs if (v := _num(value(r))) is not None]
    if not keep:
        return _empty(B)
    rows = [r for r, _ in keep]
    v = np.array([x for _, x in keep], np.float64)
    u, inst = inf.units(rows, by)
    W = wc.get(inst, B, parts)[:, u]
    b = inf.Boot(float(v.mean()), inf._wmean(W, v), undefined="drop")
    return _summary(b, len(inst), float(np.abs(v).max()), len(rows))


def share_reading(rs: list[dict], B: int, parts: tuple, by: str, wc: _LastWeights | None = None) -> dict:
    """H5 (ii): Σ A_K_SU / Σ O_K_common_SU with both sums on the same replicates (``inference._ratio``)."""
    wc = wc or _LastWeights()
    rows = [r for r in rs if _num(r["A_K_SU"]) is not None and _num(r["O_K_common_SU"]) is not None]
    if not rows:
        return {**_empty(B), "point_defined": False}
    num = np.array([float(r["A_K_SU"]) for r in rows], np.float64)
    den = np.array([float(r["O_K_common_SU"]) for r in rows], np.float64)
    u, inst = inf.units(rows, by)
    W = wc.get(inst, B, parts)[:, u]
    b = inf._ratio(W, num, den)
    ok = b.reps[~np.isnan(b.reps)]
    scale = max(([abs(b.point)] if b.point is not None else []) + ([float(np.abs(ok).max())] if ok.size else []),
                default=0.0)
    return {**_summary(b, len(inst), scale, len(rows)), "point_defined": b.point is not None}


def boot_rows(loops: list[dict], candidates: str) -> list[dict]:
    """One row per (loop, subset, read K in READ_KS) with the replay's quantities (``loop_replay._reads``)."""
    out = []
    for lp in loops:
        for sub in ls.SUBSETS:
            for K, e in lr._reads(lp, candidates, sub).items():
                if K not in READ_KS:
                    continue
                out.append({"arm_label": arm_label(lp), "subset": sub, "K": K, "namespace": lp.get("namespace"),
                            "instance_id": lp["instance_id"], "draw": int(lp["draw"]), "n_val": int(lp["n_val"]),
                            "run_id": lp.get("run_id"), "loop_id": lp.get("loop_id"),
                            "setting_id": lp.get("setting_id"), "variant_id": lp.get("variant_id"),
                            **{q: _num(e.get(q)) for q in QUANTITIES}})
    return sorted(out, key=_order)


def _group_fields(rs: list[dict], by: str) -> dict:
    sids, vids = sorted({str(r["setting_id"]) for r in rs}), sorted({str(r["variant_id"]) for r in rs})
    return {"loops": len(rs), "instances": len({r["instance_id"] for r in rs}),
            "cells": len({inf.cell_of(r) for r in rs}), "unit": by, "setting_ids": sids, "variant_ids": vids,
            "settings_pooled": len(sids) > 1 or len(vids) > 1}


def _n_key(n) -> tuple:
    return (1, 0) if n == ALL_N else (0, int(n))


def boot_report(replays: list[dict], candidates: str = "valid", B: int = B_DEFAULT) -> dict:
    """R37's readings (module docstring): every row, H5's two statements and the replays' own checks."""
    loops = [lp for r in replays for lp in r["loops"]]
    rows_all = boot_rows(loops, candidates)
    groups: dict = defaultdict(list)
    for r in rows_all:
        groups[(r["arm_label"], r["K"], r["subset"])].append(r)
    rows, smA, share, seeds = [], {K: [] for K in H5_KS}, [], set()
    combos = sorted({(a, K) for a, K, _ in groups})
    for arm, K in combos:
        ns = sorted({r["n_val"] for (a, k, _), rs in groups.items() if (a, k) == (arm, K) for r in rs})
        for n in [*ns, ALL_N]:
            by = "cell" if n == ALL_N else "loop"
            per_sub = {}
            for sub in ls.SUBSETS:
                rs = [r for r in groups.get((arm, K, sub), []) if n == ALL_N or r["n_val"] == n]
                if rs:
                    per_sub[sub] = rs
            if not per_sub:
                continue
            base = {sub: {"arm": arm, "n_val": n, "K": K, "candidates": candidates, "subset": sub,
                          **_group_fields(rs, by)} for sub, rs in per_sub.items()}
            out = {sub: dict(b) for sub, b in base.items()}
            for q in (*QUANTITIES, S_MINUS_A, SHARE):
                if q == S_MINUS_A and K not in H5_KS:
                    continue
                parts = (BOOT_PART, arm, f"n{n}", f"K{K}", q)
                seeds.add(seed_string(parts))
                wc = _LastWeights()
                for sub, rs in per_sub.items():
                    if q == SHARE:
                        share.append({**base[sub], SHARE: share_reading(rs, B, parts, by, wc)})
                    elif q == S_MINUS_A:
                        smA[K].append({**base[sub], "S_minus_A_SU": mean_reading(
                            rs, lambda r: None if r["S_K_SU"] is None or r["A_K_SU"] is None
                            else r["S_K_SU"] - r["A_K_SU"], B, parts, by, wc)})
                    else:
                        out[sub][q] = mean_reading(rs, lambda r, q=q: r[q], B, parts, by, wc)
            rows += [out[sub] for sub in ls.SUBSETS if sub in out]

    def order(x):
        return x["arm"], _n_key(x["n_val"]), x["K"], ls.SUBSETS.index(x["subset"])

    return {"format": FORMAT_BOOT, "role": "exploratory", "label": LABEL_BOOT, "candidates": candidates, "B": B,
            "seed": ls.SEED, "seed_parts_rule": ["m4-decomp", "<arm label>", "n<n> | nall", "K<K>", "<quantity>"],
            "seed_strings": sorted(seeds), "statistics": STATISTICS_BOOT,
            "loops_read": len(loops), "loops_with_reads": len({(r["run_id"], r["loop_id"]) for r in rows_all}),
            "rows": sorted(rows, key=order),
            "h5": {"S_minus_A_K10": sorted(smA[10], key=order), "S_minus_A_K30": sorted(smA[30], key=order),
                   "adaptive_share_by_K": sorted(share, key=order)},
            "replay_checks": [{"replay": r["path"], "c2_check": r["json"].get("c2_check"),
                               "real_path_not_reproduced": r["json"].get("real_path_not_reproduced")}
                              for r in replays]}


# R38 ------------------------------------------------------------------------------------------------------------------
def tailoring_rows(loops: list[dict], candidates: str) -> list[dict]:
    """Per agent or C5 loop, subset and read (its own K and the nested K): the fields ``inference.arm_of`` and
    ``inference.cell_of`` read, its setting and variant, and A_K_SU."""
    out = []
    for lp in loops:
        kind = lp.get("proposer_kind")
        side = "agent" if kind in ls.AGENT_KINDS else "c5" if kind == "c5" else None
        if side is None:
            continue
        for sub in ls.SUBSETS:
            for K, e in lr._reads(lp, candidates, sub).items():
                a = _num(e.get("A_K_SU"))
                if a is None:
                    continue
                out.append({"run_id": lp.get("run_id"), "loop_id": lp.get("loop_id"),
                            "namespace": lp.get("namespace"), "instance_id": lp["instance_id"],
                            "draw": int(lp["draw"]), "n_val": int(lp["n_val"]), "arm": lp["arm"],
                            "proposer_label": lp["proposer_label"], "proposer_kind": kind, "loop_K": lp["K"],
                            "K": K, "subset": sub, "side": side, "setting_id": lp.get("setting_id"),
                            "variant_id": lp.get("variant_id"), "cell_id": lp.get("cell_id"),
                            "c5_mix": lp.get("c5_mix"), "A_K_SU": a})
    return sorted(out, key=_order)


def _one_label(rs: list[dict], what: str) -> str:
    labels = sorted({inf.arm_of(r) for r in rs})
    if len(labels) != 1:
        raise Refused(f"{what} holds the arms {labels}, not one")
    return labels[0]


def _paired_row(ra: list[dict], rc: list[dict], B: int, parts: tuple) -> dict:
    try:
        res = inf.paired(ra, rc, "A_K_SU", B=B, parts=parts)
    except ValueError as e:
        raise Refused(f"the pairing for {parts[1:]} failed: {e}") from None
    b = res["contrast"]
    dv = np.array([p["d"] for p in res["pairs"]], np.float64)
    cells = len({(p["namespace"], p["instance_id"], p["draw"]) for p in res["pairs"]})
    d = _summary(b, cells, float(np.abs(dv).max()) if dv.size else 0.0, res["n_pairs"]) if res["n_pairs"] \
        else _empty(B)
    return {"pairs": res["n_pairs"], "instances": res["instances"], "cells": cells, "only_agent": res["only_a"],
            "only_c5": res["only_b"], "diff_SU": d}


def calibration_rows(replays: list[dict]) -> list[dict]:
    out = []
    for r in replays:
        for c in r["json"].get("calibration_paired") or []:
            a, k = c.get("agent") or {}, c.get("c5") or {}

            def med(side, q):
                return _num(((side.get(q) or {}).get("median")))

            sa, sc = med(a, "sd_dV_over_sigma0"), med(k, "sd_dV_over_sigma0")
            out.append({"replay": r["path"], "setting_id": c.get("setting_id"), "n_val": c.get("n_val"),
                        "agent_label": c.get("agent_label"), "agent_variant": c.get("agent_variant"),
                        "c5_label": c.get("c5_label"), "c5_variant": c.get("c5_variant"), "c5_mix": c.get("c5_mix"),
                        "subset": c.get("subset"), "cells": c.get("cells"), "agent_edits": a.get("edits"),
                        "c5_edits": k.get("edits"), "agent_median_sd_dV_over_sigma0": sa,
                        "c5_median_sd_dV_over_sigma0": sc,
                        "sd_dV_ratio_c5_over_agent": sc / sa if sa is not None and sc is not None and sa > 0 else None,
                        "agent_median_corr_v_parent": med(a, "corr_v_parent"),
                        "c5_median_corr_v_parent": med(k, "corr_v_parent")})
    return out


def _one_loop_per_cell(rows_all: list[dict], loops: list[dict], replays: list[dict]) -> None:
    """``inference.paired`` takes one loop per variant and (namespace, instance, draw, n) cell; refused up front
    otherwise, naming the loops, their experiment keys and each replay's own ``duplicate_experiment_keys``."""
    seen: dict = defaultdict(set)
    for r in rows_all:
        seen[(str(r["setting_id"]), str(r["variant_id"]), *inf.cell_of(r), r["n_val"])].add(
            (str(r["run_id"]), str(r["loop_id"])))
    dup = sorted(sorted(v) for v in seen.values() if len(v) > 1)
    if dup:
        key = {(str(lp.get("run_id")), str(lp.get("loop_id"))): lp.get("experiment_key_id") for lp in loops}
        named = {r["path"]: r["json"].get("duplicate_experiment_keys") or [] for r in replays}
        raise Refused(f"{len(dup)} cell(s) hold two loops of one variant, which inference.paired refuses: loops "
                      f"{dup}, experiment keys {sorted({str(key.get(k)) for g in dup for k in g})}; the replays' "
                      f"duplicate_experiment_keys: {named}")


def tailoring_report(replays: list[dict], candidates: str = "valid", B: int = B_DEFAULT) -> dict:
    """R38's readings (module docstring)."""
    loops = [lp for r in replays for lp in r["loops"]]
    rows_all = tailoring_rows(loops, candidates)
    _one_loop_per_cell(rows_all, loops, replays)
    out, seeds, unpaired, plan, owner = [], set(), [], [], {}
    for sid in sorted({str(r["setting_id"]) for r in rows_all}):
        rs = [r for r in rows_all if str(r["setting_id"]) == sid]
        var = {side: sorted({str(r["variant_id"]) for r in rs if r["side"] == side}) for side in ("agent", "c5")}
        by_var = {v: [r for r in rs if str(r["variant_id"]) == v] for v in var["agent"] + var["c5"]}
        label = {v: _one_label(by_var[v], f"variant {v} of setting {sid}") for v in by_var}
        for side, other in (("agent", "c5"), ("c5", "agent")):
            if not var[other]:
                unpaired += [{"side": side, "setting_id": sid, "label": label[v], "variant": v,
                              "loops": len({(r["run_id"], r["loop_id"]) for r in by_var[v]})} for v in var[side]]
        for av in var["agent"]:
            for cv in var["c5"]:
                # the seed parts name the two labels, not the setting: two pairings with one label pair would share
                # one bootstrap stream and one seed string, so they are refused (inference.arm_of leaves out the
                # disclosure, which the loop lines do not carry, and the machine)
                lab = (label[av], label[cv])
                prev = owner.setdefault(lab, (sid, av, cv))
                if prev != (sid, av, cv):
                    raise Refused(f"the agent and C5 labels {list(lab)} name two pairings (setting {prev[0]}, variants "
                                  f"{prev[1]} and {prev[2]}; setting {sid}, variants {av} and {cv}); their seed "
                                  f"strings would be one")
                plan.append((sid, av, cv, label[av], label[cv], by_var[av], by_var[cv]))
    for sid, av, cv, la, lc, A, C in plan:
        mix = C[0]["c5_mix"]
        for sub in ls.SUBSETS:
            As, Cs = [r for r in A if r["subset"] == sub], [r for r in C if r["subset"] == sub]
            for K in sorted({r["K"] for r in As + Cs}):
                Ak, Ck = [r for r in As if r["K"] == K], [r for r in Cs if r["K"] == K]
                for n in [*sorted({r["n_val"] for r in Ak + Ck}), ALL_N]:
                    ra = Ak if n == ALL_N else [r for r in Ak if r["n_val"] == n]
                    rc = Ck if n == ALL_N else [r for r in Ck if r["n_val"] == n]
                    parts = (TAILORING_PART, la, lc, f"n{n}", f"K{K}")
                    seeds.add(seed_string(("inference", "paired", "A_K_SU", 1.0, *parts)))
                    out.append({"setting_id": sid, "agent": la, "agent_variant": av, "c5": lc, "c5_variant": cv,
                                "c5_mix": mix, "n_val": n, "K": K, "candidates": candidates, "subset": sub,
                                **_paired_row(ra, rc, B, parts)})
    return {"format": FORMAT_TAILORING, "role": "exploratory", "label": LABEL_TAILORING, "prereg_636": PREREG_636,
            "candidates": candidates, "B": B, "seed": ls.SEED,
            "seed_parts_rule": ["inference", "paired", "A_K_SU", "1.0", "m4-tailoring", "<agent>", "<c5>",
                                "n<n> | nall", "K<K>"],
            "seed_strings": sorted(seeds), "statistics": STATISTICS_TAILORING, "loops_read": len(loops),
            "rows": out, "unpaired": unpaired, "calibration": calibration_rows(replays)}


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 2, sign: bool = True) -> str:
    return "—" if x is None else f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _ci(x: dict, d: int = 2) -> str:
    if x.get("point") is None:
        return "—"
    ci = x.get("ci95")
    return _f(x["point"], d) + ("" if not ci or ci[0] is None or ci[1] is None else
                                f" [{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]")


def _head(title: str, label: str, command: str, rep: dict, replays: list[dict], git: dict) -> list[str]:
    L = [f"# {title}", "", "Generated by `analysis/m4_decomposition.py` from `analysis/loop_replay.py`'s outputs; "
         "do not edit by hand.", "", f"**EXPLORATORY.** {label[0].upper()}{label[1:]}.", "",
         f"- Command: `{command}`",
         f"- Git: {ls._git(git)}.", f"- Candidate set: `{rep['candidates']}`; {rep['B']:,} bootstrap replicates, seed "
         f"{rep['seed']}.", "- Replays read:"]
    for r in replays:
        j = r["json"]
        L.append(f"  - `{r['path']}`: runs {', '.join(j.get('run_ids') or [])}; loops: {len(r['loops'])}; replay "
                 f"git {ls._git(j.get('git') or {})}.")
    return L


def render_boot(rep: dict, replays: list[dict], command: str, run_id: str, git: dict) -> str:
    L = _head(f"H5: the decomposition with cluster-bootstrap intervals: {run_id}", LABEL_BOOT, command, rep, replays,
              git)
    L += ["", "All values in SU (σ0 / √n of the draw): the mean over loops with its percentile 95% interval (two-stage "
          "bootstrap: instances, then loops; pooled over n, n = all: instances, then (namespace, instance, draw) "
          "cells). O_K is E1 on the full set; O_K_common, S_K and A_K = O_K_common − S_K use the common T rows with "
          "leave-set-out T for the shadow sets (`loop_replay`); O'_K and A'_K are the V' placebo. summary.json holds "
          "every subset, each quantity's SE, its loop count and its undefined replicates, and the seed strings.", ""]
    pooled = sorted({r["arm"] for r in rep["rows"] if r["settings_pooled"]})
    if pooled:
        L += [f"- **Pooled under one arm label:** {', '.join(pooled)}. Each of these arm labels covers more than one "
              "(experiment, setting, variant) group (`settings_pooled` in summary.json; the row's `setting_ids` and "
              "`variant_ids` list them), so its point is the mean over the pooled loops, not one "
              "`loop_replay.aggregate` group's mean.", ""]
    L += ["## The decomposition by arm, n and K (all reads)", "",
          "| arm | n | K | loops | O_K | O_K common | S_K | A_K | O'_K | A'_K |",
          "|---|---|---:|---:|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        if r["subset"] == "all":
            L.append(f"| {r['arm']} | {r['n_val']} | {r['K']} | {r['loops']} | "
                     + " | ".join(_ci(r[q]) for q in QUANTITIES) + " |")
    L += ["", "## Without truncated loops (§4.5)", "", "| arm | n | K | loops | S_K | A_K |",
          "|---|---|---:|---:|---|---|"]
    for r in rep["rows"]:
        if r["subset"] == "no_truncated_loops":
            L.append(f"| {r['arm']} | {r['n_val']} | {r['K']} | {r['loops']} | {_ci(r['S_K_SU'])} | "
                     f"{_ci(r['A_K_SU'])} |")
    L += ["", "## H5 (i): S_K − A_K at K ≤ 30 (descriptive)", "", STATISTICS_BOOT["S_minus_A"], "",
          "| arm | n | K | subset | loops | S_K − A_K |", "|---|---|---:|---|---:|---|"]
    for K in H5_KS:
        for r in rep["h5"][f"S_minus_A_K{K}"]:
            if r["subset"] != "no_truncated_reads":
                L.append(f"| {r['arm']} | {r['n_val']} | {r['K']} | {r['subset']} | {r['loops']} | "
                         f"{_ci(r['S_minus_A_SU'])} |")
    L += ["", "## H5 (ii): the adaptive share mean(A_K) / mean(O_K_common) by K (descriptive)", "",
          STATISTICS_BOOT["adaptive_share"], "",
          "| arm | n | K | subset | loops | share | undefined replicates |", "|---|---|---:|---|---:|---|---:|"]
    for r in rep["h5"]["adaptive_share_by_K"]:
        if r["subset"] != "no_truncated_reads":
            s = r[SHARE]
            L.append(f"| {r['arm']} | {r['n_val']} | {r['K']} | {r['subset']} | {r['loops']} | {_ci(s)} | "
                     f"{s['undefined']} of {rep['B']:,} |")
    L += ["", "## Each replay's own checks (copied from replay.json; loop-level mean ± SE)", "",
          "| replay | C2 proposer | K | subset | loops | A_K | z | flag |", "|---|---|---:|---|---:|---|---|---|"]
    for c in rep["replay_checks"]:
        for x in (c["c2_check"] or []):
            if x.get("candidates") == rep["candidates"]:
                a = x.get("A_K") or {}
                L.append(f"| `{c['replay']}` | {x.get('proposer_label')} | {x.get('K')} | {x.get('subset')} | "
                         f"{x.get('loops')} | {ls._pm(a)} | {_f(a.get('z'), 1)} | {'yes' if a.get('flag') else 'no'} |")
    for c in rep["replay_checks"]:
        npr = c["real_path_not_reproduced"] or []
        L.append("")
        L.append(f"- `{c['replay']}`: the rule replayed on V does not reproduce the logged path for {len(npr)} loop(s)"
                 + (f": {', '.join(npr)}." if npr else "."))
    L += ["", "## What this does not show", "",
          "- Whether H5 holds: these are descriptive readings with intervals, outside the Holm family, and no test is "
          "made (PREREG.md:108, :199).",
          "- A_K is loop adaptivity, not the proposer's own tailoring: a non-reading edit chain shows A > 0 through "
          "the greedy ratchet; the tailoring contrast is the `tailoring` reading, against C5, whose edits do not "
          "match the agent's (PREREG.md:636).",
          "- Under F0, acceptance reads the training CV, never validation, so there is no selection on validation to "
          "decompose (docs/drafts-before-m3-amendment.md:340-342); F0's rows are read with that in mind.",
          "- The replay re-runs the rule on logged candidates; it cannot say what a proposer would have proposed after "
          "a different decision.",
          "- The readings at different n of one draw share nested validation rows; the pooled-over-n reading resamples "
          "a draw's loops together, the per-n readings each n on its own.", ""]
    return LF.join(L)


def render_tailoring(rep: dict, replays: list[dict], command: str, run_id: str, git: dict) -> str:
    L = _head(f"The LLM's own tailoring, A_K(LLM) − A_K(C5): {run_id}", LABEL_TAILORING, command, rep, replays, git)
    L += ["", f"> PREREG.md:636: {PREREG_636}.", "", STATISTICS_TAILORING["diff_SU"], "",
          "## A_K(agent) − A_K(C5) (SU; all reads)", "",
          "| agent | C5 | mix | n | K | pairs | agent-only cells | C5-only cells | difference |",
          "|---|---|---|---|---:|---:|---:|---:|---|"]
    for r in rep["rows"]:
        if r["subset"] == "all":
            L.append(f"| {r['agent']} | {r['c5']} | {r['c5_mix']} | {r['n_val']} | {r['K']} | {r['pairs']} | "
                     f"{r['only_agent']} | {r['only_c5']} | {_ci(r['diff_SU'])} |")
    if rep["unpaired"]:
        L += ["", "## Variants with no partner in their setting", "", "| side | label | setting | loops |",
              "|---|---|---|---:|"]
        L += [f"| {u['side']} | {u['label']} | {u['setting_id']} | {u['loops']} |" for u in rep["unpaired"]]
    L += ["", "## The calibration mismatch beside it (median over the edits on the shared cells; agent / C5)", "",
          STATISTICS_TAILORING["calibration"], "",
          "| replay | agent | C5 | mix | n | edit subset | cells | sd_dV/σ0 | ratio | corr_v_parent |",
          "|---|---|---|---|---|---|---:|---|---|---|"]
    for c in rep["calibration"]:
        L.append(f"| `{c['replay']}` | {c['agent_label']} | {c['c5_label']} | {c['c5_mix']} | {c['n_val']} | "
                 f"{c['subset']} | {c['cells']} | {_f(c['agent_median_sd_dV_over_sigma0'], 4, False)} / "
                 f"{_f(c['c5_median_sd_dV_over_sigma0'], 4, False)} | "
                 f"{_f(c['sd_dV_ratio_c5_over_agent'], 1, False)} | "
                 f"{_f(c['agent_median_corr_v_parent'], 3, False)} / {_f(c['c5_median_corr_v_parent'], 3, False)} |")
    L += ["", "## What this does not show", "",
          "- The LLM's tailoring as PREREG defines it: C5's one retune found no match to luna's edits, so the "
          "difference is exploratory, with the mismatch stated (PREREG.md:634-636); the table above is that mismatch.",
          "- A like-for-like comparison: the agent and C5 run under different acceptance rules (PREREG.md:570).",
          "- F0: C5 under F0 never ran, so there is no F0 tailoring contrast.",
          "- The C5 sensitivity mixes beyond their 12 instances × n = 200 × draw 0 (PREREG.md:619).", ""]
    return LF.join(L)


def _module_sha256() -> str:
    return sha256_bytes(Path(__file__).read_bytes())


def _prereg_sha256() -> str | None:
    p = REPO_ROOT / "PREREG.md"
    return sha256_bytes(p.read_bytes()) if p.is_file() else None


def write_outputs(out: Path, summary: dict, md: str, meta: dict) -> list[tuple[str, str]]:
    """summary.json, summary.md and meta.json, scrubbed (``loop_summary.committed``); (path, sha256) of each."""
    tmp = out / "tmp"
    texts = {"summary.json": json.dumps(ls.committed(summary), indent=1, ensure_ascii=False) + LF,
             "summary.md": md, "meta.json": json.dumps(ls.committed(meta), indent=1, ensure_ascii=False) + LF}
    written = []
    for name, text in texts.items():
        data = ls.committed(text).encode("utf-8")
        records.write_atomic(out / name, data, tmp)
        written.append((rel(out / name), sha256_bytes(data)))
    try:
        tmp.rmdir()
    except OSError:
        pass
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    subs = ap.add_subparsers(dest="cmd", required=True)
    for name in ("boot", "tailoring"):
        p = subs.add_parser(name)
        p.add_argument("--run-id", required=True, help="this reading's run id")
        p.add_argument("--replay", action="append", required=True, type=Path,
                       help="a loop_replay --out folder (repeatable)")
        p.add_argument("--B", type=int, default=B_DEFAULT)
        p.add_argument("--candidates", choices=lr.CANDIDATE_SETS, default="valid")
        p.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    experiment = "m4-decomp" if a.cmd == "boot" else "m4-tailoring"
    try:
        if not RUN_ID_RE.match(a.run_id):
            raise Refused(f"--run-id {a.run_id!r} is not a run id")
        if a.B < 2:
            raise Refused("--B must be at least 2")
        out = Path(a.out) if a.out is not None else REPO_ROOT / "results" / experiment / a.run_id
        if (out / "summary.json").exists():
            raise Refused(f"{rel(out)} already holds a summary.json")
        replays = read_replays(a.replay, a.candidates)
        print(f"inputs: {len(replays)} replay folders, {sum(len(r['loops']) for r in replays)} loops")
        rep = (boot_report if a.cmd == "boot" else tailoring_report)(replays, a.candidates, a.B)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    command = " ".join(["uv run python -m analysis.m4_decomposition", a.cmd, "--run-id", a.run_id,
                        *[x for d in a.replay for x in ("--replay", rel(d))], "--B", str(a.B),
                        "--candidates", a.candidates, "--out", rel(out)])
    git = ls.git_info()
    inputs = [i for r in replays for i in r["inputs"]]
    summary = {"format": rep.pop("format"), "run_id": a.run_id, "inputs": inputs,
               "replays": [{"replay": r["path"], "run_ids": r["json"].get("run_ids"), "loops": len(r["loops"])}
                           for r in replays], **rep}
    render = render_boot if a.cmd == "boot" else render_tailoring
    md = render(summary, replays, command, a.run_id, git)
    loops = [lp for r in replays for lp in r["loops"]]
    meta = {"experiment": experiment, "run_id": a.run_id, "generated_by": "analysis/m4_decomposition.py",
            "subcommand": a.cmd, "role": "exploratory", "label": summary["label"], "git": git,
            "prereg_sha256": _prereg_sha256(), "module_sha256": _module_sha256(), "inputs": inputs,
            "replays": [replay_identity(r) for r in replays], "raw_logs": [r["path"] for r in replays],
            "instances": sorted({str(lp["instance_id"]) for lp in loops}),
            "n_val": sorted({int(lp["n_val"]) for lp in loops}), "arms": sorted({arm_label(lp) for lp in loops}),
            "candidates": a.candidates, "bootstrap": {"B": a.B, "seed": ls.SEED, "parts": summary["seed_parts_rule"],
                                                      "seed_strings": len(summary["seed_strings"])},
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "ok",
            "command": command, "cpu_seconds": round(time.process_time() - cpu0, 3), "paid_calls": 0,
            "cost_usd": 0.0, "containers": 0,
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}}
    for path, sha in write_outputs(out, summary, md, meta):
        print(f"wrote {path}")
        print(f"sha256 {sha} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
